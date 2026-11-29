"""**动作组缺口探针**（只读，不训练）：我们现在每回合只做 **1 个 op**，有多少合法 op 被浪费？

## 动机

`pin+flat`（用**动作组**，一回合多个 op）打 rule_v4 是 **100%**；我们单 op 策略只有 ~69%。
这是唯一还没测过的**结构性**差异 ⇒ 先量化缺口，再决定要不要改 MDP。

## 做法（每个"该 PPO 座位行动"的回合）

```
op1 = 策略采样 → decode → apply                （不推进回合）
while 本回合 op 数 < K(=3):
    av = 可用集，但**排除本回合已用过的塔**（引擎在多次 apply 之间不记 used_tower）
    if 无合法类 or 策略采到 HOLD: break
    op = 采样 → decode（同样排除已用塔）→ apply
推进回合并结算（与 eval 一致）
```

同时记录每个回合的：实际 op 数、停止点剩余合法 op 的**个数与类分布**、
"剩余里有建塔"的比例、停止点的**金币阻塞**（结构上可做但买不起的类数）、rv4 的 op 数。

## 为什么必须自己维护 `used_tower`

引擎的"同一塔一回合只能动一次"是按**单次 `apply_operation_list` 调用**判的（我们是"一次一个 op"）
⇒ 第二次调用时它**不记得**第一次已经动过那座塔。若不自己过滤，会把"其实不合法"的升级/降级算成剩余 op。

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_action_groups.py --ckpt <ckpt> --games 6 --workers 4 --pos-source s1hp
```
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine", _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import masked_log_softmax                        # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade        # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    BASE_UPGRADE_CLASSES, BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, NUM_CLASSES,
    POS_SOURCE_ENV, SUPER_WEAPON_CLASSES, TUPGRADE_CLASSES, assert_cpp_engine,
    available_classes, class_semantics, direct_child_class, engine_tag, rule_position)

_W: dict[str, Any] = {}
K_MAX = 3          # 每回合最多几个 op（与 pin+flat 的组大小同量级）


# ─── 1. 带 used_tower 过滤的可用集 / 解码 ─────────────────────────────────
def avail_excluding(state, player: int, macro: Sequence[int], used_towers: set[int],
                    ) -> list[tuple[int, int]]:
    """`available_classes` 的**加强版**：升级/降级类还要求"存在一座本回合没动过的己方塔"。

    ⚠️ 引擎不替我们记 used_tower（见模块 docstring）⇒ 这里自己过滤。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    out: list[tuple[int, int]] = []
    for mid, cls in available_classes(state, player, macro=macro):
        cls = int(cls)
        if cls in TUPGRADE_CLASSES or cls == DOWNGRADE_CLS:
            ok = False
            for t in state.towers_of(int(player)):
                if int(t.tower_id) in used_towers:
                    continue
                if cls == DOWNGRADE_CLS:
                    op = Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))
                else:
                    child = direct_child_class(t.tower_type, cls)
                    if child is None:
                        continue
                    op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))
                if state.can_apply_operation(int(player), op):
                    ok = True
                    break
            if not ok:
                continue
        out.append((int(mid), cls))
    return out


def decode_excluding(state, player: int, cls: int, used_towers: set[int]):
    """`decode_action` 的加强版：升级/降级**跳过本回合用过的塔**。返回 `(op, tower_id|None)`。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    cls, player = int(cls), int(player)
    if cls in (TUPGRADE_CLASSES + (DOWNGRADE_CLS,)):
        for t in state.towers_of(player):
            if int(t.tower_id) in used_towers:
                continue
            if cls == DOWNGRADE_CLS:
                op = Operation(OperationType.DOWNGRADE_TOWER, int(t.tower_id))
            else:
                child = direct_child_class(t.tower_type, cls)
                if child is None:
                    continue
                op = Operation(OperationType.UPGRADE_TOWER, int(t.tower_id), int(child))
            if state.can_apply_operation(player, op):
                return op, int(t.tower_id)
        return None, None
    if cls == BUILD_CLS:      # 建塔不绑塔；用规则位置（与训练同口径）
        pos = rule_position(state, player, cls)
        op = _pos_to_op(pos)
        if op is not None and state.can_apply_operation(player, op):
            return op, None
        for (x, y) in HIGHLAND_CELLS[player]:      # 兜底（s1hp 偶尔给不出可执行点）
            op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
            if state.can_apply_operation(player, op):
                return op, None
        return None, None
    pos = rule_position(state, player, cls)
    op = _pos_to_op(pos)
    if op is None or not state.can_apply_operation(player, op):
        return None, None
    return op, None


def _pos_to_op(pos):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    if pos is None:
        return None
    t, a0, a1 = pos
    if int(t) in (int(OperationType.DOWNGRADE_TOWER), int(OperationType.UPGRADE_GENERATION_SPEED),
                  int(OperationType.UPGRADE_GENERATED_ANT)):
        return Operation(OperationType(int(t)), int(a0))
    return Operation(OperationType(int(t)), int(a0), int(a1))


def _sample_cls(policy, state, player: int, feat, macro, av, *, gen) -> int:
    """按策略分布采一个类（mask 在 softmax 之前；只在 `av` 里采）。"""
    obs = feat.encode_observation(state, player, np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for mid, _c in av:
        mask[int(mid)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    mid = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
    return int(macro[mid])


def _unaffordable_structural(state, player: int, used_towers: set[int],
                             already: set[int]) -> int:
    """停止点上"**结构上能做、但买不起**"的类数（区分"没钱"与"没得做"）。"""
    from SDK.utils.constants import (HIGHLAND_CELLS, SUPER_WEAPON_STATS, SuperWeaponType,
                                     TowerType)
    try:
        coins = int(state.coins[int(player)])
        n = 0
        if BUILD_CLS not in already:                       # 建塔：有空格但钱不够
            if coins < int(state.build_tower_cost(state.tower_count(int(player)))):
                if any(True for _ in HIGHLAND_CELLS[int(player)]):
                    n += 1
        for cls in SUPER_WEAPON_CLASSES:                   # 超武：cd 好但钱不够
            if cls in already:
                continue
            sw = SuperWeaponType(cls - 16)
            if (int(state.weapon_cooldowns[int(player), sw]) == 0
                    and coins < int(SUPER_WEAPON_STATS[sw].cost)):
                n += 1
        for cls in TUPGRADE_CLASSES:                       # 升级：有直接子类型但钱不够
            if cls in already:
                continue
            for t in state.towers_of(int(player)):
                if int(t.tower_id) in used_towers:
                    continue
                child = direct_child_class(t.tower_type, cls)
                if child is None:
                    continue
                if coins < int(state.upgrade_tower_cost(TowerType(int(child)))):
                    n += 1
                    break
        return n
    except Exception:                                       # noqa: BLE001 —— 诊断失败不影响主读数
        return -1


# ─── 2. 一局：多 op 缺口探针 ───────────────────────────────────────────────
def probe_one(job: tuple[int, int, int, str]) -> dict[str, Any]:
    seed, ppo_seat, max_rounds, pos_source = job
    from rv4_pkg.ai import AI as Rv4AI

    policy, feat, macro = _W["policy"], _W["feat"], _W["macro"]
    Rv4AI.log = staticmethod(lambda *a, **k: None)
    state = make_facade(int(seed), what=f"probe seed={seed}")
    assert_cpp_engine(state, what="probe")
    rv4 = Rv4AI(seed=int(seed))
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))
    st = {"turns": 0, "ops_actual": 0, "ops_greedy3": 0, "rv4_ops": 0, "rv4_turns": 0,
          "first_op_hold": 0, "has_remaining_after1": 0, "turns_remaining_has_build": 0,
          "stop_unaffordable": 0, "stop_counts": collections.Counter(),
          "remain_hist": collections.Counter(), "remain_n": collections.Counter(),
          "max_ops": collections.Counter(), "t1": 0.0}
    t0 = time.perf_counter()
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if player != ppo_seat:
                ops = list(rv4.choose_operations(state, player))
                state.apply_operation_list(int(player), ops)
                st["rv4_ops"] += len(ops)
                st["rv4_turns"] += 1
                continue
            # ── PPO 侧：一回合内最多 K_MAX 个 op ──
            used: set[int] = set()
            done: set[int] = set()
            n_ops = 0
            first = True
            while n_ops < K_MAX:
                av = avail_excluding(state, player, macro, used)
                if not av:
                    break
                cls = _sample_cls(policy, state, player, feat, macro, av, gen=gen)
                if first:
                    first = False
                    if cls == HOLD_CLS:
                        st["first_op_hold"] += 1
                        break
                elif cls == HOLD_CLS:          # 第 2+ 个 op：HOLD = 不再做
                    break
                op, tid = decode_excluding(state, player, cls, used)
                if op is None:                 # 采样到的类此刻解不出（理论不该发生）
                    break
                state.apply_operation_list(int(player), [op])
                n_ops += 1
                done.add(int(cls))
                if tid is not None:
                    used.add(int(tid))
                if first:
                    first = False
                st["ops_actual"] += 1
                st["ops_greedy3"] += 1
                if n_ops == 1:                 # 记录"已有 1 个 op 之后"的剩余缺口
                    av2 = avail_excluding(state, player, macro, used)
                    rem = [(m, c) for (m, c) in av2 if int(c) != HOLD_CLS]
                    st["t1"] += time.perf_counter() - t0
                    if rem:
                        st["has_remaining_after1"] += 1
                        for _m, c in rem:
                            st["remain_hist"][int(c)] += 1
                        st["remain_n"][len(rem)] += 1
                        if any(int(c) == BUILD_CLS for _m, c in rem):
                            st["turns_remaining_has_build"] += 1
            # 停止点：剩余合法 op 数（不含 HOLD）与被金币阻塞的类数
            av_stop = [c for _m, c in avail_excluding(state, player, macro, used)
                       if int(c) != HOLD_CLS]
            st["stop_counts"][len(av_stop)] += 1
            if n_ops < K_MAX:
                u = _unaffordable_structural(state, player, used, done)
                if u > 0:
                    st["stop_unaffordable"] += 1
            st["max_ops"][n_ops] += 1
            # 联合分布 (实际 op 数, 停止点剩余合法 op 数) ⇒ 才能精确算"贪心补齐到 K"的 op 数
            st.setdefault("joint", collections.Counter())[(int(n_ops), len(av_stop))] += 1
            st["turns"] += 1
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    flat = {}
    for k, v in st.items():
        if isinstance(v, collections.Counter):        # 计数器 ⇒ 字符串键（JSON 不接受 tuple 键）
            flat[k] = {(",".join(str(x) for x in kk) if isinstance(kk, tuple) else str(kk)): vv
                       for kk, vv in v.items()}
        else:
            flat[k] = v
    return {"seed": int(seed), "ppo_seat": int(ppo_seat), "hp": hp,
            "hp_ppo": hp[int(ppo_seat)], "hp_rv4": hp[1 - int(ppo_seat)],
            "winner": (None if state.winner is None else int(state.winner)),
            "rounds": int(state.round_index), "engine": engine_tag(state),
            "wall_s": time.perf_counter() - t0, **flat}


def _worker_init(spec: dict, state_dict: dict, pos_source: str) -> None:
    import os

    os.environ[POS_SOURCE_ENV] = str(pos_source)      # ⚠️ worker 里也要设（s1hp/catalog）
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy

    pol = build_policy(spec, state_dict, seed=0)
    pol.eval()
    pol.device = torch.device("cpu")
    _W.update({"policy": pol, "feat": default_feat(),
               "macro": tuple(int(c) for c in spec["macro"])})


# ─── 3. 汇总 ───────────────────────────────────────────────────────────────
def summarize(res: list[dict]) -> dict[str, Any]:
    S = lambda k: sum(int(r.get(k, 0)) for r in res)          # noqa: E731
    turns = max(S("turns"), 1)
    rem = collections.Counter()
    rn = collections.Counter()
    for r in res:
        for k, v in (r.get("remain_hist") or {}).items():
            rem[int(k)] += int(v)
        for k, v in (r.get("remain_n") or {}).items():
            rn[int(k)] += int(v)
    stopc = collections.Counter()
    mx = collections.Counter()
    for r in res:
        for k, v in (r.get("stop_counts") or {}).items():
            stopc[int(k)] += int(v)
        for k, v in (r.get("max_ops") or {}).items():
            mx[int(k)] += int(v)
    n1 = max(S("ops_actual"), 1)
    out = {
        "games": len(res), "turns": S("turns"), "ops_actual": S("ops_actual"),
        "ops_per_turn": S("ops_actual") / turns,
        "ops_greedy3_per_turn": S("ops_greedy3") / turns,
        "rv4_ops_per_turn": S("rv4_ops") / max(S("rv4_turns"), 1),
        "first_op_hold_pct": 100.0 * S("first_op_hold") / turns,
        "p_has_remaining_given_1op": S("has_remaining_after1") / n1,
        "p_remaining_has_build_given_1op": S("turns_remaining_has_build") / n1,
        "stop_unaffordable_pct": 100.0 * S("stop_unaffordable") / turns,
        "remain_hist": {class_semantics(k): v for k, v in rem.most_common()},
        "remain_n_hist": dict(sorted(rn.items())),
        "stop_remaining_hist": dict(sorted(stopc.items())),
        "ops_per_turn_hist": dict(sorted(mx.items())),
        "wins": sum(1 for r in res if r["winner"] == r["ppo_seat"]),
    }
    out["remain_build_share"] = (rem.get(BUILD_CLS, 0) / max(sum(rem.values()), 1))
    # 精确的"贪心补齐到 K"上界：每回合 `min(K, 实际 op + 停止点剩余合法 op)`
    joint: collections.Counter = collections.Counter()
    for r in res:
        for k, v in (r.get("joint") or {}).items():
            a, b = (int(x) for x in str(k).strip("()").split(","))
            joint[(a, b)] += int(v)
    fill = sum(min(K_MAX, a + b) * c for (a, b), c in joint.items()) / max(turns, 1)
    out["ops_fill_to_K_per_turn"] = fill
    out["joint"] = {f"{a},{b}": c for (a, b), c in sorted(joint.items())}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="动作组缺口探针（只读；每回合最多 3 个 op）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=6, help="seed 数（每 seed 两局 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--workers", type=int, default=4, help="≤4（长跑占着 8 个 worker）")
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--pos-source", default="s1hp", choices=("catalog", "s1hp"))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import policy_spec
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, meta = load_ckpt(args.ckpt, device="cpu")
    spec = policy_spec(pol)
    spec["device"] = "cpu"
    sd = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
    print(f"[gap] ckpt={args.ckpt}（iter {meta.get('iter')}, arch {meta.get('arch')}, "
          f"γ {meta.get('gamma')}）；POS_SOURCE={args.pos_source}；"
          f"{args.games} seed × 2 座位 = {2 * args.games} 局；workers={args.workers}；K={K_MAX}",
          flush=True)
    jobs = [(int(args.seed0) + i, seat, int(args.max_rounds), str(args.pos_source))
            for i in range(int(args.games)) for seat in (0, 1)]
    t0 = time.perf_counter()
    import multiprocessing as mp
    if int(args.workers) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(args.workers), initializer=_worker_init,
                      initargs=(spec, sd, str(args.pos_source))) as pool:
            res = pool.map(probe_one, jobs)
    else:
        _worker_init(spec, sd, str(args.pos_source))
        res = [probe_one(j) for j in jobs]
    wall = time.perf_counter() - t0
    s = summarize(res)
    print(f"\n[gap] {s['games']} 局 / {wall:.1f}s（{wall / max(s['games'], 1):.1f}s/局）；"
          f"PPO 侧 {s['turns']} 个回合、{s['ops_actual']} 个 op；"
          f"engine {sorted({r['engine'] for r in res})}；PPO 胜 {s['wins']}/{s['games']}", flush=True)
    print(f"[gap] **每回合实际 op 数 = {s['ops_per_turn']:.3f}**；"
          f"**贪心补齐到 {K_MAX} 的上界 = {s['ops_fill_to_K_per_turn']:.3f}**；"
          f"**rv4 = {s['rv4_ops_per_turn']:.3f} op/回合**", flush=True)
    print(f"[gap] 第 1 个 op 就是 HOLD 的回合占比 = {s['first_op_hold_pct']:.1f}%", flush=True)
    print(f"[gap] **P(还有合法 op | 已完成 1 个) = {100 * s['p_has_remaining_given_1op']:.1f}%"
          f"**；其中**剩余里有建塔 = {100 * s['p_remaining_has_build_given_1op']:.1f}%**", flush=True)
    print(f"[gap] 剩余 op 的类分布（按次数）: {s['remain_hist']}", flush=True)
    print(f"[gap] 剩余 op 个数分布: {s['remain_n_hist']}；停止点剩余分布: "
          f"{s['stop_remaining_hist']}", flush=True)
    print(f"[gap] 每回合 op 数分布: {s['ops_per_turn_hist']}", flush=True)
    print(f"[gap] 停止点『结构上可做但买不起』的回合占比 = {s['stop_unaffordable_pct']:.1f}%"
          f"（区分『没钱』与『没得做』）", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"summary": s, "games": res},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[gap] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
