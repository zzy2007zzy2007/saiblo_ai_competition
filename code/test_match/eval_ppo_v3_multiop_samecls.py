"""**同类多动作（执行层组选）评测** —— 策略仍只决定 1 个类，执行时对**同一个类**重复做 K 个 op。

## 这是什么（以及不是什么）

* **策略没变**：每个决策仍然只采样**一次**类 `c`（与 `eval_ppo_v3_vs_rv4.py --policy-mode sample` 完全一致）；
* **只改执行层**：若 `c` ∈ 多动作类 `{BUILD(0), DOWNGRADE(16), UPGRADE(1..15)}`，就在**同一个类**上
  重复 K 次（位置由 `--pos-source` 的位置层选，且**排除本回合已用过的塔/格**）；不可行/买不起就停；
* **其它类**（闪电/EMP/偏转/闪避/基地升级）本来就受冷却限制 ⇒ 只做 1 个；
* `--k 1` ⇒ **必须复现现役基线**（这是本脚本的自检；对不上就是脚本写错了）。

## 为什么"位置必须排除已用塔/格"

引擎的"同一塔每回合只能用一次"是按**单次 `apply_operation_list`** 判的；我们一次 op 一次调用 ⇒
第二次调用时引擎**不记得**前面动过哪座塔。所以复用 `ppo_v3_multiop.avail_excluding/decode_excluding`
（同回合 `used_tower` 自己维护）。

## 口径警告（判读时别读错方向）

这是**执行层**偏移：策略是按"单 op/回合"的动力学训出来的 ⇒ **训练/推理口径不一致**。
所以结果只能解释为"**这个执行层偏移的净效应**"，**不能**直接下"多动作有用/没用"的结论。
若 K=2 明显更好 ⇒ 下一步才是把多动作**训进去**（复合动作类 / multiop MDP）。

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/eval_ppo_v3_multiop_samecls.py --ckpt training_history/ppo_v3_m5_long/iter0200.pt \
   --k 1 --games 32 --workers 8 --pos-source s1hp --seed0 7000000 --json match_results/m6_k1.json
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

from my_ai.az_intent.ppo_v3 import masked_log_softmax                       # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade        # noqa: E402
from my_ai.az_intent.ppo_v3_multiop import decode_excluding                 # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, POS_SOURCE_ENV, TUPGRADE_CLASSES,
    assert_cpp_engine, available_classes, class_semantics, engine_tag, step_decision)

_W: dict[str, Any] = {}
MULTI_CLASSES = frozenset({BUILD_CLS, DOWNGRADE_CLS, *TUPGRADE_CLASSES})


def _sample_cls(policy, state, player: int, feat, macro, *, gen) -> tuple[int, list]:
    """**只采样一次**（与现役 eval 逐位同分布）：返回 `(cls, available_classes)`。"""
    av = available_classes(state, player, macro=macro)
    obs = feat.encode_observation(state, player, np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    m_id = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
    return int(macro[m_id]), av


def _ppo_turn(policy, state, player: int, feat, macro, *, gen, k: int,
              only_classes: frozenset[int] | None, hist: dict, st: dict) -> list:
    """一个回合 ⇒ **依次 apply 并返回** op 列表（长度 ≤ K；`k=1` 时与原 eval 逐位等价）。

    ⚠️ **必须逐个 apply**：第 2 个 op 的解码要看"第 1 个 op 已经落下"之后的状态（格子被占、钱变少、
    塔已被用过）。`k=1` 时就是原 eval 的 `step_decision` + apply 序列，逐位相同。
    """
    cls, av = _sample_cls(policy, state, player, feat, macro, gen=gen)
    hist[cls] = hist.get(cls, 0) + 1
    st["turns"] += 1
    op1, _snap = step_decision(state, player, cls, av=av, macro=macro)   # B3 守卫 + 位置层
    if op1 is None:                                        # HOLD 或解不出
        st["hold_turns"] += 1
        st["stop_reason"]["hold" if cls == HOLD_CLS else "undecodable"] += 1
        st["builds_per_turn"][0] += 1
        st["ops_per_turn"][0] += 1
        return []
    ops = [op1]
    state.apply_operation_list(int(player), [op1])
    st["ops_by_cls"][cls] += 1
    used: set[int] = set()
    if cls in MULTI_CLASSES and cls != BUILD_CLS:
        used.add(int(op1.arg0))                            # 升级/降级：记下用过的那座塔
    allow = (int(k) if (only_classes is None or cls in only_classes) else 1)
    n_build_this_turn = 1 if int(op1.op_type) == 11 else 0
    while len(ops) < allow:
        nxt, tid2 = decode_excluding(state, player, cls, used)
        if nxt is None:                                    # 解不出（格子没了 / 买不起 / 塔用完了）
            st["stopped_early"] += 1
            st["early_by_cls"][cls] += 1
            st["stop_reason"]["infeasible"] += 1
            break
        try:
            state.apply_operation_list(int(player), [nxt])
        except Exception:                                  # noqa: BLE001 —— 实战里绝不该发生
            st["stop_reason"]["apply_error"] += 1
            break
        ops.append(nxt)
        st["ops_by_cls"][cls] += 1
        if tid2 is not None:
            used.add(int(tid2))
        if int(nxt.op_type) == 11:
            n_build_this_turn += 1
    else:
        st["stop_reason"]["k" if allow > 1 else "single"] += 1
    st["builds_per_turn"][n_build_this_turn] += 1
    st["ops_per_turn"][len(ops)] += 1
    return ops


def play_one(job: tuple[int, int, int, int, str, str]) -> dict[str, Any]:
    seed, ppo_seat, max_rounds, k, only, pos_source = job
    from rv4_pkg.ai import AI as Rv4AI

    policy, feat, macro = _W["policy"], _W["feat"], _W["macro"]
    only_classes = (None if only == "all" else frozenset(int(c) for c in only.split(",")))
    Rv4AI.log = staticmethod(lambda *a, **kk: None)
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"m6 seed={seed}")
    assert_cpp_engine(state, what="m6")
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))
    hist: dict[int, int] = {}
    st: dict[str, Any] = {"turns": 0, "hold_turns": 0, "stopped_early": 0,
                          "ops_by_cls": collections.Counter(),
                          "early_by_cls": collections.Counter(),
                          "stop_reason": collections.Counter(),
                          "builds_per_turn": collections.Counter(),
                          "ops_per_turn": collections.Counter(),
                          "coins": [], "spend": 0}
    t_turn: list[float] = []
    t0 = time.perf_counter()
    n_dec = 0
    tot_ops = 0
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if player == ppo_seat:
                t1 = time.perf_counter()
                coins_before = int(state.coins[int(player)])
                st["coins"].append(coins_before)
                ops = _ppo_turn(policy, state, player, feat, macro, gen=gen, k=int(k),
                                only_classes=only_classes, hist=hist, st=st)
                spent = coins_before - int(state.coins[int(player)])
                st["spend"] += max(spent, 0)
                t_turn.append(time.perf_counter() - t1)
                tot_ops += len(ops)                          # op 已在 `_ppo_turn` 内逐个 apply
            else:
                state.apply_operation_list(int(player), list(rv4.choose_operations(state, player)))
            n_dec += 1
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    turns = max(int(st["turns"]), 1)
    return {"seed": int(seed), "ppo_seat": int(ppo_seat),
            "hp": hp, "hp_ppo": hp[int(ppo_seat)], "hp_rv4": hp[1 - int(ppo_seat)],
            "winner": (None if state.winner is None else int(state.winner)),
            "terminal": bool(state.terminal), "rounds": int(state.round_index),
            "decisions": n_dec, "wall_s": time.perf_counter() - t0,
            "engine": engine_tag(state),
            "ppo_hist": {str(c): v for c, v in hist.items()},
            "m6": {"k": int(k), "only": str(only), "pos_source": str(pos_source),
                   "turns": int(st["turns"]),
                   "ops": int(tot_ops),
                   "ops_per_turn": tot_ops / turns,
                   "hold_turn_pct": 100.0 * st["hold_turns"] / turns,
                   "stopped_early_pct": 100.0 * st["stopped_early"] / turns,
                   "ops_by_cls": {str(c): v for c, v in st["ops_by_cls"].items()},
                   "early_by_cls": {str(c): v for c, v in st["early_by_cls"].items()},
                   "stop_reason": dict(st["stop_reason"]),
                   "builds_per_turn": {str(x): v for x, v in st["builds_per_turn"].items()},
                   "ops_per_turn_hist": {str(x): v for x, v in st["ops_per_turn"].items()},
                   "coins": [int(x) for x in st["coins"]], "spend": int(st["spend"]),
                   "turn_s_p50": float(np.percentile(t_turn, 50)) if t_turn else 0.0,
                   "turn_s_p95": float(np.percentile(t_turn, 95)) if t_turn else 0.0}}


def _worker_init(spec: dict, state_dict: dict, pos_source: str = "catalog") -> None:
    """worker 初始化。⚠️ **`pos_source` 必须在 `_W` 之后再设一次**：早先的写法是
    `_worker_init_pos` 先设 s1hp、再调 `_worker_init`，而后者用 `_W.get("pos_source") or "catalog"`
    **把 env 覆盖回 catalog** ⇒ 整批对局悄悄用 catalog 位置（实测胜率从 84.4% 掉到 21.9%）。
    """
    import os

    os.environ[POS_SOURCE_ENV] = str(pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy

    pol = build_policy(spec, state_dict, seed=0)
    pol.eval()
    pol.device = torch.device("cpu")
    _W.update({"policy": pol, "feat": default_feat(), "pos_source": str(pos_source),
               "macro": tuple(int(c) for c in spec["macro"])})
    if os.environ[POS_SOURCE_ENV] != str(pos_source):      # 自检：绝不允许被悄悄改掉
        raise RuntimeError(f"POS_SOURCE 被改成 {os.environ[POS_SOURCE_ENV]!r}（应为 {pos_source!r}）")


def _worker_init_pos(spec: dict, state_dict: dict, pos_source: str) -> None:
    """保持与 `mp.Pool(initializer=...)` 的签名一致（真正的设置在 `_worker_init` 里）。"""
    _worker_init(spec, state_dict, pos_source)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="同类多动作（执行层组选）vs rule_v4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base-ckpt", default="", help="（兼容 eval 脚本；无用）")
    ap.add_argument("--k", type=int, default=1, help="同类最多几个 op（1 = 现役基线）")
    ap.add_argument("--only", default="all",
                    help="只对哪些类放开多动作（逗号分隔；`all` = BUILD+DOWNGRADE+UPGRADE；"
                         "`0` = 仅建塔）")
    ap.add_argument("--games", type=int, default=32, help="seed 数（每 seed 两座位 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--workers", type=int, default=8)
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
    tag = (f"{Path(args.ckpt).name}(iter={meta.get('iter')}, arch={meta.get('arch')}) "
           f"K={args.k} only={args.only} pos={args.pos_source}")
    print(f"[m6] 被测 = {tag}；{args.games} seed × 2 座位 = {2 * args.games} 局；"
          f"workers={args.workers}", flush=True)
    jobs = [(int(args.seed0) + i, seat, int(args.max_rounds), int(args.k), str(args.only),
             str(args.pos_source)) for i in range(int(args.games)) for seat in (0, 1)]
    t0 = time.perf_counter()
    import multiprocessing as mp
    if int(args.workers) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(args.workers), initializer=_worker_init_pos,
                      initargs=(spec, sd, str(args.pos_source))) as pool:
            res = pool.map(play_one, jobs)
    else:
        _worker_init_pos(spec, sd, str(args.pos_source))
        res = [play_one(j) for j in jobs]
    wall = time.perf_counter() - t0
    n = len(res)
    wins = sum(1 for r in res if r["winner"] == r["ppo_seat"])
    losses = sum(1 for r in res if r["winner"] is not None and r["winner"] != r["ppo_seat"])
    lo, hi = wilson(wins, n)
    dhp = np.asarray([r["hp_ppo"] - r["hp_rv4"] for r in res], dtype=np.float64)
    print(f"\n[m6] {n} 局 / {wall:.1f}s（{wall / max(n, 1):.1f}s/局；"
          f"engine {sorted({r['engine'] for r in res})}）", flush=True)
    print(f"[m6] **胜率 {wins}/{n} = {100.0 * wins / n:.1f}%**（Wilson {100 * lo:.1f}–{100 * hi:.1f}%）；"
          f"Δhp {dhp.mean():+.2f} ± {dhp.std(ddof=1) / math.sqrt(n):.2f}(se)", flush=True)
    for seat in (0, 1):
        sub = [r for r in res if r["ppo_seat"] == seat]
        w = sum(1 for r in sub if r["winner"] == seat)
        d = np.asarray([r["hp_ppo"] - r["hp_rv4"] for r in sub], dtype=np.float64)
        print(f"[m6]   座位 {seat}: {w}/{len(sub)} = {100.0 * w / max(len(sub), 1):.1f}%，"
              f"Δhp {d.mean():+.2f}", flush=True)
    m = [r["m6"] for r in res]
    turns = max(sum(x["turns"] for x in m), 1)
    ops = sum(x["ops"] for x in m)
    coins = [c for x in m for c in x["coins"]]
    cls_ops: collections.Counter = collections.Counter()
    for x in m:
        for kk, v in x["ops_by_cls"].items():
            cls_ops[int(kk)] += int(v)
    bpt: collections.Counter = collections.Counter()
    opt: collections.Counter = collections.Counter()
    early: collections.Counter = collections.Counter()
    for x in m:
        for kk, v in x["builds_per_turn"].items():
            bpt[int(kk)] += int(v)
        for kk, v in x["ops_per_turn_hist"].items():
            opt[int(kk)] += int(v)
        for kk, v in x["early_by_cls"].items():
            early[int(kk)] += int(v)
    spend = sum(x["spend"] for x in m)
    print(f"[m6] **每回合 op 数 = {ops / turns:.3f}**（{ops} op / {turns} 回合）；"
          f"每回合 op 数分布 {dict(sorted(opt.items()))}", flush=True)
    print(f"[m6] 每回合建塔数分布 {dict(sorted(bpt.items()))}", flush=True)
    print(f"[m6] 按类的实际 op 次数 "
          + " ".join(f"{class_semantics(k)}={v}" for k, v in cls_ops.most_common(8)), flush=True)
    print(f"[m6] 提前停（本类还有名额但解不出/买不起）= "
          f"{100.0 * sum(x['stopped_early_pct'] for x in m) / 100 / max(len(m), 1):.1f}% 的回合；"
          f"按类 {dict((class_semantics(k), v) for k, v in early.most_common(5))}", flush=True)
    print(f"[m6] HOLD 回合占比 = {np.mean([x['hold_turn_pct'] for x in m]):.1f}%；"
          f"coins p50 {np.percentile(coins, 50) if coins else 0:.0f} / "
          f"p90 {np.percentile(coins, 90) if coins else 0:.0f}；"
          f"每局总花费 {spend / max(len(m), 1):.0f}", flush=True)
    lp = [x["turn_s_p50"] for x in m]
    lq = [x["turn_s_p95"] for x in m]
    print(f"[m6] 单个 PPO 回合耗时 p50 {np.mean(lp) * 1000:.1f} ms / "
          f"p95 {np.mean(lq) * 1000:.1f} ms；每局 wall p50 "
          f"{np.percentile([r['wall_s'] for r in res], 50):.1f}s / "
          f"p95 {np.percentile([r['wall_s'] for r in res], 95):.1f}s", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"tag": tag, "policy": args.ckpt, "k": int(args.k), "only": str(args.only),
             "pos_source": str(args.pos_source), "games": n, "wins": wins, "losses": losses,
             "draws": n - wins - losses, "winrate": wins / n, "wilson": [lo, hi],
             "dhp_mean": float(dhp.mean()), "dhp_se": float(dhp.std(ddof=1) / math.sqrt(n)),
             "wall_s": wall, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m6] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
