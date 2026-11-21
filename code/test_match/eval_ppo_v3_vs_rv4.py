"""PPO v3 · **vs rule_v4 评估器（进程内，C++ facade）** —— 设计 §8 的主判据。

为什么不用 `match_via_sdk.py`：那个入口把 AI 当**外部进程**（stdio 行协议），要额外实现
"状态文本 → 我们状态"的解析；而 `rv4_pkg.ai.AI` 是 `BaseAgent`，**可以直接在同一个
`GameStateFacade` 上进程内驱动** ⇒ 省掉协议层、也省掉一类"协议 bug 导致的假读数"。

## 口径（与训练严格同口径）

| 项 | 口径 |
|---|---|
| 引擎 | `GameStateFacade`（C++，`assert_cpp_engine` 每局/每回合过） |
| PPO 侧 | `encode_observation` → 24 类 logits → **mask 后 argmax**（确定性）→ `step_decision`（规则位置 + B3 守卫） |
| 对手 | `rv4_pkg.ai.AI`（亚军 rule_v4），`choose_operations(state, player)` |
| 座位 | **paired**：每个 seed 打两局，PPO 分别在座位 0 / 1（消座位偏差） |
| 判据 | 胜率 + Wilson 95%CI、Δhp = hp(PPO) − hp(rv4) 的配对均值 |

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/eval_ppo_v3_vs_rv4.py --ckpt training_history/ppo_v3_m2a_5x64/iter0005.pt \
    --games 8 --workers 8                      # 8 个 seed x 2 座位 = 16 局
```

⚠️ **成本**：`rule_v4` 每个决策 ~155-170 ms（`catalog.build` + 候选打分）⇒ 一局 ~40-60 s
⇒ **8 seed（16 局）/ 8 workers ≈ 2-3 min**；64 seed（128 局）≈ 20 min。
"""
from __future__ import annotations

import argparse
import math
import os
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
from my_ai.az_intent.ppo_v3_collect import (                               # noqa: E402
    collect_game_policy, default_feat, make_facade, policy_stats_dim)
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    POS_SOURCE_ENV, assert_cpp_engine, available_classes, class_semantics, engine_tag,
    step_decision)

_W: dict[str, Any] = {}


# ─── 1. 一局：PPO（argmax）vs rule_v4 ─────────────────────────────────────
def _ppo_ops(policy, state, player: int, feat, macro, *, gen=None,
             mode: str = "sample", hist: dict | None = None) -> list:
    """PPO 侧的一个决策 ⇒ `[]`（HOLD）或 `[op]`；`hist` 里累计"实际选的类"。

    ⚠️ **`mode="argmax"` 会塌**：本策略是"近均匀 + HOLD 偏置"（探针 `P(HOLD|legal) ≈ 0.55`，
    而在 24 类里任何单类的条件概率都 < 0.5）⇒ argmax 几乎恒选 HOLD（实测 iter5 的 ckpt
    **170/170 全是 HOLD**，而 rv4 趁机把它打到 0 HP）⇒ **评估必须用 `sample`**（= 训练时的
    采样分布），或至少用 `argmax-no-hold`（HOLD 只在它是唯一合法类时才选）。
    """
    av = available_classes(state, player, macro=macro)
    # **M39 早升级**（默认 off ⇒ 逐位不变）：满足条件就**直接返回升级 op**（短路，不经过策略采样）
    try:
        from my_ai.az_intent.ppo_v3_pos import force_upgrade_op as _fuo
        _fop = _fuo(state, int(player))
    except Exception:                                          # noqa: BLE001
        _fop = None
    if _fop is not None:
        if hist is not None:
            hist[-1] = hist.get(-1, 0) + 1                     # -1 = 强制升级（便于统计）
        return [_fop]
    obs = feat.encode_observation(state, player, np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    avail_t = torch.as_tensor(mask).view(1, -1)
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail_t)
    if mode == "sample":
        m_id = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
    elif mode == "argmax-no-hold":
        lp = logp[0].clone()
        hold_slots = [i for i, c in enumerate(macro) if int(c) == 23]
        if len(av) > 1:                     # 只有 HOLD 合法时必须选 HOLD
            for i in hold_slots:
                lp[i] = float("-inf")
        m_id = int(torch.argmax(lp).item())
    else:                                   # argmax（会塌成 HOLD，只留作对照）
        m_id = int(torch.argmax(logp[0]).item())
    cls = int(macro[m_id])
    if hist is not None:
        hist[cls] = hist.get(cls, 0) + 1
    op, _snap = step_decision(state, player, cls, av=av, macro=macro)   # B3 守卫 + 规则位置
    return [] if op is None else [op]


def play_one(job: tuple[int, int, int, str]) -> dict[str, Any]:
    """`(seed, ppo_seat, max_rounds, mode)` ⇒ 一局结果（worker 里跑）。"""
    seed, ppo_seat, max_rounds, mode = job
    from rv4_pkg.ai import AI as Rv4AI

    policy, feat, macro = _W["policy"], _W["feat"], _W["macro"]
    Rv4AI.log = staticmethod(lambda *a, **k: None)      # 关掉它写 135 MB 的 ai_decisions.log
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"eval seed={seed}")
    assert_cpp_engine(state, what="eval")
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))
    hist: dict[str, int] = {}
    t0 = time.perf_counter()
    n_dec = 0
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if player == ppo_seat:
                ops = _ppo_ops(policy, state, player, feat, macro, gen=gen, mode=str(mode),
                               hist=hist)
            else:
                ops = list(rv4.choose_operations(state, player))
            state.apply_operation_list(int(player), ops)
            n_dec += 1
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    return {"seed": int(seed), "ppo_seat": int(ppo_seat),
            "hp": hp, "hp_ppo": hp[int(ppo_seat)], "hp_rv4": hp[1 - int(ppo_seat)],
            "winner": (None if state.winner is None else int(state.winner)),
            "terminal": bool(state.terminal), "rounds": int(state.round_index),
            "decisions": n_dec, "wall_s": time.perf_counter() - t0,
            "engine": engine_tag(state), "ppo_hist": {str(k): v for k, v in hist.items()}}


def _catalog_pos_fn(state, player: int, cls: int):
    from my_ai.az_intent.stage2_score import _catalog_pos

    return _catalog_pos(state, int(player), int(cls))


def _pos_random(state, player: int, cls: int):
    """**随机合法位置**（真零假设臂）：在该类的**官方候选**里均匀抽一个（可复现）。

    候选来自 `ppo_v3_pos._bundles_for_class`（建塔 = 合法格、升级/降级 = 合法塔、超武 = 合法格）
    ⇒ 与 catalog 臂**同一候选集**，只是不按分数挑。
    随机源 = `sha`-式定值 `f"{seed}:{round}:{player}:{cls}"` ⇒ **同 seed 的对局逐位可复现**，
    且两个臂在同一状态上看到的是同一批候选（便于配对比较）。
    """
    import random as _random

    from my_ai.az_intent import ppo_v3_pos as P

    try:
        bundles = P._bundles_for_class(state, int(player), int(cls))
    except Exception:                                    # noqa: BLE001
        return P._pos_legal_fallback(state, int(player), int(cls))
    ops = []
    seen = set()
    for b in bundles:
        if not b.operations:
            continue
        op = b.operations[0]
        if P._op_class(op) != int(cls):
            continue
        key = (int(op.op_type), int(op.arg0), int(op.arg1))
        if key in seen:
            continue
        seen.add(key)
        ops.append(op)
    if not ops:
        return P._pos_legal_fallback(state, int(player), int(cls))
    seed = os.environ.get("AZAI_PPO_V3_POS_RANDOM_SEED", "20261120")
    rng = _random.Random(f"{seed}|{int(getattr(state, 'round_index', 0))}|{int(player)}|{int(cls)}")
    return P._op_to_pos(rng.choice(ops))


POS_ALL_ENV = "AZAI_PPO_V3_POS_SOURCE"
POS_BUILD_ENV = "AZAI_PPO_V3_POS_SOURCE_BUILD"
POS_LIGHT_ENV = "AZAI_PPO_V3_POS_SOURCE_LIGHT"


def _install_pos_fns() -> dict:
    """把 `AZAI_PPO_V3_POS_SOURCE` / `AZAI_PPO_V3_POS_SOURCE_LIGHT` 落成按类的位置层。

    | env | 值 | 作用 |
    |---|---|---|
    | `AZAI_PPO_V3_POS_SOURCE` | `catalog`/`s1hp`（默认路径） | **不装任何 `POS_FN`** ⇒ 与改动前逐位相同 |
    | `AZAI_PPO_V3_POS_SOURCE` | **`random`** | 类 0..20 全部改随机合法位置（真零假设臂） |
    | `AZAI_PPO_V3_POS_SOURCE_LIGHT` | `follow`（默认）/`catalog`/`s1hp`/`random` | **只**覆盖闪电（类 17） |

    ⚠️ 必须在**每个 worker 里**调用（`spawn` 的子进程重新 import ⇒ 父进程装的不算）。
    返回实际生效的配置（供日志/JSON）。
    """
    from my_ai.az_intent import ppo_v3_pos as P

    all_src = str(os.environ.get(POS_ALL_ENV, "s1hp")).strip().lower()
    build_src = str(os.environ.get(POS_BUILD_ENV, "follow")).strip().lower()
    light_src = str(os.environ.get(POS_LIGHT_ENV, "follow")).strip().lower()
    fns = {"catalog": _catalog_pos_fn, "random": _pos_random}
    act = {"all": all_src, "build": build_src, "light": light_src, "installed": []}

    def _one(src: str, cls: int):
        if src == "s1hp":
            return P._pos_build if int(cls) == 0 else P._pos_lightning
        return fns[src]

    if all_src == "random":
        # 注意：`pos_source()` 只认 s1hp/catalog ⇒ 这里把 env 改回 catalog（POS_FN 优先，
        #   行为由 POS_FN 决定），避免它在 `rule_position` 里 raise。
        os.environ[POS_SOURCE_ENV] = "catalog"
        for cls in range(0, 21):
            P.POS_FN[cls] = _pos_random
            act["installed"].append(cls)
    elif all_src not in ("s1hp", "catalog"):
        raise SystemExit(f"[eval] !! {POS_ALL_ENV}={all_src!r}（catalog|s1hp|random）")
    if build_src != "follow":
        if build_src not in ("catalog", "s1hp", "random"):
            raise SystemExit(f"[eval] !! {POS_BUILD_ENV}={build_src!r}"
                             f"（follow|catalog|s1hp|random）")
        P.POS_FN[0] = _one(build_src, 0)
        act["installed"].append(0)
    if light_src != "follow":
        if light_src not in ("catalog", "s1hp", "random"):
            raise SystemExit(f"[eval] !! {POS_LIGHT_ENV}={light_src!r}"
                             f"（follow|catalog|s1hp|random）")
        P.POS_FN[17] = _one(light_src, 17)
        act["installed"].append(17)
    return act


def _worker_init(spec: dict, state_dict: dict) -> None:
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy

    act = _install_pos_fns()
    if act["installed"]:
        _W["pos_act"] = act
    pol = build_policy(spec, state_dict, seed=0)
    pol.eval()
    pol.device = torch.device("cpu")
    _W.update({"policy": pol, "feat": default_feat(),
               "macro": tuple(int(c) for c in spec["macro"])})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 vs rule_v4（进程内、C++ facade、paired）")
    ap.add_argument("--ckpt", default="", help="ppo_v3_ckpt（iterXXXX.pt）；`--warm-head` 时可省")
    ap.add_argument("--warm-head", action="store_true", help="用热启动后的初始头当被测策略")
    ap.add_argument("--base-ckpt", default=str(_REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"))
    ap.add_argument("--games", type=int, default=8, help="seed 个数（每 seed 打两局 ⇒ 2×games）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--policy-mode", default="sample",
                    choices=("sample", "argmax-no-hold", "argmax"),
                    help="部署规则：sample = 按策略分布采（与训练同口径，**推荐**）；"
                         "argmax 会塌成恒 HOLD（实测）")
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"),
                    help="位置来源：catalog = 官方启发式（与训练同口径，默认）；"
                         "s1hp = 决策时现算 Δhp（单次静默 rollout，慢但位置更好）")
    ap.add_argument("--json", default="", help="结果写 JSON")
    ap.add_argument("--pos-all", default="", choices=("", "catalog", "s1hp", "random"),
                    help="**覆盖** `--pos-source`：`random` = 所有类都用随机合法位置（真零假设臂）")
    ap.add_argument("--pos-light", default="", choices=("", "follow", "catalog", "s1hp", "random"),
                    help="**只**控制闪电（类 17）的位置层；空 = 跟随 `--pos-all/--pos-source`")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    # `--pos-source catalog`（默认，与训练同口径）| `s1hp`（决策时现算 Δhp，单次静默 rollout）
    #   2026-11-18：原来硬编码 "catalog"，做"位置来源"消融时必须能切 ⇒ 改成读参数。
    #   2026-11-20（M25）：`--pos-all` 可再覆盖成 `random`（真零假设臂）；`--pos-light` 单独控制
    #   闪电（类 17）。两者都写进同名 env，由 `_worker_init → _install_pos_fns` 落成按类 POS_FN。
    os.environ[POS_SOURCE_ENV] = str(args.pos_all or args.pos_source)
    if args.pos_light:
        os.environ[POS_LIGHT_ENV] = str(args.pos_light)
    if args.pos_all:
        print(f"[eval] 位置层 = {args.pos_all}（覆盖 --pos-source）；闪电 = "
              f"{args.pos_light or 'follow'}；随机种子 "
              f"{os.environ.get('AZAI_PPO_V3_POS_RANDOM_SEED') or '20261120(默认)'}", flush=True)
    if args.pos_source != "catalog" or args.pos_all:
        print(f"[eval] ⚠️ POS_SOURCE={args.pos_all or args.pos_source}"
              f"（非训练同口径；位置层会显著变慢）", flush=True)
    torch.set_num_threads(1)                         # 本进程只做 IO/汇总；worker 里也单线程

    # ① 被测策略
    from my_ai.az_intent.ppo_v3_collect import build_policy, policy_spec
    if args.warm_head:
        from my_ai.az_intent.ppo_v3_warm import warm_start_class_head
        from my_ai.az_intent.ppo_v3 import Policy
        import json as _json
        pol = Policy(ckpt_path=args.base_ckpt, warm_start=True, head_stats=True, seed=0)
        blob = _json.loads((_REPO_ROOT / "training_history" / "collect_v3_full"
                            / "class_counts_op.json").read_text(encoding="utf-8"))
        warm_start_class_head(pol, counts=np.asarray(blob["counts"]))
        pol.eval()
        spec = policy_spec(pol, ckpt_path=args.base_ckpt)
        state_dict = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        tag = "warm-head"
    else:
        from my_ai.az_intent.ppo_v3_train import load_ckpt
        pol, meta = load_ckpt(args.ckpt, device="cpu")
        spec = policy_spec(pol, ckpt_path=args.base_ckpt)
        state_dict = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        tag = f"{Path(args.ckpt).name}（scope={meta.get('train_scope')}, λ={meta.get('aux_lambda')}, "
        tag += f"iter={meta.get('iter')}）"
    spec["device"] = "cpu"
    print(f"[eval] 被测 = {tag}；POS_SOURCE=catalog；paired：{args.games} seed × 2 座位 "
          f"= {2 * args.games} 局；workers={args.workers}", flush=True)

    jobs = [(int(args.seed0) + i, seat, int(args.max_rounds), str(args.policy_mode))
            for i in range(int(args.games)) for seat in (0, 1)]
    t0 = time.perf_counter()
    import multiprocessing as mp
    if int(args.workers) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(args.workers), initializer=_worker_init,
                      initargs=(spec, state_dict)) as pool:
            res = pool.map(play_one, jobs)
    else:
        _worker_init(spec, state_dict)
        res = [play_one(j) for j in jobs]
    wall = time.perf_counter() - t0

    n = len(res)
    wins = sum(1 for r in res if r["winner"] == r["ppo_seat"])
    losses = sum(1 for r in res if r["winner"] is not None and r["winner"] != r["ppo_seat"])
    draws = n - wins - losses
    lo, hi = wilson(wins, n)
    dhp = np.asarray([r["hp_ppo"] - r["hp_rv4"] for r in res], dtype=np.float64)
    print(f"\n[eval] {n} 局 / {wall:.1f}s（{wall / max(n, 1):.1f}s/局；"
          f"engine {sorted({r['engine'] for r in res})}；"
          f"terminated {sum(1 for r in res if r['terminal'])}/{n}）", flush=True)
    print(f"[eval] **胜率 {wins}/{n} = {100.0 * wins / n:.1f}%**"
          f"（Wilson 95%CI {100 * lo:.1f}%–{100 * hi:.1f}%）；"
          f"负 {losses}、平 {draws * 0 + (n - wins - losses)}", flush=True)
    print(f"[eval] Δhp(PPO−rv4) = {dhp.mean():+.2f} ± {dhp.std(ddof=1) / math.sqrt(n):.2f}(se)；"
          f"hp_ppo 均值 {np.mean([r['hp_ppo'] for r in res]):.1f} / "
          f"hp_rv4 均值 {np.mean([r['hp_rv4'] for r in res]):.1f}", flush=True)
    for seat in (0, 1):
        sub = [r for r in res if r["ppo_seat"] == seat]
        w = sum(1 for r in sub if r["winner"] == seat)
        d = np.asarray([r["hp_ppo"] - r["hp_rv4"] for r in sub], dtype=np.float64)
        print(f"[eval]   PPO 在座位 {seat}：{w}/{len(sub)} = {100.0 * w / max(len(sub), 1):.1f}%，"
              f"Δhp {d.mean():+.2f}", flush=True)
    print(f"[eval] 每局：rounds {min(r['rounds'] for r in res)}-{max(r['rounds'] for r in res)}；"
          f"决策 {min(r['decisions'] for r in res)}-{max(r['decisions'] for r in res)}；"
          f"{min(r['wall_s'] for r in res):.1f}-{max(r['wall_s'] for r in res):.1f}s/局", flush=True)
    # PPO 侧**实际**选的类分布（评估的意义全靠它：若 HOLD≈100%，胜率读的是"挨打能力"）
    agg: dict[int, int] = {}
    for r in res:
        for k, v in r["ppo_hist"].items():
            agg[int(k)] = agg.get(int(k), 0) + int(v)
    tot = max(sum(agg.values()), 1)
    top = sorted(agg.items(), key=lambda kv: -kv[1])[:8]
    print(f"[eval] PPO 侧实际出招 {tot} 次（{args.policy_mode}）："
          + " ".join(f"{k}:{class_semantics(k)}={v}({100 * v / tot:.1f}%)" for k, v in top),
          flush=True)
    if args.json:
        import json
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"tag": tag, "policy": args.ckpt, "games": n, "wins": wins, "losses": losses,
             "draws": n - wins - losses, "winrate": wins / n, "wilson": [lo, hi],
             "dhp_mean": float(dhp.mean()), "dhp_se": float(dhp.std(ddof=1) / math.sqrt(n)),
             "wall_s": wall, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[eval] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
