"""**M25-prep · 位置评分器离线裁判**：s1hp 的 32 回合 Δhp vs **价值网 V(s′)**，谁选的建塔格**真的更值 HP**？

## 为什么需要它

`s1hp` 的建塔分数 = "落塔后静默推进 32 回合的 Δhp"。M24/M25 的读数说这个分数**大量为 0**
（143 次建塔决策里 **78.3%** 的最高分被多个格共享、**34.3%** 是全区 0）⇒ 位置选择退化成
`max(key=(score, −x, −y))` 的**平局键**（P0 挤 x=4、P1 挤 x=9）。换平局规则只是"在无信息的平局里挑"，
**没解决"分数无信息"**。所以这里直接测"换评分函数"：用 `V(s′)`（落塔后立刻评估，1-ply）当分数。

## 三个臂（同一个真实决策点）

```
op_s1hp    = argmax_{(x,y)} Δhp_{32}(s′)            ← 现状（minx 平局键）
op_catalog = catalog 位置层（官方候选生成器）        ← **阳性对照**
op_value   = argmax_{(x,y)} V(s′)                   ← 被测试的
```

## 裁判（两个，**CRN**：同一 ref_seed）

* **裁判1 = 自对弈**：落 `op` 后双方都用我们的策略（位置层固定 `catalog`，便宜且两档一致）下到终局；
* **裁判2 = vs rv4**：落 `op` 后我们=策略、对手=`rv4_pkg`（**进程内**）下到终局。

截断 = 终局或 **512 回合**（不短截，避免长线布局被误判）。读终局 `Δhp = 我方基地 hp − 对方`。

## ② 阳性对照（**先跑，通不过就停**）

已知事实：位置层 `s1hp` vs `catalog` 对 rv4 = **100% vs 12.5%**（8 局，Δhp +12.12 vs −11.50）
⇒ 效应巨大。**裁判必须测出 `s1hp` 明显优于 `catalog`**；若测不出来 ⇒ 裁判本身失效 ⇒
它的任何结论都不可信，直接报"裁判无效"。

## 判据（预注册，看**分歧子集**）

| 结果 | 结论 |
|---|---|
| `value` 更好 ≥60% **且** `mean Δ(referee) ≥ +3 HP` | **换评分器真值** ⇒ 再做 32 局对局确认 |
| 50-60%、`Δ ∈ [0,+3]` | 小幅收益 ⇒ 视成本决定 |
| `Δ` 跨 0 或为负 | 价值网不如 Δhp ⇒ 关掉这条线，回到平局规则 / M25 |

⚠️ 必须报**分歧率**（两档选择相同的比例）与**两档的平局率**（s1hp vs V）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ② 阳性对照（~15 min）
$P code/test_match/probe_pos_scorer_referee.py --mode posctrl --max-points 20 \
    --json training_history/ppo_v3_m25/pos_referee_posctrl.json
# 主实验（value vs s1hp）
$P code/test_match/probe_pos_scorer_referee.py --mode vnet --max-points 120 \
    --json training_history/ppo_v3_m25/pos_referee_vnet.json
```
⚠️ **单进程串行**（机器上可能有别的活在跑）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BUILD_CLS = 0
MAX_ROUNDS_DEFAULT = 512


# ─── 三个臂：各选一个建塔格 ────────────────────────────────────────────────
def _cells_for_build(state, me: int):
    from my_ai.az_intent import ppo_v3_pos as P

    return P._position_mask(state, int(me))[int(P.BUILD_CLS)]


def _minx_argmax(scores: dict) -> tuple[int, int] | None:
    """与现役 `_pos_build` 同键 `(score, −x, −y)`。"""
    if not scores:
        return None
    k = max(scores.items(), key=lambda kv: (kv[1], -int(kv[0][0]), -int(kv[0][1])))[0]
    return (int(k[0]), int(k[1]))


def _tie_count(scores: dict) -> int:
    if not scores:
        return 0
    bv = max(scores.values())
    return sum(1 for v in scores.values() if v == bv)


def arm_s1hp(state, me: int, horizon: int = 32) -> dict:
    """现状：`score_cells_s1hp`（H=32，prescreen=False）+ `(score,−x,−y)` 平局键。"""
    from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp

    cells = _cells_for_build(state, me)
    t0 = time.perf_counter()
    sc = score_cells_s1hp(state, int(me), cells, horizon=int(horizon),
                          make_op=make_build_op, prescreen=False)
    ms = (time.perf_counter() - t0) * 1000.0
    xy = _minx_argmax(sc)
    return {"xy": xy, "ms": ms, "n_pos": sum(1 for v in sc.values() if v > 0),
            "n_tie": _tie_count(sc), "n_cand": len(sc),
            "max_score": (max(sc.values()) if sc else None)}


def arm_catalog(state, me: int) -> dict:
    """阳性对照：官方 catalog 位置层（~1 ms）。"""
    from my_ai.az_intent.stage2_score import _catalog_pos

    t0 = time.perf_counter()
    pos = _catalog_pos(state, int(me), BUILD_CLS)
    ms = (time.perf_counter() - t0) * 1000.0
    xy = None
    if pos is not None:
        # pos = (op_type, arg0, arg1) ⇒ 建塔是 (11, x, y)
        if int(pos[1]) >= 0 and int(pos[2]) >= 0 and int(pos[1]) < 19 and int(pos[2]) < 19:
            xy = (int(pos[1]), int(pos[2]))
    return {"xy": xy, "ms": ms, "n_pos": None, "n_tie": None, "n_cand": None, "max_score": None}


def arm_value(state, me: int, policy, feat) -> dict:
    """被测试的：`V(s′)`，`s′` = 在该格建塔之后（1-ply）。平局键用 `(V, −x, −y)`。"""
    from my_ai.az_intent.light_s1hp import make_build_op

    cells = _cells_for_build(state, me)
    xs, ys = np.where(np.asarray(cells, dtype=bool))
    t0 = time.perf_counter()
    vals: dict[tuple[int, int], float] = {}
    n_skip = 0
    for x, y in zip(xs.tolist(), ys.tolist()):
        op = make_build_op(int(x), int(y))
        if not state.can_apply_operation(int(me), op, []):
            n_skip += 1
            continue
        s2 = state.clone()
        s2.apply_operation_list(int(me), [op])
        obs = feat.encode_observation(s2, int(me), np.zeros(96))
        with torch.no_grad():
            v = float(policy.forward_value({
                "board": torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0),
                "stats": torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0),
            }))
        vals[(int(x), int(y))] = v
    ms = (time.perf_counter() - t0) * 1000.0
    xy = _minx_argmax(vals)
    per_cell = ms / max(1, len(vals))
    return {"xy": xy, "ms": ms, "ms_per_cell": per_cell, "n_pos": len(vals),
            "n_tie": _tie_count(vals), "n_cand": len(vals), "n_skip": n_skip,
            "max_score": (max(vals.values()) if vals else None)}


# ─── 裁判 ─────────────────────────────────────────────────────────────────
def _policy_turn(state, pl: int, *, policy, feat, macro, gen, pos_fn, block_cls=None):
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_pos import available_classes, decode_action

    av = available_classes(state, int(pl), macro=macro)
    if block_cls:
        av = [(m, c) for (m, c) in av if int(c) not in block_cls]
    obs = feat.encode_observation(state, int(pl), np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    cls = int(macro[int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())])
    o = decode_action(state, int(pl), cls, pos_fn=pos_fn)
    state.apply_operation_list(int(pl), [] if o is None else [o])


def referee_selfplay(state, me: int, op, *, policy, feat, macro, seed: int,
                     max_rounds: int, pos_fn=None, protect: bool = True):
    """裁判1：落 `op` 后**双方都用我们的策略**下到终局（位置层 = catalog）⇒ 终局 Δhp。

    ⚠️ **`op` 占掉我方在"当前回合"的那个动作槽**（见 `_referee_loop` 的说明）——
    直接 clone+落 op 再重跑整回合会让策略**当场把刚建的塔拆掉**（实测：DOWNGRADE arg0=0，
    塔数 1→0），于是三个臂的终局完全相同、裁判彻底失灵。这是本探针第一个必须对的细节。
    """
    from my_ai.az_intent.stage2_score import _catalog_pos

    pos_fn = pos_fn or _catalog_pos
    return _referee_loop(state, me, op, policy=policy, feat=feat, macro=macro, seed=seed,
                         max_rounds=max_rounds, pos_fn=pos_fn, rv4=None, protect=protect)


def referee_rv4(state, me: int, op, *, policy, feat, macro, seed: int,
                max_rounds: int, pos_fn=None, rv4=None, protect: bool = True):
    """裁判2：落 `op` 后我们=策略、对手=`rv4_pkg`（进程内）下到终局 ⇒ 终局 Δhp。

    为了 CRN，两个臂各自用一个**同 seed 重建**的 rv4 实例（`run_referees` 里做）。
    """
    from my_ai.az_intent.stage2_score import _catalog_pos

    pos_fn = pos_fn or _catalog_pos
    return _referee_loop(state, me, op, policy=policy, feat=feat, macro=macro, seed=seed,
                         max_rounds=max_rounds, pos_fn=pos_fn, rv4=rv4, protect=protect)


def _referee_loop(state, me: int, op, *, policy, feat, macro, seed: int,
                  max_rounds: int, pos_fn, rv4, protect: bool = True):
    """落 `op` 之后的续下（**`op` 顶替我方在"当前回合"的动作**，不额外多给一次）。

    回合内的行动顺序是 **P0 先、P1 后**。所以：
      * `me == 0` ⇒ 先落 `op`，然后本回合只剩 P1 动；
      * `me == 1` ⇒ 本回合先 P0 动，**然后**落 `op`（轮到我方时用 `op` 顶替策略动作）。
    其余回合双方都按策略/rv4 正常行动。

    ## `protect=True`（**口径 B：冻结被探测的塔**，默认开）

    实测（`_tmp/m25r_sanity3.py`）：不冻结时，策略会在 **1 回合（自对弈）/ 6 回合（vs rv4）** 内把
    我们刚建的塔 **自己拆掉**（M24 已经量到 92.7% 的 Basic 卖出发生在**满血**）⇒ 位置对终局
    **完全无影响**（4 个不同格的 Δhp 一字不差）。那不是"位置不重要"，是"裁判没有分辨率"。
    所以口径 B = 在我方回合里**把 DOWNGRADE 从可用集里剔掉，直到这座塔消失**——
    这才量的是"这座塔站在那个格子值多少"，而不是"策略会不会立刻把它卖掉"。
    ⚠️ 两个口径都要报：A（不冻结）= 现状下的真实值；B（冻结）= 位置本身的值。
    """
    from my_ai.az_intent.ppo_v3_pos import DOWNGRADE_CLS

    s = state.clone()
    protect_tid = None
    if op is not None and int(me) == 0:
        _before = {int(t.tower_id) for t in s.towers_of(0)}
        s.apply_operation_list(0, [op])
        _new = {int(t.tower_id) for t in s.towers_of(0)} - _before
        protect_tid = _new.pop() if _new else None
    gen = torch.Generator().manual_seed(int(seed))
    opp = 1 - int(me)
    build_round = int(s.round_index)
    life = None
    for _r in range(int(max_rounds)):
        if s.terminal:
            break
        for pl in (0, 1):
            if s.terminal:
                break
            if _r == 0 and int(pl) == int(me):
                if int(me) == 1 and op is not None:
                    _before1 = {int(t.tower_id) for t in s.towers_of(1)}
                    s.apply_operation_list(1, [op])
                    _new1 = {int(t.tower_id) for t in s.towers_of(1)} - _before1
                    protect_tid = _new1.pop() if _new1 else None
                continue                                  # me==0 已经在外面落过
            if rv4 is not None and int(pl) == int(opp):
                s.apply_operation_list(int(pl), list(rv4.choose_operations(s, int(pl))))
            else:
                alive = (protect_tid is not None and
                         protect_tid in {int(t.tower_id) for t in s.towers_of(int(me))})
                block = {int(DOWNGRADE_CLS)} if (protect and int(pl) == int(me) and alive) else None
                _policy_turn(s, int(pl), policy=policy, feat=feat, macro=macro,
                             gen=gen, pos_fn=pos_fn, block_cls=block)
        if protect_tid is not None and life is None:
            if protect_tid not in {int(t.tower_id) for t in s.towers_of(int(me))}:
                life = int(s.round_index) - build_round
        if not s.terminal:
            s.advance_round()
    if life is None and protect_tid is not None:
        life = int(s.round_index) - build_round
    return (int(s.bases[int(me)].hp) - int(s.bases[1 - int(me)].hp),
            (-1 if life is None else int(life)))


def run_referees(state, me: int, ops: dict, *, policy, feat, macro, ref_seed: int,
                 max_rounds: int, which: Sequence[str], rv4_seed: int,
                 protect: bool = True):
    """对一个点的**全部臂**跑裁判（每臂 CRN 同一 `ref_seed`）。

    ⇒ `({arm: {ref: Δhp}}, {arm: {ref: 被探测塔存活回合}}, {ref: 秒})`
    """
    out: dict[str, dict[str, int]] = {}
    life: dict[str, dict[str, int]] = {}
    t_cost: dict[str, float] = {}
    for name, op in ops.items():
        d: dict[str, int] = {}
        lf: dict[str, int] = {}
        if "selfplay" in which:
            _t = time.perf_counter()
            d["selfplay"], lf["selfplay"] = referee_selfplay(
                state, int(me), op, policy=policy, feat=feat, macro=macro,
                seed=int(ref_seed), max_rounds=int(max_rounds), protect=protect)
            t_cost["selfplay"] = t_cost.get("selfplay", 0.0) + (time.perf_counter() - _t)
        if "rv4" in which:
            from rv4_pkg.ai import AI as Rv4AI

            Rv4AI.log = staticmethod(lambda *a, **k: None)
            rv = Rv4AI(seed=int(rv4_seed))
            rv.on_match_start(1 - int(me), int(rv4_seed))
            _t = time.perf_counter()
            d["rv4"], lf["rv4"] = referee_rv4(
                state, int(me), op, policy=policy, feat=feat, macro=macro,
                seed=int(ref_seed), max_rounds=int(max_rounds), rv4=rv, protect=protect)
            t_cost["rv4"] = t_cost.get("rv4", 0.0) + (time.perf_counter() - _t)
        out[name] = d
        life[name] = lf
    return out, life, t_cost


# ─── 汇总 ─────────────────────────────────────────────────────────────────
def _stats(deltas: list[float]) -> dict:
    if not deltas:
        return {"n": 0, "mean": float("nan"), "se": float("nan"),
                "better": 0, "tie": 0, "worse": 0, "better_pct": float("nan")}
    a = np.asarray(deltas, dtype=np.float64)
    better = int((a > 0).sum())
    worse = int((a < 0).sum())
    return {"n": int(a.size), "mean": float(a.mean()),
            "se": float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else float("nan"),
            "better": better, "tie": int(a.size - better - worse), "worse": worse,
            "better_pct": 100.0 * better / a.size}


def summarize(pts: list[dict], pairs: Sequence[tuple[str, str]], which: Sequence[str]) -> dict:
    out: dict[str, Any] = {"points": len(pts), "pairs": {}}
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        div = [p for p in pts if p["arms"][a]["xy"] != p["arms"][b]["xy"]]
        d: dict[str, Any] = {"n_points": len(pts), "n_div": len(div),
                             "divergence_pct": 100.0 * len(div) / max(len(pts), 1)}
        for ref in which:
            series = [p["ref"][a][ref] - p["ref"][b][ref] for p in div]
            d[ref] = _stats(series)
            d[ref]["delta_all_mean"] = float(np.mean(
                [p["ref"][a][ref] - p["ref"][b][ref] for p in pts])) if pts else float("nan")
        out["pairs"][key] = d
    # 平局率对比（机制读数：V 是不是真的消除了平局）
    def _tie_rate(arm: str):
        xs = [p["arms"][arm]["n_tie"] for p in pts
              if p["arms"].get(arm, {}).get("n_tie") is not None]
        return {"n": len(xs), "tie_pct": 100.0 * sum(1 for v in xs if v >= 2) / max(1, len(xs)),
                "tie_p50": float(np.percentile(xs, 50)) if xs else float("nan"),
                "n_pos_p50": float(np.percentile(
                    [p["arms"][arm]["n_pos"] for p in pts
                     if p["arms"].get(arm, {}).get("n_pos") is not None], 50)) if xs else float("nan")}
    out["tie_rates"] = {arm: _tie_rate(arm) for arm in ("s1hp", "value", "catalog")}
    out["cost_ms"] = {arm: (float(np.mean([p["arms"][arm]["ms"] for p in pts
                                           if arm in p["arms"]]))
                            if any(arm in p["arms"] for p in pts) else float("nan"))
                      for arm in ("s1hp", "value", "catalog")}
    out["ref_cost_s"] = {ref: float(sum(p["t_ref"].get(ref, 0.0) for p in pts)) for ref in which}
    out["ref_cost_wall_s"] = float(sum(p["t_ref"].get("wall", 0.0) for p in pts))
    # 机制读数：被探测塔在裁判里的存活回合（冻结口径下应该明显变长）
    for ref in which:
        xs = [p["life"][a][ref] for p in pts for a in p["life"] if ref in p["life"][a]]
        out[f"tower_life_{ref}"] = {"n": len(xs),
                                    "p50": float(np.percentile(xs, 50)) if xs else float("nan"),
                                    "mean": float(np.mean(xs)) if xs else float("nan")}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                          # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M25-prep 位置评分器离线裁判（只读，单进程）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--value-ckpt",
                    default=str(_REPO_ROOT / "training_history" / "ppo_v3_m14_g098_vsep"
                                / "iter0080.pt"),
                    help="价值网 ckpt（必须带 critic）")
    ap.add_argument("--mode", default="posctrl", choices=("posctrl", "vnet", "both"))
    ap.add_argument("--games", type=int, default=6, help="生成决策点的局数（每局两座位）")
    ap.add_argument("--seed0", type=int, default=8000000)
    ap.add_argument("--every", type=int, default=2, help="每 N 个**建塔**决策取一个")
    ap.add_argument("--max-points", type=int, default=20)
    ap.add_argument("--max-ref-rounds", type=int, default=MAX_ROUNDS_DEFAULT)
    ap.add_argument("--ref-seed", type=int, default=424242)
    ap.add_argument("--refs", default="selfplay,rv4", help="裁判列表（selfplay,rv4）")
    ap.add_argument("--no-protect", action="store_true",
                    help="口径 A：**不冻结**被探测的塔（策略可以立刻拆掉它 —— 实测裁判会失去分辨率）")
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    import os

    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"       # 对局里的位置层 = 现状（s1hp）
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade
    from my_ai.az_intent.ppo_v3_pos import (POS_FN, assert_cpp_engine, available_classes,
                                            decode_action, step_decision)
    from my_ai.az_intent.ppo_v3_train import load_ckpt
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.stage2_score import _catalog_pos

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    need_value = args.mode in ("vnet", "both")
    vpol = None
    if need_value:
        vpol, vmeta = load_ckpt(args.value_ckpt, device="cpu")
        vpol.eval()
        if getattr(vpol, "value_head", None) is None:
            print(f"[m25r] ❌ {args.value_ckpt} 没有 value head（critic={getattr(vpol,'critic',None)}）",
                  file=sys.stderr, flush=True)
            return 2
        if tuple(vpol.macro_classes) != macro:
            print("[m25r] ❌ 价值网 ckpt 的 macro_classes 与策略不一致", file=sys.stderr, flush=True)
            return 2
        print(f"[m25r] 价值网 = {args.value_ckpt}（critic={vpol.critic}、iter={vmeta.get('iter')}）",
              flush=True)
    refs = [r.strip() for r in str(args.refs).split(",") if r.strip()]
    pairs = [("s1hp", "catalog"), ("value", "s1hp")] if args.mode == "both" else (
        [("s1hp", "catalog")] if args.mode == "posctrl" else [("value", "s1hp")])
    print(f"[m25r] mode={args.mode} pairs={pairs} refs={refs} points<={args.max_points} "
          f"ref_rounds={args.max_ref_rounds} ckpt={args.ckpt}", flush=True)

    pts: list[dict] = []
    games: list[dict] = []
    t_all = time.perf_counter()
    for gi in range(int(args.games)):
        seed = int(args.seed0) + gi
        for seat in (0, 1):
            from rv4_pkg.ai import AI as Rv4AI

            Rv4AI.log = staticmethod(lambda *a, **k: None)
            rv4 = Rv4AI(seed=int(seed))
            state = make_facade(int(seed), what=f"m25r seed={seed}")
            assert_cpp_engine(state, what="m25r")
            rv4.on_match_start(1 - int(seat), int(seed))
            me, opp = int(seat), 1 - int(seat)
            gen = torch.Generator().manual_seed(int(seed) * 1000 + int(seat))
            n_build, n_pt = 0, 0
            t0 = time.perf_counter()
            for _r in range(int(args.max_ref_rounds)):
                if state.terminal:
                    break
                for pl in (0, 1):
                    if state.terminal:
                        break
                    if pl == me:
                        av = available_classes(state, me, macro=macro)
                        cls_set = {int(c) for _m, c in av}
                        is_build = BUILD_CLS in cls_set
                        take = (is_build and (n_build % max(1, int(args.every)) == 0)
                                and len(pts) < int(args.max_points))
                        if is_build:
                            n_build += 1
                        if take:
                            t_p = time.perf_counter()
                            arms: dict[str, dict] = {"s1hp": arm_s1hp(state, me, args.horizon)}
                            if args.mode != "vnet":
                                arms["catalog"] = arm_catalog(state, me)
                            if need_value:
                                arms["value"] = arm_value(state, me, vpol, feat)
                            # 只保留本 mode 需要的臂
                            want = {"s1hp"}
                            for a, b in pairs:
                                want.add(a)
                                want.add(b)
                            arms = {k: v for k, v in arms.items() if k in want}
                            ops = {}
                            for k, v in arms.items():
                                xy = v.get("xy")
                                if xy is None:
                                    continue
                                from my_ai.az_intent.light_s1hp import make_build_op
                                ops[k] = make_build_op(int(xy[0]), int(xy[1]))
                            ref_seed = int(args.ref_seed) + n_pt
                            t_r = time.perf_counter()
                            ref, life, t_ref = run_referees(
                                state, me, ops, policy=policy, feat=feat,
                                macro=macro, ref_seed=ref_seed,
                                max_rounds=int(args.max_ref_rounds),
                                which=refs, rv4_seed=int(seed) * 7 + n_pt,
                                protect=not bool(args.no_protect))
                            t_ref["wall"] = time.perf_counter() - t_r
                            # 只有"本 mode 需要的臂全都在 ops 里"才记一个点（否则汇总会 KeyError）
                            ok = all(k in ops for a, b in pairs for k in (a, b))
                            ok = ok and all(
                                all(r in (ref.get(k) or {}) for r in refs) for k in ops)
                            if ok:
                                pts.append({"seed": int(seed), "seat": int(me),
                                            "round": int(state.round_index),
                                            "arms": arms, "ref": ref, "life": life,
                                            "t_ref": t_ref,
                                            "t_pre_s": time.perf_counter() - t_p})
                                n_pt += 1
                        # 本侧正常决策（对局用 s1hp + 现役平局键）
                        obs = feat.encode_observation(state, me, np.zeros(96))
                        b = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                        st_ = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                        mask = np.zeros(len(macro), dtype=bool)
                        for m_id, _c in av:
                            mask[int(m_id)] = True
                        with torch.no_grad():
                            logp = masked_log_softmax(policy({"board": b, "stats": st_}),
                                                      torch.as_tensor(mask).view(1, -1))
                        cls = int(macro[int(torch.multinomial(logp[0].exp(), 1,
                                                             generator=gen).item())])
                        op, _s = step_decision(state, me, cls, av=av, macro=macro)
                        state.apply_operation_list(me, [] if op is None else [op])
                    else:
                        state.apply_operation_list(opp, list(rv4.choose_operations(state, opp)))
                if not state.terminal:
                    state.advance_round()
            hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
            games.append({"seed": int(seed), "seat": me, "hp": hp, "winner": state.winner,
                          "rounds": int(state.round_index), "points": n_pt,
                          "wall_s": time.perf_counter() - t0})
            print(f"[m25r] game seed={seed} seat={me} hp={hp} rounds={state.round_index} "
                  f"points={n_pt}（累计 {len(pts)}）", flush=True)
            if len(pts) >= int(args.max_points):
                break
        if len(pts) >= int(args.max_points):
            break

    res = summarize(pts, pairs, [r for r in refs])
    res.update({"mode": args.mode, "ckpt": str(args.ckpt),
                "value_ckpt": (str(args.value_ckpt) if need_value else None),
                "refs": refs, "max_ref_rounds": int(args.max_ref_rounds),
                "every": int(args.every), "horizon": int(args.horizon),
                "games": games, "wall_s_all": time.perf_counter() - t_all})
    print("\n[m25r] ===== 汇总 =====")
    print(f"[m25r]   points={res['points']}  wall={res['wall_s_all']:.1f}s")
    for key, d in res["pairs"].items():
        print(f"[m25r]   ---- {key}: 分歧 {d['n_div']}/{d['n_points']} "
              f"= {d['divergence_pct']:.1f}%")
        for ref in refs:
            s = d.get(ref) or {}
            if not s or not s.get("n"):
                continue
            print(f"[m25r]     裁判 {ref}: n={s['n']} meanΔ={s['mean']:+.2f} ± {s['se']:.2f} "
                  f"(全样本 {s['delta_all_mean']:+.2f})  更好/平/更差 = "
                  f"{s['better']}/{s['tie']}/{s['worse']}（更好 {s['better_pct']:.1f}%）")
    print(f"[m25r]   平局率 {res['tie_rates']}")
    print(f"[m25r]   每臂均耗时(ms) {res['cost_ms']}")
    print(f"[m25r]   裁判总耗时(s) {res['ref_cost_s']}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**res, "pts": pts}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m25r] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
