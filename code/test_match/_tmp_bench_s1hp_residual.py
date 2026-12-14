#!/usr/bin/env python3
"""s1hp 每格「残留开销」实测（2026-12-10）。

要回答：`s1hp_topk_cost_and_recall_20261204.md` 的**每格 3.91 ms** 里，
除掉 32 次 `advance_round()`（`engine_round_cost_20261210.md` 记作 32×76 µs ≈ 2.43 ms）之后，
剩下 **~1.48 ms** 到底是不是 "clone + 落 op + 读 hp"？

## 量什么（每个决策点、每项 20 次取中位）

| 记号 | 测的是 | 备注 |
|---|---|---|
| `clone` | `state.clone()` | 深拷贝 + Python facade 构造 |
| `can_apply` | `clone.can_apply_operation(player, op, ())` | 部署路径里**确实有**这一步（`light_s1hp.py:470`），便宜但也是一次跨界 |
| `apply` | `clone.apply_operation_list(player, [op])` | 闪电 op（21, x, y） |
| `hp_cold` | `s.bases[player].hp`（缓存空） | 每次 `advance_round()` 都会 `_cache.clear()` ⇒ 回落是**冷**读 |
| `hp_hot` | 同上再来一次（缓存热） | 对照 |
| `hp_raw` | `s._g.base_hp(player)` | 无 facade 包装的裸读 |
| `adv32` / `adv16` | 32 / 16 次 `advance_round()`（含每回合清缓存、终局提前 break） | 用来反推"每回合真实墙钟" |
| `cross` | `_g.round()` / `_g.base_hp()` | 估**单次跨语言调用**的固定开销 |
| `cell_e2e` | 完整一格：`clone → can_apply → apply → rollout_hp_us(H=32)` | 与 3.91 ms 对齐的校准项 |

⚠️ 部署路径里每格其实有**两次 clone**（`light_s1hp.py:468` 的 `state.clone()` +
`light_s1hp.py:474` → `rollout_hp_us` 里的 `s2.clone()`），所以 `固定项` 我按
`2×clone + can_apply + apply + hp_cold` 记，不是文档假设的 `1×clone`。

## 决策点来源

**与 `_tmp_bench_s1hp_topk.py` 同一条捕获路径**（直接 import 它的 `play_and_capture`）：
跑 **1 局**（seed 8300000、我们执 P0）`E3 类网 + s1hp` 对 `rule_v4`，只记录"类==17（闪电）被选中"
的决策前状态 ⇒ 同一局的 13 个点（**单进程、不并行**；`--max-games` 默认 1 是被纪律限死的）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/_tmp_bench_s1hp_residual.py                     # 1 局、20 reps
$P code/test_match/_tmp_bench_s1hp_residual.py --reps 50 --json /tmp/r.json
```

产物：`match_results/s1hp_residual_bench_20261210.json`（逐点 + 汇总）。
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine", _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

H_DEFAULT = 32


# ─── 计时小工具 ───────────────────────────────────────────────────────────
def _timeit(fn: Callable[[], Any], reps: int, warmup: int = 3) -> dict:
    """跑 warmup 次预热，再计 reps 次（关 GC），返回中位/最小/全样本（ms）。"""
    for _ in range(int(warmup)):
        fn()
    gc_was = gc.isenabled()
    gc.disable()
    ts: list[float] = []
    try:
        pc = time.perf_counter_ns
        for _ in range(int(reps)):
            t0 = pc()
            fn()
            ts.append((pc() - t0) / 1e6)
    finally:
        if gc_was:
            gc.enable()
    return {"median_ms": float(st.median(ts)), "min_ms": float(min(ts)),
            "mean_ms": float(np.mean(ts)), "samples": [round(t, 4) for t in ts]}


def _timeit_prep(prep: Callable[[], Any], fn: Callable[[Any], Any], reps: int,
                 warmup: int = 3) -> dict:
    """`prep()` 不计时，只计 `fn(prep())`（用于"在已 clone 的副本上落 op"这类增量测量）。"""
    for _ in range(int(warmup)):
        fn(prep())
    gc_was = gc.isenabled()
    gc.disable()
    ts: list[float] = []
    try:
        pc = time.perf_counter_ns
        for _ in range(int(reps)):
            obj = prep()
            t0 = pc()
            fn(obj)
            ts.append((pc() - t0) / 1e6)
    finally:
        if gc_was:
            gc.enable()
    return {"median_ms": float(st.median(ts)), "min_ms": float(min(ts)),
            "mean_ms": float(np.mean(ts)), "samples": [round(t, 4) for t in ts]}


def median(xs: Sequence[float]) -> float:
    return float(st.median(xs)) if xs else float("nan")


def pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1))))) ])


# ─── 单个决策点的全部测量 ─────────────────────────────────────────────────
def bench_point(pt: dict, reps: int, horizon: int) -> dict:
    from my_ai.az_intent.light_s1hp import (enemy_count_grid, make_lightning_op,
                                            rollout_hp_us)

    st = pt["state"]
    player = int(pt["player"])

    # 代表格 = 部署预筛第 0 名（敌蚁数最多、并列按 (x,y)），也就是规则臂的 argmax
    from my_ai.decoder import make_position_masks
    cells = np.asarray(make_position_masks(st, player)[17], dtype=bool)
    grid = enemy_count_grid(st, player)
    xs, ys = np.nonzero(cells)
    vals = grid[xs, ys]
    order = np.lexsort((ys, xs, -vals))
    i0 = int(order[0])
    cx, cy = int(xs[i0]), int(ys[i0])
    op = make_lightning_op(cx, cy)

    out: dict[str, Any] = {"round": int(pt["round"]), "player": player,
                           "n_legal": int(xs.size), "cell": [cx, cy],
                           "grid_val": float(vals[i0])}

    # ① clone
    out["clone"] = _timeit(lambda: st.clone(), reps)

    # ② can_apply（在同一个 clone 上重复跑；dry-run 只读）
    out["can_apply"] = _timeit_prep(st.clone,
                                    lambda c: c.can_apply_operation(player, op, ()), reps)

    # ③ apply（每次都在**新的** clone 上落一次 op；clone 不计时）
    def _apply(c):
        c.apply_operation_list(player, [op])

    out["apply"] = _timeit_prep(st.clone, _apply, reps)

    # ④ 推进 32 / 16 回合（含每回合清缓存）
    def _make_advance(n: int):
        def _adv(c):
            c.apply_operation_list(player, [op])
            for _ in range(int(n)):
                if c.terminal:
                    break
                c.advance_round()
        return _adv

    def _adv_count(n: int) -> int:
        c = st.clone()
        c.apply_operation_list(player, [op])
        k = 0
        for _ in range(int(n)):
            if c.terminal:
                break
            c.advance_round()
            k += 1
        return k

    out["adv32"] = _timeit_prep(st.clone, _make_advance(horizon), max(5, reps // 2))  # 贵，少跑
    out["adv16"] = _timeit_prep(st.clone, _make_advance(16), max(5, reps // 2))
    out["adv32_rounds"] = _adv_count(horizon)
    out["adv16_rounds"] = _adv_count(16)

    # ⑤ 读 hp：冷（缓存空）/ 热 / 裸读
    def _prep_after_advance():
        c = st.clone()
        c.apply_operation_list(player, [op])
        for _ in range(horizon):
            if c.terminal:
                break
            c.advance_round()
        return c

    out["hp_cold"] = _timeit_prep(_prep_after_advance,
                                  lambda c: c.bases[player].hp, reps)

    def _prep_after_advance_warm():
        c = _prep_after_advance()
        _ = c.bases[player].hp          # 预热缓存（不计时）
        return c

    out["hp_hot"] = _timeit_prep(_prep_after_advance_warm,
                                 lambda c: c.bases[player].hp, reps)
    out["hp_raw"] = _timeit_prep(_prep_after_advance,
                                 lambda c: c._g.base_hp(player), reps)

    # ⑥ 单次跨语言调用开销（最贱的读）
    c0 = st.clone()
    out["cross_noop"] = _timeit(lambda: None, reps)
    out["cross_round"] = _timeit(lambda: c0._g.round(), reps)
    out["cross_base_hp"] = _timeit(lambda: c0._g.base_hp(player), reps)
    out["cross_is_ended"] = _timeit(lambda: c0._g.is_ended(), reps)

    # ⑥b 直接驱动 C++（绕过 facade 的 advance_round：不清缓存、不查 terminal）
    def _adv32_raw(c):
        c.apply_operation_list(player, [op])
        for _ in range(horizon):
            c._g.advance_round()

    out["adv32_raw"] = _timeit_prep(st.clone, _adv32_raw, max(5, reps // 2))

    # ⑦ 端到端一格（完全照部署路径，含 can_apply + 2 次 clone）
    def _cell():
        s2 = st.clone()
        op2 = make_lightning_op(cx, cy)
        if not s2.can_apply_operation(player, op2, []):
            return
        s2.apply_operation_list(player, [op2])
        rollout_hp_us(s2, player, horizon)

    out["cell_e2e"] = _timeit(_cell, max(5, reps // 2))

    # ── 派生量 ──
    fixed = (2.0 * out["clone"]["median_ms"] + out["can_apply"]["median_ms"]
             + out["apply"]["median_ms"] + out["hp_cold"]["median_ms"])
    out["fixed_per_cell_ms"] = float(fixed)
    out["adv32_per_round_us"] = float(out["adv32"]["median_ms"] * 1000.0
                                      / max(1, out["adv32_rounds"]))
    out["adv16_per_round_us"] = float(out["adv16"]["median_ms"] * 1000.0
                                      / max(1, out["adv16_rounds"]))
    out["cross_us"] = float(median([out["cross_round"]["median_ms"],
                                    out["cross_base_hp"]["median_ms"]]) * 1000.0)
    out["adv32_raw_per_round_us"] = float(out["adv32_raw"]["median_ms"] * 1000.0
                                          / max(1, out["adv32_rounds"]))
    out["sum_fixed_plus_adv32_ms"] = float(fixed + out["adv32"]["median_ms"])
    out["residual_vs_json_ms"] = None  # 由调用方按 JSON 参考填
    return out


# ─── main ─────────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="s1hp 每格残留开销实测（单进程，不训练）")
    ap.add_argument("--ckpt", default="checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")
    ap.add_argument("--base-ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--seed0", type=int, default=8300000)
    ap.add_argument("--max-games", type=int, default=1, help="纪律：最多 1 局")
    ap.add_argument("--target-points", type=int, default=20)
    ap.add_argument("--seats", default="0")
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=H_DEFAULT)
    ap.add_argument("--reps", type=int, default=20, help="每项计时重复次数（取中位）")
    ap.add_argument("--ref-json", default="match_results/s1hp_topk_bench_20261204.json",
                    help="提供『每格 3.91 ms』参考的旧 JSON（用来对齐）")
    ap.add_argument("--json", default="match_results/s1hp_residual_bench_20261210.json")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                    # noqa: BLE001
            pass
    import torch
    torch.set_num_threads(1)

    from my_ai.az_intent.ppo_v3_collect import (default_feat, policy_spec,
                                                policy_stats_dim)
    from my_ai.az_intent.ppo_v3_train import load_ckpt
    from _tmp_bench_s1hp_topk import play_and_capture

    pol, meta = load_ckpt(args.ckpt, device="cpu")
    pol.eval()
    spec = policy_spec(pol, ckpt_path=args.base_ckpt)
    n_stats = policy_stats_dim(pol)
    feat = default_feat()
    macro = tuple(int(c) for c in spec["macro"])
    print(f"[residual] ckpt={args.ckpt}（iter={meta.get('iter')}）H={args.horizon} "
          f"reps={args.reps} 单进程", flush=True)

    seats = [int(x) for x in str(args.seats).split(",") if x.strip()]
    all_pts: list[dict] = []
    games: list[dict] = []
    gi = 0
    while len(all_pts) < int(args.target_points) and gi < int(args.max_games):
        seed = int(args.seed0) + gi
        seat = seats[gi % len(seats)]
        g = play_and_capture(pol, feat, macro, n_stats, seed, seat, int(args.max_rounds))
        games.append({k: v for k, v in g.items() if k != "points"})
        all_pts.extend(g["points"])
        print(f"[residual] 局 seed={seed} 座位={seat}: 闪电决策 {g['n_lightning']} 个，"
              f"{g['rounds']} 回合，wall {g['wall_s']:.1f}s；累计 {len(all_pts)} 点", flush=True)
        gi += 1
    all_pts = all_pts[: int(args.target_points)]
    if not all_pts:
        print("[residual] !! 没收到闪电决策点", flush=True)
        return 2

    # 参考：旧 JSON 的每格成本（t_roll_ms / (n_scored+1)）
    ref_per_cell = []
    ref_path = Path(args.ref_json)
    if not ref_path.is_absolute():
        ref_path = _REPO_ROOT / ref_path
    if ref_path.exists():
        old = json.loads(ref_path.read_text(encoding="utf-8"))
        for r in old.get("rows", []):
            n = int(r.get("n_scored_all") or 0)
            if n > 0:
                ref_per_cell.append(float(r["t_roll_ms"]) / (n + 1))
        print(f"[residual] 参考 JSON: {ref_path.name} rows={len(ref_per_cell)} "
              f"每格中位 {median(ref_per_cell):.3f} ms", flush=True)

    rows: list[dict] = []
    for i, pt in enumerate(all_pts):
        r = bench_point(pt, int(args.reps), int(args.horizon))
        rows.append(r)
        print(f"  [{i:02d}] r={r['round']:>3} p{r['player']} cell=({r['cell'][0]},"
              f"{r['cell'][1]}) | clone {r['clone']['median_ms']*1000:6.1f}µs "
              f"can_apply {r['can_apply']['median_ms']*1000:6.1f}µs "
              f"apply {r['apply']['median_ms']*1000:6.1f}µs "
              f"hp_cold {r['hp_cold']['median_ms']*1000:5.1f}µs "
              f"hp_raw {r['hp_raw']['median_ms']*1000:5.1f}µs | "
              f"adv32 {r['adv32']['median_ms']:6.3f}ms ({r['adv32_per_round_us']:5.1f}µs/r) "
              f"| 固定 {r['fixed_per_cell_ms']:6.3f}ms "
              f"| e2e {r['cell_e2e']['median_ms']:6.3f}ms | cross {r['cross_us']:5.1f}µs",
              flush=True)

    # ── 汇总（跨决策点取中位）──
    def agg(key: str, sub: str = "median_ms") -> dict:
        v = [r[key][sub] for r in rows]
        return {"median": median(v), "p10": pct(v, 0.1), "p90": pct(v, 0.9),
                "mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}

    summary: dict[str, Any] = {"h": int(args.horizon), "reps": int(args.reps),
                               "n_points": len(rows), "games": games}
    for key in ("clone", "can_apply", "apply", "hp_cold", "hp_hot", "hp_raw",
                "adv32", "adv32_raw", "adv16", "cell_e2e", "cross_noop",
                "cross_round", "cross_base_hp", "cross_is_ended"):
        summary[key] = agg(key)
    for key in ("fixed_per_cell_ms", "adv32_per_round_us", "adv16_per_round_us",
                "adv32_raw_per_round_us", "cross_us", "sum_fixed_plus_adv32_ms"):
        v = [r[key] for r in rows]
        summary[key] = {"median": median(v), "mean": float(np.mean(v)),
                        "p10": pct(v, 0.1), "p90": pct(v, 0.9),
                        "min": float(min(v)), "max": float(max(v))}

    # 校准：e2e vs 固定项+adv32
    e2e = [r["cell_e2e"]["median_ms"] for r in rows]
    fixed = [r["fixed_per_cell_ms"] for r in rows]
    adv32 = [r["adv32"]["median_ms"] for r in rows]
    summary["calib"] = {
        "e2e_median_ms": median(e2e),
        "fixed_plus_adv32_median_ms": median([f + a for f, a in zip(fixed, adv32)]),
        "implied_residual_median_ms": median([e - a for e, a in zip(e2e, adv32)]),
        "measured_fixed_median_ms": median(fixed),
    }
    if ref_per_cell:
        summary["calib"]["old_json_per_cell_median_ms"] = median(ref_per_cell)
        summary["calib"]["old_json_minus_adv32_median_ms"] = median(
            [r - a for r, a in zip(ref_per_cell[: len(rows)], adv32)]) if len(
                ref_per_cell) >= len(rows) else None

    # ── 批量推进的乐观 / 保守两档 ──
    cross_ms = summary["cross_us"]["median"] / 1000.0
    eng_us_per_round = 6.0                     # engine_round_cost_20261210.md §2.2 的假设
    per_round_meas = summary["adv32_per_round_us"]["median"]
    per_round_meas16 = summary["adv16_per_round_us"]["median"]
    raw_us_per_round = summary["adv32_raw_per_round_us"]["median"]
    fixed_ms = summary["fixed_per_cell_ms"]["median"]
    h = int(args.horizon)

    def _proj(n_rounds: int, per_round_us: float, raw_us: float) -> dict:
        """乐观 = 沿用文档的 6 µs/回合引擎假设（批量把 32 次跨界压成 1 次）；
        保守 = 用**实测**的纯 C++ 每回合成本（批量只能省掉跨界，省不掉引擎计算）。"""
        optimistic = fixed_ms + cross_ms + n_rounds * eng_us_per_round / 1000.0
        conservative = fixed_ms + n_rounds * raw_us / 1000.0
        return {"optimistic_ms": float(optimistic),
                "conservative_ms": float(conservative),
                "now_ms": float(fixed_ms + per_round_us * n_rounds / 1000.0)}

    summary["batch"] = {
        "h32": _proj(h, per_round_meas, raw_us_per_round),
        "h16": _proj(16, per_round_meas16, raw_us_per_round),
        "cross_ms": cross_ms, "engine_us_per_round_assumed": eng_us_per_round,
        "measured_us_per_round_h32": per_round_meas,
        "measured_us_per_round_h16": per_round_meas16,
        "measured_raw_us_per_round": raw_us_per_round,
    }

    # ── 折算到"每决策" ──
    prescreen_ms = 0.09                       # 旧文档实测（enemy_count_grid + lexsort）
    cells = {"k8": 9, "k24": 25, "all271": 272}
    decisions: dict[str, Any] = {}
    for name, n in cells.items():
        now = prescreen_ms + n * summary["batch"]["h32"]["now_ms"]
        opt = prescreen_ms + n * summary["batch"]["h32"]["optimistic_ms"]
        con = prescreen_ms + n * summary["batch"]["h32"]["conservative_ms"]
        decisions[name] = {"n_cells": n, "now_ms": float(now),
                           "batch_optimistic_ms": float(opt),
                           "batch_conservative_ms": float(con),
                           "speedup_optimistic": float(now / opt) if opt > 0 else None,
                           "speedup_conservative": float(now / con) if con > 0 else None}
    # flat：64 次 × H=16（每次 = clone + apply + 16 回合 + 叶值网；此处只算 advance 部分）
    flat_now_adv = 64 * (summary["batch"]["h16"]["now_ms"] - fixed_ms)
    flat_opt_adv = 64 * (cross_ms + 16 * eng_us_per_round / 1000.0)
    flat_con_adv = 64 * (raw_us_per_round * 16 / 1000.0)
    decisions["flat64_h16_advance_only"] = {
        "n_rollouts": 64,
        "advance_now_ms": float(flat_now_adv),
        "advance_batch_optimistic_ms": float(flat_opt_adv),
        "advance_batch_conservative_ms": float(flat_con_adv),
        "note": "只含 16 回合推进；不含每 rollout 的 clone/apply/叶值网",
    }
    summary["decisions"] = decisions
    summary["rows"] = rows

    # ── 打印 ──
    npt = len(rows)
    print(f"\n========== 跨 {npt} 点中位（µs）==========", flush=True)
    for key in ("clone", "can_apply", "apply", "hp_cold", "hp_hot", "hp_raw",
                "cross_noop", "cross_round", "cross_base_hp", "cross_is_ended"):
        c = summary[key]
        print(f"  {key:>14}: {c['median']*1000:7.1f}  "
              f"(p10 {c['p10']*1000:6.1f} / p90 {c['p90']*1000:6.1f})", flush=True)
    print(f"  {'固定项合计':>14}: {summary['fixed_per_cell_ms']['median']*1000:7.1f}  "
          f"= 2×clone + can_apply + apply + hp_cold", flush=True)
    print("\n========== 推进（ms）==========", flush=True)
    print(f"  adv32    : {summary['adv32']['median']:.3f} ms  "
          f"⇒ {summary['adv32_per_round_us']['median']:.1f} µs/回合 "
          f"(benchmark.py 记 76 µs；C++ 端口 6 µs)", flush=True)
    print(f"  adv32_raw: {summary['adv32_raw']['median']:.3f} ms  "
          f"⇒ {summary['adv32_raw_per_round_us']['median']:.1f} µs/回合 "
          f"(绕过 facade：不清缓存/不查 terminal)", flush=True)
    print(f"  adv16    : {summary['adv16']['median']:.3f} ms  "
          f"⇒ {summary['adv16_per_round_us']['median']:.1f} µs/回合", flush=True)
    print(f"  单次跨语言调用: {summary['cross_us']['median']:.2f} µs "
          f"(Python no-op 基线 {summary['cross_noop']['median']*1000:.2f} µs)", flush=True)
    print("\n========== 校准（ms/格）==========", flush=True)
    cal = summary["calib"]
    print(f"  端到端一格 e2e        : {cal['e2e_median_ms']:.3f}", flush=True)
    print(f"  固定项 + adv32        : {cal['fixed_plus_adv32_median_ms']:.3f}", flush=True)
    print(f"  e2e − adv32（隐含残留）: {cal['implied_residual_median_ms']:.3f}", flush=True)
    if "old_json_per_cell_median_ms" in cal:
        print(f"  旧 JSON 每格（参考）   : {cal['old_json_per_cell_median_ms']:.3f}", flush=True)
        if cal.get("old_json_minus_adv32_median_ms") is not None:
            print(f"  旧 JSON − adv32       : {cal['old_json_minus_adv32_median_ms']:.3f}"
                  f"   ← 文档假设的 1.48 ms 就是这个", flush=True)
    print("\n========== 批量推进投影（ms/格）==========", flush=True)
    b = summary["batch"]
    print(f"  H=32 现在 {b['h32']['now_ms']:.3f} | 批量乐观 {b['h32']['optimistic_ms']:.3f} "
          f"| 批量保守 {b['h32']['conservative_ms']:.3f}", flush=True)
    print(f"  H=16 现在 {b['h16']['now_ms']:.3f} | 批量乐观 {b['h16']['optimistic_ms']:.3f} "
          f"| 批量保守 {b['h16']['conservative_ms']:.3f}", flush=True)
    print("\n========== 折算每决策 ==========", flush=True)
    for name in ("k8", "k24", "all271"):
        d = decisions[name]
        print(f"  {name:>7} ({d['n_cells']:>3} 格): 现在 {d['now_ms']:8.1f} ms → "
              f"乐观 {d['batch_optimistic_ms']:7.1f} ({d['speedup_optimistic']:.1f}×) | "
              f"保守 {d['batch_conservative_ms']:7.1f} ({d['speedup_conservative']:.1f}×)",
              flush=True)
    d = decisions["flat64_h16_advance_only"]
    print(f"  flat64×H16（只算推进）: 现在 {d['advance_now_ms']:.1f} ms → "
          f"乐观 {d['advance_batch_optimistic_ms']:.1f} | "
          f"保守 {d['advance_batch_conservative_ms']:.1f}", flush=True)

    out = Path(args.json)
    if not out.is_absolute():
        out = _REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[residual] → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
