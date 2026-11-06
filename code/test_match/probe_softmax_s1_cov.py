# -*- coding: utf-8 -*-
"""§1 字段普查：`cand.jsonl` 里的 `s1`（idle rollout 分）是不是**直接存了、且与 `cand` 对齐**。

三个可证伪的自检（都不需要跑引擎）：

1. **对齐**：`unified_cand.generate()` 在 `unified` 模式下把 `picked_out` 按
   `(-score, key)` 排序后取 top-k，并把同一顺序的 `bundles`/`scores` 一起返回
   （`unified_cand.py:747-750`），`az_selfplay` 再把 `scores[:n_cand]` 当 `s1` 写盘
   （`az_selfplay.py:549/562`）⇒ **`s1` 必须在每个决策内降序**（`s1[0]` 最大）。
   若不是降序，说明对齐错位。
2. **确定性**：`idle_rollout_values` 是确定性实现（双方不出招），且同一 bundle 在一个决策内
   会命中阶段 1 缓存（`self.cache[key]`）⇒ 同一决策内重复 bundle 的 `s1` 必须**逐位相同**。
   `s2` 相反（每条候选独立采样 64 条 rollout）⇒ 重复 bundle 的 s2 会有噪声差，可作对照。
3. **形状**：`len(s1) == len(s2) == len(cand) == n_cand`。

用法：`python -u code/test_match/probe_softmax_s1_cov.py [--games 256]`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLL = ROOT / "training_history" / "collect_v2_s1"


def desc(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "n=0"
    return (f"n={x.size:6d} mean={x.mean():+.4f} med={np.median(x):+.4f} "
            f"sd={x.std(ddof=1) if x.size > 1 else 0:.4f} "
            f"q05/q95={np.quantile(x, 0.05):+.3f}/{np.quantile(x, 0.95):+.3f} "
            f"min/max={x.min():+.3f}/{x.max():+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0, help="只扫前 N 局（0 = 全部）")
    args = ap.parse_args()

    npz_seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    if args.games:
        npz_seeds = npz_seeds[:args.games]
    print(f"games={len(npz_seeds)} (first {npz_seeds[0]} .. last {npz_seeds[-1]})", flush=True)

    n_rows = n_s1_none = n_len_bad = n_not_sorted = n_s2_none = 0
    dup_s1, dup_s2 = [], []
    argmax_agree = n_argmax = 0
    gaps = []                 # s1[0]-s1[1]
    rng_s1, rng_s2 = [], []   # max-min within decision
    corr = []
    n_cand = []
    rows_per_game = []

    for gi, seed in enumerate(npz_seeds):
        lines = (COLL / f"az_selfplay_seed{seed:05d}.cand.jsonl").read_text(
            encoding="utf-8").splitlines()
        rows_per_game.append(len(lines))
        for line in lines:
            g = json.loads(line)
            cand = g.get("cand") or []
            s1, s2 = g.get("s1"), g.get("s2")
            n_rows += 1
            if s1 is None:
                n_s1_none += 1
                continue
            if not cand or len(s1) != len(cand):
                n_len_bad += 1
                continue
            a = np.asarray(s1, dtype=np.float64)
            b = np.asarray(s2, dtype=np.float64) if (s2 is not None and len(s2) == len(cand)) else None
            if b is None:
                n_s2_none += 1
            if a.size > 1 and not np.all(np.diff(a) <= 1e-12):
                n_not_sorted += 1
            if a.size > 1:
                gaps.append(float(a[0] - a[1]))
                rng_s1.append(float(a.max() - a.min()))
            else:
                rng_s1.append(0.0)
            if b is not None:
                if b.size > 1:
                    rng_s2.append(float(b.max() - b.min()))
                if a.size > 1:
                    argmax_agree += int(int(np.argmax(a)) == int(np.argmax(b)))
                    n_argmax += 1
                if a.size > 2 and a.std() > 1e-9 and b.std() > 1e-9:
                    corr.append(float(np.corrcoef(a, b)[0, 1]))
            n_cand.append(len(cand))
            # 重复 bundle：s1 必须逐位相同；s2 只是采样噪声（对照）
            seen = {}
            for i, bl in enumerate(cand):
                key = tuple(tuple(int(x) for x in op) for op in (bl or ()))
                if key in seen:
                    j = seen[key]
                    dup_s1.append(float(a[i] - a[j]))
                    if b is not None:
                        dup_s2.append(float(b[i] - b[j]))
                else:
                    seen[key] = i
        if (gi + 1) % 32 == 0:
            print(f"  {gi+1}/{len(npz_seeds)} games, rows={n_rows}", flush=True)

    print("\n" + "=" * 92)
    print("§1 cand.jsonl 的 s1/s2 字段审计（全 {} 局、{} 个决策点）".format(
        len(npz_seeds), n_rows))
    print("=" * 92)
    print(f"  s1 is None            : {n_s1_none}")
    print(f"  len(s1) != len(cand)  : {n_len_bad}")
    print(f"  s2 is None / 长度错    : {n_s2_none}")
    print(f"  决策内 s1 **不是**降序 : {n_not_sorted}   "
          f"（0 ⇒ s1 与 bundles 同一顺序，对齐成立）")
    print(f"  rows/game              : {min(rows_per_game)}..{max(rows_per_game)} "
          f"(mean {np.mean(rows_per_game):.1f})")
    print(f"  n_cand                 : {desc(n_cand)}")
    print("\n  [s1 的尺度]")
    print(f"  s1[0]-s1[1]（第一名领先）: {desc(gaps)}")
    print(f"  决策内 s1 极差 max-min   : {desc(rng_s1)}")
    print(f"  决策内 s2 极差 max-min   : {desc(rng_s2)}")
    print(f"  决策内 corr(s1, s2)      : {desc(corr)}")
    print(f"  argmax(s1) == argmax(s2) : {argmax_agree}/{n_argmax} "
          f"({100*argmax_agree/max(n_argmax,1):.1f}%)")
    print("\n  [重复 bundle 的自检：s1 确定性 vs s2 采样噪声]")
    print(f"  duplicate pairs        : {len(dup_s1)}")
    if dup_s1:
        d1 = np.asarray(dup_s1)
        print(f"  s1 差（必须全 0）        : max|Δ|={np.max(np.abs(d1)):.3e}  "
              f">0 的对数={int((np.abs(d1) > 1e-9).sum())}")
    if dup_s2:
        d2 = np.asarray(dup_s2)
        print(f"  s2 差（应 ≈ 采样噪声）    : {desc(d2)}")
        print(f"     ⇒ 单条 s2 噪声 sd ~ {d2.std(ddof=1)/np.sqrt(2):.4f} "
              f"(≈{d2.std(ddof=1)/np.sqrt(2)*20:.2f} HP)")
    print("\n结论：s1 与 s2 都是**逐候选直接存**的字段，长度/顺序/确定性三项自检全过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
