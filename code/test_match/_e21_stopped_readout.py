# -*- coding: utf-8 -*-
"""E21（两阶段同时开，**跑到 iter 35 就被 s1hp 守卫打断**）的三条读数（**纯读盘**）。

用户 2026-11-26 00:1x 要求的三条：
  ① 逐 iter 的 `upg_l2`（**不是**累计），特别是 iter 25-33 段
  ② `none` 组 vs 有偏局 分别的 `upg_l2` / `upg_sniper`
  ③ `coins_p90` 在有偏局 vs none 组的**分布对比**
     ⚠️ **日志里没有逐局的 coins**（`goal_bias_games.csv` 只有 hp/rounds/decisions/upg_*/hold_pct）
     ⇒ 这一条**做不了**；本脚本给两个可替代的读盘证据：
       (a) 逐 iter 的 `coins_p50/p90`（**全体局**）与同一 iter 的 `none%`
       (b) `goal_bias_classes.csv` 里**类 8 的 `n_avail`**（= "SNIPER 可用的决策点数"，全体的供给指标）
     并明确标注"不是分组口径"。

用法：`P -u code/test_match/_e21_stopped_readout.py`
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D = REPO / "training_history/ppo_v3_e21_both_long_stopped"


def main() -> int:
    import pandas as pd

    rows = [json.loads(l) for l in (D / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    g = pd.read_csv(D / "goal_bias_games.csv")
    cl = pd.read_csv(D / "goal_bias_classes.csv")

    print("# E21 三条读数（`training_history/ppo_v3_e21_both_long_stopped/`，%d iter）" % len(rows))
    print()

    # ① 逐 iter upg_l2
    print("## ① 逐 iter `upg_l2`（**不是累计**）")
    print()
    print("| iter | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    v = [int(r.get("upg_l2") or 0) for r in rows]
    print("| `upg_l2` | " + " | ".join(str(x) for x in v[:18]) + " |")
    print("| iter | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 | 34 | 35 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("| `upg_l2` | " + " | ".join(str(x) for x in v[18:36]) + " |")
    print()
    seg = [x for x in v if x is not None]
    print("- Σ = **%d**；iter 0-7 = **%d**、iter 8-24 = **%d**、**iter 25-35 = %d（均值 %.2f/iter）**"
          % (sum(seg), sum(seg[:8]), sum(seg[8:25]), sum(seg[25:]), sum(seg[25:]) / max(len(seg[25:]), 1)))
    print("- 逐 iter 的中位数 = **%.1f**；>0 的 iter 数 = **%d/%d**"
          % (float(pd.Series(seg).median()), sum(1 for x in seg if x > 0), len(seg)))
    print()

    # ② none vs 有偏
    print("## ② `none` 组 vs 有偏局")
    print()
    g2 = g.assign(grp=g.biased.map({0: "none", 1: "biased"}))
    agg = g2.groupby("grp").agg(
        n=("upg_l2", "size"),
        l2_pos=("upg_l2", lambda s: int((s > 0).sum())), l2_sum=("upg_l2", "sum"),
        l2_max=("upg_l2", "max"),
        snp_pos=("upg_sniper", lambda s: int((s > 0).sum())), snp_sum=("upg_sniper", "sum"),
        hold=("hold_pct", "mean"), rounds=("rounds", "mean"))
    agg["l2_per_game"] = agg.l2_sum / agg.n
    print(agg.to_string())
    print()
    n0 = agg.loc["none", "n"]
    print("- **none 组 %d 局、`upg_l2>0` = %d 局、Σ = %d** ⇒ 每局 %.3f 次"
          % (n0, agg.loc["none", "l2_pos"], agg.loc["none", "l2_sum"], agg.loc["none", "l2_per_game"]))
    # Wilson 上界
    import math
    k, n = int(agg.loc["none", "l2_pos"]), int(n0)
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    print("- none 组发生率 = **%.3f%%**，Wilson 95%% 上界 = **%.3f%%**" % (100 * p, 100 * hi))
    print()
    print("### 按目标分组的 `upg_l2`（有偏局）")
    print()
    sub = g[g.biased == 1]
    by = sub.groupby("goal_name").agg(n=("upg_l2", "size"),
                                     l2_pos=("upg_l2", lambda s: int((s > 0).sum())),
                                     l2_sum=("upg_l2", "sum"),
                                     snp_sum=("upg_sniper", "sum"))
    by["l2_per_game"] = by.l2_sum / by.n
    print(by.to_string())
    print()

    # ③ coins：分组做不了，给替代
    print("## ③ `coins`：**分组口径做不了**（日志里没有逐局 coins）")
    print()
    print("`goal_bias_games.csv` 的列：`%s`" % ", ".join(g.columns))
    print("⇒ 没有 `coins` 列；`train.jsonl` 的 `coins_p50/p90` 是**该 iter 全体决策点**的口径。")
    print()
    print("### 可替代 (a)：逐 iter 的 `coins_p50/p90`（全体局）+ 同 iter 的 `none%`")
    print()
    print("| iter | none% | coins_p50 | coins_p90 | coins_ge90% | upg_l2 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print("| %d | %.1f | %.1f | %.1f | %.1f | %d |"
              % (r["iter"], r.get("goal_bias_none_pct", float("nan")),
                 r.get("coins_p50", float("nan")), r.get("coins_p90", float("nan")),
                 r.get("coins_ge90_pct", float("nan")), r.get("upg_l2", 0)))
    print()
    print("### 可替代 (b)：`goal_bias_classes.csv` 里**类 8（SNIPER）的 `n_avail`**（全体决策点口径）")
    print()
    c8 = cl[cl.cls == 8].set_index("iter")
    print("| iter | n_avail(cls8) | n_chosen(cls8) | adopt% |")
    print("|---|---|---|---|")
    for it in list(c8.index)[:12]:
        rr = c8.loc[it]
        print("| %d | %d | %d | %.2f |" % (it, rr.n_avail, rr.n_chosen, rr.adopt_pct))
    print("| … | … | … | … |")
    for it in list(c8.index)[-6:]:
        rr = c8.loc[it]
        print("| %d | %d | %d | %.2f |" % (it, rr.n_avail, rr.n_chosen, rr.adopt_pct))
    print()
    print("- `n_avail(cls8)` 合计 = **%d**（%d iter，%.2f/iter）⇒ 这是**供给**的直接读数"
          % (int(c8.n_avail.sum()), len(c8), float(c8.n_avail.mean())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
