# -*- coding: utf-8 -*-
"""检查 `goal_bias_games.csv` 的 `eta`/`lg_*` 是否与**真正施加的那一行**同源（审计 §②）。

用法：`P -u code/test_match/_check_csv_lg.py <run_dir>`
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv=None):
    d = Path((argv or sys.argv[1:])[0])
    d = d if d.is_absolute() else (REPO / d)
    f = d / "goal_bias_games.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    b = [r for r in rows if r.get("biased") == "1"]
    n = [r for r in rows if r.get("biased") == "0"]
    print("偏置局 %d / 全部 %d" % (len(b), len(rows)))
    print("目标分布:", Counter(r["goal_name"] for r in b).most_common(5))
    if b:
        print("偏置局 HOLD%% 均值: %.1f" % (sum(float(r["hold_pct"] or 0) for r in b) / len(b)))
        print()
        print("前 5 个偏置行（goal / eta / lg_target / lg_hold / lg_down）:")
        for r in b[:5]:
            print("  %-16s eta=%-10s lg_target=%-10s lg_hold=%-10s lg_down=%s"
                  % (r["goal_name"], r["eta"], r["lg_target"], r["lg_hold"], r["lg_down"]))
        # 目标 8 的 lg_target 应该在 +7.2 附近（η 只乘一次）
        e8 = [float(r["lg_target"]) for r in b if r["goal_cls"] == "8" and r["lg_target"]]
        if e8:
            print("\n目标 8 的 lg_target: n=%d、min=%.4f、max=%.4f、均值=%.4f"
                  % (len(e8), min(e8), max(e8), sum(e8) / len(e8)))
            print("  ⇒ 应 ≈ +7.22（**不是 +95**）；若 ≈95 ⇒ η 还在乘两次")
    if n:
        print("\nnone 行的 lg_target/lg_hold（**应全为空**，否则偏置漏进了 none 局）:")
        bad = [r for r in n if (r.get("lg_target") or "") != "" or (r.get("lg_hold") or "") != ""]
        print("  %d 个 none 行里，有 lg_* 的 = %d" % (len(n), len(bad)))
        if bad:
            print("  ❌ 例子:", [(r["lg_target"], r["lg_hold"]) for r in bad[:3]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
