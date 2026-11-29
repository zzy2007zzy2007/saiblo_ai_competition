# -*- coding: utf-8 -*-
"""从 `goal_bias_games.csv` **重建逐 iter 的机制汇总**（当 `train.jsonl` 丢了时的补救）。

E30 的 `train.jsonl` 被我的后处理脚本误删（`_fix_jsonl_nan.py` 的 `--inplace` 分支把 dst==src 之后
又 `unlink` 了）。`goal_bias_games.csv` / ckpt / `explore_*.csv` 都还在 ⇒ 至少能重建出**每 iter 的**：
局数、none 局数、`upg_l2`/`upg_sniper` 合计、HOLD 均值、`p_eff`。

用法：`P -u code/test_match/_rebuild_iter_summary.py <run_dir>`
输出：`<run_dir>/iter_summary_rebuilt.csv`（并打印前几行）
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    d = Path((argv or sys.argv[1:])[0])
    d = d if d.is_absolute() else (REPO / d)
    f = d / "goal_bias_games.csv"
    if not f.exists():
        print("❌ 没有 %s" % f)
        return 2
    agg: dict[int, dict] = defaultdict(lambda: {"n": 0, "none": 0, "l2": 0, "snp": 0,
                                                "hold_sum": 0.0, "p": 0.0, "biased": 0})
    with open(f, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            it = int(r["iter"])
            a = agg[it]
            a["n"] += 1
            if not r.get("goal_cls"):
                a["none"] += 1
            else:
                a["biased"] += 1
            a["l2"] += int(r.get("upg_l2") or 0)
            a["snp"] += int(r.get("upg_sniper") or 0)
            a["hold_sum"] += float(r.get("hold_pct") or 0.0)
            a["p"] = float(r.get("p_eff") or 0.0)
    out = d / "iter_summary_rebuilt.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iter", "games", "biased", "none", "upg_l2", "upg_sniper", "hold_pct_mean", "p_eff"])
        for it in sorted(agg):
            a = agg[it]
            w.writerow([it, a["n"], a["biased"], a["none"], a["l2"], a["snp"],
                        round(a["hold_sum"] / max(a["n"], 1), 3), round(a["p"], 6)])
    print("→ %s（%d 个 iter）" % (out, len(agg)))
    print()
    print("| iter | 局数 | 有偏 | none | `upg_l2` | `upg_sniper` | HOLD% | `p_eff` |")
    print("|---|---|---|---|---|---|---|---|")
    for it in sorted(agg)[:12]:
        a = agg[it]
        print("| %d | %d | %d | %d | %d | %d | %.1f | %.4f |"
              % (it, a["n"], a["biased"], a["none"], a["l2"], a["snp"],
                 a["hold_sum"] / max(a["n"], 1), a["p"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
