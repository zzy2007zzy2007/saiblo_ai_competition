# -*- coding: utf-8 -*-
"""逐 iter 的剂量读数（`explore_dose_ratio_pct` / `explore_dose_std_pct` / `explore_over_r`）。

用途：审计 R1 修完后（`--explore-f-shift K`）判断"剂量到底塌不塌"。
用法：`P -u code/test_match/_dose_series.py [dir]`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    d = Path(argv[0]) if argv else Path("training_history/ppo_v3_e22_fshift50")
    d = d if d.is_absolute() else (REPO / d)
    f = d / "train.jsonl"
    if not f.exists():
        print("no train.jsonl: %s" % f)
        return 1
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("| iter | ratio Σ|r_aux|/Σ|r_true| (%) | std r_aux/adv (%) | over_r | β | f_shift | upg_l2 | coins_p90 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ratio = r.get("explore_dose_ratio_pct")
        if ratio is None and r.get("explore_over_r") is not None:
            ratio = 100.0 * float(r["explore_over_r"])
        std = r.get("explore_dose_std_pct")
        print("| %d | %s | %s | %s | %s | %s | %s | %s |"
              % (r["iter"],
                 ("**%.3f**" % ratio) if ratio is not None else "—",
                 ("%.2f" % std) if std is not None else "—",
                 ("%.4f" % r["explore_over_r"]) if r.get("explore_over_r") is not None else "—",
                 r.get("explore_beta"), r.get("explore_f_shift"),
                 r.get("upg_l2"), r.get("coins_p90")))
    v = [float(r["explore_dose_ratio_pct"]) for r in rows if r.get("explore_dose_ratio_pct") is not None]
    if v:
        print("\n- ratio：iter0 = **%.1f%%**、中位 = **%.2f%%**、末 iter = **%.2f%%**、最小 = **%.2f%%**"
              % (v[0], sorted(v)[len(v) // 2], v[-1], min(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
