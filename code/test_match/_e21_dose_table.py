# -*- coding: utf-8 -*-
"""E21 协议（**goal-bias + 奖励双开**）下的 β 剂量表：`r_aux_std/adv_std` + `Σ|r_aux|/Σ|r_true|`。

用法：`P -u code/test_match/_e21_dose_table.py [root]`（默认 `training_history/_e21_calib`）
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    root = REPO / (argv[0] if argv else "training_history/_e21_calib")
    rows = []
    for d in sorted(root.glob("beta_*")):
        f = d / "train.jsonl"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8").splitlines()[0])
        rs, ad = r.get("explore_r_aux_std"), r.get("adv_std")
        ratio = (float(rs) / float(ad)) if rs and ad else float("nan")
        ra = float("nan")
        cb = d / "explore_bonus.csv"
        if cb.exists():
            with cb.open(encoding="utf-8") as fh:
                ra = float(next(csv.DictReader(fh))["ratio"])
        rows.append((float(r.get("explore_beta") or 0.0),
                     float(r.get("explore_beta_eps") or r.get("explore_eps") or 0.0),
                     rs, ad, ratio, ra))
    rows.sort()
    print("| β | ε_f | r_aux_std | adv_std | **r_aux_std/adv_std** | Σ|r_aux|/Σ|r_true| | 判定（10-25%） |")
    print("|---|---|---|---|---|---|---|")
    for b, e, rs, ad, ratio, ra in rows:
        if ratio != ratio:
            v = "—"
        elif 0.10 <= ratio <= 0.25:
            v = "✅ **命中**"
        elif ratio < 0.10:
            v = "⬇ 欠剂量（%.1f%%）" % (100 * ratio)
        else:
            v = "⬆ 过剂量（%.1f%%）" % (100 * ratio)
        print("| %g | %g | %.4f | %.4f | **%.2f%%** | %.3e | %s |"
              % (b, e, rs or 0.0, ad or 0.0, 100 * ratio, ra, v))
    hit = [r for r in rows if 0.10 <= r[4] <= 0.25]
    if hit:
        pick = min(hit, key=lambda t: abs(t[4] - 0.175))
        print("\n- **建议 β = %g**（%.2f%%）" % (pick[0], 100 * pick[4]))
    elif rows:
        print("\n- ⚠️ 没有 β 落在 10-25%%；按比例外推：β ≈ %.1f 命中 15%%"
              % (rows[-1][0] * 0.15 / rows[-1][4] if rows[-1][4] else float("nan")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
