# -*- coding: utf-8 -*-
"""E20 β 标定表：从 `training_history/_e20_calib/beta_*` 的 1-iter jsonl 读剂量指标。

口径（父 agent 给的）：**`r_aux_std / adv_std` 落在 10-25%** 才算够剂量；
辅以 `Σ|r_aux| / Σ|r_true|`（历史 β=0.1、ε=0.2 时只有 2.4e-3 ⇒ 欠剂量）。

用法：`P -u code/test_match/_e20_beta_table.py`
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "training_history/_e20_calib"


def main() -> int:
    import csv

    rows = []
    for d in sorted(ROOT.glob("beta_*")):
        f = d / "train.jsonl"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8").splitlines()[0])
        beta = float(r.get("explore_beta") or 0.0)
        eps = float(r.get("explore_eps") or float("nan"))
        aux_std = r.get("explore_r_aux_std")
        adv_std = r.get("adv_std")
        ratio_std = (float(aux_std) / float(adv_std)) if aux_std and adv_std else float("nan")
        # `Σ|r_aux|/Σ|r_true|` 只在 `explore_bonus.csv` 里有（jsonl 不含这两个绝对和）
        ratio_abs, amean = float("nan"), r.get("explore_r_aux_abs_mean")
        cb = d / "explore_bonus.csv"
        if cb.exists():
            with cb.open(encoding="utf-8") as fh:
                rec = next(csv.DictReader(fh))
            ratio_abs = float(rec["ratio"])
            amean = float(rec["r_aux_abs_mean"])
        rows.append((beta, eps, aux_std, adv_std, ratio_std, ratio_abs, amean))
    rows.sort()
    print("| β | ε | r_aux_std | adv_std | **r_aux_std/adv_std** | **Σ|r_aux|/Σ|r_true|** | "
          "r_aux \\|mean\\| | 判定（目标 10-25%） |")
    print("|---|---|---|---|---|---|---|---|")
    for beta, eps, aux_std, adv_std, rs, ra, amean in rows:
        if rs != rs:                       # NaN
            verdict = "—"
        elif 0.10 <= rs <= 0.25:
            verdict = "✅ **命中**"
        elif rs < 0.10:
            verdict = "⬇ 欠剂量（%.1f%%）" % (100 * rs)
        else:
            verdict = "⬆ 过剂量（%.1f%%）" % (100 * rs)
        print("| %g | %g | %s | %s | **%.2f%%** | %s | %s | %s |"
              % (beta, eps,
                 "%.4f" % aux_std if aux_std is not None else "—",
                 "%.4f" % adv_std if adv_std is not None else "—",
                 100 * rs if rs == rs else float("nan"),
                 ("%.3e" % ra) if ra == ra else "—",
                 "%.4f" % amean if amean is not None else "—", verdict))
    if rows:
        hit = [r for r in rows if 0.10 <= r[4] <= 0.25]
        pick = min(hit, key=lambda t: abs(t[4] - 0.175)) if hit else max(rows, key=lambda t: t[4])
        print("\n- **建议 β = %g**（r_aux_std/adv_std = %.2f%%、Σ|r_aux|/Σ|r_true| = %.3e）%s"
              % (pick[0], 100 * pick[4], pick[5],
                 "" if hit else "⚠️ 没有 β 落在 10-25%，取最接近上界的一个，需在文档里写明"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
