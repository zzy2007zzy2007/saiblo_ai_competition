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
        aux_abs = r.get("explore_r_aux_abs_sum")
        true_abs = r.get("r_abs_sum")
        ratio_std = (float(aux_std) / float(adv_std)) if aux_std and adv_std else float("nan")
        ratio_abs = (float(aux_abs) / float(true_abs)) if aux_abs and true_abs else float("nan")
        over_r = r.get("explore_over_r")
        rows.append((beta, eps, aux_std, adv_std, ratio_std, ratio_abs, over_r,
                     r.get("explore_r_aux_abs_mean"), r.get("explore_top")))
    rows.sort()
    print("| β | ε | r_aux_std | adv_std | **r_aux_std/adv_std** | Σ|r_aux|/Σ|r_true| | "
          "r_aux |mean| | 判定（目标 10-25%） |")
    print("|---|---|---|---|---|---|---|---|")
    for beta, eps, aux_std, adv_std, rs, ra, over, amean, top in rows:
        if rs != rs:                       # NaN
            verdict = "—"
        elif 0.10 <= rs <= 0.25:
            verdict = "✅ **命中**"
        elif rs < 0.10:
            verdict = "⬇ 欠剂量（%.1f%%）" % (100 * rs)
        else:
            verdict = "⬆ 过剂量（%.1f%%）" % (100 * rs)
        print("| %g | %g | %s | %s | **%.2f%%** | %.2e | %s | %s |"
              % (beta, eps,
                 "%.4f" % aux_std if aux_std is not None else "—",
                 "%.4f" % adv_std if adv_std is not None else "—",
                 100 * rs if rs == rs else float("nan"),
                 ra if ra == ra else float("nan"),
                 "%.4f" % amean if amean is not None else "—", verdict))
    if rows:
        hit = [r for r in rows if 0.10 <= r[4] <= 0.25]
        pick = min(hit, key=lambda t: abs(t[4] - 0.175)) if hit else max(rows, key=lambda t: t[4])
        print("\n- **建议 β = %g**（r_aux_std/adv_std = %.2f%%）%s"
              % (pick[0], 100 * pick[4],
                 "" if hit else "⚠️ 没有 β 落在 10-25%，取最接近上界的一个，需在文档里写明"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
