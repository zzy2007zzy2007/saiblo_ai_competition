# -*- coding: utf-8 -*-
"""E21 协议（**goal-bias + 奖励双开**）下的 β 剂量表：`r_aux_std/adv_std` + `Σ|r_aux|/Σ|r_true|`。

🔴 **2026-11-26 改口径（审计 R1 / Y8）**：旧版只读 `splitlines()[0]`（= **iter 0 单行**）⇒
标出来的 β 只在前 1–2 个 iter 成立（E20 的 15.73% 只在 iter 0，同一 β 在 E21 的 iter 0 是 5.00%，
之后中位数 0.39%）。现在读**全部 iter**，报 **中位数 / 最小值 / 均值**，判定**只看中位数**
（iter 0 单独列出来做对照，因为它是"计数还没涨起来"的特例）。

用法：`P -u code/test_match/_e21_dose_table.py [root]`（默认 `training_history/_e21_calib`）
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _stats(xs: list[float]) -> tuple[float, float, float]:
    """(median, min, mean)；空 ⇒ NaN。"""
    if not xs:
        return (float("nan"),) * 3
    s = sorted(xs)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return med, s[0], sum(s) / n


def main(argv: list[str] | None = None) -> int:
    root = REPO / (argv[0] if argv else "training_history/_e21_calib")
    rows = []
    for d in sorted(root.glob("beta_*")):
        f = d / "train.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not recs:
            continue
        # ⚠️ 奖励 ε：`explore_beta_eps` 优先（分家后 `explore_eps` 也已修成奖励 ε，双保险）
        eps = float(recs[0].get("explore_beta_eps") or recs[0].get("explore_eps") or 0.0)
        beta = float(recs[0].get("explore_beta") or 0.0)
        std = [100.0 * float(r["explore_r_aux_std"]) / float(r["adv_std"])
               for r in recs if r.get("explore_r_aux_std") and r.get("adv_std")]
        ratio = [100.0 * float(r["explore_over_r"]) for r in recs if r.get("explore_over_r")]
        med, lo, mean = _stats(std)
        med_r, lo_r, mean_r = _stats(ratio)
        rows.append((beta, eps, len(recs), std[0] if std else float("nan"),
                     med, lo, mean, med_r, lo_r, mean_r))
    rows.sort()
    print("| β | ε_f | n_iter | **iter0 std%** | **中位 std%（判定）** | 最小 std% | 均值 std% | "
          "中位 Σ\\|r\\|/Σ\\|r_true\\| | 最小 | 判定（中位 10-25%） |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for b, e, n, s0, med, lo, mean, mr, lr, mean_r in rows:
        if med != med:
            v = "—"
        elif 0.10 <= med / 100.0 <= 0.25:
            v = "✅ **命中**"
        elif med / 100.0 < 0.10:
            v = "⬇ 欠剂量"
        else:
            v = "⬆ 过剂量"
        print(f"| {b:g} | {e:g} | {n} | {s0:.2f}% | **{med:.2f}%** | {lo:.2f}% | {mean:.2f}% | "
              f"{mr:.3e}% | {lr:.3e}% | {v} |")
    hit = [r for r in rows if 0.10 <= r[4] / 100.0 <= 0.25]
    if hit:
        pick = min(hit, key=lambda t: abs(t[4] - 17.5))
        print(f"\n- **建议 β = {pick[0]:g}**（中位 std = {pick[4]:.2f}%，"
              f"iter0 = {pick[3]:.2f}%，比了 {pick[2]} 个 iter）")
    elif rows:
        best = max(rows, key=lambda t: t[4])
        print(f"\n- ⚠️ 没有 β 的中位 std 落在 10-25%%（最大 {best[4]:.2f}% @ β={best[0]:g}）；"
              f"按线性外推 β ≈ {best[0] * 0.175 / (best[4] / 100.0):.2f} 命中 17.5%"
              f"（**β 与剂量线性**，但绝对量级要同时看 Σ|r|/Σ|r_true|）")
    if rows:
        print("\n（口径：剂量 = `100·r_aux_std/adv_std`，逐 iter 算，判定用**中位数**；"
              "`iter0` 单独列出 = 计数还没涨起来的特例，**不要**再用它标定）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
