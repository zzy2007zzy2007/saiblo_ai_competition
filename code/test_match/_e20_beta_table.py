# -*- coding: utf-8 -*-
"""E20 β 标定表：从 `training_history/_e20_calib/beta_*` 的 jsonl 读剂量指标。

口径（父 agent 给的）：**`r_aux_std / adv_std` 落在 10-25%** 才算够剂量；
辅以 `Σ|r_aux| / Σ|r_true|`（历史 β=0.1、ε=0.2 时只有 2.4e-3 ⇒ 欠剂量）。

🔴 **2026-11-26 改口径（审计 R1 / Y8 / G6）**：
* 旧版只读 `splitlines()[0]` ⇒ **iter 0 单点**标定；现在读**全部 iter** 并报 **中位数 / 最小值**
  （判定用中位数）。E20 的 calib 每档只有 1 个 iter ⇒ 中位数 == iter0，但代码不再假定这一点；
* 旧版 `eps = r.get("explore_eps")` 在**ε 分家**之后会读到 goal-bias 的 ε（R2）；现在
  `explore_beta_eps` 优先、再退回 `explore_eps`（后者的值也已修成奖励 ε）。

用法：`P -u code/test_match/_e20_beta_table.py`
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "training_history/_e20_calib"


def _med(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def main() -> int:
    rows = []
    for d in sorted(ROOT.glob("beta_*")):
        f = d / "train.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not recs:
            continue
        r0 = recs[0]
        beta = float(r0.get("explore_beta") or 0.0)
        eps = float(r0.get("explore_beta_eps") or r0.get("explore_eps") or float("nan"))
        std = [float(r["explore_r_aux_std"]) / float(r["adv_std"])
               for r in recs if r.get("explore_r_aux_std") and r.get("adv_std")]
        ratio = [100.0 * float(r["explore_over_r"]) for r in recs if r.get("explore_over_r")]
        rows.append((beta, eps, len(recs), std[0] if std else float("nan"),
                     _med(std), min(std) if std else float("nan"), _med(ratio)))
    rows.sort()
    print("| β | ε | n_iter | iter0 std | **中位 std（判定）** | 最小 std | **中位 Σ|r_aux|/Σ|r_true|** | "
          "判定（目标 10-25%） |")
    print("|---|---|---|---|---|---|---|---|")
    for beta, eps, n, s0, med, lo, ra in rows:
        if med != med:
            verdict = "—"
        elif 0.10 <= med <= 0.25:
            verdict = "✅ **命中**"
        elif med < 0.10:
            verdict = "⬇ 欠剂量（%.1f%%）" % (100 * med)
        else:
            verdict = "⬆ 过剂量（%.1f%%）" % (100 * med)
        print(f"| {beta:g} | {eps:g} | {n} | {100 * s0:.2f}% | **{100 * med:.2f}%** | "
              f"{100 * lo:.2f}% | {ra:.3e} | {verdict} |")
    if rows:
        hit = [r for r in rows if 0.10 <= r[4] <= 0.25]
        pick = min(hit, key=lambda t: abs(t[4] - 0.175)) if hit else max(rows, key=lambda t: t[4])
        print(f"\n- **建议 β = {pick[0]:g}**（中位 std = {100 * pick[4]:.2f}%、"
              f"中位 Σ|r_aux|/Σ|r_true| = {pick[6]:.3e}、比了 {pick[2]} 个 iter）"
              + ("" if hit else " ⚠️ 没有 β 落在 10-25%，取剂量最大的一个，需在文档里写明"))
        print("（⚠️ `r_aux_std/adv_std` 在 r_aux 本身主导 adv_std 时会**饱和**："
              "E21 的 calib 里 β=8/12/20 的该指标都是 ~4.95%，而 Σ|r_aux|/Σ|r_true| 从 170% 涨到 426% "
              "⇒ 大 β 时应当以 Σ 口径为准）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
