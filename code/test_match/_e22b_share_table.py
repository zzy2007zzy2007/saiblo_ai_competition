# -*- coding: utf-8 -*-
"""share 口径的 β → 剂量表：`100·r_aux_std/adv_std_env`（父 agent 2026-11-26 定的新口径）。

用法：`P -u code/test_match/_e22b_share_table.py [root]`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    root = REPO / (argv[0] if argv else "training_history/_e22b_calib")
    rows = []
    for d in sorted(root.glob("beta_*")):
        f = d / "train.jsonl"
        if not f.exists():
            continue
        lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        r = json.loads(lines[-1])          # ⚠️ 取**最后一条**（目录可能被多次续跑追加）
        rs = r.get("explore_r_aux_std")
        ae = r.get("adv_std_env")
        av = r.get("adv_std")
        pct = (100.0 * float(rs) / float(ae)) if rs and ae else float("nan")
        b = r.get("explore_beta")
        if b is None:
            continue
        rows.append((float(b), rs, ae, av, pct,
                     r.get("explore_r_aux_max"), r.get("upg_l2")))
    rows.sort(key=lambda t: t[0])
    print("| β | r_aux_std | **adv_std_env**（分母，只用 r_env） | adv_std（含 r_aux，仅供对照） | "
          "**dose_std_env** | max r_aux | upg_l2 | 判定（10-25%） |")
    print("|---|---|---|---|---|---|---|---|")
    for b, rs, ae, av, pct, mx, l2 in rows:
        if pct != pct:
            verdict = "—"
        elif 10.0 <= pct <= 25.0:
            verdict = "✅ **命中**"
        elif pct < 10.0:
            verdict = "⬇ 欠剂量"
        else:
            verdict = "⬆ 过剂量"
        print("| %g | %s | %s | %s | **%.3f%%** | %s | %s | %s |"
              % (b, ("%.5f" % rs) if rs else "—", ("%.3f" % ae) if ae else "—",
                 ("%.3f" % av) if av else "—", pct,
                 ("%.4f" % mx) if mx is not None else "—", l2, verdict))
    ok = [r for r in rows if 10.0 <= r[4] <= 25.0]
    if ok:
        pick = min(ok, key=lambda t: abs(t[4] - 17.5))
        print("\n- **建议 β = %g**（dose_std_env = %.2f%%）" % (pick[0], pick[4]))
    elif rows:
        b, rs, ae, av, pct = rows[-1][:5]
        if pct == pct and pct > 0:
            print("\n- 没有 β 落在 10-25%%；按**线性**外推（r_aux ∝ β）⇒ β ≈ **%.4g** 命中 17.5%%"
                  % (b * 17.5 / pct))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
