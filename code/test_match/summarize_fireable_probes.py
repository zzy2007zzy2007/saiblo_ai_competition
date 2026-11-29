"""把 `match_results/fireable_retrain_20261107/probe_*.json` 汇成一张表（报告用）。"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted(glob.glob(str(ROOT / "match_results" / "fireable_retrain_20261107" / "probe_*.json")))

hdr = ["tag", "mode", "口径", "step_ratio", "p75", "jumpHP", "cd0_step", "cd>0_step",
       "cd条件比(链式)", "cd条件比(纯槽)", "钉cd比", "钉cd台阶比", "ΔV闪电HP", "n"]
rows = []
for p in FILES:
    d = json.load(open(p, encoding="utf-8"))
    if d["tag"].startswith("_"):
        continue
    for fm in ("raw", "consistent"):
        r = d[fm]
        k = r["overall"]
        rows.append([
            d["tag"], d["fireable_mode"], fm,
            f"{k['step_ratio_med']:.2f}", f"{k['step_ratio_p75']:.2f}",
            f"{k['jump_hp_med']:+.4f}",
            f"{r['cd0']['step_ratio_med']:.2f}", f"{r['cdpos']['step_ratio_med']:.2f}",
            f"{r['cd_cond_ratio_chain']:.2f}", f"{r['cd_cond_ratio']:.2f}",
            f"{d['cd_pinned_ratio']:.2f}",
            (f"{d['cd_pinned_step_ratio']:.2f}"
             if d["cd_pinned_step_ratio"] < 100 else "∞(分母≈0)"),
            (f"{d['dv_lightning_option']['median_hp']:+.3f}"
             if "dv_lightning_option" in d else "-"),
            d["dv_lightning_option"]["n"] if "dv_lightning_option" in d else "-",
        ])

w = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0)) for i, h in enumerate(hdr)]
print("| " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(hdr)) + " |")
print("|" + "|".join("-" * (w[i] + 2) for i in range(len(hdr))) + "|")
for r in rows:
    print("| " + " | ".join(str(v).ljust(w[i]) for i, v in enumerate(r)) + " |")
