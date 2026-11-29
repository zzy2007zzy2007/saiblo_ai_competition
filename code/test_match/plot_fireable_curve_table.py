"""从 probe JSON 里抽"90 币附近的均值曲线"与分组台阶读数（报告用表）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "match_results" / "fireable_retrain_20261107"
TAGS = ["baseline", "A42", "B66m1", "C66m2", "S_m0", "S_m1", "S_m2"]

print("## 90 币附近的均值曲线（consistent 口径，单位 HP；只列 70..110 的每 4 币）")
for tag in TAGS:
    p = DIR / f"probe_{tag}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    grid, mc = d["grid"], d["consistent"]["mean_curve"]
    pts = " ".join(f"{int(grid[i])}:{mc[i] * 20:+.2f}"
                   for i in range(len(grid)) if 70 <= grid[i] <= 110 and int(grid[i]) % 4 == 2)
    print(f"\n[{tag}] 曲线 {pts}")

print("\n\n## 分组台阶（consistent 口径）")
print(f"{'tag':<9} {'组':<7} {'jump@90[HP]':>12} {'step_ratio':>11} {'p75':>7} {'>1.5×占比':>9}")
for tag in TAGS:
    p = DIR / f"probe_{tag}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    for gname in ("cd0", "cdpos", "overall"):
        g = d["consistent"][gname]
        if g is None:
            continue
        print(f"{tag:<9} {gname:<7} {g['jump_hp_med']:>+12.4f} {g['step_ratio_med']:>11.2f} "
              f"{g['step_ratio_p75']:>7.2f} {g['frac_step_gt15'] * 100:>8.0f}%")
