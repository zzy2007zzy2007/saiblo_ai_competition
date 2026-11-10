"""事件研究（补充）：K 臂的 BUILD / DOWNGRADE 之后 8 回合，我方蚁/敌方蚁/我方塔数怎么变。

用于检验"K_ANT 奖励的是'我方蚁多'"这条通道：如果 BUILD 之后我方蚁显著上升（塔产蚁），
而 DOWNGRADE 之后下降，就说明 `K_ANT·(我方−敌方)` 实际在奖励"**建塔**"，不是"杀蚁"。
"""
from __future__ import annotations

import re
import statistics as S
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OP = re.compile(r"([A-Z_]+)\(")
RE_ANTS = re.compile(r"\[round (\d+)\] ants=\[(.*)\]")
RE_TOW = re.compile(r"\[round (\d+)\] towers=\[(.*)\]")

GD = Path("match_results/leaf_ant_k_only_vs_incumbent_ab_20261107/g3_kant144")
PD = Path("training_history/progress/g3_kant144_20261110_111531")
H = 8

rows = []
for f in sorted(PD.glob("az_progress_seed*.txt")):
    m = re.search(r"seed(\d+)_", f.name)
    s = re.search(r"_p(\d)\.txt$", f.name)
    if not (m and s):
        continue
    seed, a = int(m.group(1)), int(s.group(1))
    lg = GD / f"seed{seed}_p{a}.log"
    if not lg.exists():
        continue
    P = {}
    for ln in f.open(encoding="utf-8", errors="replace"):
        mm = RE_PROG.search(ln)
        if mm:
            P[int(mm.group(1))] = (RE_OP.findall(mm.group(6)), RE_OP.findall(mm.group(7)))
    ants, tow = {}, {}
    for ln in lg.open(encoding="utf-8", errors="replace"):
        mm = RE_ANTS.search(ln)
        if mm:
            ants[int(mm.group(1))] = [
                (int(p), int(h)) for (_i, p, _x, _y, h) in
                re.findall(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+)", mm.group(2))]
            continue
        mm = RE_TOW.search(ln)
        if mm:
            tow[int(mm.group(1))] = [
                int(p) for (_i, p, _x, _y, _t, _h) in
                re.findall(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)", mm.group(2))]
    b = 1 - a
    for r in sorted(P):
        ops = P[r][a]
        kind = "DOWN" if "DOWNGRADE" in ops else ("BUILD" if "BUILD" in ops else None)
        if kind is None or r not in ants or (r + H) not in ants:
            continue
        oa0 = sum(1 for (p, _h) in ants[r] if p == a)
        oa1 = sum(1 for (p, _h) in ants[r + H] if p == a)
        ea0 = sum(1 for (p, _h) in ants[r] if p == b)
        ea1 = sum(1 for (p, _h) in ants[r + H] if p == b)
        t0 = sum(1 for p in tow.get(r, []) if p == a)
        t1 = sum(1 for p in tow.get(r + H, []) if p == a)
        rows.append((kind, oa1 - oa0, ea1 - ea0, t1 - t0))

print(f"{len(rows)} 个事件（horizon={H} 回合）")
print(f"{'act':<7}{'n':>6}{'d_own_ants':>12}{'d_enemy_ants':>14}{'d_own_towers':>14}")
for k in ("DOWN", "BUILD"):
    rs = [r for r in rows if r[0] == k]
    if rs:
        print(f"{k:<7}{len(rs):>6}"
              f"{S.mean([r[1] for r in rs]):>+12.2f}"
              f"{S.mean([r[2] for r in rs]):>+14.2f}"
              f"{S.mean([r[3] for r in rs]):>+14.2f}")
        print(f"        own ants up in {sum(1 for r in rs if r[1] > 0)}/{len(rs)}")
