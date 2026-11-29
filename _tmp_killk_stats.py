import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

g1 = [7.5, 9, 2.5, 17.5, -6.5, -2.5, -6, -2]
g2 = [-2, -6.5, 3, 18.5, 19, 18.5, 3, -1.5]
g3 = [27.5, 10, 10, -17, 0.5, 12.5, -5.5, 8.5]
wins = {"g1": 10, "g2": 10, "g3": 9}

for nm, v in (("g1(0.01)", g1), ("g2(0.03)", g2), ("g3(0.05)", g3), ("pooled", g1 + g2 + g3)):
    a = np.asarray(v, dtype=float)
    m = a.mean()
    se = a.std(ddof=1) / np.sqrt(len(a))
    tcrit = 2.365 if len(a) == 8 else 2.131
    print(f"{nm:<10} n={len(a):>2} mean={m:+6.2f} se={se:5.2f} t95=[{m-tcrit*se:+6.2f},{m+tcrit*se:+6.2f}]")
tot = sum(wins.values())
print(f"pooled wins {tot}W-{48-tot}L = {100.0*tot/48:.1f}%  (binomial SE ≈ {100.0*(0.25*48)**0.5/48:.1f}pp)")
