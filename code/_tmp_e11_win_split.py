"""逐局 CSV 的胜率/AHP 拆分（A1 的因果读数补充；临时工具）。"""
import csv
import sys
from pathlib import Path

import numpy as np

p = Path(sys.argv[1]) / "goal_bias_games.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))


def stats(rs, tag):
    n = len(rs)
    w0 = sum(1 for r in rs if r["winner"] == "0")
    w1 = sum(1 for r in rs if r["winner"] == "1")
    dr = sum(1 for r in rs if r["winner"] == "")
    hp = np.asarray([float(r["hp_diff"]) for r in rs if r["hp_diff"] not in ("", "nan")])
    print(f"{tag:<18} n={n:<4} 座位0胜 {w0:>3}（{100.0 * w0 / max(n, 1):5.1f}%） "
          f"座位1胜 {w1:>3}（{100.0 * w1 / max(n, 1):5.1f}%） 平 {dr:>2} | "
          f"hp_diff 均值 {hp.mean():+.2f}（se {hp.std(ddof=1) / np.sqrt(hp.size):.3f}）")


print(f"{p.parent.name}: 共 {len(rows)} 局")
stats([r for r in rows if r["biased"] == "0"], "无偏局（对照）")
stats([r for r in rows if r["biased"] == "1"], "全部被偏置局")
for g in sorted({r["goal_cls"] for r in rows if r["biased"] == "1"}):
    stats([r for r in rows if r["biased"] == "1" and r["goal_cls"] == g],
          f"目标 {g}")
print("\n5 个关键 logits（被偏置局实测，逐局一行应完全一致）：")
seen = {}
for r in rows:
    if r["biased"] == "1":
        key = (r["goal_cls"], r["lg_target"], r["lg_parent"], r["lg_hold"], r["lg_down"], r["lg_light"])
        seen[key] = seen.get(key, 0) + 1
for k, v in sorted(seen.items()):
    print(f"  目标 {k[0]}: 目标={k[1]} 父类={k[2]} HOLD={k[3]} DOWN={k[4]} 闪={k[5]}  （{v} 局）")
