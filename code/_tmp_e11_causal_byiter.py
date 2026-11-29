"""逐局 CSV：按 iter 段拆「是否终局 / 谁赢 / hp_diff」（A1 因果读数的稳健性检查；临时工具）。"""
import csv
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
rows = list(csv.DictReader(open(d / "goal_bias_games.csv", encoding="utf-8")))
print(f"{d.name}: {len(rows)} 局")


def block(rs, tag):
    n = max(len(rs), 1)
    term = sum(1 for r in rs if r["winner"] != "")
    w0 = sum(1 for r in rs if r["winner"] == "0")
    w1 = sum(1 for r in rs if r["winner"] == "1")
    hp = np.asarray([float(r["hp_diff"]) for r in rs if r["hp_diff"] not in ("", "nan")])
    print(f"  {tag:<14} n={len(rs):<4} 终局率 {100.0 * term / n:5.1f}% | "
          f"座0胜 {100.0 * w0 / n:5.1f}% 座1胜 {100.0 * w1 / n:5.1f}% | "
          f"hp_diff {hp.mean():+.2f}±{2 * hp.std(ddof=1) / np.sqrt(hp.size):.2f}")


for lo in (0, 10, 20, 30):
    hi = lo + 9
    rs = [r for r in rows if lo <= int(r["iter"]) <= hi]
    print(f"iter {lo}-{hi}:")
    block([r for r in rs if r["biased"] == "0"], "无偏")
    block([r for r in rs if r["biased"] == "1"], "被偏置")
    for g in ("5", "8", "9"):
        block([r for r in rs if r["biased"] == "1" and r["goal_cls"] == g], f"目标{g}")
