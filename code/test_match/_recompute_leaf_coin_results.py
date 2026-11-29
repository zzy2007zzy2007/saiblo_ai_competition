"""补算 `AZAI_LEAF_COIN_ALPHA` 扫描的对局结果（2026-11-02 旧架构，当时分析器 IndexError 没回填）。

A 臂 = flat/unified + COIN_ALPHA（--flat-env），B 臂 = pin（--mcts-env），--paired-sides：
日志名 `seed{N}_p{flat_side}.log` ⇒ flat(A) 坐 p{flat_side}。只读 RESULT 行的 engine_winner/base_hp。
用法：python code/test_match/_recompute_leaf_coin_results.py
"""
from __future__ import annotations
import re, statistics, sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

REPO = Path(__file__).resolve().parents[2]
_RX = re.compile(r"engine_winner=(\d)\s+rounds=(\d+)\s+terminal=\w+\s+base_hp=(\d+),(\d+)\s+coins=(\d+),(\d+)\s+illegal=(\d+)")

def scan(root: str) -> None:
    print(f"\n===== {root} =====")
    base = REPO / root
    alphas = sorted({p.name[1:] for p in base.glob("a*") if p.is_dir()}, key=lambda x: float(x))
    for a in alphas:
        d = base / f"a{a}"
        wins = n = 0
        dhps = []
        for f in sorted(d.glob("seed*_p*.log")):
            txt = f.read_text(encoding="utf-8", errors="replace")
            m = _RX.search(txt)
            if not m:
                continue
            ew, rnd, hp0, hp1 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            side = int(f.stem.split("_p")[1])   # A(flat) 的座位
            a_win = (ew == side)
            a_hp = hp0 if side == 0 else hp1
            b_hp = hp1 if side == 0 else hp0
            n += 1
            wins += int(a_win)
            dhps.append(a_hp - b_hp)
        if n:
            print(f"  alpha={a:>6}  n={n:2d}  A胜率={wins}/{n} = {100*wins/n:5.1f}%  "
                  f"Δhp(A−B)均值={statistics.mean(dhps):+6.1f}  (min={min(dhps):+.0f}, max={max(dhps):+.0f})")

if __name__ == "__main__":
    scan("match_results/leaf_coin_alpha")      # linear 模式
    scan("match_results/leaf_coin_hinge90")    # hinge90 模式
