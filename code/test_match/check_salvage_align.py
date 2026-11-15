#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对齐自检：dump 文件 ↔ progress 文件 ↔ 对局日志 是不是**同一局、同一座位**（只读）。

为什么需要：`analyze_lightning_salvage_dump.py`（读搜索树）和
`analyze_lightning_salvage_logs.py`（读逐回合金币/op）用的是两类不同产物：

  · `match_results/**/dump_{a,b}/sparse_ucb_dump_p<pid>.jsonl`（**按进程**写的，文件名只有 pid，
    里面没有 seed/座位）；
  · `training_history/progress/<tag>_<stamp>/az_progress_seed<seed>_<tag>_p<side>.txt`
    （**按 seed/座位**写，逐回合 HP0/HP1 + G0/G1 + 双方 op）。

所以必须实测确认 dump 的那个 pid 进程就是某个 (seed, side)，否则两个脚本的数字不能放在一张表里。

判据（本脚本）：用 dump 的逐决策 `(round_index, base_hp[2])` 序列去撞 progress 的逐回合 HP，
取匹配率最高的 (seed, side) 当"这一局"；再顺手核对 `root_state.coins[player]` 与 progress 的 `G`。

⚠️ 只核**我方**（`player` 那一侧）的金币：对手可能在同回合先动、金币已经花掉，所以对手金币
对不上是正常的（实测对手侧 ~70-78%）。同理 `RESULT` 里的 `coins` 是**回合结算之后**的值
（含最后一回合的"蚂蚁到达 +10"），不要拿它和 progress 的末行比。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/check_salvage_align.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

RE_PROG = re.compile(r"^round=(\d+)\s+HP0=(\d+)\s+HP1=(\d+)\s+G0=(\d+)\s+G1=(\d+)\s+"
                     r"P0=\[(.*?)\]\s+P1=\[(.*?)\]\s*$")
PROG_ROOT = REPO / "training_history" / "progress"

CASES = (
    dict(tag="lk100", prog_dirs=["lk100_20261113_183017", "lk100_20261113_223805"],
         base="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk100"),
    dict(tag="lk050", prog_dirs=["lk050_20261113_183017", "lk050_20261113_223805"],
         base="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050"),
    dict(tag="qmlplam02", prog_dirs=["res_20261115_020105"],
         base="match_results/qmlp_leaf_ab_20261115/lam02/res"),
)


def load_progress(tag: str, dirs: list[str]) -> dict[tuple[int, int], dict[int, tuple]]:
    out: dict[tuple[int, int], dict[int, tuple]] = {}
    for d in dirs:
        for p in (PROG_ROOT / d).glob(f"az_progress_seed*_{tag}_p*.txt"):
            m = re.match(rf"az_progress_seed(\d+)_{tag}_p(\d)", p.name)
            if not m:
                continue
            key, rows = (int(m.group(1)), int(m.group(2))), {}
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                mm = RE_PROG.match(ln)
                if mm:
                    rows[int(mm.group(1))] = ((int(mm.group(2)), int(mm.group(3))),
                                              (int(mm.group(4)), int(mm.group(5))))
            if rows and (key not in out or len(rows) >= len(out[key])):
                out[key] = rows      # 重跑过就取回合数更多的那个 attempt
    return out


def read_dump(f: Path) -> list[tuple]:
    decs = []
    with f.open(encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.startswith("{"):
                continue
            d = json.loads(ln)
            if d.get("kind") != "decision":
                continue
            rs = d.get("root_state") or {}
            decs.append((rs.get("round_index"), d.get("player"),
                         tuple(rs.get("base_hp") or ()), tuple(rs.get("coins") or ())))
    return decs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frac", type=float, default=0.9,
                    help="HP 匹配率超过它才算“认出来了”")
    a = ap.parse_args()
    for case in CASES:
        prog = load_progress(case["tag"], case["prog_dirs"])
        base = REPO / case["base"]
        print(f"===== {case['tag']}（progress 里 {len(prog)} 局）")
        for arm in ("dump_a", "dump_b"):
            files = sorted((base / arm).glob("*.jsonl"))
            fr: list[float] = []
            coin_hit = coin_tot = 0
            for f in files:
                decs = read_dump(f)
                if not decs:
                    continue
                best, best_frac = None, -1.0
                for key, rows in prog.items():
                    hit = tot = 0
                    for (r, _pl, hp, _c) in decs:
                        if r in rows and len(hp) == 2:
                            tot += 1
                            hit += int(rows[r][0] == hp)
                    if tot and hit / tot > best_frac:
                        best, best_frac = key, hit / tot
                if best is None:
                    continue
                fr.append(best_frac)
                rows = prog[best]
                for (r, pl, _hp, c) in decs:
                    if r in rows and len(c) == 2 and pl in (0, 1):
                        coin_hit += int(rows[r][1][pl] == c[pl])
                        coin_tot += 1
            if not fr:
                print(f"  {arm}: 没有可用 dump")
                continue
            fr_sorted = sorted(fr)
            print(f"  {arm}: {len(fr)} 个 dump 文件；HP 匹配率 中位数 "
                  f"{fr_sorted[len(fr_sorted) // 2]:.3f}  min {min(fr):.3f}  max {max(fr):.3f}；"
                  f"其中 ≥{a.min_frac:.2f} 的 {sum(1 for x in fr if x >= a.min_frac)} 个")
            print(f"        我方金币与 progress 一致率 {100.0 * coin_hit / coin_tot:.1f}%"
                  f"（{coin_hit}/{coin_tot}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
