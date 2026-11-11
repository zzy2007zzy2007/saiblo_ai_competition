"""K_TOWER A/B 的**平均塔数**（trace 日志）+ 行为汇总（2026-11-08）。

trace 日志每回合有 `[round N] towers=[(id, player, x, y, type, hp), ...]`
（与 ants 同格式的前 6 段），progress 日志给 op 与基地血。
本脚本按座位（A = 文件名 `_p{n}` 的 n）统计：
  * **平均塔数**（每回合，按座位）
  * 建塔/拆塔/升级/HOLD/闪电 每百回合
  * 基地血末值、崩速

用法：
    python code/test_match/analyze_tower_k_behavior.py \
        --game-dir <out> --progress-dir training_history/progress/<tag>
"""
from __future__ import annotations

import argparse
import re
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OP = re.compile(r"([A-Z_]+)\(")
RE_TOW = re.compile(r"\[round (\d+)\] towers=\[(.*)\]")
RE_TOW_ITEM = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--label-a", default="A")
    a = ap.parse_args()
    gd = Path(a.game_dir)
    gd = gd if gd.is_absolute() else (REPO / gd)
    pd = Path(a.progress_dir)
    pd = pd if pd.is_absolute() else (REPO / pd)

    agg = {"A": dict(tow=[], ops={}, hp_last=[], slope=[]),
           "B": dict(tow=[], ops={}, hp_last=[], slope=[])}
    n_game = 0
    for f in sorted(pd.glob("az_progress_seed*.txt")):
        m = re.search(r"seed(\d+)_", f.name)
        s = re.search(r"_p(\d)\.txt$", f.name)
        if not (m and s):
            continue
        seed, a_seat = int(m.group(1)), int(s.group(1))
        log = gd / f"seed{seed}_p{a_seat}.log"
        if not log.exists():
            continue
        n_game += 1
        hp = {}
        ops = {}
        for ln in f.open(encoding="utf-8", errors="replace"):
            mm = RE_PROG.search(ln)
            if not mm:
                continue
            r = int(mm.group(1))
            hp[r] = (int(mm.group(2)), int(mm.group(3)))
            ops[r] = (RE_OP.findall(mm.group(6)), RE_OP.findall(mm.group(7)))
        tow = {}
        for ln in log.open(encoding="utf-8", errors="replace"):
            mm = RE_TOW.search(ln)
            if not mm:
                continue
            r = int(mm.group(1))
            items = RE_TOW_ITEM.findall(mm.group(2))
            tow[r] = (sum(1 for it in items if int(it[1]) == 0),
                      sum(1 for it in items if int(it[1]) == 1))
        rounds = sorted(set(hp) & set(tow))
        if not rounds:
            continue
        for key, seat in (("A", a_seat), ("B", 1 - a_seat)):
            d = agg[key]
            d["tow"].extend([tow[r][seat] for r in rounds])
            for r in rounds:
                o = ops[r][seat]
                d["ops"].setdefault("rounds", 0)
                d["ops"]["rounds"] += 1
                if not o:
                    d["ops"]["HOLD"] = d["ops"].get("HOLD", 0) + 1
                for x in o:
                    d["ops"][x] = d["ops"].get(x, 0) + 1
            d["hp_last"].append(hp[rounds[-1]][seat])
            span = max(1, rounds[-1] - rounds[0])
            d["slope"].append((hp[rounds[-1]][seat] - hp[rounds[0]][seat]) / span)

    print(f"[data] {n_game} 局")
    print(f"{'臂':<6}{'平均塔数':>10}{'建塔/百回合':>13}{'拆塔/百回合':>13}{'升级/百回合':>13}"
          f"{'HOLD%':>8}{'闪电/百回合':>13}{'基地血末值':>12}{'崩速/回合':>11}")
    for key in ("A", "B"):
        d = agg[key]
        if not d["tow"]:
            continue
        nr = max(1, d["ops"].get("rounds", 1))
        nm = a.label_a if key == "A" else "B(现役)"
        print(f"{nm:<6}{S.mean(d['tow']):>10.2f}"
              f"{100*d['ops'].get('BUILD',0)/nr:>13.1f}"
              f"{100*d['ops'].get('DOWNGRADE',0)/nr:>13.1f}"
              f"{100*d['ops'].get('UPGRADE',0)/nr:>13.1f}"
              f"{100*d['ops'].get('HOLD',0)/nr:>8.1f}"
              f"{100*d['ops'].get('LIGHTNING',0)/nr:>13.2f}"
              f"{S.mean(d['hp_last']):>12.1f}{S.mean(d['slope']):>+11.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
