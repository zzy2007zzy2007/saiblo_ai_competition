"""K_KILL A/B 的**击杀数**统计（从 trace + progress 日志，逐回合归因）2026-11-08。

口径（与 `analyze_lightning_vs_tower_kills_256.py` 一致）：
`消失 = 击杀 + 老死(工蚁 age≥65) + 抵达基地(我方基地血下降数)`
⇒ `击杀 = len(消失) − 老死 − 抵达`（对**敌方蚁**计，下界 0）。

trace 日志：`[round N] ants=[(id, player, x, y, hp, kind, age), ...]`
progress 日志：`round=N HP0=.. HP1=.. G0=.. G1=.. P0=[..] P1=[..]`（基地血）

用法：
    python code/test_match/analyze_killk_kills.py --game-dir <out> --progress-dir training_history/progress/<tag>
"""
from __future__ import annotations

import argparse
import re
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+)")
RE_ANTS = re.compile(r"\[round (\d+)\] ants=\[(.*)\]")
RE_ANT = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--label-a", default="A(K_KILL)")
    a = ap.parse_args()
    gd = Path(a.game_dir)
    gd = gd if gd.is_absolute() else (REPO / gd)
    pd = Path(a.progress_dir)
    pd = pd if pd.is_absolute() else (REPO / pd)

    rows = []
    for f in sorted(pd.glob("az_progress_seed*.txt")):
        m = re.search(r"seed(\d+)_", f.name)
        s = re.search(r"_p(\d)\.txt$", f.name)
        if not (m and s):
            continue
        seed, a_seat = int(m.group(1)), int(s.group(1))
        lg = gd / f"seed{seed}_p{a_seat}.log"
        if not lg.exists():
            continue
        hp = {}
        for ln in f.open(encoding="utf-8", errors="replace"):
            mm = RE_PROG.search(ln)
            if mm:
                hp[int(mm.group(1))] = (int(mm.group(2)), int(mm.group(3)))
        ants = {}
        for ln in lg.open(encoding="utf-8", errors="replace"):
            mm = RE_ANTS.search(ln)
            if not mm:
                continue
            r = int(mm.group(1))
            ants[r] = [(int(i), int(p), int(h), int(k), int(ag))
                       for (i, p, _x, _y, h, k, ag) in RE_ANT.findall(mm.group(2))]
        if not ants:
            continue
        kills = {a_seat: 0, 1 - a_seat: 0}
        fires = {a_seat: 0, 1 - a_seat: 0}
        for r in sorted(ants):
            if (r + 1) not in ants or r not in hp or (r + 1) not in hp:
                continue
            for pl in (0, 1):
                en = 1 - pl
                before = {i: (h, k, ag) for (i, p, h, k, ag) in ants[r] if p == en}
                after = {i for (i, p, _h, _k, _ag) in ants[r + 1] if p == en}
                gone = [(h, k, ag) for i, (h, k, ag) in before.items() if i not in after]
                if not gone:
                    continue
                old = sum(1 for (_h, k, ag) in gone if k == 0 and ag >= 65)
                arr = max(0, hp[r][pl] - hp[r + 1][pl])
                kills[pl] += max(0, len(gone) - old - arr)
        rows.append(dict(game=f.stem, a_kills=kills[a_seat], b_kills=kills[1 - a_seat],
                         a_fires=fires[a_seat], b_fires=fires[1 - a_seat]))
    if not rows:
        print("无数据")
        return 1
    print(f"[{a.label_a}] {len(rows)} 局（击杀数 = 消失 − 老死 − 抵达，逐回合归因）")
    print(f"{'局':<18}{'A 击杀':>8}{'B 击杀':>8}{'差':>6}")
    for r in rows:
        print(f"{r['game']:<18}{r['a_kills']:>8}{r['b_kills']:>8}{r['a_kills']-r['b_kills']:>+6}")
    ka = [r["a_kills"] for r in rows]
    kb = [r["b_kills"] for r in rows]
    print(f"\n  A 场均击杀 {S.mean(ka):.1f} / B 场均 {S.mean(kb):.1f} "
          f"（差 {S.mean(ka)-S.mean(kb):+.1f}，逐局差均值 {S.mean([x-y for x,y in zip(ka,kb)]):+.1f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
