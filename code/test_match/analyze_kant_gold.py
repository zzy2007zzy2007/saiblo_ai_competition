"""金币/可放闪电比例对比（K_ANT 臂 vs 现役），从 progress 日志。

回答：大 K_ANT 臂是不是"金币攒不到 90 ⇒ 闪电放不出来"。
"""
from __future__ import annotations

import argparse
import re
import statistics as S
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
REPO = Path(__file__).resolve().parents[2]


def scan(files):
    res = {"A": dict(gold=[], hp=[], ge90=0, n=0),
           "B": dict(gold=[], hp=[], ge90=0, n=0)}
    for f in sorted(files):
        m = re.search(r"_p(\d)\.txt$", f.name)
        if not m:
            continue
        a_seat = int(m.group(1))
        for ln in f.open(encoding="utf-8", errors="replace"):
            mm = RE_PROG.search(ln)
            if not mm:
                continue
            hp = (int(mm.group(2)), int(mm.group(3)))
            g = (int(mm.group(4)), int(mm.group(5)))
            for key, seat in (("A", a_seat), ("B", 1 - a_seat)):
                d = res[key]
                d["gold"].append(g[seat])
                d["hp"].append(hp[seat])
                d["n"] += 1
                if g[seat] >= 90:
                    d["ge90"] += 1
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--label-a", default="A(K_ANT)")
    a = ap.parse_args()
    files = []
    for d in a.dirs:
        p = Path(d)
        p = p if p.is_absolute() else (REPO / p)
        if p.is_dir():
            files.extend(sorted(p.glob("az_progress_seed*.txt")))
    if not files:
        print("无文件")
        return 1
    R = scan(files)
    print(f"[data] {len(files)} 文件；A={a.label_a} / B=incumbent")
    print(f"{'':<5}{'金币均值':>10}{'金币中位':>10}{'金币>=90占比':>14}{'基地血均值':>12}")
    for nm in ("A", "B"):
        d = R[nm]
        if not d["gold"]:
            continue
        print(f"{nm:<5}{S.mean(d['gold']):>10.1f}{S.median(d['gold']):>10.1f}"
              f"{100.0 * d['ge90'] / max(1, d['n']):>13.1f}%{S.mean(d['hp']):>12.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
