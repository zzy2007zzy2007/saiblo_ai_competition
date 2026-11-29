"""**M52 读数**：从 ladder 的汇总表里聚合两臂的**动作混合**（非空操作/局 + 各类计数）。

用它的原因：`_m51_tiebreak_ab.py` 只报建塔次数，而 M52 的机制问题是"critic 叶让 AI 更爱动吗"，
要看**建塔/降级/闪电**三类一起（闪电是"有 90 币门槛"的对照组：如果连它都变了，说明不是
"更爱花钱"而是别的东西）。

只读 `training_history/runs/<本次 run>/output.log`（ladder 自己打的逐局表），不跑对局。

用法：
    python code/test_match/_m52_opmix.py --run training_history/runs/20261123_105940_m52_criticleaf
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAT = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+engine\s+\d+\s+\([-\d, ]+\)\s+\d+\s+"
                 r"(\d+)/(\d+) (\{[^}]*\})\s+(\d+)/(\d+) (\{[^}]*\})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 目录（相对仓库根或绝对）")
    args = ap.parse_args(argv)
    p = Path(args.run)
    if not p.is_absolute():
        p = ROOT / p
    log = p / "output.log"
    if not log.is_file():
        print(f"[m52mix] ⚠️ 没有 {log}", file=sys.stderr)
        return 2
    txt = log.read_text(encoding="utf-8", errors="replace")
    agg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    games: collections.Counter = collections.Counter()
    n = 0
    for line in txt.splitlines():
        m = PAT.match(line)
        if not m:
            continue
        n += 1
        for label, d in ((m.group(2), m.group(7)), (m.group(3), m.group(10))):
            agg[label].update(json.loads(d.replace("'", '"')))
            games[label] += 1
    print(f"[m52mix] run={p.name}  逐局表行数={n}")
    for label, c in agg.items():
        g = max(1, games[label])
        tot = sum(c.values())
        print(f"{label}: 局={games[label]} 非空操作={tot}（{tot / g:.1f}/局） "
              + " ".join(f"{k}={v}（{v / g:.1f}/局）" for k, v in c.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
