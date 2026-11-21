"""M36 分析：从裁判日志算**塔的数量 / 寿命 / 等级分布**（零成本，只读）。

日志里有 `[round N] towers=[(id, player, x, y, level, ?), ...]`（每回合一行快照）⇒
* **塔数/回合**（我方）；
* **塔寿命** = 同一 tower_id 从首次出现到消失（被拆/降级到 0）的回合数；
* **等级分布**（index 4）；
* **同时最多几座**。

用法： python _tmp_tower_stats.py <log_dir> [<log_dir> ...]
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROUND = re.compile(r"\[round (\d+)\]")
TOWERS = re.compile(r"\[round (\d+)\] towers=\[(.*?)\]\s*$")
TUP = re.compile(r"\(([^)]*)\)")


def analyze(d: Path) -> dict:
    counts = defaultdict(list)          # label -> 我方塔数/回合
    life = defaultdict(list)            # label -> 每座塔的寿命（回合）
    levels = defaultdict(Counter)
    peak = defaultdict(int)
    for f in sorted(d.glob("*.log")):
        t = f.read_text(encoding="utf-8", errors="replace")
        seen: dict[tuple[str, int], int] = {}      # (label, tid) -> 首次出现回合
        last: dict[tuple[str, int], int] = {}
        for line in t.splitlines():
            m = TOWERS.search(line)
            if not m:
                continue
            rnd = int(m.group(1))
            for inner in TUP.findall(m.group(2)):
                parts = [p.strip() for p in inner.split(",")]
                if len(parts) < 5:
                    continue
                try:
                    tid, pl, lvl = int(parts[0]), int(parts[1]), int(parts[4])
                except ValueError:
                    continue
                # 用 (文件, tid) 作 key，label 只用于归类：这里 label=文件名里的臂未知，
                # ⇒ 用 player 区分，等调用方按 AI0 归属
                key = (f.stem, pl, tid)
                seen.setdefault(key, rnd)
                last[key] = rnd
                levels[f"p{pl}"][lvl] += 1
        for (stem, pl, tid), r0 in seen.items():
            life[f"p{pl}"].append(last[(stem, pl, tid)] - r0 + 1)
        # 每回合塔数（按文件末尾快照前的最大值近似）
        for pl in (0, 1):
            n = sum(1 for (stem, p2, _tid) in seen if stem == f.stem and p2 == pl)
            peak[f"p{pl}"] = max(peak[f"p{pl}"], n)
    return {"life": {k: np.asarray(v) for k, v in life.items()},
            "levels": levels, "peak": dict(peak)}


def main(argv: list[str]) -> int:
    for d in argv[1:]:
        p = Path(d)
        r = analyze(p)
        print(f"\n=== {p.name} ===")
        for side in ("p0", "p1"):
            life = r["life"].get(side)
            lv = r["levels"].get(side, Counter())
            tot = max(sum(lv.values()), 1)
            if life is None or len(life) == 0:
                print(f"  {side}: 无塔数据")
                continue
            print(f"  {side}: 塔数 {len(life)}；寿命 p50={np.percentile(life,50):.0f} "
                  f"mean={life.mean():.1f} max={life.max()}；"
                  f"等级 L0={100*lv.get(0,0)/tot:.1f}% L1={100*lv.get(1,0)/tot:.1f}% "
                  f"L2={100*lv.get(2,0)/tot:.1f}% L3={100*lv.get(3,0)/tot:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
