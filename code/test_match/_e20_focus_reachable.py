# -*- coding: utf-8 -*-
"""某个 run 的 `class_hist` 逐类累计（用来判断 β 门控的关注集合是否**结构性可达**）。

用法：`P -u code/test_match/_e20_focus_reachable.py [dir]`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOCUS = (1, 5, 9, 8, 17)


def totals(d: Path) -> dict[int, int]:
    out: dict[int, int] = {}
    f = d / "train.jsonl"
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ch = json.loads(line).get("class_hist") or []
        if isinstance(ch, dict):
            for k, v in ch.items():
                out[int(k)] = out.get(int(k), 0) + int(v)
        else:
            for i, v in enumerate(ch):
                if int(v):
                    out[i] = out.get(i, 0) + int(v)
    return out


def main(argv: list[str] | None = None) -> int:
    dirs = argv or ["training_history/ppo_v3_e20_lowfreq_reward"]
    print("| 臂 | iters | " + " | ".join("cls %d" % c for c in FOCUS) + " | **min_j** |")
    print("|---|---|" + "---|" * len(FOCUS) + "---|")
    for dd in dirs:
        p = Path(dd)
        p = p if p.is_absolute() else (REPO / p)
        t = totals(p)
        n_it = len([l for l in (p / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
        vals = [t.get(c, 0) for c in FOCUS]
        print("| %s | %d | %s | **%d** |"
              % (p.name, n_it, " | ".join(str(v) for v in vals), min(vals)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
