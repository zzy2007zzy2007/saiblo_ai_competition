# -*- coding: utf-8 -*-
"""目标类的**可用性**逐 iter（`goal_bias_n_avail_UP_SNIPER/QUICK/MORTAR` + `n_avail_l2`）。

为什么要看这个：`hit` 涨不动有两种原因 —— ①策略不选（偏好问题）、②目标类压根不在 `available_classes`（供给问题）。
本表把两者分开：`n_avail_*` = 该类在多少决策点上可用；`n_chosen[8]` / `n_hit` = 真被执行多少次。

用法：`P -u code/test_match/_e20_avail_by_iter.py [dir]`
"""
from __future__ import annotations

import json
from pathlib import Path

import sys

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    d = Path(argv[0]) if argv else Path("training_history/ppo_v3_e18_ban17_goal")
    p = d if d.is_absolute() else (REPO / d)
    rows = [json.loads(l) for l in (p / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    print("| iter | n_avail SNIPER | n_avail QUICK | n_avail MORTAR | n_avail_l2 | n_chosen[8] "
          "| min_hit | gate | 目标局 5/9/8 | none 局 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        g = {str(k): v for k, v in (r.get("goal_bias_group_cnt") or {}).items()}
        nc = r.get("goal_bias_n_chosen") or {}
        print("| %d | %s | %s | %s | %s | %s | %s | %s | %s/%s/%s | %s |"
              % (r["iter"], r.get("goal_bias_n_avail_UP_SNIPER"),
                 r.get("goal_bias_n_avail_UP_QUICK"), r.get("goal_bias_n_avail_UP_MORTAR"),
                 r.get("goal_bias_n_avail_l2"),
                 (nc.get("8") if isinstance(nc, dict) else (nc[8] if nc else "—")),
                 r.get("goal_bias_gate_min_hit"), r.get("goal_bias_gate_open"),
                 g.get("5", 0), g.get("9", 0), g.get("8", 0), g.get("none", 0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
