# -*- coding: utf-8 -*-
"""只读核对（父 agent 2026-11-27）：**"每类独立退火"是否自断供给**。

三列 + 对照：
  ① 每 iter `target=5`（BASIC→QUICK 被点名为目标）的局数 —— 来自 `goal_bias_games.csv`
  ② 同 iter 的 `n_avail(5)`（`goal_bias_n_avail_UP_QUICK`）与 `0:2`（BASIC→QUICK 建成数，`upg_trans_hist`）
  ③ 对照臂（默认 E25e）

用法：`P -u code/test_match/_check_precursor_supply.py [A臂] [B臂]`
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT = ["ppo_v3_e30c_count_hits_100it", "ppo_v3_e25e_g995_k150"]


def load(run: str, n_iter: int = 20):
    d = REPO / "training_history" / run
    jf = d / "train.jsonl"
    rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
    want5 = Counter()
    cf = d / "goal_bias_games.csv"
    if cf.exists():
        with open(cf, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("goal_cls") == "5":
                    want5[int(r["iter"])] += 1
    out = []
    for r in rows[:n_iter]:
        it = int(r["iter"])
        h = r.get("upg_trans_hist") or {}
        out.append({"iter": it,
                    "target5": want5.get(it, 0),
                    "n_avail5": r.get("goal_bias_n_avail_UP_QUICK"),
                    "n_avail8": r.get("goal_bias_n_avail_UP_SNIPER"),
                    "0:2": h.get("0:2", 0),
                    "2:23": h.get("2:23", 0),
                    "p_none": r.get("goal_bias_p_none"),
                    "N5": (r.get("goal_bias_N_progress") or {}).get("5"),
                    "N8": (r.get("goal_bias_N_progress") or {}).get("8")})
    return out


def main(argv=None):
    runs = (argv or sys.argv[1:]) or DEFAULT
    data = {r: load(r) for r in runs}
    n = min(len(v) for v in data.values())
    hdr = "| iter |" + "".join(" %s: target5 / n_avail5 / 0:2 / 2:23 |" % r.split("_")[2]
                              for r in runs)
    print(hdr)
    print("|---|" + "---|" * len(runs))
    for i in range(n):
        cells = []
        for r in runs:
            x = data[r][i]
            cells.append(" **%2d** / %4s / %3s / %3s |"
                         % (x["target5"], x["n_avail5"], x["0:2"], x["2:23"]))
        print("| %d |%s" % (data[runs[0]][i]["iter"], "".join(cells)))
    print()
    for r in runs:
        v = data[r]
        nz = sum(1 for x in v if x["target5"] > 0)
        print("- **%s**：前 %d iter 里 `target=5` 非零的 iter = **%d/%d**；"
              "`target5` 前 6 = %s；`n_avail(8)` 非零 = %d/%d"
              % (r, n, nz, n, [x["target5"] for x in v[:6]],
                 sum(1 for x in v if (x["n_avail8"] or 0) > 0), n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
