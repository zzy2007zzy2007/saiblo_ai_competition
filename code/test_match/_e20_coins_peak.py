# -*- coding: utf-8 -*-
"""各臂 `coins_p90` 的**逐 iter 峰值**（以及出现在哪个 iter）。"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = (("E8b", "training_history/ppo_v3_e8b_scratch_control"),
        ("E16", "training_history/ppo_v3_e16_hitgate_k50"),
        ("E18", "training_history/ppo_v3_e18_ban17_goal"),
        ("E19", "training_history/ppo_v3_e19_gateeta_noban"),
        ("E20", "training_history/ppo_v3_e20_lowfreq_reward"),
        ("E21", "training_history/ppo_v3_e21_both_long"))


def main() -> int:
    print("| 臂 | coins_p90 峰值（iter） | coins_p90 均值 | coins_p50 峰值 |")
    print("|---|---|---|---|")
    for nm, rel in ARMS:
        f = REPO / rel / "train.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        v = [(r["iter"], float(r["coins_p90"])) for r in rows if r.get("coins_p90") is not None]
        if not v:
            continue
        it, mx = max(v, key=lambda t: t[1])
        print("| %s | **%.1f**（iter %d） | %.1f | %.1f |"
              % (nm, mx, it, sum(x[1] for x in v) / len(v),
                 max(float(r["coins_p50"]) for r in rows if r.get("coins_p50") is not None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
