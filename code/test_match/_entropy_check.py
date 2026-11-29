# -*- coding: utf-8 -*-
"""各臂 `entropy` 的 min/mean/max（用于核对文档里的引用，防止把 E11b 的数字写成 E8b）。"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = (("E8b", "training_history/ppo_v3_e8b_scratch_control"),
        ("E11b", "training_history/ppo_v3_e11b_goal_both_sides"),
        ("E16", "training_history/ppo_v3_e16_hitgate_k50"),
        ("E18", "training_history/ppo_v3_e18_ban17_goal"),
        ("E19", "training_history/ppo_v3_e19_gateeta_noban"),
        ("E20", "training_history/ppo_v3_e20_lowfreq_reward"),
        ("E21", "training_history/ppo_v3_e21_both_long_stopped"))


def main() -> int:
    print("| 臂 | entropy min / mean / max |")
    print("|---|---|")
    for nm, rel in ARMS:
        f = REPO / rel / "train.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        v = [float(r["entropy"]) for r in rows if r.get("entropy") is not None]
        print("| %s | %.4f / %.4f / %.4f |" % (nm, min(v), sum(v) / len(v), max(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
