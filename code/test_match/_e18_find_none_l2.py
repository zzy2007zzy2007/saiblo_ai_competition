# -*- coding: utf-8 -*-
"""找出 **none 组里 upg_l2 > 0 的那一局**（E18 首次出现），并把它的上下文全打出来。

用法：`P -u code/test_match/_e18_find_none_l2.py`
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = {"E18": "training_history/ppo_v3_e18_ban17_goal",
        "E16": "training_history/ppo_v3_e16_hitgate_k50",
        "E18pre": "training_history/ppo_v3_e18_ban17_goal_pre_gateeta"}


def main() -> int:
    import pandas as pd

    for nm, rel in ARMS.items():
        f = REPO / rel / "goal_bias_games.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        n = d[d.biased == 0]
        hit = n[n.upg_l2 > 0]
        print("## %s：none 组 %d 局，`upg_l2>0` **%d 局**（Σ%d 次）、`upg_sniper>0` %d 局"
              % (nm, len(n), len(hit), int(n.upg_l2.sum()), int((n.upg_sniper > 0).sum())))
        if len(hit):
            print(hit.to_string(index=False))
            nit = sorted(set(hit.iter))
            for it in nit:
                sub = d[d.iter == it]
                print("   ↳ 那一 iter 的全组概览：")
                print(sub[["game_id", "biased", "goal_name", "hit" if "hit" in sub else "upg_l2",
                           "upg_l2", "upg_sniper", "rounds", "decisions", "hp_diff", "winner"]]
                      .to_string(index=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
