# -*- coding: utf-8 -*-
"""E18 主判据 ①：**none 组**（`biased==0`，完全无偏置）里 `upg_l2>0` 的局数与 `upg_l2` 次数。

对照：E8b / E16 的 none 组（E16 文档 §4.2 = 0/836）。
用法：`P -u code/test_match/_e18_none_group.py [--arms E18,E16,E8b] [--late-lo 25]`
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = {"E8b": "training_history/ppo_v3_e8b_scratch_control",
        "E16": "training_history/ppo_v3_e16_hitgate_k50",
        "E18pre": "training_history/ppo_v3_e18_ban17_goal_pre_gateeta",
        "E18": "training_history/ppo_v3_e18_ban17_goal",
        "E19": "training_history/ppo_v3_e19_gateeta_noban",
        "E20": "training_history/ppo_v3_e20_lowfreq_reward",
        "E21": "training_history/ppo_v3_e21_both_long_stopped",
        "E22b": "training_history/ppo_v3_e22b_fshare",
        "E22b_prime": "training_history/ppo_v3_e22b_prime_fshare",
        "E22c": "training_history/ppo_v3_e22c_gauss500_k150",
        "E25a": "training_history/ppo_v3_e25a_g995",
        "E25d": "training_history/ppo_v3_e25d_g995_k300",
        "E25e": "training_history/ppo_v3_e25e_g995_k150",
        "E25g": "training_history/ppo_v3_e25g_g995_k150_gaussanneal",
        "E25b": "training_history/ppo_v3_e25b_g999",
        "E25f": "training_history/ppo_v3_e25f_g995_k150_120it",
        "E28": "training_history/ppo_v3_e28_raw_probe30",
        "E28b": "training_history/ppo_v3_e28b_raw_clamp64",
        "E28d": "training_history/ppo_v3_e28d_crutch_off",
        "E28c": "training_history/ppo_v3_e28c_raw_k2_300_100it",
        "E29": "training_history/ppo_v3_e29_e25e_plus_raw",
        "E30c": "training_history/_e30c_P_none_plateau_844",
        "E30d": "training_history/ppo_v3_e30d_count_mp40_40it",
        "E33": "training_history/ppo_v3_e33_count_reward_constbeta_100it",
        "E27": "training_history/ppo_v3_e27_m1_300_m2_60_100it"}


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="E18,E16,E8b")
    ap.add_argument("--late-lo", type=int, default=25)
    args = ap.parse_args(argv)
    import pandas as pd

    print("| 臂 | 窗口 | n(none 局) | upg_l2>0 局 | upg_l2 Σ | 单局 max | upg_sniper>0 局 | upg_sniper Σ |")
    print("|---|---|---|---|---|---|---|---|")
    for nm in args.arms.split(","):
        f = REPO / ARMS[nm] / "goal_bias_games.csv"
        if not f.exists():
            print("| %s | — | 未测 | — | — | — | — | — |" % nm)
            continue
        d = pd.read_csv(f)
        for lo, hi, tag in ((0, 99, "全 run"), (args.late_lo, 99, "iter %d+" % args.late_lo)):
            p = d[(d.iter >= lo) & (d.iter <= hi)]
            n = p[p.biased == 0]
            n2 = p[p.biased == 1]
            print("| %s | %s | %d | **%d** | %d | %d | %d | %d |"
                  % (nm, tag, len(n), int((n.upg_l2 > 0).sum()), int(n.upg_l2.sum()),
                     int(n.upg_l2.max()) if len(n) else 0,
                     int((n.upg_sniper > 0).sum()), int(n.upg_sniper.sum())))
            if tag.startswith("全"):
                print("| %s | （有偏局对照） | %d | %d | %d | %d | %d | %d |"
                      % (nm, len(n2), int((n2.upg_l2 > 0).sum()), int(n2.upg_l2.sum()),
                         int(n2.upg_l2.max()) if len(n2) else 0,
                         int((n2.upg_sniper > 0).sum()), int(n2.upg_sniper.sum())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
