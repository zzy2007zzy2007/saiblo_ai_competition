"""为什么 needy 局面里树内一条"放闪电"边都没有？（离线探针）

对若干个 `cd==0 ∧ coins<90` 的真实局面：逐回合推进（P0/P1 都 HOLD），打印
每回合起点的金币、是否可放闪电（`class_legal_mask(...)[17]`），看"要几回合才够 90"。

用法：python code/test_match/probe_salvage_legal.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

import _sparse_ucb_util as U  # noqa: E402
from my_ai.az_intent.sparse_ucb import class_legal_mask  # noqa: E402


def main() -> int:
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    found = []
    for seed in ("100", "101", "102", "103"):
        for rnd in (30, 60, 90, 120, 150):
            st = U.replay("BASELINE_REP", seed, rnd)
            for pl in (0, 1):
                cd = int(st.weapon_cooldowns[pl][1])
                coins = int(st.coins[pl])
                if cd == 0 and coins < 90:
                    found.append((seed, rnd, pl, st, coins))
    print(f"[scan] 找到 {len(found)} 个 'cd==0 ∧ coins<90' 局面\n")
    for (seed, rnd, pl, st, coins0) in found[:4]:
        print(f"===== seed{seed} r{rnd} p{pl}: 我方金币 {coins0} =====")
        s = st.clone()
        for k in range(0, 9):
            c0, c1 = int(s.coins[0]), int(s.coins[1])
            m0 = bool(class_legal_mask(s, 0, "fireable")[17])
            m1 = bool(class_legal_mask(s, 1, "fireable")[17])
            print(f"  回合 {int(s.round_index):>4}  (再推进 {k} 次): 金币 [{c0:>3}, {c1:>3}]  "
                  f"可放闪电 [P0 {int(m0)}, P1 {int(m1)}]   cd [{int(s.weapon_cooldowns[0][1])},"
                  f" {int(s.weapon_cooldowns[1][1])}]")
            if s.terminal:
                print("    (终局)")
                break
            s.advance_round()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
