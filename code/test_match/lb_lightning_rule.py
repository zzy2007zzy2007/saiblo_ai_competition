# -*- coding: utf-8 -*-
"""**B 臂（对照/规则）**：闪电落点 = 半径 3 内**敌方蚂蚁最多**的合法格。

本脚本**不 import 搜索**、不建塔、不放其它技能、不升级、不拆塔 —— 每回合只做一件事：
`cd_light==0 ∧ coins≥90` ⇒ 在合法格里挑"敌蚁最多"那一格放闪电 `[21, x, y]`；否则 HOLD。

与 A 臂（`lb_lightning_net.py`）的关系：**除了 `scores()` 用什么当分数，逐字相同**。
合法性 / 取格 / 落子 / 日志 / 对局循环全部来自 `lb_lightning_common.py`（共享内核），
两个臂都只实现 `choose_cell()` 并调同一个 `pick_best_cell()`。

并列：按 `(x, y)` 字典序取第一个（确定性；`pick_best_cell` 里统一处理）。

用法：
    # 在某个真局面上看两臂各选哪一格（对照用）
    python code/test_match/lb_lightning_rule.py --seed 41001 --round 200
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_lightning_common` 生效
import lb_lightning_common as C                                # noqa: E402

NAME = "rule"
DESC = "半径 3 内敌蚁数最多的合法格（并列按 (x,y) 字典序）"


def scores(state, player: int) -> np.ndarray:
    """(19,19) float：每格半径 3 内的**敌方**蚂蚁数 —— 规则臂的"分数表"。

    直接复用共享内核的 `enemy_ants_in_range()`（同一个半径/同一个 `is_alive` 口径，
    也就是两臂日志里 `n_hit_at_cast` 用的那个函数）。
    """
    from SDK.utils.constants import MAP_SIZE
    out = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float64)
    for x in range(MAP_SIZE):
        for y in range(MAP_SIZE):
            out[x, y] = C.enemy_ants_in_range(state, player, x, y)
    return out


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """规则臂的**唯一**决策：敌蚁最多格（合法格内，并列按 (x,y) 字典序）。"""
    return C.pick_best_cell(scores(state, player), cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    """调试入口：推进到指定回合（双方 HOLD），打印两臂在该局面上的选格。"""
    seed, rnd, player, upto = 41001, 200, None, None
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
    import lb_lightning_net as net_arm
    state = C.new_state(seed)
    log = []
    for r in range(1, rnd + 1):
        if state.terminal:
            break
        for pl in (0, 1):
            if state.terminal:
                break
            ops, info = C.decide(state, pl, choose_cell)
            if info["fired"]:
                log.append(f"  r{info['round']} p{pl} cell={info['cell']} n_hit={info['n_hit']}")
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        if r == rnd:
            upto = r
            break
        state.advance_round()
    print(f"seed={seed} round≈{upto} hp={[int(b.hp) for b in state.bases]} "
          f"coins={[int(c) for c in state.coins]} "
          f"cd={[int(state.weapon_cooldowns[p][1]) for p in (0, 1)]}")
    print("规则臂历史落点：")
    print("\n".join(log) if log else "  （无）")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        print(f"p{pl} fireable={C.lightning_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={choose_cell(state, pl, cells)} "
              f"net={net_arm.choose_cell(state, pl, cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
