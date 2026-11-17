# -*- coding: utf-8 -*-
"""**`rule` 臂（规则/对照）**：建塔落点 = `STRATEGIC_BUILD_ORDER[player]` 里第一个合法格
（退化到 `HIGHLAND_CELLS[player]` 的顺序）。

本脚本**不 import 搜索**、不放闪电、不升级、不降级、不拆塔 —— 每回合只做一件事：
门控开 ⇒ 在合法建塔格里挑「战略序最前」那一格建塔；否则 HOLD。

与 `e3` / `inc` 臂的关系：**除了 `scores()` 用什么当分数，逐字相同**。
门控 / 合法格 / 取格 / 落子 / 日志 / 对局循环全部来自 `lb_build_common.py`（共享内核），
三个臂都只实现 `choose_cell()` 并调同一个 `pick_best_cell()`。

「战略序最前」怎么表达成**分数**：给序里第 k 个格打 `-k`（越前越大），
于是 `pick_best_cell` 的 argmax 就是「序里第一个合法格」——这样三臂走的仍是**同一个取格函数**
（并列规则、确定性、取值域三件事不可能不一致），而不是让规则臂走一条特判路径。

用法（调试：在某局面打印三臂选格）：
    python code/test_match/lb_build_rule.py --seed 41001 --round 200
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_build_common` 生效
import lb_build_common as C                                    # noqa: E402

NAME = "rule"
DESC = "STRATEGIC_BUILD_ORDER[player] 首个合法格（退化到 HIGHLAND_CELLS 顺序）"

_CACHE: dict = {}


def _rank(player: int) -> dict:
    """`{(x,y): rank}`：`STRATEGIC_BUILD_ORDER[player]` 在前、`HIGHLAND_CELLS[player]` 兜底在后。

    同一个格若两边都有，只保留**最先出现**的那个 rank（`dict.setdefault`）。
    """
    player = int(player)
    if player not in _CACHE:
        from SDK.utils.constants import HIGHLAND_CELLS, MAP_SIZE, STRATEGIC_BUILD_ORDER
        order = [tuple(int(v) for v in c) for c in STRATEGIC_BUILD_ORDER[player]]
        order += [tuple(int(v) for v in c) for c in HIGHLAND_CELLS[player]]
        rank: dict = {}
        for k, cell in enumerate(order):
            rank.setdefault(cell, k)
        _CACHE[player] = dict(rank=rank, map_size=int(MAP_SIZE), n_order=len(order))
    return _CACHE[player]


def scores(state, player: int) -> np.ndarray:
    """(19,19) float：每格的**负战略序下标**（序里越前分数越大；不在序里 = −inf）。

    只读常量表，不看局面 ⇒ 这一臂是纯确定性的"官方推荐建塔顺序"。
    """
    r = _rank(player)
    out = np.full((r["map_size"], r["map_size"]), -np.inf, dtype=np.float64)
    for (x, y), k in r["rank"].items():
        out[x, y] = -float(k)
    return out


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """规则臂的**唯一**决策：战略序里第一个合法格（并列按 (x,y) 字典序）。"""
    return C.pick_best_cell(scores(state, player), cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    """调试入口：用规则臂推进到指定回合，打印各臂在该局面上的选格与战略序下标。"""
    seed, rnd = 41001, 200
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
    import lb_build_e3 as e3_arm
    import lb_build_inc as inc_arm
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
                log.append(f"  r{info['round']} p{pl} cell={info['cell']} "
                           f"cost={info['cost']} coins={info['coins']}")
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        if r == rnd:
            break
        state.advance_round()
    print(f"seed={seed} round≈{rnd} hp={[int(b.hp) for b in state.bases]} "
          f"coins={[int(c) for c in state.coins]} towers={[state.tower_count(p) for p in (0, 1)]}")
    print("规则臂历史落点：")
    print("\n".join(log) if log else "  （无）")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        print(f"p{pl} fireable={C.build_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={choose_cell(state, pl, cells)} "
              f"e3={e3_arm.choose_cell(state, pl, cells)} "
              f"inc={inc_arm.choose_cell(state, pl, cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
