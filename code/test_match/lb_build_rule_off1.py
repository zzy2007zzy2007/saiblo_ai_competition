# -*- coding: utf-8 -*-
"""**`rule_off1` 臂（补充组，用来回答"2026-11 的老结论今天还成立吗"）**：

落点 = `rule` 臂的选择，**但自己场上还没有塔时（= 首塔）刻意后移一档**：
跳过战略序里第一个合法格，取第二个合法格；首塔之后完全按 `STRATEGIC_BUILD_ORDER`。

为什么这样设计
--------------
老结论（`docs/experiment_log.md` 2026-11-01 的 `sweep_greedy_cells2`）是：
**33 臂 × 96 局 × 3 步，首塔 idx=1 最好，换成任何别的位置 −2.4~−4.8 HP；
第 2 位 idx=2 最好；第 3 步无差别**。那条结论的扰动变量是「首塔落在战略序的第几档」，
其它步骤仍按贪心序 ⇒ 这里用同样的扰动：**只把首塔往后挪一档**。

* 无状态（`state.tower_count(player) == 0` 就是"首塔"）⇒ 同一个模块可以在一个进程里
  被两个座位、被影子调用反复使用，不会串味；
* 与 `rule` 的差别**只在首塔那一格** ⇒ 读数是「首塔选错一档」的价码；
* 仍然只调共享内核的 `pick_best_cell`（并列按 (x,y) 字典序），落子 op 仍是 11。

用法（作为第 4 组跑，不属于任务书的三组配对）：
    python code/test_match/lb_build_landing_ab.py --a rule_off1 --b rule \\
        --seeds 64 --workers 2 --out training_history/runs/lb_build_rule_off1_vs_rule
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_build_common` 生效
import lb_build_common as C                                    # noqa: E402
import lb_build_rule as _rule                                  # noqa: E402  （复用战略序分数表）

NAME = "rule_off1"
DESC = "首塔（场上 0 塔时）刻意取战略序第 2 个合法格；之后同 rule"


def scores(state, player: int) -> np.ndarray:
    """与 `rule` 完全同一张分数表（负战略序下标）—— 差别只在 `choose_cell` 里怎么取。"""
    return _rule.scores(state, player)


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """首塔后移一档；已有塔就与 `rule` 逐字相同。"""
    sc = scores(state, player)
    best = C.pick_best_cell(sc, cells)
    if best is None:
        return None
    first_build = int(state.tower_count(int(player))) == 0
    if not first_build or int(np.count_nonzero(cells)) < 2:
        # 不是首塔（或只有一个合法格，挪不动）⇒ 与 rule 一致
        return best
    sc2 = np.asarray(sc, dtype=np.float64).copy()
    sc2[best] = -np.inf                       # 跳过首塔的最优格 = 后移一档
    return C.pick_best_cell(sc2, cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    """调试入口：打印某局面下 rule / rule_off1 的首塔选格。"""
    seed, rnd = 42001, 30
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
    state = C.new_state(seed)
    for r in range(1, rnd + 1):
        if state.terminal:
            break
        for pl in (0, 1):
            if state.terminal:
                break
            ops, _info = C.decide(state, pl, choose_cell)
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        state.advance_round()
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        print(f"p{pl} towers={state.tower_count(pl)} fireable={C.build_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={_rule.choose_cell(state, pl, cells)} "
              f"rule_off1={choose_cell(state, pl, cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
