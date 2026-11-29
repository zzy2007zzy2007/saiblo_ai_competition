# -*- coding: utf-8 -*-
"""**s1hp 臂**：闪电落点 = **决策时现算的单流 clone rollout Δhp_us@H** 最大的合法格。

⚠️ **实现已抽到 `my_ai/az_intent/light_s1hp.py`（单一实现，部署搜索共用）**：本文件的
`choose_cell` = 那里的 `score_cells_s1hp_with_meta()` + `C.pick_best_cell`；
`enemy_count_grid` / `rollout_hp_us` 也直接从那里 import（**行为与原实现逐位相同**，
before/after 对拍见 `docs/light_s1hp_wiring_20261117.md` §3）。本文件只剩"臂"的壳：
每局统计、把一个 Δ 表灌回 `(19,19)` 分数表、调 `pick_best_cell`。

一拍 `choose_cell(state, player, cells)`：

  1. **HOLD 基线**：`clone(state)` → 双方 idle 推进 `H` 回合 → 读 `hp_us = bases[player].hp`；
  2. **预筛**：先算「半径 3 内敌蚁数」网格（= 规则臂的分数表），取 **top-K**（默认 24）；
     排序与 `C.pick_best_cell` 完全同序 ⇒ **规则 argmax 必在候选里**；
  3. **逐候选**：`clone` → `apply([op(21,x,y)])` → 双方 idle 推进 H 回合 → 读 `hp_us(cell)`；
     `Δ = hp_us(cell) − hp_us(HOLD)`；
  4. 把 Δ 灌回 `(19,19)` 分数表（非候选 = `-inf`），**调同一个 `C.pick_best_cell`**
     ⇒ 取最大、**并列按 (x,y) 字典序**，返回格式与 `lb_lightning_{rule,net}.py` 一致。

为什么这么打分是**允许的**（`docs/engine_rng_survey.md:441-443`）：
全程只有 `clone / apply_operation_list / advance_round`，**不调用 `set_rng_state` /
`consume_rng`**；HOLD 基线与每个候选都从**同一个 clone 起点**出发 ⇒ **天然 CRN 配对**
（同一条 RNG 流），候选之间的差别只来自"落哪一格"。这是"决策时的打分"，等价于搜索内部打分。

⚠️ 这个分数是**短视且有偏**的估计：它只数「H 回合内我方基地少掉的血」，
完全忽略 H 回合之后才到账的收益（比如在敌方半场杀掉、本来也不会在 H 内走到我方基地的蚂蚁）。
它不是"真实标签"，只是"单流 rollout 版本的目标函数"。

用法（单局面调试）：
    python code/test_match/lb_lightning_s1hp.py --seed 41000 --round 200 --h 32 --topk 24
    python code/test_match/lb_lightning_s1hp.py --verify      # 验证向量化敌蚁数网格 ≡ 官方口径
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_lightning_common` 生效
import lb_lightning_common as C                                # noqa: E402
# **单一实现**（部署搜索 `unified_cand` 也 import 这里，见 docs/light_s1hp_wiring_20261117.md）：
#   `enemy_count_grid`（半径内敌蚁数网格，规则臂的分数表）、`rollout_hp_us`（clone + idle 推进 H）、
#   `score_cells_s1hp_with_meta`（预筛 top-K + 逐候选 CRN 配对 Δhp_us）。
from my_ai.az_intent.light_s1hp import (                        # noqa: E402
    enemy_count_grid,
    rollout_hp_us,
    score_cells_s1hp_with_meta,
)

H_DEFAULT = int(os.environ.get("AZAI_S1HP_H", "32"))
TOPK_DEFAULT = int(os.environ.get("AZAI_S1HP_TOPK", "24"))
NAME = f"s1hp{H_DEFAULT}"
DESC = ("clone 起点 + 双方 idle 推进 H 回合，取 Δhp_us 最大的合法格"
        "（候选先按半径 3 内敌蚁数取 top-K；并列按 (x,y) 字典序）")


# ══════════════════════════════════════════════════════════════════════════
# ① 半径内敌蚁数网格 —— 实现在 `my_ai/az_intent/light_s1hp.py`（单一实现，已 import 到本模块）
# ══════════════════════════════════════════════════════════════════════════
def verify_enemy_grid(n_states: int = 6, tol: float = 0.0) -> dict:
    """正面断言：`enemy_count_grid` 与 `C.enemy_ants_in_range`（以及规则臂的 `scores`）
    在真局面上**逐格相同**。"""
    import lb_lightning_rule as rule_arm
    from SDK.utils.constants import MAP_SIZE
    probes = [(0, 0), (18, 18), (9, 9), (5, 4), (13, 12), (0, 18),
              (18, 0), (7, 8), (10, 15), (3, 2), (16, 6), (11, 1)]
    bad = 0
    n = 0
    checked_rounds = []
    for seed in range(41000, 41000 + n_states):
        st = C.new_state(seed)
        for rnd in (1, 40, 120, 240, 360):
            while int(st.round_index) < rnd and not st.terminal:
                for pl in (0, 1):
                    if st.terminal:
                        break
                    ops, _ = C.decide(st, pl, rule_arm.choose_cell)
                    C.apply_ops(st, pl, ops)
                if st.terminal:
                    break
                st.advance_round()
            if st.terminal:
                break
            checked_rounds.append(int(st.round_index))
            for pl in (0, 1):
                g = enemy_count_grid(st, pl)
                assert g.shape == (MAP_SIZE, MAP_SIZE), g.shape
                ref = np.asarray(rule_arm.scores(st, pl), dtype=np.float64)
                bad += int((np.abs(g - ref) > tol).sum())
                for x, y in probes:
                    n += 1
                    if int(g[x, y]) != C.enemy_ants_in_range(st, pl, x, y):
                        bad += 1
    return dict(states=int(n_states), rounds_checked=checked_rounds,
                cells_scalar_checked=n, mismatch=bad)


# ══════════════════════════════════════════════════════════════════════════
# ② 单流 rollout —— 实现在 `my_ai/az_intent/light_s1hp.py`（单一实现，已 import 到本模块）
# ══════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════
# ③ 臂本体（每个实例自己攒统计；一局一个实例 ⇒ 读数可按局归集）
# ══════════════════════════════════════════════════════════════════════════
class S1HpArm:
    """`horizon` = H，`topk` = 预筛候选数（`<=0` ⇒ 不预筛，全合法格都算）。"""

    def __init__(self, horizon: int = H_DEFAULT, topk: int = TOPK_DEFAULT,
                 name: str | None = None):
        self.horizon = int(horizon)
        self.topk = int(topk)
        self.NAME = name or f"s1hp{self.horizon}"
        self.DESC = DESC
        self.st = dict(
            n_dec=0,            # choose_cell 被调用次数（= 门控打开的次数）
            n_empty=0,          # 合法格为空 ⇒ None（正常不该发生）
            n_no_score=0,       # 所有候选都打不出分 ⇒ None
            n_scored_cand=0,    # 实际打了分的候选数（= clone 次数）
            apply_fail=0,       # 候选在 clone 上 can_apply 失败
            n_same_rule=0,      # 选中格 == 规则 argmax
            n_tie_max=0,        # 最大 Δ 不唯一（并列 ⇒ 字典序决定）
            n_tie_all=0,        # 全部候选 Δ 相同（彻底无信息）
            d_sum=0.0, d_sqsum=0.0, d_n=0, d_nonzero=0,
            d_min=float("inf"), d_max=float("-inf"),
            d_best_sum=0.0,     # 每次决策"被选中那格"的 Δ
            t_ms=[], t_pre_ms=[], t_roll_ms=[],
        )

    # ── 统计快照（→ 跨进程回传给驱动）──────────────────────────────────
    def snapshot(self) -> dict:
        s = self.st
        t = np.asarray(s["t_ms"], dtype=np.float64)
        tp = np.asarray(s["t_pre_ms"], dtype=np.float64)
        tr = np.asarray(s["t_roll_ms"], dtype=np.float64)
        n = s["n_dec"]
        return dict(
            name=self.NAME, horizon=self.horizon, topk=self.topk,
            n_dec=int(n), n_empty=int(s["n_empty"]), n_no_score=int(s["n_no_score"]),
            n_scored_cand=int(s["n_scored_cand"]), apply_fail=int(s["apply_fail"]),
            n_same_rule=int(s["n_same_rule"]),
            same_rate=(s["n_same_rule"] / n if n else 0.0),
            n_tie_max=int(s["n_tie_max"]), tie_rate=(s["n_tie_max"] / n if n else 0.0),
            n_tie_all=int(s["n_tie_all"]),
            d_mean=(s["d_sum"] / s["d_n"] if s["d_n"] else 0.0),
            d_sd=(float(np.sqrt(max(s["d_sqsum"] / s["d_n"] - (s["d_sum"] / s["d_n"]) ** 2, 0.0)))
                  if s["d_n"] else 0.0),
            d_n=int(s["d_n"]), d_nonzero=int(s["d_nonzero"]),
            d_min=(float(s["d_min"]) if s["d_n"] else 0.0),
            d_max=(float(s["d_max"]) if s["d_n"] else 0.0),
            d_best_mean=(s["d_best_sum"] / n if n else 0.0),
            t_ms_mean=(float(t.mean()) if t.size else 0.0),
            t_ms_p50=(float(np.percentile(t, 50)) if t.size else 0.0),
            t_ms_p95=(float(np.percentile(t, 95)) if t.size else 0.0),
            t_ms_max=(float(t.max()) if t.size else 0.0),
            t_ms_total=float(t.sum()),
            t_ms_raw=[float(x) for x in s["t_ms"]],
            t_pre_ms_mean=(float(tp.mean()) if tp.size else 0.0),
            t_roll_ms_mean=(float(tr.mean()) if tr.size else 0.0),
        )

    # ── 唯一的决策接口（签名与其它臂逐字相同）──────────────────────────
    def choose_cell(self, state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
        t0 = time.perf_counter()
        player = int(player)
        cells = np.asarray(cells, dtype=bool)
        s = self.st
        s["n_dec"] += 1
        xs, ys = np.nonzero(cells)
        if xs.size == 0:
            s["n_empty"] += 1
            s["t_ms"].append((time.perf_counter() - t0) * 1000.0)
            s["t_pre_ms"].append(0.0)
            s["t_roll_ms"].append(0.0)
            return None

        # ── 预筛 + 逐候选 Δhp（**单一实现**在 `my_ai/az_intent/light_s1hp.py`）：
        #   预筛 = 规则分数（半径内敌蚁数）top-K，排序与 `pick_best_cell` 同序
        #   ⇒ `meta["prescreen"][0]` 就是规则 argmax，**必在候选里**。
        d_by_cell, meta = score_cells_s1hp_with_meta(state, player, cells,
                                                     horizon=self.horizon, topk=self.topk)
        t_end = time.perf_counter()
        s["apply_fail"] += int(meta["apply_fail"])
        ds = list(meta["deltas"])                       # 顺序 = 预筛顺序（逐位可复现）
        rule_cell = (tuple(meta["prescreen"][0]) if meta["prescreen"] else None)

        if not ds:
            s["n_no_score"] += 1
            s["t_ms"].append((t_end - t0) * 1000.0)
            s["t_pre_ms"].append(float(meta["t_pre_ms"]))
            s["t_roll_ms"].append(float(meta["t_roll_ms"]))
            return None

        # Δ 灌回 (19,19) 分数表（非候选 = -inf），再调与其它臂同一个取格函数
        scores = np.full(cells.shape, -np.inf, dtype=np.float64)
        for (x, y), d in d_by_cell.items():
            scores[x, y] = d
        cell = C.pick_best_cell(scores, cells)          # 与其它臂同一个取格函数
        dmax = max(ds)
        s["n_scored_cand"] += len(ds)
        s["d_sum"] += float(sum(ds))
        s["d_sqsum"] += float(sum(d * d for d in ds))
        s["d_n"] += len(ds)
        s["d_nonzero"] += int(sum(1 for d in ds if d != 0.0))
        s["d_min"] = min(s["d_min"], min(ds))
        s["d_max"] = max(s["d_max"], dmax)
        s["d_best_sum"] += dmax
        if int(sum(1 for d in ds if d == dmax)) > 1:
            s["n_tie_max"] += 1
        if len(set(ds)) == 1:
            s["n_tie_all"] += 1
        if cell is not None and rule_cell is not None and tuple(cell) == tuple(rule_cell):
            s["n_same_rule"] += 1

        s["t_ms"].append((t_end - t0) * 1000.0)
        s["t_pre_ms"].append(float(meta["t_pre_ms"]))
        s["t_roll_ms"].append(float(meta["t_roll_ms"]))
        return cell


def make_arm(horizon: int = H_DEFAULT, topk: int = TOPK_DEFAULT,
             name: str | None = None) -> S1HpArm:
    """造一个 H/top-K 指定的臂实例（两个 s1hp 变体同进程对打时必须用两次本函数）。"""
    return S1HpArm(horizon=horizon, topk=topk, name=name)


# ── 模块级默认臂（让本文件也能像 rule/net 一样直接当 arm 模块用）────────────
_ARM = S1HpArm(H_DEFAULT, TOPK_DEFAULT, NAME)
choose_cell = _ARM.choose_cell          # 绑定方法：签名 (state, player, cells)
stats = _ARM.snapshot


# ══════════════════════════════════════════════════════════════════════════
# ④ 调试入口
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    seed, rnd, horizon, topk = 41000, 200, H_DEFAULT, TOPK_DEFAULT
    verify = False
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
        elif a.startswith("--h="):
            horizon = int(a.split("=", 1)[1])
        elif a.startswith("--topk="):
            topk = int(a.split("=", 1)[1])
        elif a == "--verify":
            verify = True
    if verify:
        print("verify_enemy_grid:", verify_enemy_grid(), flush=True)

    import lb_lightning_rule as rule_arm
    state = C.new_state(seed)
    while int(state.round_index) < rnd and not state.terminal:
        for pl in (0, 1):
            if state.terminal:
                break
            ops, _ = C.decide(state, pl, rule_arm.choose_cell)
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        if int(state.round_index) >= rnd:
            break
        state.advance_round()
    print(f"seed={seed} round={state.round_index} terminal={state.terminal} "
          f"hp={[int(b.hp) for b in state.bases]} coins={[int(c) for c in state.coins]}")
    arm = S1HpArm(horizon, topk)
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        fireable = C.lightning_fireable(state, pl)
        print(f"p{pl} fireable={fireable} n_legal={int(np.count_nonzero(cells))}")
        if not fireable:
            continue
        grid = enemy_count_grid(state, pl)
        hold = rollout_hp_us(state, pl, horizon)
        xs, ys = np.nonzero(cells)
        order = np.lexsort((ys, xs, -grid[xs, ys]))[:max(topk, 1)]
        print(f"  HOLD hp_us@{horizon} = {hold}（敌蚁总数 "
              f"{sum(1 for a in state.ants if a.player != pl and a.is_alive())}）")
        print("  top 候选 Δhp_us：")
        for i in order[:12]:
            x, y = int(xs[i]), int(ys[i])
            s2 = state.clone()
            s2.apply_operation_list(pl, [C.make_lightning_op(x, y)])
            print(f"    ({x:2d},{y:2d}) 敌蚁={int(grid[x, y])} "
                  f"Δ={rollout_hp_us(s2, pl, horizon) - hold:+d}")
        rc = rule_arm.choose_cell(state, pl, cells)
        sc = arm.choose_cell(state, pl, cells)
        print(f"  rule={rc}  s1hp{horizon}={sc}  same={tuple(rc) == tuple(sc)}")
        print(f"  单决策耗时 {arm.snapshot()['t_ms_mean']:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
