# -*- coding: utf-8 -*-
"""闪电落点「决策时现算的 Δhp_us@H」（`s1hp`）—— **单一实现**，harness 与部署搜索共用。

来源与证据：`docs/lightning_s1hp_vs_rule_20261117.md`（commit `7870ade`/`e1cb6e7`）
—— 只闪电不建塔的真对局（n=256/组，paired sides）里 `s1hp32` vs 规则 = **75.0%**
[69.4, 79.9]、Δhp **+7.00 ± 0.78**；`s1hp8` vs 规则 = 29.3%（H=8 < 风暴寿命 15 ⇒ 崩）。
接线读数：`docs/light_s1hp_wiring_20261117.md`。

## 一拍打分（`score_cells_s1hp`）

1. **HOLD 基线**：`clone(state)` → 双方 idle 推进 `H` 回合 → 读 `hp_us = bases[player].hp`；
2. **预筛**：先算「半径内敌蚁数」网格（= 规则臂的分数表），取 **top-K**（默认 24），
   排序 `(count 降序, (x,y) 升序)` —— 与 `lb_lightning_common.pick_best_cell` **同序**
   ⇒ **规则 argmax 必在候选里**；
3. **逐候选**：`clone` → `apply_operation_list([op(21,x,y)])` → 双方 idle 推进 `H` 回合 →
   读 `hp_us(cell)`；`Δ = hp_us(cell) − hp_us(HOLD)`；
4. 返回 `{(x,y): Δ}`（**只含**预筛 top-K 里 `can_apply` 通过的格；顺序 = 预筛顺序）。

为什么这么打分是**允许的**（`docs/engine_rng_survey.md:441-443`）：全程只有
`clone / apply_operation_list / advance_round`，**不调用 `set_rng_state` / `consume_rng`**；
HOLD 基线与每个候选都从**同一个 clone 起点**出发 ⇒ **天然 CRN 配对**（同一条 RNG 流），
候选之间的差别只来自"落哪一格"。这是"决策时的打分"，等价于搜索内部打分。
（"clone rollout 不污染主状态 RNG"在 `docs/lightning_s1hp_vs_rule_20261117.md` §2.1 已实测。）

⚠️ 这个分数是**短视且有偏**的估计：只数「H 回合内我方基地少掉的血」，完全忽略 H 回合之后
才到账的收益（比如在敌方半场杀掉、本来也不会在 H 内走到我方基地的蚂蚁）。它不是"真实标签"。

## 谁在用

* `code/test_match/lb_lightning_s1hp.py`（A/B 臂）—— 它的 `choose_cell` 就是本模块的
  `score_cells_s1hp_with_meta` + `pick_best_cell`；**逐位不变**由 `_tmp` 下的
  before/after 对拍保证（见文档 §3）。
* `code/my_ai/az_intent/unified_cand.py`（部署搜索的阶段 1 候选生成，env
  `AZAI_CAND_LIGHT_S1HP=<H>`）—— 只换类 17 的 `_ClassCells.vals`，候选格集合不动。
* `code/my_ai/az_intent/unified_cand.py`（**同一处**，env `AZAI_CAND_BUILD_S1HP=<H>`）——
  建塔（**通道 0** / op **11**）的 `cells[0].vals`。走的是**同一份** `score_cells_s1hp_with_meta`，
  只是传 `make_op=make_build_op` + `prescreen=False`（建塔只有 ~31.5 个合法格，不需要预筛）。
  证据：`docs/build_s1hp_vs_rule_20261117.md`（`bs1hp32` vs 规则 83.6%、Δhp +4.45）；
  接线读数：`docs/build_s1hp_wiring_20261117.md`。
* `code/test_match/lb_build_s1hp.py`（建塔 A/B 臂）—— 只用 `rollout_hp_us(_after)` +
  `candidate_cells`，落子 op 与"要不要多偏移平均"是它自己的两件事。
"""
from __future__ import annotations

import os

import numpy as np

# 默认 H / top-K（harness 与搜索共用同一口径；env 只是默认值来源）
H_DEFAULT = int(os.environ.get("AZAI_S1HP_H", "32"))
TOPK_DEFAULT = int(os.environ.get("AZAI_S1HP_TOPK", "24"))


# ══════════════════════════════════════════════════════════════════════════
# 引擎口径（查表，不硬编码）
# ══════════════════════════════════════════════════════════════════════════
def lightning_radius() -> int:
    """闪电半径 = 引擎的 `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`（不硬编码 3）。"""
    from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType
    return int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range)


def make_lightning_op(x: int, y: int):
    """`Operation(USE_LIGHTNING_STORM=21, x, y)`（与 `lb_lightning_common.make_lightning_op` 同）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType.USE_LIGHTNING_STORM, int(x), int(y))


def make_build_op(x: int, y: int):
    """`Operation(BUILD_TOWER=11, x, y)`（建塔版打分用的落子 op，**不是**闪电的 21）。

    ⚠️ `BUILD_TOWER` 是 **op 类型号 11**；位置网里的**建塔类是通道 0**（`CLASS_BUILD`）——
    两者别混（这是已经出过一次事故的坑，见 `docs/build_s1hp_vs_rule_20261117.md` §1.1）。
    与 `lb_build_common.make_build_op` 同一个表达式（那边是 harness 的共享内核）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType.BUILD_TOWER, int(x), int(y))


# ══════════════════════════════════════════════════════════════════════════
# ① 半径内敌蚁数网格（规则臂的分数表；向量化，逐格 ≡ 引擎判据）
# ══════════════════════════════════════════════════════════════════════════
def enemy_count_grid(state, player: int) -> np.ndarray:
    """(MAP_SIZE, MAP_SIZE) float64：每格半径内的**敌方**蚂蚁数。

    与标量口径（`hex_distance(cell, ant) <= attack_range`，`lb_lightning_common.enemy_ants_in_range`
    / 规则臂的 `scores`）**逐格相同**：整数运算、无浮点误差。
    `lb_lightning_s1hp.verify_enemy_grid()` 在真对局的每个决策点上正面断言。

    为什么不用循环：271 格 × 每方 30-100 只蚂蚁的 Python 双重循环是 ~10-20 ms，
    和整个 rollout 一个量级；向量化后 < 1 ms，让"耗时读数"能被 rollout 主导。
    """
    from SDK.utils.constants import MAP_SIZE

    R = lightning_radius()
    enemy = [(int(a.x), int(a.y)) for a in state.ants
             if a.player != int(player) and a.is_alive()]
    grid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float64)
    if not enemy:
        return grid
    ax = np.asarray([p[0] for p in enemy], dtype=np.int64)
    ay = np.asarray([p[1] for p in enemy], dtype=np.int64)
    X = np.arange(MAP_SIZE, dtype=np.int64)[:, None, None]       # (19,1,1)
    Y = np.arange(MAP_SIZE, dtype=np.int64)[None, :, None]       # (1,19,1)
    DX = np.abs(X - ax[None, None, :])
    DY = np.abs(Y - ay[None, None, :])
    half = DY // 2
    # 官方 `hex_distance`：dy 为奇数时按 x0 在左/右分别减 (y0%2) / (1-y0%2)，
    # dy 为偶数时统一减 dy//2。这里逐字照搬（x0,y0 = 格子；x1,y1 = 蚂蚁）。
    base_dx = np.maximum(0, DX - half)
    dx_east = np.maximum(0, DX - half - (Y % 2))          # x0 > x1 分支
    dx_west = np.maximum(0, DX - half - (1 - (Y % 2)))    # x0 <= x1 分支
    dx = np.where((DY % 2) == 1,
                  np.where(X > ax[None, None, :], dx_east, dx_west),
                  base_dx)
    dist = dx + DY
    return (dist <= R).sum(axis=2).astype(np.float64)


# ══════════════════════════════════════════════════════════════════════════
# ② 单流 rollout：clone → 双方 idle 推进 H 回合 → 读我方基地 hp
# ══════════════════════════════════════════════════════════════════════════
def rollout_hp_us_after(st, player: int, horizon: int, ops=()) -> int:
    """`clone → 落 `ops` → 双方 HOLD 推进 `horizon` 回合 → 读我方基地 hp`。

    **与 `rollout_hp_us` 是同一份实现**：后者 = 本函数取 `ops=()`（`docs/plan_build_s1hp_20261117.md` §4）。
    建塔落点实验（`code/test_match/lb_build_s1hp.py`）要"落一个 op 再 rollout"，就直接复用这一份，
    不再写第二份 clone/advance 循环。`rollout_hp_us` 的逐位不变由 `lb_build_s1hp.py --verify` 断言。

    推进 `horizon` 次 `advance_round()` = 结算 `horizon` 个完整回合（落子在第一次结算**之前**，
    即"本回合这步生效"）。中途终局就停（`hp` 已经定住）。**只 clone，绝不改 `st`**。
    """
    s = st.clone()
    if ops:
        s.apply_operation_list(int(player), list(ops))
    for _ in range(int(horizon)):
        if s.terminal:
            break
        s.advance_round()
    return int(s.bases[int(player)].hp)


def rollout_hp_us(st, player: int, horizon: int) -> int:
    """从 `st`（本回合**还没结算**的决策点）起，双方都 HOLD，推进 `horizon` 回合，
    返回我方基地 hp。

    = `rollout_hp_us_after(st, player, horizon, ())`（同一份 clone/advance 循环，不重复实现）。
    """
    return rollout_hp_us_after(st, player, horizon, ())


# ══════════════════════════════════════════════════════════════════════════
# ③ 打分本体（预筛 + 逐候选 CRN 配对 rollout）
# ══════════════════════════════════════════════════════════════════════════
def score_cells_s1hp_with_meta(state, player: int, cells, horizon: int = H_DEFAULT,
                               topk: int = TOPK_DEFAULT, make_op=None,
                               prescreen: bool = True):
    """逐格 Δhp 打分（带体检读数）。

    * `cells`：(MAP_SIZE, MAP_SIZE) bool 的**合法格掩码**（闪电位置掩码 / 建塔位置掩码）；
    * `horizon`：H 回合（双方 idle）；
    * `topk`：预筛候选数（`<=0` ⇒ 不预筛，全部合法格都算）；
    * `make_op`：**落子 op 的构造函数** `(x, y) -> Operation`。默认 `None` = `make_lightning_op`
      （闪电 = op 21，**默认行为逐位不变**）；建塔传 `make_build_op`（op 11）。
      别把「op 类型号」和「位置网类通道号」混了（建塔：op **11** / 通道 **0**）。
    * `prescreen`：要不要先按「半径内敌蚁数」预筛 top-K。默认 `True`（闪电口径，**行为不变**）；
      建塔只有 ~31.5 个合法格 + 规则臂是战略序（与敌蚁数无关）⇒ 传 `False` 直接
      **全部合法格都算、候选顺序 = `(x,y)` 字典序**（还省掉一次 `enemy_count_grid`）。
      ⚠️ `prescreen=False` 时 `meta["prescreen"]` = 全部合法格，
      `meta["prescreen"][0] == pick_best_cell(...)` 那条恒等式**不再成立**（只对预筛口径成立）。

    返回 `(scores, meta)`：

    * `scores`：`{(x, y): float(Δhp_us)}`，**只含**候选里在 clone 上 `can_apply`
      通过的格，**插入顺序 = 候选顺序**；空 dict ⇒ 一格都没打上分；
    * `meta`：`dict(h=, topk=, n_legal=, n_prescreen=, n_scored=, apply_fail=,
      hold_hp=, deltas=[...], prescreen=[(x,y),...], cells_empty=, t_pre_ms=, t_roll_ms=)`
      —— 给 harness 的每局统计与探针用（`t_pre_ms` = 预筛 `grid+lexsort` 的墙钟，
      `t_roll_ms` = HOLD 基线 + 逐候选 clone/rollout 的墙钟；两者都**不参与**选格）。

    `meta["prescreen"][0]` == `lb_lightning_common.pick_best_cell(grid, cells)`
    （= 规则臂的 choose_cell）：两者是**同一个表达式** `np.lexsort((ys, xs, -vals))[0]`
    —— 主键 `-count`、次 `x`、再 `y` ⇒ 规则 argmax 恒在候选里、且就是预筛第 0 名。
    （仅 `prescreen=True` 的口径；建塔用 `prescreen=False`。）

    ⚠️ 主状态一个字节都不动：只有 `state.clone()` 的副本被 `apply/advance`。
    """
    import time as _time

    player = int(player)
    horizon = int(horizon)
    topk = int(topk)
    _make_op = make_lightning_op if make_op is None else make_op
    mask = np.asarray(cells, dtype=bool)
    xs, ys = np.nonzero(mask)
    meta = dict(h=horizon, topk=topk, n_legal=int(xs.size), n_prescreen=0, n_scored=0,
                apply_fail=0, hold_hp=0, deltas=[], prescreen=[],
                cells_empty=bool(xs.size == 0), t_pre_ms=0.0, t_roll_ms=0.0,
                prescreen_on=bool(prescreen))
    if xs.size == 0:
        return {}, meta

    t_pre0 = _time.perf_counter()

    if not prescreen:
        # ── 不预筛（建塔口径）：候选 = **全部合法格**，顺序 = `np.nonzero` 的 (x,y) 字典序
        idx = np.arange(xs.size, dtype=np.int64)
        meta["n_prescreen"] = int(idx.size)
        meta["prescreen"] = [(int(xs[i]), int(ys[i])) for i in idx]
    else:
        # ── 预筛：规则分数（半径内敌蚁数）top-K，排序与 `pick_best_cell` 同序
        #   （主键 -count，次 x，再 y ⇒ `np.lexsort` 的最后一个 key 是主键）
        grid = enemy_count_grid(state, player)
        vals = grid[xs, ys]
        order = np.lexsort((ys, xs, -vals))
        k = order.size if topk <= 0 else min(topk, order.size)
        idx = order[:k]
        meta["n_prescreen"] = int(idx.size)
        meta["prescreen"] = [(int(xs[i]), int(ys[i])) for i in idx]
    meta["t_pre_ms"] = (_time.perf_counter() - t_pre0) * 1000.0

    # ── HOLD 基线（CRN 起点；从**同一个** state clone ⇒ 与每个候选同一条 RNG 流）
    t_roll0 = _time.perf_counter()
    hold = rollout_hp_us(state, player, horizon)
    meta["hold_hp"] = int(hold)

    scores: dict = {}
    for i in idx:
        x, y = int(xs[i]), int(ys[i])
        s2 = state.clone()
        op = _make_op(x, y)
        if not s2.can_apply_operation(player, op, []):
            meta["apply_fail"] = int(meta["apply_fail"]) + 1
            continue
        s2.apply_operation_list(player, [op])
        scores[(x, y)] = float(rollout_hp_us(s2, player, horizon) - hold)
        meta["deltas"].append(scores[(x, y)])
    meta["n_scored"] = int(len(scores))
    meta["t_roll_ms"] = (_time.perf_counter() - t_roll0) * 1000.0
    return scores, meta


def score_cells_s1hp(state, player: int, cells, horizon: int = H_DEFAULT,
                     topk: int = TOPK_DEFAULT, make_op=None,
                     prescreen: bool = True) -> dict:
    """纯函数版：`{(x, y): Δhp_us}`（只含候选里 `can_apply` 通过的格）。

    单一实现 = `score_cells_s1hp_with_meta`（这里只是丢掉 meta）；部署搜索用这个，
    harness 用带 meta 的那个（它要每局的 Δ 分布/tie/apply_fail 统计）。
    `make_op` / `prescreen` 原样透传（建塔：`make_op=make_build_op, prescreen=False`）。
    """
    return score_cells_s1hp_with_meta(state, player, cells, horizon=horizon, topk=topk,
                                      make_op=make_op, prescreen=prescreen)[0]


def argmax_cell(xs, ys, vals):
    """在 `(xs, ys, vals)` 里取最大值格；**并列按 (x,y) 字典序**（`xs/ys` 本来就是该序）。

    口径 ≡ `lb_lightning_common.pick_best_cell`：`np.nonzero` 出的是 (x,y) 字典序，
    `np.argmax` 取第一个极大 ⇒ 并列时取 (x,y) 最小的那个。
    """
    i = int(np.argmax(np.asarray(vals, dtype=np.float64)))
    return (int(xs[i]), int(ys[i]))
