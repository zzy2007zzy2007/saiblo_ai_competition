"""统一候选生成（方案 D）：**类 UCB bandit + 位置游标**（2026-10-29）。

设计（冻结，逐条照做）：`docs/unified_cand_design_20261029.md`
实现与验证读数：`docs/unified_cand_impl_20261029.md`

## 这个文件做什么

把"候选束"的来源从 **先钉一个类**（`bundle_mcts._expand` 里 `pinned=[_ccls]*3`）
换成 **从 `action_map` 全图跨类 × 位置取候选**：

1. **类选择**：UCB。利用项 = **玻尔兹曼加权平均**
   `Q[c] = Σᵢ wᵢ·xᵢ`，`wᵢ = exp(β·xᵢ)/Σⱼexp(β·xⱼ)`（β=3，`AZAI_CAND_BETA`）；
   探索项 = `c·√(log N / n)`（c=1.0，`AZAI_CAND_UCBC`）。`Q[c]` 初始全相等（均匀），
   **类网先验接口预留但暂不用**（类网现在基本不可用，要用得先重训）。
   （2026-10-30 从 mellowmax/LogSumExp 换过来：后者带 `log(n)/β` 折扣，且折扣最大恰在
   "一个神手 + 一堆垃圾"，与"突出神手"的意图相反；见 `_q_util` 的注释与调研
   `docs/prior_art_unified_search_20261030.md`。）
   信用分配：束分**完整**回写束内每个类（不按 |束长| 折扣 —— 语义 = "含 c 的组最好能有多好"）。
2. **位置游标 = 按"带重数的规范多重集（= bundle 形状）"索引，每个形状独立推进**：
   `cursor[形状] = {"t": 已推进步数, "pos": [已提议过的位置组合, ...]}`；第 t 步的位置 =
   各槽位名次按**混合进制（槽 0 变化最快）**展开 `rank_i = (t // Π_{j<i} n_j) % n_i`
   ⇒ 步 0 = 全体 argmax，之后逐格推进、穷尽全部组合（`np.argpartition` 只取"第 k 名"，
   并列按 (x,y) 字典序，**不做全排序**）。
   ⚠️ **不能按类共享游标**：那会让"一个位置被某一个 bundle 形状独占" —— `[build]` 把 build
   游标从 A 推到 C 之后，`[build(A), lightning(B)]` 这种组合就**永远构造不出**。
3. **候选键 = 带重数的规范多重集**：去掉 HOLD(23)、排序、**保留重复**。
   `[build] ≠ [build,build]`；`[build,lightning] == [lightning,build]`。
   ⇒ **同一束内允许重复同一个非 HOLD 类**（能生成 `[build,build]`、`[downgrade,downgrade]`）。
4. **无位置的类**（HOLD=23、基地升级=21/22）是**单位置臂**：槽位恒为 `NO_POSITION`，
   多重集里出现几次就占几个槽（名次数 = 1 ⇒ 该槽不随步数变化）。
5. **通道 → op 精确映射**：照 `code/my_ai/decoder.py`（`_decode_tower_action` /
   `CHANNEL_TO_SUPER_WEAPON` / `decoder.py:369-373` 的基地升级），**不自己发明**。
6. **每个候选逐条 `can_apply` 过滤**（严格模式一条非法 = 判负，绝不能漏）。
7. **阶段 1 = 确定性 idle rollout（双方不出招）×1**，分数用于 **top-k 选择**（λ=0：位置图
   分只参与"游标提议顺序"，不参与"选择权重"）。**阶段 2 = 现役 flat 随机化 rollout 完全不动**
   （在 `UnifiedCandFlatSearch` 里由父类 `search()` 原样执行）。
8. **缓存命中 ≠ 跳过**：缓存键 = 规范化 bundle（`(op_type,arg0,arg1)` 排序元组，去 HOLD），
   **跨形状共享**。命中时**复用缓存分数并计入对应类的 `Q[c]`**（等于已经 rollout 过），
   再**把该形状游标推进一格**继续试下一个位置，直到解出新 bundle 或该形状位置穷尽。
   玻尔兹曼加权对"重复同值"同样不敏感（`Σwᵢxᵢ` 里两个同值只把权重挪给该值）
   ⇒ 重复计分不会撑虚 `Q[c]`。

## 为什么位置由**静态位置图**提议、类预算由**学到的 Q[c]** 分配

设计 §2「关键设计判断」：避免"类 × 位置"笛卡尔积。bandit 只用**一小部分预算**
生成候选（≈ K 条），大部分预算交给现役 flat 强评估器正式评估 —— 当年 0/42 就是
"让弱评估器重新主导选类"输掉的。
"""
from __future__ import annotations

import math
import sys

import numpy as np

from my_ai.decoder import (
    CHANNEL_TO_SUPER_WEAPON,
    CHANNEL_TO_TOWER_TYPE,
    SUPER_WEAPON_TO_OP_TYPE,
    _decode_tower_action,
    upgrade_step,
)
# 2026-11-17（`AZAI_CAND_LIGHT_S1HP`）：闪电落点「决策时现算 Δhp_us@H」的**单一实现** ——
# 与 `code/test_match/lb_lightning_s1hp.py`（A/B 臂）调的是**同一个函数**
# （`my_ai/az_intent/light_s1hp.py`）。默认路径不调用 ⇒ 零影响。
# 2026-11-17（`AZAI_CAND_BUILD_S1HP`）：**同一份**实现也服务建塔落点（`make_op=make_build_op`
# + `prescreen=False`），与 `code/test_match/lb_build_s1hp.py` 的口径同源。
from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp_with_meta

# 通道语义（照 `decoder.py`：0-15 塔型 / 16 降级 / 17-20 超武 / 21-22 基地升级 / 23 HOLD）
HOLD = 23
TOWER_CHANNELS = tuple(range(16))
DOWNGRADE = 16
SUPER_CHANNELS = (17, 18, 19, 20)
# `decoder.py:369-373`：class 21 ⇒ UPGRADE_GENERATION_SPEED(31)，class 22 ⇒ UPGRADE_GENERATED_ANT(32)
BASE_UPGRADE_OP = {21: 31, 22: 32}
N_CHANNELS = 24
NO_POSITION = (-1, -1)
# 闪电（`OperationType.USE_LIGHTNING_STORM = 21`）—— 阶段 1 闪电奖励的判定用（见 `_apply_light_reward`）。
# 不 import SDK 常量：本模块顶层只依赖 decoder，保持轻量、避免循环导入。
LIGHTNING_OP = 21
# 闪电在 **24 类空间**里的通道号（`decoder.CHANNEL_TO_SUPER_WEAPON[17] == LIGHTNING_STORM`）。
# 2026-11-14（`AZAI_CAND_LIGHT_PRIOR`）：阶段 1 的「闪电高先验」就是往 `Q[LIGHTNING_CLS]` 里种一个值。
LIGHTNING_CLS = 17
# 建塔在 **24 类空间**里的通道号 = 0（`decoder.CHANNEL_TO_TOWER_TYPE[0] == BASIC`，
# 且 `fireable_features._class_costs` 只把"建塔"记到类 0）。
# ⚠️ 别把它和 `OperationType.BUILD_TOWER = 11`（**op 类型号**）混了 —— 通道号 ≠ op 类型号。
# 2026-11-17（`AZAI_CAND_BUILD_RULE`）：建塔落点规则接线的判定用这两颗常量。
BUILD_CLS = 0
BUILD_OP = 11


# ─── 规范化 bundle 键 ────────────────────────────────────────────────────────
def canon_ops(ops) -> tuple:
    """规范化 bundle：`(op_type,arg0,arg1)` 三元组的**排序**元组（HOLD=空束 ⇒ `()`）。

    排序而不是保序：不同通道/不同类序列可能解出**同一个** bundle（例：多个塔通道在空地都
    解成同一个 `BUILD_TOWER(x,y)`）⇒ 缓存/去重必须把它们认成同一条，否则白烧 rollout 预算。
    ⚠️ 真实下发的**顺序**不被排序影响：`canon_ops` 只当键用，bundle 本身保持生成顺序
    （`DOWNGRADE` 退钱在前、`BUILD` 在后这类顺序是**语义**，不能动）。
    """
    return tuple(sorted((int(o[0]), int(o[1]), int(o[2])) for o in (ops or ())))


def decode_channel_op(state, player: int, ch: int, x: int, y: int,
                      decode_mode: str = "legacy"):
    """**通道 + 位置 → Operation**（逐条照 `decoder.py`，不发明语义）。

    * `0-15`（`decode_mode="legacy"`，默认）：`_decode_tower_action`（`decoder.py:433-456`）——
      空格 ⇒ `BUILD_TOWER(x,y)`（**建 Basic，忽略 target_type**）；我方塔 ⇒ `UPGRADE_TOWER(tower_id, step)`
      （step 由 `upgrade_step`，`decoder.py:82-94`）；敌方塔 ⇒ `None`。
    * `0-15`（`decode_mode="split"`，2026-10-31 新增，`AZAI_CAND_DECODE=split`）：
      **通道 0 = 只在空格建 Basic**（我方塔/敌方塔 ⇒ `None`）；
      **通道 1-15 = 只在"我方塔格"上升级**（空格 ⇒ `None`），目标类型照旧由
      `upgrade_step(tower_type, CHANNEL_TO_TOWER_TYPE[ch])` 决定。
      动机：16 个塔通道在空格**都建 Basic** ⇒ 16→1 的别名冗余，且升级只能靠"游标碰巧落到已占格"，
      位置网又把空格排前面 ⇒ 升级几乎搜不到（`3b306b5` 冒烟：含升级只有 5.6%）。
      split 后：① 别名塌缩消失 ② 升级变成 bandit 的**正常臂**（合法格 = 我方塔格）。
    * `16`：我方塔格 ⇒ `DOWNGRADE_TOWER(tower_id)`（`decoder.py:426-428`）。
    * `17-20`：`CHANNEL_TO_SUPER_WEAPON` → `SUPER_WEAPON_TO_OP_TYPE`，位置即 (x,y)。
    * `21/22`：`UPGRADE_GENERATION_SPEED(31)` / `UPGRADE_GENERATED_ANT(32)`（无位置）。
    * `23`：HOLD ⇒ `None`（不产生 op；空 bundle）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    ch = int(ch)
    if 0 <= ch <= 15:
        if decode_mode != "split":
            return _decode_tower_action(state, int(player), ch, int(x), int(y))
        # ── split：通道 0 只建 Basic；通道 1-15 只升级 ─────────────────────────
        tower = state.tower_at(int(x), int(y))
        if ch == 0:
            # 空格才建（敌方占格/我方塔格都不建）
            if tower is None:
                return Operation(OperationType.BUILD_TOWER, int(x), int(y))
            return None
        if tower is None or int(tower.player) != int(player):
            return None                      # 升级只能在**我方塔格**
        step = upgrade_step(tower.tower_type, CHANNEL_TO_TOWER_TYPE[ch])
        if step is None:
            return None                      # 已到目标 / 到不了
        return Operation(OperationType.UPGRADE_TOWER, int(tower.tower_id), int(step))
    if ch == DOWNGRADE:
        tower = state.tower_at(int(x), int(y))
        if tower is not None and int(tower.player) == int(player):
            return Operation(OperationType.DOWNGRADE_TOWER, int(tower.tower_id))
        return None
    if ch in SUPER_CHANNELS:
        op_type = SUPER_WEAPON_TO_OP_TYPE[CHANNEL_TO_SUPER_WEAPON[ch]]
        return Operation(op_type, int(x), int(y))
    op_type = BASE_UPGRADE_OP.get(ch)
    if op_type is not None:
        return Operation(OperationType(int(op_type)))
    return None    # 23 = HOLD（该 head 什么都不出）


# ─── 位置表（每类：合法格 + 该通道位置图分数）────────────────────────────────
class _ClassCells:
    """某一通道在**当前局面**下的合法格与位置图分数（只建一次，决策内不变）。"""

    __slots__ = ("xs", "ys", "vals")

    def __init__(self, xs: np.ndarray, ys: np.ndarray, vals: np.ndarray):
        self.xs, self.ys, self.vals = xs, ys, vals

    def __len__(self) -> int:
        return int(self.vals.size)

    def argmax_cell(self) -> tuple:
        i = int(np.argmax(self.vals))
        return (int(self.xs[i]), int(self.ys[i]))

    def value_at(self, cell: tuple):
        px, py = int(cell[0]), int(cell[1])
        hit = np.nonzero((self.xs == px) & (self.ys == py))[0]
        if not hit.size:
            return None
        return float(self.vals[hit[0]])

    def rank_of(self, cell: tuple) -> int:
        """`cell` 在这张位置图里的名次（0-based；并列按 (x,y) 字典序）。

        只用计数（`vals > v` + 并列里 (x,y) 更小的），**不做全排序**。
        """
        v = self.value_at(cell)
        if v is None:
            return -1
        px, py = int(cell[0]), int(cell[1])
        rank = int(np.count_nonzero(self.vals > v))
        tie = self.vals == v
        if int(np.count_nonzero(tie)) > 1:
            rank += int(np.count_nonzero(tie & ((self.xs < px) | ((self.xs == px) & (self.ys < py)))))
        return rank

    def kth_cell(self, k: int) -> tuple:
        """名次 k（0-based）对应的格子。**用 `np.argpartition` 取第 k 大，不全排序。**

        2026-11-17：`vals` 由谁提供决定了"名次"的语义 —— 默认 = `action_map[类]`（位置网）；
        `AZAI_CAND_LIGHT_RULE=1` 时类 17 的 `vals` = **半径内敌方蚂蚁数**（见 `enemy_ant_counts`，
        在 `_reset_decision` 里换）；`AZAI_CAND_LIGHT_S1HP=<H>` 时类 17 的 `vals` =
        **现算 Δhp_us@H**（非候选 = `-inf`）；`AZAI_CAND_BUILD_S1HP=<H>` 时类 0（建塔）的 `vals` =
        **现算 Δhp_us@H**（不预筛 ⇒ 全部合法格都有分）；本函数与 `argmax_cell` 一行都不用改。

        并列处理：先用 `np.partition` 定"第 k 大的**值**"（O(n)），值**严格更大**的全排在
        它前面，剩下的第 `k - #greater` 个名额在"值等于第 k 大"的那一撮里按 (x,y) 字典序取
        （那一撮通常很短 ⇒ 不做全排序）。
        """
        n = len(self)
        if n <= 0:
            return NO_POSITION
        k = 0 if k < 0 else (n - 1 if k >= n else int(k))
        kth_val = float(-np.partition(-self.vals, k)[k])
        greater = np.nonzero(self.vals > kth_val)[0]
        ties = np.nonzero(self.vals == kth_val)[0]
        left = int(k) - int(greater.size)
        if 0 <= left < int(ties.size):
            order = np.lexsort((self.ys[ties], self.xs[ties]))   # ← 主键最后：先 x 再 y
            i = int(ties[order[left]])
            return (int(self.xs[i]), int(self.ys[i]))
        if greater.size:
            i = int(greater[0])
            return (int(self.xs[i]), int(self.ys[i]))
        i = int(np.argmax(self.vals))
        return (int(self.xs[i]), int(self.ys[i]))


# ─── 闪电落点规则（2026-11-17，`AZAI_CAND_LIGHT_RULE=1`；默认 0 ⇒ 一个字节都不执行）─────
# 动因（真对局证据）：`docs/lightning_landing_net_vs_rule_20261117.md` —— 只闪电不建塔的
# 镜像 A/B（n=256）里，**规则臂（半径 3 内敌蚁最多格）胜率 67.2%**，而 incumbent 位置网的
# `action_map[17]` argmax 只有 32.8%（Wilson [27.4,38.8]%，Δhp −3.20±0.76）。两臂闪电次数
# 相同（12.79 vs 12.81、转换率 100%）⇒ 差异纯来自**落点**。所以候选生成里类 17 的「格分值 /
# 名次 / argmax」改用这条规则；**其它类（建塔/升级/降级/18-20/21-22）仍走 posnet**。
def light_rule_radius() -> int:
    """闪电半径 = **引擎的** `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`（不硬编码 3）。

    同一条判据见 `Ant-Game/SDK/backend/model.py:411`（`WeaponEffect.in_range`：
    `hex_distance(self.x, self.y, x, y) <= SUPER_WEAPON_STATS[self.weapon_type].attack_range`）
    与 `engine.py:_apply_lightning_effect`（伤害步用它筛蚂蚁）。
    """
    from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType
    return int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range)


def _hex_dist_np(x0, y0, x1, y1):
    """`SDK.utils.geometry.hex_distance` 的**向量化**实现（逐点逐位相等）。

    引擎那版是标量 Python 函数（`geometry.py:21-30`），按 361 格 × 几十只蚂蚁逐对调用会到 ms
    级；这里按广播算成矩阵。**逐点相等**由 `code/test_match/probe_light_rule_wiring.py` 的
    自检对 19×19 全格对（130,321 对）正面断言 ⇒ 不是"自己发明的距离口径"。
    """
    x0 = np.asarray(x0, dtype=np.int64)
    y0 = np.asarray(y0, dtype=np.int64)
    x1 = np.asarray(x1, dtype=np.int64)
    y1 = np.asarray(y1, dtype=np.int64)
    dy = np.abs(y0 - y1)
    adx = np.abs(x0 - x1)
    half = dy // 2
    even = np.maximum(0, adx - half)                                # dy 偶
    p = (y0 % 2).astype(np.int64)                                   # 起点 y 的奇偶（引擎口径）
    odd = np.maximum(0, adx - half - np.where(x0 > x1, p, 1 - p))   # dy 奇
    return np.where(dy % 2 == 0, even, odd) + dy


def enemy_ant_counts(state, player: int, xs, ys, radius: int | None = None) -> np.ndarray:
    """逐格数「半径内**敌方**存活蚂蚁数」（闪电规则落点的格子分值；float64 便于直接当 `vals`）。

    * 半径默认 `light_rule_radius()`（= 引擎 `SUPER_WEAPON_STATS[...].attack_range`）；
    * 蚂蚁取 `state.ants` 里 `player != 我` 且 `is_alive()` 的（与 `engine.py:_apply_lightning_effect`
      的筛选条件一致：它只对敌方存活蚂蚁判 `effect.in_range`）；
    * 返回与 `xs/ys` 等长的 float64 数组（值域是**整数**，`int()` 后逐格可比）。
    """
    R = light_rule_radius() if radius is None else int(radius)
    x0 = np.asarray(xs, dtype=np.int64).reshape(-1)
    y0 = np.asarray(ys, dtype=np.int64).reshape(-1)
    if x0.size == 0:
        return np.zeros(0, dtype=np.float64)
    ants = [(int(a.x), int(a.y)) for a in state.ants
            if int(a.player) != int(player) and a.is_alive()]
    if not ants:
        return np.zeros(int(x0.size), dtype=np.float64)
    ax = np.asarray([a[0] for a in ants], dtype=np.int64)
    ay = np.asarray([a[1] for a in ants], dtype=np.int64)
    d = _hex_dist_np(x0[:, None], y0[:, None], ax[None, :], ay[None, :])
    return (d <= int(R)).sum(axis=1).astype(np.float64)


# 把「并列按 (x,y) 字典序」编码进分数用的步长。见 `_counts_to_rank_vals`：
# 命中数 ≤ 数百、float64 在 128 附近的 ulp ≈ 2.8e-14 ⇒ 1e-9 的间隔**严格可表示**。
_TIE_EPS = 1e-9


def _counts_to_rank_vals(counts) -> np.ndarray:
    """整数「命中数」→ **严格无并列**的等价排序分：`count - i × 1e-9`（i = 格在数组里的下标）。

    为什么要这层：`_ClassCells.kth_cell` 在**有并列**时要把整撮并列格 `lexsort` 一遍，而规则
    分值的并列组极大（典型局面 211/271 个格子都是「0 只」）⇒ 每次取格多花 ≈2 µs、一个决策
    累计可到 0.3–0.4 ms（`docs/light_rule_wiring_20261117.md` §5.4 的实测）。

    而 `xs/ys` 来自 `np.nonzero(pmask)` ⇒ **本来就是 (x,y) 字典序**，所以把这条并列规则直接
    编码进分数即可：排序结果与 `(count 降序, (x,y) 升序)` **完全等价**（`count` 是整数、间隔
    1e-9 ≫ float64 分辨率），但不再产生并列 ⇒ 走 `kth_cell` 的快路径。
    等价性不靠推理保证：`probe_light_rule_wiring.py --smoke` 对**全部名次**
    （`kth_cell(0..n-1)`，而不只是 argmax）逐格与「引擎口径的命中数 + (x,y) 字典序」对拍。
    """
    c = np.asarray(counts, dtype=np.float64)
    if c.size <= 1:
        return c
    return c - np.arange(c.size, dtype=np.float64) * _TIE_EPS


def light_rule_vals(state, player: int, xs, ys, radius: int | None = None) -> np.ndarray:
    """闪电落点的**最终格分值**（规则）= 半径内敌蚁数 + (x,y) 并列序编码。

    这是 `AZAI_CAND_LIGHT_RULE=1` 时 `cells[17].vals` 的**全部**内容（`_reset_decision` 一行调用）。
    """
    return _counts_to_rank_vals(enemy_ant_counts(state, player, xs, ys, radius=radius))


# ─── 建塔落点规则（2026-11-17，`AZAI_CAND_BUILD_RULE=1`；默认 0 ⇒ 一个字节都不执行）───────
# 动因（真对局证据）：`docs/build_landing_ab_20261117.md` —— 只建塔 + HOLD 的真对局 A/B 里，
# **`STRATEGIC_BUILD_ORDER` 首个合法格**（rule 臂）对现役位置网（inc 臂）**胜率 77.3%
# [69.4, 83.7]、Δhp +3.11±0.69**（n=128）；E3 小位置网赢现役 +2.20 但仍输规则 −1.24。
# ⇒ 建塔落点用这张常量表，不用位置网。接线套路与闪电版（`light_rule`）**完全同构**：
# 只换 `cells[0]` 的 `vals`（格分值），合法格集合与其它类一个字节都不动。
def build_rule_order(player: int) -> list:
    """`STRATEGIC_BUILD_ORDER[player]` 的 `(x,y)` 列表（**战略序**；越靠前越优先）。

    只读常量表（35 格；p0 首位是基地格 `(2,9)`、p1 是 `(16,9)`，永远不会合法 ⇒ 实际首位合法格
    通常是 `(4,9)`/`(14,9)`，与 A/B 臂的落点分布一致）。
    """
    from SDK.utils.constants import STRATEGIC_BUILD_ORDER
    return [(int(c[0]), int(c[1])) for c in STRATEGIC_BUILD_ORDER[int(player)]]


def build_rule_vals(player: int, xs, ys, am_vals) -> np.ndarray:
    """建塔落点的**最终格分值**（规则）= `-(战略序下标)`；不在战略序里的合法格给最低分。

    * 在 `STRATEGIC_BUILD_ORDER[player]` 里 ⇒ `-rank`（越靠前越大）⇒ `argmax_cell` / `kth_cell(0)`
      就是**战略序第一个合法格**（与 `lb_build_rule.py` 的 `scores()` 同一口径：
      同一格重复出现时取**最早**的下标，`rank.setdefault`）。
    * **不在战略序里、却合法的格**（本引擎上罕见：legal 只落在 highland，而战略序 35 格里有
      2 格不是 highland ⇒ 该分支在实测 dp 上一次都没触发，但必须显式实现）：
      给**低于任何战略序格**的分数，并且它们之间**保持原有的相对次序** = **`action_map` 降序、
      并列按 `(x,y)` 字典序** ⇒ 用 `-(L + 1 + 名次)`（L = 战略序长度）。
      索引来自 `np.nonzero(pmask)` ⇒ 下标升序本身就是 `(x,y)` 字典序，所以 `lexsort` 的次键用下标。
    * 分值全部**互不相同**（战略序格 `-0..-(L-1)`，后备格 `≤-(L+1)`）⇒ `kth_cell` 不会进并列分支。
    """
    order = build_rule_order(player)
    n_order = len(order)
    rank: dict = {}
    for k, cell in enumerate(order):
        rank.setdefault(cell, k)          # 重复出现 ⇒ 取最早（与 `lb_build_rule._rank` 同口径）
    x0 = np.asarray(xs, dtype=np.int64).reshape(-1)
    y0 = np.asarray(ys, dtype=np.int64).reshape(-1)
    n = int(x0.size)
    out = np.empty(n, dtype=np.float64)
    unlisted: list = []
    for i in range(n):
        k = rank.get((int(x0[i]), int(y0[i])))
        if k is None:
            unlisted.append(i)
        else:
            out[i] = -float(k)
    if unlisted:
        idx = np.asarray(unlisted, dtype=np.int64)
        am = np.asarray(am_vals, dtype=np.float64)[idx]
        order_u = idx[np.lexsort((idx, -am))]      # 主键 = -action_map（降序），次键 = 下标（(x,y) 序）
        for k, i in enumerate(order_u.tolist()):
            out[int(i)] = -(float(n_order) + 1.0 + float(k))
    return out


def _s1hp_stat_fields(st: dict) -> dict:
    """把 `self.light_s1hp`（一笔决策的 s1hp 读数）摊成 `last_stats` 里的 7 个 key。

    默认（`AZAI_CAND_LIGHT_S1HP` 未设）⇒ `h=0`、`ms/argmax/hold_hp=None`、其余 0
    ⇒ **字段恒存在**（下游无脑读不会 KeyError），且与改动前逐位不变。
    """
    st = st or {}
    arg = st.get("argmax")
    hold = st.get("hold_hp")
    ms = st.get("ms")
    return {
        "light_s1hp_h": int(st.get("h", 0) or 0),
        "light_s1hp_ms": (None if ms is None else float(ms)),
        "light_s1hp_argmax": (list(arg) if arg is not None else None),
        "light_s1hp_changed": int(st.get("changed", 0) or 0),
        "light_s1hp_n_scored": int(st.get("n_scored", 0) or 0),
        "light_s1hp_hold_hp": (None if hold is None else int(hold)),
        "light_s1hp_apply_fail": int(st.get("apply_fail", 0) or 0),
    }


def _build_s1hp_stat_fields(st: dict) -> dict:
    """把 `self.build_s1hp`（建塔落点的一笔 s1hp 读数）摊成 `last_stats` 里的 7 个 key。

    与闪电版 `_s1hp_stat_fields` **完全同构**，只是前缀换成 `build_s1hp_`（两个 env 可以同时开：
    闪电换类 17 的 `vals`、建塔换类 0 的 `vals`，互不干扰）。
    默认（`AZAI_CAND_BUILD_S1HP` 未设）⇒ `h=0`、`ms/argmax/hold_hp=None`、其余 0
    ⇒ **字段恒存在**且与改动前逐位不变。
    """
    st = st or {}
    arg = st.get("argmax")
    hold = st.get("hold_hp")
    ms = st.get("ms")
    return {
        "build_s1hp_h": int(st.get("h", 0) or 0),
        "build_s1hp_ms": (None if ms is None else float(ms)),
        "build_s1hp_argmax": (list(arg) if arg is not None else None),
        "build_s1hp_changed": int(st.get("changed", 0) or 0),
        "build_s1hp_n_scored": int(st.get("n_scored", 0) or 0),
        "build_s1hp_hold_hp": (None if hold is None else int(hold)),
        "build_s1hp_apply_fail": int(st.get("apply_fail", 0) or 0),
    }


class UnifiedCandidateGen:
    """方案 D 的候选生成器（**每条候选各跑一次确定性 idle rollout ⇒ 按分取 top-k**）。"""

    def __init__(self,
                 k: int = 48,
                 beta: float = 3.0,
                 ucb_c: float = 1.0,
                 n_heads: int = 3,
                 pool_mult: float = 1.5,
                 attempts_mult: int = 6,
                 force_hold: bool = True,
                 tau: float = 1.0,
                 steps_per_shape: int = 12,
                 steps_total: int = 0,
                 seed: int = 0,
                 decode_mode: str = "legacy",
                 mode: str = "unified",
                 verbose: bool = False,
                 class_prior_fn=None,
                 s1_mix: float = 0.0,
                 class_prior_on: bool = False,
                 s1_light_reward: float = 0.0,
                 resample: bool = False,
                 resample_limit: int = 8,
                 light_prior: float = 0.0,
                 light_rule: bool = False,
                 light_s1hp_h: int = 0,
                 light_s1hp_topk: int = 24,
                 build_rule: bool = False,
                 build_s1hp_h: int = 0) -> None:
        # 2026-11-02（shape_pin）：候选生成模式。
        #   `unified`（默认）= 阶段 1 按 s1 取 top-k（现役统一候选，行为逐位不变）；
        #   `shape_pin` = 阶段 1 结束后**锁定 s1 第一名候选的有序类序列**，只在该序列内按
        #     位置游标顺序（网络先验 argmax→rank k+1）取前 k 个位置进阶段 2（介于 pin 与
        #     unified 之间）。默认关 ⇒ 不影响现役 unified/pin。见 docs/shape_pin_mode_20261102.md。
        #   `unified_single`（2026-11-04）= 类 bandit **只采 1 个类**（UCB argmax），3 个头都钉这个类
        #     （≈ pin 的 `pinned=[_ccls]*3`）⇒ 单类束，位置游标给这个类选位置；其余与 unified 逐字一致。
        assert mode in ("unified", "shape_pin", "unified_single"), mode
        self.mode = str(mode)
        self.k = max(1, int(k))
        self.beta = float(beta)
        self.ucb_c = float(ucb_c)
        # 2026-10-31（`AZAI_CAND_DECODE`）：塔通道的解码模式。
        #   `legacy`（默认）= 0-15 全走 `_decode_tower_action`（空格建 Basic / 我方塔升级）；
        #   `split`  = 通道 0 只建 Basic、通道 1-15 只在我方塔格升级（消掉 16→1 的别名冗余，
        #              并让"升级"成为 bandit 的正常臂）。**默认 legacy ⇒ 行为与 3b306b5 逐位相同**。
        assert decode_mode in ("legacy", "split"), decode_mode
        self.decode_mode = str(decode_mode)
        # 一个 bundle 最多几个 op：与网络头数一致（3）。HOLD 占一个头 ⇒ 自然产生 1/2 op 的束。
        self.n_heads = max(1, int(n_heads))
        # 生成的**候选池** = k × pool_mult（多生成一些，再按阶段 1 分数取 top-k）
        self.pool_mult = max(1.0, float(pool_mult))
        # 去重后仍凑不满 ⇒ 最多再试 k×attempts_mult 次
        self.attempts_mult = max(1, int(attempts_mult))
        self.force_hold = bool(force_hold)
        # 2026-10-29 修正 ①：**束内允许重复类**（`[build,build]` 要能生成）⇒ 头 0 用 UCB argmax
        #   （exploit），头 1..n-1 用 `softmax(UCB/τ)` **采样**（设计 §方案 D 步骤 1 原话：
        #   "按 Q[c] 的分布随机选类 c（UCB1 或 softmax）"）。τ→∞ 均匀；τ→0 退化成全取 argmax
        #   （= 每束 `[c,c,c]`，会把 `[build,lightning]` 这类互异组合挤掉）。
        self.tau = max(1e-6, float(tau))
        # 2026-10-29 修正 ④：命中缓存 ⇒ 复用分数 + **推进游标一格**继续试 ⇒ 每个形状一次最多走几格
        self.steps_per_shape = max(1, int(steps_per_shape))
        # 每次决策的**位置推进总步数**上限（0 ⇒ max(1024, 16k)）；防止"形状多 × 步数多"拖慢决策。
        #   实测代价 ≈ 0.3 ms/步（纯解码+can_apply，无 rollout）⇒ 1024 步 ≈ 0.3 s，相对阶段 2 可忽略；
        #   而步数不足会让"可达空间没枚举完"被误读成"候选塌缩"（`collapse_probe_p0_bigbudget.log`）。
        self.steps_total = (max(1024, 16 * self.k) if int(steps_total) <= 0
                            else max(1, int(steps_total)))
        # 类采样的随机流种子（默认 0；实际种子 = 本值 ⊕ **状态指纹** ⇒ 同局面结果可复现）
        self.cand_seed = int(seed)
        self.verbose = bool(verbose)
        # 类先验（2026-11-02，`AZAI_QNET_CLASS_PRIOR=1` 时由搜索器注入；默认 None ⇒ 零影响）：
        #   `(state, player, classes) -> {class: float}`。`_reset_decision` 里用它把
        #   `Q[c]` 初始成 `[Q(s, a_c)]`（而不是空表=均匀），让 bandit 一开始偏向值钱类。
        self.class_prior_fn = class_prior_fn
        # s1 持久 Q 网项（2026-11-02，`AZAI_QNET_S1_MIX=w1`；默认 0 ⇒ 零影响）：
        #   在阶段 1 bandit 的利用项上**每次**加 `w1 × zscore(Q_net(s,a_c))`（持久偏置，
        #   不像类先验那种"一次性 init 后让 rollout 覆盖"）。z-score 在当次决策的 legal 类上做。
        #   `class_prior_on` = 是否还要把 Q[c] 初始化成该类先验（两者独立、可叠加）。
        self.s1_mix = float(s1_mix)
        self.class_prior_on = bool(class_prior_on)
        # 阶段 1 闪电奖励（2026-11-13，`AZAI_CAND_LIGHTNING_S1_REWARD=λ`；默认 0 ⇒ 零开销、逐位不变）：
        #   在**动作 rollout 分**上给含闪电（op 21）的候选加固定偏置 λ（量纲 = HP，rollout 分就是
        #   终局血差）。动机：`two_hypotheses_quant` §3.3 里「能放没放」34.3% 卡在阶段 1 的
        #   bandit + top-k（闪电候选 rollout 分系统性偏低被刷掉）；反事实差分测出闪电因果贡献
        #   +4.10 HP ⇒ 用 λ ∈ {1,2,4}（=1/4、1/2、1 倍）把闪电候选顶进 top-k。
        #   ⚠️ 只改**进池的排序分**（`picked_out` / `_shape_pin_topk` 返回的 scores），**不改**
        #   bandit 的 `_credit`（Q[c] 只吃原始 rollout 分）⇒ 池本身不变，只有排序/入选变。
        #   与阶段 2 叶子奖励 `AZAI_LEAF_LIGHTNING_K` 正交（一个管进不进菜单，一个管进了值不值）。
        self.s1_light_reward = float(s1_light_reward)
        # 2026-11-14（`AZAI_CAND_RESAMPLE=1`；默认 0 ⇒ **现役逐位不变**）：
        #   **decode 顺序随机 shuffle + 不完整类组作废重采样**（设计 `unified_cand_design_20261029.md`
        #   **§7**；证据 `lightning_cand_missing_probe_20261114.md`：`sorted(shape)` 让闪电(17)恒排最后，
        #   前面的建塔/升级先把金币花到 <90 ⇒ 闪电 op 被 `can_apply(pending)` **静默丢弃**
        #   ⇒「能放闪电但候选清单没有闪电」的 98.4%）。
        #   * OFF：`_decode_group` 按类号升序逐条 `can_apply`，失败的槽**静默丢弃**（= 改动前，逐位不变）；
        #   * ON ：decode 前用**决策内随机流** `self._rng`（状态指纹种子化 ⇒ 同局面可复现）shuffle
        #     `(类, 位置)` 配对（探索「拆塔→闪电」这类顺序敏感组合的合法顺序）；
        #     任何槽被**真丢**（解不出 op / `can_apply` 失败）⇒ 整束**作废**：不产出候选、
        #     **不推进位置游标**、**不记 `N[c]`**，回到 `_pick_group` 重采样；
        #     连续作废达 `resample_limit` ⇒ 退化**单类束**兜底（`legal` 类的位置掩码已含金币 ⇒ 必完整），
        #     再走不动才停（HOLD 已在 ① 恒进池，不需要另造一条）。
        #   ⚠️ "真丢"不含 **重复 op 去重**（`dup`）：`(21,21)` 两槽都解出 `UPGRADE_GENERATION_SPEED`
        #     时 bundle 语义不变，若也算不完整则该形状**永远**不被接受、`N[c]` 不涨 ⇒ UCB 探索项
        #     一直最高 ⇒ 反复采样 ⇒ 连续作废打满上限。`_last_drop["incomplete_strict"]` 里保留了
        #     §7.2 的字面口径（`len(classes) < len(group)`）供对照。
        self.resample = bool(resample)
        self.resample_limit = max(1, int(resample_limit))
        # 2026-11-14（`AZAI_CAND_LIGHT_PRIOR=hp`；默认 0.0 ⇒ **不启用**、逐位不变）：
        #   **阶段 1 的闪电高先验** —— `_reset_decision` 里把 `Q[17]` 初始化成 `[light_prior]`
        #   （而不是空表=均匀），量纲 = HP（阶段 1 确定性 idle rollout 分，闪电约 +0.3）。
        #   动机：A/B 里 decode 修复只把「③ 进 top-k」从 76% 提到 86%，「进 top-k 后选中」
        #   ≈65% 没动 ⇒ 试「先验」这条与 decode 正交的路（`docs/plan_light_prior_probe_20261114.md`）。
        #   ⚠️ UCB 的 `n<=0 → +inf` 分支不动 ⇒ 先验只在闪电**被试过 ≥1 次之后**通过 `_q_util`
        #   生效（= "被试一次后更常被再选"，不是"一开始就抢在别的臂前面"）。
        self.light_prior = float(light_prior)
        # 2026-11-17（`AZAI_CAND_LIGHT_RULE=1`；默认 **False ⇒ 现役逐位不变**）：
        #   闪电（类 17）的**格子分值/名次/argmax** 换成「半径内敌方蚂蚁数最多」
        #   （半径 = 引擎 `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`，见
        #   `light_rule_radius`；并列按 (x,y) 字典序 —— 就是 `_ClassCells` 现成的口径）。
        #   唯一改动点在 `_reset_decision` 里构造 `cells[17]` 的那一行；下游 `argmax_cell` /
        #   `kth_cell`（位置游标）/ `_shape_pin_topk` **全部自动继承**，一行不改。
        #   **其它类完全不动**（仍走 `action_map[ch]`）；HOLD/基地升级本来无位置。
        #   证据：`docs/lightning_landing_net_vs_rule_20261117.md`（规则落点真对局胜率 67.2%）。
        #   接线读数：`docs/light_rule_wiring_20261117.md`。
        self.light_rule = bool(light_rule)
        # 2026-11-17（`AZAI_CAND_LIGHT_S1HP=<H>`；**空/0 = 关闭，默认关** ⇒ 现役逐位不变）：
        #   闪电（类 17）的**格子分值**换成「决策时现算的 Δhp_us@H」——
        #   `clone(state)` → 双方 idle 推进 H 回合 → 读 `hp_us = bases[player].hp`；
        #   候选格先按「半径内敌蚁数」预筛 top-K（= 规则臂的分数表，规则 argmax 必在候选里），
        #   逐候选 `Δ = hp_us(cell) − hp_us(HOLD)`，并列按 (x,y) 字典序。
        #   **单一实现**：`my_ai/az_intent/light_s1hp.score_cells_s1hp_with_meta`
        #   （`code/test_match/lb_lightning_s1hp.py` 调的是同一个函数）。
        #   ⚠️ 只换 `vals`（谁排第一 / 第 k 名），**合法格集合 `xs/ys` 一个都不动**（与 `light_rule`
        #   同一原则）；其它类仍走 `action_map`。**不调 `set_rng_state`**，只在 clone 上
        #   `apply/advance` ⇒ 不污染主状态 RNG（证据见 `docs/lightning_s1hp_vs_rule_20261117.md` §2.1）。
        #   证据：`docs/lightning_s1hp_vs_rule_20261117.md`（`s1hp32` vs 规则 75.0%，Δhp +7.00±0.78）；
        #   接线读数：`docs/light_s1hp_wiring_20261117.md`。
        self.light_s1hp_h = max(0, int(light_s1hp_h))
        # 预筛候选数（默认 24，与 harness 的 `AZAI_S1HP_TOPK` 默认同值）；`<=0` ⇒ 不预筛。
        self.light_s1hp_topk = int(light_s1hp_topk)
        # 2026-11-17（`AZAI_CAND_BUILD_RULE=1`；默认 **False ⇒ 现役逐位不变**）：
        #   建塔（**位置网通道 0** = 建 BASIC；op 类型号 11 是 `BUILD_TOWER`，两者别混）的
        #   **格子分值/名次/argmax** 换成「`STRATEGIC_BUILD_ORDER[player]` 里的下标取负」
        #   ⇒ argmax / 游标第 0 名 = **战略序第一个合法格**（`build_rule_vals`）。
        #   唯一改动点在 `_reset_decision` 里构造 `cells[0]` 的那一行；下游 `argmax_cell` /
        #   `kth_cell`（位置游标）/ `_shape_pin_topk` 全部自动继承。
        #   **合法格集合与其它类完全不动**（1-15 升级 / 16 降级 / 17-20 超武 / 21-22 基地升级
        #   仍走 `action_map`）。证据：`docs/build_landing_ab_20261117.md`（rule 对现役位置网
        #   胜率 77.3%、Δhp +3.11±0.69）。接线读数：`docs/build_rule_wiring_20261117.md`。
        self.build_rule = bool(build_rule)
        # 2026-11-17（`AZAI_CAND_BUILD_S1HP=<H>`；**空/0 = 关闭，默认关** ⇒ 现役逐位不变）：
        #   建塔（**位置网通道 0** = 建 BASIC；op 类型号 **11** 是 `BUILD_TOWER`，两者别混）的
        #   **格子分值**换成「决策时现算的 Δhp_us@H」—— 与闪电那条 `light_s1hp` **完全同构**：
        #   `clone(state)` → 落 `BUILD_TOWER(x,y)` → 双方 idle 推进 H 回合 → 读 `hp_us`；
        #   候选格 = **全部合法建塔格**（~31.5 个，**不预筛**：闪电那套"半径内敌蚁数 top-K"
        #   是给 271 个候选设计的，建塔用它会引入无关排序且规则臂是战略序）；
        #   逐候选 `Δ = hp_us(cell) − hp_us(HOLD)`，并列按 (x,y) 字典序。
        #   **单一实现**：`my_ai/az_intent/light_s1hp.score_cells_s1hp_with_meta`
        #   （`code/test_match/lb_build_s1hp.py` 的 A/B 臂同源）。
        #   ⚠️ 只换 `vals`（谁排第一 / 第 k 名），**合法格集合 `xs/ys` 一个都不动**；
        #   其它类仍走 `action_map`。**不调 `set_rng_state`**，只在 clone 上 `apply/advance`
        #   ⇒ 不污染主状态 RNG。
        #   **与 `build_rule` 的优先级**：两者都开 ⇒ **本臂优先**，`build_rule` 被忽略（见下方 warning）。
        #   证据：`docs/build_s1hp_vs_rule_20261117.md`（`bs1hp32` vs 规则 83.6% [76.2,89.0]、
        #   Δhp +4.45±0.98；vs 同一标签训出来的网 92.2%；H=64 / K=8 都是 66.4% ⇒ 更长/多偏移更差）。
        #   接线读数：`docs/build_s1hp_wiring_20261117.md`。
        self.build_s1hp_h = max(0, int(build_s1hp_h))
        if self.build_rule and self.build_s1hp_h > 0:
            # 用户要求：两个 env 同时开时打一条 warning 说明，并让 `build_s1hp` **优先**。
            print(f"[cand] ⚠️ AZAI_CAND_BUILD_RULE=1 与 AZAI_CAND_BUILD_S1HP="
                  f"{self.build_s1hp_h} 同时开 ⇒ 建塔落点用 build_s1hp（**优先**）："
                  f"build_rule 的 `vals` / `build_argmax_rule` 被忽略"
                  f"（`last_stats.build_rule` 仍报 1），其余字段/日志照旧",
                  file=sys.stderr, flush=True)
        # 阶段 1 的 rollout 函数（由搜索器注入：`(state, player, bundles) -> np.ndarray`）
        self.rollout_fn = None
        # 缓存：规范化 bundle → [value]（同一 bundle 只算一次；也给阶段 2 复用；**跨形状共享**）
        self.cache: dict = {}
        # 最近一次决策的读数（给日志/报告用）
        self.last_stats: dict = {}
        self._reset_state()

    # ── 决策内状态 ────────────────────────────────────────────────────────
    def _reset_state(self) -> None:
        self.state = None
        self.player = 0
        self.AM = None
        self.pmask = None
        self.cmask = None
        self.cells: dict = {}
        self.legal: list = []
        self.Q: dict = {}          # 类 → 已观测分数列表（玻尔兹曼加权利用项的原料）
        self.N: dict = {}          # 类 → 被选中次数（UCB 的 n）
        self.N_total = 0
        # 2026-10-29 修正 ③：游标**按带重数的规范多重集（= bundle 形状）索引，每形状独立推进**。
        #   `cursor[形状] = {"t": 已推进步数, "pos": [已提议过的位置组合, ...]}`
        self.cursor: dict = {}
        self.dead: set = set()     # 该局面下位置组合已穷尽的形状（避免重复空转）
        self._rng = None           # 决策内类采样随机流（由状态指纹种子化）
        self.cache = {}
        self.qnet_z: dict = {}     # 类 → zscore(Q_net(s, a_c))（s1_mix 持久项用）
        # 2026-11-17（`AZAI_CAND_LIGHT_RULE`）：闪电合法格上的两个 argmax（覆盖率读数用；只读）。
        #   **只在规则开启时填**（默认 None ⇒ 连一次 `argmax` 都不多算 ⇒ 现役路径零影响）：
        #   `light_posnet_argmax` = `action_map[17]` 在闪电合法格上的 argmax，
        #   `light_rule_argmax`   = 规则（半径内敌蚁数）的 argmax。见 `_reset_decision`。
        self.light_posnet_argmax = None
        self.light_rule_argmax = None
        # 2026-11-17（`AZAI_CAND_BUILD_RULE`）：建塔落点的两个 argmax（覆盖率读数用；只读）。
        #   **只在规则开启时填**（默认 None ⇒ 连一次 `argmax` 都不多算 ⇒ 现役路径零影响）：
        #   `build_posnet_argmax` = `action_map[0]` 在建塔合法格上的 argmax，
        #   `build_rule_argmax`   = 规则（战略序首个合法格）。见 `_reset_decision`。
        self.build_posnet_argmax = None
        self.build_rule_argmax = None
        # 2026-11-17（`AZAI_CAND_LIGHT_S1HP`）：闪电落点 = 现算 Δhp 的读数（**只在开的时候填**）：
        #   `argmax` = Δhp 最大的格（并列按 (x,y) 字典序）、`ms` = 本决策打分墙钟、
        #   `changed` = 与 posnet argmax 是否不同、`n_scored` = 实际克隆打分的候选数、
        #   `hold_hp` = HOLD 基线 hp、`apply_fail` = clone 上 `can_apply` 失败的候选数。
        #   默认（关）⇒ 全 None/0 ⇒ 与改动前逐位不变。
        self.light_s1hp_argmax = None
        self.light_s1hp = dict(h=0, ms=None, argmax=None, changed=0, n_scored=0,
                               hold_hp=None, apply_fail=0)
        # 2026-11-17（`AZAI_CAND_BUILD_S1HP`）：**建塔**落点 = 现算 Δhp 的读数（只在开的时候填）。
        #   与闪电那个 dict **同构**（`ms` = 本决策打分墙钟、`argmax` = Δhp 最大格、
        #   `changed` = 与 posnet argmax 是否不同、`n_scored` = clone 打分候选数、
        #   `hold_hp` = HOLD 基线、`apply_fail` = clone 上 `can_apply` 失败数）。
        #   默认（关）⇒ 全 None/0 ⇒ 与改动前逐位不变。
        self.build_s1hp_argmax = None
        self.build_s1hp = dict(h=0, ms=None, argmax=None, changed=0, n_scored=0,
                               hold_hp=None, apply_fail=0)
        # 最近一次 `_decode_group` 的逐槽丢弃统计（2026-11-14，`AZAI_CAND_RESAMPLE` 用；
        # 见 `_decode_group`）。默认视为"完整"，避免任何未经过 decode 的读取拿到脏值。
        self._last_drop: dict = {"n_slots": 0, "kept": 0, "none": 0, "dup": 0, "illegal": 0,
                                 "incomplete": False, "incomplete_strict": False}

    def _reset_decision(self, state, player: int, net_out: dict) -> None:
        from my_ai.decoder import make_class_mask, make_position_masks

        self._reset_state()
        self.state = state
        self.player = int(player)
        self.AM = np.asarray(net_out["action_map"], dtype=np.float32)
        # `intent_decoding=False`：**连金币一起查**（建塔/升级/超武买不起就不进位置掩码）
        #   ⇒ 位置枚举天然"买得起"，后面的 `can_apply` 只是**兜底**，不是唯一防线。
        self.pmask = make_position_masks(state, self.player, intent_decoding=False)
        if self.decode_mode == "split":
            # 2026-10-31（`AZAI_CAND_DECODE=split`）：把塔通道的合法位置**按角色切开** ——
            #   通道 0（建 Basic）只在**空格**；通道 1-15（高级塔）只在**我方塔格**。
            #   复用 `make_position_masks` 的代价逻辑（空格=建塔费、我方塔=升级费），只是加掩码约束
            #   ⇒ 金币门槛语义不变，变的只是"哪个通道能在哪类格子上出手"。
            my_cell = np.zeros_like(self.pmask[0], dtype=bool)
            for _t in state.towers_of(self.player):
                my_cell[int(_t.x), int(_t.y)] = True
            self.pmask[0] = self.pmask[0] & (~my_cell)      # 只建（空格）
            for _ch in range(1, 16):
                self.pmask[_ch] = self.pmask[_ch] & my_cell  # 只升级（我方塔格）
        self.cmask = make_class_mask(state, self.player, position_mask=self.pmask,
                                     intent_decoding=False)
        for ch in range(min(N_CHANNELS, int(self.AM.shape[0]))):
            if not bool(self.pmask[ch].any()):
                continue
            xs, ys = np.nonzero(self.pmask[ch])
            vals = self.AM[ch][xs, ys].astype(np.float64)
            # 2026-11-17（`AZAI_CAND_LIGHT_RULE=1`；默认 0 ⇒ 这个 `if` 恒不执行、逐位不变）：
            #   **本文件里唯一的落点接线点** —— 只换闪电(17)的 `vals`（格分值），
            #   合法格集合 `xs/ys` 一个都不动 ⇒ 候选/游标/去重的**空间**不变，变的只是
            #   "哪一格排第一/第 k 名"。`_ClassCells` 的并列按 (x,y) 字典序 ⇒ 规则也是确定性的。
            if self.light_rule and int(ch) == LIGHTNING_CLS:
                self.light_posnet_argmax = _ClassCells(xs, ys, vals).argmax_cell()  # 覆盖率基准
                # 规则分值 = 半径内敌蚁数；`light_rule_vals` 同时把「并列按 (x,y)」编码进分数
                # （严格等价，但省掉 `kth_cell` 的并列 lexsort —— 见 `_counts_to_rank_vals`）。
                vals = light_rule_vals(self.state, self.player, xs, ys)
                self.light_rule_argmax = _ClassCells(xs, ys, vals).argmax_cell()
            # 2026-11-17（`AZAI_CAND_LIGHT_S1HP=<H>`；默认 `h=0` ⇒ 这个 `if` 恒不执行、逐位不变）：
            #   第二个落点接线点，与上面 `light_rule` **同一个位置**（`vals` = 格分值）：
            #   闪电落点换成「**决策时现算的 Δhp_us@H**」（单一实现在 `light_s1hp.py`）。
            #   * 候选格集合 `xs/ys` **一个都不动**（只换分值 ⇒ 空间不变，变的是排序）；
            #   * 非候选格（预筛 top-K 之外 / clone 上 `can_apply` 失败）= `-inf`
            #     （与 harness 的 `scores` 分数表同口径 ⇒ 游标永远不会选到它们）；
            #   * 空 dict（门控异常/无合法格，正常不该发生）⇒ 全 `-inf`，**不崩**；
            #   * 不调 `set_rng_state`；只在 `state.clone()` 上 `apply/advance`
            #     ⇒ 主状态（含 RNG 流）一个字节都不动。
            if self.light_s1hp_h > 0 and int(ch) == LIGHTNING_CLS:
                import time as _time
                self.light_posnet_argmax = _ClassCells(xs, ys, vals).argmax_cell()  # 变化率基准
                _t_s1 = _time.perf_counter()
                _d_by_cell, _s1meta = score_cells_s1hp_with_meta(
                    self.state, self.player, self.pmask[ch],
                    horizon=self.light_s1hp_h, topk=self.light_s1hp_topk)
                _ms = (_time.perf_counter() - _t_s1) * 1000.0
                _s1vals = np.full(vals.shape, -np.inf, dtype=np.float64)
                if _d_by_cell:
                    _pos = {(int(_x), int(_y)): _i
                            for _i, (_x, _y) in enumerate(zip(xs, ys))}
                    for (_cx, _cy), _dv in _d_by_cell.items():
                        _i = _pos.get((int(_cx), int(_cy)))
                        if _i is not None:
                            _s1vals[_i] = float(_dv)
                vals = _s1vals
                self.light_s1hp_argmax = _ClassCells(xs, ys, vals).argmax_cell()
                self.light_s1hp = dict(
                    h=int(self.light_s1hp_h), ms=float(_ms),
                    argmax=self.light_s1hp_argmax,
                    changed=int(tuple(self.light_s1hp_argmax)
                                != tuple(self.light_posnet_argmax)),
                    n_scored=int(_s1meta["n_scored"]),
                    hold_hp=int(_s1meta["hold_hp"]),
                    apply_fail=int(_s1meta["apply_fail"]),
                )
                # 2026-11-17（覆盖率诊断，**只读**；用户要求）：把两个"对照基准"一起记进
                #   `self.light_s1hp`，供 verbose 的 `[cand] s1hp_cov` 行回答
                #   「落点被阶段 2 改掉时，改去了哪（网络？规则？其它）」。口径：
                #   * `posnet_argmax` = 上面那行**已经算过**的 `self.light_posnet_argmax`
                #     （Δhp 替换**之前**的 `action_map[17]` argmax，即现役落点基准）；
                #   * `rule_argmax` = 半径内敌蚁数 argmax（与 `AZAI_CAND_LIGHT_RULE=1`
                #     走**同一份** `light_rule_vals`，不复制口径）。
                #   ⚠️ 只写进这个读数 dict：**不碰** `vals` / 候选格集合 `xs/ys` /
                #   `self.light_rule_argmax`（后者的语义属于 `light_rule` 那条轴，保持独立）。
                #   默认（`light_s1hp_h=0`）⇒ 这个分支不执行 ⇒ 一行都不多算。
                self.light_s1hp["posnet_argmax"] = self.light_posnet_argmax
                self.light_s1hp["rule_argmax"] = _ClassCells(
                    xs, ys, light_rule_vals(self.state, self.player, xs, ys)).argmax_cell()
                # 耗时保护（用户要求）：> 400 ms/决策 ⇒ 打一条 warning，**但不改行为**。
                if _ms > 400.0:
                    print(f"[cand] ⚠️ 闪电 s1hp 单决策耗时 {_ms:.0f} ms > 400 ms "
                          f"(H={self.light_s1hp_h} 预筛topk={self.light_s1hp_topk} "
                          f"合法格={int(xs.size)} 已打分={_s1meta['n_scored']} "
                          f"apply_fail={_s1meta['apply_fail']}) —— 只报警，不改行为",
                          file=sys.stderr, flush=True)
            # 2026-11-17（`AZAI_CAND_BUILD_RULE=1`；默认 0 ⇒ 这个 `if` 恒不执行、逐位不变）：
            #   建塔落点接线点（与上面 `light_rule` **同一个位置**，只换 `ch == 0` 的 `vals`）：
            #   分值 = `-(STRATEGIC_BUILD_ORDER[player] 下标)` ⇒ argmax / 游标第 0 名 =
            #   **战略序第一个合法格**。合法格集合 `xs/ys` **一个都不动**；其它类仍走 `action_map`。
            #   ⚠️ `ch == 0` 是**位置网通道号**（建 BASIC），不是 op 类型号 11（`BUILD_TOWER`）。
            #   ⚠️ 与下一段 `build_s1hp` 的优先级：`build_s1hp_h > 0` 时本段**不执行**
            #   （= build_s1hp 优先；两 env 同时开的那条 warning 在 `__init__` 里打过）。
            if self.build_rule and self.build_s1hp_h <= 0 and int(ch) == BUILD_CLS:
                self.build_posnet_argmax = _ClassCells(xs, ys, vals).argmax_cell()  # 覆盖率基准
                vals = build_rule_vals(self.player, xs, ys, vals)
                self.build_rule_argmax = _ClassCells(xs, ys, vals).argmax_cell()
            # 2026-11-17（`AZAI_CAND_BUILD_S1HP=<H>`；默认 `h=0` ⇒ 这个 `if` 恒不执行、逐位不变）：
            #   建塔落点换成「**决策时现算的 Δhp_us@H**」（单一实现 `light_s1hp.py`，
            #   落子 op = `make_build_op` = `BUILD_TOWER(11)`，**不是**闪电的 21）。
            #   * 候选格集合 `xs/ys` **一个都不动**（仍 = `make_position_masks(...)[0]`）；
            #   * **不预筛**（`prescreen=False`）：建塔只有 ~31.5 个合法格，全部打分；
            #   * 非候选格（clone 上 `can_apply` 失败 / 空表）= `-inf` ⇒ 游标永远不会选到；
            #   * 空 dict（正常不该发生）⇒ 全 `-inf`，**不崩**；
            #   * 不调 `set_rng_state`；只在 `state.clone()` 上 `apply/advance`
            #     ⇒ 主状态（含 RNG 流）一个字节都不动。
            if self.build_s1hp_h > 0 and int(ch) == BUILD_CLS:
                import time as _time
                self.build_posnet_argmax = _ClassCells(xs, ys, vals).argmax_cell()  # 变化率基准
                _t_b = _time.perf_counter()
                _b_by_cell, _bmeta = score_cells_s1hp_with_meta(
                    self.state, self.player, self.pmask[ch],
                    horizon=self.build_s1hp_h, topk=0, prescreen=False,
                    make_op=make_build_op)
                _ms_b = (_time.perf_counter() - _t_b) * 1000.0
                _bvals = np.full(vals.shape, -np.inf, dtype=np.float64)
                if _b_by_cell:
                    _pos = {(int(_x), int(_y)): _i
                            for _i, (_x, _y) in enumerate(zip(xs, ys))}
                    for (_cx, _cy), _dv in _b_by_cell.items():
                        _i = _pos.get((int(_cx), int(_cy)))
                        if _i is not None:
                            _bvals[_i] = float(_dv)
                vals = _bvals
                self.build_s1hp_argmax = _ClassCells(xs, ys, vals).argmax_cell()
                self.build_s1hp = dict(
                    h=int(self.build_s1hp_h), ms=float(_ms_b),
                    argmax=self.build_s1hp_argmax,
                    changed=int(tuple(self.build_s1hp_argmax)
                                != tuple(self.build_posnet_argmax)),
                    n_scored=int(_bmeta["n_scored"]),
                    hold_hp=int(_bmeta["hold_hp"]),
                    apply_fail=int(_bmeta["apply_fail"]),
                )
                # 耗时保护（用户要求）：> 600 ms/决策 ⇒ 打一条 warning，**但不改行为**。
                if _ms_b > 600.0:
                    print(f"[cand] ⚠️ 建塔 s1hp 单决策耗时 {_ms_b:.0f} ms > 600 ms "
                          f"(H={self.build_s1hp_h} 不预筛 合法格={int(xs.size)} "
                          f"已打分={_bmeta['n_scored']} apply_fail={_bmeta['apply_fail']}) "
                          f"—— 只报警，不改行为", file=sys.stderr, flush=True)
            self.cells[ch] = _ClassCells(xs, ys, vals)
        # 类池：`class_mask` 为真的类（HOLD=23 恒真 ⇒ 天然在里面）
        self.legal = [c for c in range(min(N_CHANNELS, int(self.cmask.shape[0])))
                      if bool(self.cmask[c])]
        # 2026-11-05（AZAI_CAND_LIGHT_HOLD_ONLY=1）：只允许闪电(17) + HOLD(23)，
        #   但**只在 cd==0（闪电可放）时**限制——cd>0（冷却中）放不了闪电，就允许正常建塔/升级。
        if _env("AZAI_CAND_LIGHT_HOLD_ONLY", "0") == "1":
            from SDK.utils.constants import SuperWeaponType
            _sw = int(SuperWeaponType.LIGHTNING_STORM)
            _cd = int(state.weapon_cooldowns[self.player, _sw])
            if _cd == 0:
                self.legal = [c for c in self.legal if c in (17, HOLD)]
        self.Q = {c: [] for c in self.legal}
        # 2026-11-14（`AZAI_CAND_LIGHT_PRIOR`，默认 0.0 ⇒ 跳过、逐位不变）：
        #   **闪电高先验**：把 `Q[17]` 初始成 `[light_prior]`（HP 量纲，与阶段 1 的 rollout 分同尺度）
        #   ⇒ bandit 的利用项 `_q_util(17)` 一开始就 > 0（其它类仍 0.0），闪电被试过一次之后
        #   更容易被再选 ⇒ 更多「单闪电 / 含闪电」的类组被采样。
        if self.light_prior != 0.0 and LIGHTNING_CLS in self.Q:
            self.Q[LIGHTNING_CLS] = [float(self.light_prior)]
        # 2026-11-02（Q 网类先验，默认 class_prior_fn=None ⇒ 跳过、零影响）：
        #   初始 Q[c] = [Q(s, a_c)]，a_c = 第 c 类=1 的 one-hot 多重集向量。
        #   ⚠️ Q 网输出量纲 = 终局血差 clip(±1)，与阶段1 rollout 分数（值网 tanh）不同尺度/偏移，
        #   直接塞进 `_q_util` 的玻尔兹曼加权会被第一个 rollout 分数淹没 ⇒ 这里先做**决策内 z-score**
        #   （跨 legal 类）再去当初始 Q[c]（保留"闪电>>其它"的相对排序，去掉量纲/偏移）。
        #   UCB 的 `n<=0 → +inf` 分支不动 ⇒ 先验只影响"已试过臂"的利用项（`_q_util`）。
        self.last_class_prior = {}
        # Q 网值 z-score（跨 legal 类，决策内）。供**类先验**（一次性 seed Q[c]）与
        # **s1_mix**（持久加权项）共用。两者独立、可叠加。
        if self.class_prior_fn is not None and self.legal:
            _priors = self.class_prior_fn(self.state, self.player, list(self.legal))
            if isinstance(_priors, dict):
                _raw = {}
                for _c in self.legal:
                    _v = _priors.get(int(_c))
                    if _v is not None and np.isfinite(float(_v)):
                        _raw[int(_c)] = float(_v)
                if _raw:
                    _xs = np.asarray([_raw[_c] for _c in self.legal if _c in _raw],
                                     dtype=np.float64)
                    _mu, _sd = float(_xs.mean()), float(_xs.std())
                    _sd = _sd if _sd > 1e-9 else 1.0
                    for _c in self.legal:
                        if _c in _raw:
                            _z = float((_raw[_c] - _mu) / _sd)
                            self.qnet_z[_c] = _z
                            if self.class_prior_on:
                                self.Q[_c] = [_z]
                    self.last_class_prior = {
                        int(_c): {"raw": _raw[_c], "z": float((_raw[_c] - _mu) / _sd)}
                        for _c in self.legal if _c in _raw}
        self.N = {c: 0 for c in self.legal}
        self.N_total = 0

    def _seed_of(self, net_out: dict) -> int:
        """类采样随机流的种子 = `AZAI_CAND_SEED` ⊕ **状态指纹**（action_map + 玩家号）。

        有意**不含**"决策序号 / 时间 / 调用顺序" ⇒ 同一局面 ⇒ 同一候选集合（可复现），
        也让"改一个超参前后对比"是干净的同分布比较。
        """
        import hashlib
        fp = (np.ascontiguousarray(self.AM, dtype=np.float32).tobytes()
              + bytes([int(self.player) & 0xFF]))
        h = int.from_bytes(hashlib.blake2b(fp, digest_size=8).digest(), "little")
        return int(h ^ (int(self.cand_seed) * 1000003)) & ((1 << 63) - 1)

    # ── ① 类选择：UCB（玻尔兹曼加权利用项 + 标准探索项）──────────────────────
    def _q_util(self, ch: int) -> float:
        """利用项 = **玻尔兹曼加权平均**：`Q[c] = Σᵢ wᵢ·xᵢ`，`wᵢ = exp(βxᵢ)/Σⱼexp(βxⱼ)`。

        2026-10-30 改（设计 §"Q[c] 利用项"）：原来是 `(1/β)log((1/n)Σexp(βx))`（mellowmax），
        它带折扣 `log(n)/β`，而折扣**最大恰在"一个神手 + 一堆垃圾"**的情形
        （β=3、n=10、x=[1,−1×9] 时 mellowmax≈0.244 vs 真值 1.0），与"想突出神手"的意图相反。
        玻尔兹曼加权没有 `log(n)` 项，同一组数 β=3 时 ≈0.957（天然贴近最大值）。
        β→0 ⇒ 退化成均值；β→+∞ ⇒ 退化成 max；权重恒正 ⇒ 对负数成立。
        数值稳定：先减 max 再 exp（`w ∝ exp(β(x−m))`），归一化后再加权求和。
        """
        xs = self.Q.get(int(ch)) or []
        if not xs:
            return 0.0                      # 无观测 ⇒ 均匀先验（Q 全相等）
        arr = np.asarray(xs, dtype=np.float64)
        z = self.beta * (arr - float(arr.max()))
        w = np.exp(z)
        tot = float(w.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            return float(arr.mean())        # 安全阀（理论上到不了）
        w /= tot
        return float(np.dot(w, arr))

    def _ucb(self, ch: int) -> float:
        n = int(self.N.get(int(ch), 0))
        if n <= 0:
            return math.inf                 # 未试过的臂优先（标准 UCB1 初始化）
        log_n = math.log(max(1, int(self.N_total)))
        _exploit = self._q_util(ch)
        # 2026-11-02（`AZAI_QNET_S1_MIX=w1`，默认 0 ⇒ 零影响）：s1 持久 Q 网项。
        #   每次给利用项加 `w1 × zscore(Q_net(s,a_c))`（跨 legal 类 z-score，已在决策内算好）。
        #   这是**持久偏置**（不随 rollout 稀释），与类先验的"一次性 init"正交、可叠加。
        if self.s1_mix != 0.0:
            _exploit = _exploit + self.s1_mix * self.qnet_z.get(int(ch), 0.0)
        return _exploit + self.ucb_c * math.sqrt(log_n / n)

    def _credit(self, shape: tuple, score: float) -> None:
        """回写 `Q[c]`：束分**完整**写给束内每个类（**不打 `1/|束长|` 折扣**）。

        语义（用户定夺，2026-10-30）：`Q[c]` = "**含 c 的动作组最好能有多好**"。
        例：`[build,lightning]=1.2` ⇒ "含 build 的最好的组"和"含 lightning 的最好的组"**都**是 1.2；
        若按 `1/|束长|` 折扣成 0.6，就退化成"c 的平均边际贡献"，与这个语义矛盾，
        还会把"只靠组合才强的类"压下去、漏掉好组合 ⇒ **不做折扣**。
        （曾短暂实现过折扣，已按用户定夺回滚；`Q[c]` 只影响探索分配，最终 top-k 仍按阶段 1
        rollout 分选，软最大天然容忍少量虚高分 ⇒ 完整回写不会扭曲选择。）
        重复类记多次；玻尔兹曼加权对重复同值不敏感（不会超过 max）。
        """
        score = float(score)
        for c in shape:
            if c in self.Q:
                self.Q[c].append(score)
        if not shape and HOLD in self.Q:
            self.Q[HOLD].append(score)

    def _apply_light_reward(self, score: float, bundle) -> float:
        """阶段 1 闪电奖励：含闪电（op 21）的候选，排序分 +`s1_light_reward`。

        `s1_light_reward == 0.0`（默认）⇒ **原值返回、一次比较即返回**（零开销、逐位不变）。
        ⚠️ 调用点只在"算进池/返回的 scores"处（`_emit` / `_shape_pin_topk`），**不在** `_credit`
        ⇒ bandit 的 `Q[c]` 只吃原始 rollout 分，阶段 1 的形状选择与池集合都不变。
        """
        if self.s1_light_reward == 0.0:
            return score
        for o in bundle:
            if int(o[0]) == LIGHTNING_OP:
                return float(score) + self.s1_light_reward
        return score

    def _ucb_pick(self, exclude=()) -> int | None:
        best, best_v = None, -math.inf
        for c in self.legal:
            if c in exclude:
                continue
            v = self._ucb(c)
            if v > best_v:
                best, best_v = int(c), v
        return best

    def _sample_ucb(self, rng) -> int | None:
        """按 `softmax(UCB/τ)` **采样**一个类（允许与同束已选的类重复）。"""
        if not self.legal:
            return None
        vals = [self._ucb(c) for c in self.legal]
        inf_c = [c for c, v in zip(self.legal, vals) if v == math.inf]
        if inf_c:
            # 未试过的臂（UCB=+inf）优先，在它们之间均匀取（= UCB1 的"先各试一遍"）
            return int(inf_c[int(rng.integers(len(inf_c)))])
        arr = np.asarray(vals, dtype=np.float64)
        z = (arr - float(arr.max())) / self.tau
        p = np.exp(z)
        tot = float(p.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            return int(self.legal[int(rng.integers(len(self.legal)))])
        return int(self.legal[int(rng.choice(len(self.legal), p=p / tot))])

    def _pick_group(self, rng, account: bool = True) -> tuple:
        """选一束的类（**允许重复**）⇒ `(形状, 被选类列表)`，并做 `N[c]` 记账。

        形状 = 去 HOLD、排序、**保留重复**（带重数的规范多重集）：
        `[build,build]` 与 `[build]` 是两个不同形状；`[build,lightning] == [lightning,build]`。
        头 0 = UCB argmax（exploit 主导）；头 1..n-1 = `softmax(UCB/τ)` 采样 ⇒ 同束既能出
        `[build,lightning]`（互异）也能出 `[build,build]`（重复）。
        `unified_single`（2026-11-04）：只采 1 个类（UCB argmax），3 个头都钉这个类 ⇒ 单类束。

        2026-11-14（`AZAI_CAND_RESAMPLE`）：`account=False` ⇒ **这里不记账**，由主循环在
        「类组 decode 完整、被接受」之后调 `_account(picked)` 记 —— 作废的类组不涨 `N[c]`（设计 §7.2）。
        `account=True`（默认）⇒ 与改动前逐字一致（外部 monkeypatch/单测按位置参数调也不受影响）。
        """
        picked: list = []
        if self.mode == "unified_single":
            c = self._ucb_pick()
            if c is not None:
                picked = [int(c)] * self.n_heads
        else:
            for h in range(self.n_heads):
                c = self._ucb_pick() if h == 0 else self._sample_ucb(rng)
                if c is None:
                    break
                picked.append(int(c))
        if account:
            self._account(picked)              # N 记账：被选中就算（含 HOLD 当"填充位"）
        return tuple(sorted(c for c in picked if c != HOLD)), tuple(picked)

    def _account(self, picked) -> None:
        """`N[c]` 记账（UCB 的 n / `N_total`）。

        2026-11-14：从 `_pick_group` **抽出来**（`AZAI_CAND_RESAMPLE` 用），挪到
        「类组 decode 完整并提交了位置游标」之后 ⇒ 语义 = "c 出现在**真的产出了 op** 的类组里的次数"，
        作废（有槽被真丢）的采样不涨 n。
        """
        for c in picked:
            self.N[int(c)] = int(self.N.get(int(c), 0)) + 1
            self.N_total += 1

    # ── ② 位置游标（按**形状** = 带重数规范多重集索引，每形状独立推进）──────────
    def _positions_for(self, shape: tuple, peek: bool = False):
        """给形状 `shape` 提议**下一组**位置；该形状的位置组合已穷尽 ⇒ `None`。

        第 t 步：各槽位名次按**混合进制**展开（槽 0 变化最快）
        `rank_i = (t // Π_{j<i} n_j) % n_i`，`n_i` = 该类位置图合法格数（无位置类 = 1）。
        ⇒ 步 0 = 全体 argmax；之后逐格推进、**穷尽全部组合**。不同形状**互不干扰**（这正是
        "按多重集而不是按类"的理由：按类共享会让某位置被某个形状独占，`[build(A),lightning(B)]`
        永远构造不出）。同一形状里两个同类槽位（`[build,build]`）也会拿到**不同**格子。

        `peek=True`（2026-11-14，`AZAI_CAND_RESAMPLE`）：只**算**这一格、**不推进游标**
        （调用方决定作废/接受后再 `_commit_pos`）—— 作废的类组"不推进位置游标"就是这么实现的。
        """
        shape = tuple(shape)
        st = self.cursor.get(shape)
        if st is None:
            st = {"t": 0, "pos": []}
            self.cursor[shape] = st
        t = int(st["t"])
        cells = [self.cells.get(c) for c in shape]
        ns = [len(cc) if cc is not None else 1 for cc in cells]
        total = 1
        for n in ns:
            total *= int(n)
        if t >= total:
            return None                        # 该形状位置已穷尽
        r = t
        pos: list = []
        for cc, n in zip(cells, ns):
            k = r % int(n)
            r //= int(n)
            pos.append(cc.kth_cell(k) if cc is not None else NO_POSITION)
        pos_t = tuple(pos)
        if peek:
            return pos_t                       # 只看不推进（作废重采样用）
        st["t"] = t + 1
        st["pos"].append(pos_t)
        return pos_t

    def _commit_pos(self, shape: tuple, pos_t: tuple) -> None:
        """把 `_positions_for(shape, peek=True)` **peek 过**的那一格正式提交（推进游标）。

        2026-11-14（`AZAI_CAND_RESAMPLE`）：先 decode、确认类组**完整**再推进 ⇒
        作废的类组游标一格不动（重采样到时同一个类组会拿到**同一格**，只是 shuffle 顺序可能不同）。
        """
        st = self.cursor.get(tuple(shape))
        if st is None:                         # 理论上到不了（peek 一定先建过 st）
            st = {"t": 0, "pos": []}
            self.cursor[tuple(shape)] = st
        st["t"] = int(st["t"]) + 1
        st["pos"].append(tuple(pos_t))

    # ── ③ 解码 + 逐条 can_apply ───────────────────────────────────────────
    def _decode_group(self, group: tuple, positions: tuple):
        """把 (类, 位置) 组解成 op 序列；**逐条 `can_apply` 过滤**（含与已 pending 的冲突）。

        返回 `(ops, classes)`：`classes[i]` = 产出 `ops[i]` 的通道号（**按 decode 顺序**）。
        2026-11-02（shape_pin）：下游要锁定 s1 第一名候选的"有序类序列"，必须知道每个 op
        来自哪个类、且保持 decode 顺序 ⇒ 这里顺带把通道号带出来（unified 路径忽略 `classes`）。

        2026-11-14（`AZAI_CAND_RESAMPLE=1`，设计 §7.1 修法 ①）：
        decode 顺序**随机 shuffle** —— `group` 是 `sorted` 过的类号元组（恒升序），原来闪电(17)
        **永远排最后**，前面的建塔/升级先把金币花光 ⇒ 闪电必被 `can_apply(pending)` 丢弃。
        这里 shuffle **索引序**再取 `group[i]`/`positions[i]`（**必须同时**打乱配对，否则类与位置错配），
        让「拆塔(16)退币 → 闪电(17)」这类**顺序敏感**的组合能被探索到合法顺序。
        ⚠️ 随机流用 `self._rng`（`generate` 里由**状态指纹**种子化）⇒ 同局面同结果（可复现）；
        **不用**全局 `random`。`self._rng is None` 或单槽 ⇒ 保持原序（安全阀、零开销）。
        ⚠️ 逐槽丢弃统计写进 `self._last_drop`（2 元组返回不变 ⇒ 外部探针脚本按 2 元组解包仍可用）；
        `incomplete` = 有槽被**真丢**（解不出 op / `can_apply` 失败）⇒ 主循环作废整个类组并重采样。
        ⚠️ `dup`（同一 op 三元组重复，如 `(21,21)` 双基地升级）是**有意的去重**、bundle 语义不变，
        **不算**不完整（否则该形状永远不被接受 ⇒ `N[c]` 不涨 ⇒ 反复采样 ⇒ 打满作废上限）；
        §7.2 的字面口径保留在 `incomplete_strict` 里供对照。
        """
        ops: list = []
        classes: list = []
        pending: list = []
        seen: set = set()
        n_none = n_dup = n_illegal = 0
        order = None
        if self.resample and self._rng is not None and len(group) > 1:
            order = self._rng.permutation(len(group))
        for i in (range(len(group)) if order is None else order):
            ch, cell = group[int(i)], positions[int(i)]
            op = decode_channel_op(self.state, self.player, ch, cell[0], cell[1],
                                   decode_mode=self.decode_mode)
            if op is None:
                n_none += 1
                continue
            t = (int(op.op_type), int(op.arg0), int(op.arg1))
            if t in seen:
                n_dup += 1
                continue
            try:
                ok = bool(self.state.can_apply_operation(self.player, op, pending))
            except Exception as exc:                      # noqa: BLE001
                # 判负开关：`can_apply_dry` 抛异常 = 我们**不知道**它合不合法 ⇒ 一律丢弃。
                if self.verbose:
                    print(f"[cand] ⚠️ can_apply 异常（丢弃该 op）: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
                ok = False
            if not ok:
                n_illegal += 1
                continue
            ops.append(t)
            classes.append(int(ch))
            seen.add(t)
            pending.append(op)
        self._last_drop = {
            "n_slots": len(group), "kept": len(classes),
            "none": int(n_none), "dup": int(n_dup), "illegal": int(n_illegal),
            # 作废判据：只算「真丢」（解不出 op / can_apply 失败），不含有意去重
            "incomplete": bool(n_none or n_illegal),
            # §7.2 的字面口径（含去重丢失），只作对照/诊断，不参与作废判定
            "incomplete_strict": bool(len(classes) < len(group)),
        }
        return tuple(ops), tuple(classes)

    # ── ③b shape_pin：锁定有序类序列 → 按位置游标顺序取前 k 个位置 ──────────────
    def _shape_pin_topk(self, seq: tuple, k: int):
        """锁定有序类序列 `seq`，按**位置游标顺序**（混合进制，槽 0 变化最快，步 0 = 全体
        argmax，即"网络先验 argmax→rank k+1"）枚举其位置组合，取前 k 个**合法**候选。

        与阶段 1 共用 cache：新位置未缓存 ⇒ 跑一次确定性 idle rollout 填 s1（与阶段 1 同款）；
        已缓存 ⇒ 复用（计入 `n_dup`）。解不出任何 op 的位置组合**跳过**（不把"该位置全非法"
        当 HOLD）；canon_ops 去重。枚举上限 = min(k, 位置组合总数) ⇒ "凑不满就少输出"。

        返回 `(bundles, keys, scores, classes_list, n_enum, n_dup)`。
        """
        seq = tuple(seq)
        cells = [self.cells.get(c) for c in seq]
        ns = [len(cc) if cc is not None else 1 for cc in cells]
        total = 1
        for n in ns:
            total *= int(n)
        limit = min(int(k), total)
        bundles: list = []
        keys: list = []
        scores: list = []
        cls: list = []
        n_enum = 0
        n_dup = 0
        seen: set = set()
        for t in range(limit):
            r = t
            pos: list = []
            for cc, n in zip(cells, ns):
                kk = r % int(n)
                r //= int(n)
                pos.append(cc.kth_cell(kk) if cc is not None else NO_POSITION)
            n_enum += 1
            ops, _cs = self._decode_group(seq, tuple(pos))
            if not ops:
                continue                       # 该位置组合解不出任何合法 op ⇒ 跳过
            key = canon_ops(ops)
            if key in seen:
                continue
            seen.add(key)
            vals = self.cache.get(key)
            if vals is None:
                if self.rollout_fn is not None:
                    vals = list(np.asarray(self.rollout_fn(self.state, self.player, [ops]),
                                           dtype=np.float64).tolist())
                    self.cache[key] = vals
                else:
                    vals = []
            else:
                n_dup += 1
            score = float(np.mean(vals)) if vals else 0.0
            # 2026-11-13（`AZAI_CAND_LIGHTNING_S1_REWARD=λ`，默认 0 ⇒ 零开销逐位不变）：
            #   含闪电（op 21）⇒ 排序分 +λ（本路径只改返回的 scores / locked_score，
            #   bundle 集合由 locked_seq + 位置游标决定 ⇒ 不变）。
            score = self._apply_light_reward(score, ops)
            bundles.append(ops)
            keys.append(key)
            scores.append(score)
            cls.append(list(_cs))
        return bundles, keys, scores, cls, n_enum, n_dup

    # ── ④ 主流程 ──────────────────────────────────────────────────────────
    def generate(self, state, player: int, net_out: dict, k: int | None = None) -> dict:
        """生成候选并**按阶段 1 确定性 rollout 分排序**，返回 dict（含 `bundles`/统计）。"""
        k = int(self.k if k is None else k)
        self._reset_decision(state, player, net_out)
        if not self.legal or self.rollout_fn is None:
            self.last_stats = {"n_pool": 0, "n_cand": 0, "n_dup": 0, "attempts": 0,
                               "has_hold": 0, "hold_forced": 0, "n_upg": 0,
                               "sizes": {}, "p1_ms": 0.0, "steps": 0, "shapes": 0,
                               "n_rep": 0, "rep_examples": [], "dead_shapes": 0,
                               "s1_light_reward": float(self.s1_light_reward),
                               # 2026-11-14（`AZAI_CAND_RESAMPLE`）：字段恒存在，便于下游无脑读
                               "resample": int(bool(self.resample)),
                               "resample_limit": int(self.resample_limit),
                               "resample_n": 0, "resample_hit": 0, "resample_stop": 0,
                               "resample_dup_slots": 0,
                               "light_prior": float(self.light_prior),
                               # 2026-11-17（`AZAI_CAND_LIGHT_RULE`）：字段恒存在，便于下游无脑读
                               "light_rule": int(bool(self.light_rule)),
                               # 2026-11-17（`AZAI_CAND_LIGHT_S1HP`）：同上（默认 ⇒ None/0）
                               **_s1hp_stat_fields(self.light_s1hp),
                               # 2026-11-17（`AZAI_CAND_BUILD_RULE`）：同上（默认 ⇒ 0）
                               "build_rule": int(bool(self.build_rule)),
                               # 2026-11-17（`AZAI_CAND_BUILD_S1HP`）：同上（默认 ⇒ None/0）
                               **_build_s1hp_stat_fields(self.build_s1hp)}
            return {"bundles": [], "stats": dict(self.last_stats)}

        import time as _time
        t0 = _time.perf_counter()
        pool_target = max(k, int(round(k * self.pool_mult)))
        max_attempts = max(pool_target * self.attempts_mult, 32)
        steps_total = int(self.steps_total)
        # 类采样的随机流：**由状态指纹种子化** ⇒ 同局面同结果（可复现，且不依赖调用顺序/时间）
        self._rng = np.random.default_rng(self._seed_of(net_out))
        rng = self._rng
        picked_out: list = []          # [(key, bundle, score, classes)]（classes = 有序类序列）
        n_dup = 0                      # **缓存命中次数**（复用分数 + 推进游标，不 rollout）
        n_attempts = 0
        n_steps = 0                    # 位置组合推进总步数
        hold_forced = 0
        n_rep = 0                      # 形状**含重复类**的候选条数（如 [build,build]）
        rep_examples: list = []
        # 2026-11-14（`AZAI_CAND_RESAMPLE=1`）：作废/重采样读数（默认全 0 ⇒ 逐位不变）
        n_resample = 0                 # 作废的类组数（累计）
        n_resample_hit = 0             # 作废之后**第一次被接受**的次数（= 重采样成功）
        n_resample_stop = 0            # 触发「连续作废上限」的次数
        n_resample_consec = 0          # 当前连续作废数
        n_resample_dup = 0             # 被判「有意去重、不作废」的槽数
        pend_abort = False             # 上次尝试是作废（等下一次成功来算 resample_hit）

        def _credit(shape: tuple, score: float) -> None:
            """（转调外层方法，便于单测；语义见 `UnifiedCandidateGen._credit`。）"""
            self._credit(shape, score)

        def _emit(bundle: tuple, shape: tuple, classes: tuple = ()) -> bool:
            """缓存未命中 ⇒ rollout 收下（True）；命中 ⇒ 复用分数 + 计入 Q（False）。

            2026-11-02（shape_pin）：`classes` = 该 bundle 的有序类序列（decode 顺序），
            供 shape_pin 锁定 s1 第一名候选的类序列用。unified 路径只把它存进 picked_out。
            """
            nonlocal n_dup
            key = canon_ops(bundle)
            vals = self.cache.get(key)
            if vals is not None:
                n_dup += 1
                _credit(shape, float(np.mean(vals)) if vals else 0.0)
                return False
            vals = list(np.asarray(self.rollout_fn(self.state, self.player, [bundle]),
                                   dtype=np.float64).tolist())
            self.cache[key] = vals
            score = float(np.mean(vals)) if vals else 0.0
            _credit(shape, score)          # bandit 的 Q[c] 只吃**原始** rollout 分（不吃闪电偏置）
            # 2026-11-13（`AZAI_CAND_LIGHTNING_S1_REWARD=λ`）：含闪电 ⇒ 进池排序分 +λ（见 __init__）。
            score = self._apply_light_reward(score, bundle)
            picked_out.append((key, bundle, score, classes))
            return True

        def _advance_shape(shape: tuple):
            """给形状推进游标，直到解出**新** bundle 或位置穷尽/步数用尽。

            修正 ④：命中缓存时**不是跳过** —— 复用分数计入 Q[c]，再推进一格继续试下一个位置。

            返回 `(got, status)`：
              * `got=True`  ⇒ 解出**新** bundle（已进池）
              * `status`：
                - `"ok"`    至少一次 decode 完整并提交了游标、且解出新 bundle
                - `"dup"`   条同上但全是缓存命中（`got=False`）
                - `"abort"` **首次 decode 就不完整**（有槽被真丢）⇒ 类组作废：
                            **游标不推进**（peek 未提交）、不产出候选；只有 `resample` 开时才会出现
                - `"dead"`  该形状位置组合已穷尽
                - `"stop"`  位置总步数用尽
              ⇒ 主循环只对 `status in ("ok","dup")` 记 `N[c]`（= 类组真的产出了 op）。
            """
            nonlocal n_steps, n_resample, n_resample_dup
            for _ in range(self.steps_per_shape):
                if n_steps >= steps_total:
                    return False, "stop"
                if self.resample:
                    # 2026-11-14：先**peek**位置、decode 完再决定是否提交游标 ⇒
                    #   作废的类组"不推进位置游标"（重采样到时仍是同一格，只是 shuffle 顺序可能不同）。
                    pos = self._positions_for(shape, peek=True)
                    if pos is None:
                        self.dead.add(shape)
                        return False, "dead"
                    n_steps += 1
                    bundle, classes = self._decode_group(shape, pos)
                    drop = self._last_drop
                    if drop.get("incomplete"):
                        n_resample += 1                     # 作废：不记账、不推进游标、不产出
                        n_resample_dup += int(drop.get("dup", 0))
                        return False, "abort"
                    n_resample_dup += int(drop.get("dup", 0))
                    self._commit_pos(shape, pos)            # 完整 ⇒ 正式推进游标
                else:
                    pos = self._positions_for(shape)
                    if pos is None:
                        self.dead.add(shape)       # 该形状位置已穷尽
                        return False, "dead"
                    n_steps += 1
                    bundle, classes = self._decode_group(shape, pos)
                if _emit(bundle, shape, classes):
                    return True, "ok"
            return False, "dup"

        # ① HOLD（类 23 = 单位置臂）：**恒含 1 条进池**（设计 §6 第 3 问未拍板 ⇒ 取保守选项，
        #    与"注入 HOLD ⇒ +29.2pp"的证据口径一致）。top-k 仍按阶段 1 分决定它留不留。
        if self.force_hold and HOLD in self.legal:
            if _emit((), ()):
                hold_forced = 1
            self.N[HOLD] = int(self.N.get(HOLD, 0)) + 1
            self.N_total += 1
        # ② bandit 主循环：选一束的类（**允许同束内重复**）⇒ 该形状游标推进
        #    "dry" 早停：连续 dry_limit 次尝试都没解出新 bundle ⇒ 可达候选空间已枚举完
        #    （例：金币不足时只剩降级 + HOLD）⇒ 立刻停，别空转到 attempts 上限。
        dry_limit = max(32, k)
        n_dry = 0

        def _single_fallback_class():
            """连续作废达上限时，选哪个类做**单类束**兜底（`AZAI_CAND_RESAMPLE`）。

            `legal` 类的位置掩码已含金币（`make_class_mask(intent_decoding=False)`）⇒ 单类束
            **必完整**、必收敛；但该形状的位置组合可能**已穷尽**（`self.dead`）⇒ 跳过它、按 UCB
            降序换下一个（全死 ⇒ `None` ⇒ 主循环停）。
            ⚠️ 2026-11-14 首版直接 `_ucb_pick()`：实测紧金币局面下会**反复**命中同一个"位置已穷尽"
            的单类形状 ⇒ 兜底失败 ⇒ 提前 break ⇒ 候选池塌到 17 条（冒烟关 B 的读数）。故改为跳过死形状。
            """
            best_c, best_v = None, -math.inf
            for c in self.legal:
                c = int(c)
                if c == HOLD or (c,) in self.dead:
                    continue
                v = self._ucb(c)
                if v > best_v:
                    best_c, best_v = c, v
            return best_c

        while (len(picked_out) < pool_target and n_attempts < max_attempts
               and n_steps < steps_total):
            n_attempts += 1
            if self.resample and n_resample_consec >= self.resample_limit:
                # 2026-11-14：连续作废达上限 ⇒ **单类束兜底**（单类束一定完整、必收敛；
                #   HOLD 已在 ① 恒进池，不需要再补一条 HOLD）。
                _c1 = _single_fallback_class()
                if _c1 is None:
                    n_resample_stop += 1
                    break
                shape, picked = (int(_c1),), [int(_c1)]
                single_fallback = True
            else:
                # `account=False`：`N[c]` 记账**推迟**到"类组完整、被接受"之后（设计 §7.2）
                shape, picked = self._pick_group(rng, account=not self.resample)
                single_fallback = False
            if not picked:
                break
            if shape in self.dead:             # 该形状位置已穷尽 ⇒ 换形状（记一次 dry）
                n_dry += 1
                if n_dry >= dry_limit:
                    break
                continue
            got, status = _advance_shape(shape)
            if self.resample:
                if status in ("ok", "dup"):    # 类组**完整**（至少一次 decode 提交了游标）
                    self._account(picked)      # ⇒ 到这一步才记 N[c]
                    n_resample_consec = 0
                    if pend_abort:
                        n_resample_hit += 1    # 作废之后第一次成功 = 重采样命中
                        pend_abort = False
                elif status == "abort":        # 作废 ⇒ 不推进游标、不产出、不记 N[c]
                    n_resample_consec += 1
                    pend_abort = True
                    if single_fallback:
                        # 单类束（掩码已含金币）理论上不会作废；真作废说明口径异常 ⇒ 停，别死循环
                        n_resample_stop += 1
                        if self.verbose:
                            print(f"[cand] ⚠️ 单类束兜底也作废（类={shape}）⇒ 停", file=sys.stderr,
                                  flush=True)
                        break
                    continue
                else:                          # dead / stop
                    if single_fallback:
                        n_resample_stop += 1
                        break
                    n_dry += 1
                    if n_dry >= dry_limit:
                        break
                    continue
            if got:
                n_dry = 0
                if len(set(shape)) < len(shape):      # 形状含重复类（含重数的多重集）
                    n_rep += 1
                    if len(rep_examples) < 8:
                        rep_examples.append(list(shape))
            else:
                n_dry += 1
                if n_dry >= dry_limit:
                    if self.verbose:
                        print(f"[cand] 早停：连续 {n_dry} 次尝试无新候选"
                              f"（可达空间已枚举完：steps={n_steps} 形状={len(self.cursor)}"
                              f" 穷尽={len(self.dead)}）", file=sys.stderr, flush=True)
                    break

        # ── ③ 阶段 1 → 阶段 2 的候选选择 ───────────────────────────────────────
        #   unified（默认）：按阶段 1 分数取 top-k（设计 §2：确定性 idle rollout 分）。
        #   shape_pin（2026-11-02）：**锁定 s1 第一名候选的有序类序列**，再按位置游标顺序
        #     （网络先验 argmax→rank k+1）取该序列的前 k 个位置，**不按 s1 排序**。
        locked_seq: tuple = ()
        locked_score = 0.0
        n_locked_enum = 0
        n_locked_dup = 0
        if self.mode == "shape_pin":
            if picked_out:
                _best = max(picked_out, key=lambda x: x[2])   # (key, bundle, score, classes)
                locked_seq = tuple(int(c) for c in (_best[3] or ()))
                locked_score = float(_best[2])
            if not locked_seq:
                # s1 第一名是 HOLD（空束）⇒ 锁定"空序列" = pin 到 HOLD：候选 = 仅 HOLD 一条
                bundles = [()]
                keys = [()]
                scores = [float(max((x[2] for x in picked_out), default=0.0))]
            else:
                bundles, keys, scores, _cls, n_locked_enum, n_locked_dup = \
                    self._shape_pin_topk(locked_seq, k)
        else:
            picked_out.sort(key=lambda x: (-x[2], x[0]))
            bundles = [b for (_k, b, _s, _cs) in picked_out[:k]]
            keys = [kk for (kk, _b, _s, _cs) in picked_out[:k]]
            scores = [s for (_k, _b, s, _cs) in picked_out[:k]]
        n_upg = sum(1 for b in bundles if any(int(o[0]) == 12 for o in b))
        has_hold = int(any(len(b) == 0 for b in bundles))
        sizes: dict = {}
        for b in bundles:
            sizes[len(b)] = sizes.get(len(b), 0) + 1
        # 束内**同类重复**的候选（如 [build,build]）：按 op 三元组恢复不出类，改看"同 op 类型重复"
        n_multi_same = 0
        multi_same_examples: list = []
        for b in bundles:
            ts = [int(o[0]) for o in b]
            if len(ts) >= 2 and len(set(ts)) < len(ts):
                n_multi_same += 1
                if len(multi_same_examples) < 8:
                    multi_same_examples.append([tuple(int(x) for x in o) for o in b])
        # 2026-11-17（`AZAI_CAND_LIGHT_RULE`）：候选级**落点覆盖率**读数（只读，不改任何候选）。
        #   `light_cand_n`        = 进 top-k 的候选里闪电 op 的条数；
        #   `light_cand_posnet_n` = 其中落点 == **posnet argmax** 的条数
        #   ⇒「规则把落点搬离网络偏好有多远」的直接读数（默认 off ⇒ 0/0）。
        light_cand_n = 0
        light_cand_posnet_n = 0
        for b in bundles:
            for o in b:
                if int(o[0]) == LIGHTNING_OP:
                    light_cand_n += 1
                    if (self.light_posnet_argmax is not None
                            and (int(o[1]), int(o[2])) == tuple(self.light_posnet_argmax)):
                        light_cand_posnet_n += 1
        # 2026-11-17（`AZAI_CAND_BUILD_RULE`）：建塔候选的**落点覆盖率**读数（只读，同样不改候选）。
        #   `build_cand_n` / `build_cand_posnet_n` = 进 top-k 的候选里 `op 11`（BUILD_TOWER）的
        #   条数 / 其中落点 == posnet argmax 的条数（默认 off ⇒ 0/0）。
        build_cand_n = 0
        build_cand_posnet_n = 0
        for b in bundles:
            for o in b:
                if int(o[0]) == BUILD_OP:
                    build_cand_n += 1
                    if (self.build_posnet_argmax is not None
                            and (int(o[1]), int(o[2])) == tuple(self.build_posnet_argmax)):
                        build_cand_posnet_n += 1
        p1_ms = (_time.perf_counter() - t0) * 1000.0
        self.last_stats = {
            "n_pool": len(picked_out), "n_cand": len(bundles), "n_dup": int(n_dup),
            "attempts": int(n_attempts), "has_hold": int(has_hold),
            "hold_forced": int(hold_forced), "n_upg": int(n_upg),
            "sizes": sizes, "p1_ms": p1_ms, "steps": int(n_steps),
            "shapes": len(self.cursor), "dead_shapes": len(self.dead),
            "n_rep": int(n_rep), "rep_examples": rep_examples,
            "n_multi_same": int(n_multi_same), "multi_same_examples": multi_same_examples,
            # 2026-11-13：阶段 1 闪电奖励（`AZAI_CAND_LIGHTNING_S1_REWARD`；默认 0）—— 给 A/B 的
            #   sanity/复现用：从 dump/log 就能确认"这一臂到底开没开、开多少"。
            "s1_light_reward": float(self.s1_light_reward),
            # 2026-11-14：阶段 1 闪电高先验（`AZAI_CAND_LIGHT_PRIOR`；默认 0 = 不启用）
            "light_prior": float(self.light_prior),
            # 2026-11-14：decode shuffle + 不完整类组作废重采样（`AZAI_CAND_RESAMPLE`；默认 0）的读数。
            #   `resample_n`   = 作废的类组数（有槽被真丢 ⇒ 丢弃该采样、不记 N[c]）
            #   `resample_hit` = 作废之后第一次被接受的次数（重采样成功）
            #   `resample_stop`= 触发「连续作废上限 ⇒ 单类束兜底/停」的次数
            #   `resample_dup_slots` = 被有意去重（不算作废）的槽数
            "resample": int(bool(self.resample)),
            "resample_limit": int(self.resample_limit),
            "resample_n": int(n_resample),
            "resample_hit": int(n_resample_hit),
            "resample_stop": int(n_resample_stop),
            "resample_dup_slots": int(n_resample_dup),
            # 2026-11-17（`AZAI_CAND_LIGHT_RULE=1`）：闪电落点规则读数。默认（off）⇒
            #   `light_rule=0`、三个 argmax 字段 = None、覆盖率 0/0 ⇒ 与改动前逐位不变。
            "light_rule": int(bool(self.light_rule)),
            "light_argmax_posnet": (list(self.light_posnet_argmax)
                                    if self.light_posnet_argmax is not None else None),
            "light_argmax_rule": (list(self.light_rule_argmax)
                                  if self.light_rule_argmax is not None else None),
            "light_argmax_changed": int(self.light_rule_argmax is not None
                                        and tuple(self.light_rule_argmax)
                                        != tuple(self.light_posnet_argmax)),
            "light_cand_n": int(light_cand_n),
            "light_cand_posnet_n": int(light_cand_posnet_n),
            # 2026-11-17（`AZAI_CAND_BUILD_RULE=1`）：建塔落点规则读数。默认（off）⇒
            #   `build_rule=0`、argmax 字段 = None、覆盖率 0/0 ⇒ 与改动前逐位不变。
            "build_rule": int(bool(self.build_rule)),
            "build_argmax_posnet": (list(self.build_posnet_argmax)
                                    if self.build_posnet_argmax is not None else None),
            "build_argmax_rule": (list(self.build_rule_argmax)
                                  if self.build_rule_argmax is not None else None),
            "build_argmax_changed": int(self.build_rule_argmax is not None
                                        and tuple(self.build_rule_argmax)
                                        != tuple(self.build_posnet_argmax)),
            "build_cand_n": int(build_cand_n),
            "build_cand_posnet_n": int(build_cand_posnet_n),
            # 2026-11-17（`AZAI_CAND_LIGHT_S1HP=<H>`）：闪电落点「现算 Δhp_us@H」读数。
            #   默认（关）⇒ `light_s1hp_h=0`、`ms/argmax/hold_hp=None`、`changed=0`、`n_scored=0`
            #   ⇒ 与改动前逐位不变（这些 key 只多出来、不参与任何决策）。
            **_s1hp_stat_fields(self.light_s1hp),
            # 2026-11-17（`AZAI_CAND_BUILD_S1HP=<H>`）：**建塔**落点「现算 Δhp_us@H」读数。
            #   默认（关）⇒ `build_s1hp_h=0`、`ms/argmax/hold_hp=None`、`changed=0`、`n_scored=0`
            #   ⇒ 与改动前逐位不变（这些 key 只多出来、不参与任何决策）。
            #   `build_s1hp_changed` = Δhp argmax ≠ posnet argmax（0/1）。
            **_build_s1hp_stat_fields(self.build_s1hp),
            # `q_entries` = Σ_c |Q[c]|：缓存命中**也**计入 Q ⇒ 这个数远大于池大小（命中语义的读数）
            "q_entries": int(sum(len(v) for v in self.Q.values())),
            "keys": keys, "scores": scores,
            # shape_pin 专用读数（unified 下 locked_seq 恒空、n_locked_enum=0 ⇒ 零影响）
            "locked_seq": list(locked_seq),
            "locked_score": float(locked_score),
            "n_locked_enum": int(n_locked_enum),
            "n_locked_dup": int(n_locked_dup),
            # 2026-10-31（用户要求的可解释性埋点）：把进 top-k 的**真实 bundle**（下发顺序）
            #   与生成器内部状态一起交给 `search()` 打 `[candq]`。只在 verbose 时会被打印，
            #   但列表本身**总是**填（48 个小元组，零成本）—— 免得"verbose 与非 verbose 走不同分支"。
            "bundles": [tuple(tuple(int(x) for x in op) for op in b) for b in bundles],
            "Q": {int(c): float(self._q_util(c)) for c in self.legal},
            "Nmap": {int(c): int(self.N.get(c, 0)) for c in self.legal},
            "N_total": int(self.N_total),
            "beta": float(self.beta), "ucb_c": float(self.ucb_c),
        }
        if self.verbose:
            _sp = (f" 锁定序列={locked_seq}(枚举{n_locked_enum},缓存命中{n_locked_dup})"
                   if self.mode == "shape_pin" else "")
            # 阶段 1 闪电奖励只在**开的时候**打（默认 0 ⇒ 日志逐字不变）
            _lr = (f" 闪电奖励={self.s1_light_reward:+g}"
                   if self.s1_light_reward != 0.0 else "")
            # 2026-11-14：重采样读数只在**开的时候**打（默认关 ⇒ 日志逐字不变）
            _rs = (f" 重采样=作废{n_resample}/命中{n_resample_hit}/停{n_resample_stop}"
                   f"(去重槽{n_resample_dup})"
                   if self.resample else "")
            # 2026-11-14：闪电高先验也只在**开的时候**打（默认 0 ⇒ 日志逐字不变）
            _lp = (f" 闪电先验={self.light_prior:+g}" if self.light_prior != 0.0 else "")
            # 2026-11-17：闪电落点规则读数只在**开的时候**打（默认关 ⇒ 日志逐字不变）
            #   ⚠️ 修（2026-11-17）：闪电门控**关着**时 `light_posnet_argmax` / `light_rule_argmax`
            #   是 None（该决策点根本没有合法闪电格）⇒ 无条件 `tuple(None)` 会抛 TypeError，
            #   让整个 AI 进程在任何"放不出闪电"的决策点崩掉（sanity 里表现为 round=0 abort）。
            _lp_arg = self.light_posnet_argmax
            _lr_arg = self.light_rule_argmax
            _lrule = (f" 闪电规则落点=1(posnet{tuple(_lp_arg) if _lp_arg is not None else None}→"
                      f"规则{tuple(_lr_arg) if _lr_arg is not None else None} "
                      f"改动{self.last_stats['light_argmax_changed']} "
                      f"候选同posnet{light_cand_posnet_n}/{light_cand_n})"
                      if self.light_rule else "")
            # 2026-11-17：闪电落点 s1hp 也只在**开的时候**打（默认关 ⇒ 日志逐字不变）
            _s1arg = self.light_s1hp_argmax
            _ls1 = (f" 闪电s1hp落点={self.light_s1hp_h}"
                    f"(posnet{tuple(_lp_arg) if _lp_arg is not None else None}→"
                    f"s1hp{tuple(_s1arg) if _s1arg is not None else None} "
                    f"改动{self.light_s1hp['changed']} "
                    f"打分{self.light_s1hp['n_scored']}格 "
                    f"{float(self.light_s1hp['ms'] or 0.0):.0f}ms)"
                    if self.light_s1hp_h > 0 else "")
            # 2026-11-17：建塔落点规则读数只在**开的时候**打（默认关 ⇒ 日志逐字不变）
            #   ⚠️ 与闪电同样的坑：建塔类**不可用**（买不起/没有空格）时两个 argmax 是 None
            #   ⇒ 必须 None-safe，不能无条件 `tuple(...)`。
            _bp_arg = self.build_posnet_argmax
            _br_arg = self.build_rule_argmax
            _brule = (f" 建塔规则落点=1(posnet{tuple(_bp_arg) if _bp_arg is not None else None}→"
                      f"战略序{tuple(_br_arg) if _br_arg is not None else None} "
                      f"改动{self.last_stats['build_argmax_changed']} "
                      f"候选同posnet{build_cand_posnet_n}/{build_cand_n})"
                      if (self.build_rule and self.build_s1hp_h <= 0) else "")
            # 2026-11-17：建塔落点 s1hp 也只在**开的时候**打（默认关 ⇒ 日志逐字不变）
            _bs1arg = self.build_s1hp_argmax
            _bs1 = (f" 建塔s1hp落点={self.build_s1hp_h}"
                    f"(posnet{tuple(_bp_arg) if _bp_arg is not None else None}→"
                    f"s1hp{tuple(_bs1arg) if _bs1arg is not None else None} "
                    f"改动{self.build_s1hp['changed']} "
                    f"打分{self.build_s1hp['n_scored']}格 "
                    f"{float(self.build_s1hp['ms'] or 0.0):.0f}ms)"
                    if self.build_s1hp_h > 0 else "")
            print(f"[cand] gen mode={self.mode} 池={len(picked_out)} 取={len(bundles)} "
                  f"缓存命中={n_dup} 步数={n_steps} 形状={len(self.cursor)}(穷尽{len(self.dead)}) "
                  f"重复类形状={n_rep} 同类型多op={n_multi_same} Q条目={self.last_stats['q_entries']} "
                  f"HOLD={has_hold}(兜底{hold_forced}) 升级={n_upg} 长度分布={sizes} "
                  f"{p1_ms:.0f} ms{_sp}{_lr}{_rs}{_lp}{_lrule}{_ls1}{_brule}{_bs1}",
                  file=sys.stderr, flush=True)
        return {"bundles": bundles, "stats": dict(self.last_stats)}


# ─── 搜索器：候选来源换成统一生成器；**阶段 2 = 现役 flat rollout 一字不动** ─────
def make_unified_searcher_class():
    """延迟导入：避免 `unified_cand` 在 `flat_rollout_greedy` 的导入链上形成环。"""
    from my_ai.az_intent.bundle_mcts import BundleNode
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy

    class UnifiedCandFlatSearch(FlatRolloutGreedy):
        """`AZAI_CAND_MODE=unified`：候选 = `UnifiedCandidateGen`，评估 = 父类 `search()`。

        ⚠️ 只覆盖 `_expand`（候选来源）+ 在 `search()` 外面包一层日志：
        `FlatRolloutGreedy.search()` 的预算公式 / rollout / 叶值网 / 选择规则**全部继承**，
        一行都不改 ⇒ "阶段 2 = 现役 flat 随机化 rollout" 是**结构上**成立的，不是靠对齐参数。
        """

        def __init__(self, *args, cand_mode: str = "unified", cand_gen=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.cand_mode = str(cand_mode)
            # 2026-11-02：unified_noupg = unified + 阶段1→阶段2 之间删掉含升级(op12)的候选。
            #   默认 False（unified/shape_pin 逐字不变）；见 `_expand` 的过滤 + docs/noupg 文档。
            self.cand_no_upgrade = (str(cand_mode) == "unified_noupg")
            self.last_cand_stats: dict = {}
            # 2026-11-01（用户要求）：**游标推进深度**的跨决策累计（`AZAI_CAND_VERBOSE=1` 才填）。
            #   `cursor_agg[shape_str] = {"n_trials": 该形状累计被提议的步数,
            #                             "n_dec": 出现过该形状的决策数,
            #                             "t": [每决策的 t（推进步数）, ...]}`
            #   用途：回答"被选得多的形状，游标推到几格？是卡在 steps_per_shape 还是更浅？"
            self.cursor_agg: dict = {}
            # 2026-11-02：unified_noupg 的**阶段1 生成器**与 unified 完全相同（bandit + 游标），
            #   差异只在 `_expand` 里"阶段1→阶段2 之间删升级候选" ⇒ 生成器 mode 用 "unified"。
            _gen_mode = "unified" if self.cand_mode == "unified_noupg" else self.cand_mode
            self.cand_gen = cand_gen if cand_gen is not None else UnifiedCandidateGen(
                k=self.k,
                beta=float(_env("AZAI_CAND_BETA", "3.0")),
                ucb_c=float(_env("AZAI_CAND_UCBC", "1.0")),
                pool_mult=float(_env("AZAI_CAND_POOL", "1.5")),
                attempts_mult=int(_env("AZAI_CAND_ATTEMPTS", "6")),
                force_hold=_env("AZAI_CAND_FORCE_HOLD", "1") == "1",
                tau=float(_env("AZAI_CAND_TAU", "1.0")),
                steps_per_shape=int(_env("AZAI_CAND_STEPS", "12")),
                steps_total=int(_env("AZAI_CAND_STEPS_TOTAL", "0")),
                seed=int(_env("AZAI_CAND_SEED", "0")),
                decode_mode=_env("AZAI_CAND_DECODE", "legacy").strip().lower(),
                mode=_gen_mode,
                verbose=self.cand_verbose,
                # 2026-11-13：阶段 1 闪电奖励 λ（量纲 HP）。默认 "0" ⇒ 逐位不变。
                s1_light_reward=_env_float("AZAI_CAND_LIGHTNING_S1_REWARD", 0.0),
                # 2026-11-14（设计 §7）：decode 顺序随机 shuffle + 不完整类组作废重采样。
                #   `AZAI_CAND_RESAMPLE=1` 才开；默认 "0"（未设）⇒ **现役逐位不变**。
                #   `AZAI_CAND_RESAMPLE_LIMIT`（默认 8）= 连续作废上限 ⇒ 退化单类束兜底/停。
                resample=_env("AZAI_CAND_RESAMPLE", "0").strip() == "1",
                resample_limit=_env_int("AZAI_CAND_RESAMPLE_LIMIT", 8),
                # 2026-11-14（`AZAI_CAND_LIGHT_PRIOR`，默认 0.0）：阶段 1 闪电高先验（HP 量纲）。
                light_prior=_env_float("AZAI_CAND_LIGHT_PRIOR", 0.0),
                # 2026-11-17（`AZAI_CAND_LIGHT_RULE=1`；默认 "0"）：闪电(17)的格分值/名次/argmax
                #   换成「半径内敌方蚂蚁数最多」。只动类 17；**不设 ⇒ 现役逐位不变**。
                light_rule=_env("AZAI_CAND_LIGHT_RULE", "0").strip() == "1",
                # 2026-11-17（`AZAI_CAND_LIGHT_S1HP=<H>`；**空/未设 ⇒ 0 = 关**）：闪电(17)的
                #   格分值换成「决策时现算 Δhp_us@H」（单一实现 `my_ai/az_intent/light_s1hp.py`）。
                #   `AZAI_CAND_LIGHT_S1HP_TOPK`（默认 24）= 预筛候选数。**不设这两条 ⇒ 现役逐位不变**。
                light_s1hp_h=_env_int("AZAI_CAND_LIGHT_S1HP", 0),
                light_s1hp_topk=_env_int("AZAI_CAND_LIGHT_S1HP_TOPK", 24),
                # 2026-11-17（`AZAI_CAND_BUILD_RULE=1`；默认 "0"）：建塔（**通道 0**，不是 op 11）
                #   的格分值/名次/argmax 换成「`STRATEGIC_BUILD_ORDER[player]` 首个合法格」。
                #   只动类 0；**不设 ⇒ 现役逐位不变**。
                build_rule=_env("AZAI_CAND_BUILD_RULE", "0").strip() == "1",
                # 2026-11-17（`AZAI_CAND_BUILD_S1HP=<H>`；**空/未设 ⇒ 0 = 关**）：建塔（通道 0 / op 11）
                #   的格分值换成「决策时现算 Δhp_us@H」（单一实现 `my_ai/az_intent/light_s1hp.py`，
                #   `make_op=make_build_op` + `prescreen=False` ⇒ 全部合法格都算）。**不设 ⇒ 现役逐位不变**。
                #   与 `AZAI_CAND_BUILD_RULE` 同时开 ⇒ 本臂**优先**（生成器 `__init__` 里打 warning）。
                build_s1hp_h=_env_int("AZAI_CAND_BUILD_S1HP", 0),
            )
            self.cand_gen.k = int(self.k)
            self.cand_gen.verbose = self.cand_verbose
            # 阶段 1 的 rollout 函数 = 本类的**确定性 idle** 实现（现役 idle 语义）
            self.cand_gen.rollout_fn = self.idle_rollout_values
            # 2026-11-02（Q 网类先验 + s1 持久项，默认关 ⇒ 零影响）：
            #   · `AZAI_QNET_CLASS_PRIOR=1` ⇒ bandit 的 Q[c] 一次性初始化成 Q(s, a_c)。
            #   · `AZAI_QNET_S1_MIX=w1` ⇒ 每次 UCB 利用项加 w1×zscore(Q(s,a_c))（持久偏置）。
            #   两者独立、可叠加；共用一个 qnet_scorer（state_emb 只算一次）。
            self.qnet_class_prior = _env("AZAI_QNET_CLASS_PRIOR", "0") == "1"
            self.qnet_s1_mix = float(_env("AZAI_QNET_S1_MIX", "0"))
            if self.qnet_class_prior or self.qnet_s1_mix != 0.0:
                _qs = getattr(self, "qnet_scorer", None)
                if _qs is not None:
                    self.cand_gen.class_prior_fn = self._make_class_prior_fn()
                    self.cand_gen.class_prior_on = self.qnet_class_prior
                    self.cand_gen.s1_mix = self.qnet_s1_mix
                    if self.cand_verbose:
                        print(f"[qnet_prior] class_prior={int(self.qnet_class_prior)} "
                              f"s1_mix={self.qnet_s1_mix} ⇒ Q[c] 先验 / s1 持久项已启用",
                              file=sys.stderr, flush=True)
                else:
                    print("[qnet_prior] ⚠️ 需要 Q 网但 qnet_scorer 未加载 ⇒ 忽略",
                          file=sys.stderr, flush=True)
            self._p1_cache = None          # 阶段 1 的 {规范化 bundle: [value]}（给阶段 2 复用）
            self._phase2_cache = None      # 只在 P1/P2 估计器一致时非 None
            # 2026-11-02（父任务硬约束）：shape_pin 只在"阶段 1 → 阶段 2 选候选"这一处动刀，
            #   阶段 2 仍是父类 FlatRolloutGreedy.search()。这里**无条件**打一行，证明阶段 2
            #   参数 = 部署 BASE 的 flat 参数（rollouts/horizon/batch/mode/side/prob/rounds/seed/
            #   share_prefix/eval/k 全原样从 self 读），便于与 pin/unified 的 stderr 对表。
            if self.cand_mode in ("unified", "shape_pin", "unified_noupg", "unified_single"):
                # 2026-11-02：unified 也打这一行（原来只 shape_pin 打），证明阶段 2 的
                #   flat 参数（rollout_mode 等）确实 = 部署 BASE / 本实验的 lightning 臂。
                #   ⚠️ lightning 模式忽略 rollout_random_side、固定随机侧=我方 ⇒ 侧这里
                #   要显示成"我方"，否则 stderr 会打出误导性的 `side=opponent`。
                _side_disp = ("ours(root)" if self.rollout_mode == "lightning"
                              else self.rollout_random_side)
                # 2026-11-14（`AZAI_CAND_RESAMPLE`）：只在开的时候多打一段（默认日志逐字不变）
                _rs_disp = (f" resample=1(limit={self.cand_gen.resample_limit})"
                            if self.cand_gen.resample else "")
                # 2026-11-14：闪电高先验同理（默认 0 ⇒ 日志逐字不变）
                _lp_disp = (f" light_prior={self.cand_gen.light_prior:+g}"
                            if self.cand_gen.light_prior != 0.0 else "")
                # 2026-11-17：闪电落点规则（默认关 ⇒ 日志逐字不变）
                _lrule_disp = (" light_rule=1" if self.cand_gen.light_rule else "")
                # 2026-11-17：闪电落点 s1hp（默认关 ⇒ 日志逐字不变）
                _ls1_disp = (f" light_s1hp={int(self.cand_gen.light_s1hp_h)}"
                             f"(topk={int(self.cand_gen.light_s1hp_topk)})"
                             if self.cand_gen.light_s1hp_h > 0 else "")
                # 2026-11-17：建塔落点规则（默认关 ⇒ 日志逐字不变）
                _brule_disp = (" build_rule=1" if self.cand_gen.build_rule else "")
                # 2026-11-17：建塔落点 s1hp（默认关 ⇒ 日志逐字不变；不预筛 ⇒ 没有 topk 参数）
                _bs1_disp = (f" build_s1hp={int(self.cand_gen.build_s1hp_h)}"
                             if self.cand_gen.build_s1hp_h > 0 else "")
                print(f"[{self.cand_mode}] engine=flat rollouts={self.rollouts_per_candidate} "
                      f"horizon={self.horizon} batch={self.value_batch} "
                      f"rollout_mode={self.rollout_mode} side={_side_disp} "
                      f"prob={self.rollout_prob_mode}({self.rollout_decay_c},"
                      f"{self.rollout_decay_k}) rounds={self.max_total_rounds} "
                      f"seed={self.rollout_seed} share_prefix={int(self.rollout_share_prefix)} "
                      f"eval={self.eval_mode} k={self.k} decode={self.cand_gen.decode_mode} "
                      f"leaf_coin_alpha={self.leaf_coin_alpha} "
                      f"leaf_coin_mode={self.leaf_coin_mode}{_rs_disp}{_lp_disp}{_lrule_disp}"
                      f"{_ls1_disp}{_brule_disp}{_bs1_disp}",
                      file=sys.stderr, flush=True)

        # ── 类先验打分（2026-11-02，实验 A）：classes → {c: Q(s, a_c)} ────────────────
        def _make_class_prior_fn(self):
            """返回 `(state, player, classes) -> {class: float}`；a_c = 第 c 类=1 的 one-hot。"""
            import numpy as _np
            _scorer = self.qnet_scorer

            def _fn(state, player, classes):
                _vecs = _np.zeros((len(classes), 24), dtype=_np.float32)
                for _i, _c in enumerate(classes):
                    _vecs[_i, int(_c)] = 1.0
                _vals = _scorer.score_actions(state, player, _vecs)
                return {int(_c): float(_v) for _c, _v in zip(classes, _vals)}
            return _fn

        # ── 候选来源：统一生成器（`bundle_mcts._expand` 的 pin 路径原样保留、不经过这里）──
        def _expand(self, node, k: int) -> float:
            from SDK.backend.model import Operation
            from SDK.utils.constants import OperationType

            if node.state.terminal:
                node.expanded = True
                return self._terminal_value(node.state, node.player)
            net_out = self.net_fn(node.state, node.player)
            node.net_value = float(net_out["value"])
            res = self.cand_gen.generate(node.state, node.player, net_out, k=int(k))
            bundles = list(res["bundles"])
            self.last_cand_stats = dict(res["stats"])
            # 2026-11-02：unified_noupg —— **只在"阶段1 结束、top-k 已生成、阶段2 之前"** 删掉
            #   含升级(op12)的候选；阶段1 bandit/cursor 与阶段2 flat rollout 都一字不动。
            #   兜底：全被删 ⇒ 退化为 HOLD（空束）。理论上有 force_hold=1 兜底所以罕见。
            if self.cand_no_upgrade:
                _n_before = len(bundles)
                bundles = [b for b in bundles
                           if not any(int(o[0]) == 12 for o in (b or ()))]
                if not bundles:
                    bundles = [()]
                self.last_cand_stats["n_upg_removed"] = _n_before - len(bundles)
            self._p1_cache = dict(self.cand_gen.cache)
            # 阶段 2 复用：**只有两个估计器完全一致时**才允许（默认 idle vs random 不一致）
            self._phase2_cache = (self._p1_cache
                                  if self._p1_signature() == self._p2_signature() else None)
            if not bundles:
                node.expanded = True
                return node.net_value
            next_player = 1 - int(node.player)
            pri = 1.0 / float(len(bundles))
            for key in bundles:
                ops = [Operation(OperationType(int(x[0])), int(x[1]), int(x[2])) for x in key]
                child_state = node.state.clone()
                if ops:
                    child_state.apply_operation_list(node.player, ops)
                if node.player == 1:
                    child_state.advance_round()
                node.children.append(BundleNode(state=child_state, player=next_player,
                                                prior=pri))
                node.bundles.append(tuple(tuple(int(x) for x in op) for op in key))
                node.intent_counts.append([dict(), dict(), dict()])
            node.expanded = True
            return node.net_value

        # ── 估计器签名（判"阶段 1 的结果能不能直接当阶段 2 的样本"）──────────────
        def _p1_signature(self) -> tuple:
            return ("idle", int(self.horizon), bool(self._rng_on))

        def _p2_signature(self) -> tuple:
            return (str(self.rollout_mode), int(self.horizon), bool(self._rng_on))

        # ── 决策内可解释性日志（`AZAI_CAND_VERBOSE=1` 才打；用户 2026-10-31 要求）──────
        @staticmethod
        def _cat(bundle) -> str:
            """候选/选中项的类别标签（可多标，用 `+` 连）。"""
            ts = [int(o[0]) for o in (bundle or ())]
            if not ts:
                return "HOLD"
            tags = []
            if 12 in ts:
                tags.append("升级")
            if 11 in ts:
                tags.append("建塔")
            if 13 in ts:
                tags.append("降级")
            if len(ts) >= 2:
                tags.append("多op")
            if not tags:
                tags.append("其它")
            return "+".join(tags)

        def _emit_candq(self, st: dict, res, n_cand: int) -> None:
            """打 `[candq]` 三行：阶段 1 的 Q[c]/N[c]、进 top-k 的候选+阶段 1 分、最终选中。

            ⚠️ 只读 `st`（生成器给的读数）与 `res`（父类 search 的结果）⇒ 不改任何决策。
            """
            beta, cc = st.get("beta"), st.get("ucb_c")
            Q = st.get("Q") or {}
            N = st.get("Nmap") or {}
            n_tot = int(st.get("N_total", 0))
            order = sorted(Q, key=lambda c: (-Q[c], -N.get(c, 0)))
            qs = " | ".join(f"{c}:Q{Q[c]:+.3f}/N{N.get(c, 0)}" for c in order)
            print(f"[candq] 阶段1结束 β={beta} c={cc} N_total={n_tot} "
                  f"合规类={len(Q)} | Q/N（按 Q 降序）: {qs}",
                  file=sys.stderr, flush=True)
            bundles = st.get("bundles") or []
            sc1 = st.get("scores") or []
            pairs = list(zip(bundles, sc1))[:n_cand]
            from collections import Counter
            cnt = Counter()
            for b, _s in pairs:
                for tag in self._cat(b).split("+"):
                    cnt[tag] += 1
            top = " ".join(f"[{b},{s:+.3f}]" for b, s in pairs[:8])
            print(f"[candq] topk n={len(pairs)} 构成=dict({dict(cnt)}) 前8={top}",
                  file=sys.stderr, flush=True)
            scores = getattr(self, "last_scores", None)
            ch = res.chosen_bundle or ()
            deg = False
            if scores is not None and len(scores) == len(res.bundles) and len(scores):
                mx, mn = float(np.nanmax(scores)), float(np.nanmin(scores))
                deg = (not np.isfinite(scores).any()) or (mx - mn < 1e-9)
            s_ch = (float(scores[res.chosen_index])
                    if scores is not None and len(scores) > res.chosen_index else float("nan"))
            # 非 HOLD 里阶段 2 分最高的那条（用来回答"选 HOLD 时是不是有更好的非 HOLD"）
            best_nh, best_nh_s, best_nh_cat = None, -math.inf, "-"
            s_hold = None
            if scores is not None:
                for b, s in zip(res.bundles, np.asarray(scores).tolist()):
                    if len(b or ()) == 0:
                        s_hold = float(s)
                        continue
                    if float(s) > best_nh_s:
                        best_nh, best_nh_s, best_nh_cat = b, float(s), self._cat(b)
            gap = (best_nh_s - (s_hold if s_hold is not None else float("nan"))
                   if best_nh is not None and s_hold is not None else float("nan"))
            print(f"[candq] chosen {tuple(ch)} 类别={self._cat(ch)} 阶段2={s_ch:+.4f} "
                  f"回退={'是(全等/全NaN)' if deg else '否'} | "
                  f"非HOLD最高={best_nh_s:+.4f}({best_nh_cat}) {tuple(best_nh) if best_nh else ()} "
                  f"| HOLD阶段2={'n/a' if s_hold is None else f'{s_hold:+.4f}'} "
                  f"| 非HOLD最高−HOLD={gap:+.4f}",
                  file=sys.stderr, flush=True)

        # ── search：父类一字不动，只在外面包日志 ──────────────────────────────
        def search(self, state, player: int, *, temperature: float = 0.0,
                   extra_bundles=None):
            import time as _time
            t0 = _time.perf_counter()
            # 2026-11-03（pin 动作注入诊断，`AZAI_PIN_INJECT=1`）：同进程 pin 搜索器，
            #   先跑它拿"pin 会选的动作组"，作为额外候选注入（set_extra_bundles 同一条通道）。
            #   默认 pin_inject_searcher=None ⇒ 一步不执行、零影响。
            _pin = getattr(self, "pin_inject_searcher", None)
            _pin_bundle = None
            if _pin is not None:
                try:
                    _pin_res = _pin.search(state, player, temperature=0.0)
                    _pin_bundle = _pin_res.chosen_bundle
                    self.set_extra_bundles([_pin_bundle])
                except Exception as _exc:  # noqa: BLE001
                    _pin_bundle = None
                    self.set_extra_bundles(None)
                    print(f"[pin-inject] ⚠️ pin 搜索失败 ⇒ 本决策不注入: "
                          f"{type(_exc).__name__}: {_exc}", file=sys.stderr, flush=True)
            res = super().search(state, player, temperature=temperature,
                                 extra_bundles=extra_bundles)
            if _pin_bundle is not None:
                _chosen = res.chosen_bundle or ()
                _hit = int(tuple(_chosen) == tuple(_pin_bundle))
                _new = int(bool(getattr(self, "last_extra", 0)))
                _hit_sel = int(bool(getattr(self, "last_chosen_is_extra", False)))
                print(f"[pin-inject] round={int(state.round_index)} action={tuple(_pin_bundle)} "
                      f"new={_new} dup={1 - _new} chosen={tuple(_chosen)} "
                      f"hit={_hit} hit_sel={_hit_sel}", file=sys.stderr, flush=True)
            dt_ms = (_time.perf_counter() - t0) * 1000.0
            st = self.last_cand_stats
            n_cand = len(res.bundles)
            has_hold = int(any(len(b or ()) == 0 for b in res.bundles))
            n_upg = sum(1 for b in res.bundles if any(int(o[0]) == 12 for o in (b or ())))
            # 选中项的性质（升级被选中多少次，靠这行统计）
            _ch = res.chosen_bundle or ()
            chosen_upg = int(any(int(o[0]) == 12 for o in _ch))
            chosen_hold = int(len(_ch) == 0)
            # 2026-11-17（`AZAI_CAND_LIGHT_RULE`）：本决策**实际落点**是否 == posnet argmax。
            #   -1 = 本决策没选闪电（分母）；0/1 = 选了闪电，落点 ≠ / == 网络 argmax 的格子。
            #   只读（不动 `res`/`best`/任何决策量）；默认 off 时 `light_posnet_argmax is None`
            #   ⇒ 恒 -1，且这行只是两次小循环 ⇒ 对现役数值零影响。
            _light_cells = [(int(o[1]), int(o[2])) for o in _ch if int(o[0]) == LIGHTNING_OP]
            _pa = getattr(self.cand_gen, "light_posnet_argmax", None)
            light_chosen_posnet = (-1 if not _light_cells else
                                   int(any(_pa is not None and c == tuple(_pa)
                                           for c in _light_cells)))
            # 2026-11-17（`AZAI_CAND_LIGHT_S1HP`）：同上，基准 = s1hp 的 Δhp argmax。
            #   默认关 ⇒ `light_s1hp_argmax is None` ⇒ 恒 -1（只多一个 int 字段，零影响）。
            _s1a = getattr(self.cand_gen, "light_s1hp_argmax", None)
            light_chosen_s1hp = (-1 if not _light_cells else
                                 int(any(_s1a is not None and c == tuple(_s1a)
                                         for c in _light_cells)))
            # 2026-11-17（`AZAI_CAND_BUILD_RULE`）：建塔的同一读数（基准 = 建塔 posnet argmax）。
            #   -1 = 本决策没建塔；0/1 = 建了塔，落点 ≠ / == 网络 argmax 的格子。
            #   默认 off ⇒ `build_posnet_argmax is None` ⇒ 恒 -1（只多一个 int 字段）。
            _build_cells = [(int(o[1]), int(o[2])) for o in _ch if int(o[0]) == BUILD_OP]
            _bpa = getattr(self.cand_gen, "build_posnet_argmax", None)
            build_chosen_posnet = (-1 if not _build_cells else
                                   int(any(_bpa is not None and c == tuple(_bpa)
                                           for c in _build_cells)))
            # 2026-11-17（`AZAI_CAND_BUILD_S1HP`）：同上，基准 = 建塔 Δhp argmax。
            #   默认关 ⇒ `build_s1hp_argmax is None` ⇒ 恒 -1（只多一个 int 字段，零影响）。
            _bs1a = getattr(self.cand_gen, "build_s1hp_argmax", None)
            build_chosen_s1hp = (-1 if not _build_cells else
                                 int(any(_bs1a is not None and c == tuple(_bs1a)
                                         for c in _build_cells)))
            self.last_cand_stats.update({"n_cand": n_cand, "has_hold": has_hold,
                                         "n_upg": n_upg, "chosen_upg": chosen_upg,
                                         "chosen_hold": chosen_hold,
                                         "light_chosen_posnet": int(light_chosen_posnet),
                                         "light_chosen_s1hp": int(light_chosen_s1hp),
                                         "build_chosen_posnet": int(build_chosen_posnet),
                                         "build_chosen_s1hp": int(build_chosen_s1hp),
                                         "decide_ms": dt_ms})
            if self.cand_verbose:
                print(f"[cand] mode={self.cand_mode} n_cand={n_cand} 含HOLD={has_hold} 含升级={n_upg} "
                      f"删升级={st.get('n_upg_removed', 0)} decode={self.cand_gen.decode_mode} "
                      f"池={st.get('n_pool', 0)} 缓存命中={st.get('n_dup', 0)} "
                      f"步数={st.get('steps', 0)} 形状={st.get('shapes', 0)}"
                      f"(穷尽{st.get('dead_shapes', 0)}) 重复类形状={st.get('n_rep', 0)} "
                      f"同类型多op={st.get('n_multi_same', 0)} "
                      f"长度分布={st.get('sizes', {})} "
                      f"p1_ms={st.get('p1_ms', 0.0):.1f} 决策_ms={dt_ms:.1f} "
                      f"选中={'HOLD' if chosen_hold else ('升级' if chosen_upg else '其它')}",
                      file=sys.stderr, flush=True)
                if st.get("rep_examples"):
                    print(f"[cand] 重复类形状样例={st['rep_examples'][:4]} "
                          f"同类型多op样例={st.get('multi_same_examples', [])[:3]}",
                          file=sys.stderr, flush=True)
                # 2026-11-17：闪电落点规则读数只在**开的时候**多打一行（默认关 ⇒ 日志逐字不变）
                if self.cand_gen.light_rule:
                    print(f"[cand] 闪电规则落点=1 "
                          f"posnet_argmax={tuple(_pa) if _pa is not None else None} "
                          f"规则argmax={tuple(self.cand_gen.light_rule_argmax or ())} "
                          f"改动={st.get('light_argmax_changed')} "
                          f"候选同posnet={st.get('light_cand_posnet_n')}/{st.get('light_cand_n')} "
                          f"选中同posnet={int(light_chosen_posnet)}",
                          file=sys.stderr, flush=True)
                # 2026-11-17：闪电落点 s1hp 读数只在**开的时候**多打一行（默认关 ⇒ 日志逐字不变）
                if self.cand_gen.light_s1hp_h > 0:
                    _s1st = dict(getattr(self.cand_gen, "light_s1hp", {}) or {})
                    _s1_am = _s1st.get("argmax")
                    print(f"[cand] 闪电s1hp落点={int(self.cand_gen.light_s1hp_h)}"
                          f"(topk={int(self.cand_gen.light_s1hp_topk)}) "
                          f"argmax={tuple(_s1_am) if _s1_am is not None else None} "
                          f"posnet={tuple(_pa) if _pa is not None else None} "
                          f"改动={_s1st.get('changed')} 打分={_s1st.get('n_scored')}格 "
                          f"耗时={float(_s1st.get('ms') or 0.0):.1f}ms "
                          f"选中同s1hp={int(light_chosen_s1hp)}",
                          file=sys.stderr, flush=True)
                    # 2026-11-17（决策级**覆盖率**，用户要求）：一行 `[cand] s1hp_cov ...`。
                    #   上面那行只说"选中落点是不是 s1hp argmax"；这行把**分母与对照**补齐：
                    #   * `gate` = 本决策闪电门控有没有开（1 = 算了 s1hp，0 = 没算，
                    #     例：cd>0 或 coins<90 ⇒ 这一行什么都没测到）；
                    #   * `chosen` = `light_chosen_s1hp`（-1 没选闪电 / 0 落点≠argmax / 1 ==）；
                    #   * `argmax` / `pos` / `rule` = s1hp / posnet / 规则 三个基准落点；
                    #   * `hit_pos` / `hit_rule` = 选中落点是否 == posnet / 规则 argmax（-1 = 没选闪电）；
                    #   * `n_light_cand` / `n_cell` / `cells` = 候选里含闪电的**候选条数**、
                    #     以及这些候选里**不同落点的种数与列表** —— 只有 1 种 ⇒ 阶段 2
                    #     根本无从改落点（问题在生成/接线），>1 种才是"阶段 2 在重评"。
                    #   ⚠️ 只读 `res` / 生成器读数；`light_s1hp_h=0`（默认）⇒ 这行不打 ⇒ 日志逐字不变。
                    _sd = dict(getattr(self.cand_gen, "light_s1hp", {}) or {})
                    _sa = _sd.get("argmax")
                    _sp = _sd.get("posnet_argmax")
                    _sr = _sd.get("rule_argmax")
                    _cells_all = sorted({(int(o[1]), int(o[2])) for b in res.bundles
                                         for o in (b or ()) if int(o[0]) == LIGHTNING_OP})
                    _n_light_cand = sum(1 for b in res.bundles
                                        if any(int(o[0]) == LIGHTNING_OP for o in (b or ())))
                    _hit_p = (-1 if not _light_cells else
                              int(_sp is not None
                                  and any(c == (int(_sp[0]), int(_sp[1])) for c in _light_cells)))
                    _hit_r = (-1 if not _light_cells else
                              int(_sr is not None
                                  and any(c == (int(_sr[0]), int(_sr[1])) for c in _light_cells)))
                    print(f"[cand] s1hp_cov gate={int(_sa is not None)} "
                          f"chosen={int(light_chosen_s1hp)} "
                          f"argmax={tuple(_sa) if _sa is not None else None} "
                          f"pos={tuple(_sp) if _sp is not None else None} "
                          f"rule={tuple(_sr) if _sr is not None else None} "
                          f"hit_pos={_hit_p} hit_rule={_hit_r} "
                          f"n_light_cand={_n_light_cand} n_cell={len(_cells_all)} "
                          f"cells={_cells_all}",
                          file=sys.stderr, flush=True)
                # 2026-11-17：建塔落点规则读数只在**开的时候**多打一行（默认关 ⇒ 日志逐字不变）
                #   `build_s1hp` 也开时本行不打（`build_rule` 被忽略，见 `__init__` 的 warning）
                if self.cand_gen.build_rule and self.cand_gen.build_s1hp_h <= 0:
                    _bra = self.cand_gen.build_rule_argmax
                    print(f"[cand] 建塔规则落点=1 "
                          f"posnet_argmax={tuple(_bpa) if _bpa is not None else None} "
                          f"战略序首个合法格={tuple(_bra) if _bra is not None else None} "
                          f"改动={st.get('build_argmax_changed')} "
                          f"候选同posnet={st.get('build_cand_posnet_n')}/{st.get('build_cand_n')} "
                          f"选中同posnet={int(build_chosen_posnet)}",
                          file=sys.stderr, flush=True)
                # 2026-11-17：建塔落点 s1hp 读数只在**开的时候**多打一行（默认关 ⇒ 日志逐字不变）
                if self.cand_gen.build_s1hp_h > 0:
                    _bst = dict(getattr(self.cand_gen, "build_s1hp", {}) or {})
                    _bs1_am = _bst.get("argmax")
                    print(f"[cand] 建塔s1hp落点={int(self.cand_gen.build_s1hp_h)}(不预筛) "
                          f"argmax={tuple(_bs1_am) if _bs1_am is not None else None} "
                          f"posnet={tuple(_bpa) if _bpa is not None else None} "
                          f"改动={_bst.get('changed')} 打分={_bst.get('n_scored')}格 "
                          f"HOLD基线={_bst.get('hold_hp')} "
                          f"耗时={float(_bst.get('ms') or 0.0):.1f}ms "
                          f"选中同s1hp={int(build_chosen_s1hp)}",
                          file=sys.stderr, flush=True)
                self._emit_candq(st, res, n_cand)
                self._emit_candcursor()
                if self.cand_mode == "shape_pin":
                    # 2026-11-02（shape_pin 逐决策读数）：锁定的是哪个有序类序列 + 枚举了多少位置。
                    #   供离线聚合"shape_pin 的候选构成"（docs/shape_pin_mode_20261102.md）。
                    print(f"[shape_pin] locked_seq={self._shape_str(tuple(st.get('locked_seq', ())))} "
                          f"locked_score={float(st.get('locked_score', float('nan'))):+.4f} "
                          f"n_cand={n_cand} n_enum={st.get('n_locked_enum', 0)} "
                          f"cache_hit={st.get('n_locked_dup', 0)} n_pool={st.get('n_pool', 0)}",
                          file=sys.stderr, flush=True)
            return res

        # ── 游标推进深度（`AZAI_CAND_VERBOSE=1` 才打；只读 `cand_gen.cursor`，不改任何决策）──
        _CH_NAME = {0: "建塔", 12: "升级", 13: "降级", 16: "降级", 17: "闪电", 18: "EMP",
                    19: "偏转", 20: "闪避", 21: "升速", 22: "升蚁", 23: "HOLD"}

        @classmethod
        def _shape_str(cls, shape) -> str:
            return "+".join(cls._CH_NAME.get(int(c), f"c{int(c)}") for c in shape) or "空"

        def _emit_candcursor(self) -> None:
            """每决策一行 `[candcursor]`：本决策各形状的游标推进步数 t（按 t 降序取前 8）。

            并把 (形状 → 每决策 t) 累计进 `self.cursor_agg`，供整局结束后算"被选得多的形状推多深"。
            """
            cur = getattr(self.cand_gen, "cursor", None) or {}
            if not cur:
                return
            rows = []
            for shape, stt in cur.items():
                t = int(stt.get("t", 0))
                key = self._shape_str(shape)
                agg = self.cursor_agg.get(key)
                if agg is None:
                    agg = {"n_trials": 0, "n_dec": 0, "t": []}
                    self.cursor_agg[key] = agg
                agg["n_trials"] += t
                agg["n_dec"] += 1
                agg["t"].append(t)
                rows.append((t, key))
            rows.sort(reverse=True)
            top = " ".join(f"{k}:t={t}" for t, k in rows[:8])
            print(f"[candcursor] shapes={len(rows)} 本决策 t 合计={sum(r[0] for r in rows)} "
                  f"t={max(r[0] for r in rows)} 前8={top}", file=sys.stderr, flush=True)

    return UnifiedCandFlatSearch


def _env(name: str, default: str) -> str:
    import os
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    """读浮点 env：未设/空串/解析失败 ⇒ `default`（不因为一个坏值把整局打崩）。"""
    import os
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        return float(default)
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return float(default)


def _env_int(name: str, default: int) -> int:
    """读整数 env：未设/空串/解析失败 ⇒ `default`（照 `_env_float` 的写法，默认值永远安全）。"""
    import os
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        return int(default)
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)
