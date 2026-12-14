"""fireable（"现在能不能执行"）特征 —— 24 维，追加在 42 维 stats 之后。

**不碰 Ant-Game 子模块**：`SDK.utils.features.encode_stats` 保持原样（42 维），
本模块在**我们自己的代码里**包装它：

    FeatureExtractor(子类)  →  encode_stats() 里 append 24 维
    encode_stats_with_fireable() / encode_observation_with_fireable()
                            →  给"手里只有 SDK 原版 extractor"的调用点用

开关 `AZAI_FEAT_FIREABLE`（每次调用现读 env，同一个进程里可来回切）：

    0（默认）→ 不追加，输出与 SDK 原版**逐位相同**（42 维）
    1        → 24 维 0/1：该类此刻是否存在一个"结构可用 ∧ 买得起"的实例
    2        → 24 维带裕度：1 + clip((coins-cost)/cost, -1, 1) ∈ [0, 2]

口径（与 `decoder.make_class_mask(intent_decoding=False)` 的 4 处差异）见
docs/fireable_features_20261107.md §1.3：
  ① 建塔只记到类 0（掩码把"在空格上建 BASIC"记到类 0-15 全部）
  ② 升级要求目标塔是某座塔的**直接子节点**（掩码用 upgrade_step 允许中间步）
  ③ 升级费用按**目标**等级（掩码按当前塔等级取 60/200，1 级塔升 3 级目标会少算）
  ④ EMP 区域禁建/禁升/禁降（掩码不看 EMP）
"""
from __future__ import annotations

import os

import numpy as np

from SDK.backend.state import BackendState
from SDK.utils.constants import (
    BASE_UPGRADE_COST,
    HIGHLAND_CELLS,
    SUPER_WEAPON_STATS,
    TOWER_UPGRADE_TREE,
    SuperWeaponType,
    TowerType,
)
from SDK.utils.features import FeatureExtractor as _SDKFeatureExtractor

__all__ = [
    "FIREABLE_DIM",
    "FIREABLE_CHANNEL_TO_TOWER",
    "FeatureExtractor",
    "append_fireable",
    "cost_vector",
    "encode_observation_with_fireable",
    "encode_stats_with_fireable",
    "fireable_extra_dim",
    "fireable_features",
    "fireable_from_cost_vector",
    "fireable_mode",
    "stats_base_dim",
]

FIREABLE_DIM = 24  # 与动作类轴对齐：0-22 动作类 + 23 = HOLD
STATS_BASE_DIM = 42  # SDK.utils.features.encode_stats 的原始宽度

# class id → 目标塔类型（与 code/my_ai/decoder.py:CHANNEL_TO_TOWER_TYPE 一致；
# smoke_fireable_features.py 会断言两张表相等，防止漂移）。
FIREABLE_CHANNEL_TO_TOWER: dict[int, TowerType] = {
    0: TowerType.BASIC,
    1: TowerType.HEAVY,
    2: TowerType.HEAVY_PLUS,
    3: TowerType.ICE,
    4: TowerType.BEWITCH,
    5: TowerType.QUICK,
    6: TowerType.QUICK_PLUS,
    7: TowerType.DOUBLE,
    8: TowerType.SNIPER,
    9: TowerType.MORTAR,
    10: TowerType.MORTAR_PLUS,
    11: TowerType.PULSE,
    12: TowerType.MISSILE,
    13: TowerType.PRODUCER_FAST,
    14: TowerType.PRODUCER_SIEGE,
    15: TowerType.PRODUCER_MEDIC,
}

_OFF_VALUES = ("", "0", "off", "false", "no")
_BINARY_VALUES = ("1", "binary", "on", "true", "yes")
_MARGIN_VALUES = ("2", "margin", "moneyness")
_BAD_MODE_WARNED = False

#: `encode_board` 快速实现（`AZAI_FEAT_FAST_BOARD=1`）。惰性导入一次 ⇒ 默认关时代码路径不变。
_FAST_BOARD_IMPL = None


def _fast_board_impl():
    """返回 `(enabled_fn, encode_fn)`；导入失败 ⇒ `(lambda: False, None)`（等价于关）。"""
    global _FAST_BOARD_IMPL
    if _FAST_BOARD_IMPL is None:
        try:
            from my_ai.az_intent.fast_board import fast_board_enabled, fast_encode_board
        except Exception as _exc:  # noqa: BLE001
            print(f"[fireable] ⚠️ fast_board 不可用（按关处理）: {type(_exc).__name__}: {_exc}",
                  flush=True)
            _FAST_BOARD_IMPL = (lambda: False, None)
        else:
            _FAST_BOARD_IMPL = (fast_board_enabled, fast_encode_board)
    return _FAST_BOARD_IMPL


def fireable_mode() -> int:
    """Read ``AZAI_FEAT_FIREABLE`` (0=off, 1=binary, 2=margin).

    未知字符串按 0 处理并**只警告一次** —— 静默忽略拼写错误会让实验臂悄悄
    变成 baseline（`AZAI_BAN_CLASSES` 踩过的坑）。
    """
    global _BAD_MODE_WARNED
    raw = os.environ.get("AZAI_FEAT_FIREABLE", "0").strip().lower()
    if raw in _OFF_VALUES:
        return 0
    if raw in _BINARY_VALUES:
        return 1
    if raw in _MARGIN_VALUES:
        return 2
    if not _BAD_MODE_WARNED:
        _BAD_MODE_WARNED = True
        print(
            f"[fireable] ⚠️ 未知 AZAI_FEAT_FIREABLE={raw!r}（要 0/1/2），按 0（关）处理"
            "（只提示一次）",
            flush=True,
        )
    return 0


def fireable_extra_dim() -> int:
    """当前开关下 append 的维度数（关 = 0）。"""
    return FIREABLE_DIM if fireable_mode() > 0 else 0


def stats_base_dim() -> int:
    """SDK 原版 stats 宽度（42）。"""
    return STATS_BASE_DIM


def _class_costs(state: BackendState, player: int) -> dict[int, int]:
    """每个动作类"最便宜的可执行实例"费用；结构不可用的类不出现在 dict 里。"""
    towers = state.towers_of(player)
    occupied = {(tower.x, tower.y) for tower in towers}
    my_cells = HIGHLAND_CELLS[player]
    enemy_emp = [
        effect
        for effect in getattr(state, "active_effects", ())
        if effect.weapon_type == SuperWeaponType.EMP_BLASTER and effect.player != player
    ]

    def emp_blocked(x: int, y: int) -> bool:
        for effect in enemy_emp:
            if effect.in_range(x, y):
                return True
        return False

    costs: dict[int, int] = {}

    # ── 建塔(类 0)：有空格 + 不在 EMP ⇒ 结构可用；钱另算。
    #    注意：`make_position_masks` 把这条路径记在类 0-15 全部（口径差异①），
    #    这里只记到类 0 —— "建 BASIC"不改变 1-15 类号所代表的升级语义。
    if len(occupied) < len(my_cells):
        for (x, y) in my_cells:
            if (x, y) in occupied or emp_blocked(x, y):
                continue
            costs[0] = int(state.build_tower_cost(state.tower_count(player)))
            break

    # ── 升级(类 1-15)：要求场上存在**直接父级**（= 引擎 is_upgrade_type_valid），
    #    且不在 EMP 区域。费用按目标类型（引擎口径：2 级 60 / 3 级 200）。
    for ch in range(1, 16):
        target = FIREABLE_CHANNEL_TO_TOWER[ch]
        cost = int(state.upgrade_tower_cost(target))
        for tower in towers:
            if target not in TOWER_UPGRADE_TREE.get(tower.tower_type, ()):
                continue
            if emp_blocked(tower.x, tower.y):
                continue
            costs[ch] = cost
            break

    # ── 降级(16)：有我方塔且不在 EMP；免费（反而退钱）。
    if any(not emp_blocked(tower.x, tower.y) for tower in towers):
        costs[16] = 0

    # ── 超级武器(17-20)：冷却完成才"结构可用"；金钱另算。
    for ch in range(17, 21):
        weapon = SuperWeaponType(ch - 16)
        if state.weapon_cooldowns[player, weapon] == 0:
            costs[ch] = int(SUPER_WEAPON_STATS[weapon].cost)

    # ── 基地升级(21-22)：没满级才可用；费用由当前等级决定。
    generation_level = int(state.bases[player].generation_level)
    if generation_level < len(BASE_UPGRADE_COST):
        costs[21] = int(BASE_UPGRADE_COST[generation_level])
    ant_level = int(state.bases[player].ant_level)
    if ant_level < len(BASE_UPGRADE_COST):
        costs[22] = int(BASE_UPGRADE_COST[ant_level])

    # ── HOLD(23)：恒可用、免费。
    costs[23] = 0
    return costs


def cost_vector(state: BackendState, player: int) -> np.ndarray:
    """24 维费用向量：`-1` = 结构不可用，`0` = 免费，`>0` = 最便宜实例的费用。

    这是 fireable 的**充分统计量**：给定 `(cost, coins)` 两个量，任意模式的
    fireable 都能逐位重算（`fireable_from_cost_vector`）。落盘它就能在**任意金币**
    下重建 66 维输入的 fireable 块（探针的一致 sweep 靠这个，见
    `docs/fireable_retrain_plan_20261107.md` §2）。
    """
    out = np.full(FIREABLE_DIM, -1, dtype=np.float32)
    for ch, cost in _class_costs(state, player).items():
        out[ch] = float(cost)
    return out


def fireable_from_cost_vector(costs: np.ndarray, coins: int, mode: int) -> np.ndarray:
    """由 `cost_vector` 的产物 + 金币重算 24 维 fireable（**与 `fireable_features` 逐位一致**）。

    `costs[c] < 0` ⇒ 结构不可用 ⇒ 0（攒钱也没用）；`== 0` ⇒ 免费类 ⇒ 1.0；
    否则模式 1 = `coins >= cost`，模式 2 = `1 + clip((coins-cost)/cost, -1, 1)`。
    """
    costs = np.asarray(costs, dtype=np.float32).reshape(-1)
    if costs.shape[0] != FIREABLE_DIM:
        raise ValueError(f"cost 向量宽度 {costs.shape[0]} != {FIREABLE_DIM}")
    out = np.zeros(FIREABLE_DIM, dtype=np.float32)
    if mode <= 0:
        return out
    if mode not in (1, 2):
        raise ValueError(f"fireable mode must be 0/1/2, got {mode!r}")
    usable = costs >= 0
    if mode == 1:
        out[usable] = (float(coins) >= costs[usable]).astype(np.float32)
        return out
    free = usable & (costs <= 0)
    paid = usable & (costs > 0)
    out[free] = 1.0
    if paid.any():
        margin = (float(coins) - costs[paid]) / costs[paid]
        out[paid] = 1.0 + np.clip(margin, -1.0, 1.0)
    return out


def fireable_features(state: BackendState, player: int, mode: int | None = None) -> np.ndarray:
    """24 维"每个动作类现在能不能执行"向量（见模块 docstring）。"""
    if mode is None:
        mode = fireable_mode()
    if mode <= 0:
        return np.zeros(FIREABLE_DIM, dtype=np.float32)
    return fireable_from_cost_vector(cost_vector(state, player), int(state.coins[player]), mode)


def append_fireable(
    stats: np.ndarray,
    state: BackendState,
    player: int,
    mode: int | None = None,
) -> np.ndarray:
    """把 fireable 块拼到 ``stats`` 末尾（**幂等**：已经是 66 维就原样返回）。

    关闭时直接返回原数组（同一对象），保证"关=逐位不变"。
    """
    if mode is None:
        mode = fireable_mode()
    if mode <= 0:
        return stats
    width = int(np.asarray(stats).shape[0])
    expected = STATS_BASE_DIM + FIREABLE_DIM
    if width == expected:
        return stats  # 已经被包装过（避免子类 + 显式包装叠加成 90 维）
    if width != STATS_BASE_DIM:
        raise ValueError(
            f"stats 宽度 {width} 既不是 {STATS_BASE_DIM} 也不是 {expected}；"
            "AZAI_FEAT_FIREABLE 只能追加在 42 维原版 stats 上"
        )
    return np.concatenate(
        [np.asarray(stats, dtype=np.float32), fireable_features(state, player, mode)],
        dtype=np.float32,
    )


def encode_stats_with_fireable(
    extractor: "FeatureExtractor | _SDKFeatureExtractor",
    state: BackendState,
    player: int,
    context=None,
) -> np.ndarray:
    """在**任意** extractor（SDK 原版或本模块子类）之上补 fireable，幂等。"""
    stats = extractor.encode_stats(state, player, context=context)
    return append_fireable(stats, state, player)


def encode_observation_with_fireable(
    extractor: "FeatureExtractor | _SDKFeatureExtractor",
    state: BackendState,
    player: int,
    action_mask: np.ndarray,
    context=None,
) -> dict[str, np.ndarray]:
    """同 ``encode_observation``，但 ``stats`` 是 42 + fireable（幂等）。"""
    obs = extractor.encode_observation(state, player, action_mask, context=context)
    obs["stats"] = append_fireable(obs["stats"], state, player)
    return obs


class FeatureExtractor(_SDKFeatureExtractor):
    """SDK ``FeatureExtractor`` 的 drop-in 替换：``encode_stats`` 追加 fireable。

    只覆盖 ``encode_stats`` / ``encode_board``；SDK 的 ``encode_observation`` 内部调用
    ``self.encode_stats`` / ``self.encode_board``，因此自动跟着变，不必重复实现。

    ``encode_board`` 的覆盖是**开关式**的（`AZAI_FEAT_FAST_BOARD`，默认关）：
    关 ⇒ 原样调用 SDK 官方实现（输出逐位不变）；开 ⇒ 向量化实现
    （`my_ai/az_intent/fast_board.py`，与官方 `np.array_equal` 逐元素相等）。
    """

    def encode_stats(self, state: BackendState, player: int, context=None) -> np.ndarray:
        base = _SDKFeatureExtractor.encode_stats(self, state, player, context=context)
        return append_fireable(base, state, player)

    def encode_board(self, state: BackendState, player: int) -> np.ndarray:
        enabled, fast_encode = _fast_board_impl()
        if fast_encode is not None and enabled():
            return fast_encode(state, player)
        return _SDKFeatureExtractor.encode_board(self, state, player)
