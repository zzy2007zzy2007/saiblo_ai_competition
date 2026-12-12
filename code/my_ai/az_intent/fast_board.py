"""**Fast `encode_board`** —— 向量化的 28×19×19 棋盘编码（开关式，默认关）。

## 为什么要有这个模块

现役编码走 `Ant-Game/SDK/utils/features.py:161` `FeatureExtractor.encode_board`（官方代码，
**不能改**），它有两个纯 Python 的 19×19 双循环：

```python
# features.py:163-176   每格一次 python 迭代（361 次）—— 地形 4 支 if + pheromone 2 次除法
for x in range(MAP_SIZE):
    for y in range(MAP_SIZE):
        terrain = MAP_PROPERTY[x][y]
        ...
        board[14, x, y] = state.pheromone[player, x, y] / float(12 * PHEROMONE_SCALE)
        board[15, x, y] = state.pheromone[enemy, x, y] / float(12 * PHEROMONE_SCALE)

# features.py:197-212  每个 active_effect 再来一次 361 次 python 迭代 + 每次 in_range()
for effect in state.active_effects:
    ...
    for x in range(MAP_SIZE):
        for y in range(MAP_SIZE):
            if MAP_PROPERTY[x][y] == Terrain.VOID: continue
            if effect.in_range(x, y):
                board[channel, x, y] = max(board[channel, x, y], strength)
```

搜索里 **每个叶状态编码一次**（`critic_leaf.CriticLeaf.values` → `encode_observation`），
一个决策有 `候选数 × N` 个叶子（C002 = 9 × 64 = 576）⇒ 单个决策 ~20 万次 python 循环迭代。
这就是"特征编码 ~12%"的来源。

## 本模块做什么（**逐元素相等**，不改数值顺序）

| 官方实现 | 本模块 | 为什么等价 |
|---|---|---|
| 逐格读 `MAP_PROPERTY[x][y]` 判地形 | 模块导入时算 4 张 `bool (19,19)` 掩码（PATH / P0 高地 / P1 高地 / BARRIER）后整块赋值 | 每格取值只由 `(terrain, player)` 决定，是常量表 |
| 逐格 `pheromone[player,x,y] / float(12*PHEROMONE_SCALE)` | `board[14] = ph[player] / D`（整块 numpy 除法，float64 → float32 落位） | 同一个表达式、同一个除数、同一个 `float32` round-to-nearest-even |
| 每个 effect 361 次 `in_range()` | 一次性建 `(19,19,19,19)` 的 `hex_distance` 表（int8），`mask = DIST[e.x,e.y] <= r`，再 `np.maximum(board[ch], float32(strength), out=..., where=mask)` | `in_range` 就是 `hex_distance(...) <= attack_range`（`game_state_facade.py:137`）；`max(f32, f64)` 的落位与 `max_f32(f32, f32(f64))` 恒等（float32 单调、f32 值精确可表示） |
| 塔 / 蚁 逐实体循环 | **保持原样**（≤48 塔、蚁数十只，逐个 `+=` 累加顺序必须保留） | 不动物理顺序，风险最低 |

塔与蚁的循环**没有**向量化：`board[ch,x,y] += ...` 是累加，顺序敏感（同一格多只蚁）；
而且实体数远小于 361。留着它们让"逐元素相等"的证明只依赖三件显然的事情。

## 开关

`AZAI_FEAT_FAST_BOARD`（每次调用现读 env，默认 `0` = 关）：

* `0`（默认）⇒ `encode_board` 走**官方实现**，输出逐位不变；
* `1` ⇒ 走本模块的向量化实现（已用 `np.array_equal` + dtype 对拍，见
  `docs/search_profile_and_feature_encoding_20261212.md` §5）。

⚠️ 本模块**只替换棋盘**；`encode_stats`（`summarize`）不在这里。
"""
from __future__ import annotations

import os

import numpy as np

from SDK.utils.constants import (
    ANT_AGE_LIMIT,
    MAP_PROPERTY,
    MAP_SIZE,
    PHEROMONE_SCALE,
    SUPER_WEAPON_STATS,
    AntBehavior,
    SuperWeaponType,
    Terrain,
)

__all__ = [
    "DIST",
    "NOT_VOID",
    "fast_board_enabled",
    "fast_encode_board",
    "hex_distance_table",
    "pheromone_denominator",
]

_OFF_VALUES = ("", "0", "off", "false", "no")


def fast_board_enabled() -> bool:
    """`AZAI_FEAT_FAST_BOARD`（默认关；`0/off/false/no/空` = 关，其余 = 开）。"""
    return os.environ.get("AZAI_FEAT_FAST_BOARD", "0").strip().lower() not in _OFF_VALUES


def pheromone_denominator() -> float:
    """官方 `encode_board` 里的 `float(12 * PHEROMONE_SCALE)`（同一个 float，不重算）。"""
    return float(12 * PHEROMONE_SCALE)


# ── 常量掩码（模块导入时算一次；索引 [x, y] 与 MAP_PROPERTY 一致）──────────────
def _masks() -> dict[str, np.ndarray]:
    t = np.asarray(MAP_PROPERTY, dtype=np.int16)
    return {
        "path": (t == int(Terrain.PATH)),
        "high0": (t == int(Terrain.PLAYER0_HIGHLAND)),
        "high1": (t == int(Terrain.PLAYER1_HIGHLAND)),
        "barrier": (t == int(Terrain.BARRIER)),
        "not_void": (t != int(Terrain.VOID)),
    }


_M = _masks()
PATH_MASK = _M["path"]
HIGH0_MASK = _M["high0"]
HIGH1_MASK = _M["high1"]
BARRIER_MASK = _M["barrier"]
NOT_VOID = _M["not_void"]

_DENOM = pheromone_denominator()
_HALF = np.float32(0.5)
_AGE_LIMIT = float(ANT_AGE_LIMIT)

_RANDOM = AntBehavior.RANDOM
_BEWITCHED = AntBehavior.BEWITCHED
_CONTROL_FREE = AntBehavior.CONTROL_FREE

_EFFECT_CHANNEL = {
    SuperWeaponType.LIGHTNING_STORM: 20,
    SuperWeaponType.EMP_BLASTER: 22,
    SuperWeaponType.DEFLECTOR: 24,
    SuperWeaponType.EMERGENCY_EVASION: 26,
}


def hex_distance_table() -> np.ndarray:
    """`hex_distance((x0,y0),(x1,y1))` 的完整查表，形状 `(19,19,19,19)` int8。

    推导自 `SDK/utils/geometry.py:hex_distance`（逐字对应）：

        dx = |x0-x1|; dy = |y0-y1|
        dy 为奇数 ⇒ dx = max(0, dx - dy//2 - (y0%2 if x0>x1 else 1-(y0%2)))
        否则      ⇒ dx = max(0, dx - dy//2)
        return dx + dy

    一个 `19^4 = 130321` 项的 int8 表（约 127 KB）；`fast_encode_board` 用它替代每个
    effect 的 361 次 `in_range()`。`_tmp_verify_fast_board.py` 会对全部 130321 个点与
    标量 `hex_distance` 逐一断言相等。
    """
    x0 = np.arange(MAP_SIZE, dtype=np.int16)[:, None, None, None]
    y0 = np.arange(MAP_SIZE, dtype=np.int16)[None, :, None, None]
    x1 = np.arange(MAP_SIZE, dtype=np.int16)[None, None, :, None]
    y1 = np.arange(MAP_SIZE, dtype=np.int16)[None, None, None, :]
    dy = np.abs(y0 - y1)
    d = np.abs(x0 - x1)
    parity = (y0 % 2).astype(np.int16)
    sub = np.where(x0 > x1, parity, 1 - parity)
    dx = np.maximum(0, d - dy // 2 - (dy % 2) * sub)
    return (dx + dy).astype(np.int8)


DIST = hex_distance_table()


def fast_encode_board(state, player: int) -> np.ndarray:
    """与官方 `FeatureExtractor.encode_board(state, player)` **逐元素相同**的向量化版。"""
    player = int(player)
    enemy = 1 - player
    board = np.zeros((28, MAP_SIZE, MAP_SIZE), dtype=np.float32)
    board[0] = PATH_MASK
    if player == 0:
        board[1] = HIGH0_MASK
        board[2] = HIGH1_MASK * _HALF
    else:
        board[1] = HIGH0_MASK * _HALF
        board[2] = HIGH1_MASK
    board[3] = BARRIER_MASK
    ph = state.pheromone
    if isinstance(ph, np.ndarray) and ph.shape == (2, MAP_SIZE, MAP_SIZE):
        board[14] = ph[player] / _DENOM
        board[15] = ph[enemy] / _DENOM
    else:                                                   # 非 numpy（不该发生）⇒ 退回逐格
        for x in range(MAP_SIZE):
            for y in range(MAP_SIZE):
                board[14, x, y] = ph[player, x, y] / _DENOM
                board[15, x, y] = ph[enemy, x, y] / _DENOM
    # ── 塔（≤48）：保留官方逐实体循环（属性读取顺序/取值完全一致）──────────────
    for tower in state.towers:
        channel = 4 if tower.player == player else 5
        board[channel, tower.x, tower.y] = 1.0
        board[6, tower.x, tower.y] = tower.level / 2.0
        board[7, tower.x, tower.y] = tower.attack_range / 6.0
        board[8, tower.x, tower.y] = tower.display_cooldown() / 6.0
        board[9, tower.x, tower.y] = tower.damage / 50.0
    # ── 蚁：保留官方逐实体循环（`+=` 累加顺序必须一致）────────────────────────
    for ant in state.ants:
        channel = 10 if ant.player == player else 11
        board[channel, ant.x, ant.y] += ant.hp / max(ant.max_hp, 1)
        board[12, ant.x, ant.y] += ant.level / 2.0
        board[13, ant.x, ant.y] += ant.age / _AGE_LIMIT
        if ant.frozen:
            board[16, ant.x, ant.y] += 1.0
        behavior = ant.behavior
        if behavior == _RANDOM:
            board[17, ant.x, ant.y] += 1.0
        elif behavior == _BEWITCHED:
            board[18, ant.x, ant.y] += 1.0
        elif behavior == _CONTROL_FREE:
            board[19, ant.x, ant.y] += 1.0
    # ── 超武效果：距离表一次算完（官方是每个 effect 361 次 python 迭代）─────────
    for effect in state.active_effects:
        base_channel = _EFFECT_CHANNEL[effect.weapon_type]
        channel = base_channel if effect.player == player else base_channel + 1
        radius = SUPER_WEAPON_STATS[effect.weapon_type].attack_range
        strength = effect.remaining_turns / max(SUPER_WEAPON_STATS[effect.weapon_type].duration, 1)
        mask = (DIST[effect.x, effect.y] <= radius) & NOT_VOID
        row = board[channel]
        np.maximum(row, np.float32(strength), out=row, where=mask)
    return board
