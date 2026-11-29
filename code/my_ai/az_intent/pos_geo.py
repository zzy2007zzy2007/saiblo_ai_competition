"""几何特征图的**单一实现**（训练 = 推理，同一个函数对象）。

为什么单独成文件（`docs/plan_e3_landing_probe_20261117.md` §2）
--------------------------------------------------------------
`build_geo_v2` 原来是 `train_pos_rng.py` 里的**局部函数**。推理侧（`pos_small.py`）若另抄一份，
两份一旦漂移，ckpt 的输入分布就错了 —— 而且是**静默**错（loss 会涨、没人会去看）。
所以这里做成**反向 import**：`train_pos_rng.py` 从这里取，推理 wrapper 也从这里取，
`train_pos_rng.build_geo_v2 is pos_geo.build_geo_v2` 恒为 True（`--selfcheck` 会断言）。

通道语义（**逐字搬自 `train_pos_rng.py`，不要在这里改数值**）
-----------------------------------------------------------
board 通道（`Ant-Game/SDK/utils/features.py:161-213`，索引 `[ch, x, y]`）：
  0 路径 / 1 P0 高地 / 2 P1 高地 / 3 障碍 / 4 己方塔 / 5 敌方塔 / 6-9 己方塔属性 /
  10-13 蚂蚁 / 14 己方信息素 / 15 敌方信息素。
「己方/敌方」都从**决策者视角**取：己方 = `1+player` 高地，敌方 = `1+(1-player)`。

`build_geo_v2` → `(N, 12, 19, 19) float32`：
  0 到己方基地距离/19 ｜ 1 到敌方基地距离/19 ｜ 2 到最近己方塔/19 ｜ 3 到最近敌方塔/19
  4 半径 2 己方塔数/4 ｜ 5 半径 2 敌方塔数/4 ｜ 6 己方信息素（×1e4）｜ 7 敌方信息素（×1e4）
  8 沿「己方基地→敌方基地」轴的投影/19 ｜ 9 垂直该轴的横向偏移/19
  10 沿「己方基地→敌方蚂蚁质心」轴的投影/19（= 来袭方向）｜ 11 半径 3 内敌方蚂蚁血量总和
"""
from __future__ import annotations

import math

import numpy as np

# ── spec 常量（ckpt 自检 + 文档用）──────────────────────────────────────────
GEO_V2_NAME = "build_geo_v2"
GEO_V2_CH = 12
GEO_V1_NAME = "build_geo"
GEO_V1_CH = 8
BOARD_CH = 28            # `FeatureExtractor` 的 board 通道数（`features.py`）

GEO_V2_CHANNEL_NAMES = (
    "d_own_base", "d_enemy_base", "d_own_tower", "d_enemy_tower",
    "n_own_tower_r2", "n_enemy_tower_r2", "pheromone_own", "pheromone_enemy",
    "proj_own2enemy_axis", "lateral_own2enemy_axis",
    "proj_own2enemy_ants", "enemy_ant_hp_r3",
)
assert len(GEO_V2_CHANNEL_NAMES) == GEO_V2_CH


def geo_spec_name(spec) -> str:
    """从 ckpt 的 `geo_spec` 人话串里取出函数名（如 `"build_geo_v2（12 通道；…）"` → `"build_geo_v2"`）。"""
    s = str(spec or "").strip()
    for name in (GEO_V2_NAME, GEO_V1_NAME):
        if s.startswith(name):
            return name
    return ""


def geo_spec_channels(spec) -> int:
    """从 ckpt 的 `geo_spec` 人话串里取出通道数（取第一个「N 通道」里的 N）。"""
    import re
    m = re.search(r"(\d+)\s*通道", str(spec or ""))
    return int(m.group(1)) if m else -1


def assert_geo_spec(spec, want_name: str = GEO_V2_NAME, want_ch: int = GEO_V2_CH) -> None:
    """**自检闸门**：ckpt 里记的几何 spec 必须与本次推理用的实现逐项一致，否则响亮失败。

    不做"静默降级"：通道数/顺序错了，网络照样能前向（shape 对得上），只是输出变成噪声 ——
    那是这个项目里最贵的一类 bug（`docs/plan_e3_landing_probe_20261117.md` §2）。
    """
    name = geo_spec_name(spec)
    ch = geo_spec_channels(spec)
    if name != want_name or ch != want_ch:
        raise ValueError(
            f"geo_spec 不一致：ckpt 记的是 name={name!r} ch={ch}，"
            f"本实现是 name={want_name!r} ch={want_ch}（raw geo_spec={spec!r}）。"
            f"⇒ 该 ckpt 不是用这份几何特征训的，拒绝前向。")
    # 顺序自检：名字表的长度 + 关键通道名必须在位（防有人改了顺序却没改名字表）
    if GEO_V2_CHANNEL_NAMES[11] != "enemy_ant_hp_r3" or not GEO_V2_CHANNEL_NAMES[8].startswith("proj"):
        raise AssertionError("GEO_V2_CHANNEL_NAMES 顺序被改动过 ⇒ 与训练口径不再一致")


# ══════════════════════════════════════════════════════════════════════════
# v1（8 通道）—— 与 `train_pos_rng.build_geo` 逐字相同
# ══════════════════════════════════════════════════════════════════════════
def build_geo(board: np.ndarray, player: np.ndarray) -> np.ndarray:
    """**显式几何特征图**（C 臂 v1）：给 1×1 conv 头部补上「平移等变卷积天生表达不了」的量。

    返回 `(N, 8, 19, 19)`：
      0 到己方基地距离/19 ｜ 1 到敌方基地距离/19 ｜ 2 到最近己方塔/19 ｜ 3 到最近敌方塔/19
      4 半径 2 内己方塔数/4 ｜ 5 半径 2 内敌方塔数/4 ｜ 6 己方信息素 ｜ 7 敌方信息素
    （无基地/无塔时距离填 1.0，计数为 0）

    ⚠️ v1 的「到己方基地距离」在候选格里几乎常数（建塔合法格本身绕基地），已被 v2 取代；
    保留它只是为了 `train_pos_rng.py --geo-ver 1` 的旧臂可复现。
    """
    from scipy.ndimage import distance_transform_edt
    N = board.shape[0]
    out = np.zeros((N, GEO_V1_CH, 19, 19), np.float32)
    for i in range(N):
        b = board[i]
        p = int(player[i])
        own_base = b[1 + p] >= 0.99
        enemy_base = b[1 + (1 - p)] >= 0.49
        own_tw = b[4] > 0.5
        enemy_tw = b[5] > 0.5

        def _d(mask):
            if mask.sum() == 0:
                return np.full((19, 19), 19.0, np.float32)
            return distance_transform_edt(~mask).astype(np.float32)

        out[i, 0] = _d(own_base) / 19.0
        out[i, 1] = _d(enemy_base) / 19.0
        out[i, 2] = _d(own_tw) / 19.0
        out[i, 3] = _d(enemy_tw) / 19.0
        for ch, mask in ((4, own_tw), (5, enemy_tw)):
            cnt = np.zeros((19, 19), np.float32)
            xs, ys = np.where(mask)
            for x, y in zip(xs, ys):
                cnt[max(0, x - 2):x + 3, max(0, y - 2):y + 3] += 1.0   # 半径 2 邻域计数
            out[i, ch] = cnt / 4.0
        out[i, 6] = b[14]
        out[i, 7] = b[15]
    return out


# ══════════════════════════════════════════════════════════════════════════
# v2（12 通道）—— 与 `train_pos_rng.build_geo_v2` 逐字相同（E3 用的就是它）
# ══════════════════════════════════════════════════════════════════════════
def build_geo_v2(board: np.ndarray, player: np.ndarray) -> np.ndarray:
    """**显式几何特征 v2**（12 通道）：补上「1×1 读出表达不了」的方位/来袭方向。

    ⚠️ 为什么 v1 的「到己方基地距离」不是主特征：建塔合法的 ~33 格**本身就围绕己方基地**
    （`docs/static_pos_freq_entropy_20261107.md:33`，高地环）⇒ 这一维在候选格里几乎常数。
    而且 board 里**没有 base camp 通道**（`Ant-Game/SDK/utils/features.py:161-213` 只有
    PATH/高地/BARRIER/塔/蚁/双信息素/效果区），基地只能从固定地形的**高地环**间接推出 ⇒
    「塔该挡哪条路」这种**全局方位**量，平移等变的 1×1 卷积读出天生表达不了。这就是 v2 显式喂的。

    ⚠️ 实测两条数据事实（查自 60 局语料）：
      * 信息素通道在 float16 落盘后**量级只有 ~1e-4**（max 0.001）⇒ 不乘 1e4 时梯度上等于常数 0；
      * **EMP / 部分效果与状态通道在 60 局语料里全 0**（22/23/26/27、12/16/18）⇒ 别把它们当特征。

    参数
    ----
    board  : `(28,19,19)` 或 `(N,28,19,19)` float32（= `FeatureExtractor.encode_observation` 的 `board`）
    player : 决策者 0/1（或长度 N 的数组）

    返回 `(12,19,19)`（单 dp）或 `(N,12,19,19)` float32。
    """
    from scipy.ndimage import distance_transform_edt
    single = (board.ndim == 3)
    if single:
        board = board[None]
        player = np.asarray([player], dtype=np.int64)
    N = board.shape[0]
    out = np.zeros((N, GEO_V2_CH, 19, 19), np.float32)
    gx, gy = np.meshgrid(np.arange(19), np.arange(19), indexing="ij")

    def _centroid(mask):
        if mask.sum() == 0:
            return None
        xs, ys = np.where(mask)
        return float(xs.mean()), float(ys.mean())

    for i in range(N):
        b = board[i]
        p = int(player[i])
        own_base = b[1 + p] >= 0.99
        enemy_base = b[1 + (1 - p)] >= 0.49
        own_tw = b[4] > 0.5
        enemy_tw = b[5] > 0.5

        def _d(mask):
            if mask.sum() == 0:
                return np.full((19, 19), 19.0, np.float32)
            return distance_transform_edt(~mask).astype(np.float32)

        out[i, 0] = _d(own_base) / 19.0
        out[i, 1] = _d(enemy_base) / 19.0
        out[i, 2] = _d(own_tw) / 19.0
        out[i, 3] = _d(enemy_tw) / 19.0
        for ch, mask in ((4, own_tw), (5, enemy_tw)):
            cnt = np.zeros((19, 19), np.float32)
            xs, ys = np.where(mask)
            for x, y in zip(xs, ys):
                cnt[max(0, x - 2):x + 3, max(0, y - 2):y + 3] += 1.0
            out[i, ch] = cnt / 4.0
        out[i, 6] = b[14] * 1e4
        out[i, 7] = b[15] * 1e4

        cb = _centroid(own_base)
        ce = _centroid(enemy_base)
        if cb is not None and ce is not None:
            ux, uy = ce[0] - cb[0], ce[1] - cb[1]
            nrm = math.hypot(ux, uy) or 1.0
            ux, uy = ux / nrm, uy / nrm
            dx, dy = gx - cb[0], gy - cb[1]
            out[i, 8] = (dx * ux + dy * uy) / 19.0            # 沿敌方向轴的投影
            out[i, 9] = (dx * (-uy) + dy * ux) / 19.0         # 横向偏移
            ca = _centroid(b[11] > 0.01) or ce
            vx, vy = ca[0] - cb[0], ca[1] - cb[1]
            n2 = math.hypot(vx, vy) or 1.0
            out[i, 10] = ((dx * (vx / n2)) + (dy * (vy / n2))) / 19.0
        ants = b[11]
        acc = np.zeros((19, 19), np.float32)
        # 半径 3 内敌方蚂蚁血量。2026-11-17：`for x/for y` 的 361 格扫改成 `np.where`
        #   —— 遍历顺序仍是**行主序**（x 外 y 内）⇒ float32 累加顺序不变 ⇒ 与旧实现**逐位相同**
        #   （`_tmp_geo_identity.py` 已对拍 max|Δ|=0），单 dp 省 0.035 ms。
        axs, ays = np.where(ants > 0)
        for x, y in zip(axs, ays):
            acc[max(0, x - 3):x + 4, max(0, y - 3):y + 4] += ants[x, y]
        out[i, 11] = np.clip(acc, 0.0, 5.0) / 5.0
    return out[0] if single else out


__all__ = [
    "GEO_V1_CH", "GEO_V1_NAME", "GEO_V2_CH", "GEO_V2_CHANNEL_NAMES", "GEO_V2_NAME", "BOARD_CH",
    "assert_geo_spec", "build_geo", "build_geo_v2", "geo_spec_channels", "geo_spec_name",
]
