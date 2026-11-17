"""位置网 v3 训练器：**期望 Δ 标签**（`Δhp_us@32`，V3）× 软 listwise CE × 只训 `pos_state`。

口径（**唯一来源**，本脚本不重新讨论；见 `docs/plan_posnet_rng_train_20261115.md`）
-------------------------------------------------------------------------------
* 标签：`adv = (us32 − hold_us32).mean(axis=2)` —— **逐 (格,k) 减同一条 k 的 HOLD**（CRN 配对）再对 k 取均值；
  ⚠️ 漏掉 `hold_us32` 会变成「绝对血量」= 局面难度混杂，排序全错（上一轮被对拍抓过）；
* 归一化：类内 per-decision z-score（12 格）+ clip ±3σ；
* 损失：`CE( softmax(z(adv)/τ), softmax(z(pred)/t) )`（**预测侧也 per-dp z-score**，否则量纲对不上），
  **禁 MSE / Pearson**（历史把建塔 @1 从 14% 压到 10.5%）；
* 训练范围：只训 `pos_state`（`class_state`/`value_state` 逐位不动，`az_train.save_three_net` 写三网 ckpt）；
  两档 scope：`head` = 只训 `action_map_conv`（trunk 冻结）、`full` = 整个 `pos_model`（历史脚本口径）；
* 切分：**按局 5 折**（无局级泄漏）⇒ 每 dp 一个 OOF（out-of-fold）预测；
* 主指标：每 dp `Spearman(pred, adv)`、**捕获率** `(adv[net argmax]−mean)/(adv[argmax adv]−mean)`、
  argmax 格的**分位**、top-1 命中、HP 增益；**同时给 incumbent `posnet_A_k5_m32.pt` 的同口径读数**；
* 天花板：split-half K=64（A 半选 / B 半评）的捕获率 + K 曲线 + in-sample 极差（标签噪声上限）。

坐标口径（**已逐位对拍**，见 plan §1.1）
--------------------------------------
npz 的 `cell` 存 **(x, y)**，取预测必须 `am[b, cls, cell[...,0], cell[...,1]]`
（`am[0,cell0,cell1]` 与 npz 的 `pos` 字段 corr=0.99999998；转置只有 0.181）。
`train_pos_rollout.py` 头部 "(row,col)=(y,x)" 的注释是**过期**说法，但它的 loader 用的正是 `cell[...,0], cell[...,1]`。
本脚本保留 `--cell-order` 开关，`--selfcheck` 会现场复验两种轴序。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"
# 全流程（20 局 435 dp，head+full × τ{0.2,0.5,1.0}，5 折 OOF + 天花板 + 报告）≈ 几分钟
& $py -u code/my_ai/az_intent/train_pos_rng.py --data training_history/pos_rng/chan20_k128.npz `
    --out training_history/pos_rng/train_rng20
# 只重算读数（复用已落盘的 OOF 分数 npz）
& $py -u code/my_ai/az_intent/train_pos_rng.py --data ... --out ... --reuse
```
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NEG = -1e9
DEFAULT_CKPT = str(_REPO / "checkpoints" / "posnet_A_k5_m32.pt")


# ══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ══════════════════════════════════════════════════════════════════════════
def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "nan"
    return f"{x:+.{nd}f}"


def _p(x, nd=1) -> str:
    return "nan" if x is None or x != x else f"{x * 100:.{nd}f}%"


def _mean(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.mean(v)) if v else float("nan")


def _med(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.median(v)) if v else float("nan")


def _q(x, q) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.percentile(v, q)) if v else float("nan")


def spearman(x, y) -> float:
    """秩相关（C=12 ⇒ 用 rankdata 比 scipy.stats.spearmanr 稳，冲突值取平均秩）。"""
    from scipy.stats import rankdata
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


# ══════════════════════════════════════════════════════════════════════════
# 1. 数据 / 标签
# ══════════════════════════════════════════════════════════════════════════
def load_data(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["dp_id"] = [str(s) for s in d["dp_id"]]
    d["cnt"] = d["cnt"].astype(int)
    d["seed"] = d["seed"].astype(int)
    return d


def make_label(d: dict, hz: str = "32", w: float = 0.0) -> np.ndarray:
    """`Δ(hp_us − w·hp_opp)@hz` 的格均值（w=0 ⇒ V3 = `Δhp_us`，w=1 ⇒ 旧 diff 通道）。

    ⚠️ 必须**逐 (格,k) 减同一条 k 的 HOLD**：`delta[cell,k] = (us−w·op)[cell,k] − (hold_us−w·hold_op)[k]`。
    """
    us = d[f"us{hz}"].astype(np.float64)
    hus = d[f"hold_us{hz}"].astype(np.float64)[:, None, :]
    if w == 0.0:
        return (us - hus).mean(axis=2)
    op = d[f"op{hz}"].astype(np.float64)
    hop = d[f"hold_op{hz}"].astype(np.float64)[:, None, :]
    return ((us - w * op) - (hus - w * hop)).mean(axis=2)


def masked_z(A: np.ndarray, valid: np.ndarray, clip: float = 3.0):
    """类内 per-decision z-score（只在合法格上统计 + clip ±3σ）。"""
    v = np.where(valid, A, 0.0)
    n = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    mu = v.sum(axis=1, keepdims=True) / n
    var = np.where(valid, (A - mu) ** 2, 0.0).sum(axis=1, keepdims=True) / n
    sd = np.sqrt(var)
    z = (A - mu) / np.where(sd > 1e-12, sd, 1.0)
    z = np.where(valid, np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip), 0.0)
    return z.astype(np.float32), mu[:, 0], sd[:, 0]


def selfcheck_label(d: dict, adv_v3: np.ndarray) -> dict:
    """标签自检：证明「配对差 + HOLD」这套写法与采集器逐位同口径。

    npz 自带 `adv = d16.mean(-1)`（采集器用 diff 通道 @H=16 算的），所以只要
    `adv == d16.mean(-1)` 逐位成立，就说明本脚本的 `(us−hold_us).mean(-1)` 只是把同一个式子换成 us 通道。
    """
    r = {}
    a_npz = d["adv"].astype(np.float64)
    a_my = d["d16"].astype(np.float64).mean(axis=2)
    r["adv_vs_d16_maxabs"] = float(np.max(np.abs(a_npz - a_my)))
    r["adv_vs_d16_ok"] = bool(np.allclose(a_npz, a_my, atol=1e-5))
    # 再验一遍 diff 通道在 H=32 上也能用 us/op 两条分字段还原（换通道只是把 op 项扔掉）
    a32_diff = d["d32"].astype(np.float64).mean(axis=2)
    a32_rec = (((d["us32"].astype(np.float64) - d["op32"].astype(np.float64))
                - (d["hold_us32"].astype(np.float64) - d["hold_op32"].astype(np.float64))[:, None, :])).mean(axis=2)
    r["d32_vs_rebuild_maxabs"] = float(np.max(np.abs(a32_diff - a32_rec)))
    r["d32_vs_rebuild_ok"] = bool(np.allclose(a32_diff, a32_rec, atol=1e-5))
    # V3 与旧标签（diff@16）的相关：只是信息性
    r["corr_v3_vs_old"] = float(np.corrcoef(adv_v3.ravel(), a_npz.ravel())[0, 1])
    return r


# ══════════════════════════════════════════════════════════════════════════
# 2. 模型 / 打分器
# ══════════════════════════════════════════════════════════════════════════
def build_models(ckpt: str):
    from my_ai.az_intent.az_selfplay import load_three_models
    return load_three_models(ckpt)


def _gather_cells(am, cls_t, cell_t):
    """`am[b, cls, cell[...,0], cell[...,1]]`（**cell = (x, y)**，已逐位对拍）。"""
    import torch
    B, C = cell_t.shape[0], cell_t.shape[1]
    r = torch.arange(B, device=am.device).unsqueeze(1)
    return am[r, cls_t.unsqueeze(1), cell_t[..., 0], cell_t[..., 1]]


def spatial_feats(pos_model, board_t, stats_t, dev, bs: int = 64):
    """冻结 trunk 的前向 ⇒ `spatial_feat`（head 档训练时缓存，省掉重复卷积）。

    模型会被搬到 `dev`（之后一直留在那里）。
    """
    import torch
    pos_model.to(dev)
    pos_model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, board_t.shape[0], bs):
            b = board_t[i:i + bs].to(dev)
            x = pos_model.initial_conv(b)
            for blk in pos_model.resblocks:
                x = blk(x)
            out.append(x)
    return torch.cat(out)


def cell_scores(pos_model, board_t, stats_t, cls_t, cell_t, dev, bs: int = 128) -> np.ndarray:
    """整模型前向 → 12 格的 action_map 值（N, C）float32。模型会被搬到 `dev`。"""
    import torch
    pos_model.to(dev)
    pos_model.eval()
    res = []
    with torch.no_grad():
        for i in range(0, board_t.shape[0], bs):
            bb = board_t[i:i + bs].to(dev)
            ss = stats_t[i:i + bs].to(dev)
            am = pos_model(bb, ss)["action_map"]
            res.append(_gather_cells(am, cls_t[i:i + bs].to(dev), cell_t[i:i + bs].to(dev)).float().cpu())
    return torch.cat(res).numpy()


def build_geo(board: np.ndarray, player: np.ndarray) -> np.ndarray:
    """**显式几何特征图**（C 臂）：给 1×1 conv 头部补上「平移等变卷积天生表达不了」的量。

    board 通道语义（`Ant-Game/SDK/utils/features.py:161-213`，索引 `[ch, x, y]`）：
      0 路径 / 1 P0 高地（P0=1.0、P1=0.5）/ 2 P1 高地 / 3 障碍 /
      4 己方塔 / 5 敌方塔 / 6-9 己方塔属性 / 10-13 蚂蚁 / **14 己方信息素 / 15 敌方信息素**。
    「己方/敌方」都从**决策者视角**取：己方 = `1+player` 高地，敌方 = `1+(1-player)`。

    返回 `(N, 8, 19, 19)`：
      0 到己方基地距离/19 ｜ 1 到敌方基地距离/19 ｜ 2 到最近己方塔/19 ｜ 3 到最近敌方塔/19
      4 半径 2 内己方塔数/4 ｜ 5 半径 2 内敌方塔数/4 ｜ 6 己方信息素 ｜ 7 敌方信息素
    （无基地/无塔时距离填 1.0，计数为 0）
    """
    from scipy.ndimage import distance_transform_edt
    N = board.shape[0]
    out = np.zeros((N, 8, 19, 19), np.float32)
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


def build_geo_v2(board: np.ndarray, player: np.ndarray) -> np.ndarray:
    """**显式几何特征 v2**（C 臂修正版，12 通道）：补上「1×1 读出表达不了」的方位/来袭方向。

    ⚠️ 为什么 v1 的「到己方基地距离」不是主特征：建塔合法的 ~33 格**本身就围绕己方基地**
    （`docs/static_pos_freq_entropy_20261107.md:33`，高地环）⇒ 这一维在候选格里几乎常数。
    而且 board 里**没有 base camp 通道**（`Ant-Game/SDK/utils/features.py:161-213` 只有
    PATH/高地/BARRIER/塔/蚁/双信息素/效果区），基地只能从固定地形的**高地环**间接推出 ⇒
    「塔该挡哪条路」这种**全局方位**量，平移等变的 1×1 卷积读出天生表达不了。这就是 v2 显式喂的。

    通道（全部以**决策者视角**）：
      0 到己方基地距离/19 ｜ 1 到敌方基地距离/19
      2 到最近己方塔/19 ｜ 3 到最近敌方塔/19 ｜ 4 半径 2 己方塔数/4 ｜ 5 半径 2 敌方塔数/4
      6 己方信息素（board 14 **×1e4**）｜ 7 敌方信息素（board 15 ×1e4）
      8 **沿「己方基地→敌方基地」轴的投影**/19 ｜ 9 垂直该轴的横向偏移/19
      10 **沿「己方基地→敌方蚂蚁质心」轴的投影**/19（= 来袭方向；无敌蚁时退化为敌基地方向）
      11 半径 3 内**敌方蚂蚁血量总和**（board 11 的 7×7 窗口和；= 该侧承受的压力）

    ⚠️ 实测两条数据事实（本轮查出来的）：
      * 信息素通道在 float16 落盘后**量级只有 ~1e-4**（max 0.001）⇒ 不乘 1e4 时梯度上等于常数 0；
      * **EMP / 部分效果与状态通道在 60 局语料里全 0**（22/23/26/27、12/16/18）⇒ 别把它们当特征。
    """
    from scipy.ndimage import distance_transform_edt
    N = board.shape[0]
    out = np.zeros((N, 12, 19, 19), np.float32)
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
        for x in range(19):                                   # 半径 3 内敌方蚂蚁血量
            for y in range(19):
                if ants[x, y] > 0:
                    acc[max(0, x - 3):x + 4, max(0, y - 3):y + 4] += ants[x, y]
        out[i, 11] = np.clip(acc, 0.0, 5.0) / 5.0
    return out


def make_small_posnet(in_ch: int = 28, ch: int = 32, n_conv: int = 6, n_out: int = 24,
                      geo_ch: int = 0, dropout: float = 0.1):
    """**E 臂：从零训的位置专用小 CNN**（不加载 posnet 任何权重）。

    只输出 `action_map`（24×19×19），**不带 class/value 头** ⇒ 同参数量下更「位置专用」。
    `geo_ch > 0` 时把几何通道（C 臂特征）**直接拼在输入**（E2 变体）——从零训时这是最自然的接法。
    输入通道 = 28 board (+ geo_ch)；stats **不用**（`action_map` 在 AntWarNetwork 里本来就只走空间支路，
    这样与 head/full 臂的口径一致）。
    """
    import torch.nn as nn

    class _Out(nn.Module):
        def forward(self, x):
            return {"action_map": x}

    layers: list = [nn.Conv2d(in_ch + geo_ch, ch, 3, padding=1), nn.ReLU(inplace=True)]
    for _ in range(max(0, n_conv - 1)):
        layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)]
    if dropout > 0:
        layers += [nn.Dropout2d(float(dropout))]
    layers += [nn.Conv2d(ch, n_out, 1)]
    layers += [_Out()]
    return nn.Sequential(*layers)


class Scorer:
    """统一「取 12 格分数」的接口。

    * `head`：在缓存的 spatial_feat 上只训 1×1 conv（**trunk 全冻**，1552 参数）
    * `unfreeze`：冻住前 `num_resblocks - N` 个 block（输出缓存），**训最后 N 个 block + 1×1 conv**
    * `full`：整个 `pos_model`（历史脚本口径，对照臂）
    """

    def __init__(self, kind: str, pos_model, feats, board_t, stats_t, cls_t, cell_t, dev,
                 n_unfreeze: int = 0, geo=None, geo_only: bool = False):
        import torch
        self.kind = kind
        self.pm = pos_model
        self.dev = dev
        self.N = board_t.shape[0]
        self.board, self.stats = board_t, stats_t          # 留在 CPU（按行取完再搬）
        self.cls, self.cell = cls_t, cell_t
        self.geo = geo                                     # (N, 8, 19, 19) on dev 或 None
        if kind == "head":
            n_out = pos_model.action_map_conv.weight.shape[0]
            W0 = pos_model.action_map_conv.weight.detach().clone().to(dev)
            b0 = pos_model.action_map_conv.bias.detach().clone().to(dev)
            if geo is not None and geo_only:               # 消融：**只用几何**（24×12+24 = 312 参数）
                self.feat = geo
                # ⚠️ 不能零初始化：全零 ⇒ 12 格分数相同 ⇒ per-dp z-score 的 sv≈0 ⇒ 梯度爆炸成 nan
                W0 = torch.randn(n_out, geo.shape[1], 1, 1, device=dev, generator=torch.Generator(device=dev).manual_seed(0)) * 0.05
            else:
                self.feat = feats if geo is None else torch.cat([feats, geo], dim=1)
                if geo is not None:                        # 新通道**零初始化** ⇒ 初始模型仍 = incumbent
                    W0 = torch.cat([W0, torch.zeros(n_out, geo.shape[1], 1, 1, device=dev)], dim=1)
            self.W = torch.nn.Parameter(W0)
            self.b = torch.nn.Parameter(b0)
            self.cls_d = cls_t.to(dev)
            self.cell_d = cell_t.to(dev)
            pos_model.eval()
        elif kind == "scratch":
            self.net = pos_model.to(dev)                   # 从零训的小 CNN（make_small_posnet）
            self.cls_d = cls_t.to(dev)
            self.cell_d = cell_t.to(dev)
        elif kind == "unfreeze":
            pos_model.to(dev)
            nb = len(pos_model.resblocks)
            self.n_unfreeze = int(max(1, n_unfreeze))
            k0 = max(0, nb - self.n_unfreeze)
            self.blocks = list(pos_model.resblocks[k0:])
            self.head = pos_model.action_map_conv
            pos_model.eval()
            with torch.no_grad():                        # 冻结前缀（initial_conv + 前面的 block）只算一次
                out = []
                for i in range(0, self.N, 64):
                    x = pos_model.initial_conv(board_t[i:i + 64].to(dev))
                    for blk in pos_model.resblocks[:k0]:
                        x = blk(x)
                    out.append(x)
            self.prefix = torch.cat(out)
            for p in pos_model.parameters():
                p.requires_grad = False
            for m in self.blocks + [self.head]:
                for p in m.parameters():
                    p.requires_grad = True
            self.cls_d = cls_t.to(dev)
            self.cell_d = cell_t.to(dev)
        else:
            pos_model.to(dev)

    # ---- 参数 ----
    def trainables(self):
        if self.kind == "head":
            return [self.W, self.b]
        if self.kind == "scratch":
            return [p for p in self.net.parameters() if p.requires_grad]
        if self.kind == "unfreeze":
            return [p for m in self.blocks + [self.head] for p in m.parameters() if p.requires_grad]
        return [p for p in self.pm.parameters() if p.requires_grad]

    def param_groups(self, lr_head: float, lr_trunk: float | None) -> list:
        """头部与 trunk 分开给 lr（解冻臂要用 trunk 小 lr）。"""
        if self.kind in ("head", "scratch"):
            return [{"params": self.trainables(), "lr": lr_head}]
        if self.kind == "unfreeze":
            trunk = [p for blk in self.blocks for p in blk.parameters() if p.requires_grad]
            head = [p for p in self.head.parameters() if p.requires_grad]
        else:
            head_p = {id(p) for p in self.pm.action_map_conv.parameters()}
            trunk = [p for p in self.pm.parameters() if p.requires_grad and id(p) not in head_p]
            head = [p for p in self.pm.action_map_conv.parameters() if p.requires_grad]
        out = []
        if trunk:
            out.append({"params": trunk, "lr": lr_trunk if lr_trunk else lr_head})
        if head:
            out.append({"params": head, "lr": lr_head})
        return out

    def set_train(self, on: bool):
        if self.kind == "head":
            self.pm.eval()          # trunk 永远 eval（BN 统计量不动 = 真冻结）
        elif self.kind == "scratch":
            self.net.train(on) if on else self.net.eval()
        elif self.kind == "unfreeze":
            for blk in self.blocks:
                blk.train(on)
            self.head.train(on)
            self.pm.initial_conv.eval()                  # 冻结前缀永远 eval
            for blk in self.pm.resblocks[:len(self.pm.resblocks) - self.n_unfreeze]:
                blk.eval()
        else:
            self.pm.train(on) if on else self.pm.eval()

    # ---- 前向（rows 用 numpy 传，内部按档位搬设备）----
    def scores(self, rows):
        import torch
        import torch.nn.functional as F
        r = np.asarray(rows, dtype=np.int64)
        if self.kind == "head":
            rt = torch.as_tensor(r, device=self.dev)
            am = F.conv2d(self.feat[rt], self.W, self.b)          # (B, 24, 19, 19)
            return _gather_cells(am, self.cls_d[rt], self.cell_d[rt])
        if self.kind == "scratch":
            rt = torch.as_tensor(r, device=self.dev)
            inp = self.board[r].to(self.dev, non_blocking=True)
            if self.geo is not None:
                inp = torch.cat([inp, self.geo[rt]], dim=1)
            am = self.net(inp)["action_map"]
            return _gather_cells(am, self.cls_d[rt], self.cell_d[rt])
        if self.kind == "unfreeze":
            rt = torch.as_tensor(r, device=self.dev)
            x = self.prefix[rt]
            for blk in self.blocks:
                x = blk(x)
            if self.geo is not None:
                x = torch.cat([x, self.geo[rt]], dim=1)
            return _gather_cells(self.head(x), self.cls_d[rt], self.cell_d[rt])
        bt = self.board[r].to(self.dev, non_blocking=True)
        st = self.stats[r].to(self.dev, non_blocking=True)
        am = self.pm(bt, st)["action_map"]
        return _gather_cells(am, self.cls[r].to(self.dev), self.cell[r].to(self.dev))

    def predict(self, rows) -> np.ndarray:
        import torch
        self.set_train(False)
        rows = np.asarray(rows, dtype=np.int64)
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 256):
                out.append(self.scores(rows[i:i + 256]).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.cell.shape[1]), np.float32)

    # ---- 快照 / 回滚（早停用）----
    def _mods(self):
        if self.kind == "scratch":
            return [self.net]
        if self.kind == "unfreeze":
            return [self.head] + self.blocks
        if self.kind == "full":
            return [self.pm]
        return []

    def snapshot(self) -> dict:
        if self.kind == "head":
            return {"W": self.W.detach().clone(), "b": self.b.detach().clone()}
        return {f"{i}.{k}": v.detach().clone()
                for i, m in enumerate(self._mods()) for k, v in m.state_dict().items()}

    def restore(self, snap: dict) -> None:
        import torch
        if self.kind == "head":
            with torch.no_grad():
                self.W.copy_(snap["W"])
                self.b.copy_(snap["b"])
            return
        for i, m in enumerate(self._mods()):
            sd = {k.split(".", 1)[1]: v for k, v in snap.items() if k.startswith(f"{i}.")}
            m.load_state_dict(sd)
        self.set_train(False)

    # ---- 落盘 ----
    def write_back(self):
        import torch
        if self.kind == "scratch":
            self.net.eval()
            return
        if self.kind in ("unfreeze", "full"):
            self.pm.eval()
            return
        if self.kind == "head":
            with torch.no_grad():
                self.pm.action_map_conv.weight.copy_(self.W.detach().cpu())
                self.pm.action_map_conv.bias.copy_(self.b.detach().cpu())
        self.pm.eval()

    def state(self) -> dict:
        if self.kind == "head":
            return {"W": self.W.detach().cpu().clone(), "b": self.b.detach().cpu().clone()}
        return {k: v.detach().cpu().clone() for k, v in self.pm.state_dict().items()}


# ══════════════════════════════════════════════════════════════════════════
# 3. 损失 / 训练
# ══════════════════════════════════════════════════════════════════════════
def listwise_ce(vals, zlab, valid, tau: float, t_pos: float = 1.0):
    """软 listwise CE：`−( softmax(zlab/τ) · log_softmax(z(pred)/t) )`（逐行）。

    两侧都在**该行的合法格**上做 z-score（与 `train_pos_rollout.py:126-139` 逐行同构）。
    返回 `(per_row_ce, logq, p)`。
    """
    import torch
    n = valid.sum(dim=1, keepdim=True).clamp(min=2).float()
    zero = torch.zeros_like(vals)
    mv = torch.where(valid, vals, zero).sum(1, keepdim=True) / n
    sv = torch.sqrt(torch.where(valid, (vals - mv) ** 2, zero).sum(1, keepdim=True) / n).clamp(min=1e-8)
    logq = torch.log_softmax(torch.where(valid, (vals - mv) / sv / t_pos,
                                          torch.full_like(vals, NEG)), dim=1)
    p = torch.softmax(torch.where(valid, zlab / tau, torch.full_like(zlab, NEG)), dim=1) * valid
    p = p / p.sum(1, keepdim=True).clamp(min=1e-12)
    ce = -(p * logq).sum(1)
    return ce, logq, p


def run_epochs(scorer: Scorer, tr_rows, va_rows, Z, VALID, tau: float, epochs: int,
               lr: float, bs: int, rng, dev, curves: bool = False, tag: str = "",
               verbose: int = 1, beta1: float = 0.9, beta2: float = 0.999,
               lr_trunk: float | None = None, weight_decay: float = 0.0,
               early_stop: bool = False, predict_rows=None, cosine: bool = False):
    """训练 + （可选）逐 epoch 记录 train/val CE（τ 与参考 τ=0.5 各一套）。

    `early_stop`：按 **val CE**（每折自己的 holdout）挑 epoch 并回滚 —— 注意这是**用 holdout 选 epoch**，
    读数会偏乐观；所以同时返回 `s_final`（固定 epoch）与 `s_best`（早停）两套预测，报告里两列都给。
    """
    import torch
    groups = scorer.param_groups(lr_head=lr, lr_trunk=lr_trunk)
    opt = torch.optim.Adam(groups, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
             if cosine else None)
    Zt = torch.as_tensor(Z, device=dev)
    Vt = torch.as_tensor(VALID, device=dev)
    tr = np.asarray(tr_rows)
    va = np.asarray(va_rows)
    hist = {"ep": [], "tr_ce": [], "va_ce": [], "tr_ce_ref": [], "va_ce_ref": []}
    best_ce, best_ep, best_snap = float("inf"), -1, None

    def eval_ce(rows) -> tuple:
        scorer.set_train(False)
        tot = totr = totn = 0.0
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                rr_np = np.asarray(rows[i:i + bs], dtype=np.int64)
                rr = torch.as_tensor(rr_np, device=dev)
                vals = scorer.scores(rr_np)
                ce, _, _ = listwise_ce(vals, Zt[rr], Vt[rr], tau)
                ce_r, _, _ = listwise_ce(vals, Zt[rr], Vt[rr], 1.0 / 2.0)
                ok = (Vt[rr].sum(1) > 1).float()
                tot += float((ce * ok).sum())
                totr += float((ce_r * ok).sum())
                totn += float(ok.sum())
        return tot / max(totn, 1e-9), totr / max(totn, 1e-9)

    for ep in range(1, epochs + 1):
        scorer.set_train(True)
        order = rng.permutation(len(tr))
        tot = totn = 0.0
        for i in range(0, len(tr), bs):
            rr_np = np.asarray(tr[order[i:i + bs]], dtype=np.int64)
            rr = torch.as_tensor(rr_np, device=dev)
            vals = scorer.scores(rr_np)
            ce, _, _ = listwise_ce(vals, Zt[rr], Vt[rr], tau)
            ok = (Vt[rr].sum(1) > 1).float()
            loss = (ce * ok).sum() / ok.sum().clamp(min=1e-9)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float((ce * ok).detach().sum())
            totn += float(ok.sum())
        if sched is not None:
            sched.step()
        tr_ce, tr_ce_ref = eval_ce(tr)
        va_ce, va_ce_ref = eval_ce(va) if len(va) else (float("nan"), float("nan"))
        hist["ep"].append(ep)
        hist["tr_ce"].append(tr_ce)
        hist["va_ce"].append(va_ce)
        hist["tr_ce_ref"].append(tr_ce_ref)
        hist["va_ce_ref"].append(va_ce_ref)
        if curves or ep == epochs:
            if verbose:
                print(f"      [{tag}] ep{ep:3d}/{epochs} train CE={tr_ce:.4f} val CE={va_ce:.4f} "
                      f"（ref τ=.5: {tr_ce_ref:.4f}/{va_ce_ref:.4f}）", flush=True)
        elif ep % 20 == 0 and verbose:
            print(f"      [{tag}] ep{ep:3d}/{epochs} train CE(rc)={tot / max(totn, 1e-9):.4f}", flush=True)
        if early_stop and va_ce == va_ce and va_ce < best_ce:
            best_ce, best_ep = float(va_ce), ep
            best_snap = scorer.snapshot()
    scorer.set_train(False)
    out = dict(hist=hist, best_ep=best_ep, best_ce=best_ce,
               s_final=scorer.predict(predict_rows) if predict_rows is not None else None)
    if early_stop and best_snap is not None and predict_rows is not None:
        scorer.restore(best_snap)
        out["s_best"] = scorer.predict(predict_rows)
        out["best_ep"] = best_ep
    return out


# ══════════════════════════════════════════════════════════════════════════
# 4. 主指标（逐 dp）
# ══════════════════════════════════════════════════════════════════════════
def dp_metrics(S: np.ndarray, A: np.ndarray, valid: np.ndarray,
               r8_mask: np.ndarray | None = None) -> dict:
    """每 dp：ρ / 捕获率 / 分位 / top-1 / HP 增益（全部以 `A` 为「真值」估计）。

    `r8_mask` 给了就顺带算 `gain_r8 = adv[选中格] − mean(8 个随机格)`（与 sweep 的 `gain_vs8` 同参照）。
    """
    N, C = A.shape
    rho = np.full(N, np.nan)
    cap = np.full(N, np.nan)
    pct = np.full(N, np.nan)
    hit = np.full(N, np.nan)
    gain = np.full(N, np.nan)
    gain_r8 = np.full(N, np.nan)
    for i in range(N):
        m = valid[i]
        a = A[i, m].astype(np.float64)
        s = S[i, m].astype(np.float64)
        if a.size < 3 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(s)):
            continue
        rho[i] = spearman(s, a)
        j = int(np.argmax(s))
        k = int(np.argmax(a))
        base = a.mean()
        den = a[k] - base
        gain[i] = a[j] - base
        pct[i] = (float(np.sum(a < a[j])) + 0.5 * float(np.sum(a == a[j]))) / a.size
        hit[i] = 1.0 if j == k else 0.0
        if den > 1e-9:
            cap[i] = (a[j] - base) / den
        if r8_mask is not None:
            cols = np.where(m)[0]
            jj = int(np.argmax(s))
            chosen_col = cols[jj]
            r8 = A[i, valid[i] & r8_mask[i]]
            if r8.size and np.all(np.isfinite(r8)):
                gain_r8[i] = float(A[i, chosen_col] - r8.mean())
    return dict(rho=rho, cap=cap, pct=pct, hit=hit, gain=gain, gain_r8=gain_r8)


def agg_metrics(m: dict) -> dict:
    out = {}
    for k in ("rho", "cap", "pct", "hit", "gain", "gain_r8"):
        if k not in m:
            continue
        v = m[k]
        out[k] = dict(mean=_mean(v), med=_med(v), p10=_q(v, 10), p90=_q(v, 90),
                      frac_pos=float(np.mean([x > 0 for x in v if x == x])) if np.any(np.isfinite(v)) else float("nan"),
                      n=int(np.isfinite(v).sum()))
    return out


def pred_diag(S: np.ndarray, S_inc: np.ndarray, valid: np.ndarray) -> dict:
    """**塌缩判别读数**（口径照 `code/test_match/beta2_audit/analyze_prior_pred.py`：
    塌缩时模型输出停在先验附近、**排序几乎不随局面变化** ⇒ 与 ref(先验) 的排序相关 ≈ 1）。

    * `level_std`：跨决策点「每 dp 平均分」的 std（先验型输出几乎不变 ⇒ 小）
    * `within_spread`：每 dp 内 12 格原始分数的 std 中位（位置依赖的**幅度**）
    * `pattern_std`：**核心判别量** = 逐 dp 做格内 z-score 后，**跨 dp 的 std（再对格平均）**；
      0 ⇒ 每个决策点的排序形状完全一样（塌缩），O(1) ⇒ 随局面变化
    * `rho_vs_inc`：与 incumbent（= 起点/先验）逐 dp 排序 Spearman 的中位；≈1 ⇒ 排序没变
    """
    N, C = S.shape
    level, spread, pats, rho_inc = [], [], [], []
    for i in range(N):
        m = valid[i]
        s = S[i, m].astype(np.float64)
        r = S_inc[i, m].astype(np.float64)
        if s.size < 3 or not np.all(np.isfinite(s)) or not np.all(np.isfinite(r)):
            continue
        sd = float(s.std())
        level.append(float(s.mean()))
        spread.append(sd)
        pats.append((s - s.mean()) / (sd if sd > 1e-12 else 1.0))
        rho_inc.append(spearman(s, r))
    pat = np.asarray(pats) if pats else np.zeros((0, C))
    return dict(level_std=float(np.std(level)) if level else float("nan"),
                within_spread=_med(spread),
                pattern_std=float(np.mean(pat.std(axis=0))) if len(pat) > 1 else float("nan"),
                rho_vs_inc=_med(rho_inc))


def cluster_boot(d: np.ndarray, games: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict:
    """按局 cluster bootstrap（同一局的 dp 相关 ⇒ 不能按 dp 独立）＋ 按局符号翻转的置换检验。"""
    ok = np.isfinite(d)
    d = d[ok]
    g = games[ok]
    if d.size < 5:
        return dict(d_mean=float("nan"), ci=[float("nan")] * 2, p_perm=float("nan"), n=0)
    uniq = np.unique(g)
    idx_by_g = [np.where(g == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by_g[i] for i in pick])
        means[b] = d[sel].mean()
    obs = float(d.mean())
    # 符号翻转（按局，整簇一起翻）——零假设下每局的 Δ 期望 0
    n_perm = 4000
    cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(uniq))
        s = 0.0
        n = 0
        for si, ii in zip(signs, idx_by_g):
            s += si * d[ii].sum()
            n += len(ii)
        if abs(s / n) >= abs(obs):
            cnt += 1
    return dict(d_mean=obs, d_med=float(np.median(d)),
                ci=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                p_perm=float((cnt + 1) / (n_perm + 1)), n=int(d.size),
                win=float(np.mean(d > 0)))


# ══════════════════════════════════════════════════════════════════════════
# 5. 天花板（标签噪声导致）
# ══════════════════════════════════════════════════════════════════════════
def ceiling_curve(d: dict, valid: np.ndarray, ksels=(8, 16, 32, 64), reps: int = 50,
                  seed: int = 0, hz: str = "32") -> list:
    """`K_sel` 条流选 argmax、**其余流**评估 ⇒ 「标签只有这么多流的信息时」的捕获率天花板。

    另给 `eval_full`（用全部 K 条流评估，**偏乐观**：其中含选格用过的流）与 split-half ρ。
    """
    us = d[f"us{hz}"].astype(np.float64)
    hus = d[f"hold_us{hz}"].astype(np.float64)[:, None, :]
    delta = us - hus                                   # (N, C, K)：逐 (格,k) 的配对差
    N, C, K = delta.shape
    rng = np.random.default_rng(seed)
    A_full = delta.mean(axis=2)
    rows = []
    for Ks in list(ksels) + ([64] if 64 not in ksels else []):
        if Ks >= K:
            continue
        caps, rhos, caps_eo, rhos_eo = [], [], [], []
        for _rep in range(reps):
            perm = rng.permutation(K)
            sel, ev = perm[:Ks], perm[Ks:]
            A_sel = delta[..., sel].mean(axis=2)
            A_ev = delta[..., ev].mean(axis=2)
            m1 = dp_metrics(A_sel, A_ev, valid)
            caps.append(m1["cap"])
            rhos.append(m1["rho"])
            m2 = dp_metrics(A_sel, A_full, valid)      # 偏乐观（评估集含选格流）
            caps_eo.append(m2["cap"])
            rhos_eo.append(m2["rho"])
        cap = np.nanmean(np.stack(caps), axis=0)
        rho = np.nanmean(np.stack(rhos), axis=0)
        cap_eo = np.nanmean(np.stack(caps_eo), axis=0)
        rho_eo = np.nanmean(np.stack(rhos_eo), axis=0)
        rows.append(dict(
            k_sel=int(Ks), n_eval=int(K - Ks),
            cap_mean=_mean(cap), cap_med=_med(cap),
            rho_mean=_mean(rho), rho_med=_med(rho),
            cap_insample_eval_mean=_mean(cap_eo), rho_insample_eval_mean=_mean(rho_eo),
        ))
    spread = A_full.max(axis=1) - A_full.mean(axis=1)
    rows_meta = dict(
        in_sample_max_minus_mean=_mean(spread),
        in_sample_max_minus_min=_mean(A_full.max(axis=1) - A_full.min(axis=1)),
        sigma_w=float(np.mean([delta[i, valid[i]].std(axis=1, ddof=1).mean() for i in range(N)])),
        sigma_b=float(np.mean([A_full[i, valid[i]].std(ddof=1) for i in range(N)])),
        se_k128_check=float(np.mean([delta[i, valid[i]].std(axis=1, ddof=1).mean() for i in range(N)]) / math.sqrt(K)),
    )
    return rows, rows_meta


# ══════════════════════════════════════════════════════════════════════════
# 6. 主流程
# ══════════════════════════════════════════════════════════════════════════
def make_folds(seeds: np.ndarray, n_folds: int, seed: int = 0):
    uniq = np.unique(seeds)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    folds = [[] for _ in range(n_folds)]
    for i, p in enumerate(perm):
        folds[i % n_folds].append(int(uniq[p]))
    return [sorted(f) for f in folds]


def main() -> int:
    ap = argparse.ArgumentParser(description="位置网 v3 训练（Δhp_us@32）+ 诚实 OOF 验收")
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="起点 = incumbent（三网 ckpt）")
    ap.add_argument("--out", required=True, help="报告前缀（写 <out>.report.txt / <out>.json / <out>.oof.npz）")
    ap.add_argument("--label-h", default="32", help="标签视界（V3=32）")
    ap.add_argument("--label-w", type=float, default=0.0, help="hp_opp 权重（0=V3，1=旧 diff 通道）")
    ap.add_argument("--taus", default="0.2,0.5,1.0")
    ap.add_argument("--scopes", default="head",
                    help="head = **默认口径**（只训 action_map_conv，trunk 冻结）；"
                         "full = 对照臂（整个 pos_state，实测严重过拟合，只跑一次记录）")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--epochs-head", type=int, default=60)
    ap.add_argument("--epochs-full", type=int, default=30)
    ap.add_argument("--epochs-unfreeze", type=int, default=30)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--lr-full", type=float, default=1e-3)
    ap.add_argument("--lr-trunk", type=float, default=1e-4,
                    help="解冻/full 臂里 trunk 的 lr（head 永远用 --lr-head）")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999,
                    help="Adam β2（**显式化**；0.999 是 PyTorch 默认。0.9 只作『β2 塌缩』保险对照，"
                         "见 docs/adam_beta2_collapse_20261102.md / docs/beta2_collapse_audit_20261102.md）")
    ap.add_argument("--unfreeze-blocks", type=int, default=1,
                    help="scope=unfreeze 时解冻**最后 N 个 resblock**（+ 1×1 conv）")
    ap.add_argument("--early-stop", action="store_true",
                    help="按每折 **val CE** 挑 epoch 并回滚（⚠️ 用 holdout 选 epoch ⇒ 读数偏乐观；"
                         "报告里固定 epoch 与早停两列都给）")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nested", action="store_true", help="额外跑「内层 CV 选 τ」的自动调参口径（外层 holdout 不参与）")
    ap.add_argument("--insample", action="store_true",
                    help="额外跑 in-sample 上界（同一批 dp 训练+评估；看『架构能拟合多少标签』）")
    ap.add_argument("--null-labels", action="store_true",
                    help="**零对照**：把标签的行随机置换（破坏 board→label 关联），预期 OOF 捕获率 ≈ 0；"
                         "用来证明正结果不是评估/loader 的 bug")
    ap.add_argument("--ceiling-reps", type=int, default=30)
    ap.add_argument("--cell-order", choices=["xy", "yx"], default="xy",
                    help="cell 轴序：xy ⇒ am[...,cell[0],cell[1]]（已对拍，默认）；yx 仅用于复验")
    ap.add_argument("--geo-feats", action="store_true",
                    help="C 臂：给 1x1 conv 头部并列 8 张**显式几何特征图**（到基地/塔距离、邻域塔数、信息素），"
                         "新通道零初始化 ⇒ 初始模型仍 = incumbent")
    ap.add_argument("--geo-only", action="store_true",
                    help="消融：头部输入**只留几何通道**（216 参数），看「纯几何」能吃到多少")
    ap.add_argument("--geo-ver", type=int, default=2, choices=[1, 2],
                    help="C 臂几何特征版本：1 = v1（8 通道）；2 = v2（12 通道，加方位投影/来袭方向/EMP）")
    ap.add_argument("--small-ch", type=int, default=32, help="E 臂小 CNN 通道数")
    ap.add_argument("--small-conv", type=int, default=6, help="E 臂小 CNN 层数")
    ap.add_argument("--small-dropout", type=float, default=0.1)
    ap.add_argument("--epochs-scratch", type=int, default=30)
    ap.add_argument("--lr-scratch", type=float, default=1e-3)
    ap.add_argument("--cosine", action="store_true", help="E/解冻臂用 cosine 退火")
    ap.add_argument("--selfcheck", action="store_true", help="跑坐标/标签/单变量自检")
    ap.add_argument("--save", default="", help="过判据时写出的三网 ckpt 路径")
    ap.add_argument("--save-always", action="store_true", help="不管判据都写（调试用）")
    ap.add_argument("--save-small", default="", help="E 臂小 CNN 的落盘路径（单文件，含 arch/geo_spec/meta）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--reuse", action="store_true", help="复用 <out>.oof.npz（跳过训练，只重算读数）")
    args = ap.parse_args()

    import torch
    from my_ai.az_intent.az_train import save_three_net

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if args.device == "auto" else args.device))
    torch.manual_seed(args.seed)          # dropout / 初始化的随机性也要可复现（否则同配置两次能差 ±0.02）
    np.random.seed(args.seed)
    t0 = time.time()
    data_path = Path(args.data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    L: list = []

    def W(s=""):
        L.append(s)
        print(s, flush=True)

    # ── 数据 ──
    d = load_data(data_path)
    N, C = d["cnt"].shape[0], d["cell"].shape[1]
    cnt = d["cnt"]
    valid = np.arange(C)[None, :] < cnt[:, None]
    is_top = d["is_top"].astype(bool)
    seeds = d["seed"]
    games = seeds
    if args.cell_order == "yx":
        d["cell"] = d["cell"][..., ::-1].copy()
    A = make_label(d, args.label_h, args.label_w)          # (N,C) 主评估/训练标签
    Zlab, _, _ = masked_z(A, valid)
    chi2 = selfcheck_label(d, A)
    SFX = ""
    if args.null_labels:
        # 零对照：只置换**训练标签的行**（评估目标 A 不动）⇒ 若 loader/指标有 bug 造出假信号，这里也会「有效果」；
        # 正确实现下 OOF 捕获率应该 ≈ 0（预期为负，因为 argmax 噪声 + 分母 winner's curse）。
        _perm = np.random.default_rng(args.seed + 12345).permutation(N)
        Zlab = Zlab[_perm].copy()
        SFX = "_null"

    W("#" * 118)
    W("# 位置网 v3 训练 / 评估报告（自动生成，勿手改）")
    W(f"# data={data_path}  N(dp)={N}  局={len(set(seeds.tolist()))}  格/行={C}  K={d['us{0}'.format(args.label_h)].shape[2]}")
    W(f"# 标签 = Δhp_us@{args.label_h}（w={args.label_w}）− HOLD（CRN 配对）  z-score/决策 + clip±3σ")
    W(f"# 起点 ckpt = {args.ckpt}（= incumbent）  device={dev}  folds={args.n_folds}  "
      f"cell_order={args.cell_order}")
    W("#" * 118)

    # ── 0. 自检 ──
    W("")
    W("== 0 自检（标签口径 / 坐标轴序 / 单变量） ==")
    W(f"  标签口径：`adv` 字段 vs `d16.mean(-1)` maxabs={chi2['adv_vs_d16_maxabs']:.2e} "
      f"{'✅' if chi2['adv_vs_d16_ok'] else '❌'}；"
      f"`d32` 用 us/op 分字段重建 maxabs={chi2['d32_vs_rebuild_maxabs']:.2e} "
      f"{'✅' if chi2['d32_vs_rebuild_ok'] else '❌'}")
    W(f"  V3 与旧标签（diff@16）的逐格相关 = {chi2['corr_v3_vs_old']:+.3f}（只是信息性：通道不同）")
    if args.selfcheck:
        board_t = torch.from_numpy(d["board"].astype(np.float32))
        stats_t = torch.from_numpy(d["stats"].astype(np.float32))
        cls_t = torch.from_numpy(d["cls"].astype(np.int64))
        cell_t = torch.from_numpy(d["cell"].astype(np.int64))
        cm, pm, vm = build_models(args.ckpt)
        s_inc = cell_scores(pm, board_t, stats_t, cls_t, cell_t, dev)
        p_field = d["pos"].astype(np.float64)
        r_xy = float(np.corrcoef(p_field.ravel(), s_inc.ravel())[0, 1])
        d2 = dict(d)
        d2["cell"] = d["cell"][..., ::-1].copy()
        s_yx = cell_scores(pm, board_t, stats_t, cls_t,
                           torch.from_numpy(d2["cell"].astype(np.int64)), dev)
        r_yx = float(np.corrcoef(p_field.ravel(), s_yx.ravel())[0, 1])
        W(f"  坐标轴序：`pos` 字段 vs am[cell0,cell1] corr={r_xy:+.8f}；vs am[cell1,cell0] corr={r_yx:+.8f} "
          f"⇒ 当前 `--cell-order {args.cell_order}` {'✅' if (r_xy > 0.99) == (args.cell_order == 'xy') else '⚠️'}")
        del s_yx, d2
    else:
        W("  （坐标轴序自检需 `--selfcheck`；默认 xy 已在 plan §1.1 逐位对拍）")

    # ── 张量 ──
    board_t = torch.from_numpy(d["board"].astype(np.float32))
    stats_t = torch.from_numpy(d["stats"].astype(np.float32))
    cls_t = torch.from_numpy(d["cls"].astype(np.int64))
    cell_t = torch.from_numpy(d["cell"].astype(np.int64))
    cm, pm0, vm = build_models(args.ckpt)
    for m in (cm, vm):
        m.eval()
    base_class = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}
    base_value = {k: v.detach().cpu().clone() for k, v in vm.state_dict().items()}
    base_pos = {k: v.detach().cpu().clone() for k, v in pm0.state_dict().items()}
    feats = spatial_feats(pm0, board_t, stats_t, dev)      # (N,64,19,19)，head 档复用
    geo_t = None
    if args.geo_feats:
        _t0 = time.time()
        _bf = build_geo if args.geo_ver == 1 else build_geo_v2
        geo_np = _bf(d["board"].astype(np.float32), d["player"].astype(int))
        geo_t = torch.from_numpy(geo_np).to(dev)
        W(f"  显式几何特征（C 臂）：{tuple(geo_t.shape)}（8 通道：到己/敌基地、到己/敌最近塔、半径 2 塔数 x2、双方信息素）"
          f"  {time.time() - _t0:.1f}s")
    W(f"  缓存的 spatial_feat = {tuple(feats.shape)}（{feats.numel() * 4 / 1e6:.0f} MB）")

    # ── incumbent 基线 ──
    s_inc = cell_scores(pm0, board_t, stats_t, cls_t, cell_t, dev).astype(np.float64)
    R8 = ~is_top
    m_inc = dp_metrics(s_inc, A, valid, r8_mask=R8)
    m_inc_r8 = dp_metrics(s_inc, A, valid & R8)
    a_inc = agg_metrics(m_inc)
    a_inc_r8 = agg_metrics(m_inc_r8)
    W("")
    W("== 1 对照组：incumbent `posnet_A_k5_m32`（零训练） ==")
    W(f"  {'口径':<10}{'ρ 中位':>9}{'ρ 均值':>9}{'捕获率 中位':>12}{'捕获率 均值':>12}"
      f"{'分位 中位':>10}{'top1':>8}{'HP 增益 均值':>13}")
    for tag, a in (("12 格", a_inc), ("8 随机格", a_inc_r8)):
        W(f"  {tag:<10}{a['rho']['med']:>+9.3f}{a['rho']['mean']:>+9.3f}"
          f"{a['cap']['med']:>+12.3f}{a['cap']['mean']:>+12.3f}"
          f"{a['pct']['med']:>10.3f}{a['hit']['mean'] * 100:>7.1f}%{a['gain']['mean']:>+13.3f}")

    # ── 天花板 ──
    ceil_rows, ceil_meta = ceiling_curve(d, valid, ksels=(8, 16, 32, 64),
                                         reps=args.ceiling_reps, seed=args.seed, hz=args.label_h)
    W("")
    W("== 2 天花板：标签噪声（K 条流选 argmax → 其余流评估，均重复 %d 次） ==" % args.ceiling_reps)
    W(f"  {'K_sel':>6}{'评估流':>7}{'捕获率 均值':>13}{'中位':>9}{'split-half ρ 均值':>19}"
      f"{'（偏乐观：全 K 评估）捕获率':>26}")
    for r in ceil_rows:
        W(f"  {r['k_sel']:>6}{r['n_eval']:>7}{r['cap_mean']:>+13.3f}{r['cap_med']:>+9.3f}"
          f"{r['rho_mean']:>+19.3f}{r['cap_insample_eval_mean']:>+26.3f}")
    W(f"  in-sample 极差 `E[max−mean]` = {ceil_meta['in_sample_max_minus_mean']:+.3f} HP ⇒ "
      f"全 K 标签的「完美但同口径」捕获率 = 1.000（构造使然，只是标尺）")
    W(f"  σ_within={ceil_meta['sigma_w']:.3f} HP → SE/格@K=128 = {ceil_meta['se_k128_check']:.3f}；"
      f"σ_between={ceil_meta['sigma_b']:.3f} HP")

    # ── CV ──
    folds = make_folds(seeds, args.n_folds, args.split_seed)
    fold_rows = [np.where(np.isin(seeds, f))[0] for f in folds]
    W("")
    W(f"== 3 按局 {args.n_folds} 折 CV（切分 seed={args.split_seed}）：每 dp 只被「没见过该局」的模型预测 ==")
    for i, f in enumerate(folds):
        W(f"  fold {i}: {len(f)} 局 {f} → {len(fold_rows[i])} dp")

    oof_path = Path(str(out) + ".oof.npz")
    results: dict = {}
    curves: dict = {}
    if args.reuse and oof_path.exists():
        zz = np.load(oof_path, allow_pickle=False)
        for k in zz.files:
            if k.startswith("s_") and not k.endswith("_nested"):
                results[k[2:]] = zz[k]
        for k in zz.files:
            if k.startswith("c_"):
                curves[k[2:]] = json.loads(str(zz[k]))
        W(f"  （--reuse：复用 {oof_path} 里的 {len(results)} 组 OOF 分数；nested 会重算）")

    def make_scorer(scope: str, pm):
        if scope == "scratch":
            gch = 0 if geo_t is None else int(geo_t.shape[1])
            net = make_small_posnet(in_ch=28, ch=args.small_ch, n_conv=args.small_conv,
                                    geo_ch=gch, dropout=args.small_dropout)
            _n = sum(p.numel() for p in net.parameters())
            print(f"    [scratch] {args.small_conv} 层 x {args.small_ch} ch  geo={gch}  参数={_n}", flush=True)
            return Scorer("scratch", net, None, board_t, stats_t, cls_t, cell_t, dev, geo=geo_t)
        return Scorer(scope, pm, feats, board_t, stats_t, cls_t, cell_t, dev,
                      n_unfreeze=args.unfreeze_blocks, geo=geo_t, geo_only=args.geo_only)

    def score_cfg(scope: str, tau: float, lr: float, epochs: int, collect_curves: bool = False):
        oof = np.full((N, C), np.nan)
        oof_es = np.full((N, C), np.nan)
        cv = {"ep": [], "tr_ce": [], "va_ce": [], "tr_ce_ref": [], "va_ce_ref": []}
        best_eps: list = []
        lr_trunk = args.lr_trunk if scope != "head" else None
        for fi, te in enumerate(fold_rows):
            tr = np.setdiff1d(np.arange(N), te)
            rng = np.random.default_rng(args.seed * 1000 + fi)
            pm = deepcopy(pm0)
            sc = make_scorer(scope, pm)
            tag = f"{scope}/τ{tau:g}/f{fi}"
            res = run_epochs(sc, tr, te, Zlab, valid, tau, epochs, lr, args.batch_size,
                             rng, dev, curves=collect_curves, tag=tag,
                             beta1=args.beta1, beta2=args.beta2, lr_trunk=lr_trunk,
                             weight_decay=args.weight_decay, early_stop=args.early_stop,
                             predict_rows=te, cosine=args.cosine)
            oof[te] = res["s_final"]
            if res.get("s_best") is not None:
                oof_es[te] = res["s_best"]
                best_eps.append(int(res["best_ep"]))
            if collect_curves:
                for k in cv:
                    cv[k].append(res["hist"][k])
            del sc, pm
        if collect_curves:
            cv = {k: [[float(x) for x in f] for f in v] for k, v in cv.items()}
        return oof, oof_es, cv, best_eps

    def cfg_name(scope: str) -> str:
        return f"{scope}{args.unfreeze_blocks}" if scope == "unfreeze" else scope

    if not (args.reuse and oof_path.exists()):
        for scope in scopes:
            for tau in taus:
                lr = (args.lr_head if scope in ("head", "unfreeze")
                      else (args.lr_scratch if scope == "scratch" else args.lr_full))
                ep = (args.epochs_head if scope == "head"
                      else (args.epochs_unfreeze if scope == "unfreeze"
                            else (args.epochs_scratch if scope == "scratch" else args.epochs_full)))
                primary = (scope == scopes[0] and abs(tau - 0.5) < 1e-9)
                t1 = time.time()
                W("")
                W(f"  ── 训练 {cfg_name(scope)} τ={tau:g} lr_head={lr:g}"
                  f"{f' lr_trunk={args.lr_trunk:g}' if scope != 'head' else ''}"
                  f" wd={args.weight_decay:g} β2={args.beta2:g} epochs={ep}"
                  f"{'（**主口径**）' if primary else ''} ──")
                oof, oof_es, cv, best_eps = score_cfg(scope, tau, lr, ep, collect_curves=True)
                key = f"{cfg_name(scope)}_tau{tau:g}" + SFX
                results[key] = oof.astype(np.float32)
                curves[key] = cv
                if args.early_stop and np.isfinite(oof_es).any():
                    results[key + "_es"] = oof_es.astype(np.float32)
                    curves[key + "_es"] = cv
                    W(f"    早停：每折最佳 epoch = {best_eps}")
                W(f"    完成 {time.time() - t1:.1f}s")

    # ── 嵌套：内层 4 折按**训练局**选 τ，外层 holdout 完全不参与 ──
    nest_info: dict = {}
    if args.nested and results:
        scope = scopes[0]
        lr = args.lr_head if scope == "head" else args.lr_full
        ep = args.epochs_head if scope == "head" else args.epochs_full
        t1 = time.time()
        W("")
        W(f"  ── 嵌套选参 {scope}（内层 4 折 by 局，按内层 **Spearman** 选 τ；外层 holdout 不参与） ──")
        W("     ⚠️ 不能用内层 CE 选 τ：不同 τ 的目标分布熵不同（τ 越小目标越尖 ⇒ CE 天然更低），"
          "跨 τ 比 CE 是错的；改用与目标一致的排序指标。")
        oof = np.full((N, C), np.nan)
        picked: list = []
        for fi, te in enumerate(fold_rows):
            tr = np.setdiff1d(np.arange(N), te)
            tr_games = np.unique(seeds[tr])
            inner_games = [tr_games[i::4] for i in range(4)]
            inner_rows = [tr[np.isin(seeds[tr], g)] for g in inner_games if len(g)]
            crit: dict = {}
            for tau in taus:
                vals = []
                for j, va_rows in enumerate(inner_rows):
                    tr2 = np.setdiff1d(tr, va_rows)
                    rng = np.random.default_rng(args.seed * 7919 + fi * 17 + j)
                    pm = deepcopy(pm0)
                    sc = make_scorer(scope, pm)
                    run_epochs(sc, tr2, va_rows, Zlab, valid, tau, ep, lr,
                               args.batch_size, rng, dev, curves=False,
                               tag=f"inner f{fi}/{j} τ{tau:g}", verbose=0,
                               beta1=args.beta1, beta2=args.beta2,
                               lr_trunk=(args.lr_trunk if scope != 'head' else None),
                               weight_decay=args.weight_decay, cosine=args.cosine)
                    sc.set_train(False)
                    with torch.no_grad():
                        s_va = sc.scores(va_rows).float().cpu().numpy()
                    vals.append(_mean(dp_metrics(s_va, A[va_rows], valid[va_rows])["rho"]))
                    del sc, pm
                crit[tau] = float(np.mean(vals))
            tau_best = max(crit, key=crit.get)
            picked.append(dict(fold=fi, tau=tau_best, inner_rho={str(k): v for k, v in crit.items()}))
            rng = np.random.default_rng(args.seed * 1000 + fi)
            pm = deepcopy(pm0)
            sc = make_scorer(scope, pm)
            run_epochs(sc, tr, te, Zlab, valid, tau_best, ep, lr, args.batch_size, rng, dev,
                       curves=False, tag=f"outer f{fi} τ{tau_best:g}", verbose=0,
                       beta1=args.beta1, beta2=args.beta2,
                       lr_trunk=(args.lr_trunk if scope != 'head' else None),
                       weight_decay=args.weight_decay, cosine=args.cosine)
            sc.set_train(False)
            with torch.no_grad():
                oof[te] = sc.scores(te).float().cpu().numpy()
            del sc, pm
            W(f"    fold {fi}: 内层 ρ = {({k: round(v, 4) for k, v in crit.items()})} ⇒ 选 τ={tau_best:g}")
        results[f"{scope}_nested" + SFX] = oof.astype(np.float32)
        nest_info = dict(picked=picked, scope=scope, epochs=ep, lr=lr, secs=round(time.time() - t1, 1))
        W(f"    τ 被选中的次数 = {({str(t): sum(1 for p in picked if p['tau'] == t) for t in taus})}"
          f"（{time.time() - t1:.1f}s）")

    if results and not (args.reuse and oof_path.exists()):
        np.savez_compressed(oof_path, **{f"s_{k}": v for k, v in results.items()},
                            **{f"c_{k}": np.asarray(json.dumps(v)) for k, v in curves.items()})

    # ── 顺带：in-sample（同一批 dp 训练+评估）＝「这个架构最多能拟合多少标签」 ──
    insample: dict = {}
    if args.insample and results:
        W("")
        W("== 4b in-sample 上界（在全部 dp 上训练再评估同一批 ⇒ 乐观，只看『这个架构能拟合多少标签』） ==")
        for scope in scopes:
            key_ref = f"{cfg_name(scope)}_tau0.5" + SFX
            if key_ref not in results:
                continue
            lr = args.lr_head if scope == "head" else args.lr_full
            ep = args.epochs_head if scope == "head" else args.epochs_full
            tau = 0.5
            t1 = time.time()
            pm = deepcopy(pm0)
            sc = make_scorer(scope, pm)
            rng = np.random.default_rng(args.seed)
            run_epochs(sc, np.arange(N), np.arange(N), Zlab, valid, tau, ep, lr,
                       args.batch_size, rng, dev, curves=False, tag=f"in-sample {scope}", verbose=0,
                       beta1=args.beta1, beta2=args.beta2,
                       lr_trunk=(args.lr_trunk if scope != 'head' else None),
                       weight_decay=args.weight_decay, cosine=args.cosine)
            sc.set_train(False)
            with torch.no_grad():
                s_is = sc.scores(np.arange(N)).float().cpu().numpy()
            a_is = agg_metrics(dp_metrics(s_is, A, valid, r8_mask=R8))
            a_oof = agg_metrics(dp_metrics(results[key_ref], A, valid, r8_mask=R8))
            insample[scope] = dict(
                epochs=ep, lr=lr, tau=tau, a12=a_is,
                gap=dict(rho_med=a_is["rho"]["med"] - a_oof["rho"]["med"],
                         cap_med=a_is["cap"]["med"] - a_oof["cap"]["med"],
                         cap_mean=a_is["cap"]["mean"] - a_oof["cap"]["mean"]),
                secs=round(time.time() - t1, 1))
            W(f"  {scope:<5} in-sample: ρ 中位 {a_is['rho']['med']:+.3f} / 捕获率 中位 {a_is['cap']['med']:+.3f}"
              f" / 均值 {a_is['cap']['mean']:+.3f} / top1 {a_is['hit']['mean'] * 100:.1f}% / HP 增益 "
              f"{a_is['gain']['mean']:+.3f}   ⇒ vs 同配置 OOF：Δρ {insample[scope]['gap']['rho_med']:+.3f}、"
              f"Δ捕获率 {insample[scope]['gap']['cap_med']:+.3f}")
            del sc, pm
        W("  读法：in-sample 也接近 0 ⇒ 标签**不是**这些特征的函数（换架构/加数据都没用）；"
          "in-sample 明显更高而 OOF 低 ⇒ 差距在**泛化**（数据量）。head≈OOF 且 full≫OOF ⇒ "
          "「冻结表示读不出信号」+「可训表示学不住」两条同时成立。")
    # ── 结果表 ──
    W("")
    W(f"== 4 主表（OOF，全部 {N} dp；捕获率 = 吃掉多少「最优 vs 平均」） ==")
    W("  `HP 增益` = adv[选中] − mean(12 格)；`vs8` = adv[选中] − mean(8 随机格)（与 sweep 的 gain_vs8 同参照）")
    W(f"  {'配置':<18}{'口径':<10}{'ρ 中位':>9}{'ρ 均值':>9}{'ρ>0':>7}{'捕获率 中位':>12}"
      f"{'捕获率 均值':>12}{'分位 中位':>10}{'top1':>8}{'HP 增益':>10}{'vs8':>8}")

    def _row(name, tag, a):
        g8 = a.get("gain_r8", {}).get("mean", float("nan"))
        W(f"  {name:<18}{tag:<10}{a['rho']['med']:>+9.3f}{a['rho']['mean']:>+9.3f}"
          f"{a['rho']['frac_pos'] * 100:>6.0f}%{a['cap']['med']:>+12.3f}{a['cap']['mean']:>+12.3f}"
          f"{a['pct']['med']:>10.3f}{a['hit']['mean'] * 100:>7.1f}%{a['gain']['mean']:>+10.3f}"
          f"{g8:>8.3f}")

    _row("incumbent", "12 格", a_inc)
    _row("", "8 随机格", a_inc_r8)
    agg_tab: dict = {"incumbent": dict(a12=a_inc, a8=a_inc_r8)}
    met: dict = {"incumbent": dict(m12=m_inc, m8=m_inc_r8)}
    for key, S in results.items():
        a12 = agg_metrics(dp_metrics(S, A, valid, r8_mask=R8))
        a8 = agg_metrics(dp_metrics(S, A, valid & R8))
        met[key] = dict(m12=dp_metrics(S, A, valid, r8_mask=R8), m8=dp_metrics(S, A, valid & R8))
        agg_tab[key] = dict(a12=a12, a8=a8)
        _row(key, "12 格", a12)
        _row("", "8 随机格", a8)

    # ── 配对显著性 ──
    W("")
    W("== 5 配对 Δ（net − incumbent，逐 dp；按局 cluster bootstrap 4000 次 + 按局符号翻转置换） ==")
    boots: dict = {}
    for key in results:
        for tag, mk in (("12 格", "m12"), ("8 随机格", "m8")):
            for metric in ("cap", "rho"):
                dn = met[key][mk][metric] - (m_inc if mk == "m12" else m_inc_r8)[metric]
                boots[f"{key}|{tag}|{metric}"] = cluster_boot(dn, games, seed=args.seed)
    W(f"  {'配置':<18}{'指标':<14}{'Δ 均值':>10}{'Δ 中位':>10}{'95% CI':>24}{'改善 dp':>9}{'p(置换)':>9}")
    for key in results:
        for tag in ("12 格", "8 随机格"):
            for metric in ("cap", "rho"):
                b = boots[f"{key}|{tag}|{metric}"]
                ci = b["ci"]
                win = b.get("win", float("nan"))
                W(f"  {key:<18}{(tag + ' ' + metric):<14}{b.get('d_mean', float('nan')):>+10.3f}"
                  f"{b.get('d_med', float('nan')):>+10.3f}"
                  f"{f'[{ci[0]:+.3f},{ci[1]:+.3f}]':>24}{win * 100:>8.0f}%{b['p_perm']:>9.4f}")

    # ── 4c 塌缩判别读数（跨决策点变化量 / 与先验排序的重合度）──
    W("")
    W("== 4c 塌缩判别读数（β2 审计口径：塌缩 ⇒ 排序不随局面变、与先验排序相关≈1） ==")
    W(f"  {'配置':<20}{'level_std':>10}{'within_spread':>14}{'pattern_std':>12}{'ρ vs incumbent':>15}")
    diags: dict = {}
    diags["incumbent"] = pred_diag(s_inc, s_inc, valid)
    for key, S in results.items():
        diags[key] = pred_diag(S, s_inc, valid)
    for name, dgp in diags.items():
        W(f"  {name:<20}{dgp['level_std']:>10.3f}{dgp['within_spread']:>14.3f}"
          f"{dgp['pattern_std']:>12.4f}{dgp['rho_vs_inc']:>+15.3f}")
    W("  读法：`pattern_std` 明显 >0 且 `ρ vs incumbent` 明显 <1 ⇒ **没有塌缩**（排序真的随局面变）；")
    W("        `pattern_std`≈0 且 `ρ vs incumbent`≈1 ⇒ 输出停在先验（塌缩），此时 CE 也可能照常下降。")
    W("        另：listwise CE 的地板 = mean(ln 12) = **2.4849** —— **撞地板不等于塌缩**，两者要分开看。")

    # ── 5b 一致性：按折（每折若干局）看主口径；以及 net 与 incumbent 的格排序有多像 ──
    main_key = f"{scopes[0]}_tau0.5" + SFX
    consist: dict = {}
    if main_key in results:
        S = results[main_key]
        W("")
        W("== 5b 一致性：按折看主口径（每折若干局，同一批局绝不跨折）；以及 net 与 incumbent 的格排序有多像 ==")
        W(f"  {'fold':<6}{'局数':>4}{'dp':>5}{'net ρ':>9}{'inc ρ':>9}{'net 捕获率':>11}"
          f"{'inc 捕获率':>11}{'Δ捕获率':>10}")
        rows_f = []
        for fi, te in enumerate(fold_rows):
            a_n = agg_metrics(dp_metrics(S[te], A[te], valid[te]))
            a_i = agg_metrics(dp_metrics(s_inc[te], A[te], valid[te]))
            rows_f.append(dict(fold=fi, n_games=len(folds[fi]), n_dp=int(len(te)),
                               net_rho=a_n["rho"]["med"], inc_rho=a_i["rho"]["med"],
                               net_cap=a_n["cap"]["med"], inc_cap=a_i["cap"]["med"]))
            W(f"  {fi:<6}{len(folds[fi]):>4}{len(te):>5}{a_n['rho']['med']:>+9.3f}{a_i['rho']['med']:>+9.3f}"
              f"{a_n['cap']['med']:>+11.3f}{a_i['cap']['med']:>+11.3f}"
              f"{a_n['cap']['med'] - a_i['cap']['med']:>+10.3f}")
        sim = [spearman(S[i], s_inc[i]) for i in range(N)
               if np.all(np.isfinite(S[i])) and np.all(np.isfinite(s_inc[i]))]
        a_n_main = agg_tab[main_key]["a12"]
        W(f"  net 与 incumbent 每 dp 的格排序 Spearman（中位）= {_med(sim):+.3f}"
          f"（1.0 = 完全一样；越低说明网真的改了排序）")
        W(f"  HP 增益 >0 的 dp 占比 = {a_n_main['gain']['frac_pos'] * 100:.0f}%（incumbent "
          f"{a_inc['gain']['frac_pos'] * 100:.0f}%）｜捕获率 >0 的 dp 占比 = "
          f"{a_n_main['cap']['frac_pos'] * 100:.0f}%（incumbent {a_inc['cap']['frac_pos'] * 100:.0f}%）")
        W(f"  捕获率分布 p10/p90 = {a_n_main['cap']['p10']:+.3f}/{a_n_main['cap']['p90']:+.3f}"
          f"（incumbent {a_inc['cap']['p10']:+.3f}/{a_inc['cap']['p90']:+.3f}）")
        consist = dict(per_fold=rows_f, sim_median=_med(sim),
                       frac_gain_pos=a_n_main["gain"]["frac_pos"],
                       frac_cap_pos=a_n_main["cap"]["frac_pos"])

    # ── 过拟合曲线 ──
    if curves:
        W("")
        W("== 6 过拟合检查（listwise CE；ref = 目标 τ 固定 0.5 的通用标尺，可跨 τ 横比） ==")
        W(f"  {'配置':<18}{'末轮 train CE':>14}{'末轮 val CE':>12}{'val−train':>10}"
          f"{'ref train':>10}{'ref val':>9}{'ref gap':>9}")
        for k, cv in curves.items():
            tr = _mean([f[-1] for f in cv["tr_ce"]])
            va = _mean([f[-1] for f in cv["va_ce"]])
            trr = _mean([f[-1] for f in cv["tr_ce_ref"]])
            var = _mean([f[-1] for f in cv["va_ce_ref"]])
            W(f"  {k:<18}{tr:>14.4f}{va:>12.4f}{va - tr:>+10.4f}"
              f"{trr:>10.4f}{var:>9.4f}{var - trr:>+9.4f}")
        k0 = f"{scopes[0]}_tau0.5" if f"{scopes[0]}_tau0.5" in curves else list(curves.keys())[0]
        cv = curves[k0]
        W("")
        W(f"  逐 epoch 曲线（{k0}；每折一条，τ = 训练 τ）")
        eps = cv["ep"][0]
        W(f"  {'epoch':>6}" + "".join(f"{'f' + str(i) + ' train/val':>20}"
                                      for i in range(len(cv["tr_ce"]))))
        for j, ep in enumerate(eps):
            row = f"  {ep:>6}"
            for i in range(len(cv["tr_ce"])):
                row += f"{cv['tr_ce'][i][j]:>10.4f}/{cv['va_ce'][i][j]:<9.4f}"
            if ep in (1, 5, 10, 20, 30, 40, 50, 60, 80, 100, eps[-1]):
                W(row)
        gap = [cv["va_ce_ref"][i][-1] - cv["tr_ce_ref"][i][-1] for i in range(len(cv["tr_ce"]))]
        W(f"  ⇒ 末轮 ref(val − train) 逐折 = {[round(g, 3) for g in gap]}（正 = val 更差 = 过拟合方向）")

    # ── 判据 ──
    W("")
    W("== 7 判据（预注册：捕获率 ≥ incumbent + 0.15 **且** Δρ 的 95% CI 下限 > 0 ⇒ 进下一步） ==")
    verdicts: dict = {}
    for key in results:
        for tag, mk in (("12 格", "m12"), ("8 随机格", "m8")):
            base = m_inc if mk == "m12" else m_inc_r8
            b_cap = boots[f"{key}|{tag}|cap"]
            b_rho = boots[f"{key}|{tag}|rho"]
            d_cap = _med(met[key][mk]["cap"] - base["cap"])
            d_cap_mean = _mean(met[key][mk]["cap"] - base["cap"])
            ok_cap = (d_cap_mean >= 0.15) or (d_cap >= 0.15)
            ok_rho = b_rho["ci"][0] > 0
            verdicts[f"{key}|{tag}"] = dict(d_cap_mean=d_cap_mean, d_cap_med=d_cap,
                                           d_rho=b_rho["d_mean"], rho_ci=b_rho["ci"],
                                           cap_ci=b_cap["ci"], ok_cap=bool(ok_cap), ok_rho=bool(ok_rho),
                                           pass_=bool(ok_cap and ok_rho))
            W(f"  {key:<18}{tag:<10} Δ捕获率(均值)={d_cap_mean:+.3f} (中位 {d_cap:+.3f}) "
              f"CI[{b_cap['ci'][0]:+.3f},{b_cap['ci'][1]:+.3f}] "
              f"{'✅' if ok_cap else '❌'} | Δρ={b_rho['d_mean']:+.3f} "
              f"CI[{b_rho['ci'][0]:+.3f},{b_rho['ci'][1]:+.3f}] {'✅' if ok_rho else '❌'} "
              f"⇒ {'**进下一步**' if (ok_cap and ok_rho) else '不过'}")
    best_key = max(results, key=lambda k: _med(met[k]["m12"]["cap"]))
    W("")
    W(f"  （信息性）OOF 捕获率中位最高的配置 = {best_key}（{_med(met[best_key]['m12']['cap']):+.3f}）；"
      f"注意「拿 holdout 挑配置」会乐观，主口径仍是 {scopes[0]}/τ=0.5")

    # ── 天花板对照 ──
    W("")
    W("== 8 「吃掉天花板多少」 ==")
    ce64 = [r for r in ceil_rows if r["k_sel"] == 64]
    ce64 = ce64[0] if ce64 else None
    for key in results:
        cap_net = _med(met[key]["m12"]["cap"])
        cap_inc = _med(m_inc["cap"])
        W(f"  {key:<18} 捕获率(中位) net={cap_net:+.3f} vs incumbent={cap_inc:+.3f} "
          f"vs K=64 天花板={ce64['cap_med'] if ce64 else float('nan'):+.3f} "
          f"⇒ net 吃到的比例 = {cap_net / ce64['cap_med'] * 100 if ce64 and ce64['cap_med'] > 0 else float('nan'):.0f}%；"
          f"incumbent 吃到 {cap_inc / ce64['cap_med'] * 100 if ce64 and ce64['cap_med'] > 0 else float('nan'):.0f}%")

    # ── 是否值得存 ckpt（用主口径：scopes[0] × τ=0.5 × 12 格） ──
    primary_key = f"{cfg_name(scopes[0])}_tau0.5" + SFX
    saved = ""
    if args.save and primary_key in results:
        v = verdicts[f"{primary_key}|12 格"]
        if bool(v["pass_"] or args.save_always):
            # 用**全量**训练（不用折）再存一次（部署口径）
            tau = 0.5
            lr = args.lr_head if scopes[0] == "head" else args.lr_full
            ep = args.epochs_head if scopes[0] == "head" else args.epochs_full
            pm = deepcopy(pm0)
            sc = make_scorer(scopes[0], pm)
            rng = np.random.default_rng(args.seed)
            run_epochs(sc, np.arange(N), np.arange(0), Zlab, valid, tau, ep, lr,
                       args.batch_size, rng, dev, curves=False, tag="full-data",
                       beta1=args.beta1, beta2=args.beta2,
                       lr_trunk=(args.lr_trunk if scopes[0] != 'head' else None),
                       weight_decay=args.weight_decay, cosine=args.cosine)
            sc.write_back()
            pm.to("cpu")
            same_c = all(torch.equal(base_class[k], v2.cpu()) for k, v2 in cm.state_dict().items())
            same_v = all(torch.equal(base_value[k], v2.cpu()) for k, v2 in vm.state_dict().items())
            pos_diff = [k for k, v2 in pm.state_dict().items() if not torch.equal(base_pos[k], v2.cpu())]
            W("")
            W(f"== 9 存 ckpt（主口径 {primary_key} 过判据，全量 {N} dp 重训后写出） ==")
            W(f"  单变量检查：class_state 逐位相同={same_c}；value_state 逐位相同={same_v}；"
              f"pos_state 变了的张量 {len(pos_diff)} 个 {pos_diff[:4]}")
            src_meta = {k: v for k, v in torch.load(args.ckpt, map_location="cpu",
                                                   weights_only=False).items()
                        if not k.endswith("_state") and k != "completed_batches"}
            save_three_net(args.save, cm, pm, vm, {
                **src_meta,          # 保留起点 ckpt 的非权重元数据（vprior_* 等血统信息）
                "num_heads": 3, "src_ckpt": args.ckpt,
                "posrng_data": str(data_path), "posrng_label": f"Δhp_us@{args.label_h}",
                "posrng_tau": tau, "posrng_tpos": 1.0, "posrng_epochs": ep,
                "posrng_scope": scopes[0], "posrng_lr": lr,
                "posrng_plan": "docs/plan_posnet_rng_train_20261115.md",
            })
            saved = str(args.save)
            W(f"  ⇒ {saved}")
        else:
            W("")
            W(f"== 9 不存 ckpt：主口径 {primary_key} 未过判据（见 §7） ==")

    # ── 小 CNN（E 臂）单文件落盘：架构与 pos_state 不同 ⇒ 不能塞进三网 ckpt ──
    saved_small = ""
    if args.save_small and "scratch_tau0.5" + SFX in results:
        import torch as _t
        tau, ep = 0.5, args.epochs_scratch
        gch = 0 if geo_t is None else int(geo_t.shape[1])
        net = make_small_posnet(in_ch=28, ch=args.small_ch, n_conv=args.small_conv,
                                geo_ch=gch, dropout=args.small_dropout).to(dev)
        sc = Scorer("scratch", net, None, board_t, stats_t, cls_t, cell_t, dev, geo=geo_t)
        run_epochs(sc, np.arange(N), np.arange(0), Zlab, valid, tau, ep, args.lr_scratch,
                   args.batch_size, np.random.default_rng(args.seed), dev, curves=False,
                   tag="small-full-data", verbose=0, beta1=args.beta1, beta2=args.beta2,
                   weight_decay=args.weight_decay, cosine=args.cosine)
        key_oof = "scratch_tau0.5" + SFX
        a_oof = agg_metrics(dp_metrics(results[key_oof], A, valid, r8_mask=R8))
        _t.save({
            "small_net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "arch": dict(in_ch=28, ch=args.small_ch, n_conv=args.small_conv, geo_ch=gch,
                         dropout=args.small_dropout),
            "geo_spec": "build_geo_v2（12 通道；见 code/my_ai/az_intent/train_pos_rng.py）"
                        if (geo_t is not None and args.geo_ver == 2) else
                        ("build_geo（8 通道 v1）" if geo_t is not None else "无"),
            "meta": dict(posrng_data=str(data_path), label=f"Δhp_us@{args.label_h}",
                         tau=tau, epochs=ep, lr=args.lr_scratch, wd=args.weight_decay,
                         beta2=args.beta2, cosine=bool(args.cosine), train_dp=int(N),
                         oof_cap_med=_med(met[key_oof]["m12"]["cap"]),
                         oof_rho_med=_med(met[key_oof]["m12"]["rho"]),
                         plan="docs/plan_posnet_rng_train_20261115.md"),
        }, args.save_small)
        saved_small = str(args.save_small)
        W("")
        W(f"== 9b 小 CNN（E 臂）落盘（全量 {N} dp 重训） ==")
        W(f"  架构 {args.small_conv} 层 × {args.small_ch} ch + geo{gch}；参数 "
          f"{sum(p.numel() for p in net.parameters())}；OOF 捕获率中位 {a_oof['cap']['med']:+.3f} / ρ {a_oof['rho']['med']:+.3f}")
        W(f"  ⚠️ 架构与 `pos_state` 不同 ⇒ **搜索侧需要 geo wrapper 才能用**（见文档 §15）")
        W(f"  ⇒ {saved_small}")

    # ── 落盘（报告含 §9，所以放最后） ──
    W("")
    W(f"[out] report={out}.report.txt   json={out}.json   oof={oof_path}   "
      f"ckpt={saved or '（未存）'}   总 {time.time() - t0:.1f}s")
    rep = "\n".join(L)
    Path(str(out) + ".report.txt").write_text(rep + "\n", encoding="utf-8")
    payload = dict(
        data=str(data_path), n_dp=int(N), n_games=int(len(set(seeds.tolist()))),
        label=dict(h=args.label_h, w=args.label_w), ckpt=args.ckpt,
        folds=[[int(x) for x in f] for f in folds], taus=taus, scopes=scopes,
        selfcheck=chi2, incumbent=dict(a12=a_inc, a8=a_inc_r8),
        table={k: dict(a12=v["a12"], a8=v["a8"]) for k, v in agg_tab.items()},
        paired=boots, verdicts=verdicts, ceiling=dict(rows=ceil_rows, meta=ceil_meta),
        curves=curves, nested=nest_info, insample=insample, saved_ckpt=saved, diag=diags,
        saved_small=saved_small,
        secs=round(time.time() - t0, 1),
    )
    Path(str(out) + ".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float),
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
