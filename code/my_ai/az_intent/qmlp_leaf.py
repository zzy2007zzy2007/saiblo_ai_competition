"""叶子值接入用的小 MLP Q 网：**stats42 + action24 → Q**（不含 board CNN；训练与部署共用同一个类）。

## 为什么单独一个模块
* 训练脚本 `train_qmlp_leaf.py` 与搜索接入 `sparse_ucb.py` **必须是同一个网络定义**，
  否则「训练出来的 ckpt 加载进搜索」这件事没法保证逐位一致（上一格 62efa188 的教训是：
  任何一处口径不一致都会让读数没法解释）。所以这里放唯一的 `QMlpLeafNet`，
  两边都 `from my_ai.az_intent.qmlp_leaf import QMlpLeafNet, load_qmlp_net`。
* z-score 的 `mean/std` 是 **注册 buffer**（跟 `state_dict` 一起存），
  ⇒ 部署侧不需要知道"训练时怎么标准化的"，模型自己带着。

## 结构
```
输入 x = [ (stats42 − mean) / std , action24 ]            # 66 维
net = Linear(66,128) → ReLU → Linear(128,128) → ReLU → Linear(128,1)
```
≈ 25k 参数（`66*128 + 128*128 + 128 ≈ 25k`）。与 `ActionOnlyQ`（24→64→128→1）同风格，
只多一条 stats 输入；**没有 conv** ⇒ 单次前向 ≪ board CNN（`posnet_A_k5_m32`）。

## 动作编码
`action24` 直接用 `qnet_action.encode_ops`（24 维多重集；空 bundle = HOLD(23) onehot）。
⚠️ 这里的 HOLD 常量与 24 类动作空间一致（`HOLD = 23`），不是 `OperationType` 的号。

## 标签 / 量纲
标签 = **搜索 Q**（dump `cands[].leaf_mean` = 根 `W/N`，见 `docs/search_q_distill_20261114.md` §2），
数值范围 ±1（值网 tanh 后）。路径和 `/ 叶子值` 的量纲一致（都是值网单位），
所以 `leaf_v += λ × Σ Q` 里的 λ 是**无量纲**的。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

N_CLASS = 24          # 24 类动作空间（0-15 塔型 / 16 降级 / 17 闪电 / 18-20 超武 / 21-22 基地 / 23 HOLD）
STATS_DIM = 42        # SDK `encode_stats` 的基础宽度（fireable 的 24 维是**追加**在后面）
HOLD = 23
IN_DIM = STATS_DIM + N_CLASS     # 66
DEFAULT_HIDDEN = 128
Z_CLIP = 10.0         # z-score 后裁剪（防止中局极端 stats 把 ReLU 打爆；训练/部署同一口径）

__all__ = ["DEFAULT_HIDDEN", "HOLD", "IN_DIM", "N_CLASS", "QMlpLeafNet", "STATS_DIM",
           "action_vec", "load_qmlp_net"]


def action_vec(ops) -> np.ndarray:
    """bundle（op 三元组列表 / `Operation` 列表 / 空=HOLD）→ (24,) float32 多重集。"""
    from my_ai.az_intent.qnet_action import encode_ops
    if not ops:
        return encode_ops([])
    plain = []
    for op in ops:
        if isinstance(op, (list, tuple)):
            plain.append([int(op[0]), int(op[1]), int(op[2])])
        else:                                   # SDK `Operation` 对象
            plain.append([int(op.op_type), int(op.arg0), int(op.arg1)])
    return encode_ops(plain)


class QMlpLeafNet(nn.Module):
    """`[zstats42, action24] → 128 → 128 → 1`。`forward(stats, act)` 都吃 float32 (B,·)。"""

    def __init__(self, stats_dim: int = STATS_DIM, action_dim: int = N_CLASS,
                 hidden: int = DEFAULT_HIDDEN):
        super().__init__()
        self.stats_dim = int(stats_dim)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        d_in = self.stats_dim + self.action_dim
        self.net = nn.Sequential(
            nn.Linear(d_in, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )
        # z-score 参数（训练时写入；未训练过的实例是恒等变换）
        self.register_buffer("stats_mean", torch.zeros(self.stats_dim))
        self.register_buffer("stats_std", torch.ones(self.stats_dim))
        self.register_buffer("z_clip", torch.tensor(float(Z_CLIP)))

    def forward(self, stats: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        z = (stats[:, : self.stats_dim] - self.stats_mean) / self.stats_std
        z = torch.clamp(z, -float(self.z_clip), float(self.z_clip))
        return self.net(torch.cat([z, act[:, : self.action_dim]], dim=1)).squeeze(-1)

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    # ── 部署用单样本接口（`sparse_ucb` 的每个动作节点调一次）───────────────────
    @torch.no_grad()
    def q_one(self, stats42: np.ndarray, ops) -> float:
        """**一条** (stats42, bundle) → float。故意不做 batch（树里一次只展开一条边）。"""
        s = torch.from_numpy(np.array(stats42[: self.stats_dim], dtype=np.float32, copy=True))
        a = torch.from_numpy(np.array(action_vec(ops), dtype=np.float32, copy=True))
        return float(self(s.unsqueeze(0), a.unsqueeze(0))[0])

    def set_norm(self, mean, std) -> "QMlpLeafNet":
        self.stats_mean.copy_(torch.as_tensor(np.asarray(mean, dtype=np.float32)))
        self.stats_std.copy_(torch.as_tensor(np.asarray(std, dtype=np.float32)))
        return self


_QMLP_CACHE: dict[str, QMlpLeafNet] = {}


def load_qmlp_net(path: str, device: str = "cpu") -> QMlpLeafNet:
    """ckpt（`{"state_dict", "stats_dim", "action_dim", "hidden", ...}`）→ eval 的网（按路径缓存）。"""
    p = Path(path)
    p = p if p.is_absolute() else (_REPO / p)
    if not p.exists():
        raise FileNotFoundError(f"AZAI_QMLP_CKPT 指向的文件不存在: {p}")
    key = str(p.resolve())
    m = _QMLP_CACHE.get(key)
    if m is not None:
        return m
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    m = QMlpLeafNet(int(ck.get("stats_dim", STATS_DIM)) if isinstance(ck, dict) else STATS_DIM,
                    int(ck.get("action_dim", N_CLASS)) if isinstance(ck, dict) else N_CLASS,
                    int(ck.get("hidden", DEFAULT_HIDDEN)) if isinstance(ck, dict) else DEFAULT_HIDDEN)
    m.load_state_dict(sd)
    m.to(device).eval()
    for prm in m.parameters():
        prm.requires_grad = False
    _QMLP_CACHE[key] = m
    return m
