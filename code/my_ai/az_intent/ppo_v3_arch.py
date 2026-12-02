"""PPO v3 · **M2c 小参数量 CNN（arch="small"）** —— 从零训的策略骨干，**零 BatchNorm**。

## 为什么加这个架构（用户决定，数据支撑）

位置网上的实测（`docs/plan_posnet_retrain_20261115.md` / `train_pos_rng.py`）：**冻结骨干 + 只训头
0.148 / 解冻全量 0.061-0.173（过拟合）/ 从零小 CNN 0.364（最好）**。而 M2a 的 `arch="bb"` 正是
"冻结 4.5M 骨干 + 只训 3,096 参数的头" ⇒ 表达力被锁死。

**附带的关键好处：小 CNN 可以完全不用 BN** ⇒ M1 的 **P1**（BN 在 rollout 单样本 / update 2048 样本
两套统计量 ⇒ `logp_old` 对不上、`ratio` 从第一秒就错）**从架构上消失**，不再依赖"永远 eval + 冻结 BN"
这种纪律（纪律仍保留，但不再是正确性的唯一防线）。

## 结构（照 `train_pos_rng.make_small_posnet` 的风格）

```
conv(28→32,3×3,pad1)+ReLU → 5×(conv(32→32,3×3,pad1)+ReLU) → Dropout2d(p)
→ 全局平均池化 → emb(32) ⊕ stats(42) → Linear(74→24) → 24 logits
```

* **零 BatchNorm**（也没有 LayerNorm/GroupNorm）：`sum(isinstance(m, BatchNorm*)) == 0`（T17 断言）；
* `Dropout2d` 只在 `train()` 模式生效（`eval()` 自动关）—— 但**管线永远 eval**（D-M2-4b），
  所以 rollout 与 update 用的是同一个确定性函数；
* 参数约 **56k**（conv1 8,096 + 5×9,248 + head 1,800 = 56,136），**全部可训练**；
* `stats` 原样拼进来（不做 MLP）：`head_stats=False` 时头只吃 `emb(32)`（Linear 32→24），照常工作。

## M9（2026-11-18）：`--head-mlp 64` 的**零初始化残差 MLP 头**

骨干只看 board、`stats` 只在头里**线性**拼进来 ⇒ `board × stats` 的任何**乘性交互**结构上不存在
（"金币够 **且** 敌蚁靠近时才建塔"表达不出来）。M9 在头里加一条**零初始化**的残差支路：

```
x = [emb(32) ⊕ stats(42)]                                    # 74
logits = (W_lin·x + b_lin) + W2·ReLU(W1·x + b1) + b2          # W2 = 0, b2 = 0
```

`W2/b2` 零初始化 ⇒ **支路输出恒为 0.0** ⇒ `head_mlp=64` 与 `head_mlp=0` 的 logits **逐位相同**
（T20 断言 `max|Δ| == 0.0`）；参数：头 1,800 → 8,160（+6,360），总 56,136 → **62,496**。
本模块的 `ResidualHeadMLP` 就是这条支路；`Policy`（`ppo_v3.py`）负责把 `class_head` 与它相加。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

#: 合法架构名（`--arch`）：`bb` = 冻结的大骨干（M2a 现状）；`small` = 本文的小 CNN
ARCHS = ("bb", "small", "hybrid")
SMALL_DEFAULTS = {"ch": 32, "n_conv": 6, "dropout": 0.1}


class SmallPolicyNet(nn.Module):
    """小 CNN 骨干：`encode_parts(board, stats) -> (emb(ch), stats)`（stats 原样透传）。

    对外接口与 `AntWarNetwork` 在 `Policy` 里用到的部分一致（`encode_parts` + `LATENT_DIM`），
    所以 `Policy.forward` / `class_head` / `RolloutBuffer` 那一套**完全不用改**。
    """

    LATENT_DIM = 32          # `Policy.hidden` 用它（= GAP 后的通道数），`policy_spec` 也读它
    STATS_DIM = 42

    def __init__(self, stats_dim: int = 42, ch: int = 32, n_conv: int = 6,
                 dropout: float = 0.1):
        super().__init__()
        self.STATS_DIM, self.LATENT_DIM = int(stats_dim), int(ch)
        self.ch, self.n_conv, self.dropout_p = int(ch), int(n_conv), float(dropout)
        layers: list[nn.Module] = [nn.Conv2d(28, ch, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(max(0, int(n_conv) - 1)):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()

    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):
        """`(B,28,19,19) → (B,ch)`（GAP 池化）；`stats` 原样返回（头去拼）。"""
        x = self.body(board)                  # (B, ch, 19, 19)
        x = self.drop(x)                      # 仅 train() 模式生效
        emb = x.mean(dim=[2, 3])              # 全局平均池化 ⇒ (B, ch)
        return emb, stats

    def forward(self, board: torch.Tensor, stats: torch.Tensor):   # 便于单测直接调
        return self.encode_parts(board, stats)


def make_small_net(stats_dim: int = 42, ch: int | None = None, n_conv: int | None = None,
                   dropout: float | None = None) -> SmallPolicyNet:
    """工厂（缺省值见 `SMALL_DEFAULTS`）。"""
    kw: dict[str, Any] = dict(SMALL_DEFAULTS)
    if ch is not None:
        kw["ch"] = ch
    if n_conv is not None:
        kw["n_conv"] = n_conv
    if dropout is not None:
        kw["dropout"] = dropout
    return SmallPolicyNet(stats_dim=int(stats_dim), **kw)


def small_kwargs(net: "SmallPolicyNet | None") -> dict[str, Any]:
    """从网络实例反推构造参数（写进 `spec`，供 worker / ckpt 重建）。"""
    if net is None:
        return dict(SMALL_DEFAULTS)
    return {"ch": int(getattr(net, "ch", SMALL_DEFAULTS["ch"])),
            "n_conv": int(getattr(net, "n_conv", SMALL_DEFAULTS["n_conv"])),
            "dropout": float(getattr(net, "dropout_p", SMALL_DEFAULTS["dropout"])),
            "stats_dim": int(getattr(net, "STATS_DIM", 42))}


def count_bn(net: nn.Module) -> int:
    """BatchNorm 类模块数（T17 断言必须 == 0；也用于日志）。"""
    kinds = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    return sum(1 for m in net.modules() if isinstance(m, kinds))


# ─── M9：**零初始化残差 MLP 头**（`--head-mlp {0,64}`） ─────────────────────
#: `--head-mlp` 的合法取值：`0` = 原线性头（**默认**，向后兼容）；`64` = 残差 MLP 支路（隐藏 64）
HEAD_MLP_CHOICES = (0, 64)
HEAD_MLP_DEFAULT = 0


class ResidualHeadMLP(nn.Module):
    """残差 MLP 支路：`x(D) → Linear(D→H) → ReLU → Linear(H→M)`，**输出层（W2/b2）零初始化**。

    ## 为什么必须"零初始化输出层"（M9 的核心约束）

    ```
    logits = (W_lin·x + b_lin) + [W2 · ReLU(W1·x + b1) + b2]        W2 = 0, b2 = 0
           =  W_lin·x + b_lin                                        ← 与 head_mlp=0 **逐位相同**
    ```

    * `W2 = 0` ⇒ 支路输出是**精确的 `0.0`**（`0·h = 0`、`Σ0 = 0`、`+0 = 0`），不是"随机小量"；
    * ⇒ `head_mlp=64` 的策略**行为**与 `head_mlp=0` **完全一致** ⇒ 从线性 ckpt **原地升级**时
      `ratio@epoch0` 仍是 `1`（不引入任何分布漂移），"升级"这个动作本身**不可观测**；
    * ⇒ `∂L/∂W1 ∝ W2 = 0`、`∂L/∂b1 ∝ W2 = 0`：**第一步 W1/b1 的梯度恰为 0**（Adam 也不动它们），
      第一步只训 `W2/b2`；第二步起 `W2 ≠ 0` ⇒ W1/b1 才开始学。这是"零初始化残差"的**标准代价**
      （延迟一步），换来的是**升级不破坏策略**（M9 的全部价值都在这条上）。
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64):
        super().__init__()
        self.in_dim, self.out_dim, self.hidden = int(in_dim), int(out_dim), int(hidden)
        if self.hidden <= 0:
            raise ValueError(f"残差头的 hidden 必须 > 0，收到 {hidden!r}")
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(self.hidden, self.out_dim)
        with torch.no_grad():          # ← **唯一的初始化要求**：输出层全零（⇒ 支路输出恒 0.0）
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def make_residual_head(in_dim: int, out_dim: int, hidden: int = 64) -> ResidualHeadMLP:
    """工厂（`Policy` / `build_policy` 共用；**零初始化输出层**）。"""
    return ResidualHeadMLP(in_dim, out_dim, hidden)
