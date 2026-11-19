"""PPO v3 · **M14d —— 独立骨干的 critic（`--critic vsep`）**。

## 为什么需要它（M14 的实测把"共享骨干"判了）

M14 的三臂对照先跑了 **臂C**（`--critic vsmall`：value head 挂在**策略的同一份特征**
`emb(32) ⊕ stats(42)` 上）⇒ 训练侧出现一个结构性现象：

| 读数 | 臂C（共享） | 对照（无 critic） |
|---|---|---|
| `vf_grad_ratio`（价值项/策略项在**共享骨干**上的梯度范数比） | iter0–5 ≈ 0.5–2，**iter10+ 均值 18、最大 57** | — |
| `grad_norm`（`clip_grad_norm_` 返回的**裁剪前**范数，均值） | **1.27** | 0.73 |
| 被裁剪（> `max_grad_norm=0.5`）的 minibatch 占比 | **100%** | 100%（但幅度小得多） |

原因：PPO 收敛后 surrogate 梯度自己会变小（`loss_pi` 从 −4.4e-4 到 ~1e-4），而价值梯度只随
"V 离目标多远"变化 ⇒ **共享骨干的更新方向在中后期主要由价值项决定**（约 18/19 来自价值项）。
`--ret-norm` 只把价值项的**量级**压小了（loss_v 23 → 0.45），压不住这个比值（分母也在缩）。

⇒ 结论：**只要 V 与 π 共享骨干，"加 critic"就永远同时是"改骨干"**，这让"critic 能不能替代 γ<1
的降方差作用"这个假设**无法被干净地检验**。本模块给的就是干净版本：

```
策略（不变）：conv(28→32,3×3)×6 → GAP → emb(32) ⊕ stats(42) → Linear(24)          ≈ 56,136
critic vsep：conv(28→32,3×3)×3 → GAP → emb_v(32) ⊕ stats(42) → 64 → ReLU → 1       ≈ 31,457
```

* **两套参数完全不相交** ⇒ 价值梯度**结构上**到不了策略骨干（`vf_grad_ratio` 定义成 **0.0**，
  因为"共享参数集合"是空的；这会在日志里注明口径）；
* **零 BN/LayerNorm**（与 `arch=small` 一致，P1 从架构上不出现）；`count_bn(vsep) == 0` 是硬断言；
* **rollout 不需要 V**（`update` 前统一算一次）⇒ rollout 速度不变；代价是 update 多一次
  "CNN 前向 + 反向"，实测 iter 从 ~48 s 涨到 ~60–65 s（见文档 §6）；
* 结构照抄 `ppo_v3_arch.SmallPolicyNet` 的风格，但**故意不 import / 不改它**（M13 的 buffer 线
  依赖 `arch=small` 的默认结构，别在两处同时改）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

#: `--vch` / `--vconv` 的默认值（独立 critic 的小 CNN）
VSEP_DEFAULTS: dict[str, int] = {"ch": 32, "n_conv": 3}
#: value head 的隐藏宽度（`emb_v ⊕ stats → 64 → ReLU → 1`）
VSEP_HIDDEN = 64


class SmallValueNet(nn.Module):
    """独立的小 CNN + value head：`(board, stats) → V(s)`，**零 BN**。

    * `board (B,28,19,19)` → `n_conv` 层 `conv(3×3, pad1)+ReLU` → GAP ⇒ `emb_v(ch)`；
    * `emb_v(ch) ⊕ stats(S)`（**原样拼**，与策略头同一约定）→ `Linear(→64)+ReLU+Linear(→1)`；
    * 默认 `ch=32, n_conv=3, S=42` ⇒ 参数 = 8,096 + 2×9,248 + (74·64+64) + (64+1) = **31,457**；
    * 初始化：卷积用 PyTorch 默认（fan-in Kaiming-uniform），输出层 `N(0,0.01)+0` ⇒ **V 起步 ≈ 0**。
    """

    LATENT_DIM = 32
    STATS_DIM = 42

    def __init__(self, stats_dim: int = 42, ch: int = 32, n_conv: int = 3,
                 hidden: int = VSEP_HIDDEN, seed: int = 0):
        super().__init__()
        self.STATS_DIM, self.LATENT_DIM = int(stats_dim), int(ch)
        self.ch, self.n_conv, self.hidden = int(ch), int(n_conv), int(hidden)
        layers: list[nn.Module] = [nn.Conv2d(28, self.ch, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(max(0, self.n_conv - 1)):
            layers += [nn.Conv2d(self.ch, self.ch, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(self.ch + self.STATS_DIM, self.hidden),
                                  nn.ReLU(inplace=True),
                                  nn.Linear(self.hidden, 1))
        g = torch.Generator().manual_seed(int(seed) + 104729)     # 与策略/value-head 的 generator 错开
        with torch.no_grad():
            self.head[0].weight.normal_(0.0, 0.1, generator=g)
            self.head[0].bias.zero_()
            self.head[2].weight.normal_(0.0, 0.01, generator=g)
            self.head[2].bias.zero_()

    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """`(B,28,19,19) + (B,S) → (B, ch+S)`（GAP 后与原样 stats 拼）。"""
        x = self.body(board)
        return torch.cat([x.mean(dim=[2, 3]), stats], dim=-1)

    def forward(self, board: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_parts(board, stats)).squeeze(-1)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def kwargs(self) -> dict[str, int]:
        return {"stats_dim": int(self.STATS_DIM), "ch": int(self.ch),
                "n_conv": int(self.n_conv), "hidden": int(self.hidden)}


def make_value_net(stats_dim: int = 42, ch: int | None = None, n_conv: int | None = None,
                   hidden: int = VSEP_HIDDEN, seed: int = 0) -> SmallValueNet:
    """工厂（`ch`/`n_conv` 缺省见 `VSEP_DEFAULTS`）。"""
    kw = dict(VSEP_DEFAULTS)
    if ch is not None:
        kw["ch"] = int(ch)
    if n_conv is not None:
        kw["n_conv"] = int(n_conv)
    return SmallValueNet(stats_dim=int(stats_dim), hidden=int(hidden), seed=int(seed), **kw)


def vsep_kwargs(net: "SmallValueNet | None") -> dict[str, int]:
    """从实例反推构造参数（写进 `spec`，供 worker / 评测端重建）。"""
    if net is None:
        return {"ch": int(VSEP_DEFAULTS["ch"]), "n_conv": int(VSEP_DEFAULTS["n_conv"]),
                "hidden": int(VSEP_HIDDEN)}
    return {"ch": int(net.ch), "n_conv": int(net.n_conv), "hidden": int(net.hidden)}
