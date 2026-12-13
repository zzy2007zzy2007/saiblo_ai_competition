"""PPO v3 · M0 —— 训练器（aux reward + mask 后 logπ + MC-PPO + 日志）；位置层已拆到 `ppo_v3_pos.py`。

设计 `docs/ppo_design_20261117.md`（§3.3.1 关意图解码、§3.3.2 分层定位、§3.5 方案 B 24 类、§5.4 aux）；
交付说明/实测 `docs/ppo_v3_m0_20261118.md`。**只做"吃 buffer"的一半**（不跑对弈；M1 写 `collect_game_policy`）。

模块边界（第 3 版拆分，行为逐位不变）：
* `ppo_v3_pos.py` = **位置层 + 可用动作集 + rollout 单步守卫**（M1 的采集器 import 它；
  里面还有**引擎正确性红线** `assert_cpp_engine`）；
* 本文件 = aux reward、`masked_log_softmax`、`Policy`、`RolloutBuffer`、`compute_returns`、`PPOTrainer`、CLI。

与老管线（`code/my_ai/ppo_train.py`，**未修改**）的三条结构性差异：
* **B1（致命）**：`logp_old` 是 buffer 的**一列**（rollout 时算好、与下标绑定）；update 里唯一
  的下标来源是 `perm`/`mb` ⇒ `board[mb]` 与 `logp_old[mb]` 同源 ⇒ epoch0 的 ratio 恒 1；
* **B2（重）**：`masked_log_softmax()` 是**唯一** logπ 入口，mask 在 softmax **之前**；
* **B3（重）**：单动作/回合；动作集 = "类合法 ∧ 直接子类型存在 ∧ `can_apply` 通过"（24 槽位 ↔ op
  一一对应），且 `ppo_v3_pos.step_decision` 在**生产代码**里守着"采样到的类必须能解码"。

aux reward（§5.4，**默认开启**）：`aux_t = λ·(Q(s_t,a_t) − mean_{合法类} Q)`，进 `r` 而不是 V-shaping。
⚠️ **aux 破坏 G 的座位反对称** ⇒ 座位诊断在**环境回报** `g_env` 上算（训练用含 aux 的 `g_eff`）；
两个口径的分座位均值都记进日志：`adv_mean_seat{0,1}` = 环境（默认口径，核对 diff 符号约定）、
`adv_mean_seat{0,1}_eff` = 含 aux。**若 eff 两者同号且 |差| 大 ⇒ 才退化到"按座位归一化"**。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import (       # noqa: E402 —— 位置层/可用集（M1 采集器共用）
    BASE_UPGRADE_CLASSES, BUILD_CLS, CLASSES_ENV, CLASS_SHORT, CONSERVATIVE_MACRO_CLASSES,
    DEFAULT_MACRO_CLASSES, DOWNGRADE_CLS, HOLD_CLS, MACRO_ENV, NUM_CLASSES, POS_RERANK_ENV,
    POS_SOURCE_ENV, SUPER_WEAPON_CLASSES, TUPGRADE_CLASSES, DecodeMismatchError,
    allowed_classes, assert_cpp_engine, available_classes, class_semantics, decode_action,
    direct_child_class, direct_child_types, dp_snapshot, engine_tag, macro_action_list,
    macro_classes, pos_rerank, pos_source, rule_position, step_decision, tower_type_to_class)

from my_ai.az_intent.ppo_v3_arch import (      # noqa: E402 —— **M9**：零初始化残差 MLP 头
    HEAD_MLP_CHOICES, HEAD_MLP_DEFAULT, make_residual_head)

# ─── 常量 ───────────────────────────────────────────────────────────────────
AUX_ENV = "AZAI_PPO_V3_AUX_LAMBDA"
AUX_LAMBDA_DEFAULT = 0.1
AUX_CKPT = _REPO_ROOT / "checkpoints" / "qmlp_leaf_stats42_search.pt"
DEFAULT_CKPT = _REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"
BOARD_SHAPE = (28, 19, 19)
#: **M13** ②：board 的 buffer 存储 dtype（**只影响存储**，算的时候永远是 fp32）
BOARD_DTYPES: tuple[str, ...] = ("fp32", "fp16")
BOARD_NP_DTYPE = {"fp32": np.float32, "fp16": np.float16}
BOARD_TORCH_DTYPE = {"fp32": torch.float32, "fp16": torch.float16}
REQUIRED_LOG_FIELDS: tuple[str, ...] = (   # `update()` 必须返回的字段（dry-run 逐项核对）
    "ratio_p50", "ratio_p99", "ratio_dev_max", "clip_frac", "approx_kl", "entropy", "loss_pi",
    "grad_norm", "adv_mean", "adv_std", "adv_mean_seat0", "adv_mean_seat1", "adv_std_seat0",
    "adv_std_seat1", "adv_mean_seat0_eff", "adv_mean_seat1_eff", "n_seat0", "n_seat1",
    "seat_imbalance", "adv_mean_after_norm", "aux_lambda", "aux_abs_sum", "r_abs_sum",
    "aux_over_r", "head_stats", "engine", "n", "epochs", "n_minibatch", "applied",
    "board_dtype",
    # **M14**：critic / GAE（`critic=none` 时后四个恒为 None，字段仍存在 ⇒ 日志 schema 稳定）
    "critic", "gae_lam", "loss_v", "explained_var", "v_mean", "v_std",
    # **M14b**：回报归一化（`ret_norm=0` 时 `ret_std`/`sigma`/… 恒为 None，`sigma≡1`）
    "ret_norm", "ret_std", "sigma", "v_target_std", "loss_v_scaled", "vf_grad_ratio",
    "adv_mean_scaled", "adv_std_scaled", "vf_detach")

# ─── **M14**：critic（value head + GAE λ<1）的常量 ─────────────────────────
#: `--critic` 的合法取值：`none` = **默认，行为与 M13 完全一致**（`A_t = G_t`，无 b）；
#: `vsmall` = 在策略头的同一份特征上加一个 `head_in→64→ReLU→1` 的 value head（零 BN）；
#: `vsep` = **独立骨干**的小 CNN（`ppo_v3_value.SmallValueNet`，≈31.5k 参数、零 BN）
#: ⇒ 价值梯度**结构上**到不了策略骨干（M14 实测：共享版的 `vf_grad_ratio` 中后期 18×、`grad_norm` 1.27）。
CRITICS: tuple[str, ...] = ("none", "vsmall", "vsep")
CRITIC_DEFAULT = "none"
#: value head 的隐藏宽度（参数 74·64+64 + 64·1+1 = 4,865 @ arch=small、head_stats=True）
VALUE_HIDDEN = 64
#: `V` 前向的分块行数（60k 行 × 28×19×19 一次性进 8 GB 显存会紧；`no_grad` 下按块算最稳）
VALUE_CHUNK = 2048

def board_np_dtype(board_dtype: str = "fp32") -> np.dtype:
    """`"fp32"|"fp16"` ⇒ numpy dtype（**M13**；未知值直接 raise，不静默当 fp32）。"""
    key = str(board_dtype).lower()
    if key not in BOARD_NP_DTYPE:
        raise ValueError(f"board_dtype 只能是 {BOARD_DTYPES}，收到 {board_dtype!r}")
    return np.dtype(BOARD_NP_DTYPE[key])

def board_torch_dtype(board_dtype: str = "fp32") -> torch.dtype:
    """`"fp32"|"fp16"` ⇒ torch dtype（未知值直接 raise）。"""
    board_np_dtype(board_dtype)                      # 校验（未知值在这里 raise）
    return BOARD_TORCH_DTYPE[str(board_dtype).lower()]

def aux_lambda() -> float:
    """aux reward 的 λ（`AZAI_PPO_V3_AUX_LAMBDA`，默认 0.1；0 = 关）。"""
    raw = os.environ.get(AUX_ENV, "").strip()
    if not raw:
        return float(AUX_LAMBDA_DEFAULT)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{AUX_ENV}: 无法解析 {raw!r}（要浮点数）") from exc

# ─── 1. aux reward（§5.4：**默认开启**，决策内中心化；Q 只需要类号） ──────
class AuxReward:
    """`aux_t = λ·(Q(s_t,a_t) − mean_{合法类} Q(s_t,·))`。

    * Q = `checkpoints/qmlp_leaf_stats42_search.pt`（`QMlpLeafNet`：`[zstats42, action24] → 1`）；
    * **Q 只需要类号**：`qnet_action.encode_ops` 把 op 映射成 24 维多重集（BUILD→0、UPGRADE→目标塔型的
      类号、DOWNGRADE→16、超武→17-20、基地→21/22、空→23=HOLD）⇒ 类 c 的 Q = "c 位放 1 的 one-hot"
      （**不需要位置**）⇒ 中心化能对全部合法类算（≤24 次前向，批量后 ~1 ms/决策）；
    * ⚠️ **近似**：Q 在**部署语义**（`intent_decoding=False` 的"类"）上训练，v3 把类重定义为"直接子类型"
      ⇒ 语义略有偏移；**类 13 最明显**（PRODUCER 无位置网通道 ⇒ 13 回落，"BASIC→PRODUCER" 与
      "PRODUCER→PRODUCER_FAST" 共用类 13）⇒ **aux 在类 13 上是近似**；
    * 加载失败/不匹配 ⇒ `aux = 0` + **warning**（绝不静默崩）。
    """

    def __init__(self, ckpt: str | os.PathLike = AUX_CKPT, lam: float | None = None):
        self.lam = float(aux_lambda() if lam is None else lam)
        self.net = None
        try:
            from my_ai.az_intent.qmlp_leaf import load_qmlp_net

            self.net = load_qmlp_net(str(ckpt))
            self.note = f"Q = {Path(ckpt).name}"
        except Exception as exc:                       # noqa: BLE001 —— 任何失败都退化到 0
            self.note = (f"⚠️ aux=0：Q 网加载失败（{type(exc).__name__}: {exc}）")
            print(f"[ppo_v3][aux] {self.note}", file=sys.stderr, flush=True)

    @torch.no_grad()
    def q_classes(self, stats: torch.Tensor) -> torch.Tensor:
        """`(n,42) → (n,24)`：每个类各算一次 Q（类号 one-hot，不需要位置）。"""
        n = int(stats.shape[0])
        acts = torch.eye(NUM_CLASSES, dtype=torch.float32).repeat(n, 1)
        return self.net(stats.float().repeat_interleave(NUM_CLASSES, dim=0), acts).view(n, NUM_CLASSES)

def aux_for_buffer(reward: torch.Tensor, stats: torch.Tensor, avail_mask: torch.Tensor,
                   macro_id: torch.Tensor, lam: float | None = None,
                   aux: AuxReward | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """把 aux 加到 `reward` 上（**进 return，不是 V-shaping**），返回 `(r', 统计)`。

    中心化在**合法类集合内**做（`avail_mask` 就是"当时的合法类"）⇒ `Σ_{a∈legal}(Q−mean)=0`。
    ⚠️ aux **只改奖励**，绝不影响动作空间/位置（`ppo_v3_pos` 里没有 aux 的任何引用；T15 守着这条）。
    """
    lam_ = float(aux_lambda() if lam is None else lam)
    stats_d: dict[str, float] = {"aux_lambda": lam_, "aux_abs_sum": 0.0, "r_abs_sum": 0.0,
                                 "aux_over_r": 0.0}
    if lam_ == 0.0:
        return reward, stats_d
    aux = aux if aux is not None else AuxReward()
    if aux.net is None:                                # 加载失败 ⇒ 不加，但如实记账
        stats_d["r_abs_sum"] = float(reward.abs().sum())
        return reward, stats_d
    q = aux.q_classes(stats).double()                  # (n, 24)；float64 算中心化（Σ 残差 ~1e-15）
    m = avail_mask.double()
    mean_q = (q * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    a = lam_ * (q - mean_q.unsqueeze(1))
    picked = a.gather(1, macro_id.view(-1, 1).long()).squeeze(1)
    stats_d["aux_abs_sum"] = float(picked.abs().sum())
    stats_d["r_abs_sum"] = float(reward.abs().sum())
    stats_d["aux_over_r"] = stats_d["aux_abs_sum"] / max(stats_d["r_abs_sum"], 1e-9)
    return reward + picked, stats_d

# ─── 2. mask 后 logπ / 熵（B2 的正解） ─────────────────────────────────────
def masked_log_softmax(logits: torch.Tensor, avail_mask: torch.Tensor) -> torch.Tensor:
    """`masked_fill(~mask, -inf)` → `log_softmax`（**mask 在 softmax 之前**；全 mask 断崩）。"""
    logits = torch.as_tensor(logits)
    mask = torch.as_tensor(avail_mask).to(logits.device).bool()
    if mask.shape != logits.shape:
        raise ValueError(f"avail_mask {tuple(mask.shape)} 与 logits {tuple(logits.shape)} 不匹配")
    if not bool(mask.any(dim=-1).all()):
        raise AssertionError("有一行 avail_mask 全是 False（至少要有 HOLD）")
    return F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)

def masked_entropy(logp: torch.Tensor, avail_mask: torch.Tensor) -> torch.Tensor:
    mask = torch.as_tensor(avail_mask).to(logp.device).bool()
    s = torch.where(mask, logp, torch.zeros_like(logp))     # 非法项换 0，避免 0·(-inf)=NaN
    return torch.where(mask, -torch.exp(s) * s, torch.zeros_like(logp)).sum(dim=-1)

def logprobs_by_macro(policy: "Policy", board: torch.Tensor, stats: torch.Tensor,
                      avail_mask: torch.Tensor, macro_id: torch.Tensor,
                      class_bias: torch.Tensor | None = None,
                      *, entities: torch.Tensor | None = None,
                      future_board: torch.Tensor | None = None,
                      future_stats: torch.Tensor | None = None,
                      future_valid: torch.Tensor | None = None,
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """`logp = masked_log_softmax(logits [+ class_bias], mask)` ⇒ `(logp, logp[被选中的类])`。

    `class_bias`（**变体 B**，默认 None ⇒ 与改动前逐位相同）：`(n, M)` float32 的**逐 row 偏置**，
    由 `ppo_v3_collect.logit_bias_rows(冻结的 f, avail_mask, λ, scope)` 生成 —— rollout 里用的是
    **同一个函数、同一份 f** ⇒ `logp_old` 与这里的重算逐位一致（计划 §9.1）。
    """
    obs = {"board": board, "stats": stats}
    if entities is not None:
        obs["entities"] = entities
    if future_board is not None:
        obs.update(future_board=future_board, future_stats=future_stats, future_valid=future_valid)
    logits = policy(obs)
    if class_bias is not None:
        logits = logits + class_bias
    logp = masked_log_softmax(logits, avail_mask)
    return logp, logp.gather(1, macro_id.view(-1, 1).long()).squeeze(1)

# ─── 3. 网络（热启 class_state + 新初始化线性头） ───────────────────────────
class _TinyBackbone(nn.Module):
    """单测用的廉价编码器（不热启；只为把 buffer/PPO 数学跑快）。"""
    def __init__(self, stats_dim: int = 42, latent: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(28, latent, kernel_size=5, stride=4, padding=2)
        self.stats_mlp = nn.Sequential(nn.Linear(stats_dim, latent), nn.ReLU())
    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):
        return self.conv(board).mean(dim=[2, 3]), self.stats_mlp(stats)

class ValueHead(nn.Module):
    """**M14 的 critic**：`x(D) → Linear(D→64) → ReLU → Linear(64→1)`，**零 BN**。

    * 输入 `x` 就是**策略头的同一个特征** `emb(ch) ⊕ stats(42)`（`arch=small` 时 D = 32+42 = **74**）
      ⇒ V 与 π **共享骨干**（同一份 board/stats 编码），多出来的只有 74·64+64 + 64·1+1 = **4,865** 参数；
    * **零 BatchNorm/LayerNorm**（与主策略一致，M1 的 P1 从架构上不出现）；`count_bn(value_head) == 0`
      在 `configure_train_scope` 里**硬断言**；
    * 初始化：`fc1 ~ N(0, 0.1)`（≈ fan-in 归一化）、`fc2 ~ N(0, 0.01)` + `b=0` ⇒ **V 起步 ≈ 0**
      （不预设任何优势；`V ≡ 0` 时 GAE 严格退化为折扣求和，见 T24(c)）；
      初始化用**独立 generator**（`seed`），与 `class_head` 的做法一致 ⇒ 同 seed 可复现。
    """

    def __init__(self, in_dim: int, hidden: int = VALUE_HIDDEN, seed: int = 0):
        super().__init__()
        self.in_dim, self.hidden = int(in_dim), int(hidden)
        if self.hidden <= 0:
            raise ValueError(f"value head 的 hidden 必须 > 0，收到 {hidden!r}")
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(self.hidden, 1)
        g = torch.Generator().manual_seed(int(seed) + 7919)      # 与 class_head 的 generator 错开
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, 0.1, generator=g)
            self.fc1.bias.zero_()
            self.fc2.weight.normal_(0.0, 0.01, generator=g)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, D) → (B,)
        return self.fc2(self.act(self.fc1(x))).squeeze(-1)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

class Policy(nn.Module):
    """策略：热启的 `class_state` 编码器 + **新初始化**的线性头（M 路，默认 M=24）。

    * `backend="full"`：`AntWarNetwork`（`my_ai/network.py`）前半段，键名与
      `checkpoints/posnet_A_k5_m32.pt['class_state']` 完全对齐 ⇒ `strict=True` 逐位热启；骨干默认
      `requires_grad=False`（D4：只训头，头 = 128·M+M 参数）；`backend="tiny"` = 单测用的廉价编码器；
    * **不用 `policy_dropout`(p=0.5)**：直接调 `policy_base` ⇒ 结构上没有 rollout/update 分布不一致
      的入口（B6 类问题）；
    * `head_stats=True`（**默认**）：头输入 `[board_emb(64), stats_emb(64)]`。老类头只看 `board_emb`
      （`network.py:302`）⇒ **看不见金币/fireable**，而"放不放闪电"本质由金币决定。该取值写进每次
      `update()` 的日志（`head_stats` 列）；M2 留 `head_stats=False` 对照臂。
    * **M9（2026-11-18）`head_mlp ∈ {0, 64}`**（默认 0 = 旧行为）：在头上再加一条**零初始化**的
      残差 MLP 支路 `W2·ReLU(W1·x+b1)+b2`（`W2/b2` 全零）⇒ `head_mlp=64` 的 logits 与 `head_mlp=0`
      **逐位相同**，但结构上有了 `board × stats` 的**乘性交互**通道。见 `head_logits` / `add_head_mlp`。
    * **M14（2026-11-19）`critic ∈ {none, vsmall}`**（默认 `none` = 旧行为）：`vsmall` 在同一份特征
      `x` 上加一个 `ValueHead`（74→64→ReLU→1，4,865 参数，零 BN）；`none` 时 `self.value_head is None`
      ⇒ **结构与数值都一字不改**。
    """

    def __init__(self, macro_classes_: Sequence[int] | None = None, *,
                 ckpt_path: str | os.PathLike | None = None, warm_start: bool | None = None,
                 backbone_trainable: bool = False, head_stats: bool = True,
                 backend: str = "full", stats_dim: int = 42,
                 arch: str = "bb", small_ch: int | None = None, small_conv: int | None = None,
                 small_dropout: float | None = None,
                 head_mlp: int = HEAD_MLP_DEFAULT,
                 critic: str = CRITIC_DEFAULT,
                 value_ch: int | None = None, value_conv: int | None = None,
                 hybrid_m: int = 0, hybrid_rope: bool = False,
                 quiet_future: bool = False, quiet_future_variant: str = "plain",
                 device: str = "cpu", seed: int = 0):
        super().__init__()
        from my_ai.az_intent.ppo_v3_arch import ARCHS, make_small_net

        self.macro_classes = tuple(int(c) for c in (macro_classes_ or macro_classes()))
        self.n_macro = len(self.macro_classes)
        self.head_stats, self.backend = bool(head_stats), str(backend)
        self.arch = str(arch).lower()
        if self.arch not in ARCHS:
            raise ValueError(f"arch 只能是 {ARCHS}，收到 {arch!r}")
        if self.backend not in ("full", "tiny"):
            raise ValueError(f"backend 只能是 full/tiny，收到 {backend!r}")
        self.critic = str(critic).lower()
        if self.critic not in CRITICS:                    # **M14**：未知值不静默当 none
            raise ValueError(f"critic 只能是 {CRITICS}，收到 {critic!r}")
        self.device = torch.device(device)
        self.hybrid_m, self.hybrid_rope = int(hybrid_m), bool(hybrid_rope)
        if self.arch == "hybrid":
            from my_ai.az_intent.ppo_hybrid_actor import HybridActor

            if stats_dim != 42 or not head_stats or head_mlp or self.critic == "vsmall":
                raise ValueError("hybrid requires 42 stats, head_stats=True, head_mlp=0 and critic=none/vsep")
            self.enc = HybridActor(mediator_tokens=self.hybrid_m, rope=self.hybrid_rope,
                                   include_class_head=False)
            self.hidden, self.small_kw = 32, None
        elif self.arch == "small":
            # 从零训的小 CNN：**零 BN**、参数全可训、不吃 ckpt（热启只热"类头 bias"，走 ppo_v3_warm）
            self.enc = make_small_net(stats_dim=stats_dim, ch=small_ch, n_conv=small_conv,
                                      dropout=small_dropout)
            self.hidden = int(self.enc.LATENT_DIM)
            self.small_kw = {"ch": int(self.enc.ch), "n_conv": int(self.enc.n_conv),
                             "dropout": float(self.enc.dropout_p), "stats_dim": int(stats_dim)}
            if ckpt_path is not None and warm_start:
                import sys as _sys

                print(f"[Policy] ⚠️ arch=small 从零训 ⇒ 忽略 ckpt_path={ckpt_path} 的骨干权重"
                      f"（类头 bias 的热启动走 ppo_v3_warm）", file=_sys.stderr, flush=True)
            backbone_trainable = True          # 小骨干**全量可训**
        else:
            self.small_kw = None
            warm = (self.backend == "full") if warm_start is None else bool(warm_start)
            if warm and self.backend == "tiny":
                raise ValueError("tiny backend 不支持热启（单测不需要）")
            if self.backend == "tiny":
                self.hidden, self.enc = 16, _TinyBackbone(stats_dim=stats_dim, latent=16)
            else:
                self.enc = self._build_full_backbone(ckpt_path if warm else None, stats_dim)
                self.hidden = int(getattr(self.enc, "LATENT_DIM"))
            if not backbone_trainable:
                for p in self.enc.parameters():
                    p.requires_grad_(False)
        # 头输入宽度：`bb/tiny` 的 stats 支路是**投影后的** hidden 维；`small` 是**原始 stats**
        # （42 维，不做 MLP）⇒ 两者宽度不同，必须分开算，否则 concat 后维度对不上。
        if self.head_stats and self.arch != "hybrid":
            self.head_in = (self.hidden + int(self.enc.STATS_DIM) if self.arch == "small"
                            else self.hidden * 2)
        else:
            self.head_in = self.hidden
        self.head_mlp = int(head_mlp)
        if self.head_mlp < 0:
            raise ValueError(f"head_mlp 必须 ≥ 0，收到 {head_mlp!r}")
        self.class_head = nn.Linear(self.head_in, self.n_macro)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():                    # 近均匀起步（PPO 初值不该有强先验）
            self.class_head.weight.normal_(0.0, 0.01, generator=g)
            self.class_head.bias.zero_()
        # **M9**：零初始化残差 MLP 头（`head_mlp=0` ⇒ `None`，行为与旧代码逐位相同）
        self.class_head_mlp = (make_residual_head(self.head_in, self.n_macro, self.head_mlp)
                               if self.head_mlp > 0 else None)
        # **M14**：critic（`critic=none` ⇒ `None`，**结构与数值都一字不改**）
        # `vsmall` = 共享策略特征的小 value head；`vsep` = **独立骨干**（`ppo_v3_value.SmallValueNet`）
        self.value_ch, self.value_conv = value_ch, value_conv
        if self.critic == "vsmall":
            self.value_head = ValueHead(self.head_in, VALUE_HIDDEN, seed=int(seed))
        elif self.critic == "vsep":
            from my_ai.az_intent.ppo_v3_value import make_value_net

            self.value_head = make_value_net(
                stats_dim=int(getattr(self.enc, "STATS_DIM", stats_dim)),
                ch=value_ch, n_conv=value_conv, seed=int(seed))
        else:
            self.value_head = None
        self.quiet_future = False
        self.quiet_future_branch = None
        if quiet_future:
            self.enable_quiet_future(quiet_future_variant)
        elif quiet_future_variant != "plain":
            raise ValueError("quiet_future_variant requires quiet_future=True")
        self.to(self.device)

    def enable_quiet_future(self, variant: str = "plain") -> None:
        """Attach the zero-output branch to a loaded actor before creating its optimizer."""
        from my_ai.az_intent.ppo_quiet_future import QuietFutureBranch

        if self.quiet_future:
            if self.quiet_future_branch.variant != variant:
                raise ValueError(f"existing quiet future branch is {self.quiet_future_branch.variant!r}, "
                                 f"requested {variant!r}")
            return
        if (self.arch != "small" or not self.head_stats or self.hidden != 32
                or self.head_in != 74 or self.n_macro != 24 or self.critic not in ("none", "vsep")):
            raise ValueError("quiet_future requires small with 32 channels, 42 head stats, 24 classes and none/vsep")
        self.quiet_future_branch = QuietFutureBranch(variant).to(self.class_head.weight).train(self.training)
        self.quiet_future = True

    @staticmethod
    def _ckpt_metadata(ckpt: dict) -> dict:
        """从 `class_state` 的形状/元数据反推架构（**不吃 env 开关**）。"""
        sd = ckpt["class_state"]
        nres = len([k for k in sd if k.startswith("resblocks.") and k.endswith("conv1.weight")])
        return {"stats_dim": int(sd["stats_mlp.0.weight"].shape[1]), "num_resblocks": nres,
                "latent_dim": int(sd["initial_conv.0.weight"].shape[0]),
                "num_heads": int(ckpt.get("num_heads", 3)), "gn_groups": int(ckpt.get("gn_groups", 8)),
                "no_bn": bool(ckpt.get("no_bn", False)), "gn": bool(ckpt.get("gn", False))}

    def _build_full_backbone(self, ckpt_path: str | os.PathLike | None, stats_dim: int):
        from my_ai.network import AntWarNetwork

        if ckpt_path is None:
            return AntWarNetwork(num_resblocks=6, num_heads=1, latent_dim=64, stats_dim=stats_dim)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "class_state" not in ckpt:
            raise ValueError(f"{ckpt_path} 里没有 class_state（不是三网部署格式 ckpt）")
        meta = self._ckpt_metadata(ckpt)
        net = AntWarNetwork(num_resblocks=meta["num_resblocks"], num_heads=meta["num_heads"],
                            latent_dim=meta["latent_dim"], no_bn=meta["no_bn"], gn=meta["gn"],
                            gn_groups=meta["gn_groups"], stats_dim=meta["stats_dim"])
        net.load_state_dict(ckpt["class_state"], strict=True)   # 键名对齐 ⇒ 逐位热启
        return net

    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):   # (board_emb, stats_emb)
        if self.arch == "small":
            return self.enc.encode_parts(board, stats)     # (emb(ch), 原样 stats)
        if self.backend == "tiny":
            return self.enc.encode_parts(board, stats)
        x = self.enc.initial_conv(board)
        for blk in self.enc.resblocks:
            x = blk(x)
        return x.mean(dim=[2, 3]), self.enc.stats_mlp(stats)

    def features(self, board: torch.Tensor, stats: torch.Tensor,
                 entities: torch.Tensor | None = None) -> torch.Tensor:
        """**头的唯一输入**：`[board_emb, stats_emb]`（`head_stats=False` ⇒ 只有 `board_emb`）。

        `arch=small` 时 = `emb(32) ⊕ stats(42)` = **74** 维；策略头与 value head **共用**这一份特征。
        """
        if self.arch == "hybrid":
            if entities is None:
                raise ValueError("hybrid policy requires the entities observation")
            return self.enc.features(board, stats, entities)
        board_emb, stats_emb = self.encode_parts(board, stats)
        return torch.cat([board_emb, stats_emb], dim=-1) if self.head_stats else board_emb

    def forward(self, obs: Any) -> torch.Tensor:
        """`obs` = `{"board": (B,28,19,19), "stats": (B,S)}` ⇒ logits `(B, M)`；单样本 ⇒ `(M,)`。"""
        board, stats = (obs["board"], obs["stats"]) if isinstance(obs, dict) else (obs[0], obs[1])
        board = torch.as_tensor(board, dtype=torch.float32)
        stats = torch.as_tensor(stats, dtype=torch.float32)
        single = board.dim() == 3
        if single:
            board, stats = board.unsqueeze(0), stats.unsqueeze(0)
        entities = None
        if self.arch == "hybrid":
            if not isinstance(obs, dict) or "entities" not in obs:
                raise ValueError("hybrid policy requires the entities observation")
            entities = torch.as_tensor(obs["entities"], dtype=torch.float32, device=board.device)
            if single:
                entities = entities.unsqueeze(0)
        features = self.features(board, stats, entities)
        logits = self.head_logits(features)
        if self.quiet_future:
            if not isinstance(obs, dict) or any(obs.get(k) is None for k in RolloutBuffer.FUTURE_COLUMNS):
                raise ValueError("quiet_future requires future_board, future_stats and future_valid")
            future = [torch.as_tensor(obs[k], device=board.device) for k in RolloutBuffer.FUTURE_COLUMNS]
            if single:
                future = [x.unsqueeze(0) for x in future]
            logits = logits + self.quiet_future_branch(features, *future, current_board=board)
        return logits.squeeze(0) if single else logits

    def value_logits(self, x: torch.Tensor, detach: bool = False) -> torch.Tensor:
        """从**已有的特征** `x` 出 `V(s)` `(B,)`（`critic=none` ⇒ raise；避免重复跑 CNN）。

        `detach=True`（**M14c `--vf-detach 1`**）：先 `x = x.detach()` 再进 value head ⇒
        价值项的梯度**到不了共享骨干**（conv/stats），只更新 value head 自己的参数。
        这是"价值损失污染共享骨干"的直接解药：实测共享版中后期 `vf_grad_ratio ≈ 18×`、
        `grad_norm` 1.27（对照 0.73、100% 被 `clip_grad_norm_` 裁到 0.5）⇒ 骨干基本在学预测 V。
        """
        if self.value_head is None:
            raise RuntimeError("policy 没有 value head（critic=none）⇒ 不能算 V")
        if self.critic == "vsep":
            raise RuntimeError("critic=vsep 的 V 走**自己的骨干**（请用 forward_value(board, stats)），"
                               "不能从策略的特征算")
        return self.value_head(x.detach() if detach else x)

    def forward_value(self, obs: Any) -> torch.Tensor:
        """`obs` ⇒ `V(s)`：`(B,)`；单样本 ⇒ 0 维标量张量。**`critic=none` ⇒ raise**。

        `critic="vsep"` ⇒ V 走**自己的 CNN**（`SmallValueNet(board, stats)`），与策略的特征无关。
        """
        if self.value_head is None:
            raise RuntimeError("policy 没有 value head（critic=none）⇒ 不能算 V")
        board, stats = (obs["board"], obs["stats"]) if isinstance(obs, dict) else (obs[0], obs[1])
        board = torch.as_tensor(board, dtype=torch.float32)
        stats = torch.as_tensor(stats, dtype=torch.float32)
        single = board.dim() == 3
        if single:
            board, stats = board.unsqueeze(0), stats.unsqueeze(0)
        if self.critic == "vsep":
            v = self.value_head(board, stats)
        else:
            v = self.value_logits(self.features(board, stats))
        return v.squeeze(0) if single else v

    def head_logits(self, x: torch.Tensor) -> torch.Tensor:
        """**头的唯一出口**：`logits = (W_lin·x + b_lin) + 残差支路(x)`（M9）。

        `head_mlp=0` ⇒ 与旧代码**逐位相同**（只剩线性项）；`head_mlp>0` 但残差输出层零初始化
        ⇒ 支路输出**恰为 `0.0`** ⇒ 也与旧代码**逐位相同**（T20 的核心断言）。
        """
        logits = self.class_head(x)
        if self.class_head_mlp is not None:
            logits = logits + self.class_head_mlp(x)
        return logits

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def add_head_mlp(self, head_mlp: int) -> dict[str, Any]:
        """**原地升级**：线性头 → 线性头 + 零初始化残差 MLP 头（M9 的 `--resume` 通路）。

        * `class_head` 的 `W_lin/b_lin` **一个 bit 都不动**（不重新初始化 —— 这是升级的唯一意义）；
        * 新支路 `W2/b2` 全零 ⇒ 升级前后 logits **逐位相同**、`ratio@epoch0` 仍是 1；
        * 只允许从 `head_mlp=0` 升级（已带残差支路还想再加 ⇒ 直接报错，不静默覆盖）。
        """
        if self.arch == "hybrid":
            raise ValueError("hybrid uses its query readout and linear head")
        h = int(head_mlp)
        if h <= 0:
            raise ValueError(f"add_head_mlp 的 head_mlp 必须 > 0，收到 {head_mlp!r}")
        if self.head_mlp != 0 or self.class_head_mlp is not None:
            raise ValueError(f"策略已经带残差头（head_mlp={self.head_mlp}）⇒ 不能再 add_head_mlp({h})")
        self.class_head_mlp = make_residual_head(self.head_in, self.n_macro, h)
        self.head_mlp = h
        self.to(self.device)
        return {"head_mlp": self.head_mlp, "head_in": int(self.head_in),
                "n_params_residual": int(self.class_head_mlp.n_params())}

    def add_value_head(self, seed: int = 0, critic: str = "vsmall") -> dict[str, Any]:
        """**原地加 critic**（M14 的 `--resume` 通路：从 `critic=none` 的 ckpt 升级）。

        * 策略头的 `W_lin/b_lin`、骨干**一个 bit 都不动**（升级只加一条旁路/一个独立网）；
        * 新加的是 value head，**不参与** logits ⇒ `ratio@epoch0` 仍是 1；
        * 已经是 critic 时再调 ⇒ 直接报错（不静默重建、不丢已训的 V）。
        `critic ∈ {vsmall, vsep}`：`vsep` 用本实例已有的 `value_ch/value_conv`（缺省 = 默认值）。
        """
        if self.critic != "none" or self.value_head is not None:
            raise ValueError(f"策略已经带 critic（critic={self.critic}）⇒ 不能再 add_value_head()")
        want = str(critic).lower()
        if self.arch == "hybrid" and want != "vsep":
            raise ValueError("hybrid requires an independent vsep critic")
        if self.quiet_future and want != "vsep":
            raise ValueError("quiet_future requires an independent vsep critic")
        if want not in ("vsmall", "vsep"):
            raise ValueError(f"add_value_head 的 critic 只能是 vsmall/vsep，收到 {critic!r}")
        if want == "vsep":
            from my_ai.az_intent.ppo_v3_value import make_value_net

            self.value_head = make_value_net(
                stats_dim=int(getattr(self.enc, "STATS_DIM", 42)),
                ch=self.value_ch, n_conv=self.value_conv, seed=int(seed))
        else:
            self.value_head = ValueHead(self.head_in, VALUE_HIDDEN, seed=int(seed))
        self.critic = want
        self.to(self.device)
        return {"critic": self.critic, "head_in": int(self.head_in),
                "value_hidden": int(VALUE_HIDDEN),
                "n_params_value_head": int(self.value_head.n_params())}

    def param_counts(self) -> dict[str, int]:   # 骨干大、头小（冻结骨干 ⇒ 只训 ~3k 参数）
        n_lin = int(sum(p.numel() for p in self.class_head.parameters()))
        n_res = (0 if self.class_head_mlp is None
                 else int(sum(p.numel() for p in self.class_head_mlp.parameters())))
        n_v = 0 if self.value_head is None else int(self.value_head.n_params())
        n_future = sum(p.numel() for p in self.quiet_future_branch.parameters()) if self.quiet_future else 0
        return {"backbone": int(sum(p.numel() for p in self.enc.parameters())),
                "trainable": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
                "total": int(sum(p.numel() for p in self.parameters())),
                "head_linear": n_lin, "head_mlp_branch": n_res, "head": n_lin + n_res + n_future,
                **({"quiet_future_branch": n_future} if self.quiet_future else {}),
                "value_head": n_v, "n_macro": int(self.n_macro)}

# ─── 4. buffer（按列存；只有被执行的动作进 buffer） ─────────────────────────
class RolloutBuffer:
    """按列存的 rollout 表（**一行 = 一个被执行过的决策**，B3 的正解）；列：`board, stats, player,
    seat, macro_id, avail_mask, logp_old, reward, round, game_id` + 可选 **`q_center`**。

    `logp_old` 是**一列**（B1 的正解：绝不在训练时按顺序重建）。
    `q_center`（float64、**λ-free**）= `Q(s,a) − mean_{a∈合法类}Q(s,a)`，**rollout 时算一次**存下来
    ⇒ update 只乘 λ（`r_eff = r_env + λ·q_center`）⇒ **λ 扫描不用重采数据**（M1 里 aux 算了两次）。
    旧数据/合成 buffer 没有这一列（全 0）⇒ `update()` 自动退回 M0 的 `aux_for_buffer` 通路。

    **M13**：`board_dtype ∈ {fp32, fp16}`（默认 fp32）只改 **board 这一列的存储 dtype**，
    计算永远是 fp32（`Policy.forward` 里 `torch.as_tensor(board, dtype=torch.float32)`）；
    `resources` 用来挂**外部内存的所有者**（预分配路径的 `SharedMemory` 句柄）—— 所有者一被 GC，
    列就是悬空指针 ⇒ 释放必须走显式的 `release()`（`del buf` 不够早也不够稳）。
    """

    COLUMNS = ("board", "stats", "player", "seat", "macro_id", "avail_mask",
               "logp_old", "reward", "round", "game_id")
    #: 可选列（缺省 0.0；只有 M2 的采集器会填 `q_center`）
    EXTRA_COLUMNS = ("q_center",)
    FUTURE_COLUMNS = ("future_board", "future_stats", "future_valid")
    FUTURE_DTYPES = {"future_board": torch.float16, "future_stats": torch.float16, "future_valid": torch.bool}
    #: **默认真源**（fp32 board）；实例的实际 dtype 在 `self.dtypes`（M13 之后**不要**再直接吃类属性）
    DTYPES = {"board": torch.float32, "stats": torch.float32, "player": torch.int64,
              "seat": torch.int64, "macro_id": torch.int64, "avail_mask": torch.bool,
              "logp_old": torch.float32, "reward": torch.float64, "round": torch.int64,
              "game_id": torch.int64, "q_center": torch.float64}
    def __init__(self, n_macro: int, *, board_dtype: str = "fp32",
                 resources: Sequence[Any] | None = None):
        self.n_macro = int(n_macro)
        self.board_dtype = str(board_dtype).lower()
        self.dtypes = {**RolloutBuffer.DTYPES, **self.FUTURE_DTYPES,
                       "board": board_torch_dtype(self.board_dtype)}   # ← 会校验取值
        #: 外部内存的所有者（shared memory 句柄等）：buffer 活着就**别让它们被 GC**
        self._res: list[Any] = list(resources or [])
        self._cols: dict[str, list[torch.Tensor]] = {
            k: [] for k in (self.COLUMNS + self.EXTRA_COLUMNS)}
        self._cache: dict[str, torch.Tensor] | None = None
    def add(self, *, board: Any, stats: Any, player: int, seat: int, macro_id: int,
            avail_mask: Any, logp_old: float, reward: float, round: int, game_id: int,
            q_center: float = 0.0, entities: Any = None, future_board: Any = None,
            future_stats: Any = None, future_valid: Any = None) -> None:
        row = {"board": board, "stats": stats, "player": player, "seat": seat,
               "macro_id": macro_id, "avail_mask": avail_mask, "logp_old": logp_old,
               "reward": reward, "round": round, "game_id": game_id, "q_center": q_center}
        future = (future_board, future_stats, future_valid)
        has_future = any(v is not None for v in future)
        if ((has_future and any(v is None for v in future))
                or (len(self) and has_future != ("future_board" in self._cols))):
            raise ValueError("all three future columns must be present for every row or absent together")
        if entities is not None:
            if len(self._cols.get("entities", ())) != len(self):
                raise ValueError("entities must be present for every row")
            self._cols.setdefault("entities", [])
            row["entities"] = entities
            self.dtypes["entities"] = torch.float32
        elif "entities" in self._cols:
            raise ValueError("entities must be present for every row")
        if has_future:
            for key, value in zip(self.FUTURE_COLUMNS, future):
                self._cols.setdefault(key, [])
                row[key] = value
        for k, v in row.items():
            t = torch.as_tensor(v)
            self._cols[k].append((t if t.dtype == self.dtypes[k] else t.to(self.dtypes[k])).clone())
        self._cache = None
    @classmethod
    def from_arrays(cls, columns: dict[str, Any],
                    *, board_dtype: str | None = None) -> "RolloutBuffer":   # 列式数组 ⇒ buffer
        buf = cls(n_macro=int(torch.as_tensor(columns["avail_mask"]).shape[-1]),
                  board_dtype=_infer_board_dtype(columns["board"], board_dtype))
        n = int(torch.as_tensor(columns["reward"]).shape[0])
        for i in range(n):
            kw = {k: columns[k][i] for k in cls.COLUMNS}
            if "q_center" in columns:                 # 可选列；旧 buffer 缺 ⇒ 0.0
                kw["q_center"] = columns["q_center"][i]
            if "entities" in columns:
                kw["entities"] = columns["entities"][i]
            for key in cls.FUTURE_COLUMNS:
                if key in columns:
                    kw[key] = columns[key][i]
            buf.add(**kw)
        return buf
    @classmethod
    def from_tensors(cls, cols: dict[str, Any], *, board_dtype: str | None = None,
                     resources: Sequence[Any] | None = None) -> "RolloutBuffer":
        """**快速构造**：列已经是整块张量 ⇒ 直接当缓存用（**一次拷贝都不做**）。

        为什么需要：`from_arrays` 逐行 `add()` 会为每行的 board（40 KB）各建一个 float32 拷贝，
        再 `stack` 一次 ⇒ 17k 决策的 buffer（700 MB）峰值要吃 ~2.1 GB 额外内存（M2a 实测 RSS 峰值
        5.0 GB）。这里改成"每列一次 `np.stack` / 直接引用"，峰值 ≈ 1×（源 rows）+ 1×（buffer）。

        **M13**：`board_dtype=None` ⇒ 从 `cols["board"]` 的 dtype **推断**（fp16 列不会被悄悄升成
        fp32）；dtype 已对得上时 `.to()` 是**零拷贝**，预分配路径（`columns_from_buffer` +
        共享内存）因此全程 0 次拷贝。`resources` = 这块内存的**所有者**（如 `SharedMemory`）。
        ⚠️ 用本方法构造的 buffer **不要再 `add()`**（`_cols` 是空的）。
        """
        buf = cls(n_macro=int(torch.as_tensor(cols["avail_mask"]).shape[-1]),
                  board_dtype=_infer_board_dtype(cols["board"], board_dtype),
                  resources=resources)
        cache = {}
        for k in (cls.COLUMNS + cls.EXTRA_COLUMNS):
            t = torch.as_tensor(cols[k])
            cache[k] = t if t.dtype == buf.dtypes[k] else t.to(buf.dtypes[k])
        if "entities" in cols:
            cache["entities"] = torch.as_tensor(cols["entities"], dtype=torch.float32)
        if any(k in cols for k in cls.FUTURE_COLUMNS):
            for key in cls.FUTURE_COLUMNS:
                if key not in cols or len(cols[key]) != len(cache["reward"]):
                    raise ValueError(f"missing or misaligned quiet future column: {key}")
                cache[key] = torch.as_tensor(cols[key], dtype=buf.dtypes[key])
        buf._cache = cache
        return buf
    def __len__(self) -> int:
        if self._cache is not None:
            return int(self._cache["reward"].shape[0])
        return len(self._cols["reward"])
    def has_q_center(self) -> bool:
        """是否带**非全零** `q_center`（⇒ update 不必再跑 Q 网算 aux）。"""
        if len(self) == 0:
            return False
        return bool(torch.any(self.tensors()["q_center"] != 0.0))
    def tensors(self) -> dict[str, torch.Tensor]:
        if self._cache is None:
            if len(self) == 0:
                raise ValueError("空 buffer")
            self._cache = {}
            for k in self._cols:
                t = torch.stack(self._cols[k])
                self._cache[k] = t if t.dtype == self.dtypes[k] else t.to(self.dtypes[k])
        return self._cache
    def release(self) -> None:
        """释放**外部所有者**（预分配路径的 shared memory）⇒ 这块内存才真正还给系统。

        ⚠️ 调用之后 `tensors()` 会当"空 buffer"报错（而不是读到悬空内存）—— 这是有意的：
        静默读野指针比崩更糟。`del buf` 不会自动释放（`torch.save`/子样本还要用），必须显式调。
        """
        res, self._res = self._res, []
        self._cache = None
        self._cols = {k: [] for k in (self.COLUMNS + self.EXTRA_COLUMNS)}
        for r in res:
            try:
                r.close()
            except Exception:                    # noqa: BLE001 —— 已经关过的句柄不值一崩
                pass
    def __getattr__(self, name: str) -> torch.Tensor:
        if name in RolloutBuffer.COLUMNS or name in RolloutBuffer.EXTRA_COLUMNS:
            return self.tensors()[name]          # `buf.logp_old` / `buf.q_center` 直接取列
        raise AttributeError(name)


def _infer_board_dtype(board: Any, board_dtype: str | None) -> str:
    """`board_dtype` 未显式给 ⇒ 从 board 列的真实 dtype 推断（fp16 不能被悄悄升成 fp32）。"""
    if board_dtype is not None:
        return str(board_dtype).lower()
    return "fp16" if torch.as_tensor(board).dtype == torch.float16 else "fp32"

# ─── 5. 回报（γ=1, λ=1 ⇒ 纯 MC；按 game_id+seat 分轨迹） ───────────────────
def _trajectories(cols: dict[str, Any]) -> dict[tuple[int, int], list[int]]:
    """按 `(game_id, seat)` 分轨迹 ⇒ `{(gid, seat): [行下标…]}`（**行下标升序**）。

    ⚠️ 这是 `compute_returns` / `compute_gae` / `adv_by_third` 的**唯一分组口径**：把"跨局/跨座位不串"
    收在一个函数里，T6 守着的就是它。
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (gid, seat) in enumerate(zip(torch.as_tensor(cols["game_id"]).tolist(),
                                        torch.as_tensor(cols["seat"]).tolist())):
        groups.setdefault((int(gid), int(seat)), []).append(i)   # 跨局/跨座位绝不串
    return groups

def compute_returns(buf: "RolloutBuffer | dict[str, Any]", gamma: float = 1.0,
                    lam: float = 1.0) -> torch.Tensor:
    """`G_t`（**float64**）：`b≡0` ⇒ `A_t = G_t`；γ=1 即纯 MC `Σ_{k≥t} r_k`。按 `(game_id, seat)` 分轨迹
    ⇒ **跨局不串**；`λ<1` 需要 `V` 做 bootstrap ⇒ 本函数**只做 λ=1**（`λ<1` 走 `compute_gae`）。
    """
    if abs(float(lam) - 1.0) > 1e-12:
        raise AssertionError(f"lam={lam} 需要 critic（v3 不训 critic）⇒ 只允许 lam==1.0")
    cols = buf.tensors() if isinstance(buf, RolloutBuffer) else dict(buf)
    rewards = [float(x) for x in torch.as_tensor(cols["reward"]).tolist()]
    out = torch.zeros(len(rewards), dtype=torch.float64)
    for idxs in _trajectories(cols).values():
        g = 0.0
        for i in reversed(idxs):
            g = rewards[i] + float(gamma) * g
            out[i] = g
    return out

def check_critic_lam(critic: str, lam: float, ret_norm: bool = False,
                     vf_detach: bool = False) -> None:
    """**M14 的闸门**：`lam<1` 必须有 critic（`b≡0` 时 λ 没有意义）；`critic` 的取值必须合法。

    为什么必须在**入口**检查（而不是等 `compute_returns` 抛）：`--gae-lam 0.95` 配 `--critic none`
    是一个"看起来合理但没有梯度信号来源"的组合，静默退回 λ=1 会让整组消融变成同一条臂。

    `ret_norm=True`（**M14b**，回报归一化）同样需要 critic：没有 V 时"把 G 除以 σ"只是换个单位，
    policy 侧反正会 batch 归一化 ⇒ 唯一的效果是**没法再测 `vf_grad_ratio`**。
    """
    c = str(critic).lower()
    if c not in CRITICS:
        raise ValueError(f"critic 只能是 {CRITICS}，收到 {critic!r}")
    lam = float(lam)
    if not (0.0 < lam <= 1.0 + 1e-12):
        raise ValueError(f"gae_lam 必须 ∈ (0, 1]，收到 {lam!r}")
    if c == "none" and abs(lam - 1.0) > 1e-12:
        raise ValueError(f"gae_lam={lam} 需要 critic：critic=none 时 b≡0 ⇒ λ<1 无意义"
                         f"（要 GAE 就加 --critic vsmall；否则用 --gae-lam 1.0）")
    if bool(ret_norm) and c == "none":
        raise ValueError("ret_norm=1 需要 critic：critic=none 时没有 V，"
                         "把回报除以 σ 只是换个单位（policy 侧本来就会 batch 归一化）")
    if bool(vf_detach) and c == "none":
        raise ValueError("vf_detach=1 需要 critic：critic=none 时根本没有价值项")

def explained_var(values: torch.Tensor, returns: torch.Tensor) -> float:
    """`1 − Var(R − V)/Var(R)`（float64）。**V≡0 ⇒ 0.0**，**V 完美 ⇒ 1.0**（T24(d) 逐位断言）。

    为什么用 batch 级口径（不按轨迹）：与 `adv` 的归一化同一层级（见 `PPOTrainer.update`），
    也才和 M11/M4 报的 `R²` 可比（那边也是全样本方差比）。
    """
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    r = torch.as_tensor(returns, dtype=torch.float64).reshape(-1)
    if v.numel() != r.numel() or v.numel() == 0:
        raise ValueError(f"explained_var: V {tuple(v.shape)} 与 R {tuple(r.shape)} 不匹配")
    var_r = float(((r - r.mean()) ** 2).mean())
    resid = r - v
    var_e = float(((resid - resid.mean()) ** 2).mean())
    if var_r <= 0.0:
        return float("nan")
    return 1.0 - var_e / var_r

def compute_gae(buf: "RolloutBuffer | dict[str, Any]", values: torch.Tensor,
                gamma: float = 1.0, lam: float = 1.0) -> torch.Tensor:
    """**GAE(γ,λ)**（M14）：`δ_t = r_t + γ·V_{t+1} − V_t`，`A_t = δ_t + γλ·δ_{t+1} + γ²λ²·δ_{t+2} + …`。

    * `values` = **外部传进来的 `V(s_t)`**（`update()` 在更新前用当前策略 + buffer 的 obs 统一算一次
      —— **rollout 不存 V**，避免"存的 V 与重算的不一致"那种 B1 类事故）；
    * 轨迹末尾 `V_{t+1} = 0`：终局是基地 HP 归零（**真 terminal，无 bootstrap**）；`--max-rounds`
      截断的局也按 terminal 处理（没有下一状态可算）—— 已知近似，M11 实测 12 局 0 截断；
    * `float64`；按 `(game_id, seat)` 分轨迹（与 `compute_returns` **同一**分组，跨局/跨座位不串）；
    * **数学事实**（T24 会断言）：`V≡0` 时退化为**折扣求和**，但折扣是 **γλ**
      （`A_t = Σ (γλ)^{k−t} r_k`）；只有 `λ=1 且 V≡0` 才等于 `compute_returns(γ)`。
    * 本函数**不做** `lam<1 ⇒ critic` 的检查（那是 `check_critic_lam` 的事）⇒ 单测可以拿 λ=1 直接比。
    """
    cols = buf.tensors() if isinstance(buf, RolloutBuffer) else dict(buf)
    rewards = [float(x) for x in torch.as_tensor(cols["reward"]).tolist()]
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1).tolist()
    n = len(rewards)
    if len(v) != n:
        raise ValueError(f"V 的长度 {len(v)} ≠ buffer 行数 {n}（V 必须与 buffer 同一批行）")
    g, rl = float(gamma), float(lam)
    out = torch.zeros(n, dtype=torch.float64)
    for idxs in _trajectories(cols).values():
        v_next, a = 0.0, 0.0                     # ← 轨迹末尾 V_{t+1}=0（terminal）
        for i in reversed(idxs):
            vi = v[i]
            delta = rewards[i] + g * v_next - vi
            a = delta + g * rl * a
            out[i] = a
            v_next = vi
    return out


def class_advantage_summary(adv_raw: torch.Tensor, macro_id: torch.Tensor,
                            macro_classes: Sequence[int]) -> list[dict[str, Any]]:
    """Per executed class, summarize the advantage before batch normalization.

    ``macro_id`` is an output slot; ``macro_classes`` maps slots to game class IDs.
    Empty classes are omitted. The input advantage is in original reward units.
    """
    adv = torch.as_tensor(adv_raw, dtype=torch.float64).reshape(-1).cpu().numpy()
    slots = torch.as_tensor(macro_id).reshape(-1).cpu().numpy()
    if len(adv) != len(slots):
        raise ValueError(f"advantage rows {len(adv)} != macro_id rows {len(slots)}")
    result: list[dict[str, Any]] = []
    for slot, class_id in enumerate(macro_classes):
        sample = adv[slots == slot]
        n = len(sample)
        if not n:
            continue
        pos = int(np.count_nonzero(sample > 0))
        neg = int(np.count_nonzero(sample < 0))
        result.append({"class_id": int(class_id), "n": n,
                       "mean": float(np.mean(sample)), "median": float(np.median(sample)),
                       "positive": pos, "negative": neg, "zero": n - pos - neg,
                       "positive_pct": 100.0 * pos / n,
                       "negative_pct": 100.0 * neg / n})
    return result

# ─── 6. PPO 更新（B1 的正解写法） ──────────────────────────────────────────
def check_logit_bonus_guard(buf: Any, logit_bonus: dict | None) -> None:
    """**变体 B / C / A1 的 on-policy 守卫**（`update()` 与自检**共用这一份实现**）。

    两层，缺一不可（`docs/plan_logit_bonus_exploration_20261122.md` §9.3）：

    1. `logit_bonus_active`（on/off）：rollout 带偏置 ⇒ `logp_old` 是带偏置的；这里若**不给同一份**，
       重算的 logp 必然对不上（ratio@epoch0 从 1 变成 e^{偏置}）⇒ **当场 raise**，绝不静默退化。
    2. **签名**：`buf.logit_bonus_sig` 必须与本次 `logit_bonus["sig"]` **逐项相等**。
       变体 B: `("f", λ, scope, one_sided, fname, crc32(f))`；
       变体 C: `("subset", b, k, p_eff, pool, seat)`；A1: `("goal", p_eff, pool, seat, table_hash, …)`。

    ⚠️ 2026-11-26 审计 R3：第 2 层**曾经是空比较** —— `LogitBonusController.freeze()` 根本不返回
    `sig`，`buf.logit_bonus_sig` 恒 `()`、这里比的也是 `()` ⇒ 永不 raise。现在 `freeze()` 真的
    产 `sig`，`subsample_buffer()` 会把它搬到 epoch0 的子 buffer 上，且本函数把"buf 有签名但
    update 没给签名"也当成错误（**不再静默跳过**）。
    `buf.logit_bonus_sig is None`（= 老 buffer / 变体 C 的旧产物）⇒ 第 2 层无信息 ⇒ 只跑第 1 层。
    """
    _lb_active = bool(getattr(buf, "logit_bonus_active", False))
    if _lb_active != (logit_bonus is not None):
        raise AssertionError(
            f"buffer.logit_bonus_active={_lb_active} 与 update(logit_bonus="
            f"{'None' if logit_bonus is None else 'dict'}) 不一致 ⇒ `logp_old` 与重算的 logp "
            f"用的不是同一份冻结偏置（会静默破坏 on-policy）。"
            f"两边的 `--logit-bonus-lambda` 必须一致，且同一 iter 的 f 必须冻结一次后共用。")
    _lb_sig = getattr(buf, "logit_bonus_sig", None)
    if _lb_sig is not None:
        _now = tuple(logit_bonus.get("sig") or ())
        if not _now:
            raise AssertionError(
                "buffer 采集时带了偏置签名，但 update 侧的 `logit_bonus` 里没有 `sig` ⇒ "
                "无法确认两侧同源（变体 B 的 logit_bonus 必须由 `LogitBonusController.freeze()` 产出）")
        if tuple(_lb_sig) != _now:
            raise AssertionError(
                f"logit 偏置的签名不一致：buffer 采集时 {tuple(_lb_sig)} vs update 时 {_now}"
                f"（λ/scope/one_sided/f 任一项变了都会让 `logp_old` 与重算的 logp 不同源）")


def balanced_update_indices(seats: Any, sample_n: int, seed: int) -> torch.Tensor:
    """Select an equal number of seat-0/seat-1 rows without replacement."""
    seat = np.asarray(seats, dtype=np.int64).reshape(-1)
    sample_n, seed = int(sample_n), int(seed)
    if sample_n <= 0 or sample_n % 2:
        raise ValueError(f"update decision budget must be positive and even, got {sample_n}")
    half = sample_n // 2
    by_seat = [np.flatnonzero(seat == i) for i in (0, 1)]
    counts = tuple(int(len(rows)) for rows in by_seat)
    if sum(counts) != int(seat.size):
        raise ValueError("balanced update sampling requires every row to have seat 0 or 1")
    if any(count < half for count in counts):
        raise ValueError(f"cannot draw {half} rows per seat without replacement; "
                         f"available seat counts={counts}")
    rng = np.random.default_rng(seed)
    picked = np.concatenate([rng.choice(rows, size=half, replace=False) for rows in by_seat])
    rng.shuffle(picked)
    return torch.from_numpy(picked.astype(np.int64, copy=False))


class PPOTrainer:
    """`A = G`（`b≡0`，**默认**）或 `A = GAE(γ,λ)`（M14 `critic=vsmall`）→ batch 级归一化 →
    每 epoch 打乱一次 → 同下标取 `logp_old`。**归一化这一步两条路完全一样**（唯一的变量是 critic）。"""

    def __init__(self, policy: Policy, *, lr_head: float = 3e-4,
                 betas: tuple[float, float] = (0.9, 0.95), max_grad_norm: float = 0.5,
                 device: str | None = None, seed: int = 1234):
        self.policy = policy
        self.device = torch.device(device or getattr(policy, "device", "cpu"))
        self.params = policy.trainable_parameters()
        if not self.params:
            raise ValueError("policy 没有可训练参数（骨干全冻结且头也冻结？）")
        self.opt = torch.optim.Adam(self.params, lr=float(lr_head), betas=betas)
        self.max_grad_norm, self.seed = float(max_grad_norm), int(seed)
        self.policy.to(self.device)

    @torch.no_grad()
    def _values_of(self, cols: dict[str, torch.Tensor]) -> torch.Tensor:
        """**V(s) 在 update 前统一算一次**（`no_grad` + 分块）⇒ CPU float64 `(n,)`。

        为什么不让 rollout 存 V：rollout 的 V 是**旧策略**的、update 前可能已经多训了几步，
        而且"存一份再重算"正是 B1 那类事故的温床（两份不同的 V ⇒ GAE 与价值目标自相矛盾）。
        这里只用**当前策略 + buffer 里存的 obs** 算一份，`adv` 与价值目标都从这一份出发。
        """
        self.policy.eval()                     # dropout 只在 train() 生效 ⇒ 与 rollout 同一函数
        n = int(cols["reward"].shape[0])
        out: list[torch.Tensor] = []
        for s in range(0, n, int(VALUE_CHUNK)):
            e = min(s + int(VALUE_CHUNK), n)
            v = self.policy.forward_value({"board": cols["board"][s:e].to(self.device),
                                           "stats": cols["stats"][s:e]})
            out.append(v.detach().double().cpu())
        return torch.cat(out)

    def update(self, buf: RolloutBuffer, epochs: int = 4, minibatch: int = 2048,
               clip: float = 0.2, ent_coef: float = 0.01, lr_head: float = 3e-4,
               apply: bool = True, gamma: float = 1.0, lam: float = 1.0,
               aux: AuxReward | None = None, aux_lam: float | None = None,
               engine: str = "unspecified", critic: str | None = None,
               vf_coef: float = 0.5, clip_vloss: float | None = None,
               ret_norm: bool = False, vf_detach: bool = False,
               logit_bonus: dict | None = None,
               reward_env: Any = None,
               cf_advantage_mode: str = "off",
               cf_advantage_stats: Sequence[dict[str, Any]] | None = None,
               update_decisions_per_iter: int = 0,
               update_decisions_seed: int | None = None) -> dict[str, Any]:
        """跑 `epochs` 个 epoch 返回日志 dict（字段见 `REQUIRED_LOG_FIELDS`）；`apply=False` 不 step。

        **aux 默认开启**（§5.4）：`r' = r + λ·(Q(s,a) − mean_{合法类}Q)`，进 return。
        **D-M2-2**：若 buffer 带 `q_center`（采集时算好的、λ-free）⇒ **不再跑 Q 网**
        （`r_eff = r_env + λ·q_center`），因此 **λ 可以在 update 时换**（扫描不重采）；
        否则退回 M0 的 `aux_for_buffer`（现算 Q；合成 buffer / M1 旧数据走这条）。
        `engine`：这批 rollout 的引擎标签（M1 传 `cpp_native`；与 `replay.json` 的 `engine` 同口径）。

        **M14**：`critic="none"`（默认，跟 `policy.critic`）⇒ **老路径一字不改**（`A = G`）；
        `critic="vsmall"` ⇒ `V` 先统一算一次、`A = GAE(γ,λ)`、`loss += vf_coef·0.5·MSE(V, R^λ)`。
        `lam<1` 配 `critic="none"` ⇒ 直接 raise（`check_critic_lam`）。

        **M14b `ret_norm=True`**（只在有 critic 时）：先把**有效奖励**除以本批 MC 回报的标准差
        `σ = std(G)`（一次、标量），GAE/价值目标都在**归一化单位**里算 ⇒ `MSE` 量级 O(1)
        （否则回报 std ≈9 ⇒ `loss_v ≈ 40`，而 `loss_pi` 只有 O(1) ⇒ 价值梯度可能压过策略梯度，
        把**共享骨干**拉向"预测回报"）。policy 侧的 advantage 随后照旧 batch 归一化 ⇒ 策略梯度
        **不受这个缩放影响**。日志里的 `ret_std`/`sigma`/`v_target_std`/`loss_v_scaled`/`vf_grad_ratio`
        是这条通路的读数；`ret_norm=False` 时 `σ≡1.0`，除法是**精确恒等** ⇒ 与改动前逐位相同（T24(i)）。
        """
        # ── **变体 B（logit 偏置）的 on-policy 守卫**（`docs/plan_logit_bonus_exploration_20261122.md` §9.3）──
        #   实现抽到模块级 `check_logit_bonus_guard()`：**update 与自检共用同一份**（否则"自检其实
        #   没测到 update 那一份"就会重演 —— 这正是审计 R3/Y11 的形状）。
        check_logit_bonus_guard(buf, logit_bonus)
        for group in self.opt.param_groups:
            group["lr"] = float(lr_head)
        p_critic = str(getattr(self.policy, "critic", "none")).lower()
        if critic is not None and str(critic).lower() != p_critic:
            raise ValueError(f"update(critic={critic!r}) 与 policy.critic={p_critic!r} 不一致"
                             f"（policy 上没有对应的 V 头 ⇒ 算不出 GAE）")
        critic_ = p_critic
        check_critic_lam(critic_, lam, ret_norm, vf_detach)  # ← lam<1 & critic=none 在这里 raise
        # Future frames alone occupy ~9 GiB for 30k decisions. Keep the large
        # columns on the host and use the same shuffled indices as logp_old.
        source = buf.tensors()
        quiet = self.policy.quiet_future
        if quiet and not all(k in source for k in RolloutBuffer.FUTURE_COLUMNS):
            raise ValueError("quiet_future PPO update requires all three future columns")
        cols = {k: v if quiet and k == "board" else v.to(self.device)
                for k, v in source.items() if k not in RolloutBuffer.FUTURE_COLUMNS}
        n = int(cols["reward"].shape[0])
        if n == 0:
            raise ValueError("空 buffer")
        assert int(cols["avail_mask"].shape[-1]) == self.policy.n_macro, "buffer/policy 的 M 不一致"
        cf_mode = str(cf_advantage_mode).lower()
        update_decisions_per_iter = int(update_decisions_per_iter)
        if update_decisions_per_iter < 0 or update_decisions_per_iter % 2:
            raise ValueError("update_decisions_per_iter must be zero or a positive even integer")
        if update_decisions_per_iter and cf_mode != "off":
            raise ValueError("equal-seat decision sampling supports ordinary PPO only; "
                             f"cf_advantage_mode={cf_mode!r} uses a separate subsample weighting protocol")
        if update_decisions_per_iter and update_decisions_seed is None:
            raise ValueError("update_decisions_seed is required when update_decisions_per_iter > 0")
        update_rows = None
        update_sample_n = n
        update_sample_n0 = update_sample_n1 = None
        if cf_mode not in ("off", "gae", "h16"):
            raise ValueError(f"cf_advantage_mode 必须是 off/gae/h16，收到 {cf_advantage_mode!r}")

        # ── **变体 B**：把逐 row 偏置算成 `(n, M)` 一次（**每个 minibatch/epoch 都用同一份**）──────
        #   为什么一次性算 + 用 `logit_bias_rows`（numpy/CPU）：与 worker 里的**字面同一实现**，
        #   输入同上 ⇒ 输出逐位相同 ⇒ `logp_old`（rollout 侧）与这里的重算严格同源（计划 §9.1）。
        #   代价：`n×M×4B`（31316×24×4 ≈ 3 MB）+ 一次 CPU→GPU 拷贝；`logit_bonus=None` 时 **0**。
        bias_all: torch.Tensor | None = None
        if logit_bonus is not None:
            from my_ai.az_intent.ppo_v3_collect import (
                LOGIT_BONUS_SCOPES, logit_bias_rows, subset_bias_rows, goal_bias_rows)
            _mode = str(logit_bonus.get("mode", "f"))
            if _mode == "f":                     # 变体 B
                _f = np.asarray(logit_bonus["f"], dtype=np.float64).reshape(-1)
                _scope = str(logit_bonus["scope"])
                _lam = float(logit_bonus["lam"])
                _one_sided = bool(logit_bonus.get("one_sided", False))
                if _f.shape[0] != self.policy.n_macro:
                    raise ValueError(f"logit_bonus['f'] 长度 {_f.shape[0]} ≠ M={self.policy.n_macro}")
                if _scope not in LOGIT_BONUS_SCOPES:
                    raise ValueError(f"logit_bonus['scope'] 非法：{_scope!r}")
                if _lam == 0.0:
                    raise ValueError("logit_bonus 的 λ==0 ⇒ 应该在采集/更新两侧都传 None（不要传零偏置）")
                bias_np = logit_bias_rows(_f, cols["avail_mask"].cpu().numpy(), _lam, _scope,
                                          one_sided=_one_sided)
            elif _mode == "subset":              # 变体 C（逐局常量；与 rollout 同一个函数）
                bias_np = subset_bias_rows(logit_bonus["table"],
                                           cols["game_id"].cpu().numpy(),
                                           cols["seat"].cpu().numpy(),
                                           game_id0=int(logit_bonus["game_id0"]),
                                           seat=int(logit_bonus.get("seat", -1)))
            elif _mode == "goal":                # **A1**（逐局一个目标；与 rollout 同一个函数）
                bias_np = goal_bias_rows(logit_bonus["table"],
                                         cols["game_id"].cpu().numpy(),
                                         cols["seat"].cpu().numpy(),
                                         game_id0=int(logit_bonus["game_id0"]),
                                         seat=int(logit_bonus.get("seat", -1)))
            else:
                raise ValueError(f"logit_bonus['mode'] 只能是 ('f','subset','goal')，收到 {_mode!r}")
            bias_all = torch.from_numpy(np.ascontiguousarray(bias_np, dtype=np.float32)).to(self.device)

        # ① aux 加到**环境奖励**上（进 return，不是 V-shaping）；同时保留 r_env 做座位诊断
        # ⚠️🔴 2026-11-26 修正（**重大 bug**）：`reward_env`（可选，= **注入 r_aux 之前**的那一列）
        #    **只能用于诊断** `adv_std_env`，**绝不能**替换训练用的 `r_env` ——
        #    因为 `r_eff = r_env + picked`（本函数下面就是用 `r_env` 组 `r_eff`）⇒
        #    一旦把"纯环境奖励"塞进 `r_env`，**r_aux 就完全不进梯度**了。
        #    实测后果：E22b（share、β=1.5）的 40 iter 与 E19（完全无奖励版）**逐位相同**
        #    （`goal_bias_games.csv` MD5 一致、120/120 个字段一致）⇒ 那一臂等于没开奖励。
        #    现在：`r_env` 永远是 `cols["reward"]`（含 r_aux，与改动前一致）；
        #    `reward_env` 只喂给下面的 `g_env_pure` 算 `adv_std_env`。
        r_env = cols["reward"].double()
        _r_env_pure = (None if reward_env is None
                       else torch.as_tensor(reward_env).double().reshape(-1))
        if _r_env_pure is not None and _r_env_pure.numel() != r_env.numel():
            raise ValueError(f"reward_env 长度 {_r_env_pure.numel()} ≠ reward {r_env.numel()}")
        lam_ = float(aux_lambda() if aux_lam is None else aux_lam)
        if bool(torch.any(cols["q_center"] != 0.0)):        # ← D-M2-2：aux 只算一次
            picked = lam_ * cols["q_center"].double()
            r_eff = r_env + picked
            aux_stat = {"aux_lambda": lam_, "aux_abs_sum": float(picked.abs().sum()),
                        "r_abs_sum": float(r_env.abs().sum()),
                        "aux_over_r": (float(picked.abs().sum())
                                       / max(float(r_env.abs().sum()), 1e-9)),
                        "aux_mode": "q_center"}
        else:                                               # M0 通路（合成 buffer/旧数据）
            r_eff, aux_stat = aux_for_buffer(r_env, cols["stats"], cols["avail_mask"],
                                             cols["macro_id"], lam=lam_, aux=aux)
            aux_stat = {**aux_stat, "aux_mode": "recompute"}
        # ② 回报 / advantage：`critic=none` ⇒ 老路径（`A = G`，逐位不变）；
        #    `critic=vsmall` ⇒ V 统一算一次 → GAE(γ,λ)，价值目标 `R^λ = A + V`
        v_all = r_target = None
        _adv_std_env = None
        sigma, ret_std = 1.0, None
        if critic_ == "none":
            g_eff = compute_returns({**cols, "reward": r_eff}, gamma=gamma, lam=lam)  # CPU float64
            # ③ 座位诊断：**环境**回报（aux 不反对称，会破坏 §7.2.2 的符号检查）+ 含 aux 一起记
            g_env = compute_returns({**cols, "reward": r_env}, gamma=gamma, lam=lam)  # CPU float64
            v_stat: dict[str, Any] = {"critic": "none", "gae_lam": float(lam),
                                      "loss_v": None, "explained_var": None,
                                      "v_mean": None, "v_std": None, "clip_vloss": None,
                                      "ret_norm": bool(ret_norm), "ret_std": None, "sigma": None,
                                      "vf_detach": bool(vf_detach),
                                      "v_target_std": None, "loss_v_scaled": None,
                                      "vf_grad_ratio": None}
        else:
            # **M14b**：回报归一化（σ = 本批 MC 回报 std，一次、标量）。`ret_norm=False` ⇒ σ≡1.0，
            # `r_eff / 1.0` 与 `g * 1.0` 都是**精确恒等** ⇒ 与改动前逐位相同。
            if bool(ret_norm):
                g_mc = compute_returns({**cols, "reward": r_eff}, gamma=gamma, lam=1.0)
                ret_std = float(g_mc.std(unbiased=False))
                sigma = max(ret_std, 1e-6)
            v_all = self._values_of(cols)                              # CPU float64 ×1
            g_eff = compute_gae({**cols, "reward": r_eff / sigma}, v_all, gamma=gamma, lam=lam)
            g_env = compute_gae({**cols, "reward": r_env / sigma}, v_all, gamma=gamma, lam=lam)
            g_env = g_env * sigma                                      # 诊断口径还原成 HP 单位
            #: **纯环境奖励**（不含 r_aux）算出来的 adv std —— 剂量带护栏的分母。
            #: 只有传了 `reward_env` 才算这一份（默认 None ⇒ 用 `g_env`，与改动前一致）。
            _adv_std_env = (
                float((compute_gae({**cols, "reward": _r_env_pure / sigma}, v_all,
                                   gamma=gamma, lam=lam) * sigma).std(unbiased=False))
                if _r_env_pure is not None else None)
            r_target = g_eff + v_all                                   # R^λ（归一化单位）
            v_stat = {"critic": critic_, "gae_lam": float(lam), "loss_v": None,
                      "explained_var": explained_var(v_all, r_target),
                      "v_mean": float(v_all.mean()),
                      "v_std": float(v_all.std(unbiased=False)),
                      "clip_vloss": (None if clip_vloss is None else float(clip_vloss)),
                      "ret_norm": bool(ret_norm), "ret_std": ret_std,
                      "vf_detach": bool(vf_detach),
                      "sigma": (float(sigma) if ret_std is not None else None),
                      "v_target_std": float(r_target.std(unbiased=False)),
                      "loss_v_scaled": None, "vf_grad_ratio": None}
        seat = cols["seat"].cpu()        # ⚠️ g_* 是 CPU 张量（compute_returns 在 CPU 上累加）⇒ 掩码也要 CPU
        m0, m1 = seat == 0, seat == 1
        n0, n1 = int(m0.sum()), int(m1.sum())
        # `adv_*` 报**原始单位**（= 归一化单位 × σ）⇒ 与对照臂（σ≡1）**可比**；
        # `adv_*_scaled` 是归一化单位（= 真正喂给 batch 归一化的那一份）
        g_eff_raw = g_eff * sigma
        class_adv = class_advantage_summary(g_eff_raw, cols["macro_id"],
                                            self.policy.macro_classes)
        log: dict[str, Any] = {
            "n": n,
            "epochs": int(epochs), "n_minibatch": int(minibatch), "applied": bool(apply),
            "head_stats": bool(getattr(self.policy, "head_stats", False)),
            "engine": str(engine), **aux_stat, **v_stat,
            # **M13**：board 的**存储** dtype（fp32/fp16）；计算永远是 fp32
            "board_dtype": str(getattr(buf, "board_dtype", "fp32")),
            "adv_mean": float(g_eff_raw.mean()),
            "adv_std": float(g_eff_raw.std(unbiased=False)),
            "class_adv_raw": class_adv,
            #: **只用 `r_env`（不含 r_aux）算的 adv std**（HP 单位）。用途：剂量带护栏
            #: `100·r_aux_std / adv_std_env`。为什么不能拿 `adv_std` 当分母：r_aux 进了 return ⇒
            #: 它自己会把 `adv_std` 抬高 ⇒ 比值被自己的剂量"稀释"（E22 实测 β=4/8/12/20 全是 ~5%）。
            "adv_std_env": (_adv_std_env if _adv_std_env is not None
                            else float(g_env.std(unbiased=False))),
            "adv_mean_scaled": float(g_eff.mean()),
            "adv_std_scaled": float(g_eff.std(unbiased=False)),
            "adv_mean_seat0": float(g_env[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1": float(g_env[m1].mean()) if n1 else float("nan"),
            "adv_std_seat0": float(g_env[m0].std(unbiased=False)) if n0 > 1 else float("nan"),
            "adv_std_seat1": float(g_env[m1].std(unbiased=False)) if n1 > 1 else float("nan"),
            "adv_mean_seat0_eff": float(g_eff_raw[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1_eff": float(g_eff_raw[m1].mean()) if n1 else float("nan"),
            "n_seat0": n0, "n_seat1": n1, "seat_imbalance": abs(n0 - n1) / float(n)}
        if n0 and n1:                       # 两座 A_mean 必须符号相反（核对 diff 符号约定）
            log["seat_sign_opposite"] = bool(np.sign(log["adv_mean_seat0"])
                                             * np.sign(log["adv_mean_seat1"]) < 0)
            # ⚠️ 若 `adv_mean_seat*_eff` **同号且 |差| 大**，说明 aux 把两座的相对偏移改了 ⇒
            #    这才是唯一需要"按座位归一化"的情形（设计 §7.2.2 的第三种口径）。
            log["seat_eff_same_sign"] = bool(np.sign(log["adv_mean_seat0_eff"])
                                             * np.sign(log["adv_mean_seat1_eff"]) > 0)
        # ④ batch 级归一化（去共模 + 统一尺度；**不按座位**，那会改两座相对权重）—— M14 不变
        adv = ((g_eff - g_eff.mean()) / (g_eff.std(unbiased=False) + 1e-8)).float()
        if update_decisions_per_iter:
            update_rows = balanced_update_indices(cols["seat"].cpu().numpy(),
                                                   update_decisions_per_iter,
                                                   int(update_decisions_seed))
            update_sample_n = int(update_rows.numel())
            update_sample_seats = cols["seat"].cpu()[update_rows]
            update_sample_n0 = int((update_sample_seats == 0).sum())
            update_sample_n1 = int((update_sample_seats == 1).sum())
            log.update({"n_full": n, "update_sample_n": update_sample_n,
                        "update_sample_n_seat0": update_sample_n0,
                        "update_sample_n_seat1": update_sample_n1,
                        "update_sample_seed": int(update_decisions_seed)})
        log["adv_mean_after_norm"] = float(adv.mean())
        # Counterfactual actor subset is joined from per-game side stats by the
        # existing (game_id, seat, round) columns. It deliberately does not add
        # fields to RolloutBuffer's schema.
        cf_mask_cpu: torch.Tensor | None = None
        cf_adv_scaled_cpu: torch.Tensor | None = None
        cf_count = 0
        if cf_mode != "off":
            t_cf_join = time.perf_counter()
            samples_by_key: dict[tuple[int, int, int], float | None] = {}
            side_stats = list(cf_advantage_stats or ())
            row_keys: dict[tuple[int, int, int], list[int]] = {}
            for ix, (gid, st, rnd) in enumerate(zip(cols["game_id"].cpu().tolist(),
                                                     cols["seat"].cpu().tolist(),
                                                     cols["round"].cpu().tolist())):
                row_keys.setdefault((int(gid), int(st), int(rnd)), []).append(ix)
            buffer_gids = {key[0] for key in row_keys}
            stats_gids = {int(g["game_id"]) for g in side_stats if "game_id" in g}
            if stats_gids != buffer_gids:
                raise ValueError("counterfactual per-game stats do not cover the buffer game ids: "
                                 f"stats-only={sorted(stats_gids - buffer_gids)[:8]}, "
                                 f"buffer-only={sorted(buffer_gids - stats_gids)[:8]}")
            for game in side_stats:
                if "game_id" not in game:
                    raise ValueError("counterfactual stats entry missing game_id")
                gid = int(game["game_id"])
                if "cf_advantage_samples" not in game:
                    raise ValueError(f"game_id={gid}: missing cf_advantage_samples in {cf_mode} mode")
                rows = game["cf_advantage_samples"]
                if not isinstance(rows, (list, tuple)):
                    raise ValueError(f"game_id={gid}: cf_advantage_samples must be a list")
                for rec in rows:
                    if not isinstance(rec, (list, tuple)) or len(rec) != 3:
                        raise ValueError(f"game_id={gid}: malformed cf_advantage_samples record {rec!r}")
                    seat_i, round_i, raw = rec
                    key = (gid, int(seat_i), int(round_i))
                    if key[1] not in (0, 1):
                        raise ValueError(f"invalid counterfactual seat in key={key}")
                    if key in samples_by_key:
                        raise ValueError(f"duplicate counterfactual sample key={key}")
                    if cf_mode == "gae":
                        if raw is not None:
                            raise ValueError(f"gae sample key={key} must carry raw=None")
                        samples_by_key[key] = None
                    else:
                        if raw is None or not math.isfinite(float(raw)):
                            raise ValueError(f"h16 sample key={key} requires a finite raw advantage")
                        samples_by_key[key] = float(raw)
            cf_mask_cpu = torch.zeros(n, dtype=torch.bool)
            cf_raw_cpu = torch.zeros(n, dtype=torch.float64)
            for key, raw in samples_by_key.items():
                matches = row_keys.get(key, ())
                if len(matches) != 1:
                    raise ValueError(f"counterfactual key={key} joined {len(matches)} buffer rows; expected exactly one")
                ix = matches[0]
                cf_mask_cpu[ix] = True
                cf_raw_cpu[ix] = float(g_eff[ix]) if raw is None else float(raw)
            cf_count = int(cf_mask_cpu.sum())
            cf_std = float(g_eff.std(unbiased=False))
            cf_denom = cf_std + 1e-8
            cf_adv_scaled_cpu = (cf_raw_cpu - g_eff.mean()) / cf_denom
            seat_rows = cols["seat"].cpu()
            macro_rows = cols["macro_id"].cpu()
            class_coverage: dict[str, int] = {}
            seat_coverage = {"0": 0, "1": 0}
            for ix in torch.nonzero(cf_mask_cpu, as_tuple=False).flatten().tolist():
                ss, mm = int(seat_rows[ix]), int(macro_rows[ix])
                seat_coverage[str(ss)] += 1
                class_id = int(self.policy.macro_classes[mm])
                class_coverage[str(class_id)] = class_coverage.get(str(class_id), 0) + 1
            finite_raw = [v for v in samples_by_key.values() if v is not None]
            elapsed_join = time.perf_counter() - t_cf_join
            cf_seconds = [float(g["cf_advantage_seconds"]) for g in side_stats
                          if g.get("cf_advantage_seconds") is not None]
            cf_branches = [int(g["cf_advantage_branches"]) for g in side_stats
                           if g.get("cf_advantage_branches") is not None]
            log.update({"cf_advantage_mode": cf_mode, "cf_advantage_samples": cf_count,
                        "cf_advantage_coverage": cf_count / float(n),
                        "cf_advantage_seat_coverage": seat_coverage,
                        "cf_advantage_class_coverage": class_coverage,
                        "cf_advantage_raw_mean": (float(np.mean(finite_raw)) if finite_raw else None),
                        "cf_advantage_raw_std": (float(np.std(finite_raw)) if finite_raw else None),
                        "cf_advantage_raw_min": (float(np.min(finite_raw)) if finite_raw else None),
                        "cf_advantage_raw_max": (float(np.max(finite_raw)) if finite_raw else None),
                        "cf_advantage_gae_scale": cf_std,
                        "cf_advantage_join_seconds": elapsed_join,
                        "cf_advantage_seconds": float(sum(cf_seconds)) if cf_seconds else None,
                        "cf_advantage_branches": int(sum(cf_branches)) if cf_branches else None})
            if cf_count:
                cf_adv_scaled_cpu = cf_adv_scaled_cpu.float()
            else:
                # Empty selection is explicitly the legacy actor objective.
                cf_mask_cpu = None
                cf_adv_scaled_cpu = None
        adv = adv.to(self.device)        # ⚠️ GPU 上 update 时 adv 必须与 logits 同设备
        if cf_mask_cpu is not None:
            cf_mask_all = cf_mask_cpu.to(self.device)
            cf_adv_all = cf_adv_scaled_cpu.to(self.device)
        else:
            cf_mask_all = cf_adv_all = None
        rt32 = None if r_target is None else r_target.float().to(self.device)   # 价值目标（常数）
        vold32 = None if v_all is None else v_all.float().to(self.device)       # 裁剪价值损失用
        # **M14b**：`vf_grad_ratio` = ‖∂(vf_coef·loss_v)/∂θ_shared‖ / ‖∂loss_pi/∂θ_shared‖
        # （在**第一个 minibatch** 上用 `autograd.grad` 各取一次；代价 ≈ 2 次额外反传）
        shared = [p for p in self.policy.enc.parameters() if p.requires_grad]
        vf_grad_ratio: float | None = None
        if critic_ == "vsep":
            # V 走独立骨干 ⇒ 策略骨干的空间里"价值梯度"**结构上**是 0（不是测出 0，而是没有共享参数）
            vf_grad_ratio = 0.0
        first_mb = True

        # ⑤ 每 epoch 打乱一次；minibatch 用**同一批下标**取状态与 logp_old（B1）
        self.policy.eval()
        gen = torch.Generator().manual_seed(self.seed)
        mb_size = max(1, min(int(minibatch), update_sample_n))
        if update_decisions_per_iter:
            log["update_optimizer_steps"] = int(epochs) * (
                (update_sample_n + mb_size - 1) // mb_size)
        ratios, kls, ents, losses, grads, losses_v, losses_vs = [], [], [], [], [], [], []
        for _epoch in range(int(epochs)):
            perm = torch.randperm(update_sample_n, generator=gen)
            for start in range(0, update_sample_n, mb_size):
                local_rows = perm[start:start + mb_size]
                indices = local_rows if update_rows is None else update_rows[local_rows]
                mb = indices.to(self.device)
                bias_mb = None if bias_all is None else bias_all[mb]
                entities_mb = cols["entities"][mb] if "entities" in cols else None
                if critic_ in ("none", "vsep"):
                    board_mb = cols["board"][indices].to(self.device) if quiet else cols["board"][mb]
                    stats_mb = cols["stats"][mb]
                    future_mb = {k: source[k][indices].to(self.device)
                                 for k in RolloutBuffer.FUTURE_COLUMNS} if quiet else {}
                    logp, logp_taken = logprobs_by_macro(
                        self.policy, board_mb, stats_mb,
                        cols["avail_mask"][mb], cols["macro_id"][mb], class_bias=bias_mb,
                        entities=entities_mb, **future_mb)
                    del future_mb
                    v_mb = None
                    if critic_ == "vsep":
                        v_mb = self.policy.forward_value({"board": board_mb, "stats": stats_mb})
                else:                            # critic：**一次**前向同时出 logits 与 V（共享特征）
                    x = self.policy.features(cols["board"][mb], cols["stats"][mb])
                    _lg = self.policy.head_logits(x)
                    if bias_mb is not None:      # 变体 B：与 rollout 同一份偏置
                        _lg = _lg + bias_mb
                    logp = masked_log_softmax(_lg, cols["avail_mask"][mb])
                    logp_taken = logp.gather(1, cols["macro_id"][mb].view(-1, 1).long()
                                             ).squeeze(1)
                    v_mb = self.policy.value_logits(x, detach=bool(vf_detach))
                log_ratio = logp_taken - cols["logp_old"][mb]
                ratio = torch.exp(log_ratio)
                a = adv[mb]
                surr = torch.min(ratio * a,
                                 torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a)
                l_pi = -surr.mean()
                if cf_mask_all is not None:
                    l_pi = 0.95 * l_pi
                    cf_mb_mask = cf_mask_all[mb]
                    if bool(cf_mb_mask.any()):
                        # Horvitz-style minibatch scaling reproduces a mean over
                        # the global sampled subset, even when only a few rows
                        # land in this minibatch. Non-sampled rows remain in the
                        # 95% full GAE objective.
                        cf_a = cf_adv_all[mb][cf_mb_mask]
                        cf_ratio = ratio[cf_mb_mask]
                        cf_surr = torch.min(cf_ratio * cf_a,
                                            torch.clamp(cf_ratio, 1.0 - clip, 1.0 + clip) * cf_a)
                        cf_obj = -cf_surr.sum() * (float(n) /
                                                   (float(cf_count) * max(1, len(mb))))
                        l_pi = l_pi + 0.05 * cf_obj
                    # A locally empty minibatch contributes only the 95% full-batch term.
                ent = masked_entropy(logp, cols["avail_mask"][mb]).mean()
                loss = l_pi - float(ent_coef) * ent
                if v_mb is not None:             # **M14**：`loss = loss_pi + vf_coef·0.5·MSE(V, R^λ)`
                    v_err = v_mb - rt32[mb]
                    if clip_vloss is not None and float(clip_vloss) > 0.0:
                        v_clip = vold32[mb] + torch.clamp(v_mb - vold32[mb],
                                                          -float(clip_vloss), float(clip_vloss))
                        l_v = 0.5 * torch.max(v_err ** 2, (v_clip - rt32[mb]) ** 2).mean()
                    else:
                        l_v = 0.5 * (v_err ** 2).mean()
                    l_vs = float(vf_coef) * l_v
                    loss = loss + l_vs
                    if first_mb and apply and shared and critic_ != "vsep":
                        # **M14b 机制读数**：价值项与策略项**各自**在共享骨干上的梯度范数比
                        # （`critic=vsep` 时"共享参数集合"是空的 ⇒ 结构上恒为 0.0，不测）
                        try:
                            gp = torch.autograd.grad(l_pi, shared, retain_graph=True,
                                                     allow_unused=True)
                            gv = torch.autograd.grad(l_vs, shared, retain_graph=True,
                                                     allow_unused=True)
                            npn = sum(float(g.detach().pow(2).sum()) for g in gp
                                      if g is not None) ** 0.5
                            nvn = sum(float(g.detach().pow(2).sum()) for g in gv
                                      if g is not None) ** 0.5
                            vf_grad_ratio = nvn / max(npn, 1e-12)
                        except Exception:        # noqa: BLE001 —— 读数失败不影响训练
                            vf_grad_ratio = None
                    losses_vs.append(float(l_vs.detach()))
                if apply:
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grads.append(float(torch.nn.utils.clip_grad_norm_(self.params,
                                                                      self.max_grad_norm)))
                    self.opt.step()
                ratios.append(ratio.detach())
                kls.append(float(((ratio.detach() - 1.0) - log_ratio.detach()).mean()))
                ents.append(float(ent.detach()))
                losses.append(float(l_pi.detach()))
                if v_mb is not None:
                    losses_v.append(float(l_v.detach()))
                first_mb = False

        all_ratio = torch.cat(ratios).double()
        dev = (all_ratio - 1.0).abs()
        log.update({"ratio_p50": float(torch.quantile(all_ratio, 0.50)),
                    "ratio_p99": float(torch.quantile(all_ratio, 0.99)),
                    "ratio_dev_max": float(dev.max()),
                    "clip_frac": float((dev > clip).double().mean()),
                    "approx_kl": float(np.mean(kls)),      # k3 估计量（非负）
                    "entropy": float(np.mean(ents)), "loss_pi": float(np.mean(losses)),
                    "loss_v": float(np.mean(losses_v)) if losses_v else None,
                    "loss_v_scaled": float(np.mean(losses_vs)) if losses_vs else None,
                    "vf_grad_ratio": vf_grad_ratio,
                    "grad_norm": float(np.mean(grads)) if grads else None})
        return log

# ─── 7. 合成 buffer / 自检 / dry-run ─────────────────────────────────────
def make_synthetic_buffer(policy: Policy, n_samples: int, *, seed: int = 0, game_len: int = 8,
                          stats_dim: int = 42,
                          board_shape: tuple[int, int, int] = BOARD_SHAPE) -> RolloutBuffer:
    """合成 buffer（**不碰引擎**）：`logp_old` 由当前 policy 现算；座位每局内交替；奖励取 [-3,3]
    整数 ⇒ T4 的望远镜恒等式可逐位精确。
    """
    g = torch.Generator().manual_seed(int(seed))
    n, m = int(n_samples), int(policy.n_macro)
    hold_slot = policy.macro_classes.index(HOLD_CLS)
    boards = torch.randn((n,) + tuple(board_shape), generator=g)
    stats = torch.randn(n, int(stats_dim), generator=g)
    avail = torch.rand(n, m, generator=g) < 0.5
    avail[:, hold_slot] = True                    # HOLD 恒在
    few = avail.sum(dim=1) < 2
    if bool(few.any()):                           # 至少两个可选，logits 才有意义
        avail[few, (hold_slot + 1) % m] = True
    macro_id = torch.multinomial(avail.float() / avail.float().sum(dim=1, keepdim=True),
                                 1, generator=g).squeeze(1)
    obs = {}
    if policy.arch == "hybrid":
        from my_ai.az_intent.ppo_hybrid_observation import ENTITY_SHAPE

        obs["entities"] = torch.zeros((n,) + ENTITY_SHAPE)
    if policy.quiet_future:
        obs["future_board"] = torch.randn(n, 16, 28, 19, 19, generator=g, dtype=torch.float16)
        obs["future_stats"] = torch.randn(n, 16, 42, generator=g, dtype=torch.float16)
        obs["future_valid"] = torch.arange(16) < torch.randint(1, 17, (n, 1), generator=g)
    with torch.no_grad():
        _logp, taken = logprobs_by_macro(policy, boards, stats, avail, macro_id, **obs)
    pos = torch.arange(n) % max(1, int(game_len))
    return RolloutBuffer.from_arrays(
        {"board": boards, "stats": stats, "player": pos % 2, "seat": pos % 2,
         "macro_id": macro_id, "avail_mask": avail, "logp_old": taken.double(),
         "reward": torch.randint(-3, 4, (n,), generator=g).double(),
         "round": pos, "game_id": torch.arange(n) // max(1, int(game_len)), **obs})

def _run_selftest(argv: Sequence[str] | None = None) -> int:
    path = _REPO_ROOT / "code" / "test_match" / "test_ppo_v3.py"
    spec = importlib.util.spec_from_file_location("_ppo_v3_selftest", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载单测：{path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(list(argv or [])))

def dry_run(args: argparse.Namespace) -> int:
    """合成 buffer 跑 `iters` 个 iter：核对日志字段、热启逐位、`ratio@epoch0=1`、aux 统计。"""
    t0, ckpt = time.time(), Path(args.ckpt)
    head_mlp = int(getattr(args, "head_mlp", HEAD_MLP_DEFAULT) or 0)
    critic = str(getattr(args, "critic", CRITIC_DEFAULT) or CRITIC_DEFAULT)
    lam = float(getattr(args, "gae_lam", 1.0) or 1.0)
    check_critic_lam(critic, lam)             # lam<1 & critic=none ⇒ 这里就 raise
    if args.tiny or not ckpt.exists():
        if not args.tiny:
            print(f"[dry-run] ⚠️ 找不到 {ckpt} ⇒ 退回 tiny backend（不热启）", flush=True)
        pol = Policy(backend="tiny", seed=0, head_mlp=head_mlp, critic=critic)
    else:
        cs = torch.load(str(ckpt), map_location="cpu", weights_only=False)["class_state"]
        pol = Policy(ckpt_path=ckpt, warm_start=True, seed=0, head_mlp=head_mlp, critic=critic)
        last = len(pol.enc.resblocks) - 1
        pairs = {"initial_conv.0.weight": pol.enc.initial_conv[0].weight,
                 "resblocks.0.conv1.weight": pol.enc.resblocks[0].conv1.weight,
                 f"resblocks.{last}.conv2.weight": pol.enc.resblocks[-1].conv2.weight,
                 "stats_mlp.0.weight": pol.enc.stats_mlp[0].weight,
                 "policy_base.0.weight": pol.enc.policy_base[0].weight}
        parity = {k: bool(torch.equal(v.detach().cpu(), cs[k].cpu())) for k, v in pairs.items()}
        print(f"[dry-run] 热启逐位相同 = {parity}；head_stats = {pol.head_stats}；骨干全冻结 = "
              f"{all(not p.requires_grad for p in pol.enc.parameters())}", flush=True)
    print(f"[dry-run] macro = {len(pol.macro_classes)} 类；allowed = {len(allowed_classes())} 类；"
          f"M = {pol.n_macro}；head_stats = {pol.head_stats}；head_mlp = {pol.head_mlp}；"
          f"critic = {pol.critic}；gae_lam = {lam}；"
          f"参数 = {pol.param_counts()}；"
          f"aux λ = {aux_lambda()}；POS_SOURCE = {pos_source()}；POS_RERANK = {pos_rerank()}",
          flush=True)
    aux = AuxReward()
    print(f"[dry-run] {aux.note}（合成 buffer ⇒ engine = synthetic，不涉及引擎）", flush=True)
    trainer, logs = PPOTrainer(pol, seed=7), []
    for it in range(int(args.iters)):
        buf = make_synthetic_buffer(pol, int(args.batch), seed=1000 + it)
        log = trainer.update(buf, epochs=int(args.epochs), minibatch=int(args.batch),
                             apply=not args.no_step, aux=aux, engine="synthetic",
                             critic=critic, lam=lam,
                             update_decisions_per_iter=int(args.update_decisions_per_iter),
                             update_decisions_seed=(int(args.seed) + it
                                                    if int(args.update_decisions_per_iter) else None))
        missing = [k for k in REQUIRED_LOG_FIELDS if k not in log]
        if missing:
            raise AssertionError(f"iter{it}: 日志缺字段 {missing}")
        logs.append(log)
        print(f"[dry-run] iter{it} " + json.dumps(
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in log.items()},
            ensure_ascii=False), flush=True)
    print(f"\n[dry-run] 日志字段（{len(REQUIRED_LOG_FIELDS)} 个，全部存在）："
          f"{', '.join(REQUIRED_LOG_FIELDS)}", flush=True)
    devs = [round(l["ratio_dev_max"], 8) for l in logs]
    seat_means = [(round(l["adv_mean_seat0"], 3), round(l["adv_mean_seat1"], 3)) for l in logs]
    seat_eff = [(round(l["adv_mean_seat0_eff"], 3), round(l["adv_mean_seat1_eff"], 3))
                for l in logs]
    print(f"[dry-run] ratio_dev_max = {devs}；分座位 A_mean(环境) = {seat_means}；"
          f"(含 aux) = {seat_eff}；aux/|r| = {[round(l['aux_over_r'], 4) for l in logs]}", flush=True)
    if args.log:
        with open(args.log, "w", encoding="utf-8") as fh:
            for it, log in enumerate(logs):
                fh.write(json.dumps({"iter": it, **log}, ensure_ascii=False) + "\n")
        print(f"[dry-run] 日志已写 {args.log}", flush=True)
    print(f"[dry-run] done in {time.time() - t0:.1f}s；warm_start={not args.tiny}", flush=True)
    return 0

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PPO v3 · M0 训练器（aux reward + mask 后 logπ + MC-PPO；位置层见 ppo_v3_pos）")
    ap.add_argument("--selftest", action="store_true", help="跑 code/test_match/test_ppo_v3.py")
    ap.add_argument("--dry-run", action="store_true", help="合成 buffer 跑几个 iter，核对日志字段")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--update-decisions-per-iter", type=int, default=0,
                    help="0=use every synthetic row; positive even=balanced per-seat sample")
    ap.add_argument("--seed", type=int, default=7,
                    help="base seed for deterministic dry-run decision sampling")
    ap.add_argument("--tiny", action="store_true", help="用廉价编码器（不热启）")
    ap.add_argument("--no-step", action="store_true", help="不 apply（不 backward/step）")
    ap.add_argument("--no-aux", action="store_true", help=f"关掉 aux reward（等价 {AUX_ENV}=0）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--head-mlp", type=int, default=HEAD_MLP_DEFAULT, choices=HEAD_MLP_CHOICES,
                    help="0 = 原线性头（默认）；64 = **零初始化残差 MLP 头**（M9；与 0 逐位等价）")
    ap.add_argument("--critic", default=CRITIC_DEFAULT, choices=CRITICS,
                    help="none（默认，= 老行为 A=G）；vsmall = 加 value head + GAE（M14）")
    ap.add_argument("--gae-lam", type=float, default=1.0,
                    help="GAE 的 λ（默认 1.0 = 纯 MC；critic=vsmall 时建议 0.95）。"
                         "λ<1 且 critic=none ⇒ 报错")
    ap.add_argument("--log", default="", help="把 dry-run 的日志写成 JSONL")
    args, rest = ap.parse_known_args(argv)
    if int(args.update_decisions_per_iter) < 0 or int(args.update_decisions_per_iter) % 2:
        ap.error("--update-decisions-per-iter must be zero or a positive even integer")
    torch.set_num_threads(1)          # 纪律：单线程（不需要 GPU）
    for _s in (sys.stdout, sys.stderr):      # 控制台默认 GBK ⇒ ✓/−/⇒ 会 UnicodeEncodeError
        try: _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass               # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
    if args.no_aux:
        os.environ[AUX_ENV] = "0"
    if args.selftest:
        return _run_selftest(rest)
    if args.dry_run:
        return dry_run(args)
    ap.print_help()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
