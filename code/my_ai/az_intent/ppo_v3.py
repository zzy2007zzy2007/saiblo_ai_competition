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
    "board_dtype")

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
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail_mask)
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
    """

    def __init__(self, macro_classes_: Sequence[int] | None = None, *,
                 ckpt_path: str | os.PathLike | None = None, warm_start: bool | None = None,
                 backbone_trainable: bool = False, head_stats: bool = True,
                 backend: str = "full", stats_dim: int = 42,
                 arch: str = "bb", small_ch: int | None = None, small_conv: int | None = None,
                 small_dropout: float | None = None,
                 head_mlp: int = HEAD_MLP_DEFAULT,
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
        self.device = torch.device(device)
        if self.arch == "small":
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
        if self.head_stats:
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
        self.to(self.device)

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

    def forward(self, obs: Any) -> torch.Tensor:
        """`obs` = `{"board": (B,28,19,19), "stats": (B,S)}` ⇒ logits `(B, M)`；单样本 ⇒ `(M,)`。"""
        board, stats = (obs["board"], obs["stats"]) if isinstance(obs, dict) else (obs[0], obs[1])
        board = torch.as_tensor(board, dtype=torch.float32)
        stats = torch.as_tensor(stats, dtype=torch.float32)
        single = board.dim() == 3
        if single:
            board, stats = board.unsqueeze(0), stats.unsqueeze(0)
        board_emb, stats_emb = self.encode_parts(board, stats)
        x = torch.cat([board_emb, stats_emb], dim=-1) if self.head_stats else board_emb
        logits = self.head_logits(x)
        return logits.squeeze(0) if single else logits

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

    def param_counts(self) -> dict[str, int]:   # 骨干大、头小（冻结骨干 ⇒ 只训 ~3k 参数）
        n_lin = int(sum(p.numel() for p in self.class_head.parameters()))
        n_res = (0 if self.class_head_mlp is None
                 else int(sum(p.numel() for p in self.class_head_mlp.parameters())))
        return {"backbone": int(sum(p.numel() for p in self.enc.parameters())),
                "trainable": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
                "total": int(sum(p.numel() for p in self.parameters())),
                "head_linear": n_lin, "head_mlp_branch": n_res, "head": n_lin + n_res,
                "n_macro": int(self.n_macro)}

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
    #: **默认真源**（fp32 board）；实例的实际 dtype 在 `self.dtypes`（M13 之后**不要**再直接吃类属性）
    DTYPES = {"board": torch.float32, "stats": torch.float32, "player": torch.int64,
              "seat": torch.int64, "macro_id": torch.int64, "avail_mask": torch.bool,
              "logp_old": torch.float32, "reward": torch.float64, "round": torch.int64,
              "game_id": torch.int64, "q_center": torch.float64}
    def __init__(self, n_macro: int, *, board_dtype: str = "fp32",
                 resources: Sequence[Any] | None = None):
        self.n_macro = int(n_macro)
        self.board_dtype = str(board_dtype).lower()
        self.dtypes = {**RolloutBuffer.DTYPES,
                       "board": board_torch_dtype(self.board_dtype)}   # ← 会校验取值
        #: 外部内存的所有者（shared memory 句柄等）：buffer 活着就**别让它们被 GC**
        self._res: list[Any] = list(resources or [])
        self._cols: dict[str, list[torch.Tensor]] = {
            k: [] for k in (self.COLUMNS + self.EXTRA_COLUMNS)}
        self._cache: dict[str, torch.Tensor] | None = None
    def add(self, *, board: Any, stats: Any, player: int, seat: int, macro_id: int,
            avail_mask: Any, logp_old: float, reward: float, round: int, game_id: int,
            q_center: float = 0.0) -> None:
        row = {"board": board, "stats": stats, "player": player, "seat": seat,
               "macro_id": macro_id, "avail_mask": avail_mask, "logp_old": logp_old,
               "reward": reward, "round": round, "game_id": game_id, "q_center": q_center}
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
            for k in (self.COLUMNS + self.EXTRA_COLUMNS):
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
def compute_returns(buf: "RolloutBuffer | dict[str, Any]", gamma: float = 1.0,
                    lam: float = 1.0) -> torch.Tensor:
    """`G_t`（**float64**）：`b≡0` ⇒ `A_t = G_t`；γ=1 即纯 MC `Σ_{k≥t} r_k`。按 `(game_id, seat)` 分轨迹
    ⇒ **跨局不串**；`λ<1` 需要 `V` 做 bootstrap ⇒ v3 直接拒绝（设计 §5.3.1 闸门未过）。
    """
    if abs(float(lam) - 1.0) > 1e-12:
        raise AssertionError(f"lam={lam} 需要 critic（v3 不训 critic）⇒ 只允许 lam==1.0")
    cols = buf.tensors() if isinstance(buf, RolloutBuffer) else dict(buf)
    rewards = [float(x) for x in torch.as_tensor(cols["reward"]).tolist()]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (gid, seat) in enumerate(zip(torch.as_tensor(cols["game_id"]).tolist(),
                                        torch.as_tensor(cols["seat"]).tolist())):
        groups.setdefault((int(gid), int(seat)), []).append(i)   # 跨局/跨座位绝不串
    out = torch.zeros(len(rewards), dtype=torch.float64)
    for idxs in groups.values():
        g = 0.0
        for i in reversed(idxs):
            g = rewards[i] + float(gamma) * g
            out[i] = g
    return out

# ─── 6. PPO 更新（B1 的正解写法） ──────────────────────────────────────────
class PPOTrainer:
    """`A = G`（`b≡0`）→ batch 级归一化 → 每 epoch 打乱一次 → 同下标取 `logp_old`。"""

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

    def update(self, buf: RolloutBuffer, epochs: int = 4, minibatch: int = 2048,
               clip: float = 0.2, ent_coef: float = 0.01, lr_head: float = 3e-4,
               apply: bool = True, gamma: float = 1.0, lam: float = 1.0,
               aux: AuxReward | None = None, aux_lam: float | None = None,
               engine: str = "unspecified") -> dict[str, Any]:
        """跑 `epochs` 个 epoch 返回日志 dict（字段见 `REQUIRED_LOG_FIELDS`）；`apply=False` 不 step。

        **aux 默认开启**（§5.4）：`r' = r + λ·(Q(s,a) − mean_{合法类}Q)`，进 return。
        **D-M2-2**：若 buffer 带 `q_center`（采集时算好的、λ-free）⇒ **不再跑 Q 网**
        （`r_eff = r_env + λ·q_center`），因此 **λ 可以在 update 时换**（扫描不重采）；
        否则退回 M0 的 `aux_for_buffer`（现算 Q；合成 buffer / M1 旧数据走这条）。
        `engine`：这批 rollout 的引擎标签（M1 传 `cpp_native`；与 `replay.json` 的 `engine` 同口径）。
        """
        for group in self.opt.param_groups:
            group["lr"] = float(lr_head)
        cols = {k: v.to(self.device) for k, v in buf.tensors().items()}
        n = int(cols["reward"].shape[0])
        if n == 0:
            raise ValueError("空 buffer")
        assert int(cols["avail_mask"].shape[-1]) == self.policy.n_macro, "buffer/policy 的 M 不一致"

        # ① aux 加到**环境奖励**上（进 return，不是 V-shaping）；同时保留 r_env 做座位诊断
        r_env = cols["reward"].double()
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
        g_eff = compute_returns({**cols, "reward": r_eff}, gamma=gamma, lam=lam)   # CPU float64
        # ② 座位诊断：**环境**回报（aux 不反对称，会破坏 §7.2.2 的符号检查）+ 含 aux 的口径一起记
        g_env = compute_returns({**cols, "reward": r_env}, gamma=gamma, lam=lam)   # CPU float64
        seat = cols["seat"].cpu()        # ⚠️ g_* 是 CPU 张量（compute_returns 在 CPU 上累加）⇒ 掩码也要 CPU
        m0, m1 = seat == 0, seat == 1
        n0, n1 = int(m0.sum()), int(m1.sum())
        log: dict[str, Any] = {
            "n": n, "epochs": int(epochs), "n_minibatch": int(minibatch), "applied": bool(apply),
            "head_stats": bool(getattr(self.policy, "head_stats", False)),
            "engine": str(engine), **aux_stat,
            # **M13**：board 的**存储** dtype（fp32/fp16）；计算永远是 fp32
            "board_dtype": str(getattr(buf, "board_dtype", "fp32")),
            "adv_mean": float(g_eff.mean()), "adv_std": float(g_eff.std(unbiased=False)),
            "adv_mean_seat0": float(g_env[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1": float(g_env[m1].mean()) if n1 else float("nan"),
            "adv_std_seat0": float(g_env[m0].std(unbiased=False)) if n0 > 1 else float("nan"),
            "adv_std_seat1": float(g_env[m1].std(unbiased=False)) if n1 > 1 else float("nan"),
            "adv_mean_seat0_eff": float(g_eff[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1_eff": float(g_eff[m1].mean()) if n1 else float("nan"),
            "n_seat0": n0, "n_seat1": n1, "seat_imbalance": abs(n0 - n1) / float(n)}
        if n0 and n1:                       # 两座 A_mean 必须符号相反（核对 diff 符号约定）
            log["seat_sign_opposite"] = bool(np.sign(log["adv_mean_seat0"])
                                             * np.sign(log["adv_mean_seat1"]) < 0)
            # ⚠️ 若 `adv_mean_seat*_eff` **同号且 |差| 大**，说明 aux 把两座的相对偏移改了 ⇒
            #    这才是唯一需要"按座位归一化"的情形（设计 §7.2.2 的第三种口径）。
            log["seat_eff_same_sign"] = bool(np.sign(log["adv_mean_seat0_eff"])
                                             * np.sign(log["adv_mean_seat1_eff"]) > 0)
        # ③ batch 级归一化（去共模 + 统一尺度；**不按座位**，那会改两座相对权重）
        adv = ((g_eff - g_eff.mean()) / (g_eff.std(unbiased=False) + 1e-8)).float()
        log["adv_mean_after_norm"] = float(adv.mean())
        adv = adv.to(self.device)        # ⚠️ GPU 上 update 时 adv 必须与 logits 同设备

        # ④ 每 epoch 打乱一次；minibatch 用**同一批下标**取状态与 logp_old（B1）
        self.policy.eval()
        gen = torch.Generator().manual_seed(self.seed)
        mb_size = max(1, min(int(minibatch), n))
        ratios, kls, ents, losses, grads = [], [], [], [], []
        for _epoch in range(int(epochs)):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, mb_size):
                mb = perm[start:start + mb_size].to(self.device)
                logp, logp_taken = logprobs_by_macro(
                    self.policy, cols["board"][mb], cols["stats"][mb],
                    cols["avail_mask"][mb], cols["macro_id"][mb])
                log_ratio = logp_taken - cols["logp_old"][mb]
                ratio = torch.exp(log_ratio)
                a = adv[mb]
                l_pi = -torch.min(ratio * a,
                                  torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a).mean()
                ent = masked_entropy(logp, cols["avail_mask"][mb]).mean()
                loss = l_pi - float(ent_coef) * ent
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

        all_ratio = torch.cat(ratios).double()
        dev = (all_ratio - 1.0).abs()
        log.update({"ratio_p50": float(torch.quantile(all_ratio, 0.50)),
                    "ratio_p99": float(torch.quantile(all_ratio, 0.99)),
                    "ratio_dev_max": float(dev.max()),
                    "clip_frac": float((dev > clip).double().mean()),
                    "approx_kl": float(np.mean(kls)),      # k3 估计量（非负）
                    "entropy": float(np.mean(ents)), "loss_pi": float(np.mean(losses)),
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
    with torch.no_grad():
        _logp, taken = logprobs_by_macro(policy, boards, stats, avail, macro_id)
    pos = torch.arange(n) % max(1, int(game_len))
    return RolloutBuffer.from_arrays(
        {"board": boards, "stats": stats, "player": pos % 2, "seat": pos % 2,
         "macro_id": macro_id, "avail_mask": avail, "logp_old": taken.double(),
         "reward": torch.randint(-3, 4, (n,), generator=g).double(),
         "round": pos, "game_id": torch.arange(n) // max(1, int(game_len))})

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
    if args.tiny or not ckpt.exists():
        if not args.tiny:
            print(f"[dry-run] ⚠️ 找不到 {ckpt} ⇒ 退回 tiny backend（不热启）", flush=True)
        pol = Policy(backend="tiny", seed=0, head_mlp=head_mlp)
    else:
        cs = torch.load(str(ckpt), map_location="cpu", weights_only=False)["class_state"]
        pol = Policy(ckpt_path=ckpt, warm_start=True, seed=0, head_mlp=head_mlp)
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
          f"参数 = {pol.param_counts()}；"
          f"aux λ = {aux_lambda()}；POS_SOURCE = {pos_source()}；POS_RERANK = {pos_rerank()}",
          flush=True)
    aux = AuxReward()
    print(f"[dry-run] {aux.note}（合成 buffer ⇒ engine = synthetic，不涉及引擎）", flush=True)
    trainer, logs = PPOTrainer(pol, seed=7), []
    for it in range(int(args.iters)):
        buf = make_synthetic_buffer(pol, int(args.batch), seed=1000 + it)
        log = trainer.update(buf, epochs=int(args.epochs), minibatch=int(args.batch),
                             apply=not args.no_step, aux=aux, engine="synthetic")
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
    ap.add_argument("--tiny", action="store_true", help="用廉价编码器（不热启）")
    ap.add_argument("--no-step", action="store_true", help="不 apply（不 backward/step）")
    ap.add_argument("--no-aux", action="store_true", help=f"关掉 aux reward（等价 {AUX_ENV}=0）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--head-mlp", type=int, default=HEAD_MLP_DEFAULT, choices=HEAD_MLP_CHOICES,
                    help="0 = 原线性头（默认）；64 = **零初始化残差 MLP 头**（M9；与 0 逐位等价）")
    ap.add_argument("--log", default="", help="把 dry-run 的日志写成 JSONL")
    args, rest = ap.parse_known_args(argv)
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
