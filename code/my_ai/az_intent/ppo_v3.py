"""PPO v3 · M0 —— 最小训练骨架：宏观动作 + 规则定位 + mask 后 logπ + MC-PPO。

设计 `docs/ppo_design_20261117.md`；交付说明/24 类语义表/规则 R0-R5
`docs/ppo_v3_m0_20261118.md`。只做"吃 buffer"的一半（不跑对弈、不接引擎）。

与老管线（`code/my_ai/ppo_train.py`，**未修改**）的三条结构性差异：
* **B1（致命）**：`logp_old` 是 buffer 的**一列**（rollout 时算好、与下标绑定）；update 里
  唯一的下标来源是 `perm`/`mb` ⇒ `board[mb]` 与 `logp_old[mb]` 同源 ⇒ epoch0 的 ratio 恒 1；
* **B2（重）**：`masked_log_softmax()` 是**唯一** logπ 入口，mask 在 softmax **之前**；
* **B3（重）**：单动作/回合；`macro_action_list()` 只给"类合法 **且** 落点存在"的动作，
  且每回合只有**被执行的那一个**进 buffer。

宏观动作默认 `(23 HOLD, 0 建塔, 17 闪电, 18 EMP, 19 偏转, 20 闪避, 1 升级)`，env
`AZAI_PPO_V3_MACRO` 可覆盖；位置全由**确定性规则**给 ⇒ 给定宏观动作 **op 唯一确定**
（位置不进 ratio、不产生梯度）。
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
for _p in (_REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ─── 常量 ───────────────────────────────────────────────────────────────────
NUM_CLASSES = 24                      # 0-22 动作类 + 23 = HOLD（= decoder.NUM_CLASSES）
HOLD_CLS, BUILD_CLS, DOWNGRADE_CLS = 23, 0, 16
SUPER_WEAPON_CLASSES = (17, 18, 19, 20)
TUPGRADE_CLASSES = tuple(range(1, 16))
BASE_UPGRADE_CLASSES = (21, 22)
MACRO_ENV = "AZAI_PPO_V3_MACRO"
# 默认集：HOLD + 建塔 + 4 种超武 + 一个升级代表类（HEAVY：BASIC 的一级升级、60 金币、最便宜）。
# 砍"塔型/升级细分变体"（单动作效应 <0.6 HP、|z|<0.5）；4 种超武全留（防御性动作可能被
# idle 续局的测法低估）—— 理由与免责见交付文档 §2.2。
DEFAULT_MACRO_CLASSES = (HOLD_CLS, BUILD_CLS, 17, 18, 19, 20, 1)
DEFAULT_CKPT = _REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"
BOARD_SHAPE = (28, 19, 19)
CLASS_SHORT: dict[int, str] = {                        # 24 类短名（全表见交付文档 §1）
    0: "BUILD_BASIC", 1: "UP_HEAVY", 2: "UP_HEAVY_PLUS", 3: "UP_ICE", 4: "UP_BEWITCH",
    5: "UP_QUICK", 6: "UP_QUICK_PLUS", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
    10: "UP_MORTAR_PLUS", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PRODUCER_FAST",
    14: "UP_PRODUCER_SIEGE", 15: "UP_PRODUCER_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
    18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
    23: "HOLD"}  # fmt: skip
REQUIRED_LOG_FIELDS: tuple[str, ...] = (
    "ratio_p50", "ratio_p99", "ratio_dev_max", "clip_frac", "approx_kl", "entropy",
    "loss_pi", "grad_norm", "adv_mean", "adv_std", "adv_mean_seat0", "adv_mean_seat1",
    "adv_std_seat0", "adv_std_seat1", "n_seat0", "n_seat1", "seat_imbalance",
    "adv_mean_after_norm", "n", "epochs", "n_minibatch", "applied")

# ─── 1. 宏观动作集 ──────────────────────────────────────────────────────────
def class_semantics(cls: int) -> str:
    if not 0 <= int(cls) < NUM_CLASSES:
        raise ValueError(f"类号越界：{cls}（合法 0..{NUM_CLASSES - 1}）")
    return CLASS_SHORT[int(cls)]

def _parse_macro_spec(raw: str) -> tuple[int, ...]:
    """`"23,0,17,1"` → `(23,0,17,1)`；写错就崩（不静默降级成默认集）。"""
    parts = [p.strip() for p in str(raw).replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{MACRO_ENV} 是空串；不设置即为默认 {DEFAULT_MACRO_CLASSES}")
    out: list[int] = []
    for p in parts:
        try:
            c = int(p)
        except ValueError as exc:
            raise ValueError(f"{MACRO_ENV}: 无法解析类号 {p!r}（要逗号分隔整数）") from exc
        if not 0 <= c < NUM_CLASSES:
            raise ValueError(f"{MACRO_ENV}: 类号 {c} 越界（要 0..{NUM_CLASSES - 1}）")
        if c in out:
            raise ValueError(f"{MACRO_ENV}: 类号 {c} 重复（{out}）")
        class_semantics(c)
        out.append(c)
    if HOLD_CLS not in out:
        raise ValueError(f"{MACRO_ENV}: 必须含 HOLD({HOLD_CLS})，否则回合无兜底动作")
    if not 2 <= len(out) <= 8:
        raise ValueError(f"{MACRO_ENV}: 宏观动作数 {len(out)} 不在 2..8（设计 §3.5 要 4~6）")
    return tuple(out)

def macro_classes() -> tuple[int, ...]:
    raw = os.environ.get(MACRO_ENV, "").strip()
    return _parse_macro_spec(raw) if raw else tuple(DEFAULT_MACRO_CLASSES)

def macro_names(macro_classes_: Sequence[int] | None = None) -> tuple[str, ...]:
    return tuple(class_semantics(c) for c in (macro_classes_ or macro_classes()))

# ─── 2. 落点规则 R0-R5（确定性：给定宏观动作 ⇒ op 唯一） ────────────────────
def rule_position(state: Any, player: int, cls: int,
                  position_mask: np.ndarray | None = None) -> tuple[int, int, int] | None:
    """类 → `(op_type, arg0, arg1)`（确定性；HOLD 或无落点 ⇒ `None`）；规则 R0-R5 见
    交付文档 §3.2，**返回引擎 op 口径**（建塔 op=11 而位置网通道=0）；`arg0/arg1` 随 op 变：
    建塔/超武 = `(x,y)`；升级 = `(tower_id, target_type)`；降级 = `(tower_id, -1)`；
    基地升级 = `(-1,-1)`。
    """
    from SDK.utils.constants import (HIGHLAND_CELLS, STRATEGIC_BUILD_ORDER, SUPER_WEAPON_STATS,
                                     OperationType, SuperWeaponType)
    from SDK.utils.geometry import hex_distance
    from my_ai.decoder import (CHANNEL_TO_SUPER_WEAPON, CHANNEL_TO_TOWER_TYPE,
                               SUPER_WEAPON_TO_OP_TYPE, make_position_masks, upgrade_step)

    cls, player = int(cls), int(player)
    if cls == HOLD_CLS:
        return None
    pm = position_mask if position_mask is not None else make_position_masks(state, player)
    if cls == BUILD_CLS:                                    # R1
        order = [(int(c[0]), int(c[1])) for c in STRATEGIC_BUILD_ORDER[player]]
        order += [(int(x), int(y)) for (x, y) in HIGHLAND_CELLS[player]]
        for (x, y) in order:
            if pm[BUILD_CLS, x, y]:
                return (int(OperationType.BUILD_TOWER), x, y)   # op=11，不是通道 0
        return None
    if cls in TUPGRADE_CLASSES:                             # R2
        # ⚠️ 只认**己方塔格**：`make_position_masks` 把空高地格对 ch=0..15 全置真，而空格上发的
        # 是 BUILD_TOWER(BASIC) ⇒ 不限制的话"升级"与"建塔"是同一个动作（交付文档 §1.1 坑②）。
        target = CHANNEL_TO_TOWER_TYPE[cls]
        for t in state.towers_of(player):
            if pm[cls, int(t.x), int(t.y)]:
                step = upgrade_step(t.tower_type, target)
                if step is not None:
                    return (int(OperationType.UPGRADE_TOWER), int(t.tower_id), int(step))
        return None
    if cls == DOWNGRADE_CLS:                                # R3：免费、退钱
        for t in state.towers_of(player):
            if pm[DOWNGRADE_CLS, int(t.x), int(t.y)]:
                return (int(OperationType.DOWNGRADE_TOWER), int(t.tower_id), -1)
        return None
    if cls in SUPER_WEAPON_CLASSES:                         # R4
        radius = int(SUPER_WEAPON_STATS[SuperWeaponType(cls - 16)].attack_range)  # 不硬编码 3
        enemies = [(int(a.x), int(a.y)) for a in state.ants_of(1 - player)]
        xs, ys = np.nonzero(pm[cls])
        best: tuple[tuple[int, int, int], int, int] | None = None
        for x, y in zip(xs.tolist(), ys.tolist()):
            hits = sum(1 for (ex, ey) in enemies if hex_distance(x, y, ex, ey) <= radius)
            key = (hits, -x, -y)                            # 敌蚁多优先；并列取 (x,y) 最小
            if best is None or key > best[0]:
                best = (key, x, y)
        if best is None:
            return None
        return (int(SUPER_WEAPON_TO_OP_TYPE[CHANNEL_TO_SUPER_WEAPON[cls]]), best[1], best[2])
    if cls in BASE_UPGRADE_CLASSES:                         # R5：无位置
        op = (OperationType.UPGRADE_GENERATION_SPEED if cls == 21
              else OperationType.UPGRADE_GENERATED_ANT)
        return (int(op), -1, -1)
    raise ValueError(f"类号 {cls} 没有落点规则（不该发生：0..23 已全覆盖）")

def rule_operation(state: Any, player: int, cls: int) -> Any:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    pos = rule_position(state, player, cls)
    if pos is None:
        return None
    op_type, a0, a1 = pos
    if op_type == int(OperationType.UPGRADE_TOWER):
        return Operation(OperationType(op_type), a0, a1)
    if op_type in (int(OperationType.DOWNGRADE_TOWER),
                   int(OperationType.UPGRADE_GENERATION_SPEED),
                   int(OperationType.UPGRADE_GENERATED_ANT)):
        return Operation(OperationType(op_type), a0)         # 无第二参数
    return Operation(OperationType(op_type), a0, a1)         # 建塔 / 超武：(x, y)

def macro_action_list(class_mask: np.ndarray, player: int, state: Any,
                      position_mask: np.ndarray | None = None,
                      macro_classes_: Sequence[int] | None = None,
                      ) -> list[tuple[int, int]]:
    """**只列当前合法且被允许的宏观动作** `[(macro_id, cls)]`（`macro_id` = logits 维序）：
    类被允许 + `class_mask[cls]` 真 + 落点有解。HOLD 恒在；闪电只在 `class_mask[17]` 真时出现。
    """
    from my_ai.decoder import make_position_masks

    cls_list = tuple(macro_classes_ or macro_classes())
    pm = position_mask if position_mask is not None else make_position_masks(state, int(player))
    out: list[tuple[int, int]] = []
    for macro_id, cls in enumerate(cls_list):
        if int(cls) == HOLD_CLS:                  # HOLD 恒在（不需要落点、class_mask 恒真）
            out.append((int(macro_id), HOLD_CLS))
            continue
        if not bool(class_mask[int(cls)]):
            continue
        if rule_position(state, player, int(cls), position_mask=pm) is None:
            continue
        out.append((int(macro_id), int(cls)))
    return out

# ─── 3. mask 后 logπ / 熵（B2 的正解） ─────────────────────────────────────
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
    safe = torch.where(mask, logp, torch.zeros_like(logp))
    return torch.where(mask, -torch.exp(safe) * safe, torch.zeros_like(logp)).sum(dim=-1)

def logprobs_by_macro(policy: "Policy", board: torch.Tensor, stats: torch.Tensor,
                      avail_mask: torch.Tensor, macro_id: torch.Tensor,
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail_mask)
    return logp, logp.gather(1, macro_id.view(-1, 1).long()).squeeze(1)

# ─── 4. 网络（热启 class_state + 新初始化线性头） ───────────────────────────
class _TinyBackbone(nn.Module):
    def __init__(self, stats_dim: int = 42, latent: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(28, latent, kernel_size=5, stride=4, padding=2)
        self.stats_mlp = nn.Sequential(nn.Linear(stats_dim, latent), nn.ReLU())
    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):
        return self.conv(board).mean(dim=[2, 3]), self.stats_mlp(stats)

class Policy(nn.Module):
    """宏观动作策略：热启的 `class_state` 编码器 + **新初始化**的线性头（M 路）。

    `backend="full"` 与 `checkpoints/posnet_A_k5_m32.pt['class_state']` 键名对齐 ⇒
    `strict=True` 逐位热启，骨干默认 `requires_grad=False`（D4：只训头 ≈ 128·M+1 参数）；
    `backend="tiny"` = 单测用的廉价编码器。**不用 `policy_dropout`** ⇒ 结构上没有
    rollout/update 分布不一致的入口（B6）。`head_stats=True` 时头输入拼上热启的 `stats_emb`：
    老类头只看 `board_emb`（`network.py:302`）⇒ 看不见金币/fireable，而"放不放闪电"由金币决定。
    """
    def __init__(self, macro_classes_: Sequence[int] | None = None, *,
                 ckpt_path: str | os.PathLike | None = None, warm_start: bool | None = None,
                 backbone_trainable: bool = False, head_stats: bool = True,
                 backend: str = "full", stats_dim: int = 42,
                 device: str = "cpu", seed: int = 0):
        super().__init__()
        self.macro_classes = tuple(int(c) for c in (macro_classes_ or macro_classes()))
        self.n_macro = len(self.macro_classes)
        self.head_stats, self.backend = bool(head_stats), str(backend)
        if self.backend not in ("full", "tiny"):
            raise ValueError(f"backend 只能是 full/tiny，收到 {backend!r}")
        warm = (self.backend == "full") if warm_start is None else bool(warm_start)
        if warm and self.backend == "tiny":
            raise ValueError("tiny backend 不支持热启（单测不需要）")
        self.device = torch.device(device)
        if self.backend == "tiny":
            self.hidden, self.enc = 16, _TinyBackbone(stats_dim=stats_dim, latent=16)
        else:
            self.enc = self._build_full_backbone(ckpt_path if warm else None, stats_dim)
            self.hidden = int(getattr(self.enc, "LATENT_DIM"))
        if not backbone_trainable:
            for p in self.enc.parameters():
                p.requires_grad_(False)
        self.class_head = nn.Linear(self.hidden * (2 if self.head_stats else 1), self.n_macro)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():                    # 近均匀起步（PPO 初值不该有强先验）
            self.class_head.weight.normal_(0.0, 0.01, generator=g)
            self.class_head.bias.zero_()
        self.to(self.device)
    @staticmethod
    def _ckpt_metadata(ckpt: dict) -> dict:
        """从 `class_state` 的形状/元数据反推架构（**不吃 env 开关**）。"""
        sd = ckpt["class_state"]
        return {"stats_dim": int(sd["stats_mlp.0.weight"].shape[1]),
                "latent_dim": int(sd["initial_conv.0.weight"].shape[0]),
                "num_resblocks": len([k for k in sd if k.startswith("resblocks.")
                                      and k.endswith("conv1.weight")]),
                "num_heads": int(ckpt.get("num_heads", 3)),
                "no_bn": bool(ckpt.get("no_bn", False)), "gn": bool(ckpt.get("gn", False)),
                "gn_groups": int(ckpt.get("gn_groups", 8))}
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
    def encode_parts(self, board: torch.Tensor, stats: torch.Tensor):
        """`(board_emb, stats_emb)`——热启的编码器（骨干默认冻结）。"""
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
        logits = self.class_head(torch.cat([board_emb, stats_emb], dim=-1)
                                 if self.head_stats else board_emb)
        return logits.squeeze(0) if single else logits
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]
    def param_counts(self) -> dict[str, int]:
        return {"backbone": int(sum(p.numel() for p in self.enc.parameters())),
                "trainable": int(sum(p.numel() for p in self.trainable_parameters())),
                "n_macro": int(self.n_macro)}

# ─── 5. buffer（按列存；只有被执行的动作进 buffer） ─────────────────────────
class RolloutBuffer:
    """按列存的 rollout 表（**一行 = 一个被执行过的决策**，B3 的正解）。

    列：`board, stats, player, seat, macro_id, avail_mask, logp_old, reward, round, game_id`；
    `logp_old` 是**一列**（B1 的正解：绝不在训练时按顺序重建）。
    """

    COLUMNS = ("board", "stats", "player", "seat", "macro_id", "avail_mask",
               "logp_old", "reward", "round", "game_id")
    DTYPES = {"board": torch.float32, "stats": torch.float32, "player": torch.int64,
              "seat": torch.int64, "macro_id": torch.int64, "avail_mask": torch.bool,
              "logp_old": torch.float32, "reward": torch.float64, "round": torch.int64,
              "game_id": torch.int64}
    def __init__(self, n_macro: int):
        self.n_macro = int(n_macro)
        self._cols: dict[str, list[torch.Tensor]] = {k: [] for k in self.COLUMNS}
        self._cache: dict[str, torch.Tensor] | None = None
    def add(self, *, board: Any, stats: Any, player: int, seat: int, macro_id: int,
            avail_mask: Any, logp_old: float, reward: float, round: int, game_id: int) -> None:
        row = {"board": board, "stats": stats, "player": player, "seat": seat,
               "macro_id": macro_id, "avail_mask": avail_mask, "logp_old": logp_old,
               "reward": reward, "round": round, "game_id": game_id}
        for k, v in row.items():
            self._cols[k].append(torch.as_tensor(v).to(self.DTYPES[k]).clone())
        self._cache = None
    @classmethod
    def from_arrays(cls, columns: dict[str, Any]) -> "RolloutBuffer":
        """由列式数组建（单测与合成 dry-run 用）。"""
        buf = cls(n_macro=int(torch.as_tensor(columns["avail_mask"]).shape[-1]))
        for i in range(int(torch.as_tensor(columns["reward"]).shape[0])):
            buf.add(**{k: columns[k][i] for k in cls.COLUMNS})
        return buf
    def __len__(self) -> int:
        return len(self._cols["reward"])
    def tensors(self) -> dict[str, torch.Tensor]:
        if self._cache is None:
            if len(self) == 0:
                raise ValueError("空 buffer")
            self._cache = {k: torch.stack(self._cols[k]).to(self.DTYPES[k]) for k in self.COLUMNS}
        return self._cache
    def __getattr__(self, name: str) -> torch.Tensor:
        if name in RolloutBuffer.COLUMNS:            # `buf.logp_old` 直接取列
            return self.tensors()[name]
        raise AttributeError(name)

# ─── 6. 回报（γ=1, λ=1 ⇒ 纯 MC；按 game_id+seat 分轨迹） ───────────────────
def compute_returns(buf: "RolloutBuffer | dict[str, Any]", gamma: float = 1.0,
                    lam: float = 1.0) -> torch.Tensor:
    """`G_t`（**float64**）：`b≡0` ⇒ `A_t = G_t`；γ=1 即纯 MC `Σ_{k≥t} r_k`。

    按 `(game_id, seat)` 分轨迹（两座位交替决策 ⇒ 必须分开）⇒ **跨局不串**；
    `λ<1` 需要 `V` 做 bootstrap ⇒ v3 直接拒绝（设计 §5.3.1 闸门未过）。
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

# ─── 7. PPO 更新（B1 的正解写法） ──────────────────────────────────────────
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
               apply: bool = True, gamma: float = 1.0, lam: float = 1.0) -> dict[str, Any]:
        """跑 `epochs` 个 epoch 返回日志 dict（字段见 `REQUIRED_LOG_FIELDS`）；`apply=False` 不 step。"""
        for group in self.opt.param_groups:
            group["lr"] = float(lr_head)
        cols = {k: v.to(self.device) for k, v in buf.tensors().items()}
        n = int(cols["reward"].shape[0])
        if n == 0:
            raise ValueError("空 buffer")
        assert int(cols["avail_mask"].shape[-1]) == self.policy.n_macro, "buffer/policy 的 M 不一致"

        adv_raw = compute_returns(cols, gamma=gamma, lam=lam)   # ① MC 回报（b≡0 ⇒ A=G）
        seat = cols["seat"]                                     # ② **归一化之前**的分座位诊断
        m0, m1 = seat == 0, seat == 1
        n0, n1 = int(m0.sum()), int(m1.sum())
        log: dict[str, Any] = {
            "n": n, "epochs": int(epochs), "n_minibatch": int(minibatch), "applied": bool(apply),
            "adv_mean": float(adv_raw.mean()), "adv_std": float(adv_raw.std(unbiased=False)),
            "adv_mean_seat0": float(adv_raw[m0].mean()) if n0 else float("nan"),
            "adv_mean_seat1": float(adv_raw[m1].mean()) if n1 else float("nan"),
            "adv_std_seat0": float(adv_raw[m0].std(unbiased=False)) if n0 > 1 else float("nan"),
            "adv_std_seat1": float(adv_raw[m1].std(unbiased=False)) if n1 > 1 else float("nan"),
            "n_seat0": n0, "n_seat1": n1, "seat_imbalance": abs(n0 - n1) / float(n)}
        if n0 and n1:                       # 两座 A_mean 必须符号相反（核对 diff 符号约定）
            log["seat_sign_opposite"] = bool(np.sign(log["adv_mean_seat0"])
                                             * np.sign(log["adv_mean_seat1"]) < 0)
        # ③ batch 级归一化（去共模 + 统一尺度；**不按座位**，那会改两座相对权重）
        adv = ((adv_raw - adv_raw.mean()) / (adv_raw.std(unbiased=False) + 1e-8)).float()
        log["adv_mean_after_norm"] = float(adv.mean())

        # ④ 每 epoch 打乱一次；minibatch 用**同一批下标**取状态与 logp_old（B1）
        self.policy.eval()
        gen = torch.Generator().manual_seed(self.seed)
        mb_size = max(1, min(int(minibatch), n))
        ratios, kls, ents, losses, grads = [], [], [], [], []
        for _epoch in range(int(epochs)):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, mb_size):
                mb = perm[start:start + mb_size]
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

# ─── 8. 合成 buffer / 自检 / dry-run ──────────────────────────────────────
def make_synthetic_buffer(policy: Policy, n_samples: int, *, seed: int = 0, game_len: int = 8,
                          stats_dim: int = 42,
                          board_shape: tuple[int, int, int] = BOARD_SHAPE) -> RolloutBuffer:
    """合成 buffer（**不碰引擎**）：`logp_old` 由当前 policy 现算；座位每局内交替；
    奖励取 [-3,3] 整数 ⇒ T4 的望远镜恒等式可逐位精确。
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

def _warm_start_parity(ckpt_path: Path) -> dict[str, Any]:
    """核对热启是否**逐位**进到 Policy 的编码器里（骨干冻结 + 头新初始化）。"""
    cs = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["class_state"]
    pol = Policy(ckpt_path=ckpt_path, warm_start=True, head_stats=True)
    checks = {"initial_conv.0.weight": pol.enc.initial_conv[0].weight,
              "resblocks.0.conv1.weight": pol.enc.resblocks[0].conv1.weight,
              f"resblocks.{len(pol.enc.resblocks) - 1}.conv2.weight":
                  pol.enc.resblocks[-1].conv2.weight,
              "stats_mlp.0.weight": pol.enc.stats_mlp[0].weight,
              "policy_base.0.weight": pol.enc.policy_base[0].weight}
    parity = {k: bool(torch.equal(v.detach().cpu(), cs[k].cpu())) for k, v in checks.items()}
    return {"parity": parity, "all_parity": all(parity.values()),
            "backbone_frozen": all(not p.requires_grad for p in pol.enc.parameters()),
            "head_params": int(sum(p.numel() for p in pol.class_head.parameters())),
            "param_counts": pol.param_counts()}

def _run_selftest(argv: Sequence[str] | None = None) -> int:
    path = _REPO_ROOT / "code" / "test_match" / "test_ppo_v3.py"
    spec = importlib.util.spec_from_file_location("_ppo_v3_selftest", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载单测：{path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(list(argv or [])))

def dry_run(args: argparse.Namespace) -> int:
    """合成 buffer 跑 `iters` 个 iter：核对日志字段、热启、ratio@epoch0=1。"""
    t0, ckpt, parity = time.time(), Path(args.ckpt), None
    if args.tiny or not ckpt.exists():
        if not args.tiny:
            print(f"[dry-run] ⚠️ 找不到 {ckpt} ⇒ 退回 tiny backend（不热启）", flush=True)
        pol = Policy(backend="tiny", seed=0)
    else:
        parity = _warm_start_parity(ckpt)
        print(f"[dry-run] 热启逐位相同 = {parity['parity']}；"
              f"backbone 全冻结 = {parity['backbone_frozen']}；"
              f"可训练参数 = {parity['param_counts']['trainable']}；"
              f"骨干参数 = {parity['param_counts']['backbone']}；"
              f"头参数 = {parity['head_params']}", flush=True)
        pol = Policy(ckpt_path=ckpt, warm_start=True, seed=0)
    print(f"[dry-run] macro = {pol.macro_classes} = {macro_names(pol.macro_classes)}；"
          f"M = {pol.n_macro}", flush=True)
    trainer, logs = PPOTrainer(pol, seed=7), []
    for it in range(int(args.iters)):
        buf = make_synthetic_buffer(pol, int(args.batch), seed=1000 + it)
        log = trainer.update(buf, epochs=int(args.epochs), minibatch=int(args.batch),
                             apply=not args.no_step)
        missing = [k for k in REQUIRED_LOG_FIELDS if k not in log]
        if missing:
            raise AssertionError(f"iter{it}: 日志缺字段 {missing}")
        logs.append(log)
        print(f"[dry-run] iter{it} " + json.dumps(
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in log.items()},
            ensure_ascii=False), flush=True)
    print(f"\n[dry-run] 日志字段（{len(REQUIRED_LOG_FIELDS)} 个，全部存在）："
          f"{', '.join(REQUIRED_LOG_FIELDS)}", flush=True)
    print(f"[dry-run] ratio_dev_max per iter = {[round(l['ratio_dev_max'], 8) for l in logs]}；"
          f"分座位 pre-norm A_mean = "
          f"{[(round(l['adv_mean_seat0'], 3), round(l['adv_mean_seat1'], 3)) for l in logs]}",
          flush=True)
    if args.log:
        with open(args.log, "w", encoding="utf-8") as fh:
            for it, log in enumerate(logs):
                fh.write(json.dumps({"iter": it, **log}, ensure_ascii=False) + "\n")
        print(f"[dry-run] 日志已写 {args.log}", flush=True)
    print(f"[dry-run] done in {time.time() - t0:.1f}s；warm_start={parity is not None}", flush=True)
    return 0

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PPO v3 · M0 骨架（宏观动作 + 规则定位 + mask 后 logπ + MC-PPO）")
    ap.add_argument("--selftest", action="store_true", help="跑 code/test_match/test_ppo_v3.py")
    ap.add_argument("--dry-run", action="store_true", help="合成 buffer 跑几个 iter，核对日志字段")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--tiny", action="store_true", help="用廉价编码器（不热启）")
    ap.add_argument("--no-step", action="store_true", help="不 apply（不 backward/step）")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--log", default="", help="把 dry-run 的日志写成 JSONL")
    ap.add_argument("--macro", default=None, help=f"覆盖 {MACRO_ENV}，如 '23,0,17,1'")
    args, rest = ap.parse_known_args(argv)
    torch.set_num_threads(1)          # 纪律：单线程（不需要 GPU）
    for _s in (sys.stdout, sys.stderr):      # 控制台默认 GBK ⇒ ✓/−/⇒ 会 UnicodeEncodeError
        try: _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass               # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
    if args.macro:
        os.environ[MACRO_ENV] = str(args.macro)
    if args.selftest:
        return _run_selftest(rest)
    if args.dry_run:
        return dry_run(args)
    ap.print_help()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
