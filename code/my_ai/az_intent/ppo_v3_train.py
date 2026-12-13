"""PPO v3 · **M2a —— 训练主循环**（常驻 worker 池 + GPU update + 类头热启动 + 逐 iter 闸门/JSONL）。

设计：`docs/ppo_design_20261117.md` §7.0（**D-M2-1 ~ D-M2-6**）、§7.1/7.2/7.3（更新写法与闸门）、
§10.1（日志字段）、§9（对手池，M2a 未启用）；M1 读数：`docs/ppo_v3_m1_20261118.md`。

## 本文件落地的 M2 决定

| # | 决定 | 代码 |
|---|---|---|
| **D-M2-1** | **raw obs 是唯一真源**（board/stats fp32 + avail_mask + cls + logp_old + r_env + q_center）；`emb` 只在 `--emb-cache` 时存，且带 `encoder_hash`，hash 变了自动作废 | `buffer_bytes` / `_emb_cache` 注释见 §"emb 缓存" |
| **D-M2-2** | **aux 只算一次**：rollout 存 λ-free `q_center`，update 乘 λ | `ppo_v3.Cols` + `PPOTrainer.update(aux_lam=λ)` |
| **D-M2-3** | **常驻 worker 池**（spawn 只付一次） | `ppo_v3_collect.ResidentPool` |
| **D-M2-4** | **update 默认 GPU**；`--train-scope ∈ {head, head+last_block, full, quiet-only}` | `configure_train_scope` / `--device` |
| **D-M2-4b** | 🔴 **任何 scope 都冻结 BN**（γ/β 不训 + `momentum=None` 不更新 running stats + 永远 eval） | `freeze_bn` / `assert_bn_frozen` |
| **D-M2-5** | **类头热启动**（192 局 dump 的搜索选类分布，τ=2、floor 1%） | `ppo_v3_warm` |
| **D-M2-6** | 日志加 `downgrade_pct`；`games/iter=32` | `gates_from_log` / `iter_log` |

## 用法

```bash
# 5 iter 冒烟（32 局/iter，8 workers，GPU）
D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
    --iters 5 --games-per-iter 32 --workers 8 --aux-lambda 0.1 --train-scope head \
    --device cuda --out-dir training_history/ppo_v3_m2a --warm-start-head --ckpt-roundtrip
```
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                      # noqa: E402
from my_ai.az_intent import ppo_v3_warm as W                         # noqa: E402
from my_ai.az_intent.ppo_v3 import (                                # noqa: E402
    CRITIC_DEFAULT, CRITICS, DEFAULT_CKPT, NUM_CLASSES, PPOTrainer, Policy, RolloutBuffer,
    check_critic_lam, compute_returns, masked_log_softmax)
from my_ai.az_intent.ppo_v3_arch import count_bn as bn_count                 # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                            # noqa: E402
    BAN_ENV, CLASS_SHORT, DOWNGRADE_CLS, POS_SOURCE_ENV, banned_classes, class_semantics,
    pos_source)

CKPT_FORMAT = "ppo_v3_ckpt/1"
BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.LayerNorm)
TRAIN_SCOPES = ("head", "head+last_block", "full", "quiet-only")
ROLLOUT_HOLD = 23          # HOLD 类号（`ppo_v3_pos.HOLD_CLS`；此处本地常量避开同名导入）
#: 闸门（设计 §7.3 + §7.2.2）；`None` = "仅当启用基线时" ⇒ 本文件记 `None`（不判）
GATE_SPEC = {
    "ratio_epoch0": ("ratio@epoch0 == 1 ±1e-5", "<1e-5"),
    "clip_frac": ("clip_frac < 0.2", "<0.2"),
    "approx_kl": ("approx_kl < 0.02", "<0.02"),
    "ratio_p99": ("ratio_p99 < 3.0", "<3.0"),
    "entropy": ("entropy > 0.3 nats", ">0.3"),
    "decoder": ("decoder 一致率 = 100%", "0 非法"),
    "hold_pct": ("HOLD% ≤ 基线+10pp", "≤ 基线+10"),
}


# ─── 1. BN 冻结（D-M2-4b，P1 的根因推广） ───────────────────────────────────
def freeze_bn(policy: Policy, *, momentum: float | None = None) -> dict[str, Any]:
    """**冻结 BN/LN**：`requires_grad=False`（γ/β）+ `momentum=None`（不更新 running stats）。

    * P1 的根因：rollout 是**单样本**前向、update 是 **2048 样本**前向 ⇒ BN 用两套统计量 ⇒
      `logp_old` 与重算必然不一致 ⇒ `ratio` 从第一秒就错（M1 实测差 1.88e-02）。
    * 光 `requires_grad=False` **不够**：train 模式下 BN 仍会更新 `running_mean/var`，
      下次 eval 就用被污染的统计量；所以必须 `momentum=None` **且模型永远 eval**。
    """
    n_mod = n_param = 0
    types = BN_TYPES[:-1] if policy.arch == "hybrid" else BN_TYPES
    for mod in policy.modules():
        if isinstance(mod, types):
            n_mod += 1
            mod.momentum = momentum                 # None = 累计平均（且 eval 下根本不更新）
            for p in mod.parameters(recurse=False):
                p.requires_grad_(False)
                n_param += int(p.numel())
    policy.eval()                                   # 永远 eval（rollout 与 update 同一套统计量）
    return {"bn_modules": n_mod, "bn_params_frozen": n_param,
            "trained": bool(policy.training)}


def assert_bn_frozen(policy: Policy) -> None:
    """硬检查：所有归一化层都在 eval 且 `momentum is None`（违反 ⇒ 直接 raise）。"""
    if policy.training:
        raise RuntimeError("policy.training=True：BN 会用 batch 统计量 ⇒ logp_old 必然不一致（P1）")
    types = BN_TYPES[:-1] if policy.arch == "hybrid" else BN_TYPES
    bad = [type(m).__name__ for m in policy.modules()
           if isinstance(m, types) and (m.training or m.momentum is not None)]
    if bad:
        raise RuntimeError(f"有 {len(bad)} 个归一化层没冻住（{set(bad)}）⇒ P1 会复发")


def configure_train_scope(policy: Policy, scope: str) -> dict[str, Any]:
    """按 `--train-scope` 设 `requires_grad`；**任何 scope 都先 `freeze_bn`**。

    * `head`：只训 `class_head`（D-M2-4 默认）；
    * `head+last_block`：+ `enc.resblocks[-1]` 的非归一化参数；
    * `full`：+ 整个骨干的非归一化参数（`lr_backbone` 生效；解冻判据见 §7.0 D-M2-4c）；
    * `quiet-only`：冻结已有 small actor，仅训练静默残差分支与独立 vsep；
    * small / hybrid 的其余训练范围均按 full 处理；
    * **M14 `critic=vsmall`**：value head 在**每一档 scope 都要可训**（否则 critic 永远学不到东西、
      而 `loss_v` 还会照常打印 —— 那是最坏的一种"看起来在跑"）。并断言它的 BN 数 = 0。
    """
    arch = str(getattr(policy, "arch", "bb"))
    quiet_only = scope == "quiet-only"
    if quiet_only and (arch != "small" or not policy.quiet_future or policy.critic != "vsep"):
        raise ValueError("quiet-only requires a small actor with quiet_future and a vsep critic")
    if arch in ("small", "hybrid") and scope != "full" and not quiet_only:
        print(f"[train] ⚠️ arch={arch} 从零训 ⇒ train_scope 强制 full（收到 {scope}）", flush=True)
        scope = "full"
    if scope not in TRAIN_SCOPES:
        raise ValueError(f"--train-scope 只能是 {TRAIN_SCOPES}，收到 {scope!r}")
    for p in policy.parameters():
        p.requires_grad_(False)
    if not quiet_only:
        policy.class_head.requires_grad_(True)
        if policy.class_head_mlp is not None:
            policy.class_head_mlp.requires_grad_(True)
    # **M14**：critic 的 value head —— 与 scope 无关，**永远可训**
    vh = getattr(policy, "value_head", None)
    n_vh = 0
    if vh is not None:
        n_bn_vh = int(sum(1 for m in vh.modules() if isinstance(m, BN_TYPES)))
        if n_bn_vh != 0:
            raise RuntimeError(f"value head 里有 {n_bn_vh} 个归一化层（必须是 0，与主策略一致）")
        for p in vh.parameters():
            p.requires_grad_(True)
        n_vh = int(sum(p.numel() for p in vh.parameters()))
    if arch in ("small", "hybrid"):
        policy.enc.requires_grad_(not quiet_only)
        if policy.quiet_future:
            policy.quiet_future_branch.requires_grad_(True)
    elif scope in ("head+last_block", "full") and hasattr(policy.enc, "resblocks"):
        blocks = policy.enc.resblocks[-1:] if scope == "head+last_block" else policy.enc.resblocks
        for blk in blocks:
            for p in blk.parameters():
                p.requires_grad_(True)
        if scope == "full":
            for name, p in policy.enc.named_parameters():
                if not name.startswith("resblocks."):
                    p.requires_grad_(True)
    bn = freeze_bn(policy)                          # ← 必须在设完 requires_grad 之后（关掉 BN 的 γ/β）
    assert_bn_frozen(policy)
    tr = [p for p in policy.parameters() if p.requires_grad]
    n_tr_vh = 0 if vh is None else int(sum(p.numel() for p in vh.parameters()
                                           if p.requires_grad))
    if vh is not None and n_tr_vh != n_vh:
        raise RuntimeError(f"value head 有 {n_vh - n_tr_vh} 个参数没被设为可训")
    return {"train_scope": scope, "arch": arch,
            "head_mlp": int(getattr(policy, "head_mlp", 0) or 0),
            "critic": str(getattr(policy, "critic", "none")),
            "value_head_params": n_vh, "value_head_trainable": n_tr_vh,
            "trainable_params": int(sum(p.numel() for p in tr)),
            "n_tensors": len(tr), **bn}


# ─── 2. ckpt（含 spec / train_scope / λ / head_stats / encoder_hash） ────────
def encoder_hash(policy: Policy) -> str:
    """骨干权重的 sha256（前 16 位）：给 `emb` 缓存做失效判据（D-M2-1）。"""
    h = hashlib.sha256()
    for k, v in sorted(policy.enc.state_dict().items()):
        if k.endswith("num_batches_tracked"):
            continue
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def save_ckpt(path: str | os.PathLike, policy: Policy, *, meta: dict[str, Any],
              optimizer: torch.optim.Optimizer | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = C.policy_spec(policy, ckpt_path=meta.get("ckpt_path"))
    spec["gamma"] = meta.get("gamma")          # **M4**：训练口径也记进 spec（架构之外的训练参数）
    if meta.get("board_dtype") is not None:    # **M13**：board 的**存储**精度（不影响权重）
        spec["board_dtype"] = str(meta["board_dtype"])
    # **M14**：critic 的形状 + GAE/价值损失的系数（`policy_spec` 里已带 `critic`，这里补训练参数）
    spec["critic"] = str(getattr(policy, "critic", "none"))
    if meta.get("gae_lam") is not None:
        spec["gae_lam"] = float(meta["gae_lam"])
    if meta.get("ret_norm") is not None:
        spec["ret_norm"] = int(meta["ret_norm"])
    torch.save({"format": CKPT_FORMAT,
                "policy_state": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                "spec": spec,
                # **M2c**：arch 单独平铺一份（便于人看/便于旧代码识别；真源仍是 spec["arch"]）
                "arch": str(getattr(policy, "arch", "bb")),
                "n_params": int(sum(p.numel() for p in policy.parameters())),
                "train_scope": meta.get("train_scope"),
                "aux_lambda": meta.get("aux_lambda"),
                "gamma": meta.get("gamma"),          # **M4**：折扣因子（load 时校验/打印）
                "head_stats": bool(getattr(policy, "head_stats", True)),
                # **M9**：头的形状（0 = 线性头；64 = 线性头 + 零初始化残差 MLP）。真源是 spec["head_mlp"]，
                # 这里平铺一份便于人看 + 便于 `load_ckpt` 交叉校验（两处不一致 ⇒ raise，绝不猜）
                "head_mlp": int(getattr(policy, "head_mlp", 0) or 0),
                # **M14**：critic（none/vsmall）。真源是 spec["critic"]（policy_state 里有没有
                # `value_head.*` 键才是硬事实）；这里平铺一份给人和 load_ckpt 交叉校验
                "critic": str(getattr(policy, "critic", "none")),
                "gae_lam": meta.get("gae_lam"), "vf_coef": meta.get("vf_coef"),
                "encoder_hash": encoder_hash(policy),
                "iter": meta.get("iter"), "log": meta.get("log"),
                "warm_prior": meta.get("warm_prior"),
                # **探索/偏置的全部可续训状态**（`None` = 本次没开探索 ⇒ 老 ckpt 与改动前逐位相同）。
                # 见 `explore_state_snapshot()` / `docs/resume_explore_state_20261126.md`。
                "explore_state": meta.get("explore_state"),
                "opt_state": (None if optimizer is None else optimizer.state_dict())},
               str(path))
    return str(path)


def load_ckpt(path: str | os.PathLike, *, device: str = "cpu",
              head_mlp: int | None = None,
              critic: str | None = None) -> tuple[Policy, dict[str, Any]]:
    """读 ckpt；`head_mlp=None` ⇒ **跟 ckpt**（默认行为）；给值 ⇒ 校验/升级（M9）。

    **M9 的两条硬规则**（都在这里落地，绝不在别处偷偷改头）：

    * `head_mlp > ckpt.head_mlp`（如 0 ⇒ 64）：**原地升级** —— 先按 ckpt 的形状 `strict=True` 读进
      `W_lin/b_lin`（**不重新初始化线性头**），再 `add_head_mlp()` 挂一条**零初始化**残差支路
      ⇒ logits 与升级前**逐位相同**；`meta["head_mlp_upgraded"] = True`（调用方必须打日志）；
    * `head_mlp < ckpt.head_mlp`（如 64 ⇒ 0）：**直接 raise**。静默丢掉已经训过的残差支路 =
      静默丢模型容量，这是最难发现的一类错误，所以宁可崩。

    **M14**：`critic=None` ⇒ 跟 ckpt；`none ⇒ vsmall` = 原地**加** value head
    （`meta["critic_upgraded"]`，只加旁路 ⇒ logits 不变、`ratio@epoch0` 仍是 1）；
    `vsmall ⇒ none` = **直接 raise**（静默丢掉训过的 V 同样是静默丢容量）。
    `spec["critic"]` 与平铺字段、与 `policy_state` 里有没有 `value_head.*` 键**三者必须一致**，否则 raise。
    """
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    if blob.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} 不是 {CKPT_FORMAT}（收到 {blob.get('format')}）")
    spec = blob["spec"]
    spec_head_mlp = int(spec.get("head_mlp", 0) or 0)
    flat = blob.get("head_mlp", None)                    # 老 ckpt 没有这个平铺字段 ⇒ None
    if flat is not None and int(flat) != spec_head_mlp:   # 两处记录必须一致（否则 spec 坏了）
        raise ValueError(f"{path} 的 head_mlp 自相矛盾：spec={spec_head_mlp} 平铺={int(flat)}")
    ck_head_mlp = spec_head_mlp
    want = ck_head_mlp if head_mlp is None else int(head_mlp)
    if want < ck_head_mlp:
        raise ValueError(
            f"❌ ckpt {path} 是 head_mlp={ck_head_mlp}（带残差 MLP 头），但本次要求 head_mlp={want} "
            f"⇒ **拒绝静默丢弃已训的残差支路**。要续训这一臂就传 `--head-mlp {ck_head_mlp}`；"
            f"确实要从头训线性头就换个新 ckpt（不要用 --resume）")
    # ── **M14**：critic 的三处交叉校验（老 ckpt 没这两个字段 ⇒ none）────────────────
    ck_critic = str(spec.get("critic") or blob.get("critic") or "none").lower()
    flat_critic = blob.get("critic", None)
    if flat_critic is not None and str(flat_critic).lower() != ck_critic:
        raise ValueError(f"{path} 的 critic 自相矛盾：spec={ck_critic} 平铺={flat_critic}")
    if ck_critic not in CRITICS:
        raise ValueError(f"{path} 的 critic={ck_critic!r} 不是 {CRITICS}")
    has_vh = any(str(k).startswith("value_head.") for k in blob["policy_state"])
    if has_vh != (ck_critic != "none"):
        raise ValueError(f"{path} 的 critic 与 policy_state 不一致：critic={ck_critic}、"
                         f"value_head 键存在={has_vh}（ckpt 坏了，绝不猜）")
    want_critic = ck_critic if critic is None else str(critic).lower()
    if want_critic != ck_critic and want_critic == "none":
        raise ValueError(
            f"❌ ckpt {path} 是 critic={ck_critic}（训过 value head），但本次要求 critic=none "
            f"⇒ **拒绝静默丢弃已训的 V**。要接着训就传 `--critic {ck_critic}`")
    pol = C.build_policy({**spec, "device": device, "head_mlp": ck_head_mlp, "critic": ck_critic},
                         blob["policy_state"], seed=0)
    if pol.quiet_future:
        pol.board_dtype = str(spec.get("board_dtype") or "fp32")
    upgraded = False
    if want > ck_head_mlp:                                # 0 ⇒ 64：升级（线性头原样保留 + 零初始化残差）
        pol.add_head_mlp(want)
        upgraded = True
    critic_upgraded = False
    if want_critic != ck_critic:                          # none ⇒ vsmall/vsep：原地加 value head（只加旁路）
        # ⚠️ **必须把 `want_critic` 传下去**：`add_value_head` 的默认值是 `vsmall`，若不传，
        #    `--resume <critic=none 的 ckpt> --critic vsep` 会**静默**建出一个共享特征的
        #    `ValueHead`（4,865 参数）而不是独立的 `SmallValueNet`（31,457 参数）——
        #    然后 `update(critic="vsep")` 与 `policy.critic="vsmall"` 不一致直接 raise
        #    （M14 的四臂都是**从头**训的，所以这条 `--resume` 通路一直没被走过）。
        pol.add_value_head(seed=0, critic=want_critic)
        critic_upgraded = True
    pol.to(torch.device(device))
    pol.device = torch.device(device)               # 让 `PPOTrainer` 默认拿到同一 device
    # 老 ckpt 没有 spec["arch"] ⇒ build_policy 默认 bb；train_scope 也按 ckpt 恢复
    configure_train_scope(pol, str(blob.get("train_scope") or "head"))
    meta = {k: blob.get(k) for k in ("train_scope", "aux_lambda", "head_stats",
                                     "encoder_hash", "iter", "log", "warm_prior", "arch",
                                     "n_params", "gamma", "gae_lam", "vf_coef")}
    # **M13**：board 的存储精度记在 spec 里（只用于人看/日志；不影响权重重载）
    meta["board_dtype"] = spec.get("board_dtype")
    meta["arch"] = str(getattr(pol, "arch", meta.get("arch") or "bb"))
    meta["head_mlp"] = int(getattr(pol, "head_mlp", 0) or 0)
    meta["head_mlp_ckpt"] = ck_head_mlp
    meta["head_mlp_upgraded"] = bool(upgraded)
    # **M14**：`critic_ckpt` = 存的时候是什么；`meta["critic"]` = 现在是什么
    meta["critic"] = str(getattr(pol, "critic", "none"))
    meta["critic_ckpt"] = ck_critic
    meta["critic_upgraded"] = bool(critic_upgraded)
    meta["n_params"] = int(sum(p.numel() for p in pol.parameters()))
    meta["spec"] = {**spec, "head_mlp": meta["head_mlp"], "critic": meta["critic"]}
    meta["opt_state"] = blob.get("opt_state")
    #: **探索/偏置的续训状态**（老 ckpt 没有这个键 ⇒ `None` ⇒ 调用方必须 warn + 默认拒绝续训）
    meta["explore_state"] = blob.get("explore_state")
    return pol, meta


# ─── **探索/偏置状态的快照与恢复**（审计 Y5：`--resume` 以前不恢复任何计数/门控 ⇒ 剂量爆表）────
def explore_state_snapshot(explore_counter: Any = None, goal_ctrl: Any = None, *,
                           iters_done: int = 0, t_open1: Any = None,
                           adv_env0: Any = None, mode: str = "share",
                           beta_loop: int = 0) -> dict[str, Any]:
    """把"续训必须接上的全部状态"打成一个**纯 JSON 可序列化**的 dict。

    为什么需要（2026-11-26 审计 Y5）：`--resume` 以前只恢复权重 ⇒
      · `ExploreCounter.counts` 归零 ⇒ `f` 全 = 1/ε ⇒ **r_aux 爆表**（剂量回到 iter0 的 360%）；
      · goal-bias 的 `N_j` 归零 ⇒ `w_j` 全相等（计数采样退化成均匀）、门控回"未放行"；
      · `t_open1/t_open2` 丢失 ⇒ η/β 从 1.0 重来（退火白做）；
      · 闭环 β 的 `adv_std_env_0` 丢失 ⇒ 剂量基准错。
    """
    st: dict[str, Any] = {"iters_done": int(iters_done), "f_mode": str(mode),
                          "beta_loop_mode": int(beta_loop),
                          "adv_std_env_0": (None if adv_env0 is None else float(adv_env0)),
                          "t_open1": (None if t_open1 is None else int(t_open1))}
    if explore_counter is not None:
        st["counts"] = [int(x) for x in np.asarray(explore_counter.counts).tolist()]
        st["n_bar0"] = float(getattr(explore_counter, "n_bar0", 0.0) or 0.0)
        st["explore_dose_mode"] = str(getattr(explore_counter, "mode", "cum"))
        st["explore_window"] = int(getattr(explore_counter, "window", 0) or 0)
        st["explore_f_shift"] = int(getattr(explore_counter, "f_shift", 0) or 0)
        st["explore_f_M1"] = float(getattr(explore_counter, "f_m", 0.0) or 0.0)
        st["explore_eps_f"] = float(getattr(explore_counter, "eps", 0.0) or 0.0)
    if goal_ctrl is not None:
        st["gb_n_draw"] = {str(k): int(v) for k, v in dict(goal_ctrl.n_draw).items()}
        st["gb_n_hit"] = {str(k): int(v) for k, v in dict(goal_ctrl.n_hit).items()}
        st["gb_t_open"] = (None if goal_ctrl.t_open is None else int(goal_ctrl.t_open))
        #: **门控锚点**（`anchor = Σw(t_open)/Σw(0)`，放行那一刻算一次就冻结）——
        #: 不恢复它，续训后 `p_eff` 会**用当前 Σw 重算 anchor** ⇒ p_eff 从 0.24 掉到 0.0098
        #: （2026-11-26 真实规模续训测试实测）。η 的退火不受影响（只依赖 t/t_open）。
        st["gb_gate_anchor"] = float(getattr(goal_ctrl, "gate_anchor", 1.0) or 1.0)
        #: **逐目标可用率**（`avail_rate`，参与 `w_j` 的 `^avail_weight`）—— `--goal-bias-avail-weight 0`
        #: 时它不进算术，但默认也一起存（省得以后开了 γ 才发现续训丢它）。
        st["gb_avail_rate"] = {str(k): float(v) for k, v in dict(
            getattr(goal_ctrl, "avail_rate", {}) or {}).items()}
        st["gb_pool"] = [int(k) if not isinstance(k, str) else k for k in goal_ctrl.pool]
    return st


def explore_state_restore(state: dict[str, Any], explore_counter: Any = None,
                          goal_ctrl: Any = None) -> list[str]:
    """把 `explore_state_snapshot()` 的产物写回对象；返回"逐项接上了"的人读证据。"""
    notes: list[str] = []
    if not state:
        return notes
    if explore_counter is not None and "counts" in state:
        arr = np.asarray(state["counts"], dtype=np.int64)
        if arr.shape == np.asarray(explore_counter.counts).shape:
            explore_counter.counts = arr.copy()
            explore_counter.n_bar0 = float(state.get("n_bar0") or 0.0)
            notes.append("explore_counts: ΣN = **%d**（%d 类，非零 %d 类）"
                         % (int(arr.sum()), arr.size, int((arr > 0).sum())))
        else:
            notes.append("❌ explore_counts 形状不匹配（%s vs %s）⇒ **未恢复**"
                         % (arr.shape, np.asarray(explore_counter.counts).shape))
    if goal_ctrl is not None and "gb_n_hit" in state:
        for key, attr in (("gb_n_hit", "n_hit"), ("gb_n_draw", "n_draw")):
            cur = getattr(goal_ctrl, attr)
            for k, v in dict(state.get(key) or {}).items():
                kk = int(k) if isinstance(k, str) and str(k).lstrip("-").isdigit() else k
                if kk in cur:
                    cur[kk] = int(v)
        if state.get("gb_t_open") is not None and goal_ctrl.t_open is None:
            goal_ctrl.t_open = int(state["gb_t_open"])
        if state.get("gb_gate_anchor") is not None and goal_ctrl.t_open is not None:
            old = float(getattr(goal_ctrl, "gate_anchor", 1.0) or 1.0)
            goal_ctrl.gate_anchor = float(state["gb_gate_anchor"])
            notes.append("goal_bias.anchor: %.6f → **%.6f**（放行锚点，不恢复会让 p_eff 从 0.24 掉到 0.01）"
                         % (old, goal_ctrl.gate_anchor))
        if state.get("gb_avail_rate"):
            cur = getattr(goal_ctrl, "avail_rate", None)
            if isinstance(cur, dict):
                for k, v in dict(state["gb_avail_rate"]).items():
                    kk = int(k) if isinstance(k, str) and str(k).lstrip("-").isdigit() else k
                    if kk in cur:
                        cur[kk] = float(v)
                notes.append("goal_bias.avail_rate: %s"
                             % {str(k): round(float(v), 4) for k, v in cur.items()})
        notes.append("goal_bias: N_j = %s、t_open = %s"
                     % ({str(k): int(v) for k, v in goal_ctrl.n_hit.items()},
                        goal_ctrl.t_open))
    return notes


def ckpt_roundtrip(policy: Policy, path: str | os.PathLike, *, meta: dict[str, Any],
                   device: str = "cpu") -> dict[str, Any]:
    """存一次 → load 回来 → **断言 4 个标签都在且一致** + logits 逐位相同。"""
    save_ckpt(path, policy, meta=meta)
    pol2, m2 = load_ckpt(path, device=device)
    pol2.to(torch.device(device))
    policy.to(torch.device(device))
    policy.eval()
    pol2.eval()
    g = torch.Generator().manual_seed(7)
    board = torch.randn(4, 28, 19, 19, generator=g).to(device)
    stats = torch.randn(4, 42, generator=g).to(device)
    obs = {"board": board, "stats": stats}
    if policy.arch == "hybrid":
        from my_ai.az_intent.ppo_hybrid_observation import ENTITY_SHAPE

        entities = torch.zeros((4,) + ENTITY_SHAPE, device=device)
        entities[:, 0, :7] = entities.new_tensor([1, 9, 9, 1, 0.8, 0.25, 0])
        obs["entities"] = entities
    if policy.quiet_future:
        obs["future_board"] = torch.randn(4, 16, 28, 19, 19, generator=g).half().to(device)
        obs["future_stats"] = torch.randn(4, 16, 42, generator=g).half().to(device)
        obs["future_valid"] = torch.ones(4, 16, dtype=torch.bool, device=device)
    with torch.no_grad():
        a = policy(obs)
        b = pol2(obs)
    d = float((a - b).abs().max())
    checks = {
        "train_scope": m2["train_scope"] == meta.get("train_scope"),
        "aux_lambda": float(m2["aux_lambda"]) == float(meta.get("aux_lambda")),
        "head_stats": bool(m2["head_stats"]) == bool(getattr(policy, "head_stats", True)),
        # **M9**：头的形状也要往返（0/64 都对，且升级标记必须是 False —— 这是同形状往返）
        "head_mlp": int(m2["head_mlp"]) == int(getattr(policy, "head_mlp", 0) or 0),
        "head_mlp_upgraded": m2["head_mlp_upgraded"] is False,
        # **M14**：critic 的形状也要往返（同形状 ⇒ 不许出现"升级"）
        "critic": str(m2["critic"]) == str(getattr(policy, "critic", "none")),
        "critic_upgraded": m2["critic_upgraded"] is False,
        "encoder_hash": m2["encoder_hash"] == encoder_hash(policy),
        "logits_bitwise": d == 0.0,
    }
    if not all(checks.values()):
        raise AssertionError(f"ckpt 往返失败：{checks}（logits max|Δ| = {d:.3e}）")
    return {"path": str(path), "checks": checks, "logits_max_dev": d,
            "train_scope": m2["train_scope"], "aux_lambda": m2["aux_lambda"],
            "head_stats": m2["head_stats"], "head_mlp": m2["head_mlp"],
            "critic": m2["critic"], "critic_ckpt": m2["critic_ckpt"],
            "encoder_hash": m2["encoder_hash"]}


def _probe_rec(policy: Policy, probe: dict | None, *, device: str) -> dict[str, Any] | None:
    """在**固定探针集**上测策略分布（`logit`/`P|legal`/`P(all)`）⇒ 每 iter 一行（只前向，亚秒级）。

    为什么值得每个 iter 都记：`class_hist` 是**实际采样**（受合法集/探索/局面漂移影响），探针是
    **策略分布**（局面固定）⇒ 两者互相校验；"HOLD/闪电 的概率有没有真的升高"只能靠探针回答。
    """
    if probe is None:
        return None
    from my_ai.az_intent.ppo_v3_probe import probe_arrays

    return probe_arrays(policy, probe, device=device)


# ─── 3. 闸门 / 日志 ─────────────────────────────────────────────────────────
def subsample_buffer(buf: RolloutBuffer, k: int, *, seed: int = 0) -> RolloutBuffer:
    """取 `k` 行的子 buffer（**只用于 epoch0 的 B1 回归检查**；不动训练用的那份）。

    **变体 B**：`logit_bonus_active` 标记跟着复制过去 —— 否则子 buffer 会被 `update()` 的
    守卫当成"采集时没加偏置"，而 `logp_old` 明明是带偏置的 ⇒ 守卫会（正确地）拒绝。
    🔴 **2026-11-26（审计 R3）**：`logit_bonus_sig` 也一起搬 —— 旧版只搬 `active`，
    epoch0 的子 buffer 拿不到签名 ⇒ 第二层守卫（λ/scope/one_sided 变了要 raise）在这条路上
    又被绕过了（`getattr(...) is None` ⇒ 整段跳过）。
    """
    cols = buf.tensors()
    n = int(cols["reward"].shape[0])
    if k >= n:
        return buf
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(n, generator=g)[: int(k)]
    sub = RolloutBuffer.from_arrays({k2: v[idx] for k2, v in cols.items()})
    if bool(getattr(buf, "logit_bonus_active", False)):
        sub.logit_bonus_active = True
    _sig = getattr(buf, "logit_bonus_sig", None)
    if _sig is not None:
        sub.logit_bonus_sig = tuple(_sig)
    return sub


def epoch0_ratio_dev(policy: Policy, buf: RolloutBuffer, *, device: str = "cpu",
                     k: int = 1024, minibatch: int = 1024, aux_lam: float | None = None,
                     clip: float = 0.2, ent_coef: float = 0.01, lr_head: float = 3e-4,
                     gamma: float = 1.0, lam: float = 1.0, seed: int = 0,
                     logit_bonus: dict | None = None) -> dict[str, Any]:
    """**epoch 0 的 ratio 检查**（不 step）：`ratio = exp(logp_new − logp_old)` 必须 = 1。

    为什么默认在 **CPU** 上算：`logp_old` 是 **rollout 的 CPU 前向**产出的 ⇒ 用同一设备重算，
    `1±1e-6` 才只反映 **B1（下标错位）**；换到 GPU 会把**设备数值差**（实测 1.7e-05）混进来，
    那是"同一个函数的两种实现"，不是 B1 破。两者都记（见 `--epoch0-on`）。
    """
    import copy

    pol = copy.deepcopy(policy).to(torch.device(device))
    pol.device = torch.device(device)
    pol.eval()
    sub = subsample_buffer(buf, int(k), seed=seed)
    tr = PPOTrainer(pol, lr_head=float(lr_head), device=str(device), seed=int(seed) + 1)
    log = tr.update(sub, epochs=1, minibatch=int(minibatch), apply=False, clip=float(clip),
                    ent_coef=float(ent_coef), lr_head=float(lr_head), aux_lam=aux_lam,
                    gamma=float(gamma), lam=float(lam), engine="cpp_native",
                    logit_bonus=logit_bonus)
    return {"dev": float(log["ratio_dev_max"]), "n": int(log["n"]), "device": str(device),
            "ratio_p50": float(log["ratio_p50"]), "ratio_p99": float(log["ratio_p99"])}


def gates_from_log(log: dict, *, epoch0_dev: float, illegal: int, hold_pct: float,
                   hold_baseline: float) -> dict[str, Any]:
    """逐项判定（True=PASS / False=FAIL / None=N/A），阈值见 `GATE_SPEC` + 设计 §7.3。"""
    # `ratio_epoch0` 阈值 1e-6 → **1e-5**（2026-11-18）：float32 下 `logp_old` 复算的
    # ulp ≈ 6e-8（logp≈-0.5），1e-6 只有 ~17 ulp ⇒ 长跑里会**擦线误报**（实测 iter35 = 1.073e-06）。
    # 而真正的 B1（下标错位）会差 **1e-1** 量级（T2 的错位对照组 1.10）⇒ 放宽到 1e-5 仍有 4 个数量级余量。
    g: dict[str, Any] = {
        "ratio_epoch0": bool(epoch0_dev < 1e-5),
        "clip_frac": bool(float(log["clip_frac"]) < 0.2),
        "approx_kl": bool(float(log["approx_kl"]) < 0.02),
        "ratio_p99": bool(float(log["ratio_p99"]) < 3.0),
        "entropy": bool(float(log["entropy"]) > 0.3),
        "decoder": bool(int(illegal) == 0),
        # ⚠️ HOLD% **不判**（`None` = N/A）：M1/M2a 没有可信基线（"未训练策略"和"热启动后"的
        #    HOLD% 分别是 47.2%/49.2%，而 PPO 学到的 HOLD% 上升**可能正是在学"少空转"**）。
        #    设计 §5.4 已裁定"HOLD% 只记录不报警"；§7.3 的那条要求"基线+10pp"，本轮基线未定义。
        "hold_pct": None,
    }
    return g


def print_gates(tag: str, g: dict[str, Any], vals: dict[str, Any]) -> None:
    for k, (name, thr) in GATE_SPEC.items():
        v = g.get(k)
        mark = "N/A " if v is None else ("PASS" if v else "FAIL")
        val = vals.get(k, "")
        print(f"{tag} [{mark}] {name:<28} 实测 {val}（阈值 {thr}）", flush=True)


# ─── 4. 主循环 ─────────────────────────────────────────────────────────────
def aggregate_diagnostics(stats: list[dict], n_dec: int) -> dict[str, Any]:
    """把 4 项**机制诊断**从每局汇总聚合到 iter 级（只读，不改行为）。

    1. `p_down_given_hold_down`：合法集**严格等于** {HOLD, DOWNGRADE} 时选拆塔的概率
       （用户假设："建完塔→钱不够→只剩 拆/等 → 无差异 → 一半概率拆" ⇒ 若 ≈0.5 则机制成立）；
    2. `build_dcoin_per_op` / `down_dcoin_per_op` ⇒ `cycle_dcoin`（建→拆一轮的**净金币**；
       ≈0 说明这个循环在金币上也近乎中性 ⇒ advantage 对两者都 ≈0 ⇒ 学不动是**信息缺失**）；
    3. `p_light_given_avail`（**条件**概率，才配叫"学没学会放闪电"）+ `light_avail_pct`
       （闪电可放的决策占比，与部署搜索的 2.08% 对照）；
    4. 金币轨迹 `coins_p10/p50/p90` + `coins_ge90_pct`（PPO 若在"攒钱"，这个占比应上升）。
    """
    def s(key: str) -> float:
        return float(sum(float(g.get(key, 0.0)) for g in stats))

    n = max(int(n_dec), 1)
    n_hd = s("n_hold_down_avail")
    n_hb = s("n_hold_build_avail")
    n_la, n_lc = s("n_light_avail"), s("n_light_chosen")
    n_b, n_d = s("n_build"), s("n_down")
    b_d, d_d = s("build_dcoin_sum"), s("down_dcoin_sum")
    games = max(len(stats), 1)
    # ⑤ **判据①**：升级类(1..15)"可用时"被选中的比例（分母 = `av` 含 ≥1 个升级类的决策数）。
    #    `upg_argmax_pct` 与基线 **3.9%** 同口径（`diag_upgrade_availability_20261122.md` 的 B1）；
    #    `upg_sampled_pct` 是 rollout **真的**选了升级类的比例（本训练是多项采样，不是 argmax）。
    n_ua, n_ua_argmax, n_ua_chosen = s("n_upg_avail"), s("n_upg_argmax"), s("n_upg_chosen")
    # 金币直方图的桶数：新 run 6 桶（200+ 拆成 200-260 / 260+），老 run 5 桶
    nb = max([len(g.get("coins_hist") or []) for g in stats] or [5]) or 5
    return {
        "n_upg_avail": int(n_ua),
        "upg_argmax_pct": (100.0 * n_ua_argmax / n_ua if n_ua else float("nan")),
        "upg_sampled_pct": (100.0 * n_ua_chosen / n_ua if n_ua else float("nan")),
        "n_hold_down_avail": int(n_hd), "n_hold_build_avail": int(n_hb),
        "freq_hold_down_pct": 100.0 * n_hd / n,
        "p_down_given_hold_down": (n_hd and s("n_chose_down_there") / n_hd),
        "p_build_given_hold_build": (n_hb and s("n_chose_build_there") / n_hb),
        "n_light_avail": int(n_la), "light_avail_pct": 100.0 * n_la / n,
        "p_light_given_avail": (n_la and n_lc / n_la),
        "coins_p10": float(np.mean([g.get("coins_p10", np.nan) for g in stats])),
        "coins_p50": float(np.mean([g.get("coins_p50", np.nan) for g in stats])),
        "coins_p90": float(np.mean([g.get("coins_p90", np.nan) for g in stats])),
        "coins_ge90_pct": 100.0 * s("n_coins_ge90") / n,
        # 金币直方图（**桶数按 stats 自适应**：新 run 6 桶 <50/50-100/100-150/150-200/200-260/260+，
        # 老 run 只有 5 桶、最右是 200+）。给看板的 iter 详情窗画分布。
        "coins_hist": [int(sum(int((g.get("coins_hist") or [0] * nb)[i]) for g in stats))
                       for i in range(nb)],
        # 260 = 一次连升两级的门票（2026-12-13 加；老 run 没这个计数 ⇒ 字段为 None）
        "coins_ge260_pct": (100.0 * s("n_coins_ge260") / n
                            if all("n_coins_ge260" in g for g in stats) else None),
        "build_dcoin_per_op": (b_d / n_b if n_b else float("nan")),
        "down_dcoin_per_op": (d_d / n_d if n_d else float("nan")),
        "cycle_dcoin": ((b_d / n_b if n_b else 0.0) + (d_d / n_d if n_d else 0.0)),
        "build_per_game": n_b / games, "downgrade_per_game": n_d / games,
    }


def buffer_bytes(buf: RolloutBuffer) -> dict[str, float]:
    """buffer 分列字节数（**D-M2-1 的代价**就在这里：board 占 99%）。"""
    out: dict[str, float] = {}
    for k, v in buf.tensors().items():
        out[k] = float(v.numel() * v.element_size())
    out["total_mb"] = sum(v for k, v in out.items() if k != "total_mb") / 1e6
    return out


def rss_mb() -> float:
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / 1e6
    except Exception:                                # noqa: BLE001
        return float("nan")


def cuda_mb() -> tuple[float, float]:
    """`(已分配, 已保留)` MB（CPU 上跑 ⇒ `(nan, nan)`）。M2b 长跑的显存泄漏监测用。"""
    if not torch.cuda.is_available():
        return float("nan"), float("nan")
    return (float(torch.cuda.memory_allocated()) / 1e6,
            float(torch.cuda.memory_reserved()) / 1e6)


def children_rss_mb() -> float:
    """所有**子进程**（rollout worker）的 RSS 之和 MB —— 与主进程 RSS 分开报。"""
    try:
        import psutil

        me = psutil.Process()
        return float(sum(c.memory_info().rss for c in me.children(recursive=True))) / 1e6
    except Exception:                                # noqa: BLE001
        return float("nan")


def decompose_update_cost(policy: Policy, buf: RolloutBuffer, *, device: str,
                          minibatch: int = 2048, seed: int = 0) -> dict[str, float]:
    """把一个 minibatch 的 update 成本拆开：**CNN 前向 / 头前向 / 头反向+step / 其余**。

    为什么单独做：`train_scope=head` 时骨干**没有反向**（`requires_grad=False` ⇒ 不建图），
    所以"CNN 前向"就是 update 的硬底；把它与"头的前向+反向+Adam"分开报，才知道再放大 batch /
    换 scope 时钱花在哪。**用真实 minibatch 的 board/stats**（不是随机张量）。
    """
    import time as _t

    cols = buf.tensors()
    n = min(int(minibatch), int(cols["reward"].shape[0]))
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(int(cols["reward"].shape[0]), generator=g)[:n]
    # ⚠️ **M13**：`--board-dtype fp16` 时列是 half ⇒ **先 `.float()`** 再进卷积
    #    （`Policy.forward` 内部会抬，但这里直接调 `encode_parts`，不抬就 dtype 不匹配直接崩）
    board = cols["board"][idx].to(device).float()
    stats = cols["stats"][idx].to(device)
    entities = cols["entities"][idx].to(device) if "entities" in cols else None
    obs = {"board": board, "stats": stats}
    if entities is not None:
        obs["entities"] = entities
    if policy.quiet_future:
        for name in RolloutBuffer.FUTURE_COLUMNS:
            obs[name] = cols[name][idx].to(device)
    avail = cols["avail_mask"][idx].to(device)
    mid = cols["macro_id"][idx].to(device)
    hidden = int(getattr(policy, "enc").LATENT_DIM) if hasattr(policy.enc, "LATENT_DIM") else 16

    def _sync():
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    out: dict[str, float] = {"n": float(n)}
    with torch.no_grad():
        _sync(); t0 = _t.perf_counter()
        features = policy.features(board, stats, entities)
        _sync(); out["cnn_fwd_s"] = _t.perf_counter() - t0
        _sync(); t0 = _t.perf_counter()
        # 用 `head_logits`（= 线性头 + **M9** 残差支路）：否则 `--head-mlp 64` 的额外成本会被漏算
        policy.head_logits(features)
        if policy.quiet_future:
            policy.quiet_future_branch(features, obs["future_board"], obs["future_stats"],
                                       obs["future_valid"], current_board=board)
        _sync(); out["head_fwd_s"] = _t.perf_counter() - t0
        _sync(); t0 = _t.perf_counter()
        logp = masked_log_softmax(policy(obs), avail)
        _sync(); out["full_fwd_s"] = _t.perf_counter() - t0
    # 头反传 + Adam（train_scope=head 时唯一有梯度的地方）
    opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=0.0)
    _sync(); t0 = _t.perf_counter()
    lp = masked_log_softmax(policy(obs), avail)
    loss = lp.gather(1, mid.view(-1, 1)).squeeze(1).sum()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    _sync(); out["fwd_bwd_s"] = _t.perf_counter() - t0
    out["small_batch"] = 0.0 if n >= 1024 else 1.0
    return out


def class_hist_from_buffer(buf: RolloutBuffer, macro: Sequence[int]) -> np.ndarray:
    cols = buf.tensors()
    hist = np.zeros(NUM_CLASSES, dtype=np.int64)
    for slot, cls in enumerate(macro):
        hist[int(cls)] = int((cols["macro_id"] == slot).sum())
    return hist


# ─── 3b. 计数式探索奖励（**默认关**；用户 2026-11-22 设计，同日改成 `1/(x+ε)`） ────
#: `f` 的注册表。**只实现用户设计里的 `inv`**：没人验证过的档位不该出现在 CLI 上
#: （否则 `--explore-f xxx` 就是一个"看起来能跑、其实没人知道会怎样"的口子）。
EXPLORE_F = {"inv": "f(x)=1/(x+eps)",
             "share": "f(x)=-x/sum(N)（份额，尺度无关）",
             "gauss": "f(x)=exp(-(x/M)^2)（有界 (0,1] + 软阈值 M）"}
#: **`gauss` 的软阈值 `M`**（`--explore-f-M`）：`N_i = M` ⇒ `f = 1/e ≈ 0.37`；`N_i ≪ M` ⇒ `f≈1`。
#: 只在 `--explore-f gauss` 时被读（其余口径忽略它 ⇒ 默认路径逐位不变）。
EXPLORE_F_M_DEFAULT = 1.0e4
#: **`r_aux` 的三种结构**（`--explore-r-aux`；默认 `centered` = 现状 ⇒ 逐位不变）
#: `centered`  = `β(f_i − mean_j f_j)`：**比平均更频繁的类拿负奖** ⇒ HOLD（N≈1e5）负奖最重
#:               ⇒ E27 实测 HOLD 667→567/千、BUILD 145→200/千、`coins_p90` 128→57（**它在惩罚攒钱**）
#: `one_sided` = `β·max(0, f_i − mean f)`：冷门类拿正奖、热门类 **0**（不扣分）
#: `raw`       = `β·f_i`：`f≥0` ⇒ **r_aux ≥ 0 恒成立**，没有任何类被扣分
EXPLORE_R_AUX_MODES = ("centered", "one_sided", "raw")
#: `--explore-eps` 的允许区间（用户 2026-11-22 定的 0.05–1.0；默认 0.2）
EXPLORE_EPS_RANGE = (0.05, 1.0)
EXPLORE_EPS_DEFAULT = 0.2
#: `--explore-scope`：`available`（**默认**）= 只在**本步真正可用的类**上取平均（"只比可比的类"）；
#: `all` = 中心化基线在**全部 24 个类**上取平均。
#: ⚠️ 2026-11-23 默认从 `all` 改成 `available`（用户按 M53 的结论拍板：`all` 只把可选类之间的
#: 相对差异**稀释**掉，不改变方向）。奖励版 E6b 是**显式**传 `--explore-scope available` ⇒ 复现不受影响。
EXPLORE_SCOPES = ("all", "available")
EXPLORE_SCOPE_DEFAULT = "available"

# ─── 3b-2. **剂量的三个口径**（`--explore-dose-mode`，2026-11-25 审计后加；默认 cum 逐位不变）──
#: `cum`（**默认**）= `f=1/(N_cum+ε)`，即**现行**实现：`N` 跨 iter 累计 ⇒ `Δf ~ O(1/N̄)` 会自己塌
#:   （E20/E21 实测：iter0 的 15.7%/5.0% 剂量到 iter1 就掉到 0.4%）。
#: `window` = `N` 换成**最近 W 个 iter 的类频次之和**（`--explore-window`，默认 10）⇒ `Δf ~ O(1/W)`
#:   与训练跑了多久无关 ⇒ **剂量不塌**；代价：`ε` 相对 `N~W·每iter决策数` 已可忽略 ⇒ 剂量由 `W` 决定。
#: `adapt` = 保持 `f=1/(N_cum+ε)`，但把 β 补偿成 `β_eff = β0·clamp(max(N̄,N̄0)/N̄0, 0.1, 10)`
#:   （`N̄` = `counts.mean()`，`N̄0` = **iter0 结束时**的 `N̄`）⇒ `β·Δf` 在一段时间内恒定。
#:   ⚠️ 补偿被 **10×** 的钳位限制住：`N̄` 涨过 10×（E20/E21 是 **1 个 iter** 就 >20×）之后剂量仍会塌。
EXPLORE_DOSE_MODES = ("cum", "window", "adapt")
EXPLORE_DOSE_MODE_DEFAULT = "cum"
#: `window` 模式的窗口长度（iter 数）
EXPLORE_WINDOW_DEFAULT = 10
#: `adapt` 的补偿钳位 `[lo, hi]`（乘在 β0 上）
EXPLORE_ADAPT_CLAMP = (0.1, 10.0)
#: `--explore-dose-min-pct`：本 iter 的 `100·Σ|r_aux|/Σ|r_true|` 低于它就 **raise**（0 = 不检查）
EXPLORE_DOSE_MIN_PCT_DEFAULT = 0.0
#: ─── **主方案（2026-11-26 用户定，比 window/adapt 更简单）** ──────────────────
#: `--explore-f-shift K` ⇒ **`f(N) = 1/(max(0, N−K) + ε)`**，`N` 用**累计**计数（与现行同一套 `N_cum`）。
#: * `N ≤ K` ⇒ `f ≡ 1/ε`（**恒定最大**）⇒ 阈值前力度**不变** ⇒ 只要还有类没到 K（如类 8 的 N 只有
#:   几十），它的 f 就还是满的 ⇒ `Δf` 巨大 ⇒ **剂量不塌**；
#: * `N > K` ⇒ 才开始 `1/(N−K)` 衰减 ⇒ **练够了自然退火**（"阈值后自退火"）。
#: * `K=0`（**默认**）⇒ `max(0, N−0) = N` ⇒ **与现行公式逐位相同**（硬承诺，有 A/B 自检）。
#: * 与 `--explore-beta-gate-min-count` **正交**：门控挡的是 β（"整体关灯"），shift 挡的是 `f` 的
#:   有效计数（"这类已经练够了没"），两者可同时开。
#: * `window` / `adapt` 保留作**可选后备**（见上面的 `EXPLORE_DOSE_MODES`），不是默认。
#: * 🔴 **`N_i` 与 `f_i` 都是"按类独立"的，不是共享一个计数器**（2026-11-26 用户强调，别实现成
#:   共享）：`N_i` = **类 i 自己被真正执行（被选中）的累计次数**（`ExploreCounter.counts[i]`，
#:   每类各自累加）；`f_i = 1/(max(0, N_i − K) + ε)` 每类**各自**一条衰减曲线；
#:   选到类 `i` 时 `r_aux(i) = β·(f_i − mean_{j∈SCOPE} f_j)`，其中均值是**对 scope 内各类的
#:   `f_j` 取值**取平均（**不是**对计数取平均）。⇒ 语义是"**某类**还没练够 ⇒ **它的**
#:   `f_i` 恒为 `1/ε`（最大）⇒ 它与热门类的差一直很大"，**不是**"所有类都过 K 才一起衰减"。
#:   自检里有一条专防这个（8 类里只有 A 的 `N_A ≤ K` ⇒ `f_A` 必须恰为 `1/ε`）。
EXPLORE_F_SHIFT_DEFAULT = 0


def explore_beta_eps_used(explore_eps: float, explore_beta_eps: float | None) -> float:
    """**奖励的 `f` 真正用的 ε** —— 全流程唯一真源（`--explore-beta-eps` 优先）。

    ⚠️ 2026-11-25 审计（`docs/ppo_pipeline_audit_20261123.md` R2）：这个值原来只在
    `ExploreCounter` 构造处算对，**打印 / jsonl 的 `explore_eps` / `explore_counts.csv` 的
    eps+f_cum 三处仍在用 `--explore-eps`（= goal-bias 的 ε，E21 是 50，实际用的是 0.2）** ⇒
    日志自相矛盾、CSV 的 f 偏小 250×。现在四处都调这一个函数。
    """
    return float(explore_eps if explore_beta_eps is None else explore_beta_eps)


def explore_window_counts(hist: Sequence[np.ndarray], window: int) -> np.ndarray:
    """`window` 模式的 `N`：**最近 `window` 个 iter** 的逐类执行次数之和（槽位索引）。

    `hist` = `ExploreCounter.hist`（每项是本 iter 的 24 维逐类计数，末尾是最新的一 iter）。
    `Δf ~ O(1/(W·每iter次数))` 与"训练跑了多久"无关 ⇒ **剂量不塌**；代价：`ε` 相对
    `N~W·每iter次数` 已可忽略 ⇒ 剂量由 `W` 决定（`W` 越小剂量越大）。
    """
    w = int(window)
    if w < 1:
        raise ValueError(f"--explore-window 必须 ≥ 1，收到 {w}")
    h = list(hist)[-w:]
    if not h:
        return np.zeros(0, dtype=np.int64)
    return np.sum(np.stack([np.asarray(x, dtype=np.int64) for x in h]), axis=0)


def explore_beta_adapt(beta: float, counts: Any, n_bar0: float | None, *,
                       clamp: tuple[float, float] = EXPLORE_ADAPT_CLAMP) -> tuple[float, float]:
    """`adapt` 模式的**β 补偿** ⇒ `(β_eff, 乘子)`：`β0·clamp(max(N̄,N̄0)/N̄0, lo, hi)`。

    * `N̄ = counts.mean()`（`counts` 是**累计**执行次数、本 iter 开始之前的值）；
    * `N̄0` = **第一次 `apply()` 之后**的 `N̄`（= iter0 结束）。`N̄0 is None`（= iter0）⇒
      乘子恰 **1.0** ⇒ iter0 与 `cum` **逐位相同**（这条是刻意的，不是巧合）；
    * `max(N̄, N̄0)` ⇒ 乘子**下界是 1.0**（`lo` 只是防御性常量，`max` 之后用得着它的场合是
      `N̄0` 异常大/小时）；`hi=10` ⇒ 补偿最多 10×，`N̄` 涨过 10× 之后剂量**仍会塌**（E20/E21 是
      1 个 iter 就 >20× ⇒ **`adapt` 只兜得住前 ~10 个 iter**，这是它不如 `f-shift` 的地方）。

    为什么能补偿：剂量 ≈ `β·Δf`，而 `Δf ≈ O(1/N̄)` ⇒ `β·N̄ = const` 就把"内在自退火"抵掉了。
    """
    b = float(beta)
    naive = np.asarray(counts, dtype=np.float64).reshape(-1)
    n_bar = float(naive.mean()) if naive.size else 0.0
    if n_bar0 is None or float(n_bar0) <= 0.0:
        return b, 1.0
    lo, hi = (float(clamp[0]), float(clamp[1]))
    scale = min(max(max(n_bar, float(n_bar0)) / float(n_bar0), lo), hi)
    return b * scale, scale


def explore_dose_check(ratio: float, min_pct: float, *, it: int = 0, beta: float = 0.0,
                       mode: str = EXPLORE_DOSE_MODE_DEFAULT, f_shift: int = 0,
                       eps: float = EXPLORE_EPS_DEFAULT) -> float:
    """**剂量闸门**：`100·Σ|r_aux|/Σ|r_true| < min_pct` ⇒ raise；否则返回百分数。

    为什么需要它（审计 R1）：`f=1/(N+ε)` 的 `Δf ~ O(1/N̄)` ⇒ 剂量会在 1–2 个 iter 内**静默**
    掉到 0.4%（E20/E21 实测），然后照常跑完 160 iter 并产出一个"足剂量学不会"的假结论。
    `min_pct <= 0`（默认）⇒ **不检查**（返回百分数，一个字节都不多做）。

    ⚠️ 做成独立函数是刻意的：`main()` 与自检**共用同一实现**（否则"自检测的不是 main 那一份"，
    正是审计 R3 的形状）。
    """
    pct = 100.0 * float(ratio)
    mp = float(min_pct)
    if mp > 0.0 and pct < mp:
        raise RuntimeError(
            f"--explore-dose-min-pct={mp:g}：iter {it} 的剂量 Σ|r_aux|/Σ|r_true| = {pct:.4f}% "
            f"< {mp:g}%（β={float(beta):.6g}、mode={mode}、f_shift={int(f_shift)}、ε={float(eps):g}）"
            f"⇒ 剂量已静默归零，不再继续跑（要跑完就把 `--explore-dose-min-pct 0` 或不给）")
    return pct


def parse_dose_band(spec: str) -> tuple[float, float]:
    """解析 `--explore-dose-band-pct "10,25"` ⇒ `(10.0, 25.0)`（百分数，闭区间）。

    空串 ⇒ 调用方不该调它（默认 = 不检查）。非法/lo>hi/负值 ⇒ 直接 raise（不静默降级）。
    """
    raw = str(spec).replace("，", ",").strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 2:
        raise SystemExit(f"--explore-dose-band-pct 要 `\"lo,hi\"` 两个数，收到 {spec!r}")
    try:
        lo, hi = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise SystemExit(f"--explore-dose-band-pct 解析失败：{spec!r}（{exc}）") from exc
    if lo < 0.0 or hi <= lo:
        raise SystemExit(f"--explore-dose-band-pct 必须 0 ≤ lo < hi，收到 {lo:g},{hi:g}")
    return lo, hi


def explore_beta_loop_scale(adv_env_prev: Any, adv_env0: Any, *,
                            lo: float = 0.25, hi: float = 4.0) -> float:
    """**闭环 β 的倍率**（`--explore-beta-loop 1`）：`clamp(adv_std_env_{t−1} / adv_std_env_0, lo, hi)`。

    为什么这样做能让剂量恒定：`dose = 100·r_aux_std / adv_std_env`，而 `r_aux_std ∝ β`
    ⇒ 取 `β ∝ adv_std_env` 恰好抵消漂移。`iter 0` 没有上一步 ⇒ 调用方跳过（scale = 1.0）。
    钳位 `[lo, hi]` 是防止"某一步 adv_std_env 异常小/大"把 β 拉飞（默认 0.25×–4×）。
    """
    a0 = float(adv_env0)
    a1 = float(adv_env_prev)
    if not np.isfinite(a0) or not np.isfinite(a1) or a0 <= 0.0 or a1 <= 0.0:
        return 1.0
    return float(min(max(a1 / a0, float(lo)), float(hi)))


def explore_dose_band_check(pct: Any, band: tuple[float, float], *, it: int = 0,                            beta: float = 0.0, fname: str = "inv") -> None:
    """**剂量带护栏**：`pct = 100·r_aux_std/adv_std_env` 落在 `band` 外 ⇒ raise。

    为什么用 `adv_std_env`（只用 `r_env` 算的 adv std）当分母：`r_aux` 会**抬高**它自己的分母
    （奖励进了 return ⇒ adv std 变大）⇒ 用 `adv_std`（含 r_aux）算的比值会被自己的剂量"稀释"，
    永远卡在一个常数值（E22 实测 β=4/8/12/20 全是 ~5%）⇒ **那个口径不能用来定剂量**。
    """
    if pct is None:
        return
    v = float(pct)
    if not np.isfinite(v):
        return
    lo, hi = float(band[0]), float(band[1])
    if v < lo or v > hi:
        raise RuntimeError(
            f"--explore-dose-band-pct={lo:g},{hi:g}：iter {it} 的剂量 "
            f"100·r_aux_std/adv_std_env = {v:.3f}% 落在带外（β={float(beta):.6g}、f={fname}）"
            f"⇒ 剂量口径不对，不再继续跑（要跑完就把 `--explore-dose-band-pct` 留空）")


def explore_dose_keys(mode: str, window: int, min_pct: float, f_shift: int) -> dict[str, Any]:
    """**剂量读数的 jsonl 键**（只读；`{}` = 一个键都不加）。

    ⚠️ **默认参数（`cum` + `min_pct=0` + `f_shift=0`）必须返回 `{}`** —— 这是
    "默认关 ⇒ train.jsonl 键集合不变 / 数值字段逐位不变"的硬保证（有单测断言）。
    """
    m, mp, ks = str(mode), float(min_pct), int(f_shift)
    if m == EXPLORE_DOSE_MODE_DEFAULT and mp <= 0.0 and ks == 0:
        return {}
    d: dict[str, Any] = {"explore_dose_mode": m}
    if ks != 0:
        d["explore_f_shift"] = int(ks)
    if m == "window":
        d["explore_window"] = int(window)
    if m == "adapt":
        d["explore_beta_adapt_scale"] = None      # 逐 iter 填
    if mp > 0.0:
        d["explore_dose_min_pct"] = mp
    d["explore_dose_ratio_pct"] = None            # 逐 iter 填（= 100·Σ|r_aux|/Σ|r_true|）
    d["explore_dose_std_pct"] = None              # 逐 iter 填（= 100·r_aux_std/adv_std，update 后）
    return d


def explore_f(x: Any, name: str = "inv", eps: float = EXPLORE_EPS_DEFAULT,
              shift: int = EXPLORE_F_SHIFT_DEFAULT, total: Any = None,
              m_scale: float = EXPLORE_F_M_DEFAULT) -> float:
    """`f(x) = 1/(max(0, x − K) + eps)`：`x` = 该类在**本步之前**的累计选择次数。

    `eps` 决定"从来没被选过的类（x=0）"的推力：`f(0) = 1/eps`
    ⇒ `eps=1.0` 时 1.00（软）、`eps=0.2`（默认）时 **5.00**、`eps=0.1` 时 10.00（硬）。
    同时 `f(0) − f(1) = 1/(eps(1+eps))` ⇒ **`r_aux` 的绝对量级 ≈ β/eps**（见 `docs/e5a_critic_noq_*.md`
    的实测表）⇒ **真正该调的是 `β/ε` 这个组合**，单看 β 会误判 5 倍。

    **`shift=K`（`--explore-f-shift`，主方案，2026-11-26）**：`x ≤ K` ⇒ `f ≡ 1/eps`（最大、**恒定**）
    ⇒ 阈值前**力度不变、剂量不塌**；`x > K` ⇒ 才 `1/(x−K)` 衰减 ⇒ 阈值后自然退火。
    ⚠️ **`K=0` ⇒ `max(0, x−0) ≡ x`（float64 上精确恒等）⇒ 与改动前逐位相同**。

    🔴 `K` 是**一个标量阈值，但对每个类各自比较**：调用方传进来的 `x` 必须是**这一类自己的**
    执行次数 `N_i`（不是全局总和、不是平均）。`f_i` 因此每类一条独立的衰减曲线。

    **`share`（`--explore-f share`，2026-11-26 用户拍板的主方案）**：`f_i = −N_i / Σ_j N_j`
    （**负份额**）⇒ `r_aux = β·(mean_j s_j − s_i) ∈ [−β, +β]`
    ⇒ **与 `N` 的量级完全无关**（不需要 `eps`/`shift`）⇒ **β 直接就是剂量的旋钮**，
    不会像 `inv` 那样在 `N` 到千级后把常见类的 `f` 压成 0（E22 就是这么塌的）。
    ⚠️ `total = Σ_j N_j`（**必须**由调用方传进来；`total <= 0` ⇒ 返回 0.0，即"N 全 0 时 r_aux ≡ 0"）。
    """
    if name == "inv":
        return 1.0 / (max(0.0, float(x) - float(shift)) + float(eps))
    if name == "share":
        t = 0.0 if total is None else float(total)
        if t <= 0.0:                      # N 全 0 ⇒ f ≡ 0 ⇒ 中心化后 r_aux ≡ 0（不是 1/0）
            return 0.0
        return -float(x) / t
    if name == "gauss":
        # `f = exp(−(N/M)²)`：`N≪M ⇒ f≈1`（力度不变）、`N=M ⇒ 0.368`、`N≫M ⇒ 快速到 0`
        # ⇒ **有界 (0,1] + 显式软阈值 M**（用户 2026-11-26 定的口径）。
        mm = float(m_scale)
        if mm <= 0.0:
            raise ValueError(f"--explore-f-M 必须 > 0（收到 {m_scale!r}）")
        return float(math.exp(-(float(x) / mm) ** 2))
    raise ValueError(f"--explore-f 只支持 {sorted(EXPLORE_F)}，收到 {name!r}")


def explore_beta_at(beta0: float, beta_end: float | None, it: int, iters: int) -> float:
    """该 iter 的**有效 β**（M53 时间衰减；用户 2026-11-23 要求，默认**关**）。

    * `beta_end is None`（默认）⇒ **恒等于 `beta0`** ⇒ 与"没有衰减"逐位相同；
    * `beta_end == beta0` ⇒ 同上（显式写"不衰减"也不改任何数值）；
    * 否则**两端钉住的几何插值**：`β_t = β0 · (β_end/β0)^{t/(T−1)}`（T=`iters`）
      ⇒ `t=0` 恰好 β0、`t=T−1` 恰好 β_end。

    **为什么需要这条**（不是"保险丝"，是有实测反例的）：计数式奖励**不会自退火到 0**。
    `docs/e5a_critic_noq_20261122.md` §3.5 的实测是 `ratio 717% → 401.9%(it10) → 395.3%(it40)`
    之后**停住**：冷门类依赖稀有状态（"200 币的二阶升级"那种），被选中的次数天然拉不平 ⇒
    `1/N_i − mean` 停在某个**稳态差**上。⇒ β 大时风险不是"浪费初期算力"，而是
    **永久偏置留在最终策略里**。显式衰减把"大 β 只影响前期"变成真命题。

    **为什么不用 `β0·0.5^{t/τ}`**：那个式子**没有端点保证**（τ 取大一点末期 β 仍然显著）。
    要等价于"半衰期 τ"，用 `beta_end = beta0·0.5^{(T−1)/τ}` 反推即可：
    例 `β0=0.02, T=120, τ=30` ⇒ `beta_end = 0.02·0.5^{3.97} = 1.28e-3`。
    """
    b0 = float(beta0)
    if beta_end is None:
        return b0
    be = float(beta_end)
    if be == b0:
        return b0                                   # 显式"不衰减"⇒ 与改动前逐位相同
    if b0 <= 0.0:
        raise ValueError(f"--explore-beta-end 只在 beta>0 时有意义（收到 beta0={b0}）")
    if be <= 0.0:
        raise ValueError("--explore-beta-end 必须 > 0（几何插值到 0 会除零；"
                         "要'末期关掉'就取 β0 的 ~5%，例 0.02 → 0.001）")
    n = max(int(iters) - 1, 1)
    frac = min(max(float(it) / float(n), 0.0), 1.0)
    return b0 * (be / b0) ** frac


def explore_beta_at_gated(beta0: float, beta_end: float | None, t: int, iters: int, *,
                          t_open: int | None) -> float:
    """**门控版 β**（`--explore-beta-gate-min-count K2`，2026-11-25 用户要求）。

    ```
    t_open is None（门控还没放行）        ⇒ **恰 beta0**（不退火）
    t <= t_open                          ⇒ 恰 beta0（放行那一 iter 仍是满剂量）
    t >  t_open：u=(t−t_open)/(T−1−t_open) ⇒ **线性**从 beta0 降到 beta_end
    T−1 == t_open（放行落在最后一个 iter）  ⇒ 直接取 beta_end（**不除零**）
    `beta_end is None` 或 `beta_end == beta0` ⇒ 恒 beta0（没有"降"这回事）
    ```

    ⚠️ 与 `explore_beta_at()`（老路径）的**两处**差别，都是刻意的：
      1. 门控期不再从 t=0 就降；
      2. 降的形状是**线性**（老路径是几何 `β0·(β_end/β0)^{t/(T−1)}`）—— 线性才能落到 0。
    `--explore-beta-gate-eta-scale 0` ⇒ 走老路径（`explore_beta_at`）⇒ 与改动前逐位相同。

    ⚠️ 再强调一次：**β 是"外部衰减"、`f(N_i)` 是"内在衰减"，两件事**。
    `r_aux = β·(f(N_i) − mean f)` 里 `f=1/(N+ε)` 自己会随计数掉；β 管的是"这条奖励通道整体关灯"。
    """
    if t_open is None:
        return float(beta0)
    b0 = float(beta0)
    if beta_end is None or float(beta_end) == b0:
        return b0
    be = float(beta_end)
    denom = int(iters) - 1 - int(t_open)
    if denom <= 0:
        return be if int(t) >= int(t_open) else b0
    if int(t) <= int(t_open):
        return b0
    if int(t) >= int(iters) - 1:          # 末期**精确**等于 beta_end（避免 0.001→0.0010000000000000009）
        return be
    u = float(min(int(t) - int(t_open), denom)) / float(denom)
    return float(b0 + (be - b0) * u)


def explore_beta_gate_min(counts: Any, slots: Sequence[int]) -> int:
    """门控的 `min_j N_j`：**被奖励的动作类**在关注集合上的**最小累计执行次数**。

    `counts` = `ExploreCounter.counts`（按槽位索引的累计选择次数 = 类的"执行次数"）；
    `slots` = 关注集合的**槽位**（`--explore-focus-classes`，空 ⇒ 全部类）。
    """
    c = np.asarray(counts, dtype=np.int64).reshape(-1)
    idx = [int(s) for s in slots] if len(list(slots)) else list(range(c.shape[0]))
    if not idx:
        return 0
    return int(min(int(c[s]) for s in idx))


def parse_focus_classes(spec: Any, macro: Sequence[int]) -> tuple[int, ...]:
    """解析 `--explore-focus-classes`（类号逗号分隔）⇒ **槽位**元组；空串 ⇒ `()`（= 全部类）。

    ⚠️ 类号 → 槽位要走 `macro`（本仓库恒等，但别假定）；越界/重复 ⇒ raise。
    """
    slot_of = {int(c): i for i, c in enumerate(macro)}
    out: list[int] = []
    for x in str(spec).replace(";", ",").split(","):
        s = x.strip()
        if not s:
            continue
        if not s.lstrip("-").isdigit():
            raise ValueError(f"--explore-focus-classes 里的 {s!r} 不是类号")
        c = int(s)
        if c not in slot_of:
            raise ValueError(f"--explore-focus-classes 里的类号 {c} 越界")
        if slot_of[c] in out:
            raise ValueError(f"--explore-focus-classes 有重复类号 {c}")
        out.append(int(slot_of[c]))
    return tuple(out)


class ExploreCounter:
    """跨 worker / 跨 iter 的**全局**选择计数 `N_i` + 逐 step 的计数式探索奖励。
    ```
        r_aux(t) = beta · [ f(N_i(t)) − mean_{j ∈ avail(t)} f(N_j(t)) ]，
        f(x)     = 1/(max(0, x − K) + eps)        ← `K = --explore-f-shift`（默认 0）
    ```

    🔴 **"全局"指"跨 worker/跨 iter 汇总"，不是"所有类共享一个计数器"**（2026-11-26 用户强调）：
    对每个类 `i` 各有自己的 `N_i`（= 类 `i` **自己被选中**的累计次数，`self.counts[i]`），
    各有自己的 `f_i`（`K` 是同一个标量阈值，但 `N_i ≤ K` 是**逐类各自**判定的）；
    `mean_{j∈SCOPE} f_j` 是**对 scope 内各类的 `f` 取值取平均**，不是对计数取平均。
    ⇒ `K` 的语义：**某类自己**还没练够（`N_i ≤ K`）⇒ 它的 `f_i` 恒为 `1/eps`（最大）⇒
    它与热门类的差一直很大；**不是**"所有类都过 `K` 才一起开始衰减"。
    `window` 口径同理（窗口计数也是**逐类**的）。

    * `N_i` = 类 i 在**本步之前**的累计选择次数（**不含本步**）。这一条必须写清：若用"含本步"的
      口径，**首次选中一个罕见类会拿到负奖**（它的 f 从 `1/eps` 掉到 `1/(1+eps)`，而其它没被选过的类
      的 f 还是 `1/eps` ⇒ `f(N_i) − mean = −1/(eps(1+eps))`），正好把设计意图（"罕见类拿正奖"）做成反向。
      不含本步时：全新类的 f 最大、老类的 f 很小 ⇒ 罕见/新类拿正奖、常见类拿负奖（有手算断言）。
    * 🔴 **`mean_j` 的口径由 `--explore-scope` 决定**（两条都实现了，日志/CSV 里记 scope）：

      - `available`（"只比可比的类"）：只对**本步 `available_classes` 里的类**取平均；
        结构性不可用的类（如二阶升级要 200 金币、开局选不到）既不参与、也不拿负奖。
      - `all`（**默认**，用户倾向）：对**全部 24 个类**取平均。

      ⚠️ **`all` 的数学后果必须说清**（它是"变弱"，不是"变歪"）：bonus 只作用在**实际被选中的
      那一个类**上（每步只有一个类拿到 `r_aux`）。`all` 模式下，那些**永远选不到**的类 `N=0`
      ⇒ `f = 1/ε`（ε=0.2 时 5.0）⇒ 它们把 `mean_j f(N_j)` **抬高** ⇒ 每个真正被选中的类都拿到一个
      **近乎恒定的负偏移**。而 PPO 的 advantage = 回报 − 基线（且此处还做 batch 归一化）⇒ 这个
      恒定偏移**在减基线时基本抵消**。⇒ 净效果不是"推动去选不可用类"（不可用类**永远不会被奖励**，
      因为它**永远不被选中**，这是这套机制的硬约束），而是**把可选类之间的相对差异稀释掉**
      ⇒ **`all` 让探索信号变弱**。实测见 `docs/e5a_critic_noq_20261122.md` §"scope 量级对比"
      （`all` 的被选中类 r_aux **std 明显更小**）。

      要让"难达的动作"真正变可达，正确的工具是**前置条件奖励**（precondition bonus），例如
      "金币 ≥ 该升级成本 且 场上有可升级塔"时给小额正奖 —— 直接奖励"攒到 200 币"这个前置状态。
      **类计数奖励做不到这件事**（它只看"这个类被选过几次"，看不见前置条件）。本次不实现。
    * `mean_j` 是**逐 step** 的基线（不是每 iter 一个常数）：减去它之后 `r_aux` 的逐 iter 合计 ≈ 0 ⇒
      不引入"整体正向偏移"（那只会把回报整体抬高、对 advantage 无意义，且会和 `gamma<1` 混在一起说不清）。
    * `f` 随计数衰减 ⇒ 各类 `N_i` 同量级增长时 `|r_aux| ~ O(β/ε)` 但**差值** ~ `O(1/N̄)` ⇒ **后期自退火**。
      （严格说：若分布**极端偏斜**且不收敛，`1/N_i − mean` 会停在某个稳态差上，不再趋 0。）
    * `beta == 0` ⇒ `apply()` **立刻返回 None**，`main()` 里整块 `if` 不执行（默认路径一个字节都不多跑）。

    **为什么在主进程算、而不是在 worker 里算**（与"每 iter 结束后汇总同步"是等价的）：

    1. rollout 的 reward **不反馈**进本局的采样（PPO 的 reward 只进 return/advantage，不参与 `multinomial`）
       ⇒ 主进程在 update 前算，与 worker 在采集时算，**轨迹逐位等价**；
    2. 主进程手里有本 iter 的**全部**行（`macro_id` / `avail_mask` 本来就在 buffer 里，D-M2-1 的真源）
       ⇒ "跨 worker 的全局计数"天然成立，**不需要新 IPC/共享计数**（少一条可能不同步的共享状态）；
    3. buffer 的行序（按 game 拼装后的行序）是确定的 ⇒ 计数序列**可复现**，同 seed 同读数。
       （worker 各自计数再汇总的写法会依赖 worker 调度顺序 ⇒ 不可复现。）

    唯一的口径近似：同 iter 内不同局的步是"按行序串行计数"的，而不是"真并发瞬间"的计数 ——
    对 `f=1/(x+eps)` 这种**慢变**函数，二者只在第 1-2 个 iter（N 还很小）才可能有可见差别（未验证）。
    """

    def __init__(self, n_macro: int, fname: str = "inv", eps: float = EXPLORE_EPS_DEFAULT,
                 scope: str = EXPLORE_SCOPE_DEFAULT,
                 mode: str = EXPLORE_DOSE_MODE_DEFAULT, window: int = EXPLORE_WINDOW_DEFAULT,
                 f_shift: int = EXPLORE_F_SHIFT_DEFAULT,
                 f_m: float = EXPLORE_F_M_DEFAULT,
                 r_aux_mode: str = "centered"):
        if str(fname) not in EXPLORE_F:
            raise ValueError(f"--explore-f 只支持 {sorted(EXPLORE_F)}，收到 {fname!r}")
        if str(r_aux_mode) not in EXPLORE_R_AUX_MODES:
            raise ValueError(f"--explore-r-aux 只能是 {EXPLORE_R_AUX_MODES}，收到 {r_aux_mode!r}")
        lo, hi = EXPLORE_EPS_RANGE
        if not (lo - 1e-12 <= float(eps) <= hi + 1e-12):
            raise ValueError(f"--explore-eps 必须在 [{lo}, {hi}]，收到 {eps!r}")
        if str(scope) not in EXPLORE_SCOPES:
            raise ValueError(f"--explore-scope 只能是 {EXPLORE_SCOPES}，收到 {scope!r}")
        if str(mode) not in EXPLORE_DOSE_MODES:
            raise ValueError(f"--explore-dose-mode 只能是 {EXPLORE_DOSE_MODES}，收到 {mode!r}")
        if int(window) < 1:
            raise ValueError(f"--explore-window 必须 ≥ 1，收到 {window!r}")
        if int(f_shift) < 0:
            raise ValueError(f"--explore-f-shift 必须 ≥ 0，收到 {f_shift!r}")
        self.n_macro = int(n_macro)
        self.fname = str(fname)
        self.eps = float(eps)
        self.scope = str(scope)
        #: **剂量的口径**（`cum` 默认 = 现行；`window` / `adapt` 是可选后备）
        self.mode = str(mode)
        #: `window` 模式的窗口长度（iter 数）
        self.window = int(window)
        #: **主方案**：`f(N)=1/(max(0,N−K)+ε)` 的 K（默认 0 ⇒ 逐位不变）
        self.f_shift = int(f_shift)
        #: **`gauss` 的软阈值 M**（`--explore-f-M`；其余口径忽略它 ⇒ inv/share 逐位不变）
        self.f_m = float(f_m)
        if self.fname == "gauss" and not (self.f_m > 0.0):
            raise ValueError(f"--explore-f-M1 必须 > 0（收到 {f_m!r}）")
        #: **`r_aux` 的结构**（`--explore-r-aux`，默认 `centered` ⇒ 逐位不变）：
        #: `centered`（现状：`β(f−mean f)`）/ `one_sided`（负部截 0）/ `raw`（`β·f`，恒非负）
        self.r_aux_mode = str(r_aux_mode)
        #: `N_i`（按**槽位**索引；跨 iter / 跨局累积）——**门控 / CSV / adapt 都读这一份**
        self.counts = np.zeros(self.n_macro, dtype=np.int64)
        #: 类 i 出现在 `available_classes` 里的**决策数**（跨 iter 累积）——
        #: 用来解释"某类 N 恒为 0"到底是"没人选"还是"根本没得选"（结构性不可用）
        self.avail_counts = np.zeros(self.n_macro, dtype=np.int64)
        #: 最近 `window` 个 iter 的逐类执行次数（`window` 模式算 `N_win` 用；其它模式只留档）
        self.hist: list[np.ndarray] = []
        #: `adapt` 模式的补偿基准 `N̄0`（**iter0 结束时**的 `counts.mean()`；None = 还没定）
        self.n_bar0: float | None = None
        self.iters = 0

    def set_n_bar0(self) -> float:
        """`adapt` 模式的基准 `N̄0`：**第一次 `apply()` 之后**调一次（之后不再改）。"""
        self.n_bar0 = float(np.asarray(self.counts, dtype=np.float64).mean())
        return self.n_bar0

    def n_window(self) -> np.ndarray:
        """`window` 模式真正喂给 `f` 的那个 `N`（`cum`/`adapt` 模式下 = 累计 `counts`）。"""
        if self.mode != "window":
            return self.counts
        if not self.hist:
            return np.zeros(self.n_macro, dtype=np.int64)
        return explore_window_counts(self.hist, self.window)

    def apply(self, macro_ids: Any, avail_mask: Any, beta: float) -> dict[str, Any] | None:
        """按**行序**逐 step 累加计数并算 `r_aux`（float64，长度 = 行数）。`beta==0` ⇒ `None`。"""
        if float(beta) == 0.0:                 # ← 默认路径：一个字节都不多算（硬保证）
            return None
        m = np.asarray(macro_ids, dtype=np.int64).reshape(-1)
        av = np.asarray(avail_mask, dtype=bool)
        n = int(m.shape[0])
        if av.shape != (n, self.n_macro):
            raise ValueError(f"avail_mask 形状 {av.shape} ≠ ({n}, {self.n_macro})")
        # `cnt` = **喂给 `f` 的计数**（`cum`/`adapt` 模式 = 累计；`window` 模式 = 最近 W 个 iter 之和）；
        # `cum` = **累计计数**（`self.counts`，门控 / CSV / `adapt` 都读它 ⇒ 永远维护）。
        if self.mode == "window":
            cnt = [int(x) for x in np.asarray(self.n_window(), dtype=np.int64).reshape(-1)]
        else:
            cnt = [int(x) for x in self.counts]
        cum = [int(x) for x in self.counts]
        #: 本 iter 第一个决策看到的 `N`（= 真正喂 f 的基线；`window` 模式下就是 `N_win`）
        base = np.asarray(cnt, dtype=np.int64)
        #: `Σ_j N_j`（**share 口径**要用；inv 口径不用，但维护它的代价是 O(1)）
        tot_f = float(sum(cnt))
        fv = np.array([explore_f(c, self.fname, self.eps, self.f_shift, tot_f, self.f_m)
                       for c in cnt], dtype=np.float64)
        scope_all = self.scope == "all"
        r = np.zeros(n, dtype=np.float64)
        for t in range(n):
            i = int(m[t])
            if not av[t, i]:                   # 选中的动作必须当时可用（B3 类守卫）
                raise AssertionError(f"第 {t} 行选中的槽位 {i} 不在可用集里（buffer 与策略口径不一致）")
            if scope_all:
                f_sum, n_av = float(fv.sum()), self.n_macro
            else:                              # available：只比可比的类
                a = av[t]
                n_av = int(a.sum())
                if n_av < 1:                   # HOLD 恒在 ⇒ 不该发生
                    raise AssertionError(f"第 {t} 行可用集为空（avail_mask 坏了）")
                f_sum = float(fv[a].sum())
            # ⚠️ 用**本步之前**的 `N_i`（见类文档：含本步会让"首次选罕见类"拿负奖 ⇒ 方向反了）
            _cen = fv[i] - f_sum / n_av
            # **`--explore-r-aux`**（2026-11-26 用户要求；默认 `centered` ⇒ **逐位不变**）：
            #   `centered`  = `β(f_i − mean f)`     ← 现状：**比平均更频繁的类拿负奖**
            #                  ⇒ HOLD（N≈1e5，全场最频繁）负奖最重 ⇒ **它在惩罚攒钱**（E27 实测：
            #                  HOLD 667→567/千、BUILD 145→200/千、`coins_p90` 128→57）
            #   `one_sided` = `β·max(0, f_i − mean f)` ⇒ 冷门类拿正奖、热门类 **0**（不扣分）
            #   `raw`       = `β·f_i`              ⇒ `f≥0` ⇒ **r_aux ≥ 0 恒成立**，没有任何类被扣分
            # ⚠️ 只改 `r_aux` 内部这一处；`reward = r_env + λq + r_aux → GAE → 归一化` 一个字节不动。
            if self.r_aux_mode == "raw":
                r[t] = float(beta) * float(fv[i])
            elif self.r_aux_mode == "one_sided":
                r[t] = float(beta) * float(max(0.0, _cen))
            else:
                r[t] = float(beta) * float(_cen)
            cnt[i] += 1
            tot_f += 1.0                       # `share` 口径：分母也跟着本步 +1（inv 口径不看它）
            fv[i] = explore_f(cnt[i], self.fname, self.eps, self.f_shift, tot_f, self.f_m)
            cum[i] += 1
        self.counts = np.asarray(cum, dtype=np.int64)
        self.hist.append(np.bincount(m, minlength=self.n_macro).astype(np.int64))
        if len(self.hist) > self.window:        # 只留最近 `window` 个 iter（有界内存）
            self.hist = self.hist[-self.window:]
        self.avail_counts += av.sum(axis=0).astype(np.int64)
        self.iters += 1
        return {"r_aux": r, "counts": self.counts.copy(),
                "avail_counts": av.sum(axis=0).astype(np.int64),
                "n": n, "n_window": (None if self.mode != "window" else base)}

    def extremes(self, k: int = 3, macro: Sequence[int] | None = None) -> dict[str, list[dict]]:
        """`k` 个最稀有 / 最常见的槽位（按累计 `N_i`），带 `f(N_i)` —— 护栏日志用。"""
        order = np.argsort(self.counts, kind="stable")
        _fw = self.n_window()                  # `window` 模式下 f 的读物按**窗口计数**算（与实际一致）

        def _rows(idx: Any) -> list[dict[str, Any]]:
            out = []
            _tot_f = float(np.asarray(_fw, dtype=np.int64).sum())
            for i in idx:
                slot = int(i)
                out.append({"slot": slot,
                            "cls": int(macro[slot]) if macro is not None else slot,
                            "n": int(self.counts[slot]),
                            "f": float(explore_f(int(_fw[slot]), self.fname, self.eps,
                                                 self.f_shift, _tot_f, self.f_m))})
            return out
        k = max(int(k), 0)
        return {"rarest": _rows(order[:k]), "commonest": _rows(order[::-1][:k])}


def append_explore_csvs(out_dir: Path, rec: dict[str, Any], *, macro: Sequence[int],
                        counts: np.ndarray, avail_iter: np.ndarray,
                        avail_cum: np.ndarray, hist_iter: np.ndarray) -> None:
    """落盘**各类出现次数曲线**（`explore_counts.csv`）+ 逐 iter 的护栏读数（`explore_bonus.csv`）。

    为什么单独落 CSV（train.jsonl 里也有）：长跑后要画"每个类的 N_i 随 iter 的曲线"，
    从 jsonl 里挖 24×40 个数不如直接 `read_csv().pivot()` 方便；两个文件都是**追加写**。
    `n_avail_*` 列 = 该类出现在可用集里的决策数 ⇒ "N=0 是没人选还是根本没得选"一眼可辨。
    """
    out_dir = Path(out_dir)
    it = int(rec["iter"])
    beta = float(rec["explore_beta"])
    eps = float(rec["explore_eps"])
    # ⚠️ 2026-11-26 修（审计 R2③）：`eps` / `f_cum` 两列都只认**奖励 `f` 真正用的那个 ε**
    #    （`explore_beta_eps` 设了就用它，否则沿用 `explore_eps`）。此前这里恒用 `--explore-eps`
    #    （= goal-bias 的 ε，E21 是 50，实际 0.2）⇒ `f_cum` 偏小 250×。
    eps_f = float(rec.get("explore_beta_eps", eps))
    # `--explore-f-shift`（默认 0 ⇒ 与改前逐位相同）：f_cum 必须用**实际施加的 f** 复算
    f_shift = int(rec.get("explore_f_shift", 0) or 0)
    cnt_cls = np.zeros(NUM_CLASSES, dtype=np.int64)      # 槽位 → 类号（macro 可能不是恒等映射）
    for slot, cls in enumerate(macro):
        cnt_cls[int(cls)] += int(counts[slot])
    p = out_dir / "explore_counts.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write("iter,beta,eps,scope,slot,cls,name,n_iter,n_cum,n_avail_iter,n_avail_cum,"
                     "pct_iter,pct_cum,f_cum\n")
        tot_iter = max(int(hist_iter.sum()), 1)
        tot_cum = max(int(cnt_cls.sum()), 1)
        for slot, cls in enumerate(macro):
            c = int(cls)
            # 槽位在 `counts` 里、`f_cum` 也按槽位算（`macro` 恒等时两套等价；见 f 的定义）
            f_cum = explore_f(int(counts[slot]), rec.get("explore_f", "inv"), eps_f, f_shift,
                              float(cnt_cls.sum()),
                              float(rec.get("explore_f_M1", rec.get("explore_f_m",
                                                                     EXPLORE_F_M_DEFAULT))))
            fh.write(f"{it},{beta},{eps_f},{rec.get('explore_scope')},{slot},{c},"
                     f"{class_semantics(c)},"
                     f"{int(hist_iter[c])},{int(counts[slot])},"
                     f"{int(avail_iter[slot])},{int(avail_cum[slot])},"
                     f"{100.0 * int(hist_iter[c]) / tot_iter:.6f},"
                     f"{100.0 * int(counts[slot]) / tot_cum:.6f},"
                     f"{f_cum:.6f}\n")
    p2 = out_dir / "explore_bonus.csv"
    new2 = not p2.exists()
    with open(p2, "a", encoding="utf-8") as fh:
        if new2:
            fh.write("iter,beta,eps,scope,f,r_aux_abs_sum,r_true_abs_sum,ratio,"
                     "r_aux_mean,r_aux_abs_mean,r_aux_std,r_aux_max,r_aux_min,"
                     "top_rare,top_common\n")
        def _fmt(rows: Any) -> str:
            return "|".join(f"{t['cls']}:N{t['n']}:f{t['f']:.3f}" for t in (rows or []))
        top = rec.get("explore_top") or {}
        g = lambda k: (0.0 if rec.get(k) is None else float(rec[k]))   # noqa: E731
        # ⚠️ CSV 的 `eps` 列写**奖励 f 真正用的那个 ε**：`--explore-beta-eps` 设了就用它，
        #    没设就是 `--explore-eps`（⇒ 旧行为逐位不变）。此前这里恒写 `--explore-eps`，
        #    E21 这种"两阶段 ε 分家（50 vs 0.2）"的臂会把 50 写进奖励表 ⇒ 读数误导。
        eps_eff = rec.get("explore_beta_eps", eps)
        fh.write(f"{it},{beta},{eps_eff},{rec.get('explore_scope')},{rec['explore_f']},"
                 f"{g('explore_aux_abs_sum'):.6f},"
                 f"{g('explore_r_true_abs_sum'):.6f},{rec['explore_over_r']:.6f},"
                 f"{g('explore_r_aux_mean'):.6f},{g('explore_r_aux_abs_mean'):.6f},"
                 f"{g('explore_r_aux_std'):.6f},"
                 f"{g('explore_r_aux_max'):.6f},{g('explore_r_aux_min'):.6f},"
                 f"{_fmt(top.get('rarest'))},{_fmt(top.get('commonest'))}\n")


#: **变体 B 的 `f` 口径**（`--logit-bonus-f`）：
#: `share`（**默认，2026-11-23 用户定**）= 用**份额**而不是累计计数（见 `share_f` 的注释：
#:   `1/N` 跨 6 个数量级 ⇒ 偏置 ≈ λ/N ⇒ 只有 N≲10³ 的类被抬动，四个升级类拿 ±0.03 logits）；
#: `inv_cum` = 旧口径 `f(x)=1/(x+ε)`（按**累计**计数），保留作对照。
#: `none` = 不用 f（**变体 C 子集偏置**专用；与 `--logit-bonus-lambda>0` 互斥）。
LOGIT_BONUS_F = ("share", "inv_cum", "none")
LOGIT_BONUS_F_DEFAULT = "share"


def share_f(counts: Any) -> np.ndarray:
    """**份额口径**：`f_j = −share_j = −N_j/ΣN`（负号 ⇒ 冷门类拿**正**偏置）。

    ```
        bias_j = λ·[ f_j − mean_{j∈SCOPE} f_j ]
               = λ·[ mean_{SCOPE}(share) − share_j ]
      scope=all       ⇒ mean_all(share) = 1/n  ⇒ bias_j = λ·(1/n − share_j)   （= 用户的公式，目标=均匀分布）
      scope=available ⇒ 基线换成"本步可用集的平均份额"（窄集里基线更大 ⇒ 抬得更准）
    ```

    **为什么要换掉 `1/(N+ε)`**（实测，`docs/logit_bonus_exploration_result_20261122.md` §4.4）：

    * 累计计数跨 **6 个数量级**（5 → 7e-7）⇒ `bias ≈ λ/N` ⇒ λ=200 只推得动 `N ≲ 10³` 的类
      （EMP/UP_BASE_*），而真正被选的 4 个升级类 `N` 在 10³–10⁴ ⇒ 只拿 ±0.03 logits（其中 3 个是**负的**）；
    * 要推 UP_HEAVY 到 +2.5 logits 需要 λ≈2.4e4，那时 EMP 会被抬 **+340** logits（硬强制、数据退化）；
    * **份额口径与"跑了多少步"无关**：`share` 里 HOLD 54%、UP_QUICK 0.2%、EMP 0.2% **同量级可比**，
      λ≈5–15 就能给出 ±2~4 logits ⇒ 不被"经历过的总步数"稀释（这是 `1/N` 做不到的）。
    * `ΣN == 0`（第 0 iter）⇒ 返回全 0 ⇒ 中心化后偏置恒为 0（与旧口径一致，第 0 iter 等于 λ=0）。
    """
    n = np.asarray(counts, dtype=np.float64).reshape(-1)
    tot = float(n.sum())
    if tot <= 0.0:
        return np.zeros_like(n)
    return -(n / tot)


class LogitBonusController:
    """**变体 B（logit 偏置）的冻结器**：每 iter 开始算一份 `f`，该 iter 内 rollout/update 共用。

    ```
        class_logits += λ·[ f_j − mean_{j∈SCOPE} f_j ]
        f 的口径由 `--logit-bonus-f` 决定：
          share（默认）: f_j = −N_j/ΣN          （份额；与"跑了多少步"无关）
          inv_cum      : f_j = 1/(N_j+ε)        （旧口径；跨 6 个数量级 ⇒ 见 `share_f` 的注释）
        N_j = 类 j 在本 iter **开始之前**的全局累计选择次数（跨 worker、跨 iter）
    ```

    与 M53 奖励版（`ExploreCounter`）的三个差别，每一条都是刻意的：

    1. **只累加 `class_hist`**（每 iter 一次 24 维向量），不需要逐 step 循环 ——
       因为偏置是**冻结**的，`f` 在整 iter 内是常数；
    2. `N_j` 的口径是**上一 iter 结束时的值**（奖励版是"本 step 之前"，因为它要逐 step 变）；
    3. `f` 是 **float64**（→ `logit_bias_rows`），而奖励版的 `r_aux` 是 float64 进 reward 列。

    `λ==0` ⇒ `main()` **不建这个对象** ⇒ 默认路径一个字节都不多跑。
    """

    def __init__(self, n_macro: int, lam: float, eps: float = EXPLORE_EPS_DEFAULT,
                 scope: str = EXPLORE_SCOPE_DEFAULT, init_counts: Any = None,
                 fname: str = LOGIT_BONUS_F_DEFAULT, one_sided: bool = False):
        lo, hi = EXPLORE_EPS_RANGE
        if not (lo - 1e-12 <= float(eps) <= hi + 1e-12):
            raise ValueError(f"--explore-eps 必须在 [{lo}, {hi}]，收到 {eps!r}")
        if str(scope) not in EXPLORE_SCOPES:
            raise ValueError(f"--explore-scope 只能是 {EXPLORE_SCOPES}，收到 {scope!r}")
        if str(fname) not in LOGIT_BONUS_F:
            raise ValueError(f"--logit-bonus-f 只支持 {LOGIT_BONUS_F}，收到 {fname!r}")
        if float(lam) <= 0.0:
            raise ValueError(f"--logit-bonus-lambda 建控制器时必须 > 0，收到 {lam!r}")
        self.n_macro = int(n_macro)
        self.lam, self.eps, self.scope, self.fname = float(lam), float(eps), str(scope), str(fname)
        self.one_sided = bool(one_sided)
        self.counts = (np.zeros(self.n_macro, dtype=np.int64) if init_counts is None
                       else np.asarray(init_counts, dtype=np.int64).reshape(-1).copy())
        if self.counts.shape[0] != self.n_macro:
            raise ValueError(f"N 初值长度 {self.counts.shape[0]} ≠ M={self.n_macro}")
        self.f_frozen: np.ndarray | None = None
        self.iters = 0

    def freeze(self) -> dict[str, Any]:
        """该 iter 的**冻结偏置**（rollout 与 update 拿到的是**同一个 dict**）。"""
        if self.fname == "share":
            f = share_f(self.counts)                     # 份额口径（默认）
        elif self.fname == "inv_cum":                    # 旧口径（对照）
            f = np.array([explore_f(int(c), "inv", self.eps) for c in self.counts],
                         dtype=np.float64)
        elif self.fname == "none":
            raise ValueError("--logit-bonus-f none（变体 C）不应该走 f 控制器："
                             "请用 --logit-bonus-subset-p，且把 --logit-bonus-lambda 设为 0")
        else:
            raise ValueError(f"--logit-bonus-f 只能是 {LOGIT_BONUS_F}，收到 {self.fname!r}")
        self.f_frozen = f
        self.iters += 1
        # 🔴 **2026-11-26 修（审计 R3）**：这里原来**根本不返回 `sig`** ⇒ `train.py` 的
        #    `buf.logit_bonus_sig = tuple(lb_frozen.get("sig") or ())` 恒为 `()`、
        #    `ppo_v3.update()` 侧比的也是 `()` ⇒ 那层"λ/scope/one_sided 变了会 raise"的守卫
        #    **从来没生效过**（唯一真生效的是 `logit_bonus_active` 这个 on/off）。
        #    现在真的构造签名：λ 取 9 位小数（5 vs 5.000001 能抓住）、scope/one_sided/fname
        #    与 `f` 的字节指纹（同一 iter 的 f 必须被冻结一次后共用 ⇒ f 变了也要抓）。
        sig = ("f", round(float(self.lam), 9), str(self.scope), bool(self.one_sided),
               str(self.fname),
               int(zlib.crc32(np.ascontiguousarray(f, dtype=np.float64).tobytes()) & 0xFFFFFFFF))
        return {"f": f, "lam": self.lam, "scope": self.scope,
                "one_sided": self.one_sided, "sig": sig}

    def add_hist(self, hist: Any) -> None:
        """把本 iter 的 `class_hist`（24 维，按**类号**索引）累加进 N。"""
        h = np.asarray(hist, dtype=np.int64).reshape(-1)
        if h.shape[0] != self.n_macro:
            raise ValueError(f"class_hist 长度 {h.shape[0]} ≠ M={self.n_macro}")
        self.counts = self.counts + h

    def stats(self) -> dict[str, Any]:
        """护栏读数：`f` 的 max/mean、最稀有/最常见类（按 `f` 排）。"""
        f = self.f_frozen
        if f is None:
            return {}
        order = np.argsort(-f, kind="stable")            # f 大 = N 小 = 最稀有
        return {"logit_bonus_lambda": self.lam, "logit_bonus_eps": self.eps,
                "logit_bonus_scope": self.scope, "logit_bonus_f_kind": self.fname,
                "logit_bonus_one_sided": bool(self.one_sided),
                "logit_bonus_f_max": float(f.max()), "logit_bonus_f_mean": float(f.mean()),
                "logit_bonus_f_min": float(f.min()),
                "logit_bonus_N_sum": int(self.counts.sum()),
                "logit_bonus_top": [{"cls": int(i), "n": int(self.counts[i]),
                                     "f": float(f[i])} for i in order[:3]],
                "logit_bonus_bottom": [{"cls": int(i), "n": int(self.counts[i]),
                                        "f": float(f[i])} for i in order[::-1][:3]]}

    def adoption(self, buf: "RolloutBuffer", macro: Sequence[int]) -> dict[str, Any]:
        """**本 iter 的偏置读数 + 判据①的原料**（从 buffer 的 `avail_mask`/`macro_id` 直接算）。

        返回：
        * `logit_bonus_bias_max/min/abs_mean`：`(n, M)` 偏置矩阵的极值/均值（**logit 单位**）；
        * `logit_bonus_bias_avail_max`：**只看本 row 可用的项**的最大偏置（= "最稀有的那个可用类
          被抬了多少" —— 这就是 λ 标定要看的那一个数）；
        * `logit_bonus_top`：被抬得最多的 3 个类 + 它们的**真实占比/采纳率**；
        * 每类的 `n_chosen / n_avail / adopt` ⇒ 写 `logit_bonus.csv`（判据①的可复算原料）。
        """
        from my_ai.az_intent.ppo_v3_collect import logit_bias_rows

        cols = buf.tensors()
        av = cols["avail_mask"].numpy()
        mid = cols["macro_id"].numpy().astype(np.int64)
        bias = logit_bias_rows(self.f_frozen, av, self.lam, self.scope,
                               one_sided=self.one_sided)   # (n, M) float32
        avail_bias = np.where(av, bias, np.nan)
        n_m = int(av.shape[1])
        n_avail = av.sum(axis=0).astype(np.int64)
        n_chosen = np.bincount(mid, minlength=n_m).astype(np.int64)
        tot = max(int(mid.shape[0]), 1)
        top_idx = np.argsort(-self.f_frozen, kind="stable")[:3]
        top = []
        for i in top_idx:
            top.append({"cls": int(macro[int(i)]) if macro else int(i), "slot": int(i),
                        "f": float(self.f_frozen[int(i)]),
                        "n": int(self.counts[int(i)]),
                        "bias": float(bias[0, int(i)]) if bias.shape[0] else 0.0,
                        "bias_max": float(np.nanmax(bias[:, int(i)])),
                        "share_pct": 100.0 * int(n_chosen[int(i)]) / tot,
                        "adopt_pct": (100.0 * int(n_chosen[int(i)]) / int(n_avail[int(i)])
                                      if int(n_avail[int(i)]) else float("nan"))})
        return {"logit_bonus_bias_max": float(bias.max()),
                "logit_bonus_bias_min": float(bias.min()),
                "logit_bonus_bias_abs_mean": float(np.abs(bias).mean()),
                "logit_bonus_bias_avail_max": float(np.nanmax(avail_bias)),
                "logit_bonus_bias_avail_min": float(np.nanmin(avail_bias)),
                "logit_bonus_abs_big_frac": float((np.abs(bias) > 1.0).mean()),
                "logit_bonus_top": top,
                "logit_bonus_per_class": {
                    "cls": [int(macro[int(i)]) if macro else int(i) for i in range(n_m)],
                    "n_chosen": [int(x) for x in n_chosen],
                    "n_avail": [int(x) for x in n_avail],
                    "f": [float(x) for x in self.f_frozen],
                    "bias_mean_avail": [float(np.nanmean(avail_bias[:, i])) if n_avail[i]
                                        else float("nan") for i in range(n_m)],
                }}


def append_logit_bonus_csv(out_dir: Path, rec: dict[str, Any], *, macro: Sequence[int]) -> None:
    """逐类落盘（追加写）：`iter, λ, ε, scope, slot, cls, name, n_chosen, n_avail, adopt%, f, bias`。

    判据①（"升级类可用时选它的比例"）要能**逐 iter 复算** ⇒ 分母（`n_avail`）必须落盘。
    """
    pc = rec.get("logit_bonus_per_class")
    if not pc:
        return
    p = Path(out_dir) / "logit_bonus.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write("iter,lam,eps,scope,slot,cls,name,n_chosen,n_avail,adopt_pct,f,bias_mean_avail\n")
        for i, c in enumerate(pc["cls"]):
            nv = int(pc["n_avail"][i])
            fh.write(f"{int(rec['iter'])},{rec['logit_bonus_lambda']:.6g},"
                     f"{rec['logit_bonus_eps']:.6g},{rec['logit_bonus_scope']},"
                     f"{i},{int(c)},{class_semantics(int(c))},"
                     f"{int(pc['n_chosen'][i])},{nv},"
                     f"{(100.0 * int(pc['n_chosen'][i]) / nv) if nv else float('nan'):.6f},"
                     f"{pc['f'][i]:.6f},{pc['bias_mean_avail'][i]:.6f}\n")


def load_class_hist_sum(path: Any) -> np.ndarray:
    """把某次跑的 `train.jsonl` 里**所有** iter 的 `class_hist` 求和 ⇒ N 的初值（`--logit-bonus-counts-from-jsonl`）。"""
    p = Path(str(path))
    if not p.exists():
        raise FileNotFoundError(f"--logit-bonus-counts-from-jsonl: {p} 不存在")
    tot = np.zeros(NUM_CLASSES, dtype=np.int64)
    n_it = 0
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            h = rec.get("class_hist")
            if h:
                tot += np.asarray(h, dtype=np.int64)
                n_it += 1
    print(f"[train] N 初值 ← {p}（{n_it} 个 iter 的 class_hist 求和，ΣN={int(tot.sum())}）", flush=True)
    return tot


class SubsetBiasController:
    """**变体 C（子集偏置）**：每局开局抽一次"要不要偏置 + 抽哪个子集"，该局所有决策加**同一个** `+b`。

    ```
    每局（game_id 派生 RNG）：
      u ~ U(0,1)；u < p_t ⇒ 该局"被偏置"：从 pool 里无放回抽 k 个类，给它们各 +b logits
      p_t = 线性插值 p → p_end（`--logit-bonus-subset-p-end`，默认 None = 不衰减）
    逐局常量 ⇒ 与变体 B 完全共用 on-policy 机制：rollout 与 update 都从**同一张表**取偏置
    ```

    **为什么它比 B 干净**（`docs/plan_logit_bonus_exploration_20261122.md` §9.2）：
    * 剂量是**常数**（不随 N 塌、不随训练退火）；
    * **只加不减** ⇒ 不会出现"HOLD 被压 −9 logits"这种混杂；
    * 幅度 `b=2.5` ≈ 6× odds ⇒ 是"推"不是"逼"（不会硬强制到 100%）。
    * 随机性保证**覆盖**：1280 局 × p=0.25 × |S|=2 ⇒ 每类约被偏置 27 次。

    ⭐ **自带在线因果读数**：每局记 `(是否偏置, 子集 S, 终局 hp0/hp1, 胜者)` 落盘
    `subset_bias_games.csv` ⇒ 之后能算"**偏置某类的局 vs 无偏局的终局 HP 差**" = 每类一次免费 A/B。
    （`seat=0/1` 时更干净：同一局里偏置座位 vs 不偏置座位，对手完全相同。）

    `p <= 0` ⇒ `main()` **不建这个对象** ⇒ 逐位不变。
    """

    def __init__(self, n_macro: int, p: float, k: int, b: float, pool: Sequence[int],
                 seed: int, *, seat: int = -1, p_end: float | None = None):
        if not (0.0 <= float(p) <= 1.0):
            raise ValueError(f"--logit-bonus-subset-p 必须在 [0,1]，收到 {p!r}")
        if p_end is not None and not (0.0 <= float(p_end) <= 1.0):
            raise ValueError(f"--logit-bonus-subset-p-end 必须在 [0,1]，收到 {p_end!r}")
        if float(b) <= 0.0:
            raise ValueError(f"--logit-bonus-subset-b 必须 > 0，收到 {b!r}")
        pool = tuple(int(c) for c in pool)
        if not pool:
            raise ValueError("--logit-bonus-subset-pool 不能为空")
        if len(set(pool)) != len(pool):
            raise ValueError(f"--logit-bonus-subset-pool 有重复类号：{pool}")
        bad = [c for c in pool if not (0 <= c < int(n_macro))]
        if bad:
            raise ValueError(f"--logit-bonus-subset-pool 里有越界类号 {bad}（M={n_macro}）")
        if not (1 <= int(k) <= len(pool)):
            raise ValueError(f"--logit-bonus-subset-k 必须在 [1, {len(pool)}]，收到 {k!r}")
        if int(seat) not in (-1, 0, 1):
            raise ValueError(f"--logit-bonus-subset-seat 只能是 -1/0/1，收到 {seat!r}")
        self.n_macro = int(n_macro)
        self.p, self.p_end, self.k, self.b = float(p), p_end, int(k), float(b)
        self.pool, self.seed, self.seat = pool, int(seed), int(seat)

    def p_at(self, it: int, iters: int) -> float:
        """该 iter 的偏置概率（`p_end is None` ⇒ 恒等于 `p`，逐位不变）。"""
        if self.p_end is None:
            return self.p
        n = max(int(iters) - 1, 1)
        frac = min(max(float(it) / float(n), 0.0), 1.0)
        return self.p + (float(self.p_end) - self.p) * frac

    def draw(self, it: int, iters: int, game_ids: Sequence[int]
             ) -> tuple[dict[str, Any], dict[int, list[int]], float]:
        """抽该 iter 的**逐局偏置表**：返回 `(传给 rollout/update 的 dict, {game_id: 子集}, p_eff)`。"""
        p_eff = self.p_at(it, iters)
        gids = [int(g) for g in game_ids]
        tab = np.zeros((len(gids), self.n_macro), dtype=np.float32)
        pick: dict[int, list[int]] = {}
        for i, gid in enumerate(gids):
            # **可复现**：`(训练 seed, game_id)` 派生 ⇒ 同配置重跑抽到同一张表（与进程/顺序无关）
            rng = np.random.default_rng([self.seed, int(gid)])
            if float(rng.random()) < p_eff:
                sub = sorted(int(c) for c in rng.choice(np.asarray(self.pool), size=self.k,
                                                        replace=False))
                tab[i, sub] = self.b
                pick[gid] = sub
            else:
                pick[gid] = []
        sig = ("subset", round(self.b, 6), self.k, round(p_eff, 6), tuple(self.pool), self.seat)
        return ({"mode": "subset", "table": tab, "game_id0": gids[0], "seat": self.seat,
                 "sig": sig}, pick, p_eff)

    def summary(self) -> dict[str, Any]:
        return {"logit_bonus_mode": "subset", "logit_bonus_subset_p": self.p,
                "logit_bonus_subset_p_end": (None if self.p_end is None else float(self.p_end)),
                "logit_bonus_subset_k": self.k, "logit_bonus_subset_b": self.b,
                "logit_bonus_subset_pool": list(self.pool),
                "logit_bonus_subset_seat": self.seat}


def append_subset_games_csv(out_dir: Path, *, it: int, pick: dict[int, list[int]],
                            stats: Sequence[dict[str, Any]], seat: int, p_eff: float) -> None:
    """⭐ **在线因果读数**：每局一行（是否偏置、子集、终局 HP、胜者）⇒ 每类一次免费 A/B。

    列：`iter, game_id, biased, k, subset, seat_mode, p_eff, hp0, hp1, hp_diff, winner, rounds, decisions`
    `hp_diff = hp0 − hp1`（座位 0 视角；`seat=0/1` 时它**就是**"偏置座位 − 对手"）。
    """
    p = Path(out_dir) / "subset_bias_games.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write("iter,game_id,biased,k,subset,seat_mode,p_eff,hp0,hp1,hp_diff,winner,"
                     "rounds,decisions\n")
        for s in stats:
            gid = int(s["game_id"])
            sub = pick.get(gid, [])
            hp = s.get("hp_final") or [0, 0]
            hp0, hp1 = int(hp[0]), int(hp[1])
            fh.write(f"{int(it)},{gid},{int(bool(sub))},{len(sub)},"
                     f"{'|'.join(str(c) for c in sub)},{int(seat)},{p_eff:.6f},"
                     f"{hp0},{hp1},{hp0 - hp1},"
                     f"{'' if s.get('winner') is None else int(s['winner'])},"
                     f"{int(s.get('rounds', 0))},{int(s.get('decisions', 0))}\n")


# ─── A1（目标条件探索）：手工 B 矩阵表 + 每局抽一个目标 ─────────────────────────
#: L2 目标的父类映射（A1 的表里 L2 那一列有**两个** +1.0 项：目标自己 + 父类）。
#: 只在打印「实际加到 logits 的 5 个关键值」时用来取名，**不参与任何数值计算**。
GOAL_PARENT_HINT: dict[int, int] = {2: 1, 6: 5, 8: 5, 10: 9}

#: 「实际加到 logits 的 5 个关键值」里的固定三项（用户 2026-11-23 点名要看的）
GOAL_KEY_CLASSES: tuple[tuple[str, int], ...] = (("HOLD", 23), ("DOWN", 16), ("闪", 17))

#: **CTRL 伪目标**（E11b 的**可归因对照**）：池子里写 `"CTRL"` ⇒ 该局只加
#: `HOLD↑ / DOWN↓ / 闪电↓` 三项，**没有目标项、也没有父类项**。
#: 为什么需要它：E11 的 Δ 是"整包干预"（目标+父类+HOLD↑、DOWN↓、闪电↓）的效应，
#: 无法归因到目标类本身；有了 CTRL 之后 `Δ(真目标) − Δ(CTRL)` 才是**目标类本身**的效应。
GOAL_CTRL_TOKEN: str = "CTRL"
GOAL_CTRL_WEIGHTS: tuple[tuple[int, float], ...] = ((23, 0.6), (16, -0.7), (17, -0.7))
GOAL_CTRL_ETA_DEFAULT: float = 10.8


def parse_goal_bias_pool(spec: Any) -> tuple[int | str, ...]:
    """解析 `--goal-bias-pool`：`"5,9,8,CTRL"` ⇒ `(5, 9, 8, "CTRL")`（保留顺序、去空白）。

    * 类号：整数；
    * `CTRL`（大小写不敏感）= **伪目标**（不是类号、没有目标项，只有 HOLD/DOWN/闪电三项）；
    * 重复项直接 raise（`CTRL` 与 `ctrl` 算重复）。

    ⚠️ 池子的顺序不影响抽签均匀性（`rng.integers(len(pool))`），只影响日志里的排列。
    """
    out: list[int | str] = []
    for x in str(spec).replace(";", ",").split(","):
        s = x.strip()
        if not s:
            continue
        if s.upper() == GOAL_CTRL_TOKEN:
            out.append(GOAL_CTRL_TOKEN)
        elif s.lstrip("-").isdigit():
            out.append(int(s))
        else:
            raise ValueError(f"--goal-bias-pool 里的 {s!r} 既不是类号也不是 {GOAL_CTRL_TOKEN!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"--goal-bias-pool 有重复项：{out}")
    return tuple(out)


def _class_of_key(key: Any) -> int:
    """表里的键 → 类号：既接受 `"5"` 也接受 `"UP_QUICK"`（`CLASS_SHORT` 的短名）。"""
    s = str(key).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    for c, nm in CLASS_SHORT.items():
        if nm == s.upper():
            return int(c)
    raise ValueError(f"--goal-bias-table 里的键 {key!r} 既不是类号也不是类名"
                     f"（可用类名见 ppo_v3_pos.CLASS_SHORT）")


def load_goal_bias_table(path: Any, n_macro: int = NUM_CLASSES) -> dict[int, dict[str, Any]]:
    """读 `--goal-bias-table` 的 JSON ⇒ `{目标类号: {w, eta, bias, norm, parent}}`。

    文件格式（计划 §2.1/§2.2；`code/test_match/goal_bias_table_a1.json` 是 A1 的手工版）::

        {"UP_QUICK": {"eta": 10.8, "weights": {"5": 1.0, "16": -0.7, "17": -0.7, "23": 0.6}},
         ...}                       # 顶层以 "_" 开头的键当注释，忽略

    * `w`：长度 M 的 float64，**含负权重**（负 = 压）；
    * `bias = eta · w/‖w‖`（float32，(M,)）—— 这就是 A1 每局加到 `class_logits` 上的那个向量
      （计划 §3②：必须归一化，否则量级随人写的权重缩放乱飞）；
    * `parent`：除了目标自己之外**唯一的正权重类**（L2 的父类），没有就是 `None`。
    """
    p = Path(str(path))
    if not p.exists():
        raise FileNotFoundError(f"--goal-bias-table: {p} 不存在")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"--goal-bias-table: {p} 必须是非空 JSON 对象")
    out: dict[int, dict[str, Any]] = {}
    for k, v in raw.items():
        if str(k).startswith("_"):                 # 注释/元信息（"_source"/"_eta_rule" …）
            continue
        goal = _class_of_key(k)
        if not (0 <= goal < int(n_macro)):
            raise ValueError(f"--goal-bias-table: 目标类号 {goal} 越界（M={n_macro}）")
        if not isinstance(v, dict) or "weights" not in v or "eta" not in v:
            raise ValueError(f"--goal-bias-table: 目标 {k!r} 的条目必须有 'weights' 和 'eta'")
        eta = float(v["eta"])
        if not np.isfinite(eta) or eta <= 0.0:
            raise ValueError(f"--goal-bias-table: 目标 {k!r} 的 eta 必须 > 0（收到 {eta}）")
        w = np.zeros(int(n_macro), dtype=np.float64)
        for ck, cv in dict(v["weights"]).items():
            c = _class_of_key(ck)
            if not (0 <= c < int(n_macro)):
                raise ValueError(f"--goal-bias-table: 目标 {k!r} 里的类号 {c} 越界（M={n_macro}）")
            w[c] = float(cv)
        if not np.any(w != 0.0):
            raise ValueError(f"--goal-bias-table: 目标 {k!r} 的 weights 全 0")
        if w[goal] <= 0.0:
            raise ValueError(f"--goal-bias-table: 目标 {k!r} 的自项权重必须 > 0"
                             f"（收到 {w[goal]}）；A1 的语义是『把目标类抬起来』")
        norm = float(np.linalg.norm(w))
        bias = (eta * w / norm).astype(np.float32)
        # 父类 = 除了**自己和 HOLD(23)** 之外权重最大的正项（L2 那一列的唯一 +1.0）
        pos = [c for c in range(int(n_macro)) if c not in (goal, 23) and w[c] > 0.0]
        parent = (int(max(pos, key=lambda c: w[c])) if pos
                  else GOAL_PARENT_HINT.get(goal))
        out[goal] = {"name": CLASS_SHORT.get(goal, str(goal)), "w": w, "eta": eta,
                     "norm": norm, "bias": bias, "parent": parent,
                     "weights": {int(c): float(w[c]) for c in np.nonzero(w)[0]}}
    if not out:
        raise ValueError(f"--goal-bias-table: {p} 里一个目标列都没有（除 '_' 注释外全是空？）")
    return out


def goal_key_logits(entry: dict[str, Any]) -> dict[str, float]:
    """一个目标列『实际加上的 logits』的 5 个关键值：目标 / 父类 / HOLD / DOWN / 闪。"""
    bias = np.asarray(entry["bias"], dtype=np.float64)
    out: dict[str, float] = {}
    tgt = int(entry["target"])
    slot = int(entry["slot"])
    out[f"目标({tgt})"] = float(bias[slot])          # 目标类的自项（bias 按 slot 索引）
    par = entry.get("parent_slot", entry.get("parent"))
    out[f"父类({entry.get('parent') if entry.get('parent') is not None else '—'})"] = (
        float(bias[int(par)]) if par is not None else 0.0)
    for nm, c in GOAL_KEY_CLASSES:
        out[f"{nm}({c})"] = float(bias[int(c)])
    return out


# ══════════════════════════════════════════════════════════════════════════════════════════
# **A1 的两个退火**（计划 `docs/plan_goal_conditioned_exploration_20261123.md` §8.6②；
#   设计 + 自检 + 示例曲线见 `docs/goal_bias_annealing_20261123.md`）
#
#   ① **p 的退火（自动，不需要排程）**：目标权重 `w_j = 1/(N_j+ε)`，另加一个"不设目标"
#      选项 `C(t) = C0·grow^(t/(T−1))` ⇒ `p_eff(t) = Σ_j w_j / (Σ_j w_j + C(t))`
#      ⇒ 计数涨 & C 涨 ⇒ `p_eff → 0`。**`c0 == 0` ⇒ 不启用**（此时 `--goal-bias-p` 生效）。
#   ② **η 的退火（时间排程，不是计数）**：`η_eff(t) = η_table·[(1−r)(1−t/(T−1)) + r]`，
#      `r = --goal-bias-eta-end`，**`r == 1.0` ⇒ η_eff ≡ η_table**（逐位不变）。
#
# ⚠️ **明令禁止**：不要用 `f(N_j)` 去缩放 η —— 那正是 `inv_cum`，实测 1 个 iter 塌 22× 且随后反向
#    （`docs/logit_bonus_exploration_result_20261122.md` §4.4 / 计划 §8.6）。
# ══════════════════════════════════════════════════════════════════════════════════════════
#: 目标权重里的 ε：`w_j = 1/(N_j+ε)`（复用 `--explore-eps`，默认 0.2）
GOAL_BIAS_EPS_DEFAULT: float = 0.2
#: **`--goal-bias-c0`**：`"不设目标"`选项的初始权重 C0。**0 = 不启用**（⇒ `--goal-bias-p` 生效）
GOAL_BIAS_C0_DEFAULT: float = 0.0
#: **`--goal-bias-c-grow`**：C 从 C0 涨到 `grow·C0`（指数 `t/(T−1)`）
GOAL_BIAS_C_GROW_DEFAULT: float = 8.0
#: **`--goal-bias-eta-end`**：末 iter 的 η 保留比例 r。**1.0 = 不退火**（η_eff ≡ η_table）
GOAL_BIAS_ETA_END_DEFAULT: float = 1.0
#: **`--goal-bias-avail-weight`**：γ。>0 时 `w_j ← w_j·(可用率_j)^γ`；**0 = 关**
GOAL_BIAS_AVAIL_WEIGHT_DEFAULT: float = 0.0
#: **`--goal-bias-min-count`**：K。**0 = 不启用门控**（p 从 t=0 就开始按曲线降）；
#: >0 ⇒ `min_{j∈pool} N_j < K` 时 p **冻结在 p_high**，达标后才开始降（覆盖驱动门控）
GOAL_BIAS_MIN_COUNT_DEFAULT: int = 0
#: **`--goal-bias-gate-fallback-frac`**：安全阀。`round(frac·(T−1))` 时**强制**放行
#: （否则条件永不满足时整个 run 都不退火）；`0` = 不要安全阀
GOAL_BIAS_GATE_FALLBACK_FRAC_DEFAULT: float = 0.75


def goal_bias_progress(t: int, iters: int) -> float:
    """时间进度 `u = t/(T−1) ∈ [0,1]`（`T≤1` ⇒ 0；`t` 越界 ⇒ 夹住）。

    唯一的时间自变量：p 的 C(t) 与 η 的排程**都用它** ⇒ 两者的"进度"定义不会漂。
    """
    T = max(int(iters), 1)
    if T <= 1:
        return 0.0
    return float(min(max(int(t), 0), T - 1)) / float(T - 1)


def goal_bias_c_at(c0: float, c_grow: float, t: int, iters: int) -> float:
    """**"不设目标"选项的权重** `C(t) = C0·grow^(t/(T−1))`（t=0 ⇒ C0；末 iter ⇒ `grow·C0`）。

    这是 `p` 退火的**保险丝**：目标里若有"结构性不可用"的（如 SNIPER，可用率 0.136%），
    它的 `N_j` 永远小 ⇒ `Σf` 不落 ⇒ 只靠计数的话 p 永不衰减（计划 §8.6 的失效情形）
    ⇒ C 自己随时间涨，把 p 按时挤到 0。
    """
    c0 = float(c0)
    if c0 == 0.0:
        return 0.0
    return c0 * float(c_grow) ** goal_bias_progress(t, iters)


def goal_bias_eta_scale(t: int, iters: int, eta_end: float) -> float:
    """**η 的时间排程**：`η_eff/η_table = (1−r)(1 − t/(T−1)) + r`；`r=1` ⇒ **恰好 1.0**。

    `r=0.2` ⇒ 末期保留 20%（t=0 时恒为 1.0，与末 iter 的插值端点都对得上）。
    ⚠️ `T≤1` ⇒ 进度 0 ⇒ 恒 1.0（单 iter 谈不上"退火"）。
    """
    r = float(eta_end)
    if r == 1.0:                      # **精确** 1.0（不做任何浮点运算 ⇒ 逐位不变）
        return 1.0
    return float((1.0 - r) * (1.0 - goal_bias_progress(t, iters)) + r)


def goal_bias_eta_scale_gated(t: int, iters: int, eta_end: float, *,
                              t_open: int | None,
                              shape: str = "linear", m_t: float | None = None) -> float:
    """**门控版 η 时间排程**（`--goal-bias-gate-eta 1` 且 `K>0` 时用这个）。

    ```
    t_open is None（门控还没放行）        ⇒ **恰 1.0**（完全不退火）
    t <= t_open                          ⇒ 恰 1.0（放行那一 iter 仍是满剂量）
    t >  t_open：u=(t−t_open)/(T−1−t_open) ⇒ 1.0 线性降到 eta_end
    T−1 == t_open（放行落在最后一个 iter）  ⇒ 直接取 eta_end（**不除零**）
    ```

    **退火形状**（`shape`，2026-11-26 新增；默认 `"linear"` ⇒ **逐位不变**）：
    * `"linear"`：上式（老行为）；
    * `"gauss"`：`η_eff/η_table = r + (1−r)·exp(−(tis/M_t)²)`，`tis = t − t_open`、`M_t` = `m_t`
      （默认 `(T−1−t_open)/4`）⇒ **"练够之前几乎不动、之后快速撤"**，与奖励侧的 gauss 形式自洽。

    ⚠️ `t_open is None` 在这里的语义是"**门控开着但还没放行**"，**不是**"没有门控"：
    没有门控（`K=0` 或 `--goal-bias-gate-eta 0`）时调用方直接用 `goal_bias_eta_scale()`（老排程）。
    这样"门控期该是 1.0 还是跟着 t 降"不会因为一个 `None` 的两种含义而搞混。
    """
    if t_open is None:
        return 1.0
    r = float(eta_end)
    denom = int(iters) - 1 - int(t_open)
    if denom <= 0:
        # 放行就落在**最后一个 iter**：没有窗口可插值 ⇒ 该 iter **直接取 eta_end**（不除零）。
        # （这是一个刻意的端点：既然只剩最后一 iter，"门控期 1.0" 与"末期 r"在这里重合，
        #   取 r 的意义是"最后一份数据必须是干净剂量"，与 p 侧 anchor 的意愿一致。）
        return r if int(t) >= int(t_open) else 1.0
    if int(t) <= int(t_open):
        return 1.0
    tis = float(int(t) - int(t_open))
    if str(shape) == "gauss":
        m = float(m_t) if (m_t is not None and float(m_t) > 0.0) else float(denom) / 4.0
        if m <= 0.0:                       # 保险（denom>0 ⇒ m>0，这条不会走到）
            return 1.0
        return float(r + (1.0 - r) * math.exp(-((tis / m) ** 2)))
    u = float(min(int(t) - int(t_open), denom)) / float(denom)
    return float((1.0 - r) * (1.0 - u) + r)


def w_soft(n: Any, m: float) -> float:
    """**count 模式的核心形状**：`w(n) = exp(−(n/M)²)`（`n=0 ⇒ 1`、`n=M ⇒ 1/e`、`n≫M ⇒ →0`）。"""
    mm = float(m)
    if mm <= 0.0:
        raise ValueError(f"anneal-M* 必须 > 0（收到 {m!r}）")
    return float(math.exp(-((float(n) / mm) ** 2)))


def anneal_pick_probs(N: dict[Any, Any], *, Mp: float, c_none: float
                      ) -> tuple[dict[Any, float], float]:
    """**count 模式的目标抽签分布**（2026-11-27 v3 计划 §2.1）：

    ```
    w_i    = exp(−(N_i/Mp)²)          # 每类各自
    w_none = c                        # 固定权（`--anneal-none-weight`）
    P(i)    = w_i / (c + Σw)
    P(none) = c   / (c + Σw)
    ```
    ⇒ 退火**自动长出来**：所有类练够 ⇒ `w_i→0` ⇒ `P(none)→1`（不需要 p_eff 曲线/K₁/t_open）。
    """
    cn = float(c_none)
    if not np.isfinite(cn) or cn <= 0.0:
        raise ValueError(f"--anneal-none-weight 必须 > 0（收到 {c_none!r}）")
    ws = {k: w_soft(v, Mp) for k, v in N.items()}
    denom = cn + float(sum(ws.values()))
    if denom <= 0.0:                       # 不可能（cn>0），但别静默
        raise ValueError("anneal_pick_probs: 归一化分母 <= 0")
    return ({k: float(w) / denom for k, w in ws.items()}, cn / denom)


def anneal_eta_scale(n_i: Any, M_eta: float, residual: float) -> float:
    """**count 模式的每类偏置幅度**：`η_i/η_table_i = r + (1−r)·exp(−(N_i/Mη)²)`。

    `N=0 ⇒ 1`（满偏置）、`N=Mη ⇒ r+0.368(1−r)`、`N≫Mη ⇒ r`。
    """
    r = float(residual)
    if not np.isfinite(r) or not (0.0 <= r <= 1.0):
        raise ValueError(f"--anneal-residual 必须在 [0,1]（收到 {residual!r}）")
    return float(r + (1.0 - r) * w_soft(n_i, M_eta))


def anneal_progress_counts(n_hit: dict, n_draw: dict, *, mode: str,
                           global_hit_total: float | None = None,
                           global_draw_total: float | None = None) -> dict[Any, float]:
    """**`N_i` 的口径**（v3 计划 §2.6；2026-11-27 按审计修正**单位**）。

    * `hits`          ：`N_i` = 真的被执行次数（单位 = **决策**）；
    * `hits_or_draws` ：`N_i` = `max(hits_i, draws_i × p̄)`，其中
      **`p̄ = Σhits / Σdraws`（全体池子的"每局决策数"，单位 = 决策/局）** —— 全局比例，
      保证 `hits × p̄` 与 `hits` **同单位**（旧版用每类自己的 `(h+0.5)/(d+1)` ⇒ `d·p̄` 被 0.5 封顶，
      从未成功的类（SNIPER：draws=55、hits=0）进度恒 0.49 ⇒ 永不退火，审计 §③）。
      理由：结构上不可达的类在 `hits` 下恒 0 ⇒ `w≡1` ⇒ 永不退火 ⇒ run 无法收尾。
    """
    m = str(mode)
    if m not in ("hits", "hits_or_draws"):
        raise ValueError(f"--anneal-progress 只能是 hits/hits_or_draws（收到 {mode!r}）")
    gt = None
    if global_hit_total is not None and global_draw_total is not None:
        gd = float(global_draw_total)
        gt = (float(global_hit_total) / gd) if gd > 0.0 else None
    out: dict[Any, float] = {}
    for k in n_hit:
        h = float(n_hit.get(k, 0) or 0)
        d = float(n_draw.get(k, 0) or 0)
        if m == "hits":
            out[k] = h
        else:
            if gt is None:      # 没给全局比例（单元测试/退化情形）⇒ 退回"每局 1 个决策"的下界
                out[k] = max(h, d)
            else:
                out[k] = max(h, d * gt)
    return out


def goal_bias_weights(keys: Sequence[Any], n_draw: dict | None, *, eps: float, avail_rate: dict | None = None,
                      avail_gamma: float = 0.0) -> dict[Any, float]:
    """每个池子目标的采样权重 `w_j = 1/(N_j+ε) · (可用率_j)^γ`（`γ≤0` ⇒ 不乘）。

    `N_j` = **累计执行次数**（见 `n_hit`；`"CTRL"` 没有"执行"⇒ 调用方传它的 draw 计数）；
    `avail_rate_j` 缺省 1.0（还没观测到 ⇒ 不惩罚）。
    """
    out: dict[Any, float] = {}
    for k in keys:
        n = float((n_draw or {}).get(k, 0))
        w = 1.0 / (n + float(eps))
        if float(avail_gamma) > 0.0:
            ar = 1.0 if avail_rate is None else float((avail_rate or {}).get(k, 1.0))
            w *= ar ** float(avail_gamma)
        out[k] = float(w)
    return out


def goal_bias_p_from_weights(w: dict, c: float) -> float:
    """`p_eff = Σ_j w_j / (Σ_j w_j + C)`（`C=0` ⇒ 恰 1.0；夹到 [0,1] 只为防极端参数）。"""
    s = float(sum(float(v) for v in w.values()))
    c = float(c)
    if s <= 0.0:
        return 0.0
    tot = s + c
    if tot <= 0.0:
        return 0.0
    return float(min(max(s / tot, 0.0), 1.0))


def sanitize_nonfinite(obj: Any) -> Any:
    """**写盘前的有限性清洗**：把 `NaN/±Inf` 换成 `None`（递归处理 dict/list/tuple）。

    为什么必须有（2026-11-27）：`count` 模式的 `goal_bias_w_sum` 曾写成 `NaN`
    ⇒ `json.dumps` 默认**允许** NaN ⇒ 输出**非法 JSON 字面量** ⇒ 看板重新序列化时
    报 "Out of range float values are not JSON compliant" ⇒ 500。
    现在：写盘前清洗 + `allow_nan=False`（让它在**源头**炸，而不是让下游吃 NaN）。
    """
    if isinstance(obj, dict):
        return {k: sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_nonfinite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def goal_bias_p_eff(keys: Sequence[Any], n_draw: dict | None, *, c0: float, c_grow: float,
                    t: int, iters: int, eps: float, avail_rate: dict | None = None,
                    avail_gamma: float = 0.0, t_open: int | None = None,
                    anchor: float = 1.0) -> tuple[float, dict[str, Any]]:
    """**p 退火的纯函数**（单测/模拟/训练三处共用同一份算术）。

    `t_open is None`（默认）⇒ `C(t) = C0·grow^(t/(T−1))`，**逐位等于**加门控之前的实现；
    `t_open` 给了（**覆盖驱动门控**已放行）⇒ 换成 `goal_bias_c_gated()`：
    `C(t) = C0·anchor·grow^u`、`u = (t−t_open)/(T−1−t_open)`（把曲线压进剩下的窗口）。

    返回 `(p_eff, {"w": {目标: w}, "w_sum": Σw, "c": C(t)})`。
    """
    w = goal_bias_weights(keys, n_draw, eps=eps, avail_rate=avail_rate,
                          avail_gamma=avail_gamma)
    if t_open is None:
        c = goal_bias_c_at(c0, c_grow, t, iters)
    else:
        c = goal_bias_c_gated(c0, c_grow, t, iters, t_open=int(t_open), anchor=float(anchor))
    return goal_bias_p_from_weights(w, c), {"w": w, "w_sum": float(sum(w.values())), "c": c}


# ── **覆盖驱动门控**（2026-11-25，用户提的改进；`--goal-bias-min-count`）───────────────────
#   动机：`p_eff(t)` 按"计数 + C(t)"自动衰减，但**衰减得快不快取决于池子里最冷门的目标**。
#     若某个目标（如 SNIPER，可用率 0.136%）还没被抽够次数 p 就已经掉下去了，
#     那么"每类 n 够大"这个前提在**最需要它的那一类**上不成立 ⇒ 因果 Δ 的样本量不够。
#   ⇒ 门控：`min_{j∈pool} N_j < K` 时 **p 冻结在 p_high（不平坦地不衰减）**；一旦达标就从该 iter
#     起把曲线压进剩下的窗口（起点仍是 p_high）。`--goal-bias-gate-fallback-frac` 是安全阀：
#     即使永不达标，到 `frac·(T−1)` 也强制放行（否则整个 run 都不退火）。
def goal_bias_p_high(keys: Sequence[Any], *, c0: float, eps: float,
                     avail_rate: dict | None = None,
                     avail_gamma: float = 0.0) -> float:
    """退火曲线的**起点** `p_high = Σw(0)/(Σw(0)+C0)`（`N_j = 0` 时的值）。

    `avail_rate` 初值全 1.0 ⇒ 与 γ 无关地等于 `(n/ε)/(n/ε + C0)`。
    """
    w = goal_bias_weights(keys, None, eps=eps, avail_rate=avail_rate,
                          avail_gamma=avail_gamma)
    return goal_bias_p_from_weights(w, float(c0))


def goal_bias_gate_fallback_t(iters: int, fallback_frac: float) -> int | None:
    """安全阀时刻 `t_fb = round(frac·(T−1))`（夹到 `[0, T−1]`）。

    `frac <= 0` ⇒ **没有安全阀**（`None`：只能靠覆盖达标）；`frac >= 1` ⇒ 等于关掉
    （`T−1` 才放行 = 永远不退火）。
    """
    f = float(fallback_frac)
    if f <= 0.0:
        return None
    T = max(int(iters), 1)
    return int(min(max(int(round(f * float(T - 1))), 0), max(T - 1, 0)))


def goal_bias_gate_decision(t: int, iters: int, min_n: int, *, k_min: float,
                            fallback_frac: float) -> dict[str, Any]:
    """**门控判定（纯函数）**：本 iter 该不该开始退火。

    ```
    covered = (min_j N_j >= K)
    t_fb    = round(frac·(T−1))
    开 = covered  或 (t >= t_fb)
    ```
    返回 `{"open", "covered", "fallback", "t_fb", "min_n", "k_min", "short"}`；
    `fallback=True` ⇒ **覆盖率没达标、被安全阀强制放行**（必须打进日志，否则是假证据）。
    """
    k = float(k_min)
    mn = int(min_n)
    T = max(int(iters), 1)
    if k <= 0.0:                      # 门控关 ⇒ 永远"已放行"（t=0 起），且不报 fallback
        return {"open": True, "covered": True, "fallback": False,
                "t_fb": goal_bias_gate_fallback_t(T, fallback_frac),
                "min_n": mn, "k_min": k, "short": 0}
    covered = bool(float(mn) >= k)
    t_fb = goal_bias_gate_fallback_t(T, fallback_frac)
    by_fb = bool((not covered) and (t_fb is not None) and int(t) >= int(t_fb))
    return {"open": bool(covered or by_fb), "covered": covered, "fallback": by_fb,
            "t_fb": t_fb, "min_n": mn, "k_min": k,
            "short": int(max(k - mn, 0)) if not covered else 0}


def goal_bias_c_gated(c0: float, c_grow: float, t: int, iters: int, *,
                      t_open: int, anchor: float) -> float:
    """放行后的 `C`：`C0·anchor·grow^u`，`u = (t − t_open)/(T−1 − t_open) ∈ [0,1]`。

    `anchor = Σw(t_open)/Σw(0)` 这个因子保证 **`p_eff(t_open) = p_high` 精确成立**
    （`Σw(t_open)/(Σw(t_open) + C0·anchor) = Σw(0)/(Σw(0)+C0)`）⇒ 门控打开时**没有跳变**，
    也就是"起点仍是 p_high、窗口变成 `T − t_open`"。
    """
    T = max(int(iters), 1)
    if int(t) <= int(t_open):
        return float(c0) * float(anchor)
    denom = max(T - 1 - int(t_open), 1)
    u = float(min(max(int(t) - int(t_open), 0), denom)) / float(denom)
    return float(c0) * float(anchor) * float(c_grow) ** u


class GoalBiasController:
    """**A1（目标条件探索）**：每局以概率 `p` 抽一个目标类 `j`，该局所有决策
    `class_logits += η_j·v_j/‖v_j‖`（`v_j` = 手工 B 矩阵的第 j 列，**含负权重**）。

    ```
    每局（RNG 由 (seed, game_id) 派生 ⇒ 可复现、与进程数/调度顺序无关）：
      u ~ U(0,1)；u < p ⇒ 从 pool 里**均匀**抽一个目标 j（父类/目标/HOLD 被抬，DOWN/闪被压）
      seat=-1 ⇒ 两个座位都加；seat=0/1 ⇒ **只给该座位**（同一局内天然 A/B：hp 差 = 因果效应）
    ```

    与变体 C 完全共用 on-policy 机制（见 `ppo_v3_collect.goal_bias_rows`）：
    逐局常量表 ⇒ rollout（worker）与 update（主进程）从**同一张表**取同一行 ⇒ 逐位相同。

    `p == 0` 且 `c0 == 0` ⇒ `main()` **不建这个对象** ⇒ 整块不执行 ⇒ 逐位不变。

    **两个退火（2026-11-24 加，默认全关）**：
      * `c0 > 0` ⇒ **p 退火**：`p_eff(t) = Σ_j w_j /(Σ_j w_j + C(t))`，
        `w_j = 1/(N_j+ε)·(可用率_j)^γ`、`C(t) = C0·grow^(t/(T−1))`；此时 **忽略 `p`**；
      * `eta_end != 1.0` ⇒ **η 时间排程**：`η_eff = η_table·[(1−r)(1−u)+r]`，`u = t/(T−1)`。
        `eta_end == 1.0` ⇒ **不乘任何东西**（`η_eff` 与 `η_table` **逐位相同**）。
    """

    def __init__(self, n_macro: int, p: float, pool: Sequence[int | str],
                 table: dict[int, dict[str, Any]], macro: Sequence[int], seed: int, *,
                 seat: int = 0, ctrl_eta: float = GOAL_CTRL_ETA_DEFAULT,
                 c0: float = GOAL_BIAS_C0_DEFAULT,
                 c_grow: float = GOAL_BIAS_C_GROW_DEFAULT,
                 eta_end: float = GOAL_BIAS_ETA_END_DEFAULT,
                 avail_weight: float = GOAL_BIAS_AVAIL_WEIGHT_DEFAULT,
                 eps: float = GOAL_BIAS_EPS_DEFAULT,
                 k_min: int = GOAL_BIAS_MIN_COUNT_DEFAULT,
                 gate_fallback_frac: float = GOAL_BIAS_GATE_FALLBACK_FRAC_DEFAULT,
                 gate_eta: bool = True,
                 anneal_shape: str = "linear", anneal_m: float | None = None,
                 anneal_mode: str = "time", anneal_Mp: float = 150.0,
                 anneal_M_eta: float = 150.0, anneal_none_weight: float = 3.0,
                 anneal_residual: float = 0.0,
                 anneal_progress: str = "hits"):
        if not (0.0 <= float(p) <= 1.0):
            raise ValueError(f"--goal-bias-p 必须在 [0,1]，收到 {p!r}")
        if int(seat) not in (-1, 0, 1):
            raise ValueError(f"--goal-bias-seat 只能是 -1/0/1，收到 {seat!r}")
        # `CTRL` 归一成大写 token（`--goal-bias-pool` 里 `ctrl`/`CTRL` 等价）
        pool = tuple(GOAL_CTRL_TOKEN if isinstance(c, str) else int(c) for c in pool)
        if not pool:
            raise ValueError("--goal-bias-pool 不能为空（p>0 时必须给目标池）")
        if len(set(pool)) != len(pool):
            raise ValueError(f"--goal-bias-pool 有重复类号：{pool}")
        _ints = [c for c in pool if not isinstance(c, str)]
        bad = [c for c in _ints if not (0 <= c < int(n_macro))]
        if bad:
            raise ValueError(f"--goal-bias-pool 里有越界类号 {bad}（M={n_macro}）")
        miss = [c for c in _ints if c not in table]
        if miss:
            raise ValueError(f"--goal-bias-pool 里的类 {miss} 不在 --goal-bias-table 里"
                             f"（表里只有 {sorted(table)}）")
        self.n_macro = int(n_macro)
        self.p, self.pool, self.seat, self.seed = float(p), pool, int(seat), int(seed)
        self.table = table
        # ── **两个退火的状态**（`c0==0 且 eta_end==1.0` ⇒ 下面这些字段**一个都不参与算术**）──
        self.c0 = float(c0)
        if not np.isfinite(self.c0) or self.c0 < 0.0:
            raise ValueError(f"--goal-bias-c0 必须 ≥0（收到 {c0!r}；0 = 不启用 p 退火）")
        self.c_grow = float(c_grow)
        if not np.isfinite(self.c_grow) or self.c_grow < 1.0:
            raise ValueError(f"--goal-bias-c-grow 必须 ≥1（收到 {c_grow!r}；C 只许涨）")
        self.eta_end = float(eta_end)
        if not np.isfinite(self.eta_end) or not (0.0 < self.eta_end <= 1.0):
            raise ValueError(f"--goal-bias-eta-end 必须在 (0,1]（收到 {eta_end!r}；1.0 = 不退火）")
        self.avail_weight = float(avail_weight)
        if not np.isfinite(self.avail_weight) or self.avail_weight < 0.0:
            raise ValueError(f"--goal-bias-avail-weight 必须 ≥0（收到 {avail_weight!r}；0 = 关）")
        self.eps = float(eps)
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"目标权重的 ε 必须 >0（收到 {eps!r}；= --explore-eps）")
        #: **p 退火开关**（`c0>0`）。开 ⇒ `self.p` 只在日志里出现，**不参与抽签**
        self.anneal = bool(self.c0 > 0.0) or (self.anneal_mode == "count")
        #: **η 退火形状**（`--goal-bias-anneal-shape`；默认 `linear` ⇒ **逐位不变**）
        #: `gauss`：`η_eff/η_table = r + (1−r)·exp(−(tis/M_t)²)`，`tis = t − t_open`
        #: ⇒ "练够之前几乎不动、之后快速撤"（与奖励侧的 gauss 形式自洽）。
        self.anneal_shape = str(anneal_shape)
        if self.anneal_shape not in ("linear", "gauss"):
            raise ValueError(f"--goal-bias-anneal-shape 只能是 linear/gauss（收到 {anneal_shape!r}）")
        self.anneal_m = (None if anneal_m is None else float(anneal_m))
        if self.anneal_m is not None and not (self.anneal_m > 0.0):
            raise ValueError(f"--goal-bias-anneal-M2 必须 > 0（收到 {anneal_m!r}）")
        # ── **count 模式的退火**（2026-11-27 v3 计划：每类独立、none 固定权、与 T 解耦）──
        #    `anneal_mode="time"`（**默认**）⇒ 下面这些参数**一个都不参与算术** ⇒ 逐位不变。
        self.anneal_mode = str(anneal_mode)
        if self.anneal_mode not in ("time", "count"):
            raise ValueError(f"--anneal-mode 只能是 time/count（收到 {anneal_mode!r}）")
        self.anneal_Mp = float(anneal_Mp)
        self.anneal_M_eta = float(anneal_M_eta)
        self.anneal_c_none = float(anneal_none_weight)
        self.anneal_r = float(anneal_residual)
        self.anneal_progress_mode = str(anneal_progress)
        #: count 模式的实际施加量（每类 `η_i` / `P(i)` / `P(none)`），诊断用；time 模式恒空
        self.last_eta_applied: dict[Any, float] = {}
        self.last_pick_prob: dict[Any, float] = {}
        self.last_p_none: float | None = None
        if self.anneal_mode == "count":
            # 参数合法性提前校验（fail fast，别等第 1 个 iter 才炸）
            w_soft(0.0, self.anneal_Mp)
            w_soft(0.0, self.anneal_M_eta)
            anneal_pick_probs({0: 0}, Mp=self.anneal_Mp, c_none=self.anneal_c_none)
            anneal_eta_scale(0.0, self.anneal_M_eta, self.anneal_r)
            anneal_progress_counts({0: 0}, {0: 0}, mode=self.anneal_progress_mode)
        #: **η 时间排程开关**（`eta_end<1`）。关 ⇒ `η_eff ≡ η_table`（**不做乘法**）
        self.eta_anneal = bool(self.eta_end != 1.0)
        #: 累计抽到的局数（`"CTRL"` 也算一员）—— **只做日志/诊断**。
        #: ⚠️ 2026-11-25 语义修正（用户确认）：`w_j` 与门控用的**不是这个**，而是下面的 `n_hit`
        #: （"被抽中" ≠ "真的被执行"）；draw 计数保留 ⇒ 可以算"抽中→成功"的转化率。
        self.n_draw: dict[Any, int] = {k: 0 for k in self.pool}
        #: 累计**执行**次数 `N_j` = 目标类**真的被选中**的次数（`class_hist`/`n_chosen` 同口径、
        #: 两座位合计、全局；与变体 B 的 `N_j` 同源）⇒ `w_j = 1/(N_j+ε)` 与门控 `min_j N_j ≥ K`
        #: **都改用它**。`CTRL` 没有"执行"这回事 ⇒ 它的 `n_hit` 恒 0，在 `_w_counts()` 里用
        #: 它的 **draw 计数顶上**，且**不参与门控的 min**（见 `_gate_min()`）。
        self.n_hit: dict[Any, int] = {k: 0 for k in self.pool}
        #: 上一 iter 的**逐目标可用率**（"抽到 j 且 j 可用 / 抽到 j"；初值 1.0 = 不惩罚）
        self.avail_rate: dict[Any, float] = {k: 1.0 for k in self.pool}
        #: 最近一次 `draw()` 的读数（`p_eff` 的分子分母 + C(t) + η 比值）
        self.last_p_info: dict[str, Any] = {}
        self.last_eta_scale: float = 1.0
        self.last_c: float = 0.0
        # ── **覆盖驱动门控**（`--goal-bias-min-count`；`K<=0` ⇒ 整块不参与算术）──────────
        self.k_min = int(k_min)
        if self.k_min < 0:
            raise ValueError(f"--goal-bias-min-count 必须 ≥0（收到 {k_min!r}；0 = 不启用门控）")
        self.gate_fallback_frac = float(gate_fallback_frac)
        if not np.isfinite(self.gate_fallback_frac) or not (0.0 <= self.gate_fallback_frac <= 1.0):
            raise ValueError(f"--goal-bias-gate-fallback-frac 必须在 [0,1]（收到 "
                             f"{gate_fallback_frac!r}；0 = 没有安全阀，1 = 等于关掉门控）")
        #: 门控开关（`K>0`）。**关时 `t_open` 恒为 None** ⇒ `draw()` 走"没有门控"那条老路
        self.gate = bool(self.k_min > 0)
        if self.gate and not self.anneal:
            raise ValueError("--goal-bias-min-count > 0 需要 `--goal-bias-c0 > 0`："
                             "门控只决定『p 从哪个 iter 开始降』，没有 C 曲线就无可降")
        #: 退火曲线的**起点** `p_high = Σw(0)/(Σw(0)+C0)`（门控期就冻结在这个值）
        self.p_high = goal_bias_p_high(self.pool, c0=self.c0, eps=self.eps,
                                       avail_gamma=self.avail_weight)
        #: `Σw(0)`（`anchor` 的分母；`N_j=0` ⇒ `n_pool/ε`）
        self.w_sum0 = float(sum(goal_bias_weights(self.pool, None, eps=self.eps,
                                                  avail_gamma=self.avail_weight).values()))
        #: **已放行的 iter**（`None` = 还没放行；**一旦放行就锁死**，不会自己关上）
        self.t_open: int | None = None
        #: 放行是不是安全阀强制的（进日志/进 jsonl）
        self.gate_fallback_fired = False
        #: `anchor = Σw(t_open)/Σw(0)` ⇒ 保证 `p_eff(t_open) = p_high` 精确成立
        self.gate_anchor: float = 1.0
        #: 最近一次门控判定（`{"open","covered","fallback","t_fb","min_n","k_min","short"}`）
        self.last_gate: dict[str, Any] = {}
        #: **η 也跟门控走**（`--goal-bias-gate-eta 1`，默认）：门控关闭期 `η_eff/η_table ≡ 1.0`，
        #  放行后从 1.0 线性降到 `eta_end`（窗口 = `T−1−t_open`）。
        #  设 0 ⇒ 保持旧行为（η 从 t=0 就按时间排程降）—— 给 E18/E19 那种单变量对照用。
        #  ⚠️ 只有 `K>0` 时才有"门控"可跟；`K=0` ⇒ 无论这个开关取什么都走老路（逐位不变）。
        self.gate_eta = bool(gate_eta) and self.gate
        # **slot 索引**：buffer 的 `avail_mask`/`macro_id` 都是 macro 槽位（本仓库恒等 0..23，
        # 但按槽位构造才与 collect 里的 `avail_mask[m_id]` 严格一致）。
        macro = [int(c) for c in macro]
        self.macro = macro
        slot = {c: i for i, c in enumerate(macro)}
        self.bias = np.zeros((int(n_macro), len(macro)), dtype=np.float32)  # [goal_cls, slot]
        self.entries: dict[int, dict[str, Any]] = {}
        for c, ent in table.items():
            s = slot[int(c)]
            e = dict(ent)
            e["target"] = int(c)
            e["slot"] = int(s)
            # bias 里的第 s 个槽位放该目标的自项 ✓（其余权重按类→槽位搬过去）
            vec = np.zeros(len(macro), dtype=np.float32)
            for cc, wv in ent["weights"].items():
                vec[slot[int(cc)]] = np.float32(wv)
            vec *= np.float32(ent["eta"] / ent["norm"])
            e["bias"] = vec
            e["parent_slot"] = None if ent.get("parent") is None else slot[int(ent["parent"])]
            self.entries[int(c)] = e
            self.bias[s] = vec
        # ── **CTRL 伪目标**（可归因对照）：只有 HOLD/DOWN/闪电三项，**无目标项/父类项** ──────
        #   η 取 `--goal-bias-ctrl-eta`（默认 10.8，与 L1 目标同 η ⇒ 三项的幅值可与真目标直接比）
        self.ctrl_eta = float(ctrl_eta)
        if not (np.isfinite(self.ctrl_eta) and self.ctrl_eta > 0.0):
            raise ValueError(f"--goal-bias-ctrl-eta 必须 > 0（收到 {ctrl_eta!r}）")
        self.has_ctrl = bool(GOAL_CTRL_TOKEN in pool)
        self.ctrl_entry: dict[str, Any] | None = None
        self.ctrl_vec = np.zeros(len(macro), dtype=np.float32)
        if self.has_ctrl:
            w = np.zeros(int(n_macro), dtype=np.float64)
            vec = np.zeros(len(macro), dtype=np.float32)
            for c, v in GOAL_CTRL_WEIGHTS:
                w[int(c)] = float(v)
                vec[slot[int(c)]] = np.float32(v)
            ctrl_norm = float(np.linalg.norm(w))
            vec *= np.float32(self.ctrl_eta / ctrl_norm)
            self.ctrl_vec = vec
            self.ctrl_entry = {"name": GOAL_CTRL_TOKEN, "target": None, "slot": None,
                               "eta": self.ctrl_eta, "norm": ctrl_norm, "w": w, "bias": vec,
                               "parent": None, "parent_slot": None,
                               "weights": {int(c): float(v) for c, v in GOAL_CTRL_WEIGHTS}}
        # 表指纹：同一进程内 rollout/update 共用一份；跨进程改表 ⇒ update 时签名不一致就 raise
        h = hashlib.sha1()
        for c in sorted(self.entries):
            h.update(np.ascontiguousarray(self.bias[self.entries[c]["slot"]]).tobytes())
        if self.has_ctrl:                       # CTRL 也是"表"的一部分 ⇒ 进指纹
            h.update(np.ascontiguousarray(self.ctrl_vec).tobytes())
        self.table_hash = h.hexdigest()[:12]

    # ── 计数口径（`w_j` 与门控的 `N_j`）──────────────────────────────────────
    def _w_counts(self) -> dict[Any, int]:
        """`w_j = 1/(N_j+ε)` 与 `anchor` 用的**计数表**：`N_j` = **累计执行次数**（`n_hit`）。

        `CTRL`（伪目标，没有目标类、也没有"执行"这件事）⇒ 用它的 **draw 计数**顶上，
        这样它在池子里仍按"被抽过多少次"参与采样（否则它的 w 恒为 1/ε、会抢走大部分抽签）。
        """
        return {k: (int(self.n_draw.get(k, 0)) if isinstance(k, str)
                    else int(self.n_hit.get(k, 0))) for k in self.pool}

    def _gate_min(self) -> int:
        """门控的 `min_j N_j`（**hit 口径**）。

        ⚠️ 只在**真目标**上取 min：`CTRL` 不是"目标动作"，它的 hit 恒 0
        ⇒ 若把它算进来，门控会**永远**打不开（那不是我们想表达的意思）。
        池子里没有真目标（只有 CTRL）时才退化到对全部键取 min。
        """
        real = [k for k in self.pool if not isinstance(k, str)]
        ks = real or list(self.pool)
        return int(min(int(self.n_hit.get(k, 0)) for k in ks)) if ks else 0

    # ── 每 iter 抽表 ────────────────────────────────────────────────────────
    def draw(self, it: int, iters: int, game_ids: Sequence[int]
             ) -> tuple[dict[str, Any], dict[int, int | str | None], float]:
        """抽该 iter 的**逐局偏置表**：返回 `(传给 rollout/update 的 dict, {game_id: 目标}, p)`。

        `pick[game_id]` 是 `None`（干净局）/ 类号（真目标）/ `"CTRL"`（伪目标）。
        ⚠️ **一局只有一个目标**：`seat=-1` 时两座位**共用这一行**（同一个向量）
        ⇒ 两座位目标相同（不是"各抽一个"），这是"同一局面不出现两种行为"的前提。

        **退火**（默认全关 ⇒ 下面几行都不改变任何数值）：
          * `self.anneal` ⇒ `p_eff` 由 `goal_bias_p_eff()` 现算（**`self.p` 被忽略**），
            抽完把本 iter 的局数记进 `self.n_draw`（**日志/诊断**，见 `_w_counts`）；
          * **`w_j` 与门控的 `N_j` 用"执行次数"** `self.n_hit`（本 iter 结束才更新 ⇒ 这里读到
            的是"到上一 iter 为止的累计执行次数"，与用户定义的汇总窗口一致）；
          * `self.eta_anneal` ⇒ 表里每一行**乘** `η_scale = goal_bias_eta_scale(t,T,r)`
            （一次 float32 乘法；`r==1.0` 时**根本不乘** ⇒ 与改动前逐位相同）；
          * `self.gate`（`K>0`）⇒ 先判门控：`min_j N_j(hit) < K` 且未到安全阀 ⇒ `p_eff` 冻结在
            p_high（对 t 平坦）；一旦放行 ⇒ 记 `t_open` 与 `anchor`，之后按压缩到
            `[t_open, T−1]` 的曲线衰减（**放行那一 iter 的值仍是 p_high，没有跳变**）。
        """
        p_eff = self.p
        self.last_p_info = {}
        self.last_c = 0.0
        self.last_gate = {}
        #: **count 模式**：抽签分布 + 每类 η（都在**抽签之前**用"上一 iter 为止的 N"算出来）
        _count_P: dict[Any, float] | None = None
        _count_P_none: float | None = None
        _count_eta: dict[Any, float] = {}
        if self.anneal and self.anneal_mode == "count":
            # ① `N_i`（口径见 `anneal_progress_counts`）：池内每个类各自（**CTRL 没有"类"⇒ 跳过**）
            _pool_int = [int(k) for k in self.pool if isinstance(k, int) or str(k).isdigit()]
            _N = anneal_progress_counts(
                {k: self.n_hit.get(k, 0) for k in _pool_int},
                {k: self.n_draw.get(k, 0) for k in _pool_int},
                mode=self.anneal_progress_mode,
                global_hit_total=sum(int(v) for k, v in self.n_hit.items()
                                     if isinstance(k, int) or str(k).isdigit()),
                global_draw_total=sum(int(v) for k, v in self.n_draw.items()))
            # ② 抽签分布（含 none）
            _count_P, _count_P_none = anneal_pick_probs(
                _N, Mp=self.anneal_Mp, c_none=self.anneal_c_none)
            # ③ **每类各自的 η *比值***（⚠️ **只乘比值**：`_row` 里已经含 `η_table/‖w‖`，
            #    再乘 `η_table` 就是 η 乘两次 ⇒ 实际 +95.34 而不是 +7.22，审计 `audit_count_mode_20261127.md`）
            _count_eta = {k: anneal_eta_scale(_N[k], self.anneal_M_eta, self.anneal_r)
                          for k in _pool_int if k in self.entries}
            p_eff = float(_count_P_none)     # 日志口径：本 iter 期望的"无偏置局比例"
            self.last_c = 0.0
            #: **count 模式的 `w_sum` 定义**（2026-11-27）：`Σ_i exp(−(N_i/Mp)²)`
            #: —— 与 `P(none) = c/(c+Σw)` **同源**，不再是旧公式 `Σ 1/(N_j+ε)`（那个在 count 模式下没有意义，
            #:   此前写成 NaN ⇒ jsonl 出现非法 `NaN` 字面量 ⇒ 看板 500）。
            _wsum = float(sum(w_soft(v, self.anneal_Mp) for v in _N.values()))
            self.last_p_info = {"w": {k: float(w_soft(_N[k], self.anneal_Mp)) for k in _N},
                                "w_sum": _wsum, "c": 0.0,
                                "count_mode": True,
                                "N_progress": {k: float(v) for k, v in _N.items()},
                                "n_draw": {k: int(v) for k, v in self.n_draw.items()},
                                "n_hit": {k: int(v) for k, v in self.n_hit.items()}}
            self.last_pick_prob = dict(_count_P)
            self.last_p_none = float(_count_P_none)
            self.last_eta_applied = dict(_count_eta)
        elif self.anneal:
            _wc = self._w_counts()        # **hit 口径**（CTRL 用 draw 顶上）
            if self.gate:
                # ① **门控**（`K>0`）：`N_j` = **累计执行次数**（`n_hit`，真目标上取 min；
                #    CTRL 没有"执行"⇒ 不参与），用的是**本 iter 抽签之前**的那份 ⇒ 与 `w_j` 同一时刻
                self.last_gate = goal_bias_gate_decision(
                    it, iters, self._gate_min(), k_min=self.k_min,
                    fallback_frac=self.gate_fallback_frac)
                self.last_gate["min_draw"] = int(min(self.n_draw.values())) if self.n_draw else 0
                if self.t_open is None and self.last_gate["open"]:
                    self.t_open = int(it)          # 一旦放行就锁死
                    self.gate_fallback_fired = bool(self.last_gate["fallback"])
                    # `anchor = Σw(t_open)/Σw(0)` ⇒ `p_eff(t_open) = p_high` 精确成立
                    _w = goal_bias_weights(self.pool, _wc, eps=self.eps,
                                           avail_rate=self.avail_rate,
                                           avail_gamma=self.avail_weight)
                    self.gate_anchor = (float(sum(_w.values())) / self.w_sum0
                                        if self.w_sum0 > 0.0 else 1.0)
                    self.last_gate = {**self.last_gate, "opened_now": True}
            if self.gate and self.t_open is None:
                # ② **门控期**：冻结在起点（**不做任何衰减**）—— 这就是"还没练够先别降"
                p_eff = float(self.p_high)
                self.last_c = float(self.c0)
                self.last_p_info = {"w": {}, "w_sum": float("nan"), "c": float(self.c0),
                                    "gated": True,
                                    "n_draw": {k: int(v) for k, v in self.n_draw.items()},
                                    "n_hit": {k: int(v) for k, v in self.n_hit.items()}}
            else:
                p_eff, self.last_p_info = goal_bias_p_eff(
                    self.pool, _wc, c0=self.c0, c_grow=self.c_grow, t=it, iters=iters,
                    eps=self.eps, avail_rate=self.avail_rate, avail_gamma=self.avail_weight,
                    t_open=(self.t_open if self.gate else None),
                    anchor=(self.gate_anchor if self.gate else 1.0))
                self.last_c = float(self.last_p_info["c"])
                # ⚠️ 记下**算 p_eff 用的那份 N_j**（= 本 iter 抽签之前的值）；本 iter 抽到的局数
                #    在下面按局累加 ⇒ 日志里 "N_j" 与 "w_j" 必须来自同一时刻，否则读数自相矛盾。
                self.last_p_info["n_draw"] = {k: int(v) for k, v in self.n_draw.items()}
                self.last_p_info["n_hit"] = {k: int(v) for k, v in self.n_hit.items()}
                if p_eff <= 0.0:
                    print(f"[train] ⚠️ A1 退火的 p_eff={p_eff:.3e}"
                          f"（Σw={self.last_p_info['w_sum']:.3g}, C={self.last_c:.3g}）"
                          f"⇒ 本 iter **一局都不设目标**（γ>0 时可能是某目标的可用率实测为 0；"
                          f"见 docs/goal_bias_annealing_20261123.md）", flush=True)
        # ── **η 是否也跟门控**（`--goal-bias-gate-eta`，默认 1 = 跟）───────────────────
        #   `gate_eta=False`（或 K=0）⇒ 老排程（从 t=0 就线性降）⇒ **逐位不变**；
        #   `gate_eta=True`（且 K>0）⇒ 门控关闭期恒 1.0，放行后从 1.0 降到 eta_end。
        #   **count 模式**：η 是**每类各自**的（`_count_eta`），没有全局 `eta_scale` ⇒ 下面跳过。
        if self.anneal_mode == "count":
            eta_scale = 1.0                     # 仅用于签名；实际缩放在下面按目标类取 `_count_eta`
        elif self.gate_eta:
            eta_scale = goal_bias_eta_scale_gated(it, iters, self.eta_end,
                                                  t_open=self.t_open,
                                                  shape=str(self.anneal_shape),
                                                  m_t=self.anneal_m)
        else:
            eta_scale = goal_bias_eta_scale(it, iters, self.eta_end)
        self.last_eta_scale = float(eta_scale)
        gids = [int(g) for g in game_ids]
        tab = np.zeros((len(gids), len(self.macro)), dtype=np.float32)
        pick: dict[int, int | str | None] = {}
        _count_keys = list(_count_P.keys()) if _count_P is not None else []
        _count_w = np.array([_count_P[k] for k in _count_keys], dtype=np.float64) \
            if _count_P is not None else None
        #: **实际施加的那一行 / 那个 η**（count 模式；CSV 的 `lg_*`/`eta` 必须读这里，
        #: 否则打印的是设计值 ⇒ 会掩盖"η 乘两次"这类 bug，审计 §②）
        self.last_applied_row: dict[int, np.ndarray] = {}
        self.last_applied_eta: dict[int, float] = {}
        if _count_w is not None and len(_count_w) > 0:
            _count_w = _count_w / _count_w.sum()      # 条件分布（在"非 none"里）
        for i, gid in enumerate(gids):
            rng = np.random.default_rng([self.seed, int(gid)])
            goal: int | str | None = None
            if _count_P is not None:
                # **count 模式**：按 `P(i)`/`P(none)` 抽（一局仍只有一个目标）
                if float(rng.random()) >= float(_count_P_none):
                    goal = _count_keys[int(rng.choice(len(_count_keys), p=_count_w))]
            elif float(rng.random()) < p_eff:
                goal = self.pool[int(rng.integers(len(self.pool)))]   # **均匀**抽一个目标
            pick[gid] = goal
            if goal is not None:
                _row = (self.ctrl_vec if goal == GOAL_CTRL_TOKEN
                        else self.bias[self.entries[int(goal)]["slot"]])
                if self.anneal_mode == "count":
                    # **按目标类各自的 η 比值**（`_row` 已含 η_table/‖w‖ ⇒ 只乘比值）
                    _e = float(_count_eta.get(goal, 1.0))
                    tab[i] = _row if _e == 1.0 else _row * np.float32(_e)
                    self.last_applied_row[int(goal)] = tab[i].copy()
                    self.last_applied_eta[int(goal)] = float(
                        self.entries[int(goal)]["eta"]) * _e
                else:
                    # `eta_scale == 1.0` ⇒ **不乘**（逐位不变）；否则一次 float32 缩放
                    tab[i] = _row if eta_scale == 1.0 else _row * np.float32(eta_scale)
                if self.anneal:      # 计数只在开退火时维护（默认路径**一个字节都不写**）
                    self.n_draw[goal] = int(self.n_draw.get(goal, 0)) + 1
        sig = ("goal", round(p_eff, 6), tuple(self.pool), self.seat, self.table_hash)
        if self.anneal_mode == "count":
            sig = sig + tuple(sorted((int(k), round(float(v), 6)) for k, v in _count_eta.items()))
        elif eta_scale != 1.0:               # η 退火也进签名（跨进程改 r ⇒ update 时 raise）
            sig = sig + (round(float(eta_scale), 6),)
        return ({"mode": "goal", "table": tab, "game_id0": gids[0], "seat": self.seat,
                 "sig": sig}, pick, p_eff)

    def summary(self) -> dict[str, Any]:
        out = {"goal_bias_p": self.p, "goal_bias_seat": self.seat,
               "goal_bias_pool": list(self.pool),
               "goal_bias_table_hash": self.table_hash,
               "goal_bias_targets": sorted(int(c) for c in self.entries),
               "goal_bias_eta": {int(c): float(e["eta"]) for c, e in sorted(self.entries.items())},
               # 每个池子目标**实际加上的 logits**（5 个关键值 + 全部非 0 项）⇒ summary 里可复查
               "goal_bias_applied": {
                   int(c): {"goal": int(c), "name": e["name"], "eta": float(e["eta"]),
                            "norm": float(e["norm"]),
                            "key5": goal_key_logits({**e, "target": int(c)}),
                            "all": {int(cc): float(self.bias[e["slot"]][self.macro.index(int(cc))])
                                    for cc in e["weights"]}}
                   for c, e in sorted(self.entries.items())}}
        if self.ctrl_entry is not None:
            _e = self.ctrl_entry
            out["goal_bias_ctrl"] = {
                "token": GOAL_CTRL_TOKEN, "eta": float(_e["eta"]), "norm": float(_e["norm"]),
                "weights": {int(c): float(v) for c, v in _e["weights"].items()},
                # `target`/`parent` 恒为 None（CTRL **没有**目标项/父类项 —— 这正是它的用处）
                "key5": {"目标(—)": 0.0, "父类(—)": 0.0,
                         **{f"{nm}({c})": float(_e["bias"][self.macro.index(int(c))])
                            for nm, c in GOAL_KEY_CLASSES}},
                "all": {int(c): float(_e["bias"][self.macro.index(int(c))])
                        for c in _e["weights"]}}
        if self.anneal or self.eta_anneal:      # **默认（c0=0 且 r=1）⇒ 键集合不变**
            out["goal_bias_anneal"] = {
                "p_anneal": bool(self.anneal), "p_arg_ignored": bool(self.anneal),
                "c0": self.c0, "c_grow": self.c_grow, "eps": self.eps,
                "avail_weight": self.avail_weight,
                "eta_anneal": bool(self.eta_anneal), "eta_end": self.eta_end,
                # 公式（与 `docs/goal_bias_annealing_20261123.md` §1 是同一份）
                "p_formula": ("p_eff(t) = Σ_j w_j /(Σ_j w_j + C(t))，"
                              "w_j = 1/(N_j+eps)·avail_rate_j^γ，C(t) = C0·grow^(t/(T-1))"),
                "eta_formula": "eta_eff(t) = eta_table·[(1−r)(1−t/(T-1)) + r]",
            }
        if self.gate:                 # **覆盖驱动门控**（K==0 ⇒ 键集合不变）
            out["goal_bias_gate"] = {
                "min_count": int(self.k_min),
                "fallback_frac": float(self.gate_fallback_frac),
                "p_high": float(self.p_high),
                "w_sum0": float(self.w_sum0),
                "t_open": (None if self.t_open is None else int(self.t_open)),
                "fallback_fired": bool(self.gate_fallback_fired),
                "gate_eta": bool(self.gate_eta),
                "anchor": (None if self.t_open is None else float(self.gate_anchor)),
                "formula": ("门控：min_{j∈pool} N_j < K ⇒ p_eff 冻结在 p_high"
                            + ("、η_eff ≡ η_table" if self.gate_eta else "")
                            + "；达标（或到 round(frac·(T−1)) 强制放行）后 C(t)=C0·anchor·grow^u、"
                            "u=(t−t_open)/(T−1−t_open)、anchor=Σw(t_open)/Σw(0)"
                            + ("；η_eff 从 1.0 线性降到 eta_end（同窗口）" if self.gate_eta else "")),
            }
        return out

    # ── 逐 iter 读数 ────────────────────────────────────────────────────────
    def iter_record(self, buf: "RolloutBuffer", pick: dict[int, int | str | None], p_eff: float
                    ) -> dict[str, Any]:
        """本 iter 的目标分布 + **逐类可用/被选次数**（判据①的分母：`n_avail(L2)`）。"""
        cols = buf.tensors()
        av = np.asarray(cols["avail_mask"].numpy(), dtype=bool)
        mid = np.asarray(cols["macro_id"].numpy(), dtype=np.int64)
        n_m = int(av.shape[1])
        n_avail = av.sum(axis=0).astype(np.int64)
        n_chosen = np.bincount(mid, minlength=n_m).astype(np.int64)
        cnt: dict[int, int] = {}
        n_ctrl = 0
        for g in pick.values():
            if g is None:
                continue
            if g == GOAL_CTRL_TOKEN:
                n_ctrl += 1
            else:
                cnt[int(g)] = cnt.get(int(g), 0) + 1
        n_b = int(sum(cnt.values())) + n_ctrl
        goal_cnt = [int(cnt.get(c, 0)) for c in range(n_m)]     # 按类号索引（本仓库 macro=恒等）
        # **每组的局数**（none / 池里每个真目标 / CTRL）—— 第二级判据的分母，逐 iter 可复查
        group_cnt: dict[str, int] = {"none": int(len(pick)) - n_b}
        for c in self.pool:
            if isinstance(c, str):
                group_cnt[GOAL_CTRL_TOKEN] = n_ctrl
            else:
                group_cnt[str(int(c))] = int(cnt.get(int(c), 0))
        L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
        # ── **两个退火的逐 iter 读数**（`c0==0 且 eta_end==1.0` ⇒ 这段一行都不执行）──────
        #    ① p：`p_eff`（已有 `goal_bias_p_eff` 键）+ C(t) + 逐目标 `w_j`/`N_j`/可用率
        #    ② η：`η_eff/η_table` 比值 + 逐目标的 η_eff
        #    ③ 实际目标分布：`group_cnt`（含 `none`）已有 ⇒ 这里再给一个 none 的百分比
        anneal_rec: dict[str, Any] = {}
        if self.anneal or self.eta_anneal:
            gid_col = np.asarray(cols["game_id"].numpy(), dtype=np.int64)
            seat_col = np.asarray(cols["seat"].numpy(), dtype=np.int64)
            # `seat=0/1` ⇒ 只看**被偏置座位**的决策（可用率要跟"偏置施加在哪"同口径）
            use = (np.ones(gid_col.shape[0], dtype=bool) if self.seat < 0
                   else (seat_col == int(self.seat)))
            gids_of: dict[Any, list[int]] = {}
            for _g, _v in pick.items():
                if _v is not None:
                    gids_of.setdefault(_v, []).append(int(_g))
            rate: dict[str, float] = {}
            drawn: dict[str, int] = {}
            hit: dict[str, int] = {}
            for k in self.pool:
                ks = str(k)
                if isinstance(k, str):      # CTRL：**没有"目标类可不可用"这回事**（HOLD 恒可表达）
                    rate[ks], drawn[ks], hit[ks] = 1.0, 0, 0
                    continue
                slot = self.entries[int(k)]["slot"]
                if k not in gids_of:        # 本 iter 没抽到 ⇒ **沿用上一次的值**（不抖动）
                    rate[ks], drawn[ks], hit[ks] = float(self.avail_rate.get(k, 1.0)), 0, 0
                    continue
                _m = use & np.isin(gid_col, np.asarray(gids_of[k], dtype=np.int64))
                d = int(_m.sum())
                a = int(av[_m, slot].sum()) if d else 0
                drawn[ks], hit[ks] = d, a
                if d > 0:
                    self.avail_rate[k] = float(a) / float(d)
                rate[ks] = float(self.avail_rate.get(k, 1.0))
            # ── **执行次数** `N_j`（2026-11-25 语义修正）：本 iter 里目标类**真的被选中**的次数
            #    = `n_chosen[slot]`（与 `class_hist` 同一口径、**两座位合计**、全局）
            #    ⇒ 累加进 `self.n_hit`，**下一次 `draw()`** 的 `w_j` 与门控用它。
            #    ⚠️ 与上面那个 `hit`（"抽到 j 且 j 可用"的可用率分子）**不是一回事**，别混。
            for k in self.pool:
                if isinstance(k, str):          # CTRL 没有目标类 ⇒ 没有"执行次数"
                    continue
                self.n_hit[int(k)] = (int(self.n_hit.get(int(k), 0))
                                      + int(n_chosen[self.entries[int(k)]["slot"]]))
            pi = self.last_p_info
            _gated = bool(pi.get("gated"))       # 门控期：p 冻结在 p_high ⇒ Σw 不参与算术
            anneal_rec = {
                "goal_bias_p_anneal": bool(self.anneal),
                "goal_bias_eta_anneal": bool(self.eta_anneal),
                "goal_bias_c0": float(self.c0), "goal_bias_c_grow": float(self.c_grow),
                "goal_bias_avail_weight": float(self.avail_weight),
                "goal_bias_eps": float(self.eps),
                "goal_bias_c": float(self.last_c),
                "goal_bias_w_sum": (None if (not self.anneal or _gated)
                                    else float(pi["w_sum"])),
                "goal_bias_w": (None if (not self.anneal or _gated)
                                else {str(k): float(v) for k, v in pi["w"].items()}),
                # `n_draw` = 累计**抽中**的局数（**只做诊断**，不再参与 `w_j`/门控）
                "goal_bias_n_draw": ({str(k): int(v) for k, v in (pi.get("n_draw") or {}).items()}
                                     if self.anneal else None),
                # `n_hit` = 累计**执行**次数 = **真正算 `w_j` 与门控的那个 N_j**
                #   （到上一 iter 为止；不含本 iter，与本 iter 的 `w_j` 同一时刻）
                "goal_bias_n_hit": ({str(k): int(v) for k, v in (pi.get("n_hit") or {}).items()}
                                    if self.anneal else None),
                # 转化率 = 执行次数 / 抽中局数（诊断：目标抽到了却没能执行 ⇒ 结构性不可用）
                "goal_bias_hit_rate": ({str(k): (
                    (float((pi.get("n_hit") or {}).get(k, 0))
                     / float((pi.get("n_draw") or {}).get(k, 0)))
                    if (pi.get("n_draw") or {}).get(k, 0) else None) for k in self.pool}
                    if self.anneal else None),
                "goal_bias_avail_rate": rate,
                "goal_bias_avail_drawn": drawn, "goal_bias_avail_hit": hit,
                "goal_bias_eta_scale": float(self.last_eta_scale),
                "goal_bias_eta_eff": {**{str(c): float(self.entries[c]["eta"]) * float(
                    self.last_eta_scale) for c in sorted(self.entries) if c in self.pool},
                    **({"CTRL": float(self.ctrl_eta) * float(self.last_eta_scale)}
                       if self.ctrl_entry is not None else {})},
                "goal_bias_none_pct": 100.0 * group_cnt["none"] / max(len(pick), 1),
            }
            if self.gate:                    # **覆盖驱动门控**（K==0 ⇒ 这些键一个都不出现）
                anneal_rec.update({
                    "goal_bias_gate_k": float(self.k_min),
                    "goal_bias_gate_fallback_frac": float(self.gate_fallback_frac),
                    # ⚠️ 两个口径都记：`min_hit` 是**门控真正用的那个**，`min_draw` 只做对照
                    "goal_bias_gate_min_hit": int(self.last_gate.get("min_n", 0)),
                    "goal_bias_gate_min_draw": int(self.last_gate.get("min_draw", 0)),
                    "goal_bias_gate_short": int(self.last_gate.get("short", 0)),
                    "goal_bias_gate_open": bool(self.t_open is not None),
                    "goal_bias_gate_opened_now": bool(self.last_gate.get("opened_now", False)),
                    "goal_bias_gate_t_open": (None if self.t_open is None else int(self.t_open)),
                    "goal_bias_gate_fallback": bool(self.gate_fallback_fired),
                    "goal_bias_gate_t_fallback": self.last_gate.get("t_fb"),
                    "goal_bias_gate_eta": bool(self.gate_eta),
                    "goal_bias_p_high": float(self.p_high),
                    "goal_bias_gate_anchor": (None if self.t_open is None
                                              else float(self.gate_anchor)),
                })
            if self.anneal_mode == "count":
                # ⭐ **count 模式的诊断键**（2026-11-27 v3 计划；看板要求：dict 而非 list、
                #   **每 iter 记全 pool**、配置回显每 iter 都写）
                anneal_rec.update({
                    "goal_bias_pick_prob": {str(int(k)): float(v)
                                            for k, v in sorted(self.last_pick_prob.items())},
                    "goal_bias_p_none": (None if self.last_p_none is None
                                         else float(self.last_p_none)),
                    "goal_bias_eta_applied": {str(int(k)): float(v)
                                              for k, v in sorted(self.last_eta_applied.items())},
                    "goal_bias_N_progress": {str(int(k)): float(v) for k, v in
                                             sorted((pi.get("N_progress") or {}).items())},
                    "anneal_mode": "count",
                    "anneal_Mp": float(self.anneal_Mp),
                    "anneal_M_eta": float(self.anneal_M_eta),
                    "anneal_none_weight": float(self.anneal_c_none),
                    "anneal_residual": float(self.anneal_r),
                    "anneal_progress": str(self.anneal_progress_mode),
                })
        return {"goal_bias_p_eff": float(p_eff),
                "goal_bias_n_games": int(len(pick)),
                "goal_bias_n_biased": n_b,
                "goal_bias_bias_pct": 100.0 * n_b / max(len(pick), 1),
                "goal_bias_goal_cnt": goal_cnt,
                "goal_bias_ctrl_cnt": int(n_ctrl),
                "goal_bias_group_cnt": group_cnt,
                "goal_bias_n_avail": [int(x) for x in n_avail],
                "goal_bias_n_chosen": [int(x) for x in n_chosen],
                "goal_bias_n_avail_l2": int(sum(int(n_avail[self.macro.index(c)]) for c in L2
                                                if c in self.macro)),
                **{f"goal_bias_n_avail_{self.entries[c]['name']}":
                   int(n_avail[self.entries[c]["slot"]]) for c in sorted(self.entries)
                   if c in self.pool},
                **anneal_rec}         # 退火关 ⇒ 空 dict（键集合与改动前**完全相同**）


def append_goal_bias_games_csv(out_dir: Path, *, it: int, ctrl: "GoalBiasController",
                               pick: dict[int, int | str | None], stats: Sequence[dict[str, Any]],
                               p_eff: float) -> None:
    """⭐ A1 的逐局读数（每局一行）：本局目标类 + **实际加到 logits 的 5 个关键值** + 终局 HP。

    `lg_*` 就是该局加在 `class_logits` 上的那个向量里的 5 个分量（rollout 与 update 用的同一份）；
    **开 η 退火时**这里的 `eta` 与 `lg_*` 都是 **η_eff**（= η_table × 该 iter 的比值）
    ⇒ 三列 `<eta> / <lg_*>` 与 `goal_bias_eta_scale` 自洽；比值恒 1.0（不开退火）时一个数都不变。
    `hp_diff = hp0 − hp1`，`seat=0/1` 时它就是"**偏置座位 − 对手**"⇒ 每局一次天然 A/B。
    ⚠️ **`seat=-1`（E11b）时 `hp_diff` 没有因果含义**（两座位同一目标 ⇒ 对称干预）：
    第二级判据改用 **`hp0+hp1`（双方基地血之和）**，见 `code/_e11b_group_readout.py`。

    `goal_cls` 列区分四组：`5/9/8`（真目标）、**`-1` + `goal_name=CTRL`**（伪目标，只有
    HOLD/DOWN/闪电，无目标/父类项）、空（`none`，干净局）。CTRL 行的 `lg_target`/`lg_parent`
    **留空**（它没有这两项）—— 这正是"可归因"的关键：CTRL 与真目标只差目标/父类两项。
    E11b 起再加 3 列**每局机制读数**（只读）：`upg_l2`（二级升级次数）、`upg_sniper`
    （`2:23` QUICK→SNIPER 次数）、`hold_pct` ⇒ 第二级能按组问"目标类真的被采纳了吗"。

    ⚠️ **2026-11-24 修**：第一版用两段 f-string 手写"无偏局"那一行的空字段，**多写了一个逗号**
    ⇒ 无偏局整行右移 1 列（`hp0` 落进 `hp_diff` 列）。E11 的 CSV 因此被就地修复过
    （原文件留档 `goal_bias_games.csv.broken_cols`；修复脚本 `code/_tmp_fix_goal_csv.py`）。
    现在**每一行都用 list + `join` 拼**，字段数由代码保证。
    """
    p = Path(out_dir) / "goal_bias_games.csv"
    new = not p.exists()
    cols = ("iter,game_id,biased,goal_cls,goal_name,seat_mode,p_eff,eta,norm,"
            "lg_target,lg_parent,lg_hold,lg_down,lg_light,"
            "hp0,hp1,hp_diff,winner,rounds,decisions,"
            # ⭐ E11b：**每局机制读数**（只读）⇒ 第二级可以按组看"目标类真的被采纳了吗"
            "upg_l2,upg_sniper,hold_pct").split(",")
    n_col = len(cols)
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write(",".join(cols) + "\n")
        for s in stats:
            gid = int(s["game_id"])
            goal = pick.get(gid)
            hp = s.get("hp_final") or [0, 0]
            hp0, hp1 = int(hp[0]), int(hp[1])
            row = ["", ] * n_col
            row[0] = str(int(it))
            row[1] = str(gid)
            row[2] = "0" if goal is None else "1"
            row[5] = str(int(ctrl.seat))
            row[6] = f"{p_eff:.6f}"
            row[14], row[15], row[16] = str(hp0), str(hp1), str(hp0 - hp1)
            row[17] = "" if s.get("winner") is None else str(int(s["winner"]))
            row[18] = str(int(s.get("rounds", 0)))
            row[19] = str(int(s.get("decisions", 0)))
            _hist = s.get("upg_trans_hist") or {}
            _dec = int(s.get("decisions", 0))
            _ch = np.asarray(s.get("class_hist") or np.zeros(len(ctrl.macro)), dtype=np.int64)
            row[20] = str(int(s.get("upg_l2", 0)))
            row[21] = str(int(_hist.get("2:23", 0)))          # QUICK→SNIPER（TowerType 对）
            row[22] = (f"{100.0 * int(_ch[int(ctrl.macro.index(23))]) / _dec:.4f}"
                       if _dec else "")
            if goal is not None:
                is_ctrl = (goal == GOAL_CTRL_TOKEN)
                e = ctrl.ctrl_entry if is_ctrl else ctrl.entries[int(goal)]
                b = np.asarray(e["bias"], dtype=np.float64)
                # **η 退火**：`eta` 列与 `lg_*` 列都写**实际用上的** η_eff = η_table × 比值
                # （比值 1.0 时**不乘** ⇒ 不开退火的行与改动前逐位相同）。
                es = float(getattr(ctrl, "last_eta_scale", 1.0))
                if es != 1.0:
                    b = b * es
                # ⭐ 2026-11-27（审计 §②）：**count 模式必须读"真正施加的那一行"**——
                #    以前这里读 `entries[...]["bias"]×last_eta_scale`（设计值），
                #    把"η 乘两次（实际 +95.34 而不是 +7.22）"这个 bug **完全掩盖了**。
                _eta_col = e["eta"] * es
                if str(getattr(ctrl, "anneal_mode", "time")) == "count" and not is_ctrl:
                    _ar = getattr(ctrl, "last_applied_row", None) or {}
                    _ae = getattr(ctrl, "last_applied_eta", None) or {}
                    if int(goal) in _ar:
                        b = np.asarray(_ar[int(goal)], dtype=np.float64)
                    if int(goal) in _ae:
                        _eta_col = float(_ae[int(goal)])
                par = None if is_ctrl else e.get("parent_slot")
                row[3] = "-1" if is_ctrl else str(int(goal))
                row[4] = str(e["name"])
                row[7] = f"{_eta_col:.6g}"
                row[8] = f"{e['norm']:.6f}"
                # CTRL 没有目标项/父类项 ⇒ 这两列**留空**（不是 0！0 会撒谎说"加了 0"）
                if not is_ctrl:
                    row[9] = f"{b[int(e['slot'])]:+.6f}"
                    row[10] = f"{(b[int(par)] if par is not None else 0.0):+.6f}"
                row[11] = f"{b[int(ctrl.macro.index(23))]:+.6f}"
                row[12] = f"{b[int(ctrl.macro.index(16))]:+.6f}"
                row[13] = f"{b[int(ctrl.macro.index(17))]:+.6f}"
            if len(row) != n_col:                                  # 不可能发生，但别静默
                raise AssertionError(f"goal_bias_games.csv 行字段数 {len(row)} ≠ {n_col}")
            fh.write(",".join(row) + "\n")


def append_goal_bias_classes_csv(out_dir: Path, *, it: int, rec: dict[str, Any],
                                 macro: Sequence[int]) -> None:
    """逐类落盘：`iter,slot,cls,name,n_avail,n_chosen,adopt_pct`（判据①的可复算原料）。

    ⚠️ 变体 B 的 `logit_bonus.csv` 只在 λ>0 时写；A1（goal 模式）单独写这张表，
    这样「`n_avail(L2) > 0` 第一次出现在哪个 iter」可以**逐 iter 复查**（第一级判据①）。
    """
    n_av = rec.get("goal_bias_n_avail")
    n_ch = rec.get("goal_bias_n_chosen")
    if not n_av or not n_ch:
        return
    p = Path(out_dir) / "goal_bias_classes.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write("iter,slot,cls,name,n_avail,n_chosen,adopt_pct\n")
        for i, c in enumerate(macro):
            nv = int(n_av[i])
            fh.write(f"{int(it)},{i},{int(c)},{class_semantics(int(c))},{nv},"
                     f"{int(n_ch[i])},{(100.0 * int(n_ch[i]) / nv) if nv else float('nan'):.6f}\n")


def resolve_device(flag: str) -> tuple[torch.device, str]:
    f = str(flag).lower()
    if f == "cpu":
        return torch.device("cpu"), "cpu"
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda:" + torch.cuda.get_device_name(0)
    print("[train] ⚠️ 要求 GPU 但 `torch.cuda.is_available()=False` ⇒ 回退 CPU（update 会慢数倍）",
          file=sys.stderr, flush=True)
    return torch.device("cpu"), "cpu(fallback)"


def adv_by_third(buf: RolloutBuffer, *, gamma: float, aux_lam: float) -> dict[str, Any]:
    """**γ<1 的时间偏差体检**：把每局决策按"剧内相对位置"三等分，报各段 **归一化后** advantage 的
    均值/标准差。

    为什么需要：`γ<1` 的已知代价是"早期动作背了更多未来折扣" ⇒ 若归一化没抹平，会出现**早期 advantage
    系统性偏大**（均值按段递增/递减而不是 0 附近）。归一化（batch 级 mean/std）只保证全局均值 0，
    分段均值才是这个偏差的直接读数。归一化前后的差别都记（`adv_third*_mean` = 归一化后）。
    """
    ct = buf.tensors()
    r_env = ct["reward"].double()
    r_eff = r_env + float(aux_lam) * ct["q_center"].double()
    g = compute_returns({**ct, "reward": r_eff}, gamma=float(gamma))
    a = (g - g.mean()) / (g.std(unbiased=False) + 1e-8)
    rd, gid = ct["round"].double(), ct["game_id"]
    frac = torch.zeros_like(rd)
    for gv in gid.unique():
        m = gid == gv
        r_ = rd[m]
        span = (r_.max() - r_.min()).clamp(min=1.0)
        frac[m] = (r_ - r_.min()) / span
    out: dict[str, Any] = {"g_raw_mean": float(g.mean()), "g_raw_std": float(g.std(unbiased=False))}
    edges = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))
    for i, (lo, hi) in enumerate(edges):
        m = (frac >= lo) & (frac < hi)
        out[f"adv_third{i}_mean"] = float(a[m].mean()) if bool(m.any()) else float("nan")
        out[f"adv_third{i}_std"] = (float(a[m].std(unbiased=False))
                                    if int(m.sum()) > 1 else float("nan"))
        out[f"g_raw_third{i}_mean"] = float(g[m].mean()) if bool(m.any()) else float("nan")
        out[f"n_third{i}"] = int(m.sum())
    return out


def _class_hist_of(rows: list[dict]) -> np.ndarray:
    h = np.zeros(NUM_CLASSES, dtype=np.int64)
    for r in rows:
        h[int(r["cls"])] += 1
    return h


def _hist_line(hist: np.ndarray, n: int) -> str:
    return " ".join(f"{int(i)}:{class_semantics(int(i))}={int(hist[i])}"
                    f"({100.0 * hist[i] / max(n, 1):.1f}%)"
                    for i in np.nonzero(hist)[0])


def _warm_start_and_probe(args: argparse.Namespace, policy: Policy, pool: C.ResidentPool,
                          spec: dict) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """D-M2-5：热启动类头 bias；可选**同 seed 前后对照**（`--warm-probe N`）。

    注意这次对照**不是**为了"证明热启动更好"，而是回答一个具体问题：热启动能否打散
    M1 观察到的"建塔≈降级空转"（结论见交付文档：**打不散** —— 因为 192 局 dump 里搜索自己
    就是 BUILD 25.2% / DOWNGRADE 21.9%，热启动只是把 HOLD/建/降以外 20 个类的质量收走）。
    """
    warm_info: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    want = bool(args.warm_start_head and not args.no_warm_start_head and not args.resume)
    if not want:
        return None, None
    counts, _read = W.load_or_compute(mode=str(args.warm_mode))
    n_probe = int(getattr(args, "warm_probe", 0))
    seeds = [int(args.seed) * 1_000_000 + 900_000 + i for i in range(max(n_probe, 0))]
    before = None
    if n_probe > 0:
        t0 = time.perf_counter()
        rows, _st, _tm = pool.collect({k: v.detach().cpu() for k, v in policy.state_dict().items()},
                                      seeds, max_rounds=int(args.max_rounds), game_id0=900000)
        h = _class_hist_of(rows)
        before = {"n": len(rows), "class_hist": h.tolist(), "wall_s": time.perf_counter() - t0,
                  "hold_pct": 100.0 * h[ROLLOUT_HOLD] / max(len(rows), 1)}
        print(f"[train] 热启动**前**（随机头）{len(seeds)} 局 / {len(rows)} 决策 / "
              f"{before['wall_s']:.1f}s\n[train]   {_hist_line(h, len(rows))}", flush=True)
        del rows
    warm_info = W.warm_start_class_head(policy, counts=counts, tau=float(args.warm_tau),
                                        floor=float(args.warm_floor))
    print(f"[train] 类头热启动（{args.warm_mode}，τ={args.warm_tau}，floor={args.warm_floor}）"
          f"top = {warm_info['top']}", flush=True)
    if n_probe > 0:
        t0 = time.perf_counter()
        rows, _st, _tm = pool.collect({k: v.detach().cpu() for k, v in policy.state_dict().items()},
                                      seeds, max_rounds=int(args.max_rounds), game_id0=900000)
        h = _class_hist_of(rows)
        after = {"n": len(rows), "class_hist": h.tolist(), "wall_s": time.perf_counter() - t0,
                 "hold_pct": 100.0 * h[ROLLOUT_HOLD] / max(len(rows), 1)}
        print(f"[train] 热启动**后**（同 {len(seeds)} 个 seed）/ {len(rows)} 决策 / "
              f"{after['wall_s']:.1f}s\n[train]   {_hist_line(h, len(rows))}", flush=True)
        probe = {"seeds": seeds, "before": before, "after": after,
                 "top": warm_info["top"], "prior": warm_info["prior"]}
        del rows
    return warm_info, probe


def main(argv: Sequence[str] | None = None) -> int:
    # ⚠️ **必须在 argparse 之前**：`--help` 的文本里有 ⇒/≈/×（GBK 控制台会 UnicodeEncodeError）
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="PPO v3 · M2a 训练主循环（常驻池 + GPU + 类头热启动）")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--games-per-iter", type=int, default=64,
                    help="每 iter 的局数（默认 64；**有效独立样本量 ≈ 局数**，不是决策数，见设计 D-M2-6）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--aux-lambda", type=float, default=0.1)
    ap.add_argument("--train-scope", choices=TRAIN_SCOPES,
                    help="默认 head；quiet-only 仅续训 small 静默分支与 vsep，恢复该范围时默认沿用")
    ap.add_argument("--arch", default="bb", choices=("bb", "small", "hybrid"),
                    help="bb = 冻结大骨干 + 3k 头（M2a 现状）；small = **从零训的小 CNN**"
                         "；hybrid = CNN + 稀疏注意力和实体 token")
    ap.add_argument("--hybrid-m", type=int, default=0, choices=(0, 16), help="hybrid 的额外中介 token 数")
    ap.add_argument("--quiet-future", action="store_true",
                    help="在 small 动作网增加 16 回合静默轨迹分支，支持从已有 small checkpoint 续训")
    ap.add_argument("--quiet-future-variant", choices=("plain", "balanced", "stconv"),
                    help="静默分支结构，新增时默认 plain，续训时默认沿用 checkpoint")
    ap.add_argument("--hybrid-rope", action="store_true", help="在 hybrid 的部分注意力头加入二维 RoPE")
    ap.add_argument("--small-ch", type=int, default=None, help="small 的通道数（默认 32）")
    ap.add_argument("--small-conv", type=int, default=None, help="small 的卷积层数（默认 6）")
    ap.add_argument("--small-dropout", type=float, default=None, help="small 的 Dropout2d（默认 0.1）")
    ap.add_argument("--head-mlp", type=int, default=0, choices=(0, 64),
                    help="0 = 原线性头（默认，向后兼容）；64 = **零初始化残差 MLP 头**（M9）。"
                         "残差输出层全零 ⇒ 64 与 0 的 logits **逐位相同**；从 0 的 ckpt --resume "
                         "时传 64 = 原地升级（线性头原样保留、只挂零初始化支路）；反过来（64 的 ckpt "
                         "配 --head-mlp 0）会**报错退出**，不静默丢支路")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--threads", type=int, default=8, help="训练进程的 torch 线程（GPU 上无所谓）")
    ap.add_argument("--out-dir", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m2a"))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="热启的三网 ckpt（class_state）")
    ap.add_argument("--resume", default="", help="从 ppo_v3_ckpt 续训（会同时恢复 `explore_state`，见下）")
    ap.add_argument("--resume-allow-missing-explore-state", type=int, default=0, choices=(0, 1),
                    help="老 ckpt 里没有 `explore_state` 时**是否允许**续训（默认 **0 = 拒绝**）。"
                         "拒绝的理由：计数从 0 开始 ⇒ `f=1/ε` ⇒ **r_aux 爆表**（剂量回到 iter0 量级）、"
                         "goal-bias 的 `w_j` 退化、`t_open` 丢失（审计 Y5）。")
    ap.add_argument("--iters-mode", default="relative", choices=("relative", "total"),
                    help="`--iters` 的语义：`relative`（**默认**，现行为 = 再跑 N iter，逐位不变）；"
                         "`total` = **总共跑到第 T iter**（续训时从 ckpt 的 `iters_done` 接着跑，"
                         "η/β/门控的退火进度按**总进度** `t/T` 算 ⇒ 不会重来）")
    ap.add_argument("--collect-only", action="store_true",
                    help="只采集 + 建 buffer + 报内存/耗时（不跑 epoch0/update）——测 128 局上限用")
    ap.add_argument("--cf-adv-mode", choices=("off", "gae", "h16"), default="off",
                    help="反事实 actor 小试：off=原 PPO；gae=采样子集仍用 GAE；h16=采样子集用 H16 raw CF advantage。"
                         "仅支持 small/vsep/gamma=.99/gae-lam=1/aux=0/ret-norm=0")
    ap.add_argument("--collect-iter-index", type=int, default=None,
                    help="仅 collect-only：从无 explore_state 的对应 ckpt 复现指定零基 iter 的游戏种子；"
                         "要求 --resume ckpt 的 iter 字段等于此值，--iters 等于此值+1")
    # **M13**：buffer 内存（128 局/iter 的前提）
    ap.add_argument("--buffer-mode", default="prealloc", choices=C.BUFFER_MODES,
                    help="prealloc（默认）= **两阶段预分配**（worker 直接写进预分配列，零整表拷贝）；"
                         "copy = M12 的旧路径（rows 回主进程 + np.stack，**组装时多一份整表**，"
                         "留作对照：同 seed/同权重下两者必须**逐位相同**）")
    ap.add_argument("--board-dtype", default="fp32", choices=("fp32", "fp16"),
                    help="board 的 **buffer 存储**精度（默认 fp32）。fp16 在**编码时**量化、"
                         "rollout 与 update 吃同一份量化值（计算全程 fp32）；board 占 buffer 99%% ⇒ "
                         "128 局时 fp16 省一半内存")
    ap.add_argument("--prealloc-ipc", default="shm", choices=("shm", "stream", "file"),
                    help="预分配路径的数据回传方式：shm（默认）= worker 直接写进**共享内存**里的"
                         "预分配列（board 常驻 ≈ 1×）；stream = 分块回传、主进程收到一块立刻写进"
                         "预分配列；file = 逐局落盘再合并到磁盘映射缓冲")
    ap.add_argument("--prealloc-verify", type=int, default=1,
                    help="1（默认）= 写入后逐局核对指纹（worker 算源、主进程算目标切片）；抓到"
                         "偏移写错这类真问题，代价 ~1-2 s/iter")
    ap.add_argument("--save-buffer", default="",
                    help="把本 iter 的 buffer torch.save 到这里（冒烟时用来逐位比对 copy vs prealloc）")
    ap.add_argument("--save-replays", action="store_true",
                    help="保存每 iter 的 RPLS 对局回放到 <out-dir>/replays/iterNNNN.rpls（默认关闭）")
    ap.add_argument("--profile", action="store_true", help="每 iter 拆一次 update 成本（CNN/头/反传）")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--probe-npz", default=str(_REPO_ROOT / "training_history" / "ppo_v3_probe"
                                               / "probe128.npz"),
                    help="固定探针集（每个 iter 报 HOLD/闪电 的条件概率）；给空串关掉")
    ap.add_argument("--row-out-dir", default="",
                    help="让 worker 把逐决策行落盘（只回传路径）；长跑建议开（省 IPC/峰值内存）")
    ap.add_argument("--cuda-empty-cache", type=int, default=1,
                    help="每 iter 末尾 torch.cuda.empty_cache()（默认 1；**长跑必须开**，否则 "
                         "caching allocator 的 reserved 会随 buffer 变大而单调涨到 OOM）")
    ap.add_argument("--ckpt-roundtrip", action="store_true", help="跑一次 ckpt 存/读往返自检")
    # 优化器/PPO 超参（设计 §7.2）
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=None, help="更新批大小，默认 hybrid 128，其他 2048")
    ap.add_argument("--update-decisions-per-iter", type=int, default=0,
                    help="0=更新完整 rollout；正偶数=GAE/归一化后从两个座位各无放回抽一半行")
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="折扣因子（默认 1.0 = 纯 MC 望远镜）。γ<1 时**不截断**，全剧保留；"
                         "用户提议 γ=e^{-1/τ}，τ≈50 ⇒ 0.98019867（M4 消融）。"
                         "**M14**：允许 0.99 / 1.0（三臂对照用）")
    # **M14**：critic + GAE
    ap.add_argument("--vch", type=int, default=None, help="critic=vsep 的独立 value CNN 通道数（默认 32）")
    ap.add_argument("--vconv", type=int, default=None, help="critic=vsep 的独立 value CNN 卷积层数（默认 3）")
    ap.add_argument("--critic", default=CRITIC_DEFAULT, choices=CRITICS,
                    help="none（默认，= 老行为，A_t=G_t）；vsmall = 在同一份 small CNN 特征上加"
                         " value head（74→64→ReLU→1、4,865 参数、零 BN）+ GAE")
    ap.add_argument("--gae-lam", type=float, default=1.0,
                    help="GAE 的 λ（默认 1.0 = 纯 MC；critic=vsmall 时建议 0.95）。"
                         "**lam<1 且 critic=none ⇒ 直接报错**（b≡0 时 λ 没有意义）")
    ap.add_argument("--vf-coef", type=float, default=0.5,
                    help="价值损失系数：loss = loss_pi − ent_coef·H + vf_coef·0.5·MSE(V, R^λ)")
    ap.add_argument("--clip-vloss", type=float, default=0.0,
                    help="0 = 关（默认）；>0 = PPO2 式裁剪价值损失（锚在 update 前的 V_old 上）")
    ap.add_argument("--ret-norm", type=int, default=0, choices=(0, 1),
                    help="**M14b** 0 = 关（默认，与改动前逐位相同）；1 = 把有效奖励除以本批 MC 回报的"
                         " std（σ=std(G)，一次标量）后再算 GAE/价值目标 ⇒ MSE 量级 O(1)，"
                         "价值梯度不会压过策略梯度把**共享骨干**拉歪。policy 侧 advantage 随后仍"
                         "做 batch 归一化 ⇒ 策略梯度不受缩放影响。`ret_norm=1` 需要 critic")
    ap.add_argument("--vf-detach", type=int, default=0, choices=(0, 1),
                    help="**M14c** 0 = 关（默认，与改动前逐位相同）；1 = `V(value_head)` 的输入"
                         " `emb.detach() ⊕ stats` ⇒ 价值项的梯度**到不了共享骨干**，只训 value head。"
                         "实测共享版中后期 `vf_grad_ratio ≈ 18×`、`grad_norm` 1.27（对照 0.73、"
                         "100%% 被裁剪）⇒ 骨干基本在学预测 V。`vf_detach=1` 需要 critic")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    # 热启动
    ap.add_argument("--warm-start-head", action="store_true",
                    help="用 192 局 dump 的搜索选类分布初始化类头 bias（D-M2-5）")
    ap.add_argument("--no-warm-start-head", action="store_true", help="对照组：不热启动")
    ap.add_argument("--warm-mode", default="op", choices=("op", "first"))
    ap.add_argument("--warm-tau", type=float, default=W.TAU)
    ap.add_argument("--warm-floor", type=float, default=W.FLOOR)
    ap.add_argument("--warm-probe", type=int, default=0,
                    help=">0 时热启动前后各采 N 局同 seed 的 class_hist 对照（不进训练）")
    ap.add_argument("--hold-baseline", type=float, default=47.25,
                    help="§7.3 的 HOLD%% 基线（默认 = M1 实测的未训练策略 47.25%%）")
    ap.add_argument("--epoch0-rows", type=int, default=1024,
                    help="epoch0/B1 回归检查用多少行（**CPU**，判闸门）")
    ap.add_argument("--epoch0-on-update-device", type=int, default=1,
                    help="1 = 另在 update 设备上跑全 buffer 的 epoch0 偏差（**诊断**，混设备数值差）")
    ap.add_argument("--pos-source", default="catalog", help="AZAI_PPO_V3_POS_SOURCE（默认 catalog）")
    # **M53 / 用户 2026-11-22 设计**：计数式探索奖励（**默认关**）
    ap.add_argument("--explore-beta", type=float, default=0.0,
                    help="计数式探索奖励的系数 `beta`（**默认 0.0 = 逐位不变**，整块代码不执行）。"
                         "每步加 `r_aux = beta·[f(N_i) − mean_j f(N_j)]`，`N_i` = 类 i 的**全局**累计"
                         "选择次数（跨 worker / 跨 iter 累积）⇒ 罕见类拿正奖、常见类拿负奖，且 f 随计数"
                         "衰减 ⇒ 后期自退火。护栏：每 iter 打印 top-3 最稀有类 + "
                         "`Σ|r_aux|/Σ|r_true|`（>5%% 说明 beta 太大）")
    ap.add_argument("--explore-f", default="inv", choices=tuple(EXPLORE_F),
                    help="f 的形式（默认 `inv` ⇒ 逐位不变）："
                         "`inv` = `1/(x+ε)`（随 N 缩 3 个数量级 ⇒ 剂量必塌）；"
                         "`share` = `−N_i/ΣN`（有界、尺度无关，但不表达「多大算练够」）；"
                         "`gauss` = `exp(−(N_i/M)²)`（**有界 (0,1] + 显式软阈值 M**）")
    ap.add_argument("--explore-f-M1", type=float, default=None, dest="explore_f_M1",
                    help=f"**`gauss` 的软阈值 `M1`（量纲 = 次数，`N` 的单位；默认 "
                         f"{EXPLORE_F_M_DEFAULT:g}）**：`N_i=M1` ⇒ `f=1/e≈0.368`、`N_i≪M1` ⇒ `f≈1`、"
                         "`N_i≫M1` ⇒ 快速到 0。**管「形状」（谁该被奖励）**。"
                         "⚠️ 只在 `--explore-f gauss` 时被读；其余口径忽略（默认路径逐位不变）。"
                         "⚠️ 不要与 `--goal-bias-anneal-M2`（量纲 = **iter**、管「何时撤拐杖」）混用")
    ap.add_argument("--explore-f-M", type=float, default=None, dest="explore_f_M_old",
                    help="**旧名（别名）** = `--explore-f-M1`（保留向后兼容；日志一律打印新名）")
    ap.add_argument("--explore-r-aux", default="centered", choices=EXPLORE_R_AUX_MODES,
                    help="**`r_aux` 的结构**（默认 `centered` ⇒ 逐位不变）。"
                         "`centered` = `β(f−mean f)`（**比平均更频繁的类拿负奖** ⇒ HOLD 负奖最重 ⇒ 惩罚攒钱，"
                         "E27 实测 `coins_p90` 128→57）；`one_sided` = `β·max(0, f−mean f)`（热门类 0、不扣分）；"
                         "`raw` = `β·f`（恒非负，没有任何类被扣分）。"
                         "⚠️ 只改 `r_aux` 内部；`reward → GAE → 归一化` 一个字节不动")
    ap.add_argument("--explore-eps", type=float, default=EXPLORE_EPS_DEFAULT,
                    help=f"f(x)=1/(x+ε) 的 ε（默认 {EXPLORE_EPS_DEFAULT}，允许 "
                         f"[{EXPLORE_EPS_RANGE[0]}, {EXPLORE_EPS_RANGE[1]}]）。ε 越小 ⇒ **从没被选过的类**"
                         f"（N=0）的推力越大（f(0)=1/ε：ε=1 → 1.00、ε=0.2 → 5.00、ε=0.1 → 10.00），"
                         f"但 r_aux 的绝对量级也按 ≈1/ε 放大 ⇒ **β/ε 才是强度旋钮**，改 ε 必须同比改 β")
    # **2026-11-25 用户要求**：`--explore-eps` 被**两个机制共用**，但两边要的 ε 差两个数量级
    #   · 阶段一 goal-bias：`w_j = 1/(N_j+ε)` ⇒ 要 **ε≈50**（否则 Σw 一个 iter 就塌，p_eff 0.5→0.036）
    #   · 阶段二低频奖励：`f(N) = 1/(N+ε)` ⇒ 要 **ε≈0.2**（否则 N~10³-10⁵ 时差值≈0，奖励失效）
    # ⇒ 加这个**只给奖励的 f 用**的 ε；默认 None = 沿用 `--explore-eps`（旧行为逐位不变）。
    ap.add_argument("--explore-beta-eps", type=float, default=None,
                    help="**只给低频奖励的 `f` 用**的 ε（默认 None = 沿用 `--explore-eps` ⇒ 逐位不变）。"
                         "两阶段同时开时**必须**分开给：goal-bias 的 `w_j=1/(N_j+ε)` 要 ε≈50，"
                         "奖励的 `f(N)=1/(N+ε)` 要 ε≈0.2。⚠️ `β/ε` 才是奖励的强度旋钮 ⇒ "
                         "**改 ε 必须同比改 β**（标定表见 docs/e20_lowfreq_reward_*.md）")
    ap.add_argument("--explore-beta-end", type=float, default=None,
                    help="**时间衰减的终点 β**（默认 None = 不衰减 ⇒ 逐位不变）。给了就按"
                         "`β_t = β0·(β_end/β0)^{t/(T−1)}` 逐 iter 几何插值（T=--iters）。"
                         "动机：计数式奖励**不会自退火到 0**（实测 717%%→395%% 后停住），"
                         "大 β 的偏置会永久留在策略里 ⇒ 用衰减保证'末期 β→0'。"
                         "要等价半衰期 τ 就取 `β_end = β0·0.5^{(T−1)/τ}`（β0=0.02,T=120,τ=30 ⇒ 0.00128）")
    # ── **M53 的覆盖门控 + 达标后退火**（2026-11-25 用户要求；默认关 ⇒ 逐位不变）──────────
    ap.add_argument("--explore-beta-gate-min-count", type=int, default=0,
                    help="**低频动作奖励的覆盖门控** K2（默认 0 = **不启用**；需要 `--explore-beta > 0`）。"
                         "`min_j N_j` 在 `--explore-focus-classes` 上取（`N_j` = 该类**被执行**的累计次数，"
                         "与 goal-bias 的 hit 口径同一套），`< K2` 时 **β_eff ≡ β0**（不退火）；"
                         "达标后才从 β0 降到 `--explore-beta-end`。"
                         "动机（两阶段分工）：阶段一（goal-bias，K₁=50）解决『能不能放出来』；"
                         "阶段二（低频奖励，K₂ 更高）解决『能不能学进去』——"
                         "PG 内化需要多得多的样本，K₂ 之前 β 必须满剂量")
    ap.add_argument("--explore-focus-classes", default="",
                    help="门控关注的类集合（逗号分隔类号，如 `1,5,9,8,17`；空 = **全部 24 类**）。"
                         "⚠️ 空默认下只要有一类结构性不可达（N 恒 0）⇒ 门控**永不达标** ⇒ "
                         "β 全程不退火；E20 这种臂务必显式给一个可达集合")
    ap.add_argument("--explore-beta-gate-eta-scale", type=int, default=0, choices=(0, 1),
                    help="β 跟不跟门控（默认 **0 = 不跟** ⇒ 与改动前逐位相同，即使 K2>0）。"
                         "1 ⇒ 门控期 β≡β0、放行后**线性**降到 `--explore-beta-end`（窗口 = T−1−t_open，"
                         "`t_open=T−1` 时直接取 β_end，不除零）")
    ap.add_argument("--explore-beta-loop", type=int, default=0, choices=(0, 1, 2),
                    help="**闭环 β**（默认 0 ⇒ 逐位不变）。1 = `β_t = β_gated · "
                         "clamp(adv_std_env_{t−1}/adv_std_env_0, 0.25, 4)`（**只补 adv_std_env 漂移**）；"
                         "2 = **剂量跟踪**：`β_t = clamp(β_{t−1} · target/dose_{t−1}, 0.25β0, 8β0)`，"
                         "`target` = `--explore-dose-band-pct` 的中点（没给带则 `--explore-beta-loop-target`）。"
                         "⚠️ **实测 mode 1 不够**：`r_aux_std` 本身也会随策略变（E22c′ 在 mode 1 下 "
                         "iter2 的 dose 掉到 6.37%%）⇒ 要恒定剂量必须**跟踪实测 dose**（mode 2）。")
    ap.add_argument("--explore-dose-band-skip-iters", type=int, default=0,
                    help="**带护栏的豁免期**（默认 0 = 从 iter0 就查）：前 N 个 iter 不查带。"
                         "存在理由：闭环 β 有**一拍延迟**（β_t 用 dose_{t−1}）⇒ 前 2-3 个 iter "
                         "dose 会短暂落到带外（E22c′ 实测 iter1=6.4%%）⇒ 给回路收敛时间。"
                         "⚠️ 只豁免前 N 个 iter，之后照查（不是放宽带）。")
    ap.add_argument("--explore-beta-loop-clamp-max", type=float, default=8.0,
                    help="闭环 mode 2 的 **β 上限倍数**（默认 **8.0** ⇒ 逐位不变）："
                         "`β ≤ clamp_max·β0`。为什么需要它：`r_aux_std` 会随策略塌，β 追不上时"
                         "剂量就会掉出带外（E22c′/E27/E28 都是 β 撞 8×β0 后仍掉到 8%% 而死的）。"
                         "⚠️ 放到 64 会让 β 很大（`r_aux` 幅度大）⇒ 只在**明确要看「剂量能不能被钉住」**时用")
    ap.add_argument("--explore-beta-loop-target", type=float, default=17.5,
                    help="闭环 mode 2 的目标剂量（百分数，默认 17.5）。给了 `--explore-dose-band-pct` 时"
                         "用带的中点覆盖它")
    ap.add_argument("--explore-scope", default=EXPLORE_SCOPE_DEFAULT, choices=EXPLORE_SCOPES,
                    help="中心化基线 `mean_j f(N_j)` 在哪个集合上取平均："
                         f"`all`（全部 24 类）= 永远选不到的类 N=0、f=1/ε 会把均值抬高 ⇒ "
                         "被选中的类拿到近乎恒定的负偏移 ⇒ 减基线时抵消、**差分被稀释（信号变弱）**；"
                         f"`available`（**默认**，2026-11-23 起；M53 结论：all 只把可选类之间的相对"
                         f"差异稀释掉）= 只在本步 `available_classes` 里取平均（只比可比的类）。"
                         "⚠️ 两种口径都**不会**奖励「拿不到的动作」（不可用类永远不会被选中）。"
                         "⚠️ 奖励版（`--explore-beta`）原先默认 all，E6b 是**显式**传 available ⇒ 复现不受影响")
    # **主方案（2026-11-26 用户定）**：`f(N)=1/(max(0,N−K)+ε)`（默认 K=0 ⇒ 逐位不变）
    ap.add_argument("--explore-f-shift", type=int, default=EXPLORE_F_SHIFT_DEFAULT,
                    help="**`f` 的计数平移 K**（默认 **0 = 逐位不变**）："
                         "`f(N)=1/(max(0, N−K)+ε)`。`N ≤ K` ⇒ `f≡1/ε`（恒定最大）⇒**阈值前力度不变**"
                         "（只要还有类没到 K，它的 f 就是满的 ⇒ Δf 巨大 ⇒ **剂量不塌**）；"
                         "`N > K` ⇒ 才开始 `1/(N−K)` 衰减 ⇒ **练够了自然退火**。"
                         "`N` 用**累计**执行次数（与 `--explore-beta-gate-min-count` 同一口径）；"
                         "与门控**正交**（门控挡 β、这个挡 f 的有效计数），可同时开")
    ap.add_argument("--explore-dose-mode", default=EXPLORE_DOSE_MODE_DEFAULT,
                    choices=EXPLORE_DOSE_MODES,
                    help="剂量的口径（默认 **cum = 现行 f=1/(N_cum+ε)，逐位不变**）。"
                         "`window` = `N` 换成最近 `--explore-window` 个 iter 的频次之和 "
                         "⇒ Δf 与训练跑了多久无关；`adapt` = 保持累计计数、把 β 补偿成 "
                         "`β·clamp(max(N̄,N̄0)/N̄0, 0.1, 10)`。**两者都是后备方案**："
                         "`--explore-f-shift`（主方案）不需要它们，也不改变 β")
    ap.add_argument("--explore-window", type=int, default=EXPLORE_WINDOW_DEFAULT,
                    help=f"`window` 模式的窗口长度（iter 数，默认 {EXPLORE_WINDOW_DEFAULT}）")
    ap.add_argument("--explore-dose-min-pct", type=float, default=EXPLORE_DOSE_MIN_PCT_DEFAULT,
                    help="**剂量的闸门**（默认 0 = 不检查）：本 iter 的 "
                         "`100·Σ|r_aux|/Σ|r_true|` 低于它就 **raise**（防止"
                         "『静默归零跑完 160 iter』）。单位是百分数，例如 `--explore-dose-min-pct 1` "
                         "= 低于 1%% 就炸")
    ap.add_argument("--explore-dose-band-pct", default="",
                    help="**剂量带护栏**（默认空 = 不检查），格式 `\"lo,hi\"`（百分数，如 `\"10,25\"`）："
                         "指标 = `100·r_aux_std / adv_std_env`，其中 **`adv_std_env` 只用 r_env"
                         "（不含 r_aux）算**（= `ppo_v3.update()` 里的 `g_env`）⇒ 落在带外就 **raise**"
                         "（打印 iter 与实测值）。为什么不用 `Σ|r_aux|/Σ|r_true|`：那个比值在"
                         "『奖励稠密、真实奖励稀疏』时天然失真（E22 的 iter0 = 360%%，但它不是过剂量）"
                         "⇒ 2026-11-26 起**弃用它当护栏**，只作诊断（`explore_dose_ratio_agg_pct`）")
    # **变体 B（2026-11-23）**：把 f(N) 从**奖励**搬到 **class_logits**（默认关 ⇒ 逐位不变）
    ap.add_argument("--logit-bonus-lambda", type=float, default=0.0,
                    help="**变体 B**：`class_logits += λ·[f(N_j) − mean_{j∈scope} f(N_j)]`，"
                         "f(x)=1/(x+ε)（复用 `--explore-eps`）、scope 复用 `--explore-scope`。"
                         "**默认 0.0 ⇒ 整块不执行、逐位不变**。与奖励版的差别：偏置直接改动作分布，"
                         "不需要压过价值差、也不被 batch 级优势归一化稀释（见 "
                         "docs/plan_logit_bonus_exploration_20261122.md）。"
                         "on-policy 硬约束：f(N) **每 iter 冻结一次**，rollout 与 update 共用同一份"
                         "（做不到就 raise，不静默退化）")
    ap.add_argument("--logit-bonus-counts-from-jsonl", default="",
                    help="可选的 N 初值来源：把该 train.jsonl 里所有 iter 的 `class_hist` 求和当 N。"
                         "不给 ⇒ ΣN=0 ⇒ f 全 0 ⇒ 中心化后偏置恒等于 0（第 0 iter 等于 λ=0）")
    ap.add_argument("--logit-bonus-f", default=LOGIT_BONUS_F_DEFAULT, choices=LOGIT_BONUS_F,
                    help="**f 的口径**（默认 `share`，2026-11-23 用户定）："
                         "`share` = `f_j = −N_j/ΣN`（**份额**；scope=all 时偏置 = λ(1/n − share_j)，"
                         "与'跑了多少步'无关 ⇒ 冷门类与热门类同量级可比，λ≈5–15 即 ±2~4 logits）；"
                         "`inv_cum` = 旧口径 `f(x)=1/(x+ε)`（按**累计**计数，跨 6 个数量级 ⇒ "
                         "偏置≈λ/N ⇒ 只有 N≲10³ 的类被抬动；保留作对照）。"
                         "见 docs/logit_bonus_exploration_result_20261122.md §4.4 / §4.5")
    ap.add_argument("--logit-bonus-one-sided", type=int, default=0, choices=(0, 1),
                    help="**单边**（默认 0 = 关）：中心化之后裁掉负的一半 `max(0, ·)` ⇒ "
                         "**只抬冷门、不压热门**。为什么需要：`share` 口径下 `HOLD`（份额 57.9%%）会拿到 "
                         "λ·(−0.54)（λ=25 ⇒ **−9 logits**）⇒ '抬冷门' 与 '猛压 HOLD' 两个机制混在一起、"
                         "结果无法归因；单边之后冷门类的正偏置**数值不变**（λ 不用改），热门类恰好是 0")
    # ── **变体 C（子集偏置，计划 §9）**：每局以概率 p 抽一个 k 类子集，该局所有决策给它们 +b ──
    ap.add_argument("--logit-bonus-subset-p", type=float, default=0.0,
                    help="**变体 C**：每局\"要不要偏置\"的概率（默认 0.0 = **整块不执行、逐位不变**；"
                         "建议实验值 0.25）。被偏置的局从 pool 里抽 k 个类、各 +b logits，**该局所有决策共用**")
    ap.add_argument("--logit-bonus-subset-k", type=int, default=2,
                    help="子集大小（默认 2；覆盖算术：1280 局 × p=0.25 × k=2 ⇒ 每类约被偏置 27 次）")
    ap.add_argument("--logit-bonus-subset-b", type=float, default=2.5,
                    help="固定偏置幅度（logits，默认 2.5 ≈ 6× odds ⇒ 是'推'不是'逼'）")
    ap.add_argument("--logit-bonus-subset-pool", default="1,5,9,17,18,19,20,21,22",
                    help="候选池（逗号分隔类号；默认 **人工先验**：4 个 L1 升级(1/5/9) + 4 超武(17/18/19/20)"
                         " + 2 基地类(21/22)）")
    ap.add_argument("--logit-bonus-subset-seat", type=int, default=-1, choices=(-1, 0, 1),
                    help="-1（默认）= 两个座位都加（对称干预）；0/1 = **只给该座位加** "
                         "⇒ 同一局里就是一个天然 A/B（偏置座位 vs 不偏置座位，对手完全相同）")
    ap.add_argument("--logit-bonus-subset-p-end", type=float, default=None,
                    help="末 iter 的 p（默认 None = 不衰减）。给了就线性插值 p→p_end ⇒ 保证末期数据干净")
    # ── **A1（目标条件探索，计划 plan_goal_conditioned_exploration_20261123.md §2）** ──────
    ap.add_argument("--goal-bias-p", type=float, default=0.0,
                    help="**A1**：每局\"设不设目标\"的概率（默认 0.0 = **整块不执行、逐位不变**；"
                         "第一轮实验值 0.5）。设了就从 `--goal-bias-pool` 里**均匀**抽一个目标 j，"
                         "该局所有决策 `class_logits += η_j·v_j/‖v_j‖`（v_j = 表里第 j 列，**含负权重**）")
    ap.add_argument("--goal-bias-seat", type=int, default=0, choices=(-1, 0, 1),
                    help="0/1 = **只给该座位**设目标（默认 0 ⇒ 同一局内天然 A/B：hp 差即因果效应）；"
                         "-1 = **两个座位都用同一个目标**（对称干预：一局只抽一次 ⇒ 两座位目标相同；"
                         "此时 hp 差无因果含义，判据改用双方基地血之和）")
    ap.add_argument("--goal-bias-table", default="",
                    help="B 矩阵表（JSON）：`{目标: {\"weights\": {类号: 权重}, \"eta\": η}}`；"
                         "A1 的手工版在 `code/test_match/goal_bias_table_a1.json`（24 类 × 13 目标）")
    ap.add_argument("--goal-bias-pool", default="5,9,8",
                    help="目标池（逗号分隔，**均匀抽**；默认第一轮 `5,9,8` = QUICK / MORTAR / SNIPER，"
                         "按解锁链先 L1 父类再 SNIPER）。池里每个类号都必须在表里有列；"
                         "此外可写 **`CTRL`**（伪目标：只加 HOLD/DOWN/闪电、**没有目标项/父类项**）"
                         "⇒ 之后 `Δ(真目标) − Δ(CTRL)` 才是目标类本身的效应")
    ap.add_argument("--goal-bias-ctrl-eta", type=float, default=GOAL_CTRL_ETA_DEFAULT,
                    help=f"**CTRL 伪目标**的 η（默认 {GOAL_CTRL_ETA_DEFAULT}，与 L1 目标同 η ⇒ 三项幅值可比）。"
                         f"CTRL 的权重固定为 {dict(GOAL_CTRL_WEIGHTS)}（HOLD↑ / DOWN↓ / 闪电↓），"
                         f"**不含目标项/父类项**")
    # ── **A1 的两个退火**（计划 §8.6②；默认全关 ⇒ 逐位不变）─────────────────────────────
    ap.add_argument("--goal-bias-c0", type=float, default=GOAL_BIAS_C0_DEFAULT,
                    help="**p 退火**的\"不设目标\"选项初始权重 C0（默认 0 = **不启用**）。"
                         ">0 ⇒ 每 iter 现算 `p_eff(t) = Σ_j w_j/(Σ_j w_j + C(t))`，"
                         "`w_j = 1/(N_j+eps)`（N_j = 累计抽到 j 的局数，eps 复用 `--explore-eps`）、"
                         "`C(t) = C0·grow^(t/(T-1))` ⇒ **计数涨 + C 涨 ⇒ p_eff 自动降到 0，不需要排程**。"
                         "⚠️ 启用后 **`--goal-bias-p` 被忽略**")
    ap.add_argument("--goal-bias-c-grow", type=float, default=GOAL_BIAS_C_GROW_DEFAULT,
                    help=f"C 从 C0 涨到 grow·C0（默认 {GOAL_BIAS_C_GROW_DEFAULT}；必须 ≥1）。"
                         "它是\"结构性不可用目标\"的保险丝：那种目标 N_j 永远小 ⇒ 只靠计数的话 "
                         "Σf 不落、p 永不衰减（计划 §8.6 的失效情形）")
    ap.add_argument("--goal-bias-eta-end", type=float, default=GOAL_BIAS_ETA_END_DEFAULT,
                    help="**η 的退火（时间排程，不是计数）**：末 iter 保留比例 r，"
                         "`η_eff(t) = η_table·[(1−r)(1−t/(T−1)) + r]`（默认 1.0 = **不退火**；"
                         "例 0.2 ⇒ 末期保留 20%%）。"
                         "⚠️ 禁止用 f(N_j) 缩放 η —— 那正是 `inv_cum`（1 个 iter 塌 22× 并反向）")
    ap.add_argument("--goal-bias-avail-weight", type=float, default=GOAL_BIAS_AVAIL_WEIGHT_DEFAULT,
                    help=f"γ（默认 {GOAL_BIAS_AVAIL_WEIGHT_DEFAULT} = 关）：>0 时 "
                         "`w_j ← w_j·(可用率_j)^γ`，可用率 = 上一 iter 的"
                         "\"抽到 j 且 j 可用的次数 / 抽到 j 的次数\"（按 iter 统计、用**上一 iter**的值"
                         "以免抖动）。⚠️ γ=1 时可用率 0.14%% 的目标（如 SNIPER）会被压到 ~0 "
                         "⇒ 想保留它就用 γ≤0.5")
    # ── **覆盖驱动门控**（2026-11-25 用户提的改进；只决定"p 从哪个 iter 开始降"）────────────
    ap.add_argument("--goal-bias-min-count", type=int, default=GOAL_BIAS_MIN_COUNT_DEFAULT,
                    help="**覆盖驱动门控** K（默认 0 = **不启用**；>0 需要 `--goal-bias-c0 > 0`）。"
                         "`N_j` = 目标 j **被抽中并加了偏置的累计局数**（= `goal_bias_n_draw`）"
                         "⇒ `min_{j∈pool} N_j < K` 时 **p_eff 冻结在 p_high（不衰减）**；"
                         "达标后从该 iter 起把曲线压进剩下的窗口（起点仍是 p_high、末期 = p_end）。"
                         "动机：p 的自动衰减由池子里**最冷门**的目标决定，若它还没抽够 p 就掉光了，"
                         "『每类 n 够大』在最需要的那一类上不成立 ⇒ 因果 Δ 的样本量不够")
    ap.add_argument("--goal-bias-gate-fallback-frac", type=float,
                    default=GOAL_BIAS_GATE_FALLBACK_FRAC_DEFAULT,
                    help=f"**门控的安全阀**（默认 {GOAL_BIAS_GATE_FALLBACK_FRAC_DEFAULT}）：即使永远"
                         "没达标，到 `round(frac·(T−1))` 也**强制开始退火**，并在日志里明确打印"
                         "『门控未达标，按 fallback 强制退火』。`0` = 不要安全阀（条件永不满足 ⇒ "
                         "整个 run 都不退火）；`1` = 等价于关掉门控")
    ap.add_argument("--goal-bias-gate-eta", type=int, default=1, choices=(0, 1),
                    help="**η 是否也跟门控**（默认 1 = 跟；只在 `--goal-bias-min-count > 0` 时有意义）。"
                         "1 ⇒ 门控关闭期 `η_eff/η_table ≡ 1.0`（**完全不退火**），放行后从 1.0 线性降到 "
                         "`--goal-bias-eta-end`，窗口 = `T−1−t_open`（与 p 的 anchor 同一套语义）；"
                         "0 ⇒ 旧行为（η 从 t=0 就按时间排程降）—— 给『η 跟不跟门控』的单变量对照用。"
                         "`K=0` 时本开关无效（没有门控可跟）⇒ 走老路、逐位不变")
    ap.add_argument("--goal-bias-anneal-shape", default="linear", choices=("linear", "gauss"),
                    help="**η 退火的形状**（默认 `linear` ⇒ 逐位不变）。`gauss` = "
                         "`η_eff/η_table = r + (1−r)·exp(−(tis/M_t)²)`，`tis = t − t_open`、`r` = "
                         "`--goal-bias-eta-end` ⇒ **练够之前几乎不动、之后快速撤**（与奖励侧的 gauss 自洽）")
    ap.add_argument("--goal-bias-anneal-M2", type=float, default=None, dest="goal_bias_anneal_M2",
                    help="`gauss` 的时间尺度 **`M2`（量纲 = iter；默认 = 用 `(T−1−t_open)/4`）**："
                         "`t−t_open = M2` ⇒ `η = r+0.368(1−r)`。**管「时机」（多少 iter 后开始撤拐杖）**。"
                         "⚠️ 不要与 `--explore-f-M1`（量纲 = **次数**、管「谁该被奖励」）混用")
    ap.add_argument("--goal-bias-anneal-M", type=float, default=None, dest="goal_bias_anneal_M_old",
                    help="**旧名（别名）** = `--goal-bias-anneal-M2`（保留向后兼容）")
    # ── **count 模式的退火**（2026-11-27 v3 计划 `docs/plan_ni_bound_annealing_20261127.md`）──
    ap.add_argument("--anneal-mode", default="time", choices=("time", "count"),
                    help="**退火的度量**（默认 `time` ⇒ 逐位不变）。`count` = 按**每类的 `N_i`** 退火："
                         "抽签分布 `w_i=exp(−(N_i/Mp)²)`、`w_none=c`、`P(i)=w_i/(c+Σw)`、`P(none)=c/(c+Σw)`；"
                         "偏置幅度 `η_i=η_table_i·[r+(1−r)exp(−(N_i/Mη)²)]`（**每类各自**）。"
                         "⇒ 退火**自动长出来**（所有类练够 ⇒ `P(none)→1`），**与 T 解耦**（T 只决定何时停）。"
                         "⚠️ 与历史臂**不可横比**（必须新起基线）")
    ap.add_argument("--anneal-Mp", type=float, default=150.0,
                    help="count 模式：**被抽为目标**的软阈值 `Mp`（单位 = 次数；`N=Mp` ⇒ `w=1/e`；默认 150）")
    ap.add_argument("--anneal-Meta", "--anneal-Mη", type=float, default=150.0, dest="anneal_M_eta",
                    help="count 模式：**偏置幅度**的软阈值 `Mη`（单位 = 次数；`N=Mη` ⇒ `η=r+0.368(1−r)`；默认 150）")
    ap.add_argument("--anneal-none-weight", type=float, default=3.0,
                    help="count 模式：**none 的固定权 `c`**（默认 3.0 ⇒ pool=3 时初始 `P(none)=0.5`）。"
                         "⚠️ 这是 none 的权重，**不是**旧的 `goal_bias_c`（那个是偏置幅度 C0）")
    ap.add_argument("--anneal-residual", type=float, default=0.0,
                    help="count 模式：η 的**末期残留比例** `r`（默认 **0** ⇒ 练够后偏置完全撤掉）。"
                         "time 模式不看它（沿用 `--goal-bias-eta-end`）")
    ap.add_argument("--anneal-progress", default="hits", choices=("hits", "hits_or_draws"),
                    help="count 模式的 `N_i` 口径（**默认 `hits` = 用户的设计**：只算**真正执行**的次数，"
                         "失败/仅被点名**不计**）。`hits_or_draws`（**可选、非用户设计、由 agent 加的**）= "
                         "`max(hits, draws×p̄)` ⇒ 让结构上不可达的类也能退火、避免 run 收不了尾；"
                         "⚠️ 它会把\"放不出来\"当成\"练过了\"掩盖掉（用户明确要求**不退火是对的**，"
                         "不可达应表现为 `P(none)` 卡在某个平台这个**可观测信号**）")
    # ── ⭐ **coin shaping**（2026-11-27：奖励"攒钱"而不是"花钱的动作"）──────────────────
    ap.add_argument("--coin-shape-beta", type=float, default=0.0,
                    help="**coin shaping 的幅度**（默认 **0 = 关** ⇒ 逐位不变）："
                         "`r_shape(t) = β_c · min(1, coins_t/target) · 1[场上至少一座 L1+ 塔]`，"
                         "**逐决策稠密**加进 reward（与 r_aux 同一注入点）。"
                         "语义 = \"**在有塔的前提下把钱攒到 target**\"。"
                         "⚠️ 与 `--explore-beta`（动作稀有度奖励）**互斥使用**")
    ap.add_argument("--coin-shape-target", type=float, default=200.0,
                    help="coin shaping 的 saturating 目标（默认 200 = L2 门票）：`coins ≥ target ⇒ 满额 β_c`")
    ap.add_argument("--coin-shape-min-level", type=int, default=1,
                    help="\"至少一座 L1+ 塔\"的门槛（默认 1；实现 = 自己的**非 BASIC**塔数 ≥ 1）")
    # **M17**：永久 mask 掉某些类（**动作空间仍是 24 维** ⇒ 可从 m5_long/iter0200 resume）
    ap.add_argument("--ban-classes", default="",
                    help="逗号分隔的类号，**永不进入可用集**（如 `17` 禁闪电、`16` 禁拆塔）。"
                         "空 = 默认，逐位不变。⚠️ 动作空间不变（24 槽位）、ckpt 全兼容；不许 ban HOLD(23)")
    # **B（2026-11-21）**：升级跳转直方图（只读统计）。默认开 —— 因为 24 类空间没有
    # `BASIC→PRODUCER` 的独立通道（被并进类 13），只看 class_hist 分不清一级/二级。
    ap.add_argument("--no-upg-hist", action="store_true",
                    help="不记 `upg_trans_hist / upg_l1 / upg_l2 / upg_producer_root`"
                         "（默认记：只统计、不改训练行为、不动动作空间）")
    args = ap.parse_args(argv)
    if args.train_scope == "quiet-only" and (not args.resume or args.critic != "vsep"):
        ap.error("--train-scope quiet-only requires --resume and --critic vsep")

    # ── **两个 M 的旧名/新名归一**（2026-11-26 用户要求改名避免歧义）────────────────
    #   `--explore-f-M1`  量纲 = **次数**（`N`）  ⇒ 管"形状"（谁该被奖励）
    #   `--goal-bias-anneal-M2` 量纲 = **iter**  ⇒ 管"时机"（何时撤拐杖）
    #   旧名（`--explore-f-M` / `--goal-bias-anneal-M`）**保留为别名**；两者同时给且不等 ⇒ 报错。
    def _resolve_alias(new_v: Any, old_v: Any, default: float, new_name: str,
                       old_name: str) -> float:
        if new_v is not None and old_v is not None and abs(float(new_v) - float(old_v)) > 1e-12:
            raise SystemExit(f"❌ `{new_name}={new_v}` 与旧名 `{old_name}={old_v}` 同时给出且**值不同**"
                             f"⇒ 拒绝（防止静默取错）。只给一个，或让两者相等。")
        v = new_v if new_v is not None else old_v
        return float(default) if v is None else float(v)

    args.explore_f_M = _resolve_alias(args.explore_f_M1, args.explore_f_M_old,
                                      EXPLORE_F_M_DEFAULT, "--explore-f-M1", "--explore-f-M")
    args.goal_bias_anneal_M = _resolve_alias(args.goal_bias_anneal_M2,
                                             args.goal_bias_anneal_M_old, 0.0,
                                             "--goal-bias-anneal-M2", "--goal-bias-anneal-M")

    # First counterfactual PPO pass is deliberately isolated from other reward
    # shaping so the H16 advantage remains in the same raw units as GAE.
    args.cf_adv_mode = str(args.cf_adv_mode).lower()
    if int(args.update_decisions_per_iter) < 0 or int(args.update_decisions_per_iter) % 2:
        raise SystemExit("--update-decisions-per-iter must be zero or a positive even integer")
    if int(args.update_decisions_per_iter) and args.cf_adv_mode != "off":
        raise SystemExit("--update-decisions-per-iter supports ordinary PPO only; "
                         "--cf-adv-mode has separate subset weighting")
    if int(args.update_decisions_per_iter) and bool(args.collect_only):
        raise SystemExit("--update-decisions-per-iter requires PPO update and cannot be used with --collect-only")
    if args.cf_adv_mode != "off":
        _bad_cf = []
        if str(args.arch) != "small": _bad_cf.append("--arch small")
        if str(args.critic) != "vsep": _bad_cf.append("--critic vsep")
        if abs(float(args.gamma) - 0.99) > 1e-12: _bad_cf.append("--gamma 0.99")
        if abs(float(args.gae_lam) - 1.0) > 1e-12: _bad_cf.append("--gae-lam 1")
        if abs(float(args.aux_lambda)) > 1e-12: _bad_cf.append("--aux-lambda 0")
        if int(args.ret_norm) != 0: _bad_cf.append("--ret-norm 0")
        _active_shape = []
        if float(args.explore_beta) != 0.0 or args.explore_beta_end is not None:
            _active_shape.append("explore-beta")
        if float(args.coin_shape_beta) != 0.0: _active_shape.append("coin-shape-beta")
        if float(args.logit_bonus_lambda) != 0.0 or float(args.logit_bonus_subset_p) != 0.0:
            _active_shape.append("logit-bonus")
        if float(args.goal_bias_p) != 0.0: _active_shape.append("goal-bias-p")
        if _active_shape:
            _bad_cf.append("no active shaping (" + ", ".join(_active_shape) + ")")
        if _bad_cf:
            raise SystemExit("--cf-adv-mode requires " + ", ".join(_bad_cf))
    # Resident workers inherit this at spawn time. Keep off as the default so
    # legacy collection and collect-only behavior remain unchanged.
    os.environ["AZAI_PPO_CF_ADV_MODE"] = args.cf_adv_mode
    if args.cf_adv_mode != "off":
        # The candidate experiment uses the unmodified downgrade action set;
        # an inherited ban would change the action policy and reward units.
        os.environ["AZAI_PPO_V3_BAN_DOWNGRADE_BUILDING"] = "0"

    # `--no-upg-hist` ⇒ 写 env（worker 由 spawn 继承，必须在建池之前设）
    os.environ[C.UPG_HIST_ENV] = "0" if bool(args.no_upg_hist) else "1"
    # ⭐ 2026-11-27 **coin shaping**（奖励"攒钱"而不是"花钱的动作"）：
    #   `r_shape(t) = β_c · min(1, coins_t/target) · 1[场上至少一座 L1+ 塔]`，**逐决策稠密**。
    #   同样必须**在建池之前**写 env（worker 由 spawn 继承）。`β_c=0` ⇒ worker 侧整块不执行。
    os.environ[C.COIN_SHAPE_ENV] = str(float(args.coin_shape_beta))
    os.environ[C.COIN_SHAPE_TARGET_ENV] = str(float(args.coin_shape_target))
    os.environ[C.COIN_SHAPE_MINLVL_ENV] = str(int(args.coin_shape_min_level))

    # **M14 的前置闸门**：`--gae-lam <1` 配 `--critic none` 是"没有梯度信号来源"的组合 ⇒ 直接退出，
    # 绝不静默退回 λ=1（那会让整组消融悄悄变成同一条臂）。
    try:
        check_critic_lam(str(args.critic), float(args.gae_lam), bool(int(args.ret_norm)),
                         bool(int(args.vf_detach)))
    except ValueError as exc:
        print(f"[train] ❌ 参数非法：{exc}", file=sys.stderr, flush=True)
        return 2

    # **M17**：`--ban-classes` ⇒ 写进 `AZAI_PPO_V3_BAN_CLASSES`（worker 由 spawn 继承 ⇒ 与主进程同口径）。
    # 必须在**建 policy / 建池之前**设；空串 ⇒ 清掉（不影响别人设过的值？—— 显式清，保证"默认逐位不变"）。
    if str(args.ban_classes).strip():
        try:
            os.environ[BAN_ENV] = str(args.ban_classes).strip()
            _ban = banned_classes()                      # 立刻校验一次（越界/ban HOLD ⇒ 这里就炸）
        except ValueError as exc:
            print(f"[train] ❌ --ban-classes 非法：{exc}", file=sys.stderr, flush=True)
            return 2
        print(f"[train] **M17 ban_classes = {sorted(_ban)}**（永不进入可用集；动作空间仍是 "
              f"{NUM_CLASSES} 维）", flush=True)
    else:
        os.environ.pop(BAN_ENV, None)

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "train.jsonl"
    # 采样阶段的实时进度旁路文件（看板读它显示"本轮采样 12/32 局"；写失败不影响训练）
    _live_path = out_dir / "live.json"
    C.live_progress.clear(_live_path)      # 上一轮残留的先清掉，免得看板显示旧进度
    device, dev_name = resolve_device(args.device)
    torch.set_num_threads(int(args.threads))         # 训练进程多线程（P4）；rollout worker 自己设 1
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    # ① 策略（`--arch bb`：热启大骨干 + 新头；`--arch small`：**从零训的小 CNN**，零 BN）
    if args.resume:
        try:
            policy, resume_meta = load_ckpt(args.resume, device=str(device),
                                            head_mlp=int(args.head_mlp),
                                            critic=str(args.critic))
        except ValueError as exc:      # 例：head_mlp 64 的 ckpt 配 `--head-mlp 0`（拒绝静默丢支路）
            print(f"[train] ❌ 读 ckpt 失败：{exc}", file=sys.stderr, flush=True)
            return 2
        _cg = resume_meta.get("gamma")
        print(f"[train] 续训 {args.resume}（iter {resume_meta.get('iter')}，"
              f"arch {resume_meta.get('arch')}，scope {resume_meta.get('train_scope')}，"
              f"λ {resume_meta.get('aux_lambda')}，ckpt γ {_cg}，"
              f"ckpt board {resume_meta.get('board_dtype')}，"
              f"critic {resume_meta.get('critic_ckpt')}→{resume_meta.get('critic')}，"
              f"head_mlp {resume_meta.get('head_mlp_ckpt')}→{resume_meta.get('head_mlp')}）", flush=True)
        if resume_meta.get("critic_upgraded"):
            # **M14**：none ⇒ vsmall。策略头/骨干一字不动，只加一条旁路 ⇒ ratio@epoch0 仍是 1
            print(f"[train] critic_upgraded=True（value head 是新加的、只读 `x` 不出 logits ⇒ "
                  f"策略行为**逐位不变**；V 从头学）", flush=True)
        if resume_meta.get("head_mlp_upgraded"):
            # **M9**：0 ⇒ 64 的原地升级。线性头是从 ckpt 原样读回的（没重新初始化），残差支路全零
            # ⇒ 升级后的 logits 与升级前逐位相同 ⇒ ratio@epoch0 仍是 1（不引入任何分布漂移）。
            print(f"[train] head_mlp_upgraded=True（线性头 W_lin/b_lin 从 ckpt 原样加载、**未重新初始化**；"
                  f"残差支路 W1/b1 随机 + W2/b2 **零初始化** ⇒ 升级前后 logits 逐位相同；"
                  f"参数 {resume_meta.get('n_params')}）", flush=True)
        if _cg is not None and abs(float(_cg) - float(args.gamma)) > 1e-12:
            # 预期会发生：M4 消融就是"同一 ckpt、不同 γ"。只提示，不覆盖 CLI（CLI 优先）。
            print(f"[train] ⚠️ ckpt 里 γ={_cg} 与本次 --gamma={args.gamma} 不同 ⇒ "
                  f"按 CLI 用 {args.gamma}（消融时应如此；续训同一臂时应保持一致）", flush=True)
    else:
        policy = Policy(ckpt_path=args.ckpt, warm_start=True, head_stats=True,
                        seed=int(args.seed), device=str(device), arch=str(args.arch),
                        small_ch=args.small_ch, small_conv=args.small_conv,
                        small_dropout=args.small_dropout, head_mlp=int(args.head_mlp),
                        critic=str(args.critic), value_ch=args.vch, value_conv=args.vconv,
                        hybrid_m=args.hybrid_m, hybrid_rope=args.hybrid_rope)
        resume_meta = {}
    if args.train_scope is None:
        args.train_scope = "quiet-only" if resume_meta.get("train_scope") == "quiet-only" else "head"
    if args.train_scope == "quiet-only":
        if policy.arch != "small" or not (args.quiet_future or policy.quiet_future):
            ap.error("quiet-only requires a small checkpoint and --quiet-future or an existing quiet branch")
    if args.quiet_future and not policy.quiet_future:
        policy.enable_quiet_future(variant=args.quiet_future_variant or "plain")
    if args.quiet_future_variant and not policy.quiet_future:
        ap.error("--quiet-future-variant requires --quiet-future or a quiet-future checkpoint")
    if policy.quiet_future:
        variant = policy.quiet_future_branch.variant
        if args.quiet_future_variant and args.quiet_future_variant != variant:
            ap.error(f"checkpoint uses --quiet-future-variant {variant}")
        if args.cf_adv_mode != "off":
            ap.error("--quiet-future uses standard PPO advantages")
        policy.board_dtype = str(args.board_dtype)
        print(f"[train] quiet_future=1 variant={variant} H=16 full board/stats FP16", flush=True)
    if args.minibatch is None:
        args.minibatch = 128 if policy.arch == "hybrid" or policy.quiet_future else 2048
    # ── **探索/偏置状态**（审计 Y5）：老 ckpt 没有这个键 ⇒ 默认**拒绝**续训（避免剂量爆表）──
    _resume_explore_state = (resume_meta.get("explore_state") if resume_meta else None)
    if args.resume and not _resume_explore_state:
        _msg = (f"⚠️ `--resume {args.resume}` 里**没有 `explore_state`**"
                f"（老 ckpt / 或那次训练没开探索）⇒ 计数、门控、退火进度**都无法接上**："
                f"`ExploreCounter.counts` 会从 0 开始 ⇒ `f=1/ε` ⇒ **r_aux 爆表**（剂量回到 iter0 量级）、"
                f"goal-bias 的 `w_j` 退化、`t_open` 丢失。")
        if not int(getattr(args, "resume_allow_missing_explore_state", 0)):
            print("[train] ❌ " + _msg + "\n[train] 要么用**带 explore_state 的 ckpt**（本次改动之后存的），"
                  f"要么显式加 `--resume-allow-missing-explore-state 1` 承担爆表风险。",
                  file=sys.stderr, flush=True)
            return 3
        print("[train] ⚠️ " + _msg + "  **已按 `--resume-allow-missing-explore-state 1` 继续**"
              "（剂量会从 iter0 量级重来，别把它当连续训练）", flush=True)
    elif args.resume:
        print(f"[train] ✅ 找到 `explore_state`（iters_done={_resume_explore_state.get('iters_done')}、"
              f"t_open1={_resume_explore_state.get('t_open1')}、"
              f"f={_resume_explore_state.get('f_mode')}、"
              f"β_loop={_resume_explore_state.get('beta_loop_mode')}）", flush=True)
    torch.set_num_threads(int(args.threads))         # Policy 构造里可能改过
    scope_info = configure_train_scope(policy, str(args.train_scope))
    policy.to(device)
    policy.device = device
    from my_ai.az_intent.ppo_v3_arch import count_bn
    print(f"[train] device={dev_name}；threads={torch.get_num_threads()}；"
          f"POS_SOURCE={pos_source()}；scope={scope_info}；"
          f"params={policy.param_counts()}；BN 模块数={count_bn(policy)}；"
          f"head_mlp={int(getattr(policy, 'head_mlp', 0) or 0)}；"
          f"critic={policy.critic}；gae_lam={float(args.gae_lam)}；"
          f"vf_coef={float(args.vf_coef)}；clip_vloss={float(args.clip_vloss)}；"
          f"ret_norm={int(args.ret_norm)}；vf_detach={int(args.vf_detach)}；"
          f"update_decisions_per_iter={int(args.update_decisions_per_iter)}", flush=True)

    # ② 类头热启动（D-M2-5）+ **热启动前后对照**（同 seed，各 `--warm-probe` 局）
    #    ③ 常驻 worker 池（D-M2-3）：**worker 永远 CPU**（单线程采样，GPU 留给 update）
    spec = C.policy_spec(policy, ckpt_path=args.ckpt)
    spec["device"] = "cpu"
    warm_info: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    row_dir = (str(Path(args.row_out_dir)) if args.row_out_dir else None)
    if row_dir and str(args.buffer_mode) == "prealloc":
        # 预分配路径的行**从不离开 worker**（写进共享内存后立刻释放）⇒ 落盘没有意义
        print("[train] ⚠️ --row-out-dir 只对 --buffer-mode copy 有效（prealloc 的行不落盘）⇒ 忽略",
              file=sys.stderr, flush=True)
        row_dir = None
    pool = C.ResidentPool(spec, {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                          workers=int(args.workers), aux_lam=float(args.aux_lambda),
                          device="cpu", out_dir=row_dir)
    warm_info, probe = _warm_start_and_probe(args, policy, pool, spec)
    # 固定探针集（`--make-probe` 生成一次；缺失就跳过，不阻塞训练）
    probe_set = None
    probe_path = Path(str(getattr(args, "probe_npz", "") or ""))
    if args.probe_npz and (policy.arch == "hybrid" or policy.quiet_future):
        print("[train] 跳过缺少额外观测的旧版固定探针", flush=True)
    elif args.probe_npz:
        try:
            from my_ai.az_intent.ppo_v3_probe import load_probe, make_probe

            if not probe_path.exists():
                make_probe(probe_path)
            probe_set = load_probe(probe_path)
            print(f"[train] 探针集 {probe_path}：{int(probe_set['board'].shape[0])} 个固定 dp"
                  f"（每 iter 都报 HOLD/闪电 的条件概率）", flush=True)
        except Exception as exc:                      # noqa: BLE001 —— 探针失败不影响训练
            print(f"[train] ⚠️ 探针集不可用（{type(exc).__name__}: {exc}）⇒ 跳过 probe 读数",
                  file=sys.stderr, flush=True)
    trainer = PPOTrainer(policy, lr_head=float(args.lr_head), max_grad_norm=float(args.max_grad_norm),
                         device=str(device), seed=int(args.seed) + 1)
    # **M53**：计数式探索奖励的计数器（β==0 ⇒ **不建**：默认路径连一个 24 维向量都不分配）
    if int(args.explore_beta_gate_min_count) > 0 and float(args.explore_beta) <= 0.0:
        raise SystemExit(f"--explore-beta-gate-min-count={int(args.explore_beta_gate_min_count)} "
                         f"但 `--explore-beta 0`：低频奖励没开 ⇒ 没有 β 可门控")
    # `β_end = 0` 只有**门控线性路径**能做到（老路径是几何插值 ⇒ 除零）⇒ 提前拒绝，别在循环里炸
    if (args.explore_beta_end is not None and float(args.explore_beta_end) == 0.0
            and not (int(args.explore_beta_gate_min_count) > 0
                     and bool(int(args.explore_beta_gate_eta_scale)))):
        raise SystemExit("--explore-beta-end 0 只能配合门控线性路径："
                         "`--explore-beta-gate-min-count >0` + `--explore-beta-gate-eta-scale 1`"
                         "（老的几何插值到 0 会除零）")
    # **ε 分家**（`--explore-beta-eps`，默认 None ⇒ 沿用 `--explore-eps`，旧行为逐位不变）
    _ex_eps = explore_beta_eps_used(args.explore_eps, args.explore_beta_eps)
    # `f` 的口径（2026-11-26）：`--explore-f-shift K`（主方案，默认 0 ⇒ 逐位不变） +
    #   `--explore-dose-mode`（cum 默认；window/adapt 是后备）
    _ex_f_shift = int(args.explore_f_shift)
    if _ex_f_shift < 0:
        raise SystemExit(f"--explore-f-shift 必须 ≥ 0（收到 {_ex_f_shift}）")
    _ex_dose_mode = str(args.explore_dose_mode)
    _ex_window = int(args.explore_window)
    if _ex_window < 1:
        raise SystemExit(f"--explore-window 必须 ≥ 1（收到 {_ex_window}）")
    if float(args.explore_dose_min_pct) < 0.0:
        raise SystemExit(f"--explore-dose-min-pct 必须 ≥ 0（收到 {args.explore_dose_min_pct}）")
    #: 剂量读数的 jsonl 键（默认参数下是 `{}` ⇒ **键集合不变**）
    _ex_dose_keys = explore_dose_keys(_ex_dose_mode, _ex_window,
                                      float(args.explore_dose_min_pct), _ex_f_shift)
    _ex_dose_log = bool(_ex_dose_keys)
    explore_counter = (ExploreCounter(len(policy.macro_classes), fname=str(args.explore_f),
                                      eps=_ex_eps, scope=str(args.explore_scope),
                                      mode=_ex_dose_mode, window=_ex_window,
                                      f_shift=_ex_f_shift, f_m=float(args.explore_f_M),
                                      r_aux_mode=str(args.explore_r_aux))
                       if float(args.explore_beta) > 0.0 else None)
    if explore_counter is not None:
        eps = _ex_eps
        print(f"[train] **M53 计数式探索奖励 β={float(args.explore_beta):g} ε={eps:g} "
              f"scope={args.explore_scope}**（f(x)=1/(x+ε)，f(0)={1.0 / eps:.2f}："
              f"r_aux = β·[f(N_i) − mean_{{j∈{args.explore_scope}}} f(N_j)]，"
              f"N_i 是**跨 worker/跨 iter** 的全局累计选择次数；"
              f"对照：不加就是 `--explore-beta 0`）", flush=True)
        if str(args.explore_f) != "inv":     # `share` / `gauss` 的说明（默认 inv ⇒ 一个字都不打）
            if str(args.explore_f) == "share":
                print("[train]   **`--explore-f share`**：`f_i = −N_i/ΣN` ⇒ "
                      "`r_aux = β·(mean_j s_j − s_i) ∈ [−β, +β]` ⇒ **与 N 的量级无关**"
                      "（β 直接就是剂量旋钮；不需要 ε）；`N` = 该类累计执行次数", flush=True)
            else:
                print(f"[train]   **`--explore-f gauss --explore-f-M1 {float(args.explore_f_M):g}`**"
                      f"（量纲 = **次数**，管「形状」）："
                      f"`f_i = exp(−(N_i/M1)²)` ⇒ `N_i ≪ M1` 时 `f≈1`（力度不变）、`N_i = M1` 时 "
                      f"`f=1/e≈0.368`、`N_i ≫ M1` 时快速到 0 ⇒ **有界 (0,1] + 显式软阈值**"
                      f"（`M1` 要按**类 5/9 的累计量级**选，别按 HOLD 选）", flush=True)
        if _ex_f_shift != 0:          # 主方案（K=0 ⇒ 这段一个字都不打）
            print(f"[train]   **`--explore-f-shift K={_ex_f_shift}`**：`f(N)=1/(max(0,N−K)+ε)` ⇒ "
                  f"`N ≤ K` 时 `f≡1/ε={1.0 / eps:.2f}`（恒定最大 ⇒ **阈值前力度不变、剂量不塌**），"
                  f"`N > K` 才开始 `1/(N−K)` 衰减（**练够了自然退火**）；"
                  f"`N` = 该类**累计执行次数**（与门控同一口径）。参考：E21 末 iter 的类 8 只有 4 次",
                  flush=True)
        if _ex_dose_mode != EXPLORE_DOSE_MODE_DEFAULT:
            _dtxt = {"window": f"**window**：`N` = 最近 **{_ex_window}** 个 iter 的逐类频次之和 "
                               f"⇒ `Δf` 与训练跑了多久无关（剂量由 W 决定，不随 N 塌）",
                     "adapt": "**adapt**：保持累计 `f=1/(N+ε)`，把 β 补偿成 "
                              "`β·clamp(max(N̄,N̄0)/N̄0, 0.1, 10)`（`N̄0` = iter0 结束时的 `N̄`）"
                              "⇒ 前 ~10 个 iter 剂量恒定，之后仍会塌（钳位上限 10×）"}[_ex_dose_mode]
            print(f"[train]   剂量口径 `--explore-dose-mode {_ex_dose_mode}`：{_dtxt}", flush=True)
        if float(args.explore_dose_min_pct) > 0.0:
            print(f"[train]   **剂量闸门**：`100·Σ|r_aux|/Σ|r_true| < "
                  f"{float(args.explore_dose_min_pct):g}%` ⇒ **当场 raise**（不静默跑完）", flush=True)
        if str(args.explore_dose_band_pct).strip():
            _ble, _bhi = parse_dose_band(args.explore_dose_band_pct)
            print(f"[train]   **剂量带护栏**：`100·r_aux_std/adv_std_env` ∈ "
                  f"[**{_ble:g}%**, **{_bhi:g}%**]，带外当场 raise（`adv_std_env` = 只用 r_env 算的 adv std）",
                  flush=True)
        if args.explore_beta_eps is not None and abs(_ex_eps - float(args.explore_eps)) > 1e-12:
            print(f"[train]   ⚠️ **ε 分家**：奖励的 f 用 ε=**{_ex_eps:g}**"
                  f"（`--explore-beta-eps`），goal-bias 的 `w_j` 仍用 ε=**{float(args.explore_eps):g}**"
                  f"（`--explore-eps`）—— 两者差 {float(args.explore_eps) / _ex_eps:.0f}×", flush=True)
        # ⚠️ 这张几何衰减表**只在老路径**下打：`--explore-beta-end 0` 是合法的，但只配合
        #    门控线性路径（K2>0 + eta-scale 1）；`explore_beta_at()` 遇到 β_end=0 会 raise
        #    （几何插值到 0 除零）⇒ 不守卫的话，E20 的正式命令会在**打印阶段**直接崩
        #    （2026-11-25 实测：exit 1、10 s，训练一次都没开始）。门控线性路径的排程
        #    由下面「M53 覆盖门控」那段打印（含末端值）。
        _gated_linear = (int(args.explore_beta_gate_min_count) > 0
                         and bool(int(args.explore_beta_gate_eta_scale)))
        if args.explore_beta_end is not None and not _gated_linear:
            _T = int(args.iters)
            _b0, _be = float(args.explore_beta), float(args.explore_beta_end)
            # 端点 + 1/4 点 + 中点，一眼能看出"末期是不是真的关掉了"
            print("[train] **M53 时间衰减**：β(t) = %g·(%g/%g)^(t/%d) ⇒ "
                  "t=0 %g / t=%d %g / t=%d %g / t=%d %g"
                  % (_b0, _be, _b0, max(_T - 1, 1),
                     explore_beta_at(_b0, _be, 0, _T), _T // 4,
                     explore_beta_at(_b0, _be, _T // 4, _T), _T // 2,
                     explore_beta_at(_b0, _be, _T // 2, _T), _T - 1,
                     explore_beta_at(_b0, _be, _T - 1, _T)), flush=True)
            if _be < _b0:
                _tau = (_T - 1) * math.log(2.0) / math.log(_b0 / _be)
                print(f"[train]   等效半衰期 τ = {_tau:.1f} iter"
                      f"（= β0·0.5^(t/τ)；β=0 时整块代码本来就不执行 ⇒ 默认路径逐位不变）",
                      flush=True)
    # ── **M53 的覆盖门控**（K2>0 才有；`--explore-beta-gate-eta-scale 0` ⇒ 门控只算不生效）──
    _ex_gate_k = int(args.explore_beta_gate_min_count)
    _ex_gate_on = bool(_ex_gate_k > 0 and explore_counter is not None)
    _ex_focus: tuple[int, ...] = ()
    if _ex_gate_on:
        if not bool(int(args.explore_beta_gate_eta_scale)):
            print(f"[train] ⚠️ `--explore-beta-gate-min-count {_ex_gate_k}` 但 "
                  f"`--explore-beta-gate-eta-scale 0` ⇒ **β 不跟门控**（老行为：从 t=0 就按 "
                  f"`--explore-beta-end` 几何降）；门控值仍会逐 iter 记进 jsonl 供对照", flush=True)
        _ex_focus = parse_focus_classes(args.explore_focus_classes, policy.macro_classes)
        _focus_txt = ("**全部 %d 类**（空默认 ⇒ 只要有一类结构性不可达就永不达标）"
                      % len(policy.macro_classes) if not _ex_focus
                      else f"{list(args.explore_focus_classes.split(','))}")
        print(f"[train] **M53 覆盖门控：K2={_ex_gate_k}**（`min_j N_j` = 关注集合里该类"
              f"**被执行**的累计次数，与 goal-bias 的 hit 口径同一套）；关注集合 = {_focus_txt}；"
              f"`min_j N_j < K2` ⇒ **β_eff ≡ β0**（不退火）；达标后 β 从 β0 **线性**降到 "
              f"{args.explore_beta_end if args.explore_beta_end is not None else float(args.explore_beta):g}"
              f"（窗口 = T−1−t_open；`t_open=T−1` ⇒ 直接取末端值，不除零）", flush=True)
        print("[train]   两阶段分工：阶段一（goal-bias，K₁）解决『**能不能放出来**』；"
              "阶段二（低频奖励，K₂>K₁）解决『**能不能学进去**』——PG 内化比『出现过』需要多得多的样本 "
              "⇒ K₂ 之前 β 必须满剂量，否则部署策略在优化『探索奖金』而不是真实回报", flush=True)
    # ── **变体 B（f 偏置）/ C（子集偏置）**：两者都没开 ⇒ 都不建（默认路径逐位不变）─────────
    if float(args.logit_bonus_lambda) < 0.0:
        raise SystemExit(f"--logit-bonus-lambda 必须 ≥ 0（收到 {args.logit_bonus_lambda}）")
    if float(args.logit_bonus_subset_p) < 0.0:
        raise SystemExit(f"--logit-bonus-subset-p 必须 ≥ 0（收到 {args.logit_bonus_subset_p}）")
    if float(args.logit_bonus_subset_p) > 0.0 and float(args.logit_bonus_lambda) > 0.0:
        raise SystemExit("--logit-bonus-subset-p 与 --logit-bonus-lambda **不能同时 >0**"
                         "（变体 C 不用 f；同时开会无法归因）")
    if float(args.logit_bonus_lambda) > 0.0 and str(args.logit_bonus_f) == "none":
        raise SystemExit("--logit-bonus-f none 只在变体 C 里有意义（λ>0 时必须给 share 或 inv_cum）")
    subset_ctrl: SubsetBiasController | None = None
    if float(args.logit_bonus_subset_p) > 0.0:
        _pool = [int(x) for x in str(args.logit_bonus_subset_pool).replace(";", ",").split(",")
                 if x.strip()]
        subset_ctrl = SubsetBiasController(len(policy.macro_classes),
                                          p=float(args.logit_bonus_subset_p),
                                          k=int(args.logit_bonus_subset_k),
                                          b=float(args.logit_bonus_subset_b), pool=_pool,
                                          seed=int(args.seed),
                                          seat=int(args.logit_bonus_subset_seat),
                                          p_end=args.logit_bonus_subset_p_end)
        print(f"[train] **变体 C：子集偏置 p={subset_ctrl.p:g} k={subset_ctrl.k} "
              f"b={subset_ctrl.b:g} seat={subset_ctrl.seat}**（每局以概率 p 从 "
              f"{list(subset_ctrl.pool)} 抽 {subset_ctrl.k} 个类、该局所有决策各 **+{subset_ctrl.b:g} logits**；"
              f"不偏置的局完全干净 ⇒ 天然对照；p_end={subset_ctrl.p_end}；"
              f"RNG 由 (seed={subset_ctrl.seed}, game_id) 派生 ⇒ 可复现；对照：不加就是 p=0）",
              flush=True)
    lb_ctrl: LogitBonusController | None = None
    if float(args.logit_bonus_lambda) > 0.0:
        _init = (load_class_hist_sum(args.logit_bonus_counts_from_jsonl)
                 if str(args.logit_bonus_counts_from_jsonl) else None)
        lb_ctrl = LogitBonusController(len(policy.macro_classes),
                                       lam=float(args.logit_bonus_lambda),
                                       eps=float(args.explore_eps), scope=str(args.explore_scope),
                                       init_counts=_init, fname=str(args.logit_bonus_f),
                                       one_sided=bool(int(args.logit_bonus_one_sided)))
        _fspec = ("f_j = −N_j/ΣN（**份额口径**：与跑了多少步无关 ⇒ 冷门类与热门类同量级可比）"
                  if str(args.logit_bonus_f) == "share" else
                  f"f(x) = 1/(x+ε)，f(0)={1.0 / float(args.explore_eps):.2f}（**累计计数口径**，对照）")
        print(f"[train] **变体 B：logit 偏置 λ={lb_ctrl.lam:g} scope={lb_ctrl.scope} "
              f"f={lb_ctrl.fname} one_sided={int(lb_ctrl.one_sided)}**"
              f"（`class_logits += λ·[f_j − mean_{{j∈{lb_ctrl.scope}}} f_j]`"
              f"{' 再 max(0,·)（只抬不压）' if lb_ctrl.one_sided else ''}，"
              f"{_fspec}；N_j = **上一 iter 结束**时的全局累计选择次数 ⇒ 每 iter 冻结一次，"
              f"rollout 与 update 共用同一份 f；ΣN 初值={int(lb_ctrl.counts.sum())}；"
              f"对照：不加就是 `--logit-bonus-lambda 0`）", flush=True)
        if _init is not None and int(_init.sum()) == 0:
            print("[train] ⚠️ N 初值全 0 ⇒ 中心化后偏置恒等于 0（第 0 iter 等于 λ=0）", flush=True)
    # ── **A1（目标条件探索）**：`p == 0`（或表为空）⇒ 不建控制器 ⇒ 整块不执行、逐位不变 ──────
    if not (0.0 <= float(args.goal_bias_p) <= 1.0):
        raise SystemExit(f"--goal-bias-p 必须在 [0,1]（收到 {args.goal_bias_p}）")
    # **A1 的两个退火**：`c0>0` ⇒ p 退火（**忽略 `--goal-bias-p`**）；`eta_end≠1.0` ⇒ η 时间排程。
    # 默认（c0=0 且 eta_end=1.0）⇒ 下面两个布尔量都是 False ⇒ **与改动前完全同一条路**。
    _goal_p_anneal = bool(float(args.goal_bias_c0) > 0.0)
    _goal_eta_anneal = bool(float(args.goal_bias_eta_end) != GOAL_BIAS_ETA_END_DEFAULT)
    # **覆盖驱动门控**：`K>0` 必须有 p 退火曲线可"延迟" ⇒ 与 `--goal-bias-c0 0` 同用是配置错误
    # （静默忽略会让人以为门控生效 ⇒ 直接拒绝）。
    if int(args.goal_bias_min_count) > 0 and not _goal_p_anneal:
        raise SystemExit(f"--goal-bias-min-count={int(args.goal_bias_min_count)} 但 `--goal-bias-c0 0`："
                         "门控只决定『p 从哪个 iter 开始降』，没有 C 曲线（c0>0）就无可降")
    goal_ctrl: GoalBiasController | None = None
    if _goal_p_anneal or float(args.goal_bias_p) > 0.0:
        if not str(args.goal_bias_table):
            raise SystemExit("--goal-bias-p > 0 或 --goal-bias-c0 > 0 时必须给 --goal-bias-table"
                             "（A1 的手工版：code/test_match/goal_bias_table_a1.json）")
        if float(args.logit_bonus_lambda) > 0.0 or float(args.logit_bonus_subset_p) > 0.0:
            raise SystemExit("--goal-bias-p（或 --goal-bias-c0）与 --logit-bonus-lambda / "
                             "--logit-bonus-subset-p **不能同时 >0**"
                             "（A1 复用同一条 logit 偏置通道；同时开会无法归因）")
        _gpool = parse_goal_bias_pool(args.goal_bias_pool)
        _gtable = load_goal_bias_table(args.goal_bias_table, n_macro=len(policy.macro_classes))
        goal_ctrl = GoalBiasController(len(policy.macro_classes), p=float(args.goal_bias_p),
                                       pool=_gpool, table=_gtable,
                                       macro=list(policy.macro_classes), seed=int(args.seed),
                                       seat=int(args.goal_bias_seat),
                                       ctrl_eta=float(args.goal_bias_ctrl_eta),
                                       c0=float(args.goal_bias_c0),
                                       c_grow=float(args.goal_bias_c_grow),
                                       eta_end=float(args.goal_bias_eta_end),
                                       avail_weight=float(args.goal_bias_avail_weight),
                                       eps=float(args.explore_eps),
                                       k_min=int(args.goal_bias_min_count),
                                       gate_fallback_frac=float(args.goal_bias_gate_fallback_frac),
                                       gate_eta=bool(int(args.goal_bias_gate_eta)),
                                       anneal_shape=str(args.goal_bias_anneal_shape),
                                       anneal_m=(None if float(args.goal_bias_anneal_M) <= 0.0
                                                 else float(args.goal_bias_anneal_M)),
                                       anneal_mode=str(args.anneal_mode),
                                       anneal_Mp=float(args.anneal_Mp),
                                       anneal_M_eta=float(args.anneal_M_eta),
                                       anneal_none_weight=float(args.anneal_none_weight),
                                       anneal_residual=float(args.anneal_residual),
                                       anneal_progress=str(args.anneal_progress))
        if goal_ctrl.anneal_mode == "count":
            print(f"[train] **A1 = **count 模式**（每类独立退火、与 T 解耦）**："
                  f"`w_i=exp(−(N_i/{goal_ctrl.anneal_Mp:g})²)`、`w_none={goal_ctrl.anneal_c_none:g}` ⇒ "
                  f"`P(none)=c/(c+Σw)`（初始 {goal_ctrl.anneal_c_none:g}/"
                  f"({goal_ctrl.anneal_c_none:g}+{len(goal_ctrl.pool)}) = "
                  f"{goal_ctrl.anneal_c_none / (goal_ctrl.anneal_c_none + len(goal_ctrl.pool)):.3f}）；"
                  f"`η_i=η_table_i·[{goal_ctrl.anneal_r:g}+(1−{goal_ctrl.anneal_r:g})"
                  f"exp(−(N_i/{goal_ctrl.anneal_M_eta:g})²)]`；口径 = `{goal_ctrl.anneal_progress_mode}`；"
                  f"**T 只决定何时停**", flush=True)
        # ── **续训：把探索/偏置状态接上**（审计 Y5）──────────────────────────────────
        #    顺序很重要：必须在第一次 `draw()` 之前恢复 `n_hit`/`t_open`（否则门控/退火从 0 重来）。
        if _resume_explore_state:
            _notes = explore_state_restore(_resume_explore_state, explore_counter, goal_ctrl)
            for _n in _notes:
                print(f"[train]   ↳ 恢复 {_n}", flush=True)
        print(f"[train] **A1：目标条件探索 p={goal_ctrl.p:g} seat={goal_ctrl.seat} "
              f"pool={list(goal_ctrl.pool)}**（每局以概率 p 从 pool **均匀**抽一个目标 j，"
              f"该局所有决策 `class_logits += η_j·v_j/‖v_j‖`；"
              f"seat<0 ⇒ **两座位都用同一个目标**（一局只抽一次 ⇒ 两座位目标相同）；"
              f"seat=0/1 ⇒ 只给该座位 ⇒ 同一局天然 A/B；"
              f"表={args.goal_bias_table} hash={goal_ctrl.table_hash} 列数={len(_gtable)}；"
              f"不设目标的局完全干净 ⇒ 天然对照；对照：不加就是 `--goal-bias-p 0`）", flush=True)
        if goal_ctrl.anneal:                 # ⭐ **p 退火**（`p` 被忽略）
            _p0, _i0 = goal_bias_p_eff(goal_ctrl.pool, goal_ctrl.n_draw, c0=goal_ctrl.c0,
                                       c_grow=goal_ctrl.c_grow, t=0, iters=int(args.iters),
                                       eps=goal_ctrl.eps,
                                       avail_rate=goal_ctrl.avail_rate,
                                       avail_gamma=goal_ctrl.avail_weight)
            print(f"[train] **A1 ① p 退火（自动，无排程）：`--goal-bias-p {goal_ctrl.p:g}` "
                  f"被忽略**；C0={goal_ctrl.c0:g} grow={goal_ctrl.c_grow:g} "
                  f"ε={goal_ctrl.eps:g} γ(avail)={goal_ctrl.avail_weight:g} | "
                  f"t=0: N_j=0 ⇒ w_j=1/ε={1.0 / goal_ctrl.eps:.3f}/目标, "
                  f"Σw={_i0['w_sum']:.4f}, C={_i0['c']:.4f} ⇒ **p_eff(0)={_p0:.4f}**；"
                  f"C(末 iter)=C0·grow={goal_ctrl.c0 * goal_ctrl.c_grow:g} ⇒ "
                  f"计数涨 + C 涨 ⇒ **p_eff→0**（不需要排程）", flush=True)
        if goal_ctrl.eta_anneal:             # ⭐ **η 时间排程**
            _T = max(int(args.iters), 1)
            if goal_ctrl.gate_eta:           # 跟门控（新默认，仅 K>0）
                print(f"[train] **A1 ② η 退火：**`--goal-bias-gate-eta 1` **⇒ η 也跟门控**"
                      f"（r={goal_ctrl.eta_end:g}）**：门控关闭期 `η_eff/η_table ≡ 1.0`"
                      f"（**完全不退火**），放行后（t_open）从 1.0 线性降到 r、窗口 = T−1−t_open；"
                      f"t_open 落在最后一 iter ⇒ 直接取 r（不除零）", flush=True)
            else:
                print(f"[train] **A1 ② η 退火（时间排程，**不是计数**）：eta_end r="
                      f"{goal_ctrl.eta_end:g} ⇒ η_eff(t)=η_table·[(1−r)(1−t/(T−1))+r]，T={_T}**："
                      f"t=0 ⇒ ×{goal_bias_eta_scale(0, _T, goal_ctrl.eta_end):.4f}，"
                      f"t={_T - 1} ⇒ ×{goal_bias_eta_scale(_T - 1, _T, goal_ctrl.eta_end):.4f}"
                      f"（末期保留 {100.0 * goal_ctrl.eta_end:.0f}%）"
                      f"{'（K>0 但 `--goal-bias-gate-eta 0` ⇒ 不跟门控）' if goal_ctrl.gate else ''}"
                      + " | 逐目标 η_table→η_eff(末)："
                      + " ".join(f"{c}:{CLASS_SHORT[int(c)]} {p['eta']:g}→"
                                 f"{p['eta'] * goal_bias_eta_scale(_T - 1, _T, goal_ctrl.eta_end):.4g}"
                                 for c, p in sorted(goal_ctrl.entries.items())
                                 if c in goal_ctrl.pool)
                      + " | ⚠️ **不用 f(N_j) 缩放 η**（那是 inv_cum：1 个 iter 塌 22× 并反向）",
                      flush=True)
        if goal_ctrl.eta_anneal and not goal_ctrl.anneal and float(args.goal_bias_p) > 0.0:
            print(f"[train]  （η 退火 + 固定 p={float(args.goal_bias_p):g}：p 不衰减、只缩幅值）",
                  flush=True)
        if goal_ctrl.gate:                    # ⭐ **覆盖驱动门控**（K>0）
            _T = max(int(args.iters), 1)
            _tfb = goal_bias_gate_fallback_t(_T, goal_ctrl.gate_fallback_frac)
            print(f"[train] **A1 ③ 覆盖驱动门控：K={goal_ctrl.k_min}（min_j N_j < K 时 p 冻结在 "
                  f"p_high={goal_ctrl.p_high:.4f}）**；"
                  f"N_j = 目标 j **被真正执行的累计次数**（= jsonl 的 `goal_bias_n_hit`，"
                  f"即该 iter 里目标类被选中的次数、两座位合计；**不含本 iter**）——"
                  f"⚠️ 不是『被抽中』的次数（那个记在 `goal_bias_n_draw`，只做诊断/转化率）；"
                  f"安全阀 = round({goal_ctrl.gate_fallback_frac:g}·(T−1)) = **t={_tfb}**"
                  f"（到那时即使没达标也强制放行并打印『门控未达标』）；"
                  f"放行后 C(t)=C0·anchor·grow^u、u=(t−t_open)/(T−1−t_open)、"
                  f"anchor=Σw(t_open)/Σw(0)（⇒ **放行那一 iter 仍是 p_high，无跳变**）", flush=True)
        # ⚠️ 逐目标的"实际加到 logits"表（启动时打一次）—— **必须留在 `if` 块里**
        for _c in sorted(c for c in goal_ctrl.pool if not isinstance(c, str)):
            _e = goal_ctrl.entries[_c]
            _k5 = goal_key_logits({**_e, "target": int(_c)})
            print(f"[train]   A1 目标 {_c}:{_e['name']} η={_e['eta']:g} ‖v‖={_e['norm']:.4f} "
                  f"⇒ 实际加到 logits："
                  + " ".join(f"{k}={v:+.3f}" for k, v in _k5.items())
                  + f" | 全表 " + " ".join(f"{c}:{w:+.2f}" for c, w in _e["weights"].items()),
                  flush=True)
        if goal_ctrl.ctrl_entry is not None:      # **CTRL 伪目标**（可归因对照）
            _ce = goal_ctrl.ctrl_entry
            _cb = np.asarray(_ce["bias"], dtype=np.float64)
            print(f"[train]   A1 {GOAL_CTRL_TOKEN}（**伪目标**：无目标项/父类项）η={_ce['eta']:g} "
                  f"‖v‖={_ce['norm']:.4f} ⇒ 实际加到 logits：目标(—)=+0.000 父类(—)=+0.000 "
                  + " ".join(f"{nm}({c})={float(_cb[goal_ctrl.macro.index(int(c))]):+.3f}"
                             for nm, c in GOAL_KEY_CLASSES)
                  + " | 全表 " + " ".join(f"{c}:{w:+.2f}" for c, w in _ce["weights"].items())
                  + f" | ⇒ `Δ(真目标) − Δ(CTRL)` = 目标类本身的效应", flush=True)
    elif _goal_eta_anneal:                   # 静默忽略 = 假证据 ⇒ 直接拒绝
        raise SystemExit(f"--goal-bias-eta-end={args.goal_bias_eta_end:g} 但 `--goal-bias-p 0` 且 "
                         f"`--goal-bias-c0 0`（没有任何目标偏置 ⇒ η 退火无处可施加）")
    logs: list[dict[str, Any]] = []
    _ex_t_open: int | None = None        # ⚠️ M53 覆盖门控的放行 iter（一旦放行就锁死）
    #: **闭环 β** 的两份参考：iter0 结束时的 `adv_std_env`（分母基准）与"上一 iter 的"（分子）
    _adv_env0: float | None = None
    _adv_env_prev: float | None = None
    #: **闭环 mode 2（剂量跟踪）** 的状态：上一 iter 实测的 dose / 上一 iter 实际用的 β / 目标剂量
    _dose_prev: float | None = None
    _beta_prev: float | None = None
    _loop_target = float(args.explore_beta_loop_target)
    if str(args.explore_dose_band_pct).strip():
        _blo, _bhi = parse_dose_band(args.explore_dose_band_pct)
        _loop_target = 0.5 * (_blo + _bhi)          # 有带 ⇒ 用带的中点当目标
    #: **续训的 iter 起点**（`--iters-mode total` ⇒ 从 ckpt 的 `iters_done` 接着跑到 `--iters`；
    #: `relative`（默认）= 现行为：从 0 开始跑 `--iters` 个 iter ⇒ 与改动前逐位相同）
    _it_begin = 0
    if str(args.iters_mode) == "total" and args.resume:
        # Runs without explore/goal-bias deliberately save explore_state=None.
        # Their checkpoint iter still identifies the next rollout seed and
        # checkpoint index; restarting at zero would replay games and overwrite
        # completed checkpoints.  Missing *active* exploration state remains
        # guarded above by --resume-allow-missing-explore-state.
        if _resume_explore_state is not None:
            _it_begin = int(_resume_explore_state.get("iters_done") or 0)
        elif resume_meta.get("iter") is not None:
            _it_begin = int(resume_meta["iter"])
            print(f"[train] `--iters-mode total`：无 explore_state，按 ckpt iter={_it_begin} "
                  "恢复采集 seed 与 checkpoint 序号", flush=True)
        else:
            raise ValueError("--iters-mode total 续训需要 explore_state.iters_done 或 ckpt iter")
        print(f"[train] `--iters-mode total`：从 iter **{_it_begin}** 接着跑到 **{int(args.iters)}**"
              + ("（退火/门控按总进度接续）" if _resume_explore_state is not None
                 else "（无活动探索状态；seed 与 checkpoint 序号接续）"), flush=True)
        if _it_begin >= int(args.iters):
            print(f"[train] ⚠️ ckpt 已完成 {_it_begin} iter ≥ 目标 {int(args.iters)} ⇒ 什么都不用跑",
                  flush=True)
        if _resume_explore_state is not None:
            _adv_env0 = (_resume_explore_state.get("adv_std_env_0")
                         if _resume_explore_state.get("adv_std_env_0") is not None else _adv_env0)
            _ex_t_open = _resume_explore_state.get("t_open1", _ex_t_open)
    if args.collect_iter_index is not None:
        replay_it = int(args.collect_iter_index)
        if (not args.collect_only or not args.resume or replay_it < 0
                or str(args.iters_mode) != "total" or int(args.iters) != replay_it + 1
                or resume_meta.get("iter") is None
                or int(resume_meta["iter"]) != replay_it):
            raise ValueError("--collect-iter-index 仅能用于对应 ckpt 的单轮 collect-only："
                             "--iters-mode total --iters INDEX+1 --resume ckpt(iter=INDEX)")
        _it_begin = replay_it
        print(f"[train] 固定种子重采：iter={replay_it}（ckpt iter 字段一致）", flush=True)
    t_start = time.perf_counter()
    try:
        for it in range(int(_it_begin), int(args.iters)):
            t_it = time.perf_counter()
            # **变体 B**：每 iter **开始**冻结一次 f(N)（用上一 iter 结束时的全局计数）⇒
            # 本 iter 的 rollout 与 update 拿到**同一个 dict**（f/λ/scope）⇒ on-policy 一致。
            # **变体 C**：每 iter 开局抽一次"逐局偏置表"（同理由 rollout/update 共用）。
            lb_frozen = None if lb_ctrl is None else lb_ctrl.freeze()
            subset_pick: dict[int, list[int]] = {}
            subset_p_eff = 0.0
            seeds = [int(args.seed) * 1_000_000 + it * 1000 + i
                     for i in range(int(args.games_per_iter))]
            if subset_ctrl is not None:      # 变体 C：本 iter 的逐局偏置表（RNG 由 (seed, game_id) 派生）
                lb_frozen, subset_pick, subset_p_eff = subset_ctrl.draw(
                    it, int(args.iters), [it * 10000 + i for i in range(len(seeds))])
            # **A1**：本 iter 的逐局目标表（同一个 dict 同时喂 rollout 与 update ⇒ on-policy 一致）
            goal_pick: dict[int, int | None] = {}
            goal_p_eff = 0.0
            if goal_ctrl is not None:
                lb_frozen, goal_pick, goal_p_eff = goal_ctrl.draw(
                    it, int(args.iters), [it * 10000 + i for i in range(len(seeds))])
            rss0 = rss_mb()
            cuda0 = cuda_mb()
            state_now = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            # **M13**：整个 iter 采一次**峰值**（固定点采样抓不到"组装/写入瞬间"）
            sampler = C.MemSampler().start()
            try:
                if str(args.buffer_mode) == "prealloc":
                    buf, stats, rtime = pool.collect_prealloc(
                        state_now, seeds, n_macro=len(policy.macro_classes),
                        max_rounds=int(args.max_rounds), game_id0=it * 10000,
                        board_dtype=str(args.board_dtype), ipc=str(args.prealloc_ipc),
                        **({"spool_dir": out_dir} if args.prealloc_ipc == "file" else {}),
                        verify=bool(int(args.prealloc_verify)), logit_bonus=lb_frozen,
                        record_replays=bool(args.save_replays),
                        live_path=_live_path, iter_no=it)
                    n_dec = len(buf)
                    rss_rows = float(rtime.get("rss_mb_after_play", rss_mb()))
                    worker_rss = float(rtime.get("children_rss_mb_after_play",
                                                 children_rss_mb()))
                else:                              # ── 旧路径（对照臂）──────────────────
                    rows, stats, rtime = pool.collect(
                        state_now, seeds, max_rounds=int(args.max_rounds), game_id0=it * 10000,
                        board_dtype=str(args.board_dtype), sort_by_game=True,
                        logit_bonus=lb_frozen, record_replays=bool(args.save_replays),
                        live_path=_live_path, iter_no=it)
                    n_dec = len(rows)
                    rss_rows = rss_mb()
                    worker_rss = children_rss_mb()     # 8 个 rollout worker 的 RSS 之和
                    buf = C.rows_to_buffer(rows, n_macro=len(policy.macro_classes),
                                           check_fields=False,
                                           board_dtype=str(args.board_dtype))
                    del rows
                    gc.collect()
                    if row_dir:                       # 行已进 buffer ⇒ worker 落盘的临时文件可以删了
                        for p in Path(row_dir).glob("rows_chunk*.pt"):
                            try:
                                p.unlink()
                            except OSError:
                                pass
                if args.save_replays:
                    replay_path = C.write_replay_shard(
                        stats, out_dir, iter_index=it, run_name=Path(out_dir).name,
                        config_id=f"ppo_v3;arch={args.arch};pos={args.pos_source};buffer={args.buffer_mode}",
                        notes=f"max_rounds={int(args.max_rounds)};board_dtype={args.board_dtype}")
                    if replay_path is None:
                        raise RuntimeError(f"--save-replays enabled but iter {it} returned no replay rows")
                    for _s in stats:
                        _s.pop("replay", None)
                    print(f"[train] replay shard -> {replay_path}", flush=True)
            except BaseException:                  # 采样线程是 daemon，但显式停掉更干净
                sampler.stop()
                raise
            bbytes = buffer_bytes(buf)
            rss1 = rss_mb()
            # **变体 B**：给 buffer 打标 ⇒ `update()` 见到标记却没收到 f 就 raise（反静默退化）
            if lb_frozen is not None:
                buf.logit_bonus_active = True
                buf.logit_bonus_sig = tuple(lb_frozen.get("sig") or ())
                if subset_ctrl is not None:   # ⭐ 变体 C 的在线因果读数（每局一行）
                    append_subset_games_csv(out_dir, it=it, pick=subset_pick, stats=stats,
                                            seat=subset_ctrl.seat, p_eff=subset_p_eff)
                if goal_ctrl is not None:     # ⭐ A1 的逐局读数（每局的目标类 + 5 个关键 logits）
                    append_goal_bias_games_csv(out_dir, it=it, ctrl=goal_ctrl, pick=goal_pick,
                                               stats=stats, p_eff=goal_p_eff)
            if args.save_buffer:
                print(f"[train] buffer → {C.save_buffer(buf, args.save_buffer)}"
                      f"（{args.buffer_mode}/{args.board_dtype}）", flush=True)
            hist = class_hist_from_buffer(buf, policy.macro_classes)
            hold_pct = 100.0 * hist[int(ROLLOUT_HOLD)] / max(n_dec, 1)
            illegal = int(sum(s.get("illegal", 0) for s in stats))
            hist_rows = np.sum([s["class_hist"] for s in stats], axis=0) if stats else hist

            # ── **B**：升级跳转直方图逐 iter 汇总（只读；`--no-upg-hist` 时整块跳过）──────
            # 键 = "父塔型:子塔型"；三桶互斥：l1（目标一级、非生产根）+ producer_root + l2（目标二级）
            upg_iter: dict[str, int] = {}
            upg_l1 = upg_l2 = upg_prod_root = upg_cls_hits = upg_mismatch = 0
            if C.upg_hist_enabled():
                for _s in stats:
                    for _k, _v in (_s.get("upg_trans_hist") or {}).items():
                        upg_iter[str(_k)] = upg_iter.get(str(_k), 0) + int(_v)
                    upg_l1 += int(_s.get("upg_l1", 0))
                    upg_l2 += int(_s.get("upg_l2", 0))
                    upg_prod_root += int(_s.get("upg_producer_root", 0))
                    upg_cls_hits += int(_s.get("upg_cls_hits", 0))
                    upg_mismatch += int(_s.get("upg_hist_mismatch", 0))
                if upg_mismatch:
                    print(f"[train] ⚠️ upg_trans_hist 自检失败：l1({upg_l1}) + "
                          f"producer_root({upg_prod_root}) + l2({upg_l2}) != 升级类命中"
                          f"({upg_cls_hits})，差 {upg_mismatch}", flush=True)

            # ── **M53 计数式探索奖励**（用户 2026-11-22 设计；**默认关**）────────────────
            #    `explore_counter is None`（β==0）⇒ 下面整块**一行都不执行**。
            #: 本 iter 的 `Σ|r_aux|/Σ|r_true|`（β==0 ⇒ None；剂量闸门 + 只读 jsonl 键用）
            _ex_ratio: float | None = None
            #: **注入 r_aux 之前**的奖励列（= 纯环境奖励）⇒ 传给 `update()` 算 `adv_std_env`。
            #: β==0 时保持 None ⇒ 与改动前逐位相同。
            _r_true_for_update: Any = None
            explore_rec: dict[str, Any] = {
                # ⚠️ 2026-11-26（审计 R2②）：这里记的是**奖励 `f` 真正用的那个 ε**（旧版记的是
                #    `--explore-eps`，= goal-bias 的 ε；E21 那种分家配置下差 250×）。分家时
                #    另有两个语义明确的名字（`goal_bias_eps` / `explore_beta_eps_used`）见下面。
                "explore_beta": float(args.explore_beta), "explore_eps": float(_ex_eps),
                "explore_f": str(args.explore_f), "explore_scope": str(args.explore_scope),
                # ⭐ 2026-11-27（父 agent 要求）：**参数回显必须写全** —— 以前只写 `explore_f="gauss"`，
                #    看板拿不到 `M1` ⇒ 只能用默认 10000 ⇒ 把 `f(闪电)=4e-38` 显示成 0.925。
                #    这些都是**每 iter 恒定**的回显（不随训练变），但必须每 iter 都有，别让下游去猜。
                "explore_f_M1": float(args.explore_f_M),
                "explore_f_shift": int(_ex_f_shift),
                "explore_r_aux_mode": str(args.explore_r_aux),
                "explore_beta_eps_used": float(_ex_eps),
                "explore_beta_loop": int(args.explore_beta_loop),
                "explore_beta_loop_clamp_max": float(args.explore_beta_loop_clamp_max),
                "explore_dose_mode": str(_ex_dose_mode),
                "goal_bias_eps": float(args.explore_eps),
                "explore_aux_abs_sum": None, "explore_r_true_abs_sum": None,
                "explore_over_r": None, "explore_r_aux_mean": None,
                "explore_r_aux_abs_mean": None, "explore_r_aux_std": None,
                "explore_r_aux_max": None,
                "explore_r_aux_min": None, "explore_top": None, "explore_counts": None,
                "explore_avail_counts": None,
                # 剂量读数键：**默认参数下 `_ex_dose_keys == {}`** ⇒ 键集合与改前一致
                **(dict(_ex_dose_keys) if _ex_dose_log else {}),
            }
            if explore_counter is not None:
                # **M53 时间衰减**（`--explore-beta-end`）：没给 ⇒ `_beta` **恒等于** `--explore-beta`
                # （⇒ 与改动前逐位相同）；给了就逐 iter 几何插值。记录的 `explore_beta` 是该 iter 的
                # **有效 β**（不新增 schema 键 ⇒ train.jsonl 的键集合不变）。
                # **覆盖门控**（`--explore-beta-gate-min-count K2` + `--explore-beta-gate-eta-scale 1`）：
                # 门控没达标 ⇒ β_eff ≡ β0（不退火）；达标后线性降到 β_end。默认（两开关都关）⇒ 老路径。
                _ex_g: dict[str, Any] = {}
                if _ex_gate_on:
                    # `N_j` = **类被执行**的累计次数（`explore_counter.counts`，本 iter 之前）
                    _min_n = explore_beta_gate_min(explore_counter.counts, _ex_focus)
                    _ex_gate = goal_bias_gate_decision(
                        it, int(args.iters), _min_n, k_min=_ex_gate_k,
                        fallback_frac=0.0)          # β 的门控**没有**安全阀（用户未要求）
                    if _ex_t_open is None and _ex_gate["open"]:
                        _ex_t_open = int(it)
                    _ex_g.update({"explore_beta_gate_k": float(_ex_gate_k),
                                  "explore_beta_gate_min": int(_min_n),
                                  "explore_beta_gate_open": bool(_ex_t_open is not None),
                                  "explore_beta_gate_t_open": (None if _ex_t_open is None
                                                               else int(_ex_t_open)),
                                  "explore_beta_gate_n_focus": int(len(_ex_focus) or
                                                                   len(policy.macro_classes))})
                if _ex_gate_on and bool(int(args.explore_beta_gate_eta_scale)):
                    _beta = explore_beta_at_gated(float(args.explore_beta),
                                                  args.explore_beta_end, it, int(args.iters),
                                                  t_open=_ex_t_open)
                else:
                    _beta = explore_beta_at(float(args.explore_beta), args.explore_beta_end,
                                            it, int(args.iters))
                # **`adapt` 口径**（后备；默认 cum ⇒ 一行都不执行、β 逐位不变）：
                #   `β_eff = β_gated · clamp(max(N̄,N̄0)/N̄0, 0.1, 10)`，`N̄` 用**累计**计数
                _adapt_scale = 1.0
                if _ex_dose_mode == "adapt":
                    _beta, _adapt_scale = explore_beta_adapt(_beta, explore_counter.counts,
                                                             explore_counter.n_bar0)
                # **闭环 β**（`--explore-beta-loop 1`，2026-11-26 用户拍板）：
                #   `β_t = β_gated · clamp(adv_std_env_{t−1} / adv_std_env_0, 0.25, 4)`
                #   ⇒ **把剂量钉在初值**（`dose = β·r_aux_std/adv_std_env`，而 `r_aux_std ∝ β`
                #   ⇒ `β ∝ adv_std_env` 恰好抵消漂移）。`iter 0` 没有上一步 ⇒ scale = 1.0。
                #   ⚠️ 默认 0 ⇒ 这段一行都不执行 ⇒ 逐位不变。
                _loop_scale = 1.0
                if int(args.explore_beta_loop) == 1 and (_adv_env0 is not None
                                                         and _adv_env_prev is not None):
                    _loop_scale = explore_beta_loop_scale(_adv_env_prev, _adv_env0)
                    _beta = float(_beta) * float(_loop_scale)
                elif int(args.explore_beta_loop) == 2 and (_dose_prev is not None
                                                           and _beta_prev is not None
                                                           and _dose_prev > 1e-9):
                    # **剂量跟踪**：用**上一 iter 实测的 dose** 直接修正 β（`dose ∝ β`）
                    _target = _loop_target
                    _clamp_hi = float(args.explore_beta_loop_clamp_max)   # 默认 8.0 ⇒ 逐位不变
                    _loop_scale = float(min(max(_target / float(_dose_prev), 0.25), _clamp_hi))
                    _beta = float(_beta_prev) * float(_loop_scale)
                    _beta = float(min(max(_beta, 0.25 * float(args.explore_beta)),
                                      _clamp_hi * float(args.explore_beta)))
                _macro = list(policy.macro_classes)
                _cte = buf.tensors()
                _r_true = _cte["reward"].double()
                # 留住**注入前**的那一列（同一个 tensor 对象，不复制）⇒ update 用它算 adv_std_env
                _r_true_for_update = _r_true
                _ex = explore_counter.apply(_cte["macro_id"].numpy(), _cte["avail_mask"].numpy(),
                                            _beta)
                # ⚠️ 2026-11-26：`apply()` 在 `β_eff <= 0` 时返回 **None**（退火走到 0 的那一步，
                #   例 `--explore-beta-end 0` + 门控晚开 ⇒ 最后一个 iter β=0）。以前这里直接
                #   `_ex["r_aux"]` ⇒ `TypeError: 'NoneType' object is not subscriptable`
                #   （A/B 冒烟里复现）。现在按"本 iter 没有奖励"处理（全 0），并把 β 记下来。
                if _ex is None:
                    _r_aux = torch.zeros_like(_r_true)
                else:
                    _r_aux = torch.from_numpy(_ex["r_aux"])
                _a_aux, _a_true = float(_r_aux.abs().sum()), float(_r_true.abs().sum())
                _ratio = _a_aux / max(_a_true, 1e-9)
                _ex_ratio = float(_ratio)
                # ── **剂量闸门**（`--explore-dose-min-pct`；默认 0 = 不检查）──────────────
                #    为什么不等到跑完再看：`f=1/(N+ε)` 的 `Δf ~ O(1/N̄)` 会让剂量在 1-2 个 iter
                #    内静默掉到 0.4%（E20/E21 实测），然后**照常跑完 160 iter** 并产出一个
                #    "足剂量学不会"的假结论。低于阈值 ⇒ 当场 raise（宁可浪费 1 个 iter）。
                _dmin = float(args.explore_dose_min_pct)
                explore_dose_check(_ratio, _dmin, it=it, beta=_beta, mode=_ex_dose_mode,
                                   f_shift=_ex_f_shift, eps=_ex_eps)
                # ⚠️ **就地改 reward 列**（唯一真源）：`update()` / `epoch0` / `adv_by_third` /
                #    `g_abs_mean` 全都从这一列读 ⇒ 不存在"某个消费者漏加 r_aux"的可能。
                _cte["reward"] = _r_true + _r_aux
                _top = explore_counter.extremes(3, macro=_macro)
                if args.explore_beta_eps is not None:   # ε 分家时才多三个键（默认 ⇒ 键集合不变）
                    # 旧名保留（值改正确 = 奖励真正用的 ε）+ 两个语义明确的新名（审计 R2）
                    explore_rec["explore_beta_eps"] = float(args.explore_beta_eps)
                    explore_rec["explore_beta_eps_used"] = float(_ex_eps)
                    explore_rec["goal_bias_eps"] = float(args.explore_eps)
                explore_rec.update({
                    "explore_beta": float(_beta),
                    "explore_aux_abs_sum": _a_aux, "explore_r_true_abs_sum": _a_true,
                    "explore_over_r": _ratio,
                    "explore_r_aux_mean": float(_r_aux.mean()),
                    "explore_r_aux_abs_mean": float(_r_aux.abs().mean()),
                    "explore_r_aux_std": float(_r_aux.std(unbiased=False)),
                    "explore_r_aux_max": float(_r_aux.max()),
                    "explore_r_aux_min": float(_r_aux.min()),
                    "explore_top": _top,
                    "explore_counts": [int(x) for x in _ex["counts"]],
                    "explore_avail_counts": [int(x) for x in explore_counter.avail_counts],
                    **(_ex_g if _ex_gate_on else {}),   # 门控关 ⇒ 键集合不变（逐位不变）
                    # 剂量读数（默认参数下 `_ex_dose_log` 为假 ⇒ 这些键不存在）
                    **({"explore_dose_ratio_pct": 100.0 * float(_ratio)}
                       if _ex_dose_log else {}),
                    **({"explore_beta_adapt_scale": float(_adapt_scale),
                        "explore_n_bar0": explore_counter.n_bar0}
                       if (_ex_dose_log and _ex_dose_mode == "adapt") else {}),
                    **({"explore_counts_window": [int(x) for x in _ex["n_window"]]}
                       if (_ex_dose_log and _ex_dose_mode == "window") else {}),
                })
                if _ex_dose_mode == "adapt" and explore_counter.n_bar0 is None:
                    # iter0 结束 ⇒ 定下 `adapt` 的基准 `N̄0`（iter0 的乘子恰 1.0 ⇒ 与 cum 逐位相同）
                    explore_counter.set_n_bar0()
                # 护栏①：各类出现次数曲线 + 逐 iter 的 β/ε/量级读数（长跑后直接画图）
                append_explore_csvs(out_dir, {**explore_rec, "iter": it}, macro=_macro,
                                    counts=_ex["counts"], avail_iter=_ex["avail_counts"],
                                    avail_cum=explore_counter.avail_counts, hist_iter=hist_rows)
                del _cte, _r_true, _r_aux
                # 护栏②：**以 HP 为单位的有效量级** + 唯一能定 β 的那个比值（用户口径：>5% 偏大）
                # ⚠️ 2026-11-26（审计 R2①）：这里原来打 `--explore-eps`（= goal-bias 的 ε=50），
                #    而上面 banner 说奖励的 f 用 ε=0.2 ⇒ **同一份日志自相矛盾**，且这是唯一一处
                #    人肉读剂量的地方。现在一律打奖励真正用的 ε（`_ex_eps`）。
                print(f"[train]   explore: β={_beta:.6g}"
                      f"{'' if args.explore_beta_end is None else f'(β0={float(args.explore_beta):g} 衰减中)'}"
                      f" ε={_ex_eps:g}{'(奖励)' if args.explore_beta_eps is not None else ''} "
                      f"scope={args.explore_scope}"
                      f"{'' if (_ex_f_shift == 0 and _ex_dose_mode == 'cum') else f' K={_ex_f_shift} mode={_ex_dose_mode}'}"
                      f"{'' if _ex_dose_mode != 'adapt' else f'(×{_adapt_scale:.3g})'} | "
                      f"r_aux mean={explore_rec['explore_r_aux_mean']:+.4f} "
                      f"|mean|={explore_rec['explore_r_aux_abs_mean']:.4f} "
                      f"std={explore_rec['explore_r_aux_std']:.4f} "
                      f"max={explore_rec['explore_r_aux_max']:+.4f} "
                      f"min={explore_rec['explore_r_aux_min']:+.4f} HP | "
                      f"Σ|r_aux|/Σ|r_true| = {100.0 * _ratio:.2f}%"
                      f"{'  ⚠️ >5% ⇒ β 太大' if _ratio > 0.05 else ''}", flush=True)
                if _ex_gate_on:            # **覆盖门控**的逐 iter 读数（K2==0 ⇒ 一行都不打）
                    _g = _ex_g
                    _follow = bool(int(args.explore_beta_gate_eta_scale))
                    if _ex_t_open is None:
                        _st = (f"门控**未开**（min_j N_j={_g['explore_beta_gate_min']} < "
                               f"K2={_ex_gate_k}，还差 "
                               f"{max(_ex_gate_k - _g['explore_beta_gate_min'], 0)}）"
                               + ("⇒ **β 保持 β0=%.3g**（不退火）" % float(args.explore_beta)
                                  if _follow else "（仅记录：β 不跟门控）"))
                    elif int(_ex_t_open) == int(it):
                        _st = (f"**门控打开 t_open={_ex_t_open}**"
                               f"（min_j N_j={_g['explore_beta_gate_min']} >= K2={_ex_gate_k}）"
                               + ("⇒ β 从 β0 开始线性降到 %.3g"
                                  % (args.explore_beta_end if args.explore_beta_end is not None
                                     else float(args.explore_beta))
                                  if _follow else "（仅记录：β 不跟门控）"))
                    else:
                        _uu = (float(min(max(it - _ex_t_open, 0),
                                         max(int(args.iters) - 1 - _ex_t_open, 1)))
                               / float(max(int(args.iters) - 1 - _ex_t_open, 1)))
                        _st = (f"门控已开 t_open={_ex_t_open}、u={_uu:.3f}、"
                               f"min_j N_j={_g['explore_beta_gate_min']}")
                    _mode = ("**β 跟门控**" if _follow else "β **不**跟门控（gate-eta-scale 0）")
                    print(f"[train]   explore 门控: K2={_ex_gate_k} 关注 "
                          f"{_g['explore_beta_gate_n_focus']} 类 | {_st} | {_mode}",
                          flush=True)
                print("[train]   最稀有: "
                      + " / ".join(f"{t['cls']}:{class_semantics(t['cls'])}"
                                   f"N{t['n']}f{t['f']:.3f}" for t in _top["rarest"])                      + "   ‖ 最常见: "
                      + " / ".join(f"{t['cls']}:{class_semantics(t['cls'])}"
                                   f"N{t['n']}f{t['f']:.3f}" for t in _top["commonest"]), flush=True)

            # ── **变体 B（logit 偏置）的读数**（`lb_ctrl is None` ⇒ 整块**一行都不执行**）──────
            #   报告口径（计划 §9.5）：f 的 max/mean、**偏置的 max/mean（logit 单位）**、
            #   被抬得最多的 3 个类 + 它们的**真实占比/采纳率**。
            lb_rec: dict[str, Any] = {}
            if subset_ctrl is not None:
                # 变体 C 的逐 iter 读数：本 iter 有几局被偏置、被偏置的类分布、实际幅值
                _macro_sb = list(policy.macro_classes)
                _n_sub = len(subset_pick)
                _n_b = sum(1 for v in subset_pick.values() if v)
                _cnt = np.zeros(len(_macro_sb), dtype=np.int64)
                for _v in subset_pick.values():
                    for _c in _v:
                        _cnt[int(_c)] += 1
                lb_rec = {"logit_bonus_mode": "subset",
                          "logit_bonus_subset_p_eff": float(subset_p_eff),
                          "logit_bonus_subset_n_games": int(_n_sub),
                          "logit_bonus_subset_n_biased": int(_n_b),
                          "logit_bonus_subset_bias_pct": (100.0 * _n_b / max(_n_sub, 1)),
                          "logit_bonus_subset_class_cnt": [int(x) for x in _cnt],
                          "logit_bonus_bias_avail_max": float(subset_ctrl.b)}
                print(f"[train]   subset-bias: p_eff={subset_p_eff:.4f} "
                      f"| 本 iter 偏置局 {_n_b}/{_n_sub} = {100.0 * _n_b / max(_n_sub, 1):.1f}% "
                      f"| k={subset_ctrl.k} +{subset_ctrl.b:g} logits/类 seat={subset_ctrl.seat} | "
                      + " ".join(f"{c}:{CLASS_SHORT[int(c)]}×{int(_cnt[int(c)])}"
                                 for c in subset_ctrl.pool if _cnt[int(c)] > 0), flush=True)
            if goal_ctrl is not None:
                # ⭐ **A1 的逐 iter 读数**：本 iter 的目标分布、逐类 n_avail（判据①的分母）、
                #    每个出现过的目标**实际加到 logits 的 5 个关键值**（目标/父类/HOLD/DOWN/闪）。
                _grec = goal_ctrl.iter_record(buf, goal_pick, goal_p_eff)
                lb_rec = {"logit_bonus_mode": "goal", **_grec}
                append_goal_bias_classes_csv(out_dir, it=it, rec=_grec,
                                             macro=list(policy.macro_classes))
                for _c in sorted({int(g) for g in goal_pick.values()
                                  if g is not None and g != GOAL_CTRL_TOKEN}):
                    _e = goal_ctrl.entries[_c]
                    _k5 = goal_key_logits({**_e, "target": int(_c)})
                    print(f"[train]   A1 目标 {_c}:{_e['name']} × "
                          f"{_grec['goal_bias_goal_cnt'][_c]} 局 ⇒ **实际加到 logits**："
                          + " ".join(f"{k}={v:+.3f}" for k, v in _k5.items()), flush=True)
                if goal_ctrl.ctrl_entry is not None:
                    _ce = goal_ctrl.ctrl_entry
                    _cb = np.asarray(_ce["bias"], dtype=np.float64)
                    print(f"[train]   A1 {GOAL_CTRL_TOKEN}（伪目标，无目标项/父类项）× "
                          f"{_grec['goal_bias_ctrl_cnt']} 局 ⇒ **实际加到 logits**："
                          + " ".join(f"{nm}({c})={float(_cb[goal_ctrl.macro.index(int(c))]):+.3f}"
                                     for nm, c in GOAL_KEY_CLASSES), flush=True)
                print(f"[train]   goal-bias: p={goal_p_eff:.4f} | 本 iter 目标局 "
                      f"{_grec['goal_bias_n_biased']}/{_grec['goal_bias_n_games']} = "
                      f"{_grec['goal_bias_bias_pct']:.1f}% | seat={goal_ctrl.seat} | 分布 "
                      + " ".join((f"{c}:{CLASS_SHORT[int(c)]}×{_grec['goal_bias_goal_cnt'][c]}"
                                  if not isinstance(c, str) else
                                  f"{GOAL_CTRL_TOKEN}×{_grec['goal_bias_ctrl_cnt']}")
                                 for c in goal_ctrl.pool)
                      + f" | **每组局数** " + " ".join(f"{k}×{v}"
                                                      for k, v in _grec["goal_bias_group_cnt"].items())
                      + f" | n_avail(L2)={_grec['goal_bias_n_avail_l2']} | 池子逐类 n_avail/"
                        f"n_chosen "
                      + " ".join(f"{c}:{CLASS_SHORT[int(c)]}="
                                 f"{_grec['goal_bias_n_avail'][goal_ctrl.entries[c]['slot']]}/"
                                 f"{_grec['goal_bias_n_chosen'][goal_ctrl.entries[c]['slot']]}"
                                 for c in goal_ctrl.pool if not isinstance(c, str)), flush=True)
                print("[train]   A1 逐局目标: "
                      + " ".join(f"g{int(g)}:"
                                 f"{'-' if v is None else (v if isinstance(v, str) else CLASS_SHORT[int(v)])}"
                                 for g, v in sorted(goal_pick.items())), flush=True)
                # ── **两个退火**的逐 iter 读数（默认关 ⇒ 一行都不打）────────────────────
                if goal_ctrl.anneal or goal_ctrl.eta_anneal:
                    _pi = goal_ctrl.last_p_info
                    _msg = f"[train]   A1 退火 t={it}/{max(int(args.iters) - 1, 1)} |"
                    if goal_ctrl.anneal:
                        # `N_j` = **累计执行次数**（hit，真正参与 w/门控）；`d` = 累计抽中局数（诊断）
                        _nh = _pi.get("n_hit") or {}
                        _nd = _pi.get("n_draw") or {}
                        _tok = " ".join(
                            f"{k}:N={_nh.get(k, 0)},d={_nd.get(k, 0)},"
                            + ("w=—" if _pi.get("gated") else
                               f"w={_pi['w'].get(k, float('nan')):.4g}")
                            + f",av={goal_ctrl.avail_rate.get(k, 1.0):.4f}"
                            for k in goal_ctrl.pool)
                        if _pi.get("gated"):        # 门控期：p 冻结在起点（Σw 不参与算术）
                            _msg += (f" **p_eff={goal_p_eff:.4f}（门控期：冻结在 p_high，"
                                     f"不衰减）**（C=C0={goal_ctrl.last_c:.4g}；{_tok}）|")
                        else:
                            _msg += (f" **p_eff={goal_p_eff:.4f}**（C(t)={goal_ctrl.last_c:.4g}"
                                     + (f" Σw={_pi['w_sum']:.4g} " if _pi else " ")
                                     + _tok + "）|")
                    if goal_ctrl.gate:
                        _g = goal_ctrl.last_gate or {}
                        if goal_ctrl.t_open is None:
                            _msg += (f" 门控**未开**（min_j N_j(执行)={_g.get('min_n')} < "
                                     f"K={goal_ctrl.k_min}，还差 {_g.get('short')}；对照 min_j "
                                     f"N_j(抽中)={_g.get('min_draw')}）"
                                     f"⇒ p 冻结；安全阀 t={_g.get('t_fb')} |")
                        elif _g.get("opened_now"):
                            _why = ("**门控未达标，按 fallback 强制退火**"
                                    if goal_ctrl.gate_fallback_fired
                                    else f"覆盖率达标 min_j N_j(执行)={_g.get('min_n')} >= "
                                         f"K={goal_ctrl.k_min}")
                            _msg += (f" **门控打开 t_open={goal_ctrl.t_open}**（{_why}）"
                                     f"⇒ anchor={goal_ctrl.gate_anchor:.4f}、剩余窗口 "
                                     f"{max(int(args.iters) - 1 - goal_ctrl.t_open, 1)} iter |")
                        else:
                            _uu = (float(min(max(it - goal_ctrl.t_open, 0),
                                             max(int(args.iters) - 1 - goal_ctrl.t_open, 1)))
                                   / float(max(int(args.iters) - 1 - goal_ctrl.t_open, 1)))
                            _msg += (f" 门控已开 t_open={goal_ctrl.t_open}"
                                     + ("（**fallback 强制**）" if goal_ctrl.gate_fallback_fired else "")
                                     + f"、u={_uu:.3f}、min_j N_j(执行)={_g.get('min_n')} |")
                    _msg += (f" **η_eff/η_table={goal_ctrl.last_eta_scale:.4f}**"
                             f"（η_table→η_eff："
                             + " ".join(f"{c}:{goal_ctrl.entries[c]['eta']:g}→"
                                        f"{goal_ctrl.entries[c]['eta'] * goal_ctrl.last_eta_scale:.4g}"
                                        for c in sorted(goal_ctrl.entries)
                                        if c in goal_ctrl.pool and not isinstance(c, str))
                             + "）| **实际目标分布** none="
                             f"{_grec['goal_bias_none_pct']:.1f}% "
                             + " ".join(f"{k}={100.0 * v / max(_grec['goal_bias_n_games'], 1):.1f}%"
                                        for k, v in _grec["goal_bias_group_cnt"].items()
                                        if k != "none")
                             + f" | n_avail(L2)={_grec['goal_bias_n_avail_l2']}")
                    print(_msg, flush=True)
            if lb_ctrl is not None:
                _macro_lb = list(policy.macro_classes)
                lb_rec = {**lb_ctrl.stats(), **lb_ctrl.adoption(buf, _macro_lb)}
                append_logit_bonus_csv(out_dir, {**lb_rec, "iter": it}, macro=_macro_lb)
                _top_lb = lb_rec["logit_bonus_top"]
                print(f"[train]   logit-bonus: λ={lb_ctrl.lam:g} f={lb_ctrl.fname} "
                      f"one_sided={int(lb_ctrl.one_sided)} "
                      f"scope={lb_ctrl.scope} | f max={lb_rec['logit_bonus_f_max']:+.5f} "
                      f"mean={lb_rec['logit_bonus_f_mean']:+.5f} | "
                      f"**bias** max={lb_rec['logit_bonus_bias_max']:+.3f} "
                      f"min={lb_rec['logit_bonus_bias_min']:+.3f} "
                      f"|mean|={lb_rec['logit_bonus_bias_abs_mean']:.3f} logits "
                      f"（只看可用项：max={lb_rec['logit_bonus_bias_avail_max']:+.3f} "
                      f"min={lb_rec['logit_bonus_bias_avail_min']:+.3f}）| ΣN={lb_rec['logit_bonus_N_sum']}",
                      flush=True)
                print("[train]   被抬最多: "
                      + " / ".join(f"{t['cls']}:{class_semantics(t['cls'])}"
                                   f"f{t['f']:.3f}→bias{t['bias_max']:+.2f}"
                                   f"N{t['n']}占比{t['share_pct']:.1f}%采纳{t['adopt_pct']:.1f}%"
                                   for t in _top_lb), flush=True)
                lb_ctrl.add_hist(hist)          # ← 本 iter 结束 ⇒ 下一次 freeze 用这份计数

            # ① B1 回归检查：**CPU + 子样本**（`logp_old` 是 CPU 前向产的 ⇒ 1e-6 才只反映下标错位）
            ep0_cpu: dict[str, Any] = {"dev": float("nan"), "n": 0}
            ep0_dev = None
            log: dict[str, Any] = {"clip_frac": float("nan"), "approx_kl": float("nan"),
                                   "ratio_p99": float("nan"), "entropy": float("nan"),
                                   "ratio_p50": float("nan"), "loss_pi": float("nan"),
                                   "grad_norm": None, "adv_mean": float("nan"),
                                   "adv_std": float("nan"), "adv_mean_seat0": float("nan"),
                                   "adv_mean_seat1": float("nan"), "adv_std_seat0": float("nan"),
                                   "adv_std_seat1": float("nan"), "adv_mean_seat0_eff": float("nan"),
                                   "adv_mean_seat1_eff": float("nan"), "seat_imbalance": 0.0,
                                   "aux_lambda": float(args.aux_lambda), "aux_abs_sum": 0.0,
                                   "r_abs_sum": 0.0, "aux_over_r": 0.0, "aux_mode": "collect-only",
                                   "n": n_dec, "epochs": 0,
                                   "n_minibatch": int(args.minibatch),
                                   # **M14**：critic/GAE 的字段（collect-only 时也保持 schema 完整）
                                   "critic": str(args.critic), "gae_lam": float(args.gae_lam),
                                   "loss_v": None, "explained_var": None,
                                   "v_mean": None, "v_std": None, "clip_vloss": None,
                                   "ret_norm": bool(int(args.ret_norm)), "ret_std": None,
                                   "vf_detach": bool(int(args.vf_detach)),
                                   "sigma": None, "v_target_std": None,
                                   "loss_v_scaled": None, "vf_grad_ratio": None,
                                   "adv_mean_scaled": None, "adv_std_scaled": None}
            log["class_adv_raw"] = []
            if str(args.cf_adv_mode) != "off":
                _cf_rows = [(int(g.get("game_id", -1)), int(r[0]), int(r[1]), r[2])
                            for g in stats for r in (g.get("cf_advantage_samples") or [])]
                _cf_raw = [float(r[3]) for r in _cf_rows if r[3] is not None]
                _cf_cls: dict[str, int] = {}
                _bc = buf.tensors()
                _bkeys: dict[tuple[int, int, int], list[int]] = {}
                for _i, (_g, _s, _r) in enumerate(zip(_bc["game_id"].tolist(),
                                                       _bc["seat"].tolist(),
                                                       _bc["round"].tolist())):
                    _bkeys.setdefault((int(_g), int(_s), int(_r)), []).append(_i)
                _stats_gids = {int(g["game_id"]) for g in stats if "game_id" in g}
                _buffer_gids = {key[0] for key in _bkeys}
                if _stats_gids != _buffer_gids:
                    raise ValueError("collect-only counterfactual stats do not cover buffer games: "
                                     f"stats-only={sorted(_stats_gids - _buffer_gids)[:8]}, "
                                     f"buffer-only={sorted(_buffer_gids - _stats_gids)[:8]}")
                for _g, _s, _r, _v in _cf_rows:
                    _key = (_g, _s, _r)
                    _matches = _bkeys.get(_key, ())
                    if len(_matches) != 1:
                        raise ValueError(f"collect-only counterfactual key={_key} joined "
                                         f"{len(_matches)} buffer rows; expected exactly one")
                    _cls = int(policy.macro_classes[int(_bc["macro_id"][_matches[0]])])
                    _cf_cls[str(_cls)] = _cf_cls.get(str(_cls), 0) + 1
                log.update({
                    "cf_advantage_mode": str(args.cf_adv_mode),
                    "cf_advantage_samples": len(_cf_rows),
                    "cf_advantage_coverage": len(_cf_rows) / float(max(n_dec, 1)),
                    "cf_advantage_seat_coverage": {
                        "0": sum(r[1] == 0 for r in _cf_rows),
                        "1": sum(r[1] == 1 for r in _cf_rows)},
                    "cf_advantage_class_coverage": _cf_cls,
                    "cf_advantage_raw_mean": float(np.mean(_cf_raw)) if _cf_raw else None,
                    "cf_advantage_raw_std": float(np.std(_cf_raw)) if _cf_raw else None,
                    "cf_advantage_raw_min": float(np.min(_cf_raw)) if _cf_raw else None,
                    "cf_advantage_raw_max": float(np.max(_cf_raw)) if _cf_raw else None,
                    "cf_advantage_seconds": sum(float(g.get("cf_advantage_seconds", 0.0))
                                                 for g in stats),
                    "cf_advantage_branches": sum(int(g.get("cf_advantage_branches", 0))
                                                  for g in stats),
                })
            prof = None
            if not bool(args.collect_only):
                t0 = time.perf_counter()
                ep0_cpu = epoch0_ratio_dev(policy, buf, device="cpu", k=int(args.epoch0_rows),
                                           minibatch=min(int(args.epoch0_rows), int(args.minibatch))
                                           if policy.arch == "hybrid" or policy.quiet_future else int(args.epoch0_rows),
                                           aux_lam=float(args.aux_lambda), clip=float(args.clip),
                                           ent_coef=float(args.ent_coef),
                                           lr_head=float(args.lr_head),
                                           gamma=float(args.gamma),
                                           lam=float(args.gae_lam), seed=int(args.seed),
                                           logit_bonus=lb_frozen)
                # ② 全 buffer 在**update 设备**上的 epoch0 偏差（诊断：混了 CPU-vs-GPU 数值差）
                if bool(args.epoch0_on_update_device):
                    ep0_dev = epoch0_ratio_dev(policy, buf, device=str(device),
                                               k=10 ** 9, minibatch=int(args.minibatch),
                                               aux_lam=float(args.aux_lambda), clip=float(args.clip),
                                               ent_coef=float(args.ent_coef),
                                               lr_head=float(args.lr_head),
                                               gamma=float(args.gamma),
                                               lam=float(args.gae_lam), seed=int(args.seed),
                                               logit_bonus=lb_frozen)
                t_epoch0 = time.perf_counter() - t0
                # ③ 真 update（update 设备）
                t0 = time.perf_counter()
                log = trainer.update(buf, epochs=int(args.epochs), minibatch=int(args.minibatch),
                                    clip=float(args.clip), ent_coef=float(args.ent_coef),
                                    lr_head=float(args.lr_head), aux_lam=float(args.aux_lambda),
                                    gamma=float(args.gamma), lam=float(args.gae_lam),
                                    critic=str(args.critic),
                                    vf_coef=float(args.vf_coef),
                                    clip_vloss=(None if float(args.clip_vloss) <= 0.0
                                                else float(args.clip_vloss)),
                                    ret_norm=bool(int(args.ret_norm)),
                                    vf_detach=bool(int(args.vf_detach)),
                                    engine="cpp_native",
                                    logit_bonus=lb_frozen,
                                    cf_advantage_mode=str(args.cf_adv_mode),
                                    cf_advantage_stats=stats,
                                    update_decisions_per_iter=int(args.update_decisions_per_iter),
                                    update_decisions_seed=(int(args.seed) + int(it)
                                                           if int(args.update_decisions_per_iter) else None),
                                    # **注入 r_aux 之前的那一列**（= 纯环境奖励）⇒ `adv_std_env`
                                    # 才是"不含 r_aux"的口径（剂量带护栏的分母）。没开奖励时是 None
                                    # ⇒ 与改动前逐位相同。
                                    reward_env=_r_true_for_update)
                t_update = time.perf_counter() - t0
                if bool(args.profile):
                    prof = decompose_update_cost(policy, buf, device=str(device),
                                                 minibatch=int(args.minibatch), seed=int(args.seed))
            else:
                t_epoch0 = t_update = 0.0
                # 只采集：仍报"若 update 一次要多久"的拆解（不 step，不占 GPU 时间太多）
                if bool(args.profile):
                    prof = decompose_update_cost(policy, buf, device=str(device),
                                                 minibatch=int(args.minibatch), seed=int(args.seed))
            gts = (gates_from_log(log, epoch0_dev=float(ep0_cpu["dev"]),
                                 illegal=illegal, hold_pct=hold_pct,
                                 hold_baseline=float(args.hold_baseline))
                  if not bool(args.collect_only) else {k: None for k in GATE_SPEC})
            per_game = {k: float(hist[k]) / max(len(stats), 1) for k in range(NUM_CLASSES)}
            diag = aggregate_diagnostics(stats, n_dec)
            # ── 两个"进攻性/伤害"读数（比局长干净；局长在 vs rv4 上胜局≈负局，不能当强度代理）──
            #    `dmg_dealt_per_game`：己方对敌方基地造成的总伤害（HP）= 50 − hp_opp_final；
            #    `hp_net_per_round`：自己掉血的速率 = (hp_us_final − 50) / rounds（负 = 在挨打）。
            #    自对弈两座位对称 ⇒ 对每局两个座位各算一次再平均。
            dmg, net = [], []
            for s in stats:
                hp = list(s.get("hp_final") or [50, 50])
                rd = max(int(s.get("rounds", 1)), 1)
                for me in (0, 1):
                    dmg.append(50.0 - float(hp[1 - me]))
                    net.append((float(hp[me]) - 50.0) / rd)
            dmg_dealt = float(np.mean(dmg)) if dmg else float("nan")
            hp_net_round = float(np.mean(net)) if net else float("nan")
            _ct = buf.tensors()
            g_abs_mean = float(compute_returns(
                {**_ct, "reward": _ct["reward"] + float(args.aux_lambda) * _ct["q_center"]}
            ).abs().mean())
            del _ct          # ⚠️ 必须放掉（否则 `buf.release()` 时共享内存还有导出的视图 ⇒ 关不掉）
            sampler.stop()             # ← 峰值覆盖"采集 + 组装 + epoch0 + update"整个 iter
            mem = sampler.summary()
            rec = {
                "iter": it, "decisions": n_dec, "games": len(stats),
                "seat0_games": len(stats),       # 自对弈：每局两座位都打 ⇒ = games
                # ⚠️ **有效独立样本量 ≈ 局数**（同一局的 491 个决策高度相关；动作信号占比 ~5%）
                #    ⇒ 梯度噪声看这个数，不看 decisions
                "independent_units": len(stats),
                "n_chunks_per_epoch": int(np.ceil(n_dec / max(int(args.minibatch), 1))),
                "ipc_overhead_s": float(rtime.get("ipc_overhead_s", float("nan"))),
                "busy_per_worker_s": float(rtime.get("busy_per_worker_s", float("nan"))),
                "worker_rss_mb": worker_rss,
                # **M13**：buffer 的内存口径（copy vs prealloc、fp32 vs fp16）
                "buffer_mode": str(args.buffer_mode),
                "board_dtype": str(getattr(buf, "board_dtype", args.board_dtype)),
                "prealloc_ipc": (str(args.prealloc_ipc)
                                 if str(args.buffer_mode) == "prealloc" else None),
                "collect_play_s": float(rtime.get("play_s", float("nan"))),
                "collect_alloc_s": float(rtime.get("alloc_s", float("nan"))),
                "collect_dump_s": float(rtime.get("dump_s", float("nan"))),
                "prealloc_verified_games": int(rtime.get("verified_games", 0)),
                "rss_mb_after_alloc": float(rtime.get("rss_mb_after_alloc", float("nan"))),
                "rss_mb_after_dump": float(rtime.get("rss_mb_after_dump", float("nan"))),
                "profile": prof,
                # 固定局面下的**策略分布**（与 `class_hist` 互补；探针集不可用则为 None）
                "probe": _probe_rec(policy, probe_set, device=str(device)),
                "engine": sorted({s["engine"] for s in stats}),
                "pos_source": pos_source(), "train_scope": args.train_scope,
                "arch": str(getattr(policy, "arch", "bb")),
                "head_mlp": int(getattr(policy, "head_mlp", 0) or 0),
                "n_params": int(sum(p.numel() for p in policy.parameters())),
                "trainable_params": int(sum(p.numel() for p in policy.parameters()
                                            if p.requires_grad)),
                "bn_modules": int(bn_count(policy)),
                "lambda": float(args.aux_lambda), "aux_mode": log.get("aux_mode"),
                "gamma": float(args.gamma),
                "head_stats": bool(policy.head_stats), "device": dev_name,
                # 奖励/回报
                # ⚠️ `r_sum_per_game` 原来是 Σ_seat0 + Σ_seat1 ⇒ **构造上恒为 0**（两座位反对称、
                #    每局 Σr 精确互为相反数）。改成：**分座位** + `mean|G|`（见 `g_abs_mean`）。
                "r_sum_per_game": float(np.mean([s["r_env_sum_seat0"] for s in stats]
                                                or [0.0])),          # 座位 0 的净比分变化
                "r_sum_per_game_seat1": float(np.mean([s["r_env_sum_seat1"] for s in stats]
                                                      or [0.0])),
                "r_abs_sum_per_game": float(np.mean([s["r_env_abs_sum"] for s in stats]
                                                    or [0.0])),      # 每局 Σ|r|（两座位合计）
                "G_mean": log["adv_mean"], "G_std": log["adv_std"],
                # `mean|G_eff|`：**不会被两座反对称抵消**的"每决策回报量级"读数（`G_mean` 恒 ≈0）
                "G_abs_mean": g_abs_mean,
                "dmg_dealt_per_game": dmg_dealt, "hp_net_per_round": hp_net_round,
                # γ<1 的时间偏差体检（分段 advantage；见 `adv_by_third`）
                "adv_thirds": adv_by_third(buf, gamma=float(args.gamma),
                                           aux_lam=float(args.aux_lambda)),
                "v_pred_mean": log.get("v_mean"), "v_pred_std": log.get("v_std"),
                "explained_var": log.get("explained_var"),
                # **M14**：critic / GAE 的口径与读数（`critic=none` 时后四个恒为 None）
                "critic": str(args.critic), "gae_lam": float(args.gae_lam),
                "vf_coef": float(args.vf_coef),
                "clip_vloss": (None if float(args.clip_vloss) <= 0.0
                               else float(args.clip_vloss)),
                "V_mean": log.get("v_mean"), "V_std": log.get("v_std"),
                "loss_v": log.get("loss_v"),
                # **M14b**：回报归一化的读数（`ret_norm=0` 时全为 None）
                "ret_norm": bool(int(args.ret_norm)),
                "vf_detach": bool(int(args.vf_detach)),
                "ret_std": log.get("ret_std"), "sigma": log.get("sigma"),
                "v_target_std": log.get("v_target_std"),
                "loss_v_scaled": log.get("loss_v_scaled"),
                "vf_grad_ratio": log.get("vf_grad_ratio"),
                "adv_std_scaled": log.get("adv_std_scaled"),
                "adv_mean": log["adv_mean"], "adv_std": log["adv_std"],
                "class_adv_raw": log.get("class_adv_raw", []),
                #: **只用 r_env 算的 adv std**（剂量带护栏的分母；`critic=none` 时是 None）
                "adv_std_env": log.get("adv_std_env"),
                "adv_mean_seat0": log["adv_mean_seat0"], "adv_mean_seat1": log["adv_mean_seat1"],
                "adv_std_seat0": log["adv_std_seat0"], "adv_std_seat1": log["adv_std_seat1"],
                "adv_mean_seat0_eff": log["adv_mean_seat0_eff"],
                "adv_mean_seat1_eff": log["adv_mean_seat1_eff"],
                "seat_imbalance": log["seat_imbalance"],
                "seat_sign_opposite": log.get("seat_sign_opposite"),
                "seat_eff_same_sign": log.get("seat_eff_same_sign"),
                # PPO 读数
                "ratio_p50": log["ratio_p50"], "ratio_p99": log["ratio_p99"],
                "clip_frac": log["clip_frac"], "approx_kl": log["approx_kl"],
                "entropy": log["entropy"], "loss_pi": log["loss_pi"],
                "grad_norm": log["grad_norm"], "lr": float(args.lr_head),
                "aux_lambda": log["aux_lambda"], "aux_abs_sum": log["aux_abs_sum"],
                "r_abs_sum": log["r_abs_sum"], "aux_over_r": log["aux_over_r"],
                # 行为读数（D-M2-6）
                "class_hist": [int(x) for x in hist_rows],
                "class_hist_of_buffer": [int(x) for x in hist],
                # **B**：升级跳转直方图（`--no-upg-hist` ⇒ 这几个键都不出现，键集合不变）
                #  ⭐ 2026-11-27：加 **`upg_sniper`** = `upg_trans_hist["2:23"]`（QUICK→SNIPER 次数）。
                #     以前**只有** `goal_bias_games.csv` 有这一列，`train.jsonl` 没有 ⇒ 逐 iter 读不到，
                #     容易被误读成"字段恒为 0"（实测 CSV 的 Σ 是对的：E25e = 244 = 6.10/iter）。
                #     现在两处口径**同一个真源**（都是 `upg_trans_hist["2:23"]` 求和）。
                **(dict(upg_trans_hist=upg_iter, upg_l1=int(upg_l1), upg_l2=int(upg_l2),
                        upg_sniper=int(upg_iter.get("2:23", 0)),
                        upg_pulse=int(upg_iter.get("3:32", 0)),
                        upg_producer_root=int(upg_prod_root), upg_cls_hits=int(upg_cls_hits),
                        upg_hist_mismatch=int(upg_mismatch))
                   if C.upg_hist_enabled() else {}),
                # ⭐ **coin shaping 的读数**（`β_c=0` ⇒ 恒 0 / None ⇒ 与改动前一致）
                "coin_shape_beta": float(args.coin_shape_beta),
                "coin_shape_target": float(args.coin_shape_target),
                "coin_shape_sum": float(sum(float(s.get("coin_shape_sum", 0.0)) for s in stats)),
                "coin_shape_hit_pct": (100.0 * float(sum(int(s.get("n_coin_shape_hit", 0))
                                                         for s in stats)) / max(n_dec, 1)
                                       if float(args.coin_shape_beta) > 0.0 else None),
                "coin_shape_ratio_pct": (
                    None if float(args.coin_shape_beta) <= 0.0 else
                    100.0 * float(sum(float(s.get("coin_shape_sum", 0.0)) for s in stats))
                    / max(float(sum(float(s.get("r_env_abs_sum", 0.0)) for s in stats)), 1e-9)),
                "hold_pct": hold_pct,
                "downgrade_pct": 100.0 * float(hist_rows[DOWNGRADE_CLS]) / max(n_dec, 1),
                "build_per_game": per_game[0], "lightning_per_game": per_game[17],
                "demolish_per_game": per_game[DOWNGRADE_CLS],
                # 局面长度 + 塔存活时间（判据③；`tower_life_*` 由 collect 记，逐游戏取均值）
                "rounds_per_game": float(np.mean([float(g.get("rounds", np.nan))
                                                 for g in stats])) if stats else float("nan"),
                "tower_life_mean": float(np.nanmean([float(g.get("tower_life_mean", np.nan))
                                                    for g in stats])) if stats else float("nan"),
                "tower_life_n_per_game": float(np.nanmean([float(g.get("tower_life_n", np.nan))
                                                          for g in stats])) if stats else float("nan"),
                "tower_born_per_game": float(np.nanmean([float(g.get("n_tower_born", np.nan))
                                                        for g in stats])) if stats else float("nan"),
                # ── 4 项机制诊断（零成本、只读；见 `aggregate_diagnostics`）──
                **diag,
                # 闸门 / 耗时 / 内存
                "ratio_dev_max_epoch0": float(ep0_cpu["dev"]),
                "ratio_dev_max_epoch0_n": int(ep0_cpu["n"]),
                "ratio_dev_max_epoch0_cpu": float(ep0_cpu["dev"]),
                "ratio_dev_max_epoch0_device": (None if ep0_dev is None
                                                else float(ep0_dev["dev"])),
                "gates": gts, "gates_pass": int(sum(1 for v in gts.values() if v)),
                "wall_rollout_s": rtime["total_s"], "wall_epoch0_s": t_epoch0,
                "wall_train_s": t_update, "wall_iter_s": time.perf_counter() - t_it,
                "decisions_per_s": n_dec / max(rtime["total_s"], 1e-9),
                "update_decisions_per_s": int(log.get("update_sample_n", n_dec))
                                           * int(args.epochs) / max(t_update, 1e-9),
                "buffer_mb": bbytes["total_mb"], "buffer_mb_board": bbytes["board"] / 1e6,
                "rss_mb_before": rss0, "rss_mb_after_rows": rss_rows, "rss_mb_after": rss1,
                # **M13**：峰值 & 最小可用内存（后台 0.25 s 轮询；固定点采样抓不到组装瞬间）
                "rss_mb_peak": float(mem.get("rss_main_peak_mb", float("nan"))),
                "worker_rss_mb_peak": float(mem.get("rss_children_peak_mb", float("nan"))),
                "rss_mb_total_peak": float(mem.get("rss_total_peak_mb", float("nan"))),
                "mem_avail_mb_min": float(mem.get("mem_avail_min_mb", float("nan"))),
                "cuda_alloc_mb_before": cuda0[0], "cuda_reserved_mb_before": cuda0[1],
                "n": log["n"], "epochs": log["epochs"], "n_minibatch": log["n_minibatch"],
            }
            if int(args.update_decisions_per_iter):
                rec.update({"update_decisions_per_iter": int(args.update_decisions_per_iter),
                            "n_full": log["n_full"],
                            "update_sample_n": log["update_sample_n"],
                            "update_sample_n_seat0": log["update_sample_n_seat0"],
                            "update_sample_n_seat1": log["update_sample_n_seat1"],
                            "update_sample_seed": log["update_sample_seed"],
                            "update_optimizer_steps": log["update_optimizer_steps"]})
            if args.cf_adv_mode != "off":
                rec.update({name: value for name, value in log.items()
                            if name.startswith("cf_advantage_")})
            if _ex_dose_log:
                # `r_aux_std/adv_std` 只能在 update 之后算（`adv_std` 是 update 的读数）⇒ 这里补。
                # 口径与 E20/E21 的标定表**同一个**（`_e21_dose_table.py` 用的就是这个比值）。
                _ra_std = explore_rec.get("explore_r_aux_std")
                _adv_std = log.get("adv_std")
                explore_rec["explore_dose_std_pct"] = (
                    None if (_ra_std is None or _adv_std is None
                             or not np.isfinite(float(_adv_std)) or float(_adv_std) == 0.0)
                    else 100.0 * float(_ra_std) / float(_adv_std))
                if explore_rec.get("explore_dose_ratio_pct") is None and _ex_ratio is not None:
                    explore_rec["explore_dose_ratio_pct"] = 100.0 * float(_ex_ratio)
            # ── **闭环 β 的参考更新**（`--explore-beta-loop`；默认 0 ⇒ 下面只算不生效）──
            #    记下"本 iter 结束时"的 `adv_std_env`：`iter0` 的那份当分母基准，
            #    下一 iter 用**上一次**的值当分子（当前 iter 的值在 β 决定时还不知道）。
            _ae_now = log.get("adv_std_env")
            if (_ae_now is not None and np.isfinite(float(_ae_now)) and float(_ae_now) > 0.0):
                if _adv_env0 is None:
                    _adv_env0 = float(_ae_now)
                _adv_env_prev = float(_ae_now)
            if int(args.explore_beta_loop) and explore_counter is not None:
                explore_rec["explore_beta_loop_scale"] = float(_loop_scale)
                explore_rec["explore_beta_loop_ref"] = (None if _adv_env0 is None else _adv_env0)
                explore_rec["explore_beta_loop_target_pct"] = float(_loop_target)
            # ── **剂量带护栏**（`--explore-dose-band-pct`；默认空 ⇒ 不检查）──────────────
            #   指标 = `100·r_aux_std / adv_std_env`，`adv_std_env` = **只用 r_env 算的 adv std**
            #   （已加在 `ppo_v3.update()` 的 log 里）。2026-11-26 起**弃用** `Σ|r_aux|/Σ|r_true|`
            #   当护栏：那个比值在"奖励稠密、真实奖励稀疏"时天然失真（E22 的 iter0 = 360% 并非过剂量）。
            if explore_counter is not None and str(args.explore_dose_band_pct).strip():
                _band = parse_dose_band(args.explore_dose_band_pct)
                _ra2 = explore_rec.get("explore_r_aux_std")
                _ae = log.get("adv_std_env")
                _pct_env = (None if (_ra2 is None or _ae is None
                                     or not np.isfinite(float(_ae)) or float(_ae) == 0.0)
                            else 100.0 * float(_ra2) / float(_ae))
                explore_rec["explore_dose_std_env_pct"] = _pct_env     # 诊断（带护栏开的臂才有）
                explore_rec["explore_dose_ratio_agg_pct"] = (
                    None if _ex_ratio is None else 100.0 * float(_ex_ratio))   # 诊断（保留但不当护栏）
                # 闭环收敛期豁免（前 N 个 iter 不查；N=0 ⇒ 逐位不变）
                if int(it) >= int(args.explore_dose_band_skip_iters):
                    explore_dose_band_check(_pct_env, _band, it=it, beta=_beta,
                                            fname=str(args.explore_f))
            # ⭐ 2026-11-27：`explore_dose_std_env_pct` **恒定写**（以前只有开带护栏/闭环时才写 ⇒
            #   E33 那种"常数 β、无闭环"的臂完全没有这条线，只能手算 `100·r_aux_std/adv_std_env`）。
            #   公式与闭环内部完全一致 ⇒ 同一个量，只是不再依赖别的开关。
            if "explore_dose_std_env_pct" not in explore_rec:
                _ra4 = explore_rec.get("explore_r_aux_std")
                _ae4 = log.get("adv_std_env")
                explore_rec["explore_dose_std_env_pct"] = (
                    None if (_ra4 is None or _ae4 is None or not np.isfinite(float(_ae4))
                             or float(_ae4) == 0.0)
                    else 100.0 * float(_ra4) / float(_ae4))
            # ── **闭环 mode 2 的状态更新**：记下本 iter 实测的 dose 与实际用的 β ────────
            #    （不依赖 `--explore-dose-band-pct`：护栏关着也要能记，否则闭环没输入）
            if int(args.explore_beta_loop) == 2 and explore_counter is not None:
                _ra3 = explore_rec.get("explore_r_aux_std")
                _ae3 = log.get("adv_std_env")
                if (_ra3 is not None and _ae3 is not None and np.isfinite(float(_ae3))
                        and float(_ae3) > 0.0):
                    _dose_prev = 100.0 * float(_ra3) / float(_ae3)
                    _beta_prev = float(_beta)
                    if "explore_dose_std_env_pct" not in explore_rec:
                        explore_rec["explore_dose_std_env_pct"] = _dose_prev
            rec.update(explore_rec)          # **M53**：β==0 时全是 None（schema 与改动前一致 + 4 个新键）
            rec.update(lb_rec)               # **变体 B**：λ==0 时 `lb_rec` 是空 dict ⇒ 键集合不变
            if stats and "train_seat" in stats[0]:
                rec["single_seat_games"] = [
                    {k: game[k] for k in ("seed", "game_id", "train_seat", "opponent_policy",
                                          "training_decisions", "terminal", "hp_final", "winner", "wall_s",
                                          "external_wait_s", "external_decisions") if k in game}
                    for game in stats
                ]
            # ① 先还内存（`prealloc` 的 buffer 就是共享内存/预分配块本身；不 release 会随 iter 累加）
            buf.release() if hasattr(buf, "release") else None
            del buf
            gc.collect()
            if int(bool(args.cuda_empty_cache)) and torch.cuda.is_available():
                # ⚠️ CPU 侧 `del` 之后 **CUDA caching allocator 仍占着** 上一 iter 的 buffer 块；
                # 而 buffer 每 iter 变大（决策数随 HOLD 上升）⇒ 旧块无法复用 ⇒ reserved **单调涨**
                # （M2a 实测 2.0→5.0 GB / 5 iter ⇒ 60 iter 的 M2b 必 OOM）。这里把空块还给驱动。
                torch.cuda.empty_cache()
            cuda_after = cuda_mb()
            rec["rss_mb_end"] = rss_mb()
            rec["cuda_alloc_mb_end"], rec["cuda_reserved_mb_end"] = cuda_after
            logs.append(rec)
            with open(jsonl, "a", encoding="utf-8") as fh:
                # ⚠️ 2026-11-27：**先清洗 NaN/Inf**（换 None），再 `allow_nan=False` 写盘
                # ⇒ 不会产出非法 JSON 字面量（`NaN`/`Infinity`），下游（看板）不会 500。
                fh.write(json.dumps(sanitize_nonfinite(rec), ensure_ascii=False,
                                    allow_nan=False) + "\n")
            print(f"\n[train] iter {it}: {n_dec} 决策 / {len(stats)} 局 / buffer "
                  f"{bbytes['total_mb']:.0f} MB / rollout {rtime['total_s']:.1f}s "
                  f"({rec['decisions_per_s']:.0f} 决策/秒) / epoch0 {t_epoch0:.1f}s / update "
                  f"{t_update:.1f}s / RSS {rss0:.0f}→{rss1:.0f}→{rec['rss_mb_end']:.0f} MB / "
                  f"cls {gts}", flush=True)
            if int(args.update_decisions_per_iter):
                print(f"[train]   update sample={rec['update_sample_n']}/{rec['n_full']} rows; "
                      f"seats={rec['update_sample_n_seat0']}/{rec['update_sample_n_seat1']}; "
                      f"seed={rec['update_sample_seed']}; optimizer_steps={rec['update_optimizer_steps']}",
                      flush=True)
            non = np.nonzero(hist_rows)[0]
            print("[train]   class_hist = " + " ".join(
                f"{int(i)}:{class_semantics(int(i))}={int(hist_rows[i])}" for i in non), flush=True)
            print_gates("[train]  ", gts, {
                "ratio_epoch0": f"{rec['ratio_dev_max_epoch0']:.2e}",
                "clip_frac": f"{rec['clip_frac']:.4g}", "approx_kl": f"{rec['approx_kl']:.4g}",
                "ratio_p99": f"{rec['ratio_p99']:.4f}", "entropy": f"{rec['entropy']:.4f}",
                "decoder": f"{illegal} 非法", "hold_pct": f"{hold_pct:.1f}%"})
            if int(args.ckpt_every) > 0 and (it + 1) % int(args.ckpt_every) == 0:
                # **探索/偏置状态**（审计 Y5）：与权重一起存，续训才不爆表。
                # 只在开了探索/偏置时是非空 dict；否则 `None` ⇒ ckpt 里多一个 `None` 字段（老代码忽略）。
                _es = (explore_state_snapshot(explore_counter, goal_ctrl,
                                              iters_done=int(it) + 1, t_open1=_ex_t_open,
                                              adv_env0=_adv_env0,
                                              mode=str(args.explore_f),
                                              beta_loop=int(args.explore_beta_loop))
                       if (explore_counter is not None or goal_ctrl is not None) else None)
                if _es is not None:
                    # 人类可读的 sidecar（便于检查/手改；真源仍是 ckpt）
                    (out_dir / "explore_state.json").write_text(
                        json.dumps(_es, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                p = save_ckpt(out_dir / f"iter{it + 1:04d}.pt", policy,
                              meta={"iter": it + 1, "train_scope": args.train_scope,
                                    "aux_lambda": float(args.aux_lambda), "log": rec,
                                    "warm_prior": (warm_info or {}).get("prior"),
                                    "board_dtype": str(args.board_dtype),
                                    "gamma": float(args.gamma),
                                    "gae_lam": float(args.gae_lam),
                                    "vf_coef": float(args.vf_coef),
                    "ret_norm": int(args.ret_norm), "vf_detach": int(args.vf_detach),
                                    "explore_state": _es,
                                    "ckpt_path": args.ckpt})
                print(f"[train]   ckpt → {p}" + ("（含 explore_state）" if _es else ""), flush=True)
    finally:
        pool.close()

    # ④ ckpt 往返自检（存一次 → load → 断言 4 个标签 + logits 逐位）
    rt = None
    if args.ckpt_roundtrip:
        rt = ckpt_roundtrip(policy, out_dir / "ckpt_roundtrip.pt", device=str(device),
                            meta={"iter": int(args.iters), "train_scope": args.train_scope,
                                  "aux_lambda": float(args.aux_lambda),
                                  "warm_prior": (warm_info or {}).get("prior"),
                                  "board_dtype": str(args.board_dtype),
                                  "gamma": float(args.gamma),
                                  "gae_lam": float(args.gae_lam),
                                  "vf_coef": float(args.vf_coef),
                    "ret_norm": int(args.ret_norm), "vf_detach": int(args.vf_detach),
                                  "ckpt_path": args.ckpt})
        print(f"[train] ckpt 往返：{rt['checks']}；logits max|Δ| = {rt['logits_max_dev']:.1e}；"
              f"scope={rt['train_scope']} λ={rt['aux_lambda']} head_stats={rt['head_stats']} "
              f"encoder_hash={rt['encoder_hash']}", flush=True)
    # **收尾 ckpt**（同上：探索状态一起存；`iters_done` = 最后一个跑完的 iter）
    _es_end = (explore_state_snapshot(explore_counter, goal_ctrl,
                                      iters_done=(int(logs[-1]["iter"]) + 1 if logs else int(_it_begin)),
                                      t_open1=_ex_t_open, adv_env0=_adv_env0,
                                      mode=str(args.explore_f),
                                      beta_loop=int(args.explore_beta_loop))
               if (explore_counter is not None or goal_ctrl is not None) else None)
    if _es_end is not None:
        (out_dir / "explore_state.json").write_text(
            json.dumps(_es_end, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    save_ckpt(out_dir / f"iter{int(args.iters):04d}.pt", policy,
              meta={"iter": int(args.iters), "train_scope": args.train_scope,
                    "aux_lambda": float(args.aux_lambda), "log": logs[-1] if logs else None,
                    "warm_prior": (warm_info or {}).get("prior"),
                    "board_dtype": str(args.board_dtype),
                    "gamma": float(args.gamma),
                    "gae_lam": float(args.gae_lam),
                    "vf_coef": float(args.vf_coef),
                    "ret_norm": int(args.ret_norm), "vf_detach": int(args.vf_detach),
                    "explore_state": _es_end, "ckpt_path": args.ckpt})

    # ⑤ 汇总
    total_wall = time.perf_counter() - t_start
    tot_dec = int(sum(l["decisions"] for l in logs))
    n_fail = sum(1 for l in logs if any(v is False for v in l["gates"].values()))
    summary = {
        "iters": len(logs), "total_decisions": tot_dec, "wall_s": total_wall,
        "decisions_per_s": tot_dec / max(total_wall, 1e-9),
        "rollout_s": sum(l["wall_rollout_s"] for l in logs),
        "update_s": sum(l["wall_train_s"] for l in logs),
        "epoch0_s": sum(l["wall_epoch0_s"] for l in logs),
        "iters_with_failed_gate": n_fail,
        "device": dev_name, "train_scope": args.train_scope, "lambda": args.aux_lambda,
        "explore_beta": float(args.explore_beta), "explore_f": str(args.explore_f),
        # **两个 M 分开记**（2026-11-26 改名）：M1 量纲 = 次数（管形状）、M2 量纲 = iter（管时机）
        "explore_f_M1": float(args.explore_f_M),
        "goal_bias_anneal_shape": str(args.goal_bias_anneal_shape),
        "goal_bias_anneal_M2": float(args.goal_bias_anneal_M),
        # ⚠️ 2026-11-26（审计 R2②的兄弟 / G5）：这里原来也是 goal-bias 的 ε；改成**奖励真正用的**
        #    （`explore_beta_eps_used` 单一真源）。没分家时值不变 ⇒ 旧产物口径不变。
        "explore_eps": float(_ex_eps), "explore_scope": str(args.explore_scope),
        "games_per_iter": int(args.games_per_iter), "workers": int(args.workers),
        "warm_start": (warm_info or {}).get("top"), "warm_probe": probe,
        "ckpt_roundtrip": rt,
        "gates_all_pass": {k: ("FAIL" if any(l["gates"][k] is False for l in logs)
                               else ("N/A" if all(l["gates"][k] is None for l in logs) else "PASS"))
                           for k in GATE_SPEC},
    }
    if str(args.cf_adv_mode) != "off":
        summary["cf_adv_mode"] = str(args.cf_adv_mode)
    if args.explore_beta_end is not None:      # 只在开了衰减时出现（β=0/不衰减 ⇒ 键集合不变）
        summary["explore_beta_end"] = float(args.explore_beta_end)
    if args.explore_beta_eps is not None:      # 只在 ε 分家时出现（默认 None ⇒ 键集合不变）
        summary["explore_beta_eps"] = float(args.explore_beta_eps)
        summary["explore_beta_eps_used"] = float(_ex_eps)      # 奖励真正用的（新名字，审计 R2）
        summary["goal_bias_eps"] = float(args.explore_eps)     # goal-bias 的（新名字，审计 R2）
    if _ex_f_shift != 0:                       # 只在开了 f-shift 时出现（默认 0 ⇒ 键集合不变）
        summary["explore_f_shift"] = int(_ex_f_shift)
    if _ex_dose_mode != EXPLORE_DOSE_MODE_DEFAULT:    # 只在非 cum 时出现
        summary["explore_dose_mode"] = str(_ex_dose_mode)
        if _ex_dose_mode == "window":
            summary["explore_window"] = int(_ex_window)
        if _ex_dose_mode == "adapt" and explore_counter is not None:
            summary["explore_n_bar0"] = explore_counter.n_bar0
    if float(args.explore_dose_min_pct) > 0.0:
        summary["explore_dose_min_pct"] = float(args.explore_dose_min_pct)
    if _ex_gate_on:                            # **M53 覆盖门控**（K2==0 ⇒ 键集合不变）
        summary["explore_beta_gate"] = {
            "min_count": int(_ex_gate_k),
            "focus_classes": [int(policy.macro_classes[s]) for s in _ex_focus],
            "focus_all": bool(not _ex_focus),
            "gate_eta_scale": bool(int(args.explore_beta_gate_eta_scale)),
            "beta0": float(args.explore_beta),
            "beta_end": (None if args.explore_beta_end is None
                         else float(args.explore_beta_end)),
            "t_open": (None if _ex_t_open is None else int(_ex_t_open)),
            "formula": ("min_j N_j(被执行次数) < K2 ⇒ β_eff ≡ β0；达标后 "
                        "u=(t−t_open)/(T−1−t_open) 线性 β0→β_end"
                        "（t_open=T−1 ⇒ 直接取 β_end）"),
        }
    if float(args.logit_bonus_lambda) > 0.0:    # **变体 B**：λ=0 ⇒ 键集合不变（schema 与改动前一致）
        summary["logit_bonus_lambda"] = float(args.logit_bonus_lambda)
        summary["logit_bonus_eps"] = float(args.explore_eps)
        summary["logit_bonus_scope"] = str(args.explore_scope)
        summary["logit_bonus_f"] = str(args.logit_bonus_f)
        summary["logit_bonus_one_sided"] = bool(int(args.logit_bonus_one_sided))
        summary["logit_bonus_counts_from_jsonl"] = str(args.logit_bonus_counts_from_jsonl)
    if subset_ctrl is not None:                 # **变体 C**：p==0 ⇒ 键集合不变
        summary.update(subset_ctrl.summary())
    if goal_ctrl is not None:                   # **A1**：p==0 ⇒ 键集合不变
        summary.update(goal_ctrl.summary())
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(f"\n[train] 汇总：{json.dumps({k: v for k, v in summary.items() if k != 'ckpt_roundtrip'}, ensure_ascii=False)}",
          flush=True)
    print(f"[train] 日志 {jsonl}；summary {out_dir / 'summary.json'}", flush=True)
    C.live_progress.clear(_live_path)      # 跑完就把实时进度删掉（看板立刻不显示那张卡）
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
