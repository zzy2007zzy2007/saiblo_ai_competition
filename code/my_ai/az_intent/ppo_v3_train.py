"""PPO v3 · **M2a —— 训练主循环**（常驻 worker 池 + GPU update + 类头热启动 + 逐 iter 闸门/JSONL）。

设计：`docs/ppo_design_20261117.md` §7.0（**D-M2-1 ~ D-M2-6**）、§7.1/7.2/7.3（更新写法与闸门）、
§10.1（日志字段）、§9（对手池，M2a 未启用）；M1 读数：`docs/ppo_v3_m1_20261118.md`。

## 本文件落地的 M2 决定

| # | 决定 | 代码 |
|---|---|---|
| **D-M2-1** | **raw obs 是唯一真源**（board/stats fp32 + avail_mask + cls + logp_old + r_env + q_center）；`emb` 只在 `--emb-cache` 时存，且带 `encoder_hash`，hash 变了自动作废 | `buffer_bytes` / `_emb_cache` 注释见 §"emb 缓存" |
| **D-M2-2** | **aux 只算一次**：rollout 存 λ-free `q_center`，update 乘 λ | `ppo_v3.Cols` + `PPOTrainer.update(aux_lam=λ)` |
| **D-M2-3** | **常驻 worker 池**（spawn 只付一次） | `ppo_v3_collect.ResidentPool` |
| **D-M2-4** | **update 默认 GPU**；`--train-scope ∈ {head, head+last_block, full}`（默认 `head`） | `configure_train_scope` / `--device` |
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
import os
import sys
import time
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
    BAN_ENV, DOWNGRADE_CLS, POS_SOURCE_ENV, banned_classes, class_semantics, pos_source)

CKPT_FORMAT = "ppo_v3_ckpt/1"
BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.LayerNorm)
TRAIN_SCOPES = ("head", "head+last_block", "full")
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
    for mod in policy.modules():
        if isinstance(mod, BN_TYPES):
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
    bad = [type(m).__name__ for m in policy.modules()
           if isinstance(m, BN_TYPES) and (m.training or m.momentum is not None)]
    if bad:
        raise RuntimeError(f"有 {len(bad)} 个归一化层没冻住（{set(bad)}）⇒ P1 会复发")


def configure_train_scope(policy: Policy, scope: str) -> dict[str, Any]:
    """按 `--train-scope` 设 `requires_grad`；**任何 scope 都先 `freeze_bn`**。

    * `head`：只训 `class_head`（D-M2-4 默认）；
    * `head+last_block`：+ `enc.resblocks[-1]` 的非归一化参数；
    * `full`：+ 整个骨干的非归一化参数（`lr_backbone` 生效；解冻判据见 §7.0 D-M2-4c）；
    * **M2c `arch="small"`：强制 `full`**（小 CNN 从零训 ⇒ 没有"冻骨干"这回事，也没有 BN 可冻）；
    * **M14 `critic=vsmall`**：value head 在**每一档 scope 都要可训**（否则 critic 永远学不到东西、
      而 `loss_v` 还会照常打印 —— 那是最坏的一种"看起来在跑"）。并断言它的 BN 数 = 0。
    """
    arch = str(getattr(policy, "arch", "bb"))
    if arch == "small" and scope != "full":
        print(f"[train] ⚠️ arch=small 从零训 ⇒ train_scope 强制 full（收到 {scope}）", flush=True)
        scope = "full"
    if scope not in TRAIN_SCOPES:
        raise ValueError(f"--train-scope 只能是 {TRAIN_SCOPES}，收到 {scope!r}")
    for p in policy.parameters():
        p.requires_grad_(False)
    for p in policy.class_head.parameters():
        p.requires_grad_(True)
    # **M9**：残差 MLP 头的支路也必须可训（否则 `--head-mlp 64` 只是多了一堆冻结参数）
    head_mlp_res = getattr(policy, "class_head_mlp", None)
    if head_mlp_res is not None:
        for p in head_mlp_res.parameters():
            p.requires_grad_(True)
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
    if arch == "small":
        for p in policy.enc.parameters():          # 小骨干全量可训（内部**没有** BN）
            p.requires_grad_(True)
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
    pol = C.build_policy({**spec, "head_mlp": ck_head_mlp, "critic": ck_critic},
                         blob["policy_state"], seed=0)
    upgraded = False
    if want > ck_head_mlp:                                # 0 ⇒ 64：升级（线性头原样保留 + 零初始化残差）
        pol.add_head_mlp(want)
        upgraded = True
    critic_upgraded = False
    if want_critic != ck_critic:                          # none ⇒ vsmall：原地加 value head（只加旁路）
        pol.add_value_head(seed=0)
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
    return pol, meta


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
    with torch.no_grad():
        a = policy({"board": board, "stats": stats})
        b = pol2({"board": board, "stats": stats})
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
    """取 `k` 行的子 buffer（**只用于 epoch0 的 B1 回归检查**；不动训练用的那份）。"""
    cols = buf.tensors()
    n = int(cols["reward"].shape[0])
    if k >= n:
        return buf
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(n, generator=g)[: int(k)]
    return RolloutBuffer.from_arrays({k2: v[idx] for k2, v in cols.items()})


def epoch0_ratio_dev(policy: Policy, buf: RolloutBuffer, *, device: str = "cpu",
                     k: int = 1024, minibatch: int = 1024, aux_lam: float | None = None,
                     clip: float = 0.2, ent_coef: float = 0.01, lr_head: float = 3e-4,
                     gamma: float = 1.0, lam: float = 1.0, seed: int = 0) -> dict[str, Any]:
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
                    gamma=float(gamma), lam=float(lam), engine="cpp_native")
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
    return {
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
    avail = cols["avail_mask"][idx].to(device)
    mid = cols["macro_id"][idx].to(device)
    hidden = int(getattr(policy, "enc").LATENT_DIM) if hasattr(policy.enc, "LATENT_DIM") else 16

    def _sync():
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    out: dict[str, float] = {"n": float(n)}
    with torch.no_grad():
        _sync(); t0 = _t.perf_counter()
        be, se = policy.encode_parts(board, stats)               # CNN 前向
        _sync(); out["cnn_fwd_s"] = _t.perf_counter() - t0
        _sync(); t0 = _t.perf_counter()
        # 用 `head_logits`（= 线性头 + **M9** 残差支路）：否则 `--head-mlp 64` 的额外成本会被漏算
        policy.head_logits(torch.cat([be, se], dim=-1) if policy.head_stats else be)   # 头前向
        _sync(); out["head_fwd_s"] = _t.perf_counter() - t0
        _sync(); t0 = _t.perf_counter()
        logp = masked_log_softmax(policy({"board": board, "stats": stats}), avail)  # 整条前向
        _sync(); out["full_fwd_s"] = _t.perf_counter() - t0
    # 头反传 + Adam（train_scope=head 时唯一有梯度的地方）
    opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=0.0)
    _sync(); t0 = _t.perf_counter()
    lp = masked_log_softmax(policy({"board": board, "stats": stats}), avail)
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


def resolve_device(flag: str) -> tuple[torch.device, str]:
    """`--device auto|cpu|cuda` ⇒ `(device, 实际名字)`；cuda 不可用 ⇒ **回退 CPU 并打警告**。"""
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
    ap.add_argument("--train-scope", default="head", choices=TRAIN_SCOPES)
    ap.add_argument("--arch", default="bb", choices=("bb", "small"),
                    help="bb = 冻结大骨干 + 3k 头（M2a 现状）；small = **从零训的小 CNN**"
                         "（~56k 参数、零 BN，M2c；train_scope 自动 full）")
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
    ap.add_argument("--resume", default="", help="从 ppo_v3_ckpt 续训")
    ap.add_argument("--collect-only", action="store_true",
                    help="只采集 + 建 buffer + 报内存/耗时（不跑 epoch0/update）——测 128 局上限用")
    # **M13**：buffer 内存（128 局/iter 的前提）
    ap.add_argument("--buffer-mode", default="prealloc", choices=C.BUFFER_MODES,
                    help="prealloc（默认）= **两阶段预分配**（worker 直接写进预分配列，零整表拷贝）；"
                         "copy = M12 的旧路径（rows 回主进程 + np.stack，**组装时多一份整表**，"
                         "留作对照：同 seed/同权重下两者必须**逐位相同**）")
    ap.add_argument("--board-dtype", default="fp32", choices=("fp32", "fp16"),
                    help="board 的 **buffer 存储**精度（默认 fp32）。fp16 在**编码时**量化、"
                         "rollout 与 update 吃同一份量化值（计算全程 fp32）；board 占 buffer 99%% ⇒ "
                         "128 局时 fp16 省一半内存")
    ap.add_argument("--prealloc-ipc", default="shm", choices=("shm", "stream"),
                    help="预分配路径的数据回传方式：shm（默认）= worker 直接写进**共享内存**里的"
                         "预分配列（board 常驻 ≈ 1×）；stream = 分块回传、主进程收到一块立刻写进"
                         "预分配列（峰值 ≈ 2×，共享内存不可用时的退路）")
    ap.add_argument("--prealloc-verify", type=int, default=1,
                    help="1（默认）= 写入后逐局核对指纹（worker 算源、主进程算目标切片）；抓到"
                         "偏移写错这类真问题，代价 ~1-2 s/iter")
    ap.add_argument("--save-buffer", default="",
                    help="把本 iter 的 buffer torch.save 到这里（冒烟时用来逐位比对 copy vs prealloc）")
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
    ap.add_argument("--minibatch", type=int, default=2048)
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
                         "100% 被裁剪）⇒ 骨干基本在学预测 V。`vf_detach=1` 需要 critic")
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
    # **M17**：永久 mask 掉某些类（**动作空间仍是 24 维** ⇒ 可从 m5_long/iter0200 resume）
    ap.add_argument("--ban-classes", default="",
                    help="逗号分隔的类号，**永不进入可用集**（如 `17` 禁闪电、`16` 禁拆塔）。"
                         "空 = 默认，逐位不变。⚠️ 动作空间不变（24 槽位）、ckpt 全兼容；不许 ban HOLD(23)")
    args = ap.parse_args(argv)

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
                        critic=str(args.critic), value_ch=args.vch, value_conv=args.vconv)
        resume_meta = {}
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
          f"ret_norm={int(args.ret_norm)}；vf_detach={int(args.vf_detach)}", flush=True)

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
    if args.probe_npz:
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
    logs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    try:
        for it in range(int(args.iters)):
            t_it = time.perf_counter()
            seeds = [int(args.seed) * 1_000_000 + it * 1000 + i
                     for i in range(int(args.games_per_iter))]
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
                        verify=bool(int(args.prealloc_verify)))
                    n_dec = len(buf)
                    rss_rows = float(rtime.get("rss_mb_after_play", rss_mb()))
                    worker_rss = float(rtime.get("children_rss_mb_after_play",
                                                 children_rss_mb()))
                else:                              # ── 旧路径（对照臂）──────────────────
                    rows, stats, rtime = pool.collect(
                        state_now, seeds, max_rounds=int(args.max_rounds), game_id0=it * 10000,
                        board_dtype=str(args.board_dtype), sort_by_game=True)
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
            except BaseException:                  # 采样线程是 daemon，但显式停掉更干净
                sampler.stop()
                raise
            bbytes = buffer_bytes(buf)
            rss1 = rss_mb()
            if args.save_buffer:
                print(f"[train] buffer → {C.save_buffer(buf, args.save_buffer)}"
                      f"（{args.buffer_mode}/{args.board_dtype}）", flush=True)
            hist = class_hist_from_buffer(buf, policy.macro_classes)
            hold_pct = 100.0 * hist[int(ROLLOUT_HOLD)] / max(n_dec, 1)
            illegal = int(sum(s.get("illegal", 0) for s in stats))
            hist_rows = np.sum([s["class_hist"] for s in stats], axis=0) if stats else hist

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
            prof = None
            if not bool(args.collect_only):
                t0 = time.perf_counter()
                ep0_cpu = epoch0_ratio_dev(policy, buf, device="cpu", k=int(args.epoch0_rows),
                                           minibatch=int(args.epoch0_rows),
                                           aux_lam=float(args.aux_lambda), clip=float(args.clip),
                                           ent_coef=float(args.ent_coef),
                                           lr_head=float(args.lr_head),
                                           gamma=float(args.gamma),
                                           lam=float(args.gae_lam), seed=int(args.seed))
                # ② 全 buffer 在**update 设备**上的 epoch0 偏差（诊断：混了 CPU-vs-GPU 数值差）
                if bool(args.epoch0_on_update_device):
                    ep0_dev = epoch0_ratio_dev(policy, buf, device=str(device),
                                               k=10 ** 9, minibatch=int(args.minibatch),
                                               aux_lam=float(args.aux_lambda), clip=float(args.clip),
                                               ent_coef=float(args.ent_coef),
                                               lr_head=float(args.lr_head),
                                               gamma=float(args.gamma),
                                               lam=float(args.gae_lam), seed=int(args.seed))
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
                                    engine="cpp_native")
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
                "hold_pct": hold_pct,
                "downgrade_pct": 100.0 * float(hist_rows[DOWNGRADE_CLS]) / max(n_dec, 1),
                "build_per_game": per_game[0], "lightning_per_game": per_game[17],
                "demolish_per_game": per_game[DOWNGRADE_CLS],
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
                "update_decisions_per_s": n_dec * int(args.epochs) / max(t_update, 1e-9),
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
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\n[train] iter {it}: {n_dec} 决策 / {len(stats)} 局 / buffer "
                  f"{bbytes['total_mb']:.0f} MB / rollout {rtime['total_s']:.1f}s "
                  f"({rec['decisions_per_s']:.0f} 决策/秒) / epoch0 {t_epoch0:.1f}s / update "
                  f"{t_update:.1f}s / RSS {rss0:.0f}→{rss1:.0f}→{rec['rss_mb_end']:.0f} MB / "
                  f"cls {gts}", flush=True)
            non = np.nonzero(hist_rows)[0]
            print("[train]   class_hist = " + " ".join(
                f"{int(i)}:{class_semantics(int(i))}={int(hist_rows[i])}" for i in non), flush=True)
            print_gates("[train]  ", gts, {
                "ratio_epoch0": f"{rec['ratio_dev_max_epoch0']:.2e}",
                "clip_frac": f"{rec['clip_frac']:.4g}", "approx_kl": f"{rec['approx_kl']:.4g}",
                "ratio_p99": f"{rec['ratio_p99']:.4f}", "entropy": f"{rec['entropy']:.4f}",
                "decoder": f"{illegal} 非法", "hold_pct": f"{hold_pct:.1f}%"})
            if int(args.ckpt_every) > 0 and (it + 1) % int(args.ckpt_every) == 0:
                p = save_ckpt(out_dir / f"iter{it + 1:04d}.pt", policy,
                              meta={"iter": it + 1, "train_scope": args.train_scope,
                                    "aux_lambda": float(args.aux_lambda), "log": rec,
                                    "warm_prior": (warm_info or {}).get("prior"),
                                    "board_dtype": str(args.board_dtype),
                                    "gamma": float(args.gamma),
                                    "gae_lam": float(args.gae_lam),
                                    "vf_coef": float(args.vf_coef),
                    "ret_norm": int(args.ret_norm), "vf_detach": int(args.vf_detach),
                                    "ckpt_path": args.ckpt})
                print(f"[train]   ckpt → {p}", flush=True)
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
    save_ckpt(out_dir / f"iter{int(args.iters):04d}.pt", policy,
              meta={"iter": int(args.iters), "train_scope": args.train_scope,
                    "aux_lambda": float(args.aux_lambda), "log": logs[-1] if logs else None,
                    "warm_prior": (warm_info or {}).get("prior"),
                    "board_dtype": str(args.board_dtype),
                    "gamma": float(args.gamma),
                    "gae_lam": float(args.gae_lam),
                    "vf_coef": float(args.vf_coef),
                    "ret_norm": int(args.ret_norm), "vf_detach": int(args.vf_detach), "ckpt_path": args.ckpt})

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
        "games_per_iter": int(args.games_per_iter), "workers": int(args.workers),
        "warm_start": (warm_info or {}).get("top"), "warm_probe": probe,
        "ckpt_roundtrip": rt,
        "gates_all_pass": {k: ("FAIL" if any(l["gates"][k] is False for l in logs)
                               else ("N/A" if all(l["gates"][k] is None for l in logs) else "PASS"))
                           for k in GATE_SPEC},
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(f"\n[train] 汇总：{json.dumps({k: v for k, v in summary.items() if k != 'ckpt_roundtrip'}, ensure_ascii=False)}",
          flush=True)
    print(f"[train] 日志 {jsonl}；summary {out_dir / 'summary.json'}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
