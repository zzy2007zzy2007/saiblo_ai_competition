"""M45 两臂公共 BASE：**PPO 一阶段 + v2-UCB 二阶段**，只切"类先验开/关"。

设计（用户 2026-11-22 明确）：
* 阶段 1 = **PPO 菜单**（`AZAI_POSPIN=ppo`，ckpt=E3/iter0150、top-1、建塔位置用 s1hp 打分）
  —— 与 M44 的挑战臂完全一致（M44: vs rv4 **16/16**、vs BASE 镜像 **11/16**）；
* 阶段 2 = **v2-UCB（per-decision）**：`AZAI_FLAT_SPARSE_UCB=1` + `AZAI_SPARSE_UCB_PERDECISION=1`；
* **唯一变量** = UCB 树的**类先验**：
    - `prior`   = 蒸馏自 PPO 的小 MLP `checkpoints/ppo_cls_prior_statsmlp_distilled.pt`
                  （teacher 非 HOLD 上 top-1 **96.9%**、KL 0.0159、成本 +2%）、`PRIOR_MODE=prob`
    - `noprior` = `PRIOR_MODE=uniform`（无先验；**不是**拿当年那个 4.4% 一致率的烂 MLP 当对照）
⇒ 主对比 = **prior vs noprior**（16 局镜像）⇒ 只隔离"一个**有意义的**先验对 UCB 树有没有用"。

⚠️ 与 M36 的区别（别混）：
* M36 = 阶段 1 用 mc_quiet，B/A1 两臂比"旧先验 vs 蒸馏先验"；
* **M45 = 阶段 1 用 PPO，两臂比"有先验 vs 无先验"**。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

PPO_CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"
DISTILLED = "checkpoints/ppo_cls_prior_statsmlp_distilled.pt"

BASE = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4", "AZAI_SAMPLE_MULT": "15",
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    # ── 阶段 1 = PPO 菜单（与 M44 一致；ckpt 必须显式给，默认值已废除）──
    "AZAI_POSPIN_PPO_CKPT": PPO_CKPT,
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
    # ── 阶段 2 = v2-UCB（per-decision）──
    "AZAI_FLAT_SPARSE_UCB": "1",
    "AZAI_SPARSE_UCB_PERDECISION": "1",
    # ── 护栏 ──
    "AZAI_EXPECT_MECH": "pospin,cand_fn,sparse_ucb,perdecision",
}

ARMS = {
    "prior": {"AZAI_SPARSE_UCB_PRIOR_MODE": "prob",
              "AZAI_SPARSE_UCB_PRIOR_CKPT": DISTILLED},
    "noprior": {"AZAI_SPARSE_UCB_PRIOR_MODE": "uniform"},
}


def build(arm: str) -> dict:
    if arm not in ARMS:
        raise SystemExit(f"未知臂 {arm!r}（只有 {sorted(ARMS)}）")
    cfg = dict(BASE)
    cfg.update(ARMS[arm])
    for k, v in cfg.items():
        os.environ[k] = v
    for k in ("AZAI_VERIFY", "AZAI_TRACE"):
        os.environ.setdefault(k, "1")
    print(f"[arm] M45-{arm} MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
          f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
          f"UCB={os.environ.get('AZAI_FLAT_SPARSE_UCB')} "
          f"PERDECISION={os.environ.get('AZAI_SPARSE_UCB_PERDECISION')} "
          f"PRIOR_MODE={os.environ.get('AZAI_SPARSE_UCB_PRIOR_MODE')} "
          f"PRIOR_CKPT={os.environ.get('AZAI_SPARSE_UCB_PRIOR_CKPT', '<无>')} "
          f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
    assert os.environ["AZAI_MODE"] == "pos-only", "两臂都必须 pos-only"
    assert os.environ["AZAI_POSPIN"] == "ppo", "两臂的阶段 1 都必须是 PPO 菜单"
    assert os.environ["AZAI_FLAT_SPARSE_UCB"] == "1", "两臂的阶段 2 都必须是稀疏 UCB"
    assert os.environ["AZAI_SPARSE_UCB_PERDECISION"] == "1", "必须 per-decision（v2 修复版）"
    assert "e3_long" in os.environ["AZAI_POSPIN_PPO_CKPT"], "PPO ckpt 必须是 E3（防静默回退）"
    if arm == "prior":
        assert Path(_REPO / DISTILLED).is_file(), f"先验 ckpt 不存在: {DISTILLED}"
    return cfg


def main(arm: str) -> int:
    build(arm)
    import az_bridge_ai
    return az_bridge_ai.main()
