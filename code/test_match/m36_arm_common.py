"""M36 三臂的**公共 BASE**（真 BASE + v2-UCB 阶段 2），只换**类先验 MLP**。

`docs/m36_ucb_prior_20261121.md`：UCB 树有"小 state-only MLP 类先验"模式
（`AZAI_SPARSE_UCB_PRIOR_CKPT`，默认 `training_history/qnet_action/stats_mlp_bce_e30.pt`）。
旧先验在 teacher 的**非 HOLD 动作**上一致率只有 **4.4%**（≈瞎猜）；蒸馏版
`checkpoints/ppo_cls_prior_statsmlp_distilled.pt` 是 **96.9%**（KL 0.0159、成本 +2%）。
⇒ "当年 MLP 先验没用"很可能只是**那个 MLP 本身太烂**。

三臂（阶段 1 全同 = `MODE=pos-only` + `POSPIN=mc_quiet` + `MC_CELLS=4`；阶段 2 全是 v2-UCB）：
* **B**  = UCB + **旧先验**（`stats_mlp_bce_e30.pt`）
* **A1** = UCB + **蒸馏先验**（`ppo_cls_prior_statsmlp_distilled.pt`）
* **A2** = UCB + **`PRIOR_MODE=uniform`**（无先验，诊断"先验到底有没有影响"）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4", "AZAI_SAMPLE_MULT": "15",
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "mc_quiet", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    # ── 阶段 2 = v2-UCB（per-decision）────────────────────────────────────
    "AZAI_FLAT_SPARSE_UCB": "1",
    "AZAI_SPARSE_UCB_PERDECISION": "1",
    # ── 护栏 ──────────────────────────────────────────────────────────────
    "AZAI_EXPECT_MECH": "pospin,mc_cell,sparse_ucb,perdecision",
}

OLD_PRIOR = "training_history/qnet_action/stats_mlp_bce_e30.pt"
DISTILLED = "checkpoints/ppo_cls_prior_statsmlp_distilled.pt"

ARMS = {
    "B":  {"AZAI_SPARSE_UCB_PRIOR_MODE": "prob", "AZAI_SPARSE_UCB_PRIOR_CKPT": OLD_PRIOR},
    "A1": {"AZAI_SPARSE_UCB_PRIOR_MODE": "prob", "AZAI_SPARSE_UCB_PRIOR_CKPT": DISTILLED},
    "A2": {"AZAI_SPARSE_UCB_PRIOR_MODE": "uniform",
           "AZAI_SPARSE_UCB_PRIOR_CKPT": OLD_PRIOR},
}


def build(arm: str) -> dict:
    cfg = dict(BASE)
    cfg.update(ARMS[arm])
    for k, v in cfg.items():
        os.environ[k] = v
    for k in ("AZAI_VERIFY", "AZAI_TRACE"):
        os.environ.setdefault(k, "1")
    print(f"[arm] M36-{arm} MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
          f"UCB={os.environ.get('AZAI_FLAT_SPARSE_UCB')} PERDECISION={os.environ.get('AZAI_SPARSE_UCB_PERDECISION')} "
          f"PRIOR_MODE={os.environ.get('AZAI_SPARSE_UCB_PRIOR_MODE')} "
          f"PRIOR_CKPT={os.environ.get('AZAI_SPARSE_UCB_PRIOR_CKPT')} "
          f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
    assert os.environ["AZAI_MODE"] == "pos-only"
    assert os.environ["AZAI_FLAT_SPARSE_UCB"] == "1"
    assert os.environ["AZAI_SPARSE_UCB_PERDECISION"] == "1"
    return cfg


def main(arm: str) -> int:
    build(arm)
    import az_bridge_ai
    return az_bridge_ai.main()
