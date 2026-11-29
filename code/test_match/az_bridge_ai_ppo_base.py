"""M32 臂 **阶段1 = PPO 菜单**，其余 = 真·BASE（`AZAI_MODE=pos-only` + BASE 的全部常数）。

与 `az_bridge_ai_truebase.py` **逐字相同**，唯一差别：`AZAI_POSPIN=ppo`（候选菜单来自 PPO 类先验）。
`pos-only` 下 `pos_pin` 会被读到（`mc_quiet` 分支），但 `candidate_fn` 会在 `expand()` 里**先短路**
⇒ 阶段 1 完全由 PPO 菜单接管，阶段 2 仍是 BASE 的 flat rollout。

M33 护栏：`AZAI_EXPECT_MECH=cand_fn`（+ 也期望 `pospin` 分支被读到，因为 mode=pos-only）。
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
    # PPO 阶段 1 的旋钮
    "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_m5_long/iter0200.pt",
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
    # ── M33 护栏：本臂必须证明"PPO 菜单真的接管了"────────────────────────────
    "AZAI_EXPECT_MECH": "cand_fn",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MC_CELLS={os.environ.get('AZAI_MC_CELLS')} SKIP1={os.environ.get('AZAI_SKIP1')} "
      f"SPARSE_UCB={os.environ.get('AZAI_FLAT_SPARSE_UCB')!r} "
      f"PERDECISION={os.environ.get('AZAI_SPARSE_UCB_PERDECISION')!r} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only", "M32 两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "ppo", "挑战臂的 POSPIN 必须是 ppo"
assert not os.environ.get("AZAI_FLAT_SPARSE_UCB"), "M32 两臂都不开 SPARSE_UCB（那是 M31 的变量）"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
