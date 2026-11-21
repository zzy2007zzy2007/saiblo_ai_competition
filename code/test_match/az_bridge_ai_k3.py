"""M35 臂 **K2**：真 BASE + **`AZAI_PIN_K=3`**（把"钉住的类"从 `_econ_rank[0]` 放宽到前 3）。

零代码改动（`pin_k` 早在 `bundle_mcts.py:503` 实现），只是把那个从没有效读数的开关跑起来
（`experiment_log.md:13380/13396` 的 `pin_k2_ab` 两次都因为机器清场作废）。

阶段 1 = mc_quiet（同一套候选/打分），**只把参与采样的类从 1 个放宽到 3 个**；
阶段 2 = BASE 的 flat rollout，一行不动。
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
    # ── K2 的唯一差别 ──────────────────────────────────────────────────────
    "AZAI_PIN_K": "3",
    "AZAI_EXPECT_MECH": "pospin,mc_cell",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] K2 MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PIN_K={os.environ.get('AZAI_PIN_K')} MC_CELLS={os.environ.get('AZAI_MC_CELLS')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_PIN_K"] == "3", "K2 臂必须 AZAI_PIN_K=3"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
