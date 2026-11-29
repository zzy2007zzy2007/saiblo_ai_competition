"""M35 臂 **P3**：真 BASE + **`AZAI_POSPIN=mc_quiet_ppo`**（候选类 = PPO 类分布 top-3）。

与 `az_bridge_ai_truebase.py` **逐字相同**，唯一差别是 `AZAI_POSPIN`（mc_quiet → mc_quiet_ppo）
+ `AZAI_POSPIN_PPO_TOPK=3`。阶段 1 的打分/`MC_CELLS`/阶段 2 的 flat rollout **全部不动**，
只把"参与采样/仲裁的类集合"从 `_econ_rank[0]`（1 个类）换成 **PPO 的 top-3 类**。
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
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "mc_quiet_ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    # ── P3 的两条差别 ──────────────────────────────────────────────────────
    "AZAI_POSPIN_PPO_TOPK": "3",
    "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,clsrange",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] P3 MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"MC_CELLS={os.environ.get('AZAI_MC_CELLS')} EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}",
      file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet_ppo"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
