"""SDK arm: E3 top-1 classes plus full-legal adaptive critic K8 positioning."""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
POLICY = "training_history/ppo_v3_e3_long/iter0150.pt"
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
for path in (POLICY, CRITIC):
    if not (ROOT / path).is_file():
        raise SystemExit(f"missing checkpoint: {path}")

CONFIG = {
    "AZAI_PPO_CKPT": POLICY,
    "AZAI_PPO_TEMP": "0",  # The historical E3 critic arm also uses top-1.
    "AZAI_PPO_POS_SOURCE": "adaptive_flat",
    "AZAI_PPO_DEVICE": "cpu",
    "AZAI_PPO_V3_POS_MAX_MS": "20000",
    "AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE": "critic",
    "AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT": CRITIC,
    "AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH": "8",
    "AZAI_PPO_V3_ADAPTIVE_B_PER_CAND": "16",
    "AZAI_PPO_V3_ADAPTIVE_BETA": os.environ.get("AZAI_ADAPTIVE_BETA_TEST", "5"),
    "AZAI_PPO_V3_ADAPTIVE_B_CAP": "1024",
    "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS": "1,4,8",
    "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH": "0",
    "AZAI_PPO_V3_ADAPTIVE_PREFIX": "1",
    "AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE": "full",
    "AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES": "100000",
    "AZAI_FLAT_PROB_MODE": "const",
    "AZAI_FLAT_ACT_PROB": "1",
}
os.environ.update(CONFIG)
print(f"[arm] adaptive_critic_k8 policy={POLICY} critic={CRITIC} "
      f"class=top1 positions=all-legal beta={CONFIG['AZAI_PPO_V3_ADAPTIVE_BETA']} "
      "batch=8 sparse=1,4,8 "
      "opponent_p=1 prefix=full", file=sys.stderr, flush=True)

# The protocol adapter captures stdout.buffer during import; do not redirect
# stdout or import a different bridge before this line.
from ppo_v3_ai import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
