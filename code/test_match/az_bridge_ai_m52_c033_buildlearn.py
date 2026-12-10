#!/usr/bin/env python3
"""C033 learned extra: pinned M52 BUILD-only extra-candidate mirror arm."""
from __future__ import annotations
import os
import sys

# Freeze C002/M52 BUILD scorer tie behavior before its module imports.
os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
os.environ["AZAI_S1HP_H"] = "32"
os.environ["AZAI_S1HP_TIEBREAK"] = "x"
os.environ["AZAI_POSPIN_PPO_HOLD"] = "1"
os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"] = "0"
os.environ["AZAI_LEAF_CRITIC_CKPT"] = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_MODE"] = "learned"
os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT"] = "training_history/expert_proposal_training_fix_20261210/best_validation_provisional.pt"
os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_SHA256"] = "aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e"

import az_bridge_ai_m52_criticleaf as m52  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(m52.az_bridge_ai.main())
