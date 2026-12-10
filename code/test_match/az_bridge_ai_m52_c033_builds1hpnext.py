#!/usr/bin/env python3
"""C033 S1HP next extra: pinned M52 BUILD-only extra-candidate mirror arm."""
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
os.environ["AZAI_POSPIN_PPO_BUILD_EXTRA_MODE"] = "s1hp_next"
os.environ.pop("AZAI_POSPIN_PPO_BUILD_EXTRA_CKPT", None)
os.environ.pop("AZAI_POSPIN_PPO_BUILD_EXTRA_SHA256", None)

import az_bridge_ai_m52_criticleaf as m52  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(m52.az_bridge_ai.main())
