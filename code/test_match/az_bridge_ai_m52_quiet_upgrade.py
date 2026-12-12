#!/usr/bin/env python3
"""C051/C052: C002 plus one opt-in quiet-gated direct upgrade candidate."""
from __future__ import annotations

import os
import sys
from pathlib import Path

MODE = os.environ.get("AZAI_M52_QUIET_UPGRADE", "0").strip().lower()
if MODE not in {"0", "quiet", "ppo"}:
    raise ValueError("AZAI_M52_QUIET_UPGRADE must be 0, quiet, or ppo")
FROM_ROUND = int(os.environ.get("AZAI_M52_QUIET_UPGRADE_FROM_ROUND", "0"))
if FROM_ROUND < 0:
    raise ValueError("AZAI_M52_QUIET_UPGRADE_FROM_ROUND must be nonnegative")

# Pin the frozen deployment recipe used by the 48-root offline evaluation.
os.environ["AZAI_M52_ACTOR_CKPT"] = "training_history/ppo_v3_e3_long/iter0150.pt"
os.environ["AZAI_M52_ROLLOUTS"] = "64"
os.environ["AZAI_M52_HORIZON"] = "16"
os.environ["AZAI_M52_KPOS"] = "8"
os.environ["AZAI_M52_UCB1_C"] = "0"
os.environ["AZAI_FLAT_SPARSE_UCB"] = "0"
os.environ["AZAI_FLAT_CLASS_LOGP_BONUS_HP"] = "0"
os.environ["AZAI_C029_SNIPER_LEAF_BONUS_HP"] = "0"
os.environ["AZAI_LEAF_CRITIC_CKPT"] = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
os.environ["AZAI_LEAF_CRITIC_GAMMA"] = "0.99"
os.environ["AZAI_LEAF_CRITIC_HP_SCALE"] = "1.0"
os.environ["AZAI_POSPIN_PPO_HOLD"] = "1"
os.environ["AZAI_POSPIN_PPO_TOPK"] = "1"
os.environ["AZAI_POSPIN_PPO_KPOS"] = "8"
os.environ["AZAI_POSPIN_PPO_BUILD_SCORE"] = "s1hp"
os.environ["AZAI_S1HP_TOPK"] = "24"
os.environ["AZAI_S1HP_H"] = "32"
os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
os.environ["AZAI_S1HP_LEAF_SOURCE"] = "hp"
os.environ["AZAI_S1HP_TIEBREAK"] = "x"
os.environ["AZAI_PPO_V3_POS_RERANK"] = "0"
os.environ["AZAI_PPO_V3_CATALOG_TIEBREAK"] = "first"
os.environ["AZAI_PPO_V3_S1HP_REFUND_LAMBDA"] = "0"
os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"] = "0"
os.environ.pop("AZAI_M52_UCB1_BUDGET_ARMS", None)
for _key in tuple(os.environ):
    if _key.startswith("AZAI_ORACLE_"):
        os.environ.pop(_key, None)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import az_bridge_ai_m52_criticleaf as m52  # noqa: E402

print(f"[m52_quiet_upgrade] mode={MODE} N64/H16/G99 actor={m52.CKPT} "
      f"critic={m52.CRITIC_CKPT} gate=H16_idle_margin_gt_zero from_round={FROM_ROUND}",
      file=sys.stderr, flush=True)

if __name__ == "__main__":
    raise SystemExit(m52.az_bridge_ai.main())
