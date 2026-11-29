"""M36 臂 **A1**：v2-UCB + 蒸馏先验 `ppo_cls_prior_statsmlp_distilled.pt`（见 `m36_arm_common.py` / `docs/m36_ucb_prior_20261121.md`）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from m36_arm_common import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main("A1"))
