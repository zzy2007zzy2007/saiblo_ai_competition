"""M45 臂 **noprior**：PPO 一阶段 + v2-UCB 二阶段 + **无先验**（`PRIOR_MODE=uniform`）。

对照臂见 `az_bridge_ai_m45_prior.py`（蒸馏先验，`PRIOR_MODE=prob`）。
公共配置与理由在 `m45_ppo_ucb_common.py` 顶部。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m45_ppo_ucb_common as C  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(C.main("noprior"))
