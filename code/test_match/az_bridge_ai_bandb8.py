"""M36 臂 **BAN_DB8**：真 BASE + `AZAI_BAN_DOWNGRADE_BUILDING=8`（**建龄 < 8 回合的塔不许被拆**）。

动机（父任务 2026-11-21，今晚主线病灶）：
* unified（2026-11-01 考古）：**值网给"降级退款"打正分** ⇒ 55% 建塔 3 回合内被自己降级
  ⇒ 终局金币 56 vs 235 ⇒ 血差 +21.5 → +0.25；
* P3b（今晚）：PPO 爱降级 + 多 op 束 ⇒ 每回合建 2 拆 2 ⇒ **终局金币 12.5、Δhp −33.5**；
* BASE 赢：HOLD 78% ⇒ 终局金币 227-245。
⇒ **同一个病：打分函数奖励"拆塔退钱"** ⇒ 治它要**直接约束这个行为**。

实现：`az_bridge_ai.py` 的 `AZAI_BAN_DOWNGRADE_BUILDING=R`（默认 0 = 完全不动）
* **后置否决式**：搜索仍会提议 `DOWNGRADE_TOWER`，若目标塔**建龄 < R** ⇒ 本回合改发**空束**；
* 计数 `mech_ban_downgrade`（= 被否决次数）⇒ **必报"否决率 = mech_ban_downgrade / 总决策"**
  （>30% ⇒ 大半时间在跟搜索对抗 ⇒ 结论要打折；5-15% ⇒ 精准干预）。

⚠️ 与 M29 的 PPO 侧开关 `AZAI_PPO_V3_BAN_DOWNGRADE_BUILDING` **语义对齐、实现不同**（那边是候选过滤）。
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
    # ── 唯一差别 ──────────────────────────────────────────────────────────
    "AZAI_BAN_DOWNGRADE_BUILDING": "8",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,ban_downgrade",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] BAN_DB8 MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"BAN_DOWNGRADE_BUILDING={os.environ.get('AZAI_BAN_DOWNGRADE_BUILDING')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet", "BAN_DB8 必须 POSPIN=mc_quiet（防继承链静默变化）"
assert os.environ["AZAI_BAN_DOWNGRADE_BUILDING"] == "8"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
