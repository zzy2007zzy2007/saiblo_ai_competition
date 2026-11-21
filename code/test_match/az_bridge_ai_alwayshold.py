"""M36 臂 **ALWAYS_HOLD**：真 BASE + `AZAI_ALWAYS_HOLD=1`（**把空束 `()` 恒加进候选**）。

历史（`docs/always_hold_ab_20261029.md`，打亚军本体、16 局/臂）：
| 臂 | 胜率 | 血量差 |
|---|---|---|
| A = `AZAI_ALWAYS_HOLD=1` | **25.0%**（4W-12L）| −13.44 |
| B = 现役 | 12.5%（2W-14L）| −18.44 |
⇒ **+12.5pp**（配对 +5.00，但 CI 跨 0 [−5.82,+15.82] ⇒ 当时判"不显著"，**未采纳**）
机制：`mc_quiet` 有 **22% 回合钉在非 HOLD** ⇒ 那些回合**被迫行动**；A 把 `()` 恒加进候选 ⇒
HOLD 率 **75.7% → 87.5%**。代码在 `az_bridge_ai.py`（`AZAI_ALWAYS_HOLD`，**默认 0 = 关**），
**现役 BASE 串里没有它**。

与今晚的证据同向：P3b（**排除** HOLD）⇒ −33 HP、0/8；K2（更多非 HOLD 类）⇒ 6.2%；
BASE（78% HOLD）⇒ 最强 ⇒ **"HOLD 的可得性"是关键变量**（用户的"少动"假说）。

判据：A ≥58% 且 Δhp−se>0 ⇒ **采纳**（一个环境变量）；≈50% ⇒ 记"不显著，与历史一致"。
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
    "AZAI_ALWAYS_HOLD": "1",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,always_hold",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] ALWAYS_HOLD MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"ALWAYS_HOLD={os.environ.get('AZAI_ALWAYS_HOLD')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet", "ALWAYS_HOLD 臂必须 POSPIN=mc_quiet（防继承链静默变化）"
assert os.environ["AZAI_ALWAYS_HOLD"] == "1"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
