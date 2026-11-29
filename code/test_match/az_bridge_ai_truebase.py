"""M32 臂 **真·BASE**：`_us_vs_external.sh:68` 的 BASE **原样**，且 **`AZAI_MODE=pos-only`**
（这是让 `AZAI_POSPIN=mc_quiet` 真正被读到的前提；`joint` 下 pos_pin 是**死参数**）。

M33 护栏：`AZAI_EXPECT_MECH=pospin,mc_cell` ⇒ 启动即校验这两条真的会被读到，
逐回合落盘 `mech=pospin:N,mc_cell:N`，收尾断言 N>0（否则 rc=2）。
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
    # ── M33 护栏 ──────────────────────────────────────────────────────────
    "AZAI_EXPECT_MECH": "pospin,mc_cell",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MC_CELLS={os.environ.get('AZAI_MC_CELLS')} SKIP1={os.environ.get('AZAI_SKIP1')} "
      f"SPARSE_UCB={os.environ.get('AZAI_FLAT_SPARSE_UCB')!r} "
      f"PERDECISION={os.environ.get('AZAI_SPARSE_UCB_PERDECISION')!r} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

# ── 硬断言（M32 的前提）──────────────────────────────────────────────────────
assert os.environ["AZAI_MODE"] == "pos-only", "M32 两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "mc_quiet", "BASE 臂的 POSPIN 必须是 mc_quiet"
assert not os.environ.get("AZAI_FLAT_SPARSE_UCB"), "BASE 臂不能开 SPARSE_UCB"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
