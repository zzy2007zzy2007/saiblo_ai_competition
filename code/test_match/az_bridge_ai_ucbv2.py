"""M31 臂 **v2-UCB**：`_us_vs_external.sh` 的 BASE **原样** + `AZAI_FLAT_SPARSE_UCB=1` +
`AZAI_SPARSE_UCB_PERDECISION=1`（per-decision 版稀疏 UCB，见 `docs/sparse_ucb_version_rank_20261119.md` §4）。

⚠️ 不混入 BASE 之外的任何 `AZAI_FLAT_*` 改动（否则就是第三个没跑过的配置）。
⚠️ 启动时打印实际生效的 SPARSE_UCB/PERDECISION 并**硬断言**，防"配了不生效"：
   `bundle_mcts`/`flat_rollout_greedy` 对不认识的开关是静默忽略的。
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
    # ── v2 的全部差别（只有这两条）─────────────────────────────────────────
    "AZAI_FLAT_SPARSE_UCB": "1",
    "AZAI_SPARSE_UCB_PERDECISION": "1",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
# **M33**：声明本臂期望生效的机制（空 = 不声明）
if os.environ.get("AZAI_EXPECT_MECH") is None:
    os.environ["AZAI_EXPECT_MECH"] = "sparse_ucb,perdecision"
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

# ── 生效自检（硬断言）────────────────────────────────────────────────────────
_ucb = os.environ.get("AZAI_FLAT_SPARSE_UCB", "")
_pd = os.environ.get("AZAI_SPARSE_UCB_PERDECISION", "")
print(f"[m31 arm=v2-ucb] SPARSE_UCB={_ucb!r} PERDECISION={_pd!r} "
      f"SEARCH={os.environ.get('AZAI_SEARCH')} MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} FLAT_ROLLOUTS={os.environ.get('AZAI_FLAT_ROLLOUTS')}",
      file=sys.stderr, flush=True)
assert _ucb == "1", f"v2-ucb 臂必须 AZAI_FLAT_SPARSE_UCB=1，实际 {_ucb!r}"
assert _pd == "1", f"v2-ucb 臂必须 AZAI_SPARSE_UCB_PERDECISION=1，实际 {_pd!r}"


# ── **M33**：启动打印"实际生效"的关键配置（防"配了不生效"）────────────────────
print(f"[arm] MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MC_CELLS={os.environ.get('AZAI_MC_CELLS')} SKIP1={os.environ.get('AZAI_SKIP1')} "
      f"SPARSE_UCB={os.environ.get('AZAI_FLAT_SPARSE_UCB')!r} "
      f"PERDECISION={os.environ.get('AZAI_SPARSE_UCB_PERDECISION')!r} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
if os.environ.get("AZAI_EXPECT_MECH"):
    print(f"[arm] 跑完会断言这些机制计数器 >0：{os.environ['AZAI_EXPECT_MECH']}",
          file=sys.stderr, flush=True)

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
