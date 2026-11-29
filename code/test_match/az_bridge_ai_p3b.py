"""M35 臂 **P3b（主臂）**：真 BASE + `mc_quiet_ppo`，但 **top-k 只在"非 HOLD 类"里取**。

## 为什么（父任务 2026-11-21，重合率诊断直接推出来的）

诊断（60 个真决策点）：PPO 的 top-1 有 **28/60 = 47% 是 HOLD（类 23）**，而 `_econ_rank` 从不选 HOLD
⇒ 若 top-3 里含 HOLD（甚至两个），HOLD 解出来是**空束** ⇒ 菜单实际只剩 1-2 个真候选
⇒ **那就是"窄菜单"**，而 M32 已证窄菜单 = 25%
⇒ 按原样跑 P3 很可能重演 M32 的失败，**原因与"PPO 排序好不好"无关**。

⇒ P3b = `AZAI_POSPIN_PPO_EXCLUDE=23`：只在**非 HOLD 类**里取 top-3（其余全不动）。
这才是"mc_quiet 要经济类、PPO 提供经济类候选"的正确形态。

## 预注册判据

| 结果 | 结论 |
|---|---|
| **P3b ≥58%** | PPO 的**经济类排序**真的比 `_econ_rank` 好 ⇒ 采纳（这才是要的融合）|
| P3b ≈ P3 ≈ 50% 或更差 | PPO 排序无优势 ⇒ 融合这条线关掉 |
| P3b > P3 但都 <58% | 方向对（HOLD 不该进候选），但幅度不够 |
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
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "mc_quiet_ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    # ── P3b 的唯一差别：top-k 里排除 HOLD（类 23）────────────────────────
    "AZAI_POSPIN_PPO_TOPK": "3",
    "AZAI_POSPIN_PPO_EXCLUDE": "23",
    "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,clsrange,clsrange_excl_hold",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] P3b MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} EXCLUDE={os.environ.get('AZAI_POSPIN_PPO_EXCLUDE')!r} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} MC_CELLS={os.environ.get('AZAI_MC_CELLS')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet_ppo"
assert os.environ["AZAI_POSPIN_PPO_EXCLUDE"] == "23", "P3b 必须排除 HOLD（类 23）"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
