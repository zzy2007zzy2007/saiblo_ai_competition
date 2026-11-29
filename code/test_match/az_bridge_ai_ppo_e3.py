"""M43 臂 **E3 + top-1 独占**（= M32 的机制，但 PPO ckpt 换成 **E3/iter0150**）。

背景（2026-11-22）：
* M32（`az_bridge_ai_ppo_base.py`）= `AZAI_POSPIN=ppo` + ckpt **m5** ⇒ vs BASE **25%**；
* P3 / P3b（`mc_quiet_ppo`）= PPO 只给 top-3 候选 + ckpt **E3** ⇒ **25% / 0%**；
* ⇒ 两个 ckpt 混在一起，且 `E3 + top-1 独占` 这个格子**从没测过**。
  而镜像里 **E3 略强于 m5**（19/32 = 59.4%、Δhp +1.06±1.98）⇒ 值得单独测这一格。

与 `az_bridge_ai_ppo_base.py` **逐字相同**，唯一差别：
`AZAI_POSPIN_PPO_CKPT` 指向 `training_history/ppo_v3_e3_long/iter0150.pt`（并要求该文件存在）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"

BASE = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4", "AZAI_SAMPLE_MULT": "15",
    "AZAI_MODE": "pos-only", "AZAI_POSPIN": "ppo", "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1", "AZAI_MC_CELLS": "4", "AZAI_SKIP1": "1",
    "AZAI_TCLASS": "0.5", "AZAI_TPOS": "1.0", "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off", "AZAI_SEARCH": "flat", "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net", "AZAI_MC_NET_SAMPLES": "4", "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_HORIZON": "16", "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_K": "48",
    "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent", "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0", "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152", "AZAI_FLAT_SEED": "53",
    # ── 唯一差别：PPO 类先验的 ckpt = E3 ──────────────────────────────────
    "AZAI_POSPIN_PPO_CKPT": CKPT,
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
    # ── 护栏：必须证明"PPO 菜单真的接管了" ──────────────────────────────
    "AZAI_EXPECT_MECH": "cand_fn",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] M43 E3+top1 MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only", "两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "ppo", "挑战臂的 POSPIN 必须是 ppo"
assert "e3_long" in os.environ["AZAI_POSPIN_PPO_CKPT"], "本臂必须用 E3 ckpt（防静默回退）"
assert (_REPO / CKPT).is_file(), f"ckpt 不存在: {CKPT}"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
