"""M47 臂 **HOLD off**：与 `az_bridge_ai_ppo_e3.py`（M44）只差一处 —— **菜单末尾不补 HOLD**。

动机（用户 2026-11-22）：回放测（`docs/diag_ppo_argmax_vs_exec_20261122.md`）发现
**阶段 2 否决了 58.0% 的 PPO 决定**，其中 **93.9% 是「PPO 说卖塔 → 阶段 2 改成 HOLD」**
（类 16 采纳率仅 15.0%，而建塔 77.9%、闪电 97.8%）。
⇒ 本臂问：**M44 的 16/16，到底是 PPO 的功劳还是阶段 2 的功劳？**

* 唯一差别：`AZAI_POSPIN_PPO_HOLD=0` ⇒ **不再"额外追加"那个空束**（`pos_menu_ppo.py` 的 `add_hold`）；
  ⚠️ 语义精确化（2026-11-22 修）：**若 PPO 自己的 top-1 就是 HOLD，HOLD 仍然进菜单**
  （否则菜单会变空、回退到原采样路径 ⇒ 实验被 confounding）。本臂测的是
  "**当 PPO 想做某件具体的事时，阶段 2 还能不能用 HOLD 把它否掉**"；
* 其余 = M44 逐字相同（PPO ckpt=E3/iter0150、类 top-1、`KPOS=8`、建塔位置 s1hp 排序、
  阶段 2 = flat rollout N=64/H=16）**保持 KPOS=8，以便与 M44 的 16/16 直接可比**；
* 对照臂 = `az_bridge_ai_ppo_e3.py`（补 HOLD，= M44 口径）。

⚠️ **语义边界**：不补 HOLD 后，若其它候选全被 `can_apply` 过滤 ⇒ `bundles=[]` ⇒
上层**回退到原采样路径**（那条路照样能 HOLD）⇒ 所以必须看收尾行里的
`menu_empty` / `menu_hold` / `hold_enabled` 才知道实际测到了什么：
* `hold_enabled=0`（证明开关生效）
* `menu_hold=0`（证明一次都没补）
* `menu_empty` 应很小（否则大量决策回退到原路径 ⇒ 实验被架空）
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
    "AZAI_POSPIN_PPO_CKPT": CKPT,
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
    # ── 唯一差别 ──
    "AZAI_POSPIN_PPO_HOLD": "0",
    "AZAI_EXPECT_MECH": "cand_fn",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] M47 HOLD=off MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"KPOS={os.environ.get('AZAI_POSPIN_PPO_KPOS')} "
      f"PPO_HOLD={os.environ.get('AZAI_POSPIN_PPO_HOLD')}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "ppo"
assert os.environ["AZAI_POSPIN_PPO_HOLD"] == "0", "本臂必须 HOLD=0"
assert "e3_long" in os.environ["AZAI_POSPIN_PPO_CKPT"], "必须 E3 ckpt（防静默回退）"
assert os.environ["AZAI_POSPIN_PPO_KPOS"] == "8", "本臂固定 KPOS=8（与 M44 可比）"
assert (_REPO / CKPT).is_file(), f"ckpt 不存在: {CKPT}"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
