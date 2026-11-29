"""M36 臂 **MC_ALL**：真 BASE + `AZAI_MC_ALL_CLASSES=1`（**mc_quiet 对全部合法类排序**）。

## 为什么（父任务 2026-11-21，用户定位）

现役 BASE 的类候选是 `_econ_rank[0]`（**位置网跨通道 max**，代码注释自己写了"跨类不可比"）
+ 闪电 + HOLD ⇒ **mc_quiet 只看得到 1-3 个类**，它自己的 quiet-rollout 排序能力**几乎没用上**。

`AZAI_MC_ALL_CLASSES=1` ⇒ `cand_classes` = **所有合法类（+HOLD）** ⇒
让 mc_quiet 用它自己的静默 rollout **给全部合法类排序**（这才是它被设计出来的用途）。

代价：~17 类 × 一次静默 rollout(0.3-0.5 s) ≈ **6-7 s/决策** ⇒ 只能离线实验。

## 判据（预注册）

| 结果 | 结论 |
|---|---|
| **A ≥58%** | "正确的类排序"确实更强 ⇒ 值得蒸馏成小类网（1 ms 版）|
| **A ≈50%** | 正确排序不比现状强 ⇒ **类排序这条线到此为止**（PPO 的中性就是上限）|
| 16 局落在 50-58% 模糊区 | **补到 32 局**（不改配置、不减局数）|

⇒ 若 A ≈50%，则已知**四种选类方式全部不行**：
① 位置网跨通道 max（探针 regret > random）② flat rollout/UCB 树（历史）③ PPO 类网（25%/50%/0%）
④ mc_quiet 自己的全类排序（本臂）⇒ **类这条线正式关闭，转向位置/经济/战术**。

⚠️ 本臂是**镜像口径** ⇒ 按 README §5.0a，若它变强，**必须先过外部验证（rv4_pkg 64 局）**才能叫改进。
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
    "AZAI_MC_ALL_CLASSES": "1",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,all_classes",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] MC_ALL MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MC_ALL_CLASSES={os.environ.get('AZAI_MC_ALL_CLASSES')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet", "MC_ALL 必须 POSPIN=mc_quiet（防继承链静默变化）"
assert os.environ["AZAI_MC_ALL_CLASSES"] == "1"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
