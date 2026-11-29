"""M35 臂 **K2B**：真 BASE + `AZAI_PIN_K=3` + **MC 采样预算 ×3**（`AZAI_SAMPLE_MULT=45`）。

## 为什么要这一臂（父任务 2026-11-21）

`K2`（`AZAI_PIN_K=3`，同预算）中期 1/6 = 16.7%。但 `bundle_mcts.py:1103-1124` 的实现是
**把 `n_samples` 轮流分给 K 个类**：

```python
n_samples = k * self.sample_mult          # BASE: k=48 × mult=15 = 720
class_ids = [[_seq[_i % len(_seq)] for _i in range(n_samples)]   # pin_k>1
```

⇒ `K=3` 时每类只有 **240** 次（原 720）⇒ mc_quiet 的类排序**噪声 ≈ √3 倍**
⇒ K2 变差可能是"**估得更糙**"，而不是"3 个类本身更差"。

**K2B** 把 `sample_mult` 提到 45 ⇒ `n_samples = 48×45 = 2160` ⇒ **每类 720**（与 BASE 每类同预算）。
* K2B ≈ 50%（而 K2 差）⇒ **是稀释**，"放宽类范围"这条路没被否；
* K2B 也差 ⇒ 真的宽了更差；
* K2B **更好** ⇒ BASE 的 `SAMPLE_MULT=15` 偏小 ⇒ **免费改进**。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = {
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_ITERS": "256", "AZAI_DEPTH": "4",
    "AZAI_SAMPLE_MULT": "45",          # ← 唯一与 K2 的差别：×3（每类回到 720 次采样）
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
    "AZAI_PIN_K": "3",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,clsrange",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] K2B MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PIN_K={os.environ.get('AZAI_PIN_K')} SAMPLE_MULT={os.environ.get('AZAI_SAMPLE_MULT')} "
      f"(n_samples = K×mult = 48×45 = 2160 ⇒ 每类 720) "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_PIN_K"] == "3"
assert os.environ["AZAI_SAMPLE_MULT"] == "45"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
