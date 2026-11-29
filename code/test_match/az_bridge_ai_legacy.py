"""M36 臂 **L（全 bug 版）**：真 BASE + `AZAI_MC_LEGACY=1`（**故意复现 2026-10-22 之前的解析路径**）。

## 为什么保留一个故意带 bug 的模式（父任务 2026-11-21，用户要求）

1. **复现性**：历史上所有读数（BASE 75% / 26.7% / 打亚军 12.5% 等）都是在**带 (c) bug 的代码**上测的。
   不保留这个模式，那些数字就**无法复现**，也无法回答"当时为什么是这个数"。
2. **实用性**：**若它更强，就该直接用它**（用户原话）。
3. **可对照性**：只有 **L（全 bug）/ B（现役）/ F（全修）** 三臂才能回答"修 bug 到底是好是坏"。

## 复现的是什么（原文抄自 `184d7b6^`，不是凭记忆重写）

```python
_ccls = (int(_c[0]) if isinstance(_c, (tuple, list)) else int(_c))
if isinstance(_c, (tuple, list)) and _c[0] == 'op':
    self.mc_last_explicit = (int(_c[1]), int(_c[2]), int(_c[3]))
    _ccls = 12
else:
    self.mc_last_explicit = None
```
⇒ 当 `_c = ('op', 12, tid, tgt)`（**显式升级候选**）时 `int('op')` 抛 `ValueError` ⇒
被外层宽 `except` 吞掉 ⇒ 走 fallback ⇒ `mc_last_explicit` **永远为 None** ⇒
**升级动作从落地以来一次都没被执行过**（历史 30 局：升级候选 27 次进菜单、中位排名 2.0、被选中 0 次）。

## 硬自检（证明复现是真的）

`AZAI_MC_LEGACY=1` 下 **UPGRADE% 必须 ≈0**；`=0` 下应 >0（K2 实测 4.3%）。
⇒ 跑 100+ 回合两模式对比；若两者都 0 或都 >0 ⇒ **复现失败**，别往下跑。

## ⚠️ 使用限制

`LEGACY=1` 是**故意复现缺陷**，除**对照/复现**外不要用于新实验。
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
    # ── 唯一差别：故意回到 2026-10-22 之前的解析路径 ──────────────────────
    "AZAI_MC_LEGACY": "1",
    "AZAI_EXPECT_MECH": "pospin,mc_cell",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] L(全bug) MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MC_LEGACY={os.environ.get('AZAI_MC_LEGACY')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_POSPIN"] == "mc_quiet", "L 臂必须 POSPIN=mc_quiet"
assert os.environ["AZAI_MC_LEGACY"] == "1"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
