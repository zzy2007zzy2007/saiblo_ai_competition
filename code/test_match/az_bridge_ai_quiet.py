"""M30 臂 **B（对照）**：`az_bridge_ai.py` + 阶段 1 = **`mc_quiet`**（现役）。

除 `AZAI_POSPIN` 外与 `az_bridge_ai_ppo.py` **逐字相同**（同一份协议常数），
保证镜像 A/B 只差"阶段 1 的菜单来源"这一个变量。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

for _k, _v in (
    ("AZAI_CKPT", "checkpoints/posnet_A_k5_m32.pt"),
    ("AZAI_K", "48"),
    ("AZAI_ITERS", "256"),
    ("AZAI_DEPTH", "4"),
    ("AZAI_MODE", "joint"),
    ("AZAI_TCLASS", "0.5"),
    ("AZAI_TPOS", "1.0"),
    ("AZAI_TEMP", "1e-6"),
    ("AZAI_VERIFY", "1"),
    ("AZAI_TRACE", "1"),
    ("AZAI_POSPIN", "mc_quiet"),            # ← 唯一与挑战臂不同的那一行
):
    os.environ.setdefault(_k, _v)

if os.environ.get("AZAI_EXPECT_MECH") is None:
    os.environ["AZAI_EXPECT_MECH"] = ""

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
