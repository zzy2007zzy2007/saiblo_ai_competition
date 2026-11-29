"""M30 臂 **P1**：`az_bridge_ai.py` + **阶段 1 = PPO 类先验菜单**（`AZAI_POSPIN=ppo`）。

为什么要这个薄壳：`_m20_ppo_vs_external.sh` 会把继承来的 `AZAI_*` 全部 unset（只放行 PPO 白名单），
所以镜像 A/B 的两个臂**各自在自己进程里**把配置钉死，比改启动脚本的白名单更少坑。

本臂 = 搜索家族的标准协议（`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`、K=48、ITERS=256、DEPTH=4、
MODE=joint、TCLASS=0.5、TPOS=1.0）**只把 `AZAI_POSPIN` 换成 `ppo`**；阶段 2 仍是 `FlatRolloutGreedy`。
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
    ("AZAI_POSPIN", "ppo"),                 # ← 唯一被改的一行
    ("AZAI_POSPIN_PPO_CKPT", "training_history/ppo_v3_m5_long/iter0200.pt"),
    ("AZAI_POSPIN_PPO_TOPK", "1"),
    ("AZAI_POSPIN_PPO_KPOS", "8"),
    ("AZAI_POSPIN_PPO_BUILD_SCORE", "s1hp"),
):
    os.environ.setdefault(_k, _v)

if os.environ.get("AZAI_EXPECT_MECH") is None:
    os.environ["AZAI_EXPECT_MECH"] = "cand_fn"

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
