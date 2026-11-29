"""M35 臂 **E-F**：真 BASE + `AZAI_MENU_EXTRA=build,upgrade,light`（全能增广：建塔 + 升级 + 闪电）。

对应 `docs/mc_quiet_bugfix_ab_20261121.md` 里的 bug **(a)「有塔时菜单 100% 无建塔候选」**
（M33 诊断确认：93/93 个有塔决策的菜单里没有建塔候选，`MC_CELLS` 那组解码出来是**降级**）。
阶段 1/2 其余全部不动；`AZAI_MENU_EXTRA` 在 `_expand` 末尾往 `node.bundles` 追加候选
（去重、每类 ≤4 个，走和 `candidate_fn` 同一条建子节点代码）。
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
    # ── 唯一差别：菜单增广 ─────────────────────────────────────────────────
    "AZAI_MENU_EXTRA": "build,upgrade,light",
    "AZAI_EXPECT_MECH": "pospin,mc_cell,menu_compose",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] E-F MODE={os.environ.get('AZAI_MODE')} POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"MENU_EXTRA={os.environ.get('AZAI_MENU_EXTRA')!r} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)
assert os.environ["AZAI_MODE"] == "pos-only"
assert os.environ["AZAI_MENU_EXTRA"] == "build,upgrade,light"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
