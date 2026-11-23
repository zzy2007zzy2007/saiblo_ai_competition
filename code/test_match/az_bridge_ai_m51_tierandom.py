"""M51 臂 **A（挑战）**：E3 + top-1 + **s1hp 平局随机破平**（`AZAI_S1HP_TIEBREAK=random`）。

背景（`docs/verdicts_20261122.md` §7.8、README §5.4）：
* s1hp 建塔的**平局率 78.3%**（最高分被 ≥2 格共享，34.3% 是全部候选格都 0）；
* 现役破平键 `(Δhp, −x, −y)` ⇒ **平局恒取 x 最小** ⇒ 位置系统性偏向小 x（贴自家基地）；
  实测 P0 有 39.5% 建塔落 x=4、P1 有 65.7% 落 x=9 ⇒ 位置大半由平局键决定。
* 本臂只改**平局键**：同分（`==`）的那一段均匀随机，**分数降序不变** ⇒ 其余一律不动。

与对照臂 `az_bridge_ai_ppo_e3.py`（M44 口径）**逐字相同**，只有两处差别：
1. `AZAI_S1HP_TIEBREAK="random"`（+ 固定种子 `AZAI_S1HP_TIEBREAK_SEED=53`，与 `AZAI_FLAT_SEED` 同值
   ⇒ 同 seed 对局逐位可复现）；
2. `AZAI_EXPECT_MECH` 多一个 `s1hp_tierandom`（M33 护栏：证明这套配置真的被读到，
   而"随机真的在平局里挑过"由收尾行 `[s1hptie] ... s1hp_tie_random_taken=N` 证明，N==0 会 FATAL）。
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
    # PPO 类先验的 ckpt = E3（与对照臂同一个 ckpt ⇒ 位置层之外的变量全部钉住）
    "AZAI_POSPIN_PPO_CKPT": CKPT,
    "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
    "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
    # ── 唯一的行为差别：s1hp 的平局键改成随机（默认 'x' = 现状逐位不变）────────
    "AZAI_S1HP_TIEBREAK": "random",
    "AZAI_S1HP_TIEBREAK_SEED": "53",          # 与 AZAI_FLAT_SEED 同值；换 seed 才能换随机流
    # ── 护栏：必须证明"PPO 菜单真的接管了" + "随机破平真的被读到"────────────────
    "AZAI_EXPECT_MECH": "cand_fn,s1hp_tierandom",
}

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] M51 tierandom MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} "
      f"S1HP_TIEBREAK={os.environ.get('AZAI_S1HP_TIEBREAK')} "
      f"TIEBREAK_SEED={os.environ.get('AZAI_S1HP_TIEBREAK_SEED')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only", "两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "ppo", "挑战臂的 POSPIN 必须是 ppo"
assert "e3_long" in os.environ["AZAI_POSPIN_PPO_CKPT"], "本臂必须用 E3 ckpt（防静默回退）"
assert os.environ["AZAI_S1HP_TIEBREAK"] == "random", "本臂必须开随机破平（防静默回退）"
assert (_REPO / CKPT).is_file(), f"ckpt 不存在: {CKPT}"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
