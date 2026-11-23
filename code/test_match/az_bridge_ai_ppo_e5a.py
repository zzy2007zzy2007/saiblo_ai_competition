"""E5a 臂（**关 Q 网奖励 + 训 critic** 的 PPO ckpt）—— 与 `az_bridge_ai_ppo_e3.py` **逐字相同**，
唯一差别：`AZAI_POSPIN_PPO_CKPT` 指向 `training_history/ppo_v3_e5a_critic_noq/iter0040.pt`。

E5a 是什么（见 `docs/e5a_critic_noq_20261122.md`）：
  * 从 `ppo_v3_e3_long/iter0150.pt`（`critic=none`，E 谱系一直是 **MC 回报**）续训 40 iter；
  * `--critic vsep`（**独立骨干**的小 value CNN，31,457 参数、零 BN）+ `--gae-lam 1.0`
    ⇒ `A = G − V`（V 当基线，**不改回报**）；
  * **`--aux-lambda 0`** ⇒ 关掉"Q 网奖励"（`r_eff = r_env + λ·q_center` 里的 `λ=0`）
    ⇒ buffer 里 `q_center` 全 0、worker 不算 Q 网；
  * 其他超参与 E3 完全一致（`small`/`s1hp`/`head-mlp 64`/`gamma 0.98`/`minibatch 4096`/`seed 0`）。

所以 A=E5a vs B=`az_bridge_ai_ppo_e3` 的镜像**同时**改了两件事（关 Q 奖励 + 加 critic）。
单变量分解需要额外两臂（E5b/E5c），见文档 §8。

⚠️ 部署侧注意：**vsep 的 value 头不参与 logits**，`pospin_ppo`（top-1 独占）这条通路与 E3 完全同构，
所以这一臂的镜像差异只来自**类先验分布**本身，不是"搜索换了叶子评估器"（那是 M52 那臂干的事）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

CKPT = "training_history/ppo_v3_e5a_critic_noq/iter0040.pt"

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
    # ── 唯一差别：PPO 类先验的 ckpt = E5a ────────────────────────────────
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

print(f"[arm] E5a(critic=vsep, aux_lambda=0) MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only", "两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "ppo", "挑战臂的 POSPIN 必须是 ppo"
assert "e5a_critic_noq" in os.environ["AZAI_POSPIN_PPO_CKPT"], "本臂必须用 E5a ckpt（防静默回退）"
assert (_REPO / CKPT).is_file(), f"ckpt 不存在: {CKPT}"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
