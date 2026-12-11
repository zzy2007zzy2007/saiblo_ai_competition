"""M52 臂 **A（挑战）**：叶子评估器从"老值网（tanh 终局血差）"换成 **PPO critic**，
并按**语义对齐**口径打分：`叶子得分 = hp_now + γ^剩余 · V(leaf)`（全部 HP 量纲）。

背景与推导：`docs/plan_m52_criticleaf_20261122.md`；读数/判定：`docs/m52_criticleaf_20261122.md`。

* 现役叶子（对照臂 B = `az_bridge_ai_ppo_e3.py`，M44 口径）：`tanh(value_state)` ∈ [-1,1]，
  1.0 单位 ≈ 终局血差 20 HP（标签 `clip(Δhp/20, ±1)`），预测**终局总额**；
* critic 叶子（本臂）：PPO 的 `V^π` 用**原始 HP 奖励**训（`r = Δ(hp_us−hp_opp)`，γ=0.98 按座位决策打折）
  ⇒ 输出单位就是 HP，语义是"**未来还能拿到多少**"⇒ 必须补上"现在"：`hp_now + γ^Δ·V(leaf)`。

与对照臂 **逐字相同**，只有两处差别：
1. `AZAI_LEAF_SRC="critic"`（+ `AZAI_LEAF_CRITIC_CKPT`，见下方 ⚠️）；
2. `AZAI_EXPECT_MECH` 多一个 `leaf_critic`（M33 护栏：证明这套配置真的被读到；
   "critic 真的给叶子打过分数"由收尾行 `[leaf] 统计 n_states=N`（N>0）证明，N==0 会 FATAL）。

⚠️ **critic ckpt 的现实约束**：任务书指定的 `ppo_v3_e3_long/iter0150.pt` 实测 `critic="none"`、
`policy_state` 里没有 `value_head.*` ⇒ **没有 critic 可取**。全仓库唯一"γ=0.98 + 独立骨干 critic"的
ckpt 是 `training_history/ppo_v3_m14_g098_vsep/iter0080.pt`（`explained_var≈0.45`，31,457 参数，
本项目此前已把它当值网用过，见 `docs/ppo_v3_pos_scorer_referee_20261120.md:114`）⇒ 本臂用它。
以后 E3 线训出 critic，只改 `AZAI_LEAF_CRITIC_CKPT` 即可。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

_M52_ACTOR_CKPT = os.environ.get("AZAI_M52_ACTOR_CKPT", "").strip()
CKPT = _M52_ACTOR_CKPT or "training_history/ppo_v3_e3_long/iter0150.pt"
#: M52：critic 所在 ckpt（**不是** E3 —— 那个 ckpt 没有 critic，见模块 docstring）
CRITIC_CKPT = (os.environ.get("AZAI_LEAF_CRITIC_CKPT")
               or "training_history/ppo_v3_m14_g098_vsep/iter0080.pt")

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
    # ── 唯一的行为差别：叶子评估器 = PPO critic（默认空/legacy = 现役逐位不变）──────────
    "AZAI_LEAF_SRC": "critic",
    "AZAI_LEAF_CRITIC_CKPT": CRITIC_CKPT,
    # ── 护栏：必须证明"PPO 菜单真的接管了" + "critic 叶子真的被读过"────────────────
    "AZAI_EXPECT_MECH": "cand_fn,leaf_critic",
}

# Explicit paired override for narrow C021 budget/H ablations. Requiring both
# M52-specific variables keeps ordinary bridge invocations pinned to C002.
_M52_ROLLOUTS = os.environ.get("AZAI_M52_ROLLOUTS", "").strip()
_M52_HORIZON = os.environ.get("AZAI_M52_HORIZON", "").strip()
if bool(_M52_ROLLOUTS) != bool(_M52_HORIZON):
    raise RuntimeError("M52 rollout override requires both AZAI_M52_ROLLOUTS and AZAI_M52_HORIZON")
if _M52_ROLLOUTS:
    _m52_rollouts, _m52_horizon = int(_M52_ROLLOUTS), int(_M52_HORIZON)
    if _m52_rollouts <= 0 or _m52_horizon <= 0:
        raise ValueError("M52 rollout override N and H must be positive")
    BASE["AZAI_FLAT_ROLLOUTS"] = str(_m52_rollouts)
    BASE["AZAI_FLAT_HORIZON"] = str(_m52_horizon)
    print(f"[arm] M52 explicit rollout override N={_m52_rollouts} H={_m52_horizon}",
          file=sys.stderr, flush=True)

# Narrow C024 opt-in: empty preserves exact C002; an explicit zero is also
# accepted for the paired control so the two arms show the same override key.
_M52_UCB1_C = os.environ.get("AZAI_M52_UCB1_C", "").strip()
if _M52_UCB1_C:
    _m52_ucb1_c = float(_M52_UCB1_C)
    if not (0.0 <= _m52_ucb1_c < float("inf")):
        raise ValueError("AZAI_M52_UCB1_C must be a finite nonnegative coefficient")
    BASE["AZAI_FLAT_UCB1_C"] = str(_m52_ucb1_c)
    print(f"[arm] M52 explicit flat UCB1 c={_m52_ucb1_c:g} HP",
          file=sys.stderr, flush=True)

_M52_KPOS = os.environ.get("AZAI_M52_KPOS", "").strip()
if _M52_KPOS:
    _m52_kpos = int(_M52_KPOS)
    if _m52_kpos <= 0:
        raise ValueError("AZAI_M52_KPOS must be positive")
    BASE["AZAI_POSPIN_PPO_KPOS"] = str(_m52_kpos)
    print(f"[arm] M52 explicit PPO KPOS={_m52_kpos}", file=sys.stderr, flush=True)

_M52_UCB1_BUDGET_ARMS = os.environ.get("AZAI_M52_UCB1_BUDGET_ARMS", "").strip()
if _M52_UCB1_BUDGET_ARMS:
    _m52_budget_arms = int(_M52_UCB1_BUDGET_ARMS)
    if _m52_budget_arms <= 0:
        raise ValueError("AZAI_M52_UCB1_BUDGET_ARMS must be positive")
    BASE["AZAI_FLAT_UCB1_BUDGET_ARMS"] = str(_m52_budget_arms)
    print(f"[arm] M52 explicit flat UCB1 budget arms={_m52_budget_arms}",
          file=sys.stderr, flush=True)

for _k, _v in BASE.items():
    os.environ[_k] = _v
for _k in ("AZAI_VERIFY", "AZAI_TRACE"):
    os.environ.setdefault(_k, "1")

print(f"[arm] M52 criticleaf MODE={os.environ.get('AZAI_MODE')} "
      f"POSPIN={os.environ.get('AZAI_POSPIN')} "
      f"PPO_CKPT={os.environ.get('AZAI_POSPIN_PPO_CKPT')} "
      f"TOPK={os.environ.get('AZAI_POSPIN_PPO_TOPK')} "
      f"KPOS={os.environ.get('AZAI_POSPIN_PPO_KPOS')} "
      f"ROLLOUTS={os.environ.get('AZAI_FLAT_ROLLOUTS')} "
      f"HORIZON={os.environ.get('AZAI_FLAT_HORIZON')} "
      f"LEAF_SRC={os.environ.get('AZAI_LEAF_SRC')} "
      f"LEAF_CRITIC_CKPT={os.environ.get('AZAI_LEAF_CRITIC_CKPT')} "
      f"EXPECT_MECH={os.environ.get('AZAI_EXPECT_MECH')!r}", file=sys.stderr, flush=True)

assert os.environ["AZAI_MODE"] == "pos-only", "两臂都必须 pos-only（否则 POSPIN 是死参数）"
assert os.environ["AZAI_POSPIN"] == "ppo", "挑战臂的 POSPIN 必须是 ppo"
assert os.environ["AZAI_POSPIN_PPO_CKPT"] == CKPT, "M52 actor checkpoint 未正确写入（防静默回退）"
assert os.environ["AZAI_LEAF_SRC"] == "critic", "本臂必须开 critic 叶子（防静默回退）"
assert (_REPO / CKPT).is_file(), f"ckpt 不存在: {CKPT}"
assert (_REPO / CRITIC_CKPT).is_file(), f"critic ckpt 不存在: {CRITIC_CKPT}"

import az_bridge_ai  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(az_bridge_ai.main())
