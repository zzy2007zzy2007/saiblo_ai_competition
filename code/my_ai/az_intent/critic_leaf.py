"""**M52 —— 把 PPO 的 critic（bootstrap 的 V^π）当搜索的叶子评估器**（`AZAI_LEAF_SRC=critic`）。

设计/计划：`docs/plan_m52_criticleaf_20261122.md`；读数与判定：`docs/m52_criticleaf_20261122.md`。

## 为什么要有这个模块（两个口径不同，不能直接相加）

现役叶子（**legacy**，`AZAI_LEAF_SRC` 不设时的路径，**一行都不改**）：

```
FlatRolloutGreedy._leaf_values_with → raw = value_model(board, stats)["value"] → tanh(raw)
```

* 目标标签 = `clip(Δhp_terminal / 20, ±1)`（`code/my_ai/train_value_net.py:19`），
  损失 `MSE(tanh(v), target)` ⇒ **部署输出 1.0 个单位 ≈ 终局血差 20 HP**，
  预测的是"**终局总额**"（终局血差 / 20）。

PPO 的 critic（本模块）：

* 奖励 `r = diff_p(t+1) − diff_p(t)`，`diff_p = hp_us − hp_opp`（**原始 base_hp**，不归一化），
  按 `(game_id, seat)` 分轨迹，`V` 回归的是 `G_t = Σ_k γ^k r_{t+k}`（`ppo_v3.py:compute_gae`）；
* ⇒ **V 的单位就是 HP**（`hp_scale = 1.0`，**不 tanh**、**不 ×20**），语义是"从现在起
  **未来还能拿到多少** HP 差"，**不是**"终局总额"。

⇒ 两者差两项：① 量纲（legacy 要 ×20 才是 HP）；② 语义（critic 少了"当前 hp 差"这个已实现部分）。
搜索模拟到叶子后，模拟途中已经发生的血差也必须算入。M52 最初只加根节点的
`hp_now`，它在同一决策内是常数，漏掉了这段已实现的变化；2026-11-28 修正为：

```
叶子得分 = diff(leaf) + γ^(leaf.round_index − root.round_index) · V(leaf)  # HP
```

* `diff(leaf)` = **叶子局面**的 `base_hp` 差；等于根差加上模拟途中已实现的血差变化。
  `γ<1` 时严格的根节点折扣回报还需逐步折扣模拟途中的每次变化；这里只用
  叶子血差近似这段前缀，保留原实现对 `V(leaf)` 的 `γ^Δ` 折扣。
* 终局叶（基地被打爆）⇒ 直接给**真·终局总额** `diff(leaf)`（HP），不走网络；
* 其余（非终局）叶 ⇒ `diff(leaf) + γ^Δ·V(leaf)`。

## ⚠️ ckpt 的现实约束（实测，不是猜）

任务书指定 `training_history/ppo_v3_e3_long/iter0150.pt`，但它 **`critic="none"`、
`policy_state` 里没有任何 `value_head.*` 键** ⇒ **没有 critic 可取**（E1/E2/E3 三条线都没训过）。
本仓库里带 critic 的只有 M14 四臂，其中 **γ=0.98 + 独立骨干（vsep）** 的唯一一个是
`training_history/ppo_v3_m14_g098_vsep/iter0080.pt`（`gamma=0.98`、`gae_lam=1.0`、
`explained_var≈0.45`、31,457 参数；本项目已把它当值网用过，见
`docs/ppo_v3_pos_scorer_referee_20261120.md:114`）。本模块因此把它设为默认值，
**加载不到 value 头就 raise**（绝不静默退回 legacy）。以后 E3 线训出 critic ⇒ 只改环境变量。

## 开关

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `AZAI_LEAF_SRC` | `legacy` | `legacy` = 现役（老值网 + tanh，**逐位不变**）；`critic` = 本模块 |
| `AZAI_LEAF_CRITIC_CKPT` | `training_history/ppo_v3_m14_g098_vsep/iter0080.pt` | critic 所在 ckpt（相对仓库根） |
| `AZAI_LEAF_CRITIC_GAMMA` | 空（= 用 ckpt 里的 `gamma`） | 覆盖折扣因子（一般不要动） |
| `AZAI_LEAF_CRITIC_HP_SCALE` | `1.0` | **换算系数**：1 单位 critic 输出 = 多少 HP |

⚠️ critic 模式下**不生效**的几个叶子后处理：`AZAI_LEAF_COIN_ALPHA` / `AZAI_LEAF_ANT_K` /
`AZAI_LEAF_HP_K`（它们在 legacy 分支末尾、本模块提前 return 之前，所以被跳过）。
现役配置里这三个都是 0 ⇒ 对本次 A/B 没有影响；要测"critic + 金币项"得另加实现。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

#: 开关名（只有 `az_bridge_ai.build_engine` 读它；其余模块不读 ⇒ 默认零影响）
ENV_SRC = "AZAI_LEAF_SRC"
ENV_CKPT = "AZAI_LEAF_CRITIC_CKPT"
ENV_GAMMA = "AZAI_LEAF_CRITIC_GAMMA"
ENV_HP_SCALE = "AZAI_LEAF_CRITIC_HP_SCALE"

#: 合法的叶子来源（不认识的取值 ⇒ 调用方按 legacy 处理并打日志）
SOURCES = ("legacy", "critic")

#: 默认 critic ckpt（**不是**任务书指定的 E3 —— 那个 ckpt 没有 critic，见模块 docstring）
DEFAULT_CRITIC_CKPT = "training_history/ppo_v3_m14_g098_vsep/iter0080.pt"

#: legacy 叶子值的 HP 换算系数：`tanh` 输出的 1.0 ≈ 终局血差 20 HP
#: （标签 `clip(Δhp/20, ±1)`，`code/my_ai/train_value_net.py:19`）。**只用于报告/对照**，
#: legacy 臂本身不做任何换算（改了就不是"逐位不变"了）。
LEGACY_HP_PER_UNIT = 20.0

_REPO = Path(__file__).resolve().parents[3]     # code/my_ai/az_intent/ -> 仓库根


def source_of_env(env=None) -> str:
    """当前 `AZAI_LEAF_SRC`（已 strip/lower；空 ⇒ `legacy`）。"""
    e = os.environ if env is None else env
    s = str(e.get(ENV_SRC, "") or "").strip().lower()
    return s or "legacy"


def _abs(path: str) -> Path:
    """相对路径按**仓库根**解析（bridge 用 `cwd=code/test_match` 起进程）。"""
    p = Path(str(path))
    return p if p.is_absolute() else (_REPO / p)


def hp_diff(state, player: int) -> float:
    """玩家视角的**原始** base_hp 差 `hp_us − hp_opp`（HP；正 = 该玩家领先）。"""
    p = int(player)
    return float(int(state.bases[p].hp) - int(state.bases[1 - p].hp))


class CriticLeaf:
    """PPO critic 当叶子评估器：`values(states, player, root_round, hp_now) -> HP 分数`。

    只持有 `policy.value_head`（**critic 头本体**，`critic=vsep` 时是它自己的小 CNN）——
    不碰策略头/骨干（`load_ckpt` 读进来的 `Policy` 只是加载容器）。
    """

    is_critic_leaf = True

    def __init__(self, policy, feature_extractor, *, ckpt: str, gamma: float,
                 hp_scale: float = 1.0, batch_size: int = 32, kind: str = "critic",
                 term_hp: bool = True):
        self.policy = policy
        self.net = getattr(policy, "value_head", None)
        if self.net is None:
            raise RuntimeError(f"[critic_leaf] {ckpt} 里没有 value head（critic="
                               f"{getattr(policy, 'critic', None)!r}）⇒ 不能当叶子评估器")
        self.feature_extractor = feature_extractor
        self.ckpt = str(ckpt)
        self.gamma = float(gamma)
        self.hp_scale = float(hp_scale)
        self.batch_size = max(1, int(batch_size))
        self.kind = str(kind)
        self.term_hp = bool(term_hp)          # 终局叶给真·HP 差（True，语义对齐版）
        self.n_states = 0
        self.forward_s = 0.0

    # ── 数值接口 ───────────────────────────────────────────────────────────
    def values(self, states, root_player: int, *, root_round: int | None = None,
               hp_now: float = 0.0) -> np.ndarray:
        """HP 量纲的叶子分（从 `root_player` 视角）。

        * 终局 ⇒ `term_hp` 时给 `diff(leaf)`（真终局总额），否则 `diff(leaf)+V`；
        * 非终局 ⇒ `diff(leaf) + γ^(leaf.round_index − root_round) · V(leaf)`；
        * `root_round=None` ⇒ 无法算 Δ ⇒ 退化成 `diff(leaf) + V`（Δ=0）。
        """
        import time

        import torch

        states = list(states)
        n = len(states)
        out = np.zeros(n, dtype=np.float64)
        if n == 0:
            return out
        pl = int(root_player)
        pending, pidxs = [], []
        for i, st in enumerate(states):
            if bool(getattr(st, "terminal", False)) and self.term_hp:
                out[i] = hp_diff(st, pl)                  # 真·终局总额（HP）
            else:
                pending.append(st)
                pidxs.append(i)
        if not pending:
            return out

        v = np.empty(len(pending), dtype=np.float64)
        t0 = time.perf_counter()
        zeros = np.zeros(96)
        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start:start + self.batch_size]
            boards, stats = [], []
            for st in chunk:
                obs = self.feature_extractor.encode_observation(st, pl, zeros)
                boards.append(obs["board"])
                stats.append(obs["stats"])
            b = torch.from_numpy(np.stack(boards)).float()
            s = torch.from_numpy(np.stack(stats)).float()
            with torch.no_grad():
                vals = self.policy.forward_value({"board": b, "stats": s})
            v[start:start + len(chunk)] = (
                np.asarray(vals.detach().cpu().numpy(), dtype=np.float64).reshape(-1))
        self.forward_s += time.perf_counter() - t0
        self.n_states += len(pending)

        v = v * self.hp_scale                              # ← 换算到 HP（默认 1.0：本来就是 HP）
        for k, i in enumerate(pidxs):
            st = states[i]
            if bool(getattr(st, "terminal", False)):
                # term_hp=False 时终局也走公式（诊断用；语义上不如 diff(leaf) 准）
                out[i] = hp_now + (hp_diff(st, pl) - hp_now) + v[k]
                continue
            if root_round is None:
                d = 0
            else:
                d = int(getattr(st, "round_index", root_round)) - int(root_round)
                if d < 0:
                    d = 0
            out[i] = hp_now + (hp_diff(st, pl) - hp_now) + (self.gamma ** d) * v[k]
        return out

    # ── 元信息 ─────────────────────────────────────────────────────────────
    def n_params(self) -> int:
        try:
            return int(sum(p.numel() for p in self.net.parameters()))
        except Exception:                                    # noqa: BLE001
            return -1

    def describe(self) -> str:
        return (f"[leaf] LEAF_SRC=critic CKPT={self.ckpt} critic={self.kind} "
                f"params={self.n_params():,} gamma={self.gamma:.4f} "
                f"hp_scale={self.hp_scale:g} term=hp_diff 口径: hp_diff(leaf) + gamma^Δ·V(leaf)")


def load_critic_leaf(ckpt: str | None = None, feature_extractor=None, *,
                     gamma: float | None = None, hp_scale: float | None = None,
                     batch_size: int | None = None, env=None) -> CriticLeaf:
    """按 env 建 `CriticLeaf`（**只取 critic 头**）。

    * `AZAI_LEAF_CRITIC_CKPT` 空 ⇒ 用 `DEFAULT_CRITIC_CKPT`；
    * `gamma` 缺省 ⇒ 先读 env，再读 ckpt 的 `gamma`；都没有 ⇒ 0.98（并打日志）；
    * **ckpt 没有 value head ⇒ raise**（绝不让"critic 臂"静默退回 legacy）。
    """
    import sys

    e = os.environ if env is None else env
    raw = str(ckpt if ckpt is not None else (e.get(ENV_CKPT, "") or "")).strip()
    path = _abs(raw or DEFAULT_CRITIC_CKPT)
    if not path.is_file():
        raise FileNotFoundError(f"[critic_leaf] critic ckpt 不存在: {path}")
    if feature_extractor is None:
        from my_ai.fireable_features import FeatureExtractor

        feature_extractor = FeatureExtractor(max_actions=96)

    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(str(path), device="cpu")
    policy.eval()
    if getattr(policy, "value_head", None) is None:
        raise RuntimeError(
            f"[critic_leaf] ❌ {path} 的 critic={getattr(policy, 'critic', None)!r}、"
            f"policy_state 里没有 value_head.* ⇒ 这个 ckpt 不能当 critic 叶。"
            f"（任务书指定的 ppo_v3_e3_long/iter0150.pt 就是这种；见 "
            f"docs/m52_criticleaf_20261122.md §1.3）")

    g = gamma
    if g is None:
        g_env = str(e.get(ENV_GAMMA, "") or "").strip()
        if g_env:
            g = float(g_env)
        else:
            g = meta.get("gamma") if meta.get("gamma") is not None else None
            if g is None:
                g = 0.98
                print("[critic_leaf] ⚠️ ckpt 与 env 都没给 gamma ⇒ 按 0.98", file=sys.stderr)
    hs = hp_scale
    if hs is None:
        hs_env = str(e.get(ENV_HP_SCALE, "") or "").strip()
        hs = float(hs_env) if hs_env else 1.0
    bs = batch_size
    if bs is None:
        bs = int(str(e.get("AZAI_FLAT_BATCH", "32") or "32"))
    kind = str(getattr(policy, "critic", "none"))
    return CriticLeaf(policy, feature_extractor, ckpt=str(path), gamma=float(g),
                      hp_scale=float(hs), batch_size=int(bs), kind=kind)
