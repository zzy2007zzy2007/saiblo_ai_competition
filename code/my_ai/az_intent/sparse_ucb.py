"""**稀疏 UCB（PUCT）树 rollout** —— 把阶段 2 flat rollout 的"随机 churn"换成"稀疏 PUCT 走树"。

设计文档：`docs/plan_sparse_ucb_rollout_20261107.md`（§2.1 回合顺序、§3.4 已定参数）。
本模块**只被** `flat_rollout_greedy.FlatRolloutGreedy.search()` 在
`AZAI_FLAT_SPARSE_UCB=1` 时惰性 import ⇒ 开关关着时**零影响**（连 import 都不发生）。

## 它在算什么

现役阶段 2（`rollout_mode="random"`）：候选 → 16 回合里**对手随机建塔/降级**（churn）→ 叶子 V 网，
取 N 次均值。问题：随机 churn 会把"一次性效果"稀释掉（闪电清场后敌蚁/塔被 1:1 补回）。

本模块：候选 → 只在**稀疏回合**（默认第 {1,4,8} 回合）"双方各出一手"，其余回合双方 **HOLD**
（只 `advance_round`）→ 16 回合末叶子 V 网 → backprop 累积 `Q(s,a)=W/N`。
选择规则 **PUCT**：

    a* = argmax_a [ Q(s,a) + c_puct · P_mlp(a|s) · sqrt(N(s)) / (1 + N(s,a)) ]

* `Q` = 子树累积（叶子 V 网 backprop 的均值），**不加 Q 网**（§3.2）；
* `P_mlp` = stats-only 小 MLP（42 维 → 24 类，`training_history/qnet_action/stats_mlp_bce_e30.pt`）
  的类输出，**只在合法类上归一化**（§3.1）；
* 位置：合法格里**均匀随机**（v1）；
* 对手：与我方**同一套** MLP + PUCT（自对弈式）——但**它最小化我方叶子值**（`OPP_MINIMAX=1`，
  即 negamax；`=0` 会让对手"帮我方赢"，那是错的，只留作诊断旋钮）。

## ⚠️ 回合内是**顺序决策**（§2.1），不是同时决策

```
回合开始 → P0 决策 → 执行（后手看到先手做了什么）→ P1 决策 → 执行 → 回合结算(advance_round)
```

⇒ 每个"决策回合"是**两层 ply**：`(r, P0)` → `(r, P1)`，树按这个顺序交替展开（`ply % 2`：
0 = P0、1 = P1）。默认 3 个稀疏回合 = 6 层。**不做"同时动作"**（同时动作会让后手看不到先手，与规则不符）。

`rounds_done` 记账（"已结算几个回合"，相对 rollout 窗口起点）：
* 在 `(r, P0)` 节点上，先 `advance_round()` 把 `r-1-rounds_done` 个 HOLD 回合推进掉，再落 op
  ⇒ 子节点 `rounds_done = r-1`（回合 r 还没结算）；
* 在 `(r, P1)` 节点上，落 op 后 `advance_round()` ⇒ 子节点 `rounds_done = r`；
* 叶子评估 = 从该节点起再 `advance_round()` 到 `horizon` 回合（剩下的稀疏回合按 HOLD 处理）⇒
  叶子状态是"同样的 16 回合末"，和现役的叶子**同口径可比**。

## 成本

* 每条迭代 = 一次 PUCT 选路 + **1 个**新节点（clone + apply）+ 1 次叶子（tail advance + V 网）。
* 内部节点**不加 Q 网**，只做 P/N/W 记账（§3.2）。
* 🧠 叶子值按节点**缓存**（`_Node.leaf_v`）：引擎 `advance_round` 在不开 RNG-perturb 时是**确定性**的，
  同一条路径的 tail 只会算出同一个叶子 ⇒ 重复访问只花记账时间。
  ⚠️ 因此本模块**不消费引擎 RNG**；`AZAI_FLAT_RNG_PERTURB=1` 在稀疏臂里被忽略（调用方会打一行警告）。

## env 开关（全部可配；默认值 = §3.4 已定参数）

| env | 默认 | 说明 |
|---|---|---|
| `AZAI_FLAT_SPARSE_UCB` | `0` | **总开关**；`1` = 阶段 2 换成稀疏 PUCT（默认 0 ⇒ 现役逐位不变） |
| `AZAI_SPARSE_UCB_ROUNDS` | `1,4,8` | 稀疏回合（**1-based**，相对 rollout 窗口；可扫 `1,2,4,8,12` / `1,8,16`） |
| `AZAI_SPARSE_UCB_C_PUCT` | `1.0` | PUCT 探索常数 |
| `AZAI_SPARSE_UCB_LEAF_CKPT` | 空=用调用方传入的值网（部署口径 = `posnet_A_k5_m32` 的 value_state）<br>`auto` = 按 `AZAI_FEAT_FIREABLE` 选 `checkpoints/posnet_A_k5_m32.pt`（42 维）或 `..._fireable_m1.pt`（66 维）<br>其它 = 显式 ckpt 路径 |
| `AZAI_SPARSE_UCB_PRIOR_CKPT` | `training_history/qnet_action/stats_mlp_bce_e30.pt` | 类先验 MLP（42 维 stats → 24 类） |
| `AZAI_SPARSE_UCB_PRIOR_MODE` | `prob` | `prob` = 用 MLP 输出（合法类上归一化）；`uniform` = 合法类均匀（诊断用） |
| `AZAI_SPARSE_UCB_MASK` | `fireable` | 合法类来源：`fireable`（`fireable_features(mode=1)`）\| `classmask`（`decoder.make_class_mask`） |
| `AZAI_SPARSE_UCB_OPP_MINIMAX` | `1` | `1` = 对手节点按 negamax 选（最小化我方叶子值）；`0` = 对手也最大化我方值（错，仅诊断） |
| `AZAI_SPARSE_UCB_SEED` | 空=`AZAI_FLAT_SEED` | 位置采样的随机种子（同 seed ⇒ 完全可复现） |
| `AZAI_SPARSE_UCB_TOPK` | `0` | **成本 mitigation a**：每个节点只保留先验最高的 k 个合法类（0 = 全部；建议 8~16） |
| `AZAI_SPARSE_UCB_KEEP_HOLD` | `1` | topk 时**强制保留 HOLD**（否则树永远学不会"这一手该空过"） |

## 叶子动作价值：`AZAI_QMLP_LEAF_K`（2026-11-15）

与 `AZAI_LEAF_LIGHTNING_K` / `AZAI_LEAF_BUILD_K`（常数 × **流量计数**）同构，但**系数是网络预测**：

```
leaf_v += λ × Σ_{根→叶 路径上每个 root_player 动作节点 i} Q_mlp( stats42(s_i), encode_ops(a_i) )
```

* `Q_mlp` = **stats42 + action24 → 128 → 128 → 1** 的小 MLP（`my_ai/az_intent/qmlp_leaf.py`，
  标签 = 搜索 Q；见 `docs/search_q_distill_20261114.md` 与 `docs/plan_qmlp_leaf_20261115.md`）。
  **没有 board CNN** ⇒ 单次前向 ≪ `posnet_A_k5_m32`。
* `a_i` 含 **HOLD**（24 维里的类 23 onehot，空 op 列表天然编码成它）；**对手动作不计**
  （守卫 `node.mover == self.root_player`，与 lightning_k 逐字相同）。
* `stats42` **复用本节点已经算过的那份**（`_prepare()` 给先验 MLP 算的；存在 `node.stats42`），
  只有 per-decision 的根需要现算一次 ⇒ 增量成本 ≈ 每个动作节点 1 次 66 维小 forward。
* λ 默认 **0** ⇒ 不加载网络、不累加、叶子一行都不执行（现役逐位不变 + 零开销）。
* ⚠️ 量纲：搜索 Q 的**绝对值主要来自局面**（`E[Q] ≈ +0.03`），3 个 root_player 动作的路径和
  ≈ +0.09 ⇒ `λ×ΣQ` 里有一个**与候选无关的常数偏置**（同一决策的候选共享 ⇒ 不改排序）；
  真正改排序的是决策内离差（Q 的决策内 std ≈ 0.016）⇒ λ 该取多大见计划文档 §2。

## 用法

    from my_ai.az_intent.sparse_ucb import config_from_env, SparseUcbTree
    cfg = config_from_env(horizon=16)
    tree = SparseUcbTree(root_state, root_player=0, horizon=16, cfg=cfg, seed=123,
                         leaf_fn=lambda sts: value_of_states(sts))
    out = tree.run(64)          # out["value"] = W/N（根）、out["root_children"] = 每类的 N/W/Q/P

（`FlatRolloutGreedy._sparse_ucb_value()` 就是上面那几行的封装。）
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]          # code/my_ai/az_intent/ -> 仓库根
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

__all__ = [
    "DEFAULT_PRIOR_CKPT",
    "DEFAULT_QMLP_CKPT",
    "DEFAULT_ROUNDS",
    "LEAF_CKPT_42",
    "LEAF_CKPT_66",
    "N_CLASS",
    "SparseUcbConfig",
    "SparseUcbTree",
    "class_legal_mask",
    "config_from_env",
    "load_prior_net",
    "resolve_leaf_model",
    "sample_op_for_class",
    "sparse_ucb_enabled",
]

N_CLASS = 24                 # 0-15 塔型 / 16 降级 / 17-20 超武 / 21-22 基地 / 23 HOLD
HOLD = 23
DEFAULT_ROUNDS = (1, 4, 8)
DEFAULT_PRIOR_CKPT = "training_history/qnet_action/stats_mlp_bce_e30.pt"
# 小 MLP Q 网（stats42 + action24 → Q；`AZAI_QMLP_LEAF_K` 用）。见 `qmlp_leaf.py`
# 与 `docs/plan_qmlp_leaf_20261115.md`。
DEFAULT_QMLP_CKPT = "checkpoints/qmlp_leaf_stats42_search.pt"
LEAF_CKPT_42 = "checkpoints/posnet_A_k5_m32.pt"
LEAF_CKPT_66 = "checkpoints/posnet_A_k5_m32_fireable_m1.pt"
STATS_BASE_DIM = 42          # 先验 MLP 的输入宽度（SDK encode_stats；fireable 是追加在后面）
DUMP_PATH_ENV_DEFAULT = "match_results/sparse_ucb_dump"
DUMP_VERSION = 3             # dump 格式版本（JSONL header 里带；改字段就 +1）
#   v3（2026-11-13）：`cands[]` 增可选 `leaf_n` / `leaf_mean` / `leaf_std`
#   （`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1` 才出现；默认 0 ⇒ 与 v2 逐字节相同）。

_WARNED: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(msg, flush=True)


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (_REPO / p)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(float(raw))
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} 不是整数") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} 不是浮点数") from exc


def sparse_ucb_enabled() -> bool:
    """`AZAI_FLAT_SPARSE_UCB=1` ⇒ 阶段 2 走稀疏 PUCT。默认 0（现役逐位不变）。"""
    return os.environ.get("AZAI_FLAT_SPARSE_UCB", "0").strip() == "1"


# ══════════════════════════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════════════════════════


class SparseUcbConfig:
    """一次搜索用的稀疏 UCB 配置（env 解析结果；模型对象在 `run` 前由调用方绑好）。"""

    __slots__ = ("rounds", "horizon", "c_puct", "prior_mode", "prior_ckpt", "leaf_ckpt",
                 "mask_mode", "opp_minimax", "seed", "op_tries", "max_ply", "topk",
                 "keep_hold", "dump", "dump_path", "dump_cands", "dump_every",
                 "dump_max", "dump_min_round", "dump_cd0", "dump_needy", "dump_trees",
                 "dump_leaf_stats", "perdecision",
                 "snap", "snap_iters", "firstvisit", "root_c_puct", "min_visit", "kill_k", "tower_k",
                 "build_k", "lightning_k", "qmlp_leaf_k", "qmlp_ckpt",
                 "cand_light_reward", "cand_resample",
                 "cls_prior", "cls_prior_ckpt", "cls_prior_ppo", "cls_prior_ply",
                 "_leaf_model", "_leaf_feat", "_leaf_src")

    def __init__(self, *, rounds, horizon, c_puct=1.0, prior_mode="prob",
                 prior_ckpt=DEFAULT_PRIOR_CKPT, leaf_ckpt="", mask_mode="fireable",
                 opp_minimax=True, seed=0, op_tries=8, topk=0, keep_hold=True,
                 dump=False, dump_path=DUMP_PATH_ENV_DEFAULT, dump_cands="chosen",
                 dump_every=1, dump_max=0, dump_min_round=0, dump_cd0=False, dump_needy=False,
                 dump_trees=True, dump_leaf_stats=False, perdecision=False, snap=False,
                 snap_iters=None,
                 firstvisit=True, root_c_puct=2.0, min_visit=1, kill_k=0.0, tower_k=0.0,
                 build_k=0.0, lightning_k=0.0, qmlp_leaf_k=0.0, qmlp_ckpt=DEFAULT_QMLP_CKPT,
                 cand_light_reward=0.0, cand_resample=0,
                 cls_prior="off", cls_prior_ckpt="", cls_prior_ppo="", cls_prior_ply=0):
        rounds = [int(r) for r in rounds]
        if not rounds:
            raise ValueError("AZAI_SPARSE_UCB_ROUNDS 解析成空列表")
        if sorted(set(rounds)) != rounds:
            rounds = sorted(set(rounds))
        if rounds[0] < 1:
            raise ValueError(f"AZAI_SPARSE_UCB_ROUNDS 必须 ≥1（1-based），得到 {rounds}")
        if rounds[-1] > int(horizon):
            _warn_once("rounds_clip",
                       f"[sparse] ⚠️ 稀疏回合 {rounds} 超出 horizon={horizon} ⇒ 裁到 ≤horizon")
            rounds = [r for r in rounds if r <= int(horizon)] or [1]
        if prior_mode not in ("prob", "uniform"):
            raise ValueError(f"AZAI_SPARSE_UCB_PRIOR_MODE 只支持 prob|uniform，得到 {prior_mode!r}")
        if mask_mode not in ("fireable", "classmask"):
            raise ValueError(f"AZAI_SPARSE_UCB_MASK 只支持 fireable|classmask，得到 {mask_mode!r}")
        self.rounds = rounds
        self.horizon = int(horizon)
        self.c_puct = float(c_puct)
        self.prior_mode = str(prior_mode)
        self.prior_ckpt = str(prior_ckpt)
        self.leaf_ckpt = str(leaf_ckpt)
        self.mask_mode = str(mask_mode)
        self.opp_minimax = bool(opp_minimax)
        self.seed = int(seed)
        self.op_tries = max(1, int(op_tries))
        self.topk = max(0, int(topk))
        self.keep_hold = bool(keep_hold)
        # ── 诊断 dump（2026-11-07；`AZAI_SPARSE_UCB_DUMP=1`；**默认关 ⇒ 搜索行为逐位不变**）──
        #   只读记录：把树结构/每条边/每个叶子的 V 写进 JSONL（见 `docs/sparse_ucb_dump_format_20261107.md`）。
        #   dump 关时**不产生任何额外工作**（`payload()` 不会被调用，`_root` 也不留）。
        self.dump = bool(dump)
        self.dump_path = str(dump_path or DUMP_PATH_ENV_DEFAULT)
        assert dump_cands in ("chosen", "chosen+hold", "all"), dump_cands
        self.dump_cands = str(dump_cands)
        self.dump_every = max(1, int(dump_every))
        self.dump_max = max(0, int(dump_max))
        self.dump_min_round = max(0, int(dump_min_round))
        self.dump_cd0 = bool(dump_cd0)
        # `AZAI_SPARSE_UCB_DUMP_NEEDY=1` ⇒ 只落"**能放闪电但钱不够**"的决策
        #   （`能量 cd==0` 且 `coins < 90`）—— 用来研究"拆塔凑钱→放闪电"这条路。
        self.dump_needy = bool(dump_needy)
        # `AZAI_SPARSE_UCB_DUMP_TREES=0` ⇒ **只记候选清单**（bundle/classes/score/root_value），
        # 不序列化树 ⇒ 可以配 `_DUMP_CANDS=all` 看"阶段1 到底给了哪些候选"而不爆盘。
        self.dump_trees = bool(dump_trees)
        # `AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1`（2026-11-13）：给**每个候选**收集 64 次迭代各自
        #   落到的那颗叶子值（`_leaf_value` 返回值），dump 时输出 `leaf_mean`/`leaf_std`。
        #   ⚠️ 只在 `dump` 开时才有意义；默认 0 ⇒ 不收集、dump 里不出现那三个字段（零开销）。
        self.dump_leaf_stats = bool(dump_leaf_stats)
        # per-decision 形态（方案 `docs/plan_sparse_ucb_perdecision_20261107.md`）：
        #   一棵树、根 = 决策点、根子 = 全部候选 bundle、总迭代 = 候选数×每候选迭代数（不省成本）。
        #   默认 0 ⇒ 现役 per-candidate（逐位不变）。
        self.perdecision = bool(perdecision)
        # ── 探索修复（2026-11-08，只影响 per-decision 的**根**）────────────────────────
        # ① **首采一轮**（first-play urgency）：根上还有未访问的候选时，先按"类顺序"把它们各采一次。
        #    v1 的病灶：均匀先验 P=1/48 + c_puct=1 ⇒ N=1 时探索项只有 0.021，而领先者 Q≈+0.4
        #    ⇒ 前 300+ 次迭代 47/48 个候选**零样本**（见 `docs/sparse_ucb_perdecision_ab_20261107.md` §6）。
        # ② **根上单独的探索系数** `root_c_puct`（默认 2.0，= cfg.c_puct 的 2×）：
        #    首采一轮之后，N=1 时探索项 ≈ 2·(1/48)·√48/2 ≈ 0.14，与 Q 的量级可比 ⇒ 不再一锁到底。
        #    ⚠️ 扫出来的折中（48 候选富局面、3072 迭代，`sweep_sparse_ucb_root_cpuct.py`）：
        #      0.5→top1 48.8% / 1.0→52.1% / **2.0→15.1%** / 3.0→7.0% / 5.0→3.5% / 8.0→2.9%
        #    （均匀基线 = 1/48 = 2.1%）⇒ 5~10× 会让"动态分配"退化回近似均匀，所以默认取 2.0。
        self.firstvisit = bool(firstvisit)
        self.root_c_puct = float(root_c_puct)
        # 每个候选的最低访问数（`AZAI_SPARSE_UCB_MINVISIT`，默认 1 = 首采一轮；
        # k>1 ⇒ 最终 max 前每个候选先攒 k 个样本，让各候选 Q 的样本数可比（P0-3 的简单解法）。
        self.min_visit = max(0, int(min_visit))
        # **K_KILL**（`AZAI_LEAF_KILL_K`）：叶子上 `v += K_KILL × 敌方蚁被我方击杀数`。
        #   与 `AZAI_LEAF_ANT_K`（存量差）不同，这只奖励"真的被打死"的敌方蚁：
        #   消失 = 击杀 + 老死(工蚁 age>=65) + 抵达基地(我方基地血下降数) ⇒ 击杀 = 消失 − 老死 − 抵达。
        #   默认 0 ⇒ 完全不记账（零开销、逐位不变）。
        self.kill_k = float(kill_k)
        # **K_TOWER**（`AZAI_LEAF_TOWER_K`）：叶子上 `v += K_TOWER × 我方塔数`（非终局才加）。
        #   默认 0 ⇒ 完全不碰（逐位一致、零开销）。负值 = "降低塔的价值"。
        self.tower_k = float(tower_k)
        # **K_BUILD**（`AZAI_LEAF_BUILD_K`）：叶子上 `v += K_BUILD × 我方建塔次数`（非终局才加）。
        #   ⚠️ 与 K_TOWER（存量）不同：这是**流量**（从树根走到叶子，root_player 一共落了多少个
        #   BUILD_TOWER op，含 per-decision 根上候选 bundle 里的建塔），与"此刻塔数"无关 ⇒ 不被
        #   "建塔出现在 0 塔局面"的选择效应污染。负值 = 罚"建塔"这个动作（塔的账：建塔被高估）。
        #   默认 0 ⇒ 完全不记账（零开销、逐位不变）。
        self.build_k = float(build_k)
        # **K_LIGHTNING**（`AZAI_LEAF_LIGHTNING_K`）：叶子上 `v += K_LIGHTNING × 我方放闪电次数`
        #   （非终局才加）。与 K_BUILD 同构（**流量**计数），只是把 op 从 11(BUILD_TOWER) 换成
        #   21(USE_LIGHTNING_STORM)。量纲来源 = 反事实差分探针测出的**闪电因果贡献 +4.10 HP**
        #   （`docs/counterfactual_probe_20261112.md`；叶子值 ∈[-1,1]=20HP ⇒ +4.10HP = 0.205 V）。
        #   ⚠️ 闪电的 +4.1 已含它带来的击杀 ⇒ 这一项**必须**与 K_KILL 单开（叠加会重复计击杀）。
        #   默认 0 ⇒ 完全不记账（零开销、逐位不变）。
        self.lightning_k = float(lightning_k)
        # **K_QMLP**（`AZAI_QMLP_LEAF_K`，2026-11-15）：叶子上 `v += λ × Σ_{路径上我方每个动作} Q_mlp`。
        #   与 K_LIGHTNING/K_BUILD（常数 × 流量计数）同构，但系数是**网络预测的 Q**
        #   （`qmlp_leaf.QMlpLeafNet`：stats42 + action24 → 128 → 128 → 1，**无 board CNN**；
        #   标签 = 搜索 Q，见 `docs/search_q_distill_20261114.md`）。含 HOLD，对手动作不计。
        #   默认 0 ⇒ 不加载网络、不累加、叶子一行都不执行（现役逐位不变 + 零开销）。
        self.qmlp_leaf_k = float(qmlp_leaf_k)
        self.qmlp_ckpt = str(qmlp_ckpt or DEFAULT_QMLP_CKPT)
        # 阶段 1 闪电奖励 λ（`AZAI_CAND_LIGHTNING_S1_REWARD`，2026-11-13）：**本模块不消费**，只把
        #   值抄进 dump header ⇒ 从 dump 就能确认"这一臂开了多少"，不必回头看 env/命令行。
        #   真正的加法在 `unified_cand.UnifiedCandidateGen._apply_light_reward`。默认 0。
        self.cand_light_reward = float(cand_light_reward)
        # decode shuffle + 不完整类组作废重采样（`AZAI_CAND_RESAMPLE`，2026-11-14）：**本模块不消费**，
        #   只把值抄进 dump header ⇒ 从 dump 就能确认"这一臂到底开没开"（照 `cand_light_reward` 的先例）。
        #   真正的实现在 `unified_cand.UnifiedCandidateGen`（`_decode_group` / 主循环）。默认 0。
        self.cand_resample = int(cand_resample)
        # ── 类先验三档（`AZAI_CLS_PRIOR`，2026-11-19；**默认 off = 现役 stats-MLP，逐位不变**）──
        #   off（默认）⇒ `SparseUcbTree._cls_prior = None` ⇒ `_prepare` 走原来那一行，一个字节都不多算；
        #   tiny_cnn  ⇒ 蒸馏 PPO 的小 CNN（能看棋盘；`code/my_ai/az_intent/cls_prior.py`）；
        #   ppo_root  ⇒ 只有 `ply <= cls_prior_ply`（默认 0）的节点问完整 PPO，更深回落 stats-MLP；
        #   ppo_all   ⇒ 每个节点都问 PPO（**上界探针，不用于对局**：+44% 决策耗时）。
        #   这里只存配置，**不加载任何模型**（惰性在 `SparseUcbTree.__init__` 的 `resolve_cls_prior`）。
        self.cls_prior = str(cls_prior or "off").strip().lower() or "off"
        if self.cls_prior not in ("off", "tiny_cnn", "ppo_root", "ppo_all"):
            raise ValueError(f"AZAI_CLS_PRIOR 只支持 off|tiny_cnn|ppo_root|ppo_all，得到 {self.cls_prior!r}")
        self.cls_prior_ckpt = str(cls_prior_ckpt or "")
        self.cls_prior_ppo = str(cls_prior_ppo or "")
        self.cls_prior_ply = max(0, int(cls_prior_ply))
        # 诊断：迭代里程碑上的**候选访问分布快照**（默认关；`AZAI_SPARSE_UCB_SNAP=1`）
        #   用来回答"集中是早期就锁死（过早集中）还是 Q 稳定后才集中（健康利用）"。
        self.snap = bool(snap)
        self.snap_iters = ([int(x) for x in (snap_iters or (48, 150, 300, 600, 1200, 3072))]
                           if self.snap else [])
        self.max_ply = 2 * len(rounds)      # 每回合两层 ply（P0 先、P1 后）
        self._leaf_model = None
        self._leaf_feat = None
        self._leaf_src = "?"

    def describe(self) -> str:
        _k = f"topk={self.topk}{'+HOLD' if self.keep_hold else ''} " if self.topk else ""
        _q = (f"qmlp_k={self.qmlp_leaf_k:g}@{Path(self.qmlp_ckpt).name} "
              if self.qmlp_leaf_k != 0.0 else "")
        return (f"[sparse] rounds={self.rounds} c_puct={self.c_puct:.2f} "
                f"{_k}prior={self.prior_mode}@{Path(self.prior_ckpt).name} "
                f"mask={self.mask_mode} leaf={self._leaf_src} {_q}"
                f"cls_prior={self.cls_prior}{'' if self.cls_prior == 'off' else f'@ply{self.cls_prior_ply}'} "
                f"opp_minimax={int(self.opp_minimax)} seed={self.seed} horizon={self.horizon}")


def config_from_env(*, horizon: int, seed: int | None = None, leaf_model=None,
                    leaf_feat=None) -> SparseUcbConfig:
    """从 env 建配置（不自查总开关；调用方自己看 `sparse_ucb_enabled()`）。"""
    raw = os.environ.get("AZAI_SPARSE_UCB_ROUNDS", "").strip() or ",".join(str(r) for r in DEFAULT_ROUNDS)
    try:
        rounds = [int(x) for x in raw.replace(";", ",").split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError(f"AZAI_SPARSE_UCB_ROUNDS={raw!r} 解析失败（要 '1,4,8' 这种）") from exc
    if seed is None:
        raw_seed = os.environ.get("AZAI_SPARSE_UCB_SEED", "").strip()
        seed = int(raw_seed) if raw_seed else _env_int("AZAI_FLAT_SEED", 0)

    cfg = SparseUcbConfig(
        rounds=rounds,
        horizon=int(horizon),
        c_puct=_env_float("AZAI_SPARSE_UCB_C_PUCT", 1.0),
        prior_mode=os.environ.get("AZAI_SPARSE_UCB_PRIOR_MODE", "prob").strip().lower() or "prob",
        prior_ckpt=os.environ.get("AZAI_SPARSE_UCB_PRIOR_CKPT", "").strip() or DEFAULT_PRIOR_CKPT,
        leaf_ckpt=os.environ.get("AZAI_SPARSE_UCB_LEAF_CKPT", "").strip(),
        mask_mode=os.environ.get("AZAI_SPARSE_UCB_MASK", "fireable").strip().lower() or "fireable",
        opp_minimax=_env_int("AZAI_SPARSE_UCB_OPP_MINIMAX", 1) != 0,
        seed=int(seed),
        op_tries=_env_int("AZAI_SPARSE_UCB_OP_TRIES", 8),
        topk=_env_int("AZAI_SPARSE_UCB_TOPK", 0),
        keep_hold=_env_int("AZAI_SPARSE_UCB_KEEP_HOLD", 1) != 0,
        dump=os.environ.get("AZAI_SPARSE_UCB_DUMP", "0").strip() == "1",
        dump_path=os.environ.get("AZAI_SPARSE_UCB_DUMP_PATH", "").strip() or DUMP_PATH_ENV_DEFAULT,
        dump_cands=os.environ.get("AZAI_SPARSE_UCB_DUMP_CANDS", "chosen").strip() or "chosen",
        dump_every=_env_int("AZAI_SPARSE_UCB_DUMP_EVERY", 1),
        dump_max=_env_int("AZAI_SPARSE_UCB_DUMP_MAX", 0),
        dump_min_round=_env_int("AZAI_SPARSE_UCB_DUMP_MIN_ROUND", 0),
        dump_cd0=_env_int("AZAI_SPARSE_UCB_DUMP_CD0", 0) != 0,
        dump_needy=_env_int("AZAI_SPARSE_UCB_DUMP_NEEDY", 0) != 0,
        dump_trees=_env_int("AZAI_SPARSE_UCB_DUMP_TREES", 1) != 0,
        dump_leaf_stats=_env_int("AZAI_SPARSE_UCB_DUMP_LEAF_STATS", 0) != 0,
        perdecision=os.environ.get("AZAI_SPARSE_UCB_PERDECISION", "0").strip() == "1",
        snap=os.environ.get("AZAI_SPARSE_UCB_SNAP", "0").strip() == "1",
        snap_iters=([int(x) for x in os.environ.get(
            "AZAI_SPARSE_UCB_SNAP_ITERS", "48,150,300,600,1200,3072").replace(
                ";", ",").split(",") if x.strip()]
                    if os.environ.get("AZAI_SPARSE_UCB_SNAP", "0").strip() == "1" else None),
        # 探索修复（只影响 per-decision 的根；默认开 = 修好 v1 的"过早锁定"）
        firstvisit=_env_int("AZAI_SPARSE_UCB_FIRSTVISIT", 1) != 0,
        root_c_puct=_env_float("AZAI_SPARSE_UCB_ROOT_C_PUCT", 2.0),
        min_visit=_env_int("AZAI_SPARSE_UCB_MINVISIT", 1),
        kill_k=_env_float("AZAI_LEAF_KILL_K", 0.0),
        tower_k=_env_float("AZAI_LEAF_TOWER_K", 0.0),
        build_k=_env_float("AZAI_LEAF_BUILD_K", 0.0),
        lightning_k=_env_float("AZAI_LEAF_LIGHTNING_K", 0.0),
        qmlp_leaf_k=_env_float("AZAI_QMLP_LEAF_K", 0.0),
        qmlp_ckpt=os.environ.get("AZAI_QMLP_CKPT", "").strip() or DEFAULT_QMLP_CKPT,
        cand_light_reward=_env_float("AZAI_CAND_LIGHTNING_S1_REWARD", 0.0),
        cand_resample=_env_int("AZAI_CAND_RESAMPLE", 0),
        # 类先验三档（默认 off = 现役 stats-MLP；见 `cls_prior.py`）
        cls_prior=os.environ.get("AZAI_CLS_PRIOR", "off").strip().lower() or "off",
        cls_prior_ckpt=os.environ.get("AZAI_CLS_PRIOR_CKPT", "").strip(),
        cls_prior_ppo=os.environ.get("AZAI_CLS_PRIOR_PPO", "").strip(),
        cls_prior_ply=_env_int("AZAI_CLS_PRIOR_PLY", 0),
    )
    cfg._leaf_model, cfg._leaf_feat, cfg._leaf_src = resolve_leaf_model(
        cfg.leaf_ckpt, leaf_model, leaf_feat)
    return cfg


# ══════════════════════════════════════════════════════════════════════════
# 类先验 MLP（stats-only，42 → 24）：`training_history/qnet_action/stats_mlp_bce_e30.pt`
# ══════════════════════════════════════════════════════════════════════════


class _StatsPriorNet:
    """`statsmlp_bce.py` 的 MLP：42 → 128 → 128 → 24，Sigmoid（权重文件名 `stats_mlp_bce_e30.pt`）。"""

    def __init__(self, path: Path):
        import torch
        import torch.nn as nn

        sd = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        # ckpt 是 `statsmlp_bce.py` 的 `MLP.state_dict()` ⇒ 键带 `net.` 前缀；这里统一去掉，
        # 让 42→128→128→24 的 `nn.Sequential` 直接 `load_state_dict`。
        if sd and all(k.startswith("net.") for k in sd):
            sd = {k[len("net."):]: v for k, v in sd.items()}
        w0 = sd["0.weight"]
        in_dim, hid = int(w0.shape[1]), int(w0.shape[0])
        w4 = sd["4.weight"]
        out_dim = int(w4.shape[0])
        if in_dim != STATS_BASE_DIM:
            raise ValueError(f"先验 MLP 输入宽度 {in_dim} != {STATS_BASE_DIM}（{path}）")
        if out_dim != N_CLASS:
            raise ValueError(f"先验 MLP 输出宽度 {out_dim} != {N_CLASS}（{path}）")
        net = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(),
                            nn.Linear(hid, hid), nn.ReLU(),
                            nn.Linear(hid, out_dim), nn.Sigmoid())
        net.load_state_dict(sd)
        net.eval()
        self.net = net
        self.path = str(path)
        self.in_dim = in_dim

    def probs(self, stats: np.ndarray) -> np.ndarray:
        """单条 42 维 stats → (24,) 类概率（sigmoid 输出，**未**在合法类上归一化）。"""
        import torch
        x = torch.from_numpy(np.asarray(stats[: self.in_dim], dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            out = self.net(x)
        return np.asarray(out.squeeze(0).cpu().numpy(), dtype=np.float64)


_PRIOR_CACHE: dict[str, _StatsPriorNet] = {}


def load_prior_net(path: str) -> _StatsPriorNet:
    p = _abs(path)
    key = str(p.resolve())
    if key not in _PRIOR_CACHE:
        if not p.exists():
            raise FileNotFoundError(f"AZAI_SPARSE_UCB_PRIOR_CKPT 指向的文件不存在: {p}")
        _PRIOR_CACHE[key] = _StatsPriorNet(p)
    return _PRIOR_CACHE[key]


# ══════════════════════════════════════════════════════════════════════════
# 叶子值网（通用接口）："" = 用调用方的（部署 = posnet_A_k5_m32 的 value_state）
#                        "auto" = 按 AZAI_FEAT_FIREABLE 选 42 维 / 66 维
# ══════════════════════════════════════════════════════════════════════════

_LEAF_CACHE: dict[str, tuple] = {}


def _ckpt_stats_width(path: Path) -> int:
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    for key in ("value_state", "pos_state", "class_state"):
        st = ck.get(key)
        if isinstance(st, dict) and "stats_mlp.0.weight" in st:
            return int(st["stats_mlp.0.weight"].shape[1])
    raise ValueError(f"{path} 里找不到 stats_mlp.0.weight（认不出 stats 宽度）")


def resolve_leaf_model(leaf_ckpt: str, caller_model, caller_feat) -> tuple:
    """返回 `(value_model, feature_extractor, 来源标签)`。

    * 空串（默认）⇒ **原样返回调用方的**（部署口径 = `posnet_A_k5_m32` 的 value_state，
      逐位等于独立加载同一个 ckpt，但省一次加载）；
    * `auto` ⇒ 按 `AZAI_FEAT_FIREABLE` 选 42 维 / 66 维入库 ckpt；
    * 其它 ⇒ 显式路径（宽度必须与当前 `AZAI_FEAT_FIREABLE` 匹配，否则**报错**而不是静默错位）。
    """
    from my_ai.fireable_features import FIREABLE_DIM, fireable_mode

    raw = (leaf_ckpt or "").strip()
    if not raw or raw.lower() in ("caller", "current", "self"):
        name = type(caller_model).__name__ if caller_model is not None else "None"
        return caller_model, caller_feat, f"caller({name})"
    if raw.lower() == "auto":
        path = LEAF_CKPT_42 if fireable_mode() == 0 else LEAF_CKPT_66
    else:
        path = raw
    p = _abs(path)
    if not p.exists():
        raise FileNotFoundError(f"AZAI_SPARSE_UCB_LEAF_CKPT 指向的文件不存在: {p}")
    key = str(p.resolve())
    if key in _LEAF_CACHE:
        return _LEAF_CACHE[key]

    width = _ckpt_stats_width(p)
    expected = STATS_BASE_DIM + (FIREABLE_DIM if fireable_mode() > 0 else 0)
    if width != expected:
        raise ValueError(
            f"叶子值网 {p.name} 要 {width} 维 stats，但当前 AZAI_FEAT_FIREABLE={fireable_mode()} "
            f"⇒ 输入是 {expected} 维。请把两者对齐（42 维配 AZAI_FEAT_FIREABLE=0，"
            f"66 维配 =1）")

    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.fireable_features import FeatureExtractor
    _c, _p, model = load_three_models(str(p), stats_dim=width)
    model.eval()
    feat = FeatureExtractor(max_actions=96)
    out = (model, feat, f"ckpt({p.name},{width}d)")
    _LEAF_CACHE[key] = out
    return out


# ══════════════════════════════════════════════════════════════════════════
# 合法类 + 单动作生成（位置 = 合法格里均匀随机，v1）
# ══════════════════════════════════════════════════════════════════════════

_BAN_CACHE: dict[str, list[int]] = {}


def _banned_classes() -> list[int]:
    """`AZAI_BAN_CLASSES`（逗号分隔）—— 与 `decoder.make_class_mask` 同一口径。"""
    raw = os.environ.get("AZAI_BAN_CLASSES", "").strip()
    if raw in _BAN_CACHE:
        return _BAN_CACHE[raw]
    out: list[int] = []
    if raw:
        for c in raw.split(","):
            try:
                out.append(int(c))
            except ValueError:
                _warn_once(f"ban:{c}",
                           f"[sparse] ⚠️ 忽略非法类号 {c!r}（AZAI_BAN_CLASSES={raw!r}）")
    _BAN_CACHE[raw] = out
    return out


def class_legal_mask(state, player: int, mode: str = "fireable") -> np.ndarray:
    """(24,) bool：当前局面该玩家**此刻能执行**的类。

    * `fireable`（默认，§3.4）= `my_ai.fireable_features.fireable_features(mode=1)`
      —— "结构可用 ∧ 买得起"（含 EMP 禁建/禁降、升级要求直接父级、超武要求 cd==0）；
    * `classmask` = `my_ai.decoder.make_class_mask`（粗口径 + 会应用 `AZAI_BAN_CLASSES`）。
    """
    player = int(player)
    if mode == "classmask":
        from my_ai.decoder import make_class_mask
        return np.asarray(make_class_mask(state, player), dtype=bool)

    try:
        from my_ai.fireable_features import FIREABLE_DIM, fireable_features
        f = np.asarray(fireable_features(state, player, 1), dtype=np.float64).reshape(-1)
        if f.shape[0] != N_CLASS:
            raise ValueError(f"fireable 宽度 {f.shape[0]} != {N_CLASS}")
        legal = f > 0.0
        if not legal.any():
            # 理论上不可能（HOLD 恒可用、免费），落兜底
            raise ValueError("fireable 全 0")
    except Exception as exc:  # noqa: BLE001
        _warn_once("fireable_fallback",
                   f"[sparse] ⚠️ fireable_features 不可用（{type(exc).__name__}: {exc}）"
                   "⇒ 退回 decoder.make_class_mask")
        from my_ai.decoder import make_class_mask
        return np.asarray(make_class_mask(state, player), dtype=bool)

    for c in _banned_classes():
        if 0 <= c < legal.shape[0]:
            legal[c] = False
    if not legal.any():
        legal[HOLD] = True
    return legal


def state_summary(st) -> dict:
    """**任意节点**处的局面摘要（短键，控制 dump 体积）。

    `ants` 蚂蚁数 / `ahp` 蚂蚁总血量 / `tow` 塔数 / `hp` 基地血 / `coins` / `cd` 闪电冷却 / `r` 回合。
    用途：把 leaf_v 组间差异拆到"敌方还剩几只蚁 / 基地血 / 塔数"上（机制分析），
    也方便以后**任意节点**级别的分析，不用再重跑。
    """
    try:
        return {
            "ants": [len(list(st.ants_of(p))) for p in (0, 1)],
            "ahp": [int(sum(int(a.hp) for a in st.ants_of(p))) for p in (0, 1)],
            "tow": [len(list(st.towers_of(p))) for p in (0, 1)],
            "hp": [int(b.hp) for b in st.bases],
            "coins": [int(x) for x in st.coins],
            "cd": [int(st.weapon_cooldowns[p][1]) for p in (0, 1)],
            "r": int(getattr(st, "round_index", -1)),
        }
    except Exception:  # noqa: BLE001 —— 诊断字段失败绝不能影响搜索
        return {}


def _cells_valid() -> list[tuple[int, int]]:
    """超武可落的格（与 `decoder.make_position_masks` 一致：非 VOID 的全部格）。"""
    global _VALID_CELLS
    if _VALID_CELLS is None:
        from SDK.utils.constants import MAP_PROPERTY, MAP_SIZE, Terrain
        _VALID_CELLS = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)
                        if int(MAP_PROPERTY[x][y]) != int(Terrain.VOID)]
    return _VALID_CELLS


_VALID_CELLS: list[tuple[int, int]] | None = None


def sample_op_for_class(state, player: int, ch: int, rng) -> list[tuple[int, int, int]] | None:
    """给类 `ch` 造**一个** op（返回 `[(op_type, arg0, arg1)]`；HOLD = `[]`）。

    * 位置（建塔/升级/降级/超武）：**合法格里均匀随机**（v1，§3.1）；
    * 塔类口径（与 `fireable_features._class_costs` 的差异①一致）：**类 0 只负责"在空格上建"
      （BASIC），类 1-15 只负责"把某座塔升到该类对应的塔型"**（要求目标是当前塔的**直接子级**）。
      这与 `decoder._decode_tower_action` 的"塔类通道落在空格上就建 BASIC"不同 —— 那样同一类会
      表达两种动作，和"每类一个 op"的先验语义冲突；见实现文档 §1.3。
    * 返回 None ⇒ 该类此刻没有可造的 op（调用方按 HOLD 处理并计数）。
    """
    from SDK.utils.constants import (
        HIGHLAND_CELLS, SUPER_WEAPON_STATS, TOWER_UPGRADE_TREE, OperationType, SuperWeaponType,
    )

    from my_ai.decoder import CHANNEL_TO_SUPER_WEAPON, CHANNEL_TO_TOWER_TYPE, SUPER_WEAPON_TO_OP_TYPE

    player = int(player)
    if ch == HOLD:
        return []

    if 0 <= ch <= 15:
        towers = list(state.towers_of(player))
        if ch == 0:
            occupied = {(t.x, t.y) for t in towers}
            cand = [(x, y) for (x, y) in HIGHLAND_CELLS[player] if (x, y) not in occupied]
            if not cand:
                return None
            x, y = cand[int(rng.integers(len(cand)))]
            return [(int(OperationType.BUILD_TOWER), int(x), int(y))]
        target = CHANNEL_TO_TOWER_TYPE[ch]
        cand = [t for t in towers if target in TOWER_UPGRADE_TREE.get(t.tower_type, ())]
        if not cand:
            return None
        tw = cand[int(rng.integers(len(cand)))]
        return [(int(OperationType.UPGRADE_TOWER), int(tw.tower_id), int(target))]

    if ch == 16:
        towers = list(state.towers_of(player))
        if not towers:
            return None
        tw = towers[int(rng.integers(len(towers)))]
        return [(int(OperationType.DOWNGRADE_TOWER), int(tw.tower_id), -1)]

    if 17 <= ch <= 20:
        sw = CHANNEL_TO_SUPER_WEAPON[ch]
        cells = _cells_valid()
        x, y = cells[int(rng.integers(len(cells)))]
        return [(int(SUPER_WEAPON_TO_OP_TYPE[sw]), int(x), int(y))]

    if ch == 21:
        return [(int(OperationType.UPGRADE_GENERATION_SPEED), 0, 0)]
    if ch == 22:
        return [(int(OperationType.UPGRADE_GENERATED_ANT), 0, 0)]
    return None


# ══════════════════════════════════════════════════════════════════════════
# 树
# ══════════════════════════════════════════════════════════════════════════


class _Edge:
    """一条 (class → op → child) 边。`W/N` 从 **root_player** 视角累积。"""

    __slots__ = ("cls", "op", "n", "w", "child")

    def __init__(self, cls: int, op):
        self.cls = int(cls)
        self.op = op            # [(op_type, arg0, arg1)]，[] = 该类退化成 HOLD
        self.n = 0
        self.w = 0.0
        self.child: "_Node | None" = None

    @property
    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class _Node:
    """一个局面节点。`ply` = 已经展开到第几层 ply（`ply//2` = 稀疏回合下标，`ply%2` = 0:P0/1:P1）。

    `cand_root=True` 是 **per-decision 形态的根**：它的"动作"不是类，而是**候选 bundle 列表**
    （`classes` = 候选下标、`priors` = 均匀），见 `docs/plan_sparse_ucb_perdecision_20261107.md`。
    """

    __slots__ = ("state", "ply", "rounds_done", "mover", "classes", "priors", "edges",
                 "n", "w", "leaf_v", "cand_root", "leaf_info", "kills", "builds", "lightnings",
                 "v_raw", "qsum", "qpath", "stats42")

    def __init__(self, state, ply: int, rounds_done: int, mover: int, cand_root: bool = False):
        self.state = state
        self.ply = int(ply)
        self.rounds_done = int(rounds_done)
        self.mover = int(mover)
        self.classes: list[int] | None = None
        self.priors: np.ndarray | None = None
        self.edges: dict[int, _Edge] = {}
        self.n = 0
        self.w = 0.0
        self.leaf_v: float | None = None
        self.cand_root = bool(cand_root)
        self.leaf_info = None      # 叶子处局面快照（只在 dump 时记）
        self.kills = 0             # 从树根走到这个节点，**敌方蚁被我方击杀**的累计数（K_KILL 用）
        self.builds = 0            # 从树根走到这个节点，**我方建塔(BUILD_TOWER)** 的累计数（K_BUILD 用）
        self.lightnings = 0        # 从树根走到这个节点，**我方放闪电(USE_LIGHTNING_STORM)** 的累计数（K_LIGHTNING 用）
        self.v_raw = None          # 诊断：加 K_* 之前的叶值（有任一 K 开着时记）
        self.qsum = 0.0            # 从树根走到这个节点，**我方每个动作节点 Q_mlp 之和**（K_QMLP 用）
        self.qpath: list = []      # [(cls, q), ...]（只 dump 时进 leaf_info；默认空列表几乎零开销）
        self.stats42 = None        # 该节点 stats42 的缓存（`_prepare` 算先验时顺手存，K_QMLP 复用）


def leaf_stat_summary(vals) -> dict | None:
    """一个候选的**叶子值分布**摘要（`leaf_n` / `leaf_mean` / `leaf_std`；空 ⇒ None）。

    · `vals` = 该候选名下收集到的叶子值（每个值 = `_leaf_value()` 的一次返回，
      即"这次迭代走到的那颗叶子"的值；per-decision 时每候选 ≈ `n_rollouts` 个）；
    · `std` 用**总体标准差**（`ddof=0`：这 64 个数就是该候选的全部迭代，不是抽样）；
    · 叶子值 <2 个 ⇒ `std = None`（1 个样本的标准差没有意义，不能写 0.0 伪装成"很稳"）。
    """
    if not vals:
        return None
    n = int(len(vals))
    mean = float(np.mean(np.asarray(vals, dtype=np.float64)))
    std = (float(np.std(np.asarray(vals, dtype=np.float64), ddof=0)) if n >= 2 else None)
    return {"n": n, "mean": round(mean, 6),
            "std": (None if std is None else round(std, 6))}


class SparseUcbTree:
    """一棵稀疏 PUCT 树（每个候选一棵；`run(n_iters)` 后丢掉）。

    参数
    ----
    root_state : 候选已落子之后的状态（`FlatRolloutGreedy.search` 里的 `child`）；
    root_player: 我方座位（叶子值/`Q` 的视角；**不会**被 mutate 到 state 上）；
    horizon    : 回合窗口（= `AZAI_FLAT_HORIZON`）；
    leaf_fn    : `states(list) -> np.ndarray`，**必须**与现役 `_leaf_values` 同口径
                 （含 `AZAI_LEAF_COIN_ALPHA`、`value_tanh`、terminal 处理）；
    seed       : 位置采样种子（同 seed ⇒ 完全可复现）。
    """

    def __init__(self, root_state, root_player: int, horizon: int, cfg: SparseUcbConfig,
                 leaf_fn, seed: int = 0, candidates=None):
        self.root_state = root_state
        self.root_player = int(root_player)
        self.horizon = int(horizon)
        self.cfg = cfg
        self.leaf_fn = leaf_fn
        self.rng = np.random.default_rng(int(seed))
        self._prior = None if cfg.prior_mode == "uniform" else load_prior_net(cfg.prior_ckpt)
        # 类先验三档（`AZAI_CLS_PRIOR`）：**off ⇒ None**（= 现役 stats-MLP 那条路，`_prepare` 里短路）。
        #   `tiny_cnn`（好/便宜）/ `ppo_root`（根附近用完整 PPO）/ `ppo_all`（上界探针）。
        #   ⚠️ 惰性 import：`cls_prior` 自己也不在 import 期拉 torch/PPO（见 `resolve_cls_prior`）。
        self._cls_prior = None
        if getattr(cfg, "cls_prior", "off") != "off":
            from my_ai.az_intent.cls_prior import resolve_cls_prior

            self._cls_prior = resolve_cls_prior(cfg)
        # per-decision 形态（`docs/plan_sparse_ucb_perdecision_20261107.md`）：
        #   `candidates` 非空 ⇒ 根 = **决策点**，根子 = 每个候选 bundle（先验均匀），
        #   每个候选子节点 = 施加该 bundle 后的局面 ⇒ 继续走现役稀疏 PUCT。
        #   `candidates` 为 None ⇒ 现役 per-candidate 形态（根 = 打完某候选之后，动作是"类"）。
        self.candidates = None
        if candidates is not None:
            self.candidates = [[tuple(int(y) for y in op) for op in (b or ())]
                               for b in candidates]
        # 记账（诊断/成本）
        self.n_nodes = 0
        self.n_advances = 0
        self.n_leaf_evals = 0
        self.n_illegal = 0
        self.last_leaf_values: list[float] = []
        # 分项耗时（秒；`perf_counter` 每次 ~0.1 µs，迭代量级 1e2 ⇒ 可忽略）
        self.t = {"select": 0.0, "expand": 0.0, "tail_advance": 0.0, "leaf_net": 0.0}
        self.t_begin = time.perf_counter()
        self._root: _Node | None = None     # 只在 `cfg.dump` 时保留（给 `payload()` 用）
        # 是否给叶子记"局面快照"（敌方蚂蚁数/基地血/塔数…）。默认关 ⇒ `_leaf_value` 里那段不执行。
        self._leaf_record = bool(cfg.dump)
        # 是否按**候选**收集叶子值（`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1`）。
        #   只在 dump 开时生效；关着 ⇒ `self._leaf_by_cand = None` ⇒ `run()` 里那段不执行。
        #   含义：`cand_root` 形态键 = **根上候选下标**（该候选所在子树的叶子值）；
        #   per-candidate 形态（一棵树 = 一个候选）只有一个桶，键 = None。
        self._leaf_stats = bool(cfg.dump and cfg.dump_leaf_stats)
        self._leaf_by_cand: dict | None = ({} if self._leaf_stats else None)
        # ── K_QMLP（`AZAI_QMLP_LEAF_K`，2026-11-15）：小 MLP Q 网（stats42+action24 → Q）──
        #   λ=0（默认）⇒ `self._qmlp = None` ⇒ `_qmlp_add()` 立刻返回（不 import、不加载、零开销）。
        #   λ≠0 ⇒ 现在就把 ckpt 载入（**文件不存在直接报错**，不许静默变成 no-op 把 A/B 骗掉）。
        self._qmlp = None
        if cfg.qmlp_leaf_k != 0.0:
            from my_ai.az_intent.qmlp_leaf import load_qmlp_net
            self._qmlp = load_qmlp_net(cfg.qmlp_ckpt)
        self.n_qmlp_evals = 0

    def _self_acted_node(self, st) -> "_Node":
        """**我方已落子之后**的树起点 `(ply, rounds_done, mover)` —— P0/P1 座位不同（P0-1 修复）。

        规则来自 README §3.3 的回合顺序（P0 先手、P1 后手、两人都动完才 `advance_round`）：
        * 我方是 **P0**：刚在**本回合**先手落子，接下来是**对手（P1）在同一回合**行动
          ⇒ 起点 `(ply=1, rounds_done=0, mover=1)`。`ply=1` 正好是"第 1 个稀疏回合的 P1 ply"：
          `_expand` 算出 `r = rounds[0] = 1`、`adv = 0`（本回合还没结算），P1 落子后 `advance_round`
          ⇒ 子节点 `(2, 1, 0)`，再推进到第 2 个稀疏回合的 P0 ply。**不再多出"我方再走一手"。**
        * 我方是 **P1**：本回合已结算（`advance_round` 由调用方做掉）⇒ 下一回合的 P0 起手，
          起点 `(ply=0, rounds_done=0, mover=0)`。

        ⚠️ 修复前两座位都写 `(0,0,0)` ⇒ P0 座位会**多出一手我方动作**、HOLD 也不是真空过
        （`docs/plan_sparse_ucb_perdecision_fix_20261107.md` §2 P0-1）。
        """
        if self.root_player == 0:
            return _Node(st, 1, 0, 1)
        return _Node(st, 0, 0, 0)

    def _kills_between(self, before, after) -> int:
        """`before → after` 这一步里，**敌方蚁被我方击杀**的数量。

        口径照 `analyze_lightning_vs_tower_kills_256.py`：
        `消失 = 击杀 + 老死(工蚁 age>=65) + 抵达基地(我方基地血下降数)`
        ⇒ `击杀 = len(消失) − 老死 − 抵达`（下界 0）。
        """
        p = 1 - self.root_player
        try:
            before_ants = {int(a.ant_id): (int(a.kind), int(a.age)) for a in before.ants_of(p)}
            after_ids = {int(a.ant_id) for a in after.ants_of(p)}
        except Exception:  # noqa: BLE001
            return 0
        if not before_ants:
            return 0
        vanished = [(k, ag) for aid, (k, ag) in before_ants.items() if aid not in after_ids]
        if not vanished:
            return 0
        old = sum(1 for (k, ag) in vanished if k == 0 and ag >= 65)
        try:
            hp_b = int(before.bases[self.root_player].hp)
            hp_a = int(after.bases[self.root_player].hp)
            arrivals = max(0, hp_b - hp_a)
        except Exception:  # noqa: BLE001
            arrivals = 0
        return max(0, len(vanished) - old - arrivals)

    def _builds_in(self, ops) -> int:
        """`ops` 里 BUILD_TOWER（op 11）的个数（`ops` = [(op_type, arg0, arg1)] 或 Operation 列表）。

        只数"建塔"这个**动作流量**（塔的账：建塔被值网高估 ⇒ 罚建塔次数），
        与"此刻局面有几座塔"（存量）无关 ⇒ 不被"建塔出现在 0 塔局面"的选择效应污染。
        """
        if not ops:
            return 0
        try:
            from SDK.utils.constants import OperationType
            tgt = int(OperationType.BUILD_TOWER)
            n = 0
            for op in ops:
                t = int(getattr(op, "op_type", op[0]))
                if t == tgt:
                    n += 1
            return n
        except Exception:  # noqa: BLE001 —— 诊断计数器绝不能影响搜索
            return 0

    def _lightnings_in(self, ops) -> int:
        """`ops` 里 USE_LIGHTNING_STORM（op 21）的个数（`ops` = [(op_type, arg0, arg1)] 或 Operation 列表）。

        与 `_builds_in` 逐字同构，只把 op 类型从 11(BUILD_TOWER) 换成 21(USE_LIGHTNING_STORM)
        （⚠️ 注意这是 `OperationType` 的号：24 类动作空间里闪电是 **17**，别混）。
        数的是"放闪电"这个**动作流量**（因果贡献 +4.10 HP 的载体），不是"能量冷却好没好"。
        """
        if not ops:
            return 0
        try:
            from SDK.utils.constants import OperationType
            tgt = int(OperationType.USE_LIGHTNING_STORM)
            n = 0
            for op in ops:
                t = int(getattr(op, "op_type", op[0]))
                if t == tgt:
                    n += 1
            return n
        except Exception:  # noqa: BLE001 —— 诊断计数器绝不能影响搜索
            return 0

    # ── 选路 ────────────────────────────────────────────────────────────────
    def _prepare(self, node: _Node) -> None:
        """惰性算该节点的合法类 + 先验（**只在合法类上归一化**）。

        `cand_root`（per-decision 的根）例外：动作池 = 候选下标、先验 = **均匀**（v1，方案 §2），
        由 `run()` 在开始时一次性写好。
        """
        if node.classes is not None:
            return
        legal = class_legal_mask(node.state, node.mover, self.cfg.mask_mode)
        idx = np.nonzero(legal)[0]
        if idx.size == 0:
            idx = np.asarray([HOLD])
        classes = [int(c) for c in idx]
        if self.cfg.prior_mode == "uniform" or self._prior is None:
            p = np.full(len(classes), 1.0 / len(classes), dtype=np.float64)
        else:
            stats = self._stats42(node.state, node.mover)
            node.stats42 = stats          # K_QMLP 复用同一份（见 `_node_stats`）
            # ── 类先验三档（`AZAI_CLS_PRIOR`，2026-11-19）────────────────────────────
            #   `self._cls_prior is None`（**默认 off**）⇒ 走下面那行原样代码，**一个字节都不多算**；
            #   打开 ⇒ 换一个先验（tiny_cnn / ppo_root / ppo_all），归一化口径完全一致
            #   （都只在 `classes` 上归一化 ⇒ top-1/KL 可直接与现役 stats-MLP 比）。
            #   ⚠️ `cand_root`（per-decision 的根）**不动**：它的动作池是候选 bundle、先验本来就是均匀。
            if self._cls_prior is not None and not node.cand_root:
                raw = np.asarray(self._cls_prior.probs_for(
                    node.state, node.mover, classes, stats, self._prior, node.ply, self.cfg),
                    dtype=np.float64)
            else:
                raw = np.asarray(self._prior.probs(stats)[classes], dtype=np.float64)
            raw = np.maximum(raw, 0.0)
            s = float(raw.sum())
            p = raw / s if s > 1e-12 else np.full(len(classes), 1.0 / len(classes))

        # ── 成本 mitigation a（`AZAI_SPARSE_UCB_TOPK`）：只保留先验最高的 k 个类 ──
        if self.cfg.topk and len(classes) > self.cfg.topk:
            order = np.argsort(-p, kind="stable")[: self.cfg.topk]
            keep = [int(i) for i in order]
            if self.cfg.keep_hold and HOLD in classes:
                hold_i = classes.index(HOLD)
                if hold_i not in keep:
                    keep = keep[: self.cfg.topk - 1] + [hold_i]
            classes = [classes[i] for i in keep]
            p = np.asarray([p[i] for i in keep], dtype=np.float64)
            s = float(p.sum())
            p = p / s if s > 1e-12 else np.full(len(classes), 1.0 / len(classes))
        node.classes = classes
        node.priors = p

    def _stats42(self, state, player: int) -> np.ndarray:
        stats = np.asarray(self._feat.encode_stats(state, int(player)), dtype=np.float32)
        return stats[: STATS_BASE_DIM]

    def _node_stats(self, node: "_Node") -> np.ndarray:
        """**该动作节点**的 stats42（该节点 player 视角），带缓存。

        ⚠️ 走的是同一个 feature extractor（`cfg._leaf_feat`，部署口径），不另写一套编码；
        且 `_prepare()` 给先验 MLP 算过的那份直接复用（`node.stats42`）⇒ K_QMLP 的增量成本
        通常只有一次 66 维小 forward，没有第二次 stats 编码。
        """
        s = node.stats42
        if s is None:
            s = node.stats42 = self._stats42(node.state, node.mover)
        return s

    def _qmlp_add(self, child: "_Node", node: "_Node", edge: "_Edge") -> None:
        """`child.qsum = node.qsum + Q_mlp(stats42(node), edge.op)`（**只算我方动作**）。

        守卫与 `AZAI_LEAF_LIGHTNING_K` 逐字相同：`node.mover == root_player` ⇒ 对手动作不计。
        `edge.op` 为空（HOLD）= `encode_ops([])` = 类 23 onehot（由 `qmlp_leaf.action_vec` 保证）。
        """
        if self._qmlp is None:
            return
        if node.mover != self.root_player:
            child.qsum = node.qsum
            child.qpath = node.qpath
            return
        q = float(self._qmlp.q_one(self._node_stats(node), edge.op))
        self.n_qmlp_evals += 1
        child.qsum = float(node.qsum) + q
        # ⚠️ per-decision 形态下**根**的动作是"一个候选 bundle"（不是单个类）：此时 `edge.cls`
        #   是**候选下标**（0..n_cand-1），写进 q_path 会和类号混淆 ⇒ 统一记 `-1`
        #   （候选下标看 dump `cands[]` 的顺序；bundle 的类清单在 `cands[].classes`）。
        _key = -1 if node.cand_root else int(edge.cls)
        child.qpath = node.qpath + [(_key, q)]

    @property
    def _feat(self):
        # 先验要的是 42 维原始 stats ⇒ 用 SDK 原版 extractor 的形态即可；
        # 这里借 cfg 的叶子 extractor（fireable 打开时它返回 66 维，`_stats42` 会切回 42）。
        return self.cfg._leaf_feat

    def _select(self, node: _Node) -> int:
        _t0 = time.perf_counter()
        self._prepare(node)
        # ── ① 首采一轮（只 per-decision 的根；`firstvisit`）：还有候选没被访问过 ⇒ 先采它 ──
        #    按 class 顺序取第一个未访问的（确定性；均匀先验下等价于"按先验并列取最小下标"）。
        #    这一步保证"前 48 次迭代 48 个候选各 ≥1 次、零样本 = 0"，避免 v1 的"Q>0 就锁死"。
        if node.cand_root and self.cfg.firstvisit:
            _k = max(0, int(self.cfg.min_visit))
            if _k > 0:
                for c in node.classes:
                    e = node.edges.get(c)
                    if e is None or e.n < _k:
                        self.t["select"] += time.perf_counter() - _t0
                        return int(c)
        sqrt_n = math.sqrt(max(0.0, float(node.n)))
        sign = -1.0 if (self.cfg.opp_minimax and node.mover != self.root_player) else 1.0
        # ② 根上单独的探索系数（默认 5.0×）：首采之后 N=1 时探索项 ≈0.36，与 Q 量级可比
        c_puct = (self.cfg.root_c_puct if (node.cand_root and self.cfg.root_c_puct > 0)
                  else self.cfg.c_puct)
        best_cls = node.classes[0]
        best = -math.inf
        for i, c in enumerate(node.classes):
            e = node.edges.get(c)
            n_a = 0 if e is None else e.n
            q = 0.0 if n_a == 0 else sign * e.q
            sc = q + c_puct * float(node.priors[i]) * sqrt_n / (1.0 + n_a)
            if sc > best:
                best = sc
                best_cls = c
        self.t["select"] += time.perf_counter() - _t0
        return int(best_cls)

    # ── 动作生成 + 子节点 ───────────────────────────────────────────────────
    def _make_op(self, node: _Node, cls: int) -> list:
        """造一个 op 并**用引擎做合法性校验**（非法就换位置重试；用完仍非法 ⇒ 退化成 HOLD）。"""
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        for _ in range(self.cfg.op_tries):
            ops = sample_op_for_class(node.state, node.mover, cls, self.rng)
            if ops is None:
                return []
            if not ops:
                return []
            try:
                op = Operation(OperationType(int(ops[0][0])), int(ops[0][1]), int(ops[0][2]))
                if node.state.can_apply_operation(node.mover, op):
                    return ops
            except Exception:  # noqa: BLE001
                pass
        self.n_illegal += 1
        return []

    def _expand(self, node: _Node, edge: _Edge) -> _Node:
        """按 §2.1 的回合顺序把 child 造出来：先推到回合 r 起点 → 落 op → （P1 才）结算。

        `node.cand_root`（per-decision 的根）走另一支：edge.op = 该候选的**整个 bundle**，
        施加后（P1 还要结算本回合）得到"打完该候选之后"的局面，它的稀疏 PUCT 起点由
        `_self_acted_node()` 按座位给出 —— **与 per-candidate 形态的树根完全同构**。
        """
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        _t0 = time.perf_counter()
        if node.cand_root:
            st = node.state.clone()
            if edge.op:
                # **真校验**（不再用 try-except 掩盖）：逐条 `can_apply_operation`（带 pending），
                # 非法的**不落**并计入 `n_illegal`。依据：`apply_operation_list` 对非法 op 是
                # "静默丢弃"、不抛异常 ⇒ 原来的 try-except 是死代码（`n_illegal` 恒 0）。
                ok_ops, pending = [], []
                for (t, a0, a1) in edge.op:
                    try:
                        _o = Operation(OperationType(int(t)), int(a0), int(a1))
                    except Exception:  # noqa: BLE001 —— 构造 Operation 本身就失败
                        self.n_illegal += 1
                        continue
                    if st.can_apply_operation(self.root_player, _o, pending):
                        ok_ops.append(_o)
                        pending.append(_o)
                    else:
                        self.n_illegal += 1
                if ok_ops:
                    st.apply_operation_list(self.root_player, ok_ops)
            if self.root_player == 1 and not st.terminal:
                st.advance_round()                        # 我方是 P1 ⇒ 打完本回合结算
                self.n_advances += 1
            child = self._self_acted_node(st)             # ⚠️ P0/P1 座位不同（P0-1 修复）
            if self.cfg.kill_k != 0.0:
                child.kills = node.kills + self._kills_between(node.state, child.state)
            if self.cfg.build_k != 0.0:
                # 候选 bundle 全部由 root_player 落 ⇒ 数里面 BUILD_TOWER 的个数（含"建塔"候选自己）
                child.builds = node.builds + self._builds_in(edge.op)
            if self.cfg.lightning_k != 0.0:
                # 同上：候选 bundle 全由 root_player 落 ⇒ 数里面 USE_LIGHTNING_STORM 的个数
                child.lightnings = node.lightnings + self._lightnings_in(edge.op)
            if self._qmlp is not None:
                # K_QMLP：候选 bundle 全由 root_player 落 ⇒ 逐动作 Q_mlp 累加（per-decision 的根恒满足守卫）
                self._qmlp_add(child, node, edge)
            self.n_nodes += 1
            self.t["expand"] += time.perf_counter() - _t0
            return child

        r = int(self.cfg.rounds[node.ply // 2])          # 1-based 回合序号
        st = node.state.clone()
        adv = max(0, (r - 1) - node.rounds_done)
        for _ in range(adv):
            if st.terminal:
                break
            st.advance_round()
            self.n_advances += 1
        if edge.op:
            try:
                st.apply_operation_list(
                    node.mover,
                    [Operation(OperationType(int(t)), int(a0), int(a1))
                     for (t, a0, a1) in edge.op])
            except Exception:  # noqa: BLE001 —— 校验过仍失败：当 HOLD（不写进 last_illegal 会掩盖问题）
                self.n_illegal += 1
                st = node.state.clone()
                for _ in range(adv):
                    if st.terminal:
                        break
                    st.advance_round()
                    self.n_advances += 1
        rounds_done = r if node.mover == 1 else (r - 1)
        if node.mover == 1 and not st.terminal:
            st.advance_round()                            # P1 落子后本回合结算
            self.n_advances += 1
        child = _Node(st, node.ply + 1, rounds_done, 1 - node.mover)
        if self.cfg.kill_k != 0.0:
            child.kills = node.kills + self._kills_between(node.state, child.state)
        if self.cfg.build_k != 0.0 and node.mover == self.root_player:
            # 只数**我方**的建塔 op（对手建的塔不计入"我方建塔被高估"的账）
            child.builds = node.builds + self._builds_in(edge.op)
        if self.cfg.lightning_k != 0.0 and node.mover == self.root_player:
            # 只数**我方**放的闪电（对手放的不计入我方动作价值）
            child.lightnings = node.lightnings + self._lightnings_in(edge.op)
        if self._qmlp is not None:
            # 只算**我方**动作节点的 Q（对手动作不计，守卫在 `_qmlp_add` 里）
            self._qmlp_add(child, node, edge)
        self.n_nodes += 1
        self.t["expand"] += time.perf_counter() - _t0
        return child

    # ── 叶子 ────────────────────────────────────────────────────────────────
    def _leaf_value(self, node: _Node) -> float:
        if node.leaf_v is not None:
            return node.leaf_v
        st = node.state
        _t0 = time.perf_counter()
        _tail_kills = 0
        if not st.terminal:
            st = node.state.clone()
            for _ in range(max(0, self.horizon - node.rounds_done)):
                if st.terminal:
                    break
                if self.cfg.kill_k != 0.0:
                    _prev = st
                st.advance_round()
                self.n_advances += 1
                if self.cfg.kill_k != 0.0:
                    _tail_kills += self._kills_between(_prev, st)
        _t1 = time.perf_counter()
        v = float(self.leaf_fn([st])[0])
        if self.cfg.kill_k != 0.0:
            # **K_KILL**：叶子上加"敌方蚁被我方击杀数"（含 rollout 路径上的累计 + 尾巴推进的击杀）
            node.kills = int(node.kills) + int(_tail_kills)
            node.v_raw = v                      # 诊断：加 K_KILL 之前的值
            v = v + float(self.cfg.kill_k) * float(node.kills)
        if self.cfg.tower_k != 0.0 and not st.terminal:
            # **K_TOWER**：叶子上加 `K_TOWER × 我方塔数`（正 = 抬塔价，负 = 降塔价）
            try:
                _tow = len(list(st.towers_of(self.root_player)))
            except Exception:  # noqa: BLE001
                _tow = 0
            node.v_raw = v
            v = v + float(self.cfg.tower_k) * float(_tow)
        if self.cfg.build_k != 0.0 and not st.terminal:
            # **K_BUILD**：叶子上加 `K_BUILD × 我方建塔次数`（流量；负 = 罚"建塔"这个动作，
            # 不碰 HOLD/拆塔/升级/闪电 ⇒ 与 K_TOWER 的 churn 崩塌不同）
            node.v_raw = v
            v = v + float(self.cfg.build_k) * float(node.builds)
        if self.cfg.lightning_k != 0.0 and not st.terminal:
            # **K_LIGHTNING**：叶子上加 `K_LIGHTNING × 我方放闪电次数`（流量；非终局才加，同 K_BUILD）。
            #   量纲：反事实差分测出闪电 +4.10 HP = 0.205 值网单位（叶子值 [-1,1] = 20HP）。
            node.v_raw = v
            v = v + float(self.cfg.lightning_k) * float(node.lightnings)
        if self._qmlp is not None and not st.terminal:
            # **K_QMLP**：叶子上加 `λ × Σ_{路径上我方每个动作} Q_mlp`（网络预测，不是常数）。
            #   非终局才加（同 K_BUILD/K_LIGHTNING：终局叶子是 ±1 的确定值，不该再叠）。
            #   ⚠️ 量纲：ΣQ 里大部分是「与候选无关的局面偏置」（同一决策的候选共享 ⇒ 不改排序），
            #   真正改排序的是决策内离差；λ 的标定见 `docs/plan_qmlp_leaf_20261115.md` §2。
            node.v_raw = v
            v = v + float(self.cfg.qmlp_leaf_k) * float(node.qsum)
        self.t["tail_advance"] += _t1 - _t0
        self.t["leaf_net"] += time.perf_counter() - _t1
        node.leaf_v = v
        self.n_leaf_evals += 1
        self.last_leaf_values.append(v)
        if self._leaf_record:
            # 叶子处**局面**的快照（只 dump 时记；默认关 ⇒ 零开销）：
            #   叶子的 leaf_v 是"推进到 horizon 之后"那个局面的值，所以这里记的也是**那个**局面。
            #   口径与 `nodes[i].s` 完全相同（`state_summary`：ants/ahp/tow/hp/coins/cd/r）。
            #   用途：把 leaf_v 的组间差异拆到"敌方还剩几只蚁 / 基地血 / 塔数"上（机制分析）。
            node.leaf_info = state_summary(st)
            if (self.cfg.kill_k != 0.0 or self.cfg.tower_k != 0.0 or self.cfg.build_k != 0.0
                    or self.cfg.lightning_k != 0.0 or self.cfg.qmlp_leaf_k != 0.0):
                node.leaf_info = dict(node.leaf_info)
                node.leaf_info["kills"] = int(node.kills)
                node.leaf_info["builds"] = int(node.builds)
                node.leaf_info["lightnings"] = int(node.lightnings)
                node.leaf_info["v_raw"] = (None if node.v_raw is None
                                           else float(node.v_raw))
            if self.cfg.qmlp_leaf_k != 0.0:
                # K_QMLP 的读数：ΣQ（未乘 λ）+ 逐动作明细（`[[cls, q], ...]`）+ 是否真的加上了。
                #   ⇒ 冒烟可以逐叶核对 `leaf_v − v_raw == λ × q_sum` 与 `q_sum == Σ q_path`。
                node.leaf_info = dict(node.leaf_info)
                node.leaf_info["q_sum"] = float(node.qsum)
                node.leaf_info["q_n"] = int(len(node.qpath))
                node.leaf_info["q_path"] = [[int(c), float(q)] for (c, q) in node.qpath]
                node.leaf_info["q_applied"] = bool(not st.terminal)
        return v

    # ── dump（只读；`cfg.dump` 关时这些方法一个都不会被调用）────────────────
    def payload(self) -> dict:
        """把整棵树序列化成 `{nodes, edges, leaves}`（DFS，id 0 = 根）。

        · `nodes[i]`：`ply` / `rounds_done` / `mover` / `n` / `w` / `q=W/N` / `leaf_v`（
          该节点**被当作叶子评估过**时的 V 网值；None = 没当叶子过）；
        · `edges`：`parent` / `cls` / `op` / `n` / `w` / `q` / `child`；
        · `leaves`：当叶子评估过的节点（含 `ply`/`rounds_done`/`leaf_v`）。
        """
        if self._root is None:
            return {"nodes": [], "edges": [], "leaves": []}
        nodes, edges, leaves = [], [], []
        stack: list[tuple[_Node, int, int, int | None]] = [(self._root, 0, -1, None)]
        nid_next = 1
        while stack:
            node, nid, parent, in_cls = stack.pop()
            q = (node.w / node.n) if node.n else None
            nodes.append({"id": nid, "parent": parent, "in_cls": in_cls,
                          "s": state_summary(node.state),
                          "ply": int(node.ply), "rounds_done": int(node.rounds_done),
                          "mover": int(node.mover),
                          "n": int(node.n), "w": round(float(node.w), 6),
                          "q": None if q is None else round(float(q), 6),
                          "leaf_v": (None if node.leaf_v is None
                                     else round(float(node.leaf_v), 6))})
            if node.leaf_v is not None:
                leaves.append({"node": nid, "ply": int(node.ply),
                               "info": node.leaf_info,
                               "rounds_done": int(node.rounds_done),
                               "leaf_v": round(float(node.leaf_v), 6)})
            for cls, e in node.edges.items():
                qe = (e.w / e.n) if e.n else None
                rec = {"parent": nid, "cls": int(cls),
                       "op": [list(x) for x in e.op],
                       "n": int(e.n), "w": round(float(e.w), 6),
                       "q": None if qe is None else round(float(qe), 6),
                       "child": None}
                if e.child is not None:
                    rec["child"] = nid_next
                    stack.append((e.child, nid_next, nid, int(cls)))
                    nid_next += 1
                edges.append(rec)
        nodes.sort(key=lambda d: d["id"])
        edges.sort(key=lambda d: (d["parent"], d["cls"]))
        leaves.sort(key=lambda d: d["node"])
        return {"nodes": nodes, "edges": edges, "leaves": leaves}

    # ── 主循环 ──────────────────────────────────────────────────────────────
    def run(self, n_iters: int) -> dict:
        if self.candidates is not None:
            # per-decision：根 = 决策点；动作池 = 候选下标；先验均匀（v1，方案 §2）
            root = _Node(self.root_state, 0, 0, self.root_player, cand_root=True)
            root.classes = list(range(len(self.candidates)))
            n_c = max(1, len(root.classes))
            root.priors = np.full(n_c, 1.0 / n_c, dtype=np.float64)
        else:
            # per-candidate：`root_state` 已经是"打完该候选之后"的局面（P1 座位调用方已 advance）
            root = self._self_acted_node(self.root_state)
        self._root = root if (self.cfg.dump and self.cfg.dump_trees) else None
        iters = max(0, int(n_iters))
        _snap = {}
        _snap_set = set(self.cfg.snap_iters) if self.cfg.snap else set()
        for _it in range(iters):
            node = root
            path: list[tuple[_Node, _Edge]] = []
            while True:
                if node.state.terminal or node.ply >= self.cfg.max_ply:
                    break
                cls = self._select(node)
                edge = node.edges.get(cls)
                if edge is not None and edge.child is not None:
                    path.append((node, edge))
                    node = edge.child
                    continue
                if edge is None:
                    # per-decision 的根：edge.op = 该候选的整个 bundle；其余节点照旧按类造单 op
                    op = (list(self.candidates[cls]) if node.cand_root
                          else self._make_op(node, cls))
                    edge = _Edge(cls, op)
                    node.edges[cls] = edge
                child = self._expand(node, edge)
                edge.child = child
                path.append((node, edge))
                node = child
                break
            v = self._leaf_value(node)
            if self._leaf_by_cand is not None:
                # ── 叶子值分布（`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1`；默认 `_leaf_by_cand=None`
                #    ⇒ 这段**不执行**，一个字节都不多花）────────────────────────────────────
                # 归属：per-decision 形态 ⇒ 叶子值记到"这次迭代从根上走出的那个候选"名下
                #   （= `path[0].edge.cls`，即根的子节点下标）；per-candidate 形态（一棵树 = 一个
                #   候选）⇒ 只有一个桶，键 = None。**只在候选层**记（内部节点不记）。
                _key = None
                if root.cand_root and path and path[0][0] is root:
                    _key = int(path[0][1].cls)
                if (not root.cand_root) or _key is not None:
                    _b = self._leaf_by_cand.get(_key)
                    if _b is None:
                        _b = self._leaf_by_cand[_key] = []
                    _b.append(float(v))
            for (parent, edge) in path:
                parent.n += 1
                parent.w += v
                edge.n += 1
                edge.w += v
            node.n += 1
            node.w += v
            if _snap_set and (_it + 1) in _snap_set:
                # 里程碑快照（只读；默认关 ⇒ `_snap_set` 空 ⇒ 这段不执行）
                _ns = [int((root.edges.get(c).n if root.edges.get(c) else 0))
                       for c in (root.classes or ())]
                _snap[int(_it + 1)] = _ns

        # 根节点每类读数（判据冒烟直接读它：闪电/建塔/降级/升级/HOLD 的 Q 与访问数）
        # ⚠️ per-decision 时"每类"= **每个候选**（`cls` = 候选下标、`op` = 该候选的 bundle）。
        root_desc = []
        if root.classes is not None:
            for i, c in enumerate(root.classes):
                e = root.edges.get(c)
                root_desc.append({
                    "cls": int(c), "prior": float(root.priors[i]),
                    "n": 0 if e is None else int(e.n),
                    "w": 0.0 if e is None else float(e.w),
                    "q": 0.0 if e is None else float(e.q),
                    "op": None if e is None else [list(x) for x in e.op],
                })
        out = {
            "value": (root.w / root.n) if root.n else 0.0,
            "iters": iters,
            "root_n": int(root.n),
            "root_classes": [] if root.classes is None else [int(c) for c in root.classes],
            "root_children": root_desc,
            "n_nodes": int(self.n_nodes),
            "n_leaf_evals": int(self.n_leaf_evals),
            "n_advances": int(self.n_advances),
            "n_illegal": int(self.n_illegal),
            "n_qmlp_evals": int(self.n_qmlp_evals),
            "leaf_values": list(self.last_leaf_values),
            "t": {k: float(v) for k, v in self.t.items()},
            "t_total": float(time.perf_counter() - self.t_begin),
        }
        if self.candidates is not None:
            # per-decision 的"每候选分" = 根上该候选边的 Q（W/N）；没访问过记 None
            out["is_perdecision"] = True
            out["cand_n"] = [int(d["n"]) for d in root_desc]
            out["cand_w"] = [float(d["w"]) for d in root_desc]
            out["cand_q"] = [(None if d["n"] == 0 else float(d["q"])) for d in root_desc]
            out["cand_bundle"] = [(d["op"] or []) for d in root_desc]
        if self._leaf_by_cand is not None:
            # 每个候选的叶子值分布（**只在 `AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1` 时存在**）：
            #   per-decision ⇒ 与 `cand_n`/`cand_q` **逐条对齐**（根上候选下标 → 该候选子树的叶子值）；
            #   per-candidate ⇒ 长度 1（这棵树就是那个候选）。
            if root.cand_root:
                out["cand_leaf"] = [leaf_stat_summary(self._leaf_by_cand.get(int(c)))
                                    for c in (root.classes or ())]
            else:
                out["cand_leaf"] = [leaf_stat_summary(self._leaf_by_cand.get(None))]
        if self.cfg.dump and self.cfg.dump_trees:
            out["tree"] = self.payload()
            out["tree_p"] = ({"p": [float(x) for x in root.priors]}
                             if root.priors is not None else None)
        if _snap:
            # 迭代里程碑上的根候选访问数（只读诊断；`AZAI_SPARSE_UCB_SNAP=1` 时才有内容）
            out["snap_n"] = _snap
            out["snap_classes"] = ([] if root.classes is None else [int(c) for c in root.classes])
        return out


# ══════════════════════════════════════════════════════════════════════════
# dump：把"每个决策点的树"写成 JSONL（**只读诊断**，默认关）
# ══════════════════════════════════════════════════════════════════════════

_DUMP_WRITERS: dict[str, "_DumpWriter"] = {}


class _DumpWriter:
    """单进程单文件 JSONL 追加写（bridge 是单线程 ⇒ 不需要锁）。"""

    def __init__(self, path: Path, header: dict):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.n_lines = 0
        self.fh = open(path, "a", encoding="utf-8")
        self.write(header)

    def write(self, obj: dict) -> None:
        import json as _json
        self.fh.write(_json.dumps(obj, ensure_ascii=False) + "\n")
        self.fh.flush()
        self.n_lines += 1


def dump_target_path(raw: str) -> Path:
    """`AZAI_SPARSE_UCB_DUMP_PATH` → 落盘文件。

    · 结尾是 `.jsonl` ⇒ 当**文件**用；
    · 否则当**目录**用，文件名 `sparse_ucb_dump_p<pid>.jsonl`（一进程一文件，
      16 局并发/8 jobs 不会互相踩）。
    """
    p = Path(raw)
    p = p if p.is_absolute() else (_REPO / p)
    if p.suffix.lower() == ".jsonl":
        return p
    return p / f"sparse_ucb_dump_p{os.getpid()}.jsonl"


def get_dump_writer(cfg: SparseUcbConfig) -> _DumpWriter:
    path = dump_target_path(cfg.dump_path)
    key = str(path.resolve())
    w = _DUMP_WRITERS.get(key)
    if w is None:
        w = _DumpWriter(path, {
            "kind": "header", "v": DUMP_VERSION,
            "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "path": key,
            "cfg": {"rounds": list(cfg.rounds), "horizon": cfg.horizon,
                    "c_puct": cfg.c_puct, "prior_mode": cfg.prior_mode,
                    "prior_ckpt": cfg.prior_ckpt, "mask_mode": cfg.mask_mode,
                    "opp_minimax": cfg.opp_minimax, "topk": cfg.topk,
                    "leaf": cfg._leaf_src, "dump_cands": cfg.dump_cands,
                    "dump_every": cfg.dump_every, "dump_max": cfg.dump_max,
                    "dump_min_round": cfg.dump_min_round, "dump_cd0": cfg.dump_cd0,
                    "dump_needy": cfg.dump_needy,
                    "dump_trees": cfg.dump_trees, "perdecision": cfg.perdecision,
                    "dump_leaf_stats": cfg.dump_leaf_stats,
                    "firstvisit": cfg.firstvisit, "root_c_puct": cfg.root_c_puct,
                    "min_visit": cfg.min_visit, "kill_k": cfg.kill_k, "tower_k": cfg.tower_k, "build_k": cfg.build_k,
                    "lightning_k": cfg.lightning_k,
                    "qmlp_leaf_k": cfg.qmlp_leaf_k, "qmlp_ckpt": cfg.qmlp_ckpt,
                    "cand_light_reward": cfg.cand_light_reward,
                    "cand_resample": cfg.cand_resample},
            "note": "每个 kind=decision 的行 = 一个决策点下的若干候选树；nodes/edges/leaves 见 "
                    "docs/sparse_ucb_dump_format_20261107.md",
        })
        _DUMP_WRITERS[key] = w
    return w


def dump_decision(*, cfg: SparseUcbConfig, ctx: dict, chosen_index: int, bundles: list,
                  scores, outs: list, trees: list | None = None,
                  n_iters: int = 0, dump_indices: list[int] | None = None,
                  cand_n: list | None = None, n_iters_total: int | None = None,
                  cand_leaf: list | None = None) -> None:
    """写一行 `kind=decision`（一个决策点 + 若干候选树）。

    `outs[i]` = 第 i 个候选 `SparseUcbTree.run()` 的返回（不含树本体，只有读数）；
    `trees[i]` = `{"tree": payload, "tree_p": ...}` 或 None（树本体，另存以免污染 `last_sparse`）。
    `dump_indices` = 这次要落的候选下标（默认只落被选中的那个）。
    `cand_leaf` = per-decision 形态专用：与候选下标对齐的 `leaf_stat_summary()` 列表
    （per-decision 一棵树覆盖全部候选 ⇒ `outs[i]` 全是 None，叶子值分布只能从这里来）。
    """
    try:
        w = get_dump_writer(cfg)
        idxs = list(dump_indices) if dump_indices is not None else [int(chosen_index)]
        sc = np.asarray(scores, dtype=np.float64)
        cands = []
        for i in idxs:
            out = outs[i] if (i < len(outs) and outs[i] is not None) else None
            tr = (trees[i] if (trees is not None and i < len(trees) and trees[i] is not None)
                  else None)
            b = bundles[i] if i < len(bundles) else ()
            rec = {
                "cand_index": int(i),
                "chosen": bool(int(i) == int(chosen_index)),
                "bundle": [[int(t), int(a0), int(a1)] for (t, a0, a1) in (b or ())],
                "classes": [int(x[0]) for x in (b or ())],
                # 未访问候选的 score 是 NaN ⇒ 写 null（不能写 0.0，那会伪装成"分很低"）
                "score": ((None if not np.isfinite(float(sc[i])) else float(sc[i]))
                          if i < sc.shape[0] else None),
                "root_value": (None if out is None else float(out["value"])),
                "root_n": (None if out is None else int(out["root_n"])),
                "root_classes": (None if out is None else list(out["root_classes"])),
                "root_children": (None if out is None else out["root_children"]),
                "n_nodes": (None if out is None else int(out["n_nodes"])),
                "n_leaves": (None if out is None else int(out["n_leaf_evals"])),
                "n_advances": (None if out is None else int(out["n_advances"])),
                "n_illegal": (None if out is None else int(out["n_illegal"])),
                # per-decision 形态：候选的访问数直接来自根上那条边（`cand_n[i]`）
                "n_visits": (None if (cand_n is None or i >= len(cand_n)) else int(cand_n[i])),
                "tree": (None if tr is None else tr.get("tree")),
                "prior_vec": (None if tr is None else tr.get("tree_p")),
            }
            if cfg.dump_leaf_stats:
                # 该候选的叶子值分布（`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1` 才出现这三列）。
                #   来源优先级：显式 `cand_leaf`（per-decision）→ `outs[i]["cand_leaf"][0]`
                #   （per-candidate：一棵树 = 一个候选）。都没有 ⇒ 三列全 null（诚实标注）。
                _ls = None
                if cand_leaf is not None and i < len(cand_leaf):
                    _ls = cand_leaf[i]
                elif out is not None:
                    _cl = out.get("cand_leaf") or ()
                    _ls = _cl[0] if _cl else None
                rec["leaf_n"] = (None if not _ls else int(_ls["n"]))
                rec["leaf_mean"] = (None if not _ls else float(_ls["mean"]))
                rec["leaf_std"] = (None if not _ls else _ls["std"])
            cands.append(rec)
        w.write({"kind": "decision", "v": DUMP_VERSION,
                 "decision": int(ctx.get("decision_idx", 0)),
                 "round": int(ctx.get("round", -1)),
                 "player": int(ctx.get("player", -1)),
                 "n_iters": int(n_iters),
                 "n_iters_total": (int(n_iters_total) if n_iters_total is not None
                                   else int(n_iters)),
                 "chosen_index": int(chosen_index),
                 "root_state": ctx.get("root_state"),
                 "cands": cands})
    except Exception as exc:  # noqa: BLE001 —— dump 绝不能影响对局
        _warn_once("dump_fail", f"[sparse] ⚠️ dump 写失败（不影响搜索）: "
                                f"{type(exc).__name__}: {exc}")
