"""**扁平 rollout 搜索**：候选来自动作网（只算一次），评估靠「真实引擎 rollout + 叶值网」。

## 为什么做这个（对照对象）
现有 M6c = `BundleMCTS`（depth 4、256 iterations）。实测每决策要 **257 次 `net_fn`**，
占搜索时间 **81.8%**（2.45 s 里的 1.95 s）。而亚军是**扁平 UCB bandit**：
根节点一次动作网、每个候选跑固定 h 回合 rollout，网络开销 O(1)。

本类就是"亚军的结构 + 我们的零件"：
```
根：一次 net_fn（走 BundleMCTS._expand，得到 k 个候选 bundle，和 M6c 完全相同的候选集）
每个候选：克隆 → 跑 N 次「h 回合真实引擎 rollout」→ 叶子用值网评估 → 取均值
决策：argmax（并列/退化时回落到先验 argmax）
```

## 与 M6c 的唯一差别
**只换评估器**：树搜索（跨迭代复用信息）→ 扁平 N×h 采样（独立、无复用）。
候选生成、类判定、值网、特征提取全部不变 ⇒ 这是干净的"树 vs 扁平等预算"消融。

## 时间预算自调节
`max_total_rounds`（默认 39_000）≈ 2.45 s（完整引擎 62.7 µs/回合）。
候选多时会自动把每候选的采样数 N 压下来，保证**每决策总回合数不超预算** ⇒
和 M6c 做等时间对照才公平。

## 用法
    from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy
    searcher = FlatRolloutGreedy(net_fn, k=24, rollouts_per_candidate=32, horizon=64,
                                 value_model=vmodel, feature_extractor=feat)
    res = searcher.search(state, player, temperature=0.0)
"""
from __future__ import annotations

import sys
from pathlib import Path

import os as _os
import numpy as np

_REC_SAMPLES = _os.environ.get("AZAI_ROLLOUT_SAMPLES", "0") == "1"

_REPO = Path(__file__).resolve().parents[3] / "Ant-Game"
_CODE = Path(__file__).resolve().parents[2]
for _p in (_REPO, _CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.bundle_mcts import BundleMCTS, BundleNode, BundleSearchResult  # noqa: E402
# 取值兼容：`AZAI_VALUE_CKPT` 的独立 `ValueNetwork` 返回裸张量，三网返回 `{"value": ...}`。
# 默认（环境变量为空）时没有任何额外模型被加载 ⇒ 行为逐位不变（见 value_override.py）。
from my_ai.az_intent.value_override import value_of  # noqa: E402

# 完整引擎 pybind 实测：advance_round ≈ 62.7 µs ⇒ 39_000 回合 ≈ 2.45 s
DEFAULT_MAX_TOTAL_ROUNDS = 39_000


def _zscore(x) -> np.ndarray:
    """安全 z-score（NaN 用 nan 统计；std≈0 ⇒ 返回全 0）。给 Q 网 s2 混合用。"""
    x = np.asarray(x, dtype=np.float64)
    mu = float(np.nanmean(x))
    sd = float(np.nanstd(x))
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x)
    return (x - mu) / sd


class FlatRolloutGreedy(BundleMCTS):
    """一次扩张出候选 + 每候选 N 次 h 回合 rollout 打分（无树）。"""

    def __init__(self, *args,
                 rollouts_per_candidate: int = 32,
                 horizon: int = 64,
                 value_model=None,
                 feature_extractor=None,
                 value_batch: int = 256,
                 value_tanh: bool = True,
                 eval_mode: str = "net",
                 # 2026-10-23（用户指出）：rollout 里双方**必须真的出招**，否则
                 # `advance_round()` 是确定性的 ⇒ N 次采样得到同一个叶子，采样纯浪费
                 # （实测 samples=1/16/64 的分数逐位相同，耗时 177/919/3548 ms）。
                 # 亚军的 `simulate_round(rng)` 就是带随机性的；这里用"随机出招"近似。
                 rollout_mode: str = "idle",        # idle=双方不出招 / random=对手随机建塔·降级 / lightning=我方随机放闪电
                 rollout_random_side: str = "opponent",  # opponent=只随机对手(推荐) / both=双方
                 # 2026-10-23：随机概率随回合衰减（避免整段 churn 污染叶子状态）
                 rollout_prob_mode: str = "const",   # const | decay | first
                 rollout_decay_c: float = 0.6,        # 衰减模式的首回合概率 C
                 rollout_decay_k: float = 3.0,        # 衰减常数 k：p(r)=C*exp(-r/k)
                 # 2026-10-23（用户论点）：随机 rollout 要大 N 才管用 ⇒ 必须做**前缀树记忆化**。
                 #   实测共享率 const 27% / decay(.6,3) 43% / decay(.3,1) 85% / first 94%。
                 rollout_share_prefix: bool = False,
                 # 2026-10-23：按轨迹去重加权（每条不同轨迹只算一次），避免大 N 被重复的"静止"轨迹稀释
                 rollout_dedupe_weight: bool = False,
                 rollout_act_prob: float = 0.5,     # 每回合每方出招概率
                 rollout_build_ratio: float = 0.7,  # 出招时选"建塔"的比例（否则降级）
                 rollout_seed: int = 0,
                 # ── 2026-10-27：**引擎 RNG 消费**这个正交随机源（开关式，默认关）──
                 #   动机：现在的唯一随机源是"对手出招随机"，decay(.3,1) 下 N=64 只有
                 #   17~20 条不同轨迹（大量分支整段没触发）。引擎自己在每次
                 #   `advance_round()` 里本来就要抽 12~17 次 48-bit LCG（蚂蚁走位 softmax
                 #   + 刷怪 + 传送 + 武器漂移），在 rollout 里**主动多抽**几次就能让分支
                 #   从第一回合起就分开，而且几乎不花时间（LCG 一次 ~2 ns，见
                 #   docs/engine_rng_impl.md）。
                 #   ⚠️ 不消费时（默认）代码路径与改动前逐位一致（`rollout_rng_perturb=False`）。
                 #   ⚠️ 引擎必须支持 `consume_rng` ⇒ 见 `my_ai/az_intent/rng_engine.py`
                 #   （`AZAI_FLAT_RNG_PERTURB=1` 时会在 __init__ 里自动 enable）。
                 rollout_rng_perturb: bool = None,   # None ⇒ 读 env AZAI_FLAT_RNG_PERTURB
                 # 每回合独立 Bernoulli(p(r)) 命中时消费几次（"位置"固定在第 r 回合
                 # ops 施加之后、advance_round() 之前；"次数"由这个参数给）
                 rollout_rng_consume: int = 1,
                 # 前缀树缓存键里是否带引擎 rng_state（"state"=正确、默认；
                 # "none" 只是**诊断用**：会错误合并 rng_state 不同的分支，
                 # 用来量化"把 rng_state 加进键到底多花多少节点"）
                 rollout_rng_key: str = "state",
                 max_total_rounds: int = DEFAULT_MAX_TOTAL_ROUNDS,
                 verbose: bool = False,
                 # ── 叶子金币项（2026-11-02）：leaf_value = V(leaf) + α·bonus(coins) ──
                 #   `AZAI_LEAF_COIN_ALPHA`（默认 0 ⇒ 与现役逐字一致，零影响）。
                 #   "己方金币"用归一化 `coins/300`（与值网输入 stats[22] 同尺度，
                 #   见 `Ant-Game/SDK/utils/features.py:227`），故 α 的量纲 = 每单位
                 #   coins/300 的 V 增量（V 单位 = 1，×20 = HP）。正值 ⇒ 让金币更值钱。
                 #   模式由 `leaf_coin_mode` 决定（见下；linear = 现值网同尺度线性项）。
                 leaf_coin_alpha: float = None,
                 leaf_coin_mode: str = None,
                 # 2026-11-02（Q 网 s2 混合，实验 B）：`QNetScorer`；默认 None ⇒ 零影响。
                 #   权重读 `AZAI_QNET_S2_MIX`（默认 0 = 关）。见 `search()` 末尾的混合块。
                 qnet_scorer=None,
                 # C023: add masked PPO class log-probability differences in HP units.
                 # Zero keeps the existing raw-Q selection path untouched.
                 class_logp_bonus_hp_per_nat: float = 0.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        assert eval_mode in ("net", "hand"), eval_mode
        self.rollouts_per_candidate = int(rollouts_per_candidate)
        self.horizon = int(horizon)
        self.value_model = value_model
        self.feature_extractor = feature_extractor
        self.value_batch = int(value_batch)
        self.value_tanh = bool(value_tanh)
        self.eval_mode = eval_mode
        assert rollout_mode in ("idle", "random", "lightning"), rollout_mode
        self.rollout_mode = rollout_mode
        self.rollout_act_prob = float(rollout_act_prob)
        self.rollout_build_ratio = float(rollout_build_ratio)
        self.rollout_seed = int(rollout_seed)
        assert rollout_random_side in ("both", "opponent"), rollout_random_side
        self.rollout_random_side = rollout_random_side
        assert rollout_prob_mode in ("const", "decay", "first", "reverse"), rollout_prob_mode
        self.rollout_prob_mode = rollout_prob_mode
        self.rollout_decay_c = float(rollout_decay_c)
        self.rollout_decay_k = max(1e-6, float(rollout_decay_k))
        self.rollout_share_prefix = bool(rollout_share_prefix)
        self.rollout_dedupe_weight = bool(rollout_dedupe_weight)
        self.last_effective_samples = None
        self.max_total_rounds = int(max_total_rounds)
        self.verbose = bool(verbose)
        # ── 统一候选生成（2026-10-29，`AZAI_CAND_MODE`；**默认 "pin" ⇒ 下面两处钩子恒不执行**）──
        #   `cand_mode` 只在 `unified_cand.UnifiedCandFlatSearch` 里被显式设成 "unified"；
        #   `pin` 时它的**唯一**后果是 `search()` 里一个 `is not None` 判空（见 §"阶段 2 复用"），
        #   赋值路径（预算公式 / rollout / 叶值网 / 选择规则）逐字不变。
        self.cand_mode = "pin"
        self.cand_verbose = _os.environ.get("AZAI_CAND_VERBOSE", "0") == "1"
        self.last_cand_stats = {}
        self.last_reused = 0          # 阶段 1 样本被阶段 2 复用的条数（诊断）
        # ── 额外候选注入（2026-10-26，开关式）：见 docs/oracle_inject_design.md ──────────
        #   动机：把"亚军（cpp_lure_v4）在这个局面会怎么走"并进候选，由**我们自己的**
        #   rollout+值网 给它打分（不信任它的分数）。
        #   ⚠️ 默认 `None` ⇒ `search()` 一个字节都不多看 ⇒ 数值行为与改动前逐位一致
        #   （已由 `code/test_match/probe_oracle_inject_zero_impact.py` 的哈希比对验证）。
        self.extra_bundles = None      # list[tuple[(op_type, arg0, arg1), ...]]；HOLD = ()
        self.extra_prior = 0.0         # 额外候选的 prior（只影响"全 NaN/全相等"的退化回退分支）
        self.last_extra = 0            # 本次决策**真正追加**的额外候选数（去重后）
        self.last_chosen_is_extra = False   # 选中的是不是额外候选（注入命中率靠它统计）
        # 2026-10-28（E4；`AZAI_ONLY_EXTRA=1`，**默认 False = 改动前行为**）：
        #   候选集**只保留**额外塞进来的 bundle（网络那 K 条被类轴 pinned 的候选不进候选集）。
        #   动机：E4 要测"把冠军/亚军的动作原样当候选、由同一个评估器裁决"的上限
        #   ⇒ 除了候选集，别的（预算公式/rollout/叶值网/选择规则）一个都不改。
        #   由 `code/test_match/az_bridge_ai.py` 的 `set_only_extra(True)` 打开。
        self.only_extra = False
        self.last_scores = None
        self.last_samples = None   # list[list[float]]：每候选每分支的分数（开关打开时记录）
        # ── 稀疏 UCB 树读数（2026-11-07；`AZAI_FLAT_SPARSE_UCB=1` 才有内容）──────────
        #   None（默认）⇒ 现役路径一个字节都不写；开开关时 = 每候选一份 `SparseUcbTree.run()`
        #   的结果（`value` / `root_children`（每类 N/W/Q/P）/ `n_illegal` / `n_advances` …）。
        self.last_sparse = None
        self.last_sparse_times = None
        # per-decision 形态的整棵树读数（默认 None；只有 `AZAI_SPARSE_UCB_PERDECISION=1` 才有）
        self.last_perdec = None
        self.last_timing = {}
        self.last_rollouts = 0
        self.last_rounds = 0
        # ── 前缀树 dump（**只读诊断**，默认关；`AZAI_FLAT_DUMP_TREE=1` 或 `self._dump_tree=True` 才记录）──
        #   动机：`AZAI_FLAT_ROLLOUTS=64` 全看不可能，但要把 flat rollout 的**前缀树**（共享前缀、
        #   分叉点、每条 rollout 的叶子值网分）扒出来解释"为什么某候选 s2 低"。
        #   ⚠️ 默认关 ⇒ 对现役搜索的数值行为逐位零影响（只是 `_tree_rollout_value` 里多一次 bool 判空）。
        self._dump_tree = False
        self._tree_dump = None
        # ── 引擎 RNG 消费开关（默认关 ⇒ 下面所有 `if self._rng_on` 分支都不执行）──
        #   `AZAI_FLAT_RNG_PERTURB=1` 时自动打开（命令行/构造参数也可显式给）。
        if rollout_rng_perturb is None:
            rollout_rng_perturb = _os.environ.get("AZAI_FLAT_RNG_PERTURB", "0") == "1"
        self.rollout_rng_perturb = bool(rollout_rng_perturb)
        self.rollout_rng_consume = max(1, int(rollout_rng_consume))
        assert rollout_rng_key in ("state", "none"), rollout_rng_key
        self.rollout_rng_key = rollout_rng_key
        self._rng_on = False          # 真正生效（引擎支持 consume_rng）才置 True
        self._rng_warned = False
        self.last_rng_consumed = 0    # 本决策实际消费的 RNG 次数（诊断/验收用）
        self.last_rng_missing = 0     # 想消费但引擎不支持而跳过的次数（应为 0）
        self._rng_enabled_engine = None
        if self.rollout_rng_perturb:
            from my_ai.az_intent import rng_engine as _rng_engine
            self._rng_enabled_engine = _rng_engine.enable(verbose=self.verbose or True)
            self._rng_on = bool(self._rng_enabled_engine)
        # ── 叶子金币项（2026-11-02）：`AZAI_LEAF_COIN_ALPHA`（默认 0 ⇒ 零影响）──
        #   在 `_leaf_values` 里把叶子分数加成 `V(leaf) + α·bonus(coins)`。
        #   读 env 与"显式构造参数"同优先级：None ⇒ 读 env（alpha 不设 = "0"）。
        #   模式 `leaf_coin_mode`（`AZAI_LEAF_COIN_MODE`，默认 "linear"）：
        #     · linear = α·(coins/300)（现值网同尺度线性项）
        #     · hinge90 = α·min(coins,90)/300（分段：<90 斜率 α 激励攒钱；≥90 封顶，
        #       放闪电花 90 不再被惩罚 ⇒ 把"金币价值"做成"攒到 90 能放闪电"的期权结构）
        if leaf_coin_alpha is None:
            leaf_coin_alpha = _os.environ.get("AZAI_LEAF_COIN_ALPHA", "0")
        self.leaf_coin_alpha = float(leaf_coin_alpha)
        if leaf_coin_mode is None:
            leaf_coin_mode = _os.environ.get("AZAI_LEAF_COIN_MODE", "linear")
        assert leaf_coin_mode in ("linear", "hinge90"), leaf_coin_mode
        self.leaf_coin_mode = str(leaf_coin_mode)
        # ── 手调"蚂蚁/基地血"价值（2026-11-08）：`AZAI_LEAF_ANT_K` / `AZAI_LEAF_HP_K` ──
        #   叶子值末尾加 `K_ANT·(我方蚁数−敌方蚁数) + K_HP·(我方基地血−敌方基地血)`。
        #   **默认都是 0 ⇒ 与现役逐位一致**（下面那段 `if ... != 0.0` 不执行，零开销）。
        #   推荐值见 `docs/perdecision_ant_value_tuning_20261107.md`：(0.005, 0.015) ≈ α2/β2。
        self.leaf_ant_k = float(_os.environ.get("AZAI_LEAF_ANT_K", "0") or 0.0)
        self.leaf_hp_k = float(_os.environ.get("AZAI_LEAF_HP_K", "0") or 0.0)
        # ── **M52**：叶子评估器换成 PPO critic（`AZAI_LEAF_SRC=critic`；默认 `None` = 现役）──
        #   由 `code/test_match/az_bridge_ai.py` 的 `build_engine` 在开关打开时挂上来
        #   （`mcts.critic_leaf = load_critic_leaf(...)`）。**默认 None ⇒ `_leaf_values_with`
        #   开头那个 `if` 恒 False ⇒ 数值路径与改动前逐位相同**（也不多设那两个上下文属性）。
        #   语义见 `my_ai/az_intent/critic_leaf.py`：叶子分 = `hp_diff(leaf) + γ^Δ·V(leaf)`（HP 量纲）。
        self.critic_leaf = None
        self._critic_root_round = None    # 决策点的 round_index（算 γ^Δ 用；只在开关打开时写）
        self._critic_hp_now = 0.0         # 决策点的原始 base_hp 差（HP；只在开关打开时写）
        # ── Q 网 s2 混合（2026-11-02，实验 B）：`AZAI_QNET_S2_MIX=w`（默认 0 ⇒ 零影响）──
        #   `qnet_scorer` 为 None 或 w=0 时，`search()` 里混合块一步都不执行。
        self.qnet_scorer = qnet_scorer
        self.qnet_s2_mix = float(_os.environ.get("AZAI_QNET_S2_MIX", "0"))
        self.last_qnet_mix = None
        self.class_logp_bonus_hp_per_nat = float(class_logp_bonus_hp_per_nat)
        if not np.isfinite(self.class_logp_bonus_hp_per_nat) or self.class_logp_bonus_hp_per_nat < 0:
            raise ValueError("C023 class log-probability bonus must be a finite nonnegative HP/nat value")
        if self.class_logp_bonus_hp_per_nat and self.qnet_s2_mix != 0.0:
            raise ValueError("C023 class log-probability bonus does not combine with QNet S2 mixing")
        if (self.class_logp_bonus_hp_per_nat
                and _os.environ.get("AZAI_FLAT_SPARSE_UCB", "0").strip() == "1"):
            raise ValueError("C023 requires flat rollout Q scores; sparse UCB is incompatible")
        self.n_class_logp_bonus_decisions = 0
        self.n_class_logp_bonus_candidates = 0
        self.n_class_logp_bonus_changed = 0
        self._class_logp_bonus_first_logged = False
        self.last_class_logp_bonus = None
        # C029: diagnosis-only leaf bonus, armed by the bridge only after its
        # forced QUICK->SNIPER operation. Zero/off by default.
        self.c029_sniper_leaf_bonus_hp = 0.0
        self.c029_sniper_bonus_active = False
        self.c029_sniper_bonus_leaf_states = 0
        self.c029_sniper_bonus_leaf_calls = 0
        self.c029_sniper_bonus_active_searches = 0
        self.c029_sniper_bonus_searches_with_leaf = 0
        self.c029_sniper_bonus_log_at = 0
        self.flat_ucb1_c = float(_os.environ.get("AZAI_FLAT_UCB1_C", "0") or 0.0)
        if not np.isfinite(self.flat_ucb1_c) or self.flat_ucb1_c < 0:
            raise ValueError("flat UCB1 coefficient must be finite and nonnegative")
        if self.flat_ucb1_c and self.class_logp_bonus_hp_per_nat:
            raise ValueError("C024 rollout UCB1 cannot be combined with C023 class log-probability bonus")
        if self.flat_ucb1_c and _os.environ.get("AZAI_FLAT_SPARSE_UCB", "0").strip() == "1":
            raise ValueError("C024 rollout UCB1 cannot be combined with sparse tree UCB")
        self.flat_ucb1_warm = 4
        self.flat_ucb1_batch = 8
        self.n_flat_ucb1_decisions = 0
        self.n_flat_ucb1_multi_decisions = 0
        self.n_flat_ucb1_single_decisions = 0
        self.n_flat_ucb1_pulls = 0
        self.n_flat_ucb1_budget = 0
        self.n_flat_ucb1_candidates = 0
        self.n_flat_ucb1_prefix_nodes = 0
        self.n_flat_ucb1_selected = {}
        self.n_flat_ucb1_selected_new_positions = 0
        self._flat_ucb1_summary_at = 0
        self._flat_ucb1_elapsed_s = 0.0
        if eval_mode == "net" and value_model is None:
            raise ValueError("eval_mode='net' 需要 value_model（load_three_models 的第三个返回值）")
        if eval_mode == "net" and feature_extractor is None:
            raise ValueError("eval_mode='net' 需要 feature_extractor（SDK.utils.features.FeatureExtractor）")

    # ── 每回合的"随机化强度"p(r)：动作随机与 RNG 消费**共用**同一套调度 ──────
    def _prob_for_round(self, round_idx: int) -> float:
        """`rollout_prob_mode` 决定的、第 round_idx 回合的随机化概率。

        ⚠️ 这段逻辑原来是内联在 `_decide_actions` 里的，2026-10-27 抽出来供
        "引擎 RNG 消费"复用同一套 C/k（行为逐位不变：同样的输入返回同样的 p）。
        """
        if self.rollout_prob_mode == "first":
            return float(self.rollout_decay_c) if round_idx == 0 else 0.0
        if self.rollout_prob_mode == "decay":
            import math as _math
            return float(self.rollout_decay_c * _math.exp(-round_idx / self.rollout_decay_k))
        if self.rollout_prob_mode == "reverse":
            # 时间反演：p(r) = C*exp(-(H-r)/k)，末期才反击 => 前缀树节点更少
            import math as _math
            _p = self.rollout_decay_c * _math.exp(
                -(self.horizon - round_idx) / self.rollout_decay_k)
            return float(min(1.0, max(0.0, _p)))
        return float(self.rollout_act_prob)

    # ── 引擎 RNG 消费（只在 rollout 的**克隆**上动手，绝不碰裁判/真实对局）──────
    #   RNG 是 48-bit LCG：s ← (25214903917*s + 11) & (2^48-1)（官方 game.cpp:25-27）。
    #   这里只把"消费后 rng_state 是多少"算出来当**缓存键**用（一次乘法），
    #   真正的消费由引擎的 `consume_rng()` 做。两者一致性由
    #   `probe_engine_rng.py` 的 smoke/parity 断言（consume_rng(k) == 手推 LCG）。
    _RNG_MULT = 25214903917
    _RNG_INC = 11
    _RNG_MASK = (1 << 48) - 1

    @classmethod
    def _rng_after(cls, state: int, count: int) -> int:
        for _ in range(int(count)):
            state = (cls._RNG_MULT * state + cls._RNG_INC) & cls._RNG_MASK
        return state

    def _rng_state_of(self, sim):
        """读 sim 的引擎 rng_state（读不到返回 None）。"""
        g = getattr(sim, "_g", sim)
        fn = getattr(g, "get_rng_state", None)
        if fn is None:
            return None
        return int(fn())

    def _consume_rng(self, sim, count: int) -> bool:
        """在 sim（一个 rollout 克隆）上消费 count 次引擎 RNG。不改变任何局面量。"""
        g = getattr(sim, "_g", sim)
        fn = getattr(g, "consume_rng", None)
        if fn is None:
            if not self._rng_warned:
                self._rng_warned = True
                print("[flat] ⚠️ 引擎不支持 consume_rng（native_game 不是 rng_build 版本）"
                      "⇒ 本次 rollout 不消费 RNG；先跑 build_rng_variant.py 并 enable()",
                      flush=True)
            self.last_rng_missing += 1
            return False
        fn(int(count))
        self.last_rng_consumed += int(count)
        return True

    def _decide_actions(self, sim, rng, ctx, root_player=None, round_idx: int = 0) -> list:
        """只**决定**本回合双方各做什么（不落子），返回 [(player, t, a0, a1), ...]。

        2026-10-23：从 `_random_actions` 拆出来，供前缀树实现复用（先决策、查缓存、再决定是否真模拟）。
        概率按 `rollout_prob_mode`（const / decay / first）逐回合计算。
        """
        if self.rollout_mode not in ("random", "lightning"):
            # 2026-10-27：只有 `rollout_mode="random"` 才出随机招；2026-11-02 加 `lightning`。
            # 原来这里没判 rollout_mode（因为前缀树路径只在 random 时进），现在
            # "仅 RNG 消费"也要走前缀树 ⇒ 必须显式判。对现有配置是 no-op
            # （_tree_rollout_value 只在 rollout_mode=="random" 时被调用）。
            return []
        _p = self._prob_for_round(round_idx)
        if _p <= 0.0:
            return []

        from SDK.utils.constants import OperationType

        _sides = (0, 1)
        if self.rollout_mode == "lightning":
            # 2026-11-02：lightning 模式的随机侧**固定为我方**（root_player）——忽略
            # `rollout_random_side`。语义 = "我方在 rollout 里随机放闪电"，对手不动。
            if root_player is not None:
                _sides = (int(root_player),)
        elif self.rollout_random_side == "opponent" and root_player is not None:
            _sides = (1 - int(root_player),)
        out = []
        if self.rollout_mode == "lightning":
            # 2026-11-02：`AZAI_FLAT_ROLLOUT_MODE=lightning` —— **我方**随机放闪电
            # （class 17 = `USE_LIGHTNING_STORM`）。与 random 的差别有**两处**：
            # ① 侧：random = 对手(1-root_player)随机建塔/降级；lightning = 我方(root_player)随机放闪电；
            # ② 类：建塔/降级 → 闪电（落点 = 该侧合法高地格随机，复用 build 的 `ctx["cells"]` 随机位置逻辑）。
            # 闪电有 cd==0 + 金币≥90 的合法性约束 ⇒ 不满足时**空过**（这一模式只有闪电一种动作，
            # 不建塔也不降级）。概率调度（decay(1,3)）/ seed 与 random 逐字共用。
            from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType
            _sw = int(SuperWeaponType.LIGHTNING_STORM)
            _cost = int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].cost)
            for _pl in _sides:
                if rng.random() >= _p:
                    continue
                try:
                    _cd = int(sim.weapon_cooldowns[_pl][_sw])
                    _coins = int(sim.coins[_pl])
                except Exception:
                    _cd, _coins = 1, -1
                if _cd != 0 or _coins < _cost:
                    continue
                _cand = list(ctx["cells"][_pl])
                if _cand:
                    _x, _y = _cand[int(rng.integers(len(_cand)))]
                    out.append((_pl, int(OperationType.USE_LIGHTNING_STORM), int(_x), int(_y)))
            return out
        for _pl in _sides:
            if rng.random() >= _p:
                continue
            _did = False
            if rng.random() < self.rollout_build_ratio:
                try:
                    _cost = int(sim.build_tower_cost(sim.tower_count(_pl)))
                    _coins = int(sim.coins[_pl])
                except Exception:
                    _cost, _coins = -1, -1
                if _cost >= 0 and _coins >= _cost:
                    _occ = {(t.x, t.y) for t in sim.towers_of(_pl)}
                    _cand = [c for c in ctx["cells"][_pl] if c not in _occ]
                    if _cand:
                        _x, _y = _cand[int(rng.integers(len(_cand)))]
                        out.append((_pl, int(OperationType.BUILD_TOWER), int(_x), int(_y)))
                        _did = True
            if not _did:
                _tws = list(sim.towers_of(_pl))
                if _tws:
                    _tw = _tws[int(rng.integers(len(_tws)))]
                    out.append((_pl, int(OperationType.DOWNGRADE_TOWER), int(_tw.tower_id), -1))
        return out

    def _random_actions(self, sim, rng, ctx, root_player=None, round_idx: int = 0) -> list:
        """决策 + 立刻落子（旧的单轨迹路径用）。返回 applied ops 列表。"""
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType
        ops = self._decide_actions(sim, rng, ctx, root_player, round_idx)
        for (_pl, _t, _a0, _a1) in ops:
            try:
                sim.apply_operation_list(int(_pl),
                                         [Operation(OperationType(int(_t)), int(_a0), int(_a1))])
            except Exception:
                pass
        return ops

    def _tree_rollout_value(self, child, player: int, rngs, *, tree_cache=None) -> float:
        self.last_tree_stats = None
        if _REC_SAMPLES:
            self.last_tree_samples = None
        """前缀树版 rollout：按 (父节点, 本回合 ops) 复用子状态，省掉重复的 clone/apply/advance。"""
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType, HIGHLAND_CELLS

        # ── 前缀树 dump（只读诊断，默认关 ⇒ 与改动前逐位一致）────────────────
        _dump = bool(getattr(self, "_dump_tree", False)) or _os.environ.get("AZAI_FLAT_DUMP_TREE", "0") == "1"
        if _dump:
            self._tree_dump = {"nodes": {0: {"parent": -1, "depth": 0, "token": None}},
                               "paths": []}

        ctx = {"cells": {0: list(HIGHLAND_CELLS[0]), 1: list(HIGHLAND_CELLS[1])}}
        # Adaptive C024 can extend an arm's existing tree across allocation batches.
        # The default path still creates these local containers exactly as before.
        if tree_cache is None:
            states = {0: child.clone()}
            edges = {}          # (parent_id, token) -> child_id
            next_id = 1
            cached_values = None
            cache_was_empty = False
        else:
            states = tree_cache["states"]
            edges = tree_cache["edges"]
            next_id = int(tree_cache["next_id"])
            cached_values = tree_cache["leaf_values"]
            cache_was_empty = not bool(states)
            if not states:
                states[0] = child.clone()
        start_next_id = 0 if cache_was_empty else next_id
        leaf_states = []
        new_round_counts = [] if tree_cache is not None else None
        # Diagnostic-only hook used by the offline M52 depthwise probe.  When
        # unset (the production default), no per-sample paths or depth map are
        # allocated and the rollout/scoring path is unchanged.
        _depth_observer = getattr(self, "_depthwise_observer", None)
        _depth_node_depth = {0: 0} if _depth_observer is not None else None
        _depth_paths = [] if _depth_observer is not None else None

        leaf_tokens = []
        _rng_key_on = bool(self._rng_on and self.rollout_rng_key == "state")
        for _item in rngs:
            # 2026-10-27：`rngs` 里的元素可以是 Generator，也可以是
            # (action_rng, rng_perturb_rng) 二元组（后者给"引擎 RNG 消费"抽 Bernoulli）。
            if isinstance(_item, tuple):
                rng, rng_p = _item
            else:
                rng, rng_p = _item, None
            cur = 0
            _observer_path = [0] if _depth_observer is not None else None
            _seq = []
            _path = [] if _dump else None
            _rollout_rounds = 0 if tree_cache is not None else None
            for _r in range(self.horizon):
                st = states[cur]
                if st.terminal:
                    break
                ops = self._decide_actions(st, rng, ctx, player, _r)
                token = tuple(sorted(ops)) if ops else ()
                # ── 引擎 RNG 消费（在 apply(ops) 之后、advance_round() 之前）──
                #   `_k` 只影响"这一步子状态用哪个 rng_state"，不改变任何局面量。
                _k = 0
                if self._rng_on and rng_p is not None:
                    if rng_p.random() < self._prob_for_round(_r):
                        _k = self.rollout_rng_consume
                if _rng_key_on:
                    # 键里的 rng_state = **本回合 ops 施加后、advance_round() 之前**
                    # 的引擎 rng_state（= 消费了 _k 次之后）。它和 (父状态, ops) 一起
                    # 唯一决定子状态 ⇒ 精确键；(父状态, ops) 相同但消费回合组合不同
                    # 的分支，rng_state 必不同 ⇒ 不会被错误合并。
                    _parent_rng = self._rng_state_of(st)
                    if _parent_rng is None:
                        key = (cur, token)
                    else:
                        key = (cur, token, self._rng_after(_parent_rng, _k))
                else:
                    key = (cur, token)
                nxt = edges.get(key)
                if nxt is None:
                    sim = states[cur].clone()
                    for (_pl, _t, _a0, _a1) in ops:
                        try:
                            sim.apply_operation_list(int(_pl),
                                                     [Operation(OperationType(int(_t)), int(_a0), int(_a1))])
                        except Exception:
                            pass
                    if _k:
                        self._consume_rng(sim, _k)
                    sim.advance_round()
                    nxt = next_id
                    next_id += 1
                    states[nxt] = sim
                    edges[key] = nxt
                    if _depth_node_depth is not None:
                        _depth_node_depth[nxt] = int(_r) + 1
                    if _dump:
                        self._tree_dump["nodes"][nxt] = {
                            "parent": int(cur), "depth": int(_r) + 1,
                            "token": [list(t) for t in token]}
                cur = nxt
                if tree_cache is not None:
                    _rollout_rounds += 1
                if _observer_path is not None:
                    _observer_path.append(cur)
                if _dump:
                    _path.append((int(_r), [list(t) for t in token], int(cur)))
                # 去重加权按"轨迹签名"分组：消费次数也必须进签名（否则两条
                # 消费模式不同的轨迹会被当成同一条）
                _seq.append((token, _k) if _k else token)
            leaf_states.append(states[cur])
            if new_round_counts is not None:
                new_round_counts.append(_rollout_rounds)
            if _depth_paths is not None:
                _depth_paths.append(_observer_path)
            leaf_tokens.append(tuple(_seq))
            if _dump:
                self._tree_dump["paths"].append(_path)
        self.last_tree_nodes = getattr(self, "last_tree_nodes", 0) + (
            next_id if tree_cache is None else (next_id - start_next_id))
        if not leaf_states:
            return 0.0
        if _depth_observer is not None:
            _depth_observer(states, _depth_node_depth, _depth_paths)
        _lv = self._leaf_values(leaf_states, player)     # ← 新 draw 的批量叶值（不缓存重复叶推理）
        if tree_cache is not None:
            tree_cache["next_id"] = next_id
            tree_cache["initialized"] = True
            cached_values.extend(float(v) for v in _lv)
            tree_cache.setdefault("round_counts", []).extend(new_round_counts)
        if _REC_SAMPLES:
            # Keep per-rollout leaf values in RNG/sample order without enabling
            # the much larger node/path tree dump. This does not affect the score
            # or random stream.
            self.last_tree_samples = ([float(v) for v in cached_values]
                                      if cached_values is not None else [float(v) for v in _lv])
        if _dump:
            self._tree_dump["leaf_values"] = [float(v) for v in _lv]
            # 2026-11-02（叶子金币项离线预检用）：每条 rollout 叶子的"己方金币"（raw coins），
            # 供离线脚本算 `mean(coins)/300` 后套 `s2' = s2 + α·(coins/300)`（与 _leaf_values
            # 同尺度）。纯只读、只在 _dump 时填 ⇒ 默认路径零影响。
            self._tree_dump["leaf_coins"] = [int(st.coins[player]) for st in leaf_states]
            self._tree_dump["score"] = float(np.mean(_lv))
        if _REC_SAMPLES:
            self.last_tree_stats = (len(states), len(leaf_states), len(set(leaf_tokens)))
            self.last_leaf_tokens = list(leaf_tokens)
        if not self.rollout_dedupe_weight:
            self.last_effective_samples = (self.last_effective_samples or 0) + len(_lv)
            return float(np.mean(cached_values)) if cached_values is not None else float(np.mean(_lv))
        # 去重加权：相同 token 序列的样本只算一次
        groups: dict = {}
        for _tok, _v in zip(leaf_tokens, _lv):
            groups.setdefault(_tok, []).append(float(_v))
        reps = [float(np.mean(v)) for v in groups.values()]
        self.last_effective_samples = (self.last_effective_samples or 0) + len(reps)
        return float(np.mean(reps))

    # ── 叶子评估 ────────────────────────────────────────────────────────────
    def _leaf_values(self, states: list, root_player: int) -> np.ndarray:
        """给一批叶子状态打分（从 root_player 视角，量纲 ≈ [-1, 1]）。

        2026-11-02：末尾**可选**加一项"己方金币"（`AZAI_LEAF_COIN_ALPHA`，默认 0 ⇒
        与改动前逐位一致）：`leaf_value = V(leaf) + α × (my_coins / 300)`。
        `my_coins/300` 与值网输入 stats[22]（`features.py:227 state.coins[player]/300.0`）同尺度。

        2026-11-07：本体拆到 `_leaf_values_with(model, extractor, ...)`，本方法用 `self` 的两个对象
        转调 ⇒ **默认路径逐位不变**；稀疏 UCB 臂（`AZAI_FLAT_SPARSE_UCB=1`）可以传入**另一个**
        值网（`AZAI_SPARSE_UCB_LEAF_CKPT`）而共用同一套后处理（tanh / 金币项 / terminal）。
        """
        return self._leaf_values_with(self.value_model, self.feature_extractor, states, root_player)

    def _leaf_values_with(self, value_model, feature_extractor, states: list,
                          root_player: int) -> np.ndarray:
        """同 `_leaf_values`，但值网/extractor 由调用方给（稀疏 UCB 的叶子值网通用接口）。"""
        # ── **M52**：叶子换成 PPO critic（默认 `self.critic_leaf is None` ⇒ 这一行不执行）──
        #   ⚠️ 额外要求 `value_model is self.value_model`：稀疏 UCB 臂会传**另一个**值网
        #   （`AZAI_SPARSE_UCB_LEAF_CKPT`），那条路径不该被 critic 劫持。
        if self.critic_leaf is not None and value_model is self.value_model:
            values = self.critic_leaf.values(states, int(root_player),
                                             root_round=self._critic_root_round,
                                             hp_now=float(self._critic_hp_now))
            _bonus = float(getattr(self, "c029_sniper_leaf_bonus_hp", 0.0))
            if (_bonus > 0.0 and getattr(self, "c029_sniper_bonus_active", False)
                    and states):
                from SDK.utils.constants import TowerType as _TowerType
                _sniper = int(_TowerType.SNIPER)
                _eligible = np.fromiter(
                    (not bool(st.terminal) and any(
                        int(t.player) == int(root_player) and int(t.tower_type) == _sniper
                        for t in st.towers_of(int(root_player)))
                     for st in states), dtype=np.bool_, count=len(states))
                _hits = int(np.count_nonzero(_eligible))
                self.c029_sniper_bonus_leaf_calls += 1
                self.c029_sniper_bonus_leaf_states += _hits
                if _hits:
                    values = values + (_eligible.astype(np.float64) * _bonus)
            return values
        values = np.zeros(len(states), dtype=np.float64)
        pending, pending_index = [], []
        for index, state in enumerate(states):
            if state.terminal:
                values[index] = self._terminal_value(state, root_player)
            else:
                pending.append(state)
                pending_index.append(index)

        if pending:
            if self.eval_mode == "hand":
                from my_ai.distill_top2.lure_value_eval import evaluate_terminal
                for index, state in zip(pending_index, pending):
                    raw = float(evaluate_terminal(state, root_player))
                    # 手写价值量纲 ~1e4，线性归一到 [-1,1]（与值网同尺度，便于共用阈值）
                    values[index] = float(np.clip((raw - 10_000.0) / 2_000.0, -1.0, 1.0))
            else:
                import torch
                zeros = np.zeros(96)
                for start in range(0, len(pending), self.value_batch):
                    chunk = pending[start:start + self.value_batch]
                    boards, stats = [], []
                    for state in chunk:
                        obs = feature_extractor.encode_observation(state, root_player, zeros)
                        boards.append(obs["board"])
                        stats.append(obs["stats"])
                    board = torch.from_numpy(np.stack(boards)).float()
                    stat = torch.from_numpy(np.stack(stats)).float()
                    if next(value_model.parameters()).is_cuda:
                        board, stat = board.cuda(), stat.cuda()
                    with torch.no_grad():
                        raw = value_of(value_model(board, stat)).squeeze(-1)
                    if self.value_tanh:
                        raw = torch.tanh(raw)
                    for offset, value in enumerate(raw.detach().cpu().numpy().tolist()):
                        values[pending_index[start + offset]] = float(value)

        # ── 叶子金币项（默认 α=0 ⇒ 下面整段跳过，与现役逐字一致）────────────────
        if self.leaf_coin_alpha != 0.0:
            _coins = np.array([float(st.coins[root_player]) for st in states],
                              dtype=np.float64)
            if self.leaf_coin_mode == "hinge90":
                _coins = np.minimum(_coins, 90.0)     # 分段：≥90 封顶 ⇒ 放闪电不被惩罚
            values = values + self.leaf_coin_alpha * (_coins / 300.0)
        # ── 手调"蚂蚁/基地血"价值（2026-11-08；默认 K=0 ⇒ 与现役逐位一致）──────────
        #   `AZAI_LEAF_ANT_K`：v += K_ANT·(我方蚁数 − 敌方蚁数)
        #   `AZAI_LEAF_HP_K` ：v += K_HP ·(我方基地血 − 敌方基地血)
        #   系数来自 `docs/perdecision_ant_value_tuning_20261107.md` 的回归（1 只敌蚁 ≈ 0.0097 V，
        #   1 点基地血 ≈ 0.0295 V；乘 2 就是 α=2/β=2）。只在**非终局**状态上加（终局已由
        #   `_terminal_value` 给出 ±1，再加会污染）；同一决策内加常数不影响 argmax。
        if self.leaf_ant_k != 0.0 or self.leaf_hp_k != 0.0:
            _da, _dh = [], []
            for index, st in enumerate(states):
                if st.terminal:
                    _da.append(0.0)
                    _dh.append(0.0)
                    continue
                _p = int(root_player)
                _q = 1 - _p
                _da.append(float(len(list(st.ants_of(_p))) - len(list(st.ants_of(_q)))))
                _dh.append(float(int(st.bases[_p].hp) - int(st.bases[_q].hp)))
            values = (values
                      + self.leaf_ant_k * np.asarray(_da, dtype=np.float64)
                      + self.leaf_hp_k * np.asarray(_dh, dtype=np.float64))
        return values

    # ── 稀疏 UCB 树 rollout（2026-11-07；`AZAI_FLAT_SPARSE_UCB=1`；默认 0 ⇒ 零影响）──
    def _sparse_ucb_value(self, child, player: int, cfg, index: int, n_iters: int) -> dict:
        """候选 `child` 的**稀疏 PUCT 树**打分（替代"16 回合对手随机 churn + 均值"）。

        见 `docs/plan_sparse_ucb_rollout_20261107.md` 与本仓库
        `code/my_ai/az_intent/sparse_ucb.py` 的模块 docstring。

        * 叶子值口径与现役**完全一致**（同一个 `_leaf_values_with`：tanh / `AZAI_LEAF_COIN_ALPHA` /
          terminal 处理），只是值网对象可由 `AZAI_SPARSE_UCB_LEAF_CKPT` 换；
        * 种子 = f(rollout_seed, 决策序号, 候选序号) ⇒ 同一局同一配置**完全可复现**（与现役同风格）。
        """
        from my_ai.az_intent.sparse_ucb import SparseUcbTree

        player = int(player)
        _model, _feat = cfg._leaf_model, cfg._leaf_feat
        seed = ((int(self.rollout_seed) * 1000003 + int(self._decision_idx)) * 100003
                + int(index) * 101 + 700001)
        tree = SparseUcbTree(
            root_state=child,
            root_player=player,
            horizon=int(self.horizon),
            cfg=cfg,
            leaf_fn=lambda sts: self._leaf_values_with(_model, _feat, sts, player),
            seed=seed,
        )
        return tree.run(int(n_iters))

    def _sparse_ucb_perdecision(self, state, player: int, cfg, bundles: list,
                                n_iters: int) -> dict:
        """**per-decision** 形态：一棵树覆盖全部候选（根 = 决策点，根子 = 候选 bundle）。

        `docs/plan_sparse_ucb_perdecision_20261107.md` §2：总迭代 = 候选数 × 每候选迭代数
        （同成本），根上候选用 PUCT **动态分配**（有希望的候选多采）；每个候选子节点 =
        施加该 bundle 后的局面 ⇒ 继续走现役稀疏 PUCT（rounds {1,4,8} / 对手 negamax / V 网叶子）。
        返回的 `cand_q[i]` = 根上第 i 个候选边的 `W/N`（= 该候选的分）。
        """
        from my_ai.az_intent.sparse_ucb import SparseUcbTree

        player = int(player)
        _model, _feat = cfg._leaf_model, cfg._leaf_feat
        seed = ((int(self.rollout_seed) * 1000003 + int(self._decision_idx)) * 100003
                + 900001)
        tree = SparseUcbTree(
            root_state=state,
            root_player=player,
            horizon=int(self.horizon),
            cfg=cfg,
            leaf_fn=lambda sts: self._leaf_values_with(_model, _feat, sts, player),
            seed=seed,
            candidates=[list(b or ()) for b in bundles],
        )
        out = tree.run(int(n_iters))
        out["cand_bundles"] = [list(b or ()) for b in bundles]
        return out

    def _qnet_candidate_values(self, state, player: int, bundles: list) -> np.ndarray:
        """每条候选 bundle 的 Q(s, a_candidate)：动作多重集向量**直接前向**（不用偏导）。"""
        from my_ai.az_intent.qnet_action import encode_ops
        vecs = np.stack([np.asarray(encode_ops(list(b or ())), dtype=np.float32)
                         for b in bundles])
        return np.asarray(self.qnet_scorer.score_actions(state, player, vecs), dtype=np.float64)

    @staticmethod
    def _size_hist(bundles) -> dict:
        """候选长度直方图（只给 `AZAI_CAND_VERBOSE` 的日志用，纯只读）。"""
        out: dict = {}
        for b in (bundles or ()):
            n = len(b or ())
            out[n] = out.get(n, 0) + 1
        return dict(sorted(out.items()))

    # ── 额外候选注入（默认关）─────────────────────────────────────────────────
    def idle_rollout_values(self, state, player: int, bundles: list, horizon: int | None = None):
        """**确定性 idle rollout**（双方都不出招）：每条 bundle 各 1 次，返回 np.ndarray。

        2026-10-29：给统一候选生成的**阶段 1** 用（`AZAI_CAND_MODE=unified`）。
        语义与 `search()` 里 `rollout_mode="idle"` 的那条路径**逐位一致**：
        `clone → apply(ops) → (P1 才 advance_round) → horizon 次 advance_round → 叶值网`。
        ⇒ 阶段 1 的分数与"把该候选交给 idle 评估器"得到的是同一个数。

        ⚠️ 本方法**不改变任何状态**、不被 `pin` 路径调用（只在统一生成器里当 `rollout_fn`）⇒
        默认配置下它对既有读数零影响。`AZAI_FLAT_RNG_PERTURB=1` 时 idle **不再是确定性的**
        （引擎 RNG 会被消费）⇒ 这里显式**不消费**（阶段 1 要的就是"确定性"；签名里带上
        `_rng_on` 让阶段 2 拒绝复用，见 `unified_cand.UnifiedCandFlatSearch._p1_signature`）。
        """
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        h = int(self.horizon if horizon is None else horizon)
        leaves = []
        for key in bundles:
            ops = [Operation(OperationType(int(x[0])), int(x[1]), int(x[2])) for x in (key or ())]
            sim = state.clone()
            if ops:
                sim.apply_operation_list(int(player), ops)
            if int(player) == 1:
                sim.advance_round()
            for _ in range(h):
                if sim.terminal:
                    break
                sim.advance_round()
            leaves.append(sim)
        if not leaves:
            return np.zeros(0, dtype=np.float64)
        return self._leaf_values(leaves, int(player))

    def set_extra_bundles(self, bundles=None) -> None:
        """设置**下一次**决策要注入的额外候选（`[( (op,arg0,arg1), ... ), ...]`；HOLD = `()`）。

        `None` / 空 ⇒ 关闭（= 改动前的行为）。调用方负责每回合显式设置或清空。
        """
        if not bundles:
            self.extra_bundles = None
            return
        out = []
        for b in bundles:
            out.append(tuple(tuple(int(x) for x in op) for op in (b or ())))
        self.extra_bundles = out

    def set_only_extra(self, flag: bool = False) -> None:
        """2026-10-28（E4；`AZAI_ONLY_EXTRA=1`）：候选集**只保留**额外候选。默认 `False`。

        打开后 `search()` 里 `bundles = 额外候选`（网络候选不参与），`priors`/`intent_counts`
        跟着对齐；预算公式、rollout、叶值网、选择规则（含全 NaN 时退回先验）**一律不变**。
        关闭时 `search()` 走的是与改动前**逐字相同**的那几行（`probe_*_zero_impact` 口径）。
        """
        self.only_extra = bool(flag)

    def _collect_extras(self, extra_bundles, existing) -> list:
        """把调用方给的额外候选规整成 bundle 元组列表：**去重**（与已有候选、与彼此）+ 丢畸形项。

        去重的意义：重复候选会白烧一份 rollout 预算，而且 `argmax` 在多份相同分数上
        是任意取的（`np.argmax` 取第一个，其实还好），但预算浪费是真的。
        """
        if not extra_bundles:
            return []
        seen = {tuple(tuple(int(x) for x in op) for op in (b or ())) for b in existing}
        out = []
        for b in extra_bundles:
            # 容错：允许直接传一个 op 三元组（= 单 op 候选）
            if isinstance(b, (list, tuple)) and len(b) == 3 and all(isinstance(x, (int, np.integer))
                                                                  for x in b):
                b = (b,)
            try:
                key = tuple(tuple(int(x) for x in op) for op in (b or ()))
            except (TypeError, ValueError):
                continue
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
        return out

    def _m52_quiet_upgrade_extra(self, state, player: int, bundles: list, mode: str) -> list:
        """C051/C052 opt-in: append one native-legal catalog upgrade behind the stock menu."""
        import sys as _sys
        from SDK.utils.constants import OperationType, TOWER_UPGRADE_TREE
        from my_ai.az_intent import ppo_v3_pos as _P

        critic = getattr(self, "critic_leaf", None)
        if ((int(self.horizon), int(self.rollouts_per_candidate)) != (16, 64)
                or critic is None or abs(float(critic.gamma) - 0.99) > 1e-10):
            raise RuntimeError("M52 quiet upgrade requires C002 N64/H16/G99 critic")
        p = int(player)
        if not bundles:
            self.last_m52_quiet_upgrade = {"mode": mode, "reason": "no_ordinary_menu",
                                           "margin_hp": None, "added": None}
            return []
        probs = self.candidate_fn.class_probs(state, p)
        type_to_class = _P.tower_type_to_class()
        menu_keys = [tuple(tuple(int(v) for v in op) for op in (b or ())) for b in bundles]
        menu_set = set(menu_keys)
        catalog_by_class = {}
        candidates = {}
        for tower in state.towers_of(p):
            for target in TOWER_UPGRADE_TREE.get(int(tower.tower_type), ()):
                target = int(target)
                triple = (int(OperationType.UPGRADE_TOWER), int(tower.tower_id), target)
                cls = type_to_class.get(target)
                if cls is None or int(cls) not in probs:
                    continue
                key = (triple,)
                if key in menu_set or not state._g.can_apply_cold(p, list(triple), []):
                    continue
                if cls not in catalog_by_class:
                    catalog_by_class[cls] = _P._pos_catalog(state, p, int(cls))
                catalog = catalog_by_class[cls]
                if catalog is None or tuple(int(v) for v in catalog) != triple:
                    continue
                # Cold legality is authoritative, then confirm the full native operation list accepts it.
                probe = state.clone()
                _ret, accepted = probe._g.apply_operation_list(p, [list(triple)])
                if int(accepted) != 1:
                    raise RuntimeError(f"cold-legal catalog upgrade rejected by native apply: {triple}")
                candidates[key] = float(probs[int(cls)])
        if not candidates:
            self.last_m52_quiet_upgrade = {"mode": mode, "reason": "no_novel_direct_legal_catalog_upgrade",
                                           "margin_hp": None, "added": None}
            return []

        ordered = sorted(candidates)
        eval_keys = list(menu_keys) + ordered
        values = np.asarray(self.idle_rollout_values(state, p, eval_keys, horizon=16), dtype=np.float64)
        if values.shape != (len(eval_keys),) or not np.isfinite(values).all():
            raise RuntimeError("M52 quiet upgrade H16 values are invalid")
        menu_best = float(np.max(values[:len(menu_keys)]))
        candidate_values = {key: float(values[len(menu_keys) + i]) for i, key in enumerate(ordered)}
        quiet_pick = min(ordered, key=lambda key: (-candidate_values[key], key))
        margin = candidate_values[quiet_pick] - menu_best
        if margin <= 0.0:
            self.last_m52_quiet_upgrade = {"mode": mode, "reason": "quiet_margin_not_positive",
                                           "margin_hp": margin, "added": None,
                                           "quiet_pick": quiet_pick}
            return []
        ppo_pick = min(ordered, key=lambda key: (-candidates[key], key))
        selected = quiet_pick if mode == "quiet" else ppo_pick
        self.last_m52_quiet_upgrade = {"mode": mode, "reason": "added", "margin_hp": margin,
                                       "added": selected, "quiet_pick": quiet_pick,
                                       "ppo_pick": ppo_pick,
                                       "candidate_count": len(ordered)}
        print(f"[m52_quiet_upgrade] mode={mode} r={int(getattr(state, 'round_index', -1))} p={p} "
              f"margin_hp={margin:.6f} candidates={len(ordered)} added={selected}",
              file=_sys.stderr, flush=True)
        return [selected]

    # ── 主搜索 ──────────────────────────────────────────────────────────────
    def _flat_ucb1_score_children(self, children, player: int, bundles, n_rollouts: int):
        """Equal-budget, batch-8 UCB allocation over existing C002 rollout arms."""
        import math as _math
        import time as _time

        m = len(children)
        if m <= 1:
            raise ValueError("UCB1 helper is only for multi-candidate menus")
        if self.rollout_mode != "random" or not self.rollout_share_prefix:
            raise RuntimeError("C024 requires C002 random rollouts with shared prefix trees")
        if self.rollout_dedupe_weight:
            raise RuntimeError("C024 does not support rollout dedupe weighting")
        if self.critic_leaf is None:
            raise RuntimeError("C024 requires the canonical HP-unit CriticLeaf scorer")
        if self.qnet_scorer is not None and self.qnet_s2_mix != 0.0:
            raise RuntimeError("C024 requires unmixed flat rollout HP scores")
        budget_anchor = int(_os.environ.get("AZAI_FLAT_UCB1_BUDGET_ARMS", "0") or 0)
        if budget_anchor < 0:
            raise ValueError("AZAI_FLAT_UCB1_BUDGET_ARMS must be nonnegative")
        budget_arms = min(m, budget_anchor) if budget_anchor else m
        budget = int(budget_arms * n_rollouts)
        # Preserve the original KPOS8 arm streams when a later opt-in width
        # increase appends extra positions and moves HOLD from index 8.
        try:
            configured_kpos = int(_os.environ.get("AZAI_POSPIN_PPO_KPOS", "8"))
        except Exception:
            configured_kpos = 8
        rng_arm_ids = list(range(m))
        if configured_kpos > 8 and m > 9 and any(not b for b in bundles):
            hold_idx = next(i for i, b in enumerate(bundles) if not b)
            for arm in range(m):
                if arm == hold_idx:
                    rng_arm_ids[arm] = 8
                elif arm >= 8:
                    rng_arm_ids[arm] = arm + 1
        warm = int(self.flat_ucb1_warm)
        batch = int(self.flat_ucb1_batch)
        if budget < warm * m:
            raise ValueError(f"C024 budget {budget} is below warm allocation {warm * m}")
        counts = [0] * m
        sums = [0.0] * m
        caches = [{"states": {}, "edges": {}, "next_id": 1, "leaf_values": []}
                  for _ in range(m)]
        total_rounds = 0
        prefix_nodes = 0
        started = _time.perf_counter()

        def sample_rngs(arm: int, sample_indices: list[int]):
            base = ((int(self.rollout_seed) * 1000003 + int(self._decision_idx)) * 100003)
            stream_arm = int(rng_arm_ids[arm])
            out = []
            for sample_idx in sample_indices:
                # The deployed C002 stream uses arm*101+sample_idx. It is
                # collision-free for all 0..100 and must stay bit-exact there.
                # Larger adaptive indices use a separate namespace and arm stride.
                if sample_idx <= 100:
                    offset = stream_arm * 101 + int(sample_idx)
                    seed = base + offset
                    perturb_seed = seed + 500003
                else:
                    # Structured seed words avoid aliases with adjacent-arm
                    # offsets and with the next decision's packed base stride.
                    seed = [int(self.rollout_seed), int(self._decision_idx),
                            stream_arm, int(sample_idx), 0xC024]
                    perturb_seed = [int(self.rollout_seed), int(self._decision_idx),
                                    stream_arm, int(sample_idx), 0xC025]
                rng = np.random.default_rng(seed)
                if self._rng_on:
                    rng_p = np.random.default_rng(perturb_seed)
                    out.append((rng, rng_p))
                else:
                    out.append(rng)
            return out

        def reveal(arm: int, n: int):
            nonlocal total_rounds, prefix_nodes
            sample_indices = list(range(counts[arm], counts[arm] + int(n)))
            before_nodes = int(getattr(self, "last_tree_nodes", 0))
            self._tree_rollout_value(children[arm], player,
                                     sample_rngs(arm, sample_indices),
                                     tree_cache=caches[arm])
            vals = caches[arm]["leaf_values"]
            if len(vals) != counts[arm] + n:
                raise RuntimeError("C024 persistent tree did not retain one score per sample")
            new_vals = vals[counts[arm]:]
            sums[arm] += float(sum(new_vals))
            counts[arm] += int(n)
            total_rounds += int(sum(caches[arm]["round_counts"][counts[arm] - n:counts[arm]]))
            prefix_nodes += int(getattr(self, "last_tree_nodes", 0)) - before_nodes

        # Ordered warm start reproduces the offline convention and menu tie order.
        for arm in range(m):
            reveal(arm, warm)
        used = warm * m
        while used < budget:
            pending = [0] * m
            block = min(batch, budget - used)
            for _ in range(block):
                t = used + sum(pending) + 1
                indexes = []
                for arm in range(m):
                    n_eff = counts[arm] + pending[arm]
                    mean = sums[arm] / counts[arm]
                    bonus = self.flat_ucb1_c * _math.sqrt(_math.log(max(1, t)) / n_eff)
                    indexes.append(mean + bonus)
                pending[int(np.argmax(np.asarray(indexes, dtype=np.float64)))] += 1
            n_pending = sum(pending)
            if not n_pending:
                raise RuntimeError("C024 UCB batch allocated no pulls before budget end")
            for arm, n in enumerate(pending):
                if n:
                    reveal(arm, n)
            used += n_pending

        scores = np.asarray([s / n for s, n in zip(sums, counts)], dtype=np.float64)
        if sum(counts) != budget:
            raise RuntimeError(f"C024 budget mismatch: got {sum(counts)}, expected {budget}")
        if _REC_SAMPLES:
            self.last_samples = [list(cache["leaf_values"]) for cache in caches]
        elapsed = _time.perf_counter() - started
        self.last_flat_ucb1 = {"counts": list(counts), "budget": budget,
                               "selected": int(np.argmax(scores)),
                               "rng_arm_ids": list(rng_arm_ids),
                               "prefix_nodes": prefix_nodes,
                               "advances": max(0, prefix_nodes - m),
                               "elapsed_s": elapsed}
        self.n_flat_ucb1_pulls += int(sum(counts))
        self.n_flat_ucb1_budget += budget
        self.n_flat_ucb1_candidates += m
        self.n_flat_ucb1_prefix_nodes += prefix_nodes
        self._flat_ucb1_elapsed_s += elapsed
        return scores, total_rounds

    def search(self, state, player: int, *, temperature: float = 0.0,
               extra_bundles=None) -> BundleSearchResult:
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        if self.class_logp_bonus_hp_per_nat and getattr(self, "critic_leaf", None) is None:
            raise RuntimeError("C023 HP/nat class bonus requires the HP-unit CriticLeaf scorer")

        _c029_bonus_active = bool(getattr(self, "c029_sniper_bonus_active", False)
                                  and float(getattr(self, "c029_sniper_leaf_bonus_hp", 0.0)) > 0.0)
        _c029_leaf_states_before = int(getattr(self, "c029_sniper_bonus_leaf_states", 0))

        import time as _time
        _t_expand = _time.perf_counter()
        root = BundleNode(state=state.clone(), player=player)
        self.last_root = root
        # ── **M52**：critic 叶需要的"现在"（决策点）上下文 —— 只在开关打开时写 ─────────
        #   `critic_root_round` = 决策点的 round_index（γ^Δ 的基准）；
        #   `critic_hp_now`    = 决策点的**原始** base_hp 差（HP）。
        #   ⚠️ 默认（`critic_leaf is None`）⇒ 这两行不执行 ⇒ 现役路径一个字节都不多写。
        if getattr(self, "critic_leaf", None) is not None:
            from my_ai.az_intent.critic_leaf import hp_diff as _hp_diff

            self._critic_root_round = int(getattr(state, "round_index", 0))
            self._critic_hp_now = float(_hp_diff(state, int(player)))
        if self.flat_ucb1_c:
            self.n_flat_ucb1_decisions += 1
        # ⚠️ 必须和 BundleMCTS.search 一样挂上 `_mc_root`：
        #    `_expand` 里的 MC 类仲裁用 `_is_root = (self._mc_root is not None and node is self._mc_root)`
        #    做门控（`mc_root_only=1` 时只在根仲裁）。不设它 ⇒ 仲裁被静默跳过 ⇒
        #    两侧就不是"只换 mcts"了（实测这是 0.7344 基线口径的核心一环）。
        self._mc_root = root
        # 2026-10-23（用户要求）：随机出招**必须可复现**。
        #   种子只由 (rollout_seed, 决策序号, 候选序号, 采样序号) 决定，不依赖时间/哈希随机化：
        #   同一局、同一配置重跑 ⇒ 完全相同的对局。
        self._decision_idx = int(getattr(self, "_decision_idx", 0)) + 1
        # 每次决策重置 RNG 消费计数（诊断/验收用；不开 perturb 时恒为 0）
        self.last_rng_consumed = 0
        self.last_rng_missing = 0
        self.last_flat_ucb1 = None
        self._expand(root, self.k)                 # ← 每决策唯一一次 net_fn（含根节点的 MC 类仲裁）
        bundles = list(root.bundles)
        n_net = len(bundles)                      # 网络候选数（注入前的边界；命中判定用它）
        # ── 额外候选注入（默认关；`None`/空 ⇒ 下面一行也不执行）────────────────────
        #   追加在**末尾**：既有候选的下标/展开顺序/`_leaf_values` 批组成都不变
        #   ⇒ 不开注入时数值路径与改动前一致；开了也只有"末尾多几个候选"这一个变化。
        _extras_in = self.extra_bundles if extra_bundles is None else extra_bundles
        # 2026-10-28（E4）：`only_extra` ⇒ **候选集 = 只有额外候选**（绕过网络/类轴那一支）。
        #   默认 False ⇒ 走的是与改动前**逐字相同**的两行（`_collect_extras(_, bundles)` +
        #   `bundles.extend`），数值路径一个字节都不变。
        #   ⚠️ only_extra 时额外候选只在**彼此之间**去重（不跟网络候选比），否则"冠军这一手刚好
        #   也是网络候选"会被悄悄丢掉 —— 那样候选集就不再是"冠军动作 + 亚军动作"了。
        _only_extra = bool(getattr(self, "only_extra", False))
        _quiet_mode = _os.environ.get("AZAI_M52_QUIET_UPGRADE", "0").strip().lower()
        if _quiet_mode not in ("0", "quiet", "ppo"):
            raise ValueError("AZAI_M52_QUIET_UPGRADE must be 0, quiet, or ppo")
        # This selector only appends behind the original root menu. Never combine it with
        # caller-supplied extras or the existing only-extra mode.
        if (_quiet_mode != "0" and not _only_extra and extra_bundles is None
                and not _extras_in
                and int(state.round_index) >= int(_os.environ.get("AZAI_M52_QUIET_UPGRADE_FROM_ROUND", "0"))):
            _extras_in = self._m52_quiet_upgrade_extra(state, player, bundles, _quiet_mode)
        _extras = self._collect_extras(_extras_in, [] if _only_extra else bundles)
        if _only_extra:
            bundles = list(_extras)
            n_net = 0                     # 选中任何候选都算"额外候选"（命中统计口径）
        else:
            bundles.extend(_extras)
        self.last_extra = len(_extras)
        if not bundles:
            self.last_scores = np.zeros(0)
            self.last_rollouts = 0
            self.last_rounds = 0
            return BundleSearchResult(bundles=[], visit_policy=np.array([], dtype=np.float32),
                                      chosen_index=0, chosen_bundle=(),
                                      root_value=float(root.net_value), intent_counts=[])

        _t_after_expand = _time.perf_counter()
        # priors 只用于「全 NaN / 全相等」的退化回退；额外候选没有网络先验 ⇒ 补 `extra_prior`。
        # only_extra 时候选集里没有网络候选 ⇒ priors 只有额外候选那几项（长度必须与 bundles 对齐）。
        if _only_extra:
            priors = np.asarray([self.extra_prior] * self.last_extra, dtype=np.float64)
        else:
            priors = np.asarray([c.prior for c in root.children] + [self.extra_prior] * self.last_extra,
                                dtype=np.float64)

        # 2026-10-23：随机出招 rollout 的上下文（**只在这里算一次**，rollout 内复用）
        # 2026-11-02：`lightning` 也用 `_rctx`（随机落点要读 `cells`）；其余语义与 random 一致。
        _rctx = None
        if self.rollout_mode in ("random", "lightning"):
            try:
                from SDK.utils.constants import HIGHLAND_CELLS as _HC
                _rctx = {"cells": {0: list(_HC[0]), 1: list(_HC[1])}}
            except Exception:
                _rctx = None

        # ── 稀疏 UCB 树 rollout（2026-11-07，`AZAI_FLAT_SPARSE_UCB=1`）───────────────
        #   把"每候选 N 条 × h 回合对手随机 churn"换成"每候选一棵稀疏 PUCT 树、N 次迭代"。
        #   ⚠️ 默认（env = 0）⇒ 下面这块一个字节都不执行（连 import 都不发生）⇒ 现役逐位不变。
        _sparse_on = _os.environ.get("AZAI_FLAT_SPARSE_UCB", "0").strip() == "1"
        if not _sparse_on:
            # 上一决策若开过稀疏臂 ⇒ 清掉读数（否则 `last_sparse` 会是陈旧值，误导诊断）
            self.last_sparse = None
            self.last_sparse_times = None
        _sparse_cfg = None
        _dump_ok = False
        _dump_ctx = None
        if _sparse_on:
            from my_ai.az_intent.sparse_ucb import config_from_env as _sp_cfg_from_env
            _sparse_cfg = _sp_cfg_from_env(horizon=int(self.horizon),
                                           leaf_model=self.value_model,
                                           leaf_feat=self.feature_extractor)
            if self._rng_on:
                print("[sparse] ⚠️ 稀疏 UCB 臂**不消费引擎 RNG**（叶子按节点缓存 ⇒ 要求确定性"
                      "tail）⇒ AZAI_FLAT_RNG_PERTURB 在本臂被忽略", flush=True)
            self.last_sparse = []
            self.last_sparse_times = []
            self.last_perdec = None      # 每次 search 前重置（per-decision 关掉时不留上次读数）
            # ── 诊断 dump 的"这个决策点记不记"（2026-11-07；默认关 ⇒ 下面整块不执行）──────
            if _sparse_cfg.dump:
                from my_ai.az_intent.sparse_ucb import class_legal_mask as _clm
                self._dump_seen = int(getattr(self, "_dump_seen", 0)) + 1
                _can_light = bool(_clm(state, int(player), "fireable")[17])
                # "能放但差钱"：能量已好（cd==0）但金币不够 90（= 闪电不可用）
                _cd_light = int(state.weapon_cooldowns[int(player)][1])
                _coins_me = int(state.coins[int(player)])
                _needy = bool(_cd_light == 0 and _coins_me < 90)
                if (self._dump_seen % max(1, _sparse_cfg.dump_every) == 0
                        and int(getattr(state, "round_index", 0)) >= _sparse_cfg.dump_min_round
                        and (not _sparse_cfg.dump_cd0 or _can_light)
                        and (not getattr(_sparse_cfg, "dump_needy", False) or _needy)
                        and (_sparse_cfg.dump_max <= 0
                             or int(getattr(self, "_dump_written", 0)) < _sparse_cfg.dump_max)):
                    _dump_ok = True
                    _dump_ctx = {
                        "decision_idx": int(self._decision_idx),
                        "round": int(getattr(state, "round_index", -1)),
                        "player": int(player),
                        "root_state": {
                            "round_index": int(getattr(state, "round_index", -1)),
                            "coins": [int(x) for x in state.coins],
                            "cd_light": [int(state.weapon_cooldowns[p][1]) for p in (0, 1)],
                            "n_towers": [len(state.towers_of(p)) for p in (0, 1)],
                            "n_ants": [len(state.ants_of(p)) for p in (0, 1)],
                            "can_light": bool(_can_light),
                            "base_hp": [int(b.hp) for b in state.bases],
                            "terminal": bool(state.terminal),
                        },
                    }
        _dump_outs: list = []      # 与 `children`/`bundles` 对齐；只在 `_dump_ok` 时填

        # 候选的子节点（与 BundleMCTS._expand 的约定一致：P1 的父节点要推进一回合）
        children = []
        for key in bundles:
            ops = [Operation(OperationType(int(x[0])), int(x[1]), int(x[2])) for x in key]
            child = state.clone()
            if ops:
                child.apply_operation_list(player, ops)
            if player == 1:
                child.advance_round()
            children.append(child)

        # 预算自调节：总回合数 = 候选数 × N × h ≤ max_total_rounds
        n_cand = len(children)
        if self.flat_ucb1_c and n_cand == 1:
            self.n_flat_ucb1_single_decisions += 1
        per_candidate_rounds = max(1, self.max_total_rounds // max(1, n_cand * max(1, self.horizon)))
        n_rollouts = int(min(self.rollouts_per_candidate, max(1, per_candidate_rounds)))
        if n_rollouts < 1:
            n_rollouts = 1

        _t_rollout = _time.perf_counter()
        scores = np.zeros(n_cand, dtype=np.float64)
        _samples_buf = [None] * n_cand if _REC_SAMPLES else None
        total_rounds = 0
        # ── 两阶段复用（2026-10-29，`AZAI_CAND_MODE=unified` 专用；**pin 时恒 None**）──────
        #   设计 `docs/unified_cand_design_20261029.md` §"rollout 缓存与两阶段复用"：阶段 1
        #   （bandit 生成候选时的 rollout）已经算过的结果，直接当阶段 2 的样本，只补足采样数。
        #   ⚠️ 只有**两个阶段的估计器完全一致**才允许（`UnifiedCandFlatSearch._p1_signature`
        #   == `_p2_signature`）。默认阶段 1 = idle（确定性）、阶段 2 = random ⇒ 不一致 ⇒
        #   不复用（把 idle 的分混进 random 的样本均值是错的）。`AZAI_FLAT_ROLLOUT_MODE=idle`
        #   时两者一致 ⇒ 复用生效（phase 2 的 N 次全是同一个确定性值 ⇒ 省 N-1 次）。
        _reuse = None
        if getattr(self, "cand_mode", "pin") == "unified":
            _reuse = getattr(self, "_phase2_cache", None)
        # ── per-decision 形态（2026-11-08，`AZAI_SPARSE_UCB_PERDECISION=1`）──────────────
        #   一棵树、根 = 决策点、根子 = 全部候选 bundle，总迭代 = 候选数 × 每候选迭代数
        #   （= 现役 48×64 = 3072，**同成本**），根上 48 个候选用 PUCT **动态分配**。
        #   默认 0 ⇒ `_perdec_done=False` ⇒ 下面循环与现役逐字相同。
        _perdec_done = False
        if (_sparse_cfg is not None and getattr(_sparse_cfg, "perdecision", False)
                and n_cand > 0):
            _ts0 = _time.perf_counter()
            _out = self._sparse_ucb_perdecision(state, player, _sparse_cfg, bundles,
                                                n_cand * n_rollouts)
            self.last_sparse_times.append(_time.perf_counter() - _ts0)
            self.last_sparse.append(_out)
            # 未访问的候选 ⇒ NaN（= 不参与 argmax），不再写 0.0
            _cq = _out.get("cand_q") or ()
            for _i in range(n_cand):
                _q = _cq[_i] if _i < len(_cq) else None
                scores[_i] = float(_q) if _q is not None else float("nan")
            total_rounds += int(_out["n_advances"])
            if _dump_ok:
                _dump_outs.append({"tree": _out.pop("tree", None),
                                   "tree_p": _out.pop("tree_p", None)})
            self.last_perdec = _out
            _perdec_done = True
        _ucb1_done = False
        if self.flat_ucb1_c and n_cand > 1:
            if _sparse_cfg is not None or _perdec_done:
                raise RuntimeError("C024 rollout UCB1 is incompatible with sparse UCB modes")
            if self.class_logp_bonus_hp_per_nat:
                raise RuntimeError("C024 rollout UCB1 cannot combine with C023 scoring")
            scores, _ucb_rounds = self._flat_ucb1_score_children(
                children, player, bundles, n_rollouts)
            self.n_flat_ucb1_multi_decisions += 1
            total_rounds += int(_ucb_rounds)
            _ucb1_done = True
        for index, child in enumerate([] if (_perdec_done or _ucb1_done) else children):
            # ── 稀疏 UCB 臂：一棵 PUCT 树替代 N 条随机 churn（默认关 ⇒ 不执行）──────────
            if _sparse_cfg is not None:
                _ts0 = _time.perf_counter()
                _out = self._sparse_ucb_value(child, player, _sparse_cfg, index, n_rollouts)
                self.last_sparse_times.append(_time.perf_counter() - _ts0)
                if _dump_ok:
                    # dump 打开时 `run()` 会多带一份 `tree`（树结构）；拿出来存到 `_dump_outs`，
                    # 不留在 `last_sparse` 里（否则诊断读数变胖、且多占内存）
                    _dump_outs.append({"tree": _out.pop("tree", None),
                                       "tree_p": _out.pop("tree_p", None)})
                else:
                    _dump_outs.append(None)
                self.last_sparse.append(_out)
                scores[index] = float(_out["value"])
                total_rounds += int(_out["n_advances"])
                if _REC_SAMPLES:
                    _samples_buf[index] = [float(v) for v in _out.get("leaf_values", ())]
                continue
            # 2026-10-23：前缀树记忆化（随机 rollout 专用）。
            #   随机 rollout 要大 N 才抹得平噪声，而朴素实现成本 ∝ N×H；
            #   树版按 (父节点, 本回合 ops) 复用状态：共享率 43%~94% ⇒ 省 21%~91%。
            # 2026-10-27：**仅引擎 RNG 消费**（rollout_mode=idle + perturb 开）也要走
            #   树，否则 N 条会各自 clone 到底、白跑 N×H 回合。默认（perturb 关）条件
            #   与改动前完全一致 ⇒ 走哪条路不变。
            _use_tree = self.rollout_share_prefix and (_rctx is not None or self._rng_on)
            if _use_tree:
                _base = ((int(self.rollout_seed) * 1000003 + self._decision_idx) * 100003
                         + int(index) * 101)
                _rngs = [np.random.default_rng(_base + int(_k))
                         for _k in range(n_rollouts)]
                if self._rng_on:
                    # 消费决策用**独立**的随机流（不和动作抽签抢 draw，否则开/关
                    # perturb 会改变动作随机的抽样序列 ⇒ 两种随机源不再正交）
                    _rngs = [(g, np.random.default_rng(_base + 500003 + int(_k)))
                             for _k, g in enumerate(_rngs)]
                _t0 = _time.perf_counter()
                scores[index] = self._tree_rollout_value(child, player, _rngs)
                if _REC_SAMPLES:
                    _samples_buf[index] = getattr(self, "last_tree_samples", None)
                total_rounds += self.horizon * n_rollouts
                continue
            # 阶段 1 已有的样本（`_reuse` 非 None ⇒ 估计器一致 ⇒ 直接当阶段 2 的样本用）
            _pre: list = []
            if _reuse is not None:
                from my_ai.az_intent.unified_cand import canon_ops as _canon
                _pre = list(_reuse.get(_canon(bundles[index]), ()))[:n_rollouts]
            leaves = []
            for _k in range(len(_pre), n_rollouts):
                sim = child.clone()
                _rng = None
                _rng_p = None
                if self._rng_on:
                    _rng_p = np.random.default_rng(
                        (int(self.rollout_seed) * 1000003 + self._decision_idx) * 100003
                        + int(index) * 101 + int(_k) + 500003)
                if _rctx is not None:
                    # 种子 = f(rollout_seed, 决策序号, 候选序号, 采样序号) ⇒ 完全可复现
                    _rng = np.random.default_rng(
                        (int(self.rollout_seed) * 1000003 + self._decision_idx) * 100003
                        + int(index) * 101 + int(_k))
                _round_idx = 0
                for _ in range(self.horizon):
                    if sim.terminal:
                        break
                    if _rng is not None:
                        self._random_actions(sim, _rng, _rctx, player, _round_idx)
                    # 引擎 RNG 消费：ops 已施加、advance_round() 之前
                    if _rng_p is not None and _rng_p.random() < self._prob_for_round(_round_idx):
                        self._consume_rng(sim, self.rollout_rng_consume)
                    sim.advance_round()
                    _round_idx += 1
                    total_rounds += 1
                leaves.append(sim)
            _lv = self._leaf_values(leaves, player)
            if _pre:
                _lv = np.concatenate([np.asarray(_pre, dtype=np.float64), _lv])
                self.last_reused = int(getattr(self, "last_reused", 0)) + len(_pre)
            if _REC_SAMPLES:
                _samples_buf[index] = [float(v) for v in _lv]
            scores[index] = float(_lv.mean())

        _t_after_rollout = _time.perf_counter()
        self.last_timing = {"expand_s": _t_after_expand - _t_expand,
                            "rollout_s": _t_after_rollout - _t_rollout}
        # 稀疏 UCB 臂的成本读数（默认 None ⇒ 现役 last_timing 一个字节都不多）
        if _sparse_cfg is not None:
            self.last_timing["sparse_s"] = float(sum(self.last_sparse_times or (0.0,)))
            self.last_timing["sparse_cfg"] = _sparse_cfg.describe()
            self.last_timing["sparse_n_illegal"] = int(
                sum(int(o.get("n_illegal", 0)) for o in (self.last_sparse or ())))
            self.last_timing["sparse_n_nodes"] = int(
                sum(int(o.get("n_nodes", 0)) for o in (self.last_sparse or ())))
            self.last_timing["sparse_n_leaves"] = int(
                sum(int(o.get("n_leaf_evals", 0)) for o in (self.last_sparse or ())))
        self.last_scores = scores
        if _REC_SAMPLES and not _ucb1_done:
            self.last_samples = _samples_buf
        self.last_rollouts = n_rollouts
        self.last_rounds = total_rounds
        # 2026-10-31：`AZAI_CAND_VERBOSE=1` 时**pin 臂也打一行**同格式的读数
        #   （`AZAI_CAND_MODE` 的 A/B 要对比 n_cand：unified 侧由 `UnifiedCandFlatSearch.search`
        #   自己打 `mode=unified`，这里补 `mode=pin`）。**纯日志、默认关**（`cand_verbose`
        #   由 `AZAI_CAND_VERBOSE` 决定，不设 ⇒ 一个字节都不多打 ⇒ 既有读数逐位不变）。
        if getattr(self, "cand_verbose", False) and self.cand_mode != "unified":
            print(f"[cand] mode=pin n_cand={n_cand} n_rollouts={n_rollouts} "
                  f"决定_ms=0 长度分布={self._size_hist(bundles)}",
                  file=sys.stderr, flush=True)
        if self.verbose:
            print(f"[flat] 候选 {n_cand} 个 × {n_rollouts} 次 × {self.horizon} 回合 "
                  f"= {total_rounds} 回合（约 {total_rounds * 62.7 / 1e6:.2f} s）", flush=True)
            if _sparse_cfg is not None:
                print(f"[sparse] {_sparse_cfg.describe()} | 每候选迭代 {n_rollouts} "
                      f"节点 {self.last_timing['sparse_n_nodes']} "
                      f"叶子 {self.last_timing['sparse_n_leaves']} "
                      f"非法op {self.last_timing['sparse_n_illegal']} "
                      f"耗时 {self.last_timing['sparse_s']:.2f}s", flush=True)

        # ── Q 网 s2 混合（2026-11-02，实验 B；`AZAI_QNET_S2_MIX=w`，默认 w=0 ⇒ 零影响）──
        #   每条候选：s2' = zscore(s2) + w × zscore(Q(s, a_candidate))；再按 s2' argmax。
        #   Q(s,a_candidate) = 该候选动作多重集向量的**直接前向**（encode_ops，不用偏导）。
        #   z-score 在**本决策的候选集内**（全局）做；std=0/NaN 安全（_zscore 返回 0）。
        _selection = scores
        self.last_qnet_mix = None
        if self.qnet_s2_mix != 0.0 and self.qnet_scorer is not None and n_cand > 1:
            _qvals = self._qnet_candidate_values(state, player, bundles)
            _s2z = _zscore(scores)
            _qz = _zscore(_qvals)
            _selection = _s2z + self.qnet_s2_mix * _qz
            self.last_qnet_mix = {"q": _qvals, "s2z": _s2z, "qz": _qz, "mixed": _selection}
            if getattr(self, "cand_verbose", False):
                _dbg = " ".join(f"[{_i},{_qvals[_i]:+.3f}]" for _i in range(n_cand)[:8])
                print(f"[qnet_mix] w={self.qnet_s2_mix} 候选Q(前8)={_dbg}",
                      file=sys.stderr, flush=True)

        # C023: keep raw `last_scores` as Q_flat and alter only the argmax
        # selection vector. The C022 menu supplies deltas from the same masked
        # PPO forward used to construct its candidates.
        class_logp_raw_best = None
        if self.class_logp_bonus_hp_per_nat:
            if type(self) is not FlatRolloutGreedy:
                raise RuntimeError("C023 is scoped to the canonical FlatRolloutGreedy search path")
            menu = self.candidate_fn
            if (menu is None or not getattr(menu, "hold_runnerup_build", False)
                    or int(getattr(menu, "topk_cls", 0)) != 1):
                raise RuntimeError("C023 requires the C022 top-1 HOLD / runner-up BUILD menu")
            delta_fn = getattr(menu, "flat_class_logprob_deltas", None)
            if not callable(delta_fn):
                raise RuntimeError("C023 candidate menu does not expose masked class log-probability deltas")
            deltas = np.asarray(delta_fn(state, player, bundles), dtype=np.float64)
            if deltas.shape != scores.shape or not np.isfinite(deltas).all():
                raise RuntimeError("C023 received invalid or misaligned class log-probability deltas")
            for i, bundle in enumerate(bundles):
                if len(bundle) == 0 and deltas[i] != 0.0:
                    raise RuntimeError("C023 HOLD candidate must have exactly zero class bonus")
            bonus = self.class_logp_bonus_hp_per_nat * deltas
            _selection = scores + bonus
            self.last_class_logp_bonus = bonus.copy()
            self.n_class_logp_bonus_decisions += 1
            self.n_class_logp_bonus_candidates += int(len(bundles))
            if (not np.isfinite(scores).any()
                    or np.nanmax(scores) - np.nanmin(scores) < 1e-9):
                class_logp_raw_best = int(np.argmax(priors)) if priors.size else 0
            else:
                class_logp_raw_best = int(
                    np.nanargmax(np.where(np.isfinite(scores), scores, -np.inf)))

        # 退化保护：全 NaN / 全相等时退回先验（沿用 Depth0Greedy 的做法）
        if not np.isfinite(_selection).any() or np.nanmax(_selection) - np.nanmin(_selection) < 1e-9:
            best = int(np.argmax(priors)) if priors.size else 0
        else:
            best = int(np.nanargmax(np.where(np.isfinite(_selection), _selection, -np.inf)))

        if _ucb1_done:
            self.last_flat_ucb1["selected"] = int(best)
            self.last_flat_ucb1["candidate_count"] = int(n_cand)
            self.n_flat_ucb1_selected[int(best)] = (
                int(self.n_flat_ucb1_selected.get(int(best), 0)) + 1)
            if best >= 8 and bundles[best]:
                self.n_flat_ucb1_selected_new_positions += 1
            if self.n_flat_ucb1_decisions - self._flat_ucb1_summary_at >= 16:
                self._flat_ucb1_summary_at = self.n_flat_ucb1_decisions
                print(f"[flat_ucb1] progress decisions={self.n_flat_ucb1_decisions} "
                      f"pulls={self.n_flat_ucb1_pulls} budget={self.n_flat_ucb1_budget} "
                      f"c={self.flat_ucb1_c:g} warm={self.flat_ucb1_warm} "
                      f"batch={self.flat_ucb1_batch} "
                      f"prefix_nodes={self.n_flat_ucb1_prefix_nodes} "
                      f"advances={max(0, self.n_flat_ucb1_prefix_nodes - self.n_flat_ucb1_candidates)} "
                      f"last_n={n_cand} last_pulls={self.last_flat_ucb1['counts']} "
                      f"last_selected={best} elapsed_s={self._flat_ucb1_elapsed_s:.3f}",
                      file=sys.stderr, flush=True)

        if self.class_logp_bonus_hp_per_nat:
            changed = int(best != class_logp_raw_best)
            self.n_class_logp_bonus_changed += changed
            if not self._class_logp_bonus_first_logged:
                print(f"[class_logp_bonus] applied lambda_hp_per_nat="
                      f"{self.class_logp_bonus_hp_per_nat:.6g} candidates={n_cand} "
                      f"raw_best={class_logp_raw_best} adjusted_best={best} "
                      f"changed={changed} hold_bonus_hp=0 raw_scores_preserved=1",
                      file=sys.stderr, flush=True)
                self._class_logp_bonus_first_logged = True

        policy = np.zeros(n_cand, dtype=np.float32)
        policy[best] = 1.0
        self.last_chosen_is_extra = bool(best >= n_net)
        # ── 诊断 dump（2026-11-07；`AZAI_SPARSE_UCB_DUMP=1`；默认关 ⇒ 下面不执行）──────
        #   只写文件，不改任何决策量（`best`/`scores`/返回值都不动）。
        if _dump_ok and _sparse_cfg is not None and _dump_ctx is not None:
            try:
                from my_ai.az_intent.sparse_ucb import dump_decision as _dump_decision
                if _perdec_done:
                    # per-decision：根上 48 个候选的 Q/N 就是"候选访问分布" ⇒ 默认全落；
                    # 树本体只有一份（挂在中选候选那条记录上，避免 48 份重复）。
                    _idx = list(range(n_cand))
                    _trees = [None] * n_cand
                    if _dump_outs:
                        _trees[int(best)] = _dump_outs[0]
                    _outs = [None] * n_cand
                    _cand_n = (self.last_perdec or {}).get("cand_n")
                    # 叶子值分布（`AZAI_SPARSE_UCB_DUMP_LEAF_STATS=1` 才有；默认 None ⇒ 零影响）
                    _cand_leaf = (self.last_perdec or {}).get("cand_leaf")
                    _dump_decision(cfg=_sparse_cfg, ctx=_dump_ctx, chosen_index=int(best),
                                   bundles=bundles, scores=scores, outs=_outs,
                                   trees=_trees, n_iters=int(n_rollouts),
                                   n_iters_total=int(n_cand * n_rollouts),
                                   dump_indices=_idx, cand_n=_cand_n,
                                   cand_leaf=_cand_leaf)
                else:
                    _idx = [int(best)]
                    if _sparse_cfg.dump_cands in ("chosen+hold", "all"):
                        _idx += [j for j, b in enumerate(bundles) if len(b or ()) == 0]
                    if _sparse_cfg.dump_cands == "all":
                        _idx = list(range(n_cand))
                    _idx = sorted({j for j in _idx if 0 <= j < n_cand})
                    _dump_decision(cfg=_sparse_cfg, ctx=_dump_ctx, chosen_index=int(best),
                                   bundles=bundles, scores=scores, outs=self.last_sparse or [],
                                   trees=_dump_outs, n_iters=int(n_rollouts),
                                   dump_indices=_idx)
                self._dump_written = int(getattr(self, "_dump_written", 0)) + 1
            except Exception as _exc:  # noqa: BLE001 —— dump 绝不能影响对局
                print(f"[sparse] ⚠️ dump 异常（已忽略）: {type(_exc).__name__}: {_exc}",
                      flush=True)
        _ic = [] if _only_extra else list(root.intent_counts)
        if self.last_extra:
            # 长度必须与 `bundles` 对齐（额外候选没有网络 intent 计数 ⇒ 补空字典）
            _ic = _ic + [[dict(), dict(), dict()] for _ in range(self.last_extra)]
        result = BundleSearchResult(
            bundles=bundles,
            visit_policy=policy,
            chosen_index=best,
            chosen_bundle=bundles[best],
            root_value=float(scores[best]),
            intent_counts=_ic,
        )
        if _c029_bonus_active:
            self.c029_sniper_bonus_active_searches += 1
            _new_leaf_states = self.c029_sniper_bonus_leaf_states - _c029_leaf_states_before
            if _new_leaf_states > 0:
                self.c029_sniper_bonus_searches_with_leaf += 1
            self.c029_sniper_bonus_log_at = self.c029_sniper_bonus_active_searches
            _picked = [[int(v) for v in op] for op in bundles[best]]
            print(f"[c029_sniper_bonus] progress round={int(getattr(state, 'round_index', -1))} "
                  f"active_searches={self.c029_sniper_bonus_active_searches} "
                  f"searches_with_bonus_leaf={self.c029_sniper_bonus_searches_with_leaf} "
                  f"bonus_leaf_states={self.c029_sniper_bonus_leaf_states} "
                  f"bonus_leaf_calls={self.c029_sniper_bonus_leaf_calls} "
                  f"last_leaf_states={_new_leaf_states} candidates={n_cand} selected={best} "
                  f"selected_ops={_picked} scores={np.round(scores, 3).tolist()}",
                  file=sys.stderr, flush=True)
        return result
