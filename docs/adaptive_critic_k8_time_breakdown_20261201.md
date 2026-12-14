# 自适应 flat 的 critic+K8 时间分解（2026-12-01）

## 配置与口径

对 1 局 E3 iter50 策略轨迹抽取的 6 个真实选位局面（建塔 2、拆塔 2、闪电 2），用当前 PPO 位置搜索的主要配置：E3 iter50 `vsep` critic 叶、`hp_diff(leaf)+γ^Δ V(leaf)`，K8、β5、每候选 16 次上限 1024、稀疏回合 1/4/8、双方在允许回合随机出招概率 1、full 前缀缓存上限 100000、优化版 clone 引擎。`cProfile` 逐个调用搜索；以下只汇总**前缀缓存 on** 的 6 次，合计搜索墙钟 10.622 s。正式训练当时仍有 8 个 rollout worker 运行，因此绝对墙钟可能受 CPU 争用影响；这组是真实局面样本，不是整轮 PPO 的全量计时。

| 部分 | 累计 | 搜索墙钟占比 | 口径 |
|---|---:|---:|---|
| 引擎 `advance_round` | 6.319 s | **59.5%** | facade 外层调用，含原生 C++ 回合推进；含根位置操作后必要的回合推进 |
| `CriticLeaf.values` 整段 | 3.380 s | **31.8%** | 含逐叶特征编码、网络前向、血差与折扣组合 |
| 其中 `encode_observation` | 2.818 s | 26.5% | **已包含在上一行，不能相加** |
| 其中 `forward_value` | 0.467 s | 4.4% | **已包含在 critic 行，不能相加** |
| 引擎 `clone` | 0.265 s | 2.5% | facade 外层调用 |
| 对手随机动作生成 | 0.174 s | 1.6% | `_flatroll_opp_action` |

闪电两局单独看：`advance_round` 61.0%、critic 整段 30.0%；建塔两局为 55.5% / 36.6%；拆塔两局 60.6% / 31.8%。各功能行的 `cumtime` 有嵌套，表中 `encode_observation`、`forward_value` 是 `CriticLeaf.values` 的子集，不可直接求和。

**工程含义**：小 critic 的网络本体已不是主要开销；叶评估仍约占三成，但其中多数花在每个叶子单独编码 board/stats。若还要优化，优先看推进回合数/速度，其次看叶子特征编码；单独加速 torch 前向的理论上限约 4.4%。这不是整个 PPO iter 墙钟的占比，另有动作类推理、位置候选枚举、采集 IPC 和 PPO 更新。历史固定次数 M52 critic 搜索的独立 profile 见 `docs/search_cpp_rewrite_feasibility_20261122.md`，配置不同，不与本表混算。

原始 profile：`training_history/adaptive_critic_k8_beta5_profile_20261201.json`；完整命令和 stdout：`docs/experiment_log.md` 的 `adaptive_critic_k8_beta5_profile_20261201` 条目。
