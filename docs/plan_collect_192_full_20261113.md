# 计划：192 局完整数据收集（定稿）

日期：2026-11-13（今晚两测试跑完后启动，跑到明天下午）
目的：一次性采够，解锁**两个之前卡住没数据的网络**（§4），并供诊断复用。

## 0. 收集方式 + 搜索配置（定稿）

- **unified selfplay**（自己打自己，镜像座位），192 局 = 96 seed × 2 座位；
- 采集器输出到 `training_history/collect_v3_full/`。

搜索配置（per-decision sparse UCB，**树内部不用先验**）：
**直接复用 `_us_vs_external.sh` 的 BASE（全部参数保留，防隐式依赖），只叠加三项**：
- `AZAI_CAND_MODE=unified`（阶段 1 统一候选生成）
- `AZAI_FLAT_SPARSE_UCB=1` + `AZAI_SPARSE_UCB_PERDECISION=1`（阶段 2 sparse UCB）
- **`AZAI_SPARSE_UCB_PRIOR_MODE=uniform`**（树内部/候选子树不用先验；cand_root 本就硬编码均匀）

> 注：现役默认 `AZAI_SPARSE_UCB_PRIOR_MODE=prob`（stats_mlp 先验）；本采集改为 `uniform`，
> 让搜索决策不混入 stats_mlp 偏好，后续蒸馏「搜索 Q」更纯粹。

BASE 参数状态标注（2026-11-13 核查 `az_bridge_ai.py` 的 `AZAI_SEARCH=flat` 分叉，防以后误读）：

| 状态 | 参数 |
|---|---|
| ✅ **起作用** | `AZAI_SEARCH=flat`（走 flat 路径的开关）、`AZAI_CKPT`、`AZAI_ITERS=256`、`AZAI_K=48`、`AZAI_FLAT_*`（BATCH/HORIZON/SHARE_PREFIX/ROLLOUTS/ROLLOUT_MODE/RANDOM_SIDE/PROB_MODE/DECAY_C/DECAY_K/ROUNDS/SEED） |
| ❌ **历史遗留**（flat 路径不消费，是旧 BundleMCTS / MC 菜单参数） | `AZAI_MODE=pos-only`、`AZAI_POSPIN`、`AZAI_DEPTH`、`AZAI_SAMPLE_MULT`、`AZAI_MC_*`、`AZAI_SKIP1`、`AZAI_TCLASS/TPOS/TEMP`、`AZAI_POSPRIOR` |

> 策略：**历史遗留参数保留不删**（防某些隐式依赖出问题），但在此明确标注「其实没用」，
> 避免以后有人误以为它们在 unified+flat 路径下起作用。

## 1. dump 配置（定稿）

| 项 | 值 | 说明 |
|---|---|---|
| `DUMP_CANDS` | `chosen` | 中选候选记完整树 |
| **候选清单** | **全部候选** 的 `bundle/classes/score/prior/n_visits` | 轻量，训「搜索 Q」+ 诊断 |
| **叶子值分布** | 全部候选的 64 个叶子值 `mean/std`（新增 dump 字段） | 诊断不确定性 + 更细 Q 分布 |
| `DUMP_EVERY` | `1` | **每决策都记**（难得采一次，记录全一点） |
| **动作路径采样** | 单独采 ~200 决策点（能放闪电/建塔/深局各一批）记完整动作路径 | 分析「搜索计划」（已实现为**从本次 dump 里抽**：`code/test_match/extract_action_paths.py --pick 200`；"另采 10 局 `DUMP_CANDS=all`" 作为备选 TODO，见实施文档 §4） |

空间预估：**实测外推 ~43 GB**（2026-11-13 采前核查，`docs/collect_v3_full_runner_20261113.md` §1.4：
每迭代 dump ≈ 410 B，取自真实中局 dump；`n_cand` 均值 12.5、每局 684 决策 ⇒ 每决策 0.33 MB、
每局 ~224 MB ⇒ 192 局 ~43 GB）+ 采样路径 ~几十 MB。D 盘剩 150 GB 够，但**不是**之前估的 2-6 GB
（那个数按"每决策一棵小树"估的，偏小 10 倍）。嫌大就 `DUMP_EVERY=2`（≈22 GB）/`=4`（≈11 GB）。

## 2. 数据清单（定稿）

### A. 对局数据
| # | 数据 | 格式 | 用途 |
|---|---|---|---|
| A1 | 引擎状态序列（可 replay） | `.replay.json` | 反事实差分、离线 rollout |
| A2 | board/stats/player | `.npz` | 训值网/类头/位置头 |
| A3 | 每决策 chosen 动作（bundle 含落点） | `.npz` action 字段 | 训 Q 网输入、行为分析 |
| A4 | value_target（终局血差+胜负） | `.npz` | 值网标签 |
| **A5** | **击杀数逐决策**（我方/敌方） | `.npz` 新字段 | K_KILL 诊断、训「击杀价值」 |

### B. 搜索数据
| # | 数据 | 说明 |
|---|---|---|
| B1 | 候选清单（bundle/class/score/prior） | 全部候选 |
| B2 | 每候选 n_visits + Q | 搜索 Q 当标签 |
| B3 | **叶子值分布**（64 值 mean/std） | 诊断不确定性 |
| B4 | 根状态摘要（coins/cd/塔/蚁/血/回合） | 局面分层 |
| B5 | 叶子细节（leaf_v/kills/builds/lightnings） | 叶子系数诊断 |
| B6 | 阶段 1 bandit 读数（Q[c]/N[c]） | 「能放没放」瓶颈 |
| **B7** | 中选候选完整树（nodes/edges/leaves） | 树结构分析 |
| **B8** | **采样批动作路径**（~200 决策点） | 分析搜索计划 |

### C. 反事实差分（离线算）
- 靠 A1（replay）+ A3（动作）离线做 `Δ(s,a)`；不随收集存（或采样批当场算一份）。

### D. 训练标签
- D1 类标签、D2 位置标签、D3 Q 标签（搜索 Q + 反事实差分两套）。

## 3. 新增 dump 字段（实现改动）

- `cands[].leaf_mean` / `cands[].leaf_std`：该候选 64 个叶子值的均值/标准差；
- `A5` 击杀数：采集器在每决策算 `_kills_between` 前后状态的敌蚁消失数（我方/敌方各一列）。

## 4. 后续训练目标（这次采集直接解锁的两个网络）

1. **反事实差分 Q 网（含落点）**：`Q(s, 动作含落点) ≈ Δ = rollout(做a) − rollout(HOLD)`
   —— 让网络自己学「动作+落点的因果贡献」（闪电 +4.10、落点 +2.32），替代手写 K_KILL。
2. **搜索 Q 蒸馏网（AlphaZero 式）**：`π←N(s,a)、Q←n_visits 加权价值`
   —— 用 B2 的搜索 Q 蒸馏策略/价值，正规的 AlphaZero 迭代闭环，之前缺数据没做过。

（可选次级：击杀价值网 = K_KILL 学习版；经济/时机网 = 对准「能放没放 43.6%」的时机瓶颈。）
