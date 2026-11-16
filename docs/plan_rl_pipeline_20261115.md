# 计划：RL 管线（位置网重训 + Q 网辅助奖励 + 纯网络 PPO）

日期：2026-11-15（2026-11-15 修订 v2）
状态：**待开工**（先修 PPO 的 3 个训练侧 bug，不需要跑一局对弈）

## 0. 动机修正（v2 改了三处）

历史「PPO 判死刑」经复查**不能当先验**（细节见 `docs/ppo_pipeline_reuse_20261115.md`）：
① 唯一带数字的负读数出自「修 z-score 目标策略」的那个 commit，修完没重测；08-04 死刑**无可复算读数**；
② 找到 `ppo_train.py:707-743` 的 **B1 致命 bug**：old_logp 按第一次 shuffle 顺序拼、每 epoch 重建 loader 后按切片偏移取
⇒ `ratio = exp(logp_new(样本i) − logp_old(样本j))`，i≠j ⇒ **class 的 PPO 梯度从头到尾是噪声**；
③ 「10⁸–10⁹ 环境步」是把「**搜索决策**成本」当「环境步」的错位：**纯网络决策**（不用搜索）~300 决策/秒
⇒ 一天 ~10⁷ 决策，正好是 Atari PPO 的量级。

另按实测修正两条口径：
- **奖励有界**：`INIT_CAMP_HP=50`、基地只 `hp−=1` ⇒ 整局回报 ∈ [−50,+50] ⇒ **γ=1 + GAE(0.95) 安全，不需要 PopArt**
  （历史「血量差无界必须 PopArt」用的是亚军 sim 的尺度，不适用）；
- **critic 是命门**：Δhp 的动作分辨力极低（`qnet_delta_hp` 实测 R²(A)=+0.0001）⇒ advantage 几乎全靠 `V(s_{t+1})`
  ⇒ 值网质量比任何 reward 旋钮都重要。

## 0.1 两个「加项」必须分清（v2 新增，防再次混淆）

| | 加在哪 | 影响什么 | 已知事实 |
|---|---|---|---|
| **搜索叶子加项**（`K_KILL`/`lightning_k`/qmlp 的 `v += λΣQ`） | 搜索树的**叶子估值** | UCB 选哪个候选、怎么回传 | qmlp λ=0.5 崩（搜索里）；**λ 小时没崩**（0.05~0.3 全在 47~59%） |
| **PPO 辅助奖励** | 训练时的**奖励信号 `r_t`** | return / GAE / advantage | 老 PPO 历史上没正经做过；机制不同，**不能拿上一行的崩法外推** |

## 1. 三块

### 1.1 位置网重训（**先做**，独立于 PPO 也必做）
> **详细方案单独成文：`docs/plan_posnet_retrain_20261115.md`**（第 0 步「天花板探针」只读可立刻做；
> 标签主选「反事实 Δ 决策点内去均值」，并给出 192 局 dump 的 visit 蒸馏作为对照臂）。

- 现状：位置网只有闪电通道好（+0.738），建塔/升级/降级通道基本随机；
- 目标：对**每个动作类、每个合法位置**算 `rollout(动作)` 分数，重训位置网的非闪电通道
  （口径 = `collect_pos_rollout_teacher.py`，rollout 血差分当位置标签）；
- 产物：新位置网，供「PPO 直接决定位置」+「候选生成」；
- 注意：本计划**第一版 PPO 先冻结位置网**（位置不进 ratio），重训排在并行支线，不阻塞 PPO 冒烟。

### 1.2 Q 网当**辅助奖励**（aux reward，**不是** shaping；v2 改写）

- 用现成的搜索 Q 版：`checkpoints/qmlp_leaf_stats42_search.pt`（stats42+action24 → Q，25k 参数，41µs/前向）；
- 形式：`r'_t = r_t + λ · Q(s_t, a_t)`（**绝对 Q**，不做 `Q−Q(HOLD)`、不做 `Q−V`）；
- **为什么这不是「shaping 学歪」那条**：
  - **V 当势函数的 potential-based shaping（`F = γV(s') − V(s)`）是数学空操作**（GAE §4 等价性：Φ=V 时 advantage 完全不变）
    ⇒ **V 掺奖励不做**；
  - 而 `λ·Q(s,a)` 是**动作依赖**的，**不是**空操作：它的
    - **每决策共享的常数偏移会被 critic 吸收**（V 拟合带 F 的 return 时会学进 baseline），所以搜索里
      「HOLD 绝对分高压过一切」那种崩法，PPO 这边结构上被削弱；
    - **但动作之间的相对排序不会被吸收**：Q 网认为 HOLD > 建塔，λ 一大就会持续注入「选 HOLD 多赚 0.09λ」；
  - 与搜索的关键差别：PPO 里它对抗的是**真实 Δhp 回报**（真目标），搜索里对抗的是值网自己的叶子估值（也是估计）。
    ⇒ 它是「**有偏先验**」，会被真实奖励部分纠正，但会分掉一部分梯度。
- **量级（决定 λ，必须写死）**：Q 输出是**值网单位**（1.0 = 20HP）：
  - HOLD 偏移 +0.18 ≈ **3.6HP**；动作间差 std 0.0163 ≈ **0.33HP**；
  - 真实奖励 Δhp 多数步 0、偶尔 ±1HP ⇒ 要让「动作差」被听见需 λ~1（0.33×1≈1HP），
    但那时 HOLD 的 3.6HP 偏移也到量级 ⇒ **λ 从 0.05~0.2 起，逐档加，盯 HOLD% 与 aux 对 advantage 的贡献占比**；
- **已知偏置（必须盯）**：搜索 Q 继承了值网「HOLD(+0.18) > 建塔(+0.09)」的排序 ⇒ aux reward 会把「HOLD 优先」带进来。
  监控项：HOLD% 相对 B 臂的 Δ、建塔/拆塔是否被压。
- 可选后续：换**反事实差分 Δ 标签**（HOLD=0 天然归零、以终局 HP 为基准）重训同结构 Q 网，对比哪个 aux 更好。

### 1.3 纯网络 PPO（policy gradient，不用搜索）
- **动作 = 单动作**（类 × 位置，不做多动作组）：
  - 类 = 策略头 `class_logits` 采样（只在 `class_legal_mask` 里采）；
  - 位置 = 位置网 `action_map[类]` argmax/采样（只在 `make_position_masks` 里采）；
- 主奖励 = 逐决策 **Δhp**（本回合血差增量；有界 ⇒ γ=1）；
- critic = **解冻现役值网 `value_state` 热启，但必须换输出层**（现有是 `clip((hp_us−hp_opp)/20, ±1)`，**±20HP 外饱和**）；
  PPO 内部**不要** `AZAI_VALUE_TANH`；critic 标签用不 clip 的 HP；
- 性能：纯网络前向（三网 ~3-5ms/决策）⇒ 多进程 ~10⁷ 决策/天。

## 2. 关键设计决策

1. **主奖励**：逐回合 Δhp（稠密、和值网标签同源），γ=1；不额外加手写 shaping（击杀/闪电等）。
2. **动作掩码**：类用 `class_legal_mask`、位置用 `make_position_masks`（两者都要进 logπ，**B2/B3 要修**：mask 不进 logπ、非法采样仍计 logπ）。
3. **位置通道第一版不进 ratio**（位置网冻结）⇒ 把「每因子独立 ratio + 独立 clip」单独立档，别和 class 混。
4. **防共同适应**：PPO 自对弈会「loss 降、真强度不涨」⇒ 外部 anchor：`rule_v4` 对手池 + 每 N 轮 vs 历史快照 arena。
5. **进程数纪律**：老管线评估时峰值 = workers + min(workers,8) = 20 ⇒ **超仓库 16 进程纪律**，要降到 workers≤10 或分两次评估。

## 3. 顺序（v2 重排）

| 步 | 内容 | 判据 / 备注 |
|---|---|---|
| 1 | **修 B1/B2/B3**（old_logp 错位、mask 不进 logπ、非法采样计 logπ） | 纯训练侧，**不需要跑一局对弈**；写完做单测（对数一致性：同 batch 同 seq ⇒ ratio=1） |
| 2 | **rollout 长在 `az_selfplay.collect_game` 上**（native C++ 引擎 + 三网 + mp.Pool；逐决策已记 class_mask/position_mask/hp_us/hp_opp） | 替换老 worker（老 worker 用官方 Python 引擎 + 3 头单网写死） |
| 3 | class 网 + 独立 value 网（换输出层热启）、位置网冻结 | 离线可训 |
| 4 | **离线闸门**：`clip_frac<0.2`、`approx_kl<0.02`、值网 MSE 下降、**训练/评估 decoder 一致率=100%** | 不过闸门不许上对局 |
| 5 | LB + rule_v4 arena（对外锚） | 主判据：vs rule_v4 胜率 + Δhp，不是自对弈 loss |
| ∥ | **位置网重训**（rollout 目标） | 独立支线，可与 1-5 并行，完成后解冻位置网再立档 |

## 4. 参考
- **老 PPO 复用评估**（必读）：`docs/ppo_pipeline_reuse_20261115.md`（可复用 8 / 要改 6 / 要重写 5 + B1~B9 bug 全带行号）；
- 老 PPO：`code/my_ai/ppo_train.py`、`docs/ppo_experiment_plan.md`、`docs/ppo_position_optimization.md`、`docs/ppo_position_true_optimization.md`；
- 位置网重训：`code/my_ai/az_intent/collect_pos_rollout_teacher.py`；
- 搜索 Q 蒸馏（aux reward 的 Q 网来源）：`docs/search_q_distill_20261114.md`、`docs/qmlp_leaf_stats42_20261115.md`、`docs/qmlp_leaf_ab_mechanism_20261115.md`；
- RL 适配评估：`docs/12游戏RL适配性评估.md`、`docs/rl_survey/h_actor_critic_family.md`、`docs/alphazero_auto_iteration_design_20261107.md`（对照：搜索+蒸馏闭环）。
