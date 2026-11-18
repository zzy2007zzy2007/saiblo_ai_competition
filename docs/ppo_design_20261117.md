# PPO 训练管线设计（v3，2026-11-17）

状态：**待开工**（M0 = 修 B1/B2/B3 + 单测，不需要跑一局对弈）
替代：`docs/plan_rl_pipeline_20261115.md`（v2，94 行，偏粗略；本文是它的细化 + 三处口径修正）
必读背景：`docs/ppo_pipeline_reuse_20261115.md`（老管线复用评估，B1~B9 全带行号）

---

## 0. 一句话

**用纯网络（不用搜索）跑完自对弈 → 只对「动作类」做 PPO，位置由**确定规则**给出（不进 ratio） → critic 是命门（必须换掉 ±20HP 饱和的输出层） → 一切以「vs rule_v4 的胜率」为判据，不看训练 loss。**

---

## 1. 已确认的事实（这些是设计的硬约束，不是待验证的假设）

### 1.1 引擎是确定性的，且没有"环境噪声"可平均

- 单条 48-bit LCG `rng_state`，440 回合约 **5344 次抽签**（12.2/回合），其中 **85-89% 是"每蚁每回合"的移动 softmax 抽样**；
- `clone` 连 `rng_state` 一起复制 ⇒ **同起点 + 同动作 ⇒ 同一条流 ⇒ 逐位相同**（所以"闲置样本 1/16/64 分数一样"）；
- `docs/engine_rng_survey.md:441-443`：`set_rng_state` ❌ 不能用于数据采集/自对弈采样，✅ 只能用于搜索内部打分。
  ⇒ **PPO 的 rollout 一律不碰 `set_rng_state`**（自对弈采样属于 ❌）。

### 1.2 奖励有界 ⇒ **γ=1 安全**

`INIT_CAMP_HP=50`，基地只 `hp -= 1`（`game.cpp:1704/1709`）⇒ 血量差 ∈ **[−50,+50]**。
逐决策优势回报**望远镜求和**：`Σ_t Δ(hp_opp−hp_us) = (终局差 − 当前差)` ⇒ 回报有界、**不需要 PopArt / reward scaling**。
历史"血量差无界必须 PopArt"用的是亚军 sim 的尺度，不适用。

### 1.3 **critic 是唯一命门**（这是本设计最重要的一条）

- `qnet_delta_hp` 实测：**Δhp 对动作的分辨力 R² = +0.0001**（`docs/alphazero_auto_iteration_design_20261107.md`）
  ⇒ 真实奖励 `r_t` 大多数步是 **0**，advantage 几乎全部来自 **`V(s_{t+1}) − V(s_t)`**；
- **【2026-11-17 更正，用户查证】不是"tanh 饱和"，而是"训练标签被 clip"**：
  - tanh **不在权重里**，它是推理包装层的开关（`az_selfplay.py:183/219`、`train.py:59`、`eval.py --no-value-tanh`）⇒ 去掉 tanh 头能输出任意值；
  - **但所有训练标签都是 `clip(diff / HP_SCALE, ±1)`、`HP_SCALE=20.0`**
    （`az_selfplay.py:732`、`mcts.py:46`、`bundle_mcts.py:545`、`mc_class.py:74`、`train_value_net.py:13`）
    ⇒ **网络从来只被要求预测 ±20 HP 以内**，其尺度标定就是 [−1,1] ↔ [−20,+20]；
  - 真实终局差可达 **±50**（50:0 横扫）⇒ 去掉 tanh 只是**外推**，不是"能表示了"。
  - ⇒ **正解：换头 + 用不 clip 的 HP 标签重训**（目标尺度 ±50，或预测 `diff/50`）；只去掉 tanh **不够**；
- ⇒ **设计上把"值网质量"当第一优先级**：换头热启、不 clip、Huber 损失、盯 explained variance。

### 1.4 位置**不进 PPO**（本轮实测结论，见 `docs/plan_posnet_retrain_20261115.md` §6.5）

| 位置策略 | 单决策成本 | 只建塔/只闪电的真对局表现 |
|---|---|---|
| **规则**（`STRATEGIC_BUILD_ORDER` / 半径 3 内敌蚁最多） | **0.02 ms** | 建塔 **77.3%** / 闪电（基线，被现算打到 25%） |
| **训出来的网**（E3 / posnet_A） | 1-2 ms | 建塔 **41.0%** / 闪电 **32.8%** |
| **决策时现算 Δhp**（单流 CRN，H=32） | 135-169 ms | 建塔 **83.6%** / 闪电 **75.0%** |

⇒ ① **网在两个目的上都被包办**：比规则慢、比规则差；② 单流 Δhp **依赖 `rng_state`，是状态隐变量的函数**
⇒ **状态→位置 的网络在原理上学不到它**（能学的只有跨流期望，而那恰好是无用的那部分）。

**本设计的取舍**：v3 位置用**确定性规则**（最便宜、比网好），**位置不进 ratio、不产生梯度**；
在 `docs/ppo_design` 的 v4 才考虑把位置换成现算（成本约 +5.5 s/局，见 §6.4）。

### 1.5 老管线必须修的三个 bug（其余是"要改"或"要重写"）

| # | 症状 | 位置 |
|---|---|---|
| **B1（致命）** | `old_logp` 按第一次 shuffle 顺序拼、每 epoch 重建 loader 后按切片偏移取 ⇒ `ratio = exp(logp_new(i) − logp_old(j))`，i≠j ⇒ **class 的 PPO 梯度从头到尾是噪声** | `ppo_train.py:707-743` |
| **B2（重）** | class mask **不进 logπ** ⇒ 非法类也参与归一化 | `ppo_train.py` logπ 通路 |
| **B3（重）** | "采样了但没执行"的样本仍计入 logπ | 同上 |

⇒ **"老 PPO 判死刑"这条历史结论因此不成立**（唯一带数字的负读数出自"修 z-score 目标策略"那个 commit，修完没重测）。

---

## 2. 关键设计决策一览

| # | 决策 | 选择 | 理由 | 备选 |
|---|---|---|---|---|
| D1 | 决策是否用搜索 | **不用**（纯网络前向） | 搜索 0.15-2.7 s/决策，PPO 需要 10⁶-10⁷ 决策；纯网络 ~1-3 ms | 搜索当教师蒸馏（历史已证明"离线像、实战不像"） |
| D2 | 每回合动作数 | **单动作**（1 个 op） | ratio 干净；多 op 组会让 logπ/ratio 变成"多因子"，老管线的 W3 包袱主要来自这里 | 多 op bundle（v4 再说） |
| D3 | 位置由谁定 | **确定性规则**（§3.3） | §1.4；且**位置不进 ratio** ⇒ 策略只有 24 个离散类 | 现算（+5.5 s/局）；网（更差） |
| D4 | 策略参数 | **类头全新训练**（`class_state` 骨干热启、`class_head` 重置） | 类头历史 `recall@1 59.7%`、建塔类 @1 = 0%、跨局面 logit std 恒定 ⇒ 坏的是**头**不是骨干 | 全解冻（历史证明塌缩） |
| D5 | critic | **默认不要 critic**：`A_t = G_t − b(s_t)`，基线 **`b(s) ≡ 0`**（零参数）。可选弱基线 `stats42+round → 64 → 1`（§5.3.2） | **实测**：冻结骨干换头 0.096-0.102 < 43 维线性 0.139；任何 critic 只削 ≤7% 标准差 | 热启 `value_state` 换头（**已否决**） |
| D6 | 奖励 | 逐回合 `Δ(hp_opp − hp_us)`；**无手写 shaping** | 与值网标签同源、有界、望远镜求和 | aux reward（§5.4，默认关） |
| D7 | γ / λ | **γ=1，λ=1.00（纯 MC）为主候选**；只有当启用弱基线时才扫 λ∈{0.99,1.00} | §1.2 + **§5.3.2 实测**（任何 critic 的增益 ≤7% 标准差 ⇒ 不值得为它引入 bootstrap 偏置） | λ=0.90-0.95（依赖 V，已被实测否定） |
| D8 | 对手 | **自对弈 + 20% vs rule_v4 + 10% vs 历史快照** | 防共同适应（§9） | 纯自对弈（历史证明"loss 降、真强度不涨"） |
| D9 | 判据 | **vs rule_v4 胜率**（64+ 局 paired）+ Δhp | 不看训练 loss；§8 | LB 6 局挑战（B8：标准误 ±0.2，等于抛硬币） |

---

## 3. 动作空间

### 3.1 类的定义
24 维，与现役 `make_class_mask` 一致（0-16 建塔类/塔型升级、17-20 超武、21-22 基地升级、23 = HOLD）。

### 3.2 采样与 logπ（B2 的正解）

```
logits = policy_head(enc)                     # (24,)
legal  = class_mask                            # bool (24,)，rollout 时存下来
logits = logits.masked_fill(~legal, -inf)      # ← B2：mask 必须在 softmax 之前
logp   = log_softmax(logits)[c]                # 标量
```
- **采样**：`c ~ Categorical(log_softmax(logits))` ⇒ **结构上不可能采到非法类**（B3 的正解）；
- **不允许多 op**：每回合只发 1 个 op（D2）；
- HOLD 就是 `c=23`（`legal[23]` 恒真）。

### 3.3 位置的**确定性规则**（不进 ratio）

| 类 | 落点规则 | 依据 |
|---|---|---|
| **0 建塔** | `STRATEGIC_BUILD_ORDER[player]` 里**第一个**未占用且 `can_apply` 通过的格（退化到 `HIGHLAND_CELLS`） | 建塔真对局 **77.3%** vs 现役（`docs/build_landing_ab_20261117.md`） |
| **17 闪电** | **半径 3 内敌蚁最多**的合法格（并列按 `(x,y)` 字典序） | 隔离基线；注意现算更强（75%），v4 再换 |
| 其它（升级/降级/基地升级） | 沿用 `make_position_masks` 的第一个合法位置（升级类的位置是 `tower_id`，不是格） | 位置对这些类语义不同 |

**关键性质**：位置是 `(state, class)` 的**确定性函数** ⇒ 给定类，动作唯一确定 ⇒
**logπ 只需对类归一化**，PPO 的 ratio 也只需对类算。这是让 PPO 在这个游戏里可行的核心简化。

### 3.4 与部署搜索的差异（必须写进 eventual 对比文档）
- 部署搜索用**多 op bundle**、且位置由 `s1hp`/posnet 决定；
- 本管线是**单动作 + 规则位置** ⇒ 两者**不是同一个策略类**。所以"PPO 打赢搜索"要用**同协议**（都是纯网络、或都是搜索）比较，别混。

---

## 4. 网络与参数共享

> ⚠️ **2026-11-17 实测后改写**（`docs/ppo_critic_r2_probe_20261117.md`）：本节原来的"热启 board 编码器 + 换头当 critic"**已否决**。
> 实测：冻结 posnet 骨干 + 换头的 `R²_residual` 只有 **0.096~0.102**，**打不过 `stats42+round` 的线性 0.139 / 小 MLP 0.142**；
> 且 critic 只在中盘（round 100-300）有用。⇒ **默认不要 board-critic**（见 §5.3.2）。

```
obs(board 28×19×19, stats 42)
   ├─ class_state  (热启，冻结)  → class_head (新初始化, 24)      → π(a|s)
   ├─ [默认无 value 头]          → A_t = G_t − b(s_t)，基线 b(s) ≡ 0（零参数）
   └─ pos_state    (不用；位置走规则)
```
- **热启**：只热启 `class_state`（从 `checkpoints/posnet_A_k5_m32.pt`）；
- **重置**：`class_head`（24 维）—— 类头历史是坏的（`recall@1 59.7%`、建塔类 @1 = 0%、跨局面 logit std 恒定）；
- **critic**：默认**不训练**（纯 MC + V0 基线）。可选弱基线 = `stats42(+round) → 64 → 1`
  （25k 参数、µs、**绝对标签 `D/20` 不 clip**）—— 实测 `R²_residual` 0.14、只削 **7%** 标准差，
  **收益很小，仅当 M2 发现方差过大时再加**；
- **lr**：head 3e-4；backbone 若解冻用 1e-4（历史解冻配方）；**第一版冻结 backbone**（D4）；
- **BN**：rollout 用 `model.eval()`（B6：训练/推理 BN 统计不一致会毁掉 ratio）。

**参数量**：`class_head` 24×(128+1) ≈ 3.1k ⇒ 过拟合风险极低。

---

## 5. 奖励、回报、advantage

### 5.1 逐决策奖励（望远镜求和）

对玩家 p 的第 t 个决策，取它到**下一个决策**之间的血量差增量：
```
diff(t) = hp_opp(t) − hp_us(t)          # 玩家 p 视角
r_t     = diff(t+1) − diff(t)
```
⇒ `Σ_{t=0..T} r_t = diff(T) − diff(0) = (终局差 − 起始差)`，**有界 ±50**（起始差 0 ⇒ ±50）。
- 多数步 `r_t = 0`（这正是不靠 reward 的原因，见 §1.3）；
- **终局**：`T` 处的 `r_T` 就是最后一步的血量变化；`done=True` 时 `V(s_T)=0`（不 bootstrap）；
- **不额外加**击杀/闪电/金币 shaping（§5.4 才讨论 aux）。

### 5.2 回报与 GAE（按玩家分别算）
```
if done:  G_T = 0 ; delta_T = r_T  - V(s_T)
else:     G_T = V(s_T) ; delta_T = r_T + γ G_T − V(s_T)
delta_t = r_t + γ V(s_{t+1}) − V(s_t)
A_t     = delta_t + γλ delta_{t+1} + (γλ)² delta_{t+2} + ...
G_t(return) = A_t + V(s_t)
γ = 1.0, λ = 0.95
```
- **每个玩家一条独立轨迹**（座位 0 / 1 分开算 GAE，因为它们交替决策，混算会串味）；
- **advantage 归一化**：整个 batch 一起做 `(A − mean)/std`（**不要**按玩家分开，会改变两座的相对权重）。

### 5.3 critic 损失
```
v_pred = value_head(enc)               # 线性，∈ (−∞,∞)，不 clip
loss_v = Huber(v_pred / 50, G_t / 50, delta=0.04)   # 在 ±50 归一化尺度上算，delta≈2HP
```
- **禁止** `AZAI_VALUE_TANH`；**禁止** `clip(±20)`；
- **必须换头 + 在未 clip 的 HP 标签上重训**（见 §1.3 更正：只去掉 tanh 是外推，不够）；
- 监控 `explained_var`（B7：老管线这一列恒为 0.0，必须真算），**并且必须同时看下面这条**。

### 5.3.1 **λ 是一等超参 + R²_residual 闸门（2026-11-17 新增，用户提出）**

**动机**：`A_t = r + γV(s') − V(s)` 是 **TD(0)（λ=0）**，对 V 的误差最敏感；`λ=1` 退化成 `G_t − V(s)`（V 只当**基线**，偏置消失、只剩方差）。
用户对 V 精度的怀疑成立（本项目 V 的历史战绩很差：价值头重训 ×6 全轴关闭）。

**措施**：
1. **λ 预注册扫描**：λ ∈ {0.90, 0.95, 0.99, 1.00}，每档在 M2 规模各跑一次，报 `R²_residual` 与 vs-rule_v4 胜率；
2. **加"平凡基线"对照臂**：**在回报空间里 `b(s) ≡ 0`**（语义 = "比分不会变" ⇒ 未来收益为 0；注意这是 **G 口径**，
   等价于 **D 口径**的 `D̂(s) = d(s)`，别把 `d(s)` 直接写进 G 口径的公式）。若学出来的 V 打不过它，
   ⇒ **不该用 bootstrap**，直接 `A_t = G_t − b(s_t)`（纯 MC + 零基线）；
3. **闸门：`R²_residual`**（这是本节的关键）：
   ```
   R²_total    = 1 − Var(G − V) / Var(G)          # ⚠️ 会被“V≈当前比分”抬高到 0.9+，会骗人
   R²_residual = 1 − Var(G − V) / Var(G − V0)     # ← 真闸门：V 比“当前比分”多学到了什么
   ```
   - 血量差**几乎是鞅**（当前差就是终局差的最好预测）⇒ `R²_total` 天然很高，**必须看 residual**；
   - `R²_residual ≈ 0` ⇒ V 没有任何超出"当前比分"的信息 ⇒ actor-critic 的 advantage 基本是噪声；
   - 预注册阈值：**`R²_residual > 0.10`** 才算 critic 可用（不达标就走措施 2 的 MC 路线）。

**⚠️ 2026-11-17 夜：这条闸门已经**实测**了（`docs/ppo_critic_r2_probe_20261117.md`，192 局现成 dump、
留出 64 局 / 43,548 行）。三条要改的**结论**：**

1. **`R²_total` 并没有被抬到 0.9+**：实测 `V0`（当前差）的 `R²_total` 只有 **0.327**
   （`Var(G)/Var(D_true)=0.673`）⇒ 上面"血量差几乎是鞅"这句话**在本决策分布下不成立**
   （一半以上的决策发生在比分还没拉开时，而终局差可到 ±50）。闸门本身仍然正确，但**读法要换**：
   `R²_residual` = **用 V 当基线时 MC advantage 的方差削减比例**（0.07 ⇒ 标准差只削 3.6%）。
2. **闸门未通过**：现役值网 `R²_residual` = **0.070**（`20·tanh(raw)`）/ **0.086**（去 tanh）；
   任务书指定的"冻结骨干换最后一层 + 残差标签 `G/50`"重训 = **0.054**（更差！）；
   只有改成**未 clip 的绝对标签** `D_true/20`（0.102）或解冻骨干（0.111）才到 0.10 附近，CI 下界都 ≤0.03。
   ⇒ **按预注册纪律默认走 `A_t = G_t − V0(s_t)`。**
3. **两处做法要改**：
   - §5.3 的标签 `G_t/50`（残差）**不如** `D_true/50`（未 clip 的**绝对**终局差）：0.054 vs 0.102，
     且残差目标的 train/val gap 是 0.147→0.054（记的是"这一局会怎样"，不迁移）；
   - §4 的"`value_state` 骨干热启 + 换头"**打不过 43 维线性模型**（0.10 vs 0.139）：冻结的 posnet 骨干
     （GAP 池化的 64 维）为位置先验而训，信息被压掉了。要做 critic 就做 `stats42(+round)→64→1` 的小网。

### 5.4 aux reward（默认**关闭**，只留接口）
- `r'_t = r_t + λ·Q(s_t,a_t)`，Q 来自 `checkpoints/qmlp_leaf_stats42_search.pt`（stats42+action24→Q，25k 参数，41 µs）；
- **必须知道它的偏置**：搜索 Q 继承了值网「HOLD(+0.18) > 建塔(+0.09)」的排序（值网单位，1.0=20HP）；
- 量级：HOLD 偏移 ≈ 3.6 HP、动作间差 std ≈ 0.33 HP ⇒ **λ 从 0.05 起，逐档加到 0.2**；
- **监控**：HOLD% 相对对照臂的偏移、建塔/拆塔频次、aux 对 advantage 的贡献占比；
- **不做** V-shaping（`F = γV(s')−V(s)` 在 GAE 下是数学空操作）。

---

## 6. Rollout 采集

### 6.1 复用与改造
- **复用**：`code/my_ai/az_intent/az_selfplay.py` 的引擎装配（`make_initial_state` / `load_three_models` /
  `make_three_net_fn`）、逐决策字段快照（`class_mask` / `position_mask` / `hp_us` / `hp_opp` / `coins` / `towers` / `ants` / …）、
  多进程骨架 `collect_games_parallel`（`:1057`）；
- **新写**：`collect_game_policy(policy_fn, seed, ...)` —— **不走 `mcts`**，每决策：
  ```
  obs   = feat.encode(state, player)
  logits = policy(obs) ; mask 见 §3.2
  c     = sample(logits)
  pos   = rule_position(state, player, c)      # §3.3
  legal = can_apply(op)  # dry-run 断言；失败 ⇒ 记 fallback=HOLD 并计数（不应发生）
  record(board, stats, player, class_mask, c, logp_old, V, r_prev, done)
  apply(op) ; 回合末 advance_round()
  ```
- **纯网络** ⇒ 每决策 ~1-3 ms；**不需要 `mcts`，也就不需要 `iters/depth`**。

### 6.2 每个样本必须存的最小字段（B1/B2 的正解）

| 字段 | 用途 | 备注 |
|---|---|---|
| `board`, `stats`, `player` | 重算 logits/V | 与现役同口径 |
| `class_mask` | 重算时**复用**（而非重新派生） | 也可重算，但要与 rollout 时逐位相同 |
| `c` | 被采样并**实际执行**的类 | B3：没执行的不进样本 |
| **`logp_old`** | **B1 的正解：作为一列存下来** | **绝不**在训练时按顺序重建 |
| `V_old` | GAE 的 `V(s_t)` | 与更新时的 V 分开（可选，用于诊断） |
| `r`, `done`, `seat`, `round` | GAE / 分组 | `seat` 用于分轨迹 |

### 6.3 并行与进程纪律
- **每个 worker 只产 rollout，不训练**；训练在主进程（GPU）；
- **总进程 ≤ 16**（仓库铁律；历史 24 并发游戏出过 DPC_WATCHDOG 蓝屏）⇒
  `workers + 训练进程 ≤ 8`（留余量）；评估要单独跑，别与训练叠加；
- 老管线"评估峰值 = workers + min(workers,8)"= 20（B9）⇒ **本次必须显式限制**。

### 6.4 成本（决定能不能跑到 10⁶-10⁷ 决策）

| 配置 | 每局决策数 | 每局耗时（估） | 8 workers ⇒ 决策/秒 |
|---|---|---|---|
| 纯网络 + 规则位置 | ~300 | ~1 s | ~2400 |
| 纯网络 + 现算位置（v4） | ~300 | ~7 s（+5.5 s 位置） | ~340 |

⇒ 纯网络 + 规则 ≈ **2×10⁸ 决策/天**（理论上限，实际受 I/O 与主进程训练拖累，按 **1-3×10⁷/天** 预期）；
若位置换现算 ⇒ 掉到 ~3×10⁶/天，仍够跑，但迭代慢 7×。**这就是 v3 先用规则的量化理由。**

---

## 7. PPO 更新

### 7.1 一个 epoch 的正确写法（B1 的正解）

```python
# 一次 rollout 后，样本表是冻结的（numpy/torch tensor 列）。随机置换只在“取 minibatch”时发生一次：
idx_all = perm(n)                       # 每个 epoch 开始时打乱一次
for mb in chunks(idx_all, MINIBATCH):
    logits = policy(replay(mb))          # 用 **mb 里那些下标** 的状态重算
    logp_new = log_softmax(mask(logits))[c[mb]]
    ratio = exp(logp_new - logp_old[mb]) # ← 同一下标 ⇒ epoch 0 时必然 =1
    ...
```
**单测（M0 必过）**：
1. 不 step 优化器，同 batch 跑一个 epoch ⇒ `max|ratio − 1| < 1e-6`；
2. 手动构造"order 打乱两遍"，比较 `logp_old[idx]` 与重算的 `logp` ⇒ 逐位相同；
3. 用 `class_mask` 屏蔽的类，logπ 必须是 `-inf`（检查 24 维里非法的都是 `-inf`）。

### 7.2 损失与超参

```python
# b ≡ 0（默认无 critic）⇒ A = G（未中心化的 MC 回报）
A = G
# 归一化：**不是**为了"满足零均值"（常数不影响梯度期望，见 §7.2.1），
# 而是①去掉共模噪声 ②统一尺度
A = (A - A.mean()) / (A.std() + 1e-8)

ratio = exp(logp_new - logp_old[mb])
l_pi  = -min(ratio*A[mb], clip(ratio, 1-EPS, 1+EPS)*A[mb])   # EPS = 0.2
ent   = entropy(log_softmax(masked_logits))
loss  = l_pi - ENT_COEF*ent          # 默认**无** value 损失项（v3 不训 critic）
```

### 7.2.1 为什么归一化（以及它不是正确性要求）

- **政策梯度不要求 advantage 零均值**：`E[∇log π] = 0` ⇒ 加/减任意常数**不改变梯度期望**，只是方差问题；
- **归一化真正解决两件事**：
  1. **去共模**：若整局领先，所有 `G ≈ +3`，则 `∇logπ·G ≈ 3·∇logπ`——期望为 0 但**方差很大**，
     把"动作之间的差异"淹掉；减去均值能去掉这块的主体；
  2. **统一尺度**：`G` 的量纲是 HP，一局可能 +50（横扫）也可能 +2（险胜）⇒ 同 lr 下等效步长差 25 倍；
  3. 除 std 相当于给 lr 做自适应。
- **代价/收益**：训练一个好的基线只能把 advantage 标准差降 **7%**（实测 43 维基线 `R²_residual=0.139`；
  现役值网只有 0.070）⇒ **不值得为此训 critic**（§5.3.2），但 batch 归一化是免费的。

### 7.2.2 **座位平衡检查（必做）**：血量差是**反对称**的

```
D_p0 = hp1 − hp0 ;  D_p1 = −D_p0          # 恒反对称
G_p0(t) = D_p0 − d_p0(t) ;  G_p1(t) = −G_p0(t)   # 同一时刻精确互为相反数
```
⇒ 只要 batch **同时含两个座位**，`mean(G) ≈ 0` 就自动成立；
**"后手优势"不会让后手的 A 系统性偏高**——它表现为 `E[D_p1] > 0` 与 `E[D_p0] < 0`，是同一件事的两面。

**⚠️ 2026-11-17 修正（用户指出，我上一版写错了）**：
"某座位平均占优"这一块**不是信号**，而是**纯状态级偏移**。
`A(s,a) = Q(s,a) − V(s)`，`V(s)` 里就含"这个局面本来占不占优"；而 advantage 的用途是**在同一状态内比较动作**，
状态级偏移对"哪个动作更好"**零贡献** ⇒ **减掉它正是基线该做的事**，不是"抹掉有用信息"。

| 归一化口径 | 无偏？ | 方差 | 结论 |
|---|---|---|---|
| 不减（`b≡0` 且不归一化） | ✅ | 最大 | 可用但不推荐 |
| **减全局均值/标准差**（现方案） | ✅ | 中 | ✅ 采用 |
| **按座位减均值/标准差** | ✅ | **更小**（多减掉座位那一块） | ✅ **也可，且更省方差；两者都报、按稳定性选** |
| **按决策点内部归一化** | ❌ **禁止** | — | 会抹平"决策内动作差异"，而 advantage 的全部信息正在这里 |

（我们是单动作 PPO，每决策只有 1 个样本 ⇒ "按决策点内部归一化"自然不触发；**若将来改成"每决策多候选"则立刻会踩**。）

**座位信息不是靠 advantage 传的**：座位已在观测里（board/stats 是玩家相对编码），
策略从"跨状态的梯度差异"里学座位条件行为。

**必须记录/断言的诊断**（在归一化**之前**统计）：
- `A_mean_seat0`、`A_mean_seat1`：两者应**符号相反**——这是**核对 `diff` 的符号约定有没有写反**的手段
  （不是"保护信号"）；若同号 ⇒ 立刻停（那个 critic 探针就抓到过我一次符号错误）；
- `|n_seat0 − n_seat1| / n_total < 5%`（自对弈/paired-sides 天然满足；不满足说明样本丢失或截断偏斜）；
- `A_std_seat0 / A_std_seat1`（远离 1 说明两侧决策杠杆差异大，值得记录）。

| 超参 | 初值 | 说明 |
|---|---|---|
| `lr_head` | 3e-4 | Adam，betas (0.9, 0.95)——**弱信号 + 小模型，β2 用 0.95 而非 0.999**（项目 β2 审计） |
| `lr_backbone` | 1e-4（第一版冻结） | 解冻时用更小 |
| `clip_eps` | 0.2 | |
| `epochs` | 4 | |
| `minibatch` | 2048 决策 | |
| `ENT_COEF` | 0.01 | 盯熵不塌（<0.3 nats 视为报警） |
| `VAL_COEF` | 0.5 | |
| `max_grad_norm` | 0.5 | |
| `games/iter` | 64（≈19k 决策） | 先小后大 |
| `γ / λ` | 1.0 / 0.95 | §5.2 |

### 7.3 闸门（离线，不过不许上对局）

| 指标 | 阈值 | 说明 |
|---|---|---|
| `clip_frac` | < 0.2 | 超了说明 lr 大 / batch 小（B7：老管线没记录这条） |
| `approx_kl` | < 0.02 | |
| `ratio` 分位 | p99 < 3.0 | 若爆掉 ⇒ 检查 B1 是否真修好 |
| `explained_var` | **仅当启用基线时**：> 0.3 且趋势不降 | 默认无 critic（§5.3.1 实测闸门未过）⇒ 这条只在加了 `stats42` 基线后适用 |
| **`R²_residual`** | **仅当启用基线时**：> 0.10 | **§5.3.1 已实测：现役值网 0.070、最佳配方 0.102（CI 下界 ≤0.03）⇒ 默认不用 critic** |
| `entropy` | > 0.3 nats 且不单调塌 | |
| **class 分布** | HOLD% 不得 > 基线 +10pp | 防"退化成 HOLD" |
| **decoder 一致率** | = 100% | 训练/评估 decoder 必须同一开关（B5） |
| `ratio` @epoch0 | = 1.0 ± 1e-6 | M0 单测 |

---

## 8. 评估（唯一算数的判据）

| 层 | 内容 | 样本量 | 判据 |
|---|---|---|---|
| ① 冒烟 | 纯网络 vs 现役搜索（同座位配对） | **16 局** | 不崩、无非法、决策耗时正常 |
| ② 外部锚 | **vs `rule_v4`**（亚军 AI） | **≥64 局 paired** | **主判据**；基线 = 现役搜索的 **75%** |
| ③ 自身锚 | vs 历史快照池（每 10 iter 存一个） | 32 局 | 防"越练越弱" |
| ④ LB | 官方排行榜 | — | 只作发布前确认（B8：**不要**用 6 局挑战当判据） |

**报告格式必须带**：胜率 + Wilson 95%CI、Δhp 配对（按 seed）、座位分层、以及"**决策级统计**"（HOLD% / 建塔率 / 闪电·局 / 拆塔率）。

---

## 9. 防共同适应（自对弈最典型的失败模式）

- **对手池** = { `rule_v4`（20%）、历史快照 2-3 个（10%）、当前策略（70%） }；
- **评估与训练分离**：评估局**不进**训练 buffer；
- **快照选择**：按 **② vs rule_v4** 选 ckpt，**不按**训练 return 或自对弈胜率；
- **早停信号**：若"自对弈胜率 ↑ 但 vs rule_v4 ↓"连续两个评估点 ⇒ 停训并回滚（这是"共同适应"的标准形状）。

---

## 10. 工程与运维

### 10.1 日志（每次迭代一行 JSONL；字段固定，便于事后分析）
```
iter, decisions, games, seat0_games,
r_sum_per_game, G_mean, G_std,
v_pred_mean, v_pred_std, explained_var,
adv_mean, adv_std,
ratio_p50, ratio_p99, clip_frac, approx_kl,
entropy, class_hist(24), hold_pct, build_per_game, lightning_per_game, demolish_per_game,
loss_pi, loss_v, grad_norm, lr,
wall_train_s, wall_rollout_s, decisions_per_s
```

### 10.2 ckpt 与复现
- 每 `N=10` iter 存 `training_history/ppo_v3/iter{XXXX}.pt`（**不入库**，gitignore）；
- 只把"选中的 ckpt"拷进 `checkpoints/` 并在 `docs/checkpoints.md` 登记（含 sha256）；
- 每次实验走 `bash code/run_logged.sh ppo_v3_<tag> <cmd>`，跑完补 `docs/experiment_log.md` 的 result。

### 10.3 进程纪律
- `workers ≤ 8`；训练主进程 1；**评估单独跑**（不许与训练叠加）；
- 启动前数进程（本项目已有多次超 16 导致蓝屏的历史）。

---

## 11. 风险清单与止损

| # | 风险 | 症状 | 止损 |
|---|---|---|---|
| R1 | **critic 太差**，advantage 全是噪声 | `explained_var` < 0.1 且不涨；class 分布随机游走 | 换 critic 输出层/加容量/用不同标签（如 16 回合后的 HP）先单独把 V 训好再上 PPO |
| R2 | **HOLD 坍缩**（策略学成"不动最安全"） | HOLD% > 基线+10pp，建塔/闪电趋 0 | 加熵、调 reward（如对"能放不放"轻微惩罚）、检查 mask 是否把好动作屏蔽了 |
| R3 | **共同适应** | 自对弈胜率↑但 vs rule_v4 ↓ | §9 早停 + 回滚 |
| R4 | **位置协议不一致** | 训练用规则、部署用现算 ⇒ 分布偏移 | v3 两边都用规则；换现算时**同时**换训练与部署 |
| R5 | **奖励太稀疏**（多数 r=0） | G 的方差几乎全来自终局 | 优先级是 critic（R1），不是加 shaping；若必须加，用 §5.4 的 aux 且 λ 小 |
| R6 | **进程超限** | 系统变慢/蓝屏 | 严格 ≤16，评估单独跑 |
| R7 | **B1 没真修好**（最隐蔽） | ratio 在 epoch0 不等于 1；clip_frac 异常高 | M0 的三个单测必须过，否则不训 |

---

## 12. 里程碑（每步都有明确判据）

| # | 内容 | 判据 | 预计 |
|---|---|---|---|
| **M0** | 修 B1/B2/B3 + 三个单测（`ratio@epoch0 = 1`、mask 后非法项 = `-inf`、`logp_old` 逐位可复算） | 单测全过 | 几小时，**不跑对弈** |
| **M1** | `collect_game_policy` + 1 个 iter 端到端冒烟（8 局） | 不崩、无非法、日志字段齐、`ratio@epoch0=1`、闸门全过 | 半天 |
| **M2** | 训 1-2 小时（≈10⁶ 决策）→ 评估 vs rule_v4（64 局） | 闸门不破；胜率开始离开随机（>60%） | 半天 |
| **M3** | 扩到 10⁷ 决策（1-2 天）→ 评估 vs rule_v4 + 快照池 | **vs rule_v4 ≥ 75%**（打平现役搜索） | 2-3 天 |
| **M4** | 若 M3 达成：把 PPO 策略当**搜索的 rollout 策略/先验**，或直接把位置换成现算（v4） | vs rule_v4 继续上升 | 视情况 |

**止损线**：若 M2 结束时 `explained_var` 仍 < 0.1 且胜率不动 ⇒ **停**，回到"先把 V 训好"（这正是本项目历史上反复卡住的地方：值网质量，而不是 PPO 算法）。

---

## 13. 参考

- `docs/ppo_pipeline_reuse_20261115.md`（老管线复用评估；B1~B9 带行号）
- `docs/plan_rl_pipeline_20261115.md`（v2，本文的前身）
- `docs/plan_posnet_retrain_20261115.md` §6.5（位置：条件反事实 ≫ 期望反事实 ⇒ 位置不进 PPO）
- `docs/engine_rng_survey.md`（确定性、重掷的允许/禁止边界）
- `code/my_ai/az_intent/az_selfplay.py`（`collect_game:496`、`collect_games_parallel:1057`、字段快照 `:658-691`）
- `code/my_ai/ppo_train.py`（老管线；只抄主循环/GAE/对手池/日志，**不要抄 logπ 通路**）
- `code/my_ai/decoder.py`（`make_class_mask` / `make_position_masks`）
