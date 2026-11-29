# 亚军"显式经济特征"深挖：等价金币 / hold_bonus / 花钱闭环（2026-11-05）

> **定位**：这是**对照用**的机制考古，**不是**最终答案。用户明确要走"ML/RL 自己学、不手写经济特征"
> （Bitter Lesson 立场）。本文的任务是先把亚军那台**手工经济机器**拆到零件级（公式、量纲、注入点、
> 失效边界），再回答两件事：**① 我们的值网/Q 网到底缺哪几块信息 ② 如果这些量要让 ML 自己学出来，
> 该喂什么样的"决策级监督"**。
>
> **源码真源**：`其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/`（参数以
> `include/antgame_ai/lure_strategy_v4_params.hpp` 为准）+ 引擎/回收规则在
> `其他版本ai/saiblo-30th-AI/Game1/antgame_cpp_sdk/include/antgame_sdk/`（`sdk.hpp`、
> `random_search_baseline.hpp`）。本文所有行号都已逐条打开核对。
>
> **实测数据**（本文新增，不是推测）：`match_results/ai0_runnerup_seed7{34,43,39,70,81,51,93,78,44,92,89,53}.stderr.log`
> —— 亚军在 `ANTGAME_CPP_BASELINE_DEBUG=plans` 下每回合把所有候选 plan 逐条打盘（每条含
> `score_before_heuristic` / `heuristic` / `mean_money_raw` / `mean_tower_value_raw` / 各分项）。
> 取最大的 12 个日志 = **12 局 × 512 回合 = 6,144 个决策点、1,033,312 条 plan 行**。
> 分析脚本 `code/test_match/runnerup_econ_plan_analysis.py`，原始输出
> `match_results/runnerup_econ_20261105/plan_analysis.txt`。

---

## §0 一页速查

| 量 | 值 / 公式 | 出处 |
|---|---|---|
| 等价金币 | `equity = coins + tower_full_salvage_value(己方全部塔)` | `terminal_eval.hpp:48-50, 397-399` |
| 回收单价 | `⌊0.9 × 对应价格 × hp/max_hp⌋`（整数截断） | `sdk.hpp:591-605`、`random_search_baseline.hpp:833-842` |
| 建塔价格阶梯 | `cost(n)=15·3^(n//2)·(n 奇 ? 2 : 1)` = 15,30,45,90,135,270,405… | `sdk.hpp:236-246` |
| 关键恒等式 | 未受伤塔群 `salvage ≈ 0.9 × 累计投入`（每步抽 10%，截断 −1~2） | 本文 §1.3 验算 |
| 金币的分数价值 | **分段线性**：`10·min(eq,400) + 8·max(0,eq−400)`（连续、一阶不可导，**不是阶梯**） | `terminal_eval.hpp:93-99` |
| 终点分 | `200·base_hp + money_score − worker_threat − combat_threat` | `terminal_eval.hpp:393-445` |
| 汇率 | 1 血 = 200 分 = 20 币（eq<400）/ 25 币（eq>400）；1 分 = 0.1 币 | 由权重直接得 |
| hold_bonus | **80 分**，只加在唯一那条纯 HOLD plan 的 `base_heuristic` 上 | `root_plans.hpp:295-308` |
| 80 分的当量 | 8 币 / 0.4 血 / 与 UCB 探索项同量级（实测 ≈70 vs 70-216）/ 建一次 Basic 评估器成本(15)的 5.3 倍 | §2.3 |
| hold_bonus 的**副作用** | 因为它也进 UCB 的均值，HOLD 拿到的 rollouts 中位 **600**，普通臂 **100**、闪电臂 **4** ⇒ **花钱方案被用 6-25× 更少的样本、也就是 2.5-5× 更噪的均值来评判** | §2.3 |
| 实测 HOLD 占比 | **82.45%**（5066/6144）；抹掉 +80 后 **47.31% 的决策会翻转**（2907 次，全是一个方向） | §2.4 |
| 实测分差量级 | `|top1−top2|` 中位 **73 分**；<80 的占 **63.3%** ⇒ 80 正好卡在决策噪声尺度上 | §2.4 |
| 实测等价金币 | 亚军决策点上 eq 中位 **498**（p25 314 / p75 657），**61.2% 的 plan 行 eq>400** | §1.6 |
| 实测分项占比 | 终点分里 base_hp **61.4%** / 经济项 **23.5%**（其中塔回收 **14.0%**）/ threat 1.2% | §1.6 |
| 我们缺的 | **塔 HP 压根不在观测里** ⇒ salvage 不可表示 ⇒ 等价金币不可表示；标签只有血差 | §4 |

---

## §1 等价金币的精确公式（含边际递减）

### 1.1 底层的钱规则（引擎真值，全部整数运算）

来源：`antgame_cpp_sdk/include/antgame_sdk/sdk.hpp:28-32`（常量）、`:120-158`（塔属性）、
`:236-246`（造价）、`:587-605`（返还）；SDK 侧等价实现在
`random_search_baseline.hpp:826-842`（`downgrade_target_type` / `exact_destroy_tower_income` /
`exact_downgrade_tower_income`）。

常量：

```
kTowerBuildBaseCost        = 15      # 第 0 座建塔价
kLevel2TowerUpgradeCost    = 60      # Basic → level-1
kLevel3TowerUpgradeCost    = 200     # level-1 → level-2
kTowerDowngradeRefundRatio = 0.9     # 每一步都抽 10%
Basic max_hp = 10；其余所有塔（level-1/level-2）max_hp = 15   # sdk.hpp:120-158
```

价格阶梯（`tower_build_cost_for_count`，`sdk.hpp:236-246`）——**注意不是 README 写的 15×2^i**：

| 己方塔数 n | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 第 n+1 座的价格 `cost(n)` | 15 | 30 | 45 | 90 | 135 | 270 | 405 |

三类返还（`sdk.hpp:591-605`，`int(...)` 即朝零截断）：

| 操作 | 基数 | 精确式（整数） |
|---|---|---|
| 降级 level-2 → level-1 | `upgrade_cost(level2)=200` | `⌊0.9·200·hp/15⌋ = ⌊12·hp⌋`（满血 **180**） |
| 降级 level-1 → Basic | `upgrade_cost(level1)=60` | `⌊0.9·60·hp/15⌋ = ⌊3.6·hp⌋`（满血 **54**） |
| 拆 Basic | `cost(n−1)`，n=**拆除后**己方塔数 | `⌊0.9·cost(n−1)·hp/10⌋`（满血：n=1→**13**、2→**27**、3→**40**、4→**81**、5→**121**） |

降级时血量继承（`building.cpp`，亚军 `random_search_baseline.hpp:866-868` 逐位照抄）：

```
hp_new = max(1, ceil(max_hp(new_type) · hp / max_hp(old_type)))
        # level-1 → Basic：15 → 10，即 hp_new = ceil(10·hp/15)；level-2 → level-1：15→15，hp 不变
```

⇒ **回收值强依赖 HP**：满血 level-1 塔降级退 54，1 血只退 `⌊3.6⌋=3`。

### 1.2 `tower_full_salvage_value`：怎么把"一堆塔"折成一个数

两处实现，语义一致：

- `cpp_lure_v4/include/antgame_ai/lure_strategy_v4_core_values.hpp:93-131`（`PublicState` 版）
- `antgame_cpp_sdk/include/antgame_sdk/random_search_baseline.hpp:844-896`（`rs::DefenseSimulator` 版，
  cpp_lure_v4 实际走这条：`core_values.hpp:133-135`）

算法（**不是**"每塔各自算回收再相加"，顺序有讲究）：

```
for 每座活塔:
    while type != Basic:            # ① 先逐级降到底
        total += exact_downgrade_income(type, hp, max_hp(type))
        type, hp = downgrade_target(type), ceil(new_max·hp/old_max)
    basics.append(hp)
basics.sort(desc by hp)             # ② 按 HP 降序卖
count = len(basics)
for hp in basics:
    total += exact_destroy_income(count, hp, 10)   # ③ 用"卖之前的塔数"定基数（= cost(count−1)）
    count -= 1
```

为什么必须"降到底、再按 HP 降序卖"：

1. **降级退款与塔数无关**（基数只看等级：60/200），所以先降后卖不会亏；
2. **卖 Basic 的退款基数 `cost(count−1)` 随塔数指数上涨**（15/30/45/90/135…），而每次卖都会让
   count 减 1 ⇒ 想吃到高基数的只有"排在前面的那几次"，因此把**血量最高**的排在前面
   （HP 打折是线性的，基数是指数的，让高 HP 去乘高基数）。
3. 官方的整数截断会让结果比浮点版本少 1~2 币——我们的复刻（`code/my_ai/distill_top2/lure_value_eval.py:73-82`）
   用 `int()` 截断，与 C++ 逐位一致。

### 1.3 关键恒等式（这条让整台机器可读）：`salvage ≈ 0.9 × 累计投入`

因为每一步都抽 10%、且降级/拆塔的基数正是"当初花的那笔钱"，所以**未受伤塔群的清算值几乎就是
"投入 × 0.9"**：

| 塔（满血，单塔，第一个建 → cost=15） | 累计投入 | salvage | 比值 |
|---|---|---|---|
| Basic | 15 | `13` | 0.867 |
| level-1 | 15+60=75 | `54+13=67` | 0.893 |
| level-2 | 75+200=275 | `180+54+13=247` | 0.898 |

多塔验算（与真实数据交叉验证：`docs/salvage_gold_stats_20261102.md` §2.4 的表）：

| 塔群（**满血**） | 逐项 | salvage | 数据里出现过的实测值 |
|---|---|---|---|
| 1 Basic | 13 | **13** | 1 塔 median=13 ✅ |
| 2 Basic | 27+13 | **40** | — |
| 3 Basic | 40+27+13 | **80** | — |
| 1 level-1 | 54+13 | **67** | 1 塔 max=67 ✅ |
| 2 level-1 | 108+27+13 | **148** | 2 塔 max=148 ✅ |
| 3 level-1 | 162+40+27+13 | **242** | 3 塔 max=242 ✅ |
| 4 level-1 | 216+81+40+27+13 | **377** | 4 塔 max=377 ✅ |

**这条恒等式是整个经济机制的解释钥匙**：价值函数把塔记成"投入的九折现金"，所以

> **一次"钱 → 塔"的转换在价值函数里只损失 10%；一次"钱 → 消耗品（闪电/EMP）"的转换损失 100%。**

§3 的"花钱价签表"就是这条的直接推论。

### 1.4 边际递减：**分段线性、单折点 400、斜率 10→8**（不是阶梯）

`terminal_eval.hpp:93-99`：

```cpp
inline double own_equivalent_money_score(double equivalent_money) {
    const double threshold = v4_lure_config().money_decay_threshold;   // 400
    const double below = std::min(equivalent_money, threshold);
    const double above = std::max(0.0, equivalent_money - threshold);
    return below * v4_lure_config().money_weight                    // 10
         + above * v4_lure_config().money_weight_above_threshold;   // 8
}
```

精确形式：

```
S(eq) = 10·min(eq, 400) + 8·max(0, eq − 400)
      = { 10·eq                 , eq ≤ 400
        { 4000 + 8·(eq − 400)   , eq > 400
S'(eq) = 10 (eq<400) → 8 (eq>400)，在 400 处连续但导数左 10 / 右 8（一阶不可导）
```

⇒ 形状是**一个折点的凹函数**（concave kink），斜率为 10 的一段决定"每 1 币 = 10 分"，
之后每 1 币只值 8 分（边际贬值 20%）。**没有任何阶梯/跳变**（`params.hpp:59` 注释里写的
`stepped_own_equivalent_money_score` 是**过期命名**，全仓库不存在 stepped 版本；
`params.hpp:57-65` 那段注释描述的 `c1_terminal_bonus` 更是死代码，见 §2 注 3）。

**实测验证（模型无关，直接从亚军的 plan dump 反解，12 局）**：取同一回合的任意两条 plan，
算 `ΔS = Δ(money_score + tower_value_score)` 与 `Δeq = Δ(money_raw + tower_value_raw)`，比值就是斜率：

```
全样本:             n=916,299   median ΔS/Δeq =  8.00  (p10=8.00 p90=10.00)
两条 plan eq 都 <380: n=272,166   median = 10.00  (p10=10.00 p90=10.00)
两条 plan eq 都 >430: n=534,095   median =  8.00  (p10= 8.00 p90= 8.00)
```

⇒ 折点确实是 **400**、两侧斜率确实是 **10 / 8**、且**没有阶梯**——三条都在真实对局数据上逐位兑现。
（全样本中位 8 只是因为 §1.6 里 61% 的 plan 行都在折点之上。）

换算：

- 1 分 = 0.1 币（低段）= 0.125 币（高段）
- 1 点基地血 = 200 分 = **20 币**（低段）/ **25 币**（高段）
- 折点 400 币 = 4000 分 = 20 血 —— 也就是说"钱值钱"的区间是"前 20 点血的当量"，之后才开始贬值。

### 1.5 它怎么进 `evaluate_terminal`（`terminal_eval.hpp:393-412`）

```cpp
out.base_hp_score    = base_hp * 200;                       // 只算己方基地血
out.tower_value_raw  = tower_full_salvage_value(simulator); // 己方全部塔的清算值
out.money_raw        = simulator.coins;                     // 己方现金（敌方完全不进）
eq                   = money_raw + tower_value_raw;
money_score_total    = S(eq);                               // 上面那个折点函数
// 再把总分按"两部分的占比"拆回两个分项（只为诊断/日志，不改变总和）：
out.tower_value_score = money_score_total * tower_value_raw / eq;
out.money_score       = money_score_total * money_raw       / eq;
out.worker_threat_score = −worker_threat_score(simulator, player);   // 160·hp/max_hp/距离 求和
out.combat_threat_score = −combat_threat_score(simulator, player);   // max(300/距离, 锚塔回收值×0.2/…)
out.total_score = base_hp_score + tower_value_score + money_score
                + c1_bonus_score(=0，死代码) + worker_threat_score + combat_threat_score;
```

要点：

1. **线性加和，四项**，只有 base_hp 与 (coins+salvage) 两项是"经济"的；
2. 折点函数作用在**和**上（不是分别作用在 cash 和 salvage 上）⇒ cash 与塔价值**可互换**，
   这正是"钱锁在塔里也算财富"的编码方式；
3. 敌方金币、敌方塔的回收值**完全不进**终点分（只有敌方蚂蚁通过 threat 进来）。
   ⇒ 这是个**单边资产负债表**估值，胜负靠"己方血"隐式表达；
4. `mid_eval_weight = 0.0`（`params.hpp:25`）⇒ 4 回合的中期评估权重为 0，
   **实际打分点只在 horizon 末**：普通 plan `horizon = long_eval_horizon = 8`，
   闪电 plan `horizon = lightning_horizon = 10`（`params.hpp:23-26`）。

### 1.6 实测：折点在亚军身上**大量触发**（和我们完全相反）

用 12 局 `plans` dump 直接读亚军价值函数看到的那个量（`mean_money_raw + mean_tower_value_raw`，
即 horizon 时刻的 coins + salvage）：

```
— ① 等价金币（top1 plan 的终局均值，6,144 个决策点）—
  equivalent_money: mean=487.8  p10=160  p25=315  p50=498  p75=657  p90=775  p99=975  max=1128
    其中 cash      : mean=308.3  p25=163  p50=277  p75=427  p90=581
    其中 salvage   : mean=179.5  p25=77   p50=213  p75=267  p90=312
  全部 plan 行里 equivalent > 400（折点）: 632,588/1,033,312 = 61.219%
```

按回合看它的"资产负债表"演化（3 局、HOLD plan 的均值）：

| 回合 | cash 中位 | salvage 中位 | eq 中位 | eq>400 比例 |
|---|---|---|---|---|
| 0-63 | 92 | 4 | **113** | 0.0% |
| 64-127 | 209 | 63 | **279** | 0.0% |
| 128-191 | 189 | 266 | **403** | 51.0% |
| 192-255 | 276 | 257 | **533** | 96.9% |
| 256-319 | 331 | 274 | **594** | 100% |
| 320-383 | 381 | 295 | **672** | 100% |
| 384-447 | 454 | 240 | **725** | 100% |
| 448-511 | 593 | 75 | **752** | 100% |

两个非常硬的结论：

1. **`money_decay_threshold=400` 对亚军是主力区间，不是边角料**：它从第 ~170 回合起就在折点之上，
   第 192 回合后 97-100% 的决策都在"每币 8 分"的行情感知里。
   ⚠️ 对照：**我们自己**的 bot 等价金币中位只有 **115**（`docs/salvage_gold_stats_20261102.md` §2.2，
   256 局 172,752 决策点，p90=214、max=488）⇒ 折点在我们身上 <1% 触发、在亚军身上 61% 触发。
   **同一个参数在两个 AI 身上的语义完全不同**——这条以前被忽略。
2. 分项占比（top1 plan）：`base_hp 61.36% / 经济项 23.50%（其中塔回收 13.96%）/ threat 1.22%`。
   ⇒ **亚军终点分的近 1/4 是"经济"**；塔的清算值单独就占 1/7。
   这不是"权重很小可以忽略"的量，而是和 threat 项（1%）比起来压倒性的第二大项。

> 数据边界：这 12 局是亚军 vs 我们的某版本（日志名 `ai0_runnerup_seed7xx`，均跑满 512 回合上限，
> 对手版本未记录在日志里）。绝对水平会随对局强弱漂移，但"亚军远富、折点常开"这个结构不会翻。

---

## §2 `hold_bonus = 80` 的完整机制

### 2.1 注入点：**唯一一处**，加在纯 HOLD plan 的 `base_heuristic` 上

`root_plans.hpp:280-308`：

```cpp
const auto is_hold = [](const SinglePlan &p){ return p.ops.empty() && p.followup.empty(); };
bool has_base_hold = …, has_lure_hold = …;          // base/lure 候选里各有一条 "hold"
if (has_base_hold || has_lure_hold) {
    add_plan("base_hold+lure_hold",
             has_base_hold ? "base_hold" : "none",
             has_lure_hold ? "lure_hold" : "none",
             "no_lightning",
             {},                                     // ← ops 为空 = 什么都不做
             v4_lure_config().hold_bonus,            // ← base_heuristic = 80
             0.0,                                    //   lure_heuristic
             0.0,                                    //   lightning_heuristic
             false,
             v4_lure_config().long_eval_horizon,     // horizon = 8
             FollowupAction{});
}
```

- 全仓库只有这一条 plan 拿到 `hold_bonus`。另一处（`root_plans.hpp:310-334` 的
  `hold_then_<lure>`，即"这一回合 HOLD、下回合再做 lure"）也拿 `hold_bonus`，但被
  `hold_followup_enabled = false`（`params.hpp:94`）关死 ⇒ **死代码**。
- HOLD plan 的 `heuristic` = `80 + 0 + 0 − operation_penalty(0) − followup_penalty(0)` = **正好 80**
  （`root_plans.hpp:221-224`）。
- HOLD 的 `ops` 为空 ⇒ 该臂的 `plan_root` 就是根局面本身（`evaluation.hpp:152-157`），
  `root_c1_bonus` 按根局面的 C1 塔算（见 §3.2 的 transition bonus）。

### 2.2 打分链：它进的是"臂的分"，而且进两次（均值 + UCB）

```
plan_heuristic(P) = base_heur + lure_heur + lightning_heur − operation_penalty − followup_penalty   # root_plans.hpp:221-224
mean(P)           = (Σ rollout score) / (Σ weight)                                                 # evaluation.hpp:473
arm_score(P)      = mean(P) + plan_heuristic(P)                                                     # evaluation.hpp:191-194, 475
最终选择           = argmax arm_score                                                               # evaluation.hpp:479-485 → decision.hpp:45
```

关键（以前没写清的）一点：`hold_bonus` **不只决定最终排序，它还进 bandit 的"均值"**：

```cpp
// evaluation.hpp:191-194（UCB 循环里挑"下一个要采样的臂"用的就是这个）
auto arm_mean_score = [](const UcbArm &arm) {
    return arm.valid && arm.weight_sum > 0.0
             ? arm.weighted_total.total_score / arm.weight_sum + arm.plan.heuristic
             : -inf;
};
// evaluation.hpp:437-442
const double mean = arm_mean_score(arm);
const double explore = action_ucb_exploration * sqrt(log(N+1) / arm.samples);   // 600 * …
const double ucb = mean + explore;
```

⇒ HOLD 这条臂从**第一轮采样开始**就带着 +80 的均值偏移，因此（a）它更容易被继续采样，
（b）它的最终分 +80。对最终排序而言，等价于**给所有非 HOLD plan 统一 −80**；
但对"预算怎么分配"而言**并不等价**——实测 HOLD 会吃到 6 倍于普通臂的 rollouts（闪电臂的 150 倍，§2.3 末）。
这一点在做消融时要注意：把 `hold_bonus` 设 0 会同时改变两件事（均值偏移 **和** 样本分配）。

### 2.3 量纲与量级：80 分到底有多大

| 换算 | 值 |
|---|---|
| 金币（低段，eq<400） | **8 币** |
| 金币（高段，eq>400） | **10 币** |
| 基地血 | **0.4 血** |
| 建一次 Basic 的评估器成本（见 §3.1） | 15 分 ⇒ hold_bonus 是它的 **5.3 倍** |
| 一次 level-1 升级的评估器成本 | 60 分 ⇒ hold_bonus 是它的 1.3 倍 |
| 一次 lightning 的评估器成本 | 720~900 分 ⇒ hold_bonus 只占 9~11% |
| UCB 探索项 `600·sqrt(ln(N+1)/n)` | HOLD 臂（n≈700、N≈14,700）≈ **70**；普通臂（n≈100）≈ **216**、平均臂（n≈74）≈ **216** ⇒ 80 与 HOLD 自己的探索项**同量级** | 

⇒ 80 的选择不是随手拍：它**正好和"决策噪声 / 探索项"同量级**。§2.4 的实测证实了这一点
（同回合 plan 分差中位 73 < 80）。

**另一个副作用（本文新发现）：`hold_bonus` 还会"挤占 rollouts"。**
因为它进的是 `arm_mean_score`（§2.2），HOLD 臂的 UCB 从第一轮起就比同分对手高 80 ⇒
它不断被选中 ⇒ 实测（12 局、6,144 个决策）：

```
每决策 plan 数: 中位 199（p10 99 / p90 227 / max 383）
每决策总 rollouts: 中位 14,250（p10 10,167 / p90 17,100）
各类臂分到的 rollouts 中位：
  HOLD      600   (p10 200 / p90 1,350 / max 3,725)
  建塔      100   (p10 100 / p90 200)
  升级      100
  降级/卖   100
  闪电        4   ← 见 §3.4：闪电有独立的 UCB 组(600 总预算)但候选上百个，摊薄到个位数
```

⇒ **HOLD 一条臂吃掉的样本 = 普通"花钱"臂的 6 倍，是闪电臂的 150 倍。**
"花钱类动作"的均值是**用 6-25 倍更少的样本估出来的**（均值标准误相应大 2.5-5 倍）。
所以 `hold_bonus` 对"花钱"的压制是**双通道**的：① 均值 −80；② 证据量 −83%~−99%。
这两件事在源码里是同一条语句造成的，做消融时**不能分开**（改 `hold_bonus` 会同时改两者）。

### 2.4 实测：+80 一个人决定了 47% 的决策

```
— ③ hold_bonus=80 改变了多少决策（6,144 个决策点）—
  被选中的类分布: {'HOLD': 5066, '降级/卖': 707, '建塔': 192, '升级': 132, '闪电': 47}
  HOLD 被选中: 5066/6144 = 82.45%
  抹掉 +80 重排后 top1 翻转: HOLD→非HOLD 2,907 次，非HOLD→HOLD 0 次，合计 47.31%
  |top1−top2| 分差: mean=65.9  p10=9  p25=39  p50=72.9  p75=87  p90=102  p99=171  max=514
    |top1−top2| <  20: 16.46%
    |top1−top2| <  40: 25.46%
    |top1−top2| <  80: 63.30%   ← 80 正好压在众数上
    |top1−top2| < 160: 98.86%
```

**这是本文最重要的一条实测**：把 HOLD 的 +80 拿掉（保持其余 rollout 分不变重排），
**2,907/6,144 = 47.3% 的决策会立刻从"什么都不做"变成"花钱/卖塔"**，而且**没有一个反向翻转**
（说明 +80 单向地、几乎只服务于"压住花钱动作"）。

> ⚠️ 这是**重排反事实**（沿用真实的 rollout 分），不是重跑：真把 `hold_bonus` 设 0 时
> HOLD 还会多拿 6 倍 rollouts（§2.3），各臂的均值会同时变化 ⇒ 真实翻转率**未必**是 47%，
> 量级可信、精确值不可引用。

⇒ 换句话说：**亚军的"稳健/攒钱"风格，约一半不是"价值函数算出来的"，而是这 80 分撑住的。**
之前 `docs/runnerup_prior_vs_qnet_20261102.md` 说"80 绝对值很小（终点分上万量级）"**这个判断需要修正**：
终点分的**跨局面**方差是上千（我们自己值网归一化常数 `value_std≈1750`），但**同一局同一回合内
不同 plan 之间的分差只有几十**——80 恰恰是"同回合不同 plan 之分差"的 1.1 倍中位数，所以它极其有分量。

### 2.5 三个具体例子（seed 734，round 9-11，该局面 74 个候选 plan——空棋盘附近）

```
round=9   plans=74
  base_hold+lure_hold   rollout=10660.9  heur=+80.0  score=10740.9   cash=74  salv=0   hp=50
  lure_build_M1         rollout=10663.6  heur= +0.0  score=10663.6   cash=59  salv=12  hp=50
  ⇒ 建塔的 8 回合终局分其实**更高**（+2.7），是 +80 把它翻回 HOLD

round=10  plans=74
  base_hold+lure_hold   rollout=10654.5  heur=+80.0  score=10734.5   cash=77  salv=0   hp=50
  base_build_L3_then_Mortar  rollout=10666.4  heur=+0.0  score=10666.4  cash=62  salv=13  hp=50
  ⇒ 差 68.1，全靠 +80 反超

round=11  plans=74
  base_hold+lure_hold   rollout=10624.0  heur=+80.0  score=10704.0   cash=77  salv=0   hp=50
  base_build_L3_then_Mortar  rollout=10640.8  heur=+0.0  score=10640.8  cash=62  salv=12  hp=50
```

读法：建塔把 `cash 74→59`（−15）、`salvage 0→12`（+12），**等价金币只掉 3 币 = −30 分**
（这就是 §1.3 的 10% 手续费），而 8 回合里塔带来的防守/清蚁收益又把这 30 分赚回来甚至超过
（rollout 分反而 +2.7）⇒ **价值函数自己是"愿意建塔"的，是 hold_bonus 在拦。**
这就是"显式经济摩擦"与"评估器"分工的教科书式样本。

---

## §3 "花钱前掂量值不值"的完整闭环

### 3.1 账本结构 ⇒ 三类花费的"价签"完全不同

把 §1.3 的恒等式代进 §1.5 的公式，一次花费在终点分里被扣掉多少**完全可算**：

| 花费 | 现金变化 | eq 变化 | 终点分变化（eq<400 / >400） | 备注 |
|---|---|---|---|---|
| **建 Basic 塔**（15） | −15 | −2 | **−20 / −16** | 评估器只收 10% 手续费 |
| **升 level-1**（60） | −60 | −6 | **−60 / −48** | 同上 |
| **升 level-2**（200） | −200 | −20 | **−200 / −160** | 同上 |
| **放闪电**（90） | −90 | −90 | **−900 / −720** | **消耗品，无资产留存 ⇒ 全额收费** |
| **削/卖塔换钱** | +回收 | ≈ 0 | **≈ 0**（Sniper 另 −400、Producer −200、Medic −800） | 清算几乎"免费" ⇒ 评估器**不抑制 churn** |
| **EMP**（135） | −135 | −135 | −1350 / −1080 | 同上，但有 §3.2 的存钱门 |
| **升产速 / 升蚁**（见引擎价格） | −p | −p | −10p / −8p | 消耗品 |

⇒ 一句话：**这台价值函数是"资产负债表"估值，不是"现金流"估值**。
它**只惩罚转换损失**（bid-ask spread），不惩罚"把钱变成资产"：

- 钱→塔：损失 10% ⇒ **1 币投入只值 1 分**
- 钱→闪电：损失 100% ⇒ **1 币投入值 10 分**（高段 8 分）

于是"该攒钱还是该花钱"在评估器层面被简化成：**这笔钱买的东西，能不能在 8（或 10）回合内
把转换损失赚回来**。真正的行为门槛由 `hold_bonus` 提供（§2）。

于是每次决策的"隐含门槛"（= 评估器成本 + 80 分摩擦，换算成需要"赢回"的量）是：

| 动作 | 门槛（评估器 + 80） | 折算 |
|---|---|---|
| 建 Basic | 15 + 80 = **95 分** | ≈ 9.5 币 ≈ 0.48 血 |
| 升 level-1 | 60 + 80 = **140 分** | 14 币 / 0.7 血 |
| 升 level-2 | 200 + 80 = **280 分** | 28 币 / 1.4 血 |
| 卖 Sniper | 400（罚）+ 80 = **480 分** | 48 币 / 2.4 血（几乎不卖） |
| 放闪电 | 720 + 80 = **800 分**（高段） | 4 血级别的收益才回本 |

### 3.2 另有 **4 道与价值函数无关的"硬门"**（这些才是真正的显式经济规则）

| 门 | 条件 | 出处 | 意图 |
|---|---|---|---|
| 塔数上限 | `non_lure_tower_count < non_lure_tower_build_limit`；limit = `eq≥400 ? max(2,2) : 2` ⇒ **恒为 2** | `base_rules.hpp:98-111`、`params.hpp:32-33` | "别基建"；⚠️ `rich_max_non_lure_towers` 与 `max_non_lure_towers` 都是 2 ⇒ **"富了可以多建"是死参数** |
| C1 转线奖励 | 开局 `eq ≥ c1_quick_transition_coin_threshold = 250` ⇒ 每个 rollout 样本额外加 `+100`（C1 是 Quick/QuickPlus/Double）或 `+400`（C1 是 Sniper） | `terminal_eval.hpp:52-63`、`evaluation.hpp:146,156,229-232`、`params.hpp:34,46-47` | **"钱够了才升狙击"** —— 唯一一条"手写的升级正先验"，而且带财富门槛 |
| 保留储备 | 任何"进攻性操作"之后 `post_action_coins > 100`（严格大于） | `offense.hpp:75-106`（`:99-102`） | "花完还得剩 100 币应急" |
| 大额消费门 | EMP：要么有"战斗蚁贴身敌方 level-2 塔"，要么 `coins ≥ 135 + 1000` 且前线（距敌基地 ≤6）蚁数 ≥4；升蚁：`round ≤420` 且己方有 Sniper 且 `remaining_coins + salvage ≥ 1000` | `offense.hpp:181-239`、`:313-358`、`params.hpp:110-116` | "只有真富了才买 135/蚁血升级这类大件" |

注意 4 道门里 **3 道的判据都是金额/等价金币**（250 / 100 / 1000），这就是"亚军的经济学"里
**非连续**的部分：它不是把"钱"折成分，而是**在钱跨过阈值时开关一条规则**。

> 注 1：C1 转线奖励对"已经拥有该塔型"的臂是常数，所以在比较中会抵消 ⇒ 它的实际效果是
> **给"这一回合把 C1 升成 Quick/Sniper"的 plan 加 100/400**。而在低 wealth 阶段这个奖励是 0
> ⇒ "穷的时候不乱升级"。
> 注 2：卖 Sniper 罚 −400 与这个 +400 正好抵消 ⇒ 高 wealth 阶段卖狙击的真实代价是
> 400（罚）+400（丢掉奖励）= **800 分 ≈ 8 血当量**，实际上锁死。
> 注 3：`c1_terminal_bonus`（`terminal_eval.hpp:89-91`）返回 0，`params.hpp:57-65` 注释里的
> "terminal_score 含 c1_terminal_bonus"是**过期注释**；C1 奖励其实只从 `root_c1_bonus` 走。

### 3.3 各级决策各看哪些特征（"闭环"的一览）

| 决策 | 候选怎么来 | 手写先验/罚 | 真正的判据 |
|---|---|---|---|
| **HOLD** | 恒有一条空 op plan | **+80** | 别人必须比它多 80 分 |
| **建塔** | 位空 + `base_build_enabled` + 塔数 < 2 + 合法（钱够） | **0**（`c1_build_bonus=0`；`c1_build_heuristic` 只对 C1 生效且为 0） | 8 回合后 `200·Δhp + ΔS(eq) − Δthreat` > 80 + 手续费 |
| **升级** | C1 → 只有 Heavy；其它位 → Heavy/Quick/Mortar（C1 有 Sniper 后才开 Quick）；Quick→Sniper 链；Producer/Medic **关** | 0；**唯一正先验是 §3.2 的 C1 转线 +100/+400（eq≥250）** | 同上；level-2 门槛 280 分 |
| **降级/卖** | 每个己方塔一条；C1 塔还有"降到底再重建"链 | **Sniper −400 / Producer −200 / Medic −800**（`core_values.hpp:22-56`）；诱饵塔被敌战斗蚁贴身（距离 ≤ `forced_lure_sell_distance=1`）时，**lure 候选被强制替换为"卖/搬"**（`lure_plans.hpp:7-37`、`reactive_targets.hpp:45-108`） | 评估器对清算近乎中性（§3.1），所以**它不反对卖普通塔** |
| **闪电** | 仅当 `cd==0`；中心限定在棋盘中心半径 5 内；独立 UCB 组（600 rollouts、探索 300、batch 2） | 静态：敌方超武激活 +100，否则 **−200**；每点敌方塔回收值伤害再值 `10×0.5=5 分/币` | 反事实：`+25×破盾 + 1.5×伤害HP`（`rollout_score.hpp:46-76`），再叠 10 回合终点分（含 −720/−900 的现金成本） |
| **EMP / 回避 / 升蚁** | 主 plan 选出后"追加"，不参与搜索 | — | §3.2 的四道硬门 + 塔价值排序 |

### 3.4 实测："评估器有多想花钱"（各类最好 plan 相对 HOLD 的 rollout 分差）

```
gap_before = 该类最好 plan 的 mean_rollout_score − HOLD 的 mean_rollout_score（未加任何先验）
gap_net    = 加上各自 heuristic 之后的分差（>0 表示该类能赢 HOLD）

[建塔]    n=5148  gap_before median  −16.0 (mean +1.1, p10 −39, p90 +61)
          gap_net    median  −96.0，赢的比例 7.09%（该类 heuristic 恒 0）
[升级]    n=1780  gap_before median  −42.9 (mean −21.4, p10 −103, p90 +107)
          gap_net    median −122.9，赢的比例 12.13%
[降级/卖] n=5876  gap_before median   +9.6 (mean +33.6, p10 −88, p90 +186)
          gap_net    median  −81.9，赢的比例 13.31%（该类 heuristic 均值 −103，最狠 −400）
[闪电]    n=3630  gap_before median −285.6 (mean −296.2, p10 −580, p90 −52)
          gap_net    median −365.6，赢的比例 2.45%（+ 反事实 bonus 中位 −200）
```

三条读法：

1. **建塔的评估器分差中位只有 −16**，和 §3.1 算出的 15 分手续费**几乎逐位吻合**
   （`cash−15、salvage+12 → eq−3 → −30 分`，再被 8 回合内塔的收益补回来一半）。
   ⇒ 实测证据：**这座价值函数确实"基本不反对建塔"**。压住建塔的完全是 +80。
   （`建塔` 的 gap_net 中位 −96 ≈ −16 − 80 ✅）
2. **升级被双重压制**：评估器 −43（因为 60 币的手续费 6 币=60 分，部分被防守收益抵消）+ 80 = −123。
   所以亚军升级很省（132/6144 = 2.1% 的决策）。
3. **闪电被三重压制**：评估器 **−286**（90 币现金成本 −720 分，被伤害/防守赚回约 430）+ 静态惩罚
   **−200**（敌方没开超武）+ 摩擦 80 ⇒ 净 −366~−566，只在 **47/6144 = 0.76%** 的回合放。
   ⇒ **"亚军爱放闪电、靠闪电赢"这个印象要修正**：它极少放闪电，且它的闪电几乎是
   "敌方开了超武我才反制"（`lightning_enemy_super_bonus=+100` vs `no_enemy_super_penalty=−200`）。
   对照我们的 bot：`docs/salvage_gold_stats_20261102.md` 记录的"困在 90 币买不起"是**我们**的问题，
   亚军根本不在那个 regime 里——它现金中位 277，随时买得起，但它**选择不放**。
   ⚠️ **但这 0.76% 里有多少是"它判断不值"、多少是"它根本没好好算"，是分不清的**：
   闪电臂只拿到中位 **4** 次 rollout（§2.3），它的均值几乎是纯噪声。
   这是一个**结构性低估**：`lightning_ucb_total_rollouts=600` 被上百个中心候选摊薄
   （中心半径 5 ⇒ 候选几十上百个），而建塔/升级臂拿 100。所以"亚军不爱放闪电"这条结论
   **不能**当作"闪电不值"的证据——只能当作"它的搜索没给闪电公平预算"的证据。

**补充实测（12 局）：建塔的"评估器分差"随财富单调变负**（按 HOLD 的 eq 分桶，
取该回合最好的一条建塔 plan 减去 HOLD 的 `score_before_heuristic`）：

| HOLD 的 eq | 决策数 | 建塔 gap 中位 | gap 均值 | Δeq（建塔 − HOLD）中位 |
|---|---|---|---|---|
| 0-199 | 726 | **−3.2** | +6.2 | −3.0 |
| 200-399 | 1,207 | −10.4 | +2.4 | −4.4 |
| 400-599 | 1,522 | **−21.3** | +1.9 | −4.2 |
| 600-799 | 1,330 | −21.5 | −4.4 | −4.1 |
| 800-999 | 363 | −17.7 | −0.1 | −3.7 |

读法（**别过度解释，两个效应同向、分不开**）：

- 建塔后 eq 只掉 **3-4 币**（不是 15）⇒ 再次确认回收值把"钱→塔"的损失压到个位数；
- 但财富越高，"再建一座"越吃亏：一个是**价格阶梯**（塔越多下一座越贵：15→30→45→90→135，
  10% 手续费按比例放大），另一个是**边际防守价值递减**（已经 2-4 座塔了）；
- ⚠️ 注意这**反驳**了一个想当然的推论："金币边际价值在折点后下降 ⇒ 富的时候花同样的钱更不痛"。
  实测是反的（富的时候建塔 gap 更负）。所以学生模型的可证伪预测应该是
  **"Δ_建塔 随 (eq, tower_count) 变负"**，而不是"变正"。

### 3.5 "该攒钱攒钱、该花花钱"的闭环，一句话版

> **价值函数负责"这笔钱换个东西值不值"（把塔记成九折现金、把消耗品记成全额现金），
> `hold_bonus=80` 负责"没有明确理由就别动"，4 道硬门负责"钱少了/钱多了行为要换档"。**
>
> 三者叠起来才产生"稳健"这个风格：评估器对建塔/卖塔几乎中立（−16/+10），
> 所以**没有 hold_bonus 它就是个 churn 机器**（会 47% 的回合在动）——
> 这与我们的 bot 降级占 18.5% 的行为高度相似，也解释了为什么亚军不需要"降级惩罚"以外的
> 反 churn 设计：它的抗 churn 全靠那 80 分。

⚠️ 反过来说，**这也是这套机制的脆弱处**：一个 80 分的常数就决定了 47% 的决策方向，
它没有"我现在该不该花钱"的**状态依赖**（除了 §3.2 那 4 个阈值）。
亚军真正的"状态依赖花钱"只有两条：`eq≥250 ⇒ 愿意升 C1 狙击`、`eq≥1000 ⇒ 愿意升蚁/买 EMP`。

---

## §4 对照我们的评估器：缺的经济量

### 4.1 我们的观测里到底有什么（`Ant-Game/SDK/utils/features.py`）

**42 维 stats**（`encode_stats`，`:215-258`；`summarize` 给出前 22 维，`:89-159`）：

| # | 名称 | 与"经济"的关系 |
|---|---|---|
| 1 | `hp_delta` | 血差（主的胜负信号） |
| 2 | `coin_ratio` = `coins[me]/max(coins[opp],1)` | 相对金币 |
| 3 | `safe_coin` = `max(coins − safe_coin_threshold, 0)` | 扣掉 EMP 储备后的"可花余额" |
| 9/10 | `tower_count` / `enemy_tower_count` | 塔数（可反推价格阶梯） |
| 11/12 | `tower_level_sum` / `enemy_tower_level_sum` | 等级和 |
| 16 | `slot_fill_ratio` | 槽位占用 |
| 17/18 | `generation_level` / `ant_level` | 基地升级等级（已花的钱去哪了） |
| 22/23 | `coins[me]/300` / `coins[opp]/300` | 绝对金币 |
| 24/25 | `bases[me].hp/50` / `bases[opp].hp/50` | 基地血 |
| 26-33 | 双方 4 种武器 cd | "现在能不能放闪电" |
| 34/35 | `super_weapon_usage[p]/16` | 已放次数 |

**28 通道 board**（`encode_board`，`:161-213`）：地形/高地 4、塔在位 4/5、**塔等级 6、塔攻击范围 7、
塔冷却 8、塔伤害 9**、蚁血量 10/11、蚁等级 12、蚁年龄 13、信息素 14/15、冻结/随机/魅惑/失控 16-19、
超武区域 20-27。

**我们的标签**（`docs/value_net_retrain_v1_20261101.md` §1）：只有**血差**家族的 9 个臂
（`terminal` = 终局血差/20、`kgeo50` = 逐帧指数加权血差 …）+ aux 头也是 `HP_self` / `HP_enemy`。
**没有任何一条标签含金币或资产。**

### 4.2 逐条对照：亚军喂给评估器的经济量，我们有没有

| 亚军用的量 | 我们观测里 | 结论 |
|---|---|---|
| `coins`（己方现金） | ✅ `stats[22]`、`stats[3]`、`stats[2]` | 有，但是**3 个不同编码**，且现役值网主要读 `coin_ratio`（`docs/coin_multifeature_correction_20261102.md`） |
| **塔的 HP** | ❌ **完全没有**（board 只给了 level/range/cd/damage；stats 只有 level_sum） | **最硬的缺口** |
| `tower_full_salvage_value`（清算值） | ❌ 不可表示（缺 HP ⇒ 公式算不出来） | 缺口 |
| `equivalent_money = coins + salvage` | ❌ | 缺口 |
| 折点 400 的凹性 | ❌ | 缺口 |
| 每步 10% 手续费 / 价格阶梯 | 半有：`cost(n)` 可由 `tower_count` 推出，但**没有被显式给出**，也没被作为"花费成本"教过 | 缺口（信息够、监督不够） |
| `cost(n)` 的指数性（15→405） | 同上 | 缺口 |
| 单边资产负债表的"敌方不计" | 不适用（我们的 board 是双方对称的） | 差异（我们信息更多） |
| `post_action_coins`（花完还剩多少） | ⚠️ **间接有**：我们的候选是"先 apply op 再评估"，所以 `s'` 的 `coins` 已经是花完后的值 | **不缺**，但值网没学会读它 |
| 保留储备 100 / 大额门 1000 / 转线门 250 | ❌ 无任何等价物 | 缺口（属"该不该跨档"的状态依赖） |
| "再攒几回合能买 X" | ❌（要自己从 income 3/2回合 推） | 缺口 |

> 结论一句话：**我们的观测连"塔值多少钱"都表达不出来**（塔 HP 不在观测里），
> 而标签又只有血差 ⇒ "钱锁在塔里"这件事在我们的 (输入, 标签) 对里**同时缺席**。
> 这正是 `docs/salvage_gold_stats_20261102.md` §3 与 `docs/arm_salvage_gold_20261105.md` §5
> 反复看到的"钱锁在塔里 73%、任何 arm 都没动过它"的根因之一。

### 4.3 为什么"只靠结局标签"学不出钱的价值（这条决定了 §5 的设计）

亚军的价值函数里经济项占 **23.5%**，但那是**人写进去的**。如果我们只有结局标签（血差）：

- 1 金币对终局血差的**直接**贡献 ≈ 0（金币不会自己变成血）；
- 金币只能通过"**以后能买到动作**"间接影响血，而中介链是
  `攒钱 → 某回合买得起闪电/塔 → 挡下伤害 → 血差`，跨几个到几十个回合；
- 一局一个终局标签（`terminal` 臂），或用指数加权几帧（`kgeo50`），信用分配长度 = O(10-100) 步；
- 而"金币的边际价值"本身**随财富水平变化**（折点 400、以及"再攒 12 币就能放闪电"这种悬崖），
  是一个**强条件、强非线性**的映射。

⇒ 结论：**"钱值多少"不是"从结局里能不能学到"的问题，而是"信噪比/信用分配长度"的问题**。
亚军绕过它的办法是**手写一个资产负债表**（把金币直接定义成 10 分/币）。我们不想手写，
那就必须换一种**监督**：把"同一局面下花 vs 不花的后果"做成**同状态配对的决策级标签**（§5.1），
把信用分配从"一局"缩到"8 回合 + 一次动作"。

### 4.4 我们已经有的、被浪费掉的资产

1. `code/my_ai/distill_top2/lure_value_eval.py` 已经**逐行复刻**了 `evaluate_terminal`
   （含 `tower_full_salvage_value`、折点函数、threat 三项），并且是整数精确的。
   ⇒ "亚军的经济价值"这条标签**现在就能批量产出**，不需要编译 C++、不需要 oracle。
2. **亚军的 plan 级 dump 已经在磁盘上**：`match_results/*runnerup*.stderr.log` 里有 65 个
   带 `plans` 的日志（单局 100MB 级），每行一个候选 plan 的
   `score / score_before_heuristic / heuristic / 各分项 / rollouts`。
   本文只用了 12 个（1.03M plan 行）就测出了 §1.6/§2.4/§3.4 全部数字。
   ⇒ **这是现成的、决策级的、带 soft 值的行为排序监督**。
3. 我们有 oracle（`code/test_match/runnerup_oracle.py`，30/30 验证）可以按局面查询。

---

## §5 结论：如果这些特征要让 ML 自己学，对应的"决策级监督"该长什么样

### 5.0 立场先摆清（Bitter Lesson 版）

- **不手写**：`equity = coins + salvage`、折点 400、`hold_bonus=80`、`eq≥250 才升级`——
  这些**都不进观测、不进奖励**。
- **可以设计**的只有三件事：**① 观测里放什么原始量（引擎事实）② 采什么样本来制造对比
  ③ 用什么标签/损失**。这三件是"实验设计"，不是"特征工程"。判据很简单：
  如果我把学生模型放到一个**没见过的地图/参数**上，它还能不能自己算出"这堆塔值多少钱"——
  手写特征做不到（参数变了就废），学出来的能。

### 5.1 监督 A（最该先做）：同状态配对的反事实 Q 标签

**做法**：在每个真实决策点 s，只对这一件事做"受控实验"——**保持局面不变，只改动作**：

```
A(s) = { HOLD, 建最便宜的空位, 建最贵价值位, 升 level-1, 升 level-2, 卖最差塔, 闪电(若合法) }
y(s,a) = mean_{k=1..K} V_outcome(s ⊕ a 后 rollout h 回合)        # 纯结果价值，不含任何经济手写项
        （V_outcome = 血差，或我们的 kgeo50；不含 coins/salvage 手写项）
标签形如：Δ(s,a) = y(s,a) − y(s,HOLD)                              # HOLD 做基线，天然去掉局面难度
训练：Q(s,a) 回归 Δ（pairwise/listwise 都可以），只在**同一 s 的 A(s) 内部**比较
```

为什么这一条能替代"手写经济学"：

- **10% 手续费、价格阶梯、HP 折扣全都自动在 y 里**（因为 y 是引擎 rollout 出来的），
  学生要学的是"这些量对结果的影响"，而不是被人告知"回收率 0.9"；
- **信用分配长度从"一局"缩到"h 回合"**（建议 h=8，和亚军同量级；我们已有 flat rollout 基建）；
- 配对（减去 HOLD）消掉了局面难度这个最大的混杂——这正是 `docs/qnet_action_gradient_20261102.md`
  §4.2 诊断的"建塔 < HOLD 可能是选择偏差"的根因：**它来自跨局比较，配对后偏差就没了**；
- ⚠️ 代价：每个决策点要跑 |A|×K 次 rollout。亚军实测是**每回合中位 199 个 plan、
  14,250 次 rollout**（§2.3）；我们只要**采样**（不必每回合），用现成的并行（8-12 进程）可以承受。

**这条直接对应的就是亚军的"等价金币 + hold_bonus"**：学生不需要知道 400 折点，
它只需要在 `(coins=30, 塔群 A)` vs `(coins=45, 塔群 A)` 这类**只在钱的维度上不同**的样本对上
学出 §1.4 那条曲线（是否长出折点在 400，是我们事后可以**探针验证**的，不是我们塞进去的）。

### 5.2 监督 B：把"老师的搜索排序"整条蒸馏过来（数据已在磁盘上）

亚军每回合把 ~100-350 条候选 plan（中位 199）连同分数打盘。这些都是**同状态、多动作、带软值**的样本：

```
每条 plan 行 → (s, a, y_soft = score_before_heuristic, 以及 rank / 是否被选)
损失：① listwise：softmax_τ(老师分数) 与 学生 logits 的 CE（Plackett-Luce）
      ② 或 pairwise：对同 s 的任意两条 (a_i, a_j)，标签 = sign(score_i − score_j)，
         用 margin ranking / Bradley-Terry（推荐，对老师的分数尺度不敏感）
```

这条的定位要说清：**它蒸馏的是"老师的排序"，不是"老师的特征"**。
学生的输入仍然只有原始观测（+ 补上塔 HP，见 §5.4），不许出现 `equity`/`S(eq)`。
好处：

- 决策级（同状态对比）、免采样（离线 replay 已有）；
- 老师的 100-700 rollout 均值把单次 rollout 的噪声压掉了 ⇒ **软标签噪声低**；
- 现成规模：65 个日志 × ~500 决策 × ~200 plan ≈ **6-7M 条 (s,a,rank) 样本**。

⚠️ 但有个**必须先做的清洗**：老师的分数里含 **+80 的 HOLD 偏移**和 −400 的卖狙击惩罚。
如果直接学排序，学生会把 `hold_bonus=80` 当成"世界真理"学进去——**正好是我们最想避免的手写特征**。
两个处理：
1. **只学"评估器分"排序**（`score_before_heuristic`，去掉 heuristic 后再排）⇒ 学的是
   "8 回合后哪条更好"，而不是"老师的手写偏好"；
2. 或者把 HOLD 从候选里剔掉，只在"花钱类动作之间"学排序（学"花在哪"），
   而"花不花"交给监督 A。

### 5.3 监督 C：让"资产清算"成为一个能被追问的预测头（不是输入）

如果一定要让学生"懂记账"，最 Bitter-Lesson 友好的做法是**让它预测会计结果**，
而不是把会计结果喂进输入：

```
辅助头（只训练时存在，部署丢弃）：predict  Δeq_{t+h}  或  salvage_{t+h}
   其中 salvage 由 lure_value_eval.tower_full_salvage_value(s) 从真实局面算出（老师侧标签）
   输入仍然是原始观测（含塔 HP）
```

这条等于把"现金/资产的未来值"变成一个**自监督**目标（就像 AlphaZero 的辅助 aux 头之于
`HP_self`/`HP_enemy`，`docs/value_net_retrain_v1_20261101.md` §1.1 的 `aux2` 已经证明这类辅助头
能学到东西：`aux_self` R²≈0.4-0.5）。它的价值是**给中间表征一个"记账轴"**，
从而让 §5.1/§5.2 的决策标签更容易被拟合——但它**不改变输入**，所以不违反立场。

### 5.4 观测必须先补一条原始量：**塔 HP**

这是**任何监督都救不了的前提**：我们的 board 有塔的等级/攻击范围/冷却/伤害，
**唯独没有 HP**；stats 也没有。而 `salvage` 完全由 (type, HP) 决定 ⇒
**当前网络在信息论上不可能算出"这堆塔能换多少钱"。**

补法（只加原始量，不加派生特征）：

```
board 新通道：tower_hp_ratio = hp / max_hp        （我方/敌方各一通道，或合并 + 符号）
可选：tower_count 已在 stats；如需"下一座的价格"，让网络从 tower_count 自己推（价格是确定函数）
```

不建议直接加 `salvage` / `equity` 通道——那是把亚军的答案抄进输入，等于放弃 Bitter Lesson。

### 5.5 怎么知道"真的学出来了"（判据，可先写死再跑）

1. **金币的边际价值曲线**：固定局面扫 `coins = 0,15,30,45,60,75,90,120,200,400,600`，
   取 Q(s,HOLD) 的斜率。**学到**的判据：∂Q/∂coins > 0 且**在 90 附近没有断崖、在中高财富段变缓**
   （凹性），并且**斜率对"是否够放闪电"呈条件依赖**（这正是我们历史上做错的地方：
   `docs/coin_multifeature_correction_20261102.md` 证明以前只扫了 `stats[22]` 一个编码）。
2. **建塔/升级/闪电的价签**：对同一 s，`ΔQ(建塔) ≈ −(评估器成本 + 摩擦)`。
   亚军的实测价签是 §3.1/§3.4：建塔 −16（评估器）、−96（含摩擦）；升级 −43/−123；闪电 −286/−366。
   学生如果学出了**同一量级**的价签（尤其"闪电比建塔贵一个量级"），说明它内化了
   "消耗品 vs 资产"的区别。
3. **凹性 / 财富依赖的可证伪预测**：实测老师的建塔 gap 随财富**变负**
   （eq<200 时 **+4.3** → eq 600-800 时 **−22.1**，§3.4 的补充表）。所以学生模型应该重现
   **"Δ_建塔(s) = Q(s,建塔) − Q(s,HOLD) 随 (eq, tower_count) 单调变负"**；
   同时 `∂Q(s,HOLD)/∂coins` 的斜率应在 `eq≈400` 附近**从 ~10 分/币降到 ~8 分/币**
   （这是 §1.4 折点的直接检验，实测老师就是 10.00 → 8.00）。
   两条都必须在训练前写进预注册——**先预测再验**，不要事后解释。
4. **不用手写项也能复现风格**：把 `hold_bonus` 从我们系统里彻底删掉（本来也没有），
   只在搜索阶段用**学出来的 Q**；如果 HOLD 占比能到 60-80% 而胜率不降，说明"稳健"是学出来的。

### 5.6 建议的落地顺序（成本从低到高）

| 步骤 | 内容 | 成本 | 依赖 |
|---|---|---|---|
| 1 | **补 tower HP 通道**（board +2ch）并重训现役值网 | 小（1 次重训） | 无 |
| 2 | 用 §5.2 清洗后的**排序蒸馏**（只在花钱类动作内部学排序） | 中（离线数据已在盘上） | 1 |
| 3 | §5.1 的**配对反事实 Q 标签**（采样 ~2-5k 决策点 × 5 臂 × 16 rollout） | 中（并行 rollout） | 1 |
| 4 | §5.3 的 `salvage` / `Δeq` 辅助头 | 小 | 1 |
| 5 | 探针（§5.5）作为**验收**，不通过就回到 2/3 调标签 | — | 2/3 |

⚠️ 一条纪律：**不要把 §5.1 的标签和 §5.2 的老师混在一起当"同一个真值"**。
前者是"如果按我们的 rollout 政策走，8 回合后谁更好"（**我们自己的**真值，随政策漂移），
后者是"亚军的策略偏好"（含它自己的手写项与 rollout 噪声）。两者可以**分开训两个头**再在
部署时仲裁（我们已有 `s2_mix`/`class_prior` 这种仲裁基建），而不是拼进一个回归目标。

---

## §6 复现

```bash
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8

# 本文 §1.6 / §2.4 / §3.4 的全部数字（幂等、只读、约 6-8 分钟）
$PY -u code/test_match/runnerup_econ_plan_analysis.py --limit 12 \
    --out match_results/runnerup_econ_20261105/plan_analysis.txt

# 落地单条的 plan dump 日志（每局一份；文件名 = ai<slot>_runnerup_seed<seed>.stderr.log）
# 需要环境变量 ANTGAME_CPP_BASELINE_DEBUG=plans（lure_strategy_v4_core_format.hpp:27-43）
```

产物：
- `match_results/runnerup_econ_20261105/plan_analysis.txt`（汇总）
- `match_results/runnerup_econ_20261105/run.log`（运行日志）

---

## §7 最终三句话

**① 等价金币 = `coins + tower_full_salvage_value(己方全部塔)`**，回收值是
`⌊0.9 × 对应价格 × hp/max_hp⌋`（降 level-2 满血 180、降 level-1 满血 54、拆 Basic 用 `0.9·cost(n−1)·hp/10`），
算法是"先把每座塔逐级降到底、再按 HP 降序卖"，由此得到恒等式 **salvage ≈ 0.9 × 累计投入**；
进终点分时走**单折点分段线性** `S(eq)=10·min(eq,400)+8·max(0,eq−400)`
（连续、斜率 10→8、**没有阶梯**），终点分 = `200·base_hp + S(eq) − worker_threat − combat_threat`；
实测亚军决策点上 eq 中位 **498**、**61% 的 plan 行在折点之上**（我们自己的 bot eq 中位只有 115 ⇒ 折点几乎不开），
经济项占它终点分的 **23.5%**（其中塔回收 14.0%）。

**② `hold_bonus=80` = "任何非 HOLD 动作统一 −80 分"**，注入点是唯一那条空 op 的
`base_hold+lure_hold`（`root_plans.hpp:295-308`，`base_heuristic=80`），
打分链是 `arm_score = mean_rollout_score + heuristic`（**同时进 UCB 的均值**）；
80 分 = **8 币 / 0.4 血 / 与 UCB 探索项同量级**，而同回合 `|top1−top2|` 中位只有 **73 分** ⇒
**抹掉这 80 分，47.3% 的决策立刻从 HOLD 翻成花钱/卖塔**（实测 2,907/6,144，反向 0 次）；
而且因为它进 UCB 均值，HOLD 还会**多占 6 倍的 rollouts**（中位 600 vs 100；闪电臂只有 4）——
所以它对"花钱"的压制是**双通道**的（均值 −80 + 证据量 −83%~−99%）。
它和评估器组合成"花钱决策"的方式是**分工**：因为回收值让"钱→塔"只损失 10%、而"钱→闪电"损失 100%，
评估器对建塔几乎中立（实测 建塔 rollout 分差中位 **−16**，正好是手续费），
真正的门槛全由 80 提供（建塔 15+80=95 分、升 L1 140、升 L2 280、闪电 720+80=800）；
另有 4 道硬门做"跨档"：塔数上限 2（"富了多建"两个参数都是 2 ⇒ 死）、
`eq≥250 ⇒ C1 升狙击 +100/+400`（唯一一条带财富门槛的升级正先验）、花完剩 >100、
EMP/升蚁要 `eq≥1000`。

**③ 我们缺的经济量**：观测里 **塔 HP 完全没有**（board 只有 presence/level/range/cd/damage），
所以 `salvage`、`equivalent_money`、折点、手续费在**信息论层面不可表示**，
而标签又只有血差家族（9 个臂全是 `HP` 派生）⇒ "钱锁在塔里（实测份额 73%）"在我们的 (输入, 标签) 里
**同时缺席**；"花完还剩多少"其实不缺（我们的候选先 apply 再评估），缺的是**监督**。
要让 ML 自己学出来，正确的"决策级监督"是三条：
(a) **同状态配对的反事实 Q 标签** `Δ(s,a)=y(s,a)−y(s,HOLD)`（y 用纯结果价值、h=8 的 rollout），
把 10% 手续费/价格阶梯/HP 折扣交给引擎去教、把信用分配从"一局"缩到"一次动作 + 8 回合"，
并天然消掉我们历史上"建塔<HOLD 是选择偏差"的混杂；
(b) **老师搜索排序的 listwise/pairwise 蒸馏**（亚军 plan 级 dump 已在盘上，~6-7M 条同状态多动作样本），
但**只能用去掉 heuristic 的 `score_before_heuristic` 排序**，否则会把那 80 分当成真理学进来；
(c) **只把 `salvage`/`Δeq` 当辅助预测头的标签、绝不当输入**，同时**必须补一条原始量 tower HP**
（这不是特征工程，是补信息）。验收判据要事先写死：扫 `coins` 看 Q 的凹性/条件依赖、
看建塔/升级/闪电的价签是否重现"闪电比建塔贵一个量级"、以及删掉一切手写摩擦后
HOLD 占比能否自然长到 60-80% 而胜率不降。
