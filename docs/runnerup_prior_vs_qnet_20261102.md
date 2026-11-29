# 亚军"先验 / HOLD 阈值"机制核实 + 与我们 Q 网的对比（2026-11-02）

> 目标：核实亚军 `cpp_lure_v4` 是否真有「升级成某两种塔加分」和「非 HOLD 需 rollout 分高于
> HOLD 阈值才释放」两个机制；再和 `docs/qnet_action_gradient_20261102.md` §5 的 Q 网行为
> （建塔 < HOLD 0%、升级 > HOLD 75%）做同/异对比，最后判断是不是"经济平衡手工编码 vs
> 学出来的隐式偏好"的同一件事。
>
> 源码目录：`其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/`（git 子模块，
> HEAD `eee5619`）。以 `include/antgame_ai/lure_strategy_v4_params.hpp` 为**当前参数真源**
> （README.md §"当前状态说明" 明说"当前 v4 参数以 params.hpp 为准"）。

---

## §1 亚军先验 / HOLD 阈值机制的核实结果

### 1.1 先给结论（一句话）

- **机制 ②（HOLD 阈值）确实存在且生效**：`hold_bonus = 80.0`，加在 HOLD 计划的先验上，
  等价于**给所有非 HOLD 动作统一减 80 分**。
- **机制 ①（升级成某两种塔加分）代码里存在，但默认被关闭**：`producer_upgrade_bonus=200`
  （升级成 Producer 生产者塔）、`medic_upgrade_bonus=1000`（升级成 ProducerMedic 医疗塔），
  但整个分支被 `enable_producer_medic_branch = false` 关死，**实际部署的 AI 从不执行它**。

### 1.2 打分公式（理解两个机制的底座）

`lure_strategy_v4_params.hpp:36-41` 注释明确：

```
root_score(plan) = mean_rollout_score(plan) + plan_heuristic(plan)
plan_heuristic = base_heuristic + lure_heuristic + lightning_heuristic
               - operation_penalty - followup_plan_penalty
```

实现落点：

- `root_plans.hpp:223-224`：`heuristic = base_heuristic + lure_heuristic + lightning_heuristic - operation_penalty - followup_penalty`。
- `evaluation.hpp:191-195`（UCB 臂均值）与 `evaluation.hpp:475`（最终分）：
  `mean_score = mean_rollout_score + plan.heuristic`。
- `evaluation.hpp:479-485`：按 `mean_score` 降序，**第一名**即被选中（`decision.hpp:45` 的
  `final_ops = evaluated.front().plan.ops`）。**没有单独的"释放门槛 if"**——所谓"释放"就是
  "非 HOLD 的 mean_score 排到 HOLD 前面"这一 emergent 结果。

### 1.3 机制 ②：HOLD 阈值 = `hold_bonus = 80.0`（生效）

- **常量**：`params.hpp:40` → `double hold_bonus = 80.0;`。
  （⚠️ `README.md:73` 写的 `hold_bonus=60.0` 是**过期值**；子模块 commit `e58ec8d`
  "Finalize v4 tuning parameters" 把 `60.0 → 80.0`，README 没同步。）
- **注入点**：`root_plans.hpp:295-308`。当 base 或 lure 有 HOLD 候选时，生成唯一一个
  HOLD 计划 `base_hold+lure_hold`，`ops={}`（空操作），并把 `base_heuristic = hold_bonus`：
  ```cpp
  add_plan("base_hold+lure_hold", ..., {},
           v4_lure_config().hold_bonus,  // base_heuristic = 80
           0.0, 0.0, false, long_eval_horizon, {});
  ```
  于是 HOLD 计划 `heuristic = 80`，`mean_score = mean_rollout_score(HOLD) + 80`。
- **是否等价于"给非 HOLD 统一减分"**：**是**。因为最终是 `argmax(mean_score)`，只给 HOLD
  加 80、不给别人加，数学上严格等价于**给每个非 HOLD 动作（建塔/升级/降级/诱饵/闪电）都减 80**。
  用户记忆里的"非 HOLD 需 rollout 分高于 HOLD 一个阈值才释放"= "非 HOLD 的
  `rollout分 + 自己的先验` 要 > `HOLD 的 rollout分 + 80`"；对先验为 0 的普通建塔而言，就是
  "建塔 rollout 分要 > HOLD rollout 分 + 80 才释放"。
- **量级**：终点评估里 `base_hp_weight=200`（80 ≈ 0.4 点基地血）、`money_weight=10`
  （80 ≈ 8 金币）。一个 Basic 塔造价 15 金币，所以 80 ≈ **半个 Basic 塔**的摩擦。绝对值很小
  （终点分通常是几千~上万量级），但它是**确定性**项，会在 rollout 噪声里系统性把接近的
  决策翻向 HOLD——这正是"花钱前先掂量值不值"的编码方式。

### 1.4 机制 ①：升级成 Producer(+200) / ProducerMedic(+1000)（代码存在，默认关闭）

- **是哪两种塔、加多少分**：`params.hpp:52-53`
  - `producer_upgrade_bonus = 200.0` → 升级到 `TowerType::Producer`（生产者塔：不攻击，周期在相邻路径格产普通蚂蚁，`Ant-Game/README.md:148`）。
  - `medic_upgrade_bonus = 1000.0` → 升级到 `TowerType::ProducerMedic`（医疗塔：产蚁 + 每 4 回合给前线两行内己方蚂蚁治疗至满血并附 1 层紧急回避，`Ant-Game/README.md:151`）。
- **在哪个函数**：
  - `base_rules.hpp:113-121` `producer_medic_upgrade_heuristic(target_type)`：Producer→+200，ProducerMedic→+1000，其余→0。
  - 被 `base_plans.hpp` 在建/升 Producer / ProducerMedic 候选时调用（例：`base_plans.hpp:118/194/344/351/387/514/521/557`），作为该计划的 `heuristic`。
- **⚠️ 关键：默认关闭，部署版不生效**：
  - `params.hpp:50` → `bool enable_producer_medic_branch = false;`
  - `base_rules.hpp:77-81` `producer_medic_branch_enabled()` = `enable_producer_medic_branch && c1_has_sniper && equivalent_money_excluding_c1_sniper > 300`。
  - 由于开关是 `false`，`base_existing_upgrade_targets / base_build_upgrade_targets` 里
    `if (producer_medic_enabled) out.push_back(Producer)` 永不触发，Producer/Medic 候选
    **根本不会生成**，+200/+1000 从没被加进任何计划。
  - git 佐证：子模块 `git log -S enable_producer_medic_branch` 显示该行在 commit `2508924`
    "Checkpoint v4 simulation performance analysis" 以 `false` 引入，此后**从未改成 true**。
    ⇒ 这是**实验性死代码**，不是亚军实际用的先验。

### 1.5 顺带核实：真正"生效"的手写先验/惩罚清单

用户只问了两条，但为避免误判"亚军 = 只有 HOLD 阈值"，把 `params.hpp` 里**生效**的相关项列全：

| 项 | 值 | 位置 | 语义 |
|---|---|---|---|
| `hold_bonus` | **+80** | root_plans.hpp:302 | HOLD 加 80（= 非 HOLD 减 80） |
| `sniper_downgrade_penalty` | −400 | core_values.hpp:28-30 | 降级/卖 Sniper 罚 400 |
| `producer_downgrade_penalty` | −200 | core_values.hpp:31-33 | 降级 Producer 罚 200 |
| `medic_downgrade_penalty` | −800 | core_values.hpp:34-36 | 降级 ProducerMedic 罚 800 |
| `money_decay_threshold` / 权重 | 400 / 10→8 | params.hpp:69-70 | 金币边际价值递减 |
| `c1_quick_trans_bonus` | +100 | terminal_eval.hpp:40 | 富(C1 有 Quick/Double)加 100 |
| `c1_sniper_trans_bonus` | +400 | terminal_eval.hpp:42 | 富(C1 有 Sniper)加 400 |
| `c1_build_bonus` / `c1_heavy_bonus` / `c1_heavy_side_trans_bonus` | 0 | params.hpp:43-45 | **建塔/重塔无加分**（注意） |

> 注意：**建塔没有任何正先验**（`c1_build_bonus=0`），只有 HOLD 的 +80 在"挤"它；升级除了
> 被关掉的 Producer/Medic 也**没有正先验**。所以亚军的"偏向 HOLD"是**动作无关的统一摩擦**，
> 并不特别歧视建塔、也不特别鼓励升级——这点和第 2 节对比时很关键。

---

## §2 和我们 Q 网行为的相同 / 不同

> Q 网数据出处：`docs/qnet_action_gradient_20261102.md` §3.1（∂Q/∂a）与 §5（逐回合 Q(动作) vs Q(HOLD)）。

### 2.1 相同点：两者都在"压低非 HOLD / 偏向 HOLD"

- 亚军：`hold_bonus=+80` 给 HOLD，等价于**所有**非 HOLD 统一 −80。
- Q 网：HOLD 通道 ∂Q/∂a = **+0.0076**（terminal 臂，正），建塔 ∂Q/∂a = **−0.0070**（负）；
  §5 建塔回合 **Q(建塔) < Q(HOLD) 0/20 = 0%**。两者方向一致：**都认为"不动作（攒钱）比建塔更值"**。
- 换句话说，"HOLD 白拿一点价值"这件事，亚军用一行常数写死，Q 网从终局标签里也独立学出了
  同一个方向。

### 2.2 不同点 1：显式常数 vs 隐式学出来的偏好

- 亚军的阈值是**手写常数** `hold_bonus=80`，透明、可调、可审计，作用对象明确（HOLD）。
- Q 网的偏好是**从 terminal 标签学出来的隐式偏导**，没有显式的"HOLD 加多少分"；它是
  `action_mlp + q_head` 的参数在标签监督下长出来的。两者机制层面不同：一个是先验，一个是
  学出来的条件统计。

### 2.3 不同点 2：统一（对称）vs 分动作（非对称）——这是最本质的区别

- 亚军的 `hold_bonus` 是**动作无关的统一摩擦**：建塔、升级、降级、诱饵、闪电**一律** −80。
  它**不特别歧视建塔**（`c1_build_bonus=0`，建塔先验就是 0），**也不特别鼓励升级**
  （升级先验也是 0，除被关掉的 Producer/Medic）。亚军视角里"建塔 vs 升级"完全靠 rollout 分
  说话，HOLD 阈值对两者一视同仁。
- Q 网是**分动作的非对称偏好**：§5 建塔 0% 同意、升级 75% 同意；§3.1 建塔 −0.0070、
  MORTAR 升级 +0.0263、PRODUCER 升级 +0.0093、闪电 +0.0402。它**单独压建塔、单独抬升级/闪电**。
- 所以用户观察到的"升级 > HOLD 75%、建塔 < HOLD 0%"这个**不对称**，**不是**亚军
  `hold_bonus` 能解释的（那会对称地压两者）；它更像 Q 网学出来的**动作级条件偏好**，与亚军的
  "统一减分"是不同形状的东西。

### 2.4 不同点 3："升级加分"的语义差在哪

- 亚军（若开启）：是**对特定两类塔**（Producer +200、ProducerMedic +1000）的定点加分——
  语义是"把钱投进**经济/辅助塔**特别值"。
- Q 网：是**对升级类的整体正偏导**，且内部不齐（MORTAR 恒正且不小 +0.026，PRODUCER 小正
  +0.009，HEAVY/QUICK 近零或负）。它学到的不是"某两种塔特别值"，而是"升级这个动作总体上
  比建塔值、比 HOLD 略值"的**统计倾向**（而且 MORTAR 才是最大受益者，不是亚军钦点的
  Producer/Medic）。
- 一句话：亚军的先验是"点"（点名两座塔），Q 网的是"面"（整类动作的边际倾向）。

---

## §3 是不是"同一件事的两种表达"？——半对半不对

### 3.1 对的部分：两者都是"花钱前先掂量"的经济摩擦

亚军整套手写评估本质是一台**手工经济平衡机**：

- `hold_bonus=+80` = "动作默认要付出半个 Basic 塔的机会成本，值不回就别动"；
- `money_decay_threshold=400、权重 10→8` = "金币边际价值递减"；
- 降级惩罚（Sniper −400 / Producer −200 / Medic −800）= "别贱卖值钱资产"；
- （关掉的）Producer/Medic 加分 = "投资经济塔划算"。

Q 网从 terminal 标签里长出的"建塔 < HOLD、闪电最值"同样是**经济/机会成本**方向的判断。
所以用户说的"花钱太多攒不到闪电"和亚军的"花钱前先掂量"在**方向上确实指向同一件事**：把
"花钱的动作"相对"攒钱/放闪电"压低。

### 3.2 不对的部分（三个关键差异）

1. **亚军的摩擦是"动作无关"，我们的病是"动作有关"**。亚军 `hold_bonus` 对称压一切非 HOLD；
   而我们的症状是**只有建塔被压、升级不被压**（0% vs 75%）。若只是"统一减分"，升级也会被压，
   但数据不是这样。⇒ 亚军机制解释不了我们的"建塔 vs 升级不对称"。
2. **亚军没有"攒钱放闪电"这条显式先验**。它的闪电是"cd==0 时单独生成闪电臂、单独预算、靠
   rollout 反事实打分"（`lightning_plans.hpp:43-70` + `rollout_score.hpp:114-123`），并不存在
   "金币 ≥ 90 才放闪电"或"攒钱挤占闪电"的手写条件。它的经济摩擦是**泛化的"别乱花钱"**，
   不是**专门的"攒 90 币放闪电"**。而我们 Q 网明确学出的最强信号恰恰是"闪电最值钱"。
3. **编码渠道不同、可信度不同**。亚军是先验（确定、透明、可调）；Q 网是 terminal 标签下的
   隐式条件统计，`docs/qnet_action_gradient_20261102.md` §4.2 已论证它可能是**选择偏差产物**
   （terminal 一局一值、建塔多发生在劣势局），"建塔 < HOLD"本身可能就是偏差，不是干净的
   经济判断。亚军的先验是"作者认为该这样"，Q 网的偏好是"数据碰巧长这样"——两者不能互换。

### 3.3 一句话回答

> 是"同一方向（压低花钱动作、偏向攒钱）"，但**不是同一件事**：亚军用一条**动作无关的
> 手写常数**（`hold_bonus=80`）实现"花钱前掂量"；Q 网用**动作相关的、可能有偏差的**隐式偏好
> 实现"建塔 < HOLD、闪电最值"。形状（对称 vs 非对称）和来源（先验 vs 标签统计）都不同。

---

## §4 启示（能从亚军机制里落地什么）

1. **把"花钱摩擦"从"靠网络学"改成"显式先验"——最便宜、最该抄的一条**。
   亚军用一行 `hold_bonus` 就实现了我们 Q 网靠整网参数才"碰巧"学出来的"建塔 < HOLD"，而且
   透明、可调、无选择偏差。我们可以在**搜索/打分阶段**加一个显式的 HOLD 偏置（或对所有
   非 HOLD 减一个常数），而不是指望值网/Q 网从标签里长。这是把"隐式偏好显式化"的最短路径。

2. **"等价金币 + 边际递减"是 Q 网当前最缺的特征**。
   亚军的终点评估核心是 `own_equivalent_money_score(coins + tower_full_salvage_value)`，
   并在 400 处把权重 10→8（`terminal_eval.hpp:93-99`）。我们 Q 网只吃终局血差标签，**没有
   "钱 + 可回收塔值"这一经济输入**，所以学不到"花钱挤占攒钱"的跨期代价（§4.2 已诊断）。
   把 `coins + tower_full_salvage_value`（带边际递减）作为一个显式特征喂进值网/Q 网，是
   一个具体、可落地的经济信号补丁。

3. **"别贱卖值钱资产"的降级惩罚也值得抄**。
   亚军对 Sniper/Producer/Medic 降级各罚 400/200/800（`core_values.hpp:22-56`）。我们的动作
   分布里**降级占 18.5%（第二高频）**（`qnet_action_gradient_20261102.md` §1.2），而且 Q 网
   对降级的判断方向不稳定（§3.1）。给"卖高级塔"加一个显式负先验，可能直接压低我们过度
   清算资产的行为。

4. **"点名两座经济塔"的先验对我们的数据是错位的，不要照抄塔型**。
   亚军钦点的 Producer/Medic 加分本身是**关掉的死代码**（§1.4），而且我们 chosen 数据里的
   升级只落在 HEAVY/QUICK/MORTAR/PRODUCER 四类、**没有 Medic**。真要加"经济塔加分"，应基于
   **我们自己的数据**（当前 Q 网已经指向 MORTAR +0.026、PRODUCER +0.009），而不是抄亚军的
   Producer/Medic 点名。

5. **审计对手机制时，必须查"开关是否真的开着"**。
   这次最意外的发现是：用户记得的"升级加分"机制**代码在、但 `enable_producer_medic_branch=false`
   从未被打开**（git `-S` 追溯只有一次 `false` 引入）。下次从对手源码抄机制，先确认它是不是
   死代码，否则会把"对手没用的实验"当成"对手的强度来源"。

---

## 附：关键源码定位速查

| 机制 | 常量 | 注入函数 | 关键行 |
|---|---|---|---|
| HOLD 阈值 | `hold_bonus=80.0` | `generate_root_plans` 的 `add_plan("base_hold+lure_hold", …, hold_bonus)` | params.hpp:40；root_plans.hpp:295-308 |
| 最终打分 | `mean_score = rollout + heuristic` | `evaluate_root_plans` | evaluation.hpp:191-195, 475, 479-485 |
| 升级加分(关) | `producer_upgrade_bonus=200`, `medic_upgrade_bonus=1000` | `producer_medic_upgrade_heuristic` | params.hpp:52-53；base_rules.hpp:113-121 |
| 分支开关(关) | `enable_producer_medic_branch=false` | `producer_medic_branch_enabled` | params.hpp:50；base_rules.hpp:77-81 |
| 降级惩罚 | Sniper −400 / Producer −200 / Medic −800 | `downgrade_operation_penalty` | core_values.hpp:22-56 |
| 终点评估 | 血*200 + 等价金币(10→8) − worker/combat threat | `evaluate_terminal` | terminal_eval.hpp:393-445 |

---

## 最终三句话

1. **亚军两个机制**：①"升级成某两种塔加分"代码里**有**——Producer +200、ProducerMedic(医疗塔)
   +1000，在 `producer_medic_upgrade_heuristic()`，但被 `enable_producer_medic_branch=false` **默认关闭，
   部署版从不生效**；②"HOLD 阈值"**确实生效**——`hold_bonus=80.0` 加在 HOLD 计划上
   （`root_plans.hpp` 生成 `base_hold+lure_hold` 时注入），等价于**给所有非 HOLD 动作统一减 80 分**。
2. **和 Q 网的同/异**：相同点是两者都"压低非 HOLD、偏向 HOLD"（我们 Q 网建塔 < HOLD 0%、HOLD ∂>0
   与之同向）；不同点是亚军是**动作无关的统一摩擦**（建塔/升级/降级/闪电一律 −80，不特别歧视建塔、
   不特别抬升级），而 Q 网是**动作相关的非对称偏好**（单独压建塔、单独抬升级/闪电）——亚军机制
   解释不了我们的"建塔 0% vs 升级 75%"不对称；且亚军是手写常数，Q 网是终局标签学出的隐式偏导。
3. **是否"经济平衡手工编码 vs 学出来的隐式偏好"同一件事**：**方向同一、机制不同**——都是"花钱前
   先掂量值不值"的经济摩擦，但亚军是泛化的"别乱花钱"（对称、透明、可调，且**没有**专门的"攒 90
   币放闪电"先验），Q 网是可能有选择偏差的"建塔 < HOLD、闪电最值"动作级统计；两者不能互换，
   但亚军的 `hold_bonus` + "等价金币边际递减"是我们可以直接抄过来显式化的经济先验。
