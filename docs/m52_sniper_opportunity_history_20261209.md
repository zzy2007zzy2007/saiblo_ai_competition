# M52 / PPO 的 SNIPER（L2）机会审计

日期：2026-12-09。只读复盘历史训练、诊断与实际 C002 对局轨迹；未改代码、未启动训练或比赛。

## 结论

SNIPER 的主要障碍不是“PPO 看见合法 SNIPER 后仍不肯选”。它需要先把 BASIC 升成 QUICK（类 5，花 60），之后在另一个己方决策点持有 QUICK 且有 200 币（类 8，花 200）。常规自对弈/部署的金币与塔型经常错开，导致类 8 根本不可用。C002 对 runner-up 的实际轨迹里，己方有 QUICK 的 36 个决策点金币只有 2–65，故合法 SNIPER 机会为零；runner-up 则有 158 个合法机会并实际升了 91 次，且其样本里的 L2 全为 SNIPER。

历史偏置训练能制造 L2，但也制造了等待/攒钱行为；撤去偏置后仍没有证据表明策略能自发复现。晚期 C002 是不同的 M52 搜索策略，不能把较早 PPO 诊断直接当成其行为证据。

## 动作语义与可用条件

动作类映射见 [`ppo_v3_pos.py`](../code/my_ai/az_intent/ppo_v3_pos.py) 与 [`decoder.py`](../code/my_ai/decoder.py)，升级树和价格见官方源码 [`constants.py`](../Ant-Game/SDK/utils/constants.py)（官方子模块保持未改）：

| 类 | 实际边 | 含义 |
|---|---|---|
| 0 | 新建 → BASIC | BUILD 永远造 BASIC |
| 5 | BASIC → QUICK | L1 前置，60 币 |
| 8 | QUICK → SNIPER | L2，200 币，且必须是直接子类型 |
| 13 | BASIC → PRODUCER **或** PRODUCER → PRODUCER_FAST | 双语义；不能把类 13 的总数全算成 L2 |

因此“教 SNIPER”最少需要覆盖类 5 的造 QUICK 步骤和之后的类 8 决策；单独提高类 8 的概率不可能在无 QUICK 塔时产生机会。合法性还受同回合不能对同一塔连续升级两次的约束。

## 反事实：可升时 SNIPER 确有价值，但样本分布有限

[`diag_l2_upgrade_value_20261122.md`](diag_l2_upgrade_value_20261122.md) 从真实 M48 C++ 对局回放构造逐点反事实：16 局回放终局 HP 与结果逐位相符；16,250 个双方决策点中有 338 个决策点出现合法 L2 候选，共 1,020 个“状态×升级目标”样本。每个样本检查场上己方 L1 母塔、升级树直接子类型、200 币及 `can_apply_operation`，并验证操作确实改变了状态。

| L2 目标 | 样本 n | 双方 HOLD 后的 HP 差 Δ | 脚本策略继续、200 币有机会成本的 Δ |
|---|---:|---:|---:|
| SNIPER（QUICK→SNIPER） | 110 | +2.30 ± 0.45 HP | +2.99 ± 0.78 HP |
| 其余可测 8 种 L2 合计 | 910 | 各类见原文 | 多数为负；合计 combat 非 SNIPER 910 项为 −0.81 ± 0.16 HP |
| Producer L2 | 0 | 无法估计 | 无法估计 |

± 为逐样本标准误；按局聚类后 SNIPER 分别为 +4.16 ± 0.65、+4.79 ± 1.15，但只有 16 局。主样本 1,020 项里 987 项来自 runner-up 座位；我方只有 33 项、且全来自 1 局，故不能把主点估计外推成我方真实策略的期望收益。自对弈交叉检查仅 48 项、全部落在同一局，也只可作方向参考。Producer L2 的 n=0 是可达性缺失，不代表价值为零。该实验回答的是“在这些合法状态里强行施加此升级会怎样”，不是“PPO 会不会学会选择它”。

## 历史 PPO：偏置能诱发，常规策略未内化

- **早期动作表达缺陷（2026-10）**：[`prereg_20261007_force_upgrade.md`](prereg_20261007_force_upgrade.md) 记录旧 class+position 解码把 0–15 都解成 BUILD，不能表达正确的 `(tower_id,target_type)` 升级操作。正确参数的手写强制操作可以升塔。这是当时“从不升级”的一项实现根因；不能直接代表修复后的 PPO。
- **学习/动作率诊断（2026-11-22）**：[`diag_upgrade_availability_20261122.md`](diag_upgrade_availability_20261122.md) 的 16 局 M48 回放里，类 1–15 任一升级在 4,009/8,125（49.3%）个决策可用，但 PPO masked argmax 只在 157/4,009（3.9%）选升级；部署实际执行 36/4,009（0.9%），其中 121/157 个升级 top-1 决策后来被 `FlatRolloutGreedy` 否决成 HOLD。该分布里类 8 在 8,125 个决策中**从未可用**。这是旧 PPO/top-1+第二阶段执行栈的证据，不等同于 C002。
- **课程式 goal-bias / 目标抽样**：11 月的 A1 系列对目标类加 logit 偏置，并给 SNIPER 同时抬父类 5，以帮助先造 QUICK；HOLD 偏置用于等钱。E34c 最强设置在 1,317 个偏置局有 1,443 次 L2、其中 1,067 次 SNIPER；无偏置组为 0/1,595 局。偏置局 L2 出现率 57.9%，不说明撤掉偏置后已学会。
- **奖励辅助与两阶段探索**：E21（[`e21_both_long_20261123.md`](e21_both_long_20261123.md)）36 iter 后停止，aux reward + goal-bias 有偏局发生 154 次 L2、无偏局仍 0/564；184 个 SNIPER 目标局发生 60 次 L2，但只有 26 次是 SNIPER，其余为其他 L2。有效奖励剂量除 iter0 标定 5% 外，中位数约 0.39% 的 advantage 标准差，故不能据此判定稳定内化。
- **重要实现混杂**：[`audit_count_mode_20261127.md`](audit_count_mode_20261127.md) 发现 E30b count 退火把偏置剂量乘了两次，SNIPER 目标类实际 +95.34 logits，而设计值约 +7.22（约 13.2 倍）；日志记录的是未重复放大的值。因而 E30b “L2 学不会”的结论应撤回。E34c 的结果也应读作“干预下能做到”，而不是干净的偏置剂量因果估计。
- **后续 PPO 机会回放（2026-12-03）**：[`plan_hybrid_l2_opportunity_replay_20261203.md`](plan_hybrid_l2_opportunity_replay_20261203.md) 对五种 hybrid PPO 配方重采并逐操作回放，合计 143,870 决策、948 次 coins≥200；但这些时刻都没有己方 L1 母塔，因此合法 L2 决策及合法候选操作数均为 0。其结论是“样本没有机会”，不是 PPO 拒绝了机会。

历史中未找到已完成的 SNIPER 专家演示/监督 bootstrap 实验。2026-10-05 的 [`prereg_20261005_reserve_upgrade.md`](prereg_20261005_reserve_upgrade.md) 只提出：若手写 reserve-up 诊断臂有效，再尝试把规则蒸馏到类头；那不是已完成的 PPO 证据。

## C002（当前 M52）真实对手轨迹：机会由经济状态决定

针对“最新 M52 是否用 SNIPER”，用现有 C++ 对局日志回放实际操作。runner-up 轨迹含 seeds 7–22、两座位共 32 局：seeds 7–14 来自 `match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16/`，seeds 15–22 来自 `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203/`。champion 轨迹为 seeds 15–30 两座位 32 局，目录 `match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203/`。两批均从初始确认 C++ 状态开始，按每个 p0/p1 操作块推进；在己方操作前检查 coins、自己的塔型/等级及 `TOWER_UPGRADE_TREE` 直接子型的 `can_apply_operation`。实际 L2 以操作目标塔 ID 与操作后的塔型核对；终局基地 HP 与每个 `RESULT` 比对。两批终局 HP 均验证通过。此次 census 是临时只读脚本，未提交独立复现器；匹配驱动命令和 C002 固定配置分别见 [`experiment_log.md`](experiment_log.md) 中 2026-11-28 与 2026-12-03 的对应记录，以及 [`battle_config_registry.md`](battle_config_registry.md) 的 C002。

| 对局分布 / 视角 | 决策点 | 关键机会与执行 |
|---|---:|---|
| C002 对 runner-up，C002 自己 | 16,338 | coins≥200 有 3,982；合法任意 L2 116（HEAVY 114、MORTAR 2）；有 QUICK 仅 36 次，金币范围 2–65，合法/执行 SNIPER 均 0 |
| runner-up 对 C002 | 16,338 | 有 QUICK 490 个决策点，合法 SNIPER 158 次，实际 SNIPER 91 次；该样本里的实际 L2 共 91 次且全为 SNIPER |
| C002 对 runner-up 的两步前置状态 | — | 961 个决策（分布于 15/32 局）同时有 coins≥260 且可合法 BASIC→QUICK：461/10 局在 seeds 7–14，500/5 局在 seeds 15–22 |
| C002 对 champion，C002 自己 | 16,263 | coins≥260 且可合法 BASIC→QUICK 有 183 个决策、5/32 局；有 QUICK 的 50 个决策金币最高 123，合法与实际 L2 均 0 |
| champion 对 C002 | 16,263 | 有 QUICK 的 4,282 个决策金币最高 186，本 32 局样本没有合法或实际 L2；不要外推成 champion 在其他局/版本也不升级 |

coins≥260 且 BASIC→QUICK 可用是一个**两步潜在窗口**：花 60 升 QUICK 后，理论上还剩至少 200 可用于以后一次 SNIPER 升级；它不保证钱会留到下一己方回合，也不代表类 8 当下可用。表中是状态计数，不是成功升级概率。

对 runner-up 的 15 局中，C002 第一次出现该两步窗口的回合中位数是 236（范围 162–442）。同一批 32 局里，runner-up 每局都升级了至少一座 SNIPER，首次执行回合中位数是 211（范围 100–398）。剩余有效回合数可能影响投资价值，复测时应保留回合分层。

在全部 961 个 C002 两步窗口，用 C002 的 E3/iter0150 动作类 checkpoint 和实际 `PpoMenu.class_probs` 重算合法类排序。BASIC→QUICK（类 5）**从未排第一**，排第 2/3/4/5/6 的次数分别为 55/484/367/51/4；其 masked softmax 概率的中位数为 0.429%。首选拆塔 754 次、升 HEAVY 138 次、闪电 57 次、建塔 10 次、升 MORTAR 2 次。作为 top-1 类菜单的结果，QUICK 前置动作在这 961 个局面都没有进入常规位置搜索。这些窗口集中在 15 局，计数用于描述菜单覆盖，不当作独立样本，也不证明先升 QUICK 就能提高胜率。

## 未检验的路与下一步判据

1. 若要验证 PPO 能否学会 SNIPER，应分别记录每一步的 `coins`、QUICK 塔 ID、class-5/8 可用性、采样概率/选择与后续实际操作；只统计 `upg_l2` 或类 13 会混淆机会和行为，也会把 Producer root 算错。
2. 做一条显式可达性训练/评估支路：先给到 `coins≥260 + BASIC` 的状态，检验 BASIC→QUICK 后在独立后续决策保留 200 币的概率，再测 QUICK→SNIPER；训练奖励应只作用于真实 legal opportunity 下的目标边，并用撤去辅助项后的固定评估分布验证是否内化。
3. 对训练效率，可比较机会条件类级监督/专家演示与简单的两阶段状态 curriculum；历史里只见到手工 bias/奖励，未找到这两种方案完成后的结果。若做，对照必须报告每类 legal-opportunity denominator，尤其分开类 13 的 BASIC→PRODUCER 与 PRODUCER→PRODUCER_FAST。

**范围限制**：这是跨日期、策略与对手分布的历史审计；反事实 M48、历史 PPO、C002 M52 和外部对手计数不能合并成同一个策略效果估计。它支持“PPO多次没有机会达到 class 8”，不支持“PPO 一旦有机会也学不会”。
