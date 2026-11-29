# 计划：per-decision 臂的两个行为/机制统计（2026-11-07）

> 目标：回答"**能放闪电却不放**"和"**闪电/建塔/升级各值几只蚂蚁**"两件事。
> 只读分析，零训练、零新对局。数据 = `match_results/sparse_ucb_perdecision_vs_percandidate_ab_20261107/`
> 的 16 局配对局（seeds 100..107 × 2 座位，`seed*_p*.log`；后缀 = A(per-decision) 坐的座位）。

## 1. 数据可行性（先验证，再统计）

这 16 个 `.log` 是 `match_via_sdk.py` 的 verbose trace 而不是 `az_progress_*.txt`：

```
[round N] towers=[(id, player, x, y, type, hp)]
[round N] ants=[(id, player, x, y, hp, level, kind)]     ← 最多 40 只（截断只影响校验前端）
[round N] p0(...) 原文='...' -> [Operation(op_type=<...: 11>, arg0=x, arg1=y), ...]
[round N] p1(...) ...
```

`[round N] towers/ants` = **第 N 回合操作前**的局面（`match_via_sdk.py:826-838`，打印在 `rounds += 1` 之后）。
trace 里**没有金币、没有武器 CD**，所以必须 replay；但反过来 trace 里有**塔和蚂蚁**，可以当
replay 的逐回合对拍（比 `arm_salvage_gold.py` 只对金币/HP 更强）。

计划：
1. 解析 `原文='' -> [...]` 得到逐回合双方 op 历史；
2. `GameStateFacade.initial(seed, cold_handle_rule_illegal=False)` 逐回合
   `apply(0) → apply(1) → advance_round()`（与 `match_via_sdk.py:810-823` 同序）；
3. **对拍**：每回合 `towers` 全等 + `ants`（前 40 只）全等，且 `round_index == N`。要求 16 局全 0 mismatch，
   否则读数不可信；
4. A 座位从 `[bridge] AI0/AI1 spec` 里 `AZAI_SPARSE_UCB_PERDECISION=1` 的那一侧读（不靠文件名猜）；
5. 交叉校验：同一批局的 `training_history/progress/..._20261108_233842/az_progress_seed*_pd_p*.txt`
   用 `arm_salvage_gold.replay()` 再算一遍 cd==0 / coins≥90 / 放闪电次数，两者必须一致；
   再对 `summary.log` 里 runner 自己报的 `126 / 48.4%`、`83 / 57.8%` 三方对齐。

## 2. 统计 1：能放闪电的回合有多少真的放了

- 决策点口径：每个 seat 每回合一个决策点；`cd_light = weapon_cooldowns[seat][1]`，
  **能放** = `cd_light == 0 ∧ coins ≥ 90`（`SUPER_WEAPON_STATS[1].cost`），**放了** = 该回合该侧的 op 里有 `21`。
- 报两个口径，因为**点级会被长 streak 稀释**：
  - **点级** = 放了 / 能放（点）；
  - **streak 级** = 每个"连续能放"的最大区间里有没有放过。
    （关键机制事实：放完闪电立刻 `cd=15` ⇒ 火焰只能落在 streak 的**最后一个点**上，
    所以点级比例的分母里那些"还早"的点本质上不是"机会"而是"同一个机会的重复计数"。）
- A 臂为主，B 臂同口径对照；再给逐局 + 配对（以局为单位）。

## 3. 统计 2：闪电 / 建塔 / 升级各杀几只

两套口径，互相印证：

**(a) 观测口径（复核旧数）**：在真实对局里按引擎机制归因。
- 闪电：每次放电（`21` 的落点 (x,y)）在接下来的 **15 个 tick**（`duration=15`，引擎
  `game.cpp:864-876` 每 tick 对半径 3 内敌蚁 `-20` 血）中，统计"半径 3 内且 `hp ≤ 20`"的敌蚁数
  —— 与 `docs/lightning_antkill_vs_net_20261105.md` §1.2 完全同口径（旧值 3.92 / 次）。
- 塔：每个"塔·回合"，若 `cd==0`（`get_cd()=max(spd-round,0)`，`building.h:85-91`）且射程内有敌蚁
  ⇒ 记一次开火；若射程内最小敌蚁 hp ≤ 塔伤害 ⇒ 记一次必杀。⇒ 每塔·15 回合击杀、目标率
  （旧值 0.43 只/座/15 回合、目标率 25.4%）。

**(b) 反事实口径（干净、三类动作 apples-to-apples）**：以真实决策点为起点，**只改这一个动作**，
其余完全固定，在 C++ 引擎里锁步推 15/16 回合：

```
S = 决策点局面（本回合 op 执行前）
act  = S + 该回合真实 bundle
base = S + 该回合真实 bundle 去掉这一个动作 op
之后 15 回合：我方 no-op（只保留这一个动作的效果），对手照真实 op 打（两分支完全相同）
```
- 杀蚁数用**逐回合恒等式**算：`敌蚁消失 = 我方基地掉血(抵达) + 老死(age>64) + 被打死`，
  三项都能从逐回合快照精确得到（`game.cpp:1692-1748`：Success/Fail/TooOld 三种移除，
  `age_limit=64`，`increase_ant_age` 在 `manage_ants` 之后 ⇒ 观测到 age≥65 的蚁必是下一回合老死）。
- 边际杀蚁 = `kills(act) − kills(base)`，逐动作点配对。闪电 / 建塔 / 升级（**升级是重点**：
  引擎里没有"升级的边际杀蚁"这个量，只能反事实测）。
- 样本：全部闪电 op（A+B ≈ 109）、全部升级 op（≈ 435）、建塔抽样（≈ 400，A/B 分层）。

## 4. 产物

| 文件 | 内容 |
|---|---|
| `code/test_match/perdecision_cd0_behavior.py` | 主脚本（`--part 1/2/all`） |
| `match_results/.../perdecision_cd0_behavior.txt` | 原始输出 |
| `docs/perdecision_cd0_behavior_20261107.md` | 结论 |

## 5. 已知局限（先写下来，避免事后找补）

1. 反事实里我方 15 回合 no-op ⇒ **读到的是"这个动作单独的边际"**，不是"这个动作在完整策略里的价值"。
2. 两分支 RNG 同源但状态不同（塔数不同 → 每回合随机抽样个数不同）⇒ 出生流会分叉，边际是均值为准的统计量，
   必须看 se。
3. "打死"与"老死"在 `age>64` 那一个回合内理论上可分（见上），但如果敌蚁在**同一回合**既老又被打死，
   会被算成老死（引擎算作击杀）⇒ 极小偏差，方向是低估击杀。
4. 观测口径的闪电击杀受护盾影响（`set_hp` 被 shield 全吃），旧文档实测误差 1.7%（偏**高**估）。
