# 计划：闪电落点「网络 argmax vs 规则（敌蚁最多格）」真对局 A/B

日期：2026-11-17
前置：`docs/e3_landing_probe_20261117.md`（落点探针**未过**；且其 idle 口径动态范围只有 ±0.5 HP，
不可信）。本实验用**真对局胜负**当裁判，替代那个不可靠的口径。

## 1. 要回答的问题

规则臂（`敌蚁最多格`）在探针里读到 **+4.388 HP**、网络（incumbent `posnet_A_k5_m32` 的 pos 头）
**+4.000 HP** —— 但那个口径不可靠。真对局里**规则真的比网络选得好吗？**

## 2. 设计（单变量）

两个**最小** SDK AI 脚本，不 import 搜索、每决策只做一次前向/规则：

| 臂 | 落点怎么选 |
|---|---|
| **A = net**（挑战臂） | `posnet_A_k5_m32.pt` 的 `pos_state` 在 `action_map[17]` 上、**限制在合法闪电格**内的 argmax |
| **B = rule**（对照臂） | 半径 3 内**敌蚁数最多**的合法格 |

共同要求（**逐字相同**，靠结构保证而不是靠约定）：

* 门控：`class_legal_mask(state, player, "fireable")[17]`（≡ `cd_light==0 ∧ coins≥90`）；
* 合法格：`make_position_masks(state, player, intent_decoding=True)[17]`（= 全部非 VOID 格）；
* 取格：`pick_best_cell(scores, cells)` —— 按分数取最大，**并列按 (x,y) 字典序**（确定性）；
* 落子：同一个 `apply`、同一份日志；
* 只闪电/HOLD，**不建塔、不放其它技能、不升级、不拆塔**。

⇒ 每个臂只实现 `choose_cell(state, player, cells)`：**构造一张"每格一个分数"的表**，
然后调**同一个** `pick_best_cell`。规则臂的分数 = 敌蚁数，网络臂的分数 = `action_map[17]`。
`--selftest` 在真对局的每个决策点上断言：两臂只在格上不同（门控同步、op 类型都是 21）。

## 3. 对局

`code/test_match/lb_lightning_landing_ab.py`：`GameStateFacade.initial(seed)` + 两臂轮流决策
+ `advance_round`（与 `match_via_sdk.py` 的裁判、`fast_arena.py` 的循环**同一个 C++ 引擎**）。
不跑搜索 ⇒ 单局亚秒级 ⇒ **paired sides（seed × 2 座位）64 seed = 128 局**。

读数：胜方、终局 hp、Δhp(A−B) 配对、双方闪电次数/局、双方闪电击杀/局、终局回合数、落点分布。

## 4. 判据

* **A 胜率 > 50%**（带 Wilson 95% CI）⇒ 网络更好；
* 若 CI 跨 50% ⇒ 本口径下判不出差异；
* 双方闪电次数差异 >10% ⇒ 先当 bug 查（共同门控下不该出现；唯一可能的正当机制是
  击杀金币反馈改变金币轨迹，需单独证明）。

## 5. 纪律

纯新增（`code/test_match/lb_lightning_*.py` + 驱动 sh），不动 `code/my_ai/` 搜索、不动引擎、
不动 `Ant-Game`；不占 GPU（`torch.set_num_threads(1)`、CPU 前向）；
进程数 ≤ 12（机器上已有 6-worker 采集）。
