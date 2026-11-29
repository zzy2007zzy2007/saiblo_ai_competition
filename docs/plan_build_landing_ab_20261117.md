# 计划：建塔落点的**真对局** A/B（只建塔，不放闪电，不搜索）

日期：2026-11-17
范式来源：`code/test_match/lb_lightning_{common,net,rule}.py` + `lb_lightning_landing_ab.py`
（闪电落点真对局 A/B，结论 −3.2 HP，见 `docs/lightning_landing_ab_20261117.md`）

## 1. 要回答的问题

1. **建塔位置在真对局里影响多大**？（闪电那边是 −3.2 HP；建塔的口径 1a 反事实探针只有 ±0.5 HP
   动态范围，`docs/e3_landing_probe_20261117.md` §2.2 明确说「这个口径量不出建塔落点」）
2. 重训的 **E3**（建塔标签 OOF 捕获率 **+0.364** vs incumbent **−0.119**）能不能转化成真对局优势？
3. **2026-11 的老结论**（`STRATEGIC_BUILD_ORDER` 最优、首塔选错 −2.4~−4.8，
   `docs/experiment_log.md:13831`）今天还成立吗？

## 2. 关键口径：**建塔类通道 = 0，不是 11**

任务书写的是「建塔（类 11）」「`action_map[11]`」「`class_legal_mask(...)[11]`」。
**11 是 `OperationType.BUILD_TOWER` 的 op 类型号，不是位置网的类通道号**。位置网的 24 通道口径里：

| 类通道 | 语义 | 出处 |
|---|---|---|
| **0** | **在空高地上建 BASIC 塔**（= `CLASS_BUILD`） | `probe_rng_reseed.py:74` `CLASS_BUILD=0`；`fireable_features._class_costs` 只把「建塔」记到类 0 |
| 1–15 | 把某座塔**升级**到该类对应的塔型 | 同上；`sparse_ucb.sample_op_for_class` |
| 11 | 升级到塔型 11（`HEAVY_PLUS`）—— 需要场上已有父级塔 | `decoder.CHANNEL_TO_TOWER_TYPE` |
| 17 | 闪电 | `CLASS_LIGHT` |
| 23 | HOLD | `HOLD` |

而 **E3 的训练语料 `chan60_k128.npz` 的 `cls` 全是 `CLASS_BUILD=0`**
（`collect_pos_rng_labels.py:635`）⇒ 只有**通道 0** 被训练过，通道 11 是「顺带出来的」——正是
`docs/e3_landing_probe_20261117.md` §6 里 E3 闪电通道（17）翻车的同一个坑。

⇒ **本实验 `BUILD_CH = 0`（`lb_build_common.BUILD_CH`），落子 op 仍是 `OperationType.BUILD_TOWER=11`。**
`--build-ch` 保留覆盖口，用 `--build-ch 11` 可现场证明它基本不 fire（门控几乎恒 False）。
这条偏差会在结果文档里明写。

## 3. 三个臂（除「落点怎么选」外代码完全相同）

| 臂 | 落点来源 |
|---|---|
| `e3` | `my_ai.az_intent.pos_small`（`checkpoints/posnet_rng_smallgeo_20261117.pt`）的 `action_map[0]` 在**合法建塔格**上的 argmax |
| `rule` | `STRATEGIC_BUILD_ORDER[player]` 首个合法格（退化到 `HIGHLAND_CELLS[player]` 顺序） |
| `inc` | `checkpoints/posnet_A_k5_m32.pt` 的 `action_map[0]` 在合法格上的 argmax |

**只允许**建塔（op 11）+ HOLD：不放闪电/EMP/偏转/闪避、不升级、不降级、不拆塔。

* 门控（两臂唯一口径）：`class_legal_mask(state, player, "fireable")[BUILD_CH]`
  —— 含金币判定（`build_tower_cost(tower_count)`），**不硬编码造价**。
* 合法格：`make_position_masks(state, player, intent_decoding=True)[BUILD_CH]`
  ∩ 该格无塔 ∩ `can_apply_operation` dry-run（C++ 引擎对非法 op 是**静默丢弃**，
  `probe_rng_reseed.legal_cells` 同口径）。
* 取格：`lb_lightning_common.pick_best_cell`（**直接 import 复用**，并列按 (x,y) 字典序）
  ⇒ 并列规则/确定性/取值域不可能不一致。

## 4. 三组配对（paired sides：每 seed 打 2 局，A 坐 0 / A 坐 1）

| 组 | 局数（seed×座位） |
|---|---|
| `e3 vs rule` | 128 局（64 seed） |
| `e3 vs inc` | 128 局（64 seed） |
| `rule vs inc` | 64 局（32 seed，次要） |

座位约定（仓库统一）：**A = 被测试/挑战臂，B = 对照臂**；A 胜率 > 50% 或 Δhp(A−B)>0 ⇒ A 更好。

## 5. 必报读数

1. 每组胜率 + Wilson 95% CI；Δhp 按 seed 配对（±CI + 符号二项 p）；
2. 各臂建塔次数/局（差 >10% ⇒ 门控路径 bug）；
3. **e3 与 rule 的选格重合率**（关键诊断：>95% ⇒ 两者在做同一件事，胜负是噪声）；
   实现方式：每局每个决策点**影子**算一下对面臂的选择（不落子）⇒ 在同一批真对局状态上配对；
4. 落点分布（座位归一到己方视角的 top 格 / hex 距离统计）；
5. 单局耗时 + 单决策耗时（choose_cell 的 p50/p95）；
6. 合法性：`illegal_cell=0`、`engine_reject=0`、全部落点 `can_apply` 通过。

## 6. 纪律

* **CPU 极紧**：机器上有 13 进程搜索 A/B + 2 worker 实验，总进程上限 16。
  ⇒ 先写代码 + `--workers 1 --seeds 1` 冒烟；正式 A/B 前数 `Get-Process python`，
  >14 就等 60 s 再数（最多 30 min），等到 ≤14 才 `--workers 2`。
* 不改 `Ant-Game` / 引擎 / 正在跑的 A/B 驱动；不改 `lb_lightning_*` 的既有行为（只 import）。
* 新增文件为主；脚本 + 冒烟先 commit，结果再 commit 文档。
* 重大实验走 `bash code/run_logged.sh <名字> <命令...>`，跑完补 result。

## 7. 已知局限（写进结果文档）

1. **只建塔不放闪电** ⇒ 去掉了塔×闪电协同（`docs/probe_tower_lightning_synergy` 那条线）；
2. **E3 训练时每个 dp 只采样 12 格**（`docs/rng_reseed_allcells_20261115.md`）⇒
   对未采样格的排序是**外推**，argmax 可能落在训练时从没考虑过的格上；
3. 建塔次数的差异只可能来自「塔位 ⇒ 击杀 ⇒ 金币」的反馈，不能完全当成 bug；
4. 三臂共用同一门控 ⇒ 建塔次数天然接近，若差 >10% 必须先查口径而不是先读胜负。
