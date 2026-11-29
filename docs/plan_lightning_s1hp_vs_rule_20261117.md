# 计划：闪电落点「单流 clone rollout Δhp_us@H」vs 规则 vs 位置网

日期：2026-11-17
前置：`docs/lightning_landing_net_vs_rule_20261117.md`（真对局里**规则 67.2% 胜 net 32.8%**，
n=256）；`docs/engine_rng_survey.md:441-443`（`set_rng_state` **不能**用于采集/自对弈，
**可以**用于搜索内部打分）。

## 1. 要检验的假设（用户的）

> 「我们 K=128 的标签噪声比单流 clone rollout 大，但如果单流 rollout **都能赢规则**，
> 说明我们的标签本身不差。」

⇒ 先造一条**决策时现算 Δhp_us@H** 的臂（`s1hp`），看它 vs 规则谁赢。
本计划**不下"标签好坏"的结论**，只产出这三组读数。

## 2. s1hp 臂的定义（`code/test_match/lb_lightning_s1hp.py`）

一拍决策（`choose_cell(state, player, cells)`）：

1. **HOLD 基线**：`clone(state)` → 双方 idle 推进 **H** 回合 → 读 `hp_us = bases[player].hp`；
2. **候选格预筛**：先算「半径 3 内敌蚁数」网格（= 规则臂的分数表），取 **top-K（默认 24）**；
   并列同 `(x,y)` 字典序（与 `pick_best_cell` 同序 ⇒ 规则 argmax **必在**候选里）；
3. **逐候选**：`clone` → `apply_operation_list([op(21,x,y)])` → 双方 idle 推进 H 回合 →
   读 `hp_us(cell)`；`Δ = hp_us(cell) − hp_us(HOLD)`；
4. 把 `Δ` 灌回一张 `(19,19)` 分数表（非候选 = `-inf`），**调同一个 `C.pick_best_cell`**
   ⇒ 取最大、并列按 `(x,y)` 字典序，返回格式与其它臂完全一致。

**为什么这是"允许的"用法**：全程只有 `clone + apply + advance_round`，**不调用
`set_rng_state` / `consume_rng`**；HOLD 基线与每个候选都从**同一个 clone 起点**出发，
所以是**天然 CRN 配对**（同一 RNG 流）⇒ 候选之间的差只来自"落哪一格"，不是噪声。
（`docs/engine_rng_survey.md` §5.2/§5.3：CRN 配对是**纯降方差**、不引入偏差，单偏移 M=1 完全无偏。）

**两个 H**：`H=8`（短视）与 `H=32`（略长视）。

## 3. 三组配对（每组 128 局 = 64 seed × 2 座位，paired sides，`--workers 2`）

| 组 | A（挑战臂） | B（对照臂） |
|---|---|---|
| G1 | `s1hp32` | `rule` |
| G2 | `s1hp8` | `rule` |
| G3 | `s1hp32` | `s1hp8` |

座位约定沿用仓库口径：**A = 被测试/挑战臂**，A 胜率 >50% 或 Δhp(A−B)>0 = 挑战臂更好。
进程预算：机器上正跑 13 进程的 A/B ⇒ **只用 `--workers 2`（总 ≤16）**，且 `torch.set_num_threads(1)`。

## 4. 必须报的读数

* 各臂胜率 + Wilson 95%CI、Δhp 配对（以 seed 为单位）、符号检验；
* **s1 选中格与规则 argmax 的重合率**（>95% 则两组几乎同一策略，胜负只能算噪声）；
* s1 的**单决策耗时**（mean/p50/p95/max）与**单局耗时**；
* 合法性：落点 `can_apply` 全过、`bad_cell`/`engine_reject`/候选 `apply_fail` 全 0。

## 5. 解读约定（写进结果文档）

| 读数 | 含义 |
|---|---|
| s1hp ≈ 规则（重合率极高，或胜率 CI 跨 50%） | 这个 H/K 下 s1hp 与规则**不可区分**，本口径**判不出谁的标签更好** |
| s1hp **赢**规则 | 单流 rollout 的落点价值**比规则强** ⇒ 支持"标签不差"（因为它的现算目标就是我们的标签口径） |
| s1hp **输**规则 | **不能**推论"我们的标签差"：单流 H 回合的估计目标本身是**有偏/短视**的（只数 H 回合内省下的基地血、忽略 H 之后的收益），噪声也比 K=128 大 |

## 6. 纪律

纯新增文件 + 复用 `lb_lightning_common.py`（**不改**其既有行为，不加钩子）；
不改 `Ant-Game`、不改引擎、不新建 pyd；`--workers 2`；
脚本先 commit、结果再 commit（文档 `docs/lightning_s1hp_vs_rule_20261117.md`）。
