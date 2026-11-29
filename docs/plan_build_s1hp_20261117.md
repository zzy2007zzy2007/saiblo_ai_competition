# 计划：建塔落点「决策时现算 Δhp」（`bs1hp<H>` / `bs1hpK<H>x<K>`）对照实验

日期：2026-11-17
上游：
- `docs/build_landing_ab_20261117.md`（建塔落点真对局 A/B：`e3 vs rule` = 41.0%、Δhp −1.24；
  `e3 vs inc` = 73.4%；`rule vs inc` = +3.11 HP）
- `docs/lightning_s1hp_vs_rule_20261117.md`（闪电 `s1hp32 vs rule` = **75.0%**、Δhp **+7.00**）
- `docs/lightning_s1hp_h_sweep_20261117.md`（H=32 饱和；H=8 崩）
- `docs/lightning_landing_net_vs_rule_20261117.md`（闪电训练成网 = **32.8%**）

## 0. 缺口一句话

闪电那边**同一个标签**下「训练成网 = 32.8%（输）」vs「决策时现算 Δhp = 75.0%（大胜）」，
差 42 个百分点。建塔那边**只测了训练成网那一支**（`e3 vs rule` = 41.0%、Δhp −1.24），
**现算 Δhp 这一支从没测过** ⇒ 本实验补上这个对照。

## 1. 要加的臂（只建塔 + HOLD，其它一切不变）

| 臂 | 打分 | 候选 | RNG |
|---|---|---|---|
| `bs1hp<H>` | `clone → apply(11,x,y) → 双方 idle 推进 H → hp_us`，减 HOLD 基线（同一 clone 起点 ⇒ CRN） | **全部合法建塔格**（~31.7，`topk=0` 不预筛） | **不碰** `set_rng_state`（与 `s1hp32` 同口径） |
| `bs1hpK<H>x<K>` | 同上，但 **K 条 RNG 偏移平均**：`Δ = mean_k [hp_cell(offset_k) − hp_hold(offset_k)]` | 同上（K 倍 clone） | `set_rng_state` 用 `blake2b(seed\|serial\|cell\|k)` 派生；**只在打分路径**（`docs/engine_rng_survey.md:441-443`） |

* 落子 op = `BUILD_TOWER = 11`；位置网**类通道 = 0**（`CLASS_BUILD`）——两者不是一回事。
* 偏移流**跨候选共享**（`cell = "-"`）⇒ 这就是 `docs/engine_rng_survey.md` §5.2 的 CRN 配对，
  才是"K 条偏移平均"的本意；每格专属流（`cell=(x,y)`）只留作消融口。
* 复用（不重写）：`my_ai/az_intent/light_s1hp.py` 的 `rollout_hp_us`（clone + idle 推进 H）、
  `enemy_count_grid`（预筛，`topk>0` 时才用）；`lb_build_common` 的门控/合法格/取格/对局循环；
  `lb_lightning_common.pick_best_cell`（并列按 (x,y) 字典序）。

## 2. 配对（`--workers 2`，CPU 紧：机器上已有 13 个 python 进程，总上限 16）

| 组 | 局数 | 问的是什么 |
|---|---|---|
| `bs1hp32 vs rule` | 128 | **主问**：现算 Δhp 能不能打赢战略序 |
| `bs1hp32 vs e3` | 128 | 现算 vs 训练成网（同一个标签） |
| `bs1hp64 vs rule` | 128 | H 更长（建塔效应是延迟/经济型，不受风暴 15 回合约束） |
| `bs1hp32K8 vs rule` | 128 | 单流噪声是否致命（建塔单塔 σ_between 0.30 ≪ σ_within 1.42） |

## 3. 必报

1. 胜率 + Wilson CI、Δhp 配对（seed 为单位）；
2. **选中格与规则首格的重合率**（>95% ⇒ 两臂一样）；
3. **Δ 的值域/分布**：mean/sd/min/max、非零率、**并列率**（K=1 时 Δ 是整数 ⇒ 大量并列；
   K>1 时是浮点均值 ⇒ 几乎无并列）——这直接决定"单流 SNR 够不够"；
4. 单决策耗时 / 单局耗时；
5. 合法性：`can_apply` 全过、0 拒、0 非法格；
6. **诚实结论**：若 `bs1hp` 输给规则，用 `K8` 区分「标签测不到建塔的真实价值」还是「单流噪声太大」。

## 4. 代码改动面

1. **新增** `code/test_match/lb_build_s1hp.py`：
   * `BuildS1HpArm`（`NAME` / `choose_cell` / `snapshot()`，每局一个实例）；
   * `score_cells_bs1hp_with_meta(...)`（建塔版打分，op 11、`topk=0` 默认不预筛）；
   * `derive_rng_state(...)` + `--verify` 自检（两件事：① 主对局 RNG 流零污染、
     ② 换 rng 变体 pyd 且**不调**新接口时逐位等价）；
   * 模块级默认臂 `bs1hp<H>`（`AZAI_BS1HP_H` / `AZAI_BS1HP_TOPK` 覆盖）。
2. **`code/my_ai/az_intent/light_s1hp.py`**：**加**一个 `rollout_hp_us_after(st, player, horizon, ops=())`
   （clone → 落子 → 推进 H → hp），`rollout_hp_us` 改为调它（默认 `ops=()` ⇒ 逐位不变，
   由 `--verify` 正面断言）。
3. **`code/test_match/lb_build_common.py`**：`play_game(..., arm_stats: bool = False)`
   —— 默认 False ⇒ 行内容**逐字节不变**；True 时把 `arm.snapshot()` 塞进 `A/B` 包（供 Δ 分布统计）。
4. **`code/test_match/lb_build_landing_ab.py`**：`make_arm` 注册 `bs1hp*` 规格
   （正则 `^bs1hpk?(\d+)(?:x(\d+))?$`）；`summarize`/`report` 增加 ⑦「现算 Δhp 分数体检」段
   （Δ 分布、并列率、与规则重合率、K/候选数、耗时分解）；`--arm-stats` 开关把统计打开。

## 5. 纪律

* 不改 `Ant-Game` / 引擎 / pyd；不动正在跑的 13 进程 A/B；
* `--workers 2`（+driver = 3，正好 16）；开跑前数进程，>13 就等；
* 增量提交：臂 + 冒烟先 commit，结果再 commit 文档。

## 6. 产出

* `code/test_match/lb_build_s1hp.py`（+ 注册/钩子）；
* 文档 `docs/build_s1hp_vs_rule_20261117.md`；
* `training_history/runs/lb_build_bs1hp_*`（rows.jsonl + summary.json + report.txt）。
