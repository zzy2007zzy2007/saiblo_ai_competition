# 给新版 PPO（根叶共享修正器 / ppo_leaf）补可视化

2026-12-14。新训练入口 `code/my_ai/az_intent/ppo_leaf_train.py`（叶子评分 PPO，见
`docs/plan_ppo_leaf_scorer_20261214.md`）产出的 `train.jsonl` 字段和旧的动作类/位置模式都不同，
当前看板把它当 **class 模式** 渲染 ⇒ 数字表满是 `—`、图表大多空、`kind` 也标错。

## 新 run 的字段（`ppo_leaf_top2_h16_20x64_20261214`，20 iter，42 个键/行）

| 组 | 字段 |
|---|---|
| 量 | `games` `decisions`（训练方全部决策） `active`（参与更新的决策，= 去掉全终局/单候选的强制步） `leaves`（候选叶总数） `mean_candidates` `p95_candidates` `max_candidates` |
| 策略 | `entropy`(总) `class_entropy` `pos_entropy` `sample_nll` `approx_kl` `clip_frac` `ratio_epoch0_logerr` `loss_pi` `grad_norm` `two_class` |
| 修正网 | `mean_abs_correction`(|f|) `saturated_frac` `greedy_action_change` `greedy_class_change` `second_class_rate` `sampled_position_gap` `median_class_gap` `gap_over6` |
| 对局 | `wins` `hp_diff` `adv0_mean/std` `adv1_mean/std` `fallback` |
| 耗时/内存 | `rollout_s` `update_s` `wall_iter_s` `timing.{decision_s,candidates_s,advance_s,encode_s,critic_s,total_s}` `board_mib` `cuda_mib` |
| 分布 | `actions.{cls}`（该 iter 各动作类被选次数，和 = decisions） `pairs.{a,b}`（两类组合出现次数，top12） `class_changes.{a->b}`（贪心换类计数） |

`live.json` 也写了（`live_progress.Tracker`，每局 advance）⇒ 实时进度卡天然可用。
`resolve_total` 从 `config.json` 的 `iters` 能认到 20。

## 改动

### 后端 `code/check_progress_web.py`
* `kind` 判定加 `"leaf"`：`"leaves" in last and "class_entropy" in last`。
* `build_table(kind="leaf")`：**不再算 class 的 `calc.*`**（class_hist 缺失时它们会变成一堆 0，看着像真数据）；
  按叶子模式给一份列序（`LEAF_ORDER`），其余 `timing.* / actions.* / pairs.*` 等数值列追加在后面。
  新增派生列：
  `calc.trainable_pct`（active/decisions）、`calc.win_rate_pct`（wins/games）、
  `calc.hold_pct`/`calc.build_pct`/`calc.downgrade_pct`/`calc.upgrade_pct`/`calc.lightning_pct`/`calc.other_pct`
  （**由 `actions` 计数算** —— 类 23 HOLD / 0 建塔 / 16 拆塔 / 1..15 升级 / 17 闪电 / 18..22 其他）。
* `_leaf_stats()`：`cp.stats()` 算不出 `speed_*`（没有 `decisions_per_s` 字段）；
  用 `decisions / wall_iter_s` 算速度，`per_iter_avg_s` 用最近 10 个 `wall_iter_s` 的均值，ETA 同口径。
* `hist24` 只有 **class** 模式才给（`kind != "class"` ⇒ None）—— 防止桶内明细把缺失的 class_hist 当 0。

### 前端 `code/progress_web/app.js`
* `LEAF_PANELS`（14 张）：耗时（总/rollout/update）、候选叶（均值/p95/max）、决策与可训练决策、
  候选叶总数、联合熵（总/类/位置）、PPO 诊断、采样损失（nll / 类内 gap）、贪心改动作（改动作/跨类/二类采样）、
  修正幅度（|f| 均值 / grad_norm）、饱和与类差>6、训练胜率、平均血差、行为构成（由 actions 计数换算）、
  内存（CUDA 峰值 / 压缩后棋盘）、自定义指标。
* `LEAF_TABLE_COLS`（16 列）：iter、局、决策、可训练、候选叶、叶/根、胜率%、血差、改动作%、跨类%、
  |f|均值、熵、KL、clip%、采样、更新（同动作类：有 rollout/update 拆分就不放「每iter」列）。
* `buildPanels` / `tableColsFor` 加 leaf 分支；`BUCKETS`（点数字看桶内明细）只在 `kind === "class"` 时启用；
  **行详情窗**（金币/goal-bias/explore/每类N）是 class 专用的 ⇒ leaf 不弹（和 position 一样）。
* `renderCards`：leaf 分支 —— 训练胜率、候选叶/根、贪心改动作、ETA、状态、ckpt、决策数。
* `renderTrends`：leaf 一行摘要（候选叶/根、改动作、胜率、血差、每 iter 耗时）。
* 表注：leaf 模式说明（联合概率 P(类)·P(位置|类)、候选叶=全部候选落点含 HOLD、强制步不计入更新）。

### 看板来源 `code/dash/sources/_common.py` + `ppo_train.py`
* `_build_ppo_runs()` 的 `kind` 加 `"leaf"`；leaf 走 `_leaf_run_stats()`；class 专用的百分比字段
  （hold/建/拆/升级/闪/其他）对 leaf 置 `None`（之前用 `class_hist or [0]*24` 会显示成 0）。
  额外带出 `leaves` `mean_candidates` `greedy_action_change` `hp_diff` `wins`。
* `ppo_train.py`：类型列显示「叶子」；选中 run 的卡片/表格/series 加 leaf 分支
  （`_leaf_tables`：逐 iter 表 + 最新 iter 的耗时分解表）；`view()` 对 leaf 走 iframe（面板已支持 leaf）。

## 验证
1. `python code/dash.py --check` 五来源正常。
2. `/api/progress?run=ppo_leaf_top2_h16_20x64_20261214` ⇒ `kind == "leaf"`，`cols` 有上面那些列。
3. 浏览器打开 `/ppo?run=ppo_leaf_top2_h16_20x64_20261214`：14 张图有数据、数字表 16 列、
   点行不弹 class 专用详情窗、点数字不弹桶内明细。
4. 回归：class run（`ppo_quiet_future_frozen96_...`）仍 `kind == "class"`，位置 run 仍 `kind == "position"`。
