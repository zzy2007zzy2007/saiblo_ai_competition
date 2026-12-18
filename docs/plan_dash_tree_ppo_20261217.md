# dash /ppo 面板适配 tree PPO（`ppo_tree_train.py`，2026-12-17）

**现象**（用户截图 `/ppo?run=tree_ppo_c090_20x64_20261217`）：数字表的 HOLD% / 建% / 拆% / 升L1% / 升L2% / 类13% / 闪% / 其他% 全是 `—`；
行为构成图没线；右侧全是"动作类 PPO"的面板/明细。

**原因**：`check_progress_web.payload_progress` 的 kind 判定只有 leaf / position / class 三种；
`tree_ppo` 的行既没有 `leaves`/`class_entropy`（leaf 的标志），也没有 `n_position`/`by_class`（position）
⇒ 落进 `class`。class 口径的 `calc.*_pct` 读的是 `class_hist`，而 tree 行只有 `actions`（字符串类号 → 次数，
且是稀疏的：只写非零类）⇒ 全 0 / None。

## 数据（`train.jsonl` 实测，34 列/行）
`iter, games, decisions, active, actions{cls:n}, audit{sample_changed, q_changed, visits, expanded, forced, gold, expiry, short},
self_play, result_view, wins, hp_diff, terminal_games, mean_gold, lightning_per_1k, short_at_expiry, mean_sources, board_mib,
rollout_s, adv0_mean, adv0_std, adv1_mean, adv1_std, q_max_error, ratio_epoch0_logerr, q_error_p99, logp_error_p99,
mean_abs_correction, saturated_frac, loss_pi, entropy, approx_kl, clip_frac, sample_nll, grad_norm, gpu_peak_mib, update_s, wall_iter_s`

字段含义（读 `ppo_tree_train.py` / `ppo_tree_update.py`）：
- `active` = 有可训练根的决策数（`len(rows)`，有 `value` 的行）；`audit.forced` = 强制步（菜单 `forced`）
- `actions` = 24 类被选次数（和 == decisions）⇒ 行为占比同 leaf 的 `_leaf_pcts`（`calc.*_pct`）
- `audit.sample_changed` = 采样（Q 的 softmax，温度 1）选的动作 ≠ 部署贪心（按访问次数）的决策数
- `audit.q_changed` = Q 的 argmax ≠ 部署贪心的决策数
- `audit.visits / expanded` = 搜索访问 / 展开数；`audit.gold` = 决策时金币和 ⇒ `mean_gold = gold/decisions`
- `audit.expiry` = 闪电冷却到期的次数；`audit.short` = 其中金币不够闪电钱的次数 ⇒ `short_at_expiry`
- `lightning_per_1k` = 1000 × 闪电次数 / decisions；`mean_sources` = 每个根的平均评分来源数
- `q_max_error / q_error_p99 / logp_error_p99 / ratio_epoch0_logerr` = 更新前重算误差
- `mean_abs_correction / saturated_frac / entropy / approx_kl / clip_frac / loss_pi / sample_nll / grad_norm` 同 leaf
- **没有** leaf 的：leaves / mean_candidates / p95 / greedy_*_change / class_entropy / pos_entropy / gap_over6 /
  second_class_rate / two_class / timing.* / fallback / cuda_mib（有 gpu_peak_mib）

## 改法
1. `code/check_progress_web.py`
   - 新 `detect_kind(rows)`：leaf → position → **tree**（`audit` 是 dict 且有 `sample_changed`，且有 `actions`）→ class；
     `payload_progress` 用它。（原来内联的判定搬进去）
   - `TREE_ORDER`（列序）+ `_tree_pcts(row)`：`_leaf_pcts` 打底（actions→6 个 calc.*_pct、胜率、可训练%、决策/局）
     ＋ `calc.sample_changed_pct`、`calc.q_changed_pct`、`calc.forced_pct`（分子 audit.* / decisions ×100）。
   - `build_table(kind="tree")` 分支（同 leaf 的摊平：dict 字段摊成 `actions.*` / `audit.*`，缺的列留 None）。
   - `st = _leaf_stats(...)` 也用于 tree（wall_iter_s / decisions 都在）。
2. `code/progress_web/app.js`
   - `TREE_PANELS`：耗时 / 决策 / 局长度 / 熵 / PPO 诊断 / 采样改动作（sample_changed% & q_changed%） / 修正幅度 /
     饱和 / 胜率 / 血差 / 行为构成（actions 的 calc.*_pct）/ 优势均值 / 内存（gpu_peak_mib、board_mib）/ 自定义指标。
   - `TREE_TABLE_COLS`：iter | 采样 | 更新 | 决策 | 决策/局 | 可训练 | 采样改% | Q改% | |f|均值 | HOLD% 建% 拆% 升级% 闪% 其他%。
   - kind 分支：buildPanels / renderCards / tableColsFor / 表脚注 / bucketCounts（叶子与 tree 都用 `actions.<cls>`）/
     bucketPop 文案 / renderTrends / rowDetailHtml → `treeRowDetailHtml(i)`。
   - `treeRowDetailHtml`：① 本 iter 概览（决策/可训练/局/决策/局/来源/根/胜率/血差/强制步）
     ② 24 类动作分布（actions）③ 修正网·训练（采样改%/Q改%/饱和/|f|/grad/熵/nll/KL/clip/loss/epoch0 误差/q 误差）
     ④ 耗时（rollout/update/wall）⑤ 训练对局（胜/局/血差/adv/金币/闪电/短钱率）。
3. `code/dash/sources/_common.py`：`_build_ppo_runs` 的 kind 也认 tree；`_leaf_run_stats` 用于 tree；
   `hold_pct` 的 class 专用 `ch = last.get("class_hist") if kind == "class"` 自动 None（fine）。kind tree 的
   `build_pct` 等 None（run 列表里留空即可，别显示假 0）。
4. `code/dash/sources/ppo_train.py`：cards / run 列表 / `tables()` 分支加 tree → `_tree_tables(sel)`（逐 iter 表，
   列同 TREE_TABLE_COLS 的精简版）。

## 验证
- `python code/check_progress_web.py` 的 payload：`kind == "tree"`，`calc.hold_pct`≈28.65%、`calc.build_pct`≈34.9%…合计 100%；
  `calc.sample_changed_pct` ≈ 43.6%（25495/58510）、`calc.q_changed_pct` ≈ 6.5%、`calc.forced_pct` ≈ 0.52%。
- Playwright 打开 `/ppo?run=tree_ppo_c090_20x64_20261217`：表头/数值正常，行为构成有折线；点行 → tree 详情窗；
  点 HOLD% 数字 → 桶内明细有数。
- `dash.py --check` 五来源过；旧的 leaf / class / position run 仍走原分支（抽 1 个 leaf run 回归）。
