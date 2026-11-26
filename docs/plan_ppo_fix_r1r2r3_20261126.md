# 计划：按审计报告修 R1 / R2 / R3（默认关 ⇒ 逐位不变）

> 2026-11-26。输入：`docs/ppo_pipeline_audit_20261123.md`（commit `0606316`）的
> 🔴 R1/R2/R3 + §5「如果只能修 3 件事」。**本计划不跑训练**（E21 已停在
> `training_history/ppo_v3_e21_both_long_stopped/`，我只读它的 `train.jsonl`）。

## 0 不变量（每一步都要守住）

1. `--explore-dose-mode cum`（默认）+ `--explore-dose-min-pct 0`（默认）⇒
   `ExploreCounter.apply()` 的 `r_aux` / `counts` **逐位**等于改前（对 HEAD 模块做 A/B）。
2. 默认参数下 **jsonl 键集合不变**、既有数值字段逐位不变（`explore_eps` 在**没分家**时值也不变）。
3. buffer 仍 11 列；ckpt 的 `policy_state` 仍 28 个张量（无新参数）。
4. 任何新增 jsonl 键都**只在开了对应机制时**出现（沿用本仓库既有约定）。

## 1 R1：剂量可控且可测

* `ExploreCounter` 加 `mode ∈ {cum,window,adapt}` + `window`：
  - `cum`（默认）：`f=1/(N_cum+ε)`，**代码路径与改前一字不差**；
  - `window`：`f=1/(N_win+ε)`，`N_win` = 最近 `W` 个 iter 的逐类执行次数之和
    （`self.hist` 环形保留 `W` 项）；`counts` **仍累计**（门控/CSV 口径不变）；
  - `adapt`：`β_eff = β_gated · clamp(max(N̄,N̄0)/N̄0, 0.1, 10)`，`N̄0` = 第一次
    `apply()` 之后的 `counts.mean()`（iter 0 的乘子恰为 1.0 ⇒ iter0 与 cum 逐位相同）。
* 纯函数三个（都单测）：`explore_window_counts` / `explore_beta_adapt` / `explore_dose_keys`。
* jsonl 只读键：`explore_dose_ratio_pct`（= 100·Σ|r_aux|/Σ|r_true|，复用已有的 `_ratio`）、
  `explore_dose_std_pct`（= 100·r_aux_std/adv_std，update 之后才知道 `adv_std`）。
  `explore_dose_keys()` 在默认参数下返回 `{}` ⇒ **键集合不变**。
* `--explore-dose-min-pct P`：本 iter `100·Σ|r_aux|/Σ|r_true| < P` ⇒ **raise RuntimeError**
  （在就地改 reward **之前**判，日志里写清 β / mode / 实测值）。
* 标定改口径：`_e21_dose_table.py` / `_e20_beta_table.py` 从「读 `splitlines()[0]`」改成
  「读全部 iter，报 **中位数 / 最小值 / 均值 / iter0**」，判定用中位数。

## 2 R2：ε 分家的三处 + 两个名字

* `train.py` 每 iter 打印、jsonl 的 `explore_eps`、`explore_counts.csv` 的 `eps`/`f_cum`
  一律改为**奖励真正用的 ε**（`explore_beta_eps_used(--explore-eps, --explore-beta-eps)` 单一真源）。
* jsonl 在**分家时**新增两个语义明确的名字：`goal_bias_eps`（= `--explore-eps`）、
  `explore_beta_eps_used`（= 奖励用的）；旧键 `explore_eps` 保留但**值改正确**。
  `summary.json` 同步（G5）。
* 单测：`cls=8, N=4, ε=0.2 ⇒ f=0.238095`（断言 6 位小数），且 CSV 的 `eps`/`f_cum` 两列都按
  奖励 ε 算（反向：不传 `explore_beta_eps` 时沿用旧值 ⇒ 旧行为不变）。

## 3 R3：自检的空转闸门

* `selftest_logit_bonus.cmp-run`：`len(keys)==0 ⇒ FAIL`、`n_cmp==0 ⇒ FAIL`、
  `only_a/only_b` 只允许显式 `--allow-new-keys` 白名单；新增 `dump` 子命令造合成目录，
  用**反向验证**证明这两道闸门真会 FAIL（旧代码会 PASS）。
* `selftest_logit_bonus.onpolicy`：c 段 `ok &= d0.max() > 0`；d 段 `ok &= dn.max() < 1e-5`
  （batch=N 漂移必须小），并把两段的实测值打出来。
* `_e21_smoke_diff.py`：`IGNORE_PREFIX` 补 `*_per_s`（`endswith`）、NaN 判等、
  `only_b` 断言白名单、打印**真实比较的字段数**并断言 > 0。
* `_goal_anneal_selftest.py`：`:841` 恒真表达式重写成对**冻结副本**（手抄的旧几何公式）的
  逐 t 逐位比较 + 反向控制（gated 版必须与之**不同**）；`head-vs-new` 改 `--old-commit` **必填**，
  且拒绝「两侧同一个文件」的自证。
* 变体 B 签名：`LogitBonusController.freeze()` 返回 `sig=("f", round(λ,9), scope, one_sided,
  fname, crc32(f))`；`subsample_buffer` 搬 `logit_bonus_sig`；守卫逻辑抽成
  `ppo_v3.check_logit_bonus_guard`（update 与自检共用同一实现），单测正/反两向。

## 4 交付

代码 + `docs/ppo_pipeline_audit_20261123.md` 追加 §修复记录（每项 file:line + 自检证据）；
新增三个自检/工具脚本；不跑训练。
