# 把旧数据集与旧对战日志搬到 F 盘（2026-11-30）

> 起因：D 盘只剩 60.9 GB。用户确认清单后执行搬运；**F 盘本来就是镜像工作区结构**
> （`F:\2026智能体大赛_新2\training_history\…`、`…\match_results\…`），所以按**同相对路径**搬过去。
> 原位置**保留空目录并写 `README_MOVED_TO_F.md`**（106 个），不删目录、不做目录链接。

---

## 1. 结果

| 项 | 数值 |
|---|---|
| D 盘可用 | **60.9 GB → 193.0 GB**（净释放 ≈ 132 GB）|
| F 盘可用 | 291.0 GB → **142.6 GB** |
| D 盘工作区总大小 | 202.1 GB → **53.7 GB** |
| 搬迁目录数 | **107**（4 个数据集 + 103 个 `match_results` 目录）|
| 原地 README | **106 个** `README_MOVED_TO_F.md` |

> 说明：`collect_v3_full` 那一份在第一次尝试时就已搬完并归位，README 由手工补的命令生成，
> 因此 README 计数比"107"少 1；其目标位置与内容已核对（979 文件 / 50.95 GB）。

## 2. 搬走了什么

### 2.1 `training_history` 的 4 个旧数据集（113.6 GB）

| 目录 | 大小 | 文件数 | 内容 |
|---|---|---|---|
| `collect_v3_full` | **50.95 GB** | 979 | 采集管线的 dump（400 个 `.jsonl` 为主）|
| `distill_top2` | **39.65 GB** | 723 | 蒸馏数据集（`.npy` + `.bin`）|
| `value_retrain_v2` | **19.65 GB** | 55 | 价值网重训数据（29 个大 `.npy`）|
| `qnet_action` | 3.36 GB | 191 | 旧 qnet 动作数据 |

⇒ 都是**一次性数据集产物**，当前 PPO 线（边跑边采集）用不到。

### 2.2 `match_results` 中 2026-11-23 之前的目录（103 个 / 约 34.8 GB）

最大的几个：`qmlp_leaf_ab_20261115` 9.54 GB、`leaf_lightning_k_vs_incumbent_ab_20261112` 7.08 GB、
`leaf_kill_k_vs_incumbent_ab_20261107` 2.01 GB、`coin_kill_combo_ab_20261108` 2.01 GB、
`value_v1_vs_incumbent_ab_20261111` 1.82 GB、`s1_light_reward_…_20261113` 1.83 GB。

### 2.3 刻意保留（没搬）

| 目录 | 大小 | 原因 |
|---|---|---|
| `match_results/ladder_logs` | 6.62 GB | 近一周（11-28）|
| `match_results/us_vs_external` | 5.41 GB | **现役对外对战输出目录**（`_us_vs_external.sh` 往里写），虽 mtime 是 10-30 但仍在用 |
| 其余 6 个近一周目录 | < 0.02 GB | 近一周（11-23 之后）|

## 3. 一个必须记的冲突

F 盘 `training_history\distill_top2` **本来就有另一份**（28 文件 / **85.10 GB** / 内容最新到 2026-10-20），
与 D 盘这份（723 文件 / 39.65 GB / 11-22）**不同**。

⇒ 处理：把 F 盘那份旧的**改名**为 `training_history\distill_top2_old_20261020`（保留），
再把 D 盘这份放到正式名 `distill_top2`。**没有合并、没有覆盖。**
⇒ 脚本里也内置了这条规则：目标已存在且非空 ⇒ 先改名 `<名>_old_<最新日期>`，绝不合并。

## 4. 安全设计（每个目录都执行）

```
① robocopy /E /MOVE /R:1 /W:1 /MT:8
② 退出码 ≥ 8 ⇒ 判定失败，源目录保留
③ 搬完核对目标文件数 ≥ 源文件数，不足 ⇒ 判定失败，源目录保留
④ 只有 ②③ 都过，才清空源侧剩余文件、在原位置建空目录 + 写 README
```

> 第一次尝试中途被叫停时，`collect_v3_full` 的目标侧已拷完 979 文件 / 50.95 GB，
> 源侧只剩 8 个文件；这 8 个文件**逐个核对过大小完全一致**后才删除。

## 5. 如何取回

单个目录：
```bash
robocopy "F:\2026智能体大赛_新2\training_history\distill_top2" \
         "D:\2026智能体大赛_新2_distill\training_history\distill_top2" /E /MOVE
```

或者**直接在 F 盘那份镜像工作区里干活**（相对路径一致）。

## 6. 影响与注意

- **代码里对 `training_history/distill_top2`、`collect_v3_full`、`value_retrain_v2`、`qnet_action`
  的引用会失效**（这些路径现在只有 README）。涉及 88 / 132 / 51 / 201 处引用（多为旧管线脚本）。
  ⇒ 真要用时按 §5 取回，或把脚本根目录换到 `F:\2026智能体大赛_新2`。
- `match_results` 的旧目录**没有代码引用**（它们是输出），搬走无影响。
- `training_history/` 与 `match_results/` 都在 `.gitignore` 里，**不影响 git**。

## 7. 复现脚本

- `_tmp_move_to_F_20261130.py`（最终版，Python + robocopy）
- `_tmp_move_to_F_20261130.log`（完整逐目录日志）
