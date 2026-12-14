# PPO 训练逐类原始优势统计（2026-11-29）

## 目的

每个 iter 在 `train.jsonl` 记录实际选中动作类的归一化前优势 `A_t` 分布，便于判断升级、EMP、HOLD 等动作收到的策略信号。当前无 Q、`critic=vsep`、`gae_lam=1` 时，`A_t=G_t−V(s_t)`；有 Q 辅助奖励时，`G_t` 使用含辅助奖励的有效奖励。`critic=none` 时 `A_t=G_t`。

## 实现

在 `PPOTrainer.update` 算好 `g_eff`、且尚未做整批归一化时，按 buffer 的 `macro_id`（网络输出槽位）分组。每个非空类记录 `class_id`、`n`、`mean`、`median`、正/负/零次数；以次数可直接计算比例。日志使用 HP 原始单位（若 `ret_norm=1`，先乘回 `sigma`）。`iter_log` 透传这一小段结构；`collect-only` 填空列表。每 iter 最多 24 项，不保存逐决策优势，不明显增加日志大小。

## 验证

用合成 buffer 检查正负零计数与总决策数、`critic=none` 和 `critic=vsep` 两条路径；确认 JSONL 可序列化、现有 PPO 检查不受影响。当前运行中的 50 iter 不热加载代码；历史轮次依赖单独的固定种子复采。

实现后验证：合成优势 `[-2,0,4,3]` 在两个类上的计数、均值和正负比例符合预期；`ppo_v3.py --selftest` **27/27 PASS**。自检暴露的老路径 `_adv_std_env` 未初始化也已修正（原运行中的 `vsep` 分支不受影响）。
