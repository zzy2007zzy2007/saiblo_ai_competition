# 计划：阶段 1 闪电奖励（动作 rollout 分上加）+ A/B

日期：2026-11-13
前置：`two_hypotheses_quant` §3.3 说「能放就放」只有 43.6%，其中 **34.3% 是闪电卡在阶段 1 的
bandit + top-k**（候选生成就被刷掉）；反事实差分测出闪电因果贡献 **+4.10 HP**。
`AZAI_LEAF_LIGHTNING_K`（阶段 2 叶子奖励）正在跑五档 λ A/B。

## 1. 想法

阶段 1 候选生成里，闪电候选的 rollout 分系统性偏低 ⇒ 在 top-k 排序里被刷掉。
修法：**在动作 rollout 分上，给含闪电（op 21）的候选直接加一个固定偏置**，让闪电更容易进 top-k。
这是「阶段 2 叶子 lightning_k」的正交杠杆：一个管「进不进菜单」，一个管「进了值不值」。

## 2. 实现（unified_cand.py，最小改动）

- 加 env `AZAI_CAND_LIGHTNING_S1_REWARD`（默认 0 ⇒ 零影响、逐位不变）；
- 在 `_emit`（line 667-672）里，`score = mean(vals)` 之后：
  `if any(int(o[0]) == 21 for o in bundle): score = score + reward`；
- 量纲：HP（rollout 分就是终局血差 HP 量纲）。reward 扫 **{1, 2, 4}**（= 反事实 +4.10 的 1/4、1/2、1 倍）；
- dump header / last_stats 里加 `s1_light_reward`（方便 A/B sanity + 复现）。

## 3. 冒烟（必做）

- 默认 0 时与现役**逐位一致**（用 smoke 脚本对照：不设 env vs =0 的候选清单逐字相同）；
- 开 reward 时，含 op21 的候选 score 精确 +reward，其余候选不动。

## 4. A/B（排在 lightning_k 五档之后，别和它抢 CPU）

- A 臂 = 现役 + `AZAI_CAND_LIGHTNING_S1_REWARD=λ`，λ ∈ {1, 2, 4}；
- B 臂 = 现役；
- 32 局/档（seeds 100-115 × 2 座位，`ab_search_modes.py --paired-sides`），jobs 8-12；
- 读：A 胜率 / Δhp / **闪电·局 / 「能放时释放率」** / 建塔 / 拆塔 / 升级 / HOLD（释放率用 dump 算，口径同 lightning_k 那批）；
- 对照：K_KILL=0.01（62.5%、闪电 +43%）、lightning_k 五档。

## 5. 判据（诚实）

- 闪电释放率是否上升（逼近 K_KILL 的 +43% 甚至更高，因为解决了 34.3% 的候选生成瓶颈）；
- 胜率是否 >50%、有没有 churn（建塔暴跌 / 拆塔暴涨 / 闪电崩）；
- 和 lightning_k 叠加时是否还有增量（两个杠杆正交）。

## 6. 提交

结论写文档 + experiment_log，仓库身份 + trailer（`Co-authored-by` + `Session-Id: $env:DSH_SESSION_ID`
+ `Session-Parent: session-001e6cfc-688f-4d02-97c9-0dbf83c6f24a`）。只提交脚本+文档。
