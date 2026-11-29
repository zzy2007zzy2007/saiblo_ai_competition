# 计划：unified 候选生成 —— decode 随机 shuffle + 不完整类组作废重采样

> 状态：**已实现 + 冒烟四关全过**（2026-11-14）；**A/B 未启动**（192 局采集在跑、CPU 紧）。
> 实现与读数：[`cand_resample_20261114.md`](cand_resample_20261114.md)。

日期：2026-11-14
设计出处：[`unified_cand_design_20261029.md`](unified_cand_design_20261029.md) **§7**
证据：[`lightning_cand_missing_probe_20261114.md`](lightning_cand_missing_probe_20261114.md)
（377/408 决策重跑、保真 100%：`_decode_group` 按类号升序 + 逐条 `can_apply` 静默丢弃 ⇒
「能放闪电但候选没有闪电」的 98.4% 是**闪电(17)排最后、被前面的 op 花光金币**）
实现文件：`code/my_ai/az_intent/unified_cand.py`（`_pick_group` / `_positions_for` / `_decode_group` /
`generate` 内嵌的 `_advance_shape`）/ `code/my_ai/az_intent/sparse_ucb.py`（dump header 抄一列）

## 0. 目标与硬约束

* 目标：让「顺序敏感」的组合（`拆塔(16)退币 → 闪电(17)` 这类）能被探索到**合法顺序**；
  并且**拒绝静默丢弃**——不完整类组作废重采样，最终收敛到「单类束」或「真买得起的组合束」。
* 硬约束：**默认关 ⇒ 现役逐位不变**（`AZAI_CAND_RESAMPLE` 未设或 `0`）。
* 只改**候选生成**（阶段 1）的池内容；阶段 2 的 flat 评估器一行不动。

## 1. 两个正交改动（同一开关 `AZAI_CAND_RESAMPLE=1`）

### 1.1 decode 顺序随机 shuffle

`_decode_group(group, positions)` 原来 `for ch, cell in zip(group, positions)`（`group` 是 `sorted` 的
类号元组 ⇒ 恒按类号升序）。改成：shuffle **索引序** `order`，再按 `order` 取 `group[i]`/`positions[i]`
（必须**同时**打乱两者的配对，否则类与位置会错配）。

* 随机流用 **`self._rng`**（`generate` 里 `np.random.default_rng(self._seed_of(net_out))`，
  种子 = `blake2b(action_map bytes + player) ⊕ (AZAI_CAND_SEED × 1000003)`）⇒ **状态指纹种子化、
  决策内可复现**；**不用**全局 `random`（否则同局面不可复现）。
* `self._rng is None` 或 `len(group) <= 1` ⇒ 不 shuffle（保持原序，安全阀）。
* shuffle 会让 `classes` 顺序变化 —— 只影响 `shape_pin` 锁定的「有序类序列」，unified 路径不看它。

### 1.2 不完整类组作废重采样

* `_decode_group` 返回 `(ops, classes)` 不变（外部有探针脚本按 2 元组解包），**额外**把逐槽的
  丢弃统计写进 `self._last_drop`：`n_slots / kept / none / dup / illegal / incomplete / incomplete_strict`。
* **判据（有意与 §7.2 的字面略有出入，理由如下）**：
  `incomplete = (none > 0 or illegal > 0)` —— 只有**真丢**（解不出 op 或 `can_apply` 失败）才算不完整。
  `dup > 0`（同一 op 三元组重复，如 `(21,21)` 基地升级两槽都解出 `UPGRADE_GENERATION_SPEED`）
  是**有意的去重**、bundle 语义不变，**不作废**。
  纯字面 `len(classes) < len(group)` 会把「基地升级 × 2」「单格重复类」这类**永远不可能完整**的
  形状判成不完整 ⇒ 它们永远不被接受、`N[c]` 不涨 ⇒ UCB 探索项一直最高 ⇒ 反复被采样 ⇒
  连续作废打满上限 ⇒ 提前停。`incomplete_strict` 仍然记下来（诊断/对照用），随时可切换。
* 作废的语义（在 bandit 主循环里）：**不推进位置游标**（用 `_positions_for(..., peek=True)` 先看
  再决定是否 `commit`）、**不产出候选**、**不记 `N[c]`**，直接回到 `_pick_group` 重采样。

### 1.3 记账 `N[c]` 从 `_pick_group` 挪到「被接受之后」（选 a，改动最小、语义最清晰）

* `_pick_group(rng, account=True)`：默认仍记账（外部 monkeypatch/单测调用 `_pick_group(self, rng)`
  不受影响）；`resample` 开时主循环传 `account=False`，改由新的 `_account(picked)` 在
  **至少一次 decode 完整并提交游标**之后记账。
* 语义：`N[c]` = 「c 出现在**真的产出了 op** 的类组里」的次数（UCB 的 n）⇒ 作废的采样不涨 n。
* ①「HOLD 恒进池」那条兜底路径的 `N[HOLD] += 1` 保持原样（它不是 bandit 采样）。

### 1.4 重采样上限（默认 8）

* 连续作废 `resample_limit` 次后：**先退化到单类束**（`_ucb_pick()` 的 argmax 单类，`legal` 类的
  位置掩码已含金币 ⇒ 单类束必完整），若单类束也走不动（位置穷尽/步数用尽）⇒ `break`。
* HOLD 已在 ① 恒进池，所以兜底不需要再造一条 HOLD 候选。
* 读数：`resample_stop` = 触发上限的次数。

## 2. 读数（`last_stats` / 日志 / dump）

* `last_stats`：`resample`（0/1）、`resample_limit`、`resample_n`（作废类组数）、
  `resample_hit`（作废之后第一次被接受 ⇒ 重采样成功次数）、`resample_stop`、
  `resample_dup_slots`（被判为「有意去重」而不作废的槽数）。
* verbose `[cand] gen mode=...` 行：**仅开关 ON 时**多打一段
  `重采样=作废N/命中M/停K`（默认日志逐字不变）。
* `az_bridge_ai` 的 `[cand] mode=...` 配置行：**仅 ON 时**追加 ` resample=1`。
* `sparse_ucb.SparseUcbConfig.cand_resample`（本模块**不消费**，只抄进 dump header）⇒
  从 dump 就能确认 A/B 的每一臂到底开没开。

## 3. 冒烟（`code/test_match/smoke_cand_resample.py`，照 `smoke_s1_light_reward.py` 的"子进程隔离 env"模式）

在真实的「能放闪电 + coins 刚过 90」快照上（探针点：`seed=9000412 round=59 p=0`，coins=93）重跑
部署同款阶段 1（`UnifiedCandidateGen` + `idle_rollout_values` + 部署 ckpt 的 posnet），落 JSON 后
父进程比对：

| 关 | 判据 |
|---|---|
| 0（接线） | env → 构造器 → `last_stats` |
| **A** | 不设 env vs 显式 `=0`：候选 `bundles/keys/scores` + 池 + `Q/N/N_total` + 关键 `stats` **逐字一致**（且 A 的候选不含 op21、与改动前同一条） |
| **B** | `=1`：该决策的候选清单里**出现含 op21 的候选**（之前 0 条），且它是「单闪电」或「拆塔→闪电」这类**完整**类组（`len(bundle) == len(classes)`） |
| **C** | 作废类组**没记账**：`N[17] == (含 17 的采样次数) − (含 17 且首槽就作废的采样次数)`，逐采样可对账；且 `N_total == Σ N[c]` |
| **D** | 同局面同 seed 跑两遍（两个子进程）：候选 `bundles/keys/scores` **逐字一致**（shuffle 可复现） |

## 4. A/B（**等 192 局采集跑完再跑**，脚本先写好）

`code/test_match/_cand_resample_ab.sh`：镜像 A/B，照 `_leaf_lightning_k_ab.sh` 的写法
（`ab_search_modes.py --paired-sides`、`A = 挑战臂 / B = 现役`、启动前硬校验「两臂只差一个变量」）。

* A 臂 = 现役 + `AZAI_CAND_RESAMPLE=1`；B 臂 = 现役（未设）。
* 32 局（seeds 100-115 × 2 座位），jobs=`JOBS`（默认 4-8），dump `chosen + EVERY=4`。
* 读：能放就放**释放率**（dump 算）+ 胜率 / Δhp + 闪电·局 + 建塔/拆塔/升级/HOLD + churn。
* 分析：`code/test_match/analyze_cand_resample.py`（复用 `analyze_leaf_lightning_k_lambda.scan_logs/
  scan_dump`，口径与 `s1_light_reward` / `lightning_k` 两批**逐列可比**）。

## 5. 判据（预注册，避免事后挑指标）

主判据：A 胜率 > 50% **或** Δhp(A−B) > 0；机制判据：释放率 ↑ 且 闪电/局 ↑；
否决项（churn）：建塔 < 0.75×B、拆塔 > 1.5×B、闪电/局 < 0.7×B。
⚠️ 32 局/档 2SE ≈ ±18pp ⇒ 只看点估计会骗人，结论必须带 Wilson/配对 t95。

## 6. 提交

1. 「实现 + 冒烟」一个 commit（本计划 + 实现 + 冒烟脚本 + A/B 脚本）；
2. A/B 结果再补第二个 commit（结果文档 + 结果表）。
