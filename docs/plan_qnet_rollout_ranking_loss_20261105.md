# 计划：用 ranking loss（非 MSE）重训 rollout 标签 Q 网

> 2026-11-06 计划（文件名按任务约定用 20261105）。
> 上游：`docs/qnet_rollout_label_20261105.md`（MSE 版 rollout 标签 Q 网的全部读数）、
> `docs/plan_qnet_rollout_label_20261105.md`（数据构造）。
> 脚本：`code/test_match/train_qnet_rollout_label.py`（**加一个新子命令，不动 MSE 版**）。

---

## §1 要回答的问题

MSE 版（`checkpoints/qnet_rollout_s1.pt`）已经把"动作排序"从 terminal 标签的 ≈0 推到
**决策内 corr_pool +0.415 / R² 17.1%**（编码天花板 51.9%），但：

| 症状 | MSE 版读数 |
|---|---|
| 幅度被压扁 | σQ/σy = **0.44×**（中心化标签版 0.40 ⇒ 不是局面方差稀释，是 MSE 收缩） |
| 决策层不改变选择 | argmax **95.2%** 落 HOLD（标签 52.1%）、regret 0.647 vs **无脑 HOLD 0.698**（只赢 7%） |
| 天花板只吃 1/3 | 17.1% / 51.9% |

上游结论是"瓶颈在**目标函数**（MSE 不适合排名）+ 编码（丢位置）"。本实验只换**目标函数**（不补位置），
检验：**ranking loss 能不能把幅度提上来、regret 压下去？** 如果 ranking loss 也不能，那"瓶颈在目标函数"这条
诊断就被证伪/削弱，剩下的解释只能是编码（位置）或容量。

## §2 设计（只加不减）

### 2.1 标签：s1 **减决策内均值**（`s1_centered`）

* 数据：`training_history/collect_v2_s1/*.cand.jsonl` → 已建好的缓存
  `training_history/qnet_rollout_label/cache/`（2,143,202 条候选 / 172,752 决策点，**复用，不重建**）。
* `y = s1 − mean(s1 | 决策点)`，std = 0.0709（1.42 HP），把 96% 的局面价值去掉，只留动作差。
* ⚠️ 注意：**两种 ranking loss 对"决策内加常数"都是不变的**（softmax / 成对差都只看差），
  所以"先中心化"在数学上是 no-op，它的作用是**让"我们在学什么"这件事显式化**
  （也让 `σQ/σy` 的 y 口径干净）。这点要在文档里写清楚，不能假装中心化是效果来源。

### 2.2 损失（两种，都试）

**(a) listwise softmax 交叉熵（蒸馏 4 类里的 listwise）**

```
t = softmax(s1_centered / τ)        # 决策内
p = softmax(Q / τ)                  # 决策内
loss = CE(t, p)                     # 逐决策点求，batch 内平均
τ ∈ {0.02, 0.05, 0.1, 0.5, 1.0}     # 任务要求 0.1/0.5/1，另加两个更锐的
```

* **为什么它应该修"幅度"**：这个目标的**最优解是 Q = s1_centered + 决策内常数**（逐点、精确），
  即 `σQ/σy → 1`。MSE 在 ρ=0.42 的噪声下最优解是 0.44×，ranking 目标**没有收缩的理由**。
  ⇒ 这是本实验最锋利的假设：**如果 listwise CE 也把幅度压在 0.44×，说明收缩来自网络表达力/优化，不来自损失。**
* τ 的物理意义：`s1_centered` 的决策内极差均值 3.50 HP = 0.175 标签单位。τ=1 时 target 几乎是均匀分布
  （**近乎无梯度**），τ=0.02 时 target 接近 one-hot（**只学 argmax**）。所以 τ 扫描本身就是在
  "学排序形状"和"学 argmax"之间移动 —— 预期中间某个 τ 最好，这条要写进结论。

**(b) pairwise margin（RankNet 式 hinge）**

```
同一决策内所有 s1_i > s1_j 的对：loss += max(0, margin − (Q_i − Q_j))，margin = 0.1
loss = 有效对上的平均
```

* `s1_i == s1_j` 的对（同多重集、走出同一状态）**直接丢掉**（不提供排序信号）。
* 全部 23.6M 对/全数据（train 约 19M/epoch），GPU 上按 batch 逐决策点现算（`np.triu_indices` 按 n 缓存）。
* **预期它有幅度问题**：hinge 只要求 `Q_i − Q_j ≥ 0.1`，一旦满足梯度就为 0 ⇒ **尺度由 margin 决定、
  不由标签决定**（典型真值 |Δ| 只有 0.07 标签单位）⇒ 幅度大概会停在 0.1/0.07 ≈ 1.4× 附近或更低，
  而 listwise 的尺度是有唯一最优的。**这正好用来分辨"换损失"和"改尺度"。**

### 2.3 训练（与 MSE 版同配方，只换损失与 batching）

| 项 | MSE 版（不动） | ranking 版（新增） |
|---|---|---|
| 模型 | `QNetEmb`（action_mlp 24→64 + q_head 192→128→1，26,433 参数） | **同** |
| encoder | 冻结，`state_emb(172752,128)` 预计算 | **同** |
| 优化 | Adam lr 3e-4, betas (0.9,0.999), 10 epoch, batch 512 样本 | 同超参，**batch = 128 个决策点**（≈1,590 条候选），15 epoch |
| 留出 | 按局 20 局（`seed=0` 同一排列） | **同** |
| 选 epoch | val MSE 最小 | **val 成对排序准确率最大**（尺度无关，且不是主报告的 corr/R²/regret） |
| batching | 样本级打散 | **决策点级打散**（ranking 损失天然要整组候选一起算） |

### 2.4 评测（全套复用 `--analyze` 的 §1–§3）

在**同一批留出样本**（20 局 / 13,096 决策点 / 163,747 候选）上与 MSE 臂同表对比：

1. 决策内 **corr_pool / R²c_agg / σQ/σy（幅度）/ Spearman / top-1 / 非HOLD top-1 / regret HP**；
2. `argmax` 落在哪类动作（HOLD 占比是不是从 95% 降下来）；
3. **`∂Q/∂a@HOLD` 与 `ΔQ(s,c)` 动作价值表**（闪电/建塔/降级/HOLD 为主）+ 与数据侧决策内配对差的 r/RMSE；
4. `ΔQ` 随金币的**形状**（建塔 r(形状) 是不是还 +0.96）；
5. Q 的 within/between 方差分解（`within占比` 应该大涨）。
6. **regret vs 无脑 HOLD**（0.698 HP）—— 这是"值不值得"的最终读数。

### 2.5 产物

| 产物 | 路径 |
|---|---|
| ckpt | `training_history/qnet_rollout_label/qnet_rk_list_t{τ}.pt`、`qnet_rk_pair_m010.pt`；最好的一个拷进 `checkpoints/` |
| 训练历史 | `training_history/qnet_rollout_label/hist_rk_*_seed0.json` |
| 分析 | `training_history/qnet_rollout_label/analysis_rank.{json,npz}`（**新文件名，不覆盖 MSE 版的 `analysis.*`**） |
| 日志 | `training_history/runs/<ts>_qnet_rollout_rank_*`（走 `code/run_logged.sh`） |
| 文档 | `docs/qnet_rollout_ranking_loss_20261105.md`（§1 损失设计 / §2 ranking vs MSE / §3 结论） |

## §3 预注册的判读（防止事后讲故事）

| 观察 | 结论 |
|---|---|
| listwise 幅度 → 1.0±0.15 且 regret < 0.55 | **目标函数就是瓶颈**，MSE 的收缩是主因，值得换成 ranking 头 |
| 幅度 → 1.0 但 regret 没降 / argmax 仍 95% HOLD | 幅度被修好了，但**排序质量**（ρ=0.42）才是 regret 的瓶颈 ⇒ 下一步必须补位置编码 |
| 幅度仍 ≈0.44× | **收缩不来自损失**（来自表达力/容量/冻结 encoder），上游"瓶颈在目标函数"的诊断**被证伪** |
| listwise 明显好于 pairwise | 尺度信息（"差多少"）有用 —— 蒸馏式 listwise 优于纯序数 hinge |
| pairwise 幅度乱（≫1 或 ≪1） | hinge 的尺度由 margin 定，不是标签 ⇒ **不要用 pairwise 直接当部署 Q** |

## §4 风险与限制

1. **候选池按 s1 top-k 截断**（`pool_mult=1.5`, k=48）⇒ s1 的决策内极差被人为压缩，ranking 标签本身有偏。
2. **决策内 R² 天花板 51.9% 不变**（编码不动）⇒ 期望上限就是 51.9%，别拿 100% 当分母。
3. **listwise 的 target 是"评分的 softmax"**，不是真概率；τ 是自由超参，扫 τ 本身有 5 次选择机会
   （轻度过拟合到 val，但 val 是按局留出的、且选择准则不是主指标）。
4. **regret 用的是 s1 标签当真值**（不是真引擎回报）⇒ 只说明"更贴 rollout 分"，不说明"更强"。
5. 只跑 seed 0 主表 + 最优臂 seed 1 复核。
