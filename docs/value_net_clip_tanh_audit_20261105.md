# 值网的 "clip + tanh" 审计：怎么来的、现在怎么做、要不要重训裸标签（2026-11-05）

> 审计对象：值网目标 `clip((hp_us − hp_opp)/20, ±1)`（**clip**）+ 部署侧 `value = tanh(裸输出)`（**tanh**）。
> 触发：用户怀疑"clip 到 ±1 + tanh 会压平量级，读不出大胜 vs 险胜 / 90 台阶"。
> 数据/代码：全部只读核对 + 一个 40 秒的只读探针 `code/test_match/probe_value_tanh_cost.py`
> （产出 `docs/figures/probe_value_tanh_cost.json`），**没有训练、没有跑对局、没有改任何默认值**。

---

## 0. 三句话

1. **clip 和 tanh 是两次独立决策**：clip 来自 2026-08-04 的"价值目标 = 饱和血量差"定稿（2026-08-06 落地 `0d1f167`，理由含"钳到 [-1,1] 保证 PUCT 的 Q 有界"）；tanh 是**同一次定稿里作为"包装层兜底"**加的（`docs/alphazero_intent_mcts_plan.md:171`），动机是"热启动的 ES 价值头会输出 ~1.5e7"。**"裸标签/无 tanh"的替代方案在 2026-09-08 就被装成开关了（`8c0c2ca`，commit message 逐字复述了现在这个怀疑），但 `docs/experiment_log.md`（≈1.42 万行）和 `docs/` 全库 grep `no-value-tanh` 零命中 ⇒ 那个实验没有留下任何读数**，所以这不是"测过并否定"，而是"提过、没测"。
2. **label 公式**：`v = clip((hp_self − hp_opp)/20, −1, +1)`，平局且判了胜负给 `±0.1`；`HP_SCALE=20`，基地满血 50 ⇒ **原始值域是 [−2.5, +2.5]，clip 砍掉的是 ±20 HP 以外的部分**。clip 发生在**采集时**（`az_selfplay.py:638`、`ingest_bridge_dump.py:67`），npz 里只有 clip 后的 `value_target`，训练脚本无法撤销。**Q 网的 label 也是这同一个 clip 过的 `value_target`（`qnet_action.py:261,279-282`），不是裸血差**——Q 的"裸"只在**输出端**（`q_head` 无 tanh，部署也不加）。
3. **不值得为了"读出大胜 vs 险胜 / 90 台阶"去重训裸标签值网**。实测（§2.4）：现役网只有 **0.44%** 的帧 \|tanh\|>0.9，`Spearman(raw,label) ≡ Spearman(tanh,label) = 0.5114`（**tanh 是单调变换，排序一位都没变**），分区 MAE 在 \|label\|≥0.8 上 raw 11.78 HP vs tanh 12.09 HP ⇒ **tanh 只值 0.3 HP（2.5%）**；而 90 台阶处 V≈0.157，`1−v² = 0.975` ⇒ **tanh 在 90 台阶上最多只能解释 2.5%，"缺 90 台阶"跟 tanh 无关**。真正压平量级的是**网自己的收缩**（label=+1.0 的帧裸输出只有 +0.63）+ 标签噪声（R² 天花板 0.45–0.47）。成本确实很低（10 epoch ≈ 12 min），但收益更可能是 0；**若要做，正确做法不是"裸输出"，而是 `S·tanh(x/S)`（S=2.5）+ 标签 clip 到 ±2.5 + 终局叶子同尺度**（§4.2），这样保住"Q 有界"这个 PUCT 前提，同时在观测范围里几乎线性。

---

## 1. 历史：clip 与 tanh 分别是什么时候、为什么进来的

### 1.1 clip 的来历（2026-08-04 定稿 → 2026-08-06 落地）

`docs/alphazero_intent_mcts_plan.md:156-171`（价值头一节）是**唯一把理由写全的原始文档**，日期 2026-08-04，标注"用户决策"：

```
v_terminal = clip((hp_us_final - hp_opp_final) / 20, -1, 1)
若 hp 相等但引擎判了胜者（平局规则，实测极罕见）：v = ±0.1
```

四条理由（原文）：
1. 胜利条件就是基地血量，`sign(血量差) ≈ 胜负符号`，最大化期望血量差 ≈ 最大化胜率（不和比赛目标脱节）；
2. **连续目标比 ±1 二值目标更好拟合**，小样本更容易看到学习信号；
3. 与当时的价值头训练目标 `(hp_us-hp_opp)/20` **同尺度** ⇒ 热启动兼容；
4. **"钳到 [-1,1] 保证 PUCT 的 Q 有界"**。

落地 commit：`0d1f167 2026-08-06 feat(az_intent): bundle-MCTS AlphaZero training pipeline (T1/T2) + smoke test`（`git log -S 'np.clip(diff / HP_SCALE'` 的最早一条）。

⇒ **clip 的动机是"目标定义 + 有界性"，跟"能不能区分大胜/险胜"从来没被讨论过**。设计时显然默认了"±20 HP 以外都一样"（满血 50 ⇒ 理论上限 ±2.5）。

### 1.2 tanh 的来历：同一份定稿里的"包装层兜底"，不是精度决策

同一节紧跟着写（`alphazero_intent_mcts_plan.md:171`）：

> **价值头网络结构不改**（保持裸 Linear）：目标有界 [-1,1]，MSE 回归即可，无需 tanh（PPO 时代去掉 tanh 是因为血量差无界，现在目标有界）。**但搜索包装层对 value 过 tanh** 保证 Q 始终有界（实测见下）。

"实测见下"指同文档 `:173,230`：热启动时 **ES checkpoint（gen_0118）的价值头在几乎所有局面输出 ~1.5×10⁷**（ES 的胜率适应度不监督价值头，权重漂移成了垃圾），直接用进 PUCT 会摧毁搜索。⇒ **tanh 是给"可能输出 1.5e7 的坏网"准备的保险丝，前提假设是"好网的输出本来就落在 [-1,1] 里，所以 tanh 无害"**。

`code/my_ai/network.py:184-186` 保留了这个分工的注释（"value head — bare linear output (no Tanh). The value target can exceed [-1,1], so Tanh would cap the range and inflate GAE error." —— 这句是 PPO 时代的原文，说的是 **GAE**，与本项目的 PUCT 无关，属于历史残留）。

### 1.3 "替代方案测过吗"：开关装了，读数没留

- `8c0c2ca 2026-09-08 feat(az_intent): net_fn 支持跳过 tanh（--no-value-tanh 实验）`，commit message 原文：
  > 大尺度 abs 标签训的价值头 raw 输出 ±2+，推理时 tanh 压到 ±1 饱和，**可能抹平局面间区分度**。加 value_tanh 开关在 eval/搜索时保留 raw 输出测试是否修复价值头失准。
- 开关至今还在：`code/my_ai/az_intent/eval.py:385`（`--no-value-tanh`）、`eval.py:448`。
- **但没有任何一条读数**：`docs/experiment_log.md` grep `no-value-tanh` / `no_value_tanh` = 0 命中；`docs/` 全库 grep 同上 = 0 命中。当时的注意力全部转到"价值头训不好是不是数据问题"（`733769a`、`a2e73b2`：同 init 同方法只换数据，gen 重放 34.4% vs az 自对弈 9.4%；terminal 标签重训 3.1%）⇒ **结论是"数据/标签的性质问题"，tanh 这条支线被放弃了**。

⇒ 所以对"当时有没有测过、结论是什么"的准确回答是：**提过、装了开关、没测、然后被"数据才是瓶颈"这个更大的结论盖过去了**（这个"数据才是瓶颈"的判断后来被 2026-10-19 的 5000 局实验进一步确认：R² 只 +0.018、实战 +3.9pp 不显著）。

### 1.4 tanh 后来只在一种情况被关：`rel` 头（scale>1），理由是"tanh 明显错"

2026-10-06 的 rel/kgeo 标签线（`posnet_Vrel50/Vk50` 等）`--label-scale` 3.4–4.0，裸输出幅度 ~±4 ⇒ tanh 会把它们全压到 ±0.999。
`docs/experiment_log.md:5735`：`⇒ 正确部署 env = AZAI_VALUE_TANH=0 + AZAI_REL2ABS=1.0（tanh 必须在还原之前不生效）`；`train.py:35-46` 的 docstring 也写了 "`value_tanh=False` keeps the raw output (experiment: tanh saturates large abs-label-trained value heads, flattening discrimination)"。

⚠️ **注意这条历史的方向**：它证明的是"**标签尺度超出 ±1 时 tanh 必须关**"，不是"tanh 有害"。而现在的 terminal 标签被 clip 在一个 ±1 的盒子里，恰好落在 tanh 的准线性区 ⇒ 历史经验**不能直接搬过来当"该关 tanh"的证据**。

### 1.5 用户说的"§5.3 历史事故"到底是什么事

`code/my_ai/az_intent/value_override.py:27-31` 引的是 `docs/value_net_pipeline_survey.md:344-349`，真实事件在 `docs/small_value_net_20261027.md:283-288` / `small_value_net_integration_20261027.md:63-68`：

- 小网是**在 z-score 标签上训的**（`y_std=0.3861`），部署侧 `AZAI_VALUE_TANH=1` **只做 tanh、不做反归一化**；
- 漏了把 `y_std/y_mean` 折进 `value_head.2` ⇒ 输出被放大 **1/0.386 ≈ 2.6×**；
- 后果：`|tanh|>0.9` 的帧从 **0.00% → 5.70%**、Pearson(tanh) 0.9708 → 0.9513、"|v|>0.5 的叶子彼此几乎分不开"，而且**会和终局叶子（±1）撞在一起 ⇒ 排序被压平**。

⇒ **那次事故的根因是"量纲/归一化错"，tanh 只是把错放大的显影剂。** 项目史上**没有一次事故的根因是"tanh 本身让读数变差"**。这也是本审计要强调的分辨：`tanh 有害` 与 `tanh 会把别人的错放大` 是两件事。

### 1.6 谁把 tanh 搬进了**训练**：只有 `train_value_antwar.py`（2026-10-10）

`1794cc0 2026-10-10` 新写 `code/my_ai/train_value_antwar.py`（`experiment_log.md:8756`），loss = `MSE(tanh(raw), target)`，动机是**"与部署口径一致"**（同一条口径曾经在 rel 头上出过事）。这条口径只影响它产出的 `grafted_sdk_A_vs2.pt` / `grafted_sdk_A_vsearch.pt` / `value_search_net.pt`。

**而现役 `checkpoints/posnet_A_k5_m32.pt` 的 `value_state` 不是它产的**：
- 血统 `gen0120 → az_fixed/mix_r10p_vw_pol_frozen.pt → three_mix_r10p_vw_pol_frozen.pt → posnet_A_k5_m32`（`docs/next_step_survey_20261005.md:1`）；
- `value_state` 来自 `valnet_A2`，元数据 **`valnet_label=terminal, valnet_epoch=2`**（同上文档）；
- 那条线的训练是**裸 MSE**：`value_warmup.py:276 F.mse_loss(out["value"], v_tgt)`、`train_value_net.py:336-337 mse_loss(out, vv)`（它的 `--out` 直接写部署可加载的三网 ckpt）。2026-11-01 的 9 臂重训（`docs/value_net_retrain_v1_20261101.md`）也是走这条路，`terminal` 臂被标为"= 现役口径，重训对照"。

⇒ **现役值网是"裸输出回归 clip 标签"训练出来的，tanh 只加在推理上。** 用户前提里"值网训练第 97 行 `v = tanh(model(x)["value"])`"是真的，但那是**另一个训练脚本**，`posnet_A_k5_m32` 不走它。

---

## 2. 当前实现的确切细节

### 2.1 label：公式、量级、clip 发生在哪一步

| 项 | 值 | 出处 |
|---|---|---|
| `HP_SCALE` | 20.0（值单位 = 20 HP） | `mcts.py:46`、`pmulti_net.py:25`、`train_value_aux2.py:53` 等 9 处同值 |
| 基地血量 | **初始 50**，每只工蚁到达 −1，≤0 立即结束 | `Ant-Game/README.md:175` |
| 理论原始值域 | **±2.5**（= ±50 HP） | 50/20 |
| 平局破平 | `diff==0` 且判了胜负 ⇒ `±0.1` | `selfplay.py:43`、`mcts.py:223`、`az_selfplay.py:640` |
| clip 位置 | **采集时**（不是训练时） | `az_selfplay.py:638-643`（自对弈）、`ingest_bridge_dump.py:56-71`（bridge 采集，从 ladder 日志 `base_hp=` 反推） |
| 落盘 | npz 只有 `value_target`（已 clip），`pkl_to_value_npz.py:38-46` 原样透传成 `target` | 同左 |
| 训练读取 | `train_value_antwar.py:45`（`z["target"]`）、`train_value_net.py` 的 `value_target.npy` | — |

**256 局 `collect_v2_s1` 的实测（用 `*.replay.json` 的 `result.hp` 还原终局血量）**：

| 统计 | 值 |
|---|---|
| 原始 margin（hp0−hp1）| min **−26** / max **+30** / mean +0.15 / **std 11.90 HP** |
| \|margin\| 分位 | p50 **9**、p75 14、p90 **20**、p95 20、p99 23、max 30 |
| **被 clip 的局** | \|margin\| ≥ 20 的 **30/256 = 11.7%**（>20 的 21 局 = 8.2%；**帧加权 9.3%**） |
| 会不会到 ±2.5 | **不会**——满血 50 理论上限 50 HP，但实战最大只到 30 HP ⇒ 裸标签的**真实**值域是 **±1.5**，不是 ±2.5 |
| 标签 std（clip 后 / 不 clip）| 0.566 / 0.595（**clip 只削掉 5% 的 std**） |
| 平局破平触发 | **0 次**（256 局没有 diff==0 的）；`±0.1` 出现的 13 局是 margin=2 的局，不是破平 |
| 超时局 | **0**（rounds 200–446，上限 512） |

⇒ **"clip 把 [-2.5,2.5] 砍成 [-1,1]"这个描述在量级上是对的，但在这批数据上只影响 11.7% 的局（9.3% 的帧），而且砍掉的部分最多 30−20=10 HP。** 这不是"值域被砍掉 60%"那种伤害。

### 2.2 tanh 到底在哪：一张分工表

| 位置 | 有没有 tanh | 证据 |
|---|---|---|
| `value_head`（网络结构） | **没有，裸 `Linear(64→1)`** | `network.py:210-214`（注释在 `:184-186`） |
| 训练 loss：`train_value_antwar.py` | **有**（唯一一个）| `:97 v = torch.tanh(model(xb,xs)["value"]...); :98 loss=MSE(v, yt)` |
| 训练 loss：`train_value_net.py`（9 臂 / 现役血统） | **没有**（裸输出回归） | `:336-337` |
| 训练 loss：`value_warmup.py`（vprior 线） | **没有** | `:276` |
| 部署：`az_selfplay.make_three_net_fn` | **有，默认开** | `:151 value_tanh: bool = True`；`:186-187 value = tanh(v_t) if value_tanh else v_t` |
| 部署：bridge 读的环境变量 | `AZAI_VALUE_TANH` **默认 "1"** | `az_bridge_ai.py:1238 bool(int(_env("AZAI_VALUE_TANH","1")))` |
| 部署：`make_net_fn_from_ckpt` / `make_split_net_fn` | 默认开 | `az_selfplay.py:213`、`train.py:30,71` |
| rollout 叶子批评估 | 默认开 | `value_batch.py:24,60-61` |
| flat rollout 叶子 | 默认开 | `flat_rollout_greedy.py:74,133,524-525` |
| **终局叶子**（三个搜索实现） | **不 tanh，但被 `clip(±1)`** | `mcts.py:218-225`、`bundle_mcts.py:541-548`、`value_batch.py:38-45`（"终局状态用 ±1 代替网络输出"） |
| 相对标签还原（rel 头） | 必须关 | `az_selfplay.py:188-189`；`docs/experiment_log.md:5735` |

⚠️ **两个必须记住的后果**：
1. **训练/部署口径在现役网上是一致的（都裸）**，只是**推理时多套了一层 tanh**。所以"训练时用 tanh、部署时用裸"这种不一致**不存在**；真正的不一致是 `train_value_antwar.py` 那条支线（训练在 tanh 空间算 loss）与"标签本身被 clip 在 ±1"之间的信息损失。
2. **终局叶子是 `clip(±1)`、非终局叶子是 `tanh(raw)`，两者靠"都落在 [-1,1]"这个巧合对齐。** 一旦值网输出能超过 1（裸标签 + 无 tanh 的直接后果），**"能一步赢"的终局叶子（=1.0）会被"还没赢但值网看好"的非终局叶子（1.3）压过去 ⇒ 搜索会不急着收棋**。这是这次改造里**唯一一个会真出事**的耦合点，见 §3.3-风险①。

### 2.3 Q 网对照：Q 的 label **不是裸的**，裸的只是输出

| | 值网 `V(s)` | Q 网 `Q(s, a_actual)` |
|---|---|---|
| label 来源 | npz `value_target` = clip(HP差/20, ±1) | **同一个 npz `value_target`**（`qnet_action.py:261 terminal = z["value_target"]`、`:279-282`）|
| label 被 clip | ✅ ±1 | ✅ ±1（**不是裸血差**）|
| 输出端 | 裸 `Linear`，**部署再套 tanh** | 裸 `Linear`，**部署不套 tanh**（`QNetScorer.score_actions` 直接返回 q_head 输出）|
| 训练 loss | 裸 MSE（现役）/ `MSE(tanh)`（train_value_antwar） | 裸 MSE |
| 额外输入 | 无 | 24 维动作多重集（`action_mlp`） |
| 训练数据 | 2026-09 的 vprior 数据 | `collect_v2_s1` 同分布（**样本内读数**） |

⇒ **"Q 网能读出 90 台阶、值网读不出，所以差别在 tanh"这个推断不成立**——两者 label 完全相同、都是裸输出回归，唯一实质差别是**动作通道 + 同分布训练 + 标定**。`docs/qnet_actual_vs_coins_20261105.md:152-165` 自己的分解也是这个结论：`Q − V = −1.06 HP` 是**整条线的常数偏移**，扣掉常数后三段只差 +0.03/−0.15/+0.17 HP，"真正的形状差只有 90 那一下"，而那一下是**观测分箱读数**（该文档 §5-1 明确警告"别拿它当台阶大小的估计"）。

### 2.4 实测：tanh 到底压掉了什么（现役网 + 256 局的 64 局子集，43,262 帧）

`python code/test_match/probe_value_tanh_cost.py --games 64`（GPU 约 40 s；结果 `docs/figures/probe_value_tanh_cost.json`）

**① 分布：现役网根本没有饱和**

| | min | p1 | p50 | p99 | max | std |
|---|---|---|---|---|---|---|
| 裸输出 raw | −1.396 | −0.742 | +0.063 | +1.108 | **+2.692** | 0.347 |
| tanh 后 | −0.884 | −0.630 | +0.063 | +0.803 | +0.991 | 0.293 |

`|tanh|>0.80` 的帧 **1.14%**、`>0.90` **0.44%**、`>0.95` **0.12%**、`>0.99` **0.00%**。
⇒ tanh 的"饱和区"在现役网上几乎**没人**（因为网自己就收缩到了 ±0.35）。**"tanh 压平了一批叶子"在数据上不成立。**

**② 排序：一位都没变（这是最重要的一条）**

| 指标 | 值 |
|---|---|
| `Spearman(raw, label)` | **+0.5114** |
| `Spearman(tanh, label)` | **+0.5114** |
| `Spearman(raw, tanh)` | **+1.0000** |

tanh 是严格单调变换 ⇒ **值网自己的排序完全不变**。MCTS 的 argmax 只看同一局面下候选的排序，所以"tanh 让搜索分不清谁更好"**这个机制不存在**。tanh 真正会动的只有两类东西：
- **跨样本平均**（rollout 64 条的均值、backup 的 `value_sum/visits`、`MC_TAIL` 混合）——非线性变换与平均不可交换；
- **不同来源的叶子混在一起**（终局 ±1 与 nets 值）。

**③ 度量：tanh 反而更贴标签（收缩效应）**

| | R² | Pearson | MAE（标签单位） |
|---|---|---|---|
| raw | 0.2508 | +0.5401 | 0.3573 |
| tanh | **0.2796** | +0.5455 | **0.3523** |

原因：标签噪声大（R² 天花板 0.45–0.47），**MSE 最优预测本来就是收缩的**；tanh 顺手做了一个"朝 0 收缩"的校正，所以 R²/MAE 反而略好。**"把 tanh 拆掉"单独做（权重不变）会让 MSE 变差，不是变好。**

**④ 分区 MAE：tanh 在大胜/大败区只值 0.3 HP**

| 区段 | n | MAE raw | MAE tanh | 差 |
|---|---|---|---|---|
| \|label\| ≥ 0.8（大胜/大败）| 6,770 | **11.78 HP** | 12.09 HP | **tanh 只贵 0.31 HP** |
| 0.5 ≤ \|label\| < 0.8 | 10,838 | 9.30 HP | 9.14 HP | tanh 更好 0.16 |
| \|label\| < 0.5（胶着）| 25,654 | 5.01 HP | 4.83 HP | tanh 更好 0.18 |

**⑤ 为什么"读不出大胜"：是网收缩了，不是 tanh**

| 标签桶 | n | 真值 | raw | tanh | 读成 | 偏差 |
|---|---|---|---|---|---|---|
| `[−1.01,−1.00)` | 1,278 | −1.000 | −0.321 | −0.270 | **−5.39 HP** | +14.61 |
| `[+0.80,+1.00)` | 2,107 | +0.848 | +0.410 | +0.341 | +6.83 HP | −10.13 |
| `[+1.00,+1.01)` | 1,278 | +1.000 | **+0.631** | **+0.483** | **+9.66 HP**（真值 20）| −10.34 |

- 裸输出对"20 HP 大胜"只给 **+0.63**（= 12.6 HP）⇒ **收缩发生在前，tanh 只再吃掉 0.15（3 HP）**；
- 大败方向更糟：`−1.0` 读成 **−0.27**（−5.4 HP，偏差 **+14.6 HP**）⇒ 与 `qnet_actual_vs_coins` 的"V 整体偏乐观 1.3 HP"同源且更极端；
- 尾部区分度：`|label|=1.0` 的帧 vs `0.8–0.999` 的帧，读数差 **raw 0.95 HP / tanh 0.50 HP** ⇒ tanh 把尾部间距**对半砍**（这一条是真的损失，但只值 0.5 HP）。

**⑥ 90 台阶处的量级检验（直接否掉"tanh 害了 90 台阶"）**

90 币附近 V ≈ **+3.14 HP** ⇒ `v = 0.157` ⇒ `dtanh/draw = 1 − v² = **0.975**` ⇒ **tanh 在这个工作点上只压缩 2.5%**。
而 90 台阶本身只有 **0.2–0.4 HP**（`docs/rollout_softmax_s1_20261105.md`：反事实口径 V 的跳变 `+0.001 HP`、折点比 1.14；`docs/value_net_label_pipeline_survey_20261031.md` §12：1.28M 帧里 `1[coins≥90]` 系数 −0.0065，**90 处本来就没有台阶**）。

⇒ **tanh 能解释的 90 台阶损失上限 = 2.5% × 0.4 HP = 0.01 HP。** 把 tanh 拆了、把 clip 拆了，**90 台阶也不会出现**——问题在标签/特征，不在输出变换。

### 2.5 结论：三处"压平"的归因

| 现象 | 主因 | 量级 | 拆 tanh 能修多少 |
|---|---|---|---|
| 大胜 vs 险胜分不开 | **标签噪声 + 网自身收缩** | 尾部 MAE 12 HP | **0.31 HP（2.6%）** |
| 90 台阶读不出 | **标签里本来就没有台阶** | 台阶 0.2–0.4 HP | **≈0.01 HP** |
| 曾经"排序被压平" | **z-score 反归一化漏做（量纲错）** | \|tanh\|>0.9 从 0→5.7% | 100%（但根因不是 tanh） |
| V 整体偏乐观 +1.3 HP | **决策分布 + 标定**（不是 tanh） | 1.3 HP | 0 |

---

## 3. 重训评估

### 3.1 现有可用数据

| 数据集 | 规模 | 有 `board/stats` | 标签 | **能不能还原"未 clip 的整个 margin"** |
|---|---|---|---|---|
| **`training_history/collect_v2_s1`** | **256 局 / 172,752 决策点**（1.92 GB） | ✅ npz 逐帧 | `value_target`（clip ±1） | ✅ **能，且精确**：每局有 `*.replay.json → result.hp`（本文 §2.1 的表就是这么算的）+ ladder 式 `RESULT base_hp=`。**这是首选** |
| `training_history/distill_top2/lowq_f64` | **5000 局 × 64 帧 = 320k 帧**（board 6.47 GB） | ✅ | `label.npy`（clip ±1，`hp_us/hp_opp` 是**逐帧当前血量**） | ❌ **不能精确还原终局 margin**（要终局 HP；源 npz 只存了 clip 后的 `value_target`）⇒ 只能沿用 clip 标签 |
| `training_history/vprior/data_vs_rv4` 等 bridge 采集 pkl | 112 局级 | ✅ | `value_target`（clip） | ✅ 能（ladder 日志里有 `base_hp=`，`ingest_bridge_dump.py:67` 已经在 parse，改 2 行可同时存 raw） |
| `training_history/replays/index.jsonl` | **2607 局**的终局 `hp/winner/rounds` 索引 | ❌ 无逐帧观测 | 终局 HP | ⚠️ 只有日志，没有配套的帧 dump |

**样本预算的关键事实**（`docs/value_net_pipeline_survey.md:386-397`）：terminal 标签**局内 std = 0**（一局一个值）⇒ **64 帧/局就够**，856 帧/局反而 R² 更低（0.4672 < 0.4701）。所以 256 局 × 64 帧 = **16.4k 帧**就够；要用全量 172,752 帧也只是"更贵的同一件事"。

### 3.2 成本：**GPU 时间不是问题（12–35 min），代码+验收才是一天**

**实测每 epoch 时间**（不是我估的，是 `training_history/value_retrain_v1/logs/terminal.log` 的真实日志）：

```
[vnet] train 64624 决策点 / val 13678 决策点（20 局）
[vnet] epoch 1/3 train MSE=0.17595 | val MSE=0.21775 ... (25s)
[vnet] epoch 3/3 train MSE=0.15784 | val MSE=0.21545 ... (27s)   ← RTX 5060，BN 冻结
```

即 **≈ 2,500 帧/s（前向+反代）**。折算：

| 方案 | 帧数 | 10 epoch | 30 epoch |
|---|---|---|---|
| 64 帧/局抽样 | 16.4k | **≈1 min** | ≈3 min |
| 全量 `collect_v2_s1` | 172,752 | **≈12 min** | **≈35 min** |
| `train_value_antwar.py`（同一批全量，脚本更重） | 172,752 | ≈15–20 min | ≈45–60 min |

代码改动（诚实清单，约 50 行）：
1. **标签生成**（~20 行）：新脚本从 `*.replay.json → result.hp` 反推 raw margin，写 `target_raw = clip(margin/20, ±2.5)`；`pkl_to_value_npz.py` / `ingest_bridge_dump.py` 各加一个"同时存 raw"的字段（向后兼容）。
2. **训练 loss**（2 行）：`train_value_antwar.py:97-98` 改成 `MSE(S·tanh(raw/S), target)` 或直接 `MSE(clamp(raw, ±2.5), target)`。
3. **部署**（1 处 + 1 个 env）：`az_selfplay.py:187` 的 `tanh(v)` 改成 `S*tanh(v/S)`，S 由 `AZAI_VALUE_TANH_SCALE` 给，**默认 1.0 ⇒ 现状逐位不变**。
4. **终局叶子同尺度**（2–3 处）：`mcts.py:222`、`bundle_mcts.py:545`、`value_batch.py:38-45` 的 `clip(±1)` 改成 `clip(±2.5)`。
5. **验收**：离线探针 40 s；128 局实战 A/B 约 **1–2 h**（jobs=8）。

⇒ **总成本 ≈ 半天（4–6 h），其中 80% 是"写标签反推 + 改终局叶子 + 128 局 A/B"。** 单看"重训"本身，是 10 分钟的事。

### 3.3 预期收益：能拿到什么、拿不到什么

**拿不到的（必须写清楚，否则这次改造会被误解）**：

| 期待 | 判断 | 依据 |
|---|---|---|
| 读出 90 台阶 | ❌ **不可能** | 90 处 tanh 压缩 2.5%；标签里本来没有台阶（§2.4-⑥） |
| "大胜 vs 险胜"在**排序**上变好 | ❌ 不可能 | `Spearman(raw,tanh)≡1`，排序一位不变（§2.4-②） |
| 修好 V 整体偏乐观 +1.3 HP | ❌ 不可能 | 那是决策分布+标定（`qnet_actual_vs_coins` §3.3） |

**能拿到的（真实但小）**：
1. **11.7% 的局（9.3% 的帧）的"大胜量级"重新可表示**：现在 22–30 HP 的胜局被压成 20，而网又只读 9.7 HP ⇒ 双重损失。裸/放宽标签后上限从"读 9.7"可以往 15+ 走，**尾部 MAE 上限改善 ≈ 0.3 HP（tanh）+ 若干（clip，最多 10 HP 的 representable 差距）**。
2. **去掉"训练在 tanh 空间、标签在 clip 空间"的口径损失**（只对 `train_value_antwar` 那条支线成立）：尾部梯度被 `(1−v²)` 压 5–50×，大胜样本几乎学不动。
3. **为"搜索值自举"铺路**：如果把标签换成 `root_value`（可到 ±0.85 以上、且会随搜索变强而变大），tanh 会二次压缩（`experiment_log.md:8764-8772` 的 vsearch 网 val_mae 0.0718 就是这么来的），届时"有界 tanh"是硬约束。

**收益上限的诚实估计**：与 `experiment_log.md:11334-11339` 那次"5000 局低质数据 + `AZAI_VALUE_TANH=0` 部署"的 128 局结果同量级（**+3.9pp、CI 覆盖基线、不显著**）。**我给的先验是"0 ~ 小"，出正号的概率 < 40%。**

### 3.4 风险（按严重度排）

1. 🔴 **叶值尺度错配（唯一会真出事的）**：值网能输出 >1，而**终局叶子仍是 `clip(±1)`**（`mcts.py:218`、`bundle_mcts.py:541`、`value_batch.py:38-45`）。⇒ "一步赢"的叶子值 1.0 会被"没赢但看好"的 1.3 压过去，搜索**不急着收棋**。**必须同时改，否则一定退化。**
2. 🟠 **PUCT 的 value/explore 配比被动**：`_puct = −mean_value + c_puct·P·√N/(1+n)`（`mcts.py:214-216`）。`|Q|` 上限从 1 变 2.5 ⇒ 探索项的相对权重被压 2.5× ⇒ 等价于**偷偷把 c_puct 调小**。历史上有"配比"敏感的先例（`experiment_log.md:3564-3567` 专门做过"输出幅度没变"的混淆检查）。**要么同时把 c_puct 乘 2.5，要么用 `S·tanh(x/S)` 让量级不变。**
3. 🟠 **MSE 在无界标签上对离群局敏感**：`collect_v2_s1` 里有 margin=30 的局（1/256），loss 贡献是 0.5²=0.25 vs 典型 0.05 ⇒ 需要重新扫 lr（现 3e-4）/ clip 梯度，或干脆保留 ±2.5 的物理 clamp。
4. 🟡 **消费点假定 [-1,1]**：`AZAI_MC_SCORE=value_only`（`az_selfplay.py` 的 MC 打分）、`AZAI_MC_TAIL`（截断补尾）、`AZAI_LEAF_COIN_ALPHA` 的 `V + α·coins/300`（`flat_rollout_greedy.py:488-490`）——后者在 V 变大后 α 的相对作用会变小。
5. 🟡 **`value_rel_to_abs` 路径**：rel 头本来就要 `TANH=0 + REL2ABS`，再叠一层 scale 容易算错（历史上算错过一次，`experiment_log.md:5735`）。

### 3.5 验收判据（不白跑的四个闸门）

1. **离线 R² 必须在"新标签"上重算基线**（现在的 0.4533/0.4708 都是 clip 标签上的，不可横比）——同时报 `R² vs clip 标签` 与 `R² vs raw 标签`两个数。
2. **尾部区分度**（本文 §2.4-⑤ 的指标）：`|label|=1.0` vs `0.8–0.999` 的读数差，应从 0.50 HP（tanh）升到 ≥0.95 HP（raw 水平）。
3. **金币曲线 P0-2/P0-3**（`probe_value_coin_curve.py` 的带符号口径，见 `docs/value_net_retrain_v1_20261101.md` §2）——**预期不过线**，过线才是意外。
4. **128 局配对 A/B**，门槛写"**不显著变差**"而不是"显著变好"（历史 5 次"离线更准、实战更差"）。

---

## 4. 建议

### 4.1 先回答"值不值得重训裸标签值网"：**为了"读大胜/读 90 台阶"不值得；为了"口径正确"值得，但不该用裸输出**

- **不要**把动机写成"让值网读出大胜 vs 险胜"：按 §2.4，**tanh 只值 0.31 HP / 90 台阶只值 0.01 HP**，而尾部误差是 12 HP。钱应该花在**标签/特征**上，不是输出变换。
- **值得**做的是把它当成一次"**口径清理**"：`clip(±1)` 是 2026-08-04 为了"PUCT 的 Q 有界"定的，而**有界性可以用 `S·tanh(x/S)` 拿到，不需要牺牲量级**。这件事的正确性收益是"以后不管换什么标签（raw margin / root_value 自举）都不会再被 1.0 的天花板卡住"。

### 4.2 推荐的实现方式（保界但不压平）

```
标签：  target = clip((hp_us - hp_opp)/20, -2.5, +2.5)      # ±50 HP = 物理上限，不再是 ±20
网络：  value_head 保持裸 Linear（不动）
损失：  MSE( S*tanh(raw/S), target )   , S = 2.5
部署：  value = S*tanh(raw/S)          , S = AZAI_VALUE_TANH_SCALE（默认 1.0 ⇒ 现状逐位不变）
终局叶子：clip((hp_us-hp_opp)/20, ±2.5)   # mcts.py / bundle_mcts.py / value_batch.py 三处同改
```

为什么不是"裸输出"：
- 裸输出丢了 PUCT 的 `Q ∈ [-1,1]` 前提（§3.4-② 的配比问题），要么同时重扫 `c_puct`，要么承担"探索被悄悄调小"的混淆；
- `S·tanh(x/S)` 在 `|v| ≤ 1` 的区间里 `d/draw = 1 − (v/S)² ≥ 0.84`（**几乎线性**，90 台阶处的压缩从 2.5% 降到 0.4%），只在物理上限附近才饱和；
- 与现役部署**向后兼容**：S=1.0 时逐位等于现状 ⇒ 可以一条 env 开关做 A/B。

### 4.3 顺序（每步都有独立止损点）

| 步 | 内容 | 成本 | 止损条件 |
|---|---|---|---|
| 0 | **零成本先验**：同 ckpt 跑 `AZAI_VALUE_TANH=0` 的 128 局 | ≈1–2 h | ⚠️ 先知道它测的是**配比**不是精度（`Spearman≡1`）。若"更差"，不能判 tanh 有罪 |
| 1 | 写 raw 标签反推（`replay.json` → `target_raw`）+ 双列报告 | 1 h | 若 raw 标签分布与 clip 标签的**排序**在某些局上不一致（不应该，除 11.7% 的平局化），说明反推有 bug |
| 2 | 训 `S·tanh(x/S)` 版（10 epoch ≈ 12 min，2 个种子） | 0.5 h | 尾部区分度没到 0.95 HP ⇒ 停（说明瓶颈是标签噪声，不是 box） |
| 3 | 离线三闸门（R² / 尾部 / 金币曲线） | 0.5 h | 三条都不过 ⇒ 停，把结论写成"box 不是瓶颈" |
| 4 | 128 局 A/B（含终局叶子同尺度 + c_puct 敏感性一臂） | 1–2 h | 显著变差 ⇒ 回滚，只留文档 |

### 4.4 如果真正目标是"读出 90 台阶 / 让金币定价对"

**改这里没用**。按现有调研，唯二有证据的方向是：
1. **加特征**（最便宜、最对症）：`moneyness = (coins−90)/90`、`fireable = (coins≥90 ∧ cd==0)`、`time_to_afford`、`liquidity_surplus` —— `docs/resource_economy_rl_survey_20261102.md:120,195`；9 臂 × 3 epoch 的结论也是"改标签推不动金币定价，要么加数据一个量级，要么改机制（显式给金币×冷却特征）"（`docs/value_net_retrain_v1_20261101.md:83-85`）。
2. **加 `1[coins≥90 & cd==0]` 一维特征**：`docs/rollout_softmax_s1_20261105.md:339-364` 的结论是"台阶本来就在那儿（0.2–0.4 HP），只是太小、而且网络会把它抹平 ⇒ 先做特征，别再纠结哪个 rollout 当标签"。

### 4.5 顺手要修的三处"文档/口径债"

1. `network.py:184-186` 的注释讲的是 **GAE**（PPO 时代），本项目是 PUCT ⇒ 容易让人误以为"有界性由 head 负责"。
2. `docs/model_design.md:50,193` 仍写 `→ tanh → [-1,1]`（**过期**：head 是裸 Linear）。`docs/cpp_engine_rewrite_research.md:41` 已经指出这一点。
3. `docs/qnet_actual_vs_coins_20261105.md:209-215` 猜"值网 label 族可能不是 terminal"——**实测元数据 `valnet_label=terminal`，且用同一 label 重训的 `arm_terminal` 复现了同样的 val MSE 量级（0.2155 vs 现役 0.2355）⇒ 该行的行为证据（`V ≈ 0.32×terminal + 0.066`）是"收缩"造成的，不是标签族不同**。建议在那页加一条修正。

---

## 5. 复现

```powershell
$env:PYTHONIOENCODING="utf-8"
cd D:\2026智能体大赛_新2_distill

# ① §2.1 的 margin / clip 统计（纯读 replay.json，1 s）
& D:\anaconda3\envs\pytorch-gpu\python.exe -c @"
import json,glob,numpy as np
m=[];vt=[]
for f in sorted(glob.glob('training_history/collect_v2_s1/*.replay.json')):
    r=json.load(open(f,encoding='utf-8'))['result']
    m.append(r['hp'][0]-r['hp'][1]); vt.append(r['value_target_p0'])
m=np.array(m);vt=np.array(vt)
print('margin min/max/std', m.min(), m.max(), round(float(m.std()),2))
print('|margin|>=20 (被 clip) 的局', int((np.abs(m)>=20).sum()), '/', len(m))
print('|margin| 分位 50/75/90/95/99/max', np.percentile(np.abs(m),[50,75,90,95,99,100]))
print('标签 std: clip %.4f / 未clip %.4f' % (vt.std(), (m/20).std()))
"@

# ② §2.4 的探针（40 s，GPU；GPU 换 CPU 也能跑，约 5 min）
& D:\anaconda3\envs\pytorch-gpu\python.exe -u code/test_match/probe_value_tanh_cost.py `
    --games 64 --out-json docs/figures/probe_value_tanh_cost.json
```

产物：`docs/figures/probe_value_tanh_cost.json`（raw/tanh 分布、Spearman/R²/MAE、9 个标签桶、分区 MAE、尾部区分度）。

## 6. 参考（按引用顺序）

- `docs/alphazero_intent_mcts_plan.md:156-173,230` —— clip 与 tanh 的**原始决策**（2026-08-04）
- `code/my_ai/network.py:184-186,210-214` —— value head 裸线性（PPO/GAE 时代的注释）
- `code/my_ai/az_intent/{selfplay.py:37-45, mcts.py:46,218-225, bundle_mcts.py:541-548, az_selfplay.py:150-151,186-189,638-643, value_batch.py:24,38-45,60-61, flat_rollout_greedy.py:485-525, ingest_bridge_dump.py:56-71, pkl_to_value_npz.py:38-50, train_value_net.py:336-337, value_warmup.py:276, qnet_action.py:261,279-282}` —— 现有实现
- `code/my_ai/train_value_antwar.py:97-98` —— 唯一用 `MSE(tanh)` 的训练脚本
- `code/test_match/az_bridge_ai.py:1238` —— `AZAI_VALUE_TANH` 默认 1
- `docs/value_net_pipeline_survey.md:73,111,344-349,386-397` —— 管线总览、tanh 三处一致、terminal 局内 std=0
- `docs/small_value_net_20261027.md:283-288`、`docs/small_value_net_integration_20261027.md:53-68` —— "§5.3 事故"的真相（反归一化漏做 → 2.6× → tanh 饱和）
- `docs/value_net_retrain_v1_20261101.md:14-31,57-85` —— 9 臂重训（`terminal` = 现役口径）、每 epoch 25–27 s、金币曲线结论
- `docs/qnet_actual_vs_coins_20261105.md:12-24,139-165,209-223` —— Q vs V 的单位/口径/分解
- `docs/rollout_softmax_s1_20261105.md:137-145,219-231,332-364` —— 90 台阶的反事实读数（V 跳变 +0.001 HP）与"做特征"的结论
- `docs/value_net_label_pipeline_survey_20261031.md:25,648,857` —— 1.28M 帧里 90 处无台阶
- `docs/resource_economy_rl_survey_20261102.md:120,195` —— 特征工程方案
- `docs/next_step_survey_20261005.md` §1 —— `posnet_A_k5_m32` 血统 + `valnet_label=terminal, valnet_epoch=2`
- `docs/experiment_log.md:8756, 11325-11350, 3564-3567, 5735` —— train_value_antwar 的由来、5000 局低质数据（含 `TANH=0` 部署）、配比混淆检查、rel 头必须关 tanh
