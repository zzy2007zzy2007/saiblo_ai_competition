# 计划：用 rollout 分（s1/s2）当标签重训 Q 网 —— 能不能把"动作价值"从"局面价值"里分离出来

> 2026-11-06 起草。产出文档 `docs/qnet_rollout_label_20261105.md`。
> 上游：`docs/qnet_action_only_20261105.md`（terminal 标签的动作读数 = 共现统计）、
> `docs/rollout_softmax_s1_20261105.md`（s1/s2 字段对齐与语义）。

---

## 0. 假设与被测问题

`qnet_terminal.pt` 的行动价值读数只有"该策略下这个动作的边际排序"的资格，因为：

1. **标签对动作无监督**：terminal 标签 `clip((hp_us−hp_opp)/20,±1)` 一局一值，**同一局面所有候选共用一个标签**
   ⇒ 网络在"同一局面换动作"这个维度上**拿不到任何梯度**，∂Q/∂a 只能靠"不同局面的动作共现 + 函数平滑"外推出来。
2. 数据里动作**从未随机化**（自对弈行为策略）⇒ 动作与局面 100% 共线。

`s1/s2` 打破了第 1 条：**同一决策点的 ~12 条候选各有不同 rollout 分**。本实验测：

* **H1（主）**：用 rollout 分当标签，Q(s,a) 能否学到**决策内（同局面换动作）**的顺序与幅度
  —— 这是 terminal 标签在原理上不可能提供的信号。
* **H2**：学到的 ∂Q/∂a 表是否**变了**（相对 terminal 版），以及**符号/排序是否与"决策内真实 rollout 排序"一致**。
* **H3**：动作价值是否**更 state-conditional**（闪电在"能放/买得起"的局面才值钱、建塔在别处更值），
  即"动作-局面共线"是否被打破。

**判据（先写死，避免事后找故事）**：

| 指标 | 定义 | H1 成立门槛 |
|---|---|---|
| 决策内 R² | 留出局里对每个决策点把 label/Q 各自去均值后算 `1−SSres/SStot` | > 0.10 |
| 决策内 Spearman | 每个决策点 `rank(Q) vs rank(label)` 的 Spearman，取均值（≥3 候选的决策点） | > 0.30 |
| 决策内 top-1 一致率 | `argmax_a Q == argmax_a label` 的比例 | > 40%（随机约 1/12≈8%） |
| 后悔（regret, HP） | `label(best) − label(argmax Q)` 的均值 | 显著小于"HOLD 无脑选"的 regret |

H2 成立 = 上表在 rollout 臂显著优于 terminal 臂（同一批样本、同一批指标）。
H3 成立 = 动作价值的方差分解里"决策内（动作）"占比接近标签本身，且 ∂Q/∂a 随 cd/金币/可放性分层（有符号结构）。

## 1. 数据构造（§1 of 报告）

* 源：`training_history/collect_v2_s1/` 256 局、**172,752 个决策点**。
  `*.cand.jsonl` 每行一个决策点：`cand[j]`（op 三元组）、`s1[j]`、`s2[j]` 逐条对齐（已由
  `docs/rollout_softmax_s1_20261105.md §1.1` 验证：`s1` 逐决策降序 = 归档顺序）。
* **样本 = (决策点, 候选)**，共 **2,143,202 条**（mean 12.4 / median 8 / max 48 条每决策点）。
  （任务描述里写的"~72 条"是候选池大小；落盘的是 top-k=48 内的部分 ⇒ 实际 214 万条，不是 1200 万，内存无压力。）
* **特征**：`action_vec = qnet_action.encode_ops(bundle)`（24 维多重集）。
  **局面侧复用冻结值网 encoder**：直接把 `checkpoints/posnet_A_k5_m32.pt` 的 `state_emb`（128 维，eval BN）
  **对 172,752 帧预计算一次**（`emb.npy`，88 MB）。因为 `QActionNet.train_encoder=False` 时
  `state_emb` 对动作无梯度、且 encoder 恒 eval ⇒ 预计算与逐 batch 前向**逐位等价**，训练成本从
  "每样本一次 4 层 conv"降到"每样本一次 128 维 gather"。
* **标签**：`label_s1`（idle rollout，确定性、无采样噪声）、`label_s2`（flat 随机 rollout，64 样本均值）。
  单位与 terminal 一致（值网 tanh 输出，×20 = HP）。
* 另存每决策点：`n_cand`、`chosen_idx`、`coins`、`cd_lightning`、`stats`（从既有 cache 取）、
  `label_terminal`（做对照臂 + 复用"共现优势"定义）。

## 2. 训练（§2 of 报告）

模型 = 现成 `QActionNet`（encoder 冻结）+ `state_emb` 预计算版（同参数、同层），**改动只在标签和样本**。

| 臂 | 标签 | 每决策点样本数 | 用途 |
|---|---|---|---|
| `rr_s1` | s1 | 全部候选 | 主臂 |
| `rr_s2` | s2 | 全部候选 | 主臂（对照 s1 vs s2） |
| `term_multi` | terminal（决策点常量） | 全部候选 | **控制臂**：同数据量、同配方，只换标签 ⇒ 隔离"标签"而不是"数据量/epoch" |
| `rr_s1_chosen` | s1 在 chosen 上 | 1（chosen） | **消融臂**：有 rollout 标签但没有反事实变化 ⇒ 隔离"同局面多候选"这件事 |
| `qnet_terminal.pt`（现成） | terminal | 1 | 参照（直接在同一批样本上评测） |

配方：Adam lr=3e-4、batch 512、按局切 20 局留出、seed 固定；**按 val MSE 选 epoch**（10 epoch 内）。
label 不归一化（与 terminal 同尺度，便于把 ∂Q/∂a 直接换算 HP）。

## 3. 分析（§2/§3 of 报告）

1. **标签自身的方差分解**：`within`（决策内去均值）/`between`（决策内均值）的 std 与占比，s1/s2/terminal 三行。
   terminal 的 within ≡ 0，这是本次实验的"物理前提"。
2. **动作价值表**（HP）：`∂Q/∂a@HOLD` 逐类 + 离散 `ΔQ(s,1_c)−Q(s,HOLD)`；四个臂并排。
   同时给**决策内真实 Δ（rollout 分差）**作对照：`s1(1_c 型候选) − s1(HOLD 型候选)` 不能直接取（不同决策点），
   改用"决策内有 c 也有 HOLD 的子集"里的配对差。
3. **共线是否被打破**（§3 of 报告）：
   * 决策内指标表（R² / Spearman / top-1 / regret）——H1、H2 的判据。
   * 方差分解：`Q` 的 within/between 比例 vs 标签的比例（"动作价值/局面价值"比）。
   * **state-conditional 结构**：`ΔQ(s,闪电)` 与 `ΔQ(s,建塔)` 分别在 `cd==0/cd>0`、`coins≥90 可放`、
     金币分桶下的均值；以及 `∂²Q/∂a∂cd` 的符号。terminal 版做同样的表 ⇒ 看谁的 action value 更"看局面"。
   * **和共现统计的距离**：每类的 `共现优势`（`E[y|含c]−E[y|不含c]`，用 rollout 标签）
     vs 各臂的 `ΔQ`，算相关。terminal 版应当贴着共现（上一轮 r≈0.95 的静态表结论），
     rollout 版若贴着"决策内排序"而不是共现，就说明共线被打破。
4. **精度**：整体 R²/MSE/corr（留出局）+ 决策内 R²、以及"排序一致性"（决策内 Spearman、pairwise sign agreement）。
5. 图表（可选，若时间允许）：`ΔQ(闪电)`/`ΔQ(建塔)` 随金币的曲线（terminal vs rr_s1 vs rr_s2）。

## 4. 交付

* 脚本：`code/test_match/train_qnet_rollout_label.py`（`--build / --train / --analyze`）。
* ckpt：`training_history/qnet_rollout_label/qnet_rr_s1.pt`、`qnet_rr_s2.pt`（+ 控制/消融臂）。
  只把 `rr_s1`/`rr_s2` 拷进 `checkpoints/` 并登记 `docs/checkpoints.md`（若确认有诊断价值）。
* 文档：`docs/qnet_rollout_label_20261105.md`（§1 数据构造 / §2 vs terminal / §3 共线 / §4 结论）。
* run_logged 跑，`docs/experiment_log.md` 补 result。

## 5. 风险 / 预留

* **s2 有采样噪声**（单条 sd≈0.17 HP）：若 `rr_s2` 的决策内指标差于 `rr_s1`，读作噪声而不是信号差异。
* **标签仍是同一个值网算的**（自举）⇒ "哪个标签更准"测不了；本实验只测"哪个标签能监督动作排序"。
* **候选池按 s1 排序取 top-k** ⇒ s1 标签的"决策内极差"被人为截断（只留最好的 48 条），
  而 s2 对候选选择近似无偏 ⇒ 两者的决策内信号量不同，比较时要分开读。
* 若 rollout 臂的 within/between 比例学不出来（决策内 R² ≈ 0），结论就是"标签给了反事实信号、
  但网络/数据量学不到"，这本身是 §4 的一个答案。
