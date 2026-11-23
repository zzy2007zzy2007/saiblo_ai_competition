# 旧值网「原始数据 + 原始配方」审计 —— 容量对照能不能做（2026-11-22）

> 只读审计，未训练、未跑对局、未改动任何既有文件。作者自述的定位：本文件只回答
> "能否用**小架构**在**旧值网的原始数据 + 原始配方**上重训一个值网"这一格能不能落地，
> 以及落地需要什么。**不含任何新实验读数。**

## 0. 一句话结论

**能做，而且数据、配方、训练器、部署钩子四样全都在**（原始数据在 `F:` 备份盘，逐位可用；
配方连超参都写在 ckpt 自己的元数据里）——
但**要先接受一件事：这一格的离线判据几乎没有分辨率**（`terminal` 标签是每局一个常数，
留出集 18,778 行背后只有 **20 个独立结局**），所以这一格只值得当"闭环确认"来跑，
想拿它证明"容量是关键 / 不是关键"是拿不到信号的。**已有的两条独立证据已经说容量不是瓶颈**
（§5），所以真正缺的不是这一格，而是一个**有分辨率的判据**。

---

## 1. 旧值网的原始训练数据：**在**，而且在两处

### 1.0 先纠正一个前提（这条会改变"要查什么"）

`checkpoints/posnet_A_k5_m32.pt` 是**三网 ckpt**（`class_state` / `pos_state` / `value_state`，
各 94 张量 / **554,990** 参数）。“posnet”训的只是**位置网**：

* ckpt 自带元数据（本会话用 `torch.load` 读出）：
  `vprior_data='training_history/vprior/vp_A_k5_m32.npz'`、`vprior_epoch=60`、
  `vprior_target_tau=1.0`、`vprior_tpos=1.0`、`vprior_anchor=0.0`
  ⇒ 60 epoch 训的是 `pos_state`，与值网无关。
* **它的 `value_state` 是从更早的 `valnet_A2.pt` 继承来的**（不是这批数据训的）。

**本会话逐张量验证**（sha256 over sorted tensors, 用 `torch.load` 读、未训练）：

| ckpt | `class_state` | `pos_state` | `value_state` |
|---|---|---|---|
| `checkpoints/posnet_A_k5_m32.pt` | `117b8895b011` | `73a032c09249` | **`a95251c1433c`** |
| `F:\...\training_history\inject_ex02\valnet_A2.pt` | `117b8895b011` | `117b8895b011` | **`a95251c1433c`** |

⇒ **`posnet_A_k5_m32.pt` 的 `value_state` 与 `valnet_A2.pt` 的 `value_state` 逐位相同**
（`class_state` 也相同；只有 `pos_state` 不同）。
且 `valnet_A2.pt` 的 SHA256 = `4c73aa98…de30e5`，与 `docs/checkpoints.md:53` 记录一致。

**⚠️ 所以「旧值网的原始数据」指的是 `valnet_A2` 的那批，不是 `vp_A_k5_m32.npz`。**
`docs/checkpoints.md:20` 早就写了这件事，我这次是把它验成了逐位事实。

### 1.1 `valnet_A2` 的训练数据（**在**）

| 东西 | 路径 | 大小 / 文件数 | 状态 |
|---|---|---|---|
| **原始自对弈 pkl** | `F:\2026智能体大赛_新2\training_history\inject_ex02\data\` | **16,546 MB** / 400 `.pkl` + 400 `.txt` | ✅ 在 |
| **实训练缓存（memmap）** | `F:\2026智能体大赛_新2\training_history_archive\A_20261019\training_history\inject_ex02\value_cache\` | **7,154.7 MB** / 5 文件 | ✅ 在 |

`value_cache` 的键 / 形状 / dtype（**本会话实测**，正是 `train_value_net.load_cache()` 要的格式）：

| 文件 | 字节 | 形状 | dtype | 备注 |
|---|---|---|---|---|
| `board.npy` | 7,469,326,944 | **(369,476, 28, 19, 19)** | float16 | 与 PPO small 的 board 输入同形状 |
| `stats.npy` | 31,036,112 | **(369,476, 42)** | float16 | 与老值网 `STATS_DIM=42` 同宽 |
| `player.npy` | 369,604 | (369,476,) | int8 | |
| `value_target.npy` | 1,478,032 | (369,476,) | float32 | **terminal 标签**，std 0.3638、range [−1, +1] |
| `meta.npz` | 37,308 | `counts(400,)` int64、`names(400,)` U21 | — | **按局切分靠它**（见 §4.3） |

**可复现性已验证**：用 `meta.npz` 的 `counts` + `np.random.default_rng(0)` 复现
`train_value_net.py:255-263` 的按局切分，得到 **val 20 局 / 18,778 行、train 350,698 行、400 局**
——与 2026-09-19 训练日志 `[vnet] train 350698 … / val 18778` **逐数相同**。
⇒ 这个缓存**能直接用于值网训练，且能复现当年的同一份训练/留出切分**（对容量对照至关重要）。

### 1.2 各候选路径逐条报（含任务里点名的全部）

| 候选 | 实际状态 |
|---|---|
| `training_history/vprior\`（**本工作区 distill**） | **空目录**（0 文件 0 子目录，`git ls-files` 也为空）。`checkpoints.md` 记的来源路径在这个工作区**已经不在** |
| `training_history/vprior\`（**主工作区 `D:\2026智能体大赛_新2`**） | ✅ 在，8 个 `.pt` / 45.1 MB：`posnet_r1` `posnet_B_km1` `posnet_A1_km1_m32` **`posnet_A_k5_m32`** `posnet_C_class` `posnet_M1_distill` `qhead_M2` `posnet_Vk50`（**只有 ckpt，无 npz**） |
| `training_history/vprior\`（**F: 备份**） | ✅ 完整归档：5 个 `vp_*.npz` + 五十多个 `posnet_*.pt` + 41 个 `data_*` 目录 + 8 个 `vcache_*`。含 **`vp_A_k5_m32.npz` 81,314,788 B** |
| `value_retrain_v1/` | ❌ **不存在**（两个工作区都无；`docs/value_net_retrain_v1_20261101.md` 里提到的那批已不在本机） |
| `value_retrain_v2/` | ❌ **不存在** |
| `collect_v2_s1/` | ❌ **不存在** |
| `ab_search_value_k1/` | ❌ **不存在** |
| `training_history/inject_ex02/`（**真数据**） | ✅ 在 **F:**（见 §1.1）；两个 `D:` 工作区都**没有** |
| `training_history/vprior2/`（主工作区） | ✅ 在：`pilot120.npz` 176,795,128 B + `rand200k.npz` 73,235,570 B + 8 个 `vp_progress_*.txt` |
| `training_history/prior_labels/`（distill） | ✅ 在，185 文件 / 74.1 MB（`g91*.npz` 等） |
| `training_history/distill_top2/`（distill） | ✅ 在，723 文件 / **40,600 MB**（含 `lowq_f64` 320,000 行、`entity_ds_128.npz` 等） |
| `training_history/qnet_action/`（distill） | ✅ 在，191 文件 / 3,436 MB（`cache/` 256 局 / 172,752 决策） |
| `training_history/posnet_p2/`、`_bench_collect/`、`_smoke_posnet/`（主工作区） | ✅ 在（450.8 / 356 / 320.5 MB），是 2026-09-15~10-19 的**位置网**线，不是值网数据 |

### 1.3 `vprior2` 两个 npz 的键（任务问的"npz 的键"）

`pilot120.npz`（862,134 行）与 `rand200k.npz`（200,000 行）键相同：

```
board float16 (N,28,19,19)   stats float16 (N,42)   player int8 (N,)
head int8 (N)   cls int8/int16 (N)   cell int16 (N,33,2)   cnt int16 (N)
adv float32 (N,33)   weight float32 (N)
[pilot120 另有] tau_meta f32 scalar / ckpt_meta U28 / k_meta i32 / m_meta i32 / lambda_meta f32
```

⇒ **这两个是"位置先验"数据（`adv`/`cell`/`head`），不是标量值网数据**。它们带 `board`+`stats`，
形式上可喂值网，但**没有标量值标签**（`adv` 是逐格优势），不能直接当值网训练集。

### 1.4 主工作区 `D:\2026智能体大赛_新2` 里还有什么（任务问的）

| 目录 | 文件数 | 大小 | 是什么 |
|---|---|---|---|
| `data/seedstate_dump2` | 776 | 3,683.5 MB | 2026-10-12 局面 dump |
| `data/`（其余 23 个子目录） | 1,894 | **8,736 MB** | `s2_*/i2_*/c1spam_*/posroll_c_*`：obs + labeled + npz，2026-10 的采集批次 |
| `value_data_v2/` | 7,988 `.npz` + 1 log | **2,809 MB** | 命名 `gen_0030_vs_example_seed*.npz`，每局一个 npz（~400 KB） |
| `training_history/` | 3,018 | **1,847 MB** | `posnet_p2`(450.8) `_bench_collect`(356) `_smoke_posnet`(320.5) `vprior2`(238.5) **`vprior`(45.1，含 posnet_A_k5_m32)** `visitmarg`(229.3) `runs/`(1,616 个 run 记录：`cmd.txt`+`meta.txt`+`output.log`) 等 |
| `distill_data/` `distill_data_v2/` `distill_data_biased/` | 401 / 1,017 / 502 | 150 / 444 / 181 MB | SDK 蒸馏数据 |
| `checkpoints/three_mix_r10p_vw_pol_frozen.pt` | 6,747,179 B | — | **`valnet_A2` 的源 ckpt**（配方里的 `--ckpt`） |

⭐ `training_history/runs/` 是**最有价值的东西**：1,616 个 run 的 `cmd.txt` 逐条记着当年的完整命令行
（`docs/experiment_log.md` 的 `- **cmd**:` 段就是从这来的）。**配方能复原靠的就是它**。

---

## 2. 旧值网的训练配方：**能完整复原**（连超参都写在 ckpt 里）

### 2.1 配方原文（`docs/experiment_log.md:3119`，run `20260919_191332_valnet_train_clean`）

```bash
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/my_ai/az_intent/train_value_net.py \
  --ckpt  training_history/az_fixed/three_mix_r10p_vw_pol_frozen.pt \
  --cache training_history/inject_ex02/value_cache \
  --epochs 3 --lr 3e-4 --freeze-bn \
  --out   training_history/inject_ex02/valnet_A2.pt
```

`--batch-size` 取**默认 512**、`--val-games` 取**默认 20**、`--seed` 默认 0、`--device aut`→`cuda`
（`train_value_net.py:204-231`）。`--freeze-bn` 本身就是**默认开**（`:220-226`）。

### 2.2 ckpt 自带的元数据（本会话读出，**配方自证**）

```
valnet_src            = 'training_history/az_fixed/three_mix_r10p_vw_pol_frozen.pt'
valnet_cache          = 'training_history/inject_ex02/value_cache'
valnet_label          = 'terminal'
valnet_epoch          = 2          # ← 最佳 val MSE 所在 epoch
valnet_freeze_backbone= 0
valnet_anchor         = 0.0
latent_dim=64  num_resblocks=6  num_heads=3  no_bn=False  three_net=True
```

⇒ 只要 ckpt 还在，**配方就是可机读的**，不依赖文档。

### 2.3 标签怎么来

`value_target` 在采集时由 `code/my_ai/az_intent/selfplay.py:37-45` 算出：

```
diff = hp_us − hp_opp
v     = clip(diff / HP_SCALE, −1, +1)          # HP_SCALE = 20.0
若 diff == 0 且 winner 非空:  v = +0.1 / −0.1  （平局按胜者给轻微正负）
```

**逐样本按 `player` 取符号**（`selfplay.py:99-101`：`v_p0 if player==0 else −v_p0`）。
`--label-mode terminal`（默认）**直接用这个数**，不做任何时间折扣
⇒ **一局之内所有决策点同标签**（这一点是 §6 判据问题的根源）。

### 2.4 关键超参汇总

| 项 | 值 |
|---|---|
| 脚本 | `code/my_ai/az_intent/train_value_net.py` |
| 数据格式要求 | memmap 目录：`board.npy` `stats.npy` `player.npy` `value_target.npy` `meta.npz{counts,names}`（由 `--data <pkl目录> --cache <out> --build-cache-only --workers 16` 从 400 个 pkl 压出来） |
| 初始化 | **热启**：`--ckpt` 的 `value_state`（`load_three_models`，`AntWarNetwork(64, 6)`） |
| 损失 | `F.mse_loss(V, target)`，bare linear 输出（**无 tanh**） |
| 优化器 | Adam，`lr 3e-4`，`betas (0.9, 0.999)` |
| epochs / batch | **3** / **512** |
| 正则 | `--freeze-bn`（BN 子模块切 eval；`--anchor-lambda 0`） |
| 切分 | **按局** 400→380 训 / 20 留出（seed 0），train 350,698 / val 18,778 |
| 环境 | `D:/anaconda3/envs/pytorch-gpu/python.exe`，`device=cuda` |

### 2.5 当年实测读数（`training_history/runs/20260919_191332_valnet_train_clean/output.log`）

| 行 | val MSE | r | 有塔 MSE | 备注 |
|---|---|---|---|---|
| 训练前（源网） | 0.05815 | +0.526 | 0.06325 | 常数基线 0.07825 |
| **`valnet_A2`（553,313 可训）** | **0.05581 @ep2** | +0.552 | 0.05794 | 104–105 s/epoch |
| `valnet_B`（`--freeze-backbone`，**只训 21,473**） | 0.05616 @ep5 | +0.542 | 0.05719 | 37–74 s/epoch |

⚠️ **`--freeze-bn` 是必须的**：源 ckpt 的 `value_state` **13 个 BN 全是初值**
（本会话验：`num_batches_tracked==0` 的有 **13/13**，`running_var≡1`）
⇒ 不冻 BN 会让 running_var 冲到 1.4e4（`experiment_log.md:3132-3136`），"变好"里混进 BN 漂移。

---

## 3. 小架构能不能吃同样的数据：**输入逐维一致，能吃**

### 3.1 三方输入对比（读代码，未运行）

| 模型 | 文件 | board | stats | 池化 | 输出 | BN |
|---|---|---|---|---|---|---|
| 老值网（现役 `value_state`） | `network.py:131 AntWarNetwork` → value 支路；等价独立版 `value_network.py:37 ValueNetwork` | **(28,19,19)** | **42**（`STATS_DIM=42`，`stats_mlp` 投影到 64） | GAP | **裸标量**（无 tanh） | 有（13 个，**但从未训**） |
| `ValueNetwork(32,3)` | `code/my_ai/value_network.py:37` | **(28,19,19)** | **42** | GAP | 裸标量 | 有 |
| `SmallValueNet`（PPO `--critic vsep`） | `code/my_ai/az_intent/ppo_v3_value.py:45` | **(28,19,19)** | **42**（`STATS_DIM=42`） | GAP | 裸标量 | **零 BN** |
| `SmallPolicyNet`（PPO `--arch small`） | `code/my_ai/az_intent/ppo_v3_arch.py:52` | **(28,19,19)**（`nn.Conv2d(28, ch, 3)` 硬编码 28） | **42**，**原样透传**不投影 | GAP | logits(24) | **零 BN** |

`ppo_v3_collect.default_feat()`（`ppo_v3_collect.py:111-122`）就是 `my_ai.fireable_features.FeatureExtractor`，
docstring 明写 "`AZAI_FEAT_FIREABLE=0`（默认）⇒ stats 42 维（**= `posnet_A_k5_m32.pt` 的 stats_dim**）"。
`ppo_v3_arch.SMALL_DEFAULTS = {"ch": 32, "n_conv": 6, "dropout": 0.1}`；`SmallPolicyNet.LATENT_DIM=32`。

**⇒ 结论：board (28,19,19) + stats (42) 完全一致，缓存里 `board float16 (369476,28,19,19)` /
`stats float16 (369476,42)` 可以直接喂。不需要重采、不需要改数据。**

### 3.2 参数规模（本会话实例化计数，未训练）

| 网络 | 参数 |
|---|---|
| 老值网 `AntWarNetwork(64,6)` | **554,990**（`value_state` 94 张量） |
| `ValueNetwork(latent_dim=32, num_resblocks=3)` | **103,137**（= `checkpoints/small32_3` 那批） |
| `ValueNetwork(latent_dim=64, num_resblocks=6)` | 542,913 |
| `SmallValueNet(ch=32, n_conv=3)` | **31,457** |
| **`SmallValueNet(ch=32, n_conv=6)`** | **59,201** ← **≈ 任务说的"6 万参数"** |
| `SmallPolicyNet(ch=32, n_conv=6)` | 54,336 |

### 3.3 差在哪（不阻碍"吃同一份数据"，但会进结论）

1. **感受野**：老网 `Conv7×7` 起步；small 是 `3×3` 堆 6 层 ⇒ 都能覆盖 19×19，但先验不同。
2. **BN**：老网有 13 个 BN 但**从未训过**（eval 下等于恒等）⇒ 实际上老网**等价于无 BN 归一化**，
   所以 small 的"零 BN"和它**不是**一个差距项。这是个好消息：两臂在正则化上先天可比。
   **但** `ValueNetwork(32,3)` 那条线是带 BN 的，若要严格对齐老网，应确认 BN 也按 `--freeze-bn` 处理。
3. **stats 处理**：老网 `stats → Linear(42→64) → ReLU`；`SmallValueNet` 是**原样拼接**进头。
   输入维度相同，但**特征通路不同**——这是"容量对照"里混进来的第二个变量，报告时必须注明。
4. **标签尺度**：老网在**裸 ±1** 尺度上训（无 z-score）。已有的 `small32_3` 是**在 z-score 标签上**
   训的（`y_std=0.3861`，`value_override.py:27-31`）。若照抄那条线，部署时要靠
   `value_override.load_override` 的 `_fold_state_dict` 把 `y_std/y_mean` 折进 `value_head.2`；
   若想和老网**同尺度**，就训裸标签并且**不写** `y_std/y_mean`（`folded_here` 会是 False，不折，
   见 `value_override.py:154-159`）。**这一步做错 = 输出被缩放 2.6× = tanh 压平事故**
   （`docs/value_net_pipeline_survey.md` §5.3 记的历史事故）。

### 3.4 要改什么（唯一的工程缺口）

* `train_value_net.py` **只能建 `AntWarNetwork`**：`main()` 里 `load_three_models(args.ckpt)`（`:290`），
  保存走 `save_three_net` ⇒ **没法训 small**，也没法从零训（`--ckpt` 是必填）。
* `train_value_stream.py` **能建小网**（`--width 32 --blocks 3` → `ValueNetwork`，2026-10-27 加的），
  但它要的是**另一套数据目录**：`board.npy` `stats.npy` **`hp_us.npy`** **`hp_opp.npy`** + 标签
  `value_win.npy`/`label.npy`（`--label-file` 可指定）+ **`game_offsets.npy`** 或 `game_id.npy`。
  `value_cache` **缺** `hp_us/hp_opp/game_offsets`，标签文件叫 `value_target.npy`
  ⇒ **不能直接吃，需要一个适配层**（`game_offsets.npy` 可由 `meta.npz` 的 `counts` 直接 cumsum 出来；
  `hp_us/hp_opp` 在脚本里被加载但**实际不参与标签**，`:116` 明确写了"不要用"，可用零数组占位）。

**⇒ 最省事的做法是新增一个 ~120 行的训练器**（复用 `train_value_net.py` 的
`load_cache` / 按局切分 / `evaluate` / `label=value_target`，只把建网换成
`ValueNetwork(width, blocks)` 或 `SmallValueNet(ch, n_conv)`，存**独立 ckpt** 而不是三网 ckpt）。
这属于"新增文件"，不碰既有逻辑。

---

## 4. 成本估算：**GPU 基本空闲，这一格是分钟级**

### 4.1 环境现状（本会话实测）

* GPU：`NVIDIA GeForce RTX 5060 Laptop GPU`，**8,151 MiB 总 / 1,650 MiB 已用 / 利用率 0%**
* CPU：总负载 **11%**（16 核）⇒ 对局在跑但很轻
* 当年训练就是 `device=cuda`（`output.log` 首行），**不是 CPU**

### 4.2 实测锚点（都是真实测过的，不是我估的）

| 锚点 | 网络 | 行数/epoch | batch | s/epoch | ms/row |
|---|---|---|---|---|---|
| **A** `valnet_A2`（2026-09-19） | 老值网 554,990 | 350,698 | 512 | **104–105** | 0.2966 |
| **B** `small32_3`（2026-10-27） | `ValueNetwork(32,3)` 103,137 | **288,000**（`lowq_f64` 320,000 − 32,000 留出） | 512 | **30.4**（911 s ÷ 3 seeds ÷ 10 ep，`docs/small_value_net_20261027.md:99`） | 0.1056 |

⇒ 实测 **B/A = 0.356×**（参数 5.4× 小、FLOPs 约 5.3× 小，但小网更受启动开销/I-O 限制，
所以只有 ~2.8× 快 —— **不要按参数比例外推**）。

### 4.3 外推到"同一份 `inject_ex02` 缓存（350,698 行/epoch）"

| 小架构 | 假设 | s/epoch | 3 epoch（= 原配方） | 10 epoch | 60 epoch（= 收敛扫描） |
|---|---|---|---|---|---|
| `ValueNetwork(32,3)` 103k | ms/row 同锚点 B（0.1056） | **≈ 37 s** | **≈ 2 min** | ≈ 6 min | ≈ 37 min |
| `SmallValueNet(32,6)` 59k | FLOPs ≈ 0.55×B，但启动开销占比更高 ⇒ 按 0.7–1.0×B 估 | **25–37 s** | **1.5–2 min** | 4–6 min | 25–37 min |
| 老值网（对照臂，从零训不是原配方） | 锚点 A | 104 | 5.2 min | 17 min | 104 min |

**显存（估算，非实测——日志里没记 VRAM）**：
batch 512 时单张激活 `(512, 64, 19, 19) fp32 ≈ 47 MB`，老网 autograd 需保留约 13 张 ⇒ ~0.6 GB + 参数/梯度，
**老网 ≈ 1–1.5 GB**；小网 32 通道 ⇒ **≈ 0.3–0.5 GB**。
8 GB 卡上**两个都不成问题**，可以和别的进程共存。

**总预算**：3 epoch 容量对照 ≈ **2 分钟**；想扫到收敛（60 epoch × 2 臂）≈ **1 小时以内**。
**这不是一次"要不要花机器"的决策，是一次"判据有没有分辨率"的决策。**

---

## 5. 已有证据：容量**不是**值网的瓶颈（两条，独立）

这一点很重要——**这个容量对照大概率会得出"没差别"，而且已经有先验**：

1. **只训头（21,473 参数）≈ 全量微调（553,313 参数）**
   `valnet_B` 0.05616 vs `valnet_A2` **0.05581**（差 0.00035，而单 epoch 极差可达 0.034）。
   当年就写了结论：`experiment_log.md:3104`「`freeze-backbone` 只训 21k 参数也能拿到接近的效果
   ⇒ **瓶颈不在容量**」。
2. **32/3（103,137）≥ 64/6（542,913）**，在 `lowq_f64`（320,000 行、500 局留出、逐帧标签）上：
   留出 **R² 0.4716**（0.4707/0.4711/0.4730 三种子）vs **0.4701**，且都 **> 现役 `posnet_A_k5_m32` 的 0.4533**
   （`docs/small_value_net_20261027.md:15`）。前向还快 **5.13–5.58×**。

⇒ 如果这一格只是为了回答"砍容量会不会变差"，**答案已经有两个"不会"**。
新的一格能加的只有：**在现役值网自己的数据+标签上**再确认一次。

---

## 6. ⚠️ 这一格真正的风险不在成本，在**判据分辨率**

`terminal` 标签**每局一个常数**（§2.3）⇒ 留出集 18,778 行背后只有 **20 个独立结局**。
`experiment_log.md:3107-3109` 已经点明过：
「这个 MSE 读数的解释力有限…`r=+0.53` 主要在说"它能看出谁占优"，不是"它对动作后果敏感"」。

推论（这是本审计最重要的一条）：

* 在该留出集上比较"小网 0.0561 vs 大网 0.0558"，**差异会淹没在 20 个结局的噪声里**，
  连 3 个种子也不够（`lowq` 那条线 3 种子 pstdev 是 0.0010，而两条网络之差只有 0.0003）。
* 想拿到分辨率，只能换判据：
  1. **1-ply 分位 / Spearman ρ**（`_tmp_rank_quality.py` 的口径：现役 0.4533 那条线用的是
     分位 56.4% / ρ 0.128；A2 是 61.2% / 0.315）—— 比 MSE 有分辨率得多，但**仍只是离线尺子**；
  2. **镜像 A/B 实战**：`AZAI_VALUE_CKPT=<小值网>` vs 空（现役），按 `code/test_match/ab_search_modes.py --paired-sides`
     （A = 挑战臂 = 小值网，B = 现役；A 胜率 >50% 或 Δhp(A−B)>0 = 小网更好）；
     **部署钩子已经现成**（`value_override.py`，2026-10-27 那条线就是这么测的），且默认空值时**逐位不变**；
  3. **90 币台阶**（`fireable_retrain` 那套校准仪器）—— 最能反映"值网定价能力"，但那是另一条线。
* **别用"从零训 3 epoch"当唯一读数**：3 epoch 是当年手工早停选出来的数
  （`valnet_A2` ep3 就反弹到 0.05727），小网收敛更慢时会被这个预算**系统性亏待**。
  至少再加一臂"同预算 10–20 epoch 取 best-val"，把"收敛速度"和"稳态容量"分开。

---

## 7. 命令草案（**只是草案，本会话没有跑**）

### 7.0 前置：把数据从 F: 盘挂到能用的位置（只读用，建议**不要复制** 7.2 GB）

```bash
# 直接指向 F: 的 value_cache 即可（train_value_net 只读它）。
# 若要用 train_value_stream.py，需要另建一个"适配目录"，用 junction/hardlink 复用 board.npy：
#   cmd> mklink /J <新目录>\board.npy 不可行（mklink 只能链目录）
# 推荐：新目录里写 game_offsets.npy + label.npy + 零占位的 hp_us/hp_opp，
#   board.npy / stats.npy 用 os.link() 硬链接（同一卷内、不占额外空间）。
#   注意 F: 上的 value_cache 与目标目录必须在同一卷才能硬链接。
```

### 7.1 方案 A（推荐，改动最小）：新增小值网训练器 + 同配方

```bash
# 新文件 code/my_ai/az_intent/train_value_small.py（~120 行，复用 train_value_net 的
#   load_cache / 按局切分 / evaluate / terminal 标签；只把建网换成小架构，存独立 ckpt）
# 一次跑两条容量臂 + 一条参考臂；全部 device=cuda

PY=D:/anaconda3/envs/pytorch-gpu/python.exe
CACHE="F:/2026智能体大赛_新2/training_history_archive/A_20261019/training_history/inject_ex02/value_cache"
OUT="training_history/value_capacity_20261122"

# ── 臂 S1：PPO small 字面量（59,201 参数，零 BN）——
$PY -u code/my_ai/az_intent/train_value_small.py \
  --cache "$CACHE" --arch smallvalue --ch 32 --n-conv 6 \
  --epochs 3 --batch-size 512 --lr 3e-4 --seed 0 --val-games 20 \
  --device cuda --label-scale raw --out "$OUT/vcap_small59k_ep3.pt"

# ── 臂 S2：同预算但扫到收敛（防"小网收敛慢"被 3 epoch 冤判）
$PY -u code/my_ai/az_intent/train_value_small.py \
  --cache "$CACHE" --arch smallvalue --ch 32 --n-conv 6 \
  --epochs 20 --batch-size 512 --lr 3e-4 --seed 0 --val-games 20 \
  --device cuda --label-scale raw --out "$OUT/vcap_small59k_ep20.pt"

# ── 臂 L0：大网从零训（容量对照的**必须**对照臂；注意这**不是**原配方，
#            原配方是热启 valnet_A2 的前身，从零训才和 S1/S2 同一个起点）
$PY -u code/my_ai/az_intent/train_value_small.py \
  --cache "$CACHE" --arch antwar --latent 64 --blocks 6 \
  --epochs 3 --batch-size 512 --lr 3e-4 --seed 0 --val-games 20 \
  --device cuda --label-scale raw --out "$OUT/vcap_big555k_ep3.pt"

# ── 参考臂（不是对照臂，只用来对齐当年读数）：原配方热启重跑一遍
#    ⚠️ 需要 az_fixed/three_mix_r10p_vw_pol_frozen.pt（在 F: 与 checkpoints/ 都有）
$PY -u code/my_ai/az_intent/train_value_net.py \
  --ckpt checkpoints/three_mix_r10p_vw_pol_frozen.pt \
  --cache "$CACHE" --epochs 3 --lr 3e-4 --freeze-bn \
  --device cuda --out "$OUT/ref_valnet_A2_repro.pt"
#   期望：**训练前** val MSE 0.05815 / "**训练后**最佳 0.05581 @ep2"（逐位复现 ⇒ 数据/配方没走样）
```

**实验设计要点（必须写进结论）**：
`原配方`是**热启微调**，小网没有对应的热启起点 ⇒ 干净的容量对照只能是
**「大网从零训」vs「小网从零训」**（同数据、同标签、同切分、同 lr、同 epoch 预算）。
把 `ref_valnet_A2_repro` 当成"配方是否走样"的守卫，**不要**把它的 0.05581 当成大小网的对照数。

### 7.2 方案 B（不新增训练器）：给 `train_value_stream.py` 喂适配目录

```bash
# 1) 建适配目录（board/stats 硬链接，避免复制 7.2 GB）
#    game_offsets.npy = cumsum(meta['counts']) 前补 0
#    label.npy        = value_target.npy 硬链接
#    hp_us.npy/hp_opp.npy = 零 int 占位（脚本加载但 :116 明写不参与标签）
# 2) 训
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
$PY -u code/my_ai/entity_transformer/train_value_stream.py \
  --data "$OUT/vcap_cache" --label-file label.npy \
  --width 32 --blocks 3 --seeds 0 1 2 --epochs 10 --batch-size 512 \
  --val-games 20 --shard-games 20 --device cuda --out-dir "$OUT"
#   缺点：留出集是"最后 N 局"而不是 `train_value_net` 的 seed-0 随机 20 局
#   ⇒ 与当年 0.05581 不同集，**不能直接对比**；只有各容量臂之间可比。
```

### 7.3 判据（跑完之后）

```bash
# ① 离线：同留出集 MSE / r（分辨率低，仅作守卫）
# ② 离线：1-ply 分位 + Spearman ρ（有分辨率，复用当年口径）
$PY -u _tmp_rank_quality.py --ckpt "$OUT/vcap_small59k_ep20.pt"
#   注意：该脚本吃三网 ckpt；独立小网需按 eval_small_value.py 的口径走
$PY -u code/test_match/eval_small_value.py --ckpt "$OUT/vcap_small59k_ep20.pt" \
    --data <同格式留出集> --val-games 20

# ③ 实战镜像 A/B（唯一定论）：A = 挑战臂 = 小值网，B = 现役
bash code/run_logged.sh vcap_small_vs_incumbent_shadow \
  env AZAI_VALUE_CKPT="$OUT/vcap_small59k_ep20.pt" \
      AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt \
      D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/ab_search_modes.py --paired-sides ...
#   读法：A 胜率 >50% 或 Δhp(A−B) > 0 ⇒ 小网更好；≈50% ⇒ 容量不是瓶颈（印证 §5）
#   ⚠️ 必须同时跑一条 AZAI_VALUE_CKPT 为空的 NULL 臂，确认 50.0%（镜像守卫）
```

---

## 8. 我查过但**没找到**的（不猜）

| 找什么 | 查过哪些路径 | 结果 |
|---|---|---|
| `value_retrain_v1/` | `D:\...\_新2\{,}`、`D:\...\_distill\`、`F:\2026智能体大赛_新2\`、`F:\..._archive\A_20261019\`（depth 4 目录名搜索） | **不存在** |
| `value_retrain_v2/` | 同上 | **不存在** |
| `collect_v2_s1/` | 同上 | **不存在** |
| `ab_search_value_k1/` | 同上 | **不存在** |
| `inject_ex02` 在 `D:` 盘 | `D:\` 与 `F:\` depth-4 目录名 `inject_ex02` | D: **没有**，只有 **F:** 的两份 |
| `inject_ex02/value_cache` 在 `F:` 主备份树 | depth-5 目录名 `value_cache` | 主备份树**没有**，只在 `..._archive\A_20261019\...` 那份里 |
| `training_history/vprior` 的 npz（**本工作区 distill**） | 目录列举 + `git ls-files` | **空目录**，npz 与 ckpt 都不在（ckpt 在 `checkpoints/`，npz 只在 **F:** 备份） |
| `vp_A_k5_m32.npz` | `D:`/`F:` depth-5 `vp_*.npz` | 只在 **F:** 备份（81,314,788 B）——**但它是位置网数据，与值网无关** |
| `training_history/vprior2/pilot120.npz` 在 F: | 直接打开 | F: 上**没有**这一个文件（只有 D: 主工作区有）——我一开始按 F: 路径读，报 FileNotFoundError |
| 当年值网训练的显存峰值 | `training_history/runs/20260919_*/output.log`、`meta.txt`、`docs/value_net_*.md` | **日志没有记录 VRAM** ⇒ §4.3 的显存是**估算**，已标注 |
| `valnet_A2` 的 `--batch-size` 是否被显式传过 | run 的 `cmd.txt`/`output.log` | 命令行**没传** ⇒ 默认 **512**（`train_value_net.py:205`） |

---

## 9. 落地清单（一句话版）

1. **数据**：`F:\2026智能体大赛_新2\training_history_archive\A_20261019\training_history\inject_ex02\value_cache\`
   （7.15 GB memmap，369,476 行，`board(369476,28,19,19) fp16` + `stats(369476,42) fp16` + `value_target(369476,) fp32` + `meta.npz{counts}`）—— **直接可用，且能复现当年的 350,698/18,778 切分**。
2. **配方**：`train_value_net.py --ckpt checkpoints/three_mix_r10p_vw_pol_frozen.pt --cache <上面的> --epochs 3 --lr 3e-4 --freeze-bn --batch-size 512 --val-games 20 --device cuda`，
   标签 = `clip((hp_us−hp_opp)/20, ±1)`、平局 ±0.1、按 `player` 取符号；**超参连 epoch 数都在 ckpt 元数据里**。
3. **小架构**：输入**逐维一致**（board 28×19×19 + stats 42）⇒ 数据不用动；缺口只是
   `train_value_net.py` 建不出小网 ⇒ **新增一个 ~120 行训练器**（或用 `train_value_stream.py` + 适配目录）。
4. **成本**：GPU 空闲，3 epoch ≈ 2 分钟，60 epoch ≈ 37 分钟，显存 < 1.5 GB。
5. **真正的风险**：`terminal` 标签每局常数 ⇒ 该留出集只有 20 个独立结局，
   **离线 MSE 没分辨率**；要靠 1-ply 分位 / 镜像 A/B 才读得出差异，而 §5 已强烈提示
   **会读到"没差别"**。
