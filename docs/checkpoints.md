# 重要 checkpoint 清单（`checkpoints/`）

> 2026-10-06 建。**为什么有这份东西**：checkpoint 以前**全在 `.gitignore` 里**（`training_history/` 等被整目录忽略）
> ⇒ 既不进 git、也不进镜像、**只存在本机**，丢了没法从仓库复原；而"钉死 ckpt"是按**路径**钉的、不是按内容，
> 也没法核对"手头这份是不是当初那份"。
>
> **做法**：把**少量关键 ckpt 真拷进 `checkpoints/`**（这个目录**不在 `.gitignore` 里** ⇒ 会被 commit + 推镜像），
> 并在这里记下**来源路径 + 大小 + sha256 + 是什么**。
>
> ⚠️ **代价（务必记住）**：`.pt` 一旦 commit 就**永久留在 git 历史**（以后删文件也删不掉历史里的那份）
> ⇒ **只放真正关键的**；每个 ~6.5 MB 都是**一次性、永久**的成本。
> **大文件一律不入库**（GitHub 单文件硬限 100 MB）——只在这儿记哈希。

## 1. 已入库（`checkpoints/`）

| 文件 | 来源路径 | 大小 | 是什么 / 为什么留 |
|---|---|---|---|
| `c033_build_learned_proposal.pt` | `training_history/expert_proposal_training_fix_20261210/best_validation_provisional.pt` | 162 KiB | C033-A 冻结的建塔补位位置网。供冠军、亚军开发外战及后续独立评测复现，SHA-256 `aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e`。[外战配置与方案](plan_c033_external_confirmation_20261210.md) |
| `position_q_distill_expanded_20261201.pt` | `training_history/adaptive_position_q_vs_n_expanded_20261201/position_q.pt` | 222 KiB | small CNN 位置 Q 蒸馏网，iter 1–8 搜索样本训练，按验证损失选 epoch 6。用于复现 adaptive flat 位置先验及 M52 闪电 S1HP 的位置网预筛。SHA256 `5ab6f25206828fc7c34b6d0297296e56fa4007a010df036625b3297695fcf118`。见 [扩充位置数据与位置先验 A/B](adaptive_position_prior_ab_20261201.md)。 |
| `ppo_position_e3_iter0150.pt` | `training_history/ppo_position_e3_150iter_20261128/iter0150.pt` | 671 KiB | 独立位置 PPO 首次 150 iter 长训的最终产物；固定 E3 类网，位置网从零训练。保存为后续位置策略评测基准，**强度尚未验证**。SHA256 `e1bbb6dedd9a8a83f7687899bf16e0f076a5c1265d002fbbdcf1755607e8ac9f`；详见 `docs/plan_ppo_independent_position_net_20261128.md` 和 `docs/experiment_log.md`。 |
| ppo_e34c_c1_eta2x_m1500_iter0080.pt | 	raining_history/ppo_v3_e34c_c1_eta2x_m1500_100it/iter0080.pt | 387 KB | **E34c 臂（count 制退火 + η×2 + M=1500）的 iter0080**：ppo_v3_ckpt/1，rch=small/head-mlp 64/**pos-source s1hp**/gamma 0.995。用途：docs/match_sniper_vs_quickplus_20261127.md 的 SNIPER vs QUICK_PLUS 类偏置 A/B（部署镜像里 L2 不可达，见该文 §7） |
| `posnet_A_k5_m32.pt` | `training_history/vprior/posnet_A_k5_m32.pt` | 6.5 MB | **钉死 ckpt**：当前协议的 `AZAI_CKPT`，**第一里程碑（M6c-ROOT）用的就是它**。血统见 `docs/next_step_survey_20261005.md` §1 |
| `three_mix_r10p_vw_pol_frozen.pt` | `training_history/az_fixed/three_mix_r10p_vw_pol_frozen.pt` | 6.5 MB | **三网拆分 ckpt**（A 的直接上级：`make_three_net_ckpt.py` 从 `mix_r10p_vw_pol_frozen.pt` 复制"三网同源"而来）|
| `valnet_A2.pt` | `training_history/inject_ex02/valnet_A2.pt` | 6.5 MB | **价值网**：`collect_value_prior.py` 采 `vp_A_k5_m32.npz` 时用它算 `adv`（npz 的 `ckpt_meta` 指向它）⇒ **复现 A 的标签需要它** |
| `posnet_Vk50.pt` | `training_history/vprior/posnet_Vk50.pt` | 6.5 MB | 价值先验**阶梯（候选 V，k=50）**的 ckpt |
| `posnet_C_class.pt` | `training_history/vprior/posnet_C_class.pt` | 6.5 MB | **候选 C**：把价值先验从位置轴扩到**类轴**的 ckpt |
| `posnet_M1_distill.pt` | `training_history/vprior/posnet_M1_distill.pt` | 6.5 MB | **M1（搜索→策略蒸馏）**的 ckpt |
| `qhead_M2.pt` | `training_history/vprior/qhead_M2.pt` | 41 KB | **Q 头（M2）**（很小，顺手带上）|
| `gen_0120_model.pt` | **从** `training_history/ga_ss_20260730_093908/gen_0120.pt` **抽取**（见 §2）| 4.4 MB | **血统起点**（官方 `ExampleAI` 蒸馏/初始化那一代）的**纯模型**；原文件 404 MB 里 **~99% 是 GA 训练状态**（`ga_pop` 种群 + `leaderboard`），不是模型。来源程序 = `ga_ss_train.py` |
| `posnet_A1_km1_m32.pt` | `training_history/vprior/posnet_A1_km1_m32.pt` | 6.4 MB | **位置轴单变量臂①**（与 A **只差 `pos_state`**，`class_state`/`value_state` 逐张量相同）；按 `memory/project_az_posnet_v2_two_stage.md`，它的**非闪电通道是随机初始化**的对照臂 ⇒ "位置先验 vs 近似无先验"的现成材料 |
| `posnet_B_km1.pt` | `training_history/vprior/posnet_B_km1.pt` | 6.4 MB | **位置轴单变量臂②**（同样只差 `pos_state`）⇒ 与 A / A1 构成**三臂单变量对照**（当年"判据待跑"，见同一份 memory）|
| `posnet_r1.pt` | `training_history/vprior/posnet_r1.pt` | 6.4 MB | **位置先验线的"第一次可复现提升"**（打 `rule_v4` **21.1% → 35.2%**、复现 oracle 收益的 **86%**，见 `experiment_log.md` 的 `vprior_r1_eval`）——**A/A1/B 的祖先**，血统不可无 |
| `posnet_A_k5_m32_fireable_m1.pt` | `training_history/fireable_v1/ckpt/S_m1.pt` | 6.8 MB | **66 维 stats（42+24 fireable）值网**：A 的零初始化扩宽 + 只训 stats 支路；值网自己长出了"cd==0 时 90 币台阶"（7.83×，cd==0 组 21.26×）。**必须配 `AZAI_FEAT_FIREABLE=1`**。见 §2.12 / `docs/fireable_retrain_20261107.md` |
| `qmlp_leaf_stats42_search.pt` | `training_history/qmlp_leaf/model_qmlp_42+24_search.pt` | **105 KB** | **小 MLP Q 网（`stats42 + action24 → 128 → 128 → 1`，25,217 参数、无 board CNN）**，标签 = 搜索 Q（`leaf_mean`），留出 20 局 val R² = 0.9354 / 决策内 R²_内 = +0.2048。部署用法：`AZAI_QMLP_LEAF_K=λ`（+ `AZAI_QMLP_CKPT` 指它，默认就是本路径）⇒ 叶子 `+= λ × Σ 路径动作 Q`。见 `docs/qmlp_leaf_stats42_20261115.md` / `docs/plan_qmlp_leaf_20261115.md` |
| `posnet_rng_smallgeo_20261117.pt` | `train_pos_rng.py --scopes scratch --small-ch 32 --small-conv 6 --geo-feats --geo-ver 2 --save-small`（全量 1375 dp 重训） | **235 KB** | **位置网 v3 的候选（E3 臂）**：**从零训的位置专用小 CNN（6 层 ×32 ch，58,584 参数）+ 12 张现算几何特征图**，标签 = `Δhp_us@32`（K=128）。留出（60 局按局 5 折 OOF）**捕获率中位 +0.364 / ρ +0.252 / top1 28.2%**，而 incumbent 是 **−0.119 / −0.060 / 9.1%**、head-only 臂是 +0.148 / +0.161 ⇒ **好 2.4×**。⚠️ 架构与 `pos_state` **不同** ⇒ 搜索侧要配 **geo wrapper** 才能用（见 §2.13 与 `docs/posnet_rng_train_20261115.md` §15） |
| `ppo_m5_catalog_iter0200.pt` | `training_history/ppo_v3_m5_long/iter0200.pt` | 229 KB | **PPO v3 策略（catalog 位置训练，线性头）**：12,800 局；vs `rv4_pkg` **84.4%**、vs 亚军本体 **0/16** ⇒ 现役 PPO 谱系的最强基线（sha256 `5dc3da3c1dd5…`）|
| `ppo_e3_s1hp_mlp_iter0150.pt` | `training_history/ppo_v3_e3_long/iter0150.pt` | 256 KB | **PPO v3 策略（s1hp 位置训练 + MLP 头 64）**：4,800 局（m5 的 37%）；vs `rv4_pkg` **85.9%**、vs 亚军 **0/16**；它的 **top-1 类菜单**打进 BASE **11/16 = 68.75%** ⇒ 目前唯一「镜像打赢 BASE」的候选（sha256 `189974efe038…`）|
| `ppo_e1_s1hp_linear_iter0040.pt` | `training_history/ppo_v3_e1_s1hp_linear/iter0040.pt` | 230 KB | **e 谱系起点**（s1hp 训练，线性头，40 iter）；仅作谱系溯源（sha256 `47fc8e092550…`）|
| `ppo_e2_s1hp_mlp_iter0040.pt` | `training_history/ppo_v3_e2_s1hp_mlp/iter0040.pt` | 256 KB | **E3 的父节点**（s1hp + MLP 头 64，40 iter）；E2 vs E1 = 62.5%（镜像，Δhp +0.62 不显著）（sha256 `94bc9a302a86…`）|

> 上面"是什么"是按**文件名 + 预注册命名 + 用法**写的简要定位；细节看各自的 `docs/prereg_*.md`。
>
> **子网指纹**（`class_state` 相同 ⇒ 同一祖先；`pos_state` 才是变量）：2026-10-06 核过 ——
> `A: class=777fbd733e pos=1cae1a6d1a value=2b6b00a3d3`；
> `A1: 同 class、pos=7519f635be、同 value`；
> `B: 同 class、pos=89a73d975c、同 value`；
> `r1: 同 class、pos=f0cb9b9192、value=9e28a62c14`（r1/r2 的价值网也不同）。

### 校验（"手头这份是不是当初那份"）

在 `checkpoints/` 目录下跑（**Linux / Git-Bash / WSL**）：

```bash
sha256sum -c <<'EOF'
6fc38cb8ecbe9344c74c1eecfb3fd4bfeb5267960039d720deabf94cb3f235d9  posnet_A_k5_m32.pt
4c6a246e24391aa4145ec12f60d55f22aa0faf7a645ca76a4af2d54886c14e4f  three_mix_r10p_vw_pol_frozen.pt
4c73aa98bcb7a0ca70aa296bbceaa5824e218da9cdc19113539a3b9f23de30e5  valnet_A2.pt
d340ad42f9cbc84a0ae48e4976b61473dd946c76dc28e63d8dbefaa9b65dac8d  posnet_Vk50.pt
da7fc52a78ce683d02c38176f730dda6ba16a0e319cb04236af346a7d83db05d  posnet_C_class.pt
09123a5eae525ef277f6f3288fd0e17f1cc88905daaa188838487ac9535f8aa1  posnet_M1_distill.pt
0732163b307290ac295e8eec83f86ab8732b96438904f80ae9f050cb7f9d32f6  qhead_M2.pt
ea9d1964e9f33bd54ab2f7fe8b3cdf7be6d218b928fa19bcf96c1b293f1072a1  gen_0120_model.pt
a790dad06d211c971aa0cd6d39babbc12f74cf6ee83b0eff216d744582772aa5  posnet_A1_km1_m32.pt
4ec27094a23d52d6a5469d707490d5d3b133fb3661ad0c085f87cea15352dc8d  posnet_B_km1.pt
fb2553e558fe6b201d2232680291b791505388655caf894e21991bbfd6c4c265  posnet_r1.pt
c5d059c5cfacc9582ed15c1aef946c62cc85dcf27e4e37493d17501f8fd4984d  posnet_A_k5_m32_fireable_m1.pt
fba555fc0cb68789facbc550668270f6c6cb29aa87bf00bafd06c9e0080a1c72  qmlp_leaf_stats42_search.pt
e87a540183b2a1926e195acf13bba0249020170d3596246cc3cae22ae4842704  posnet_rng_smallgeo_20261117.pt
EOF
```

⚠️ **这台机器（Windows）没有 `sha256sum`**（2026-10-06 实测）⇒ 用 PowerShell 等价写法：

```powershell
cd D:\2026智能体大赛_新2
Select-String -Path docs\checkpoints.md -Pattern '^([0-9a-f]{64})  (\S+)$' | ForEach-Object {
  $want = $_.Matches[0].Groups[1].Value; $name = $_.Matches[0].Groups[2].Value
  $got = (Get-FileHash "checkpoints\$name" -Algorithm SHA256).Hash.ToLower()
  "{0,-40} {1}" -f $name, $(if ($got -eq $want) { 'OK' } else { '!! 不符' })
}
```
（2026-10-06 用上面这段核过：**11/11 一致**。）

## 2. 大 ckpt：原文件不入库，但**把模型抽出来入库**

| 文件 | 原路径 | 大小 | sha256 |
|---|---|---|---|
| `gen_0120.pt`（**原文件，不入库**）| `training_history/ga_ss_20260730_093908/gen_0120.pt` | **404 MB** | `3046e77a0b5d3431defdc8ad9d17ac1e0995500438a322dd0a8d945b27176298` |

**为什么 404 MB 而模型只有 ~2 MB**（2026-10-06 用户追问后查明；数字按**实际序列化大小**）：
文件里只有 10 个键 —— **`ga_pop`（GA 种群，96 个个体）317.97 MB（75.1%）** ＋
**`leaderboard`（其实是 20 个参数列表）98.91 MB（23.4%）** ＋ `top2_params` 2.20 MB；
**真正的模型只有 `model_state`（2.21 MB）＋ `mean`（2.20 MB）**，合计约 **1%**。

- **来源程序 = `code/my_ai/ga_ss_train.py`**（**不是** `es_train.py`；判据：目录名 `ga_ss_{ts}` 与它写出的
  `ga_pop` 键，`es_train.py` 不写 `ga_pop`）。
- **哪个键才是"真模型"**（用户 2026-10-06 特意问过）：`ga_ss_train.save_checkpoint` 里
  `model_state = model.state_dict()`（**真权重**）；加载端是 `if "model_state" in ckpt:
  model.load_state_dict(sd)`，并**由模型反推 `mean`**（`mean = model.get_parameters_as_vector()`）
  ⇒ **`model_state` 是权威权重**（`mean` 是同一套权重的向量形式；实测两者取值分布几乎一致）。
  ⚠️ 又注：该程序里的 `top2_params` 只是 **compat shim**（`mean.copy()` + 分数 1.0），不是独立精英。

⇒ **已把纯模型抽出入库** = `checkpoints/gen_0120_model.pt`（**4.4 MB**，见 §1）。抽法：

```bash
python -u code/tools/extract_model_from_ckpt.py \
  --src training_history/ga_ss_20260730_093908/gen_0120.pt \
  --out checkpoints/gen_0120_model.pt
```

- 保留 `model_state`（权威）＋ `mean`（兼容只认 `mean` 的旧脚本，如 `collect_value_*.py`）
  ＋ 小元数据；**丢弃** `ga_pop` / `top2_params` / `leaderboard`。
- ⚠️ **哈希说明**：§1 记的是**本文件**的哈希；重跑上面命令得到的内容**逐张量相同**，但
  **字节不一定完全一样**（zip 内部归档名等序列化细节可能变）⇒ 别指望重跑得到同一个 sha256。
- ⚠️ **产物用于推理 / 血统参照，不能用来续训 GA/ES**（种群与 leaderboard 已丢；要续训得留原文件）。
- **同类可复用**：`training_history/ga_ss_*/gen_*.pt` 有 ~140 个、多半是同一个"几百 MB 里只有 2 MB 是模型"的形态，
  需要哪个就同一条命令抽（`--dry-run` 可先只看各键大小）。
- 更早的一些 ckpt（旧文档**只记了路径**）见 `docs/notable_checkpoints.md`（那份已作废，保留作考古）。

## 3. 还有哪些**没**进来（要用再拷）

`training_history/vprior/` 下的 `posnet_*` 变体**大部分没入库**（不然仓库会被撑爆）。2026-10-06 已入库的
"位置轴三臂 + 祖先" = `posnet_A_k5_m32` / `posnet_A1_km1_m32` / `posnet_B_km1` / `posnet_r1`（见 §1）。

**还没入库、但可能用到的（按需再拷）**：
- **位置轴更早的变体**：`posnet_r2`（与 r1 同价值网、pos_state 不同）、`posnet_tau0.25/0.5`；
- **价值标签视野阶梯**（该轴已按验收关闭，见寄存器）：`posnet_VRrel5/10/30`、`posnet_Vrel50/100/200`、`posnet_Vk35/70`、`posnet_Vk100`；
- **类轴/蒸馏线**：`posnet_M1b_masked`、`posnet_M1c`、`posnet_M1d`、`posnet_R_class16`、`posnet_V1_val20`、`posnet_v2_valfresh`、`posnet_Q1/Q1b_lr1e4/lr3e5/lr1e4_bn`；
- `az_fixed/`、`distill_data_v2/` 里的一些 ckpt。

要用哪个：`cp <原路径> checkpoints/` ⇒ 算哈希 ⇒ 在 §1 表里加一行 ⇒ **连同文件一起提交**。
（子网指纹可先对着 §1 末尾那三行核：`class_state` 相同 = 同一祖先。）

## 4. 加新 ckpt 的规矩（4 步）

1. `cp <原路径> checkpoints/`（用**原文件名**，便于和文档/日志对应）；
2. `sha256sum checkpoints/<file>`；
3. 在本文件 §1 表**加一行**（文件 / 来源 / 大小 / 哈希 / 一句话说明）；
4. **提交时别漏了文件本身**（`git add checkpoints/<file> docs/checkpoints.md`）——
   ⚠️ 只提交文档、忘记 `git add` 二进制，是这套做法最容易犯的错。

## `checkpoints/distill_sdk_A.pt`（2026-10-18，S1b 蒸馏产物）
- **来源**：`python code/distill/train.py distill_data/ --out checkpoints/distill_sdk_A.pt --epochs 30 --lambda-soft 0`
  （数据 = `distill_data/` 400 局 / 106,694 决策；监督 = SDK 评分反投影到 (class, position)；**未用软标签**
  因为 npz 里的 `head_logits` 是**旧模型自己的输出**（自指闭环）；日志 `training_history/distill_sdk_A.log`）
- **架构**：`create_model(num_heads=3)`，与部署 ckpt 的 `class_state/pos_state/value_state` **键完全一致（94/94）**
- **终值**：epoch30 `cls=0.6715 map=0.1491 tot=0.8239`（epoch1 为 1.0039/1.0137/2.0169）
- **嫁接产物** `checkpoints/grafted_sdk_A.pt`：`class_state/pos_state` ← 蒸馏网（94/94 覆盖），
  **`value_state` 保留原 `posnet_A_k5_m32.pt`**（本轮不动价值网，S2 再单独重训）
- **冒烟（双方禁闪电、pos-only+宽菜单、2 局）**：我方 **15.0 建 / 6.5 降 / 7.5 升** / 有操作回合 22.0
  ⇒ **升级从基线 2.9 跳到 7.5/局**（example 自身 5.5–6.0）⇒ 蒸馏确实注入了经济行为

## 头消融产物（2026-10-19，goal-2600a56a 第 1–2 轮；预注册 `docs/prereg_20261019_goal2_head_ablation.md`）
| 产物 | 训练 | 终值 | 说明 |
|---|---|---|---|
| `checkpoints/distill_maponly.pt` → `grafted_maponly.pt` | `--lambda-class 0`（只训动作图）| `map 0.1308`（比完整蒸馏 0.1491 更低，容量全给图）；`cls 42.3`（类头未约束、漂移）| 用于回答"那 +42pp 来自哪个头" |
| `checkpoints/distill_clsonly.pt` → `grafted_clsonly.pt` | `--lambda-map 0`（只训类头）| `cls 0.7023`；`map 24.9`（未约束）| 同上（互补）|
| `checkpoints/distill_phold10.pt` → `grafted_phold10.pt` | `--p-hold 0.1`（HOLD 降采样 10×）| 训练中 | 目的：让**类头分布可用**，为 `joint`（类交给学习）铺路 |
> ⚠️ 解读口径：λ=0 的那一头**不受约束会漂移** ⇒ 这些臂的准确含义是"**一个头受训 + 另一个头未被约束**"，
> 不是"另一个头保持原样"。若结果含糊，应改用小 λ（如 0.05）重训一版。

## 价值网（S2 / 搜索值）相关 ckpt（2026-10-09 第 38–51 轮）

**部署可直接加载的"三网 ckpt"**（`class_state`/`pos_state` 与冻结基线 `grafted_sdk_A.pt` **逐位相同**，**只换 `value_state`**）：

| 文件 | 大小 / sha256(前 16) | `value_state` 怎么来的 | 判据读数（vs 冻结基线、MC1 口径、128 局）|
|---|---|---|---|
| `checkpoints/grafted_sdk_A_vs2.pt` | 4.29 MB / `71616f81b4e2ceef` | `train_value_antwar.py`，目标 = **该局终局胜负**（按局 `val_mae 0.3453`）| 未单跑判据；其"MC 评分器"角色读数 **0.4531**（vs example、32 对）|
| `checkpoints/grafted_sdk_A_vsearch.pt` | 4.29 MB / `03e5f83a2a8bf52e` | `train_value_antwar.py`，目标 = **搜索回传的 `root_value`**（按局 `val_mae 0.0718`）| **0.7188**（当前最好；MC1+旧网 = 0.6797）|

**独立的训练网**（**不能**被 `load_three_models` 直接加载——它是 `ValueNetwork` 小网，键名与部署 `value_state` 交集为 0；仅供离线诊断/再训练）：

| 文件 | 大小 / sha256(前 16) | 说明 |
|---|---|---|
| `checkpoints/value_s2.pt` | 2.10 MB / `b9942fb2a5b7d718` | 终局胜负目标的小网（`train_value_net.py --stream` 产物，按局验证集会泄漏 ⇒ 只用它做实验记录）|
| `checkpoints/value_search_net.pt` | 2.14 MB / `cbfc767f11783169` | 搜索值目标的小网（`train_value_antwar.py --save-net` 产物）|

> **口径提醒**：判据只能由"部署形状的三网 ckpt"取得（`grafted_sdk_A_vs2/_vsearch`）；
> 离线 `val_mae` **按局切分**才有意义（按帧切分会泄漏，实测差 10 倍：0.0338 vs 0.3453）。
> 训练数据都在**训练专用 seed 段**（`10001..10030` 第一轮、`10031..10060` 第二轮）采集，**不含**判据段/随机段/未见段。

### 路 C（joint + 类搜索）用到的**混合体**（2026-10-09 第 57 轮）

| 文件 | 组成 | 为什么 |
|---|---|---|
| `checkpoints/grafted_phold10_vsearch.pt` | `class_state`/`pos_state` ← `grafted_phold10.pt`（HOLD 降采样 10× 重训 ⇒ **类头有分布**，joint 采样才不退化）；`value_state` ← `grafted_sdk_A_vsearch.pt`（**搜索值网**，离线对搜索值 MAE 0.0718 ⇒ 叶值能看见"花钱的代价"）| C1 首次冒烟（用 `grafted_phold10.pt` 的**陈旧旧网**当叶值）出现**建塔刷屏/僵持**（第 163 回合、≈100 座塔）⇒ 换叶值重试 |

> 生成工具：`code/tools/graft_value.py`（`graft_policy.py` 的**镜像**；后者只认蒸馏格式 `model_state`，对**部署格式** ckpt 会 0 覆盖并静默出错）。
> 三方逐位核对（class/pos 与策略来源、value 与价值来源）在写出时自动打印。

## 新目标（重训动作网拿 +10pp）的产物（2026-10-11，goal 第 1–4 轮）

### 已入库的 ckpt（`checkpoints/`）
| 文件 | 大小 | sha256(前 16) | 是什么 |
|---|---|---|---|
| `distill_sdk_A_e90.pt` | 6.37 MB | `a1345fa87dfe84be` | **路线 B**：把 incumbent 动作网的来源（SDK 蒸馏）从 30 epoch 拉到 **90 epoch**（末值 cls 0.6288 / map 0.1418，优于 30 epoch 的 0.6715/0.1491）|
| `grafted_sdk_A_e90.pt` | 4.30 MB | `849a501dfefcf82e` | **路线 B 的单变量候选**：`class_state`/`pos_state` ← e90 蒸馏网；**`value_state` ← 原 `posnet_A_k5_m32`（94/94 逐位相同）**；与 incumbent 核对：class 0/94、pos 0/94、value 94/94 ✓ |
| ~~`grafted_sdk_A_posroll_s1.pt`~~ | 6.45 MB | `747801d12308b3a5` | ⚠️ **已隔离（基于坏数据）**：路线 A 第 1 版候选（`pos_state` ← 安静 rollout 教师蒸馏；class/value 不变）。⚠️ **先验低**：教师未被学到（top1 ≈ 随机）⇒ 未投判据；等"宽格采样"重采后重训 |
| （对照）`grafted_sdk_A.pt` | 4.29 MB | `8c21f44d73bcefb3` | **incumbent**（= 冻结基线本身）|
| （对照）`distill_sdk_A.pt` | 6.37 MB | `e542ff209c83810c` | 30 epoch 版蒸馏网（incumbent 的动作网来源）|

### 数据（只在盘上，不入库）
| 路径 | 大小 | 说明 |
|---|---|---|
| `training_history/posroll/pilot30.npz` | 2.33 MB | 路线 A 首次试点（30 局）：**坐标是 (x,y)**（口径错误版，保留作对照）|
| `training_history/posroll/pilot30_yx.npz` | 2.33 MB | **正确口径 (row,col)=(y,x)** + `cnt`/`weight` ⇒ 训练用这份 |
| `training_history/posroll/pilot30.npz.summary.json` | <1 MB | 信号闸门摘要：`|top1−top2|` 中位 0.100、≥0.05 占 100%、完全平局仅 16.7% |

### 脚本
- `code/my_ai/az_intent/collect_pos_rollout_teacher.py`：**安静 rollout 位置教师**采集器（宽格采样：位置图前 2 格 + 分位分散，`--max-cells` 控制格数）；
- `code/my_ai/az_intent/train_pos_rollout.py`：**自写训练循环**（只训 `pos_state`，用 `az_train.save_three_net` 写三网 ckpt；每 epoch 打印**参数变化范数**——正是排查"训练器冻结"缺的那个观测量）；
- `code/test_match/audit_pos_head_vs_teacher.py`：位置头 vs 教师的一致性审计（含 dump 语义/配对/坐标三处口径坑的注释）。

### 判据读数（进行中）
- `AB_E90_vs_baseline_vs_baseline`（固定段 7..70、128 局、8 线程、incumbent 配置、**只换 ckpt**）——见 `docs/experiment_log.md` 第 79–81 轮。

### 路线 C / C′（类头 / 跨类教师）的产物（2026-10-11）
| 文件 | 大小 | sha256(前 16) | 说明 |
|---|---|---|---|
| `grafted_sdk_A_clsC.pt` | 6.44 MB | `fe894e680be8f570` | 路线 C：只换类头，AWR-BC 到"实际执行类"，10 epoch（**过拟合**：val 0.5706@ep2-4 → 0.8442）|
| `grafted_sdk_A_clsC_e3.pt` | 6.44 MB | `52ac48edd8627ba8` | 同上，3 epoch（val 最优区）；**闸门①不达标**（见 `docs/actionnet_retrain_summary.md` §3.4）|
| ~~`grafted_sdk_A_clsrank.pt`~~ | 6.44 MB | `f5921dcd8eb30649` | ⚠️ **已隔离**：路线 C′ 第 1 版，**基于坏数据**（局面不推进 + 坐标写反）⇒ 移到 `training_history/posroll/_BROKEN_2bugs/`，**勿用** |
| `grafted_clsonly_audit.pt` | 6.44 MB | `f967c5e26f84592d` | **机制审计用**只换类头对照（class 13/94 相同、pos/value 94/94 逐位相同）|

**数据（只在盘上，不入库）**：
- `data/posroll_c_policy/POSROLL_C` + `data/posroll_c_obs/POSROLL_C`：各 60 文件（22.4 MB / 555.2 MB）——
  incumbent 配置下 seed 22000–22029 双向 dump（冒烟的 seed 7 已移出）；
- `data/posroll_c_labeled`：60 个 pkl（559.8 MB）——ingest 产物，**28,629 样本 / 85,887 (头,类) 目标**（含 `chosen_cls`/`class_mask`/`value_target`）；
- `training_history/posroll/class30.npz`（0.81 MB）：跨类教师 30 局 ⇒ **15,360 行**；
- `training_history/posroll/pilot30.npz`（2.33 MB）：格级教师 30 局 ⇒ 46,080 行。

**脚本**：`collect_class_rollout_teacher.py`、`train_pos_class_rank.py`、`eval_class_head_agree.py`、
`train_pos_rollout.py`、`collect_pos_rollout_teacher.py`、`code/test_match/audit_pos_head_vs_teacher.py`。

### 更正与隔离（2026-10-11，用户追问逼出的两个采集器 bug）
- **作废并隔离**（移到 `training_history/posroll/_BROKEN_2bugs/`）：`pilot30*.npz`、`class30.npz`、`cls_verify2*.npz`、
  `verify2.npz`、`probe512.npz`、`grafted_sdk_A_posroll_s1.pt`、`grafted_sdk_A_clsrank.pt`
  —— 它们的采集器**局面从不推进**（只对 `st.clone()` 落子）且**坐标轴写反**（`_op_matches_cell` 只放对角格）。
- **修正后重采（进行中）**：`training_history/posroll2/cell90_h1.npz`（`CELLROLL_h1_90g`：90 局、**只采头 0**、
  `--max-cells 0` 全记录、真实对局推进、seed 25000+）。依据：真实对局日志统计"出手时平均 **1.24** 个动作、
  78% 单动作"（`{0:2453,1:467,2:115,3:13}`）⇒ 头 0 覆盖 ~77% 决策点，省下的时间换成 3 倍局数。
- **诊断工具**：`code/my_ai/az_intent/diag_pos_cells.py`（真实推进 + 统一 `[x,y]` + 轴序证明 +
  成功数直方图 + 按格类别成率 + 每头决策点占比）。

### 路线 r1 配方（价值先验 relabel，in-regime）产物（2026-10-11）
| 文件/数据 | 大小 | 说明 |
|---|---|---|
| `checkpoints/grafted_sdk_A_vprior2.pt` | ~6.4 MB | **候选**：warm start 自 incumbent、**只改 `pos_state`**；教师 = 冻结价值网在钉类（经济类 0–16）合法格上的 1-ply 优势 |
| `training_history/vprior2/pilot120.npz` | 0.16 GB | 采集：120 局、**862,134 行**（≈125k 个决策）、每行 ~30.4 格；类覆盖 0–16 共 17 类（**无闪电** ✓）|
| 工具 | — | `collect_value_prior.py`（新增 `--max-class`，把 pin 限制到经济类）、`train_pos_rollout.py`、`eval_map_vs_teacher.py` |

### 阶段 1（26,718 行）扫描产物（2026-10-12）
| 文件/目录 | 说明 |
|---|---|
| `training_history/visitmarg/ckpts30k/visitsweep_*.pt` | **16 个变体**的 best-val 产物（各 ~6.4 MB，均含完整顶层键 + 通过往返加载自检 ✓）|
| **`…/visitsweep_hard_anchor10.pt`** | **入围 A**：硬标签 + 锚定 incumbent（λ=1.0）⇒ val 命中 45.07%、全局扰动 0.0559（最小 ✓）|
| **`…/visitsweep_rank1_rest.pt`** | **入围 B**：目标 = rank-1 0.5 + 其余均分 0.5 ⇒ val 命中 44.17%、扰动 0.2525 ✓ |
| `training_history/visitmarg/rows30k.npz` | 训练集：**26,718 行**（388 dump ⇒ 有效行 14.7% ✓）|
| `training_history/visitmarg/sweep_30k.json` | 16 变体完整指标表（含"全局扰动"两列 ✓）|

## 实体 Transformer 价值网（2026-10-18，详见 `docs/entity_transformer_value_results.md`）

| 文件 | 大小 | sha256 | 是什么 |
|---|---|---|---|
| `entity_value_128_reduced.pt` | 1.87 MB | `704e9b4a1c66628d7726874bcc7e49989c4bf24c157b7d0d8d38b879157dd44a` | **实体 token Transformer 价值网**（塔/蚁 token + 42 stats + CLS；`d_model=128 / n_layers=3 / n_heads=4 / use_cells=False`）。训练数据 = 128 局亚军自对弈（`training_history/distill_top2/entity_ds_128.npz`，127,578 条，train 96 局 / val 32 局按 seed 切）。**val R²=0.9969、MAE=64.9**（线性基线 0.9459/348）。归一化：`value = out*1750.318 + 10481.754`。训练日志 `training_history/runs/20261018_115520_entity_value_128_reduced/`。⚠️ 训练**未过 tanh**，若并入 `AntWarNetwork` 体系部署须设 `AZAI_VALUE_TANH=0` |
| `entity_sim_value_small.pt` | 538 KB | `ab2a2b02d6b38ee3322db04e88b9cc57ad26945195a34317d43346b5c8396110` | **可塞进亚军的单边价值网**：同一模型但只吃"**己方塔 + 敌方蚁 + base_hp + coins**"（把上面的数据投影成 sim 能提供的形态，见 `build_sim_value_dataset.py`）。`d_model=64 / n_layers=2 / n_heads=4 / pos_mode=learned`，**130,817 参数**。**val R²=0.9987、MAE=41.1**。归一化同 `value = out*1750.318 + 10481.754`。⚠️ 目标是"复刻亚军自己的手写价值"，**不是更强**；用途=验证"网络能替代亚军价值且不掉强度" |

## 低质量大数据价值网 + M6c 嫁接版（2026-10-19，详见 `docs/prereg_20261019_low_quality_value.md`）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/lowq_value_seed{0,1,2}.pt` | 各 2.15 MB | `ValueNetwork`（与 `AntWarNetwork` value 通路**逐层同构**）：5000 局**低质量**自对弈（M6c 裸策略 + ε=2% 随机动作，C++ 引擎）训练。数据 4.28M 帧 → 抽帧 64/局 = 320k 样本（`training_history/distill_top2/lowq_f64/`）。标签 = **局末血量差/20**（含 ±0.1 平局破平）。**val R²=0.4708 / 0.4701 / 0.4688（3 种子，种子间差 0.002）**，MAE≈0.215。对比：原 M6c 价值网在同验证集 R²=**0.4533** |
| `checkpoints/posnet_A_k5_m32_lowq.pt` | 6.5 MB | **嫁接版**：`posnet_A_k5_m32.pt` 的 `value_state` 换成 `lowq_value_seed0.pt`（84/84 张量同名拷贝，policy 头不动）。生成脚本 `code/my_ai/entity_transformer/graft_value_ckpt.py` |

⚠️ 关键读数：**种子间只差 0.002**（对比历史 336 局时代"同配置换种子胜率 25%→50%"的抽彩票现象）⇒ **5000 局量级下训练已经稳定**，噪声地板问题基本解决。

⚠️ R² 天花板 0.47 是**标签性质**决定的（从当前局面预测几十回合后的终局血量差），不是数据量或网络容量不足。

## 低质量数据资产（2026-10-19）

| 路径 | 大小 | 说明 |
|---|---|---|
| `F:\2026智能体大赛_新2\training_history\lowq_e2\` | 50.5 GB | 5000 局原始采集（每局一个 npz + `.ents.jsonl`：塔/蚁/效果/武器/金币/HP/回合 全字段） |
| `F:\2026智能体大赛_新2\training_history\lowq_e2_merged\` | 91.3 GB | 合并大数组（列式 memmap + `game_offsets.npy` 每局边界） |
| `D:\...\distill_top2\lowq_f64\` | 6.5 GB | **每局均匀抽 64 帧**的紧凑集（32 万样本，可全量进内存） |

⚙️ 磁盘：**D 是 SSD（954 GB）、E/F 都是 HDD（3726 GB）**。数据放 HDD 时顺序读 ~130 MB/s，随机读会退化成寻道风暴——同一任务"散读帧"与"整窗口顺序读"实测差 30 倍以上。

## 小值网 `ValueNetwork(32,3)`（2026-10-27，详见 `docs/small_value_net_20261027.md`）

**目的**：把 rollout 的叶子值网从 542,913 参数（64/6）换成 **103,137 参数（32/3）**，
换取前向 **5.1×**（batch64 实测 143.4 ms → 25.7 ms，4 线程），用于在 10 s 预算内加随机化。

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/small32_3/lowq_value_seed{0,1,2}.pt` | 各 **429,587 B** | `ValueNetwork(latent_dim=32, num_resblocks=3)`，**103,137 参数**。数据/标签/切分**与上面 64/6 那三个完全同口径**（`lowq_f64` + `label.npy` + 最后 500 局留出）。**val R²=0.4711 / 0.4707 / 0.4730（均值 0.4716，种子间 0.0010）**，MAE≈0.215 —— **不输 64/6 的 0.4701，远高于现役 `posnet_A_k5_m32` 的 0.4533**。ckpt 里带 `config={latent_dim:32,num_resblocks:3}` 与 `y_mean=-0.0004 / y_std=0.3861` |

⚠️ **这是独立 `ValueNetwork`，不能灌进三网 ckpt**（`load_three_models` 用同一组 `latent_dim/num_resblocks` 建三个网）⇒ 只能在消费侧单独加载，
且 `az_intent/value_batch.py:55` 与 `az_intent/flat_rollout_greedy.py:284` 写的是 `["value"]`，取值前要适配裸张量。
**部署时必须把 `y_std/y_mean` 折进 `value_head.2`**（照 `graft_value_ckpt.py:68-76`），否则输出放大 2.6×。

⚠️ 与现役值网的排序一致性：**Spearman ρ(tanh)=0.9598 / 0.9621 / 0.9590**（20,000 帧，同一留出集；门槛 0.95，**贴线通过**）。
在 `|tanh老师|≥0.2` 的帧上符号不一致只有 0.00–0.02%。

校验（2026-10-27 实测）：
```
fe643552461db0fccde21379b480bc55461cf730a65b8f336532ab92ab8082d7  small32_3/lowq_value_seed0.pt
42f60aeb1e6f6959517963623c01f3c2d7940e3fa602e0dd81ef0f7216e5987f  small32_3/lowq_value_seed1.pt
ddeedc3d5f6db8fd19953f7b36d77125f1bd9121d5798106d1d672d4ef965b04  small32_3/lowq_value_seed2.pt
```
（训练日志 `training_history/logs/train_small32_3.log`；`exit=0`，911 s，commit `ed5b28d`，`run_logged.sh` 名 `small_value_32_3`。）

### 2.7 `checkpoints/small32_3/v_32_3_folded.pt`（**部署可直接用**的折叠版，2026-10-27）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/small32_3/v_32_3_folded.pt` | **429,075 B** | `lowq_value_seed0.pt` 的**归一化折叠版**：`value_head.2` 换成 `W*y_std` / `b*y_std+y_mean`（`y_std=0.386068, y_mean=-0.000408`），**输出直接是标签尺度**，部署侧 `AZAI_VALUE_TANH=1` 只做 tanh、不用改。仍带 `config={latent_dim:32,num_resblocks:3}`、`y_std/y_mean`、`y_folded=True`、`fold_info`、`source/val_r2/seed` |

- 生成：`code/test_match/fold_small_value_ckpt.py`（日志 `training_history/logs/fold_small32_3.log`）
- 自检：`max|folded - (raw*y_std+y_mean)| = 1.24e-07`（等价，逐位级）；1000 帧留出集
  `Spearman(tanh folded, tanh 现役) = 0.9600`、`Pearson=0.9708`、`R²(folded raw vs label)=0.4876`
- 反例（不折）：`Pearson` 掉到 0.9513、`tanh` 的 std 从 0.2489 变 0.4979（2.0×）、
  `|tanh|>0.9` 的帧从 0.00% 变 5.70% —— 就是调研 §5.3 那个"排序被压平"的事故
- 部署：`AZAI_VALUE_CKPT=checkpoints/small32_3/v_32_3_folded.pt`（空 = 关，行为逐位不变）。
  见 `code/my_ai/az_intent/value_override.py`、`docs/small_value_net_integration_20261027.md`

校验（2026-10-27 实测）：
```
76dfa446ac16704ef85e4a5d71c28775438ee3a3bba7116883d33ce92f7ef315  small32_3/v_32_3_folded.pt
```

### 2.8 `checkpoints/qnet_action_only_terminal.pt`（**动作-only 静态 Q 网** Q(a)，2026-11-06）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/qnet_action_only_terminal.pt` | **43,885 B** | **静态 Q(a)**：`24 → 64 → ReLU → 128 → ReLU → 1`（= `QActionNet` 去掉 `state_embed`，10,049 参数），**只吃 24 维动作多重集、不吃局面**。MSE 对 `label_terminal` 训（256 局 / 172,752 帧，Adam lr 1e-3，40 epoch，按局留出 20 局） |

- 训练 + 全部分析：`code/test_match/train_qnet_action_only.py --train` / `--analyze`
  （日志 `training_history/qnet_action/train_and_analyze.log`，
  分析结果 `training_history/qnet_action/action_only_analysis.npz`，
  run `training_history/runs/20261106_181132_qnet_action_only/`）
- 读法：**这不是部署件**，是"把动作从局面里剥出来后 Q 还剩什么"的探针。留出局
  R²=+0.0117（MSE 0.34395 vs 常数 0.34801）⇒ 动作多重集最多解释 ~1% 的终局方差；
  它的 per-class 读数 ≈ E[terminal | 动作出现]（共现统计），与条件 `Q(s,a)` 的
  ∂Q/∂a 相关性 r=+0.035、与"共现优势" r=+0.953 ⇒ **共线污染的度量尺**。
  见 `docs/qnet_action_only_20261105.md`
- 同一份脚本还有一个"软去局面化"对照臂（`Q(s,a)+λ‖∂Q/∂state_emb‖²`，λ=0/0.1/1/10），
  ckpt 留在 `training_history/qnet_action/qnet_gp_lam{λ}.pt`、**不入库**（4 臂 ≈5 min 可复现，非部署件）。

校验（2026-11-06 实测）：
```
0b723f776a4d63915cd10da16236fb527efaa155d348f9548f61434ffe7ac524  qnet_action_only_terminal.pt
```


### 2.9 `checkpoints/qnet_rollout_s1.pt`（**rollout 标签版条件 Q 网** `Q(s,a)`，2026-11-06）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/qnet_rollout_s1.pt` | **109,177 B** | **条件 Q(s,a)**：`state_emb(冻结 posnet_A_k5_m32 encoder, 128)` ⊕ `action_mlp(24→64)` → `q_head(192→128→1)`（26,433 参数）。**标签 = 每条候选自己的 `s1`（idle rollout 分）**，样本 = (决策点 × 候选) 共 2,143,202 条，Adam lr 3e-4、10 epoch、按局留出 20 局（取 val MSE 最优 @epoch 4） |

- 训练 + 全部分析：`code/test_match/train_qnet_rollout_label.py --build/--train/--analyze`
  （run `training_history/runs/20261106_190857_qnet_rollout_build/` 起、
  结果 `training_history/qnet_rollout_label/analysis.{json,npz}`）
- 读法：**不是部署件，是"rollout 分能不能当动作标签"的探针**。它和 `qnet_terminal.pt` 唯一的差别是标签
  （+ 214 万 vs 17 万的样本量）：
  **决策内（同局面换动作）相关 corr_pool=+0.415 vs terminal 的 +0.082，决策内 R² +17.1% vs ≈0
  （编码天花板 51.9%）**；argmax 仍有 95% 落在 HOLD（标签 52%）⇒ 排序学到了、幅度与决策层没学到。
  见 `docs/qnet_rollout_label_20261105.md`
- 同族（**不入库**，各 ≈75 s 可复现）：`training_history/qnet_rollout_label/qnet_{rr_s2,rr_s1_center,
  rr_s2_center,term_multi,rr_s1_chosen,rr_s2_chosen}.pt`（s2 标签 / 中心化标签 / terminal 控制臂 / 单样本消融臂）。

校验（2026-11-06 实测）：
```
b42aee3aed55bd9b4e469dce4f20f53f28f068a092cfc14fb6b5d7fee2f24fb2  qnet_rollout_s1.pt
```


### 2.10 `checkpoints/qnet_terminal.pt`（**terminal 标签条件 Q 网 `Q(s,a)`，部署件**，2026-11-06）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/qnet_terminal.pt` | **109,085 B** | **terminal 标签的条件 Q 网**：`state_emb(冻结 posnet_A_k5_m32 encoder, 128)` ⊕ `action_mlp(24→64)` → `q_head(192→128→1)`。与 `qnet_rollout_s1.pt` **同架构**，唯一差别是标签（terminal `value_target` clip ±1 vs rollout 分）。**这是 s2 混合 / 类先验实验实际用的部署 Q 网**（`AZAI_QNET_CKPT=training_history/qnet_action/qnet_terminal.pt`，本文件是它的入库拷贝） |

- 训练：`code/my_ai/az_intent/qnet_action.py --train --label-mode terminal`（256 局 / 172,752 帧，冻结值网 encoder，val MSE 0.20318 / r=+0.648）
- 用途：`AZAI_QNET_S2_MIX=w`（阶段2 排序分混 Q 网值）+ `AZAI_QNET_CLASS_PRIOR=1`（bandit 类先验）。combo（类先验+s2混合）打 unified **14W-2L(87.5%)**；"经济平衡修复+Q网"（`AZAI_FORCE_SALVAGE_LIGHT=2` + `AZAI_CAND_LIGHT_HOLD_ONLY=1` + `AZAI_QNET_S2_MIX=0.3`）vs unified **93.8%**、vs mode2+lh 无 Q 网 **75.0%**（Q 网净效应 +7.81 HP）。见 `docs/qnet_prior_integration_20261102.md`、本轮经济平衡实验
- 同族（不入库）：`training_history/qnet_action/qnet_kgeo50.pt` / `qnet_abs50.pt` / `qnet_relk50.pt`（其它标签臂）、`qnet_terminal_unfreeze.pt`（解冻 encoder 版）

校验（2026-11-07 实测）：
```
ace2fc3b07816e32ec178c0acf41fd2a4f70920ab39eebc729276bd7aae3298c  qnet_terminal.pt
```


### 2.11 `checkpoints/qnet_rollout_rank_t1.pt`（**rollout 标签 + ranking loss 的条件 Q 网**，2026-11-07）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/qnet_rollout_rank_t1.pt` | **109,301 B** | **与 `qnet_rollout_s1.pt` 同架构**（`action_mlp(24→64)` + `q_head(192→128→1)`，26,433 参数，冻结 `posnet_A_k5_m32` encoder）；**唯一差别是损失**：标签 `s1 − 决策内均值`，损失 = **listwise softmax 交叉熵**（`target=softmax(y/τ)` vs `pred=softmax(Q/τ)`，**τ=1**），batch = 128 个决策点，15 epoch（取 val 成对排序准确率最优 @epoch 12） |

- 训练 + 全部分析：`code/test_match/train_qnet_rollout_label.py --train-rank --rank-mode listwise --tau 1.0 --epochs 15`
  （结果 `training_history/qnet_rollout_label/analysis_rank.{json,npz}`，
   run `training_history/runs/20261107_093407_qnet_rollout_rank_list_t1.0/`）
- 读法：**不是部署件，是"换损失函数有没有用"的探针**。相对 MSE 版（`qnet_rollout_s1.pt`）：
  **决策内 corr_pool +0.422 vs +0.415（+1.8%）、R² 17.8% vs 17.1%、regret 0.631 vs 0.647 HP（配对 t=−4.0，seed1 复核 −0.017）**；
  **幅度没变（0.44×，而且"幅度"本身是目标的自由规范 —— 所有臂的 CE 最优幅度都是 0.34–0.41）**；
  argmax 仍 94.6% 落 HOLD（标签 52%）。**结论：ranking loss 只买到边角料，瓶颈在编码（位置）不在目标函数。**
  见 `docs/qnet_rollout_ranking_loss_20261105.md`
- 同族（**不入库**，各 ≈170 s 可复现）：`training_history/qnet_rollout_label/qnet_{rk_list_t0p02,rk_list_t0p05,
  rk_list_t0p1,rk_list_t0p5,rk_list_t1_s1,rk_list_t4,rk_pair_m0p1,rk_list_t0p1_cap}.pt`
  （τ 扫描 / seed1 复核 / pairwise margin=0.1 / 容量 ×2.6 对照）。

校验（2026-11-07 实测）：
```
0e37fd361ba357872fbfb7732808ee7ca047f099c7fe14f3d149069690b91ece  qnet_rollout_rank_t1.pt
```


### 2.12 `checkpoints/posnet_A_k5_m32_fireable_m1.pt`（**66 维 stats（42+24 fireable）值网**，2026-11-07）

| 文件 | 大小 | 是什么 |
|---|---|---|
| `checkpoints/posnet_A_k5_m32_fireable_m1.pt` | **6.76 MB** | `posnet_A_k5_m32` 的**零初始化扩宽 + 只训 stats 支路**版：三网 ckpt，`class_state`/`pos_state` 的 `stats_mlp.0.weight` 从 (64,42) 无损扩到 **(64,66)**（新 24 列**恒为 0** ⇒ 功能上与该两网原版**逐位等价**），`value_state` 用 `AZAI_FEAT_FIREABLE=1` 的 66 维输入重训过 |

- 训练：`code/tools/train_value_stats_branch.py --mode 1 --epochs 60 --lr 3e-3`
  （冻结 board 主干，只训 `stats_mlp + value_head` = 12,609 参数；256 局 terminal 标签，按局切 224/32；
  最佳 epoch 5，val MAE **0.35129** vs 热启动 0.38587 vs 常数 0 基线 0.50232）
- **用法硬约束**：必须同时 `AZAI_FEAT_FIREABLE=1`（编码端 66 维）才能喂这个网；开 0 会 shape mismatch（响亮失败）
- 为什么留：**它是"值网自己学会 cd==0 时攒到 90 币"的证据** —— 90 币台阶 7.83×（cd==0 组 21.26× / 98% 局面，
  cd>0 组 0.00×），ΔV(能放闪电) = +1.09 HP，`fireable[17]` 是 stats_mlp 里权范数最大的一列（2.30）。
  见 `docs/fireable_retrain_20261107.md`。**不是部署件**（胜负 A/B 还没做，见该文 §7）
- 同族（**不入库**，可复现）：`training_history/fireable_v1/ckpt/{A42,B66m1,C66m2,S_m0,S_m2}.pt`（对照臂 + 模式 2）

校验（2026-11-07 实测）：
```
c5d059c5cfacc9582ed15c1aef946c62cc85dcf27e4e37493d17501f8fd4984d  posnet_A_k5_m32_fireable_m1.pt
```


## 2.13 `checkpoints/posnet_rng_smallgeo_20261117.pt`（2026-11-17，位置网 v3 的 **E3 臂**）

- **来源**：`code/my_ai/az_intent/train_pos_rng.py --scopes scratch --small-ch 32 --small-conv 6 --geo-feats --geo-ver 2 --save-small checkpoints/posnet_rng_smallgeo_20261117.pt`
  （数据 `training_history/pos_rng/chan60_k128.npz`：60 局 / 1375 dp / 12 格 / K=128；标签 `Δhp_us@32`；全量重训，无早停）
- **架构**：`make_small_posnet(in_ch=28, ch=32, n_conv=6, geo_ch=12, dropout=0.1)` = 6 层 3×3 conv(32) + 1×1 → 24 通道，
  **58,584 参数**；输入 = 28 通道 board **+ 12 张现算几何图**（`build_geo_v2`：到己/敌基地距离、到最近己/敌塔距离、
  半径 2 己/敌塔数、己/敌信息素×1e4、沿「己基→敌基」轴投影、横向偏移、沿「己基→敌蚁质心」轴投影、半径 3 内敌蚁血量）
- **口径**：类内 per-decision z-score + clip±3σ 的**软 listwise CE（τ=0.5）**、Adam lr 1e-3 / wd 1e-3 / cosine / 30 epoch / dropout 0.1
- **留出读数**（60 局按局 5 折 OOF，12 格口径）：**捕获率中位 +0.364**（均值 +0.322）、**ρ 中位 +0.252**、top1 **28.2%**、
  分位 0.750、HP 增益 **+0.238**；incumbent `posnet_A_k5_m32` 同口径是 **−0.119 / −0.060 / 9.1% / 0.458 / −0.030**；
  配对 Δ 捕获率 **+0.345 [+0.289,+0.404]**、Δρ **+0.283 [+0.245,+0.325]**（按局 cluster bootstrap）
- **in-sample**：ρ 0.600 / 捕获率 **1.000** / top1 87.6% ⇒ **容量足够、数据不足**（该扩数据，见 `docs/posnet_rng_train_20261115.md` §16）
- ⚠️ **不是 drop-in ckpt**：架构与三网 ckpt 的 `pos_state` 不同 ⇒ 搜索侧必须配 **geo wrapper**
  （在 pos 前向里从 `obs.board` 现算 12 张图，spec = `build_geo_v2`，单 dp <0.1 ms）＋一个读
  `{"small_net":…, "arch":…, "geo_spec":…}` 的加载口。**在 ② 搜索内落点探针之前不要上镜像 A/B**
- ✅ **wrapper 已就位（2026-11-17）**：`code/my_ai/az_intent/pos_small.py`（`load_pos_small` /
  `make_pos_prior_fn`）+ 几何单一实现 `code/my_ai/az_intent/pos_geo.py`（训练/推理同一个函数对象，
  `assert_geo_spec` 用本 ckpt 的 `geo_spec` 自检）。搜索接线 = `AZAI_POS_SMALL_CKPT=<path>`
  （**默认空 = 零影响**，`code/test_match/probe_e3_zero_impact.py` 已逐位对拍）。
  ⚠️ 实测几何单 dp **0.146 ms**（不是 <0.1 ms；相对一次 pos 前向 2.9 ms ≈5%），
  见 `docs/e3_landing_probe_20261117.md` §7
- ❌ **② 落点探针已做（2026-11-17）：没过闸门 ⇒ 不上镜像 A/B**。E3 的落点价值**没有**优于 incumbent，
  闪电类上反向显著（`E3 − incumbent = −1.275 HP，95%CI [−2.070,−0.480]`，n=80 配对）；
  建塔类 n.s. 且口径量不出（±0.5 HP）。机制：**训练语料的格标签只有建塔类** ⇒ E3 的闪电(17) 通道
  从未被训练（实测该通道对终点血差的跨格 ρ≈−0.05，incumbent +0.31）。
  详见 `docs/e3_landing_probe_20261117.md`
- 同族（**不入库**）：`training_history/pos_rng/posnet_rng_k128_head_20261117.pt`（head-only 臂的三网 ckpt，已被本件取代）、
  `training_history/pos_rng/arm{E1,E2,E3,E4,C,C2,G}.json`（逐臂读数）
- 校验（2026-11-17 实测）：
```
e87a540183b2a1926e195acf13bba0249020170d3596246cc3cae22ae4842704  posnet_rng_smallgeo_20261117.pt
```


## 2.14 `checkpoints/v1_terminal_grafted.pt`（2026-11-12，**V₁ terminal 值网嫁接版**）

> 补登记（2026-11-17）：此文件此前长期**未跟踪**，但被 `_value_ab_v1_vs_incumbent.sh` 直接引用 ⇒ 正式入库，
> 避免脚本指向不存在的文件。

- **来源**：`code/test_match/graft_value_state.py` 把 `training_history/value_retrain_v2/v1_terminal.pt`
  （terminal 标签、256 局新数据重训）的 **`value_state` 嫁接**到现役 `posnet_A_k5_m32.pt`
  ⇒ **class/pos/backbone 逐位 = 现役**（单变量 = 只换 value）
- **用途**：镜像 A/B `value_v1_vs_incumbent_ab_20261111` 的 **A 臂**（B = 现役 `posnet_A_k5_m32.pt`）；
  脚本 `code/test_match/_value_ab_v1_vs_incumbent.sh`
- **战绩**：**A 胜率 58.3%（11W-5L）、Δhp(A−B) +4.7**（n=16；Wilson [0.444,0.858]、Δhp t95 [−4.0,+13.3] ⇒ **未显著**）；
  行为：建塔 −14%、拆塔 −5%、升级 **+58%**、闪电 +21%、击杀 +12%
  （`docs/audit_seat_and_lightning_k_20261112.md:25/65`、`docs/value_net_retrain_v2_td_bootstrap_20261108.md` §11）
- ⚠️ **重要教训**：离线探针判 V₁ **更差**（塔价 +0.589→−0.094）而真实对局**更好** ⇒ **离线探针不能当棋力闸门**
- 校验（2026-11-17 实测，size 6,749,771 B）：
```
5e5b7475098d159d21ab4fd2a0bb860c8be35fd56c49d293dc613fc56252d992  v1_terminal_grafted.pt
```

**同批已归档到备份盘（2026-11-17）**：`abs50_grafted.pt`（sha256 `88a0a2d8…`）、`kgeo50_grafted.pt`（`d8ce0682…`）
已移到 `F:\2026智能体大赛_新2\checkpoints\`。二者是**已关闭的价值标签轴**产物
（`abs50` A/B **0-8 / Δhp −15.25**、`kgeo50` **5-3 / +3.62 不显著**，见 `docs/overnight_plan_20261102.md:11`；
整轴关闭见 `docs/project_history.md:236`）。仍被 `code/test_match/probe_anttower_pricing_fast.py` 的 `ARMS` 引用
⇒ **重跑那个探针前需先从 F: 拷回**。


## 类先验（`AZAI_CLS_PRIOR`，M20 同期，2026-11-19）

**`checkpoints/ppo_cls_prior_tinycnn.pt`**（34,389 B）
- **来源**：`code/test_match/distill_ppo_class_prior.py` 从 **PPO `training_history/ppo_v3_m5_long/iter0200.pt`**
  蒸馏（数据 = `training_history/collect_v3_full` **192 局重放 = 131,248 决策**；目标 = teacher 在合法类上的 softmax）
- **结构**：Conv(28→16,3×3)+ReLU → Conv(16→16,3×3)+ReLU → GAP → Linear(16+42→24) = **7,784 参数**
- **离线读数**（holdout 25,820 决策 / 38 局）：top-1 **98.8%**（teacher 非 HOLD 的决策上 **99.1%**）、
  KL(PPO‖它) **0.0028**；纯网络前向 0.178 ms/次
- **用途**：`AZAI_CLS_PRIOR=tiny_cnn`（+ `AZAI_CLS_PRIOR_CKPT=` 指向本文件）
- ⚠️ 每节点**真实**成本 1.2-2.7 ms（其中 0.8-1.3 ms 是 `encode_observation`）⇒ 在 48 候选的 flat 搜索里
  约 **+30~63%/决策**，**上对局前要先摊薄棋盘编码**
- 校验：`b5e6eb00d48937e4d0fe7a56cd95be9011b19b64e0b02ff2d6a9f32291d3a27d`
- 详见 `docs/ppo_cls_prior_20261119.md`

**`checkpoints/ppo_cls_prior_statsmlp_distilled.pt`**（103,317 B）
- **来源**：同一个蒸馏脚本的 `--distill-prior-to stats_mlp`（同一份数据 / 同一个 teacher）
- **结构**：42→128→128→24 + Sigmoid，**与 `sparse_ucb._StatsPriorNet` 逐字同形**（历史 ckpt 格式，`net.` 前缀）
- **离线读数**：top-1 **96.9%**（非 HOLD **96.9%**）、KL **0.0159**；每调用 **0.057 ms**（**零额外编码**，
  树里 `_prepare` 本来就算 `stats42`）
- **用途**：**零代码接入**现役路 —— `AZAI_SPARSE_UCB_PRIOR_CKPT=checkpoints/ppo_cls_prior_statsmlp_distilled.pt`
- **对照**：历史 `training_history/qnet_action/stats_mlp_bce_e30.pt` 在同一批数据上只有 top-1 **30.7%**
  （teacher 非 HOLD 的决策上 **4.4%**）⇒ "先验没效"的定量解释是**它当年没被训成"复现策略"**，
  不是 stats-only 的表达力不够
- 校验：`4c40e4607a2d8a5e36755df19f7d5d48332c32ea179cc17a6504bd70b0a1670a`

---

## PPO v3 策略 ckpt（2026-11-22 补：之前**一直没入库**，是个真实漏洞）

> **为什么现在补**：所有臂都用 `training_history/ppo_v3_*/iterXXXX.pt` 这种**路径**引用，
> 而 `training_history/` 在 `.gitignore` 里 ⇒ 一旦清理，2026-11-21/22 的全部 PPO 实验**不可复现**。
> 好在 PPO ckpt 只有 **230-256 KB**（62k 参数），入库成本极低。

### 谱系
```
m3a_main/iter0040 ──(catalog, 200 iter×64)──► m5_long/iter0200        ← 现役 PPO 最强（rv4 84.4%）
e1_s1hp_linear/iter0040 ──(s1hp+MLP64, 40iter)──► e2_s1hp_mlp/iter0040
        └──(s1hp+MLP64, 150 iter×32)──► e3_long/iter0150            ← rv4 85.9%（只用了 m5 37% 数据）
                                              └──(+critic vsep, 关Q奖励, 40 iter×32)──► e5a_critic_noq/iter0040
```

### `ppo_e5a_s1hp_mlp_vsep_iter0040.pt`（382 KB）

- **来源**：`training_history/ppo_v3_e5a_critic_noq/iter0040.pt`
- **是什么**：PPO v3 策略 + **独立骨干 critic（`critic=vsep`）**，**关掉 Q 网奖励（`aux_lambda=0`）**
  续训 40 iter：`--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
  --resume ppo_v3_e3_long/iter0150.pt --iters 40 --games-per-iter 32 --gamma 0.98 --minibatch 4096`
  ⇒ 1,280 局 / 1.27M 决策 / 8,509 s；可训 93,953 参数（策略 62,496 + critic 31,457）
- **critic 读数**：`explained_var` 最后 10 iter **0.317**（iter0 0.0027）、`loss_v` 3.28→2.02
- **实测**：
  - 自对弈（同分布采样，32 局）：vs `ppo_e3_s1hp_mlp_iter0150.pt` **53.1%（17/32）**、
    Δhp **+2.59 ± 2.11**（不显著）；
  - **部署镜像（16 局）**：vs `az_bridge_ai_ppo_e3` **37.5%（6W-10L）**、**Δhp −8.56 ± 3.49（显著更差）**；
    行为：非空操作 75.8 vs 93.8 次/局、HOLD 85.1% vs 81.5%、升级 0.25 vs 0.20 /100 决策
- **用途**：① `--critic vsep` 续训通路的第一份可复现 ckpt（顺带修掉 `load_ckpt` 的 vsep 升级 bug）；
  ② 可当 `AZAI_LEAF_SRC=critic` 的叶子评估器（EV 0.32；M52 用的是 M14-F 的 0.45）
- 校验：`12ab15134f37dd52cc47841d066ba8d7126c32a832ad4e415325054776931612`
- 详见 `docs/e5a_critic_noq_20261122.md`

### `ppo_m5_catalog_iter0200.pt`（229 KB）

- **来源**：`training_history/ppo_v3_m5_long/iter0200.pt`
- **是什么**：PPO v3 策略（**catalog 位置训练**，线性头）。12,800 局（200 iter × 64）
- **训练配置**：`--resume ppo_v3_m3a_main/iter0040.pt --iters 200 --games-per-iter 64 --gamma 0.98019867`（**未传 `--pos-source` ⇒ 默认 catalog**）
- **实测**：vs rv4_pkg **84.4%**（历史 64 局）；vs 亚军本体 **0/16**（Δhp −26.38）
- 校验：`5dc3da3c1dd59156cefa376a6240fa703b933b951fd52b35f3b5443d3be6bbfd`

### `ppo_e3_s1hp_mlp_iter0150.pt`（256 KB）

- **来源**：`training_history/ppo_v3_e3_long/iter0150.pt`
- **是什么**：PPO v3 策略（**s1hp 位置训练 + MLP 头 64**）。4,800 局（150 iter × 32），**m5 的 37% 数据**
- **训练配置**：`--arch small --pos-source s1hp --head-mlp 64 --resume ppo_v3_e2_s1hp_mlp/iter0040.pt --iters 150 --games-per-iter 32 --gamma 0.98`
- **实测**：vs rv4_pkg **85.9%**（55/64，Δhp +11.39）；vs 亚军本体 **0/16**（Δhp −27.38）；禁拆 R=8 后 vs rv4 **32.8%**（自对弈陷阱）
- 校验：`189974efe038edf2a15ebaf2a2f1e12cf392542793ab4ab21e685676b54d5707`

### `ppo_e3_vsep_g99_tierandom_iter0050.pt`（383 KB）

- **来源**：`training_history/ppo_e3_vsep_g99_tierandom_50x64_20261128/iter0050.pt`
- **是什么**：从 E3/iter150 继续训练 50 iter 的 24 类策略，同时新增独立骨干 `vsep` critic（策略 62,496 参数 + critic 31,457 参数）。位置仍由 s1hp 决定，精确平局随机选。
- **训练配置**：50 iter × 64 局、8 workers、`gamma=0.99`、`gae-lam=1.0`、`aux-lambda=0.1`、`seed=31`、`AZAI_S1HP_TIEBREAK=random`/seed53；约 317 万决策，全部 PPO 闸门通过。critic `explained_var` 最后 10 iter 均值 0.237。
- **实测动作类强度**：固定 s1hp/相同平局规则，vs E3 起点各 64 局；双方 softmax 时 38/64、Δhp +2.09 ± 1.24；双方 top1 时 35/64、Δhp +1.27 ± 1.39。均为正向点估计，单批分辨率不足以证明稳定提升。critic 作为 M48 搜索叶值网的评测另记。
- **实际升级**：50 iter 中 `BASIC→PRODUCER` 5,400 次，`PRODUCER→PRODUCER_FAST` 0 次。
- SHA256：`40c81d81c23b948eb74cbfdc95dd8a934e5123c2b982b48a5241358f8deffcb6`

### `ppo_e1_s1hp_linear_iter0040.pt`（230 KB）

- **来源**：`training_history/ppo_v3_e1_s1hp_linear/iter0040.pt`
- **是什么**：PPO v3 策略（s1hp 训练，线性头，40 iter）—— **e 谱系的起点**
- **训练配置**：`--pos-source s1hp`（线性头），40 iter
- **实测**：仅作谱系溯源；无独立外部读数
- 校验：`47fc8e09255062cfd28bcf06c6fffff9178330ed0c34ce014952125515c02dbf`

### `ppo_e2_s1hp_mlp_iter0040.pt`（256 KB）

- **来源**：`training_history/ppo_v3_e2_s1hp_mlp/iter0040.pt`
- **是什么**：PPO v3 策略（s1hp 训练，**MLP 头 64**，40 iter）—— E3 的父节点
- **训练配置**：`--pos-source s1hp --head-mlp 64`，40 iter
- **实测**：E2 vs E1 = 62.5%（镜像，Δhp +0.62 不显著）；其 churn 是 E1 的 2.2×（P(DOWN) 27.9% vs 12.4%）
- 校验：`94bc9a302a864657afd2b0787e79d86b8b7e064061da3c78ead2c2bc1fd2d78e`

### `ppo_m52_selfplay_pilot8_seed740.pt`（C048 训练对照）

- 源文件 `training_history/ppo_runnerup_mixture_20261211/pilot_control/iter0008.pt`。从 C002 所用 E3 actor 与 G99 `vsep` critic 的合并权重开始，纯自博弈 8 轮，累计抽取 16,384 条我方决策更新。64 局均到原生终局，适用训练检查全部通过。
- 对战通过 `AZAI_M52_ACTOR_CKPT` 加载此 actor，叶评估仍取冻结的 C002 G99 critic。实战强度待测。[训练和评测方案](plan_ppo_runnerup_mixture_20261211.md)
- SHA256 `01758e6bb065ce3bd21b7b8efe83582f1f9816eb89e7cda478b4672a0b572f0c`

### `ppo_m52_runnerupmix25_pilot8_seed740.pt`（C049 混合续训）

- 源文件 `training_history/ppo_runnerup_mixture_20261211/pilot_mixed/iter0008.pt`。与 C048 同一起点续训 8 轮，每轮采 6 局自博弈和 2 局亚军，累计更新 16,384 条我方决策，其中 3,795 条来自对亚军。全部 64 局达到原生终局，适用训练检查全部通过。
- 对战加载此 actor 和冻结的 C002 G99 叶 critic。棋力待三组固定配对验证。[训练和评测方案](plan_ppo_runnerup_mixture_20261211.md)
- SHA256 `7b3849a5fbffdd732dbec8a8e2804600eb402d761a40b128b740ab6a9f395f28`

## 2026-12-13 C066 冻结 E3 的静默未来候选

- [c066_e3_quiet_balanced_frozen48.pt](../checkpoints/c066_e3_quiet_balanced_frozen48.pt) 来自 training_history/ppo_quiet_future_frozen48_32g_mb512_main_20261213/iter0048.pt，445,461 字节。
- E3 iter150 原始 actor 全部冻结。16 帧真实 RNG 静默观测，balanced 残差，独立 vsep，12 + 36 轮，32 局/轮，minibatch 512，γ=0.99、λ=1。续训时 Adam 重置。直接 top-1 + S1HP 对 C015 首测 40/64，未验证搜索部署增益。[方案](plan_ppo_quiet_future_20261213.md)
- SHA256 2f4000d5aa027e6844d5c035a7d38a92d288162e577642ee2a4d3d260af4f001

## 2026-12-13 C074 静默未来独立选类候选

- [c074_e3_quiet_balanced_frozen96.pt](../checkpoints/c074_e3_quiet_balanced_frozen96.pt) 来自 training_history/ppo_quiet_future_frozen96_48g_mb512_main_20261213/iter0096.pt，SHA256 1885691d9c516486550177d554e25aa978dd11437e2083246f9dced3dc8fa85b。
- 从 C066 载入 actor 和 vsep，重置 Adam，续 48 轮，每轮 48 局，仍冻结 E3。直接用 top-1 + S1HP 对 C066 得 86/128，收益主要在后手。[训练与对战](plan_ppo_quiet_future_20261213.md)

## 2026-12-14 C081 静默未来位置网试验

[c081_position_future_iter0050.pt](../checkpoints/c081_position_future_iter0050.pt) 来自 training_history/ppo_position_future_e3_total50x32_20261214/iter0050.pt，SHA256 5CB00D7DA2081008D2ADEAE633E6AB945C87487C8F2DF5EEDD7E220927FBCAC2 。此文件为位置网，搭配固定 ppo_e3_s1hp_mlp_iter0150.pt 动作类网。保留旧位置 iter150 网络，训练 H16 未来分支 50×32 局。用 AZAI_PPO_POSITION_CKPT 加载，非 M52 叶值。对旧位置网 38/64，作为后续研究起点。[结果](plan_position_future_20261214.md)

## 2026-12-14 静默未来位置网的 Q 蒸馏

[position_q_conv3d_h16_ep05_20261214.pt](../checkpoints/position_q_conv3d_h16_ep05_20261214.pt) 来自 training_history/conv3d_q_distill_12ep_20261214/position_q.pt，SHA256 A31B916EB6AEC8F8014C3E7BB25915DFBFFD0B53610DA095FD4B38CB7E1B03FE 。使用 ppo_position_future.load_position_checkpoint，未来分支与当前棋盘 CNN 一同从头训练，H16 双层时空卷积。仅建塔与类 17–20 有监督，不能直接部署到拆塔和升级。第 5 epoch 闪电 Q Recall@24 为 55.11%，尚未实战。[记录](plan_conv3d_q_distill_20261214.md)

[position_q_linear_h16_ep05_20261214.pt](../checkpoints/position_q_linear_h16_ep05_20261214.pt) 来自 training_history/linear_q_distill_12ep_20261214/position_q.pt，SHA256 EB020A66A6621D619DF0917473A535FE1C44EAE40F062D4323C2C3E5D594D8DD 。使用 ppo_position_future.load_position_checkpoint，普通 H16 时间压缩与当前 CNN 联合训练，第 5 轮。建塔 Q@8 44.59%，闪电 Q@24 53.24%。仅建塔与类 17–20 有监督，未实战。[记录](plan_conv3d_q_distill_20261214.md)

[position_quiet_conv3d_h16_ep05_20261214.pt](../checkpoints/position_quiet_conv3d_h16_ep05_20261214.pt) 来自 training_history/conv3d_quiet_distill_12ep_20261214/position_quiet.pt，SHA256 7285AA1D6D2CF35EDCAB1DB8105347456300FE46B3E5E99356B2BC1519C59058 。用 ppo_position_future.load_position_checkpoint 加载。3D H16 蒸馏候选静默评分，第 5 轮。按原 rollout Q 评测，建塔 @8 44.21%，闪电 @24 54.10%。仅建塔与类 17–20 有监督，未测实战。[记录](plan_quiet_distill_20261214.md)

[ppo_leaf_e3_top2_h16_iter0020.pt](../checkpoints/ppo_leaf_e3_top2_h16_iter0020.pt) 来自 training_history/ppo_leaf_top2_h16_20x64_20261214/iter0020.pt，SHA256 C9E3FB6FDC6AE8975E84F0D560C07654798872A5283183900523E2E993B34624 。C086 使用的 30,961 参数 PPO 叶评分修正网，含 Adam。配合冻结 E3 iter150 和 G99 critic iter50 使用。SDK 入口为 code/test_match/ppo_leaf_ai.py，设置 AZAI_PPO_LEAF_CKPT 指向此文件。[记录](plan_ppo_leaf_scorer_20261214.md)

[ppo_leaf_e3_top2_h16_iter0050.pt](../checkpoints/ppo_leaf_e3_top2_h16_iter0050.pt) 来自 training_history/ppo_leaf_top2_h16_resume20_to50_64g_20261214/iter0050.pt，SHA256 c2b444c500de33db624bcbc2a7da8c97483bdd778c4c79d66a87408cae9ab989 。从 C086 iter20 延续至 iter50，含 Adam，搭配相同 E3 iter150 和 G99 critic iter50。尚未独立对战。[续训记录](plan_ppo_leaf_scorer_20261214.md)

[ppo_leaf_e3_top2_h16_selfplay_iter0050.pt](../checkpoints/ppo_leaf_e3_top2_h16_selfplay_iter0050.pt) 来自 training_history/ppo_leaf_top2_h16_selfplay20_to50_64g_20261215/iter0050.pt，SHA256 f9ea29b8c5901b8813b8c1cc69d1b7c45f143a3b750243ac134ad95cdff730da 。C088 从 C086 第 20 轮起双边自对弈 30 轮，含 Adam。冻结 E3 iter150 和 G99 critic iter50。[记录](plan_leaf_selfplay_20261215.md)

[ppo_leaf_e3_top2_h16_poscenter_iter0050.pt](../checkpoints/ppo_leaf_e3_top2_h16_poscenter_iter0050.pt) 来自 training_history/ppo_leaf_top2_h16_poscenter20_to50_64g_20261215/iter0050.pt，SHA256 acd84397bc3a9c6dd2a8d135f2c7940639a3673140cde3f517a70048717d46dd 。C089 双边续训中只对位置项按类中心化，含 Adam。[记录](plan_leaf_position_center_20261215.md)
