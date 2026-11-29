# 计划：位置网 argmax 闪电落点的反事实差分（2026-11-13）

## 要回答的问题

反事实差分探针（`docs/counterfactual_probe_20261112.md`）已经测出同一批 250 个闪电决策点上：

| 落点口径 | Δ（档 1a，双方 HOLD 到终局） |
|---|---|
| 敌蚁最多格（半径 3 内敌蚁数最多，并列取离我基地最近） | **+4.100 ± 0.420 HP** |
| 均匀随机合法格 | **+1.780 HP** |
| 差（主 − 随机） | +2.320 ± 0.490 |

现在补第三种：**位置网（`checkpoints/posnet_A_k5_m32.pt` 的 `pos_head`）在闪电合法格上的 argmax**。
用来回答：**部署搜索（阶段 1 = 用位置网 argmax 选闪电落点）到底选得准不准**。

判据（任务书给的，照实报）：
- Δ ≈ +4.10 ⇒ 位置网落点 ≈ 最优启发式，落点不是瓶颈；
- Δ ≈ +1.78 ⇒ 位置网落点 ≈ 随机，闪电通道在反事实口径下没学到东西（与离线 Spearman +0.738 对不上，要写清）；
- 介于两者之间 ⇒ 报「+4.10 − Δ_argmax」= 落点还剩多少可榨。

## 口径（与探针档 1a 完全一致）

1. **决策点**：完全复用 `code/test_match/counterfactual_probe.py --mode probe --seed 0 --n-per-class 250`
   的抽样（census → 按局比例分配 → 每类均匀抽 250）。为了**逐位复现同一批闪电点**，本脚本照抄
   `main()` 里 probe 分支的 `plan` 构造（`np.random.default_rng(0)` 按 `ALL_CLASSES` 顺序调用），
   只保留类 17 的那部分。
2. **落点**：`FE(局面) → pos_model 前向 → action_map[17]`（`(19,19)`，索引 `[x,y]`），在该局面的
   **闪电合法格**上取 argmax。合法格口径 = 探针 `CELLS_VALID`（全部非 VOID 格，与
   `decoder.make_position_masks` 的 `mask[17]` 一致）∧ `can_apply_operation`。并列按 `(x,y)` 字典序。
3. **差分**：`Δ = Γ(s, 闪电@argmax) − Γ(s, HOLD)`，`Γ` = 双方 HOLD 到终局的己方视角血差。
4. **额外一支（校验 + 配对对照）**：同决策点也算「敌蚁最多格」那一支（确定性，可逐位复跑）
   ⇒ 既能**复现 +4.10** 证明框架没跑偏，又能给出**同点配对差**（argmax − 敌蚁最多），比两个均值相减更准。

## 交叉读数

- **重合率**：位置网 argmax 格 == 敌蚁最多格（同一个格）的比例；以及两者命中敌蚁数分布。
- **离敌基地的六边形距离**：`hex_distance(argmax, PLAYER_BASES[1-player])` 的 mean/median/分位。
  历史读数（`docs/goal_register.md`，A1 32 局、n=360 次闪电）是 **mean≈5.59 / median 4.0**，看是否复现。

## 实现

新脚本 `code/test_match/counterfactual_posnet_lightning.py`（不改 `counterfactual_probe.py`：
那边已经在用、且结论要能对照）。复用它的 `Replayer` / `rollout_to_end` / `hp_diff` /
`pick_action` / `CELLS_VALID` / 统计函数（直接 import）。

- `--mode probe`：census（10 进程）→ 抽样 → 每局一个 worker，worker 自己 replay（引擎状态 pickle 不了），
  每决策点 3 条到终局 rollout（HOLD / argmax / 敌蚁最多）+ 1 次位置网前向。
- `--mode analyze`：出表 + 与 +4.10 / +1.78 的差。
- n≈250 ⇒ 750 条 rollout，单进程 ~3 分钟，10 进程 ~20 s。

## 提交

结论追加到 `docs/counterfactual_probe_20261112.md` 新一节「位置网 argmax 落点」；
实验用 `bash code/run_logged.sh`，`docs/experiment_log.md` 补 result。
只提交脚本 + plan + 文档 + experiment_log。
