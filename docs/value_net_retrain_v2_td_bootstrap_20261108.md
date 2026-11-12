# 值网 TD bootstrap 重训 v2（第一格）：terminal → V₁ → V₂ 的离线验证（2026-11-08 计划，11-11 执行）

> 计划：`docs/plan_value_retrain_v2_td_bootstrap_20261108.md`
> 前置：`docs/value_net_retrain_v1_20261101.md`（9 臂重训证明「换 terminal/abs/rel/kgeo 标签推不动金币定价」）
> 数据：`training_history/collect_v2_s1` **全量 256 局 / 172,752 决策点**（⚠️ 不是 v1 的 116 局快照）
> 训练：RTX 5060，单卡串行；Bash 入口是 git-bash（`D:\Program Files\Git\bin\bash.exe`），
> Python = `D:/anaconda3/envs/pytorch-gpu/python.exe`
> 新脚本：`code/test_match/make_bootstrap_targets.py`、`code/test_match/_train_value_boot_arms.sh`

## TL;DR

1. **标签真的造出来了**（`(1-λ)·terminal + λ·V₁(s_{t+16})`，λ=0.3/0.5/0.7，无 NaN，量纲正常，
   τ=16 时 `player[t] == player[t+16]` 100% ⇒ 不需要翻符号）。
2. **但这一格结构上是「terminal 的克隆」**：V₁ 本身就是 terminal 训的，所以 `V₁(s_{t+τ})` 与 terminal
   的相关只有 **+0.647**、混出来的标签 corr(terminal) 分别 **0.984 / 0.945 / 0.867**。
   λ 小 ⇒ 标签几乎就是 terminal（bootstrap ≈ no-op）；λ 大 ⇒ 标签越来越像「网自己的输出」（= 自蒸馏）。
3. **三个 λ 的离线探针都没长出 90 币折点**（折点中位 2.8–3.5%、最大 ≤4.6%，判据 ≥20%；
   90 币左右斜率比 0.99–1.03 ≈ 1 ⇒ 一条直线）。**金币定价量级反而随 λ 单调变小**
   （每 100 币 +0.199 HP(V₁) → +0.190 → +0.173 → +0.142 HP(λ=0.7)），方向是**反的**。
4. **诚实结论：TD bootstrap 第一格在离线层面推不动金币定价**，比 terminal 版（V₁）**没有更好**，
   λ 越大越差（金币敏感度被抹平）。按计划 §4 的口径，**本轮收敛，不做第三轮迭代、不跑棋力 A/B**。
5. **附带发现（重要）**：`docs/value_net_retrain_v1_20261101.md` §2 那张 P0-3 表的数**其实不是 103 个
   有塔局面**，而是 `no_tower` 组（16 个只 `advance_round` 的局面）—— `run_value_arms_probe.py` 旧版
   取「最后一次出现的读数」，而探针打印顺序是 … → tower 曲面 → no_tower 曲面。已修（`--group`，默认 tower），
   证据见 §6。
6. **追加（§9）V₃ 迭代退化验证**：bootstrap 源换成 `V₂(l0.7)` 再迭代一轮，金币定价**继续下降**
   （λ=0.7：+0.1988 → +0.1415 → **+0.1329** HP/100 币；λ=0.5：→ +0.1732 → **+0.1506**），
   折点仍无 ⇒ **「多轮迭代 = 信息损失」实测坐实，TD bootstrap 这条线彻底收敛**。

---

## 1. 执行（每步的产物）

| # | 步骤 | 命令（已用 `code/run_logged.sh` 记录） | 耗时 | 产物 |
|---|---|---|---|---|
| 1 | 建全量 cache | `build_value_cache_from_npz.py --src training_history/collect_v2_s1 --out training_history/value_retrain_v2/cache_all --limit 0` | 20 s | `cache_all/`（**256 局 / 172,752 行**，board 3.49 GB memmap） |
| 2 | 训 V₁（terminal） | `train_value_net.py --ckpt checkpoints/posnet_A_k5_m32.pt --cache …/cache_all --epochs 3 --lr 3e-4 --val-games 20 --freeze-bn --label-mode terminal --out …/v1_terminal.pt` | 154 s | `v1_terminal.pt` |
| 3 | 造 bootstrap 标签 | `make_bootstrap_targets.py --cache …/cache_all --ckpt …/v1_terminal.pt --tau 16 --lambdas 0.3,0.5,0.7` | 23 s | `value_target_boot_l*.npy` + 3 个**硬链接** cache 变体 + `bootstrap_summary.json` |
| 4 | 训 V₂ ×3 | `bash code/test_match/_train_value_boot_arms.sh`（与 V₁ **完全同一初始 ckpt/超参**，只换标签） | 455 s | `v2_boot_l0.3.pt` / `l0.5` / `l0.7` |
| 4b | 附加对照臂 | `train_value_net.py --ckpt …/v1_terminal.pt --cache …/cache_all_boot_l0.7 …`（**从 V₁ 热启动**） | 154 s | `v2_boot_l0.7_fromv1.pt` |
| 5 | 离线探针 | `run_value_arms_probe.py --ckpt <6 个> --names … --group tower --out-dir match_results/value_retrain_v2_probe` | 213 s | `match_results/value_retrain_v2_probe/{summary_tower.json,*.log}` |

- 实验日志：`docs/experiment_log.md` 里 `value_retrain_v2_*` 五条（cache_all / v1_terminal / boot_targets /
  v2_boot3arms / probe6 / v2_l0.7_fromv1）。
- `cache_all_boot_l0.3|0.5|0.7/` 的 board/stats/player/meta 是 `cache_all` 的**硬链接**（0 额外磁盘），
  只有 `value_target.npy` 是新的 ⇒ `train_value_net.py` 不用改就能吃新标签（它只认
  `<cache>/value_target.npy`）。

## 2. 标签构造与校验

### 2.1 视角对齐自检（这一步本来最容易错）

- 256 局**全部严格 P0,P1,P0,P1…** 交替（非交替 0 局；每回合 2 个决策点）。
- τ=16 ⇒ **`player[t] == player[t+16]` 的比例 = 168,656/168,656 = 100.000%** ⇒ **不需要翻符号**
  （脚本仍实现了「不一致就取负」的分支，本格实际翻转 0 帧）。
- `V₁(s_{t+τ})` 的语义 = 「**该帧 player 视角**」的终局血差估计，与 `value_target` 同签名，确认可用。

### 2.2 V₁ 的输出（裸头，**不套 tanh**）

| 量 | mean | std | min | max |
|---|---|---|---|---|
| V₁ 全帧裸输出（172,752 帧） | −0.0018 | 0.3412 | −1.727 | +1.477 |
| V₁(s_{t+τ})（168,656 个有 bootstrap 的帧） | −0.0015 | 0.3452 | −1.727 | +1.477 |
| terminal 标签 | 0.0000 | **0.5329** | −1.000 | +1.000 |

- `V₁(s_{t+τ}) − terminal`：mean −0.0015、**MAE 0.319**、**corr +0.647**。
- **不套 tanh 的理由**：`train_value_net.py` 是拿裸 `value` 头直接拟合标签（`out = model(...)["value"]`），
  部署侧才 `tanh(raw)`；标签与 V₁ 必须在同一个裸输出空间才能混。探针（`probe_value_coin_curve.py`）
  读的也是裸头 ⇒ 三者同空间。
- 覆盖率：**168,656 / 172,752 = 97.63%** 的帧有 bootstrap；其余 4,096 帧（= 256 局 × 16 帧局末）
  退回 terminal 标签。

### 2.3 三个 λ 的标签统计（无 NaN，量纲没炸）

| λ | mean | std | min | max | corr(terminal) | corr(terminal, 只看有 bootstrap 的帧) |
|---|---|---|---|---|---|---|
| 0（= terminal） | +0.0000 | 0.5329 | −1.000 | +1.000 | 1.000 | 1.000 |
| 0.3 | −0.0004 | **0.4497** | −1.218 | +1.143 | **0.9843** | 0.9842 |
| 0.5 | −0.0007 | **0.4047** | −1.364 | +1.239 | **0.9450** | 0.9443 |
| 0.7 | −0.0010 | **0.3718** | −1.509 | +1.334 | **0.8669** | 0.8639 |

- std 比 terminal 略小（0.45/0.40/0.37 vs 0.53）——因为 V₁ 的 std（0.345）比 terminal（0.533）小，
  混合必然收缩方差；**没有 NaN、没有量级爆炸**。
- ⚠️ **结构性观察（本格的核心限制）**：V₁ 就是 terminal 训出来的，所以 `V₁(s_{t+τ}) ≈ terminal`。
  于是 `label = terminal + λ·(V₁(s_{t+τ}) − terminal)`：
  - λ 小 ⇒ 标签 ≈ terminal（λ=0.3 时 corr 0.984，等于**什么都没改**）；
  - λ 大 ⇒ 标签 ≈ V₁ 自己的帧级输出 ⇒ **自蒸馏**（target 里有一半是网自己的函数）。
  换句话说，**第一格里没有「比 terminal 更好的中间价值估计」可 bootstrap**，这是这一格注定推不动的机理。

## 3. 训练结果（val MSE）

| 臂 | 初始 ckpt | 标签 | val MSE（最好 epoch） | 常数基线 | 1 − MSE/基线 | r |
|---|---|---|---|---|---|---|
| **V₁** `terminal` | `posnet_A_k5_m32` | terminal | **0.20560** (ep1) | 0.34801 | 0.409 | +0.640 |
| **V₂** `l0.3` | 同上 | 0.7·terminal + 0.3·V₁(s₊₁₆) | **0.10635** (ep3) | 0.24427 | 0.565 | +0.752 |
| **V₂** `l0.5` | 同上 | 0.5·terminal + 0.5·V₁(s₊₁₆) | **0.05890** (ep3) | 0.19473 | 0.698 | +0.835 |
| **V₂** `l0.7` | 同上 | 0.3·terminal + 0.7·V₁(s₊₁₆) | **0.02809** (ep3) | 0.16087 | 0.825 | +0.909 |
| `l0.7_fromv1` | **V₁**（热启动） | 同 l0.7 | 0.02785 (ep3) | 0.16087 | 0.827 | +0.909 |

- V₁ 的 0.20560 与历史 arm1 的 0.2155 同量级（数据 116→256 局，略好），**符合预期**；
  逐 epoch：0.23841(训练前) → 0.20560 → 0.20588 → 0.20648（ep1 最好，保存在 ep1）。
- ⚠️ **val MSE 绝对不可跨 λ 横比**：标签方差本身就不同（0.24/0.19/0.16 的常数基线），而且 λ 越大
  标签越像「网自己的输出」⇒ MSE 天然更低，这是**自蒸馏的假象**，不是「更准」。
- 热启动 vs 冷启动（λ=0.7：0.02785 vs 0.02809）**几乎没差别** ⇒ 初始点不影响结论，只换标签就够了。

## 4. 离线探针（P0-2 折点 / P0-3 条件斜率）

样本 = 3 局真实 ladder 日志复现的 **103 个有塔局面**（`UNIFIED_SPLIT_VERBOSE:8` 34 +
`UNIFIED_AB_A:10` 36 + `UNIFIED_AB_A:11` 38，去掉未建塔的），`stats[22]=coins/300` 扫 0→1（41 点），
`stats[26]=闪电剩余冷却/35` 扫 0→1（11 层），其余 40 维 stats + 整个 board 逐位不动。

### 4.1 P0-3（带符号、带方向；tower 组）

| 臂 | 折点中位% | 折点最大% | `slope│cd=0` | `slope│cd≥0.6` | 符号 >0 | 方向 cd0>late | P0-3 | 差(cd0−late) | 90 币左/右斜率比 |
|---|---|---|---|---|---|---|---|---|---|
| `incumbent`（`valnet_A2`） | 1.9 | 3.0 | +0.04452 | +0.04483 | ✓ | **✗** | 不过线 | −0.0003 | 0.98–1.02 |
| **V₁** `terminal` | 2.9 | 3.8 | +0.03023 | +0.02867 | ✓ | ✓ | 过线 | +0.00156 | 0.99–1.01 |
| V₂ `l0.3` | 2.8 | 4.3 | +0.02878 | +0.02898 | ✓ | ✗ | 不过线 | −0.0002 | 1.00–1.03 |
| V₂ `l0.5` | 3.0 | 3.9 | +0.02618 | +0.02573 | ✓ | ✓ | **过线** | +0.00045 | 0.99–1.02 |
| V₂ `l0.7` | 3.5 | 4.6 | +0.02136 | +0.02051 | ✓ | ✓ | **过线** | +0.00085 | 0.99–1.02 |
| V₂ `l0.7_fromv1` | 2.4 | 4.2 | +0.02485 | +0.02467 | ✓ | ✓ | 过线 | +0.00018 | 0.99–1.02 |

判据（沿用 v1 口径）：P0-2 = 折点 ≥20%；P0-3 = `cd=0` 斜率为正 **且** `cd=0 > cd≥0.6`（两条都要）。

### 4.2 「90 币处有没有折点/台阶」——均值曲线分段斜率（103 局面，cd 不钉）

| 臂 | 0–45 币 | 45–90 币 | 90–180 币 | 180–300 币 | 90 币处斜率变化 | 0–45 vs 90–180 | 全曲线线性 R² | 每 100 币 = HP |
|---|---|---|---|---|---|---|---|---|
| `incumbent` | +0.04709 | +0.04668 | +0.04509 | +0.04289 | −3.4% | 1.044 | 0.99961 | +0.298 HP |
| **V₁** | +0.03181 | +0.03119 | +0.03067 | +0.02717 | −1.7% | 1.037 | 0.99892 | +0.199 HP |
| V₂ `l0.3` | +0.03222 | +0.03088 | +0.02842 | +0.02696 | **−8.0%** | 1.134 | 0.99875 | +0.190 HP |
| V₂ `l0.5` | +0.02864 | +0.02694 | +0.02624 | +0.02442 | −2.6% | 1.091 | 0.99938 | +0.173 HP |
| V₂ `l0.7` | +0.02355 | +0.02215 | +0.02177 | +0.01967 | −1.7% | 1.082 | 0.99903 | +0.142 HP |
| V₂ `l0.7_fromv1` | +0.02566 | +0.02575 | +0.02521 | +0.02413 | −2.1% | 1.018 | 0.99982 | +0.167 HP |

- 「90 币台阶」该有的样子：`45–90` 段斜率明显高于 `90–180` 段（≥20% 的数量级）。**没有任何一臂出现**，
  最"像折点"的 l0.3 也只有 −8.0%，且是**全程平滑下滑**（0→45 最陡，之后每段略缓；40 个 ΔV 里 0 个转负）。
- 逐局面斜率（每个局面自己 0→300 币的线性斜率）：正号比例
  `incumbent 90/103` → `V₁ 93/103` → `l0.3 95/103` → `l0.5/l0.7 96/103`；
  最小斜率从 V₁ 的 **−0.0404** 抬到 **−0.0182/−0.0203/−0.0156**，
  中位斜率则是 `V₁ +0.0265` → `l0.3 +0.0268` → `l0.5 +0.0238` → `l0.7 +0.0198`
  ⇒ **一致性略好、但幅度更小**（λ=0.3 的中位斜率基本没动）。

### 4.3 no_tower 组对照（与 v1 文档同口径，见 §6）

| 臂 | 折点中位% | `slope│cd=0` | 方向 cd0>late |
|---|---|---|---|
| `incumbent` | 4.3 | +0.03708 | ✗ |
| V₁ | 2.3 | +0.04204 | ✗ |
| V₂ `l0.3` | 2.9 | +0.03909 | ✓ |
| V₂ `l0.5` | 2.9 | +0.03784 | ✓ |
| V₂ `l0.7` | 3.4 | +0.03489 | ✓ |
| V₂ `l0.7_fromv1` | 5.4 | +0.03058 | ✗ |

（同一批模型在两组上的读数差别不小，所以**组别必须写清楚**——见 §6。）

## 5. 诚实结论

1. **V₂ 没有一个 λ 比 V₁ / 现役「明显更好」**：
   - **90 币折点：从无到无**（折点 2.8–3.5%，判据 ≥20%；90 币左右斜率比 0.99–1.03）。
   - **方向（cd=0 更值钱）**：V₁、`l0.5`、`l0.7`、`fromv1` 都"过线"，但差值只有
     **+0.0002 ~ +0.0016**（相对量 0.7%–5%），和 v1 里 `abs50`/`kgeo25` 那种"方向对、量级可忽略"同一性质；
     而且 **V₁ 本身就过线**（换 256 局重训的结果），`l0.3` 还退回了不过线 ⇒
     **这条"过线"不能归功于 bootstrap**。
   - **金币定价量级随 λ 单调下降**：每 100 币 +0.199 HP(V₁) → +0.190 → +0.173 → **+0.142 HP(l0.7)**，
     比现役 +0.298 HP 少一半以上 ⇒ bootstrap 把金币越抹越平，**方向是反的**。
2. 唯一可算"正面"的变化是**逐局面金币斜率的一致性**（正号 93→95–96/103、最负斜率 −0.040→−0.016），
   量级很小，且同样无法证明来自 bootstrap（V₁ 相对 incumbent 已经走了一大半）。
3. 机理上讲得通（§2.3）：**第一格的 V₁ 是 terminal 的克隆**，「用一个 terminal 克隆去 bootstrap」
   只能得到 terminal 的平滑版本，不能造出新信息；λ→1 时更是自蒸馏。
4. 按计划 §4：**TD bootstrap 第一格在离线层面就推不动**，**本轮收敛**；不迭代第三轮、不跑棋力 A/B。
   如果还要继续这条线，前提是先有一个**比 terminal 更有信息量的中间价值估计**（比如先用 n-step
   真实 HP 加权标签——v1 的 `kgeo*`/`abs*` 已经证明那批标签的 val MSE 能低到 0.009–0.035，
   但那也没推动金币定价），或者换机制（显式金币×冷却特征 / 分段价值头），而不是继续在这个不动点上迭代。

## 6. 附带发现：v1 文档的 P0-3 表其实是 `no_tower` 组（已修 bug）

- **bug**：`run_value_arms_probe.py` 旧版 `parse()` 用「**最后一次**出现的读数」当结果。而
  `probe_value_coin_curve.py` 的打印顺序是 `A 合成 → B no_tower → C tower → P0-3·C(tower) 曲面 →
  P0-3·B(no_tower) 曲面`，所以最后一次 = **no_tower（16 个只 advance_round 的局面）**，
  不是文档标题写的「103 个有塔局面」。
- **证据**（v1 的落盘日志 `match_results/value_arms_probe/terminal.log`）：
  - tower 节：`cd=0 的斜率 +0.021498`
  - no_tower 节：`cd=0 的斜率 +0.027648`
  - 而 `match_results/value_arms_probe/summary.json` 里 terminal 是 **+0.02765** ⇒ 存的是 no_tower。
  - `incumbent` 同理：v1 表里 4.3% / +0.03708 = 本次 no_tower 组读数（4.3% / +0.03708）。
- **影响**：v1 文档 §2 结论的方向（「没有任何一臂同时过 P0-2 与 P0-3」「abs 家族几乎不动」）在两组上
  都成立，但**具体数字属于 no_tower 组**，不能当作「有塔局面」的读数引用。
- **修复**：`run_value_arms_probe.py` 现在按 `P0-3·C/CB … · tower|no_tower` 切节解析，
  新增 `--group {tower,no_tower}`（**默认 tower**，即真正的判据口径），输出 `summary_<group>.json`，
  表里同时给「折点中位/最大」和「90 币左/右斜率比」，并保留两组的原始读数（JSON 的 `groups` 字段）。
  另外新增 `--out-dir`（换一批臂时不再覆盖 v1 的 `summary.json`）。

## 7. 复现（完整一条龙）

```bash
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
R=training_history/value_retrain_v2
# 1) 全量 cache（约 20 s，3.5 GB）
bash code/run_logged.sh value_retrain_v2_cache_all $PY -u \
  code/test_match/build_value_cache_from_npz.py --src training_history/collect_v2_s1 --out $R/cache_all --limit 0
# 2) V₁（terminal，3 epoch，约 2.5 min）
bash code/run_logged.sh value_retrain_v2_v1_terminal $PY -u code/my_ai/az_intent/train_value_net.py \
  --ckpt checkpoints/posnet_A_k5_m32.pt --cache $R/cache_all --epochs 3 --lr 3e-4 --val-games 20 \
  --freeze-bn --label-mode terminal --out $R/v1_terminal.pt --device cuda
# 3) bootstrap 标签（τ=16；三个 λ；同时造硬链接 cache 变体）
bash code/run_logged.sh value_retrain_v2_boot_targets $PY -u code/test_match/make_bootstrap_targets.py \
  --cache $R/cache_all --ckpt $R/v1_terminal.pt --tau 16 --lambdas 0.3,0.5,0.7
# 4) 训三个 V₂（约 7.5 min）
bash code/run_logged.sh value_retrain_v2_v2_boot3arms bash code/test_match/_train_value_boot_arms.sh
# 5) 探针（6 个 ckpt，tower 组，约 3.5 min）
bash code/run_logged.sh value_retrain_v2_probe6 $PY -u code/test_match/run_value_arms_probe.py \
  --ckpt checkpoints/posnet_A_k5_m32.pt $R/v1_terminal.pt $R/v2_boot_l0.3.pt $R/v2_boot_l0.5.pt \
         $R/v2_boot_l0.7.pt $R/v2_boot_l0.7_fromv1.pt \
  --names incumbent v1_terminal v2_boot_l0.3 v2_boot_l0.5 v2_boot_l0.7 v2_boot_l0.7_fromv1 \
  --group tower --out-dir match_results/value_retrain_v2_probe
# 6) （§9）V₃ 迭代退化验证：bootstrap 源换成 V₂ l0.7，v3_ 前缀不覆盖 V₂ 的标签
bash code/run_logged.sh value_retrain_v3_boot_targets $PY -u code/test_match/make_bootstrap_targets.py \
  --cache $R/cache_all --ckpt $R/v2_boot_l0.7.pt --tau 16 --lambdas 0.5,0.7 --out-prefix v3_
CACHE_TAG=v3 OUT_TAG=v3 LAMBDAS="0.5 0.7" \
  bash code/run_logged.sh value_retrain_v3_boot2arms bash code/test_match/_train_value_boot_arms.sh
bash code/run_logged.sh value_retrain_v3_probe $PY -u code/test_match/run_value_arms_probe.py \
  --ckpt checkpoints/posnet_A_k5_m32.pt $R/v1_terminal.pt $R/v2_boot_l0.3.pt $R/v2_boot_l0.5.pt \
         $R/v2_boot_l0.7.pt $R/v3_boot_l0.5.pt $R/v3_boot_l0.7.pt \
  --names incumbent v1_terminal v2_boot_l0.3 v2_boot_l0.5 v2_boot_l0.7 v3_boot_l0.5 v3_boot_l0.7 \
  --group tower --out-dir match_results/value_retrain_v3_probe
```

（`CACHE_TAG=… bash …` 这种前缀写法要在 **git-bash 里**跑；从 PowerShell 用 `bash -c '<整串>'`
传中文/多 token 会被吞掉，改成在 pwsh 里先 `$env:CACHE_TAG="v3"` 再直接调 `bash code/run_logged.sh …`。）

## 8. 这一步没做的事

- **不跑棋力 A/B**（计划 §4 明确：先看离线有没有真信号；结论是没有）。
- 没做 τ ∈ {8, 32}（计划说第一格有信号才补；无信号）。
- 没做第三轮迭代（`V₃` 用 `V₂` bootstrap）：第一格连方向都没改善，迭代没有起点。
- 没做「塔的账」专项探针（建塔高估/拆塔低估）：本格只跑了计划指定的金币曲线筛子；
  若要继续这条线，塔账探针是下一个更贴用户原始动机的筛子。

（注：§8 的「没做 V₃」已由 §9 追加验证补上。）

---

## 9. V₃ 迭代退化验证（2026-11-11 追加）

> 目的：按 §2.3/§5 的机理（「V 是 terminal 的克隆 ⇒ bootstrap = 平滑 / 信息损失」）**预判**金币斜率
> 再多迭代一轮会继续下降。跑一格坐实或推翻。
> 命令：`bash code/run_logged.sh value_retrain_v3_boot_targets|_v3_boot2arms|_v3_probe …`
> （`docs/experiment_log.md` 里对应 `value_retrain_v3_*` 三条）。

### 9.1 做法（与 V₂ 的唯一差别 = bootstrap 源换成 V₂ 的 ckpt）

```
V₃ = (1-λ)·terminal + λ·V₂(s_{t+16})，  λ ∈ {0.5, 0.7}，  V₂ = v2_boot_l0.7.pt（§3 里探针最好的那臂）
```

- `make_bootstrap_targets.py` 新增 `--out-prefix`：V₃ 的产物写成 `value_target_v3_boot_l0.5|0.7.npy`、
  cache 变体 `cache_all_v3_boot_l0.5|0.7/`、汇总 `bootstrap_summary_v3.json` ⇒ **V₂ 的
  `value_target_boot_l0.5|0.7.npy` 与 `cache_all_boot_l0.5|0.7/` 时间戳仍是 11-11 23:31，未被覆盖**
  （复现不受污染）。`_train_value_boot_arms.sh` 同步加 `CACHE_TAG` / `OUT_TAG` 两个环境变量。
- 训练其余全同 V₂：`checkpoints/posnet_A_k5_m32.pt` 起、3 epoch、`--lr 3e-4 --val-games 20 --freeze-bn`、backbone 可训。
- 标签校验（源网 = `v2_boot_l0.7`，含 `player[t]==player[t+16]` 100%、无 NaN）：

| 量 | 值 |
|---|---|
| `V₂(s_{t+τ})` 全帧输出 | mean −0.0077、std 0.3385、range [−1.541, +1.387] |
| `V₂(s_{t+τ}) − terminal` | MAE **0.3133**、corr **+0.6612**（V₁ 作源时是 MAE 0.3190、corr +0.6471 ⇒ **V₂ 与 V₁ 几乎是同一个函数**） |
| V₃ 标签 λ=0.5 | std **0.4051**、corr(terminal) **0.9477** |
| V₃ 标签 λ=0.7 | std **0.3715**、corr(terminal) **0.8732** |

### 9.2 训练结果

| 臂 | bootstrap 源 | val MSE | 常数基线 | 每 100 币 = HP（tower 单曲线拟合） |
|---|---|---|---|---|
| V₂ `l0.5`（§3） | V₁ | 0.05890 | 0.19473 | **+0.1732** |
| **V₃ `l0.5`** | V₂ l0.7 | 0.05858 | 0.19359 | **+0.1506** |
| V₂ `l0.7`（§3） | V₁ | 0.02809 | 0.16087 | **+0.1415** |
| **V₃ `l0.7`** | V₂ l0.7 | 0.02707 | 0.15877 | **+0.1329** |

（val MSE 又降了一点 —— 同一批「自蒸馏」假象：标签越像网自己的输出、MSE 越低。**不能用它说更好**。）

### 9.3 探针（tower 组 / 103 个有塔局面；`match_results/value_retrain_v3_probe/summary_tower.json`）

| 臂 | 折点中位% | 折点最大% | `slope│cd=0` | `slope│cd≥0.6` | 符号>0 | 方向 cd0>late | 差 | P0-3 | **每 100 币 HP** |
|---|---|---|---|---|---|---|---|---|---|
| `incumbent` | 1.9 | 3.0 | +0.04452 | +0.04483 | ✓ | ✗ | −0.0003 | 不过线 | +0.2981 |
| V₁ terminal | 2.9 | 3.8 | +0.03023 | +0.02867 | ✓ | ✓ | +0.00156 | 过线 | +0.1988 |
| V₂ `l0.3` | 2.8 | 4.3 | +0.02878 | +0.02898 | ✓ | ✗ | −0.0002 | 不过线 | +0.1896 |
| V₂ `l0.5` | 3.0 | 3.9 | +0.02618 | +0.02573 | ✓ | ✓ | +0.00045 | 过线 | +0.1732 |
| V₂ `l0.7` | 3.5 | 4.6 | +0.02136 | +0.02051 | ✓ | ✓ | +0.00085 | 过线 | +0.1415 |
| **V₃ `l0.5`** | 3.2 | **5.7** | +0.02242 | +0.02226 | ✓ | ✓ | +0.00016 | 过线 | **+0.1506** |
| **V₃ `l0.7`** | 2.9 | 3.8 | +0.01975 | +0.01956 | ✓ | ✓ | +0.00019 | 过线 | **+0.1329** |

均值曲线分段斜率（tower 组，只动 `stats[22]`）：

| 臂 | 0–45 币 | 45–90 | 90–180 | 180–300 | 90 币处斜率变化 | 逐局面斜率 中位 / 最负 / 正号 |
|---|---|---|---|---|---|---|
| V₁ | +0.03181 | +0.03119 | +0.03067 | +0.02717 | −1.7% | +0.0265 / −0.0404 / 93/103 |
| V₂ `l0.5` | +0.02864 | +0.02694 | +0.02624 | +0.02442 | −2.6% | +0.0238 / −0.0203 / 96/103 |
| **V₃ `l0.5`** | +0.02448 | +0.02389 | +0.02308 | +0.02110 | −3.4% | +0.0214 / −0.0157 / 97/103 |
| V₂ `l0.7` | +0.02355 | +0.02215 | +0.02177 | +0.01967 | −1.7% | +0.0198 / −0.0156 / 96/103 |
| **V₃ `l0.7`** | +0.02146 | +0.02095 | +0.01994 | +0.01900 | −4.7% | +0.0192 / −0.0151 / 97/103 |

### 9.4 诚实结论：**退化坐实**（继续往下掉，没有反弹、没有折点）

1. **金币定价继续下降**（每 100 币 = HP）：
   - λ=0.7 链：V₁ **+0.1988** → V₂ **+0.1415** → V₃ **+0.1329**（−28.8% 再 −6.1%）；
   - λ=0.5 链：V₁ **+0.1988** → V₂ **+0.1732** → V₃ **+0.1506**（−12.9% 再 −13.1%，**看不出收敛迹象**）。
   - 两条链的方向一致往下，且都远远低于现役 +0.2981 HP ⇒ **多轮迭代 = 一步一步把金币从价值里抹掉**，
     §2.3/§5 的「bootstrap = 平滑 / 信息损失」预判**实测坐实**。
   - 注意 λ=0.5 那格是「λ=0.5 混 V₂(l0.7)」的混 λ 链条，不是纯 λ=0.5 迭代；但它与纯 λ=0.7 链的相对
     步长（0.87/0.87 vs 0.71/0.94）都说明**不存在「迭代两轮才见效」**这种事。
2. **没有任何一臂长出 90 币折点**：V₃ `l0.5` 的折点最大 5.7% 是全链最高读数，但仍是判据（≥20%）的
   1/3.5，且 90 币左右斜率比 0.99–1.04（§4.1 同量级）⇒ 曲线依然是**一条近似直线**，只是越来越平。
3. **唯一持续变好的仍是「逐局面一致性」**：正号 93/103 → 96/103 → **97/103**，最负斜率 −0.0404 → −0.0203 →
   −0.0157/−0.0151。即模型对「金币有正价值」这件事更一致了，但**估的量越来越小**（中位 0.0265 → 0.0192）。
   这正好是「价值函数朝一个更平滑、更保守的不动点收敛」的样子 —— 对现金定价没有用。
4. **对本条线的定性**：TD bootstrap 在「V 本身只是 terminal 的克隆」的前提下，迭代方向是**收敛到更平滑的
   函数**，而不是「积累更远的视野」。**再迭代第 4 轮没有信息增益可言** ⇒ **TD bootstrap 这条线彻底收敛**
   （连同 §5 的第一格结论）。要动金币定价只能换机制（显式「金币×冷却」特征 / 分段价值头 / 把攒钱当独立
   决策变量），而不是继续迭代 bootstrap。
5. 仍然**没跑棋力 A/B**：离线连「金币更值钱」都没做到，反而每迭代一轮更平，A/B 没有可期的方向。
