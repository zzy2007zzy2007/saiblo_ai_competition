# E5a 判定 + E6 两臂（从零 + 探索奖励）×镜像 A/B

> 实测日期 **2026-11-23 ~ 11-24**（文件名沿用任务书的 `20261122`）。
> 代码：`code/my_ai/az_intent/ppo_v3_train.py`（工作区版本，含 M53 探索奖励；见 §5 的 sha256 说明）。
> 任务书要求的三件事：**① E5a 的 `explained_var`（critic 可不可用）② E5a vs E3 镜像 A/B
> ③ E6 两臂（从零，串行）**。

## 0. 这份文档回答什么

1. **`explained_var` 是多少、什么口径、n 多大**，以及按 `>0.3` 的判据 critic 算不算可用；
2. **E5a（`iter0040`）vs E3（`iter0150`）的镜像 A/B**：胜负 / 配对 / 分座位 / `Δhp±se` / 行为；
3. **E6 两臂的启动命令**（E6a 从零无探索、E6b 从零 + 计数式探索奖励）与 **β 的取法依据**
   （用实现里的实测标定表 + 1 iter 实测复核，不拍脑袋）；
4. 两臂训练曲线的关键读数（`explained_var` / `entropy` / 行为 / 闸门）。

---

## 1. 任务 A：`explained_var`（critic 可不可用）

### 1.1 结论先说

| 读法 | 数值 | 是否 > 0.3 |
|---|---|---|
| **末 iter（iter39，n=31,816）** | **0.2898** | ❌ 差 0.010（−3.4%） |
| 末 5 iter 均值 | 0.3089 | ✓（勉强） |
| **末 10 iter 均值** | **0.3169** | ✓（勉强） |
| iter26–39 均值 | 0.3143 | ✓ |
| 全 40 iter 最大值（iter22） | 0.3977 | ✓ |
| 首 iter（iter0） | 0.0027 | — |

⇒ **判定：critic 处于"边际可用"（borderline），不是一个干净的"过线 / 不过线"。**
- 按**最严也最常用的单点判据**（最后一个 iter）**没过线**：0.2898 < 0.30（差 0.0102）。
- 按**近 10 iter 均值**刚过线（0.317），且这不是"抖上去的"——曲线从 0.09 → 0.25 → 0.29 →
  0.31 是**单调爬升后进平台**（见 1.3 的分段均值），末段在 0.29–0.37 之间抖动。
- ⚠️ 同一天写的 `docs/e5a_critic_noq_20261122.md` §6.2 用"最后 10 iter 均值 0.3169"把判据
  记成了**"达成"**。本报告的分歧只在一处：**末 iter 是 0.2898，低于 0.3**。两份文档的数字**完全一致**，
  差别只是"用单点还是用均值判"。要拍板的话我建议按**"边际可用，别拿它当已经治好"**处理（见下）。
- 也就是说：**"用优势训值网"这条路没有被证伪，但 E5a 这 40 iter 还不够把 critic 喂饱**
  （E5a 只训了 40 iter / 1.27M 决策；E3 是 150 iter / 4.6M）。E6 两臂都是 120 iter，
  值网能拿到的更新次数是 E5a 的 3 倍，`explained_var` 还有上升空间 —— 这是把 E6 定成
  120 iter 而不是 40 iter 的直接理由之一。
- 反过来说：**把 `explained_var` 当"critic 合格证"用之前必须记住它是同一条 on-policy 曲线上的
  读数**——它衡量的是"当前 V 对**刚采出来的**那批状态的回报的解释力"，而不是"值网对任意状态
  都能用"。0.3 的门槛本身是用户定的经验值，本轮不做重新标定。
- **E5a 的另一个独立证据**（同一天另一条评测线）：把 E5a 当**搜索先验**部署
  （`az_bridge_ai_ppo_e5a.py` vs `az_bridge_ai_ppo_e3.py`，16 局）是 **6W-10L / Δhp −8.56 ± 3.49
  ⇒ 显著更差**（见 `training_history/_ab_selftest/e5a_ladder.log` 与 §2.2）。所以"critic 有没有
  训好"和"这个 ckpt 好不好用"是**两个问题**：即使 EV 过了 0.3，E5a 作为搜索先验也变差了。

### 1.2 口径（**日志里本来就有，不需要补算**）

字段名就是 **`explained_var`**（`train.jsonl` 每行一个，`code/my_ai/az_intent/ppo_v3.py:678`
的 `explained_var()`）：

```
explained_var = 1 − Var(R^λ − V) / Var(R^λ)          （float64，batch 级全样本，不按轨迹）
  V   = 本 iter **更新前**策略的 critic 输出 V(s_t)（`_values_of(cols)`，一次算全 buffer）
  R^λ = GAE(γ, λ) 目标 = A_t + V_t，A 由 δ_t = r_t + γV_{t+1} − V_t 累加（轨迹末尾 V_{t+1}=0）
  γ   = 0.98（本次训练口径）、λ = gae_lam = 1.0
  r_t = **环境奖励**（`--aux-lambda 0` ⇒ `r_eff = r_env`，Q 网奖励那一列 `q_center` 全 0）
```

三个容易读错的点，先钉死：

1. **它是"更新前"的读数**：V 用的是**这一 iter 的所有更新之前**的参数，R^λ 也是用这份 V 造的
   （λ=1 ⇒ `R^λ − V = A`，所以残差就是 advantage）。因此它**不是**"训练集上的拟合度"，
   而是"这份 V 对**刚采的 on-policy 数据**的解释力" ⇒ 天生偏保守，适合当"值网能不能用"的闸门。
2. **n = 该 iter 的全部决策数**（每 iter 32 局 ≈ 31.5–32.4k 决策）；末 iter n=31,816，
   40 iter 合计 **1,267,506 决策**。
3. **自洽性交叉校验**：`loss_v = 0.5 · MSE(V, R^λ)`（`ppo_v3.py:939`，跨 4 epoch 的所有 minibatch 均值），
   所以 `1 − 2·loss_v / Var(R^λ)` 应当 ≈ `explained_var`。末 iter 实测：
   `1 − 2×1.9523 / 2.3535² = 0.295` vs 日志 `0.2898` ⇒ **两个独立读数一致**
   ⇒ 0.29 这个数不是口径 bug，critic 确实只做到这个水平（也说明 critic 没有"背下本批数据"：
   4 个 epoch 之后 MSE 仍 ≈3.9，`var(R^λ)≈5.54`）。

### 1.3 曲线（每 iter 一点，`training_history/ppo_v3_e5a_critic_noq/train.jsonl`）

| iter 区间 | `explained_var` 均值 | 说明 |
|---|---|---|
| 0–4 | 0.0922 | 值网从零起步（`--resume` E3 但没有 V 头 ⇒ 新加的 `vsep` 头随机初始化） |
| 5–14 | 0.2534 | 第一波快速上升 |
| 15–24 | 0.2938 | 已到 0.29 附近 |
| 25–39 | 0.3143 | 进平台，末段 0.29–0.37 抖动 |

末 6 iter 逐点：`0.3318 / 0.3667 / 0.2329 / 0.3489 / 0.3061 / 0.2898`
⇒ **单点判据在平台区会随 iter 抖动 ±0.05，用单点判"过/不过"本身不稳**。
如果一定要给一个数，本报告给 **0.29–0.32**（末点 ~ 末 10 iter 均值），判定"**边际可用**"。

### 1.4 与 E3 的对照（为什么 E5a 的 `loss_v=1.95` 不能和 E3 比）

E3 是 `--critic none`（`aux_lambda=0.1`，Q 网奖励在线）⇒ **它根本没有 V，`explained_var` 恒为
`None`、`loss_v` 也恒为 `None`**。所以：

- "E5a 的 `loss_v` 1.95"**没有 E3 侧的对应量**，不能横向比；
- E3 的 advantage 是 `A = G`（折扣回报直接当优势，`b≡0`），E5a/E6 是 `A = G − V` + GAE
  ⇒ **同一批数据上 advantage 的方差会小很多**（`v_target_std ≈ 2.35` vs E3 的 `G_std≈2.3`，
  但减掉均值后 E5a 的 `adv_std` 仍被 batch 归一化，所以策略侧的梯度尺度没有被放大）。

---

## 2. 任务 B：E5a(`iter0040`) vs E3(`iter0150`) 镜像 A/B

命令（`code/test_match/eval_ppo_v3_vs_ppo.py`，进程内两臂、每 seed 两座位对称）：

```bash
bash code/run_logged.sh m53_e5a_vs_e3_ab \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/eval_ppo_v3_vs_ppo.py \
  --ckpt-a training_history/ppo_v3_e5a_critic_noq/iter0040.pt \
  --ckpt-b training_history/ppo_v3_e3_long/iter0150.pt \
  --games 16 --workers 8 --pos-a s1hp --pos-b s1hp --rng-mode actor \
  --json match_results/m53_e5a_vs_e3.json
```

日志：`training_history/runs/20261123_153918_m53_e5a_vs_e3_ab/output.log`
（32 局 / 209 s / `engine=cpp_native` / 终止 32/32 / **非法 0** / `p50 2.39 ms`、`p95 230.9 ms`）

### 2.1 读数

| 指标 | 值 | 读法 |
|---|---|---|
| **A（E5a）胜** | **17/32 = 53.1%**（Wilson 95%CI **36.4%–69.1%**） | CI 跨 50% ⇒ **没有可检出的强弱差** |
| Δhp(A−B) | **+2.59 ± 2.11 (se)**（t≈1.23） | 同上；方向偏 A，但不显著 |
| hp 均值 | A 9.8 / B 7.2 | 两边都只剩 10 HP 以内 ⇒ 见 2.3 |
| **配对（seed 级）** | A 两局全胜 **3** / 一胜一负 **11** / B 两局全胜 **2**（16 seed） | 11 个 seed 是 1-1 ⇒ 高度对称 |
| **分座位** | A 坐座位 0：**7/16 = 43.8%**（Δhp −0.62）；A 坐座位 1：**10/16 = 62.5%**（Δhp +5.81） | 不均衡是"A 坐 1 号位更顺"，不是整体强弱 |
| 先手侧（座位 0）总胜率 | 13/32 = **40.6%** | ⚠️ 见 2.3：这批局大量靠 512 回合截断判 |

行为（A = E5a / B = E3，各 15,792 次出招，`sample` 模式）：

| 类 | A（E5a） | B（E3） | 差 |
|---|---|---|---|
| 23 HOLD | **50.5%** | 47.7% | **+2.8 pp** |
| 0 BUILD_BASIC | 23.5% | 24.9% | −1.4 pp |
| 16 DOWNGRADE | 22.8% | 24.4% | −1.6 pp |
| 17 LIGHTNING | 2.6% | 2.5% | +0.1 pp |
| 升级（1/13 等） | 0.5%（13:0.3 + 1:0.2） | 0.3%（13:0.2 + 5:0.1） | 都在"几乎不升级" |

⇒ **E5a = E3 + 更多 HOLD（+2.8 pp）+ 更少的"建-拆"循环（建 −1.4 pp / 拆 −1.6 pp）**。
这与训练日志同向（末 iter `hold_pct`：E5a **53.07%** vs E3 **46.43%**；`build_per_game`
222.1 vs 243.2、`downgrade_per_game` 213.8 vs 236.6），即"关掉 Q 网奖励后策略明显更保守"。

### 2.2 与另一批（bridge 通路）的对照

同一对 ckpt 在本会话期间还有一批**独立**的 16 局 ladder（`match_via_sdk` + socket bridge，
tag `E5A_CRITIC_NOQ`，日志 `training_history/_ab_selftest/e5a_ladder.log`）：
**E3 10 : E5a 6**（16 局全 `verdict=engine`）。方向与本次相反，但两批的样本量都太小：

- 合并看：E5a 17+6=23 / 48 = **47.9%**（95%CI 大概 34–62%）⇒ **仍然是"打平"**；
- 两批的赛制不同（进程内配对 vs 两个进程走 bridge、不同 seed），**不能直接相加当同一个实验**，
  只能当"没有哪一批给出显著差"的旁证。

### 2.3 这批读数的**边界**（必须写清，否则会被误读）

1. **32 局 / 16 seed 的镜像只能检出不小于 ~±17 pp 的差**（Wilson 区间宽 33 pp）⇒
   53.1% 既不能证明 E5a 变强，也不能证明变弱。要判 ±5 pp 需要 ~400 局。
2. **胜负几乎全是 512 回合截断后的官方级联判**：`rounds 400–512`、`decisions 800–1024`、
   终局 HP 只有 9.8 / 7.2 ⇒ 两边都没有打到"基地 HP 归零"。所以 53.1% 和 Δhp +2.59 说的是
   **同一件事**（"512 回合时谁血多"），信息量比"真 KO"低。
   这也是为什么 `Δhp` 的 se（2.11）跟 Δhp 本身（2.59）一个量级 —— 不是算错，是真没差。
3. 两臂的 `pos` 口径未完全对齐（本命令只给了 `--pos-a/--pos-b s1hp`，而**拆塔/升级仍是
   `catalog`**，见日志 `down catalog, up catalog`）。这是脚本的既有默认（M27），
   E5a/E3 的**训练**用的也是同一套默认 ⇒ 与训练同口径，但"整臂 s1hp"的说法只对建塔+闪电成立。

---

## 3. 任务 C：E6 两臂（**串行**）

### 3.1 为什么要一个"串行驱动"

两臂各 ~5–7 h，**E6b 必须在 E6a 完全结束之后**才起（用户明确要求"绝对不要并行，小心内存"：
单臂自己就吃 ~2.6 GB 主进程 + ~4.9 GB worker + 656–1294 MB buffer，峰值 ~9 GB；8 GB 显存
只剩 7 GB 可用）。手动两次 `run_logged.sh` 需要一个整夜都在的终端 ⇒ 写了一个链式驱动：

- `code/run_e6_serial.sh`：门禁 → E6a → **再门禁** → E6b；任一臂失败就停（不会起下一臂）；
- `code/_e6_gate.py`：门禁本体（见下）；
- `code/_e6_start.sh`：极薄垫片（`Start-Process` 用 ASCII 路径起进程 + 钉住 `EXPLORE_BETA`）。

**门禁判据**（每次起臂前都跑，任一命中就**不启动**）：
1. `nvidia-smi --query-compute-apps` 里有别的进程占 >500 MiB（= 有人在同一张 GPU 上跑）；
2. 进程表里有别的 `ppo_v3_train` / `match_via_sdk` / `eval_ppo_v3` / `_tmp_ladder`
   / `ab_search_modes`（= 有人在同一批 CPU 上跑）；
3. 不管过不过，都把 `nvidia-smi` + python 进程数/总 RSS + 可用内存记进
   `training_history/e6_serial_driver.log`（= 用户要的"起之前看一眼显存"）。

实测：起 E6a 前门禁读到 `GPU 0 MiB / 计算进程 无 / python 3 个 88 MB / 可用 17.6 GB` ✓；
（反例也验到了：15:40 跑 `--gate-only` 时它正确地把**正在跑的镜像 A/B** 抓成冲突进程并
返回 1 —— 这个门禁不是摆设。）

### 3.2 E6a（先跑，从零、无探索）

```bash
bash code/run_logged.sh e6a_scratch_noexplore \
  env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 120 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
  --ckpt-every 10 --seed 0 --device cuda \
  --out-dir training_history/ppo_v3_e6a_scratch_noexplore
```

（**没有 `--resume`** = 从零；`arch=small` 从零会被强制 `train_scope=full`，
所以这臂训的是**整网 93,953 参数**（含 `vsep` 的 31,457 参数 critic），不是 E5a 的 `head` 口径。）

### 3.2b 第一次启动崩了（**和第 2 次启动同一条坑**，已修，不是"训练不稳定"）

```
RuntimeError: 建塔 s1hp 单次耗时 500 ms > 500 ms ⇒ 几乎肯定是引擎选错（应为 C++ facade）
             或 s1hp 视界太大（当前 S1HP_H=32）。实测参考：facade H=32 = 107/67 ms。
```

- 时间：**15:48:25 起，15:52:13 死（227 s）**，死在 **iter1 的采集**里（iter0 已完整跑完：
  16,136 决策 / `hold_pct` 35.1% / `entropy` 0.798 / 6 项闸门 PASS）；
- 位置：`code/my_ai/az_intent/ppo_v3_pos.py:568` 的 `_check_slow`，阈值默认 **500 ms**，
  用途是"防引擎选错"（官方 Python 引擎这里是 **3812 ms**，C++ facade 是 107/67 ms）。
  这是**单次抖动** ⇒ 阈值把正常 107 ms 的 s1hp 计算误判成"引擎选错"；
- **同一个坑 E5a 踩过一次**（`docs/e5a_critic_noq_20261122.md` §6.0，同样是 iter1、同样 5xx ms），
  当时的处置就是把阈值提到 1500 ms，之后 40/40 iter 一次跑完。⇒ 本次照抄：
  **`AZAI_PPO_V3_POS_MAX_MS=1500`**（仍是 Python 引擎的 1/2.5 ⇒ 看门狗的用途不变）；
- 证据留档：`training_history/ppo_v3_e6a_scratch_noexplore_crash1/train.jsonl`（iter0 一行，
  与第 2 次启动的 iter0 读数逐字段相同 ⇒ 可用来验"崩溃不是数据/代码问题"）；
- 第 2 次启动：**15:54:13**（`training_history/runs/20261123_155413_e6a_scratch_noexplore/`）。
- ⚠️ 顺带一条给后来者：这个驱动**在失败时不会自动重试**（只在 E6a 成功后起 E6b），
  但它会把已有的 `*.pt` 列进驱动日志 ⇒ 崩在中途时用 `--resume <最后一个 iter*.pt>` 续训。

### 3.3 E6b（等 E6a 结束，同 E6a + 探索奖励）：β = **0.0019** 的依据

```bash
bash code/run_logged.sh e6b_scratch_explore \
  env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 120 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
  --ckpt-every 10 --seed 0 --device cuda \
  --explore-beta 0.0019 --explore-f inv --explore-eps 0.2 --explore-scope all \
  --out-dir training_history/ppo_v3_e6b_scratch_explore
```

**取法（两步，都不是拍脑袋）**

1. **先查实现里的实测标定表**（`docs/e5a_critic_noq_20261122.md` §3.3，同一份真实 buffer、
   同一套 `f(x)=1/(x+ε)`）：`scope=all, ε=0.2` 时 `ratio@β=1 = 2286.5%`
   ⇒ 2% 目标对应 **β ≈ 0.0010**（表里写的是 `β@2% = 0.0009`，同一量级）。
2. **再用 1 iter 实测复核**（用户要求"先用 1 iter 实测再定"）—— 因为 E6b 是**从零**起，
   它的 iter1 类分布/局长与 E5a 的 buffer 不同（实测 16,136 决策 vs 8,014、HOLD 占比 35% vs 23%），
   所以不能直接抄表：

   ```bash
   bash code/run_logged.sh e6b_beta_probe ... --iters 1 --games-per-iter 32 --workers 8 \
       --explore-beta 0.02 --explore-eps 0.2 --explore-scope all \
       --out-dir training_history/ppo_v3_e6b_beta_probe
   ```

   实测（`training_history/ppo_v3_e6b_beta_probe/train.jsonl`）：

   | 量 | 值 |
   |---|---|
   | `explore_aux_abs_sum` = Σ\|r_aux\| | 951.52 HP |
   | `explore_r_true_abs_sum` = Σ\|r_true\| | 4,550.0 HP |
   | **`explore_over_r`（β=0.02）** | **20.91%** |
   | r_aux 逐 step：mean / \|mean\| / std / max / min | −0.0589 / 0.0590 / 0.0030 / +0.0342 / −0.0898 HP |
   | 最稀有 3 类（N=0 ⇒ f=5.0） | 2:UP_HEAVY_PLUS / 3:UP_ICE / 4:UP_BEWITCH |
   | 最常见 3 类 | 23:HOLD N=5659 f=0.00018 / 16:DOWNGRADE N=4847 / 0:BUILD_BASIC N=4690 |

   `r_aux ∝ β` **严格线性**（`r_aux = β·[f(N_i) − mean f]`，没有 clip/饱和）
   ⇒ 反推：`β@2% = 0.02 × 0.02 / 0.20912 = 0.00191`，取 **β = 0.0019**
   （预期 iter1 的 `Σ|r_aux|/Σ|r_true| = 1.99%`）。
3. **自退火与稳态**：`f` 随累计计数下降，`ratio` 会从 iter1 的 ~2.0% 降到 iter10 左右的
   **~1.8%** 后趋于平台（§3.5 实测 2286%→2014%→2011%，即 −12%）。
   ⇒ 整段训练的探索强度落在 **1.8%–2.0%**，没到 5% 的护栏线（用户定的 `>5% 偏大`）。
4. **为什么不用 β=0.02**：实测 20.91%，是目标的 10 倍，护栏直接告警；它只配当标定用的**探针**。

### 3.4 进度

| 时间 | 事件 |
|---|---|
| 15:40:30 | `--gate-only` 自检：正确地把**正在跑的镜像 A/B** 抓成冲突进程（rc=1）⇒ 门禁有效 |
| 15:48:23 | 门禁 ✓（GPU 0 MiB / 无冲突进程 / 可用 17.6 GB）→ **E6a 第 1 次启动** |
| 15:52:13 | ❌ E6a 第 1 次死（rc=1，227 s）：`建塔 s1hp 500 ms > 500 ms`（见 §3.2b）⇒ 驱动**没起 E6b** |
| 15:54:02 | 门禁 ✓（可用 18.2 GB）→ **E6a 第 2 次启动**（带 `AZAI_PPO_V3_POS_MAX_MS=1500`） |
| （见 §4） | E6a 逐步读数 |
| — | E6b 在 E6a 退出后由同一驱动自动起（rc=0 且 `iter0120.pt` 存在才起） |

驱动日志：`training_history/e6_serial_driver.log`；每臂的 `output.log` 在
`training_history/runs/<时间戳>_e6{a,b}_*/output.log`。

---

## 4. 训练曲线关键读数

### 4.1 E6a（从零，无探索）——**写文档时的前 5 个 iter**（后续由驱动继续写 `train.jsonl`）

| iter | 决策 | wall/iter | `explained_var` | `hold_pct` | `entropy` | 建塔/局 | 拆塔/局 | 闪电/局 | 闸门 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 16,136 | 134 s | **−0.0065** | 35.1% | 0.798 | 147 | 151 | **0** | 6/6 PASS |
| 1 | 16,204 | 121 s | 0.0136 | 36.1% | 0.818 | 146 | 149 | 1 | 6/6 PASS |
| 2 | 16,256 | 120 s | 0.0163 | 31.8% | 0.820 | 155 | 161 | 2 | 6/6 PASS |
| 3 | 16,814 | 130 s | 0.0437 | 30.1% | 0.844 | — | — | 3 | 6/6 PASS |
| 4 | 17,606 | 143 s | 0.0613 | 31.9% | 0.847 | — | — | 4 | 6/6 PASS |

读法（四条现在就能说的）：

1. **崩溃可复现性**：第 1 次启动（崩在 iter1）与第 2 次启动的 **iter0 逐字段相同**
   （16,136 决策 / `ev=−0.0065` / `hold 35.1%` / `build 147`）⇒ 采集是**确定性**的，
   §3.2b 那次崩溃是**环境抖动**，不是数据/代码问题。
2. **`explained_var` 在前 5 iter 从 −0.007 单调爬到 0.061**（值网从随机初始化起步）。
   对照 E5a 是"0.0093 → 0.0365 → 0.0972"（前 3 iter）⇒ **从零这臂的 critic 起步更慢**
   （换了整网 + 从零的策略在变），但方向一致。要到 0.3 很可能比 E5a 的 40 iter 更久，
   这是"120 iter 够不够"的唯一悬念。
3. **从零 vs E3 的差距主要在"没学会用闪电和升级"**：E6a 前 5 iter `闪电/局 = 0,1,2,3,4`
   （**在涨**，因为罕见类的先验概率在升），而 E3 末 iter 是 **24.0/局**、E5a 是 **26.1/局**；
   `hold_pct` 30–36% vs E3 的 46.4%。⇒ 从零的 120 iter 必须自己**重新发现**"用闪电换血"，
   这正是 E6b（计数式探索奖励）要检验的假设：**闪电类在可用集里只占 2.6%**
   （`light_avail_pct`），计数式奖励会把它的 `f(N)` 一直保持很高（`N` 永远小）⇒
   **预测 E6b 的闪电使用率会明显高于 E6a**。这是本轮唯一一个**事前写下**的预测，读结果先看它。
4. **速度**：前 5 iter 平均 **130 s/iter**，但**在变慢**（120 → 143 s，因为决策数从 16.1k 涨到
   17.6k：策略学会打长局后会到 ~30k/iter，E3/E5a 是 210–220 s/iter）⇒ 120 iter 的估计
   **5–7 h**（不是 7.4 h 的线性外推，也不是 4 h 的乐观值）；串行两臂合计 **10–14 h**。

### 4.2 内存 / 显存（用户要求：启动前后各看一次）

| 时点 | 读数 |
|---|---|
| E6a 启动前（15:54:02） | GPU **0 MiB / 8151 MiB**、`utilization 0%`；python 3 个 / 总 RSS 90 MB；可用内存 **18.2 GB** |
| E6a iter0 峰值 | 主进程 `rss_peak` **3,235 MB**、worker 合计 **5,022 MB**、`rss_total_peak` **7,415 MB**；buffer **656 MB**；`cuda_reserved` **103 MB**；`mem_avail_min` **12,621 MB** |
| 对比 E5a iter39 | `rss_total_peak` 4,437 MB、buffer 1,294 MB ⇒ **从零这臂当前更省**（局更短 ⇒ 决策更少） |

⇒ **一臂 7.4 GB 峰值 / 31.2 GB**、显存只用 103 MB（critic 31k 参数太小）⇒ 串行是完全够的；
但**两臂并行会把 CPU 的 16 核拆成两半**（每臂 8 个 worker + 主进程），局时翻倍 ⇒ 这也是
用户要求串行的另一半理由（不只是内存）。

### 4.3 E6b

（等 E6a 结束才起；读数见 `training_history/ppo_v3_e6b_scratch_explore/train.jsonl`）

---

## 5. 复现信息

| 项 | 值 |
|---|---|
| 镜像 A/B 的 commit | `95642bd`（dirty 5 个已跟踪文件） |
| β 标定探针的 commit | `95642bd`（dirty 9） |
| E6a 的 commit | **`9c17cfc`**（`feat(M53): 计数式探索奖励…`，dirty 4） |
| `code/my_ai/az_intent/ppo_v3_train.py` sha256 | `6F558341CBBAA2C0419172D9C10C8E5A831D24E1612913F7160507D0C15191C3`（= 提交版，工作区无改动） |
| `code/my_ai/az_intent/ppo_v3.py` sha256 | `22E75FCE24CC06B4156EF5DD87DDDEAE36BB03F329E766B7BA24E3A1E56CF096` |
| 硬件 | RTX 5060 Laptop **8 GB**（训练只用 ~103 MB）+ 16 核 CPU + 31.2 GB RAM |
| 驱动 | `code/run_e6_serial.sh` + `code/_e6_gate.py` + `code/_e6_start.sh`；驱动日志 `training_history/e6_serial_driver.log`，stdout/stderr `training_history/e6_driver_{stdout,stderr}.log` |
| 崩溃留档 | `training_history/ppo_v3_e6a_scratch_noexplore_crash1/train.jsonl`（iter0 一行） |
| 实验记录 | `docs/experiment_log.md` 的三条（`m53_e5a_vs_e3_ab` / `e6b_beta_probe` / `e6a_scratch_noexplore`） |
