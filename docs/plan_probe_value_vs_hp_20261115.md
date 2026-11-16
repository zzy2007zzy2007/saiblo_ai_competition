# 计划 + 预注册判据：HP 口径 vs 值网口径（V(叶子)）的一致性探针

- 时间：2026-11-16
- 上游：`docs/plan_posnet_retrain_20261115.md` §3.1/§3.2/§4（§4 的 L1 已写「实测 HP 比 V(叶子) 更便宜且不引入值网偏差」
  ——**但那条读数是纯成本/直觉论证，V 口径从未实测**）、`docs/rng_reseed_allcells_20261115.md`、
  `docs/tower_placement_signal_20261115.md`
- 产物：`code/test_match/probe_value_vs_hp.py`（新脚本，**复用** `probe_rng_reseed.py` 的
  `Replayer / rng_engine.enable() / legal_cells / rollout / derive_rng_state`）、
  读数文档 `docs/value_vs_hp_agreement_20261115.md`、原始日志 `match_results/value_vs_hp_20261115/`（gitignore）
- 性质：**纯只读**（不训练、不改 `code/my_ai/`、不改引擎、不新建 pyd、**单进程**）

---

## 0. 为什么现在必须测

位置标签有两个候选：

| 候选 | 单位 | K=32 时每格 SE | 该类效应量 | 问题 |
|---|---|---|---|---|
| **HP@H**（`hp_us − hp_opp`） | 整数 HP | **≈0.44 HP** | 建塔 **0.54 HP**（top2−bot2） | 分辨率**贴着极限**（SE/效应 ≈ 0.8） |
| **V(叶子)@H**（值网输出 ×20） | 连续（tanh，无量纲→×20≈HP） | ❓ | ❓ | 有**位置相关偏差**的可能 |

上一轮**全部**读数都是 HP 口径；V 口径一次都没测过。若 V 能在**同一批决策点/格/流/视界**上
与 HP 高度一致（且偏差只是公共偏移），那 V 就是**更低方差的标签**（连续 + 确定性 + 无整数粒度），
这直接决定 `plan_posnet_retrain_20261115.md` §4 的 L1 该写哪个。

**值网口径提醒**：值网输出 = `tanh(raw)`，而训练目标 = `clip((hp_us−hp_opp)/20, ±1)`
（`code/my_ai/az_intent/mcts.py:46`：`HP_SCALE = 20`）⇒ **V × 20 = HP 预期**。

---

## 1. 规格

| 项 | 值 |
|---|---|
| 决策点 | 沿用上一轮**同 4 个**（`DPS`，round 155/202/244/280，p0/p1 交替，`dp_id` 逐字一致） |
| 建塔(0) 的格 | **全合法格**（32~33，= `HIGHLAND_CELLS[player]` 去掉已有塔） |
| 闪电(17) 的格 | **抽 24 格**：posnet 分数 top-8 + 均匀抽样 16（主口径，按任务书）；另跑一次 `--light-n all`（271）做稳健性 |
| 流 | **K=32**，paired CRN（同一个 `k` 的所有格 + HOLD 基线共用一条流，`derive_rng_state(dp_id, k)`） |
| 视界 | **H=16 / H=32 / 终局**（同一条 rollout 的副产品） |
| 落子后 | 双方 HOLD（`quiet_value` 口径，逐字复用 `rollout`） |
| **新增** | 在记录 `hp[h]` 的**同一时刻**取 `V(s_H)`：`FeatureExtractor.encode_observation(s_H, player, 0⁹⁶)` → `value_state` → `tanh`；`player` = **决策点玩家**（与 `hp_us−hp_opp` 同一视角）。另有 `k<8` 的流额外记 1−player 视角，用于检验值网的玩家视角反对称性 |
| 值网 | `checkpoints/posnet_A_k5_m32.pt` 的 `value_state`（照 `az_selfplay.load_three_models`；`probe_rng_reseed.load_models` 已经加载好 `value_model`） |

**成本估计**：每 (格,流,视界) 多 encode 0.33 ms + forward 2.66 ms。
建塔 4×33×32×3 ≈ 12672 条、闪电 4×24×32×3 ≈ 9216 条 ⇒ 约 **+70 s** 前向；rollout 本身 ~110 s。
单进程全量 **≈3~5 分钟**。

### 1.5 并行（**任务进行中用户追加的要求，写进骨架给后面的采集复用**）

采集是小时级的，所以这个探针的第二个交付物是**并行骨架**：

* **粒度** `(dp_id, cls, cell, k)`（`cls<0` = HOLD 基线），丢进 `mp.Pool.imap_unordered`，结果按 key 收集（顺序无关）。
  `rng_state` 由 `(dp_id, k)` 确定性派生 ⇒ **串行与并行逐位等价**，必须用一次**全量**对拍证明（不是抽样）；
* **workers = 8**（仓库纪律：总进程数 ≤16；单 worker `torch.set_num_threads(1)`）；
* **每个 worker 进程内部**：① `rng_engine.enable()` 必须**早于第一次 `GameStateFacade.initial()`**
  （Windows 是 spawn，父进程的 `sys.path` 改动不会继承）② `rng_engine.available(sim)` 断言（拿不到就报错，
  绝不静默退回现役 pyd）③ 值网只加载一次复用；
* **不跨进程传引擎/pybind 对象**：只传 ckpt 路径 + dp 描述 + cell + k，worker 内部自己 replay（每 worker 每 dp 一次）；
* 交付 **加速比实测**（小/中/全量）+ **资源占用说明**（进程数 / RSS / CPU 核 / 是否用显存）。

---

## 2. 必须输出的读数（分析口径，先写死）

记号：`ΔHP(c,H,k) = HP(c,H,k) − HP(HOLD,H,k)`、`ΔV(c,H,k) = [V(s_H(c,k)) − V(s_H(HOLD,k))] × 20`
（同一条流 k 上相减，CRN 配对；×20 把 V 换回 HP 量纲）。

- **读数 1｜同一 (dp, 格) 的跨流相关**：固定 (dp, 类, 格, H)，在 K=32 条流上算
  `Pearson(V(s_H), HP@H)` 与 `Spearman`；每格一个 ⇒ 报告**逐格中位数** + 正比例。
  另外给 `ΔV vs ΔHP` 版本（把共用的 HOLD 常数吸收掉后的版本）。
- **读数 2｜决策点内跨格排序一致**：`mean_k ΔV` vs `mean_k ΔHP` 的 Spearman（每 (dp,类,H) 一个），
  按视界汇总（中位/均值/≥0.7 比例）。
- **读数 3｜标定斜率**：逐 (dp,类,H) 的 OLS `ΔV×20 = a + b·ΔHP`，报告 `a / b / R²`（另给 pooled 版）。
  `b ≪ 1` ⇒ 值网对 16/32 回合叶子**过冲/回归均值**；`a ≈ 0` ⇒ 无系统偏移。
- **读数 4｜位置相关偏差（关键）**：残差 `e = ΔV×20 − (a + b·ΔHP)`，逐格取均值 `r_c`，再对**格子的几何属性**
  回归：`d_own`（hex 距离到己方基地）、`d_opp`（到敌方基地）、`d_mid`（到中部蚁道 = `x==9` 的 PATH 格）。
  逐 (dp,类,H) 给 Spearman，并给 pooled 多元 OLS（系数、t、R²）与**逐 dp 符号一致性**。
- **读数 5｜winner's curse 对照（最终裁决）**：**用 HP 当统一裁判**。split-half：前 16 条流选 top-1 格
  （分别用 `ΔV` 与 `ΔHP` 选），在**后 16 条流**上评 `ΔHP`（相对格均值）。给 `gain_V` vs `gain_HP`、
  差值、逐 dp 符号；再补 50 次随机 16/16 划分的均值±SE（paired）。
  - **非预注册的两个附加臂/子读数**（在**只跑过 K=4 冒烟、尚未看到任何全量 V 读数**时加的，登记于此）：
    ①「混合」臂 `0.5·z(ΔV)+0.5·z(ΔHP)`（让「混合」这个建议也接受同一裁判）；
    ②**外样本排序迁移** `ρ(前一半的分数, 后一半的 ΔHP)`——位置标签最终是拿来学排序的，
      这条比 top-1 更贴近真实用法。三者仍用同一裁判（HP），不改变预注册判据本身。
- **读数 6｜附**：①`|V| ≥ 0.99` 的饱和比例（H=16/32 各一份）；②`V×20` 与 `HP` 的均值/标准差对照
  （是否同尺度）；③**跨流 σ 对照** `std_k(ΔV×20)` vs `std_k(ΔHP)` ⇒ 同一 K 下 SE 谁小（=「V 是不是降噪器」）。

---

## 3. 预注册判据（**在看到任何 V 读数之前写死**）

| 组合 | 判定 |
|---|---|
| 读数1 跨流相关**显著正** + 读数2 ρ **高**（中位 ≥ 0.7）+ 读数4 残差**与位置无关** + 读数5 `gain_V ≥ gain_HP` | **V 是更好的标签**（更低方差、无位置偏差） |
| 读数4 残差与位置**显著相关** | **V 有位置相关偏差**，即便排序一致也要谨慎 ⇒ 用 HP 或两者混合 |
| 读数1 跨流相关 **≈0** | 值网对这 16/32 回合的叶子**没有分辨力** ⇒ 标签只能用 HP |

补充阈值（避免事后挪门槛）：读数1 中位 Pearson ≥ 0.5 记为「显著正」（K=32 时 ρ 的 SE≈0.18，0.5 ≈ 2.8σ）；
读数2 中位 ρ ≥ 0.7 记为「高」；读数4 判「显著」需 **|ρ| ≥ 0.35 且 4/4 dp 同号**（n=32 时 ρ 的 SE≈0.18 ⇒ 0.35≈2σ，
再叠 4/4 同号 p≤1/8）；读数5 判「V ≥ HP」需 `gain_V − gain_HP ≥ 0` 且逐 dp 不出现系统性反向（≥3/4 同号）。

⚠️ 两个**必须写进结论的坑**（预先声明，防止把平凡事实当发现）：
1. **`stats` 里直接含 `hp_own/50`、`hp_enemy/50`**（`Ant-Game/SDK/utils/features.py:229-230`）⇒
   值网可以「读」出当前 HP 差 ⇒ **读数 1 的高相关有一部分是平凡的**，它只证明「V 没瞎」，
   不证明「V 有超出 HP 的信息」。真正决定标签选择的是读数 3/4/5。
2. **V 是 s_H 的函数，HP@H 也是 s_H 的函数** ⇒ 「跨流相关」量的是「同一个状态的两个读数有多一致」，
   不是「谁更能预测未来」。V 的优势只能来自**方差更小**（读数 6③）而不是来自「看得更远」。

---

## 4. 硬边界

1. 重掷**只能**用于标定/采集标签，**绝不能**进搜索 rollout（`docs/engine_rng_survey.md:441`）；
2. **纯只读**：不改 `code/my_ai/`、不改引擎源码、不新建 pyd（复用 `code/cpp_engine/rng_build/native_game.pyd`）；
3. 本探针**单进程**（≈1 核）；
4. `probe_rng_reseed.rollout` 只加了一个**默认关闭**的 `value_hooks` 参数（默认 None ⇒ 上一轮所有脚本逐位不变）。
