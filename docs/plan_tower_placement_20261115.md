# 计划：建塔位置到底有没有价值 —— 击杀归因 / 多塔布局 / 边际价值 × 塔数 / 按流 SE

- 时间：2026-11-16
- 性质：**纯只读探针**（不改 `code/my_ai/`、不改引擎、不新建 pyd、不动搜索；单进程）
- 上游：`docs/rng_reseed_allcells_20261115.md`（上一轮全格穷举：单塔终局 `mean_cell = −0.18 HP`、
  split-half ρ=0.12、外样本 top-1 −0.16 HP、spread 2.12 < 零点 2.74 ⇒ "没信号"）
- 待验证的核心怀疑：**单座 Basic 塔的输出太小，根本杀不死蚂蚁** ⇒ 位置差异无从体现。
  Basic：`damage=5 / spd=2 / range=1`（`Ant-Game/game/src/building.cpp:137-141`）；工人蚁 20/25 HP
  （`ant.cpp:8,13`）⇒ 一只工蚁要**命中 4~5 次 = 8~10 回合**待在同一格邻位；
  而到达固定 `hp -= 1`（`game.cpp:1700-1711`），**不看剩余血** ⇒ 只有"击杀"才能省血。
- 交付：`code/test_match/probe_tower_placement.py` + `docs/tower_placement_signal_20261115.md`

## 0. 先做的两条事实核查（已跑，影响设计）

1. **一回合多 BUILD op 引擎接受**：dp0（`s9000543r155p0`，己方 0 塔、122 金币）三个 BUILD op
   一次 `apply_operation_list` 全部生效（塔数 3→6、金币 122→32）；成本 = `c(n)+c(n+1)+c(n+2)`
   = 15+30+45 = **90**（`coin.cpp:11-19` 的 `tower_build_cost_for_count`，引擎**逐 op 重算**当前塔数）。
   ⇒ 任务书里"若引擎拒绝多 op 就退回连续 3 回合"的退路**不需要**，多 op bundle 可用。
2. **真正卡住 3 塔的是金币，不是引擎**：4 个决策点里只有 dp0 是 0 塔（3 塔成本 90 ≤ 122）；
   其余 3 个 dp 都是 **1 塔 90/95 金币**，3 塔要 30+45+90 = **165** ⇒ 只够 **2 塔（75）**。
   ⇒ D2 主口径改为 **2 塔 bundle（4 个 dp 全覆盖）**，并在 dp0 额外做 **3 塔 bundle** 作为剂量对照。
3. **塔数 ≥5 的状态在 192 局里不存在**（110 局 ≥330 回合的扫描：己方塔数分布 0:2722 / 1:15762 /
   2:25361 / 3:15460 / 4:721，**没有 5+**），且 4 塔时再建要 135 金币、7 塔要 810 金币
   （成本 = `15·3^(n/2)·(n 奇 ? 2 : 1)`）⇒ 任务书要求的「7+ 桶」**物理上不可达**。
   D3 因此改成 **按 n=0/1/2/3 逐档（每档 3 个 dp）**，再把 n=0~2 合成「0–2 桶」、n=3 作「3–6 桶」、
   「7+ 桶」如实报"0 个状态"。
4. 塔**同时是障碍物**（`ant_can_walk_to` 要求 `map.map[x][y].player == -1`）⇒ 除击杀外还有"改道/堵路"
   通道 ⇒ D1 的击杀差与 Δhp 的**回归斜率**必须同时报（若斜率≈1 ⇒ 击杀是唯一通道）。

## 1. 复用（不重造）

| 来源 | 复用什么 |
|---|---|
| `probe_rng_reseed.py` | `bootstrap_rng`（`rng_engine.enable()`）/ `Replayer` / `legal_cells` / `derive_rng_state` / `load_models` / `rollout`（当自检基准）/ `hp_diff` / `_op` / 常量 `HKEYS/HORIZONS/MAX_ROUNDS/CLASS_BUILD/OP_BUILD` |
| `probe_rng_reseed_allcells.py` | `DPS`（上一轮同 4 个决策点，`dp_id` 逐字一致） |
| `az_selfplay.py` | `_ant_kill_snapshot` / `_kills_from_snapshot`（**只读调用**，击杀口径逐字一致） |

唯一需要在本脚本内重写的循环体是"多 op + 逐回合击杀累计"的 rollout：原 `rollout()` 只返回终点、
不暴露中间态，无法挂击杀统计。**用 `--selfcheck` 逐位对拍**（同一格/同一流/同一 op ⟹ H=16/32/64/终局
HP 与 `rollout()` 完全相同）证明二者口径一致。

## 2. 四个读数

### D1 击杀归因（4 dp × 33 格 × K=32，报 K=16 子集）

- 每条 rollout 逐回合（`advance_round` 一次）用 `_ant_kill_snapshot` → `_kills_from_snapshot` 累计
  **对敌方**（victim = 1−player）击杀；窗口两个：前 32 回合 / 全程。
- `击杀差(cell,k) = kills_build(cell,k) − kills_hold(k)`（同一条流 ⇒ CRN）。
- 输出：每格击杀差的中位/均值；**击杀差 = 0 的格占比**；**≥1 杀的格占比**；raw 击杀均值（build vs hold）；
  以及 `Δhp_T` 对 `击杀差` 的跨格回归斜率（检验"击杀是唯一通道"）。
- 判据：若 ≥90% 的格是 0 杀 ⇒ 单塔惰性坐实。

### D2 多塔布局对照（split-half，主口径 2 塔；dp0 额外 3 塔）

- 每 dp：用**前半流**（k<K/2）的单塔 `E[Δ]` 排序选 2 格（`top2`）/ 最差 2 格（`bot2`），
  用**后半流**评估；`hold` 共用。臂：`top2_T`/`bot2_T`（按终局排序）、`top2_16`/`bot2_16`
  （按 H=16 排序 —— H=16 是上一轮唯一有可复现信号的口径）、`clus2`（top1 + 棋盘hex最近的合法邻居，
  探"覆盖叠加 ⇒ 过阈值"机制）。dp0 另加 `top3_T`/`bot3_T`（3 op bundle，剂量对照）。
- 评估：Δ(arm,k) = hp(arm,k) − hp(hold,k)，**top − bot 逐流配对**（hold 项抵消），
  95% CI 用 t(df=评估流数−1)；主口径终局，副口径 H=32/16/64。
- 判据：`E[Δ_top] − E[Δ_bot]` 显著 > 0 ⇒ 位置价值在多塔语境下真实存在。
- K=128（选 64 / 评 64）保证 CI 不至于宽到无法判定；同时报任务书字面的 K=16（选 8 / 评 8）子集。

### D3 单塔边际价值 × 已有塔数（n=0/1/2/3 各 3 dp × 全格 × K=16，报 K=8 子集）

- 从 192 局 replay 扫候选（`remain ≥ 90`、`coins ≥ build_cost(n)`、建塔合法格 ≥ 20），每档取 3 个
  不同局面的 dp。每 dp 全格 × K=16 终局。
- 每档输出：`σ_within` / `σ_between` / `σ_b_corr` / spread / 零点 / split-half ρ / **外样本 top-1 增益**
  （前半流挑 argmax，后半流上减格均值）。
- 判据：若这些量随 n 单调上升 ⇒ 协同效应。

### D4 按流算 SE（修正 −0.18）

- `m_k = mean_cell Δ(cell,k)`（同一 k 的所有格取均值），`SE = std_k(m_k)/√K`，`t = mean/SE`。
- 报 **K=16（与上一轮同一批流 ⇒ 均值应逐位复现 −0.18）** 与 K=32；给出 95% CI 与双侧 p。
- 同时复现上一轮的错误口径（`σ_within/√K/√n格`）作对照，说明差多少。

## 3. 硬边界

1. 重掷只用于标定/采集，**绝不进搜索**；2. 纯只读，不改 `code/my_ai/`、不改引擎、不新建 pyd；
3. 单进程（≤1 核）；4. `match_results/` 已 gitignore，日志实时落盘。
