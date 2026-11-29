# 计划：位置标签采集器 v2（RNG 重掷 × K=32 + HOLD 基线 + 并行）——建塔 pilot

日期：2026-11-16
状态：**已实现并跑完 pilot**（脚本 `code/my_ai/az_intent/collect_pos_rng_labels.py`，
报告 `docs/pos_label_collect_pilot_20261115.md`）
上游（**口径已锁定，本文件不重新讨论**）：

* `docs/plan_posnet_retrain_20261115.md` §3.1 / §3.2 / §3.3 / §4
  ⇒ **标签 = `HP@H`**；**建塔 H=16**、闪电 H=32；**K≥32**；**类内 per-decision z-score**；**不换 V、不混合**；
* `docs/value_vs_hp_agreement_20261115.md` §0/§5 ⇒ 为什么不用 `V(叶子)`（压缩 2~4×、闪电有位置相关偏差）；
* `code/test_match/probe_value_vs_hp.py` ⇒ **并行骨架复用来源**（`(dp,cls,cell,k)` + `imap_unordered`、
  worker 内先 `rng_engine.enable()`、`available()` 断言两次、值网只加载一次、`torch.set_num_threads(1)`）；
* `code/my_ai/az_intent/collect_pos_rollout_teacher.py` ⇒ 坐标/格口径（`_op_matches_cell`、`pm[cls][x, y]`）；
* `code/my_ai/az_intent/train_pos_rollout.py` ⇒ **npz 消费方**（字段名 `board/stats/player/head/cls/cell/adv/cnt`）；
* `docs/engine_rng_survey.md:441` ⇒ **重掷只用于采集标签，绝不进搜索**。

---

## 1. 采什么（pilot 范围）

| 项 | 值 | 理由 |
|---|---|---|
| 决策点来源 | `training_history/collect_v3_full/*.replay.json`，逐回合 replay 到 `round` 的该玩家**未出招**时刻 | 与 `probe_rng_reseed.Replayer` / 三个 `probe_*` 逐字同源 |
| 类 | **只做类 0（建塔 Basic）** | §3.2：建塔（2 塔 / H=16）= **+1.74 HP** > 闪电 headroom 1.4~1.7 ⇒ **建塔优先**；且 §5.4 类 17–20 的位置口径有历史坑 |
| 决策点门槛 | **建塔合法**：`legal_cells(st, player, CLASS_BUILD)` 非空（= 有空高地格 **且** 金币 ≥ `build_tower_cost(tower_count)`，`can_apply_operation` 已含钱检查）；额外要求「剩余回合 ≥ 40」 | 不采"放不了塔"的 dp（占了格也 `applied=False`） |
| 每 dp 格数 | **12**：`4 = posnet top` + `8 = 均匀随机`（从**未入选**的其它合法格抽，无放回） | 覆盖头部（posnet 最爱）+ 保持无偏（8 格近似全格均匀）。`n_legal<12` 时全取并记 `n_legal` |
| 流 | **K=32**，`rng_state = derive_rng_state(dp_id, k)`（blake2b 48-bit） | §3.1/§3.2：K=16 会把建塔 top−bot 从 +0.54 衰减到 +0.35 ⇒ **K≥32** |
| HOLD 基线 | 同一批 `k` 的 `act=None` rollout（**CRN**：同一个 k 的所有格 + HOLD 共用一条流） | Δ = hp(cell,k) − hp(HOLD,k)，共流噪声抵消 |
| 视界 | 落盘 **H=16（主标签）/ H=32（评估）/ H=64 / 终局**（同一条 rollout 的副产品，不额外成本） | §3.2：建塔**只能用 H=16/32 排序口径**，终局口径是噪声 |
| V | **默认不记**（`--record-value` 打开才记 `V(s_H)×20`） | §3.3 已裁决：标签用 `HP@H`，不要 V/混合 |
| 落子后 | 双方一律 HOLD（= `mc_quiet.quiet_value` 安静 rollout 口径） | 与三个 `probe_*` 逐字一致 |

**规模**：10 局（其中 **4 局 = `probe_*` 的 4 个 dp 所在局**，用于逐位对拍）× 每局均匀取 **≤24 个 dp**
（在 回合 150–300 的合法 dp 里「每 2 个取 1 个」再均匀截断）。总 dp 数 ≈ **244**、
rollout 数 ≈ `244 × (1+12) × 32 = 101,504`。按 22~30 ms/条 ⇒ 串行 40~50 min、8 workers **6~10 min**。

## 2. RNG 重掷（唯一碰 `set_rng_state` 的地方）

复用 `probe_rng_reseed.rollout`（**一行不改**）：clone → `set_rng_state(derive_rng_state(dp_id, k))` →
`apply_operation_list` → 逐回合 `advance_round()` 到终局，沿途记 H=16/32/64/终局 的 `hp_us − hp_opp`。

⚠️ 派生的**唯一变量**是 `(dp_id, k)`——**不含格**。所以同一个 k 的所有格 + HOLD 共用一条流（CRN 配对），
与 `docs/plan_posnet_retrain_20261115.md` §3.2 的「SE 必须按流算」口径一致。

## 3. 抽样规则（写进文档，防以后误读）

1. `legal = legal_cells(st, player, 0)`（`make_position_masks` + 引擎 dry-run 复核，全程 `[x, y]`）；
2. `scored = [(pos[cls, x, y], x, y) for (x, y) in legal]`，按 `(-score, x, y)` 排序取**前 4**；
3. 余下格用 `np.random.default_rng(hash(dp_id))` **均匀无放回**抽 **8** 个；
4. 合计 12；`is_top[c]` 标记前 4 个（分析时用于「随机基线只在 8 个随机格里算」的对照）；
5. ⚠️ **不是**「12 格全格均匀」——抽样**不许**用于估 `spread`（极差随格数上升、会低估，见
   `rng_reseed_allcells` Ⓗ）。pilot 的读数只回答**「在这 12 格上排序/挑格可不可复现」**，
   扩规模时若要回填 `spread`/`SNR`，需要用全格口径或抽样偏差修正。

## 4. 输出

### 4.1 数据：`training_history/pos_rng/<tag>.npz`（**大文件，`training_history/` 已在 `.gitignore:6`**）

训练用字段（**与 `train_pos_rollout.py` 的 loader 逐字对齐**）：

| 键 | 形状 | 含义 |
|---|---|---|
| `board` | (N, 28, 19, 19) float16 | 决策点局面（`feat.encode_observation(st, pl)` 的 `board`） |
| `stats` | (N, S) float16 | 同上 `stats` |
| `player` | (N,) int8 | 决策点玩家 |
| `head` | (N,) int8 | 恒 0（本采集器不分头） |
| `cls` | (N,) int16 | 恒 0（建塔） |
| `cell` | (N, 12, 2) int16 | **`(x, y)`**（= `np.argwhere(pm[cls])` 的顺序 ⇒ `am[cls, x, y]`）；padding=-1 |
| `adv` | (N, 12) float32 | **主标签** = `mean_k ΔHP@16`（HP 单位，原始值；loader 自己 z-score ⇒ 与 §4 L1 的 `z(Δ)` 一致） |
| `cnt` | (N,) int16 | 每行有效格数 |

附加（分析/复现用，loader 忽略）：`adv32`（`mean_k ΔHP@32`）、`advT`、`adv_z`（clip ±3σ 的 z）、
`d16`/`d32`/`dT`（(N,12,K) int16，**逐流配对 Δ**）、`hold16`/`hold32`（(N,K) int16）、
`pos`（posnet 分）、`is_top`（bool）、`n_legal`、`cell_yx`（(y,x) 转置版，**仅供对拍**）、
`seed`/`round`/`player`/`coins`、`dp_id`（`<U32` 字符串）。

**坐标坑（写死）**：`action_map` 的空间轴是 `[x][y]`（`decoder.py:204` `mask[ch, x, y]`、
`mc_quiet.py:156` 2026-10-22 修；`features.py:179` `board[ch, tower.x, tower.y]`）⇒
`am[cls, cell[0], cell[1]]` 要命中格 `(x,y)`，`cell` 必须存 **(x, y)**。
`train_pos_rollout.py` 头部注释写的 "(row,col)=(y,x)" 与它自己的 loader
（`am[rows, cc, xy[...,0], xy[...,1]]`）**自相矛盾**，存 (y,x) 会把目标转置成噪声；
本采集器按**可执行 op 的真实坐标**存 `(x, y)`，并用 `am[cls, x, y]` 直接取分自检（见 §6 的 V2）。

### 4.2 报告：`docs/pos_label_collect_pilot_20261115.md`（四个质量读数 + 成本 + 结论）

## 5. 并行

* 粒度 **`(dp_id, cls, cell_idx, k)`**（`cell_idx=-1` = HOLD 基线），`imap_unordered` 派发；
  `rng_state` 由 `(dp_id, k)` 派生 ⇒ **任务之间零通信、顺序无关**；
* worker 初始化（`_w_init`，Windows spawn）：`bootstrap_rng()` → `rng_engine.enable()`（**必须早于第一次建局**）
  → `rng_engine.available()` 断言（模块级 + **一局真局面上**）→ `torch.set_num_threads(1)`；
  **默认不加载任何模型**（V 关闭时 worker 完全不用 torch 前向），`--record-value` 时才加载一次并复用；
* 不跨进程传引擎/pybind 对象：只传 `(dp 描述, cell, k)`，worker 自己 replay 并**按 dp 缓存**；
* `--workers 1` 走**同一条代码路径**（`pool=None`）⇒ 串并对比对是真正的 apples-to-apples；
* 纪律：8 workers + 1 父 = **9 个进程**（≤16），`torch.set_num_threads(1)`；值网关闭时 0 GPU。

**逐位对拍（必做）**：`--mode verify` 用**同 1 dp × 4 格 × 4 流**（含 HOLD），分别串行与 8 workers 跑，
逐个 `(dp, cls, cell, k, 视界)` 比较 `hp` 与 `applied`，**必须 0 处差异**。

## 6. 验证清单

| # | 检查 | 判据 |
|---|---|---|
| V1 | 串行 vs 并行逐位 | 0 处差异（`hp` × 4 视界 + `applied`） |
| V2 | 方向自检 | 落子格 `(x,y)` 的 op 真的生效（`applied=True` 比例 ≥99%）；`am[cls,x,y]` 在合法格上的均值 > 同批格的**转置**位置均值（证明 `[x,y]` 口径） |
| V3 | 与 `probe_value_vs_hp` 重叠 dp 对拍 | 重叠 (dp, 格, k, 视界) 的 HP **逐位相同**（同一 `derive_rng_state(dp_id,k)`） |
| V4 | HOLD 基线与格同流 | 同一个 k 的 `hold16[k]` 与各格共用流（结构上保证，代码里只用 `k` 派生） |
| V5 | 行数/计数 | `cnt==12`（n_legal≥12 时）、`adv==d16.mean(axis=2)`、`np.isfinite` 全真 |

## 7. 标签质量读数（pilot 必须报，决定要不要扩规模）

1. **每决策 split-half ρ**：A 半（k<16）格均值 vs B 半（k≥16）格均值，Spearman；再 50 次随机 16/16 划分取均值；
2. **外样本 top-1 增益**：A 半按 `ΔHP@16` 选 argmax 格，B 半 `ΔHP@32` 评估，
   `gain = mean_B Δ32[选中] − mean_B Δ32[全部 12 格]`（单位 HP；"随机选格"的期望 = 0）；
   同时给同视界（H=16 选 / H=16 评）与 posnet top-1 作对照；
3. **标签 std / 噪声**：`σ_within = mean_cell std_k(Δ16)`、`σ_between = std_cell(mean_k Δ16)`、
   `σ_between_corr = sqrt(max(0, σ_b² − σ_w²/K))`、每格 SE = `σ_w/√K`；
4. **与已有探针重叠对拍**：V3 的逐位比较结果。

**判据（预注册，别事后改）**：`split-half ρ ≥ 0.4` **且** `外样本 top-1 增益 ≥ 0.5 HP` ⇒ 质量过关，
扩到 30 局并开始训位置网；`ρ < 0.4` ⇒ 先报数字、调 K/格数，**不许硬上训练**。

## 8. 成本控制

`wall ≈ (dp 数 × (1+n_cell) × K × ms_rollout) / workers + 固定开销`。
pilot 上限 **30 min 墙钟**（8 workers）。实测 ms/rollout 后按上式定 `--games` / `--max-dp-per-game`；
默认 10 局 × 24 dp × 13 × 32 条。若超预算，**先降 dp 数**（不降 K：§3.2 明确 K<32 会衰减 top−bot）。

## 9. 不做的事（边界）

* **不改搜索代码**（`code/my_ai/az_intent/{mcts,bundle_mcts,decoder,...}.py` 一行不动）；
* **不改引擎**、不新建 pyd（复用 `code/cpp_engine/rng_build/native_game.pyd`）；
* **重掷不进搜索**（§1.4 硬约束）；
* 不做闪电（类 17）、不做升级类（12–16）：口径不同，留给下一轮；
* 不训练（本步只产数据 + 质量读数；训练走 `train_pos_rollout.py`，另开一轮）。
