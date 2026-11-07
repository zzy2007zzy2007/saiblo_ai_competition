# 稀疏 UCB 树 × 优化阶梯 的配对 A/B（2026-11-07/08）

> 方案：`docs/plan_sparse_ucb_full_optim_20261107.md`（commit 32b0849 定稿：L0-L4 阶梯 + P1/P2 打 pin）。
> 稀疏 UCB 本体：`docs/sparse_ucb_impl_20261107.md`；dump 格式：`docs/sparse_ucb_dump_format_20261107.md`。
> 驱动：`code/test_match/_sparse_ucb_ladder_ab.sh`（harness = `ab_search_modes.py`，判据 = `_tmp_ladder.read_game`，
> 行为 = `analyze_fireable_vs_hardcode_ab.py` 的确定性重放）。

## §0 TL;DR（随各档完成持续更新）

| 档 | A（稀疏 UCB）vs | A 胜率 | 配对 Δhp（A−B） | 状态 |
|---|---|---|---|---|
| **L0** | flat（bare `unified`） | **8W-8L = 50.0%** | **+1.81 ± 2.88** | ✅ 16/16 有效 |
| **L1** | flat（`unified_single`） | **8W-8L = 50.0%** | **+3.31 ± 4.90** | ✅ 16/16 有效 |
| L2 | flat（L1 + 强制拆塔） | — | — | 跑中 |
| L3 | flat（L2 + cd==0 只许闪电/HOLD） | — | — | 排队 |
| L4 | flat（L3 + Q 网评分） | — | — | 排队 |
| P1 | **pin**（部署基线） | — | — | 排队 |
| P2 | **pin**（P1 + fireable 66 维值网） | — | — | 排队 |

**已有结论（L0/L1）**：
1. 两档胜率都**恰好 8-8（50%）**，Δhp +1.81±2.88 / +3.31±4.90 ⇒ **稀疏 UCB 与 flat 打平**（无显著差）。
2. 行为差异很大且方向一致：稀疏 UCB **更爱动**（HOLD 47.8%/55.3% vs 63.6%/67.3%），
   **`cd==0` 时建塔比例 12.2%→21.4%（L0）、11.1%→19.6%（L1）** ⇒ **没变得"更愿意攒钱/HOLD"**，
   只是把"随机 churn"换成了"树驱动的 churn"。
3. **`unified_single`（L1）把"树里知道闪电好"接进了决策**：真能放闪电的决策里，A 放闪电从 L0 的
   52.8% 涨到 **92.9%**（flat 是 80.8%）；dump 侧"选中含闪电"从 28.2% → **93.1%**。
   **但胜率一点没动（还是 50%）** ⇒ "多放闪电"本身不是胜负的瓶颈。

---

## §1 设计

### 1.1 阶梯（每档 16 局 = seeds 100-107 × 2 座位，`--paired-sides`）

| 档 | 两臂共用的优化 env（`+ BASE`，逐字相同） |
|---|---|
| L0 | `AZAI_CAND_MODE=unified` |
| L1 | `AZAI_CAND_MODE=unified_single` |
| L2 | L1 + `AZAI_FORCE_SALVAGE_LIGHT=2`（强制拆塔凑金币） |
| L3 | L2 + `AZAI_CAND_LIGHT_HOLD_ONLY=1`（`cd==0` 只许 闪电/HOLD） |
| L4 | L3 + `AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt` + `AZAI_QNET_S2_MIX=0.3`（Q 网评分） |

- **L0-L4**：A = 该档 env + `AZAI_FLAT_SPARSE_UCB=1`；B = **同一个 env**（`AZAI_FLAT_SPARSE_UCB=0`，默认）
  ⇒ **唯一差别是搜索方式**（纯搜索对照）。
- **P1**：A = L4 + `AZAI_FLAT_SPARSE_UCB=1`；**B = 部署 pin**（`$BASE` 原样，`AZAI_CAND_MODE` 默认 `pin`、无优化）
  ⇒ 绝对强度标尺（对照"flat 版打 pin"的历史读数 75%）。
- **P2**：A = P1 + `AZAI_FEAT_FIREABLE=1` + `AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt`（值网 66 维）；B = 部署 pin。
- `AZAI_CKPT`（策略网）= `checkpoints/posnet_A_k5_m32.pt`；`AZAI_MODE=pos-only`、`AZAI_POSPIN=mc_quiet`、
  `AZAI_FLAT_HORIZON=16`、`AZAI_FLAT_ROLLOUTS=64`、`AZAI_FLAT_SEED=53` … 全部 = `_us_vs_external.sh` 的 BASE（逐字）。
- A 臂全程 `AZAI_SPARSE_UCB_DUMP=1`（`<档目录>/dump/`，`chosen+hold`）。

### 1.2 Q 网评分（L4）**不需要新钩子**（已核实 + 实测）

现役 `AZAI_QNET_S2_MIX=w` 的语义（`flat_rollout_greedy.search()` 末尾）是

```
s2' = zscore_{候选集内}(stage-2 分) + w · zscore_{候选集内}(Q(s, bundle))
```

这段代码位于"候选打分循环**之后**"，只吃 `scores` 向量 ⇒
**flat（scores = 64 条叶子 V 均值）与稀疏 UCB（scores = 树根 W/N）走同一段代码、同一 z-score 口径**，
`QNetScorer` 内部也已经只喂 `stats[:42]`（fireable 的 24 维被切掉）。
再加一个 `(1−w)` 版本会**二次混分**、两臂不再可比。
实证：`code/test_match/smoke_sparse_ucb_qnetmix.py`（3 局面 × 2 臂，两臂 `last_qnet_mix` 都非 None、
`mixed != s2z`）⇒ 进阶梯前的前置 gate 已通过。

---

## §2 结果

### 2.1 L0（裸对照：`unified`，A=稀疏 UCB vs B=flat showcase）

```
16 局（seeds 100-107 × 2 座位），有效 16/16，无效 0，墙钟 112.1 min
A 胜率 **8W-0D-8L = 50.0%**   Wilson 95% [28.0%, 72.0%]，2SE ±25.0%
配对 Δhp（A−B，按 seed 先平均两座位，n=8）= **+1.81**  se 2.88  t95 [−4.83, +8.46]
  A 坐 P0（n=8）：Δhp −2.88，3W-5L
  A 坐 P1（n=8）：Δhp +6.50，5W-3L
```

逐局（`match_results/sparse_ucb_vs_unified_ab_20261107/seed*_p*.log`）：

| token | A 座位 | 胜者 | rounds | A_hp | B_hp | Δhp |
|---|---|---|---|---|---|---|
| seed100_p0 | P0 | B | 281 | 0 | 10 | −10 |
| seed100_p1 | P1 | A | 380 | 11 | 0 | +11 |
| seed101_p0 | P0 | A | 343 | 5 | 0 | +5 |
| seed101_p1 | P1 | B | 407 | 0 | 1 | −1 |
| seed102_p0 | P0 | B | 360 | 0 | 10 | −10 |
| seed102_p1 | P1 | B | 380 | 0 | 6 | −6 |
| seed103_p0 | P0 | A | 366 | 4 | 0 | +4 |
| seed103_p1 | P1 | A | 299 | 21 | 0 | +21 |
| seed104_p0 | P0 | B | 348 | 0 | 14 | −14 |
| seed104_p1 | P1 | A | 383 | 8 | 0 | +8 |
| seed105_p0 | P0 | B | 398 | 0 | 10 | −10 |
| seed105_p1 | P1 | B | 385 | 0 | 1 | −1 |
| seed106_p0 | P0 | B | 383 | 0 | 1 | −1 |
| seed106_p1 | P1 | A | 407 | 3 | 0 | +3 |
| seed107_p0 | P0 | A | 323 | 13 | 0 | +13 |
| seed107_p1 | P1 | A | 346 | 17 | 0 | +17 |

### 2.2 L1（`unified_single`）

```
16 局，有效 16/16，无效 0
A 胜率 **8W-0D-8L = 50.0%**（Wilson 95% 见 summary.log）
配对 Δhp（A−B，n=8 seeds）= **+3.31**  se 4.90  per-seed=[12.5, 29.5, −11.5, 8, 7.5, −2.5, −10, −7]
```

逐 seed 配对 Δhp（A−B，seeds 100→107）：**+12.5 / +29.5 / −11.5 / +8 / +7.5 / −2.5 / −10 / −7**
⇒ 4 个 seed 正、4 个负，方向不一致 ⇒ 与"打平"一致。

### 2.3 L2-L4 / P1 / P2

（待各档跑完填入；每档 `summary.log` 由链条自动生成。）

---

## §3 行为（确定性重放，`divergence=0/16`，逐决策统计）

### 3.1 L0（5789 vs 5789 个决策）

| 指标 | A 稀疏 UCB | B flat |
|---|---|---|
| **HOLD 率** | **47.8%** | 63.6% |
| 建塔 /100 决策 | 29.6 | 18.1 |
| 拆塔降级 /100 决策 | **31.2** | 20.7 |
| 升级 /100 决策 | 3.5 | 4.8 |
| 闪电 /100 决策 | 1.1 | 0.9 |
| 偏转 / 急避 /100 | 0.3 / 0.3 | 0.4 / 0.1 |
| 金币中位 | 28 | 31 |
| `cd==0` 的决策占比 | 61.8% | 69.8% |
| **`cd==0` 时建塔（实际）** | **21.4%**（n=3579） | **12.2%**（n=4043） |
| `cd==0` 时"能建但没建" | 32.8% | 40.3% |
| `cd==0` 时 HOLD | 48.6% | 65.1% |
| `cd==0 ∧ coins≥90`（真能放闪电） | 123（2.1% of 全部） | 109（1.9%） |
| 其中**立刻放闪电** | **52.8%** | 47.7% |
| 其中建塔 | 26.0% | 28.4% |

**读法**：稀疏 UCB 把 AI 从"少动"拉到"多动"（HOLD −15.8pp、建塔 +64%、拆塔 +51% 相对量），
但**不是**"更会攒钱"：`cd==0` 时建塔比例**从 12.2% 涨到 21.4%**（+9.2pp）。
唯一正向是"真能放闪电"（`cd==0 ∧ coins≥90`）时放闪电比例 52.8% vs 47.7%（+5.1pp，n=123/109）。
结合 §2 的 8-8 打平 ⇒ **这份"更爱动"没有换来胜率**，性质上是"把随机 churn 换成树驱动的 churn"。

### 3.2 L1（`unified_single`）

| 指标 | A 稀疏 UCB | B flat |
|---|---|---|
| 决策数 | 5674 | 5674 |
| **HOLD 率** | **55.3%** | 67.3% |
| 建塔 /100 | 23.1 | 15.6 |
| 升级 /100 | 2.6 | 3.1 |
| 拆塔降级 /100 | **23.3** | 16.8 |
| 闪电 /100 | 1.1 | 1.1 |
| 金币中位 | 25 | 29 |
| `cd==0` 占比 | 61.8% | 63.6% |
| **`cd==0` 时建塔** | **19.6%**（n=3505） | **11.1%**（n=3610） |
| `cd==0` 时"能建但没建" | 21.7% | 28.5% |
| `cd==0` 时 HOLD | 55.8% | 70.5% |
| `cd==0 ∧ coins≥90`（真能放闪电） | 70（2.0%） | 78（2.2%） |
| 其中**立刻放闪电** | **92.9%**（n=70） | 80.8%（n=78） |
| 其中建塔 | 5.7% | 14.1% |

**与 L0 的差别**：`unified_single` 让"真能放闪电时放闪电"从 52.8% → **92.9%**（flat 侧 80.8%），
"cd==0 时建塔"仍是 A 高（19.6% vs 11.1%，L0 是 21.4% vs 12.2%）⇒ **"更爱动"这个倾向没被优化改掉**，
但**"该放闪电就放"被修好了**——代价是胜率没变（§2.2）。

---

## §4 dump 的树内读数（L0 A 臂）

`match_results/sparse_ucb_vs_unified_ab_20261107/dump/`（2855 个决策，其中 `can_light=true` 61 个，
HOLD 候选树的根上真有类 17 的 39 个）：

| 读数 | 值 |
|---|---|
| `Q(闪电)` 均值 | +0.0951 |
| `Q(闪)−Q(建)` | **+0.0179**（23/39 为正） |
| `Q(闪)−Q(降)` | +0.1108（25/33 为正） |
| `Q(闪)−Q(持)` | +0.0766（26/39 为正） |
| `Q(闪)` 在 {闪,建,降,持} 里的名次 | 均值 1.95；**排第 1 有 19/39（49%）** |
| **最终选中含闪电**（`op_type=21`） | **11/39 = 28.2%** |
| 最终选中含建塔（`op_type=11`） | 33/39 = 84.6% |
| `Q(闪)` 排第 1 的 19 个决策里真放闪电 | 8（42.1%）；含建塔 14 |

⇒ **"树里知道闪电好"传不到"真的放出去"**：树内 `Q(闪)>Q(建)` 59% 的局面为正、`Q(闪)` 有 49% 排第 1，
但最终只有 28% 的决策真的放了闪电（连 `Q(闪)` 排第 1 时也只有 42%）。这正是"每候选一棵独立树 ⇒
候选分不在同一把尺子上"（`docs/sparse_ucb_impl_20261107.md` §4.2）在**真实对局**里的直接后果，
也是 L1-L3 逐档加优化想修的东西。

### 4.2 L1（`unified_single`：断层被修好了）

`match_results/sparse_ucb_ladder_l1_vs_flat_20261107/dump/`（5722 个决策，`can_light=true` 70 个，
HOLD 树里有类 17 的 29 个）：

| 读数 | L1 | （对照 L0） |
|---|---|---|
| `Q(闪)−Q(建)` | **−0.0459**（15/29 为正） | （L0: +0.0179，23/39） |
| `Q(闪)−Q(降)` | +0.0397（16/23） | （+0.1108） |
| `Q(闪)−Q(持)` | +0.0079（17/29） | （+0.0766） |
| `Q(闪)` 排第 1 | 13/25（52%） | （19/39，49%） |
| **最终选中含闪电** | **27/29 = 93.1%** | （L0: 11/39 = 28.2%） |
| 最终选中含建塔 | 1/29 = 3.4% | （33/39 = 84.6%） |
| `Q(闪)` 排第 1 时真放闪电 | 13/13 = 100% | （8/19 = 42%） |

⇒ **`unified_single` 把"树里知道 → 决策不用"的断层基本修好了**（28%→93%，`Q(闪)` 排第 1 时 100% 放）。
但 §2.2 的胜率仍是 50% ⇒ **"多放闪电"不是胜负瓶颈**（至少在这个对手/这套值网下不是）。

---

## §5 结论（L0/L1 部分；待 L2-L4/P1/P2 补全）

1. **L0/L1 两档都打平**（8-8 两档、Δhp +1.81±2.88 / +3.31±4.90）⇒ 裸设置下稀疏 UCB ≈ flat。
2. **它让 AI 更爱动，但不是更会攒钱**（`cd==0` 建塔 12.2%→21.4%（L0）、11.1%→19.6%（L1））。
3. **`unified_single` 修好了"放闪电"这个断层**（真能放时 52.8%→92.9%；dump 侧选中含闪电 28%→93%），
   **但胜率没动** ⇒ 目前看"闪电放不放"不是这套对手下的胜负关键。
4. 待 L2（强制拆塔）/L3（cd==0 只许 闪电/HOLD）/L4（Q 网评分）判定：
   **优化越往上加，稀疏 vs flat 的差距是收窄、放大还是不变**；以及 P1/P2 打 pin 的绝对强度。

---

## §6 复现

```powershell
# 阶梯（L1-L4 → P1 → P2；每档 16 局、A 臂带 dump、每档自动出 summary）
bash code/test_match/_sparse_ucb_ladder_ab.sh

# 单档分析（胜负/Δhp/逐局 + 行为）
& "D:/anaconda3/envs/pytorch-gpu/python.exe" -u code/test_match/analyze_fireable_vs_hardcode_ab.py `
    --out-dir match_results/sparse_ucb_vs_unified_ab_20261107 --stderr-tag spv --seeds 100-107 `
    --label-a "A(sparse-UCB,L0)" --label-b "B(flat,L0)" --json <out>/summary.json

# 树内读数（Q(闪) 名次 vs 实际放闪电）
& "D:/anaconda3/envs/pytorch-gpu/python.exe" -u code/test_match/analyze_sparse_ucb_dump_light.py `
    --dump match_results/sparse_ucb_vs_unified_ab_20261107/dump --json <out>/dump_light.json

# Q 网 S2_MIX 对稀疏臂等价生效（L4 前置 gate）
& "D:/anaconda3/envs/pytorch-gpu/python.exe" -u code/test_match/smoke_sparse_ucb_qnetmix.py
```
