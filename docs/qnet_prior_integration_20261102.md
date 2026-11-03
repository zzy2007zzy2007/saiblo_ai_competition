# Q 网当搜索偏置：类先验 + s2 混合（2026-11-02）

## 0. 一句话

把上一轮训的动作价值 Q 网（`code/my_ai/az_intent/qnet_action.py`，commit 979460d）当
**搜索偏置**接进 unified 候选搜索，做两个实验：**A = Q 网当类先验**（改 bandit 的
`Q[c]` 初始化）、**B = s2 分数混合 Q 网值**（改候选排序）。每个实验都跑
**terminal 与 kgeo50 两个 Q 网 checkpoint**，并排看哪个标签臂当搜索偏置更好。

## 1. 背景（Q 网已知结论，见 docs/qnet_action_gradient_20261102.md）

- Q(s,a) = 冻结值网 encoder(局面 42 stats + board) + 24 维动作多重集向量 → 小 MLP；
  输出 = 终局血差（回归，clip ±1 量纲）。
- 4 个标签臂：terminal（终局血差）、kgeo50（abs+kgeo τ50）、abs50、relk50。
- 关键（commit 979460d 诊断）：**闪电 ∂Q/∂a 两臂都 100% 正**（terminal +0.040、
  kgeo50 +0.043）；"闪电排名#1" 90.2%（terminal）/ 96.6%（kgeo50）。
  - 建塔/升级的相对排序两臂不同：terminal **升级(+0.0065) > 建塔(-0.0070)**；
    kgeo50 **建塔(+0.0033) > 升级(-0.0014)**（"闪电>>建塔>升级" 58.6%）。
  - kgeo50 回归 r 更高（+0.927 vs terminal +0.648）⇒ 用户想两个都试。
- **用直接求值 `Q(s,a)`，不用偏导**（候选动作类/多重集确定了，直接前向）。

## 2. 实验 A：Q 网当类先验（改 bandit 的 Q[c] 初始化）

- unified 阶段1 的类 UCB bandit `Q[c]` 现在初始全相等（`self.Q={c: []}` ⇒ `_q_util` 恒 0）。
- 改成：每类初始 `Q[c] = [Q(s, a_c)]`，`a_c` = 第 c 类=1 的 24 维 one-hot（其余 0）。
  - 注意 UCB 的 `n<=0 → +inf` 分支**不动**（默认路径零影响）；类先验通过 `_q_util` 的
    玻尔兹曼加权影响"已试过臂"的利用项，让 bandit 在探索一遍后偏向值钱类（闪电）。
- 开关：`AZAI_QNET_CLASS_PRIOR=1` + `AZAI_QNET_CKPT=<qnet ckpt 路径>`；默认关、零影响。

## 3. 实验 B：s2 分数混合 Q 网值（改候选排序）

- 每条候选：`s2' = zscore(s2) + w × zscore(Q(s, a_candidate))`。
  - `s2` = 阶段2 flat rollout 分数（`FlatRolloutGreedy.search` 的 `scores`）。
  - `Q(s,a_candidate)` = 该候选 bundle 的 24 维动作多重集（`encode_ops`）直接前向。
  - z-score **在本次决策的候选集内做（全局）**；std=0 / 含 NaN 时安全处理（→ 0）。
- 用 `s2'` 做 argmax 选 bundle（退化保护、`last_scores` 上报口径不变）。
- 开关：`AZAI_QNET_S2_MIX=w`（float）+ `AZAI_QNET_CKPT=<qnet ckpt 路径>`；默认 0 = 关、零影响。

## 4. 实现位置

- `code/my_ai/az_intent/qnet_action.py`：新增 `QNetScorer`（批量直接前向）+ `load_qnet_scorer()`。
- `code/my_ai/az_intent/unified_cand.py`：`UnifiedCandidateGen` 加 `class_prior_fn`；
  `UnifiedCandFlatSearch.__init__` 读 `AZAI_QNET_CLASS_PRIOR` 注入先验。
- `code/my_ai/az_intent/flat_rollout_greedy.py`：`FlatRolloutGreedy` 加 `qnet_scorer` 参数 +
  读 `AZAI_QNET_S2_MIX`，在 `search()` 的 argmax 前混合。
- `code/test_match/az_bridge_ai.py`：读 `AZAI_QNET_CKPT` 加载 scorer 并传给搜索器。

## 5. 实验设计

- 对手 = **pin**（`AZAI_CAND_MODE=pin` + BASE 自带 random rollout，现役）。
- 阶段1/阶段2 其余参数与 BASE（`_us_vs_external.sh:68`）**逐字一致**（归因干净）。
- 16 局 = seeds 100..107 × 2 座位（`--paired-sides` 镜像配对）。
- 先小批量（4 局）看方向，有明显差异再补 16 局。

### 臂矩阵

| 臂 | 开关 | Q 网 | 权重 |
|---|---|---|---|
| A-term | `AZAI_QNET_CLASS_PRIOR=1` | `qnet_terminal.pt` | — |
| A-kgeo | `AZAI_QNET_CLASS_PRIOR=1` | `qnet_kgeo50.pt` | — |
| B-term | `AZAI_QNET_S2_MIX=w` | `qnet_terminal.pt` | w ∈ {0.1, 0.3, 0.5, 1.0} |
| B-kgeo | `AZAI_QNET_S2_MIX=w` | `qnet_kgeo50.pt` | w ∈ {0.1, 0.3, 0.5, 1.0} |

- B 的 w 先扫小批量（4 局 × {0.1,0.3,0.5,1.0}），挑"闪电被顶上来又不破坏整体"的 w 补 16 局。

## 6. 预注册判据

- **有效**：A/B 任一臂 16 局胜率比 BASE（unified vs pin 历史基线）明显更高，或
  行为上"放闪电次数"显著上升且胜率不降。
- **无效**：胜率与 BASE 无差异，且"放闪电次数/攒到90占比"没变化 ⇒ Q 网先验没转成行为。

## 7. 交付

1. 代码（两个开关 + 文档，默认关零影响）。
2. 实验 A/B（terminal/kgeo50）各自的 16 局胜率/血差 + 行为构成（放闪电次数、攒到90占比、动作分布）。
3. 结论：Q 网当类先验 / s2 混合有没有让 unified 打 pin 变好？"闪电>>建塔/升级"先验有没有转成行为？
4. 本 doc + commit（仓库身份 + Co-authored-by + Session-Id + Session-Parent）。

---

# 结果（2026-11-02，16 局定论）

## R1. vs 原版 unified（看 delta，关键；A=增强臂，B=原版 unified）

| 臂 | n | 胜率 | 配对 Δhp [t95] | 显著性 | 闪电 A/B | 攒到90 A/B |
|---|---|---|---|---|---|---|
| **combo**（先验 + s2混合0.3） | 16 | **14W-2L (87.5%)** | **+13.9 [+10.0, +17.8]** | **显著** | 69/56 | 4.3%/4.0% |
| **prioronly**（纯类先验） | 16 | **12W-4L (75.0%)** | **+7.1 [+2.5, +11.6]** | **显著** | 66/55 | 4.3%/3.5% |
| steps48prior（游标48+先验） | 4 | 4W-0L (100%) | +3.8 [-12.1, +19.6] | 不显著(n=2对) | 18/20 | 2.2%/4.0% |
| steps48mix（游标48+s2混合） | 4 | 3W-1L (75%) | +11.8 [-105.8, +129.3] | 不显著(n=2对) | 13/8 | 7.6%/1.2% |

- 判定口径（16 局 = 8 对镜像）：胜率 Wilson 95% + 配对 Δhp t 95%（按 seed 配对）。
- **combo / prioronly 都显著为正**（Δhp t95 下限 > 0），prioronly 的 t95 下限 +2.5 也过 0。
- 座位无明显偏：combo P0 +14.4 / P1 +13.4；prioronly P0 +8.8 / P1 +5.4。

## R2. vs pin（6 臂对照，全 0-4；unified 打不过 pin 的绝对水平基线）

| 臂 | 胜率 | Δhp | 闪电A | 攒90A |
|---|---|---|---|---|
| A 类先验-term | 0-4 | -18.8 | 22 | 2.3% |
| A 类先验-kgeo50 | 0-4 | -16.2 | 18 | 2.7% |
| B s2混合-term-w0.3 | 0-4 | -20.0 | 17 | 3.4% |
| B s2混合-term-w1.0 | 0-4 | -26.0 | 18 | 2.6% |
| B s2混合-kgeo50-w0.3 | 0-4 | -18.8 | 14 | 2.3% |
| B s2混合-kgeo50-w1.0 | 0-4 | **-29.0** | 19 | 2.9% |

- 纯 unified（leaf_coin α=0）vs pin 基线也是 0-8。⇒ vs pin 的 0-4 是"绝对水平不够"，
  **不是"先验没用"**；换成 vs 原版 unified 才能看出 delta。
- terminal vs kgeo50：vs pin 下两者都 0-4、Δhp 混杂，小样本无法区分哪个标签臂更好；
  16 局 vs unified 只测了 terminal（terminal 动作信号更清楚、∂Q/∂a 闪电 +0.040 与 kgeo50 +0.043 接近）。

## R3. 结论

1. **Q 网先验显著让 unified 变强（相对原版 unified）**：
   combo 87.5% 胜率、Δhp +13.9（t95 [10.0, 17.8]，显著）；prioronly 75%、Δhp +7.1（[2.5, 11.6]，显著）。
2. **combo > prioronly**：s2 混合（w=0.3）在类先验上再 **+~6.8 Δhp**（13.9 vs 7.1）⇒ s2 混合是有效增量，不是冗余。
3. **steps48 无额外增益**：steps48prior +3.8 < prioronly +7.1；steps48mix +11.8 ≈ combo +13.9（均 4 局、不显著）。游标放宽到 48 没能再多 realize 闪电位置。
4. **但绝对水平仍打不过 pin**：vs pin 6 臂全 0-4。先验让 unified 变强（vs unified 显著），但量级不够跨过 pin。
5. **行为**：增强臂放更多闪电（vs unified 66-69 vs 55-56），但攒到90 占比变化不大
   （4.3% vs 3.5-4.0%）。之前"先验没转成行为"的 vs-pin 结论是"打不过 pin 淹没 delta"的假象。
6. **TIMEOUT 局说明**：16 局扩版期间的 timeout 局已确认是 **Windows 休眠误杀**
   （`time.monotonic()` 休眠期间也走 → 7200s deadline 醒来即过期 → `proc.kill()` 整局），
   非 Q 网代码问题、可重跑（见 docs/match_deadlock_diagnosis_20261102.md，commit f472df0）。

## R4. s1_mix：阶段1 再加持久 Q 网权重（combo+s1mix vs combo，16 局）

- 实现：`AZAI_QNET_S1_MIX=w1`（默认 0 零影响），在阶段1 bandit 的 `_ucb` 利用项上
  **每次**加 `w1 × zscore(Q_net(s, a_c))`（跨 legal 类 z-score，决策内算好；state_emb 只算一次）。
  持久偏置、与类先验（一次性 seed Q[c]）正交可叠加；`qnet bias` 启动日志补 s1_mix 读数。
- A = combo + s1_mix=0.3（class_prior=1 + s1_mix=0.3 + s2_mix=0.3）；B = combo（class_prior=1 + s2_mix=0.3，无 s1_mix）。
- 16 局（seeds 100-107 × 2，JOBS=8）：
  - 胜率 **10W-6L（62.5%）**，Wilson 95% [0.39, 0.82]。
  - 配对 Δhp（A−B）**+2.7**，t95 **[-6.6, +12.0]**（se=3.9）⇒ **不显著**（t≈0.7，CI 跨 0）。
  - 行为：闪电 80 vs 78、攒到90 4.6% vs 4.2% ⇒ 基本无差。
- **结论：s1 阶段再加 Q 网权重，没有在 combo 上再增益**（+2.7 HP 在噪声内，行为无差）。
  即 combo 的增益主要来自"类先验 + s2 混合"，s1 的持久 Q 网项是冗余（或效应太小测不出）。
