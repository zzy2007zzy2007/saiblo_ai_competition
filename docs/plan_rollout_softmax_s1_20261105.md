# 计划：用 **s1（idle rollout）** 而不是 s2（flat rollout）当软最大值标签，重测"90 折点"

> 日期：2026-11-05（承接 `docs/rollout_softmax_value_20261105.md`（s2 版，commit 617e658）
> 与 `docs/two_hypotheses_quant_20261105.md`（s1 叶值，commit fc2063f））
>
> **零采集成本**：全部数据都已在 `training_history/collect_v2_s1/`（256 局、172,752 决策点），
> 每个决策点在 `*.cand.jsonl` 里同时存了 `s1`（阶段 1 idle 确定性 rollout 分）和 `s2`
> （阶段 2 flat 随机 rollout 分）两个数组，与 `cand` 逐条对齐。

## 0. 要回答的问题

上一轮结论：用 **s2** 当软最大值标签 → 90 折点比 1.89~3.08（老探针口径），但台阶**不是闪电专属**：
`cd>0`（菜单里绝无闪电）的台阶**反而比 cd=0 大** ⇒ 是 **affordability 阶梯**（30/45/60/90 都有台阶）。

`s1` 的差异是：idle rollout **没有对手随机 churn**，而 s2 的 16 回合对手随机建塔/降级会把
"闪电清场后的位置优势"稀释掉（`two_hypotheses_quant` §3.0：s1 上闪电 − 最好建塔 = 中位 −0.231 HP、
闪电 − HOLD = 中位 −1.694 HP；s2 上闪电 − 最好替代只有 +0.0024）。所以假设：

> **H1**：用 s1 当标签，90 台阶会**变大**（因为闪电在 s1 里更突出）；
> **H2**：而且会变成**闪电专属**（`cd==0` 的台阶 > `cd>0`），不再是 s2 那种 affordability 阶梯。

## 1. 口径（关键：不用观测分箱比）

| 口径 | 用途 |
|---|---|
| **定局面反事实金币 sweep**（主） | 与老探针 `coin_retest.py` **同一把尺子**：把 `stats[22]=coins/300`、`stats[3]=safe_coin`、`stats[2]=coin_ratio` 三编码联动改成 coins=C，扫 61 点，读模型，算 `slope(85→90)/slope(90→95)` 折点比。标签不是 stats 的函数 ⇒ 用 **stats→label 的代理模型**（HistGB，与 s2 版同一套超参/同一批局面），先验证它能复现 `V(s)` 的 1.03（仪器自检）。 |
| **阈值扫描**（同一把尺子） | 对 30/45/60/75/90/105/135 各算一次同样的折点比，看 90 是不是最大的一级。 |
| **cd 分层** | sweep 的局面按**该局面自己的 cd** 切两层（`cd==0` / `cd>0`），各自算折点比与 90 台阶幅度；层间差用**按局 bootstrap** 给 CI。 |
| **决策内分解**（结构化、无混杂） | `Δ_class(τ) = softmax(含该类) − softmax(删掉该类后重归一化)`，同一决策、同一批其它候选 ⇒ 干净的"该类候选对标签值多少"。闪电专属要满足 `P(闪电进菜单)×Δ_light` ≈ 观测台阶。 |
| 观测分箱曲线 | **只作形状参考**，明确标注混杂（上轮 V(s) 自己就能测出 2.60）。 |

## 2. 产物

| 脚本 | 作用 |
|---|---|
| `code/test_match/probe_softmax_s1_cov.py` | §1：s1/s2 字段覆盖、对齐（s1 降序 = bundles 按 s1 排序 ⇒ 对齐可证）、重复 bundle 的 s1 必须逐位相同（确定性自检）、s1/s2 argmax 一致率 |
| `code/test_match/verify_s1_recompute.py` | §1：重放 + `idle_rollout_values` 复算单点 s1（与 s2 那次的 `dump_rollout_tree.py` 同规格），证明"存的就是这个数" |
| `code/test_match/extract_softmax_s1.py` | 每决策一行：V(s) + 两套 softmax（s1/s2 × τ=0.05/0.1/0.2/0.5/1.0）+ s1/s2 的 min/max/mean/HOLD/best-light/best-nonlight/best-build + 逐类 leave-out 的 Δ + castable/has_light |
| `code/test_match/surrogate_softmax_s1_coin_sweep.py` | §2/§3：代理模型 + 定局面金币 sweep（s1 标签 vs s2 标签 vs V），cd 分层、阈值扫描、按局 bootstrap |
| `code/test_match/analyze_softmax_s1.py` | §2/§4：观测曲线（参考）、决策内分解、s1 的闪电动作价值（s1−V、s1−s1(HOLD)、s1−s1(最好建塔)）与 s2 对照 |

产物落在 `training_history/rollout_softmax_s1_20261105/`（已 gitignore），文档 `docs/rollout_softmax_s1_20261105.md`。

## 3. 预注册判据

| 项 | 判据 | 说明 |
|---|---|---|
| ① 仪器自检 | `V(s)` 代理 sweep 的 90 折点比必须 ≈1.0~1.1 | 不过则所有折点读数作废 |
| ② H1（台阶更大） | s1 标签的 90 折点比 **>** s2 标签的（同协议同局面） | 上轮 s2 = 1.89(τ=0.05)/3.08(τ=0.1) |
| ③ H2（闪电专属） | `cd==0` 层的 90 折点比 **>** `cd>0` 层，且层间差 bootstrap CI 不含 0 | 上轮 s2 是**反的**（cd>0 更大） |
| ④ 归因闭合 | `P(闪电进菜单) × Δ_light` 与观测台阶同量级 | 否则台阶另有来源 |
| ⑤ 副作用 | s1 标签的总金币斜率、绝对水平与 s2 的差异 | 决定"值不值得当标签" |

## 4. 已知陷阱（写给自己）

1. **s1 是 top-k 选择后的分数**（bundles 按 s1 降序取前 k），所以 s1 的菜单分布是**截断的上尾**；
   s2 的菜单是"按 s1 选、按 s2 评"，对 s2 近似无偏。⇒ s1-max 类标签天然带 winner's-curse，
   要看 s1_mean 作对照；`n_cand` 在 90 处 +3.6 也会机械抬高 max 类标签（要在分解里扣掉）。
2. **s1/s2 都是同一个值网算出来的**（自举），所以"哪个标签更好"不等于"哪个更接近真实胜率"。
3. 反事实 sweep 只能改 stats，**不能改引擎真实金币**（native 引擎没 `set_coin`）⇒ "金币变了菜单会变"
   只能通过代理模型的条件均值间接体现；这是与"真的换币重搜"的唯一缺口（与 s2 版相同）。
4. 代理模型要能分辨 cd 交互，否则 §3 的层间比较只是"代理学到的平均效应"。用**留出局**、
   分层 R²、以及"同局面把 cd 打补丁"的响应三项自检。
