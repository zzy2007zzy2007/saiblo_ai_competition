# `hold-bias` 的实验设计（镜像 + **外部验证**双口径）

- 日期：2026-11-21（夜）
- 目的：测"**少动**（更多 HOLD）"这个行为形态能否迁移到 PPO —— 它是今晚唯一还没被证伪的**行为类**假设。
- 背景：BASE 的 HOLD 率 **79.6%**、m5 的 HOLD 率 **79.6%**、PPO 原样 **49%**（E3）；
  而"少动"与"不 churn"高度相关（`docs/churn_econ_20261121.md`）。

## 1. 实现（已完成，默认 0.0 = 逐位不变）

`code/test_match/eval_ppo_v3_vs_ppo.py --hold-bias-a/b <float>`：
在 softmax **之前**给 HOLD（类 23）的 logit 加常数 `b`。>0 ⇒ 更倾向空过。
✅ 冒烟已过（b=2：1/2、Δhp −3.00±7.00）；`b=0` 与不加 bias 走**同一条代码路径**。

## 2. 口径一：镜像扫参（**机制探针**，不能叫改进）

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
CK=training_history/ppo_v3_e3_long/iter0150.pt
for B in 0 1 2 3; do
  $P -u code/test_match/eval_ppo_v3_vs_ppo.py \
     --ckpt-a $CK --ckpt-b $CK --games 16 --workers 6 \
     --pos-a s1hp --pos-b s1hp --rng-mode actor \
     --hold-bias-a $B --hold-bias-b 0.0 \
     --tag hb_b$B --json match_results/m38_holdbias_b$B.json
done
```
成本：**~2-4 min/档**（PPO 镜像很快）⇒ 4 档 ≈ 15 min。

**必报**：每档的 **HOLD%**（目标看能否从 49% 推到 70-80%）、BUILD/DOWN/LIGHT%、ops/局、
胜负 + 配对 + 分座位 + Δhp±se。

**判据（镜像口径，只作机制）**：

| 结果 | 机制解释 |
|---|---|
| 某档 HOLD% 到 70-80% 且 A ≥58% | "少动"在 PPO 侧**可迁移**（行为形态是真杠杆）|
| HOLD% 上去了但 A ≈50% | "少动"只是搜索管线的偶然产物，**不能外推** |
| HOLD% 上去了但 A ≤42% | 少动在 PPO 侧有害（它对时机的判断不同）|

## 3. 口径二：**外部验证**（唯一能叫"改进"的口径）

⚠️ 按 README **§5.00 纪律 1**：`ban-downgrade-building` 的教训是"镜像 90.6% / 外部 32.8%"。
⇒ **hold-bias 也必须做外部验证**，否则只能写"镜像口径"。

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
CK=training_history/ppo_v3_e3_long/iter0150.pt
for B in 0 1 2; do
  $P -u code/test_match/eval_ppo_v3_vs_rv4.py \
     --ckpt $CK --games 32 --workers 6 \
     --pos-source s1hp --hold-bias $B \
     --tag rv4_hb_b$B --json match_results/m38_rv4_holdbias_b$B.json
done
```
成本：**~4-6 min/档**（32 局 × 3 档 ≈ 15-20 min）。

**对照基线**：`E3（b=0）vs rv4 = 55/64 = 85.9%`（今晚已测）。
**判据**：某档的 rv4 胜率 **≥ 85.9%**（不下降）且 HOLD% 到 70-80% ⇒ **该档可部署**；
若 rv4 胜率下降 ⇒ 与 ban 同型的陷阱（镜像强、外部弱）。

## 4. 与 `ALWAYS_HOLD` 的关系（两者不是一回事）

| | 机制 | 侧 |
|---|---|---|
| **`ALWAYS_HOLD`**（历史，`az_bridge_ai.py:716`）| 把空束 `()` **恒加进候选** ⇒ 搜索可以选"什么都不做" | **搜索侧** |
| **`hold-bias`**（本文件）| 给 HOLD 的 **logit 加常数** ⇒ 网络更**倾向**空过 | **PPO 侧** |

⇒ 两者测的是同一个行为假设的**两个不同实现**；`ALWAYS_HOLD` 历史读数（打亚军 25.0% vs 12.5%，
CI 跨 0、从未进现役）**同样需要外部验证**（它是搜索侧臂，外部验证 = `_tmp_ladder` vs 亚军 exe）。

## 5. 执行顺序建议（按成本/信息量）

```
① 镜像扫参 b∈{0,1,2,3}（15 min）→ 看 HOLD% 是否真的上去（机制自检）
② 只对"最有效的那一档"做外部验证（32 局，~6 min）
③ 若外部不掉 ⇒ 该档进部署候选；若外部掉 ⇒ 与 ban 同型，关闭这条线
```
⇒ **绝不要**只凭镜像就宣布"少动可迁移"（那正是今晚 ban 的错误）。
