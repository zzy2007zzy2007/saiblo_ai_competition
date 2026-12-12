# 计划：flat rollout 耗时四分项剖析 + 特征编码优化（2026-12-12）

## 0. 目标与范围

回答两个问题：
1. **现役 C002（M52-E3-critic-固定）的 flat rollout 阶段，时间花在哪？** 拆成
   ① 回合推进 `advance_round` ② `clone` ③ **特征编码**（board/state → 网络输入张量的整段，
   含 numpy→torch / dtype 转换） ④ 网络纯前向 ⑤ 其它；并按**动作类型**（建塔 class 0 /
   拆塔 class 16 / 闪电 class 17）分别报。
2. **特征编码为什么慢、能优化到什么程度**；低风险（不改数值）的部分**实现并验证**。

已知基线（另一会话的剖析，**本轮不重复证明**）：
- C002 固定 N=64/H=16、7 个真实局面：引擎 ~70%、特征编码 ~12%、网络纯前向 ~6%；
  单个决策 2.77 s = 引擎 2.01 s + 特征 310 ms + 前向 89 ms。
- 动态 rollout（C007，β=5、critic+K8）：回合推进 59.5%、clone 2.5%、
  critic 叶评估段 31.8%（其中特征编码 26.5pp、网络前向 4.4pp）。

## 1. 只统计 flat rollout 阶段

口径：`FlatRolloutGreedy.search()` 全段（含根 `_expand` 的候选生成），因为"flat rollout 阶段"
= 该决策点的整段搜索；同时用 `last_timing` 给出 expand / rollout 两段的切分。
`CriticLeaf.values` 的整段按 ③/④ 再拆（编码 vs `forward_value`）。

## 2. 真实局面来源

`match_via_sdk.py --ai0=code/test_match/az_bridge_ai_m52_criticleaf.py --rounds=140
--dump-round=0:<path>` 打 **1–2 局**（≤2 局），dump 里的 `ops_history` + `seed` 就是
"seed + 双方每回合 ops" ⇒ 用 `GameStateFacade.initial(seed)` 重放即可逐位重建任意回合的
决策点局面（引擎确定性，见 `replay_min.py` docstring）。挑选 trace 里**实际选中**为
单条 BUILD / DOWNGRADE / LIGHTNING 的回合作为三类的代表局面，共 ≥7 个决策点。

## 3. 剖析脚本

`code/test_match/_tmp_profile_flat_rollout.py`（临时脚本，不进入口）：
- 重放 trace → 目标回合决策点；
- 用与 bridge **完全相同**的 `az_bridge_ai.build_engine()`（C002 arm 的 env）建 searcher；
- 用薄 wrapper 计时并**计数**：`advance_round` / `clone` / `encode_observation` /
  `forward_value` / 根 net_fn；⑤ = 总时间 − ①−②−③−④；
- 输出 JSON（每决策一行）+ 汇总表：ms、%、每 rollout 摊销。

## 4. 特征编码优化（只做不改数值的）

读实现 → 给出"每次编码干了什么"（`Ant-Game/SDK/utils/features.py:161-213` 的逐格 Python 双循环）
→ 在**我们自己的** `code/my_ai/` 里加**开关式**快速编码器（不改 `Ant-Game/`）。

验证协议：
1. 同一批真实状态，优化前后 `encode_board` 输出 `np.array_equal` + dtype 相同（逐元素相等）；
2. 同一批决策点，搜索输出的候选排序 / 最终选择 / 分数完全一致；
3. ≥7 局面墙钟对比（倍数 + 方差）。

## 5. 纪律

- 默认生产行为不变：快速编码器放在 `AZAI_FEAT_FAST_BOARD`（默认 **关**）后面；关时逐位不变。
- 不改 `Ant-Game/`、不改 `其他版本ai/`。
- 剖析脚本只放 `code/test_match/_tmp_profile_*.py`。
