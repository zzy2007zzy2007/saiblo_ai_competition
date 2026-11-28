# 新 E3 critic 叶对亚军：16 局外战计划（2026-11-28）

## 目的

修正叶子评分公式后，新训 E3 critic 叶在对 M48 旧叶值网的镜像中取得 15/16。用亚军 C++ 本体复测，判断内部镜像优势能否转成外部对战表现。此批不用于隔离“新 critic checkpoint”和“公式修正”各自的贡献。

## 固定配置

- A：`code/test_match/az_bridge_ai_m52_criticleaf.py`，动作类菜单 E3/iter0150 top-1，位置候选 s1hp，flat rollout；叶子加载 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`，使用 `hp_diff(leaf)+γ^Δ·V(leaf)`，γ=0.99。
- B：亚军 C++ 本体 `其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe`。
- seed 7–14，每个 seed 交换座位，共 16 局；沿用 M48 对亚军的种子与裁判入口。`_tmp_ladder.py` 调用 `code/test_match/match_via_sdk.py`，8 并发。运行用 `code/run_logged.sh` 记录。
- 有效性：逐局 `verdict=engine`，非法操作 0；无效局按运行器的 `--retry-invalid 1 --final-sweep` 重试。报告总胜负、分座位胜负、逐局与配对血差，以及与 M48 原始 8/16 的同 seed 比较。M48 原始批次与本次是两次独立运行，不能把两次结果当作同一局的干预回放。

## 结果

`training_history/runs/20261128_222702_e3_g99_critic_leaf_vs_runnerup_16/output.log`；汇总数据 `match_results/e3_g99_critic_leaf_vs_runnerup_16_summary.json`。

- A（新 E3 critic 叶）**11 胜 5 负**，P0 **3/8**、P1 **8/8**。16/16 `verdict=engine`、非法操作 0。对局双方都有非空操作，胜负并非空转或非官方血差兜底。
- `Δhp(A−亚军)` 平均 **+1.75 ± 4.44 HP**（逐局标准误）；按 seed 两座位配对 **+1.75 ± 3.58 HP**。P0 平均 −10.38 ± 5.34，P1 平均 +13.88 ± 3.75 HP。座位效应很强。
- M48 原批次同 seed 为 **8/16**，`Δhp=−3.94 ± 3.55 HP`。本次多 3 胜，平均血差改善 **+5.69 ± 4.12 HP**（按同 seed、同座位的两次对局之差求标准误）；16 局中有 5 局由旧败变新胜、2 局由旧胜变新败。方向积极，但区间很宽，不能据此确认稳定提升。
- A 的启动 stderr 明确显示 `LEAF_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`、`gamma=0.9900`、`hp_diff(leaf)+gamma^Δ·V(leaf)`。本次只证明**新 checkpoint + 修正公式**这个组合有 11/16 的外战读数，未隔离两个因素。训练时保留 `aux-lambda=0.1` 的 Q 中心化辅助奖励，critic 不严格等于纯 HP 增量；公式是近似。
