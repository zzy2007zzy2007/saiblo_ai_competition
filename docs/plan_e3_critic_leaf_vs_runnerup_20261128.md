# 新 E3 critic 叶对亚军：16 局外战计划（2026-11-28）

## 目的

修正叶子评分公式后，新训 E3 critic 叶在对 M48 旧叶值网的镜像中取得 15/16。用亚军 C++ 本体复测，判断内部镜像优势能否转成外部对战表现。此批不用于隔离“新 critic checkpoint”和“公式修正”各自的贡献。

## 固定配置

- A：`code/test_match/az_bridge_ai_m52_criticleaf.py`，动作类菜单 E3/iter0150 top-1，位置候选 s1hp，flat rollout；叶子加载 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`，使用 `hp_diff(leaf)+γ^Δ·V(leaf)`，γ=0.99。
- B：亚军 C++ 本体 `其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe`。
- seed 7–14，每个 seed 交换座位，共 16 局；沿用 M48 对亚军的种子与裁判入口。`_tmp_ladder.py` 调用 `code/test_match/match_via_sdk.py`，8 并发。运行用 `code/run_logged.sh` 记录。
- 有效性：逐局 `verdict=engine`，非法操作 0；无效局按运行器的 `--retry-invalid 1 --final-sweep` 重试。报告总胜负、分座位胜负、逐局与配对血差，以及与 M48 原始 8/16 的同 seed 比较。M48 原始批次与本次是两次独立运行，不能把两次结果当作同一局的干预回放。

## 结果

待对局完成后填写，并同步写入 `docs/experiment_log.md`。
