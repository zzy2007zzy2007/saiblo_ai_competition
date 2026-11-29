# 位置 PPO 单类替换镜像评测计划

2026-11-28。承接 `docs/position_ppo_plateau_diagnosis_20261128.md`：已完成的 64 局比较同时替换了建塔、拆塔、闪电等位置，无法定位主要损失。本实验固定两侧类网为 M48 使用的 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt`，双方都按 masked softmax 采样动作类；B 固定建塔/闪电 s1hp、升级/拆塔 catalog。A 每组只在一个类上用 `checkpoints/ppo_position_e3_iter0150.pt` 的合法格 argmax，其它类与 B 一致。

三组依次为类 0（建塔）、16（拆塔）、17（闪电）。每组 `32 seed × 2 座位 = 64 局`，seed 均为 8300000–8300031、`rng-mode=actor`、C++ 引擎、512 回合上限、8 workers。用 `code/test_match/eval_ppo_v3_vs_ppo.py`，通过 `AZAI_PPO_V3_POSNET_CLASSES` 限定单类，并分别只设置 A 的 `--pos-build-a`、`--pos-downgrade-a` 或 `--pos-light-a` 为 `posnet`；两侧 `--pos-a/--pos-b s1hp`，升级/拆塔默认 catalog。三组顺序经 `code/run_logged.sh` 运行，保留逐局 JSON。

主要判据为 A 胜率和配对 Δhp(A−B)，辅助看局长、HOLD 占比、座位分层、非法率。每组与同一 B 对照，但不同组改变轨迹后不能逐局归因叠加；64 局的置信区间仍较宽。结果只诊断当前纯 PPO 位置替换，不能直接推断 M48 搜索候选效果。
