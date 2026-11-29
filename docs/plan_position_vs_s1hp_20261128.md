# 独立位置 PPO 对 s1hp 配对评测计划

2026-11-28。目标：测 `checkpoints/ppo_position_e3_iter0150.pt` 直接选位置时，是否优于 E3/M48 原有的 s1hp/catalog 位置层。A 为新位置网，B 为 s1hp 对照；两侧动作类都使用 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt`，其余参数相同。这里测纯 PPO 位置选择，不包含 M48 的 flat rollout 搜索。

分两批：动作类 `sample`（masked softmax）和 `argmax`（top-1），每批 32 个 seed × 两座位 = 64 局。A/B 在同一批内使用相同的动作类模式；两批使用同样的 seed、512 回合上限和 C++ 引擎。A 位置来源设 `posnet`，显式覆盖 0–20 通道，包括升级/降级；位置网在当前类的合法格中取 top-1。B 建塔、闪电设 `s1hp`，升级/降级沿用原 `catalog`。两批用 `code/test_match/eval_ppo_v3_vs_ppo.py`、`--rng-mode actor`、8 workers 顺序执行，均经 `code/run_logged.sh` 记录。

报告 A 胜率、Wilson 区间、Δhp(A−B)、双方 HP、非法动作、截断、HOLD 比例，以及局长的均值/中位数/范围和按胜方分组的局长。单局双方共享一个局长，因此不能把它当成 A/B 各自独立的局长；训练时的平均局长与这里的胜负对战口径也不同。为保留逐局局长，在评测 JSON 中增加 `per_game` 字段（不改变既有字段）。若 top-1 的 HOLD 占比很高，应把这当作类策略行为，不能归因于位置网。
