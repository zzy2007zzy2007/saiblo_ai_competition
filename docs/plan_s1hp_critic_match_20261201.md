# s1hp HP 与 critic 叶值 64 局评测计划

在现有 `light_s1hp` 增加可选 critic 叶值模式。候选生成、闪电 top24 预筛、H=32 静默推进、平局规则保持一致。critic 在相同叶子状态批量评估 `hp_diff(leaf)+gamma^Δ V(leaf)`，HOLD 基线同样评估并相减；checkpoint 固定 E3 vsep critic iter50。默认 HP 路径原样执行。

用 `ppo_v3_ai.py` 加载相同 M48/E3 动作类 checkpoint，top1 决定类，s1hp 决定建塔/闪电位置；两臂仅叶值来源不同，均采用同一随机平局设定。`ab_search_modes.py --paired-sides` 用 32 seed 各换边一局，共 64 局，8 jobs。A=critic，B=HP。只计 `verdict=engine`，记录胜率、分座位、配对结果、平均 ΔHP(A−B)、非法数和 mismatch。用 `MVS_STDERR_SUFFIX=1` 避免换边局 stderr 同名覆盖。

代码提交后经 `run_logged.sh` 启动对局；结果和完整命令写入实验日志。
