# 静默未来 PPO 换座复核

## 计划

对直接执行 top-1 + S1HP 的 PPO 镜像对局，复用现有 SDK 终局解析、种子列表和原生回放接口。A 是挑战臂，B 是对照臂。每个指定种子必须有 A 先手和后手两份日志。检查各局启动参数和 checkpoint 路径、逐回合原始指令与解析结果、操作数和 HOLD 数，再用 C++ 引擎重放至终局核对胜者、血量和回合数。任何缺失或冲突均报错，避免把残缺样本当成完整换座结果。

输出 JSON 记录逐局结果、按座位胜负和血差、每对种子的 A 双胜或双负或各一、两局平均血差、双方全局和前 200 回合的操作数、首闪回合中位数。先在 C060 对 C061 的 64 局与既有统计交叉核对，再用于 C063、C064 分别对 C062 的换座结果。

## 使用

从仓库根目录运行 [复核脚本](../code/test_match/audit_quiet_future_mirror.py)。种子区间两端都计入，也支持逗号分隔的独立种子。仅接受完整换座集合，JSON 用新路径，已有文件不会覆盖。

```sh
python code/test_match/audit_quiet_future_mirror.py --directory training_history/c063_vs_c062_direct_s1hp_8751300_20261213 --a training_history/ppo_quiet_future_full16_32g_mb512_main_20261213/iter0012.pt --b training_history/ppo_quiet_future_control_32g_mb512_main_20261213/iter0012.pt --seeds 8751300-8751331 --out training_history/ppo_quiet_future_dev_20261213/audit_c063_vs_c062.json

python code/test_match/audit_quiet_future_mirror.py --directory training_history/c064_vs_c062_direct_s1hp_8751300_20261213 --a training_history/ppo_quiet_future_balanced_32g_mb512_main_20261213/iter0012.pt --b training_history/ppo_quiet_future_control_32g_mb512_main_20261213/iter0012.pt --seeds 8751300-8751331 --out training_history/ppo_quiet_future_dev_20261213/audit_c064_vs_c062.json
```

日志名后缀 p0/p1 表示 A 的座位，SDK 进程编号与实际座位一致。脚本核对每局 SDK 记录的入口、显式环境变量及 checkpoint 路径。C060 旧批次未按座位分开归档进程 stderr，无法从这些记录独立证明进程加载的文件内容。后续可在启动对战时设 `MVS_STDERR_SUFFIX=1` 并保留唯一的 `AB_SEARCH_SUFFIX_TAG`，方便另查逐局加载日志。

`pairs` 逐种子列出两局胜数和 A−B 血差均值。`summary.paired` 对各对均值再取平均。操作数按 SDK 指令统计，空操作记 HOLD，前 200 回合取编号 0–199。首闪中位数采用从零开始的回合编号，未放闪电的局另计，不参与中位数。

## C060 与 C061 回归

```sh
python code/test_match/audit_quiet_future_mirror.py --directory training_history/c060_vs_c061_direct_s1hp_8751200_20261213 --a training_history/ppo_quiet_future_full16_32g_20261213/iter0012.pt --b training_history/ppo_quiet_future_control_32g_20261213/iter0012.pt --seeds 8751200-8751231 --out training_history/ppo_quiet_future_dev_20261213/audit_c060_vs_c061.json
```

[64 局复核结果](../training_history/ppo_quiet_future_dev_20261213/audit_c060_vs_c061.json) 与[原统计](quiet_future_frozen_decisions_20261213.md)一致。原生回放全部复现，A 先手 0/32、后手 13/32，配对血差 −12.078125。A 双胜 0 个种子、双负 19 个、各一 13 个。最短 302 回合。双方各 28,082 个决策，首闪编号中位数均为 27，无缺失。C060 与 C061 全局分别建塔 3,000 和 6,141 次，前 200 回合分别为 1,171 和 2,265 次。原表列出的 HOLD、降级、闪电和偏转计数均逐项相符。

只在内存里分别篡改 checkpoint 路径、操作数、终局血量、终局标记、解析参数和回合编号，另测试缺失种子。七种异常均被拒绝，原对战目录未改动。
