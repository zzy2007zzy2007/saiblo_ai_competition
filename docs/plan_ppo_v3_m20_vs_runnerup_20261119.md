# M20 计划：把 PPO 策略接成 SDK 协议 AI，量它打**亚军**的胜率

> 时间：2026-11-19 / 分支 `feat/rollout_search_20261021`
> 上游：`docs/ppo_v3_m18_wide_20261119.md`（容量不是瓶颈）、`docs/ppo_v3_m19_stage1_gap_20261119.md`
> 交付：`docs/ppo_v3_m20_vs_runnerup_20261119.md`

## 1. 要回答的问题（一句话）

**PPO（`m5_long/iter0200`，in-process 对 `rule_v4` 84.4%）在契约赛的**真对手**（亚军
`ai_cpp_lure_v4.exe`）面前到底是什么水平？** 这是我们第一次把 PPO 拿到**外部标尺**上量。

已有读数（全部 `_us_vs_external.sh` 同源 harness，16 局 = seeds 7..14 × 2 座位）：

| 臂 | 对手 | 结果 |
|---|---|---|
| 搜索家族（现役部署 `az_bridge_ai.py`） | 亚军 C++ | 1W-31L / 0W-16L / 4W-11L（三次批次） |
| 搜索家族 | `rule_v4`（Python `rv4_pkg`，作者参赛 AI 排 16/50） | 饱和/偏强 |
| **PPO** | `rule_v4` | **84.4%**（in-process，`eval_ppo_v3_vs_rv4.py`） |
| **PPO** | 亚军 | **从未测过** ← 本任务 |

成本对照：PPO 一局 ~1-2 min（搜索 31-38 min）⇒ 16 局 ~10-20 min ⇒ **当前性价比最高的测量**。

## 2. 桥接设计（`code/test_match/ppo_bridge_ai.py`）

**不重写协议层**：`code/test_match/ppo_v3_ai.py`（2026-11-18，为 M2b 写的 PPO SDK 适配器）
已经把最难的一块做完了 —— 影子局面 + 每回合 `state_to_text` 对拍 + 长度前缀收发；
它在 M2b/M2c 已经跑通过（`match_results/ai*_ppo_v3_ai_seed*.stderr.log`：`mismatch=0`
`illegal_total=0` `terminal=True`，只是当时 ckpt 是未训练的 `m2a_v2/iter0005`）。

所以 `ppo_bridge_ai.py` = **评测口径封装**（薄壳），只做三件事：

1. **环境变量契约**（任务书要求的三件）：`AZAI_PPO_CKPT` / `AZAI_PPO_POS_SOURCE` / `AZAI_PPO_MODE`；
   外加 `AZAI_PPO_POS_MAX_MS`（默认 2500 ⇒ 写进 `AZAI_PPO_V3_POS_MAX_MS`）。
   `AZAI_PPO_MODE=sample|argmax` ⇒ 映射到既有的 `AZAI_PPO_TEMP`（`sample` ⇒ 1.0 = 按策略概率采样，
   `argmax` ⇒ 0 = 贪心），**显式给的 `AZAI_PPO_TEMP` 优先**（诊断用）。
2. **默认值**：ckpt = `training_history/ppo_v3_m5_long/iter0200.pt`，位置层 = `s1hp`（部署口径，M10/M11）。
3. 启动时把实际生效的配置打一行 stderr（逐局日志里可核对），然后**原样委派** `ppo_v3_ai.main()`。

⚠️ 顺序纪律：`AZAI_PPO_V3_POS_MAX_MS` 必须在 `my_ai.az_intent.ppo_v3_pos` **被 import 之前**
写进 `os.environ`（那个模块在 import 时就把 `POS_MAX_MS` 读成模块常量），所以本文件**先设 env，
再 import** `ppo_v3_ai`。stdout 的协议流保护（`sys.stdout = sys.stderr`）由 `ppo_v3_ai` 在
import 时完成 ⇒ 本文件**不能**先动 `sys.stdout`（否则 `_PROTO_OUT` 会指到 stderr，整局腐坏）。

## 3. 自检（**先做，否则读数不可信**）

| 检查 | 设计 | 通过判据 |
|---|---|---|
| **A=B 对称性** | `ppo_bridge_ai.py` vs `ppo_bridge_ai.py`，4 局（seeds 7 7r 8 8r） | 胜率 ~50%；`mismatch=0`、`illegal=0`、两边都 `terminal=True` |
| **协议对拍** | 每局 stderr 的 `mismatch` | = 0（否则影子局面与裁判分歧） |
| **对照标尺** | `ppo_bridge_ai.py` vs `rv4_pkg`，8 局（seeds 7 7r 8 8r 9 9r 10 10r） | 70-90%（in-process 84.4%）；<60% 或 >95% ⇒ 先查桥接 |

## 4. 主测量

16 局 = seeds `7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r`（`7`=我们 P0，`7r`=镜像），
对手 = 亚军 exe `其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe`。
驱动 = `_us_vs_external.sh` 的**副本** `_m20_ppo_vs_external.sh`（**不改原脚本**），`--ai0` 改指
`ppo_bridge_ai.py`，`JOBS=6`（≤16 python 进程）。读数：胜率、W-L-D、每局墙钟、每决策 p50/p95、
illegal、我方动作分布（24 类直方图）。

## 5. 判据（预先登记，别事后改）

| 观察 | 判读 |
|---|---|
| PPO ≥7W（明显好于搜索 4W-11L） | **PPO 已超过整个搜索家族**（重大结论） |
| PPO ~1W-15L 级 | PPO 与搜索同级，都远不如亚军 ⇒ 该研究"亚军强在哪"（看 replay） |
| PPO 0W-16L | 比搜索更差 |

## 6. 纪律

* 不改 `az_bridge_ai.py` / `Ant-Game` / 引擎 / 老管线；新文件全在 `code/test_match/`；
* 总 python 进程 ≤16、`JOBS≤6`（每局 = 裁判 + 我们 + 对手）；
* 主测量用 `bash code/run_logged.sh <名> <命令>`；增量提交。
