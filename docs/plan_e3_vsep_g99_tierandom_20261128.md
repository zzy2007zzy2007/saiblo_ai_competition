# E3/M48 动作类 PPO 续训：γ=0.99 + vsep + s1hp 随机平局

日期：2026-11-28。状态：待执行。

## 目标

从 `checkpoints/ppo_e3_s1hp_mlp_iter0150.pt` 续训动作类策略 50 iter，每 iter 64 局，位置仍由 s1hp 决定。验证较长回报视界和独立 critic 是否改善动作类策略，以及新 critic 能否取代 M48 搜索用的旧叶值网。s1hp 的**精确同分**位置改为按固定种子随机选择，避免按 x 排序造成固定偏向。

## 配方与控制

- 策略：`arch=small`、`head-mlp=64`，从 E3 继续更新完整策略；`critic=vsep` 新建独立 value CNN，不共享策略参数。
- `gamma=0.99`、`gae-lam=1.0`。E5a 从 E3 接 `vsep` 用过 λ=1.0；M14 的 λ=0.95 臂后来取消，因为 γλ=0.9405，有效视界仅约 17 决策。λ=1 时 critic 只作状态基线，待 critic 学稳后再考虑另做 λ 消融。
- 保持 E3 的 `aux-lambda=0.1`；不启用后续的探索、目标偏置或 L2 辅助奖励。原 checkpoint 无 `explore_state`，显式允许缺失；这些新机制的系数保持默认 0。
- `AZAI_S1HP_TIEBREAK=random`、`AZAI_S1HP_TIEBREAK_SEED=53`。动作类的采样方式按 PPO 原逻辑；位置平局随机只作用于 s1hp 分数精确相等的候选。训练种子 31。
- 64 局/iter、8 workers、GPU、`minibatch=4096`、`max-rounds=512`、每 10 iter 存档。`--iters-mode relative` 表示从 E3 再增加 50 iter，新 run 中的 checkpoint 编号是 10～50。
- `AZAI_PPO_V3_POS_MAX_MS=1500`，沿用 E5a 对 s1hp 的耗时容限。

## 执行与监测

通过 `code/run_logged.sh` 启动，输出到 `training_history/ppo_e3_vsep_g99_tierandom_50x64_20261128/`。逐 iter 检查非法动作、update 前 logp 对齐、KL/clip、entropy、HOLD/各类占比、critic 的 explained variance，以及训练速度和内存。异常时停止、诊断并从最近 checkpoint 续训；不与其他多进程评测重叠。

训练完成后记录最终 checkpoint、训练曲线与对 E3 的镜像对照。镜像 A 为新策略，B 为 E3；双方动作类采用同一种采样方式，双方位置均使用相同的 s1hp 随机平局规则。胜率和 Δhp 是强度主判据，局长只作辅助指标。

按 2026-11-28 的追加要求，先用中途的 `iter0020.pt`、`iter0030.pt` **分别**对 E3 起点做镜像。每组 `--games 32`，即 32 seed × 双座位 = 64 局，`--workers 4`。沿用先前动作类评测约定，`sample` 与 `argmax` 两种模式各测一组，且每局双方的模式保持相同；四组共用同一组新评测 seed 以便横向比较。两侧均设 `--pos-source s1hp`、`AZAI_S1HP_TIEBREAK=random`、seed 53，固定 `--rng-mode actor`。A = iter20/30，B = E3 初始。即使训练尚在继续，评测也只读取已写完的 checkpoint；最多同时运行一组 4-worker 对战，训练采集 8 workers + 对战 4 workers 的总并发预算不超过 16。

## 新 critic 作为搜索叶值网的独立验证

M48 当前用 `checkpoints/posnet_A_k5_m32.pt` 中较早的 value net。M52 已提供 `AZAI_LEAF_SRC=critic`、`AZAI_LEAF_CRITIC_CKPT` 接口，并实测旧 M14 F critic（γ=0.98、`vsep`）替换叶网后镜像 4/16、Δhp −4.31 ± 2.66；那只代表 M14 F 的 critic，不代表这次 E3 续训得到的 critic。`docs/m52_criticleaf_20261122.md` 还指出两套输出语义不同：旧网预测归一化终局血差，新 critic 预测未来 HP 差增量，已有 `hp_now + γ^Δ·V(leaf)` 换算实现。

对本次最终 checkpoint 做两类独立读数：① 在固定叶状态/同一批候选上核对尺度、排序与 M52 旧 critic 的差异，尤其是会不会系统性偏向建塔/降级；② 镜像 A/B 固定 **E3 动作类网、候选生成、搜索预算、随机种子与座位**，A 仅换成新 critic 叶，B 保留 M48 旧叶网。这样才能把叶网的增益和新动作类策略的增益分开。训练日志的 explained variance 只衡量 PPO 回报拟合，不能替代搜索中的决策内排序或实战结果。

M52 的臂脚本目前把 critic 路径写死为 M14 F checkpoint，需让它优先读取 `AZAI_LEAF_CRITIC_CKPT`，环境变量缺席时保持原默认值。先用真实引擎的一决策 smoke 核对载入的 ckpt、γ=0.99 和叶子计数，再在不改变 E3 菜单的前提下做换边镜像。注意本次训练仍有 `aux-lambda=0.1`：critic 拟合的是训练有效奖励，不一定严格等于原始 HP 增量；M52 的 `hp_now+γ^Δ·V` 是待实战检验的近似语义，不因 PPO `explained_var` 提高就自动成立。

### 2026-11-28 评测中发现的叶分口径修正

代码复核发现 M52 的 `hp_now` 来自**根节点**，所以旧式 `hp_now+γ^Δ·V(leaf)` 漏掉了模拟到叶子期间已发生的 HP 变化；同一决策的 `hp_now` 还是常数，不影响非终局候选排序。critic 预测的是从**叶子**往后的奖励增量，因此非终局叶至少应改为 `hp_diff(leaf)+γ^Δ·V(leaf)`；终局叶继续用真实 `hp_diff(leaf)`。这仍是近似式：若要严格匹配 γ<1 的根节点折扣回报，模拟路径上的每步 HP 增量也需要逐步折扣，现有搜索接口没有存该序列。先做这一处小修，配一个根/叶 HP 不同且 V 恒定的语义回归检查，再重跑叶网镜像；旧公式的 16 局只归档为无效口径的诊断数据。

## 解释边界

这次同时改变 γ、critic、每 iter 局数与 s1hp 平局规则，不能从单次结果归因到任一因素；结果若值得追踪，再做单变量消融。
