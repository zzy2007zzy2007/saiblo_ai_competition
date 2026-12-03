# Small CNN 的 20 iter 反事实优势 A/B

日期 2026-12-03。先做 1 iter 接线检验，再从同一起点各续训 20 iter。离线 H16 的成本约为 H32 的一半，两者与独立长参考的误差相近。[离线及复测](plan_ppo_counterfactual_advantage_20261203.md)

## 配方

两臂从 E3 small CNN 无 Q 奖励续训的 `training_history/ppo_e3_vsep_g99_tierandom_noq_50x64_20261129/iter0050.pt` 恢复 actor 与独立 `vsep` critic。该 checkpoint 为 32 通道、6 层卷积、`head-mlp=64`，未保存 Adam 状态。两臂均新建 Adam，全量更新 actor 并沿用 `vsep`，GPU 更新用 fp32 board。保持 `gamma=.99`、`gae-lam=1`、`aux-lambda=0`、minibatch 1024、4 epochs、32 局/iter、最大 512 回合。动作类是 PPO 合法集 softmax `T=1`。建塔和闪电走 S1HP H32，升降级走原 catalog，S1HP 平局固定 `x` 以沿用此前反事实试验口径。每次只跑一臂，8 worker，使用 `code/run_logged.sh`。

用独立于 PPO 动作生成器的确定性散列，以 `(game seed, seat, round)` 作键，对每个真实决策以 `p=.005` 抽样。A 用整批 GAE 作为 95% 的 actor 损失、用同次抽中的行的 GAE 作为 5%。B 的同类抽样行使用 H16 短分支减 K=2 策略备选均值的优势。双方长短分支都走真实 PPO 加原选位。每个被抽中的局面模拟实际动作和两个独立抽取的合法类。重复操作复用分支，采样权重保留。每个分支按原座位顺序推进，非终局加折扣后的叶 critic，提前终局只累计实际奖励。按 rollout 更新前的权重冻结 actor 与 critic。分支 RNG 不消费实战生成器。两臂的 critic 回归、entropy、整批优势归一化、PPO KL 等指标沿用原训练；CF 优势也用整批 GAE 的均值和尺度。

## 实现与验收

1. 复用离线分支的同座位决策边界及计分。实现 default-off 的采集标记与 H16 估值，校验根局面未变。以 buffer 行依赖的同一 `(game_id, seat, round)` 对齐标记与估值，缺行、重复或非有限值直接报错。记录命中数、按座位和类的覆盖、估值及耗时。无标记行时回到整批 PPO 损失。
2. actor 的 5% 项在抽样子集上等权平均。实现为整批列上的等价样本权重；分母使用本 iter 总行数和全局抽中的行数，避免某些 minibatch 没有标记样本时改变配比。B 只替换该额外项的优势。原 actor GAE 项、critic 和 entropy 的归一化与更新路径保留。
3. 从同一起点跑两臂 1 iter 接线检验。比较类直方图、奖励、实战回放和 logp，核对 A/B 在各自更新前采样一致。B 需有非零标记数及实际 CF 差异，训练闸门通过。验收样本的权重不进入正式 20 iter。
4. 正式两臂同起点、同训练种子和相同迭代编号，各 20 iter，保留 checkpoint 与日志。最后以 A=反事实挑战臂、B=GAE 对照臂，用 `ab_search_modes.py --paired-sides` 跑 32 个新 seed 换边共 64 局。两臂用 top-1 动作类和训练相同的 S1HP 分类选位。登记正式配置编号，记录胜负、ΔHP、两座位读数和训练墙钟。

## 接线检验

两臂从同一 checkpoint 和 seed `20261205` 各采 8 局，每局上限 256 回合，进行 1 次更新。两臂在 4,096 次决策上重放出来的全部实战操作一致，动作类直方图、金币直方图和环境奖励一致。两臂均抽中 15 行，先手 4 行、后手 11 行。H16 执行 21 个去重分支，原始优势在 −0.790 至 +0.228 HP，标准差 0.210 HP。两臂的训练闸门均通过，CPU epoch0 logp 比率最大偏差均为 9.54e-7。初次运行的训练 JSONL 遗漏了 CF 字段，补齐后两臂从同一起点重跑确认。[实验日志](experiment_log.md)
