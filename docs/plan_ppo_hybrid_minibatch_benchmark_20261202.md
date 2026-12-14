# PPO hybrid minibatch 吞吐与稳定性基准计划（2026-12-02）

## 目标

在同一批真实游戏 rollout、同一初始 hybrid 策略与同一 PPO 配置下，比较 minibatch 128、512、1024、2048、4096 对单 epoch 更新速度、CUDA 显存峰值和策略更新稳定性的影响。该测试只选更新批量，不是训练强度或对战结论。

## 固定实验条件

- 初始策略：已完成的 lambda=1 hybrid 训练 `training_history/ppo_hybrid_b3_catalog_lam1_32g50i_20261202/iter0050.pt`；每个批量候选重新加载这同一 checkpoint，并新建 PPOTrainer/Adam，避免串行候选继承权重或优化器状态。
- Rollout：一次 C++ facade 真实自对弈，32 局、最多 512 回合、catalog 位置、6 个 worker、fp16 board，生成后保存并由所有候选共用。seed 按训练的下一批规则固定为 `20261202*1,000,000 + 50*1,000 + game_index`。
- 固定 PPO：hybrid `M=0`、无 RoPE，full scope，独立 `vsep` critic，`gamma=.99`、`gae_lam=1.0`、`aux_lambda=0`，相同 lr/clip/entropy 参数，单 epoch。
- 更新设备：CUDA；每个候选前后同步 CUDA，峰值统计只围绕 update，更新计时包含 buffer 向设备传输。CUDA cache 在每组前清理，记录 allocated/reserved 的峰值。
- 顺序：128（基线）、512、1024、2048、4096。候选顺序运行、同一 observation buffer、同一 trainer RNG seed；4096 若 OOM 则记录失败、清 cache 后继续（如无法恢复则停止并报告）。

## 记录指标

每组记录样本数、实际 minibatch/optimizer step 数、秒数、决策/秒、CUDA 峰值 allocated/reserved、epoch0 ratio 最大偏差、approx KL、clip fraction、grad norm，以及更新前后同一 buffer 上的精确 masked categorical KL（old policy → updated policy）。如果 buffer 行数小于设定批量，明确记下实际批量由实现夹到数据量的情况。

## 产物与判读

- 一次性 benchmark 脚本放在 `code/test_match/`，不改训练器生产默认值。
- 用 `bash code/run_logged.sh <实验名> <命令...>` 运行；Rollout buffer、初始 checkpoint 引用、逐组 JSON 和原始输出保存在独立 `training_history/ppo_hybrid_minibatch_benchmark_20261202/` 目录。
- 吞吐和稳定性分开陈述。较大的 minibatch 可能减少 optimizer step、提高吞吐，却改变单 epoch 梯度更新幅度；不把更快直接称为更好。若出现显存不足、KL/clip 异常或 epoch0 ratio 闸门失败，如实报告。

## 前置条件与限制

开跑前确认 lambda=1 正式训练已完成、CUDA 空闲、进程预算可容纳 6 个 rollout worker。只比较单 epoch，不能推断 4-epoch/50-iteration 训练最终表现；只用一个 checkpoint 和一个 rollout，也不构成统计棋力实验。

## 实测结果（2026-12-02）

基准使用 lambda=1 训练的 `iter0050.pt`（SHA-256：`30af894a0de37e8e58cc0af696bcfd35adba95c4ef06b59290b8c1a4859d1898`）。一次 C++ 收集 32 局（皆终局、非法 0），共 27,624 决策；实体数 max/p95=18/14。所有候选从同一 checkpoint 各自重载、各自创建新 Adam、各用同一 trainer seed，并重放完全相同的已保存 buffer。表中 elapsed 是**同步 update 时间**，吞吐仅计 PPO 决策行；allocated/reserved 峰值均在 update 周围重置后读取，包含 rollout buffer 到 CUDA 的传输。单位为 GB（十进制）。

| Minibatch | Adam steps | Update s | 决策/s | 峰值 allocated / reserved GB | approx KL | clip frac | grad norm | exact masked KL（初始→更新后） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 216 | 7.83 | 3,529 | 1.53 / 1.65 | 0.001100 | 0.009702 | 9.85 | 0.000894 |
| 512 | 54 | 6.66 | 4,150 | 2.12 / 2.52 | 0.000761 | 0.003982 | 7.02 | 0.000634 |
| 1,024 | 27 | 6.66 | 4,150 | 3.14 / 3.80 | 0.000656 | 0.002968 | 7.23 | 0.000768 |
| 2,048 | 14 | 6.57 | 4,207 | 5.17 / 6.39 | 0.000194 | 0.000507 | 4.75 | 0.000405 |
| 4,096 | 7 | 72.00 | 384 | 9.23 / 11.55 | 0.000189 | 0.000579 | 6.14 | 0.000289 |

更新前 CUDA ratio 偏差每组相同，为 `4.98e-5`（rollout 的旧 logp 来自 CPU；这是跨设备数值漂移读数，不是 PPO 更新后的 drift）。五组均完成且没有 OOM。4096 的 allocated/reserved 超过 RTX 5060 Laptop GPU 标称 8.15GB，而耗时从 2048 的 6.57 秒升至 72 秒；这与 WDDM 显存超额/分页一致，但成因是推断而非直接测得。

128→512 的吞吐提升约 18%。1024 与 512 基本同速，峰值 allocated 多约 1.0 GB。2048 相比 512 只快约 1.4%，峰值 allocated 多约 3.0 GB。下一组长训练优先试 512，因为它已达到这次短测接近最高的吞吐，并留有更多显存余量。512 每个 epoch 的 Adam 步数从 216 降到 54。各组的 KL 和 clip 比例都低，同样跑一个 epoch 时更新步数不同，长期稳定性和棋力仍需通过多轮训练与对局验证。

完整命令、原始输出、1.032GB rollout buffer 与 JSON 指标：`training_history/runs/20261202_163626_ppo_hybrid_minibatch_benchmark_20261202/` 和 `training_history/ppo_hybrid_minibatch_benchmark_20261202/benchmark.json`。
