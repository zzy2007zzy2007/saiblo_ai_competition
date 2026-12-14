# PPO 对局回放采集接入计划（2026-12-03）

## 目标

为 PPO rollout 增加 opt-in 的 `--save-replays`，每个训练 iter 汇总一份兼容 `replay_min` 的 RPLS shard，路径为 `<run_dir>/replays/iterNNNN.rpls`。默认关闭时保持现有训练/采集路径和行为不变。回放只记录经过现有合法性守卫并实际提交到 C++ facade 的有序双方操作；动作类与位置层由同一 collector 钩子覆盖。截断局按实际已完成回合记录，不伪造终局或未提交操作。

## 实施步骤

1. 在 `collect_game_policy` 增加关闭默认的 replay 开关。仅开启时逐回合收集双方 `Operation.to_protocol_tokens()`；记录点放在 `can_apply` 通过且 `apply_operation_list` 返回之后。按 `state.round_index` 保序并使用 `None` 分隔两侧，维持正常、空操作和最大回合截断局的真实语义。
2. 将 replay 记录作为每局汇总中的可选字段从 worker 返回，覆盖 copy、prealloc shm/stream 和单进程 `collect`，不把它塞入 RolloutBuffer，也不依赖行 buffer 的布局。
3. 主进程在 iter 完成后将 seeds、game_id、ops_history 经 `replay_min.encode_game` 编码，并用 `ShardWriter` 写一个 iter shard；采用同目录临时文件，成功关闭后原子替换目标文件，异常清理临时文件。provenance 写入 run 名和 iter。
4. 在 PPO v3 trainer 和复用 collector 的独立位置 trainer 增加默认关闭的 `--save-replays`，在每次 collect 后由主进程统一保存；不额外引入 speculative MCTS 动作记录。
5. 做单进程小样 smoke：开关前后同 seed 的 rollout 行/动作和统计一致；读回 shard 并比较 `encode_game` history；使用官方 C++ facade 重放，核对终局以及回合数。检查截断记录和输出清理。

## 主要风险与边界

- replay 格式要求每局至少一个已处理回合；空回放不写 shard。
- C++ facade 的 operation tuple 与 SDK 协议 token 在 op 参数形状上必须一致；通过对照 `Operation.to_protocol_tokens()` 和 `replay_min` 真引擎重放确认。
- 单局逐回合记录的额外内存只在显式开启时存在；worker 仅回传轻量 replay metadata，动作行数据仍走原有 buffer 传输路线。

## 验证记录（2026-12-03）

使用项目的 `pytorch-gpu` Python。以下命令列出 CLI 实参。为减少与外部对战的并发，PPO v3 的两次小样在主进程同步执行 worker 逻辑。

1. CLI `--help` 显示 `--save-replays`。
2. 默认关闭 / copy 路径：
   ```powershell
   D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py `
     --iters 1 --games-per-iter 1 --workers 1 --max-rounds 4 `
     --device cpu --train-scope head --buffer-mode copy --collect-only `
     --out-dir _tmp/ppo_replay_copy_off
   ```
   完成 1 局、8 决策，类别直方图 BUILD_BASIC=4、HOLD=4；`replays/` 不存在。
3. 开启 / prealloc stream 路径：
   ```powershell
   D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_v3_train.py `
     --iters 1 --games-per-iter 1 --workers 1 --max-rounds 4 `
     --device cpu --train-scope head --buffer-mode prealloc --prealloc-ipc stream `
     --collect-only --save-replays --out-dir _tmp/ppo_replay_prealloc_on
   ```
   完成 1 局、8 决策，类别直方图与默认关闭臂相同；预分配指纹核对 1 局通过。生成 `replays/iter0000.rpls`，RPLS reader 读到 1 局、seed=0、4 回合、4 个 op；provenance 含 run_name、iter、config_id、seed0、created_at、截断数。
4. 单 Python 进程 C++ facade smoke（不创建 worker）：seed=234567、game_id=300、max_rounds=4；相同 generator 分别采集 `record_replay=False/True`。8 行的 class/op/logp/round 逐条相同，采集时的逐回合 `state_record`/sha1 相同。history 经 `encode_game`/`decode_game` 逐条相同；用官方 C++ facade `replay_rounds` 重放后，4 个回合的完整状态记录和 sha1 均逐位相同，最终 round_index=4。该局被正确标记 `terminal=False,truncated=True`。随后写临时 shard 并由 `ShardReader.get_game(game_id=300)` 读回 seed 与 history 相同。
5. 同进程自然终局 smoke：seed=234567、game_id=301、max_rounds=512、`record_replay=True`；自然终局于 243 个 advance rounds，hp=[0,1]、winner=1。编解码后由官方 C++ facade 重放，243 个逐回合全状态记录和 sha1 逐位相同，最终回合号相同。

6. 独立位置训练 CLI 小样，训练座位用位置网选位，另一座位用启发式选位。seed=20261145、4 回合、1 局、1 worker、1 epoch、batch=4。
   ```powershell
   D:/anaconda3/envs/pytorch-gpu/python.exe code/my_ai/az_intent/ppo_position_train.py `
     --class-ckpt checkpoints/ppo_e3_s1hp_mlp_iter0150.pt `
     --out-dir _tmp/ppo_position_replay_on --iters 1 --games-per-iter 1 `
     --workers 1 --max-rounds 4 --seed 20261145 --device cpu `
     --epochs 1 --minibatch 4 --save-replays
   ```
   成功更新 `n_position=2`，非法数=0；生成 `replays/iter0001.rpls`。打开 shard 得到 seed=20261145、game_id=0、4 回合；按相同初始化重采后，2 个 `pos_active` 决策的实际提交 ops 与 history 相符。`replay_rounds` 在真 C++ facade 上重放，4 个逐回合完整状态记录与 sha1 和采集 trace 逐位一致，截断时 hp=[50,50]、round_index=4。
