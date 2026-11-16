# 老 PPO 管线复用评估（2026-11-15，纯读代码 + 文档，不跑训练）

> 上游：[`plan_rl_pipeline_20261115.md`](plan_rl_pipeline_20261115.md) §3 第 2 条「老 PPO 管线复用评估」。
> 只读复核对象：`code/my_ai/ppo_train.py`（955 行）、`code/my_ai/_eval_worker.py`、`code/my_ai/decoder.py`、
> `code/my_ai/network.py`、`code/my_ai/agent.py`、`code/my_ai/leaderboard.py`、`docs/ppo_experiment_plan.md`、
> `docs/ppo_position_optimization.md`、`docs/ppo_position_true_optimization.md`、
> `docs/action_net_retrain_index_raw.md:52-59`、`docs/rl_survey/h_actor_critic_family.md:91`。
> 另外顺手对照了**新管线要用的** `az_intent/az_selfplay.py`、`az_intent/qmlp_leaf.py`、`az_intent/mcts.py:46` 与 `code/cpp_engine`。
> 本文所有行号以当前 HEAD（`0692242`）为准；历史结论一律标明出处，未跑任何训练/对局。

---

## 0. 一句话判断（先给）

**工程骨架值得复用（约一半），策略通路基本要重写（另一半）；而"老 PPO 判死刑"这条结论本身不成立**——
它的证据链里既有当时没被发现的实现 bug（§7 的 B1/B2/B3），也有三次"负结果"被当成"算法不行"的误归因（§5）。
⇒ 新管线应该 **抄 `ppo_train.py` 的主循环/GAE/对手池/存档日志，重写 rollout 采集层与 logπ-动作通路，
不要继承位置通道那套 aux/MSE/REINFORCE 的历史包袱**。

---

## 1. 老 PPO 的动作空间到底是什么

### 1.1 事实：**多头 = 多动作组（不是单动作）**

| 问题 | 事实 | 证据 |
|---|---|---|
| 类怎么选 | 每个 head 一个 24 维 softmax（0-15 塔型 / 16 降级 / 17-20 超武 / 21-22 基地 / 23 HOLD）；`temperature>0` 时 **z-score 后按 T 采样**，`T=0` 时 argmax | `decoder.py:343-357`；`network.py:149`（`NUM_CLASSES=24`） |
| 位置怎么选 | 对**该 head 选中的类**对应的 `action_map[channel]` 那个 19×19 通道，在**合法格 mask 内**做 z-score（legal 格上求 mean/std）+ `pos_temperature` 采样；`T_pos=0` → argmax | `decoder.py:231-274` |
| 是否多动作组 | **是**。`decode_network_output` 逐 head 解码，最多产出 3 个 Operation 组成一个 bundle（`--num-heads` 默认 3）；本回合执行整个 bundle | `decoder.py:511-529`；`agent.py:92-134` |
| 采样/argmax 在哪 | rollout：`_eval_worker._ppo_rollout_and_save` 传 `temperature=args.temperature`（默认 1.0）、`pos_temperature=args.pos_temperature`（默认 0.0）；评估：`eval_temperature=0.0` → argmax | `ppo_train.py:649-659`、`:484-486`；`_eval_worker.py:60-62` |
| logπ 怎么拼 | `logπ(a|s) = Σ_head logπ_head(class_head) [+ Σ_head logπ_pos]`——**所有 head 求和成一个标量**，一个 timestep 只有**一个** advantage | `ppo_train.py:161-202`、`:222-264` |

> ⚠️ 关键结构事实：多头是"一个 ratio、一个 A、三个头的 logp 相加"，**没有 per-head 信用分配**。
> 这在文献里正是 AlphaStar 明确要避开的形态（"假设 action type / delay / 其它参数相互独立，分别更新"，
> `rl_survey/h_actor_critic_family.md:409-413`）。

### 1.2 新计划要的是「单动作」

`plan_rl_pipeline_20261115.md:22-28`：动作 = 单动作（类 × 位置），类 = 策略头采样、位置 = 位置网 `action_map[类]` argmax/采样，**不做多动作组**。
⇒ 这**简化**了老管线的最大隐患：单动作下类分布是 24 路带 mask 的 categorical（文档实测"24 类 softmax 平滑"，
`docs/ppo_position_optimization.md:81-83`），没有多头相加带来的 ratio 方差叠加。

### 1.3 两处"采样了但没执行"的隐性污染（老代码遗留，新管线必须钉死）

| # | 现象 | 行号 | 后果 |
|---|---|---|---|
| a | `sampled_class_out.append(class_id)` 发生在**合法性检查之前**；类不合法时该 head 直接 `return None`（本回合不出招），但采样到的 class 已经被记录并进入 logπ | `decoder.py:359-363` | 被奖励的是"一个没执行的动作" |
| b | 即使 head 产出了 op，若 `state.can_apply_operation` 拒掉，op 不入 bundle，但 class/position 仍被记录 | `decoder.py:520-523` | 同上；HOLD 密集时这类样本占比不低 |

---

## 2. 策略网 / 价值头结构

### 2.1 起步 ckpt：`score_distill_20260714_191151/final.pt`

- 实际命令在 `docs/训练指令.txt:11-12`：
  `python code/my_ai/ppo_train.py --rollouts 200 --workers 12 --temperature 1.0 --generations 1000 --eval-every 10 --save-every 1 --no-bn --checkpoint training_history\score_distill_20260714_191151\final.pt`
  ⇒ **`--no-bn`**、**未给 `--num-heads`（=3 头）**、起点是 **2026-07-14 的「分数回归蒸馏」网**（逐格 SDK 启发式评分当软目标，见 `action_net_retrain_index_raw.md:43`）。
- ⚠️ 该 ckpt 目录**已不在磁盘上**（`training_history/score_distill_20260714_191151` 不存在）。
- 加载器只认 `model_state` / `mean`（`ppo_train.py:320-342`），**不认三网 ckpt**（`class_state`/`pos_state`/`value_state`）⇒ 现役部署 ckpt 一个都载不进去（见 §6「要改 C6」）。
  实测（本次 `torch.load` 逐 key 核对）：`checkpoints/posnet_A_k5_m32.pt`、`grafted_sdk_A_vsearch.pt` 只有三网 key、**没有 `model_state`** ⇒ 老加载器直接 `ValueError`；
  能载的是 `distill_phold10.pt`（`model_state`+`mean`）、`gen_0120_model.pt`（`model_state`+`mean`，`num_heads=1`、`no_bn=True`）。

### 2.2 价值头：**无界裸线性**（不是 tanh），且与策略**共享骨干**

- `network.py:207-237` 原文注释：「Value head — bare linear output (no Tanh). The value target (discounted sum of HP differences) can exceed [-1, 1], so Tanh would cap ... and inflate GAE error.」
- 改动来由：commit `800551f`（2026-08-02）"value_head: remove Tanh so value target (±50 HP) is representable"。
- 结构：`state_emb = concat(board_emb(gap), stats_emb)` → `Linear(128,64)+ReLU+Linear(64,1)`；**骨干与策略头共享**（同一个 Conv+6×ResBlock）。
- ⚠️ 文档不一致：`ppo_experiment_plan.md:33` 写"输出经过 Tanh 归一化到 [-1, 1]"，`project_history.md:284` 也写"value 标量（tanh）"——
  **两处都是过期口径**，以 `network.py:207` 为准（`cpp_engine_rewrite_research.md:41` 已纠正过）。

### 2.3 位置通道怎么进策略优化：三段历史的最终形态

时间线（git 可查，全部在 2026-08-02 → 08-03）：

| 阶段 | 做法 | commit | 结果 |
|---|---|---|---|
| ① 位置**进 ratio**（raw / z-score / 固定 ÷100 / +entropy 四种） | `ratio = exp(new_logp_cls+pos − old_logp_cls+pos)` | `68ac699`（记录负结果） | **KL 184063、entropy 崩到 0.23**，`rollouts=40` 也一样 ⇒ 判"位置进 ratio 本质不稳" |
| ② aux `-logp`（BC 式，无 advantage） | `L_pos = −log softmax(masked action_map[class])[x,y]` | `87c4b3b`（`8bc34d0`） | 被用户否：只强化被采样的那一格，过拟合行为策略轨迹 |
| ③ trust-region **MSE**（整张 action_map 对行为策略） | `λ·MSE(action_map_new, action_map_old)` | `21d910c`（`69109fa`） | 稳（KL 5.1→0.49），但**梯度只有 e-6 量级**，等于"不优化" |
| ④ hard `-logp` + MSE 双项 | 上两者相加 | `4640a0b`（`6ad6a63`） | KL 6.35→1.66-2.18，稳，但 hard 项仍无 advantage |
| ⑤ **当前 HEAD 的形态**：REINFORCE 式 `−Σ logp_pos·A` + MSE 信赖域 | `compute_pos_reinforce_loss` + `compute_pos_mse_loss` | `b2140a9`（`b9f39c7`） | KL 4.6→0.77（`--num-heads 1`），pos_reinf 正负交替 ⇒ 终于有 advantage 区分 |

⇒ **位置通道当前既不在 ratio 里，也只拿到"辅助损失级的"梯度**；它从来不是一个被正常 PPO 优化的因子。

### 2.4 位置 logp 的两处口径不一致（复核发现，见 §7 B4）

- rollout 采样分布 = **legal 格上 z-score**（`decoder.py:256-259`）；
- 训练时 `compute_pos_log_probs` 用的是 **raw/100 固定缩放**（`ppo_train.py:237`、`:252-253`）；
- 而 npz 里 `pos_record[:,:,3]` 存的那个 rollout logprob（`_eval_worker.py:116`）**训练根本不读**。
⇒ 训练优化的是"另一个分布"的 logπ。`decoder.py:244-249` 的注释记着 2026-09-17 已把 ÷100 换成 z-score（因为 ÷100 让位置采样近似均匀），**但 `ppo_train.py` 里的 ÷100 没跟着改**。

---

## 3. GAE / 奖励口径

### 3.1 主奖励 = 逐回合**血差增量**（新计划要的那个，已经是现成的）

```python
# _eval_worker.py:141-145
reward = (hp_opp_prev - hp_opp_now) - (hp_us_prev - hp_us_now)
```
- 单位：**HP**。平局/无伤害 = 0。
- 每回合（`state.resolve_turn` 之后）一条，`MAX_ROUND=512`（`SDK/utils/constants.py`）。
- 无胜负 ±1 终局奖励、无人工 shaping 项（`--lambda-shape` 默认 **0**，`ppo_train.py:386-389`）。

**关键定量事实（本次复核新发现，直接改掉计划的 §2 决策）**：`BASE_HP/INIT_CAMP_HP = 50`，
基地血量**只减不增**（`SDK/backend/engine.py:1557` 与 `cpp_engine/src/game.cpp:1704,1709` 都是 `hp -= 1`；全仓库无对基地的 `hp +=`）。
⇒ 单回合 `r_t` 是小整数（一次蚁命中 = 1），**整局回报严格有界**：
`Σ_t r_t = hp_us_final − hp_opp_final ∈ [−50, +50]`。

这条推翻了 `h_actor_critic_family.md:431,534` 的"血量差无界（±数千）⇒ γ=1 会让值目标爆炸 ⇒ 必须 PopArt"：
那个"数千"来自**亚军 sim 值网的输出尺度**（`value = out*1750.3 + 10481.8`，`checkpoints.md:255`），不是我们的 HP 尺度。
**结论：我们的奖励天然有界，γ=1 + GAE(λ=0.95) 是安全的，不需要 PopArt / transformed Bellman。**

### 3.2 GAE 实现（干净、可直接搬）

`ppo_train.py:51-79`：标准 GAE(λ)，反向累加，`V(s_T) = 0`（隐式终局自举）。
`γ=0.99`、`λ=0.95`（`:400-403`）。游戏末回合是真终止（512 回合后按血差判胜），**不需要 Pardo 式截断 bootstrap**。

参数问题：γ=0.99 ⇒ 有效视界 ≈ 100 回合，而一局最多 512 回合（`h_actor_critic_family.md:244-247` 的推算）。
新管线若要"整局视野"，γ 应取 **0.995–1.0**（奖励已证有界，γ=1 可用）。

### 3.3 做过的 shaping：potential-based（Φ=V），但**等于空操作**

`_eval_worker.py:161-169`：`r'_t = r_t + λ(γV(s_{t+1}) − V(s_t))`，λ 默认 0。
GAE 原文 §4 的等价性（`h_actor_critic_family.md:290-291`）说明：**以 Φ=V 做 shaping ≡ 对 δ_t 做 (γλ) 折扣和** ⇒ 在带 critic 的实现里精确抵消。
⇒ 这个旋钮从设计上就是废的；新计划要的"Q 网优势 shaping"是**另一件事**（Φ=Q−Q(HOLD) 不是 V），不能拿老代码这段当基础。

### 3.4 新计划要的 Q shaping：接口对得上，但**量级很弱**（必须先算清楚）

- 现成网：`checkpoints/qmlp_leaf_stats42_search.pt` = `stats42 + action24 → 128 → 128 → 1`，25k 参数，**无 board**，
  标签 = 搜索 Q（`qmlp_leaf.py:67-102`、`docs/qmlp_leaf_stats42_20261115.md:56-67`）。
- 它天然支持"`Q(s,a) − Q(s,HOLD)`"：`action_vec([])` = 类 23 onehot（`qmlp_leaf.py:53-64`、`:21`）。
- **但动作层信号很弱**（已有实测，别重复踩）：
  - 决策内 R²_内 = **+0.2048**、排序 ρ = +0.350、top-1 **45.8%**；
  - 单动作 Q 的决策内 std = **0.0163**（值网单位，1.0 = 20 HP ⇒ **≈0.33 HP**）；
  - 跨候选 `ΣQ` std = 0.0796 ⇒ λ=0.1 只注入约 27% 的动作信号（该文档 §5 全表）。
  ⇒ 若把 shaping 写成 `λ·(Q−Q(HOLD))`，要和"一次蚁命中 = 1 HP"的主奖励同量级，**λ 需要放大到 1–5 档并用 ×HP_SCALE 换算**，
  否则 shaping 恒等于噪声级；而 λ 一大就会像 qmlp 叶子项那样把策略推向"更保守/HOLD"（同文档 §7 第 3 条：HOLD +4-7pp、建塔 −9-16%）。
- ⚠️ qmlp 的 action24 **只有类、没有位置** ⇒ 它**无法**给"同类不同格"提供 shaping（要做位置 shaping 得换 §8 的接口）。

### 3.5 一条更重要的判断：Δhp 奖励的"动作分辨力"极低，优势靠 critic 从 s_{t+1} 里来

`docs/qnet_delta_hp_20261112.md` 的实测（`experiment_log.md:14885`）：以 Δhp 为标签时
**只吃动作 R²(A)=+0.0001、只吃局面 R²(S)=+0.0593、动作增量 +0.0029**。
⇒ 单步 Δhp 几乎不含"这个动作好不好"的信息；PPO 的 A_t 之所以能区分动作，是因为 `V(s_{t+1})` 会变。
**所以 critic 质量 = 这件事的命门**，而不是 shaping。这与计划 §2 第 4 条"解冻现役值网当 critic"的直觉一致，
但现役值网有个硬伤（见 §6「要改 C2」）：它的标签是 `clip((hp_us−hp_opp)/20, ±1)`（`mcts.py:46`）⇒ **领先 20 HP 以后输出饱和**，
GAE 在"已经赢定"的局面里拿不到任何梯度。

---

## 4. 主循环 / 对手池 / 采样

### 4.1 主循环骨架（`ppo_train.py:621-947`，七段，清晰）

`7a rollout` → `7b 读 npz` → `7c GAE + 优势归一化` → `7d PPO 多 epoch 更新` → `7e 榜单挑战 + 胜率评估` → `7f CSV/表格日志` → `7g/7h 存档（含中断档）`。
每轮都是"采一批 → 用完即弃"的严格 on-policy；`start_iter` 可从中断 ckpt 续跑（优化器状态不恢复，`:601-603` 明确写了）。

### 4.2 rollout 怎么采

- 任务 = `(params, opp_params, seed, rollout_dir, temperature, ...)`，**把整条参数向量 copy 给 worker**；
  worker `_ppo_rollout_and_save` 自己 `create_model` + `set_parameters_from_vector` 重建网（`_eval_worker.py:54-70`）；
- 一局跑 `MAX_ROUND` 步，每步存：`board/stats/action_classes/action_maps(z-score head logits)/pos_record/pos_mask/values/rewards`，
  写 `ppo_seed{seed:06d}.npz`（`_eval_worker.py:171-186`）；主进程再逐个 `np.load` 回来（`ppo_train.py:668-674`）；
- 座位 `our_player = seed % 2`（`:72`），seed = `42 + i + it*10000`（`ppo_train.py:648`）——**同 iter 内不同对局只差 seed，天然换座位**。

### 4.3 多进程怎么起

`mp.Pool(args.workers)` 每 iter 复用；提交用 `run_tasks`（`starmap_async` + 2 s 轮询，为了 Windows 下 Ctrl+C 能中断，`:455-472`）。
worker 侧固定 `CUDA_VISIBLE_DEVICES=""`、`OMP/MKL_NUM_THREADS=1`、`torch.set_num_threads(1)`（`_eval_worker.py:42-47`）——**纯 CPU 推理**。
评估另起一个 `mp.Pool(min(workers,8))`（`:481`、`:507`）。
> 与仓库纪律("总进程 ≤16，8-12 比较合适")的关系：`--workers 12` + 评估时再开 8 = 峰值 20 进程，**老代码这里有超配风险**。

### 4.4 对手池（LB challenge）= 三层用法

| 用途 | 调用 | 行号 |
|---|---|---|
| ① rollout 对手 | `get_opponents_adaptive(k = min(lb_max_size, max(1, rollouts//2)))`，然后 `opp = opp_list[i % len(opp_list)]` 轮转 | `ppo_train.py:636-649`、`leaderboard.py:156-177` |
| ② 进池挑战 | 每 iter 一次 `add_candidate(it, params, match_fn=_vs_lb)`：**只打 rank1、只打 6 局**、`>0.6` 才插入其上（`max_challenges=1`） | `ppo_train.py:827-849`、`leaderboard.py:44-100` |
| ③ 评估 + 自适应 λ | 每 `eval_every` 轮：k 个 LB 对手、`eval_games` 局，然后 `update_lambdas(wr_by_gen)`（高斯核 σ=0.25，动量 0.3）让每个对手被采到 ≈50% 胜率 | `ppo_train.py:851-877`、`leaderboard.py:179-199` |

- 冷启动：把**初始模型自己**放进池（`ppo_train.py:582-584`）⇒ 第 0 轮就是自对弈。
- 池里存的**只有参数向量**（`state_dict` 把 `params` 序列化成 list，`leaderboard.py:214-228`）⇒ 池成员**只能是"我们的网"**。
- ⇒ **老管线没有外部锚**：对手全是自家历史快照，`--no-lb` 的"固定对手"也只接受 `--opp-checkpoint`（另一个自家网）。
  这正是新计划 §2 第 3 条要补的东西（rule_v4 锚 + arena）。

### 4.5 存档 / 日志

- ckpt：`{model_state, mean(=参数向量), iteration, num_heads, no_bn, config, leaderboard}`（`:922-930`），每 `save_every` 一次 + 中断档（`:935-946`）。
- CSV：`iter, avg_reward, win_rate, value_loss, policy_loss, entropy, approx_kl, explained_var`（`:610-612`）。

---

## 5. 「判死刑」的直接证据在代码/文档里怎么体现

### 5.1 现存证据全表（能查到的只有这些）

| 证据 | 内容 | 出处 | 性质 |
|---|---|---|---|
| 「胜率退化」 | **ExampleAI 胜率 0.92 → 0.25，35 个 iter** | commit `e31f227`（2026-08-02）正文；`project_history.md:241`(F17) | **唯一带数字的负读数**，且是**位置/目标策略修复之前**的读数 |
| 修复后的读数 | "Verified: KL 9.9→1.4 and value_loss 1.39→0.98 over 4 iters" | 同一 commit `e31f227` | 修复后**没有重新测胜率** |
| 「训练崩」 | **KL 184063、entropy 0.23** | commit `68ac699`；`ppo_position_optimization.md:83`；`project_history.md:241` | 来自**位置进 ratio** 的实验，不是 class-only 的 PPO |
| 判死刑 | "胜率退化，已判死刑" | `cpp_engine_rewrite_research.md:46`；转引 `action_net_retrain_index_raw.md:59` | 一句话，无新读数 |
| 运行产物 | `training_history/ppo_smoke_test/`（5 个 ckpt + 2KB train.log） | `action_net_retrain_index_raw.md:56,280` | **已从磁盘消失**（本次 `Test-Path` = False），`docs/experiment_log.md` 里 **0 条 PPO 记录** |

⇒ **"胜率退化"与"训练崩"是两件事**：前者发生在 `e31f227` 之前（成因被定位到"目标策略用了 z-score logits"），
后者只发生在"位置进 ratio"的实验里。而 08-04 的死刑结论**没有一份可复算的读数支撑**。

### 5.2 KL / 熵这些读数从哪来

| 读数 | 计算式 | 行号 | 备注 |
|---|---|---|---|
| `entropy` | 对**目标策略 raw softmax** 求熵：`−(p·log p).sum()` 后对 batch 平均 | `ppo_train.py:302-313`、`:766` | 与行为策略（z-score+T）**不是同一个分布**，只作趋势看 |
| `approx_kl` | `(ratio − 1 − log p_new + log p_old).mean()`（k3 估计量） | `ppo_train.py:788-789` | **只统计 class 项**；位置项从不进 KL 读数（`b2140a9` 之后位置不进 ratio）⇒ 老代码里的 KL **看不见位置通道** |
| `value_loss` | `MSE(V(s), returns)` | `:763` | 无 value clip（符合 `What Matters` 的结论） |
| `explained_var` | **永远是字符串 `"0.0"`** | `ppo_train.py:916` | CSV 有列、从不计算（复核发现） |
| `pos_mse` / `pos_reinf` | 信赖域 MSE / `−logp_pos·A` | `:770-773` | 有日志，但 `clip_frac`、`max|ratio|` 从来没记 |

### 5.3 我的复核结论（可证伪，欢迎反驳）

老 PPO 的真实死因排序（按证据强度）：
1. **实现洞**（§7 B1 最致命：old_logp 被随机置换 ⇒ class 的 PPO 更新从一开始就是噪声梯度）；
2. **无外部锚的自对弈**（§4.4）：唯一对手是自家历史快照，`h_actor_critic_family.md:611` 那条"68.8% 自对弈 / 31.2% 真对手"的机制在这里同样成立；
3. **γ=0.99 只覆盖 1/5 局**（§3.2）；
4. 位置通道被反复塞进 ratio（§2.3）——**这是被正确识别并正确放弃的一条**，但它污染了"PPO 不行"这个结论的归因。

⇒ 新计划 §0 说"两个根因（shaping 学歪、10⁸–10⁹ 环境步）都可修正"——**方向对，但根因清单少了两条：old_logp 错位、无外部锚**。

---

## 6. 三栏：可复用 / 要改 / 要重写

### 6.1 总表

| 栏 | 项数 | 内容 | 占老管线代码量（估） |
|---|---|---|---|
| **可复用** | 8 | GAE、主循环骨架、多进程调度、LB 对手池、存档/CSV/信号处理、argmax 评估、decoder 的 mask 构造、`_eval_worker` 的"参数向量传给 worker"模式 | ≈45% |
| **要改** | 6 | 动作空间（多头→单动作）、ckpt 加载器（三网）、critic 起步（现役值网 + 饱和问题）、奖励口径（HP 有界 ⇒ γ 可到 1）、对手池加外部锚、日志补 `clip_frac`/`explained_var` | ≈20% |
| **要重写** | 5 | rollout 采集层（py 引擎 + 3 头 + npz 字段）、logπ/ratio 通路（含 mask 进 logπ）、位置通道那套 aux/MSE/REINFORCE、值头与骨干的耦合、进度/性能观测 | ≈35% |

### 6.2 可复用（抄过来，几乎不用改）

| # | 项 | 位置 | 为什么可复用 / 注意事项 |
|---|---|---|---|
| R1 | **GAE** | `ppo_train.py:51-79` | 标准实现，无 bug；`V(s_T)=0` 对"512 回合真终止"是正确的。只改 `γ` 默认值（0.99 → 0.995~1.0） |
| R2 | **主循环七段骨架** | `:621-947` | `rollout → GAE → 多 epoch 更新 → 评估 → 日志 → 存档` 的顺序与粒度都合适；`interrupted` 信号 + 中断档可直接留 |
| R3 | **多进程调度** | `:455-472`、`:619` | `starmap_async + 2s 轮询` 是 Windows 下唯一能 Ctrl+C 的写法；worker 里 pin 单线程/关 CUDA 的模板（`_eval_worker.py:42-47`）照抄 |
| R4 | **LB 对手池** | `leaderboard.py`（全 268 行） | `add_candidate` 阶梯挑战、`get_opponents_adaptive`（0.5^rank × λ）、`update_lambdas` 都是现成的；**只支持参数向量成员**这一点要改（C5） |
| R5 | **存档格式 + 中断档 + `start_iter` 续跑** | `:919-946`、`:601-603` | 存 `config` 一起落盘这点很重要（复现）；优化器状态不恢复的坑已写在注释里 |
| R6 | **CSV / 表格日志 / `setup_signal_handler`** | `ga_ss_boilerplate.py:352-410` | 与 GA/SS 线共用，成熟 |
| R7 | **argmax 评估（evaluate / evaluate_vs_pool）** | `:474-528` | 结构可留（换对手来源即可）。⚠️ 它传 `eval_temperature=0` **且 `intent_decoding=False`**，与训练时的 `intent_decoding=True` 不一致（见 B5） |
| R8 | **decoder 的 mask 构造** | `decoder.py:119-228`（`make_class_mask` / `make_position_masks`） | 新计划 §2.2 明确要用这两个；`az_selfplay.py:571-572` 也已在用，**是共用的唯一实现** |

### 6.3 要改（保留结构，替换内容）

| # | 项 | 现状 | 怎么改 |
|---|---|---|---|
| **C1** | **动作空间：多头 → 单动作** | 3 头各自采样、logp 相加、单个 advantage（§1.1） | 策略输出改成**一个 24 类 head**（`head1_logits`）+ 位置由位置网 `action_map[class]` 决定；`PPODataset` 的 `action_classes` 从 `(T, N_heads)` 降到 `(T,)`，`pos_record/pos_mask` 也只留一份。**工作量小（删维度）**，但要注意 `num_heads` 现在贯穿 `create_model`/worker/ckpt 元数据 |
| **C2** | **critic 起步：解冻现役值网** | 老代码 value head 与策略**共享骨干**、裸线性；08-02 那次的热启 ckpt（`score_distill_.../final.pt`）里 value 头就是同一张网的 value 头，**没有单独的 critic** | 用三网 ckpt 的 `value_state`（`az_selfplay.load_three_models`，`:117-163`）当 critic 起点。**两个坑**：① 现役值网标签是 `clip((hp_us−hp_opp)/20, ±1)`（`mcts.py:46`）⇒ **±20 HP 以外饱和**，GAE 在"赢定"的局面拿不到梯度 ⇒ 建议**换掉输出层（backbone 冻结热启 + 新线性头）**并用不 clip 的 HP 标签微调；② 部署侧 `AZAI_VALUE_TANH=1` 会再套一层 tanh（`az_bridge_ai.py:1238`），PPO 内部**不要**这个 tanh |
| **C3** | **奖励口径** | 逐回合 Δhp（已经是新计划要的） | 结构不用动；**改 γ 与量纲决策**：奖励有界 ±50 HP（§3.1）⇒ γ=1 可用；若想和现役值网同尺度，把 `r_t` 除以 `HP_SCALE=20`（⇒ r_t ∈ ±2.5，V ∈ ±2.5，与 qmlp/值网的 ±1 域兼容）。**这一步选哪个尺度，决定了 C2 能不能直接热启** |
| **C4** | **优势归一化 / 尺度** | 全局 per-iteration 归一化（`:687-691`） | 保留（`What Matters` 说影响不大）；但**必须补 `clip_frac`、`max|ratio|`、`ratio std`**，否则下一次崩溃仍然只能靠肉眼 |
| **C5** | **对手池 → 加外部锚** | 池成员只能是自家参数向量（§4.4） | 池扩成"两类成员"：`neural(params)` + `external(exe/env 配置)`；external 侧用 `code/test_match/match_via_sdk.py`（冠军/亚军）或 `az_bridge_ai.py`（rule_v4）当对手，**评估走 arena 而不是池内自嗨**（计划 §2.3） |
| **C6** | **ckpt 加载器** | 只认 `model_state`/`mean`（`:320-342`），现役三网 ckpt 会直接抛错（§2.1 实测） | 改成三网（`class_state`/`pos_state`/`value_state`）+ 旧格式兼容；`fold_bn_into_state_dict` 那段（`:336-339`）在新的 GN/no-BN 体系下可以删 |

### 6.4 要重写（结构或语义与新计划对不上）

| # | 项 | 为什么不能"改"，只能重写 |
|---|---|---|
| **W1** | **rollout 采集层** | 老 worker 用**官方 Python SDK 引擎**（`from SDK.backend.engine import GameState`，`_eval_worker.py:51`），而项目纪律是"C++ 引擎才对，py 引擎有实现问题"；且它按"3 头 NeuralAgent + 单网"写死。**替代品已经存在**：`az_intent/az_selfplay.collect_game`（`:496-`）已经做到 native 引擎、三网加载、`mp.Pool` 并行（`:1057-1110`），且**逐决策就记了 `board/stats/class_mask/position_mask/hp_us/hp_opp/round/recorded_action_map`** ——正是 PPO 缺的字段。⇒ 新 rollout = 把 `collect_game` 里"search 选 bundle"换成"策略采样单动作"，再补 `sampled_action / logp_old / V(s) / Δhp` 四个字段 |
| **W2** | **logπ / ratio 通路** | 老代码有三处**语义级**问题，不是参数问题：① `old_logp` 用"行为策略 z-score+T 分布"、`new_logp` 用"目标策略 raw softmax"，两者本就不是同一个分布，靠 ratio 硬扛（`:161-202` 注释自认）；② **mask 不进 logπ**（`compute_action_log_probs` 对全 24 类 softmax，`:196-201`），而 rollout 时是"mask 后采样、非法就跳过 head"——Maskable PPO 要求 mask 必须进 logπ（`h_actor_critic_family.md:519`）；③ `class_mask` 根本没存进 npz。⇒ 新管线必须：**存 `class_mask`、logπ 在 mask 后算、采样分布与 logπ 分布逐位一致** |
| **W3** | **位置通道的三段历史包袱** | `compute_pos_mse_loss`（`:205-219`）、`compute_pos_log_probs`（`:222-264`，÷100 口径）、`compute_pos_reinforce_loss`（`:267-287`）、`pos_record/pos_mask` 的 4 列格式、`--lambda-pos-mse/--lambda-pos-reinf/--pos-temperature` 三个旋钮、以及 `decoder` 里为它加的 `sampled_pos_out` 通路——**全部服务于"位置是共享 conv 的 24×19×19 图"这个前提**。新计划里位置由**独立位置网**决定（且 §1.1 先单独重训它）⇒ **前提没了，整段应当删掉重写**（详见 §6.5） |
| **W4** | **策略/价值共享骨干** | 老 PPO 是"一个网三头"（共享 Conv+ResBlock），policy 与 value 梯度互相踩，正是 `h_actor_critic_family.md:#7 特征提取器坍缩` 的配方。新管线是三网拆分（`three_net_ckpt`）⇒ 应该**分别持有 class 网 / pos 网 / value 网**，PPO 只更新 class 网（位置网按 §1.1 单独蒸馏、value 网按 C2 热启） |
| **W5** | **性能/进度观测** | 老代码只有"每局一个彩色点"（`_eval_worker.py:147-159`）+ 秒数（`:910-911`）。计划 §1.3 的核心承诺是"纯网络 ~300 决策/秒 ⇒ 10⁷ 决策/天"，**必须能实测**：`az_selfplay` 已经记 per-decision 墙钟（`st["times"]`，`:537-540`）⇒ 直接搬这个，别再用"秒/iter"这种含评估的混合口径 |

### 6.5 关于「位置通道 `-logp` aux 那段历史」：要不要彻底换掉？

**要彻底换掉，但不是因为那段结论错，而是因为它的问题设定已经不存在了。**

| 老前提 | 新设定 | 结论 |
|---|---|---|
| 位置 = 策略网里**共享 conv** 的 24 通道图，一张图被所有类共用 | 位置 = **独立位置网**的输出；计划 §1.1 还要先按 rollout 教师单独重训它的非闪电通道 | 老历史里"位置 logp 在 361 格上一跳就是 −17、ratio 爆到 184063"的**机制源头**（共享图 + 其它类梯度踩过来）已经解耦 |
| 位置 logp 必须和 class 挤进**同一个 ratio** | 新计划是**单动作**（类×位置），可以选择根本不求位置 logp | 见下面三条路线 |

新管线对位置的三种可选形态（我的推荐顺序）：

1. **位置不进 ratio，由位置网 argmax 决定（推荐先做这个）**
   ⇒ 策略 = 24 类 categorical（平滑、老代码已验证稳定），位置能力由 §1.1 的监督重训负责。
   PPO 完全不碰位置 ⇒ 老历史里的爆炸/梯度 e-6 两个坑都绕开。**代价**：位置无法被 RL 改进。
2. **位置 REINFORCE + 信赖域（老代码 ⑤ 的形态，`:267-287`）**
   ⇒ `−logp_pos·A` + `λ·MSE`，已经证明稳（KL 0.77-1.01）。**但**要修 §7 B4 的口径不一致，且它给不了 PPO 的 clip 保证。
3. **每因子独立 ratio + 独立 clip**（AlphaStar 的做法，`h_actor_critic_family.md:409-413`/`:520`）
   ⇒ `r_cls` 与 `r_pos` 分开 clip（`ppo_position_true_optimization.md:99-104` 提过，**仓库里从未实现**）。
   这是唯一"位置真进 PPO 又不炸"的候选，但**没有实测**，要单独立一档实验。

明确**不要**复活的：`aux -logp`（BC 式、无 advantage，`87c4b3b`）——它被用户正确否过，
且和"位置网监督重训"在功能上重合（都是"让采样到的位置概率变高"），没有存在必要。

---

## 7. 复核出的实现 bug（本次读代码的副产物，按严重度排序）

> 这些 bug **全部存在于被判死刑的那条代码线上**（`4554ea3` 起就在），且 `docs/experiment_log.md` 无一条 PPO 记录 ⇒ 无法从日志判断当时影响多大。
> 但它们足以说明："老 PPO 失败"不能直接外推成"PPO 在我们的问题上不行"。

### B1（致命）old_logp 与 mini-batch **随机错位**

```python
# ppo_train.py:707-716  预计算：按第 1 次 shuffle 的顺序，把 old_logp 拼成一行
with torch.no_grad():
    for batch in loader:                  # loader = DataLoader(..., shuffle=True)  :697
        old_log_probs_list.append(normalized_log_probs(batch["head_logits_old"], ...))
old_log_probs_all = torch.cat(old_log_probs_list, dim=0)
# :728-743  每个 epoch 重建 loader（新的 shuffle 顺序），却按"切片偏移"取 old_logp
epoch_loader = DataLoader(dataset, batch_size=..., shuffle=True)   # 新排列
old_logp = old_log_probs_all[batch_offset:batch_offset+B]          # 旧排列的连续切片
```
`shuffle=True` 用的是默认 generator，**每个 epoch 的排列都不同**，而 `old_log_probs_all` 是第一次排列的顺序。
⇒ `ratio = exp(logp_new(sample_i) − logp_old(sample_j))`，**i≠j**，class 的 PPO 梯度从一开始就是随机加权。
位置项（`pos_reinf`）用的是同一 batch 的 `adv`，**没被这个 bug 影响** ⇒ 完美解释"位置 loss 看着在学、胜率却在掉"。
**修法**：把 `old_logp` 存进 `PPODataset`（随样本走），或预计算后按 `idx` 对齐（`dataset` 增加 `old_logp` 字段）。

### B2（重）class mask **不进 logπ**，且 `class_mask` 没存进 npz
`compute_action_log_probs` 对全 24 类 softmax（`:196-201`），rollout 却是"mask 后采样、非法跳过"（`decoder.py:362-363`）。
⇒ 目标分布与行为分布连支撑集都不一样。修法：rollout 存 `class_mask`，训练时 `log_softmax(masked_logits)`。

### B3（重）"采样了但没执行"的样本仍被计入 logπ（§1.3 表格 a/b）
`decoder.py:359-363` + `:520-523`。修法：只在 op 真正进入 bundle 时记录 `(class, pos)`，否则记 HOLD(23)。

### B4（中）位置 logp 的归一化口径不一致：rollout z-score vs 训练 ÷100（§2.4）
`decoder.py:256-259` vs `ppo_train.py:237`。修法：训练侧改 z-score（legal 格 mean/std），或直接只用路线 1（位置不进 ratio）。

### B5（中）训练 / 评估的 decoder 开关不一致
rollout：`intent_decoding = not args.no_intent_decoding`（默认 **True**，`ppo_train.py:655`）；
评估与 LB 挑战：显式传 **False**（`:486`、`:831`）。⇒ **评估的是另一个解码器**（超武没钱时不拆塔、直接弃权）。
修法：两边取同一个 flag，并把"训练用 decoder == 评估用 decoder"写进冒烟闸门。

### B6（中）BN 模式下 self/opponent 共用同一份 BN running stats，且更新期 `model.train()`
worker 把同一个 `bn_stats` 同时灌给自网和对手网（`_eval_worker.py:56-69`）；主循环 `model.train()`（`:598`）会让 BN running stats 被 PPO batch 改写，而 rollout 用的是 eval 模式统计量。
修法：新管线用 GN/no-BN（仓库已有 `gn` 选项）或冻结 BN。

### B7（轻）`explained_var` 列恒为 `"0.0"`（`:916`）；`clip_frac`/`max ratio` 从未记录。
### B8（轻）LB 挑战只用 **6 局** + 阈值 0.6（`:432-433`）⇒ 单次挑战的标准误 ≈ ±0.2，插入/拒绝基本是抛硬币。
### B9（轻）评估峰值进程数 = `workers + min(workers,8)`（`:619`、`:481`）⇒ `--workers 12` 时 20 进程，超仓库纪律的 16。

---

## 8. 与新计划五处需要"对齐口径"的地方（建议直接写进计划修订）

1. **奖励有界**（§3.1）：`h_actor_critic_family.md` 的"血量差 ±数千 ⇒ 必须 PopArt"不适用于我们（那是亚军 sim 的尺度）。
   ⇒ 计划 §2 第 1 条的"终局 ±1 + discount vs 逐回合 Δhp"可以放心选**逐回合 Δhp + γ≈1**。
2. **critic 饱和**（C2）：现役值网标签 `clip(...,±1)`（=±20 HP）⇒ 领先/落后 20 HP 以外**无梯度**。
   ⇒ "解冻现役值网当 critic"要配"换输出层 + 不 clip 的标签"。
3. **Q shaping 的量级**（§3.4）：`qmlp` 的动作层信号只有 ≈0.33 HP（λ=1 时），而主奖励一次命中 = 1 HP
   ⇒ 计划里"λ 小"要写成具体数：**λ 需 1–5 档**才有可测效果，且要先验"shaping 不把策略推向 HOLD"（qmlp 叶子项的实测副作用：HOLD +4-7pp）。
4. **位置通道**：计划 §1.3 说"位置 = 位置网 `action_map[类]` argmax/采样"，但没说**位置进不进 ratio**。
   建议显式写成"**先不进 ratio**"（§6.5 路线 1），把"要不要进"单独立档（路线 3）。
5. **根因清单**（§5.3）：计划 §0 的两个根因要补 **old_logp 错位** 与 **无外部锚**。

---

## 9. 落地路径建议（最小改动、先冒烟）

1. **先修 B1/B2/B3**（纯训练侧，1 天内，不需要一局对弈）——否则新管线会重复老管线的噪声梯度。
2. **rollout 直接长在 `az_selfplay.collect_game` 上**（W1）：把"search 选 bundle"换成"单动作采样"，补 4 个字段；用 native 引擎。
3. **critic 先隔离**：class 网 + 独立 value 网（C2 换输出层热启），位置网冻结（§6.5 路线 1）。
4. **先跑离線闸门再花对局预算**（沿用 `h_actor_critic_family.md:682` 的 G1/G2/G3）：
   `clip_frac < 0.2`、`approx_kl < 0.02`、值网 MSE 相对热启基线下降；**外加一条新的：`argmax 一致率(训练 decoder vs 评估 decoder)` 必须 100%**（B5）。
5. 过了闸门再上"LB 池 + rule_v4 arena"（C5），**每 N 轮用 arena 钉绝对强度**——这是老管线唯一缺的结构性组件。

---

## 附录 A：本次复核引用的行号索引

| 主题 | 位置 |
|---|---|
| GAE | `code/my_ai/ppo_train.py:51-79` |
| PPODataset | `code/my_ai/ppo_train.py:86-137` |
| z-score / old logp / new logp | `code/my_ai/ppo_train.py:144-202` |
| 位置 MSE / logp / REINFORCE | `code/my_ai/ppo_train.py:205-287` |
| PPO clip / entropy | `code/my_ai/ppo_train.py:289-313` |
| ckpt 加载 | `code/my_ai/ppo_train.py:320-342` |
| 多进程调度 / 评估 | `code/my_ai/ppo_train.py:455-528` |
| 主循环（rollout→GAE→更新） | `code/my_ai/ppo_train.py:621-820` |
| **old_logp 错位（B1）** | `code/my_ai/ppo_train.py:707-743` |
| LB 挑战 / 评估 / CSV / 存档 | `code/my_ai/ppo_train.py:822-946` |
| PPO rollout worker | `code/my_ai/_eval_worker.py:13-186`（奖励 `:141-145`，shaping `:161-169`，npz `:171-186`） |
| 采样 / 解码 | `code/my_ai/decoder.py:231-274`、`:280-430`、`:462-529` |
| 价值头（无 tanh） | `code/my_ai/network.py:207-237` |
| LB 实现 | `code/my_ai/leaderboard.py:44-100`、`:156-199`、`:214-244` |
| 三网加载 / native 引擎 rollout | `code/my_ai/az_intent/az_selfplay.py:117-163`、`:496-`、`:1057-1110` |
| HP_SCALE / 值标签口径 | `code/my_ai/az_intent/mcts.py:46` |
| qmlp Q 网接口 | `code/my_ai/az_intent/qmlp_leaf.py:53-102` |
| 基地血量常数 | `Ant-Game/SDK/utils/constants.py`（`BASE_HP=50`、`MAX_ROUND=512`）、`code/cpp_engine/src/game.cpp:17` |

## 附录 B：与本文结论相关的历史提交（`git log` 可查）

`4554ea3`(冒烟，B1 引入) → `5cae986`(存 z-score logits) → `800551f`(去 tanh + 记录真实采样) → `e31f227`(目标策略改 raw softmax，记 0.92→0.25) →
`8bc34d0`/`87c4b3b`(位置 aux `-logp`) → `68ac699`(位置进 ratio 爆炸，KL 184063) → `21d910c`/`69109fa`(改 MSE 信赖域) →
`6ad6a63`/`4640a0b`(hard+MSE) → `b2140a9`/`b9f39c7`(REINFORCE 位置 + 实际通道对齐，最终形态)。
