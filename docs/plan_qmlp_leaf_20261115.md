# 计划：小 MLP Q 网（stats42 + action24）+ 叶子值 `+= λ × Σ 路径动作 Q`（2026-11-15）

上游：[`search_q_distill_20261114.md`](search_q_distill_20261114.md)（62efa188：搜索 Q 蒸馏，cache 结构 + 结论
「动作层只占 0.8% 方差、学动作排序 R²_内 +0.198、闪电 Q ≈ +0.29 复现」）、
[`sparse_ucb_dump_format_20261107.md`](sparse_ucb_dump_format_20261107.md)、
[`leaf_lightning_k_ab_20261113.md`](leaf_lightning_k_ab_20261113.md)（`AZAI_LEAF_LIGHTNING_K` 的先例）。

## §0 一句话

现役可用的 Q 网是 `QActionNet`（`state_emb ⊕ action_mlp`），它的 encoder 是**board CNN**
（`posnet_A_k5_m32`）⇒ 搜索里**每动作打分一次**太慢。本计划做一个**只吃 stats42 + action24 的小 MLP**
（`66 → 128 → 128 → 1`，10k 级参数、无 conv），标签用**搜索 Q（`leaf_mean`）**，
接入搜索的方式照 `AZAI_LEAF_LIGHTNING_K`（叶子 `v += λ × 流量计数`）的先例，但系数换成**网络预测的 Q**：

```
leaf_v += λ × Σ_{根→叶 路径上每个 root_player 动作节点 i} Q_mlp( stats42(s_i), encode_ops(a_i) )
```

`a_i` 含 **HOLD**（24 维里的类 23 onehot）；对手动作**不计**（与 `lightning_k` 的 `node.mover == root_player`
守卫逐字一致）。默认 `λ = 0` ⇒ 现役逐位不变、零开销。

## §1 为什么值得做（与 62efa188 的读数对齐）

* 62efa188 的主读数：搜索 Q 的总 R² 能到 0.952，但 **99.2% 方差在决策之间（局面）**，
  动作层只占 **0.8%**；Q 网学到动作层的 **R²_内 = +0.198**（决策内 ρ=+0.344、top-1 命中 44.3% vs 随机 14%）。
* 也就是说：**Q 网不该被用来替代搜索排序**（会退化），但可以当**叶子值的动作层修正项**——
  搜索本身的叶子 V 网只看 `(board, stats)`，对「这一路做了什么动作」是瞎的。
  `lightning_k` 已经证明「补一个动作流量的常数项」能把 A/B 推动起来（不管方向对错，机制是通的）。
  本计划的区别：**系数不是手调的常数，而是从搜索 Q 蒸馏出来的、随局面变化的小 MLP**。
* 速度判据（用户的核心诉求）：小 MLP 单次前向是 66 维 → 128 → 128 → 1，
  与 board CNN（28 通道 19×19 + 5 个 resblock）差 3 个数量级；且**复用**搜索里已经算好的
  `stats42`（`_prepare` 的先验 MLP 每节点本来就要算一次）⇒ 增量只有一次小 forward/动作节点。

## §2 ⚠️ 一个必须先说清楚的量纲问题（写进文档，不藏）

搜索 Q 的绝对值**主要是局面**（`E[Q] ≈ +0.03`，std 0.41，其中决策内 std 只有 0.037）。
按本计划的定义，一条路径上有 **3 个 root_player 动作**（`rounds={1,4,8}` × 2 ply ⇒ 6 层，
我方占 3 层），所以

```
Σ Q ≈ 3 × 0.03 ≈ +0.09   （对同一个决策下的**所有**候选近似相同 = 常数偏置）
```

真正在候选之间变化的部分只有根动作的 Q 差（决策内 std ≈ 0.037/动作）。因此：

* `λ × ΣQ` 里**大部分是与候选无关的常数** ⇒ 对 PUCT 的候选比较无害（同一决策下所有叶子加同一个常数），
  但对**叶子值本身**是个系统性上移 ⇒ dump 里会看到 `leaf_v` 平均高 `λ×0.09`；
* 有用的部分是 `λ × ΔQ(根动作)`，量级 ≈ `λ × 0.037`。λ=0.1 时 ≈ 0.004 值网单位（≈0.08 HP），
  **远小于**现役 64 次迭代的叶子噪声 ⇒ 三档 λ 扫描 {0.05, 0.1, 0.2} 里，只有 0.2 可能读出信号。
  这一条要在结果里诚实报告（如果 A/B 三档全平，第一解释就是「信号量级不够」，不是「网络没学到」）。
* 62efa188 §8.3 已经指出正确做法是 **`q − mean_d(q)`（决策内离差）当标签**；
  但那需要「同一决策下所有候选」才能算均值，搜索里拿不到 ⇒ 本计划**只做能落地的版本**，
  同时（训练侧）**并排报一条 `center` 臂的诊断读数**（R²_内 能到多少），供下一格决定要不要换标签。

## §3 训练（`code/my_ai/az_intent/train_qmlp_leaf.py`）

* **数据**：直接复用 `build_search_q_cache.py` 建好的 cache（`training_history/search_q_distill/cache/`）：
  * `action` (1,723,891 × 24) u8、`label_search`（主臂）、`cand_dec`、`dec_game`/`dec_row`；
  * ⚠️ cache 里**没有** stats42（只有冻结 encoder 的 `state_emb`）⇒ 用 `dec_game`/`dec_row` +
    `training_history/collect_v3_full/az_selfplay_seed<seed>.npz` 的 `stats` 行**回填**
    （一次 192 个 npz，落一份 `stats42.npy` 缓存到 `training_history/qmlp_leaf/`，之后秒开）。
  * 口径与部署一致：npz 的 `stats` 与 `FireableFeatureExtractor.encode_stats(state, player)[:42]`
    是同一路编码（`build_search_q_cache --build` 就是把它喂给同一个值网的 `stats_mlp`），
    部署侧用 `sparse_ucb._stats42()`（复用 `cfg._leaf_feat`），**不重复实现**。
* **输入**：`[z-score(stats42), action24]` = 66 维。z-score 的 `mean/std` **只在 train 局上算**，
  写进 ckpt ⇒ 部署逐位一致（否则部署侧没法复现训练时的标准化）。
* **结构**：`66 → 128 → 128 → 1`（~21k 参数；与 `ActionOnlyQ`(24→64→128→1) 同风格，
  多一层 stats 输入）。可选 `--hidden`。
* **标签**：`label_search`（= dump 的 `cands[].leaf_mean` = 根 `W/N`，见 62efa188 §2）。
* **切分**：按**局**留出 20 局（`_split_games(seed=0)`，与 62efa188 的 `--val-games 20 --seed 0` 同一口径）；
  训练 = 其余 172 局、179,335 留出候选。
* **损失 / 优化**：MSE、Adam 1e-3、batch 8192、GPU（RTX 5060）、按 val MSE 留 best。
* **读数（照 62efa188 的口径，直接 import 它的 `metrics` / `decomp_metrics` /
  `within_decision_stats` / `_per_game_r2`，保证数字可比）**：
  1. val R² / r / pred_std / tgt_std / 逐局 R²（mean±SE、正局数）；
  2. **决策内 R²_内**（`decomp_metrics`）+ 决策内 ρ / top-1 命中 / 有闪电 vs 无闪电子集；
  3. **按动作分组的 Q**（HOLD / 建塔 / 升级 / 降级 / 闪电 / EMP / 偏转 / 急避）真值 vs 预测；
  4. **闪电专读**（62efa188 §5 口径）：`E[label|闪电]`、`E[pred|闪电]`、反事实
     `Q(s, onehot(闪电))` vs `Q(s, HOLD)` / `Q(s, onehot(建塔))` 的决策内胜出率；
  5. **与小 MLP 的对照**：把同口径读数在 `model_q_search`（大 CNN 臂）的 `pred_q_search.npz` 上**再算一遍**，
     并排 ⇒ 回答「小 MLP 和大 CNN 学到的动作层是否接近」。
* 产物：`training_history/qmlp_leaf/model_qmlp_stats42_search.pt`（含 z-score 参数）+
  `results.json`；**重要 ckpt 拷进 `checkpoints/qmlp_leaf_stats42_search.pt`**，登记 `docs/checkpoints.md`。

## §4 接入（`code/my_ai/az_intent/sparse_ucb.py`）

* 新 env：`AZAI_QMLP_LEAF_K`（λ，默认 **0** = 完全不碰、逐位不变、零开销）、
  `AZAI_QMLP_CKPT`（小 MLP 路径；λ≠0 但文件不存在 ⇒ **报错**，不许静默变成 no-op）。
* `_Node` 加 3 个槽：`qsum`（路径 Q 累加）、`qpath`（`[(cls, q), ...]`，dump 用）、`stats42`（节点 stats 缓存）。
* `_QmlpLeaf`：从 ckpt 载入 `nn.Sequential(66→128→128→1)` + z-score 参数，`eval()`、`no_grad`；
  `q(stats42, ops)` = `net(concat(zstats, encode_ops(ops)))`，`encode_ops` **直接用**
  `qnet_action.encode_ops`（HOLD = 类 23 onehot，空 bundle 天然给对）。
* 累加位置：`_expand` 的两条分支（`cand_root` 候选 bundle / 普通单 op）各加一处，
  **守卫与 `lightning_k` 逐字相同**（`node.mover == root_player`）。
  ⚠️ cand_root 分支里根节点就是决策点，`mover = root_player` 恒成立 ⇒ 根候选一定被计入。
* 叶子：`_leaf_value()` 在 `lightning_k` 那一块后面加
  `if cfg.qmlp_leaf_k != 0 and not st.terminal: node.v_raw = v; v += λ × node.qsum`
  （terminal 不加，理由同 lightning_k）。
* dump：header `cfg` 加 `qmlp_leaf_k` / `qmlp_ckpt`；叶子 `info` 加 `q_sum` / `q_n` / `q_path` / `q_applied`。
* **性能**：`stats42` 复用 `_prepare()` 已经算过的那份（存到 `node.stats42`），
  只有 per-decision 的根需要现算一次 ⇒ 增量 ≈ 每动作节点 1 次 66-维小 forward。
  冒烟里量「单决策耗时」接入前后。

## §5 冒烟（`code/test_match/smoke_qmlp_leaf_k.py`，照 `smoke_leaf_lightning_k.py`）

* **A**：`AZAI_QMLP_LEAF_K` **不设 vs =0** ⇒ 4 个局面（双视角）上 `value` / 叶子值序列 /
  `n_nodes` / `n_advances` **逐位一致**；
* **B**：开 `λ=0.10` ⇒ 逐叶 `(leaf_v − v_raw) == λ × q_sum`（`q_sum` 从 dump 的 `info` 读，容差 2e-6），
  且 `q_sum == Σ q_path`、`q_n` = 该路径 root_player 动作数，且**必须有叶子真的累加到非零 Q**
  （否则测试是空的）；
* **C**：`_QmlpLeaf.q` 与训练脚本的 `QMLP` 在**同一批 cache 行**上逐位一致（部署模型 == 训练模型）；
* **D**：归属守卫（对手动作不计）+ HOLD 编码（空 bundle ⇒ `q_path` 里 cls=23）+ stats 分布 sanity
  （部署侧 `encode_stats` 的 42 维与训练 stats 的列均值/标准差可比）。
* **E**：单决策耗时（μs）：λ=0 vs λ=0.2，`t_total` / `t["leaf_net"]` / 每决策 Q 前向次数。

## §6 A/B（`code/test_match/_qmlp_leaf_ab.sh` + `code/test_match/analyze_qmlp_leaf.py`）

* A = 现役 + `AZAI_QMLP_LEAF_K=λ`；B = 现役（未设）；座位约定 **A = 挑战臂**（`--flat-env`）、
  B = 现役（`--mcts-env`）⇒ 读 A 胜率 > 50% 或 Δhp(A−B) > 0 = 挑战臂更好。
* λ 三档顺序跑：**0.1（主档）→ 0.2 → 0.05**（0.2 是唯一可能压过叶子噪声的档，0.05 是下界对照）。
  每档 32 局镜像（seeds 100-115 × 2 座位，`--paired-sides`），`--resume` 可断点续跑。
* **CPU 抢占检查**：照 `_cand_resample_ab.sh` 的 `ps -W | grep -c python.exe`（阈值 `MAX_PY`，默认 4）；
  `WAIT_CPU=1` 时**轮询等待**而不是退出（本计划要等 decode 修法 A/B 跑完）。
* 读（`analyze_qmlp_leaf.py`，逐列复用 `analyze_leaf_lightning_k_lambda.py` 的 `scan_logs`/`scan_dump`）：
  胜率 / Δhp、**闪电·局 / 释放率**、建塔 / 拆塔 / 升级 / HOLD%、塔数（churn）、
  以及 dump 里新增的 `q_sum` 读数（每决策 ΣQ 的均值/方差、`q_path` 里各动作组 Q 的均值）——
  最后这条用来确认「A 臂真的在加 Q，而且加的量级和训练读数一致」。
* 预注册判据（写死在分析脚本里，避免事后挑指标）：
  主判据 A 胜率 > 50% 或 Δhp(A−B) > 0；机制判据「ΣQ 读数非退化」；否决项 churn（建塔 < 0.75×B、
  拆塔 > 1.5×B、闪电/局 < 0.7×B）。

## §7 交付

1. commit 1（脚本+文档）：`train_qmlp_leaf.py`、`sparse_ucb.py` 的接入、`smoke_qmlp_leaf_k.py`、
   `_qmlp_leaf_ab.sh`、`analyze_qmlp_leaf.py`、本计划 + 训练读数文档；
2. commit 2（A/B 结果）：`docs/qmlp_leaf_ab_20261115.md`。
