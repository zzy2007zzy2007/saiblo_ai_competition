# 类先验三档（`AZAI_CLS_PRIOR`）+ 把 PPO 蒸馏成"能看棋盘的小网"

> 时间：2026-11-19 / 分支 `feat/rollout_search_20261021`
> 代码：`code/my_ai/az_intent/cls_prior.py`（新）、`code/my_ai/az_intent/sparse_ucb.py`（1 处分支 + 4 个配置项）、
> `code/test_match/distill_ppo_class_prior.py`（新，蒸馏/评测）、`code/test_match/_m20_cls_prior_unit.py`（自检）
> 产物：`checkpoints/ppo_cls_prior_tinycnn.pt`（7,784 参数）、`checkpoints/ppo_cls_prior_statsmlp_distilled.pt`（25,112 参数）、
> `training_history/cls_prior/distill_ppo_20261119.json`
> 状态：**只做了离线代码 + 自检**；**没有跑对局**（等通知）。

## 0. 一句话结论（先说"值不值得上对局"）

**值，但该上的是"蒸馏版 stats-MLP"，不是小 CNN。**

| 先验 | 相对 PPO 的 top-1（holdout 25,820 决策） | 非 HOLD 决策上 | KL(PPO‖先验) | 每调用（纯网络） | 每调用（真实形态，含编码） | 每决策增量（768 次调用） |
|---|---|---|---|---|---|---|
| **历史 stats-MLP**（`stats_mlp_bce_e30.pt`，现役） | **30.7%** | **4.4%** | 0.954 | 0.04 ms | 0.17~0.46 ms | 基线 |
| **蒸馏版 stats-MLP**（本文，42→128→128→24） | **96.9%** | **96.9%** | 0.0159 | 0.057 ms | ≈0.2 ms（**编码已经付过了**） | **+0.04 s（+2%）** |
| **蒸馏版 tiny_cnn**（2 层 conv + GAP，7,784 参数） | **98.8%** | **99.1%** | **0.0028** | **0.178 ms** | **1.2~2.7 ms** | **+0.8~1.7 s（+30~63%）** |
| 完整 PPO（`ppo_root`，只在根附近） | 100%（就是它自己） | 100% | 0 | 2.3 ms | 3.2 ms | 见 §3 |
| `ppo_all`（每节点都问 PPO，**仅上界探针**） | 100% | 100% | 0 | 2.3 ms | 3.2 ms | +1.2 s 起（**不可用于对局**） |

* 父任务的门槛是"top-1 ≥ 80% 且每节点 ≤ 0.2 ms"：**tiny_cnn 的"纯网络"部分远低于 0.2 ms，但真实形态（必须
  现算棋盘）是 1.2-2.7 ms** ⇒ 门槛要按**真实形态**读。
* **tiny_cnn 的成本 90% 不在那 7,784 个参数上，而在 `encode_observation`（棋盘 28×19×19，0.84-1.26 ms 实测）**。
  ⇒ 除非把棋盘编码摊薄（树里叶值网已经编码过 / 缓存 per-node board / 把编码换成增量的），
  **tiny_cnn 在 n_cand=48 的 flat 搜索里是 +30~63%/决策，不能上**。
* 蒸馏版 stats-MLP **不需要任何新编码**（树里 `_prepare` 本来就为现役 stats-MLP 算了 `stats42`）⇒ 增量 ≈
  `0.057 − 0.04 ≈ 0.02 ms/次` ⇒ **+2%/决策**，而且它**零代码接进现役路**：
  `AZAI_SPARSE_UCB_PRIOR_CKPT=checkpoints/ppo_cls_prior_statsmlp_distilled.pt`（格式与历史 ckpt 一致）。

## 1. 历史问题：当年那个先验到底有多像 PPO？（**这是最重要的一行**）

| 分层 | top-1 一致率 | n |
|---|---|---|
| 全部决策 | **30.7%** | 25,820 |
| teacher（PPO）= **HOLD** 的决策 | **84.8%** | 8,424 |
| teacher（PPO）= **非 HOLD** 的决策 | **4.4%** | 17,396 |

⇒ **当年的 stats-MLP 只会猜"HOLD 空过"（84.8%），对"该做什么动作"基本是瞎猜（4.4%，24 类里随机也有 ~4%）。**
这就是"先验没效"的**定量解释**：它不是"训练质量差一点点"，而是**它从来没学会复现一个动作策略**——
它当年是对着"搜索 Q / BCE"训的（`stats_mlp_bce_e30`），不是对着"策略分布"训的。

⚠️ 由此**被我上一轮的技术修正打脸了一半**：我曾说"stats-only 蒸馏会**结构性**丢掉棋盘信息（M8：类决策
98% 由棋盘驱动）"。**实测：同一份 42 维 stats、同一个架构，只要目标换成 PPO 的策略分布，top-1 就从
30.7% → 96.9%（非 HOLD 4.4% → 96.9%）。** 所以在"复现 PPO 的类决策"这个口径下，
**stats42 里已经够用了**；M8 的"98% 由棋盘驱动"是**另一个口径**（策略输出对棋盘扰动的敏感度），
两者不矛盾但**不能**用来断定"stats-only 先验一定不行"。

*不矛盾的补充读数*：tiny_cnn 仍然明显更好**在分布上**（KL 0.0028 vs 0.0159，差 5.7×）⇒ 棋盘信息
确实有用，只是**在 top-1 这个粗指标上体现不出来**（argmax 大多被"HOLD vs 动手"这一刀决定，两网都答对）。

## 2. 频次（我实测的，用来替换"×512"那个估计）

`sparse_ucb` 里先验只在**新展开的节点**上算（`_prepare` 有 `if node.classes is not None: return`），
**不是每次迭代都算**。实测（`_m20_cls_prior_unit.py` §5，真实局面 + `tree.run(64)`）：

```
tree.run(64) 期间先验被调用 16 次  ⇒ 0.25 次/迭代（不是 1.0）
每决策 = n_cand 棵树 × 16 次：
   n_cand=8  ⇒  128 次/决策
   n_cand=48 ⇒  768 次/决策     ← M20 的 flat 搜索是 K=48
```

⇒ 父任务给的"512 次/决策"在**量级上是对的**（我实测 768 @ K=48、128 @ 8 候选），但**每调用成本**不是
0.1 ms 而是 **1.2-2.7 ms**（真实形态）⇒ tiny_cnn 的账是 **+0.8~1.7 s/决策**，不是 +51 ms。

## 3. 三档开关（`AZAI_CLS_PRIOR`，默认 `off` = 现役，逐位不变）

| 值 | 行为 | 每决策 PPO 调用次数 | 用途 |
|---|---|---|---|
| `off`（默认） | **一个钩子都不装**：`_cls_prior is None` ⇒ `_prepare` 走原来那行 | 0 | 现役 |
| `tiny_cnn` | 每个非 `cand_root` 节点问蒸馏小 CNN（`AZAI_CLS_PRIOR_CKPT`） | 0 | 若把棋盘编码摊薄再上 |
| `ppo_root` | 只有 `ply <= AZAI_CLS_PRIOR_PLY`（默认 0 = 根）问**完整 PPO**，更深回落现役 stats-MLP | ≈ 该深度的节点数（根=1/树 ⇒ 8~48/决策） | **最省的分层方案**（实测 3.2 ms/次） |
| `ppo_all` | 每个节点都问 PPO | 128~768 | **只作离线上界，不用于对局** |

接入点（`sparse_ucb.py`，**只加了一条分支**）：
```python
if self.cfg.prior_mode == "uniform" or self._prior is None:
    p = uniform
else:
    stats = self._stats42(node.state, node.mover)      # ← 现役就要算，一行没动
    node.stats42 = stats
    if self._cls_prior is not None and not node.cand_root:   # ← 新增的唯一分支
        raw = self._cls_prior.probs_for(node.state, node.mover, classes, stats,
                                        self._prior, node.ply, self.cfg)
    else:
        raw = self._prior.probs(stats)[classes]            # ← 现役原样
```
* `cand_root`（per-decision 形态的根）**不动**：它的动作池是候选 bundle、先验本来就是均匀（v1 设计）。
* 归一化口径完全相同（都只在**合法类**上归一化）⇒ top-1 / KL 可直接与现役 stats-MLP 比。

## 4. 蒸馏（`code/test_match/distill_ppo_class_prior.py`）

```bash
$P code/test_match/distill_ppo_class_prior.py --distill-prior-to tiny_cnn,stats_mlp \
    --epochs 6 --lr 3e-3 --out checkpoints/ppo_cls_prior_tinycnn.pt \
    --json training_history/cls_prior/distill_ppo_20261119.json
```
* 数据：`training_history/collect_v3_full/*.replay.json`（**192 局**，重放 ⇒ **131,248 个决策**；构建 209 s，
  1.6 ms/决策）——**没有新采数据**。
* teacher：`training_history/ppo_v3_m5_long/iter0200.pt`（`arch=small`、`train_scope=head`），
  目标 = 它在**合法类**上的 softmax（mask 在 softmax 之前，与 `ppo_v3_collect` 同口径）。
* 划分**按局**（80/20）：train 105,428 / holdout 25,820（38 局）⇒ 无同局泄漏。
* 学生：`tiny_cnn` = Conv(28→16)+Conv(16→16)+GAP+Linear(16+42→24) = **7,784 参数**；
  `stats_mlp` = 42→128→128→24 + Sigmoid（**与 `sparse_ucb._StatsPriorNet` 逐字同形**，产物可被
  `AZAI_SPARSE_UCB_PRIOR_CKPT=` 直接加载）。
* 损失：`−Σ_c q_c log p_c`（q = teacher 分布）⇒ 直接蒸**分布**，不是蒸 argmax。
* 训练成本（CPU、单进程、机器上同时有 6 局对局在跑）：tiny_cnn 6 epoch 35 s、stats_mlp 22 s。

## 5. 自检（`code/test_match/_m20_cls_prior_unit.py`，13 项全过）

1. **`off` 逐位不变**（**真的跑了两棵树**，不是"看代码一样"）：把**改动前**的 `sparse_ucb.py`
   （`git show 6e982ab:...`）加载成独立模块，与现在这份在**同一个 facade（9 个合法类的最富局面）、
   同一个 seed、同一个 leaf_fn** 上各跑 `tree.run(64)` ⇒ `root_children` 的 `cls/prior/n/w/q`
   与根 `value` **全等**。
2. `off ⇒ resolve_cls_prior() is None`（不 import torch、不加载任何模型）。
3. `ppo_root`：`ply=0` 时 `ppo_calls` 涨 1；`ply=2` **不涨**（回落 stats-MLP）；两者输出都是合法类上的分布。
4. `tiny_cnn`：与 teacher 的**实时**一致率 100%（32 个真实局面，含编码路径全通）；纯网络前向 ≤ 0.3 ms。
5. 频次与成本换算（§2 的数就是它打出来的）。

## 6. 局限（别把这张表读过头）

1. **top-1 一致率高 ≠ 搜索更强**。两个网都在复现**PPO 的 argmax**，而 PPO 打亚军是 **0W-16L**
   （`docs/ppo_v3_m20_vs_runnerup_20261119.md`）⇒ "更像 PPO"未必"更能赢"；这一步只能证明
   **"先验可以便宜地复现 PPO"**，棋力要上对局才知道。
2. **holdout 是"同分布的不同局"**（都是 `collect_v3_full` 那批自对弈的局面）⇒ 真实对亚军时局面分布不同
   （我们金币更少、塔更少），一致率会掉；上对局前应先看 `[cls-prior]` 收尾行的实测一致率。
3. **计时受机器负载影响大**（同一段代码空载 0.84 ms / 有 6 局并行 1.26-2.67 ms）⇒ 本文的毫秒数
   只能当**量级**；比值（tiny_cnn ≈ 3-6× 现役）更可靠。
4. `ppo_root` 的"根"是**每棵树**的根（per-candidate 形态下 = 每个候选一个根）⇒ 它的 PPO 调用数是
   `n_cand` 次/决策，不是 1 次。`AZAI_CLS_PRIOR_PLY` 可以把它往深处放（成本线性涨）。
5. 只蒸了**类分布**，没有蒸"位置"（位置层仍是 `s1hp`/catalog 规则）⇒ 先验变好只影响**选类**。

## 7. 建议的下一步（**等通知再跑**）

| 臂 | 命令（一行） | 想看什么 |
|---|---|---|
| **P1（首选）** | `AZAI_SPARSE_UCB_PRIOR_CKPT=checkpoints/ppo_cls_prior_statsmlp_distilled.pt` + 现役 BASE，打**亚军** 16 局 | 先验"像 PPO"到底值几场胜（成本 +2%） |
| P2 | 同上但打 **pin**（作者参赛 AI） | 对手侧的可比读数 |
| P3 | `AZAI_CLS_PRIOR=ppo_root`（`AZAI_CLS_PRIOR_PLY=0`）+ 现役 BASE，打亚军 | 分层方案（PPO 只用在根）值不值 |
| P4 | `AZAI_CLS_PRIOR=tiny_cnn`（**先摊薄棋盘编码**，否则 +30~63% 耗时） | 棋盘信息在 KL 上的优势能不能换成胜场 |

## 8. 复现（离线，全部单进程）

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 蒸馏（192 局 → 13.1 万决策 → 两个学生；CPU 约 5-6 min）
$P code/test_match/distill_ppo_class_prior.py --distill-prior-to tiny_cnn,stats_mlp \
    --epochs 6 --lr 3e-3 --out checkpoints/ppo_cls_prior_tinycnn.pt \
    --json training_history/cls_prior/distill_ppo_20261119.json
# ② 三档 + off 逐位不变的自检
$P code/test_match/_m20_cls_prior_unit.py --ckpt checkpoints/ppo_cls_prior_tinycnn.pt
# ③ 想看"再加宽能不能更好"（本次没跑）
$P code/test_match/distill_ppo_class_prior.py --distill-prior-to tiny_cnn --sweep-ch --epochs 6
```
