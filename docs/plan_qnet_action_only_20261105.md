# 计划：训练一个"动作-only 静态 Q 网" Q(a)，量出 ∂Q/∂a 里的共线污染（2026-11-05）

## 动机

现役 `qnet_terminal.pt`（`QActionNet` = 值网 encoder(state) ⊕ action_mlp(24 维) → q_head）
已经给出读数：**∂Q/∂闪电 = +0.040（全场 100% 正、排名 #1）、∂Q/∂建塔 = −0.007、
∂Q/∂HOLD = +0.0075**（`docs/qnet_hold_value_unfreeze_20261102.md` §2、
`code/coin_experiments_retest_20261102.md` §5 的另一口径 +0.0485）。

但这张读数表有两个互相纠缠的怀疑：

1. **真实效应**：闪电确实值钱（+0.040 ≈ 0.8 HP）；
2. **共线污染**：自对弈数据里"放闪电"只发生在**已经优势/有钱**的局面（1660/172752 帧），
   "HOLD/降级"更多发生在**劣势/没钱**的局面。任何在动作上做条件平均的模型都会把
   "动作出现在什么局面"学成"动作本身好坏"。

要做的就是把这两者分开：训练一个**根本不看局面**的 Q(a)，它的读数就是纯 E[value|a]
（= 共线污染的全部内容），再和条件 Q(s,a) 相减 ⇒ 得到污染的量化值。

## 交付物

1. `code/test_match/train_qnet_action_only.py`
   * `--train`：读 `training_history/qnet_action/cache`（172,752 帧 / 256 局），
     `action`(24 维多重集) → **24-64-ReLU-128-ReLU-1**（= 去掉 state_embed 的 QActionNet 的
     action_mlp+q_head），MSE 对 `label_terminal` 训，按局切 val（20 局），存 ckpt。
   * `--analyze`：静态动作价值表 / 常见组合 / 与条件 Q(s,a) 对比 / 金币分桶共线证据。
2. `docs/qnet_action_only_20261105.md`：结果 + 结论。
3. checkpoint 拷 `checkpoints/`，登记 `docs/checkpoints.md`。

## 分析设计

| 小节 | 量 | 怎么算 |
|---|---|---|
| §2 静态表 | `Q(1_c)`、`ΔQ_c = Q(1_c) − Q(1_HOLD)`、`∂Q/∂a_c`@HOLD | 24 个 one-hot 前向；×20 换成 HP（terminal 标签 = 血量差/20） |
| §2 组合 | build+lightning、down×2+lightning、pure build/pure HOLD… | 直接构造多重集向量前向 |
| §3 对比 | 条件 `mean_s[Q(s,1_c) − Q(s,1_HOLD)]`、条件 `mean_s ∂Q/∂a_c` | 全量 172,752 帧过 `qnet_terminal.pt`（encoder 每帧一次，动作向量批量） |
| §3 污染量 | `污染_c = 静态ΔQ_c − 条件ΔQ_c` | 逐类相减；并给共现统计（E[label\|c 出现]−E[label\|c 缺席]、E[coins\|c 出现]）作旁证 |
| §4 共线证据 | 金币桶 × (动作构成, 静态 Q(chosen), 条件 Q(s,chosen)−Q(s,HOLD), 真实 label) | 7 个金币桶（同 probe 口径） |

## 判读预期（先写下来，跑完对照）

* 静态 Q(HOLD) 应该**明显低于** Q(闪电)：HOLD 帧 66.6% 且集中在低币/劣势局面；
  ⇒ 静态表会把"HOLD 是坏动作"读出来，而条件 Q 网给 HOLD 正边际（+0.0075）。
* 若污染_c ≈ 共现优势_c（HP 单位），而条件边际仍在，则结论是
  **"闪电>建塔>HOLD"里含相当一块共线污染，但闪电相对建塔的真效应方向不假，只是量级被放大**。
* 无训练信号的类（2/3/4/6/7/8/10/11/12/14/15/21/22 在数据里出现 0 次，18 EMP 只 7 次）
  读数无意义，表里要标出来 —— 同时它们的散布本身可以当"纯外推噪声量级"的标尺。

## 数据/环境

* cache：`board/stats/action/player/coins/cd_lightning/label_*`，172,752 帧、256 局，
  `label_terminal` mean=0.000 std=0.533（±1 clip，1 单位 = 20 HP），
  HOLD-only 帧占 66.6%，含闪电帧 1,660（0.96%）。
* 完整 Q 网：`training_history/qnet_action/qnet_terminal.pt`（冻结 encoder，
  encoder 来自 `checkpoints/posnet_A_k5_m32.pt`，state_dim=128，动作 emb=64）。
* GPU RTX 5060 Laptop；小 MLP 训练秒级，条件通路全量前向分钟级。

---

## 追加（2026-11-06，用户中途追加）：软去局面化对照臂

**动机**："硬"去局面化（砍掉 `state_embed`）会同时改掉函数类，所以需要一条"软"的对照：
保留 `state_embed`、只在损失里罚 `Q` 对局面的依赖，看它学出的动作价值与硬网是否一致。
一致 ⇒ "动作信号被局面洗掉"是数据层面的混淆、换正则也躲不开；不一致 ⇒ 条件读数不是共现统计换包装。

**做法**（同一个脚本，`--train-gp` / `--analyze-gp`）：

```
loss = MSE( Q(s,a), label ) + λ · mean_batch( || ∂Q/∂state_emb ||² )
```

* 模型 = 原版 `QActionNet`（encoder 冻结，只训 `action_mlp + q_head`）；
  `state_emb` detach 后 `requires_grad_`，一次 `autograd.grad` 拿 ∂Q/∂state_emb（128 维，不反传 board）。
* λ ∈ {0（同配方对照）, 0.1, 1, 10}；Adam 3e-4、batch 512、4 epoch、同 seed、同 20 局留出。
* 读数口径**两条都要报**：软臂的 `∂Q/∂a@HOLD` 既跟硬网的**边际**（同口径）比，也跟硬网的**离散 ΔQ** 比
  —— 硬网在多重集上强非线性（它自己的 ΔQ vs 边际 r 只有 0.75），两个口径不能混。
* 附加读数：`mean||∂Q/∂se||²`（惩罚压到多少）、`Q(s,HOLD)` 跨帧 std（"还剩多少局面依赖"）、val R²。

**预期（先写下）**：λ↑ 会让软臂单调向硬网漂移；若 λ=10 仍拿不到硬网、且小 λ（0.1）下动作边际几乎不动，
则结论是"混淆在数据里（只能靠彻底不看局面拿回共现统计），但它冒充不了条件读数"。

**结果见** `docs/qnet_action_only_20261105.md` §5。
