# 计划：Q(s, a_actual) 与 V(s) 随金币的曲线（10 币一组，coins<150）

> 日期：2026-11-06
> 目标产出：`docs/figures/qnet_actual_vs_coins_10bin.png` + `docs/qnet_actual_vs_coins_20261105.md`
> + 脚本 `code/test_match/plot_qnet_actual_vs_coins.py`

## 1. 想问什么

现役值网 `V(s)` 只吃局面、不吃动作，看不出"这个局面下**实际走的那一手**到底好不好"。
Q 网 `Q(s, a)` 把动作多重集喂进输入、用**同一套终局标签**回归 ⇒ 若它学得动，
`Q(s, a_actual)` 应该能在"金币低（买不起该买的东西）"的那一段**低于** `V(s)`，
把"低金币时实际决策其实不好"这件事显式读出来。本页就是把两条曲线画在同一张图上对比。

三句话要回答：① `Q(s,a_actual)` 随金币怎么变 ② 和 `V(s)` 差在哪（量级/形状/90 处）
③ Q 网吃了动作后是否更能反映"低金币决策不好"。

## 2. 数据（已存在，不重算）

| 用途 | 来源 | 规模 |
|---|---|---|
| 局面 / 动作 / 金币 / 终局标签 | `training_history/qnet_action/cache/{board,stats,action,player,coins,cd_lightning,label_terminal}.npy` | 172,752 决策点 / 256 局 |
| Q 网 | `training_history/qnet_action/qnet_terminal.pt`（label_mode=terminal，val MSE 0.20318 / r=+0.648） | 26k 可训参数（encoder 冻结） |
| 值网 V(s) | `checkpoints/posnet_A_k5_m32.pt` 的 `value_state`（`load_three_models` 的 `value_model`） | — |
| 真值参照 | `cache/label_terminal.npy`（= 该局该家终局 HP 差，已逐行核对 == `decisions.npz['value_target']`） | — |
| V 交叉校验 | `training_history/rollout_softmax_s1_20261105/decisions.npz` 的 `V`（同一批 172,752 行，行序一致） | — |

`action` 列 = 该决策点**实际选中**的 24 维动作多重集（`build_cache` 里 `encode_ops(chosen)`）。

## 3. 单位对齐（关键，先验证再画）

* `label_terminal` ∈ [-1, 1]，= `clip((hp_self − hp_enemy)/20, ±1)` ⇒ **标签单位 = HP/20 = "V"**。
  已用 `decisions.npz` 的 `hp_us/hp_opp` 末帧 + 逐行 `value_target` 相等验证（`cache/label_terminal.npy`
  与 `decisions.npz['value_target']` 逐位相同）。
* Q 网是**对同一批 terminal 标签**做 MSE 回归 ⇒ 它的输出天然在 V 单位，`HP = 20 × Q`。
* **值网必须取 `tanh`**：value head 是裸线性（无 tanh），裸输出能到 −1.78..+2.69（= −35.7..+53.8 HP），
  而 terminal 标签被 clip 在 ±1（±20 HP）；部署口径就是 `value = tanh(裸输出)`
  （`az_selfplay.make_three_net_fn` 的 `value_tanh=True` 默认，`extract_softmax_s1.py` 存 `V` 时也这么算）
  ⇒ **只有 `tanh(raw)` 才是和 "HP/20" 同尺度的 V**，`HP = 20 × tanh(raw)`。
  脚本默认此口径并交叉校验 `decisions.npz['V']`（max|Δ| = 8.6e-07）；
  `--v-tanh 0` 保留裸输出作对照（那一版 V 在高币段会虚高，已实测：裸口径下 V 的 140-150 币均值 +7.36 HP、
  偏差 +2.91 HP；tanh 口径下 +4.64 HP、偏差 +0.18 HP ⇒ **结论会变**，所以这步不能省）。
* 脚本里显式打印三者的 raw 范围/标准差，并断言 `label_terminal` 落在 [-1,1]；
  图上左轴写 HP、右轴写 V，标题注明 `HP = 20×`。

## 4. 做法

1. 一次前向拿两个数（值网 encoder 共享）：`out = model.encoder(board, stats)` →
   `V = tanh(out["value"])`、`state_emb`，再 `Q = q_head(cat(state_emb, action_mlp(action)))`。
   冻结 encoder 的 Q 网下这与 `QActionNet.forward` 逐位等价（脚本里抽样断言 max|Δ|=0）。
2. 交叉校验：`V` 与 `decisions.npz["V"]` 的相关系数 / 平均绝对差（行序一致）。
3. 分箱：`lo = coins // 10 * 10`，只保留 `lo < 150`；每箱求 `V`、`Q`、真值 `label` 的均值 + SEM。
4. 预测质量：每箱 `corr(V,真值)`、`corr(Q,真值)`、`RMSE(V)`、`RMSE(Q)`（HP 单位）。
5. 画图：两条线（V 黑 / Q 蓝）+ 橙色竖虚线"闪电价 90"，纵轴按数据自适应裁剪，
   下方面板画每箱 `n`（log）。
6. 稳健性：同一批数据再跑一次 `qnet_terminal_unfreeze.pt`（解冻 encoder，val MSE 0.20204），
   只在表/md 里报 corr，不占主图。

## 5. 口径风险（写进 md）

* **观测分箱，混杂口径**：coins 是局面质量的代理（币多 ⇒ 后期/优势局），箱间差别不只"金币不同"，
  所以**只读形状与 Q vs V 的相对关系**，不读斜率绝对值（同 `docs/rollout_softmax_coin_curve_10bin.md`）。
* terminal 标签**一局一值**，对决策级只有弱监督（同一局内所有决策共享终局标签）⇒
  Q 网学到的更多是"局面开局质量 + 动作粗粒度偏好"，而不是逐步因果收益；结论按此限定。
* `Q(s,a_actual)` 只在"实际选择"上打分，不构成反事实对比；"Q 比 V 更能反映低币决策差"
  只能读成**预测真值的能力**（corr/RMSE），不能读成"该决策造成了多少 HP"。

## 6. 交付

* `code/test_match/plot_qnet_actual_vs_coins.py`（≈53 s，含 3 次 172,752 行前向）
* `docs/figures/qnet_actual_vs_coins_10bin.png` + `.json`
* `docs/qnet_actual_vs_coins_20261105.md`（10 币分箱表 + 图 + 三句话结论）
* `match_results/plot_qnet_actual_vs_coins.log`（stdout）
