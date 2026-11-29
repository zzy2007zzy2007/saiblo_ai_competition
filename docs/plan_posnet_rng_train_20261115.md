# 计划：位置网 v3 训练（标签 `Δhp_us@32`，只训 `pos_state`）+ 诚实离线验收

日期：2026-11-17
上游（口径已定稿，本文**不重新讨论**）：
`docs/pos_label_channel_sweep_20261115.md`（通道扫描：**V3 = `Δhp_us@32`** 最优，K=128 时 split-half ρ **0.680**、
外样本 top-1 增益 **+0.498 HP** = 剂量物理上限 0.558 的 90%）、
`docs/plan_posnet_retrain_20261115.md` §6（训练与验收三层口径）。
数据：`training_history/pos_rng/chan20_k128.npz`（20 局 / 435 dp / 12 格 / K=128）；
扩规模 `chan60_k128.npz` 由父会话在后台采集中（到货后重训一遍，**本会话不再起采集**）。

---

## 1. 锁死的口径（逐条对应上游文档）

| 项 | 值 | 来源 |
|---|---|---|
| 标签通道 | `adv = (us32 − hold_us32).mean(axis=2)`（**逐 (格,k) 减同一条 k 的 HOLD**，再对 k 取均值） | sweep §1/§7（V3） |
| ⚠️ 必须有 HOLD | 漏了 `hold_us32` ⇒ 标签变成「绝对血量」= 局面难度混杂，排序全错 | 任务书 + `collect_pos_rng_labels.py:_channel_d` |
| 归一化 | 类内 per-decision z-score：`(adv − mean_c)/std_c`（12 格，含 mask）；clip ±3σ | plan §4 L1 |
| 损失 | 软 listwise CE：`CE( softmax(z(adv)/τ), softmax(z(pred)/t) )`，**预测侧也 per-dp z-score**（对齐两侧量纲） | plan §6；`train_pos_rollout.py:131-139` |
| τ | 扫 0.2 / 0.5 / 1.0；`t = 1.0` 固定 | plan §6（本文件 §4 给出选法） |
| **禁止** | MSE / Pearson 回归 | plan §6（历史把建塔 @1 从 14% 压到 10.5%） |
| 训练范围 | 只训 `pos_state`；`class_state`/`value_state` **逐位不动**，用 `az_train.save_three_net` 写三网 ckpt | plan §6 + `train_pos_rollout.py:11` |
| trunk 冻结 | **默认 = `head`**（只训 `action_map_conv` = 位置头 1×1 conv，1552 参数；`initial_conv/resblocks/stats_mlp` 全冻）。`full`（整个 `pos_model`，4.5 M 参数，历史脚本口径）**只作对照臂跑一次**：实测它严重过拟合（train CE 0.66 vs val 2.67）、留出指标反而更差 ⇒ 见 `docs/posnet_rng_train_20261115.md` §5/§7 | 任务书「trunk 冻结」；20 局 435 dp 上已用数据裁决 |
| 起点 ckpt | `checkpoints/posnet_A_k5_m32.pt`（= incumbent） | 任务书 |
| 切分 | **按局（seed）5 折**，一局绝不跨折 ⇒ 每 dp 都拿到「没见过该局」的预测（OOF） | 任务书「按局切分」 |

### 1.1 坐标轴序（已用逐位对拍钉死，不是猜的）

`collect_pos_rng_labels.py` 落盘 `cell = (x, y)`（模块头 §「四条边界」第 4 条），
本轮**又做了一次逐位对拍**：把 `chan20_k128.npz` 的 `board/stats` 灌回 `posnet_A` 前向，取

* `am[0, cell[0], cell[1]]`：与 npz 的 `pos` 字段 **corr = 0.99999998、max|diff| = 0.0029**（= fp16 落盘误差）；
* `am[0, cell[1], cell[0]]`（转置）：corr = **0.181**、max|diff| = 9.10。

⇒ **正确取法 = `am[b, cls, cell[...,0], cell[...,1]]`**，与 `train_pos_rollout.py:124` 的 loader 逐字一致。
（`train_pos_rollout.py` 头部注释里 "(row,col)=(y,x)" 是**过期**说法，`collect_pos_rng_labels.py:45-47` 已经点过这个自相矛盾；
本轮以字段实测为准，脚本里保留 `--cell-order` 开关以便随时复验。）

---

## 2. 「trunk 冻结」的两种读法 —— 用数据裁决，不靠猜

架构（`code/my_ai/network.py:239-307`）：`action_map = action_map_conv(spatial_feat)`，
`spatial_feat = resblocks(initial_conv(board))`。三网 ckpt 里 `pos_state` 是一整个 `AntWarNetwork`
（含 trunk + 三个头），但搜索只读它的 `action_map`。

* 读法 A（**head-only**，任务书字面）：冻 trunk，只训 `action_map_conv` ⇒ 1552 参数、位置分数是 64 维特征的**线性读出**；
* 读法 B（**full**，历史脚本 `train_pos_rollout.py` 口径）：整个 `pos_state` 都训 ⇒ 4.5 M 参数。

两种都跑、同口径报，主口径按任务书取 **head**，full 作为敏感性（若 head 明显差 ⇒ 说明「trunk 冻结」这条约束本身是瓶颈，
这比硬挑一个好看的数字更有信息量）。

---

## 3. 评估协议（诚实性的关键）

1. **按局 5 折 CV**：20 局 → 5 折 × 4 局；每折用 16 局训、4 局预测；拼出 435 dp 的 **OOF 预测**（每 dp 只被「没见过它的局」的模型预测一次）。
2. **不做早停选点**（避免用验证集挑 epoch 的乐观偏差）：固定 epoch 数，报最后 epoch 的结果 + **完整 train/val CE 曲线**；
   τ 用两种方式处理并**都报**：(i) **预注册主口径 τ=0.5**（网格中点，不看 holdout 选）；(ii) 嵌套内层 CV 选 τ（外层 5 折内、内层再 4 折选 τ，holdout 完全不参与）；
   另外把 τ×scope 的**整张网格**报出来，并明确标注「若允许拿 holdout 挑 τ 的最好行是乐观上界」。
   > ⚠️ **实现修正（2026-11-17，跑之前就改的）**：嵌套的**内层准则不能用 CE**——不同 τ 的目标分布熵不同
   > （τ 越小目标越尖 ⇒ CE 天然更低），跨 τ 比 CE 会系统性偏向小 τ。改成内层 **Spearman**
   > （与主指标同口径的排序量，跨 τ 可比）。这一条在 20 局数据上实测确认过：用 CE 选时 5 折全选 τ=0.2；
   > 改用 Spearman 后 5 折选成 {0.2,0.5,0.5,1.0,0.2}（说明 τ 的差异本来就在噪声里）。
3. **额外加一个 in-sample 上界（4b，计划外但便宜且决定性）**：同一批 dp 训练 + 评估（乐观），用来分开
   「标签不是特征的函数（换架构/加数据都没用）」与「泛化差（数据太少）」——见结果文档 §7。
4. **主指标**（每 dp 一个，取中位/均值；**不用值网 recall**）：
   * `ρ = Spearman(net 分数排序, adv 排序)`；
   * **捕获率** `= (adv[net 的 argmax] − mean_12) / (adv[真最优格] − mean_12)` ⇒ net 吃掉多少「最优 vs 平均」；
   * net 选中格在 adv 分布中的**分位**（`(#adv更小 + 0.5·#并列)/12`；随机 ⇒ 0.5，完美 ⇒ 0.958）；
   * top-1 命中率（选中格 == adv argmax）；
   * HP 增益 `adv[选中] − mean_12`（与 sweep 的 `gain_all` 同口径，便于对照 0.498/+0.557）。
   * 同时给 **8 个随机格**子域的同一套读数（`is_top==False`）：12 格里那 4 个 top 格是 **incumbent 自己挑的**
     ⇒ 12 格口径对 incumbent 有轻微偏利，8 格口径没有。
4. **对照组 incumbent**：`posnet_A_k5_m32.pt` 的 `action_map` 同口径读数（它是零训练基线，且没看过这些标签）。
5. **显著性**：逐 dp 配对差 `Δ = net − incumbent`，**按局 cluster bootstrap**（重采 20 局，4000 次）给 95% CI；
   另报 sign-flip 置换检验的 p 值（配对的）。判据要求「Δρ 的 CI 下限 > 0」。
6. **天花板（标签噪声导致）**——三档都给：
   * **split-half K=64**（任务书指定）：128 条流随机对半，A 半选 argmax、**B 半**评估 ⇒ 捕获率天花板；重复 50 次；
   * K 曲线：`K_sel ∈ {8,16,32,64}` 的同一口径天花板（看「标签质量 → 可捕获比例」的形状）；
   * `K_sel=64 → 全 128 流评估`（偏乐观，因为评估里有 64 条是选格用过的流）＋ **in-sample 极差** `E[max(adv)−mean(adv)]`（HP 量纲的物理上限，sweep 报 0.557）。
   * 读法：net 的捕获率要跟「**同口径天花板**」比，而不是跟 1.0 比；距离天花板越近 ⇒ 剩下的是数据/噪声，不是方法。

---

## 4. 判据（预注册，跑之前写死）

| 项 | 阈值 | 判定 |
|---|---|---|
| 捕获率 | `net − incumbent ≥ +0.15` | 且 |
| Spearman | 配对按局 bootstrap 的 95% CI **下限 > 0** | ⇒ **值得进下一步**（搜索内落点探针 → 镜像 A/B） |
| 如果不过 | —— | 写清原因（数据太少 / 标签噪声天花板 / trunk 冻结 / 无位置信号），**不硬推 A/B** |

同时给「离天花板多远」：若 `capture_net / ceiling_K64 ≥ 0.8` 但绝对值仍低于 incumbent+0.15 ⇒ 结论是**标签噪声上限**；
若 `capture_net` 远低于天花板且 val CE 一路下降而 train CE 贴近 0 ⇒ 结论是**数据太少（435 dp）过拟合**。

---

## 5. 产出

| 文件 | 内容 |
|---|---|
| `code/my_ai/az_intent/train_pos_rng.py` | 训练 + OOF 评估 + 天花板 + 报告（一次跑完，写 `.report.txt` / `.json`） |
| `docs/posnet_rng_train_20261115.md` | 主指标表（net vs incumbent vs 天花板）+ 过拟合曲线 + 是否进下一步 |
| `checkpoints/posnet_rng_k128_20261115.pt` | **只在留出指标真的优于 incumbent 时**产出（`save_three_net`，`class_state`/`value_state` 逐位不变） |
| `docs/checkpoints.md` | 同上，只有真的更好才登记 |

commit：仓库身份 `zzy2007zzy2007`，trailer 带 `Co-authored-by: dsh-agent` / `Session-Id` / `Session-Parent`。

---

## 6. 已知坑（逐条会检查）

1. **漏 HOLD** ⇒ 本轮用 `hold_us32` 显式配对，脚本里断言 `adv` 与 `_channel_d(...,'32',0.0)` 逐位一致（自检项，见 `--selfcheck`）；
2. **坐标转置** ⇒ 已逐位对拍（§1.1），并保留 `--cell-order` 开关；
3. **12 格抽样偏差**（4 top 由 incumbent 挑）⇒ 双口径（12 格 / 8 随机格）；
4. **holdout 只有 4 局/折** ⇒ 用 5 折 OOF + **按局 cluster bootstrap**，不用「单折单读数」下结论；
5. **同一局内 dp 相关** ⇒ 显著性一律按局 cluster，不按 dp 独立；
6. **别用 MSE/Pearson**、**别用值网 recall** ⇒ 损失/指标已锁；
7. **ckpt 单变量**：只写 `pos_state`，`class_state`/`value_state` 逐位断言不变；
8. **K 抽样噪声** ⇒ 训练用全 K=128 均值，评估也用全 K 均值（不是同一条流的子集），天花板单独用 split-half 估。

---

## 7. 本轮追加的臂（2026-11-17，计划外；由父会话/用户批准，判据与 B 相同）

B（β2 / 解冻）、C（显式几何特征）、E（从零小 CNN）三组臂在**跑之前**追加，判据统一为：
**OOF 捕获率 ≥ 0.20 且 in-sample−OOF gap 收窄且不塌缩**（塌缩判别 = `pattern_std` 明显 >0、`ρ vs incumbent` <1）。

| 臂 | 训练范围 | 为什么要它 |
|---|---|---|
| **B** | head × β2∈{0.999,0.9}；解冻最后 1~2 个 resblock × β2 | 排除「β2 塌缩」与「容量档位」两个替代解释 |
| **C** | head + **8/12 张显式几何特征图**（零初始化并入 1×1 conv）；另有 geo-only 消融 | 1×1 读出平移等变 ⇒ 表达不了「到基地/敌基地方位」；board 没有 base camp 通道 |
| **E** | **从零训的位置专用小 CNN**（4-6 层 × 32-64 ch，55-128 k 参数，不带 class/value 头） | head（1552）in-sample 只有 0.168、full（4.5 M）OOF 只有 0.173 ⇒ 中间档从没试过；且预训练 trunk 是**为 class/value 训的** |
| E2 | 小 CNN + C 的几何通道（拼在输入） | 从零训时几何通道最自然的接法 |

**E 的特有判读规则（预注册）**：若 E 出现 **in-sample ≫ OOF**（in-sample >0.5 而 OOF <0.2）⇒ **容量够了、数据不够**
⇒ 明确建议上 D（扩数据），不自己加数据。

**实现补充**（写进 `train_pos_rng.py`，都是可复用的开关）：
`--beta2/--beta1`（显式 Adam betas）、`--unfreeze-blocks N`（带冻结前缀缓存）、`--lr-trunk`、`--weight-decay`、
`--early-stop`（按折 val CE；报告里固定 epoch 与早停**两列都给**，因为早停是用 holdout 选点、偏乐观）、
`--geo-feats/--geo-ver {1,2}/--geo-only`、`--scopes scratch` + `--small-ch/--small-conv/--small-dropout/--epochs-scratch/--lr-scratch/--cosine`、
`--save-small`（小 CNN 单文件落盘，因为架构与 `pos_state` 不同）、`torch.manual_seed`（dropout 可复现）。
多臂汇总用 `code/my_ai/az_intent/report_pos_rng_arms.py`。
