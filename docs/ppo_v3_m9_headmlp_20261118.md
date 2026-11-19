# PPO v3 · M9 —— **零初始化残差 MLP 头**（`--head-mlp {0,64}`）

状态：**M9 交付**（代码 + T20 单测 20/20 + 本文）。身份：只加了一条**可选**的头支路，
`--head-mlp 0`（默认）**逐位等于**旧代码；`--head-mlp 64` 的**初始**策略与 `0` **逐位相同**。

被测基线/来源：`docs/ppo_v3_m8_build_decision_20261118.md`（建塔 98% 由棋盘 embedding 决定、
stats 只解释 22.1%、金币系数仅 +0.1375）；`docs/ppo_design_20261117.md` §7.0（D-M2-x 系列）。

**三句话结论**：

1. 现在的头是 `logits = W_lin·[emb(32) ⊕ stats(42)] + b_lin` —— **加性**。骨干只看 board，
   `stats` 只在头里拼进来 ⇒ `board × stats` 的**乘性交互结构上不存在**（"金币够 **且** 敌蚁靠近
   才建塔"这类条件规则表达不出来）。M9 补的正是这条**结构性缺口**，不是一个新超参；
2. 残差支路的**输出层 `W2/b2` 零初始化** ⇒ 支路输出是**精确的 `0.0`**（不是 `1e-7`）⇒
   `head_mlp=64` 与 `head_mlp=0` 的 logits **逐位相同**（实测 `max|Δ| = 0.0`）、
   `ratio@epoch0 = 0.0e+00`。所以"从线性 ckpt 升级"这个动作**在行为上不可观测**，
   升级臂与对照臂从**同一个策略**出发 ⇒ A/B 只差"头有没有多一条可学的交互通道"这一个变量；
3. 代价是**首步** `W1/b1` 的梯度**恰为 0**（`∂L/∂W1 ∝ W2 = 0`，实测第 1 步 `|grad|` 和
   `W1 0.000e+00 / b1 0.000e+00`，第 2 步 `W1 1.741e-02`）⇒ 第一条 minibatch 只训 `W2/b2`
   （+ 骨干 + 线性头），支路从第 2 步起才开始成形。这是"零初始化残差"的标准代价，换来第 2 条。

---

## 1. 动机（结构性，不是调参）

| 事实 | 出处 | 后果 |
|---|---|---|
| 骨干 `conv×6 → GAP` **只看 board** | `ppo_v3_arch.SmallPolicyNet.encode_parts` | `emb` 里没有 `stats` 信息 |
| `stats(42)` 只在头里**线性**拼接 | `Policy.forward`：`cat([emb, stats]) → Linear(74→24)` | `stats` 只能**整体平移**各动作的 logit，**不能门控 board 特征** |
| 建塔决策 **98.0%** 方差来自 `w·emb`、`22.1%` 来自 `w·stats`（负协方差 −20.0%） | M8 §3 | 现在策略是"看图"决定建不建塔；"算账"（金币/冷却）只是弱的加性偏置 |
| `coins_us/300` 的系数只有 **+0.1375**（拆塔 +0.0393） | M8 §3 | 金币**不是**主因 ⇒ "钱够且危险才建塔"这类**条件**规则根本没被表出 |

**M9 的定位要说清楚（否则容易读错方向）**：M8 同时提示"纯 MLP 头的**预期收益有限**"——它只让
`stats` 变成**非线性的加性项**，而 `stats` 只解释 22% 的方差。M9 的价值是**把交互结构变成可能**
（并让"从现成 ckpt 升级"零成本：不重训、不换骨干、不破坏已学策略），**不是**"一定涨点"。
所以 M9 的副判据是：**若 200 iter 后仍无差异 ⇒ 瓶颈不在头的表达力**（该去做 FiLM/广播门控，
或按 M8 建议 3 在 observation 里显式给"下一座塔成本"）。

## 2. 实现

### 2.1 公式

```
x            = [emb(32) ⊕ stats(42)]                       # 74 维（head_stats=True）
logits       = (W_lin · x + b_lin)  +  (W2 · ReLU(W1 · x + b1) + b2)
                └── 原来的线性头，从 ckpt 原样加载 ──┘   └── 残差支路：H=64，W2 = 0、b2 = 0 ──┘
```

### 2.2 代码落点

| 文件 | 改动 |
|---|---|
| `code/my_ai/az_intent/ppo_v3_arch.py` | 新增 `HEAD_MLP_CHOICES=(0,64)` / `HEAD_MLP_DEFAULT=0` / **`ResidualHeadMLP`**（`fc1: 74→64`、`ReLU`、`fc2: 64→24`，`fc2` 的 `W2/b2` **零初始化**）/ `make_residual_head()` |
| `code/my_ai/az_intent/ppo_v3.py` | `Policy(head_mlp=0)`；`self.class_head_mlp`（`None` 当 `head_mlp=0`）；**`Policy.head_logits(x)`** 是头的唯一出口（`forward` 只调它）；**`Policy.add_head_mlp(h)`** = 原地升级；`param_counts()` 多 `head_linear/head_mlp_branch/head`；CLI `--head-mlp`（dry-run 也能用） |
| `code/my_ai/az_intent/ppo_v3_collect.py` | `policy_spec()` 记 `head_mlp`；`build_policy()` 按 spec 重建（**worker 侧**的关键：否则 8 个 rollout worker 的 state_dict 会缺 `class_head_mlp.*`，`strict=True` 立刻崩） |
| `code/my_ai/az_intent/ppo_v3_train.py` | `--head-mlp {0,64}`；`save_ckpt` 存 `head_mlp`（spec + 平铺双份）；`load_ckpt(head_mlp=…)` 做**升级 / 拒绝降级**；`configure_train_scope` 把残差支路设为可训；`ckpt_roundtrip` 校验 `head_mlp`；每次 `iter` 的 JSONL 记 `head_mlp` |
| `code/test_match/test_ppo_v3.py` | **T20**（6 组断言） |
| `code/test_match/m9_headmlp_grad_probe.py` | 一次性读数：**首步 `W1/b1` 梯度 = 0**（§4 的实测来源） |
| `code/test_match/m9_headmlp_ckpt_probe.py` | 一次性读数：真 ckpt 的**升级/往返/worker 重建**（§5.3） |

### 2.3 参数量

| | 头 | 合计 |
|---|---|---|
| `head_mlp=0` | 线性 `74·24 + 24` = **1,800** | **56,136** |
| `head_mlp=64` | 线性 1,800 + 残差（`74·64`=4,736 + `b1` 64 + `64·24`=1,536 + `b2` 24 = **6,360**）= **8,160** | **62,496** |

（+6,360 = **+11.3%**；RTX 5060 Laptop 上可忽略。T20 断言 `±1`。）

### 2.4 CLI 语义（三种情况，全部实测）

| 场景 | 行为 |
|---|---|
| 新建 / `--head-mlp 0` | **旧代码逐位**（`class_head_mlp = None`，`state_dict` 键完全不变） |
| `--resume <线性 ckpt> --head-mlp 64` | **原地升级**：`W_lin/b_lin` 从 ckpt **原样加载（不重新初始化）**、残差支路零初始化、日志打 **`head_mlp_upgraded=True`**；logits 与升级前逐位相同 |
| `--resume <head_mlp=64 ckpt> --head-mlp 0` | **报错退出**（exit code 2 + 明确提示 `要续训这一臂就传 --head-mlp 64`）——不静默丢已训的支路 |
| `--resume <64 的 ckpt>`（不给 `--head-mlp`） | **跟随 ckpt**（`load_ckpt(head_mlp=None)`）⇒ 64，正常续训 |

> ⚠️ 唯一"看起来像不兼容"的一条就是上表第 3 行：**`--head-mlp` 的默认值是 0**，所以拿 64 的 ckpt
> 续训时**必须显式写 `--head-mlp 64`**（`ppo_v3_train.py` 的 `--resume` 走 CLI 值）。没有 64 的
> ckpt 之前这条不会触发；`eval_ppo_v3*.py` / `load_ckpt(path)` 这类不给 `head_mlp` 的调用方**都跟随
> ckpt**，不受影响。

## 3. 为什么零初始化能"逐位等价"（浮点论证）

要求是 `max|Δ| == 0.0`，不是 `< 1e-6`。逐项核对：

1. **支路输出恒 0**：`W2 = 0` ⇒ `W2·h = Σ_k 0·h_k`。`0·h_k` 在 IEEE-754 下**精确为 0**
   （`h_k` 有限；ReLU 后 `h_k ≥ 0` 且有限，不存在 `0·inf = nan`）；`0 + 0 + … = +0.0`；
   再加 `b2 = 0.0` ⇒ 输出**每一位都是 0**。实测：`(res == 0.0).all() == True`、
   `max|res| = 0.0`；
2. **`logits + 0.0` 是恒等**：`x + 0.0 == x`（对任意有限 `x`，含 `x = -0.0` 时结果为 `+0.0`，
   数值比较仍是 `0.0`）⇒ 加残差前后**逐位相同**；
3. **不需要额外约束**：`W1/b1` 取默认初始化（随机）即可，因为它们的值被 `W2 = 0` **完全屏蔽**；
   ReLU 的 `inplace=True` 也不会碰输入张量以外的任何东西；
4. **为什么不"小随机"**：`W2 ~ N(0, 1e-3)` 会让 logits 偏移 `~1e-2`、`ratio@epoch0` 偏离 1
   （量级见 M1：1.88e-02 的差就能把闸门打红）⇒ "升级"和"重新初始化"两个变量会混在一起，
   A/B 不再干净，长跑的闸门也会误报。

> 补充（同一件事的另一种说法）：零初始化让**函数**在升级瞬间**不变**，只让**参数化**变（多了
> 一个可以离开原点的方向）。PPO 的 `logp_old` 是 rollout 时算的 ⇒ 若函数变了，`ratio` 立刻 ≠ 1，
> 而 PPO 的 clip 会把"升级当天的第一批样本"当成**策略已经漂移**处理 ⇒ 白白浪费一个 iter。

## 4. `W1` 首步梯度为 0 的说明（`∂L/∂W1 ∝ W2`）

**推导**（`h = ReLU(W1·x + b1)`，`y = W2·h + b2`）：

```
∂L/∂W1 = (∂L/∂h) · xᵀ ,   ∂L/∂h = W2ᵀ · (∂L/∂y)      ⇒  ∂L/∂W1 = W2ᵀ(∂L/∂y) xᵀ  ∝  W2
∂L/∂b1 = W2ᵀ(∂L/∂y)                                   ⇒  ∂L/∂b1 ∝  W2
```

`W2 = 0` ⇒ **第一步 `W1` 和 `b1` 的梯度恰为 0**（不是"很小"）。注意 ReLU 的导数也被 `W2ᵀ`
乘掉了，所以连"死神经元"问题都不会在这一步出现。

**实测**（`code/test_match/m9_headmlp_grad_probe.py`，tiny 后端 + 合成 buffer、单步 Adam）：

```
[m9] 第 1 步（W2=0）: |grad| 和 = W1 0.000e+00 / b1 0.000e+00 / W2 2.965e+00 / b2 3.730e-01 / W_lin 3.346e+00
[m9] 第 2 步（W2≠0）: |grad| 和 = W1 1.741e-02 / b1 4.248e-03 / W2 2.959e+00 / b2 3.714e-01 / W_lin 3.342e+00
[m9] 第 1 步后 |W2| 和 = 8.747e-01（Adam 已经把它推离 0）
```

**后果与接受理由**：

* 第 1 条 minibatch **只训 `W2/b2`**（+ 线性头 + 骨干）；`W1/b1` 在 Adam 里也**不动**
  （`exp_avg = 0.9·0 + 0.1·0 = 0` ⇒ 更新量 `0/(√0+ε) = 0`），只是 `step` 计数器 +1；
* 第 2 步起 `W2 ≠ 0` ⇒ `W1/b1` 开始有梯度 ⇒ 支路"两步成形"；
* **什么时候要担心**：若 `lr` 极大 / `ent_coef` 极大，`W2` 可能第一步就被推到很大，支路会
  "抢跑"并带来一次 `ratio` 抖动。生产配置（`lr_head=3e-4`、`max_grad_norm=0.5`、
  `minibatch=4096`）下第一步的 `|ΔW2|` 是 O(1e-3) 量级，`logits` 的变化仍在 `1e-2` 以内；
  这次不额外加"warmup"或"W2 微分学习率"——**若 M9 的 200 iter 里看到 iter0→iter1 的
  `clip_frac/approx_kl` 异常，先看这里**（这是唯一一个 M9 特有的失稳入口）。

## 5. 实测

### 5.1 T20 六条（**原文**，`python code/test_match/test_ppo_v3.py T20`）

```
[PASS] T20 零初始化残差MLP头(--head-mlp 64): ① 零残差支路输出 = **0.0**（全元素 == 0）；logits max|Δ|（新建 64 vs 0）= **0.0**、原地升级 = **0.0**；② 参数 56136 → 62496（残差支路 6360 = 4736+64+1536+24）；③ BN 0 个；dropout=0 时 train-vs-eval max|Δ| = 0.0；④ 可加性：线性头 3.5e-17、W2=0 的 MLP 3.5e-17（均 <1e-10 = float64 舍入）、W2 非零后 **0.2989** ≠ 0；⑤ head_mlp=64 的 ratio@epoch0 = 0.0e+00（<1e-5）；⑥ ckpt 64 往返 max|Δ| = 0.0（head_mlp 字段 = 64）、64 配 head_mlp=0 → ValueError ✓、0→64 升级（head_mlp_upgraded=True）max|Δ| = 0.0
```

逐条对任务书：

| # | 要求 | 实测 |
|---|---|---|
| 1 | 逐位等价 `max|Δ| = 0.0` | **0.0**（同 seed 新建）+ **0.0**（原地升级）；残差支路输出全元素 `== 0.0` |
| 2 | 参数 56,136 / **62,496**（±1） | **56,136 → 62,496**（残差 6,360） |
| 3 | BN 数 0；`dropout=0` 下 train/eval 逐位 | **0** 个 / **0.0** |
| 4 | `W2` 非零后非线性 ≠ 0；线性头恒 0 | **0.2989 ≠ 0**；线性头 **3.5e-17**（= float64 四次减法的舍入地板；`W2=0` 的 MLP 也是 3.5e-17 ⇒ 证明"零支路"没有引入任何非线性） |
| 5 | `head_mlp=64` 的 `ratio@epoch0 = 1 ±1e-5` | **0.0e+00** |
| 6 | 64 存/读往返 + `--head-mlp 0` 读 64 抛错 | 往返 **0.0**、`head_mlp` 字段 **64**；64 配 0 ⇒ **ValueError**；0 配 64 ⇒ 升级且 **0.0** |

### 5.2 全套 20/20

```
# 结果：20/20 PASS
```

⚠️ **两次默认参数的整跑都在 T16 挂了，但不是 M9 的问题**：T16 是真 dp 上扫
`available_classes → decode_action`（类 0 会走 s1hp，H=32），撞上
`AZAI_PPO_V3_POS_MAX_MS=500` 的**引擎护栏**（实测 548 / 538 ms，报错原文
`建塔 s1hp 单次耗时 548 ms > 500 ms ⇒ 几乎肯定是引擎选错…`）。**机器上还跑着 m7 长训
（8 workers + 1，本机 16 核）** ⇒ s1hp 被拖慢 5 倍。同一份代码：`T16` **单跑**（默认 500 ms 护栏）
通过、`AZAI_PPO_V3_POS_MAX_MS=1500` 整跑 20/20（这一跑里 T14 的 24 类定位只用 **2.25 ms**，
默认跑是 8.45 ms ⇒ 全是负载差异）。**M6 的文档里已记过同一现象**（"中途机器上还有训练在跑 …
用 `AZAI_PPO_V3_POS_MAX_MS=2500` 放行"）。复核命令：

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/test_ppo_v3.py T16                     # 单跑：PASS（默认 500 ms 护栏）
AZAI_PPO_V3_POS_MAX_MS=1500 $P code/test_match/test_ppo_v3.py   # 满载整跑：20/20 PASS
```

### 5.3 真 ckpt 的升级 / 往返 / **worker 重建**（`m9_headmlp_ckpt_probe.py`）

源 ckpt = 实盘基线 `training_history/ppo_v3_m5_long/iter0200.pt`（iter 200、`arch=small`、
线性头、56,136 参数）：

```
[m9] 源 ckpt：iter0200.pt（iter 200，arch small，head_mlp 0，参数 56136）
[m9] ① 升级：head_mlp 0→64、head_mlp_upgraded=True、参数 62496
[m9] ② 升级前后 logits max|Δ| = 0.0e+00
[m9] ③ 存/读往返：head_mlp=64、upgraded=False、logits max|Δ| = 0.0e+00
[m9] ④ 64 配 head_mlp=0 → ValueError ✓：❌ ckpt …\headmlp64.pt 是 head_mlp=64（带残差 MLP 头），但本…
[m9] ⑤ worker 侧重建（spec.head_mlp=64）：logits max|Δ| = 0.0e+00
[m9] ⑥ train_scope 之后：可训参数 62496（残差支路可训 6360/6360）
```

第 ⑤ 条是**长跑能不能起来**的关键：8 个 rollout worker 是用 `policy_spec` + `state_dict` 重建策略的
（`ppo_v3_collect.build_policy`），若 spec 不带 `head_mlp`，worker 建出来的网少 `class_head_mlp.*`
⇒ `strict=True` 直接崩。现在 spec 带 `head_mlp` 且重建后 logits **逐位相同**（否则 rollout 的
`logp_old` 与 update 的 `logp_new` 会在第一秒就对不上 —— 那正是 P1 的翻版）。

### 5.4 dry-run 冒烟（合成 buffer，不跑对局）

```
[dry-run] … head_mlp = 64；参数 = {'backbone': 11904, 'trainable': 4464, 'total': 16368,
          'head_linear': 792, 'head_mlp_branch': 3672, 'head': 4464, 'n_macro': 24}
[dry-run] iter0 {… "ratio_dev_max": 0.0, …}          # tiny 后端（head_in=32）
```

（tiny 后端每次进程启动的**骨干**权重是随机初始化的 ⇒ `--head-mlp 0` 与 `64` 两次独立进程的
`entropy` 不同（2.47074 vs 2.47076）**不是**残差支路造成的；同进程内的逐位等价见 §5.1 的 ①。）

## 6. 实验设计（**等 m7 `ppo_v3_m7_long2` 跑完再跑；现在不跑**）

### 6.0 前提与基线

* 现役基线 **m7** = `training_history/ppo_v3_m7_long2/`（`--resume training_history/ppo_v3_m5_long/iter0200.pt
  --iters 200 --games-per-iter 64 --workers 8 --device cuda --minibatch 4096 --aux-lambda 0.1
  --gamma 0.98019867 --ckpt-every 10 --seed 0 --profile`）；它的**终点**是
  `ppo_v3_m7_long2/iter0200.pt`，即谱系上 **iter 400**（m5_long 的 200 + m7 的 200）。
  跑完前用最新的 `iterNNNN.pt` 也成立（同一条轨迹上的更早点）。
* **M9 臂 = 与 m7 逐项相同，只多 `--head-mlp 64`**（其余参数一个都不许动，否则不是 A/B）。

### 6.1 训练（200 iter，约 2.3 h；`m5_long` 的 200 iter 是 8,341 s）

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
bash code/run_logged.sh m9_headmlp64 $P -u code/my_ai/az_intent/ppo_v3_train.py \
  --resume training_history/ppo_v3_m5_long/iter0200.pt --head-mlp 64 \
  --iters 200 --games-per-iter 64 --workers 8 --device cuda --minibatch 4096 \
  --aux-lambda 0.1 --gamma 0.98019867 --ckpt-every 10 --seed 0 --profile \
  --out-dir training_history/ppo_v3_m9_headmlp \
  --row-out-dir training_history/ppo_v3_m9_rows
```

### 6.2 **第一步自检（必须做，最便宜也最强）**

升级是"行为不可观测"的 ⇒ M9 臂的 **iter 0 必须与 m7 的 iter 0 逐项相同**（同 ckpt、同 seed、
同 γ ⇒ 同样的采样）。m7 的 iter 0 实测（`ppo_v3_m7_long2/train.jsonl` 第 1 行）：

| 字段 | m7 iter 0 |
|---|---|
| `decisions` | **56,556** |
| `class_hist` | `[6403, 101, 0, 0, 0, 82, 0, 0, 0, 79, 0, 0, 0, 70, 0, 0, 5673, 1484, 7, 14, 15, 0, 1, 42627]` |
| `hold_pct` | 75.3713% |
| `entropy` | 0.3168556 |
| `ratio_dev_max_epoch0` | 1.0729e-06 |

**判据**：M9 的 `decisions` / `class_hist` / `hold_pct` **必须完全相同**（逐比特）；`entropy` 同到
`1e-6`（同一批决策 ⇒ 同一批 logits ⇒ 同一个值）；`ratio_dev_max_epoch0` 仍 `< 1e-5`。
**若 iter 0 就不同 ⇒ 别往下跑**（说明"升级"动了策略，M9 的前提破了）。

### 6.3 判据（64 局配对）

⚠️ 现状：**没有 PPO-vs-PPO 的自对弈入口**——`eval_ppo_v3.py` 的 `--ai/--ai-env` 只能换**被测臂**，
对手来自固定表 `OPPONENTS = {rule_v4, runnerup, champion}`；`match_via_sdk.py` 硬编码冠亚对决。
所以本轮用**共同对手配对**（M4/M5/M6 一直用的口径）：

```bash
# A = M9 的 iter0200；B = m7 的终点。两边**同 seed 同座位**（64 局 = 32 seed × 2 座位）
AZAI_PPO_V3_POS_MAX_MS=2500 $P code/test_match/eval_ppo_v3.py \
  --ckpt training_history/ppo_v3_m9_headmlp/iter0200.pt \
  --games 64 --jobs 4 --seed-base 7000000 --pos-source s1hp \
  --jsonl match_results/m9_eval.jsonl --tag m9_iter0200
AZAI_PPO_V3_POS_MAX_MS=2500 $P code/test_match/eval_ppo_v3.py \
  --ckpt training_history/ppo_v3_m7_long2/iter0200.pt \
  --games 64 --jobs 4 --seed-base 7000000 --pos-source s1hp \
  --jsonl match_results/m9_eval.jsonl --tag m7_iter400
# 逐局配对（胜/负/平 + Δhp 配对差）：
python _tmp_paired.py match_results/...m9_iter0200.json match_results/...m7_iter400.json
```

**读法（方向别读反）**：两边打的是**同一个对手**、用同一批 `(seed, seat)` ⇒ 看**逐局配对差**
（M9 赢而 m7 输的局面数 − 反之）与 **Δhp 配对差**（`hp(M9) − hp(m7)`，正 = M9 好）。
**不要**直接比两个绝对胜率（对手相同但两臂不是互为对手，不是零和）。
样本量提醒：64 局时半宽 ≈ ±11 pp（p≈0.5）⇒ 只有 **|Δhp| 明显为正** 或 **配对胜场差 ≥ 8** 才值得
再投 200 iter；点估计的 3-4 pp 差异**不可分辨**（M6 的四臂就是这样：三类臂全都"不可分辨"）。

**建议同时看的机制读数**（零成本，来自同两次评测的 `dec.jsonl`）：`P(建塔|建塔合法)` 的
p10/p50/p90（M8 的 0.005/0.066/0.473）、**`coins` 分桶的建塔率曲线**（M8 层 2：0.671→0.122）、
以及**交互是否真的被学出来**：把 M9 的 `(emb, stats)` 按 `d(建) = logit_build − logit_hold` 做
`f(u,v) − f(u,0) − f(0,v) + f(0,0)`（M8 的系数分解脚本可复用；现在要**同时**报线性项与 MLP 项）。

**可选的更干净口径（需要 ~30 行新代码，本轮没做）**：给 `eval_ppo_v3.py` 加
`--opponent-ppo <ckpt>`（把 `ai1` 指向 `ppo_v3_ai.py` + `AZAI_PPO_CKPT`）⇒ 真·head-to-head、
零和、可直接用胜负/ELO 读。这是**唯一无混杂**的 A/B，若 6.3 的配对结果落在噪声里，下一步应该做它
而不是加局数。

### 6.4 若 M9 无差异（预期概率不低，见 §1）

按 M8 的建议 3 走：**把 `stats` 以门控方式喂进骨干**（FiLM/广播通道），或**在 observation 里
显式给"下一座塔的成本 / 可建数量"**（现在只有 `coins`、`safe_coin`，网络只能从 board 猜）。
M9 的负结果**同样有价值**：它把"瓶颈 = 头的表达力"这条假设证伪掉。

## 7. 向后兼容 / 风险清单（**这一节是给下一个人看的**）

| # | 风险 | 现状 |
|---|---|---|
| 1 | `--head-mlp` 默认 0 ⇒ 拿 64 的 ckpt `--resume` **必须写 `--head-mlp 64`**，否则 exit 2 | **有意为之**（静默丢已训支路比崩更糟）；错误信息里直接给了该传什么 |
| 2 | `state_dict` 多了 `class_head_mlp.*` 键 ⇒ 任何**手写** `load_state_dict(strict=True)` 的脚本若自己按 `head_mlp=0` 建网就会崩 | 已核对的调用方：`ppo_v3_collect.build_policy`（读 spec）、`ppo_v3_train.load_ckpt`（跟随 ckpt）、`eval_ppo_v3*.py` / `probe_ppo_v3_policy.py`（都走这两个） |
| 3 | `policy_spec` 多一个键 `head_mlp` | 老 spec 没有它 ⇒ 默认 0；老 ckpt 的 `policy_state` 本来也没有残差键 ⇒ 对得上 |
| 4 | `configure_train_scope` 必须**显式**把残差支路设为可训 | 已加；`--train-scope head`（bb）与 `full`（small）都覆盖；实测 `trainable = 62,496`、残差 `6,360/6,360` |
| 5 | `analyze_build_decision.py`（M8 的系数分解）只读 `class_head` ⇒ 对 64 的 ckpt 会**漏掉**残差项，系数解读会偏 | **未改**（只读脚本，属 M8 的交付）；用 64 的 ckpt 做系数分析前先扩它 |
| 6 | `W1/b1` 首步梯度 0 ⇒ 长跑 iter0→iter1 的 `clip_frac/approx_kl` 若有尖峰，先查这里 | 见 §4；本次未加额外 warmup |
| 7 | tiny 后端的 `head_in=32`（不是 74）⇒ T20 的 ①②③④ 用 `arch="small"`（74），⑤ 用 tiny（32） | 两者都测了；残差支路参数量随 `head_in` 变（tiny = 3,672） |
| 8 | 训练/评测期间**没有**改任何行为：`head_mlp=0` 的 `state_dict` 键、`param_counts()` 的旧键（`backbone/trainable/total/n_macro`）全保留 | 已核：T17 的 `56136` 与 `param_counts()['trainable']==head` 断言仍过 |

## 8. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# 单测（T20 单独；整跑建议满载时放宽 pos 护栏）
$P code/test_match/test_ppo_v3.py T20
AZAI_PPO_V3_POS_MAX_MS=1500 $P code/test_match/test_ppo_v3.py
# 首步梯度（§4）
$P code/test_match/m9_headmlp_grad_probe.py
# 真 ckpt 的升级/往返/worker 重建（§5.3）
$P code/test_match/m9_headmlp_ckpt_probe.py
# dry-run（合成 buffer，不跑对局）
$P code/my_ai/az_intent/ppo_v3.py --dry-run --tiny --head-mlp 64 --iters 1 --batch 16
```
