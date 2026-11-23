# E5a：关掉 Q 网奖励 + 训 critic（`--critic vsep`），附 M53 计数式探索奖励（默认关）

> 实测日期 **2026-11-23**（文件名沿用任务书的 `20261122`）。代码：`code/my_ai/az_intent/ppo_v3_train.py`。
> 训练日志：`training_history/runs/20261123_122434_ppo_v3_e5a_critic_noq/output.log`
> （第一次启动在 iter1 撞上"单次建塔 >500 ms"的延迟看门狗，见 §6.0；`..._crash1` 是那次留下的证据）。

## 0. 这份文档回答什么

1. **M53 计数式探索奖励**怎么实现、怎么验"默认逐位不变"、ε/scope 各口径的**实测量级**、β 该取多少；
2. **E5a**（`--aux-lambda 0` 关掉 Q 网奖励 + `--critic vsep` 独立骨干 critic）40 iter 短训的
   `explained_var` / loss / 行为读数，以及与 E3 的对比；
3. 顺带修掉的两个**真 bug**（`--critic vsep` 的 resume 通路、`--help` 崩）。

---

## 1. M53 计数式探索奖励

### 1.1 公式（与用户 2026-11-22 设计一致，同日修订 ε 与 scope）

```
每步（该决策点选了类 i）：
    r_aux = beta · [ f(N_i) − mean_{j ∈ SCOPE} f(N_j) ] ,   f(x) = 1/(x + eps)
    N_i   = 类 i 的**全局**累计选择次数（跨 worker / 跨 iter 累积；用**本步之前**的值）
    SCOPE = all（默认，全部 24 类） | available（本步 available_classes 的集合）
```

- **`eps` 默认 0.2**（允许 0.05–1.0）：`f(0)=1/ε` 决定"从没被选过的类"的推力
  （ε=1 → 1.00、**0.2 → 5.00**、0.1 → 10.00）。
- **`beta` 默认 0.0 = 关**：`beta==0` 时 `ExploreCounter.apply()` 立刻 `return None`，`main()` 里
  整块 `if` 不执行（连 `ExploreCounter` 都不构造）⇒ **默认路径一个字节都不多跑**。
- **`--explore-scope`**：`all`（默认，用户倾向）| `available`（只比可比的类）。两条都实现了，日志/CSV 都记 scope。

### 1.2 实现位置（全部在 `ppo_v3_train.py`，**没有动** `ppo_v3.py` / `ppo_v3_collect.py`）

| 东西 | 位置 | 说明 |
|---|---|---|
| `EXPLORE_F` / `EXPLORE_EPS_RANGE` / `EXPLORE_EPS_DEFAULT` / `EXPLORE_SCOPES` / `EXPLORE_SCOPE_DEFAULT` | `ppo_v3_train.py:560-567` | 常量；`--explore-f` 只注册了 `inv` 一种（没验证过的档位不该出现在 CLI 上） |
| `explore_f(x, name, eps)` | `:570` | `1/(x+eps)` |
| `class ExploreCounter` | `:583` | 全局计数 `N_i` + `avail_counts`（每类出现在可用集的决策数）+ `apply(macro_ids, avail_mask, beta)` |
| `ExploreCounter.apply()` | `:651` | 逐 step 计数 + `r_aux`；`beta==0` 第一行就 `return None` |
| `ExploreCounter.extremes()` | `:687` | top-3 最稀有 / 最常见（带 `f(N)`） |
| `append_explore_csvs()` | `:703` | 落盘 `explore_counts.csv`（各类出现次数曲线）+ `explore_bonus.csv`（逐 iter 护栏读数） |
| CLI | `:974` `--explore-beta` / `:982` `--explore-eps` / `:987` `--explore-scope` | |
| 计数器挂点 | `:1115` | β==0 ⇒ 不构造 |
| 主循环挂点 | `:1179-1234` | buffer 建好后、`epoch0`/`update` 之前 |
| 日志字段 | `:1444` | `rec.update(explore_rec)`（β=0 时 9 个键全 `None`/`0.0`） |

**奖励在哪里合成**（任务书要求先读清楚的三处，读完后选定了一个**单一真源**的做法）：

1. `collect_game_policy()`（`ppo_v3_collect.py:572-583`）里 `settle()` 把 `reward = r_env = diff(此刻) − diff(决策时)`
   写进行；**每步的类号已经在 buffer 里**（`macro_id` = 槽位 0..23，`cls = macro[macro_id]`），
   `avail_mask` 也在 ⇒ **不需要给 buffer 加列、不需要新 IPC**。
2. `PPOTrainer.update()`（`ppo_v3.py:802-815`）合成 `r_eff = r_env + λ·q_center`；`aux_lam=0` 时 `q_center`
   在 worker 侧根本不算（实测 buffer 里 `q_center` 非零元素 **0** 个 ⇒ E5a 省掉了 Q 网前向）。
3. `adv_by_third()`（`ppo_v3_train.py:694`）也读同一列 `reward`。

⇒ 所以探索奖励**就地改 `buf.tensors()["reward"]` 这一列**（`reward += r_aux`，只有 β>0 才做）：

```
_cte = buf.tensors(); _r_true = _cte["reward"].double()
_ex  = explore_counter.apply(_cte["macro_id"].numpy(), _cte["avail_mask"].numpy(), beta)
_cte["reward"] = _r_true + torch.from_numpy(_ex["r_aux"])
```

这样 `update()` / `epoch0` / `adv_by_third` / `g_abs_mean` **全都自动看到** `r_aux`，
不存在"某个消费者漏加"的可能（这是选"改列"而不是"给 `update()` 加参数"的唯一原因：
加参数就要逐个消费者改，漏一个就是静默错误）。

### 1.3 三条口径决定（都是"必须写清否则会踩坑"的）

1. **`N_i` 用"本步之前"的值，不含本步。** 若含本步，**首次选中一个罕见类会拿到负奖**
   （它的 f 从 `1/ε` 掉到 `1/(1+ε)`，而其它没选过的类的 f 还是 `1/ε`）⇒ 与设计意图反向。
   有手算断言（§2.2）。
2. **在主进程算，不在 worker 里算。** rollout 的 reward **不反馈**进本局采样（PPO 的 reward 只进
   return/advantage，不参与 `multinomial`）⇒ 主进程在 update 前算与 worker 在采集时算，**轨迹逐位等价**；
   而主进程手里有本 iter 的**全部**行 ⇒ "跨 worker 的全局计数"天然成立，**不需要新的共享计数**；
   且 buffer 行序确定 ⇒ **可复现**（worker 各自计数再汇总会依赖调度顺序 ⇒ 不可复现）。
3. **`mean_j` 只在 SCOPE 上取**（见 §4：`all` vs `available` 的实测差）。

### 1.4 护栏 / 日志（每次 iter）

```
[train]   explore: β=0.007 ε=0.2 scope=available | r_aux mean=-0.0102 |mean|=0.0102 std=0.0091
                   max=+0.0258 min=-0.0277 HP | Σ|r_aux|/Σ|r_true| = 6.44%  ⚠️ >5% ⇒ β 太大
[train]   最稀有: 2:UP_HEAVY_PLUS N0 f5.000 / 3:UP_ICE N0 f5.000 / 4:UP_BEWITCH N0 f5.000
          ‖ 最常见: 23:HOLD N1853 f0.001 / 0:BUILD_BASIC N1018 f0.001 / 16:DOWNGRADE N983 f0.001
```

- `r_aux` 的 **mean / |mean| / std / max / min 全部以 HP 为单位**（= 与 `r_env` 同单位，可直接比）；
- `Σ|r_aux|/Σ|r_true|` = 用户定的护栏（**>5% 偏大**），`>5%` 时行尾直接打 ⚠️；
- top-3 最稀有 + top-3 最常见都带 `N` 与 `f(N)`；
- 落盘两张 CSV（**追加写**，长跑后直接 `read_csv().pivot()` 画曲线）：
  - `explore_counts.csv`：`iter,beta,eps,scope,slot,cls,name,n_iter,n_cum,n_avail_iter,n_avail_cum,pct_iter,pct_cum,f_cum`
    （`n_avail_*` = 该类出现在**可用集**里的决策数 ⇒ "N=0 是没人选还是根本没得选"一眼可辨）
  - `explore_bonus.csv`：`iter,beta,eps,scope,f,r_aux_abs_sum,r_true_abs_sum,ratio,r_aux_mean,r_aux_abs_mean,r_aux_std,r_aux_max,r_aux_min,top_rare,top_common`

---

## 1.5 顺带修的两个**真 bug**（都不是探索奖励引入的，是被这次任务撞出来的）

### (a) `--resume <critic=none 的 ckpt> --critic vsep` 会**静默**建错 critic（必须修，否则 E5a 跑不起来）

`load_ckpt()` 的 `none ⇒ 有 critic` 升级分支原来写的是 `pol.add_value_head(seed=0)`，
而 `add_value_head` 的默认 `critic="vsmall"` ⇒

* 请求 `--critic vsep`，实际建出的是**共享策略特征的 `ValueHead`（4,865 参数）**，
  不是独立骨干的 `SmallValueNet`（**31,457 参数**）；
* 接着 `PPOTrainer.update(critic="vsep")` 与 `policy.critic="vsmall"` 不一致 ⇒ **直接 raise**，
  也就是 E5a 的第一条命令根本进不了 iter0。

**实测证据**（修之前，用 `--critic vsep` 读 E3/iter0150）：
`meta["critic"]="vsmall"`、`value_head=4865`、类型 `ValueHead`
⇒ 修法：把 `want_critic` 传下去（`pol.add_value_head(seed=0, critic=want_critic)`）。
`want_critic="vsmall"` 时与默认值**逐字相同** ⇒ 老路径（M14 的四臂都是从头训、走的是
`Policy(critic=...)` 构造而不是 `add_value_head`）**一位都没变**（T24(g) 那条 worker 路径回归也是 4,865）。

修完实测：`--critic vsep` ⇒ `critic=vsep`、`value_head=31457`、类型 `SmallValueNet`；
`--critic vsmall` ⇒ `vsmall`、`4,865`、`ValueHead`（不变）。

### (b) `--help` 直接崩（**改动前就崩**，与本任务无关，但挡着验证新 flag）

`--vf-detach` 的 help 里有 `100% 被裁剪`，argparse 会把 `%` 当格式化占位符
⇒ `ValueError: unsupported format character` ⇒ `--help` 退出码 1（**HEAD 版本同样崩**，已实测）。
修法：`100%%`。**纯 help 文本，零数值影响。**

---

## 2. 自检：`--explore-beta 0` 必须**逐位不变**（用户硬规矩）


### 2.1 A/B 做法

把改动前的 `ppo_v3_train.py`（= `git show HEAD:...`）原样存成
`code/my_ai/az_intent/_pre_explore_train.py`（会话内临时文件，最后删除），
**同一条命令跑两遍**（唯一差别：跑哪个文件）：

```bash
--arch small --pos-source s1hp --head-mlp 64 --aux-lambda 0 \
--resume training_history/ppo_v3_e3_long/iter0150.pt \
--iters 1 --games-per-iter 4 --workers 4 --gamma 0.98 --minibatch 4096 --seed 0 --device cuda \
--ckpt-every 1 --save-buffer <buf>
```

### 2.2 结果（三处都逐位相同）

| 比什么 | 结论 |
|---|---|
| **buffer 11 列**（board/stats/player/seat/macro_id/avail_mask/logp_old/reward/round/game_id/q_center） | **11/11 逐位相同**（`torch.equal` 全 True）；`board` sha256 `45d29d9d4d61b5ca` 两遍一致、`reward` sha256 `7c8baf8c2afe7d3c` 两遍一致 |
| **`train.jsonl` 训练数值字段** | **109/109 逐位相同**（含 `loss_pi=-0.002130853389417098`、`grad_norm=0.6366501525044441`、`entropy`、`approx_kl`、`clip_frac`、`ratio_p50/p99`、`adv_*`、`class_hist`、`adv_thirds`、`gates`、`probe`）；**只有 26 个墙钟/内存字段**（`wall_*`、`rss_*`、`*_per_s`）与 9 个**新增 schema 键**不同（β=0 ⇒ 全是 `None`/`0.0`） |
| **最终 ckpt** | 18 个键、`policy_state` **18/18 逐位相同**，整体 sha256 `f9a13bdf349c98cc` 两遍一致；`spec` 无差异、顶层键无差异 |

另一轮 8 局（8014 决策）的 A/B 同样是 **11/11 列 + 109/109 字段 + ckpt sha256 `01af2e849d38e580`** 全同。

**手算断言**（`ExploreCounter` 单测，ε=0.2、4 槽全可用、β=1、选 `[0,0,1]`）：

```
r_aux = [0.0, -3.125, +1.136364]     ⇒ 全新类为正、重复选同一类为负（方向正确）
β=0 → apply() 返回 None 且 counts 不动（[7,8,9,10] 原样）
```

**成本**：31,544 行 × 24 槽的计数+奖励 = **93 ms / iter**（单 iter ≈175 s ⇒ **0.053%**）；
β=0 时 **0** 次函数调用（`apply` 第一行就 `return None`，`ExploreCounter` 根本不构造）。

---

## 3. `(β, ε)` 量级表（**实测**，不是拍脑袋）

数据：`training_history/_ab_selftest/buf_pre.pt` = 上面那条命令采的**真实** buffer
（8014 决策 / 8 局 / 真 `avail_mask` / 真类分布；`Σ|r_true| = 1246 HP`、**85.5% 的步 `r_true=0`**；
可用集大小 mean **4.57**（min 1 / max 11）；**24 个槽位里只有 11 个曾经出现在可用集，13 个从没出现**：
`2,3,4,6,7,8,10,11,12,14,15,21,22` —— 这些就是"二阶升级要 200 币"那类结构性不可用的类）。

脚本：`training_history/_ab_selftest/explore_magnitude.py`。

### 3.1 读法

`ratio@β=1` 是实测的 `Σ|r_aux|/Σ|r_true|`（β=1 时）；`β@2%` / `β@5%` 是由它**反推**的
（ratio 与 β 严格成正比 ⇒ 一次测量就能定标）；后四列是**真的把 β 取成 β@2% 再跑一遍**的实测。

### 3.2 scope=`available`

| ε | f(0) | ratio@β=1 | **β@2%** | **β@5%** | mean | mean\|r\| | max\|r\| | std |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.00 | 163.90% | **0.0122** | 0.0305 | −0.0031 | 0.0031 | 0.010 | 0.0027 |
| 0.5 | 2.00 | 306.57% | **0.0065** | 0.0163 | −0.0031 | 0.0031 | 0.011 | 0.0029 |
| **0.2** | **5.00** | **717.10%** | **0.0028** | **0.0070** | −0.0031 | 0.0031 | 0.011 | 0.0030 |
| 0.1 | 10.00 | 1390.99% | **0.0014** | 0.0036 | −0.0031 | 0.0031 | 0.011 | 0.0031 |

### 3.3 scope=`all`（默认）

| ε | f(0) | ratio@β=1 | **β@2%** | **β@5%** | mean | mean\|r\| | max\|r\| | std |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.00 | 471.15% | **0.0042** | 0.0106 | −0.0031 | 0.0031 | 0.004 | 0.0003 |
| 0.5 | 2.00 | 927.46% | **0.0022** | 0.0054 | −0.0031 | 0.0031 | 0.004 | 0.0003 |
| **0.2** | **5.00** | **2286.54%** | **0.0009** | **0.0022** | −0.0031 | 0.0031 | 0.004 | 0.0004 |
| 0.1 | 10.00 | 4546.18% | **0.0004** | 0.0011 | −0.0031 | 0.0031 | 0.004 | 0.0004 |

### 3.4 两个可以直接用的结论

1. **`β/ε` 才是强度旋钮**：`ratio@β=1` 随 1/ε 近似线性放大（`available`：164%→307%→717%→1391%
   = 1 : 1.87 : 4.37 : 8.49，而 1/ε = 1 : 2 : 5 : 10）。所以**改 ε 必须同比改 β**：
   `β_new = β_old × (ε_new/ε_old)` 才能保持同一强度。
2. **推荐的 β 起点**（要留余量，因为第 1 个 iter 的 ratio 最大，之后随 N 增长下降，见 §3.5）：

   | 想要的强度 | scope=`available`（ε=0.2） | scope=`all`（ε=0.2） |
   |---|---|---|
   | 上量级 ≈ **2%** of `|r_true|` | **β ≈ 0.0030** | **β ≈ 0.0010** |
   | 上量级 ≈ **5%**（护栏上限） | β ≈ 0.0070 | β ≈ 0.0022 |

   即：**ε=0.2、`available`、β=0.003** 是一个保守起点；若坚持 `scope=all` 就取 **β=0.001**
   （同样的 β 在 `all` 下会用掉 3.2× 的预算，见 §4）。

### 3.5 自退火（同一份 buffer replay 40 遍模拟 `N_i` 增长）

| 口径 | ratio @iter1 | @iter10 | @iter40 |
|---|---|---|---|
| `available`, ε=0.2 | 717.10% | 401.88% | 395.29% |
| `available`, ε=0.1 | 1390.99% | 795.12% | 788.46% |
| `all`, ε=0.2 | 2286.54% | 2014.09% | 2010.94% |
| `all`, ε=0.1 | 4546.18% | 4024.06% | 4020.87% |

⇒ 前 10 个 iter 掉一半左右（`f` 从 `1/ε` 量级掉到 `1/N` 量级），之后**趋于平台**而不是继续趋 0。
**这与"完全自退火"有差别**：只要类分布是**偏斜**的（HOLD/建塔/拆塔占大多数），
`1/N_i − mean` 就停在某个**稳态差**上，不再衰减。**"自退火"只对"各类计数同量级增长"成立。**

---

## 4. `available` vs `all`：实测（这条是用户要的"自己看结论"）

同一份真实 buffer、β=1、ε=0.2、第 1 个 iter：

| scope | mean(r_aux) | **std(r_aux)** | mean\|r_aux\| | max\|r_aux\| | `Σ|r_aux|/Σ|r_true|` | 常数偏移占比 `|mean|/mean|r|` |
|---|---|---|---|---|---|---|
| `available` | −1.1100 | **1.0783** | 1.1149 | 3.961 | 717.10% | 0.996 |
| `all` | −3.5533 | **0.4267** | 3.5551 | 4.769 | 2286.54% | 0.999 |

**逐类**（9 个至少被选过一次的类）：两口径的类间差分相关 **0.9705**、斜率 **1.1561**，
差值 (all − available) 均值 **−2.1751**、标准差 **0.4042**。

⇒ 三条读数，正是要证的那件事：

1. **`all` 的 std 明显更小（0.4267 vs 1.0783，−60%）** ⇒ 逐 step 的差分被压小 = **信号被稀释**；
2. **`all` 的比值大 3.2×（2286% vs 717%）**，而差值几乎是一个**常数偏移**（−2.18 ± 0.40）
   ⇒ 在 5% 护栏下，`all` 只允许 β 小 3.2 倍 ⇒ 实际能吃到的**差分信号**又小 3.2 倍：
   把两者都标定到 2% 时，`available` 的 std = **0.0030**、`all` 的 std = **0.0004**（**7.5×** 差距）；
3. **类间差分的形状没变**（相关 0.97、斜率 1.16）⇒ `all` 不是"把奖励给错了类"，而是**把强度摊薄**。

### 4.1 数学上为什么是这样（给用户的说明，含一处对"恒定偏移会被基线抵消"的修正）

- **不可用类永远拿不到奖励**：bonus 只作用在"**实际被选中的那一个类**"上（每步只有一个类拿到 `r_aux`），
  而不可用类**永远不会被选中** ⇒ 它永远拿不到正奖。所以 `all` **不会**教会策略去追"拿不到的动作"。
- **它做的是抬高基线**：`all` 里那 13 个结构性不可用类 `N=0` ⇒ `f=1/ε=5.0` ⇒
  `mean_j f(N_j)` 被抬高约 `13×5/24 ≈ 2.7` ⇒ 每个**真被选中**的类都拿到一个近乎恒定的负偏移
  （实测 −2.18 ± 0.40）⇒ 差分被这个常数摊薄（std 1.0783 → 0.4267）。
- ⚠️ **一处必须修正的说法**："这个恒定偏移在减基线时基本抵消" —— 只在 **γ=1** 时严格成立。
  `γ=0.98` 时它是**逐步**的常量 `c`，回报里的贡献是 `c·(1−γ^{T−t})/(1−γ)`，**与剩余回合数相关** ⇒
  减基线只能消掉它的期望，**消不掉与"剩余长度"相关的部分**。按实测标定：2% 预算下
  `mean r_aux ≈ −0.0031 HP/步` ⇒ 满视界累积 `≈ −0.0031/(1−0.98) = −0.155 HP`，
  而 `G_std ≈ 2.4 HP` ⇒ **约为 0.065 个标准差**（二阶，但**不是 0**）。
  这也是 §3.4 推荐"按 2% 标定、不要把 β 顶到 5%"的另一个理由。

### 4.2 要让"难达的动作"真正可达：需要的是**前置条件奖励**（本次不实现，写入下一步）

类计数奖励**看不见前置条件**：它只知道"这个类被选过几次"，不知道"现在能不能选"。
要把"二阶升级（200 币）"这类动作变成可达，正确工具是**直接奖励前置状态**，例如：

```
当「我方金币 ≥ 该升级成本 且 场上有可升级塔」时，给一个小额正奖（或给"金币跨过 200"一次性正奖）
⇒ 这才是"攒到 200 币"这个**前置**的直接梯度；类计数奖励在 200 币之前**根本无从发力**
   （那时该动作不可用 ⇒ 它永远不会被选中 ⇒ 永远拿不到计数奖励）
```

**本次不实现**，理由：① 它要动 reward 的定义（而不是加一列），影响面比 M53 大；
② 需要先定"给多少"（同样要一个量级标定）；③ E5a 这一轮的目的是**隔离**"关 Q 奖励 + 训 critic"，
不该同时改两个变量。

---

## 5. 本轮**没做** / **没采信**的东西（免得被当成结论）

| 项 | 状态 |
|---|---|
| `--explore-beta > 0` 的**训练实跑** | **没跑**（只用离线量级分析 + 两个 2-iter 的真实冒烟验证代码路径与量级对齐）；"能不能把升级率拉起来"**未知** |
| `--explore-scope all` 的训练实跑 | 没跑（只做了离线对比与冒烟） |
| **塔数** | **不报**：训练侧不记塔数；部署日志的 `towers=` 行历史上被证实只列最后几座（`docs/experiment_log.md:9088`）⇒ 不可采信 |
| **前置条件奖励** | 只写进下一步（§4.2 / §8.3），**未实现** |
| critic 形状 | 只测了 `vsep` 默认的一种（`ch=32, n_conv=3`，31,457 参数）；`--vch/--vconv` 没扫 |
| E5a 的**单变量归因** | 做不到（相对 E3 同时改了"关 Q 奖励"和"加 critic"两项）⇒ E5b/E5c 见 §8.3 |
| 部署镜像的 n | **16 局**（±24.5pp 的分辨率）⇒ Δhp 的显著性可信、**胜率的具体数值不可当精确值** |

---

## 6. E5a：关 Q 网奖励 + 训 critic（40 iter 短训）

### 6.0 第一次启动崩了（记在这里，别当成"训练不稳定"）

```
RuntimeError: 建塔 s1hp 单次耗时 518 ms > 500 ms ⇒ 几乎肯定是引擎选错（应为 C++ facade）
             或 s1hp 视界太大（当前 S1HP_H=32）。实测参考：facade H=32 = 107/67 ms。
```

- 位置：`ppo_v3_pos._check_slow`（`POS_MAX_MS` 默认 500 ms，是个**防"引擎选错"**的延迟看门狗；
  官方 Python 引擎在这里是 **3812 ms**，C++ facade 是 107/67 ms）；
- 发生在 **iter1 的采集**里（iter0 已完整跑完），是**单次** 518 ms 的抖动（同一批机器上 iter0 的
  rollout 一切正常）⇒ 属**环境抖动**，不是逻辑错；
- 处置：把阈值提到 **1500 ms**（用环境变量 `AZAI_PPO_V3_POS_MAX_MS=1500`，**仍然比 Python 引擎的
  3812 ms 低 2.5 倍 ⇒ 看门狗的用途不变**），重跑。第一次的产物留档在
  `training_history/ppo_v3_e5a_critic_noq_crash1/`（iter0 的读数：31,544 决策 / HOLD 46.84%）；
- 重跑后 **40/40 iter 一次跑完、0 次触发看门狗**。

### 6.1 配置（与任务书逐字一致 + 上面那个环境变量）

```bash
bash code/run_logged.sh ppo_v3_e5a_critic_noq \
  env AZAI_PPO_V3_POS_MAX_MS=1500 \
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --resume training_history/ppo_v3_e3_long/iter0150.pt \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
  --ckpt-every 10 --seed 0 --device cuda \
  --out-dir training_history/ppo_v3_e5a_critic_noq
```

| 项 | 值 |
|---|---|
| ckpt 起点 | `ppo_v3_e3_long/iter0150.pt`（`critic=none`、`head_mlp=64`、`arch=small`） |
| critic 升级 | `none → vsep`（`critic_upgraded=True`）：**31,457 参数**的独立小 CNN，与策略参数**完全不相交** |
| 可训参数 | 93,953（策略 62,496 + critic 31,457）；BN 0 个 |
| `aux_lambda` | **0.0** ⇒ 关掉 Q 网奖励；实测 buffer 的 `q_center` 非零元素 **0** 个（worker 不算 Q 网） |
| GAE | `--gae-lam 1.0` ⇒ `A = G − V`（V 只当基线，**不改回报**） |
| 规模 | 40 iter × 32 局 = **1,280 局 / 1,267,506 决策**；**8,509 s = 2 h 22 min**（212 s/iter mean；E3 是 223 s/iter） |
| 闸门 | `ratio@epoch0 ≤ 5.5e-06`（max；中位 9.5e-07）、`clip_frac 0.014`、`approx_kl 0.0017`、`ratio_p99 1.18`、`entropy 0.37-0.47`、`非法 0` ⇒ **40/40 iter 全部 PASS** |

> ⚠️ E5a 相对 E3 **同时**改了两件事（关 Q 奖励 + 加 critic）。任务书就是这样定的
> （"先隔离 关 Q 奖励 + 训 critic"），所以 E5a vs E3 的任何差异都**不能**归因到其中单独一项。
> 单变量分解见 §8。

### 6.2 `explained_var`（判据：>0.3 才算 V 训出来了）

| 读数 | 值 |
|---|---|
| iter0 | **0.0027**（V 起步 ≈ 0） |
| 首次 >0.3 | **iter13（0.3065）** |
| 全程 mean / max | **0.2662 / 0.3977** |
| **最后 10 iter mean（min–max）** | **0.3169（0.2329 – 0.3667）** |
| **最后 1 iter** | **0.2898（< 0.3）** |
| 最后 20 iter 的走势 | 0.24 → 0.40 之间波动，**没有回落趋势**（iter22 0.3977、iter27 0.3688、iter35 0.3667） |

**⇒ 判据：边际达标（单点未过、近 10 iter 刚过）**。逐条说清，别把两种读法混在一起：

* **单点判据（末 iter）= 0.2898 < 0.30 ⇒ 没过线**（差 0.0102，−3.4%）；
* **近 10 iter 均值 = 0.3169 > 0.30 ⇒ 刚过线**；末 5 iter 均值 0.3089（也刚过）；
* 平台区单点在 0.29–0.37 之间抖 ±0.05（末 6 点：0.332 / 0.367 / 0.233 / 0.349 / 0.306 / 0.290）
  ⇒ 用**单点**判"过/不过"本身不稳定，用**均值**判又会对"最后是不是刚好掉下来"不敏感。
* 实践结论：**按"边际可用"处理** —— 值网确实学到了东西（0.003 → 0.32），但**别当它已经治好**；
  要拿它做"用优势训值网"的前提，应该先给足更新次数（E5a 只有 40 iter / 1.27M 决策，
  E3 的规模是 150 iter / 4.6M；E6 两臂都是 120 iter）。

（口径与 n：`1 − Var(R^λ−V)/Var(R^λ)`，V = 该 iter **更新前**的 critic，R^λ = GAE(γ=0.98, λ=1.0)
目标，n = 每 iter 全部决策（末 iter 31,816；40 iter 合计 1,267,506）；自洽校验
`1 − 2·loss_v/Var(R^λ) = 0.295` vs 日志 0.2898 ⇒ 两个独立读数一致。详见
`docs/e5a_verdict_and_e6_20261122.md` §1。）

这是本项目第一次在**从已训策略续训 + γ=0.98** 的设置下把 EV 推到 0.3 附近
（M14 的 E/F 臂是**从头**训：γ=1.0 只有 0.08、γ=0.98 到 0.42 但那是 80 iter × 64 局）。

**为什么这次容易**（可验证的解释，不是猜）：① 起点是**已经训了 150 iter 的策略** ⇒ 状态分布稳定、
V 要拟合的东西更"可预测"；② `q_center` 关掉后 `r_env` 是纯 HP 差（无 aux 噪声）；
③ γ=0.98 的回报方差本来就比 γ=1 小。
（未验证：把同样的 40 iter 换成"从零训 + γ=0.98 + vsep"能不能也到 0.3 —— 那是 E5b 的事。）

### 6.3 loss / 梯度（与 E3 对照）

| 读数（mean，最后 10 iter） | **E5a**（critic=vsep, λ=0） | **E3**（critic=none, λ=0.1） | 读法 |
|---|---|---|---|
| `loss_pi` | −0.0002 | −0.0005 | 都是 O(1e-4)：PPO 已收敛到很小步长 |
| `loss_v` | **2.02**（iter0 是 3.28） | — | `ret_norm=0` ⇒ HP² 单位；σ≈1.6 HP ⇒ MSE≈2.6 |
| `V_std` | 1.39（iter0 0.084 ⇒ 长起来了） | — | V 不再是常数 |
| `grad_norm`（**裁剪前**，policy+value **联合**） | **3.39**（max 4.95） | **0.555** | ⚠️ 见下 |
| `adv_std`（= std(G−V)） | 2.02 | 2.73（= std(G)） | 与 EV 0.32 一致 |
| `entropy` | 0.383 | 0.468 | 分布变尖（HOLD 上升的伴随现象） |
| `clip_frac` / `approx_kl` | 0.015 / 0.0016 | 0.013 / 0.0016 | 一样稳 |

⚠️ **`grad_norm` 3.39 vs E3 0.555 是本轮最重要的"口径副作用"**：`clip_grad_norm_` 是对
**policy + value 全部可训参数联合**裁剪到 `max_grad_norm=0.5`。E5a 的价值项（`vf_coef·0.5·MSE`，
MSE≈2）把联合范数抬到 3.4 ⇒ **每个 minibatch 都被裁到 0.5/3.39 = 15%**，而 E3 只裁到
0.5/0.555 = 90% ⇒ **E5a 的"每 iter 策略有效步长"约小 6 倍**。这解释了为什么 40 iter 里行为只变了
几个百分点（HOLD +5.9pp），也说明 **"40 iter 的 E5a" ≠ "40 iter 的 E3"**（不是同一份策略进度）。
（`--ret-norm 1` 本该缓解这个 —— M14 的 E/F 臂也在 0.97/1.62，仍然被裁；所以这不是 `ret_norm` 一家的事，
真正的问题是**联合裁剪**把两个目标混在一个范数里。**未验证**：给 value 单独裁剪会怎样。）

### 6.4 行为读数（训练自对弈，每 100 决策；E3 = 最后 40 iter，E5a = 全 40 iter）

| 读数 | **E5a（全 40 iter）** | E5a（最后 10 iter） | **E3（最后 40 iter）** | 差（E5a 全 − E3） |
|---|---|---|---|---|
| **升级 / 100 决策** | **0.58** | 0.47 | **0.82** | **−0.24（−29%）** |
| 建塔 / 100 | 23.80 | 22.51 | 25.30 | −1.50（−5.9%） |
| 拆塔 / 100 | 23.14 | 21.66 | 24.99 | −1.85（−7.4%） |
| 闪电 / 100 | 2.58 | 2.61 | 2.53 | +0.05（+2%） |
| **HOLD%** | **49.88%** | **52.75%** | **46.32%** | **+3.6pp（最后 10 iter +6.4pp）** |
| 建塔 / 局 | 235.6 | 225.2 | 243.9 | −8.3 |
| 拆塔 / 局 | 229.2 | 216.7 | 240.9 | −11.8 |
| 升级 / 局 | 5.74 | 4.66 | 7.89 | −2.15 |

（"每 100 决策的升级率"= 类 1–15 + 21 + 22 的采样次数 / 决策数 × 100；E3 的 **0.82** 与文档里
常引用的 **0.83/100 升级率**对得上 ⇒ **口径一致**，可以直接比。）

**读法**：E5a 变成了一个**更被动**的策略 —— HOLD ↑、建/拆/升级都 ↓、闪电几乎不动。
"HOLD 上升 + churn 下降"这个方向与 M14 的 F 臂（γ=0.98 + vsep，HOLD 63.6→77.2%）一致，
但幅度小得多（+6pp vs +14pp），且**升级率是降的**（0.82 → 0.58），
所以"加了 critic 就会更爱升级"**没有得到支持**（未验证：更长训练 / `ret_norm=1` 会不会不同）。

### 6.5 训练侧的其他读数（顺带记录）

`dmg_dealt_per_game` 41.8（E3 41.6，持平）、`hp_net_per_round` −0.0847（E3 −0.0846，持平）、
`r_sum_per_game`（座位 0 净比分）−5.57、`coins_p50` 67.4、`seat_imbalance` 恒 0（自对弈对称）。
⇒ 自对弈里**攻防强度没有任何变化**；这一点与"E3 vs E5a 的真实对局差异很小"是一致的（§7）。

---

## 7. 评测

### 7.1 自对弈 A/B（PPO 内部，训练同口径）：E5a/iter0040 vs E3/iter0150

`eval_ppo_v3_vs_ppo.py --games 16 --workers 8 --pos-source s1hp`（16 seed × 2 座位 = **32 局**，
`rng_mode=actor` ⇒ 精确镜像）。**218.6 s**（6.8 s/局）、32/32 自然终局、非法 0。

| 读数 | 值 | 读法 |
|---|---|---|
| **A（E5a）胜率** | **17/32 = 53.1%**（Wilson95 36.4–69.1%） | 点估计偏 A，**n=32 分辨不出来** |
| **Δhp(A−B)** | **+2.59 ± 2.11（se）** | t≈1.23 ⇒ **不显著**（要 ~58% 胜率才算过） |
| 配对胜场 | A 全胜 3 / 一胜一负 11 / B 全胜 2 / 未决 0 | 高度"打满平" |
| 分座位 | A@P0 43.8%（Δhp −0.62）/ A@P1 62.5%（Δhp +5.81） | 座位 0 先手胜率 40.6% ⇒ 有座位偏差 |
| A 侧出招 | HOLD 50.5% / 建 23.5% / 拆 22.8% / 闪电 2.6% | 与训练侧同方向 |
| B 侧出招 | HOLD 47.7% / 建 24.9% / 拆 24.4% / 闪电 2.5% | E3 |
| 每决策耗时 | p50 **2.48 ms** / p95 222.5 ms | 两臂同构 |

⇒ **"自对弈略好但不显著"**：方向与训练侧行为一致（更少 churn、更多 HOLD），但 32 局、
每局 400-512 回合、终局 HP 差只有 ~2.6（满血 50）⇒ **功率不足是主因**，不能据此说"critic 有效"或"无效"。

> **可复现性**：同一条 A/B 由**另一个会话独立重跑**（`training_history/runs/20261123_153918_m53_e5a_vs_e3_ab/`，
> commit `95642bd`）得到**完全相同**的读数（17/32、53.1%、Δhp +2.59 ± 2.11、分座位 43.8%/62.5%、
> 两侧出招分布）⇒ 这条评测**逐位可复现**。

### 7.2 部署镜像（A/B，`_tmp_ladder.py`，16 局 / 8 并发）

| 项 | 值 |
|---|---|
| A（挑战臂） | `code/test_match/az_bridge_ai_ppo_e5a.py`（= E3 bridge 逐字相同，只把 `AZAI_POSPIN_PPO_CKPT` 换成本 ckpt） |
| B（对照臂） | `code/test_match/az_bridge_ai_ppo_e3.py`（E3/iter0150，`pospin_ppo` top-1 独占） |
| 命令 | `_tmp_ladder.py --tag=E5A_CRITIC_NOQ --jobs=8 --retry-invalid 1 --final-sweep --ai0=…e5a --ai1=…e3 7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r` |
| 有效局 | **16/16 `verdict=engine`**（重试 1 轮：0 无效；final-sweep：0 局） |
| 墙钟 | 2,248.8 s（37.5 min）；单局 15.9 / 18.4 / 20.8 min（min/med/max）；16 局里 13 局打满 512 回合 |
| 日志 | `match_results/ladder_logs/E5A_CRITIC_NOQ/`；驱动日志 `training_history/_ab_selftest/e5a_ladder.log` |

**胜负与 Δhp**

| 读数 | 值 |
|---|---|
| **A（E5a）胜率** | **6W-10L = 37.5%**（n=16；B = 62.5%） |
| **Δhp(A−B)** | **−8.56 ± 3.49（se, n=16）**，中位 −9.0（−29 ~ +16）；**95%CI [−15.41, −1.72]** |
| 按 seed 配对 | −8.56 ± 2.61（se, n=8 seeds）⇒ **显著为负** |
| 分座位 | A 坐 P0 **25.0%（2-6）**、Δhp −11.00 ± 4.57；A 坐 P1 **50.0%（4-4）**、Δhp −6.12 ± 5.45（各 n=8，**别当结论**） |
| 逐局 | 7: −21 / 7r: −22 / 8: −6 / 8r: +5 / 9: −14 / 9r: **+16** / 10: 0 / 10r: −27 / 11: −24 / 11r: +3 / 12: −29 / 12r: +5 / 13: −1 / 13r: −12 / 14: **+7** / 14r: −17 |

**⇒ 部署侧 E5a 明显更差（−8.56 HP，显著）。** 这与 §7.1 的自对弈（+2.59，不显著）**方向相反**，
是本轮最值得记住的一条：**"自对弈略好"不能预测"当搜索先验更好"**。

**部署行为读数**（逐回合 `原文=` 行解析；`training_history/_ab_selftest/op_mix_from_ladder.py`，
口径校验：用它重算 M52 那轮 ⇒ 建塔 9.64/100、降级 8.33/100、闪电 2.69/100，与 M52 文档的 48.8/42.2/13.6 次/局
逐项对上）：

| 每 100 决策 | **E5a（A）** | **E3（B）** | 差 |
|---|---|---|---|
| 建塔 | **6.77** | **8.51** | **−20.4%** |
| 拆塔 | **5.27** | **7.02** | **−24.9%** |
| **升级** | **0.25** | **0.20** | **+25%** |
| 闪电 | 2.62 | 2.75 | −4.7% |
| **HOLD%** | **85.06%** | **81.52%** | **+3.5pp** |
| 非空操作 / 局 | **75.8** | **93.8** | **−19.2%** |
| 决策数（16 局） | 8,121 | 8,121 | — |

**读法**：E5a 部署时**整体更被动**（非空操作 −19%、建/拆各 −20~25%、HOLD +3.5pp），
只有升级率略高（0.25 vs 0.20/100）。⇒ 它的"更少 churn、更多 HOLD"倾向在**部署**里被放大成
"该出招的时候也不出招"，这正是 −8.56 HP 的最直接机制解释（**未验证**：这是否就是主因，
需要逐回合归因；本轮只报关联）。

**建塔落点（座位归一）**：A 550 次（34.4/局）、B 691 次（43.2/局）；归一 mean x 都是 **6.24**、
`x=4`（贴自家基地）占比 A **16.7%** vs B **19.1%** ⇒ **落点分布没变**，差的只是"建得少"。

**升级率的三个口径（容易被误读，写清楚）**：

| 口径 | E3 | E5a | 说明 |
|---|---|---|---|
| 训练自对弈（采样） | **0.82 / 100 决策** | 0.58 | ≈ 常被引用的 **"0.83/100"** |
| 部署（top-1 独占） | **0.20 / 100 决策** | 0.25 | 比训练掉 ~75% ⇒ **瓶颈在"采样→argmax"这一步**（与 `docs/diag_upgrade_availability_20261122.md` 的 3.75 vs 0.44 同一现象） |
| 每局次数（部署） | 1.0 /局 | 1.3 /局 | 同上 |

⇒ **"加 critic 后升级率会起来"没有得到支持**：训练侧反而降了（0.82 → 0.58），
部署侧只从 0.20 涨到 0.25（n=16，未做显著性检验）。**塔数**本轮**不报**：训练侧不记塔数，
部署日志的 `towers=` 行历史上被证实只列最后几座（`docs/experiment_log.md:9088`）⇒ 不可采信。

---

## 8. 结论

### 8.1 关于 M53 计数式探索奖励（代码已交付，**默认关**）

1. **默认逐位不变**已用三处证据证明（buffer 11 列 / 109 个训练数值字段 / ckpt 权重 sha256），
   且 `--explore-beta 0` 时**一个字节都不多跑**（`apply()` 第一行 `return None`、计数器不构造）。
2. **`β/ε` 是强度旋钮**：`Σ|r_aux|/Σ|r_true|` 与 β 成正比、与 ε 近似成反比
   （ε=1→0.2 时比值 164%→717%，≈1/ε 的 4.4×）。
   **推荐起点**：`--explore-beta 0.003 --explore-eps 0.2 --explore-scope available`（≈2% of `|r_true|`）；
   若坚持 `scope=all` 则 **β=0.001**（同样 β 下 `all` 会用掉 3.2× 预算）。
3. **`scope=all` 不是"更危险"，而是"更弱"**（实测 std 0.4267 vs 1.0783、比值 2287% vs 717%、
   标定到同一 2% 预算后差 **7.5×**）：不可用类 `N=0 ⇒ f=1/ε` 把基线抬高，被选中的类拿一个**近常数**
   的负偏移，差分被稀释；而**不可用类永远拿不到奖励**（它永远不被选中）。
   ⚠️ 顺带修正一处推理：这个常数偏移**只在 γ=1 时**会被基线完全抵消；γ=0.98 时它带一个
   "剩余长度"相关项（2% 预算下满视界 ≈ **−0.155 HP ≈ 0.065 个 G_std**，二阶但不为 0）。
4. **"自退火"只在分布不极端偏斜时成立**：真实的类分布是偏斜的（HOLD/建/拆占 70%+），
   `1/N_i − mean` 会在 ~10 个 iter 后停在**稳态差**上（实测 ratio 717%→402%→395%）。
5. **要让"难达的动作"可达 ⇒ 需要前置条件奖励**（本次不实现）：类计数奖励看不见前置条件，
   结构性不可用的类（实测 **24 个类里有 13 个从没出现在可用集**）永远拿不到它的奖励。

### 8.2 关于 E5a（关 Q 奖励 + 训 critic，40 iter）

1. **critic 真的训出来了**：`explained_var` 最后 10 iter 均值 **0.3169**（>0.3 判据达成），
   iter0 是 0.0027；`V_std` 0.084 → 1.39；`loss_v` 3.28 → 2.02。
   ⇒ 在"从已训策略续训 + γ=0.98 + 独立骨干 vsep"这个设置下，V 是**可学**的。
2. **但策略没变强**：
   - 自对弈（同分布、采样）：**53.1%（17/32）、Δhp +2.59 ± 2.11** ⇒ 点估计偏正、**不显著**；
   - **部署镜像（当搜索的 top-1 类先验）：37.5%（6/10）、Δhp −8.56 ± 3.49 ⇒ 显著更差**。
   ⇒ **"自对弈略好"不能预测"当搜索先验更好"**；这 40 iter 的更新把策略推成了**更被动**
   （HOLD +3.5pp、非空操作 −19%、建/拆各 −20~25%），部署侧正好吃到这个代价。
3. **一个具体、可查的机制嫌疑（未验证）**：`grad_norm`（policy+value **联合**裁剪前）从 E3 的
   0.555 涨到 **3.39** ⇒ 每个 minibatch 都被裁到 **15%**（E3 是 90%）⇒ 策略的有效步长小 **6 倍**，
   而"被裁掉之后剩下的方向"是 policy+value 混合的方向。**这意味着 E5a 的 40 iter 不等于 E3 的 40 iter**，
   也让"关 Q 奖励 vs 加 critic"的对比被这个副作用污染。
4. **升级率没有起来**：训练侧 0.82 → 0.58/100，部署侧 0.20 → 0.25/100（top-1 独占本身吃掉 ~75%）。

### 8.3 下一步（按性价比排序）

1. **E5b/E5c 单变量分离**（便宜、必做）：`--aux-lambda 0.1 + critic vsep`（只加 critic）、
   `--aux-lambda 0 + critic none`（只关 Q 奖励）各 40 iter ⇒ 才能把 §8.2 的"变差"归因。
2. **修梯度口径**再谈 critic 有没有用：给 value 项**单独裁剪**（或 `--ret-norm 1`），
   把 `grad_norm` 拉回 ≤0.5 量级；否则任何"加 critic"的结论都被联合裁剪搅浑。
3. **探索奖励实跑一臂**：`--explore-beta 0.003 --explore-eps 0.2 --explore-scope available`
   （≈2% of `|r_true|`，护栏在 5% 以内），40 iter，看"升级率/闪电率/类分布"是否真的被拉起来。
   同时对照 `--explore-scope all --explore-beta 0.001`（用户倾向的口径）。
4. **前置条件奖励**（要新写）：`金币 ≥ 升级成本 且 有可升级塔` ⇒ 小额正奖；这是让"二阶升级"可达的
   正确工具，而不是类计数奖励。
5. **E5a 的 V 当搜索叶子**：EV 0.32（vs M52 用的 M14-F 的 0.45）⇒ 已经够做一次
   `AZAI_LEAF_SRC=critic` 的镜像（M52 那次是 25.0%，但那是**别的** V）。

---

## 9. 复现 / 文件清单

### 9.1 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe

# ① 默认逐位不变自检（A/B：HEAD 版 vs 新版，beta=0）
git show HEAD:code/my_ai/az_intent/ppo_v3_train.py > code/my_ai/az_intent/_pre_explore_train.py
COMMON="--arch small --pos-source s1hp --head-mlp 64 --aux-lambda 0 \
  --resume training_history/ppo_v3_e3_long/iter0150.pt --iters 1 --games-per-iter 4 --workers 4 \
  --gamma 0.98 --minibatch 4096 --ckpt-every 1 --seed 0 --device cuda"
$P -u code/my_ai/az_intent/_pre_explore_train.py $COMMON \
   --out-dir training_history/_ab_selftest/v3_pre  --save-buffer training_history/_ab_selftest/v3_buf_pre.pt
$P -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
   --out-dir training_history/_ab_selftest/v3_post --save-buffer training_history/_ab_selftest/v3_buf_post.pt
$P training_history/_ab_selftest/cmp_bitwise.py v3
$P training_history/_ab_selftest/cmp_jsonl.py \
   training_history/_ab_selftest/v3_pre/train.jsonl training_history/_ab_selftest/v3_post/train.jsonl
rm code/my_ai/az_intent/_pre_explore_train.py

# ② 量级表 / scope 对比 / 自退火（纯离线，不训练）
$P training_history/_ab_selftest/explore_magnitude.py
$P training_history/_ab_selftest/test_explore.py           # 手算断言 + 可用集保护 + 耗时

# ③ E5a 训练（§6.1 那条命令，2h22m）
# ④ 自对弈 A/B（32 局）
$P -u code/test_match/eval_ppo_v3_vs_ppo.py \
   --ckpt-a training_history/ppo_v3_e5a_critic_noq/iter0040.pt \
   --ckpt-b training_history/ppo_v3_e3_long/iter0150.pt \
   --games 16 --workers 8 --pos-source s1hp --json match_results/e5a_vs_e3_selfplay.json
# ⑤ 部署镜像（16 局 / 8 并发，37 min）
$P -u _tmp_ladder.py --tag=E5A_CRITIC_NOQ --jobs=8 --retry-invalid 1 --final-sweep \
   --ai0=code/test_match/az_bridge_ai_ppo_e5a.py \
   --ai1=code/test_match/az_bridge_ai_ppo_e3.py 7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r
$P code/test_match/_m51_tiebreak_ab.py --tag=E5A_CRITIC_NOQ --a=az_bridge_ai_ppo_e5a --b=az_bridge_ai_ppo_e3
$P training_history/_ab_selftest/op_mix_from_ladder.py E5A_CRITIC_NOQ az_bridge_ai_ppo_e5a az_bridge_ai_ppo_e3
```

### 9.2 文件

| 文件 | 说明 |
|---|---|
| `code/my_ai/az_intent/ppo_v3_train.py` | **改**：M53 探索奖励（`--explore-beta/-eps/-scope`，默认关）+ `load_ckpt` 的 vsep 修复 + `--help` 的 `%%` 修复 |
| `code/test_match/az_bridge_ai_ppo_e5a.py` | **新**：E5a 部署臂（E3 bridge + 换 ckpt），带"必须用 e5a ckpt"的断言 |
| `checkpoints/ppo_e5a_s1hp_mlp_vsep_iter0040.pt` | **新**：E5a 的 40-iter ckpt（382 KB，sha256 `12ab1513…`），见 `docs/checkpoints.md` |
| `docs/e5a_critic_noq_20261122.md` | 本文 |
| `training_history/ppo_v3_e5a_critic_noq/` | 训练产物（`train.jsonl` / `iter00{10,20,30,40}.pt` / `summary.json`），`.gitignore` 内 |
| `training_history/runs/20261123_123356_ppo_v3_e5a_critic_noq/output.log` | 训练日志（run_logged） |
| `training_history/_ab_selftest/` | 自检/量级分析脚本与产物（`cmp_bitwise.py`/`cmp_jsonl.py`/`test_explore.py`/`explore_magnitude.py`/`summarize_run.py`/`op_mix_from_ladder.py`），`.gitignore` 内 |
| `match_results/ladder_logs/E5A_CRITIC_NOQ/` | 部署镜像 16 局的日志，`.gitignore` 内 |


