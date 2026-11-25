# PPO 管线审计（那 6 层机制叠加之后的独立复核）

> 2026-11-25 深夜，**只读审计 + 极小离线验证**。本会话**没有训练、没有跑 update、没有改任何既有行为**，
> 也没有写任何跑批的 out-dir（E21 在跑，我只读了它的 `train.jsonl` 快照）。
>
> * 审计对象：`--explore-beta*`（M53 奖励版）、`--goal-bias-*`（A1）、`--logit-bonus-*`（变体 B）、
>   `--logit-bonus-subset-*`（变体 C）、两套覆盖门控、两套退火、以及"默认关 ⇒ 逐位不变"的自检链。
> * 代码基线：`ac3c71b`（`git status --short --untracked-files=no` 只有别人的
>   `code/test_match/_m20_ppo_vs_external.sh` 一处 M）。
> * 复现用的三个只读探针：`code/_audit_ppo/probe_jsonl.py`、`probe_eps_and_aux.py`、
>   `probe_selftest_holes.py`（纯 import / 纯算术 / 只读 jsonl，秒级，CPU）。
>
> 记号：`train.py` = `code/my_ai/az_intent/ppo_v3_train.py`，`ppo_v3.py` = `code/my_ai/az_intent/ppo_v3.py`，
> `collect.py` = `code/my_ai/az_intent/ppo_v3_collect.py`。

---

## §0 一页纸结论

1. **最重要的一条不是 bug，是"门控锁不住剂量"**：`--explore-beta-gate-min-count` 只把 β 钉在 β0，
   而 `r_aux = β·[f(N_i) − mean f]` 的有效剂量是 **β × Δf**，`Δf ~ O(1/N̄)` 会随全局计数自己塌。
   **E21 正在跑的这条臂实测：iter 0 = 5.00%（标定命中档），iter ≥ 1 的中位数 = 0.39%、均值 0.88%**
   （标定目标是 10–25%），而 β 全程 = 4.0、K2=150 的门控到 32 iter 都没放行。
   ⇒ E21 的"满剂量长跑"前提**不成立**，它不能回答"PG 能不能内化出 L2"。
2. **ε 分家（`--explore-eps 50` / `--explore-beta-eps 0.2`）之后有三处仍在用错的那个 ε**：
   per-iter 打印、`train.jsonl` 的 `explore_eps` 字段、`explore_counts.csv` 的 `eps` 和 `f_cum` 列。
   E21 的日志里同一段先写"奖励的 f 用 ε=0.2"，隔两行又写"ε=50"；CSV 里 `f_cum` 按 ε=50 算
   （N=4 的类：写成 0.018519，正确 0.238095；N=0 时差 250×）。
3. **变体 B 的"偏置签名守卫"是空比较**：`LogitBonusController.freeze()` 根本不返回 `sig`，
   `buf.logit_bonus_sig = tuple(... or ()) = ()`，update 侧比的也是 `()` ⇒ 永远通过。
   唯一真正生效的是 `logit_bonus_active` 这个 on/off 布尔。
   —— 这正是历史上"自检其实什么都没比"的**同一种形状**，只是换了个地方。
4. 用户最担心的两件事（`r_aux` 会不会重复加 / 会不会漏加到某个消费者、两套门控的 `N_j` 是不是同源同刻）
   **都没有问题**，而且我用真跑的 jsonl 逐 iter 核对过（见 §7）。这两条我写"未发现问题"。
5. 自检链整体是"**统计上有效、但对空输入和解**"：会跑 0 个对象也报 ✅ 的有 2 处，
   测了但不断言的有 2 处，恒真的表达式 1 处，误报 1 处（`_e21_smoke_diff` 现在就是 exit 1）。

---

## §1 审计方法（可复现）

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 只读 jsonl：剂量 / 值网 / 两套门控的 N_j 口径（E20 / E16 / E21 快照）
$P code/_audit_ppo/probe_jsonl.py all
# ② 纯算术：ε 范围检查、CSV 的 f_cum 到底用哪个 ε、aux 有没有被加两次
$P code/_audit_ppo/probe_eps_and_aux.py
# ③ 纯 import：变体 B 的 sig、恒真表达式、NaN 判等
$P code/_audit_ppo/probe_selftest_holes.py
# ④ 跑一遍现成的自检（只读）
$P code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a <A> --b <B>
$P code/_goal_anneal_selftest.py pure|gate|explore-beta
$P code/test_match/_e21_smoke_diff.py        # ← 现在是 exit 1（见 Y12）
```

**没有做的事**（避免越界）：不起训练、不跑 update、不碰 `training_history/ppo_v3_e21_both_long/` 的任何写入、
不改任何既有文件。`training_history/` 在 `.gitignore` 里，本次也没有新增任何产物进去。

---

## §2 🔴 发现（会让结论错）

### R1. `--explore-beta-gate-min-count` 只锁住 β，锁不住剂量；E21 的"满剂量"前提已实测不成立

**证据**

* 公式：`r_aux = β·[ f(N_i) − mean_{j∈avail} f(N_j) ]`，`f(x) = 1/(x+ε)`（`train.py:802`，`train.py:590-600`）。
  ⇒ 剂量 = **β ×（f 的类间差）**，而 `Δf` 随 `N̄` 以 `O(1/N̄)` 衰减（`train.py:739-740` 自己写了这条）。
* 门控只决定 β：`_beta = explore_beta_at_gated(... t_open=_ex_t_open)`（`train.py:3014-3017`），
  `t_open` 只由 `min_j N_j` 决定（`train.py:2999-3013`）。**β 的取值完全不看 `Δf`。**
* 实测（`training_history/ppo_v3_e21_both_long/train.jsonl` 快照，32 iter，E21 仍在跑）：

  | iter | `explore_beta` | `r_aux_std` | `adv_std` | **ratio** | `explore_over_r` | `explore_beta_gate_min` |
  |---|---|---|---|---|---|---|
  | 0 | 4.0 | 0.8050 | 16.086 | **5.00%** | 0.652 | 0 |
  | 1 | 4.0 | 0.0387 | 2.406 | 1.61% | 0.047 | 4 |
  | 3 | 4.0 | 0.0069 | 2.285 | 0.30% | 0.007 | 4 |
  | 16 | 4.0 | 0.1234 | 3.404 | 3.62% | 0.011 | 7 |
  | 31 | 4.0 | 0.0039 | 2.315 | 0.17% | 0.006 | 20 |

  ⇒ iter ≥ 1 的 31 个 iter：**均值 0.88%、中位数 0.39%**（标定协议要求 10–25%，见
  `code/test_match/_e21_dose_table.py:40`）。β 从未变过，门控从未放行（`explore_beta_gate_t_open=None`，
  `min_j N_j` 32 iter 才 20，K2=150）。
* 这不是我在猜：`docs/e20_lowfreq_reward_20261123.md` §0.4 自己把同一现象写成
  "剂量在 2 个 iter 内就塌了…机制：`f(N)=1/(N+ε)` 的差值 ~O(1/N̄)"，然后 §0.5 把 E21 说成
  "真正的检验"（两阶段同时开 + 长跑）。**但 E21 相对 E20 只多了一个"β 不衰减"的门控，
  这个门控动不了 `Δf`** ⇒ E20 的剂量塌陷在 E21 里 100% 复现。

**影响**：E21 跑完后，无论 `upg_l2` 是多少，都只能读成"iter 0 那一个 iter 的 5% 剂量做了什么"，
不能读成"足剂量长跑能不能内化"。这是**当前正在花的 100+ 分钟**。

**建议的验证方法**（不要求实现修复）
1. 在 E21 收尾前就能算：把 `train.jsonl` 的 `explore_r_aux_std/adv_std` 逐 iter 画出来，
   和 β 曲线叠在一起 —— 如果 β 平、ratio 掉到 <1%，前提就已经被否掉了（我现在看到的就是这张图）。
2. 想真正"满剂量"，剂量必须显式闭环：例如 `β_t ← β0 · (Δf(0)/Δf(t))`，或者把 `f` 换成**本 iter 内**的计数
   （不跨 iter 累计），或者干脆用 `share` 口径（变体 B 已经因为同一个原因换掉了 `inv_cum`，
   `train.py:904-911` 写得很清楚）—— 奖励版迟迟没换。
3. 标定协议要从"iter 0 单点"（`_e20_beta_table.py:26`、`_e21_dose_table.py:23` 都只读
   `splitlines()[0]`）改成"跨 iter 的最低值/中位数"，否则标定出来的 β 必然只在前 1–2 个 iter 成立。

---

### R2. ε 分家之后，三处仍在用 `--explore-eps`（goal-bias 的 ε）而不是奖励真正用的 ε

**证据**（`--explore-eps 50` + `--explore-beta-eps 0.2`，= E21 的正式配置）

奖励侧真正用的是 `_ex_eps`（`train.py:2660-2664`），并且正确传进了 `ExploreCounter`：

```python
_ex_eps = (float(args.explore_beta_eps) if args.explore_beta_eps is not None
           else float(args.explore_eps))                       # train.py:2660
explore_counter = ExploreCounter(..., eps=_ex_eps, ...)         # train.py:2662-2664
```

但下面三处写/算的是 `args.explore_eps`：

| # | 位置 | 实际行为 |
|---|---|---|
| ① | `train.py:3057` `f" ε={float(args.explore_eps):g} "` | E21 日志每 iter 打 **ε=50**，而上面 2 行的 banner 说"奖励的 f 用 ε=**0.2**"（`train.py:2673`）——同一份日志自相矛盾 |
| ② | `train.py:2983` `"explore_eps": float(args.explore_eps)` | `train.jsonl` 的 `explore_eps` 记的是 **50**（奖励真正的 ε 在 `explore_beta_eps` 里，`train.py:3033-3034`） |
| ③ | `train.py:840` `eps = float(rec["explore_eps"])` → `train.py:854`（eps 列）+ `train.py:860`（f_cum 列） | `explore_counts.csv` 的 **eps 列写 50**、**f_cum 用 50 算**；而同一目录 `explore_bonus.csv` 的 eps 列写的是 `eps_eff = 0.2`（`train.py:875`）⇒ 两个文件对同一个 iter 的 ε 不一致 |

实测（`probe_eps_and_aux.py` ③，合成 rec：奖励 ε=0.2、`explore_eps`=50、类 8 的 N=4）：

```
eps列= 50.0   f_cum列=0.018519   正确(f,N,0.2)=0.238095   错(f,N,50)=0.018519
explore_bonus.csv eps 列 = 0.2  ⇒ 同一目录两个文件互相矛盾
```

**影响**
* ①让**人**读日志时以为奖励的 ε 是 50（f(0)=0.02），实际是 0.2（f(0)=5.0）——250×。
  这正是"读数误导"里最贵的一种：它发生在**唯一一处**人肉看剂量的地方。
* ②③让**机器**复算错。已经有一个受害者：`code/test_match/_e20_beta_table.py:28`
  `eps = float(r.get("explore_eps"))`（`_e21_dose_table.py:32` 已经改成
  `r.get("explore_beta_eps") or r.get("explore_eps")`，**那份是对的**）。
  任何"从 jsonl/CSV 复算 f 或覆盖率"的分析都会被 250× 带偏；E21 的 `explore_counts.csv` 已经写错了。

**建议的验证方法**：拿 E21 的 `explore_counts.csv` 与 `train.jsonl` 对一遍
（同一个 iter、同一个 cls，`f_cum` vs `1/(n_cum+0.2)` 与 `1/(n_cum+50)`），上面已经算过。
修的时候建议把两个 ε 在 jsonl 里改成**两个不同名字**（`explore_eps_reward` / `explore_eps_goal`），
而不是靠"有没有 `explore_beta_eps` 这个键"来区分。

---

### R3. 变体 B 的"偏置签名守卫"永远通过（`()` vs `()`），epoch0 子样本还把标记丢了

**证据**

```python
# LogitBonusController.freeze()（train.py:963-978）返回的 dict：
return {"f": f, "lam": self.lam, "scope": self.scope, "one_sided": self.one_sided}   # ← 没有 "sig"
```
```python
buf.logit_bonus_sig = tuple(lb_frozen.get("sig") or ())        # train.py:2947 → 恒 ()
```
```python
_lb_sig = getattr(buf, "logit_bonus_sig", None)                # ppo_v3.py:810
if _lb_sig is not None:                                        # () 不是 None ⇒ 进分支
    _now = tuple(logit_bonus.get("sig") or ())                 # () 恒成立
    if tuple(_lb_sig) != _now: raise ...                       # () != () → 永不 raise
```

`probe_selftest_holes.py` ① 实测：`freeze() 的键 = ['f','lam','one_sided','scope']`，`'sig' in freeze() = False`。
代码注释（`ppo_v3.py:808-809`）声称签名是 `("f", λ, scope, one_sided)`，**这个元组从来没被构造过**。

另外 `subsample_buffer()` 只搬运 `logit_bonus_active`，**不搬 `logit_bonus_sig`**（`train.py:373-374`），
所以连"epoch0 的子 buffer"这一路也拿不到签名。

**影响**
* `logit_bonus_active`（`ppo_v3.py:801-807`）仍然有效 ⇒ "开了偏置但 update 没给 f"这种**最致命**的错会被抓。
* 但"λ / scope / one_sided 改了"这种错**不会**被抓 ⇒ 文档（`ppo_v3.py:808` 注释、计划 §9.3）
  承诺的第二层守卫**不存在**。对变体 C / A1 来说签名是真的（`train.py:1170`、`train.py:1840-1842`），
  所以这是"只有变体 B 缺一层"，很容易被"三种模式共用同一套机制"的叙事掩盖。
* 隐藏的第三个洞：`save_buffer()` 只存 `cols`（`collect.py:1058-1060`）⇒ `logit_bonus_active` 与
  `logit_bonus_sig` 都**不会**被写进磁盘。把一个带偏置的 buffer 存下来、再 `load_buffer` 后
  `update(logit_bonus=None)`：两边都是"假"⇒ **不 raise**，而 `logp_old` 明明是带偏置的。
  正常训练路径走不到（update 用的是内存里那个 buf），但任何"存 buffer → 事后 replay/分析"的脚本都会踩到。

**建议的验证方法**
1. 直接调 `ctrl.freeze()` 看键（`probe_selftest_holes.py` ①）。
2. 真实验证守卫：`update()` 时把 `logit_bonus["lam"]` 改成 2× 再传进去 —— 现在**不会 raise**，
   而 `ratio@epoch0` 会炸；修好后应该抛出"签名不一致"。
3. 反向验证：把 `--logit-bonus-lambda` 从 5 改成 5.000001 重跑一次 on-policy 自检，
   应当能被签名抓住（现在的代码抓不住）。

---

## §3 🟡 发现（会让读数误导 / 让归因失效）

### Y1. `r_aux` 确实进了价值目标；这不是 bug，但**文档没写这条后果**，而且它让几个读数跨臂不可比

**证据**：`_cte["reward"] = _r_true + _r_aux`（`train.py:3029`，就地改 buffer 的 reward 列，
`ppo_v3.RolloutBuffer.tensors()` 返回的是同一个 `_cache` dict，`ppo_v3.py:598-606` ⇒ 就地改**真的生效**）。
随后 `update()` 从这一列出发：

```python
r_env = cols["reward"].double()                    # ppo_v3.py:870 ← 已含 r_aux
r_eff = r_env + lam_ * cols["q_center"].double()   # :873-874
g_eff = compute_gae({**cols, "reward": r_eff / sigma}, v_all, ...)   # :907
r_target = g_eff + v_all                           # :910 ← 价值目标 = GAE + V ⇒ 含 r_aux
```

**与文档的关系**：`docs/ppo_v3_m0_20261118.md:196` 明确写了 aux 的口径是
`r' = r + aux  # 进 return，不是 V-shaping`，`docs/e5a_critic_noq_20261122.md` §1.3 也把"就地改 reward 列"
写成设计选择（"`update()` / `epoch0` / `adv_by_third` / `g_abs_mean` **全都自动看到** r_aux"）。
⇒ 所以"值网在学 内在+真实奖励"**与文档一致**，不是实现跑偏。**但**没有任何文档写下面三条后果：

1. **`V_std` / `explained_var` / `adv_std` 都含 r_aux ⇒ 跨臂不可比**。实测（E20 标定表，
   `docs/e20_lowfreq_reward_20261123.md` §2）：β 从 0.02 → 4.0，`adv_std` 从 1.8986 → 2.6770（+41%）。
   任何"两个臂的 adv_std/explained_var 谁更好"的对比，只要 β 不同，就混进了奖励量级。
2. `G_abs_mean`、`r_abs_sum`、`aux_over_r` 这几个"量级"读数的定义域都变了（见 Y2）。
3. `r_aux` 在 E21 的 iter 0 是 `Σ|r_aux|/Σ|r_true| = 65%`（`train.jsonl` 的 `explore_over_r`；
   E20 是 9.6%），而护栏阈值是 5%（`train.py:3065`）——**护栏只是打印，不拦截**。
   于是 iter 0 的价值网被要求拟合一个量级是环境奖励 2/3 的外在信号，然后这个信号在 iter 1 就没了
   （`V_std` 在 E20 里 0.0497 → 1.2898 一路爬，`explained_var` 到 iter 39 才 0.276）。

**建议的验证方法**：把同一份 buffer 跑两次 `update(apply=False)`——一次 reward 原样，一次把 r_aux 从
reward 列减掉（只跑 epoch0 + `explained_var` 读数即可，不 step）——比较 `V_std`/`explained_var`。
不需要训练，几秒。

### Y2. `g_abs_mean` 用 γ=1 而 `G_mean/G_std` 用 γ=0.98；`aux_over_r` 的分母含 r_aux

**证据**

```python
g_abs_mean = float(compute_returns(
    {**_ct, "reward": _ct["reward"] + float(args.aux_lambda) * _ct["q_center"]}
).abs().mean())                                    # train.py:3331-3333 ← compute_returns 默认 gamma=1.0
```
而 `G_mean`/`G_std` 来自 `update()` 的 `g_eff_raw.mean()/std()`，用的是 `--gamma 0.98`（`ppo_v3.py:933-934`）。
`compute_returns(..., gamma=1.0)` 是默认（`ppo_v3.py:646`）。

再看 `r_abs_sum = float(r_env.abs().sum())`（`ppo_v3.py:876`）——变量名叫 `r_env`，但这里
`r_env = cols["reward"]`（`ppo_v3.py:870`）**已经含 r_aux** ⇒ `aux_over_r = |aux|/|r_env+r_aux|`
的分母被 r_aux 稀释。同理 `adv_by_third()` 里也叫 `r_env`（`train.py:2166`），同样含 r_aux。

**影响**：`G_abs_mean` 与 `G_std` 并列写在同一个 jsonl 里、被当作"回报量级"的两种口径
（`train.py:3382-3383` 的注释说它是"不会被两座反对称抵消的每决策回报量级"），
但一个是**不折扣**的、一个是 **γ=0.98** 的 ⇒ 系统性偏大，且两臂之间 `G_abs_mean` 的差不能读成"回报变了"。
`aux_over_r` 在"双开"臂（E21 这种）里会显得比实际小。

**建议的验证方法**：同一份 E21 buffer 上分别用 `gamma=1.0` 与 `gamma=0.98` 算 `compute_returns`，
把两个数写进 jsonl 对照（现在只有一个，且没标口径）。`aux_over_r` 的分母改成 `g_env` 口径即可。

### Y3. `entropy` 是"**带偏置**分布"的熵 ⇒ 开 goal-bias 的臂与不带的臂比熵不公平

**证据**：PPO 的熵项用的是带偏置的 logp：

```python
logp, logp_taken = logprobs_by_macro(..., class_bias=bias_mb)   # ppo_v3.py:977-984
ent = masked_entropy(logp, cols["avail_mask"][mb]).mean()       # ppo_v3.py:1001
```
`logprobs_by_macro` 里 `logits = logits + class_bias`（`ppo_v3.py:199-201`）。A1 加到 logits 上的是
目标 +7.06/+7.22、HOLD +4.24/+4.33、DOWN/闪 −4.94/−5.06（E21 启动日志实测）⇒ **同样一份策略**，
带偏置的局里测出来的熵**必然更低**。

**影响**：`docs/e20_lowfreq_reward_20261123.md` §0.1/§4 用"`entropy` 0.742-0.892 **全系列最高**
（E8b 0.39-0.55、E16 0.42-0.64）"作为"奖励版确实在鼓励多样性"的证据。
* E20 vs **E8b** 那半句是**干净的**（两臂都没有 logit 偏置）；
* E20 vs **E16/E19/E14/E15** 那半句**不干净**：那些臂有 p≈0.5 的 +7 logits 干预。
  E19 §⑤ 里"E18 的熵塌是禁闪电造成的"这种**同偏置配置内部**的比较不受影响。

**建议的验证方法**：把 `entropy` 改成在**去偏置**的 logits 上算（多存一个 `entropy_unbiased` 键，
不删旧键），或者至少把 `goal_bias_p_eff`/`logit_bonus_bias_abs_mean` 与 `entropy` 一起画。

### Y4. `--save-buffer` 存的是 **r_aux 之前** 的 buffer（"唯一真源"在落盘路径上破了）

**证据**：`if args.save_buffer:` 在 `train.py:2954`，而 r_aux 的就地写发生在 `train.py:3029`。
⇒ 落盘的 `buf.pt` 里 `reward` 列 = `r_env`，**不含 r_aux**；而训练实际用的是含 r_aux 的那一份。

**影响**
* 任何"存 buffer → 事后 replay / 复算 advantage / 做 `cmp-run`"的分析，在 `--explore-beta>0` 时会拿到
  **和训练不同的数据**。目前所有自检都在 β=0 下跑，所以还没被踩；但 `selftest_logit_bonus.py replay-l0`
  的思路（"重放要和落盘 buffer 逐位相同"）在 β>0 时**必然失败**，且失败原因会被误读成"代码改了行为"。
* 反过来说，这也是 R1 的一条可用证据来源：只要把 `--explore-beta` 打开存一次 buffer，就能离线量
  "训练用的 reward 列 vs 落盘的 reward 列"差多少。

**建议的验证方法**：`--explore-beta 4 --save-buffer X --iters 1`（1 iter、CPU、`--collect-only` 都行），
然后把 `X` 的 `reward` 列与 `train.jsonl` 的 `explore_r_aux_abs_mean` 对账 —— 差值应等于 r_aux。

### Y5. `--resume` 不恢复任何"计数 / 门控 / 退火"状态 ⇒ 续训臂的剂量排程会静默重来

**证据**：ckpt 的 `meta` 里有 `log`（`train.py:3497`，其中含 `explore_counts`），但**没有任何代码把它读回来**。
`ExploreCounter`（`train.py:2662`）、`GoalBiasController.n_draw/n_hit/avail_rate/t_open/anchor`
（`train.py:1633-1669`）都只在构造时归零；`main()` 的 resume 分支（`train.py:2566-2601`）只恢复权重/scope。
唯一的例外是变体 B：`--logit-bonus-counts-from-jsonl`（`train.py:2749-2750`）能把 N 初值接上。

**影响**：任何 `--resume` 的臂（E7a 那种）——`p_eff` 从 `p_high` 重新开始、`t_open` 重新计时、
`η/β` 的 `t` 从 0 重算。E7a 因为用了 logit-bonus 的 counts 恢复才没出问题；**目标条件/奖励版没有对应开关**。

**建议的验证方法**：读 `iter0040.pt` 的 `meta["log"]["explore_counts"]`，与续训后第一个 iter 的
`explore_counts` 比 —— 现在是 0 起点。

### Y6. `ret_norm` 的 σ 含 r_aux ⇒ 值目标尺度非平稳（**当前所有臂都是 `ret_norm=0`，属潜伏**）

**证据**：`g_mc = compute_returns({**cols, "reward": r_eff}, ...)`（`ppo_v3.py:903`，`r_eff` 含 r_aux），
`sigma = max(ret_std, 1e-6)`（`:905`），然后 `g_eff = compute_gae(r_eff/sigma, ...)`（`:907`）、
`r_target = g_eff + v_all`（`:910`）。

**关于用户提的那个问题（"σ 变了 β 的有效剂量会不会变"）——我算了一遍，答案是"不会"**：
`r_env` 与 `r_aux` 除以**同一个** σ，随后 `adv` 又做 batch 级归一化（`ppo_v3.py:952`）⇒
**策略梯度对 σ 完全不变**。真正会变的是**值目标**：σ 是逐 iter 用"含 r_aux 的回报"算出来的，
剂量从 5% 掉到 0.4% 时 σ 也会跟着漂 ⇒ 值网上一 iter 学到的输出尺度对不上这一 iter 的目标
（V 是个没有尺度不变性的网络）。**这条现在不影响任何已发表结论**（E20/E21 的 `ret_norm=0`，
`train.jsonl` 里 `ret_norm: false`），但一旦有人把 `--ret-norm 1` 和 `--explore-beta` 一起开就会缠上。

**建议的验证方法**：构造两个 1-iter 的 `--ret-norm 1` 冒烟（一个 β=0、一个 β=4），比较
`sigma` 与 `v_target_std`；再用同一份 buffer 手算 `r_eff/sigma` 的逐元素比 ⇒ 恒等（证明策略侧不受影响）。

### Y7. 门控的 `N_j` 是"**全局**执行次数"，与文档给它的动机（"因果 Δ 的样本量"）不是同一个量

**证据**：`_gate_min()`（`train.py:1737-1746`）取 `self.n_hit[k]`，而 `n_hit` 是
`n_chosen[slot]`（**本 iter 全部局、两座位合计**）的累计（`train.py:1967-1971`）——
它**不区分这局有没有被抽成目标 j**。文档的动机写的是"因果 Δ 的样本量不够"（`train.py:1481-1487`）。

**为什么现在恰好没事**：在 A1 的池子 `5,9,8` 里，绑定的那一类是 8（UP_SNIPER），而类 8 在**没有偏置的局里结构性不可用**
（E8b/E20 的 `class_hist[8]` 40 iter 全 0）⇒ 类 8 的全局执行次数**就等于**"在目标局里被执行的次数"，
两种口径重合。**但这是池子的巧合，不是机制的性质**：换一个池子（例如 E20 的
`--explore-focus-classes 1,5,9,8,17` 里 1/5/9/17 都是无偏局里天天被选的类），门控会被这些热门类"带开"。

**影响**：E16 的"门控保证每类 n 够大"这句话，严格说只对"无偏局里不可用"的目标类成立。
目前 E14–E19 的结论不因此错，但**这个机制不能当成一般工具复用**（例如将来把 `--goal-bias-pool` 换成 `5,9`）。

**建议的验证方法**：从 `goal_bias_games.csv` 的 `biased` 列 + `class_hist` 分两组数
"biased 局里的执行次数"与"unbiased 局里的执行次数"，对 `5/9` 两个类做一次 —— 两者的差就是口径误差。

### Y8. β 标定只看 iter 0 单点；E20 的标定不能迁移到 E21（65% vs 9.6%）

**证据**：`_e20_beta_table.py:26` 与 `_e21_dose_table.py:23` 都是 `json.loads(f.read_text().splitlines()[0])`
——只读**第一个 iter**。E20 标定出 β=4.0 对应的 15.73%（`docs/e20_lowfreq_reward_20261123.md` §2），
但同一个 β 在 E21（双开）的 iter 0 是 **5.00%**、`Σ|r_aux|/Σ|r_true|` 是 **65.17%**（E20 是 9.6%）。
两臂的 `adv_std` 差 6×（E21 iter0 = 16.09 vs E20 = 2.68，因为目标局把回报分布拉宽了）。

**影响**：E21 的 β=4.0 是按 E20 的动力学标出来的，在双开臂里 iter 0 的实际剂量只有"靶心下限的一半"、
而绝对量级却是环境奖励的 2/3。⇒ 两个机制一起开时，"β 剂量"这个旋钮**没有任何一档被标定过**。

**建议的验证方法**：`training_history/_e21_calib/` 已经存在，把
`_e21_dose_table.py` 从"读第 0 行"改成"读全部行取中位数/最小"再跑一遍 —— 数字会立刻变。

### Y9. `adv_by_third()` 的"归一化"不是 PPO 真正吃的那一份

**证据**：`a = (g - g.mean()) / (g.std(unbiased=False) + 1e-8)`（`train.py:2169`）——
这里归一化的是**MC 回报** `g`；而 update 喂给 PPO 的是 **GAE advantage** 再做 batch 归一化
（`ppo_v3.py:952`）。两者只在 `critic=none & λ=1` 时重合。

**影响**：jsonl 的 `adv_third*_mean` 被当作"γ<1 的时间偏差体检"（`train.py:3385-3387` 的注释），
但在 `--critic vsep --gae-lam 1.0`（E14 起的全部臂）下它测的是一个**已经不喂给模型**的量。
"早期 advantage 系统性偏大"这条判据实际没有被测到。

**建议的验证方法**：把 `adv_by_third` 的分组方式套到 update 里那份 `adv`（`g_eff` 归一化后）上，
两个数并列记一个 iter 就能看出差多少。

### Y10. 自检："比较 0 个对象也报 PASS"（`cmp-run` 的 ② 和 ③）

**证据**

* ② `selftest_logit_bonus.py:119-134`：`keys = sorted(set(ta) & set(tb))`；
  两个都取不到策略张量时 `keys = []` ⇒ 循环空转 ⇒ `n_bad = 0` ⇒
  `ok = ok and n_bad == 0 and set(ta) == set(tb)` ⇒ **True**。
  `_policy_tensors()` 的兜底（`:94`）在"顶层没有张量、键名又不是 policy_state/policy/state_dict/model"时返回 `{}`。
  实测（`probe_selftest_holes.py` 的同类复算）：两份"键名变了"的 ckpt ⇒ `张量数=0, n_bad=0, ok=True`，
  而脚本会打印"policy_state 张量 0 个，逐位不同 0 个（0 = 逐位相同）"。
  —— 这正是历史上 `cmp-run` 找错键名那次事故的**同一形状**：键名修好了，**"0 个也算过"没修**。
* ③ `selftest_logit_bonus.py:143-168`：`n_cmp` 只数"共有 + 非跳过 + 非字符串"的字段；
  如果所有共有字段都被 `_skip()` 掉或都是字符串，`n_cmp = 0, n_diff = 0` ⇒ **PASS**。
  另外 `only_b`（B 侧新增的键）**只打印不判定**（`:145-148`）⇒ "train.jsonl 键集合不变"这条承诺
  没有任何自动判定；A 侧新增的键同理。

**建议的验证方法**：给两份 jsonl 各删掉一个共有数值字段再跑 `cmp-run` —— 现在会报 ✅。

### Y11. 自检：`onpolicy` 的 c / d 两段"测了但不断言"

**证据**（`selftest_logit_bonus.py`）

* `:391-397` c 段："去掉偏置重算 ⇒ Δ 很大（证明偏置真的被用上，没被悄悄丢掉）"——**打印了 `d0.max()` 但
  没有任何 `ok = ok and d0.max() > 0`**。如果 λ 小到 float32 logits 没变化（或偏置被静默丢掉），
  脚本仍然 ✅ 退出。
* `:400-411` d 段：batch=N 重算只 `print`，没有阈值也没有 `ok`。**这恰恰是唯一能抓
  "rollout(batch=1) vs update(batch=N) 漂移" 的那一条**，而 b 段（batch=1 vs `logp_old`）同形状 ⇒ 必然通过。
  ⇒ 脚本的退出码实际只由 a / b / e 三段决定。

**影响**：`onpolicy` 是文档里"变体 B/C/A1 的 on-policy 一致性"的**唯一**证据链
（`docs/plan_logit_bonus_exploration_20261122.md` §9.4）。它的两个最关键读数不参与判定。

**建议的验证方法**：把 d 段的 Δ 人为放大（例如给 update 侧故意用 `f*1.000001`）再跑 —— 现在仍然 exit 0。
另外真正兜住这件事的是训练循环里每 iter 的 `ratio@epoch0 < 1e-5` 闸门（`train.py:411`），
这一点自检文档没写清楚，容易让人以为 `onpolicy` 是最后一道防线。

### Y12. `_e21_smoke_diff.py` **现在就是 exit 1**（误报），而且它报的"字段数"是虚的

**证据**（`code/test_match/_e21_smoke_diff.py`）

```
$P code/test_match/_e21_smoke_diff.py
B 多出来的键：['explore_beta_eps']
❌ 有 2 个字段不同：
   decisions_per_s: A=78.50988488715326 B=71.82226343334547
   update_decisions_per_s: A=13008.62201803169 B=12689.500235977783
rc=1
```

* `IGNORE_PREFIX`（`:14-15`）里没有 `decisions_per_s` / `update_decisions_per_s` 这类吞吐字段
  （`selftest_logit_bonus.py` 的 `SKIP_SUFFIX` 有 `"_per_s"`，这边漏了）⇒ **纯速度差异被报成"逐位不变被破坏"**。
  任何人现在跑这个自检都会得到"ε 分家破坏了逐位不变"的错误结论。
* `:43` 打印"其余 N 个字段逐位相同"，`N = len(keys) - len(only_b)` = **163**，
  但真正参与比较的是 **129** 个（另 34 个被 `IGNORE_PREFIX`/`iter/n/epochs` 跳过）。数字被高估 34。
* `only_b` 只 `print`（`:36-37`），**没有断言**"只允许 `explore_beta_eps` 一个" ⇒ 即使新增了 10 个键也 ✅。
* `a[k] != b[k]`（`:34`）没有 NaN 判等 ⇒ 两侧都 NaN 的字段会被报成"不同"
  （`selftest_logit_bonus._eq_num` 已经修过这个坑，这里没修）。

### Y13. `_goal_anneal_selftest.py explore-beta` 的第 ④ 条是**恒真表达式**

**证据**（`code/_goal_anneal_selftest.py:840-844`）

```python
old_eq = all(explore_beta_at(b0, be, t, T)
             == explore_beta_at(b0, None, t, T) if be is None else True for t in range(T))
print(f"   老路径（gate-eta-scale 0）仍走 `explore_beta_at`（几何）⇒ 与 HEAD 同一函数：True")
```

`A if be is None else True` 的优先级只是"这个元素取什么值"；`be` 的默认值是 `0.0`（`:956`），
**永远不是 None** ⇒ 每个元素都是 `True` ⇒ `all(...) ≡ True`。
实测（`probe_selftest_holes.py` ②）：把两个 operand 换成**恒不相等**的对象，`old_eq` 仍然 `= True`。
而 `print` 里的"与 HEAD 同一函数"是**硬编码字符串**，从未被验证。

### Y14. `head-vs-new` 提交后就变成"自己比自己"；`columns` 拿改前产物证明"键集合不变"

**证据**

* `_goal_anneal_selftest.py:56-71` `_load_head_module()` 用 `git show HEAD:code/.../ppo_v3_train.py`
  落地再 import ⇒ **一旦改动进了 HEAD，A/B 两侧就是同一个文件**。
  `docs/goal_bias_annealing_20261123.md` §3.1 把"HEAD vs 新代码逐位相同"当作证据列出，
  但这条证据**在提交那一刻就失效**，之后再跑一次只是自证。
  （现在 `git status` 里 `train.py` 干净 ⇒ 今天跑 `head-vs-new` 一定是 ✅，且信息量为 0。）
* `_goal_anneal_selftest.py:187-213` `columns`：读 **E11** 的 `train.jsonl`，
  断言"退火键出现 0 个"。E11 是**改动之前**跑的产物，它的键集合里**不可能**有后来才加的键
  ⇒ 这条检查对"新代码默认关时键集合不变"**没有任何鉴别力**（要么改成跑一次新代码的
  `--collect-only` 再比，要么承认它只证明了"E11 是老产物"）。
  同类问题：`cmd_defaults` 的 spy 只装到了 `GoalBiasController`（`:150-157`），
  `ExploreCounter` / `LogitBonusController` / `SubsetBiasController` 的"默认关不构造"**没有**被验证。

### Y15. E14/E15 与 E16 的"单变量对照"其实有两个变量（`N_j` 口径在中间改过）

**证据**：`docs/experiment_log.md` 里 E14 / E15 的 `run_logged` 记的 commit 都是 **`646f464`**，
而 `N_j: draw → hit` 是 **`150431c`（13:37）** 才提交的，E16 起跑是 **14:14**、记的 commit 是 `150431c`。
（E15 起跑 12:34，python 已在启动时 import 了旧模块 ⇒ E15 实际跑的是 **draw 口径**。）

**影响**：E16 的 result 写"与 E15 的**唯一差别**：`--goal-bias-min-count 50 ...`（commit 150431c 的 N_j = 执行次数）"
—— 括号里其实承认了口径变化，但 `upg_l2 136 vs 74`（"剂量收益真实"）这个归因是**跨了两个改动**的。
门控期 `p_eff` 冻结在 `p_high`，所以主效应大概率仍然来自门控；但严格说这是一次**两变量对照**，
而 E16 的文档把它当成单变量。

**建议的验证方法**：用 `_goal_anneal_selftest.py sim`（`--source e14` / `--source e15` 各自）
在**同一口径**（`hit` 或 `draw`）下重算两条 `p_eff` 曲线，看差多少 —— 这个脚本已经支持 `COUNT_MODES`。

---

## §4 🟢 小问题

| # | 位置 | 问题 | 影响 |
|---|---|---|---|
| G1 | `train.py:760-762`（`EXPLORE_EPS_RANGE=(0.05,1.0)`）、`train.py:944-946` | `--explore-eps 50` 与 `--explore-beta>0`（不给 `--explore-beta-eps`）组合会**启动即崩**：`ValueError: --explore-eps 必须在 [0.05, 1.0]，收到 50.0`；`--explore-eps 50` 与 `--logit-bonus-lambda>0` 同样崩（实测见 `probe_eps_and_aux.py` ①②） | 是"响亮失败"，不是静默错误；但 E14 起的命令都用 `--explore-eps 50`，将来谁把奖励版加进这些臂就会先撞一次 |
| G2 | `code/my_ai/az_intent/_head_probe_ppo_v3_train.py`（228 KB，11-25 18:53 的冻结副本） | 全仓库**没有任何代码 import 它**（grep 0 命中），是"临时文件落地后被提交"的遗留物；内容是**旧版** trainer（无 M53 门控 / 无 gate-eta） | 不会被误用，但会让人以为它是"HEAD 侧参照物"；建议删或改名成明确的历史档 |
| G3 | `train.py:2667-2675` | ε 分家的 banner 用 `_ex_eps`（对的），但**下面每 iter 那行**用 `args.explore_eps`（R2①） | 同一屏两条互相矛盾的行；人肉读数的人只能信一条 |
| G4 | `train.py:2166`、`ppo_v3.py:870` | 变量名 `r_env` 在 r_aux 就地写之后**已经含 r_aux** | 读代码的人会想当然；`adv_by_third`/`aux_over_r`/`r_abs_sum` 都受这个命名误导 |
| G5 | `train.py:3548` | `summary.json` 的 `explore_eps` 同样是"goal-bias 的 ε"（R2②的兄弟） | 与 `explore_beta_eps`（`:3559`）并存时语义要靠人记 |
| G6 | `code/test_match/_e20_beta_table.py:28` | 读 `explore_eps`（奖励 ε 的正解是 `explore_beta_eps`） | 只影响将来重跑分家的标定；E20 当时没分家 ⇒ 历史读数没错 |
| G7 | `train.py:2585-2601` | `--resume` 时 `resume_meta` 的 warn 只覆盖 critic/head_mlp，不提"计数/门控全部归零" | 见 Y5 |

---

## §5 如果只能修 3 件事

**① 让剂量变成"可测且不会静默归零"的量（R1 / Y8）**
这是唯一一条**已经在烧实验时间**的问题。最小改法：把 iter 级的
`explore_r_aux_std/adv_std`（已有）提升为**闸门级读数**，并且标定协议改成"跨 iter 的最低值"
（`_e20_beta_table.py:26` / `_e21_dose_table.py:23` 的 `splitlines()[0]` 改成读全部行）。
不修的话，E21 之后的每一条"足剂量"结论都要重新质疑一遍；而且**下一个 160 iter 还会再产出一次同样的假前提**。

**② 修 ε 分家的三处（R2）**
`train.py:3057`（打印）、`train.py:2983`（jsonl 字段）、`train.py:840+860`（CSV 的 eps 与 f_cum）。
成本 3 行，收益是"以后所有从 CSV/jsonl 复算剂量的分析不再错 250×"。
顺手把 jsonl 的两个 ε 改成两个名字（`explore_eps_reward` / `explore_eps_goal`），别靠"键在不在"区分。

**③ 给自检加"空转闸门"，并修掉当前的误报（R3 / Y10 / Y11 / Y12 / Y13）**
一组最小断言：
* `cmp-run` ②：`if len(keys) == 0: ok = False`；③：`if n_cmp == 0: ok = False`；`only_a/only_b` 非空即 FAIL（或显式白名单）。
* `onpolicy` c：`ok = ok and d0.max() > 0`；d：给一个阈值（例如 `< 1e-5`）并计入 `ok`。
* `_e21_smoke_diff`：`IGNORE_PREFIX` 补 `*_per_s`（或直接用 `endswith`）、断言 `only_b == ["explore_beta_eps"]`、计数改成真比较数、加 NaN 判等。
* `_goal_anneal_selftest.explore-beta` ④：重写成真的比较（`explore_beta_at(b0,be,t,T)` vs 旧函数副本）。
* 变体 B 的 `freeze()` 补上 `sig=("f", round(lam,9), scope, one_sided)`，`subsample_buffer` 也搬 `sig`；否则把那句注释删掉，别承诺一个不存在的守卫。

---

## §6 这套管线目前**能**信任的结论清单

### ✅ 可以继续用（我逐条核过，或独立复核过）

| 结论 | 为什么可以信 |
|---|---|
| E14/E15/E16/E18/E19 的 `p_eff(t)` / `t_open` / `anchor` / `η_eff` 曲线读数 | 纯函数 + jsonl 可逐 iter 复算；我用 E16 的 jsonl 独立复算了 `min_j hit`（40 行全等）与 `n_hit == 累积 class_hist`（120 项 0 差异）。`goal_bias_p_eff` / `gate_decision` / `c_gated` 是"训练/单测/模拟三处共用同算术"（`train.py:1460-1478`） |
| "无偏置局（`biased==0`）拿不到 L2" 这一类计数结论（E14/E15/E16/E19 的核心负结果） | 来源是 `goal_bias_games.csv` 的 `biased` 列 + `upg_l2`，与奖励/偏置通道无关；而且该 CSV 有"字段数 ≠ 表头数就 raise"的硬检查（`train.py:2119-2120`） |
| goal-bias / subset 的 **on-policy 一致性**（rollout 的 `logp_old` 与 update 的重算同源） | 每 iter 都有实测闸门：`ratio@epoch0 < 1e-5`（`train.py:411`），E16/E19/E20/E21 实测 1e-7 量级；`logit_bias_rows` / `subset_bias_rows` / `goal_bias_rows` 是 rollout 与 update **字面同一个函数**（`collect.py:507/548/578`），`game_id0` 索引有越界 raise（`collect.py:566-568`） |
| 两套门控的 `N_j` **同源同刻** | 我核过两处：`goal_bias_n_hit` == 累积 `class_hist`（E16，0/120 不一致）；`explore_beta_gate_min` == 关注集合上的累积 `class_hist`（E21，0/32 不一致）。两者都读"本 iter 之前"（`train.py:3001` 在 `apply()` 之前；`iter_record` 在下一 iter 的 `draw()` 之前） |
| `r_aux` 与 `aux` **没有重复加 / 没有漏加到某个消费者** | `adv_by_third`/`g_abs_mean`/`update` 三处都是 `reward(含 r_aux) + λ·q_center`，各加一次；我用 4 行合成 buffer 手算（`probe_eps_and_aux.py` ④）：期望 10.0，update 口径 10.0 |
| `--explore-beta` / `--goal-bias-*` / `--logit-bonus*` 全关时的 **RNG 顺序不变** | 三个控制器都不建（`train.py:2648-2781`），`draw()` 用的是**逐局派生**的 `np.random.default_rng([seed, game_id])`（`train.py:1828`、`train.py:1162`），不碰 worker 的 torch 生成器；动作采样仍是同一次 `torch.multinomial(..., generator=gen)`（`collect.py:792`） |
| 变体 C / A1 的 **逐局偏置表**在 rollout 与 update 完全一致 | 同一个 `game_id − game_id0` 取行函数、`game_ids` 每 iter 从 `it*10000` 连续编号（`train.py:2897/2903`），`seat` 只在 `seat>=0` 时清零（`collect.py:570-574`） |

### ⚠️ 需要重读 / 打折 / 重跑才能引用

| 已发表的说法 | 问题 | 建议 |
|---|---|---|
| **E20 §2 "β=4.0 ⇒ r_aux_std/adv_std = 15.73% ✅ 命中"** | 只在 **iter 0** 成立（R1/Y8）；同一 β 在 E21 的 iter 0 只有 5.00% | 引用时写成"iter 0 的剂量"；正式结论用跨 iter 中位数 |
| **E20 §0.1/§4 "entropy 全系列最高 ⇒ 奖励版在鼓励多样性上生效"** | 与 E16/E19/E14/E15 比不公平（那些臂的熵是**带 +7 logits 偏置**的分布，Y3）。与 **E8b** 比的那半句仍成立 | 只保留 "E20 vs E8b" 那句；或补一个去偏置熵 |
| **E16 "与 E15 的唯一差别是门控"** / "剂量收益真实（136 vs 74）" | E14/E15 跑在 `N_j=draw` 口径（commit `646f464`），E16 起是 `hit`（`150431c`）⇒ 两变量（Y15） | 归因改成"门控 + N_j 口径"，或按同一口径重算两条曲线 |
| **E16/E19 的"门控保证每类 n 够大"** | 只在"该类无偏局不可用"时成立（Y7）；是池子的巧合 | 复用到别的池子前必须改口径 |
| **任何用 `explore_counts.csv` 的 `f_cum`，或从 jsonl `explore_eps` 复算 f 的分析** | E21 已经产出了 250× 偏小的 `f_cum`（R2） | 用 `explore_bonus.csv`（它的 eps 是 `eps_eff`，对的）或直接用 `explore_beta_eps` |
| **E21（在跑）"两阶段 + 满剂量 160 iter ⇒ 能不能内化"** | 剂量中位数 0.39%（R1），β 门控到 32 iter 都没放行 | 收尾后先画 `r_aux_std/adv_std` vs β 再决定怎么读；**不要**直接写成"足剂量也学不会" |
| **`--resume` 出来的任何臂** | 计数/门控/退火全部从 0 重来（Y5） | 只把 resume 的臂当"新的一段训练"，不要当连续排程 |
| **`selftest_logit_bonus.py` 的 `onpolicy` 结论"on-policy 一致（a/b 逐位；c 证明偏置生效；d 只有 1-ulp）"** | c/d 不参与退出码（Y11）；若真实漂移发生在 batch=N（update 形状）上，这个自检看不见 | 以训练循环里的 `ratio@epoch0` 闸门为准（它才是真兜底，且每 iter 都跑） |
| **`docs/goal_bias_annealing_20261123.md` §3.1 "HEAD vs 新代码逐位相同"** | 提交后就是自己比自己（Y14） | 要么写清"该证据的有效期止于提交"，要么做一个冻结参照物（像 `_head_probe_*.py` 那样，但要说明它是哪一版） |

### ❌ 明确**不**成立（本轮审计发现的、需要撤回或改写的说法）

1. "`--explore-beta-gate-min-count` 让 β 保持在满剂量 ⇒ 剂量也保持" —— **假**（R1，E21 实测 0.39% 中位数）。
2. "变体 B 有一层偏置签名校验（λ/scope/one_sided 变了会 raise）" —— **假**（R3，`()` vs `()`）。
3. "`explore_counts.csv` 的 eps 与 f_cum 用的是奖励真正用的 ε" —— **假**（R2③，E21 已错 250×）。
4. "`_e21_smoke_diff.py` 证明 ε 分家逐位不变" —— **现在它是 exit 1**，报的还是纯速度字段（Y12）。
5. "`_goal_anneal_selftest.py explore-beta ④` 验证了老路径与 HEAD 同一函数" —— **恒真表达式**（Y13）。

---

## §7 附：本轮的"未发现问题"清单（也是结论）

按用户指定的审计范围，下面这些**我专门找过但没找到问题**，如实记录：

* **B（门控/退火语义）**：`N_j` 的"上一 iter / 本 iter"错位 —— 没有。两套门控都在本 iter 的采样**之前**读计数
  （`train.py:3001` 在 `explore_counter.apply()`（`:3024`）之前；`goal_ctrl.draw()` 在 `iter_record()`
  （`:3126`）之前），且 `class_hist` 的累积值与两边都对得上（0/120、0/32）。
* **B（`t_open` 锁定 / anchor）**：`t_open` 一旦放行就锁死（`train.py:1781-1782`），`anchor = Σw(t_open)/Σw(0)`
  保证"放行那一 iter 仍是 `p_high`"（`train.py:1540-1553`）；E16/E19 实测 `p_eff` 在 `t_open` 那一 iter
  恰为 0.5000，之后单调不增 —— **没有"开了又关"**。
* **C（update 侧漏加偏置）**：所有会产出 class logits 的地方**都**加了同一份偏置 ——
  rollout（`collect.py:777-791`）、update 的 `critic=none`/`vsep` 两支（`ppo_v3.py:977-984`）、
  update 的共享特征支（`:988-994`）、`epoch0_ratio_dev`（它把 `logit_bonus` 透传给 `update(apply=False)`，
  `train.py:396-399`）。唯一**没加**的是固定探针集 `_probe_rec`（`train.py:346-356`）——
  那是刻意的（探针要测"部署策略"，不该被逐 iter 变的偏置污染），但它没有写进文档，建议补一句。
* **C（三种模式互斥）**：goal-bias 与 logit-bonus/subset 同时 >0 会被 `SystemExit` 拦下
  （`train.py:2785-2788`）；subset 与 λ 同时 >0 也会（`train.py:2725-2727`）。
  ⇒ 不存在"两个偏置叠加但只有一个生效"的静默情况。
* **D（默认关 ⇒ 隐式改变）**：默认关时没有新增 jsonl 键（`train.py:3033-3034`、`:3047`、
  `:1871`、`:1882` 都是"开了才加键"）、没有新增 buffer 列（`RolloutBuffer.COLUMNS` 仍是 11 列）、
  没有新增 RNG 消耗。**唯一**的隐式变化是 `--save-buffer` 的落盘时机（Y4）与 `--resume` 的状态（Y5），
  两者都只在开了对应机制时才相关。
