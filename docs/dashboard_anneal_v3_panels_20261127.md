# 计划：看板跟上"`N_i` 计数制退火"（v3 方案）的改造设计

> 状态：**设计稿（代码未改，等父会话通知"可以改"）**　日期：2026-11-27
> 依据：`docs/plan_ni_bound_annealing_20261127.md`（v3，commit `d176af9`）
> 影响文件（待改）：`code/progress_web/app.js`（面板 / 详情窗）、`code/check_progress_web.py`（**可能不需要动**，见 §6）、
> `code/progress_web/style.css`（若有新样式）
> 本文只回答三件事：**旧键→新键怎么映射**、**四张图怎么画**、**新旧 run 怎么共存**

---

## 1. 机制变了什么（只列影响显示的）

| v3 里被删掉的 | v3 里新增的 |
|---|---|
| 全局 `p_eff`（要不要设目标的标量）| **`P(none)`**（不设目标的概率）+ **每类 `P(i)`**（被抽为目标的概率）|
| 全局 `η_scale`（一个乘子）| **每类 `η_i`**（`η_table_i·[r+(1−r)·exp(−(N_i/Mη)²)]`）|
| `K₁/K₂`、`t_open`、`anchor`、`p_high/p_low` | `Mp`（抽签软阈值）、`Mη`（偏置软阈值）、`c`（none 固定权）|
| `β_end`（β 随时间衰减）| β 取**常数**（唯一衰减在 `f_i` 里）|
| `w_j = 1/(N_j+ε₁)` | `w_i = exp(−(N_i/Mp)²)` |

⇒ 看板侧的核心变化：**把一个"全局标量曲线"换成"一条 `P(none)` + 每类几条线"**，
并且**旧 run 的旧曲线必须继续能看**（它们是 time 模式，有 `p_eff`/`eta_scale`，没有新键）。

---

## 2. 旧键 → 新键 映射表

| 看板现在用的键 | 语义 | v3 里的对应物 | 处置 |
|---|---|---|---|
| `goal_bias_p_eff` | 本 iter 设目标的概率（全局） | **无**（由 `P(none)` 反推：`1−P(none)`） | time 模式继续画；count 模式**隐藏这张图** |
| `goal_bias_eta_scale` | 全局 η 乘子 | **无**（改成每类 `η_i`） | 同上 |
| `goal_bias_eta_eff`（dict，旧：每类的 η 表 × 全局 scale） | 每类可用 η 表 | **`goal_bias_eta_applied`**（每类**实际施加**的 `η_i`） | 详情窗里换键；面板改画新键 |
| `goal_bias_gate_open` / `gate_t_open` / `gate_min_hit`(K₁) | 旧的门控 | **无**（无"起点"概念） | count 模式不显示，或显示为"—" |
| `goal_bias_c` / `c0` / `c_grow` | 旧偏置幅度 | `c` → **`--anneal-none-weight`**（语义完全变了：现在是 none 的固定权） | ⚠️ 同名不同义，**看板里要区分显示**（time 模式仍叫"偏置幅度 c"，count 模式叫"none 权重 c"） |
| `goal_bias_n_draw`（dict） | 每类被抽为目标的累计局数 | 复用（`N_i` 的 `hits_or_draws` 口径要用它） | 不变 |
| `goal_bias_n_hit`（dict） | 每类命中累计次数 | 复用 | 不变 |
| `explore_counts`（24-list，**累计**） | 每类被真正执行的累计次数 `N_i` | **复用**（`N_i` 的唯一真源） | 不变（已在 payload 里） |
| `explore_beta` | 有效 β | **常数**（不再随 t 衰减） | 面板保留（会变成一条横线，正好用来确认"β 没被误改"） |
| `explore_beta_gate_min`(K₂) / `beta_gate_open` | 旧的 β 门控 | 删 | count 模式下不显示 |
| `explore_dose_std_env_pct` / `dose_ratio_agg_pct` | 剂量 | 不变（闭环仍可看） | 不变 |

**新增（本设计需要的键，建议格式见 §6）**：
`goal_bias_p_none`（标量）、`goal_bias_pick_prob`（**dict**：类号→P(i)）、
`goal_bias_eta_applied`（**dict**：类号→η_i）、`anneal_Mp` / `anneal_Mη` / `anneal_none_weight` / `anneal_residual` / `anneal_mode`（标量回显）。

---

## 3. 四张图（面板）设计

原则：**一张图只讲一件事**；键缺失就整块隐藏（复用现有 `hideEmptyPanels()`）；
time 模式与 count 模式**各用一套面板**，靠"有没有那个键"自动选，不写死 if 分支。

| 面板 id | 标题 | series | y 轴 | 缺键时 |
|---|---|---|---|---|
| `goal_time`（原 `goal` 改名） | 目标条件探索 p_eff / η_scale（**time 模式**） | `goal_bias_p_eff`、`goal_bias_eta_scale` | 自动 | `goal_bias_p_eff` 缺失 ⇒ 隐藏（count 模式 run 就是这样） |
| **`goal_count`（新）** | 目标探索 **P(none) / P(i)**（count 模式） | `goal_bias_p_none` + `goal_bias_pick_prob.<cls>`（≤5 类，见 §4） | **固定 0–1** | 无 `goal_bias_p_none` ⇒ 隐藏 |
| **`eta_count`（新）** | 偏置 **η_i**（每类，count 模式） | `goal_bias_eta_applied.<cls>`（同 §4 的 ≤5 类） | 自动 | 无该键 ⇒ 隐藏 |
| **`ni_prog`（新）** | 退火进度 **N_i/Mp**（每类） | `explore_counts[cls] / Mp`（`Mp` 从 `anneal_Mp` 读，缺省 150）+ **一条 `y=1.0` 虚线** | 自动 + 虚线 1.0 | 无 `explore_counts` ⇒ 隐藏 |
| `explore`（已有） | 低频动作奖励 explore（β_eff） | `explore_beta`、`explore_beta_eps_used` | 自动 | 不变 |
| `dose`（已有） | 探索剂量 dose（%，目标带 10–25） | 不变 | 自动 + band | 不变 |

**为什么 `ni_prog` 要单独一张**：v3 的"练够没"就是看 `N_i/Mp` 过 1.0 —— 这条线是**唯一能一眼判断退火进度**的图；
而且它同时适用于 time 模式 run（它们也有 `explore_counts`，只是 `Mp` 不存在 ⇒ 用 `goal_bias_gate_k` 或 `150` 兜底，
图例里注明"time 模式，M 为兜底值"）。可选：若该 run 有 `explore_f_m`/`M1`，再叠一组 `N_i/M1`（奖励侧阈值），
但**先不做**（两个 M 混在一张图容易误读，等有了 count 模式实跑数据再决定）。

`goal_count` 的 y 轴固定 0–1 需要给线性面板加 `yMin/yMax` 支持（现在只有对数面板用这两个字段）—— 小改（3 行）。

---

## 4. 多线怎么画（24 类太多）

**选哪些类**（三个面板共用同一份，保证颜色一一对应）：

```
候选 = ∪ { goal_bias_n_draw 的键 } ∪ { goal_bias_pick_prob 里 P>0 的类 } ∪ { N_i>0 的类 }
排序 = 按 N_i（累计）降序 —— 即"最接近练够"的排前面
选取 = 前 5 个（≤5 条线 + P(none) 一条 = ≤6 条，图例放得下）
再按类号升序重排 → 颜色索引稳定（同一个类在 goal_count / eta_count / ni_prog 里同色）
```

* 选池时**只用最后一次数据**定一次（存在按 run 名的 memo 里），避免新 iter 进来线序乱跳；
  选池结果变了才重算颜色。
* **图例文字用短名**（去掉 `UP_` 前缀：`HEAVY / QUICK / MORTAR / SNIPER / PRODUCER_FAST`），
  hover 时仍然显示"类号 + 全名 + 当前值"。
* **缺值断线**：画 canvas 线的代码已经遇 `null` 就断开（`started=false`），所以
  "某类只在被抽中那几 iter 才有 `η_i`"是可以接受的（线会一段一段），不需要插值。
* 颜色：沿用 `SERIES_COLORS`，按 §4 的重排后索引取色（不再按"series 出现顺序"）。
* 兜底：若 `goal_bias_pick_prob` 一个键都没有但 `goal_bias_p_none` 有（例如实现侧只记标量），
  `goal_count` 就只画 `P(none)` 一条 —— 不隐藏、不报错。

---

## 5. iter 详情窗怎么改

**② 目标条件探索（goal-bias）** 改成"按模式显示"：

```
若 有 goal_bias_p_none（count 模式）：
    标量行：P(none)、c（注：none 权重）、Mp、Mη、r（残留）、mode
    逐类小表（同一份 ≤5 类 + 全部 pool？见 §6 的问题）：类 | N_i | N_i/Mp | w_i | P(i) | η_i | 抽到局数
    其中 w_i = exp(−(N_i/Mp)²) **前端现算**（不多要一个键）
    折线：P(none) 与 ≤5 类的 P(i)（与面板同色）
若 有 goal_bias_p_eff（time 模式）：维持现状（p_eff / η_scale / K₁ / t_open / η_eff）
两者都没有：整块"该 run 无此字段"
```

**⑤ 每类累计释放次数 N** 扩展（count 模式多两列，time 模式保持原样）：

```
现在：[类号 短名 N=累计 +本iter f=当前值]
新增：[N/Mp]（+ 若 w 可算则 [w]）—— 直接看"离 1.0 还有多远"
```

---

## 6. 对实现侧（另一位 agent）的接口请求 —— **极重要，能省掉看板侧一半改动**

**强烈建议这三个新键用「dict（类号→值）」格式**：`build_table` 本来就会把 dict 拍平成 `键.<类号>` 列，
看板侧**零改动**就能读到（已验证：`goal_bias_n_draw.5` 等就是这样出来的）。

| 键 | 建议格式 | 每 iter 记什么 | 不这样做的代价 |
|---|---|---|---|
| `goal_bias_p_none` | float | `c/(c+Σw)` | — |
| `goal_bias_pick_prob` | `dict[int,float]`，**一次记全 pool** | 每个 pool 类的 `P(i)` | 只记被抽中的那个 ⇒ 每类线变成"稀疏采样"，图会断成点 |
| `goal_bias_eta_applied` | `dict[int,float]`，**一次记全 pool** | 每个 pool 类的 `η_i`（不是只记施加的） | 同上（详情窗里也要它） |
| `anneal_Mp` / `anneal_Mη` / `anneal_none_weight` / `anneal_residual` | float | CLI 回显（每 iter 都写一份，方便看是否被误改） | 看板只能写死默认值 150/3.0 |
| `anneal_mode` | str（`"time"` / `"count"`） | 同上 | 看板只能靠"有没有 `p_none`"猜，猜错就显示错 |

**若是 24 长度 list 而不是 dict**：请提前说一声，我需要像 `class_hist` / `explore_counts` 那样
在 `payload_progress` 里再加一个数组通道（约 10 行），否则表格里读不到。

**另一个请求**：`Mp`/`Mη` 若允许中途改（续训换 `--anneal-Mp`），请每 iter 都回显一份 ——
`N_i/Mp` 的归一化要跟着变，否则曲线会在改参数那一点跳变而看不出原因。

---

## 7. 兼容矩阵（验收要覆盖）

| run 类型 | `goal_bias_p_none` | `goal_bias_p_eff` | 期望显示 |
|---|---|---|---|
| 新 count 模式 run（E30 起） | ✅ | ❌ | `goal_count` + `eta_count` + `ni_prog`；`goal_time` 自动隐藏 |
| 旧 time 模式 run（E14…E29） | ❌ | ✅ | `goal_time`（现状）+ `ni_prog`（Mp 用兜底值并在图例注明）；`goal_count`/`eta_count` 隐藏 |
| 完全没开 goal-bias 的 run | ❌ | ❌ | 三张 goal 图都隐藏，`ni_prog` 若没 `explore_counts` 也隐藏 |
| 只有 `explore_counts`（开了奖励没开 goal-bias） | ❌ | ❌ | 只显示 `ni_prog`（+ `explore`/`dose`） |
| 过渡期 run（两套键都有，万一） | ✅ | ✅ | 以 **count 模式优先**（`p_none` 在就按新画），详情窗标题注明"同时有旧键，按 count 模式显示" |

---

## 8. 等通知后的实施清单

```
① 面板：`PANELS` 里把 `goal` 改名 `goal_time`，新增 `goal_count` / `eta_count` / `ni_prog`
   （`hideEmptyPanels()` 已有 ⇒ 缺键自动隐藏；线性面板补 `yMin/yMax`）
② 多线：`pickSeriesClasses()`（§4 的选类 + memo + 稳定排序），三张图共用
③ 详情窗：② 按模式分支（§5），⑤ 加 N/Mp 列
④ 自检（不依赖新代码就能跑一半）：
   · 旧 run（`ppo_v3_e22c_gauss500_k150`、`e3_long`、`e22b`）面板数量/图例与现在**逐项不变**
   · `ni_prog` 用现有 `explore_counts` + 兜底 Mp=150 就能画（先用旧 run 验这张图）
   · 详情窗交互（点行开/点外面关/Esc/点数字隔离）回归
   · 8 桶之和仍 = 100
⑤ 新代码落地后：挑一个 count 模式 run 截图（4 张图 + 详情窗），核对 `ΣP(i)+P(none)=1`、
   `P(none)` 端点（`N=0` ⇒ `c/(c+|pool|)`）、`η_i` 端点（`N=0` ⇒ `η_table_i`）
⑥ 文档：`docs/dashboard_20261121.md` §3.3 改写 + §10 记 v1.12；截图入库
```

## 9. 开放问题（等实现定了再确认）

1. `P(i)` / `η_i` 是**每 iter 全 pool** 还是只在"抽中/施加"那一 iter 有？（决定线是否连续）
2. `anneal_mode` 会不会回显？名字是 `anneal_mode` 还是 `anneal-mode`？（我会两种都试）
3. `c` 在 count 模式下与旧 `goal_bias_c`（偏置幅度）**同名不同义** —— 建议回显成
   `anneal_none_weight` 而**不要**复用 `goal_bias_c`，否则看板/文档里会一直打架。
4. `ni_prog` 要不要也画 `N_i/M1`（奖励侧）？我倾向"先不画"，等有 count 模式实跑数据再定。
