# 统一进度看板（`code/dash.py`）— 用法 / 怎么加来源 / 口径 / 已知限制

**时间**：2026-11-21
**动机**（用户原话）：
> "现在的各种测试、训练的进度日志似乎都很杂乱……PPO 我靠 `code/check_progress.py` 查进度，有些对局我靠 `training_history/progress` 这里的进度日志查进度，能不能搞一个统一的可视化入口？"
> "可以网页搞一个模式/来源选择之类的，只要保证入口都在同一个地方我能找到就行"
> "以及留一下来源的可扩展性的接口"

**一句话**：`python code/dash.py` 一个入口，左栏选来源（总览 / PPO 训练 / 对局批次 / H2H 评估 / 实验日志），
右栏看卡片 + 曲线 + 可排序可翻页的表格 + 底层文件路径；没浏览器就用 `python code/dash.py --list`。
**加一个新来源 = 在 `code/dash/sources/` 里多加一个文件**，主程序一行都不用改。

---

## 1. 用法

```bash
# 网页（默认 http://127.0.0.1:8770/ ，自动开浏览器）
python code/dash.py
python code/dash.py --port 8801 --no-browser        # 换端口 / 不开浏览器
python code/dash.py --refresh 0                     # 关掉页面自动刷新（默认 5s）
python code/dash.py --check                         # 自检：五个来源各跑一遍，打印耗时

# 纯文本总览（SSH / 手机 / 无浏览器环境）
python code/dash.py --list
python code/dash.py --list --source overview        # 只看一个来源
python code/dash.py --list --rows 20                # 每个表最多 20 行（默认 12）
python code/dash.py --list --watch 5                # 原地重绘，Ctrl+C 退出
```

页面 URL 支持 `?s=<来源>`、`?refresh=N`（0=关）、`#s=ladder&p_tag=M31_UCB_VS_FLAT`
这种带参数定位；卡片上"训练中 / 批次中"直接点进去就是那一项的详情页。

HTTP API（全只读）：

| 路径 | 说明 |
|---|---|
| `GET /api/sources` | 来源列表（`name/title/order`）+ 缓存命中率 |
| `GET /api/source?name=overview&p_tag=...` | 单个来源的 payload（cards/tables/series/texts/paths/notes/params） |
| `GET /api/raw?path=<仓库内路径>&n=120` | 看底层文件前 120 行（只允许仓库内文件，最多 256 KB） |
| `GET /api/ping` | 存活 + 缓存统计 |

前端**单页零构建**：JS/CSS 全内联在返回的 HTML 里（在 `code/dash/server.py` 的 `PAGE` 字符串里），
**不引用任何 CDN**，曲线是**内联 SVG 自绘**（折线/柱状），离线环境不会白屏。
只用标准库 `http.server`，没有 flask/streamlit/echarts。

---

## 2. 页面结构

```
┌ 左栏（注册表自动生成）┐┌ 主区 ────────────────────────────────────────────┐
│ 总览        overview ││ 标题 + 自动刷新间隔 + 立即刷新 + 上次刷新耗时       │
│ PPO 训练    ppo_train││ 参数下拉（选 run / 选 TAG / 选文档）               │
│ 对局批次    ladder   ││ 卡片（running=绿 / done=灰 / stale=黄）            │
│ H2H 评估    h2h_eval ││ 曲线（内联 SVG）                                  │
│ 实验日志/文档 docs_log││ 文本块（markdown 原文，可折叠）                    │
└──────────────────────┘│ 表格（点表头排序 / 50 行一页 / 正则筛选）          │
                        │ 原始路径（『看』预览前 120 行、『复制』）           │
                        │ 口径提示（小字，防止以后的人读反）                │
                        └───────────────────────────────────────────────────┘
```

刷新是**只重拉 JSON、不重载页面**（用 `setTimeout` 链，不是 `setInterval`，慢响应不会堆叠）；
排序 / 翻页 / 筛选状态在自动刷新后保留（状态按 `来源#表序号` 存在 `S.tstate` 里）。

---

## 3. 五个首批来源

| 来源 | 卡片 | 表 | 曲线 | 说明 |
|---|---|---|---|---|
| **总览** `overview` | "正在跑 N 训练 + M 批次" + 每个在跑的 run/批次一张卡 | ①正在训练的 run ②正在跑的对局批次（含『数据源』列） ③最近 10 条完成的实验 | — | 一屏看完"现在在跑什么 + 刚跑完什么" |
| **PPO 训练** `ppo_train` | **整块嵌入原版面板**（见下） | 同上（`--list` 里仍然是 run 列表 + 最近 iter） | 同上 | **直接用原来的 PPO 面板**，数据走同一个 `check_progress.stats()` |
| **对局批次** `ladder` | TAG 数 / 每个在跑的批次 / 选中批次的 AI0 胜负与 Δhp / 无效局 | ①最近 40 个 TAG（共 431 个目录，含『数据源』列） ②选中 TAG 的逐局结果（token/座位/胜负/verdict/回合/hp） | 每局 Δhp 柱状 + 每局回合数柱状 | 胜负从逐局 `RESULT` 重算，**不用 status.txt 的 W/L** |
| **H2H 评估** `h2h_eval` | 结果文件数 / 显著赢 / 显著输 / 最近一次 | ①`match_results/*.json` 一行一个（84 条） ②选中文件的 per-seed | 同一对照组下的 A 胜率演变（15 次） | 同时收 `h2h`（镜像 A/B）和 `vs_rule`（打外部 AI）两类 json |
| **实验日志/文档** `docs_log` | 文档数 / experiment_log 条目数 / 待填 result 数 / 最新实验 / 最新文档 | ①experiment_log 条目（993 条，可搜索） ②`docs/*.md`（463 篇，按 mtime） | — | 选中文档在"文本块"里原样渲染 markdown（不解析排版） |

### 3.1 PPO 页 = 原版面板（不重写）

第一版我把 PPO 做成了"12 张单指标小图 + 表"，和原来的
`check_progress_web`（`http://127.0.0.1:8765/?run=...`，canvas 13 图 / 逐 iter 133 指标明细 /
行数·时间窗 / 悬停比对 / 趋势斜率）差得远。现在改成**直接复用原版前端**：

* 服务端多三条路由：`/ppo`（`code/progress_web/index.html`）、`/app.js`、`/style.css`，
  外加原面板自己的 `/api/runs`、`/api/progress`（直接转给 `check_progress_web.payload_*`）；
* `ppo_train` 来源实现了新的可选钩子 `view()`，返回一段 HTML：
  `<iframe class="dashframe" src="/ppo?run=<选中的 run>">`；
  前端发现 `payload.view` 非空就**只渲染这块**（不画通用卡片/表格/曲线），
  `--list` 仍然用 cards/tables/series 输出文本；
* iframe 的 `src` 只在"选了别的 run"时才变，所以看板 5 s 轮询**不会**重载面板；
  面板自己按原版节奏（默认 3 s）刷新；
* 因为两边都走 `check_progress.stats()`，**数字不可能对不上**。

`view()` 是通用钩子：任何来源想要一块自定义视图（canvas / iframe / 特殊布局）都可以用，
不用改主程序。

**数字表里的升级% 已按目标塔型拆成三列**（`升L1%` / `升L2%` / `类13%`，`basic` 是 0 级）——
这是改在原面板本体（`code/progress_web/app.js` + `check_progress_web.build_table`）里的，
所以 `code/dash.py` 的 PPO 页和 `python code/check_progress_web.py`（8765）两边同时生效。
分类维度是**目标塔型**（`<10` = L1，`≥10` = L2），**类 13 是歧义类**（同一类号可能是 L1 的
`basic→Producer` 或 L2 的 `Producer→Producer+`），所以单列、不计入 L1/L2；三者之和 = 原来的 `升级%`。
逐类映射表与依据见 §5.8。`check_progress.py` 的命令行表**没动**（仍显示合并后的升级%）。

**点数字看桶内明细**（v1.6）：数字表里凡是"由多个类聚合出来"的百分比列
（HOLD% / 建% / 拆% / 升L1% / 升L2% / 类13% / 闪% / 其他%）都是**可点的**（虚下划线 + hover 变蓝），
点一下就在数字旁边弹一张小表：**该 iter、该桶里每个类各多少次、占决策多少、占这个桶多少**
（0 次的类显示成灰行）；再点一下 / 点别处 / Esc / 滚动出视野就收起。
这样"想看细节"和"表格别太宽"两边都满足：列数不变，明细按需弹出。
实现是 `check_progress_web.payload_progress` 多带一个 `class_hist`（每 iter 的 24 类原始计数，
和 `rows` 一一对应；**不是** 24 个新列，所以也不会污染"自定义指标"下拉），前端在
`progress_web/app.js` 的 `BUCKETS` / `toggleBucketPop()` 里渲染。

### 3.2 **点整行 ⇒ 该 iter 的详情窗**（v1.7）

数字表里点**行的任意位置**（不是点那几个可点的数字列）⇒ 在弹出的窗口里看这个 iter 的
"金币 / goal-bias / explore / 目标类"四块。**再点同一行 = 收起**；`Esc`、右上 `×`、
**点窗口外面任意地方**（图表区、卡片、侧栏…）也自动关 —— 和"点数字"的小窗一致；
点行内那几个可点的数字列会**先关掉这个窗**、只留桶内明细（两个浮层不叠着看）。
窗口跟着那一行走、可以滚动，宽 560 px。

![iter 详情窗（真实数据：`ppo_v3_e22b_prime_fshare` iter 9）](dashboard_rowdetail_20261126.png)

里面有什么（**能算的都算，算不到就标"该 run 无此字段"**）：

| 区块 | 内容 | 数据来源 |
|---|---|---|
| **① 金币** | `coins_p10 / p50 / p90`、`coins_ge90_pct`、`coins_ge260_pct`（新 run）；有 `coins_hist` 时画直方图（**新 run 6 桶**：<50 / 50-100 / 100-150 / 150-200 / 200-260 / 260+；**老 run 5 桶**：末尾 200+），并标虚线：**⚡闪电门票 90**、**L2 二级塔门票 200**、**连升两级 260**（260 只在 6 桶数据上画） | `train.jsonl` 的 `coins_*`（直方图是新字段，见下） |
| **② 目标条件探索（goal-bias）** | `p_eff`、`η_scale`、`c`、`w_sum`、门控（`gate_open` / `t_open` / `K₁=gate_min_hit` / `gate_min_draw`），`η_eff` 按目标类列出；折线 = **p_eff 与 η_scale 从 iter 0 到当前** | `train.jsonl` 的 `goal_bias_*` + `meta_rows`（`goal_bias_eta_eff`） |
| **③ 低频动作奖励（explore）** | `β_eff`（实际 `explore_beta`）、`f` 模式 / `f_shift` / `scope`、`K₂=explore_beta_gate_min`、门控、`dose_std`（`explore_dose_std_env_pct`）、`dose_ratio`（`explore_dose_ratio_agg_pct`）；**两张折线**：β_eff 一张、剂量一张（剂量那张画 **目标带 [10, 25] 的两条虚线**） | `train.jsonl` 的 `explore_*` |
| **④ 这一 iter 抽到的目标类** | 按**类名**显示局数（例：`none 17 · UP_QUICK 7 · UP_MORTAR 4 · UP_SNIPER 4`），最下一行注明来源与总局数 | 优先 `<run>/goal_bias_games.csv`（按 `iter` 分组数 `goal_name`）→ 退化成 `train.jsonl` 的 `goal_bias_group_cnt` |
| **⑤ 每类累计释放次数 N** | 24 个类各一行：**`N`（累计释放）+ 本 iter 释放 `+n` + 当前 `f`**；`N=0` 的类标色（还没被释放过、`f` 还是满的），脚注写 `N=0` 有几个、`ΣN`、`f` 用的口径 | `train.jsonl` 的 `explore_counts`（**累计**，与 `<run>/explore_counts.csv` 的 `n_cum` 逐位一致）+ `explore_avail_counts`（累计可用）；`f` 用本 run 记的 `explore_f` / `explore_beta_eps` / `explore_f_shift` / `explore_f_m` **现算**（三套公式与 `ppo_v3_train.explore_f()` 同一份） |

![iter 详情窗 ⑤（`ppo_v3_e22c_gauss500_k150` iter 15：`N` 与 `f` 逐类列出，`N=0` 的类标色）](dashboard_rowdetail_counts_20261126.png)

> **`N` 就是"退火要用的那个值"**：explore 的 `f = 1/(max(0,N−K)+ε)`（或 `share` 的 `−N/ΣN`、
> `gauss` 的 `exp(−(N/M)²)`）里那个 `N`，语义是**该类自己被真正执行（选中）的累计次数**（不是全局总和）。
> 同一个数也决定"哪些类还没练够"（`N≤K ⇒ f=1/ε` 满力度）。② 里另外给了按目标类的
> **抽到局数 / 命中次数**（`goal_bias_n_draw` / `goal_bias_n_hit`），goal-bias 的门控 `K₁` 就是拿命中次数比的。
> 实测 `e22c` iter15：`ΣN=274,310`、`N=0` 的类 7 个（类 2/3/4/6/11/14/15），
> 与 `explore_counts.csv` 的 `n_cum` 逐位一致（例：类 1 `N=2,219`、`f=0.952`＝`exp(−(2219/1e4)²)`）。

**⚠️ 退火参数一律"只认 jsonl 里回显的值"，缺了就显示 `—`（v1.14 修的一个错）**：
`f` 要用 `M1`（gauss）/ `ε`（inv）/ `ΣN`（share），`N/Mp` 要用 `Mp` —— 这些**都不许用默认值兜底**。

```
① `explore_f_M1`（新键）→ 兼容旧 `explore_f_m` / `explore_f_M`
② 拿不到 M1 ⇒ 每类的 `f` 显示 `—`，脚注写"该 run 缺 explore_f_M1 ⇒ f 不算
   （不拿默认值兜底：M=1e4 与真值 300 会差几十个数量级）"
③ `anneal_Mp` 拿不到 ⇒ 不显示 `N/Mp`（脚注写"缺 anneal_Mp"），不用 150 兜底
④ `explore_beta_eps`/`explore_eps` 拿不到 ⇒ inv 口径的 `f` 也显示 `—`
```

为什么必须这样：E33 的实际参数是 `--explore-f-M1 300`，但 jsonl 里只有 `explore_f="gauss"`、**没有 M1 的值**
⇒ 旧版用 1e4 兜底 ⇒ 显示 `f(LIGHTNING, N=2784)=0.925`，而真值 `exp(−(2784/300)²)=4e-38 ≈ 0`；
`f(UP_QUICK, N=3819)` 显示 0.864、真值 ≈0。**显示"不知道"远好于显示一个错的数量级。**

![缺 M1 时 ⑤ 的降级（`_e33_constbeta_baseline`：`f=—` + 脚注说明；`N/Mp` 因为 anneal_Mp 有值所以照常显示）](dashboard_f_missing_M1_20261127.png)

实测（喂入 `explore_f_M1=300` 后，同一份代码）：`LIGHTNING N=2,784 → f=4.0e-38`、
`UP_SNIPER N=59 → f=0.962`、`UP_QUICK N=3,819 → f=4.2e-71` —— 与 `exp(−(N/300)²)` 手算一致。

**怎么降级**（实测三个 run）：
* `ppo_v3_e22b_prime_fshare`（goal-bias + explore + CSV 都有）⇒ 四块全出（除①的直方图，老 run 没记）。
* `ppo_v3_e11b_goal_both_sides` ⇒ ②只有 `p_eff`（`η_scale/c/门控/K₁` 显示 `—`，title 写"该 run 无此字段"）、
  ③只有 `β_eff/f/scope`，④正常（CSV 有，且里面有 `CTRL` 这个对照分组）。
* `ppo_v3_e3_long`（早期臂，什么开关都没开）⇒ ①只有分位数、②③④整块写"该 run 无 … 字段"，**不报错**。

![金币直方图（临时 1 iter smoke run，`coins_hist` 已落地；②③④ 因该 run 没开相应开关而整块降级）](dashboard_rowdetail_coins_20261126.png)

> 上图那个 run 是 `_tmp_rowdet_coins`（1 iter × 2 局）—— 只为验 `coins_hist` 端到端，
> 截完图就删了。实测 `coins_hist = [752, 252, 6, 0, 0]`，和 = 1010 = `decisions`。

**为这个窗口加的字段**（都只是"多记/多带"，不改任何现有视图）：
* `ppo_v3_collect`：每局多记 `coins_hist`（5 桶，`np.histogram` 的 count）；`ppo_v3_train` 逐 iter 求和。
* `check_progress_web.payload_progress` 多带五样：`coins_hist`（每 iter 5 桶，老 run 为 `null`）、
  `explore_counts` / `explore_avail`（每 iter 的 24 个**累计**次数，老 run 为 `null`）、
  `goal_games`（CSV 按 iter 的目标类局数，带 `(mtime,size)` 缓存）、
  `meta_rows`（每 iter 的字符串/字典型字段，如 `explore_f="share"`、`goal_bias_eta_eff={...}`——
  这些字段本来就不会被 `build_table` 展平成数值列）。

**和"点数字看桶内明细"不会打架**：可点数字那 8 列的 `click` 会 `stopPropagation()` 并 `return`，
所以点数字只弹桶内明细、**不弹**行详情；点行内其它位置才弹行详情。

### 3.3 **右下角图表里新增两张机制图**（v1.9）

原来右下那排 canvas 图（耗时 / 吞吐 / 策略熵 / PPO 诊断 / 行为构成 / 局长度 / 奖励 / loss / 闸门 / 内存）
后面多挂了 **3 张**机制状态图，和它们一样的操作（hover 看逐 iter、图例显示最新值、跟"行数/时间窗"联动）：

| 面板 | 画什么 | 用到的列 |
|---|---|---|
| **目标条件探索 goal-bias（p_eff / η）** | `p_eff` 与 `η_scale` 随 iter 的退火曲线 | `goal_bias_p_eff`、`goal_bias_eta_scale` |
| **低频动作奖励 explore（β_eff）** | 实际 `β_eff` 与 `ε_used` | `explore_beta`、`explore_beta_eps_used` |
| **探索剂量 dose（%，目标带 10–25）** | `dose_ratio` 与 `dose_std` 两条线 + **目标带 10 / 25 两条虚线**（面板 def 里的 `band: [10,25]`，画完网格后叠上去） | `explore_dose_ratio_agg_pct`、`explore_dose_std_env_pct` |

![右下新增的三张图（`ppo_v3_e22b_prime_fshare`，滚到图表区底部）](dashboard_panels_20261126.png)

想看**退火**长什么样：换个 run 就有 —— `ppo_v3_e14_g099_goal_anneal` 的 goal 面板里
`p_eff 0.5 → 0.047`、`η_scale 1.0 → 0.2` 两条衰减曲线（图例随最新 iter 更新）；同一张图里
dose 面板因为该 run 没有 `explore_dose_*` 列而**自动隐藏**：

![退火示例（`ppo_v3_e14_g099_goal_anneal`）](dashboard_panels_anneal_20261126.png)

**没有这些列的 run 会自动隐藏这几块**（`hideEmptyPanels()`：某张图的列在 `state.IX` 里一个都没有
⇒ 整块 `display:none`），所以早期臂不会多出三个"这些列没有数据"的空框 —— 实测
`ppo_v3_e3_long` 只显示原来那 11 张，`ppo_v3_e22b_prime_fshare` 显示全部 14 张，
`ppo_v3_e14_g099_goal_anneal` 显示 13 张（没有 dose）。`自定义指标` 那块永远留着（它有下拉框）。

### 3.4 **「奖励 / 强度代理」多了一条「低频奖励/局」**（v1.13）

原来那张图只有 `r_sum/局`、`|G|均值`、`伤害/局`、`金币 p50` 四条；现在加第 5 条
**`低频奖励/局`（紫色，= `Σ|r_aux| ÷ 局数`）**，和 `r_sum/局` **同量纲**（都是"每局多少奖励"）⇒ 能直接比大小。

![「奖励 / 强度代理」第 5 条线（`_e32r_reward_aborted`，hover 显示 β_eff / dose_std / Σ|r_aux|）](dashboard_reward_panel_20261127.png)

**为什么是"换算"出来的**：仓库里 **107 个 run 一个都没有 `explore_r_aux_abs_sum` 这个键**
（trainer 只记了 `explore_r_aux_abs_mean` / `explore_over_r` / `explore_r_true_abs_sum`），
所以这条线按优先级算：

```
Σ|r_aux| = explore_r_aux_sum（带符号，若有）
         → explore_r_aux_abs_sum（若有）
         → explore_r_aux_abs_mean × decisions      ← 目前实际走这条
         → explore_over_r × explore_r_true_abs_sum  ← 另一条换算，用来互校
r_aux/局 = Σ|r_aux| / games
```
实测两条换算差 <0.5%（`e32r` iter25 = 315.4 vs 313.7；`e22c` = 691 vs 692）。
量级与 `r_sum/局` 同阶（`e32r`：`r_aux/局` 9.84 vs `r_sum/局` −5.56）⇒ **不需要右轴**。

**缺键的行为**（`series.need` + `seriesOf` 过滤）：没有上述任何 r_aux 键的 run（例 `_e32_noreward_aborted`、
`ppo_v3_e3_long`）⇒ **这条线和它的图例项都不出现**，其余四条照旧；量级若差 3 个数量级才考虑右轴（本例不需要）。

hover 时这张图的 tooltip 额外给：`β_eff`、`dose_std %`、`Σ|r_aux|`、`|r_aux|/决策`（缺键的行不占位）。
实现：panel def 新增两个可选字段 `series[].fn / need` 与 `tipExtra`（`fn` = 派生线，`need` = 至少要有的键）。

真实数据举例（2026-11-21 14:31 时）：

* **总览**：`正在跑 0 训练 + 1 批次`；卡片 `批次 · M35_K2_PINK3 / 0/8（0%）/
  in-flight 8 · ETA 53m48s（约 15:46）· 最后写入 1s 前 · 回合 184/512 · ⚠ az_progress（推断，无 status.txt）`。
* **PPO 训练**：iframe 里就是原面板 —— 选中 `ppo_v3_e3_long`，进度 150/150 100%，决策数 4,615,762，
  ckpt 15 个，局长度 953 决策/局；右侧 13 张 canvas 图（耗时/吞吐/熵/PPO 诊断/行为构成…），
  左下"iter 明细"能看该 iter 的全部 137 个指标；数字表 iter 149 那行：
  `HOLD 46.4 / 建 25.6 / 拆 24.9 / 升L1 0.31 / 升L2 0.00 / 类13 0.27 / 闪 2.52 / 其他 0.03`
  （八项加起来 = 100，见 §5.8）。
* **对局批次**：`M32_PPO_VS_TRUABASE` 16/16，逐局 16 个日志、有效 16、AI0 4W/12L = 25.0%、Δhp −5.12；
  `M35_K2_PINK3` 0/8、in-flight 8、回合 187/512、数据源 `az_progress（推断，无 status.txt）`。
* **H2H 评估**：`m34_e3_iter150.json` A 胜率 75.0%（24W/8L），Wilson [57.9, 86.7]%，Δhp +8.09±2.00，
  配对 10/4/2/0，`pos_a=s1hp`；卡片"显著赢 24 份 / 显著输 16 份"。
* **实验日志**：`m34_E3_long_150iter`（commit `465ae84` dirty 4 files，exit 0，用时 33382s，result 待填）。

### 3.5 **位置 PPO 模式 + 「每 iter 耗时」**（v1.15）

`ppo_position_train.py` 出来的 run（jsonl 里有 `n_position` / `by_class`）会走**另一套**表格与图表
（`check_progress_web` 的 `build_table(kind="position")` + `app.js` 的 `POSITION_TABLE_COLS` / `POSITION_PANELS`）：

| 数字表 | 位置更新/iter、位置%、位置熵、KL、clip、epoch0误差、非法、建塔/降级/闪电（位置样本数） |
| 图表 | 位置更新/iter、**每 iter 耗时**、位置策略熵、位置 PPO 诊断、更新前 logp 对齐误差、主要通道位置样本数、局长度、自定义指标 |

**新增「每 iter 耗时」**（数字表一列 + iter 明细一行 + 一张图）：

```
数字表：iter | 局 | 决策 | **每iter** | 位置更新 | 位置% | …      例：1m52s
明细  ：wall_iter_s = 113.8   （列插在 decisions 后面，不会甩到 120 个 pos.* 列的末尾）
图表  ：「每 iter 耗时 (s)」— 带趋势虚线与斜率（这次跑有个 11m14s 的尖峰 = 续训/停顿）
```

**数据从哪来**（`check_progress_web._iter_wall`，三条优先级，**没有默认值**）：

| 优先级 | 来源 | 适用 | 精度 |
|---|---|---|---|
| ① | `train.jsonl` 的 `wall_iter_s` | 动作类分支的 `ppo_v3_train` 一直记这个 | 精确 |
| ② | **相邻 `iter####.pt` 的 mtime 差值** | 位置分支目前不记耗时（`iter0001.pt`… 每 iter 一个 ckpt） | ±存盘时间（~0.5 s） |
| ③ | 都没有 | 没存 ckpt 的 run | 显示 `—`（不猜） |

表格下方注释会写明这次用的是哪种：`『每iter』= 相邻 ckpt 的 mtime 差值推算（该 run 的 train.jsonl 没记
wall_iter_s），±存盘耗时；第一个 iter 没有前一个 ckpt ⇒ —`。

**顺带的两个小优化**：

1. **异常慢的 iter 高亮**（`td.slow`）：该 iter 耗时 > 当前显示行的**中位数 1.8×** 且差值 > 15 s ⇒ 橙色数字，
   hover 写"比中位数（1m50s）慢 6.1×：可能是重启 / 续训 / 卡住"。这次的位置 run 就抓到 iter 5 = 11m14s（暂停/续训）。
2. **列位置**：`wall_iter_s` 插在 `decisions` / `wall_train_s` 之后，而不是追加到末尾 —— 位置模式的
   `pos.<类>.<字段>` 有 ~120 列，追加到末尾的话在"iter 明细"里要滚很久才看得到。

![位置模式 + 每 iter 耗时（`ppo_position_e3_150iter_20261128`）](dashboard_position_iter_time_20261128.png)

---

### 3.6 **采样阶段实时进度（`live.json`）**（v1.16）

一个 iter 的 rollout 要 1~2 分钟，这期间 `train.jsonl` 还没写、日志也是静的 ⇒ 看板只能干等
（状态卡的"最后写入"会一路走到 2 分钟、看起来像卡住）。现在训练器**每完成一局/一块就覆盖一次**
很小的 `<run>/live.json`，面板顶上多一张卡：

```
本轮 · iter 42 · 采样中
13/32 局 · 41%          ← 进度条
已 1m08s · 剩约 41s · 刚刚更新
```

![采样实时进度卡（`_tmp_live_shot3`，mid-rollout 快照）](dashboard_live_progress_20261129.png)

| 字段 | 含义 |
|---|---|
| `phase` | `rollout`（打局中）/ `assemble`（采样完、组装写入）/ `update`（更新中）/ `idle` |
| `iter` / `done` / `total` | 第几个 iter、已完成几局、本 iter 共几局 |
| `elapsed_s` / `eta_s` | 本轮已用 / 按已完成局数线性外推的剩余（`done=0` 时 `eta=null`） |
| `decisions` | 本轮已采的决策数（顺带给了"每局多少决策"） |

**写方**（`code/my_ai/az_intent/live_progress.py`，只写旁路、异常一律吞掉、原子替换）：

* 动作类：`ResidentPool.collect()` / `collect_prealloc()` 传了 `live_path` 就**一局一个 job**
  （按 workers 切块时所有块几乎同时结束，进度会"卡 0 然后跳满"）；**不传 `live_path` 时切法一字不改**。
  粒度 = 一局（≈40 s），另有 **10 s 心跳**保底。
* 位置模式（`ppo_position_train`）：本来就是"一局一个 job"，所以**每局**都会更新；
  collect 完写 `phase=assemble`、更新阶段写 `phase=update`。
* 训练开始/结束时各删一次 `live.json`（免得上一次的残留被当成"正在跑"，也免得跑完了卡片还挂着）。

**读方**（`check_progress_web.live_progress()`）：`phase=idle` 或文件 mtime 超过 **180 s** 没变
⇒ 当作没有；文件坏了/不存在也当作没有 —— **绝不 500**。
老 run（训练器还没这功能）自然就没有这张卡，其它一切照旧。

> ⚠️ **180 s 这个阈值 + 心跳是 v1.17 修的一个"闪没"问题**：原来阈值 90 s，而"一块打局"可能
> 160 s（64 局 / 8 workers、每局 40 s，按 workers 切块时一块 4 局）⇒ 卡片显示 0/64 之后
> 90 s 就被判过期、**消失**，等下一块完成（≈160 s）又冒出来；刷新也没用。修法三件套：
> ① 阈值 90 → **180 s**；② `Tracker` 加 **10 s 心跳**（只刷新 `elapsed_s`/`ts`，`done` 不变）；
> ③ 开 live 时把块切到**一局一个 job**（进度每 ~40 s 真前进一次，而不是每 160 s）。
> 另外 `phase=idle` 与"训练结束删文件"保证跑完不会残留一张旧卡。

**顺带修的一个真 bug**：`ResidentPool._imap()` 在**单进程兜底**（`workers=1`，典型场景：进程预算被别的
训练占满）时写的是 `iter([fn(j) for j in jobs])` —— 先把所有局跑完再返回 ⇒ 既拿不到实时进度，
也会把"边算边写"的 stream 路径退化成"全算完再写"。改成惰性生成器 `(fn(j) for j in jobs)`。

**验证**（`code/test_match/_live_progress_check.py`，可重复跑，**8 条断言全过**）：
正常返回 / mtime 600 s ⇒ `null` / **100 s 没更新仍显示**（阈值 180 s）/ `phase=idle` ⇒ `null` /
坏 json ⇒ 200 且 `null` / **心跳**：Tracker 活着但 1.6 s 不 advance 时文件 mtime 仍在前进（age<1 s）/
`finish()` 写 `phase=assemble` / 真跑 1 iter×4 局时 `done` 出现 `0 → 1 → 2 → 3 → 4`。

---

### 3.7 **叶子评分 PPO（`ppo_leaf_train.py`，2026-12-14 新版）**（v1.21）

新训练入口 `code/my_ai/az_intent/ppo_leaf_train.py`（计划/结果见 `docs/plan_ppo_leaf_scorer_20261214.md`）：
每个根 → 冻结动作网给合法 Top-2 类 → 展开全部候选落点 → 每个候选一次静默 H16 → 冻结 critic 打底 `b`
+ 可训练修正 `fθ` → 联合概率 `P(类)·P(位置|类)` 采样。`train.jsonl` 的字段和动作类/位置模式完全不同
（没有 `class_hist`，没有 `wall_rollout_s`），所以看板**加了一种 `kind = "leaf"`**：

| | |
|---|---|
| 判定 | `"leaves" in last and "class_entropy" in last` ⇒ `leaf`（`build_table` / `payload_progress` / `_common.ppo_runs` 三处同一口径） |
| 数字表 | **v1.27 起：`iter 采样 更新 决策 决策/局 可训练 改动作% 跨类% |f|均值 HOLD% 建% 拆% 升级% 闪% 其他%`**（15 列；**删了 `局` 列** —— 一直是 64 局没信息量，局数仍在 iter 详情窗）；v1.25 时还带 `局` 列；v1.24 曾把时间列放最左，用户随后改回 iter 打头；去掉 候选叶/叶根/胜率%/血差/熵/KL/clip%；加 6 列**动作类占比**（来源见下）。旧序（v1.21–1.23）：`iter 局 决策 决策/局 可训练 候选叶 叶/根 胜率% 血差 改动作% 跨类% |f|均值 熵 KL clip% 采样 更新` |
| 卡片 | 进度 · **训练胜率**（wins/games，含采样温度）· **候选叶/根**（均值/p95/max）· ETA · 状态（可训练/回退）· ckpt（**v1.23 删了「决策数」「贪心改动作」两张卡** —— 用户要求；信息仍在数字表/图里） |
| 图（16 张 + 自定义，**v1.22 加「局长度 (决策/局)」**） | 耗时（总/rollout/update）、候选叶（均值/p95/max）、决策数、候选叶总数、**局长度 = `calc.decisions_per_game`**、联合熵（总/类/位置）、PPO 诊断、采样损失（nll/类内 gap）、贪心改动作（改动作/跨类/二类采样）、修正幅度（\|f\|/grad）、饱和与类差>6、训练胜率、平均血差、行为构成（`actions` 换算，log 轴）、原始优势（seat0/1 均值）、内存（CUDA/叶棋盘） |
| iter 明细 | 全部 105 列（含 `timing.*` 6 个阶段、`actions.*`、`pairs.*`、`class_changes.*`）都在右侧「iter 明细」的筛选框里 |
| **点数字 → 桶内明细**（v1.26） | 叶子模式的 `HOLD% / 建% / 拆% / 升级% / 闪% / 其他%` 数字也能点：弹出 类 / 名称 / 次数 / 占决策 / 占桶 的小表 —— 数据来自 `actions.<cls>`（叶子）或 `class_hist`（动作类），由 `bucketCounts(i)` 取。`升级` 桶 = 类 1..15 合并 |
| **点行 → iter 详情窗**（v1.26） | 叶子模式自己的详情窗（`leafRowDetailHtml`）：① 本 iter 概览（决策/可训练/候选叶/叶根/胜率/血差/回退）② **24 类动作分布表**（次数 + 占决策%，按次数降序）③ 修正网/训练（改动作%、跨类%、二类采样%、饱和、\|f\|、grad、熵、KL、clip、loss…）④ 耗时分解 `timing.*`（占 `total_s` 的比例 + `decision_s` + 墙钟）⑤ 训练对局（wins/games、血差、seat0/1 原始优势）⑥ 贪心换类 top `class_changes.*` |

**派生列（`check_progress_web._leaf_pcts`）**：
`calc.win_rate_pct = 100·wins/games`、`calc.trainable_pct = 100·active/decisions`、
`calc.leaves_per_active = leaves/active`，以及从 `actions.{cls}` 计数换算的行为占比
`calc.hold_pct`（类 23）/ `calc.build_pct`（0）/ `calc.downgrade_pct`（16）/ `calc.lightning_pct`（17）/
`calc.upgrade_pct`（1..15）/ `calc.other_pct`（18..22）—— 六项合计 = 100%（实测 iter19：42.1+28.1+26.9+2.5+0.34+0.04）。

**几个口径上的坑（都已在注释里写明）**：
* `active` = 参与更新的决策 = `decisions` − 强制步（只剩一个候选 / 所有叶都终局）⇒ 可训练占比 ~96%；
* `greedy_action_change` / `greedy_class_change` / `second_class_rate` / `saturated_frac` / `gap_over6`
  是 **0..1 的小数**（画图 `s: 100`、表格 `asPct`）；
* `decisions` = 训练方**全部**决策（含强制步），`leaves` = 全部候选叶总数 ⇒ 「叶/根」= `leaves/active`；
* `wins` 是**训练对局**（有采样温度）的胜场，不是贪心评测胜率；图标题/卡片里都写了；
* 类专有的 `calc.*_pct`（来自 `class_hist`）在 leaf 模式**不算、不显示**（缺失时会变成一堆 0 的假数据）⇒
  `hist24` 对 `kind != "class"` 一律 `None`，桶内明细（点数字）只对 class 模式启用；
* **行详情窗**（① 金币 ② goal-bias ③ explore ④ 目标类 ⑤ 每类 N）是动作类专用 ⇒ leaf 点行不弹（同 position），
  它的 per-iter 全量指标在右侧「iter 明细」里；
* 它写了 `live.json`（`live_progress.Tracker`，每局 advance）⇒ 实时进度卡天然可用；`wall_iter_s` 自己记了 ⇒ 每iter 列精确。

**看板来源（`code/dash/sources/ppo_train.py` + `_common.py`）**：run 列表的类型列显示「叶子」；
选中 run 的卡片走 leaf 分支（叶/根 · 改动作% · 胜/局 · 血差）；`_leaf_tables` 给两张表 ——
「逐 iter 指标」20 列 + 「最新 iter 的采样耗时分解」（`timing.*` 秒与占比）；
`series()` 给 14 条曲线；`view()` 对 leaf 走 iframe（面板已支持 leaf）；
`_common._leaf_run_stats()` 用 `wall_iter_s` 算速度/ETA（`cp.stats()` 对它算出来速度是 0）。

![叶子评分 PPO 面板（`ppo_leaf_top2_h16_20x64_20261214`，20 iter 已跑完）](dashboard_leaf_mode_20261214.png)

叶子模式的两种"点一下"（v1.26）：

- 点 `其他%` 的数字 → 桶内明细（`actions.<cls>` 被选次数）：

![叶子模式点数字 → 其他 桶内明细](dashboard_leaf_bucketpop_20261215.png)

- 点一行 → 叶子模式的 iter 详情窗（概览 / 24 类动作分布表 / 修正网 · 训练 / 耗时分解 / 训练对局 / 贪心换类 top）：

![叶子模式点行 → iter 详情窗](dashboard_leaf_detail_20261215.png)


**回归**：class run 仍 `kind=class`（48 个 `.bk` 单元格、行详情窗正常弹）；position run 仍 `kind=position`；
leaf run 点行 `det=null`、`bk=0`；`dash.py --check` 五来源全过（ppo_train: 3 表、14 条 series）。

### 3.8 **对局批次：点批次行 → 批次详情页 `/ladder?tag=<TAG>`（v1.29 独立页面版）**

> **v1.30 更新（2026-12-17）**：`status.txt` 与 `az_progress_seed*.txt` **不再直接显示原文**，改成解析后的表格 —— status：kv 一行表（tag/total/done/W/L/无效/在跑/未开始）+ now/elapsed/ETA/in-flight 回合 + 「最近完成」表（局/结果/hp/回合）；逐局：`回合 | HP0 | HP1 | G0 | G1 | P0 操作 | P1 操作` 表 + terminal 一行。原文都还在 `<details>` 折叠里。解析在 `_common.parse_status_detail` / `parse_az_progress`（见 §10 v1.30）；下面的截图已换成表格版。
> **v1.32（2026-12-17）**：右上角补了 **「对局分析」**（当前选中那一局，从它的 az_progress 逐回合行统计，**P0 / P1 两个座位分开**）：① 本局概览 chips（回合/终局 winner/hp/AI0 座位/HP 差/末 HP/操作总数）② 两方概览表 ③ 动作分布表（动作 | P0 次数 | P0 占比 | P1 次数 | P1 占比 + 合计）。PPO 的 `可训练/局/决策局/候选叶/叶根/p95` 这些对局没有的概念**没有加**。见 §10 v1.32。

> **v1.29 改版（2026-12-17）**：v1.28 的「浮层」改成了**独立页面**。用户："能不能把这个做成一个单独的页面，
> 可以从主页跳转过去，而不是弹出一个窗口？以及在那个页面能不能加一个 ppo 那样切换的下拉框"。
>
> * 新路由 **`GET /ladder?tag=<TAG>`** → `code/dash/ladder_page.py`（模板 + 内联 CSS/JS，返回整页 HTML）。
>   页面 JS 仍调同一个 `/api/ladder_detail?tag=..[&token=..]`。
> * 主页「对局批次」的批次表：行点击从 `openLadderDetail()`（浮层）改成
>   **`gotoLadderDetail(tag)` → `location.href = "/ladder?tag=<TAG>"`**（同标签页跳转）；`PAGE` 里的
>   `#ldet` 浮层的 CSS/JS 已删。
> * 页面顶部：`← 返回看板`（`/#?s=ladder&p_tag=<TAG>`）· 标题 · **批次下拉框**（和主页「选批次 TAG」同一份 options：
>   `tag · done/total · age`，67 个；选别的 → `location.href=/ladder?tag=…`）· 「刷新」· 「自动刷新 5s」勾选框 · 「已更新 hh:mm:ss」。
>   tag 不在最近 40 个里也认（补成第一个 option）。
> * 正文同 v1.28 浮层：chips · `status.txt` 原文 · 左列逐局 `az_progress_seed*.txt`（终局/进行中 · 回合 · HP · 行数）→ 点一局右栏逐回合全文。
>   自动刷新：每 5 s 重取 detail + 当前选中局的日志（列表保持选中与滚动位置；日志**只在原来贴着底部时**才跟着滚到最新）。
> * 实测：主页点首行 → URL 变 `/ladder?tag=c099_runnerup_7_22_20261217`，chips `status done 26 / total 32 · 进度文件 32 局（已终局 26 · 进行中 6）· elapsed 1h04m · ETA 14m48s`，
>   左列 32 局、默认选 mtime 最新（20r，307 行 25.7 KB）；下拉切到 `c098_runnerup_7_22_20261217` → URL 变、chips 变（32/32 已完成）、
>   「← 返回看板」的 href 跟着变；`dash.py --check` 五来源通过。
>
> ![对局批次详情页 /ladder?tag=c099_runnerup_7_22_20261217（顶部有批次下拉框）](dashboard_ladder_page_20261217.png)
>
> 下面是 v1.28 的原始记录（浮层版，保留作历史）。

### 3.8.1 **v1.28：对局批次「点批次行 → 批次详情」（status.txt + 每局进度日志）**

用户："对局批次能不能加一个功能，类似 ppo 那样能点进去看每个批次的详细信息？类似第一张图在 ide 里那样
能看每局的进度日志，以及 status.txt 的总进度情况？"

**保持 ladder 页（卡片 / 两张图 / 两张表）不动**，只加一个浮层：

* `Table` 新增可选字段 **`detail`**（`base.py`；`to_dict` 带出去）——ladder 的「批次 TAG」表填 `detail="ladder"`；
  前端 `renderTables`：有 `detail==="ladder"` 的行加 `class="rowlink" data-ltag="<TAG>"`，**点一行 → `openLadderDetail(tag)`**。
  别的来源的表格没有这个字段 ⇒ 行为不变。
* 新 API **`GET /api/ladder_detail?tag=<TAG>`**（`server.py` 一个分支 → `_common.ladder_detail(tag, token=None)`）：
  * `status`: `status.txt` 的**原文** + `parse_status` 结果（total/done/elapsed_s/eta_s/recent…；没有 status.txt ⇒ `exists=false`）；
  * `games`: `az_progress_seed*.txt` 的**清单**（一局一条：token / 行数 / 大小 / mtime / 是否终局 / round / rounds / hp /
    winner / 最后一行）。**不在这里带正文**（26 个文件 ~900 KB 太大）；
  * 加 `&token=<tok>` ⇒ 再带 `log.text` = 那一局 `az_progress_seed*.txt` 的**逐回合全文**（≤1 MB 保护）。
  * 新 `_common.progress_dir_for_tag(tag)`：TAG → `training_history/progress/<dir>`（先按 status.txt 的 tag 找，
    再退回目录名以 `<tag>_` 开头的最新一个）。
* 浮层 `#ldet`（`server.py` 的 PAGE 里，CSS + JS 都在内联页面中）：
  * 头：`批次详情 · <tag>` + 「刷新」+「关闭（Esc）」；Esc / 点背景也关；
  * 概览 chips：`status done/total` · 进度文件 N 局（已终局 k · 进行中 m）· elapsed · ETA · status W/L（仅对照）；
  * **`status.txt` 原文**（`<pre>`）；
  * **逐局进度日志**：左列每局一行（token + 终局/进行中 + 回合或 winner + HP + 行数），
    点一局 → 右栏 `<pre>` 显示它的逐回合记录（默认选 mtime 最新的一局并滚到最新回合）。
* 顺带修了 **token 对不上的 bug**：`ladder._games_table` 里 `prog[...] = Path(...)` 原来用
  `name[len("az_progress_seed"):-len(".txt")]` 当 key（得到 `10_<tag>`），而 `ladder_games()` 的 token 是 `10`
  ⇒ `tok in prog` 永远 False：in-flight 局读不到回合/HP，表尾还会多出一堆 token 带 `_<tag>` 尾巴的
  `az_progress（无 log）` 假行。现在统一用 **`_common._az_token(name, tag)`**（去 `az_progress_seed` 前缀 /
  `.txt` 后缀 / `_<tag>` 尾巴；镜像批保留 `8755100_p0` 这种形式）。
  实测 `c099_runnerup_7_22_20261217`：逐局结果表 **52 行 → 26 行**，进行中的 8 局都有了 回合/HP（如 `19r · 第 143 回合 · HP 31,47`）。

**实测**（`c099_runnerup_7_22_20261217`）：
* `/api/ladder_detail?tag=…` → `n_games=26 · n_terminal=18 · n_inflight=8`，`status.text` 361 字；
* 点批次表第一行 → 浮层出现：chips `status done 18 / total 32 · 进度文件 26 局 · elapsed 46m54s · ETA 36m30s`，
  status 原文（tag/now/elapsed/eta/inflight/最近完成…）在；
* 左列 26 局，默认选 mtime 最新的（`19`，356 行 28.8 KB）；点 `19r` → 右栏 154 行逐回合文本（最后一行是当前回合）；
* 点背景 / Esc 都能关；`node --check` 不适用（JS 在 Python 字符串里），但 `dash.py --check` 五来源全过。

![对局批次详情浮层（点批次行）：status.txt 原文 + 每局进度日志](dashboard_ladder_detail_20261217.png)

---

## 4. 怎么加一个新来源（10 行）

**新建 `code/dash/sources/my_thing.py`，就完了**——`sources/__init__.py` 用
`pkgutil.iter_modules` 自动发现，`registry.py` 自动登记，侧栏自动多一项。主程序 `dash.py` /
`server.py` / `registry.py` 一行都不用改。

```python
# code/dash/sources/my_thing.py
from .base import BaseSource, Card, Table, register

@register                      # ← 就这一行让它出现在侧栏
class MyThing(BaseSource):
    name = "my_thing"          # URL slug：/api/source?name=my_thing
    title = "我的新来源"        # 侧栏显示名
    order = 60                 # 侧栏排序（小的在前）

    def cards(self) -> list[Card]:
        return [Card("标题", "值", "小字副标题", state="running")]   # running/done/stale

    def tables(self) -> list[Table]:
        return [Table(["列A", "列B"], [["a", 1], ["b", 2]], title="我的表", note="小字说明")]

    def raw_paths(self) -> list[str]:
        return ["some/path/to/log"]
```

需要更多能力时**覆盖这几个可选钩子**（都有默认实现，不写也不会报错）：

| 钩子 | 作用 |
|---|---|
| `series()` | 返回 `list[Series]`，前端画 SVG 折线（`kind="line"`）或柱状（`kind="bar"`） |
| `params()` | 返回 `list[Param]`，前端渲染成下拉框；用户选了之后主程序会 `?p_tag=xxx` 传回来，覆盖 `configure()` 后从 `self.p["tag"]` 读 |
| `notes()` | 页面底部的口径小字（**读数据的正确姿势写在这**） |
| `texts()` | 返回 `list[Text]`，原样渲染成 `<pre>`（markdown 原文用） |
| `view()` | 返回一段 HTML ⇒ 页面上**只**渲染这块（自定义面板：iframe / canvas / 特殊布局都行）。PPO 就是这么把原版面板塞进来的 |

数据结构定义在 `code/dash/sources/base.py`（`Card / Table / Series / Text / Param / Source 协议 / register`），
里面写清了每个字段的含义。文件名的开头如果是 `_`（例如 `_common.py`），**不会被当成来源**——那是给公共代码用的。

> 已实测：临时加一个 `sources/dummy.py`（10 行），`--list` 立刻从 5 个来源变 6 个；删掉又回到 5 个。
> 注意：**新增/删除来源文件后要重启 `code/dash.py`**（模块只在启动时 import 一次）。

---

## 5. 口径（踩过坑的地方，页面上每个来源底部也写了）

1. **胜负不要读 `status.txt` 的 `W=/L=`。** 自对弈（我方 vs 我方）批次里它按"座位名"统计，
   对"我方 AI0"的胜负不一定成立 —— 历史上把 **62.5% 报成 25%** 就是这类错。
   正确规则：`ai0_label = p1_label if token.endswith("r") else p0_label`，`AI0 赢 ⇔ winner == ai0_label`。
   *本仓库真实例子*：`M31_UCB_VS_FLAT` 的 `status.txt` 写 `W=4 L=12`（=25%），
   但 16 个逐局 `RESULT` 按上面规则重算是 **AI0 10W/6L = 62.5%**。看板显示 62.5%，
   同时把 status 的 `4/12` 放在"status_W/L（不可信）"列里对照。
2. **只有 `verdict=engine` 才算有效局。** `hp_tiebreak / draw / timeout / aborted / illegal_strict`
   单列（`无效` 列 + 卡片），不混进胜率。统计这批数据时 `verdict` 的分布是
   `engine 2322 / hp_tiebreak 41 / aborted 32 / timeout 23 / illegal_strict 2`。
3. **`base_hp` 是 `(P0, P1)` 顺序**，不是"(我方, 敌方)"。表里额外给了 `AI0 HP / 对手 HP / AI0-对手`
   三列，并按座位换算，免得看反。
4. **A / B 方向**：镜像 A/B 里 **A = 被测试/挑战臂，B = 现役/对照臂** ⇒ `a_winrate > 50%` 或
   `dhp_mean(A−B) > 0` 表示挑战臂更好。`dhp_se` 是标准误（不是 95% 区间），要区间看 `wilson`。
5. **"正在跑"的三档判定**（`_common.RUNNING_FAST_S / RUNNING_WINDOW_S`）：

   | 距最后一次写入 | 状态 | 卡片颜色 |
   |---|---|---|
   | ≤ 2 分钟 | **运行中** | 绿 |
   | 2 ~ 10 分钟 | **可能卡住**（仍算在跑，但提醒你去看一眼） | 黄 |
   | > 10 分钟 | 空闲（`stale`，但照样显示"最后写入 xx 前"） | 灰 |

   **"最后写入"取三处的最新 mtime**：`progress/<TAG>/status.txt`、同目录里的
   `az_progress_seed*.txt`、以及 `match_results/ladder_logs/<TAG>/*.log`，并且这条走 **TTL=1 s**
   的目录缓存（别的聚合可以慢几秒，这个数必须跟眼前文件系统对得上）。
   训练侧看 `train.jsonl` 的 mtime。
6. **没有 `status.txt` 的批次**（例：`M35_K2_PINK3`，那批从头到尾只写 `az_progress_seed*.txt`）
   走**推断**路径（`_common.az_summary`）：

   | 字段 | 怎么来 |
   |---|---|
   | `total` | 优先 `match_results/ladder_logs/<TAG>/_run.log` 里的 `tokens=[...]`；没有就退化成"目录里出现过的 az_progress 文件数"（UI 标 `tokens 来自 文件数`） |
   | `done` | 最后一行是 `terminal winner=N hp=[..] rounds=..` 的局数 |
   | `in-flight` | 有 `round=` 但没有 terminal 的局数 |
   | 当前回合 | 每个进行中文件末行的 `round=(\d+)`；`round_target` 从日志表头的 `[bridge] max_rounds=512` 读 |
   | `ETA` | 有已完成局 ⇒ 已完成局平均墙钟（mtime − 创建时间 ctime）× 剩余波次 / 并行数；一局都没完成 ⇒ **每回合墙钟 × (max_rounds − 当前最大 round)** |
   | 批次已停（>10 分钟无写入）时 | 推断出来的 ETA 不显示（一个 20 小时没动的批次谈 ETA 是误导） |

   这类批次的表格里有 **『数据源』列**：`status.txt` = 真读数；
   `az_progress（推断，无 status.txt）` = 推断值，卡片上还会带 `⚠` 前缀。
   **别把推断值当成 status.txt 的读数。**
7. **PPO 的 iter/ETA 与 `check_progress.py` 是同一套算法**（直接 import 它的 `stats()`），
   所以网页（原版面板）、`--list`、命令行三处数字一致。总 iter 数在跑完前来自
   `training_history/runs/*/cmd.txt` 的 `--iters`。
8. **升级% 拆成"升L1% / 升L2% / 类13%"三列**（`basic` = 0 级）。分类维度是**目标塔型**：

   | 类号 | 目标塔型（`decoder.CHANNEL_TO_TOWER_TYPE`） | 目标塔型等级 | 归属 |
   |---|---|---:|---|
   | 0 | BASIC（建塔） | 0 | — |
   | **1 / 5 / 9** | **HEAVY / QUICK / MORTAR** | 1（< 10） | **升L1%** |
   | 2 / 3 / 4 / 6 / 7 / 8 / 10 / 11 / 12 / 14 / 15 | HEAVY+/ICE/BEWITCH · QUICK+/DOUBLE/SNIPER · MORTAR+/PULSE/MISSILE · SIEGE/MEDIC | 2（≥ 10） | **升L2%** |
   | **13** | PRODUCER_FAST(41) **或** PRODUCER(4)（同一个类！） | 2 **或** 1 | **类13%（歧义，不计入 L1/L2）** |
   | 16 | 降级 | — | — |
   | 17 | 闪电 | — | — |
   | **18 / 19 / 20 / 21 / 22** | EMP / 偏转 / 急避 / 基地产速 / 基地产蚁 | — | **其他%** |
   | 23 | HOLD | — | — |

   等级依据是**引擎自己的定义**（不是我们猜的）：
   `Ant-Game/README.md` 塔表（`4 | Producer | 上级防御塔 = 0`）+ `SDK/utils/constants.py: TOWER_UPGRADE_TREE`
   （`BASIC → (HEAVY, QUICK, MORTAR, PRODUCER)`）+ `SDK/backend/model.py: Tower.level`
   （`BASIC→0；tower_type.value < 10 → 1；否则 2`，`PRODUCER=4` ⇒ 一级、`PRODUCER_FAST=41` ⇒ 二级）。

   ⚠️ **`PRODUCER` 是一级塔，但它在 24 类空间里没有自己的通道**：`CHANNEL_TO_TOWER_TYPE`
   的 1..15 只覆盖了 15 个升级目标，而升级跳转其实有 **16 个**（BASIC 的 4 个孩子 + 四个一级塔各自的
   3 个孩子）⇒ 漏的是 `BASIC→PRODUCER`。`ppo_v3_pos.tower_type_to_class()` 用
   `m.setdefault(PRODUCER, 13)` 把它并进类 13，所以 **类 13 既是 `basic→Producer`（L1，60 金）
   又是 `Producer→Producer+`（L2，200 金）**，光看 `class_hist` 分不开 ⇒ 只能**单列成"歧义"**。
   （14/15 只能从 Producer 升上去，是纯 L2。）
   这个"少一个槽"的来龙去脉见 §11，**它是个真 bug（能力没丢，语义丢了）**。

   **公式**（`ch` = `class_hist`，`d` = `decisions`）：
   `升L1% = (ch[1]+ch[5]+ch[9])/d`、`升L2% = (ch[2,3,4,6,7,8,10,11,12,14,15] 之和)/d`、
   `类13% = ch[13]/d`，**三者之和恰好等于** `升级% = sum(ch[1:16])/d`
   （实测 `ppo_v3_e3_long` iter149：0.3088 + 0.0000 + 0.2727 = 0.5814 = 升级%；
   `e6a` iter14：2.0855 + 0 + 1.1395 = 3.2250）。口径的**唯一实现**在
   `code/check_progress_web.py: UPGRADE1_CLASSES / UPGRADE2_CLASSES / AMBIG_CLASSES / _class_pcts()`，
   看板、`--list`、原面板都复用它。

   **其他动作% = `ch[18..22]` / `d`**（EMP 18 / 偏转 19 / 急避 20 / 基地产速 21 / 基地产蚁 22）
   —— 就是上面没单列的那 5 个类。于是这一排百分比**不重不漏地铺满 24 类**：

   ```
   HOLD% + 建%(0) + 拆%(16) + 升L1% + 升L2% + 类13%(13) + 闪%(17) + 其他%(18..22) == 100%
   ```

   实测 `e3_long` iter149：46.433 + 25.563 + 24.870 + 0.309 + 0.000 + 0.273 + 2.523 + 0.030
   = **100.000**（其他 = `ch[18..22] = [0,4,5,0,0]` = 9/30442 = 0.030%，即 4 次偏转 + 5 次急避）；
   `e6a` iter79：68.138 + 14.770 + 14.001 + 0.160 + 0 + 0.148 + 2.671 + 0.113 = **100.000**。
   这条恒等式可以当"列没算错"的体检：以后任何人加列/改列，先看这八项加起来是不是 100%。

   **要看桶里每个类各多少**：数字表里这些列都是**可点的**（虚下划线），点一下弹出该 iter 的逐类明细
   （类号 / 名称 / 次数 / 占决策% / 占桶%），不用加列 —— 见 §3.1 的"点数字看桶内明细"。
   实测 e3_long iter149 点 `升L1%`：`UP_HEAVY 27（28.7%）/ UP_QUICK 44（46.8%）/ UP_MORTAR 23（24.5%）`，
   合计 94 次 = 0.309%；点 `其他%`：`DEFLECTOR 4 / EVASION 5`，合计 9 次 = 0.030%。

   ### 8.1 **两个数据源的口径不一样，别混**（这次的坑就在这）

   | 数据源 | 手上有什么 | 能拆到什么程度 |
   |---|---|---|
   | **训练侧 `train.jsonl: class_hist`** | 只有**类号**（0..23） | 类 13 天然歧义 ⇒ 只能 `L1 / L2 / 类13(歧义)` 三列 |
   | **对局日志的 op**（`ladder_logs/*.log`、`RESULT` 前的 `[round N] ... -> [Operation(...)]`） | `UPGRADE_TOWER(tower_id, **child_type**)` 里的 `child_type` | **直接可判等级**（`<10`=L1、`≥10`=L2）⇒ 对局统计**不需要混合列**，给干净的 `升L1/升L2` 两列即可 |
   | **新训练 run（2026-11-21 起）** | `upg_trans_hist`（`(父塔型, 子塔型)` 直方图）+ `upg_l1/upg_l2/upg_producer_root` | **精确拆开**，混合列可以退休（§11 的 B） |

---

## 6. 性能（430 个 progress 目录 / 2600+ 逐局日志 / 463 篇文档）

* **所有文件读取按 `(path, mtime, size)` 缓存**（`code/dash/cache.py` 的 `cached()`）：
  文件没变就直接用上次的解析结果。
* **目录列表按 TTL 缓存**（`dir_entries/list_files`，默认 3~10 s），用 `os.scandir` 一次拿到
  类型/mtime/size —— 不用对每个条目再 `stat`（`match_results/` 顶层有几千个条目，
  逐个 `Path.is_file()` 能吃掉 100 ms）。**唯独"最后写入"走 TTL=1 s**（要跟眼前文件系统对齐）。
* **`training_history/progress/` 的 431 个目录只 stat 最近改动的 40 个**（按目录 mtime 排序，
  `_common.status_index(limit)`），其余折叠不读；表格里还写了一句"其余历史目录折叠"。
* **逐局日志只读尾巴**（`tail_bytes(..., 64KB)` 里找 `RESULT` 行），`az_progress` 只读最后 4 KB
  （为了拿 `terminal` 行放宽到 8 KB），日志表头只读 4 KB 找 `max_rounds`。
* **聚合结果 memo**（3~5 s TTL）：`h2h_records / ppo_runs / doc_pages / experiment_entries`，
  因为一个 payload 里 cards/tables/series 会各要一次。
* **后台线程每 5 s 预热**"正在跑"的部分（总览 + 卡片），让 HTTP 走缓存。
* **PPO 页是 iframe**：看板轮询时 `?light=1` 只要 view（**4 KB**，不再是 50 KB），
  且 `view` 不变就不重建 DOM ⇒ iframe 不会每 5 s 重载。

实测（`curl -w "%{time_total} %{size_download}"`，缓存热了以后，2026-11-21 14:52）：

```
overview   0.016 s   8.3 KB      ppo_train(light)  0.003 s   4.2 KB
ladder     0.021 s  17.4 KB      h2h_eval          0.004 s  34.7 KB
docs_log   0.011 s 581.5 KB      ← 最大的一页（60k 字符文档原文 + 1456 行表格）
```

冷启动（进程刚起来第一次）会慢一些：`overview` ~0.3 s（要解析 84 个 json）、
`docs_log` ~0.3 s（要读 463 篇文档的首个标题，只读前 4 KB），之后就走缓存。

内存占用：约 770~1600 个缓存条目（每个是解析后的 dict/str），量级几 MB，跟训练抢不了内存。

---

## 7. 已知限制

* **没有"写入/清理"能力**：看板完全只读，不会去动 `training_history/`、`match_results/`。
* **进不去的边界**：`/api/raw` 只允许仓库内文件（越界会被拒：`{"ok":false,"error":"只允许读仓库内的文件"}`），
  且最多返回前 120 行 / 256 KB。
* **history 折叠**：progress 只展示最近 40 个 TAG；要看更早的目录请直接 `python code/dash.py --list`
  不行就去看文件（`training_history/progress/<TAG>/status.txt`）。`--rows` 只影响 `--list`。
* **没有 `status.txt` 的批次走推断**（`M35_K2_PINK3`）：`done/total/in-flight/ETA/回合` 都是
  从 `az_progress_seed*.txt` 反推的，**不是启动脚本写的数**；表格『数据源』列和卡片上的 `⚠`
  就是为了提醒这点。`total` 没有 `_run.log` 的 `tokens=[...]` 时只能按"已启动的局数"算，
  后面才启动的局会让分母变大（进度会"倒退"一下）。
* **推断的 ETA 是投影**：用"每回合墙钟 × 剩余回合"或"已完成局平均墙钟 × 剩余波次 / 并行数"，
  受局长分布影响，只能当量级参考；批次停了（>10 分钟无写入）就不显示。
* **逐局表只看最近 64 个日志**（`TOP_LOGS*4`），更早的局请用原始路径去 grep。
* **加/删来源文件后要重启服务**（import 只做一次）。前端 HTML 是 server.py 里的字符串，
  改完也要重启（不是 HMR）。
* **PPO 页是 iframe 嵌原版面板**：面板内部的"run 选择 / 刷新间隔"归面板自己管，
  不会同步回看板的 `#?s=ppo_train&p_run=...`（你从看板下拉换 run 会重建 iframe；反过来不会）。
  另外 iframe 里是原版 UI，和看板其余页面配色/字体略有差异 —— 这是为了"跟原来一模一样"的取舍。
* **`check_progress_web.py` 本身没动**：`check_progress.py --web` 行为不变（已回归 `-n` 与 `--web`）。
  看板只是把它的静态前端换个路由（`/ppo`）挂上去，并转发 `/api/runs`、`/api/progress`。
* 页面没有鉴权，默认只绑 `127.0.0.1`；要给别的机器看就 `--host 0.0.0.0`（自己注意）。
* 时间一律**本地时间**；mtime 是文件系统给的。

### 为什么没有把 PPO 重写成看板原生图

原版面板有 13 张 canvas 图（log 轴、趋势斜率、悬停对读）、133 个指标的逐 iter 明细、
"点表格行改右侧明细"、行数/时间窗/主题/偏好持久化……重写一遍除了费事，还必然和原版漂移
（而这正是用户抱怨"看起来不一样"的原因）。所以直接用 `view()` 钩子 iframe 复用，
**一份实现、两处入口**，不会出现"两个面板两个数"。

---

## 8. 验收（自查记录，2026-11-21）

1. ✅ `python code/dash.py --list` 无浏览器下打印总览（含"正在跑"），退出码 0。
   实际输出（截取）：

   ```
   === 进度看板 · 纯文本总览 ===  2026-11-21 14:31:26
   仓库 D:\2026智能体大赛_新2_distill
   来源 5 个：总览[overview] · PPO 训练[ppo_train] · 对局批次[ladder] · H2H 评估[h2h_eval] · 实验日志/文档[docs_log]

   ────────────────────────────────────────────────────────────────────────────
   ■ 总览 [overview]
   ────────────────────────────────────────────────────────────────────────────
     ● 跑 正在跑                             0 训练 + 1 批次
         PPO run 共 35 个 · 批次 TAG 共 431 个 · 评估结果 84 份
     ● 跑 批次 · M35_K2_PINK3                0/8（0%）
         in-flight 8 · ETA 53m49s（约 15:46）· 最后写入 5s 前 · 回合 184/512 · ⚠ az_progress（推断，无 status.txt）
   ```

2. ✅ `curl http://127.0.0.1:8770/api/sources` 返回五个来源：

   ```json
   {"sources": [{"name": "overview", "title": "总览", "order": 10},
                {"name": "ppo_train", "title": "PPO 训练", "order": 20},
                {"name": "ladder", "title": "对局批次", "order": 30},
                {"name": "h2h_eval", "title": "H2H 评估", "order": 40},
                {"name": "docs_log", "title": "实验日志/文档", "order": 50}],
    "version": "1.0", "errors": [], "warnings": []}
   ```

3. ✅ 五个来源页都有真实数据（E3 run / M32 批次 / `m34_e3_iter150.json` / `experiment_log.md`），
   浏览器实测每个来源都能打开、无 console 报错（举例见 §3）。
4. ✅ 加一个新来源只新增一个文件：临时写 `code/dash/sources/dummy.py`（10 行），
   `--check` 从 5 个变 6 个、`--list --source dummy` 有数据；删掉后回到 5 个。
5. ✅ 没动 `code/check_progress.py`（`git diff` 里没有它）：`-n 3` 正常打印表，
   `--web --port 8771 --no-open` 起来后 `/api/runs` 返回 35 个 run。
6. ✅ 口径自检（临时目录里造 `status.txt`，不碰仓库数据）：
   `running` 判定 30 s ⇒ running、1200 s ⇒ stale；`ai0_label("10r")→p1`、`ai0_label("10")→p0`；
   `verdict_bucket`：`engine→有效`、`hp_tiebreak→无效`、缺行→`无RESULT`。
7. ✅ 自动刷新：页面 `?refresh=5` 下 15 s 内 `stamp` 从 `14:27:20` 走到 `14:27:35`，
   且点击过的排序（`实验名 ▼`）在刷新后保留（只重拉数据、不重载页面）。
8. ✅ API 缓存命中时 4~21 ms（见 §6），满足 < 200 ms。
9. ✅ **（v1.1 修）"最后写入"跟文件系统对齐**：`M35_K2_PINK3` 之前显示"3 分钟前"（只看了
   `status.txt`，而这个批次根本没有 status.txt），现在取 status.txt + `az_progress_seed*.txt` +
   `ladder_logs/<TAG>/*.log` 三处最新 mtime 且走 TTL=1 s，实测 **1~5 秒前**，与 `Get-ChildItem` 一致。
10. ✅ **（v1.1 新增）没有 status.txt 的批次能算进度**：`M35_K2_PINK3` 现在显示
    `0/8（0%）· in-flight 8 · ETA 53m49s（约 15:46）· 回合 184/512`，
    『数据源』列标 `az_progress（推断，无 status.txt）`；`total` 取该目录出现过的 8 个
    az_progress 文件（该批没有 `_run.log`，UI 上 `tokens_source=files`），
    `done` 数 `terminal winner=` 行，`in-flight` 数 `round=` 行，ETA 用"每回合墙钟 × 剩余回合"。
11. ✅ **（v1.1 新增）三档状态**：`≤2min=running(绿) / 2~10min=warn『可能卡住』(黄) / >10min=stale(灰)`。
    自检（临时目录造 status.txt，cwd 外不碰仓库数据，`_tmp_state_test.py`）：mtime 30 s 前 ⇒ 运行中、
    300 s ⇒ 可能卡住、1200 s ⇒ 空闲；`az_summary` 造 4 个文件（2 个 terminal、2 个 round=300）
    ⇒ `done=2, inflight=2, total=4, round_max=300`，与预期一致。
12. ✅ **（v1.1）PPO 页 = 原版面板**：`/ppo` 返回 `code/progress_web/index.html`，
    `/api/runs` `/api/progress` 转发给 `check_progress_web`，看板里用 `view()` + iframe 嵌入；
    浏览器实测卡片/数字表/iter 明细/13 张 canvas 图与原面板一致，run 下拉切 iframe 也正常。
13. ✅ **（v1.2）升级% 拆成 升1级%/升2级%**：`/api/progress` 的 `cols` 里出现
    `calc.upgrade1_pct / calc.upgrade2_pct`，页面数字表表头是 `… 拆% 升1级% 升2级% 闪% 闸门`，
    "行为构成"图例是 `HOLD / 建 / 拆 / 升1级 / 升2级 / 闪`；实测 e3_long iter149：
    `升1级=0.3088, 升2级=0.2727, 升级=0.5814`（1+2 = 合并值，纸笔核算也对得上：
    class_hist 里 `ch[1]+ch[5]+ch[9]=94 → 94/30442=0.3088%`）。`check_progress.py -n` 未受影响。

---

## 9. 文件清单

| 文件 | 行数 | 作用 |
|---|---:|---|
| `code/dash.py` | 187 | **唯一入口**：`--list` / `--watch` / `--check` / 起服务 |
| `code/dash/__init__.py` | 9 | 包说明 + `REPO` |
| `code/dash/cache.py` | 176 | `(path,mtime,size)` 缓存 / 目录列表 / 尾部读取 / memo |
| `code/dash/registry.py` | 122 | 来源自动发现 + 实例管理 + `payload(light=)` + **按来源的锁**（防参数串台） |
| `code/dash/server.py` | 803 | `http.server` 路由 + JSON API + **内联单页前端**（CSS/JS/SVG）+ `/ppo` 原版面板转发 + **NaN 防护** |
| `code/dash/sources/base.py` | 163 | `Card/Table/Series/Text/Param` + `Source` 协议 + `@register` |
| `code/dash/sources/__init__.py` | 7 | 说明"加一个文件就多一个来源" |
| `code/dash/sources/_common.py` | 1180 | 公共解析器（status.txt / RESULT / az_progress / H2H json / train.jsonl / experiment_log.md）+ 三档状态 + az 推断 + 升级/其他动作口径 |
| `code/dash/sources/overview.py` | 167 | 总览来源 |
| `code/dash/sources/ppo_train.py` | 444 | PPO 训练来源（`view()` = 原版面板 iframe；`--list` 用 升L1/升L2/类13/其他） |
| `code/dash/sources/ladder.py` | 220 | 对局批次来源 |
| `code/dash/ladder_page.py` | 520 |（v1.29）对局批次详情页 `/ladder?tag=<TAG>` 的整页 HTML 模板（内联 CSS/JS，调 `/api/ladder_detail`） |
| `code/dash/sources/h2h_eval.py` | 122 | H2H 评估来源 |
| `code/dash/sources/docs_log.py` | 97 | 实验日志/文档来源 |
| `code/check_progress_web.py` | 659 | （v1.2–1.12 改）原版面板的数据层：`UPGRADE1/2/AMBIG/OTHER` + `calc.*_pct` + `class_hist` / `coins_hist` / `explore_counts` / `goal_games` / `meta_rows` + **`json_safe()`** |
| `code/progress_web/app.js` | 2177 | （v1.2–1.13 改）原版面板前端：升级/其他列 + 8 条线 + **点数字弹桶内明细** + **点行弹 iter 详情窗** + 3 张机制图 + 奖励图第 5 条「低频奖励/局」 |
| `code/progress_web/style.css` | 523 | （v1.6–1.7 改）`.bk` 可点单元格、`#bucketpop` 浮层、`#rowdetail` 详情窗样式 |
| `code/test_match/_nan_guard_check.py` | 98 |（v1.12）NaN/Inf 防护回归：造带 NaN 的假 run → 9 条断言（payload / dumps / 4 个 HTTP 端点 / 真 NaN run） |
| `code/test_match/_live_progress_check.py` | 125 |（v1.16/1.17）`live.json` 端到端回归：正常 / 过期 / 100 s 仍显示 / idle / 坏文件 / 心跳 / finish / 真跑递增 |
| `code/my_ai/az_intent/live_progress.py` | 94 |（v1.16/1.17）采样实时进度旁路文件（原子写、10 s 心跳、异常全吞） |
| `code/my_ai/az_intent/ppo_v3_collect.py` | 1850 | （v1.4/v1.7）`upg_trans_hist` 三桶自检 + 每局 `coins_hist`（金币 5 桶） |
| `code/my_ai/az_intent/ppo_v3_train.py` | 4134 | （v1.4/v1.7）`--no-upg-hist` + `upg_*` / `coins_hist` 逐 iter 汇总写进 train.jsonl |
| `docs/dashboard_20261121.md` | 本文件 | 用法 / 怎么加来源 / 口径 / 限制 / 验收 / §11 附录 |

## 10. 变更记录

* **v1.40（2026-12-18，修换座 A/B 批次的 AI0 座位口径：`_p0/_p1` token；顺带认 paired-sides 的「最近完成」写法）**
  用户（截图 c101_vs_c090_64_9895500_20261218）："怎么左右两边胜负战绩对不上，一边是32-32，另一边是20-44？"
  - **原因**：这个批次是 `ab_search_modes.py --paired-sides` 跑的换座 A/B（`--flat-env` = c101 挑战臂 / 另一侧 c090），
    进度文件名带 `DSH_PROGRESS_SUFFIX=_p0/_p1`（**flat = A 臂 = 被测方** 的座位），token 是 `9895500_p0` / `9895500_p1`；
    我们的 `flip = token.endswith("r")` 只认 ladder 的 `19r` 约定 ⇒ 64 个 token 都不以 r 结尾 ⇒ 全按「AI0 坐 P0」算 →
    把 `_p1` 那 32 局里实际坐 P1 的 AI0 当成了 P0（读到的是对手的 HP/类/胜）⇒ AI0 20 胜 / 对手 44 胜。
    左侧 status.txt 的 W/L 是 `ab_search_modes` 按 **flat(A 臂)** 的 score 数的（`write_status`：`wins=sum(score≥1)`）⇒ 32-32 是对的。
  - **修**：`_common.ai0_seat_for(token)`：`_p1` 结尾 ⇒ 坐 P1；`_p0` ⇒ P0；否则退回 ladder 的 `r` 规则；
    `analyze_az_progress` 的 flip 改用它（`analyze_az_batch` / `ladder_detail` 都走它，一处修全对）。
  - **顺带**：paired-sides 的「最近完成」格式 `最近完成: seed(9895528, 1) P1 胜 hp=(0, 8) (500 回合)` 原来不认
    （`_ST_RECENT` 是 ladder 的 `19r 胜 hp=…` 格式）⇒ 解析出 0 行、表不显示。新 `_ST_RECENT_P` 解析成
    `{token: "9895528_p1", result: "胜", hp: [0, 8], rounds: 500}`（P1/胜/负 是 flat(A) 视角；hp 仍 (P0,P1)）。
  - 脚注/文档：座位口径说明改成两种 token 都写；`ai0_seat_for` 注释写清 A/B 约定。
  - **实测**（c101_vs_c090_64_9895500_20261218，64 局）：修后 `winner {ai0: 32, opp: 32}` ✓ = status W/L 32/32；
    `n_r 32 / n_p0 32`（AI0 坐 P0 32 局 · 坐 P1 32 局）；平均 HP 差 **+1.86**（原 −9.02，翻正）；
    平均末 HP AI0 13.05 / 对手 11.19；操作 17924 / 19636；HOLD 12476 / 10764；总动作 30400 / 30400；
    HOLD 41.04% / 35.41%、BUILD_BASIC 8710 / 9522、DOWNGRADE 8399 / 9288、LIGHTNING 695 / 642；
    「最近完成」表出来 6 行（9895528_p1 胜 0,8 500 …）。
    回归：c099 ladder 批次（19r 等 r 结尾 token）仍 21/11，n_r 16 / n_p0 16 ✓。
  - `dash.py --check` 五来源通过；py_compile 通过；截图 docs/dashboard_ladder_seatmap_20261218.png。
* **v1.39（2026-12-17，/ppo 面板支持新版「树搜索 PPO」`ppo_tree_train.py` 的 `kind="tree"`）** 用户（截图 `/ppo?run=tree_ppo_c090_20x64_20261217`）：
  "ppo又更新了一个版本，可视化显示好像有点问题"。
  - **问题**：`check_progress_web.payload_progress` 只认 leaf / position / class；`tree_ppo` 的行既没有 `leaves`/`class_entropy`（leaf）
    也没有 `n_position`/`by_class`（position）⇒ 落到 `class`；class 的 `calc.*_pct` 读 `class_hist`（tree 没有，只有 `actions`
    稀疏字典）⇒ HOLD%/建%/拆%/升L1%/升L2%/类13%/闪%/其他% 全 `—`，行为构成图没线，右侧也是 class 面板 + class 明细。
  - **`code/check_progress_web.py`**：新 `detect_kind(rows)`（leaf → position → **tree**（`audit` 是 dict 且有 `sample_changed` 且有 `actions`）→ class）；
    `TREE_ORDER` + `_tree_pcts(row)`（`_leaf_pcts` 打底：actions → 6 个 calc.*_pct / 胜率% / 可训练% / 决策/局；
    再加 `calc.sample_changed_pct`（Q-softmax 采样 ≠ 访问贪心）、`calc.q_changed_pct`（Q argmax ≠ 访问贪心）、`calc.forced_pct`，
    分母都 = decisions）；`build_table(kind="tree")` 摊平 `actions.*` / `audit.*`；stats 用 `_leaf_stats`（wall_iter_s 口径）。
  - **`code/progress_web/app.js`**：`TREE_PANELS`（耗时 / 决策数 / 局长度 / 熵 / PPO 诊断 / 改动作（采样改%、Q改%、强制步%）/ 修正幅度 /
    饱和 / P0 胜率 / 血差 / 行为构成（actions→calc.*_pct）/ 金币·闪电（mean_gold、lightning_per_1k、short_at_expiry）/
    优势均值 / 内存（gpu_peak_mib、board_mib）/ 自定义）；`TREE_TABLE_COLS`（iter | 采样 | 更新 | 决策 | 决策/局 | 可训练 |
    **采样改% | Q改%** | |f|均值 | HOLD% 建% 拆% 升级% 闪% 其他%）；`buildPanels` / `renderCards` / `tableColsFor` / 表脚注 /
    `bucketCounts`（leaf 和 tree 都用 `actions.<cls>`）/ bucketPop 文案 / `renderTrends` 分支；新 `treeRowDetailHtml(i)`
    （① 概览（决策/可训练/局/决策/局/来源/根/强制步/平均金币/胜率/血差）② 24 类动作分布 ③ 修正网·训练（采样改%、Q改%、强制步%、
    饱和、|f|、grad、熵、nll、KL、clip、loss、epoch0 误差、q 最大误差/p99、logp p99）④ 耗时（rollout/update/wall）⑤ 训练对局
    （胜/局/血差/adv/金币/闪电/短钱率/来源/根）⑥ 搜索·内存（visits/expanded/gold/expiry/short/board_mib/gpu_peak_mib））。
  - **`code/dash/sources/_common.py`**：`_build_ppo_runs` 的 kind 也认 tree（`audit.sample_changed`）；stats 用 `_leaf_run_stats`；
    class 专用的 class_hist 百分比仍只给 kind=="class"（tree 不显示假 0）。
    **`code/dash/sources/ppo_train.py`**：cards 文案 / 类型列 `树搜索` / `series()` tree 分支（entropy、KL、clip、|f|、饱和、
    sample_changed_pct、q_changed_pct、hp_diff、mean_sources、mean_gold、rollout_s、update_s）/ `_tree_tables(sel)`（逐 iter 表）。
    （dash 的 PPO 训练 tab 对 tree 仍走 `view()` 的 /ppo iframe，所以主要生效的是上面的原版面板。）
  - **验证**：`payload_progress(tree_ppo…)` → `kind=tree`，63 列；iter0：hold 28.66% / build 34.90% / downgrade 33.79% /
    upgrade 0.48% / lightning 2.12% / other 0.05%（合计 100%）；sample_changed 43.57% / q_changed 6.52% / forced 0.52%。
    Playwright `/ppo?run=tree_ppo_c090_20x64_20261217`：表头 `iter 采样 更新 决策 决策/局 可训练 采样改% Q改% |f|均值 HOLD% 建% 拆% 升级% 闪% 其他%`，
    4 行数值正常；15 张图（含行为构成）；点 HOLD% 数字 → 桶内明细 `23 HOLD 16,768 28.658%`（来源 `tree · actions 被选次数`）；
    点行 → 树搜索 PPO 详情窗（①–⑥ 全在）；无 console error。旧 leaf/position/class run 的 kind 不变（各抽 1 个回归）。
  - `dash.py --check` 五来源通过；node --check app.js 通过；py_compile 通过。
  - 计划：docs/plan_dash_tree_ppo_20261217.md；截图 docs/dashboard_ppo_tree_20261217.png。
* **v1.38（2026-12-17，动作分布的「占比」分母改成「决策数 = 回合数」—— 动作组多操作会 >100%，不是统计错）**
  用户："我发现有个问题，有时候会放动作组，动作组你是怎么分类的？理论上每个动作都算的话，总动作比例会超过100%才对，但现在似乎实际就是100%…"
  - **查证**：`az_progress` 的 `P0=[…] P1=[…]` 就是一回合双方各提交的操作**列表**（match_via_sdk 把一方整段 payload 用 `parse_ops_text`
    解析成 ops 列表），一回合可以有多个操作（动作组）。`_split_ops` 按 `, `+字母切 → 每个操作单独归类、各自计一次；
    **没有**把整组当一类。例 `DOWNGRADE(id=4), BUILD(11,4)` → 类 16 + 类 0。`sum(classes) == total_actions == ops + hold`
    （unknown=0）⇒ 动作组的 op 一个都没漏。
  - **为什么原来恒 100%**：旧「占比」分母是 `total_actions`（逐 op 次数 + HOLD 回合数），分子是各类次数，合计按定义就是 100%。
    这不是错，但看不出动作组。改用 PPO 的「占决策」口径：**分母 = 该方决策数 = 回合数**（双方同分母，batch=rounds_total，单局=n_rounds）。
  - 后端 `analyze_az_progress` 新增 `multi_rounds{ai0,opp}`（一回合 ≥2 个操作的回合数）、`extra_ops{…}`（多出来的操作数）；
    `analyze_az_batch` 对应求和。实测 `c099_runnerup_7_22_20261217`（32 局 15645 回合）：
    **AI0 0 回合动作组（每回合最多 1 个操作）· 对手 1693 回合**（2 个操作 1466 回合、3 个 227 回合；多出 1920 个操作）
    ⇒ 占决策合计 **AI0 100.00% · 对手 112.27%**（= 17565/15645）；单局 21：对手 116.99%（599/512）、19r：对手 112.80%（555/492）。
  - 页面：列名 `AI0 次数 | AI0 占决策 | 对手 次数 | 对手 占决策`（单方 `次数 | 占决策`）；合计行的百分比跟着算（不再写死 100.00%）；
    chips 加一行 `动作组（单回合 ≥2 个操作）：AI0 0 回合 · 对手 1693 回合（多出的操作：AI0 0 · 对手 1920）`；
    sub2 提示改成 `占决策 = 次数 ÷ 回合数（动作组的每个 op 各计一次）`；表下小字加 `占决策分母 = 15645 回合`；
    口径折叠里加了动作组的分类说明 + 超额百分比。
  - `dash.py --check` 五来源通过；py_compile 通过；截图更新。
* **v1.36（2026-12-17，批次详情页布局重做：卡片化 + 「两方概览」「动作分布」横着并排）** 用户："能不能把这两个表格横着并列，竖着并列直接
  把逐局日志挤到最底下了。以及要不你再全面调整一下页面布局，让布局稍微好看一些？"
  - `#main` 改成纵向 flex（gap 12）＋ 三张卡 `.card`（#141b24 底 / 1px 边框 / 8px 圆角 / padding 10 12 12）：
    `status.txt · 总进度`（左，`.statuscol{flex:0 0 auto}` 内容多宽就多宽）｜`对局分析`（右，`.analysiscol flex:1`）｜`逐局进度日志`（整行）。
    `.sec` 标题（蓝色 + `.hint` 灰色说明）替代原来的 h4；#chips（status done/total …）留在卡片上方一行。
  - **分析卡内部 `.anacols{display:flex;gap:20px}`：`.anaover`（两方概览表）｜`.anadist`（动作分布 24 类表）横着并排**（原来上下叠，把逐局日志推到很下面）。
    两个 `.ldsub` 小标题都缩到一行；长脚注移进概览表下面的 `<details>口径说明 / 数据来源</details>`（默认折叠）。
  - 加 `lastAnaSig`（`anaScope|anaSide|JSON(an)|names|n_games|token`）：签名没变就不重画 `#analysis` ⇒ 5s 自动刷新不会把用户展开的「口径说明」合上。
  - 实测（1707×876 视口）：`docH` 1459 → **1140**，`逐局日志` 卡的 top 807 → **489**（不滚动就能看到逐局列表 + 回合表）；
    概览 [486,169,351,203] 与动作分布 [857,169,740,296] 同一 top ⇒ 真的横排；状态卡 379 宽。
    顺带确认：批次跑完后 status.txt 第一行只有 `tag/total/done/W/L/无效` 6 个字段（没有 在跑/未开始）⇒ kv 表就 6 列，不是被裁掉。
  - `dash.py --check` 五来源通过；py_compile 通过；截图 docs/dashboard_ladder_page_20261217.png 更新。
* **v1.37（2026-12-17，动作分布隐藏「占比为 0」的类）** 用户："以及占比为0的动作类我觉得可以不显示了"。
  - `renderAnalysis`：双方模式 `cls.filter(k => (k.ai0 + k.opp) > 0)`；单方模式 `k[side] > 0`（只看 AI0 时这一方 0 次的类不显示）。
    合计行保留；表下加一行小字 `显示 11 / 24 类（占比为 0 的类已隐藏）`。`tr.z` 的淡灰样式留着但不再出现零行。
  - 实测：全批双方 25 行 → **12 行**（11 类 + 合计）：HOLD / DOWNGRADE / BUILD_BASIC / LIGHTNING / UP_HEAVY / UP_MORTAR / UP_QUICK /
    UP_SNIPER / EVASION / UP_PRODUCER_FAST / DEFLECTOR；`仅 AI0` 10 类（+合计 11 行）；当前局 21 → 7 类（+合计 8 行）。
  - `dash.py --check` 通过；截图更新。
* **v1.35（2026-12-17，对局分析两方改成「实际测试双方 AI0 / 对手」，按换座归并）** 用户："也不要按 P0 P1 分吧，而是实际测试的双方
  （会交换座位）分开统计"。
  - 约定同 `ai0_label_for`：token 以 `r` 结尾 ⇒ AI0 坐 P1，否则坐 P0；两方 = **AI0（被测方）/ 对手**。
  - `_common.analyze_az_progress(parsed, token="")`：座位 s0/s1 统计完按 `flip = token.endswith("r")` 对调 ⇒
    返回字段全改成 `ai0` / `opp`（`hp{ai0,opp,diff=ai0−opp}`、`hp_max`、`hp_min`、`gold`、`gold_max`、`ops`、`hold`、
    `unknown`、`total_actions`、`classes[{cls,name,ai0,opp}]`），另带 `seat_ai0`（"p0"/"p1"）。
  - `_common.analyze_az_batch(items)`：逐局调上面（用每局 token 决定归并），`winner{ai0,opp}`、`n_r`（AI0 坐 P1 的局数）/
    `n_p0`；其余求和/平均同 v1.34。`ladder_detail` 里 `log.analysis` 也传 token；`batch_analysis["names"]` 从 `ladder_games`
    的 RESULT 里取 `{ai0: ppo_leaf_ai, opp: runnerup}` 只做显示。
  - 页面 `ladder_page.py`：概览表列头 `AI0 · ppo_leaf_ai` / `对手 · runnerup`；动作分布列 `AI0 次数|AI0 占比|对手 次数|对手 占比`，
    切换按钮 `双方 / 仅 AI0 / 仅 对手`（`anaSide` 值 both/ai0/opp）；chips：`战绩 AI0 21 胜 · 对手 11 胜`、
    `座位交换：AI0 坐 P0 16 局 · 坐 P1 16 局（已按实际方归并）`、`平均 HP 差 (AI0−对手) +11.25`…；
    单局时 `AI0 本局坐 P1（token 19r）`、`终局 · AI0 胜`。逐回合表仍是原始座位列（HP0/HP1、P0/P1），h4 里注明"是座位，AI0 会换座"。
  - 实测 `c099_runnerup_7_22_20261217`：n_r 16 / n_p0 16；**AI0 21 胜 / 对手 11 胜**（= status.txt W/L 21/11 ✓）；
    平均末 HP AI0 22.81 / 对手 11.56；平均 HP 差 **+11.25**（换座归并后翻正，之前按座位是 −5.62）；
    平均末金币 72.2 / 292.3；操作 8344 / 5344；HOLD 7301 / 12221；总动作 15645 / 17565；
    HOLD 46.67% / 69.58%、DOWNGRADE 3874 / 2483、BUILD_BASIC 3940 / 2230、LIGHTNING 355 / 133、UP_HEAVY 6 / 241。
    单局 19r（AI0 坐 P1）：末 HP AI0 39 / 对手 1、HP 差 +38、操作 286 / 160、HOLD 206 / 395；21（坐 P0）：AI0 胜、HP 差 +13。
  - `dash.py --check` 五来源通过；py_compile 通过；截图 docs/dashboard_ladder_page_20261217.png 更新为 AI0/对手 版。
* **v1.34（2026-12-17，对局分析的默认口径改成「整个批次的所有对局」汇总；可切回「当前局」）** 用户："还有对局分析我是说的是对这个批次的
  所有对局做，不是只分析一局"。
  - 服务端 `_common.analyze_az_batch(items)` → `ladder_detail(tag)["batch_analysis"]`（只在**不带 token** 的清单请求里算）：
    把每个 `az_progress_seed*.txt` 的 `parse_az_progress` 结果（逐局复用 `analyze_az_progress`）汇总：
    `n_games/n_terminal`、`winner{p0,p1}`、`ai0{wins,losses}`（token 以 r 结尾 ⇒ AI0 坐 P1）、
    `rounds_total/rounds_avg/rounds_max`、`hp{p0,p1,diff}`（各局最后一行的平均）、`hp_max_avg`、`gold`（平均末金币）、
    `ops/hold/unknown/total_actions`（求和）、`classes` 24 类次数求和。
    实测 `c099_runnerup_7_22_20261217`（32 局全终局，耗时 ~0.27s）：总回合 15645（平均 488.9 / 局）、
    winner P0 15 / P1 17、**AI0 21 胜 11 负**（与 status.txt 的 W/L 21/11 对得上 ✓）、平均 HP 差 −5.62、
    平均末 HP 14.38 / 20.00、平均末金币 153.2 / 211.3、操作 6766 / 6922、HOLD 9809 / 9713、总动作 16575 / 16635、unknown 0。
  - 前端 `renderAnalysis`：新增 `anaScope`（**默认 `batch` 全批** / `one` 当前局），标题下多一组切换按钮 `全批 N 局` / `当前局 <tok>`；
    全批时标题 `全批 · 32 局（已终局 32）`，chips：局数、总回合（平均/最长）、winner 座位、AI0 胜负、平均 HP 差、平均末 HP、操作总数、HOLD；
    概览表换成：平均末 HP、平均每局 HP 最高、平均末金币、操作总数、HOLD、总动作数；动作分布 = 全批 24 类**求和**（同一套 双方/仅 P0/仅 P1 切换）。
    脚注说明全批口径（HP/金币 = 各局末行平均，操作/动作分布 = 求和）。切到「当前局」就是原来的单局分析（all 不变）。
  - `dash.py --check` 五来源通过；py_compile 通过；Playwright：默认全批 → `全批 32 局`、25 行分布表；点 `当前局 21` → 单局（回合 512 …）；
    再切回全批 + `仅 P1` → `类 | 名称 | P1 次数 | 占该方` 25 行。
* **v1.33（2026-12-17，对局分析的动作分布改成「完整 24 类」+ 双方/仅 P0/仅 P1 切换）** 用户（截图 = PPO 叶子面板的 24 类动作分布表）：
  "能不能像这样显示完整的所有类的情况？以及如果双方放一起显示不下的话，可以加一个切换的按钮，只看一方的情况"。
  - 服务端 `_common.analyze_az_progress` 重写：把逐回合的操作串归到 **24 类**（同 `ppo_v3_pos.CLASS_SHORT` 的类号/类名）：
    * `BUILD`→0、`DOWNGRADE`→16、`LIGHTNING`→17、`EMP`→18、`DEFLECTOR`→19、`EVASION`→20、
      `UP_SPEED/UP_BASE_SPEED`→21、`UP_ANT/UP_ANT_HP/UP_BASE_ANT`→22、`UPGRADE(id=..,tgt=T)` → `_AZ_TGT_TO_CLASS[T]`
      （同 `tower_type_to_class()`：tgt=1 HEAVY→1、tgt=23 SNIPER→8、tgt=4 PRODUCER→13 …）；
    * **空回合（P0=[]）记 HOLD（类 23）**；`hold{p0,p1}` = 空回合数、`ops{p0,p1}` = 非 HOLD 操作数、
      `unknown{p0,p1}` = 认不出类的操作数（实测 0）、`total_actions{p0,p1}` = Σclasses = ops + hold（**占比分母**）；
    * `classes`: 24 条 `{cls,name,p0,p1}`（零次的也在，前端灰显）；旧的 `kinds` 列表去掉。
  - 前端 `renderAnalysis`：动作分布表改为 **24 行 + 合计**（类 | 名称 | P0 次数 | P0 占比 | P1 次数 | P1 占比），按次数降序、零次灰显；
    表头上方加三颗切换按钮 **`双方` / `仅 P0` / `仅 P1`**（`anaSide`）—— 单方时列变成 `类 | 名称 | 次数 | 占比`；
    概览表加两行 `HOLD（空回合）` / `总动作数（操作 + HOLD）`，chips 加 HOLD 计数。"操作总数" 标了（不含 HOLD）。
    脚注：HOLD=空回合；占比分母=该方总动作数（操作+HOLD 回合）；UPGRADE 按 tgt 归到对应类（所以 24 类里有 UP_HEAVY/UP_MORTAR/… 等）。
  - 实测 iter 21（默认局）：HOLD P0 178 / P1 378；DOWNGRADE 158/104；BUILD_BASIC 156/93；LIGHTNING 10/5；UP_HEAVY 0/14；
    UP_MORTAR 8/3；合计 P0 512、P1 599（= ops + hold）。点「仅 P1」→ 表头 `类 | 名称 | P1 次数 | 占比`、行按 P1 次数降序；
    「双方」→ 6 列 25 行。`dash.py --check` 通过。
  - **样式照 PPO**（用户：你不如直接看一下 ppo 那里是怎么实现的，我感觉 ppo 那里的样式挺好的）：把 `code/progress_web/style.css` 的 `.bpop-t` 规则原样抄到 `ladder_page.py` 的 `.ppotab`（只把 `--text` 换成 `--fg`）：无逐行分割线、padding 1px 5px、font-size 11.5px、类/名称左对齐、数字右对齐、零次行 `color-mix(dim 65%)` 淡灰；动作分布表用 `<table class="ppotab">` + `<td class="nm">名称</td>`。
* **v1.32（2026-12-17，批次详情页：右边空位加「对局分析」（当前局，P0/P1 分开统计））** 用户：第一张图红框是 status.txt 总进度（左边），
  绿框空着 —— "那里再加一下对局分析，类似 PPO 本 iter 概览的内容和动作分析…数据应该可以从对局进度文件里统计出来。然后两方分开统计"；
  又说"可训练/局/决策局/候选叶/叶根/p95 这些东西对局没有就不用加了"。
  - 布局：`.toprow`（flex）＝ 左 `.statuscol`（status.txt 总进度，窄，沿用 v1.31 的紧凑表）＋ 右 `.analysiscol`（452→1158px，原来的空白区）。
  - 服务端 `_common.analyze_az_progress(parsed)` → `ladder_detail(...)["log"]["analysis"]`：从**该局**
    `az_progress_seed*.txt` 的逐回合行统计，**P0 / P1 两个座位分开**：
    `n_rounds` / `terminal` / `hp{p0,p1,diff}` / `hp_max,hp_min` / `gold{p0,p1}` / `gold_max` / `ops{p0,p1}` /
    `kinds:[{kind,label,p0,p1}]`（按 p0+p1 次数降序；类型 → 中文：BUILD 建塔 / UPGRADE 升级 / DOWNGRADE 拆塔 /
    LIGHTNING 闪电 / EVASION 急避 / DEFLECTOR 偏转 …）。
  - 页面 `renderAnalysis(lg)`（syncLog 里调，**换一局就跟着变**，标题 `对局分析 · 当前局 <tok> · 终局/进行中`）：
    ① **本局概览**（chips）：回合 512（round 0–511）· 终局 winner 0 · rounds 512 · hp [17,4] · AI0 坐 P0 ·
       HP 差 (P0−P1) +13 · 末 HP P0 17 · P1 4 · 操作总数 P0 334 · P1 221
    ② **两方概览表**（指标 | P0 | P1）：当前 HP · HP 最高/最低 · 金币（末）· 金币最高 · 操作总数
    ③ **动作分布表**（照 PPO 叶子面板「② 动作分布」的 次数/占比 样子）：动作 | P0 次数 | P0 占比 | P1 次数 | P1 占比
       + 合计行（占比分母 = 该方操作总数；没出操作的回合不计）。实测 19r：P0 160 次（建 45.0% / 拆 46.3% / 闪 2.5% / 升 6.3%）、
       P1 286 次（建 49.3% / 拆 45.8% / 闪 4.2% / 升 0.7%）。
    脚注写清楚：P0/P1 是座位（不是"我方/对手"）；AI0 座位 = p1 if token 以 r 结尾 else p0；只做对照，胜负仍以逐局日志 RESULT 为准。
  - 修了一个解析 bug（v1.30 起就有）：`_split_ops` 的 `,\s*` 会把 `UPGRADE(id=8,tgt=1)` 切成 `UPGRADE(id=8` + `tgt=1)`
    ⇒ 动作统计多出一个假类型 `tgt`。改成 `,\s+(?=[A-Za-z_])`（必须**有空格**才切）后，19r：P0 操作 170→**160**、
    P1 288→**286**，类型只剩 BUILD/DOWNGRADE/UPGRADE/LIGHTNING/EVASION。逐回合表的「P0/P1 操作」列也更准了。
  - 没有加任何 PPO-iter 专有字段（可训练/局/决策局/候选叶/叶根/p95 …）—— 对局没有这些概念。
  - `dash.py --check` 五来源通过；截图 docs/dashboard_ladder_page_20261217.png 更新（带对局分析）。
* **v1.31（2026-12-17，批次详情页：总进度表 / 最近完成表 改紧凑）** 用户："总进度和最近完成那两个表格能不能别那么宽，
  紧凑一点，现在看起来有点太稀疏了"。原来是 `.ldtab{width:100%}` + `.ldtabwrap` 块级撑满 1560px。
  改成 `.ldtabwrap{display:inline-block;max-width:100%}` + `.ldtab{width:auto}`（按内容收缩），
  逐局回合表单独 `.ldtab.ldlogtab{width:100%}` 保持撑满右栏。
  实测：总进度 kv 表 1560 → **443px**、最近完成表 → **183px**，逐局回合表仍 1161px（= 右栏宽）。
* **v1.30（2026-12-17，对局批次详情页：status.txt / 每局进度文件 解析成表格，不再直接显示原文）** 用户："status.txt和每局
  进度文件能不能不要直接显示txt原文，能不能稍微解析一下做成表格，这要好看一点？"
  - 服务端 `_common` 新增两个解析器（结果挂在 `ladder_detail` 里）：
    * `parse_status_detail(text)` → `status.detail`：`pairs`（第一行 kv 原序：tag/total/done/W/L/无效/在跑/未开始）、
      `now` / `elapsed_s` / `eta_s`、`inflight_rounds`（in-flight 行的回合号）、`recent`（最近完成 →
      `{token, result, hp:[p0,p1], rounds}`）；
    * `parse_az_progress(text)` → `log.parsed`：逐回合 `rows:[{round,hp0,hp1,g0,g1,p0:[ops],p1:[ops]}]` +
      `terminal:{winner,hp,rounds}` + `bad_lines`；操作串按 `, ` 后跟字母切（`UPGRADE(id=8,tgt=1)` 的括号内逗号不切）。
    实测 `az_progress_seed7…`：512 行全认出（bad=0）、terminal winner=1 hp=[5,27] rounds=512。
  - `code/dash/ladder_page.py` 前端：
    * status 区：**kv 一行表**（表头 tag/total/…）+ now/elapsed/ETA/in-flight 回合 chips +
      **「最近完成」表**（局 | 结果 | hp (P0,P1) | 回合）；`<details>看 status.txt 原文</details>` 折叠保留；
    * 逐局日志区：**回合表** `回合 | HP0 | HP1 | G0 | G1 | P0 操作 | P1 操作`（表头 sticky、默认滚到最新回合）+
      `terminal · winner · rounds · hp [...]` 一行 + `bad_lines` 提示；原文也在 `<details>` 里；
    * 只在原文变化时重建 status 区（5 s 自刷新不会把展开的 `<details>` 合上）；列表滚动用 getBoundingClientRect
      只滚 #list（`scrollIntoView` 会把整页也带着滚，把 chips/h4 顶出视口 —— 改掉了）。
  - 实测：页面 `#statusbox` 2 张表（kv：`tag c099… · total 32 · done 26 · W 17 · L 9 · 无效 0 · 在跑 6 · 未开始 0`；
    最近完成 6 行 `19r 胜 0,39 492`），`#logbox` 397 行表（`0 | 50 | 50 | 50 | 50 | (空) | BUILD(11,5)`），
    loghead `… 397 行 · 33.4 KB · 最后写入 4s 前 · 进行到第 396 回合`；点 19r → 492 行表 + terminal 行。
  - `dash.py --check` 五来源通过；截图 `docs/dashboard_ladder_page_20261217.png` 已更新为表格版。
* **v1.29（2026-12-17，对局批次详情从「浮层」改成独立页面 `/ladder?tag=<TAG>` + 批次下拉框）** 用户："能不能把这个做成一个
  单独的页面，可以从主页跳转过去，而不是弹出一个窗口？以及在那个页面能不能加一个 ppo 那样切换的下拉框"。
  - 新 `code/dash/ladder_page.py` + 路由 `GET /ladder?tag=…`：整页 HTML（内联 CSS/JS），顶部 `← 返回看板` / 标题 /
    **批次下拉框**（`Ladder().params()` 同一份 67 个 options：`tag · done/total · age`）/ 刷新 / 自动刷新 5s 勾选 / 「已更新」；
    正文 = chips + status.txt 原文 + 逐局 `az_progress_seed*.txt` 列表（点一局右栏逐回合全文，默认 mtime 最新、滚到最新回合）；
  - 主页 ladder 批次表行点击：`openLadderDetail()` 浮层 → `gotoLadderDetail(tag)` → `location.href = "/ladder?tag=" + …`；
    PAGE 里 `#ldet` 浮层的 CSS/JS 全删（只留 `tr.rowlink` 两条样式）；
  - 详情页 JS 每 5 s 自刷新（可关）：重取 detail + 当前选中局的日志；列表保持选中与滚动位置，日志**只在贴着底部时**才跟着滚；
    切批次走 `location.href=/ladder?tag=…`（整页重载）；`返回看板` = `/#?s=ladder&p_tag=<TAG>`；
  - 实测：主页点首行 → `/ladder?tag=c099_runnerup_7_22_20261217`，chips `done 26/32 · 32 局（终局 26 · 进行中 6）· elapsed 1h04m · ETA 14m48s`，
    32 局列表、默认选 `20r`（307 行 25.7 KB）；下拉切 `c098_runnerup_7_22_20261217` → URL/chips 跟着变（32/32）；
    `dash.py --check` 五来源通过。见 §3.8。
* **v1.28（2026-12-17，对局批次「点批次行 → 详情」：status.txt 原文 + 每局进度日志）** 用户："对局批次能不能加一个功能，
  类似 ppo 那样能点进去看每个批次的详细信息？类似第一张图在 ide 里那样能看每局的进度日志，以及 status.txt 的总进度情况？"
  - `Table` 加可选 `detail` 字段（ladder 的批次表 = `"ladder"`）→ 前端行加 `class="rowlink"`，点行 `openLadderDetail(tag)`；
  - 新 API `/api/ladder_detail?tag=…[&token=…]`（→ `_common.ladder_detail()`）：status.txt 原文+parsed、
    `az_progress_seed*.txt` 清单（token/行数/大小/是否终局/回合/HP/winner）；`token=` 再带逐回合全文；
  - 浮层 `#ldet`：chips（done/total · 文件数/已终局/进行中 · elapsed · ETA）+ status.txt 原文 +
    左列逐局列表（点一局右栏显示其逐回合日志，默认 mtime 最新并滚到最新回合）；Esc / 点背景关闭；「刷新」按钮；
  - 顺带修 `_games_table` 的 token 对不上 bug：`prog` key 原来带 `_<tag>` 尾巴 ⇒ in-flight 局读不到回合/HP，
    表尾多出 `az_progress（无 log）` 假行。改用 `_common._az_token(name, tag)` 后 52 行 → **26 行**，
    8 个进行中局都有 回合/HP。见 §3.8；
  - 实测 `c099_runnerup_7_22_20261217`：chips `status done 18 / total 32 · 26 局（18 终局 · 8 进行中）· elapsed 46m54s · ETA 36m30s`；
    默认选 `19`（356 行），点 `19r` → 154 行逐回合文本；`dash.py --check` 五来源通过。
* **v1.27（2026-12-15，叶子数字表删「局」列）** 用户：「把局数那一列删掉吧，没什么用」。
  `LEAF_TABLE_COLS` 去掉 `games`（`局`）⇒ 15 列：
  `iter 采样 更新 决策 决策/局 可训练 改动作% 跨类% |f|均值 HOLD% 建% 拆% 升级% 闪% 其他%`。
  局数没丢：iter 详情窗 ① 里还有「局」；`决策/局` 列也还在（它 vs `局` 是两件事）。
  只删叶子模式的表列；动作类表本来就没这列，位置模式表里的「局」未动。
  实测 `ppo_leaf_top2_h16_selfplay20_to50_64g_20261215`（已跑完 50/50）：表头 15 列、末行 `49 4m38s 2m30s 61,770 965 …`。
* **v1.26（2026-12-15，叶子模式也支持「点数字看桶内明细」+「点行看 iter 详情」）** 用户（附两张动作类截图）：
  "原来动作类训练的这种点一下就显示出来的详细信息表格能不能也给叶子修正网训练里加上"。
  - **桶内明细**（点数字）：`BUCKETS` 加 `calc.upgrade_pct`（类 1..15，叶子模式只有合并的升级%）；
    新 `bucketCounts(i)` 统一取数 —— 动作类用 `classHist[i]`，叶子用 `actions.<cls>` 列（jsonl 的 actions 字典）；
    `bucketPopHtml` 改为两种模式通用（占桶 用桶内合计，先求出 tot 再渲染 —— 初稿边累加边算会错）。
    叶子：**6 列** `HOLD% / 建% / 拆% / 升级% / 闪% / 其他%` 都可点（实测 iter41 其他 → 19 DEFLECTOR 6 / 20 EVASION 27 …）。
  - **iter 详情窗**（点行）：新增 `leafRowDetailHtml(i)`（`rowDetailHtml` 开头按 kind 分派）。叶子模式内容：
    ① 概览 ② 24 类动作分布表 ③ 修正网/训练 ④ 耗时分解 `timing.*`（**占比分母 = total_s**；`decision_s` 单独列为
    整步累加，v1.26 初版把两者一起求和 ⇒ decision_s 100% 其余被稀释，已修）⑤ 训练对局 ⑥ 贪心换类 top。
  - `refreshRowDetail` / 点击处理：只有 **position** 不弹详情窗；leaf 走自己的那份。position 行为不变（bk=0，无详情窗）。
  - 回归：class 模式桶内明细（其他：18 EMP 2 / 19 DEFLECTOR 4 / 20 EVASION 6 / 合计 12 次）与详情窗（金币…）照旧；
    leaf 桶内明细与详情窗都正常；`node --check` 通过。
* **v1.25（2026-12-15，微调叶子数字表列序）** 用户：「最左边还是iter吧，然后采样和更新时间在iter右边」。
  `LEAF_TABLE_COLS` 列序 ⇒ `iter 采样 更新 局 决策 决策/局 可训练 改动作% 跨类% |f|均值 HOLD% 建% 拆% 升级% 闪% 其他%`
  （v1.24 把 采样/更新 放到了最左，这次把 `iter` 放回最左、两个时间列紧跟其后）。
  实测 `ppo_leaf_top2_h16_selfplay20_to50_64g_20261215` iter41：`41 4m32s 2m29s 64 60,184 940 …`。
* **v1.24（2026-12-15，叶子模式数字表改成看动作类占比）** 用户："好像这个版本没有动作类训练的那个动作比例之类的了？
  是没显示，还是没记录？…左边表格里 候选叶/叶根/胜率%/血差/熵/KL/clip% 不太想看，更想看动作类比例；
  以及采样和更新时间能不能调到最左边"。
  - **答案：有记录、也已经在图里** —— jsonl 的 `actions.{cls}` 是"该 iter 各动作类被选次数"（和 == `decisions`），
    v1.21 的 `_leaf_pcts()` 已把它换算成 `calc.hold_pct/build_pct/downgrade_pct/upgrade_pct/lightning_pct/other_pct`，
    图「行为构成 (%) · 对数轴」画的就是这 6 条；只是**数字表没列这几列**。
  - `LEAF_TABLE_COLS` 重排：`采样 更新` 挪到**最左** → `iter 局 决策 决策/局 可训练 改动作% 跨类% |f|均值` →
    `HOLD% 建% 拆% 升级% 闪% 其他%`（f1/f2 同动作类模式；六项 = 100%：实测 iter41 = 47.7+25.3+24.2+0.40+2.38+0.05）。
    去掉了：候选叶、叶/根、胜率%、血差、熵、KL、clip%（这些仍在卡片/图/iter 明细里）。
  - ⚠️ 动作占比口径：`actions` 计数 **含强制步**（分母 = decisions）；**升级只有合并的 `升级%`**
    （类 1..15）—— leaf 的 actions 只按 24 类计数，没有 class 模式的"目标塔型"信息，
    所以拆不出 升L1%/升L2%/类13%。
  - 实测 `ppo_leaf_top2_h16_selfplay20_to50_64g_20261215`（正在跑，42/50）：16 列、`HOLD 47.7 建 25.3 拆 24.2 升级 0.40 闪 2.38 其他 0.05`。
* **v1.23（2026-12-14，叶子模式卡片栏瘦身）** 用户："把决策数和该动作从上面这个栏里删掉吧"（截图 = 叶子模式的卡片行）。
  `renderCards` 的 leaf 分支删掉 **「决策数」** 与 **「贪心改动作（vs 零修正）」** 两张卡 ⇒ 卡片行现在是
  `本轮采样 · 进度 · 训练胜率 · 候选叶/根 · ETA · 状态 · ckpt`（7 张；原来 9 张）。
  信息没丢：`决策/局`、`改动作%`、`跨类%`、`|f|均值` 都在数字表里，改动作/跨类/二类采样也有对应图。
  只动 leaf 分支；动作类/位置模式的卡片未改（动作类那张「决策数」卡还在，要删再说）。
* **v1.22（2026-12-14，叶子模式补「局长度」）** 用户："我看好像没有局长度？能不能把局长度加上？"。
  v1.21 的 `LEAF_PANELS` 漏了它（class 模式有 `len` 这张图，leaf 那份列表把它落下了）。
  - `_leaf_pcts()` 加 `calc.decisions_per_game = decisions / games`（和动作类同名同口径），并进 `LEAF_ORDER`；
  - `LEAF_PANELS` 加 `{ id: "len", title: "局长度 (决策/局)", trend: true, series: [{k: "calc.decisions_per_game", l: "决策/局"}] }`
    （紧跟在「候选叶总数」后面）；`LEAF_TABLE_COLS` 在 `决策` 后面加 `决策/局` 一列；
  - `ppo_train._leaf_tables()` 的逐 iter 表也补 `决策/局`（第 4 列）；
  - 实测 `ppo_leaf_top2_h16_20x64_20261214`：iter19 = 29312/64 = **458** 决策/局，曲线 476→480→…→458（斜率 −1.00/iter）；
    `kind=leaf`，106 列、17 张图（含自定义），`dash.py --check` 通过。
* **v1.21（2026-12-14，新版 PPO「叶子评分 / 根叶共享修正器」的可视化）** 用户："最近PPO训练又更新了一个版本，
  你要不看看，补一下可视化相关的内容"。新入口 `ppo_leaf_train.py`（`docs/plan_ppo_leaf_scorer_20261214.md`）
  的 `train.jsonl` 和旧的动作类/位置模式都不一样 ⇒ 看板之前把它当 class 模式渲染（表里一片 `—`、图基本空、kind 标错）。
  - 新增 **`kind = "leaf"`**（`leaves` + `class_entropy` 判定，三处同口径）：`check_progress_web.LEAF_ORDER` +
    `_leaf_pcts()`（`calc.win_rate_pct` / `calc.trainable_pct` / `calc.leaves_per_active` + 从 `actions` 计数换算的
    6 项行为占比）、`_leaf_stats()`（用 `wall_iter_s` 算速度/ETA，修 `cp.stats()` 对 leaf 算出 speed=0）；
  - 前端 **`LEAF_PANELS`（15 张 + 自定义）+ `LEAF_TABLE_COLS`（16 列）+ leaf 卡片/趋势/表注**；见 §3.7；
  - leaf 不算 class 的 `calc.*` ⇒ `hist24 = None`、桶内明细只对 class 启用；行详情窗（金币/goal-bias/explore）leaf 不弹；
  - `_common.ppo_runs()` 认识 leaf（类型列「叶子」、`_leaf_run_stats`、class 专用百分比对 leaf 置 None 而不是 0）；
    `ppo_train.py` 卡片/表格/series 加 leaf 分支（`_leaf_tables`：逐 iter 指标 + 采样耗时分解 `timing.*`），`view()` 走 iframe；
  - 验证：leaf run `kind=leaf`、105 列、16 张图全有数据、`dash.py --check` 全过（ppo_train 3 表 / 14 条 series）；
    class & position run 回归无变化。新增计划文档 `docs/plan_dashboard_leaf_mode_20261214.md`。
* **v1.20（2026-12-13，金币直方图加第三档「260 = 连升两级」）** 用户要求"金币能不能再加一个档，260 以上？
  相当于连升两级的金币，现在只有 90 和 200"。原来最右一桶是**没有上界**的 `200+`，光画一条 260 的线会从
  那根柱子中间切过去、而数据里其实分不出来 ⇒ 必须**先把桶拆开**：
  - `ppo_v3_collect`：`coins_hist` 从 5 桶扩到 **6 桶**（`[0,50) [50,100) [100,150) [150,200) [200,260) [260,∞)`），
    每局另记 `n_coins_ge260`（与既有 `n_coins_ge90` 并列）；
  - `ppo_v3_train`：逐 iter 求和时**桶数自适应**（`nb = max(len(g["coins_hist"]))`），并新增
    `coins_ge260_pct = 100·Σ≥260 / 决策数`（老 run 没有该计数 ⇒ 字段写 `None`，不是 0）；
  - `check_progress_web`：`coins_hist` 改用新的 `_ints_any()`（**不截断**，长度原样给前端），
    这样 5 桶老 run 与 6 桶新 run 都能过；`coins_ge260_pct` 自动成为可画指标（自定义指标里能选）；
  - `app.js`：`coinHistSvg()` 按 `hist.length` 选桶边界（6 桶画 `200-260` / `260+` 两根，5 桶仍是 `200+` 一根）；
    门槛线加到三条并给 260 打 `need260` 标记 —— **只有在 6 桶数据上才画**，5 桶老 run 的脚注会写
    "该 run 的 coins_hist 只有 5 桶（末尾 = 200+），260 档要新跑的训练才有"；① 里多一格 `≥260 占比`
    （老 run 显示 `—` 并标"该 run 无此字段"）。
  - 验证：新跑 1 iter×4 局（`_tmp_coin6`）的 jsonl `coins_hist = [1500, 498, 12, 0, 0, 0]`（6 个数，
    和 = 2010 = `decisions`）、`coins_ge260_pct = 0.0`；面板显示 6 根柱 + 三条虚线与 `≥260 占比`；
    老 run `ppo_quiet_future_frozen96_48g_mb512_main_20261213` 仍是 5 根柱、只有两条虚线、`≥260 占比 —`。
  - ⚠️ 改完要**重启 dash 后端**才会生效（`payload_progress` 是 Python，进程启动时导入）；
    `app.js` 不用重启，但浏览器要强刷。
* **v1.19（2026-12-13，修 y 轴刻度"1000 以上全是 1.0K"）** 用户报「局长度好像显示有点小问题，1000 以上全是 1.0K」。
  根因：`tickFmt()` **按单个刻度值**决定格式 —— 978/986/994 走"<1000"分支打成整数，1002/1010 走">=1000"
  分支打成 `1.0k` ⇒ 同一根轴上出现 `978 / 986 / 994 / 1.0k / 1.0k`（两个一模一样的标签）。
  修法：新增 **`makeTickFmt(lo, hi)`**，**按整条轴的量程一次性决定"单位 + 小数位"**再逐刻度套用：
  - 单位：`maxAbs ≥ 1e4` 才用 k，`≥1e6` 用 M，`≥1e9` 用 G，否则就用原数（窄量程不再缩写）；
  - 小数位 = 让"刻度间隔（量程/4）"能区分开：间隔 8 ⇒ 0 位、0.02 ⇒ 2 位、0.0002 ⇒ 4 位、再小 ⇒ 科学计数。
  - 实测：`978..1010` ⇒ `978 | 986 | 994 | 1002 | 1010`；`0..64000` ⇒ `0 | 16k | 32k | 48k | 64k`；
    `0.99..1.01` ⇒ `0.990 … 1.010`（旧版这里也会撞成 `1.00 | 1.00`）。
  - 顺带把 iter 详情窗里迷你折线的上下标签（`fmtShort` → 同一个 `makeTickFmt`）一起修了；
    主图与迷你图各 14/若干处，`node --check` + 逐面板截图核对通过。`tickFmt()` 保留给零散单点显示，不再用于 y 轴。
* **v1.18（2026-11-29，按用户要求去掉动作类表格里多余的「每iter」）** 动作类 run 的数字表本来就有
  `rollout` / `update` 两列，再并一列 `每iter`（≈ 两者之和 + 存盘）是冗余。改成
  **`tableColsFor()`**：有 `wall_rollout_s` **且** 有 `wall_train_s` ⇒ **不显示** `每iter`
  （表注里那段"每iter 从哪来"的说明也一起不显示）；只有在**没有拆分**的老/特殊 run 上才把它补在 `iter` 后面。
  位置模式本来就只有总耗时（那张表没有 rollout/update）⇒ 照旧显示。
  实测：`ppo_e3_vsep_g99_tierandom_noq_50x64_20261129` / `ppo_v3_e3_long` 表头是
  `iter rollout update 决策 …`（无 `每iter`）；`ppo_position_e3_150iter_20261128` 仍是 `iter 局 决策 每iter …`。
* **v1.17（2026-11-29，修"实时进度卡会闪没"）** 用户实测：卡片显示 `0/64 局` 之后**消失**，刷新也没用，
  过一两分钟又自己出现。根因是"写方心跳太稀 × 读方阈值太紧"：
  - 动作类按 workers 切块 ⇒ 一块 = 4 局 ≈ **160 s** 才写一次；读方阈值只有 **90 s** ⇒ 中间 **70 s**
    被判过期、卡片消失；下一块写完又出现。刷新当然没用（服务端同样返回 `null`）。
  - 修法三件套：① 阈值 90 → **180 s**；② `Tracker` 加 **10 s 心跳线程**（只刷 `elapsed_s`/`ts`，
    `done` 不变；写临时文件名带 pid+计数，心跳与主循环并发也不打架）；③ 开 live 时切到**一局一个 job**
    （进度每 ~40 s 真前进一次，+128 MB/iter 的 state_dict pickling，相对分钟级打局可忽略）。
  - 另加 `phase=idle` 与"训练开始/结束各删一次 live.json" ⇒ 跑完不会残留一张旧卡。
  - 回归扩到 **8 条**（新增：100 s 没更新仍显示 / `idle` 不显示 / 心跳让 mtime 持续前进 / `finish()` 写 assemble），全过。
* **v1.16（2026-11-29，采样阶段实时进度）** 用户问"rollout 中间日志会实时打印已完成多少局吗"——
  答案是**不会**（两个模式都是整批/整个 iter 跑完才打一行）。按选定的方案 B 做**旁路文件**而不是改日志：
  训练器每完成一局/一块覆盖写 `<run>/live.json`（`code/my_ai/az_intent/live_progress.py`，
  原子替换 + 异常全吞），面板顶上多一张卡 `本轮 · iter 42 · 采样中 | 13/32 局 · 41% | 已 1m08s · 剩约 41s`；见 §3.6。
  - 动作类：`collect/collect_prealloc` 传 `live_path` 时**一局一个 job**（否则块几乎同时结束、
    进度"卡 0 再跳满"）；不传时切法一字不改。位置模式本来就是每局一个 job ⇒ 每局更新。
  - 读方：`phase=idle` 或 mtime 超过 **180 s** 才当作没有（90 s 会让卡片"闪没"，v1.17 修），
    坏文件/老 run 一律当"没有"，不报错；`Tracker` 另有 **10 s 心跳**保证采样期间文件一直新鲜。
  - 顺带修：`ResidentPool._imap()` 单进程兜底写成了 `iter([...])`（先全跑完）⇒ 改成惰性生成器；
    这既让 workers=1 时也能实时，也修了 stream 写入路径的"先全算完再写"退化。
  - 新增回归 `code/test_match/_live_progress_check.py`：4 条断言（正常 / 过期 / 坏文件 / 真跑时 done 递增）全过。
* **v1.15（2026-11-28，位置 PPO 模式加「每 iter 耗时」）** 用户报"位置训练这个新模式的面板里看不到每 iter 耗时"。
  - 数字表（位置：`iter 局 决策 **每iter** 位置更新 …`；动作类**只在没有 rollout/update 拆分时**才补这一列，
    见 v1.18）、iter 明细（`wall_iter_s`）、以及位置模式新图「每 iter 耗时 (s)」三处都有；见 §3.5。
  - 数据：`_iter_wall()` 按 `wall_iter_s`（jsonl 原生）→ **相邻 ckpt 的 mtime 差值**（位置分支目前不记耗时）
    → `None` 的顺序取；**没有默认值**，拿不到就显示 `—`，并在表注里写明这次用的是哪一种。
  - 顺带：**异常慢的 iter 高亮**（> 显示行中位数 1.8× 且差 > 15 s，橙色 + hover 说明），
    这次的位置 run 抓到 iter 5 = 11m14s（中位 1m50s，6.1×，续训/停顿）；`wall_iter_s` 列插在 `decisions` 之后
    （位置模式有 ~120 个 `pos.*` 列，追加到末尾在明细里要滚很久）。
  - 回归：动作类 run（`ppo_v3_e3_long`）表格多一列 `每iter 3m22s`、8 桶之和仍 100、
    `--check` / `--list` / `node --check` 全过。
* **v1.14（2026-11-27，修「每类 f」用错默认 M）** ⑤ 里 `f` 原来把 M 默认成 `1e4`，而 E33 实际是
  `--explore-f-M1 300`（jsonl 只回显 `explore_f="gauss"`、**没记 M1**）⇒ 显示 `f(LIGHTNING, N=2784)=0.925`，
  真值 `4e-38`。改成：① 读 `explore_f_M1`（兼容旧 `explore_f_m`/`explore_f_M`）；
  ② 拿不到 M1 ⇒ **该列 `f` 显示 `—`**，脚注写明"缺 explore_f_M1 ⇒ f 不算（不用默认值兜底）"；
  ③ `anneal_Mp` 拿不到 ⇒ 不显示 `N/Mp`（不用 150 兜底），拿到就逐类显示 `N/Mp`（"练够"=1.0）；
  ④ ε 也去掉了 `0.2` 的默认；`exploreF()` 改成参数缺失即返回 `null`。
  喂 `M1=300` 复算：`LIGHTNING 4.0e-38`、`UP_SNIPER 0.962`、`UP_QUICK 4.2e-71`（与手算一致）。
  回归：8 桶之和 100.000（E33/E34 都验了）、面板数不变、`node --check` / `--check` 通过。
* **v1.13（2026-11-27，用户要在「奖励 / 强度代理」里加一条「低频奖励/局」）** 现有那张图（`r_sum/局`、
  `|G|均值`、`伤害/局`、`金币 p50` 四条）加第 5 条 **`低频奖励/局` = `Σ|r_aux| ÷ games`**（紫色，与
  `r_sum/局` 同量纲）。**关键发现**：仓库 **107 个 run 一个都没有 `explore_r_aux_abs_sum` 这个键**
  ⇒ 这条线是**换算**的：`explore_r_aux_sum → r_aux_abs_sum → abs_mean×decisions → over_r×Σ|r_true|`
  （实际走第 3 条，与第 4 条互校差 <0.5%）。缺键的 run 连**图例项**都不出现（`series.need`），
  其余四条照旧。为此给 panel def 加了两个可选字段：`series[].fn`（派生线）/ `series[].need`（至少要有的键），
  以及 `tipExtra`（tooltip 额外行：`β_eff` / `dose_std %` / `Σ|r_aux|` / `|r_aux|/决策`，缺键不占位）。
  实测：`_e32r_reward_aborted` 图例 5 条（`低频奖励/局 53.63`）、tooltip 10 行；
  `_e32_noreward_aborted` / `ppo_v3_e3_long` 图例 4 条（无该线、无该图例项）；8 桶之和仍 100.000。
* **v1.12（2026-11-27，事故修复：`NaN` 把看板打成 500）** 症状：`ValueError: Out of range float values
  are not JSON compliant` ⇒ E30 那一页整个 500。根因：count 模式下 trainer 仍在写**已废弃**的
  `goal_bias_w_sum: NaN`，`json.dumps(..., allow_nan=False)` 一碰到就抛。修法（**读端兜住**，
  不等 trainer 改，因为正在跑的 run 每个 iter 都写）：
  - `check_progress_web.json_safe(obj)`：递归把 `NaN/±Inf → None`，两个 HTTP 服务的 `_json()` 都过它；
  - `_ints(lst, n)`：`class_hist` / `coins_hist` / `explore_counts` / `explore_avail` 转 int 时
    **非有限值当 0**（否则 `int(nan)` 又是一次 `ValueError: cannot convert float NaN to integer` ——
    这是回归测试抓出来的第二处）；
  - `meta_rows` 建的时候就 `json_safe` 一遍 ⇒ `goal_bias_w_sum` 这类字段显示 `—`（= 无此字段），
    不整页报错；
  - 回归脚本 `code/test_match/_nan_guard_check.py`：临时造一个含 NaN/Inf 的假 run（标量/dict/list/meta 四种位置），
    跑 9 条断言（payload 无非法值、`dumps(allow_nan=False)` 不抛、四个 HTTP 端点 200、
    E30 的 `/api/progress` 200 且 `goal_bias_w_sum` 变 `null`），打完自动删假 run。
    实测 **9/9 PASS**；E30 页面正常打开（5 行、无 NaN 文本、面板齐全）。
* **v1.11（2026-11-21 晚，用户要"详情窗里显示每一类的总释放次数"）** iter 详情窗加 **⑤ 每类累计释放次数 N**：
  24 个类逐个显示 `N`（累计释放）+ 本 iter `+n` + 当前 `f`，`N=0` 的类标色，脚注给 `N=0` 个数 / `ΣN` / `f` 口径；
  `f` 用本 run 记的 `explore_f`/`β_eps`/`f_shift`/`f_m` 现算（`inv` / `share` / `gauss` 三套，公式与
  `ppo_v3_train.explore_f()` 一致）。② 里另外补了按目标类的 **抽到局数 / 命中次数**（`goal_bias_n_draw/hit`）。
  数据侧：`payload_progress` 多带 `explore_counts` / `explore_avail`（都是 `train.jsonl` 里的**累计**值，
  与 `<run>/explore_counts.csv` 的 `n_cum`/`n_avail_cum` 逐位一致，e22c iter15 已核对）。
  顺带修一个真 bug：窗口的 `el.style.display` 之前写的是 `"block"`，把 CSS 里的 `.rdet{display:flex}`
  内联覆盖掉了 ⇒ 内容超过 `max-height:90vh` 时**根本滚不动**（body 高度=内容高度、窗口外溢）。
  改成 `"flex"` + `.rdet-body{min-height:0}` ⇒ 现在窗口内部正常滚动（实测 clientH 598 / scrollH 996）。
* **v1.10（2026-11-21 晚，顺手修了一个真竞态）** `registry.payload()` 是"先 `configure(params)`
  把参数塞进共享实例的 `self.p`，再调 `view()/cards()` 读它"，而 server 是多线程 + 后台还有 5 s 一次的
  预热线程会拿**空参数**算同一个实例 ⇒ 两者交错时 `view()` 会拿到空参数、把 iframe 指到"最新的 run"
  而不是 URL 里 `p_run` 指定的那个（表现：网页刚打开时 PPO 页偶尔显示别的 run、连带把我加的浮层刷掉）。
  现在同一来源的 `configure → 读` 加了一把**按来源分的可重入锁**。
  实测：3 线程（run=A / run=B / 空参数预热）各打 40/40/60 次，**旧版串台 2/80，新版 0/80**；
  浏览器里连开 3 次 `#s=ppo_train&p_run=ppo_v3_e14_g099_goal_anneal`，iframe `src` 三次都正确。
* **v1.9（2026-11-21 晚，用户要"goal-bias / explore 也画到右下那排图里"）** 右下 canvas 图区新增 3 张：
  **目标条件探索 goal-bias（p_eff / η_scale）**、**低频动作奖励 explore（β_eff / ε_used）**、
  **探索剂量 dose（%，dose_ratio / dose_std + 目标带 10–25 两条虚线）**；见 §3.3。
  面板定义仍是一个数组（`PANELS`），新增可选字段 `band: [lo, hi]`（`drawPanel` 里画完网格后叠虚线 + 标数值）。
  另加 `hideEmptyPanels()`：某张图要的列在这个 run 里一个都没有 ⇒ 整块隐藏（早期臂不再多三个空框；
  实测 e3_long 显示 11 张、e22b 显示 14 张），`自定义指标` 那块永远留着。
* **v1.8（2026-11-21 晚，用户要求"详情窗也点外面就关"）** iter 详情窗补上**点窗口外面自动关闭**
  （和"点数字"的小窗一致）：图表区 / 卡片 / 侧栏… 任意非窗口区域一点就收；点窗内（看内容、拖滚动条）
  不关；点行内可点数字 ⇒ 先关详情窗、只留桶内明细。实现用**事件对象本身**（`DET.skipEvt`）放行
  "点表格行"那一次点击，不用计时器 ⇒ 同步连点也不会误判。
  顺手修了个真 bug：`Esc` 原来只挂在"点数字"浮层的 `keydown` 上，而那个浮层**可能从没被创建过**
  ⇒ 从没点过数字时 `Esc` 关不掉详情窗；现在详情窗自己挂 `keydown`。
* **v1.7（2026-11-21 晚，用户要"点行 ⇒ iter 详情窗"）** 数字表里**点行的任意位置**弹出该 iter 的详情窗
  （宽 560 px、可滚动、跟随该行；再点同一行 / `Esc` / `×` 关闭），内容见 §3.2：
  ① 金币（p10/p50/p90 + ≥90 占比 + 5 桶直方图 + 90/200 两条门票虚线）② goal-bias 状态 + p_eff/η 折线
  ③ explore 状态 + β/dose 折线（剂量那张带 [10,25] 目标带）④ 该 iter 抽到的目标类（按类名，CSV 优先）。
  数据侧只"多记/多带"：`ppo_v3_collect` 每局多算 `coins_hist`（5 桶），`ppo_v3_train` 逐 iter 求和；
  `payload_progress` 多带 `coins_hist` / `goal_games`（读 `goal_bias_games.csv`，带 mtime+size 缓存）/
  `meta_rows`（字符串·字典型字段）。缺字段整块降级、不报错。与 v1.6 的"点数字"用 `stopPropagation` 隔离。
* **v1.6（2026-11-21 晚，用户要"点数字看桶内明细"）** 数字表里 8 个聚合百分比列
  （HOLD/建/拆/升L1/升L2/类13/闪/其他）都变成**可点**：点一下在数字旁边弹出该 iter 的逐类小表
  （类号 / 名称 / 次数 / 占决策% / 占桶%），0 次的类显示灰行；再点/点别处/Esc/滚出视野就收起。
  实现：`payload_progress` 多带 `class_hist`（每 iter 的 24 类原始计数，和 `rows` 对齐，**不新增列**
  也不污染"自定义指标"下拉）；前端 `app.js` 的 `BUCKETS` + `toggleBucketPop/refreshBucketPop`，
  `style.css` 加 `.bk`/`.bpop` 样式。浮层挂在 `body` 上（`position:fixed`）不被表格 `overflow` 裁掉，
  面板 3 s 刷新时会**就地重算内容**而不是关掉；滚动时跟随锚点、锚点滚出视野才关。
* **v1.5（2026-11-21 晚，用户要"再加一列其他动作%"）**
  行为构成那一排现在**铺满 24 类**：新增 `其他% = ch[18..22]/d`（EMP 18 / 偏转 19 / 急避 20 /
  基地产速 21 / 基地产蚁 22 —— 原来没单列的那 5 个类），面板列变成
  `… 建% 拆% 升L1% 升L2% 类13% 闪% 其他% 闸门`，"行为构成"图也加一条 `其他`；
  `--list` 的 run 列表 / iter 表 / 曲线同步（字段 `other_pct` / `calc.other_pct`）。
  并写进 §5.8 一条**恒等式**：`HOLD + 建 + 拆 + 升L1 + 升L2 + 类13 + 闪 + 其他 == 100%`
  （实测 e3_long iter149 = 100.000、e6a iter79 = 100.000）—— 以后加列先看这个。
* **v1.4（2026-11-21 晚，用户/父会话定稿口径）**
  1. **删掉"生产系"这个伪维度**：分类维度只能是**目标塔型等级**（L1/L2），生产只是其中一支。
     面板列改成 `… 拆% 升L1% 升L2% 类13% 闪% 闸门`（`升L1%`=目标塔型<10、`升L2%`=≥10、
     `类13%`=歧义单列且**不计入** L1/L2，三者之和 = 原 `升级%`）；`--list` / 曲线 / 行为构成图同步，
     key 改成 `calc.upgrade_{l1,l2,ambig}_pct`。
  2. **§5.8.1 写清两个数据源**：训练侧 `class_hist` 只有类号 ⇒ 必然带歧义列；
     对局日志的 `UPGRADE_TOWER(tower_id, child_type)` 的 `child_type` 直接可判等级 ⇒ 不需要混合列。
  3. **B 落地**（`upgrade_trans_hist`）：`ppo_v3_collect` 记 `(父塔型, 子塔型)` 直方图 + 三个互斥桶
     `upg_l1/upg_l2/upg_producer_root` + 自检 `l1+producer_root+l2 == sum(class_hist[1:16])`；
     `--no-upg-hist` 可关（关掉时 train.jsonl 键集合不变）；冒烟实测通过（见 §11 ⑦）。
     C/D **暂缓**（会破历史 ckpt 兼容，而 E6a/E6b 对照正在跑）。
  4. **更正一条旧结论**：E3 "二级升级 100% 是 PRODUCER_FAST" 是误读 ——
     真相是 **E3 一次二级升级都没有**，那 83 次类 13 全是 `BASIC→PRODUCER`（L1，60 金）；
     单个更强的说法：**我们的 AI 只把 BASIC 变成 Producer，从不升级到二级**（见 §11 ⑧）。
* **v1.3（2026-11-21 晚，用户指出"Producer 也是一级塔"）** 修正 v1.2 的口径错误：
  - v1.2 把类 13/14/15 全算成"升二级"，但 `PRODUCER(4)` 是**一级塔**（README 塔表 + `TOWER_UPGRADE_TREE`），
    而且 24 类空间**没有** `BASIC→PRODUCER` 的独立通道 —— 它被 `tower_type_to_class()` 并进类 13。
    所以类 13 = `basic→Producer`（一级）或 `Producer→Producer+`（二级），`class_hist` 分不开；
  - 改成三个桶（当时叫 `升1级/升2级/生产系`，v1.4 又把"生产系"正名为"类13（歧义）"）；
  - 附录 §11 记录了"为什么少一个通道"的完整证据链（这是个真 bug，能力没丢、语义丢了）。
* **v1.2（2026-11-21 晚，按用户要求）** PPO 的 `升级%` 拆成 **`升1级%` / `升2级%`**（basic = 0 级）：
  - `check_progress_web._class_pcts()` 新增 `calc.upgrade1_pct`（类 1/5/9）和 `calc.upgrade2_pct`
    （其余 2..15），`build_table` 把它们加进列；依据见 §5.8（引擎 `Tower.level` + 通道表）；
  - `progress_web/app.js`：数字表把 `升级%` 换成这两列（表头 hover 有解释），
    "行为构成"对数轴图也拆成 `升1级 / 升2级` 两条线；表格下方小字注明口径；
  - `code/dash`：`--list` 的 run 列表与 iter 表同样拆列，`ppo_train` 曲线列表去掉合并的
    `upgrade_pct`、换成 `upgrade1_pct/upgrade2_pct`（`_common.UPG1_CLASSES/UPG2_CLASSES` 复用同一口径）；
  - `check_progress.py` 命令行**没动**（仍显示合并后的升级%）。
* **v1.1（2026-11-21 下午，按用户/父会话反馈修 3 个缺口）**
  1. PPO 页改成**原版面板**（`view()` + iframe + `/ppo` 路由），不再是我自己写的 12 张单指标小图；
  2. "最后写入"取 status.txt / az_progress / ladder_logs 三处最新 mtime，TTL 1 s（之前只看 status.txt，
     没有它的批次会落后好几分钟）；
  3. 没有 `status.txt` 的批次从 `az_progress_seed*.txt` **推断** done/in-flight/进度/ETA/回合，
     UI 标『数据源 = az_progress（推断，无 status.txt）』（之前显示"进度未知"）；
  4. "正在跑"改成三档：≤2 min 运行中 / 2~10 min 可能卡住（黄）/ >10 min 空闲（灰）。
* **v1.0（2026-11-21 中午）** 首次落地：五个来源 + 注册表 + `--list` + 网页。

---

## 11. 附录：为什么 24 类空间少了一个"生产塔"通道（证据链）

> 用户提问："PRODUCER 不在通道表是什么情况？不会是有 bug 吧"、"PPO 完全关掉了意图解码，
> 理论上升级/其他动作和网络输出通道应该一一对应，不应该缺一个？" —— **对，这是个真 bug。**

**① 需要一一对应的东西有多少个？**

`TOWER_UPGRADE_TREE`（`Ant-Game/SDK/utils/constants.py:185`）：

```
BASIC    → HEAVY, QUICK, MORTAR, PRODUCER          （4 个一级塔，含 Producer）
HEAVY    → HEAVY_PLUS, ICE, BEWITCH
QUICK    → QUICK_PLUS, DOUBLE, SNIPER
MORTAR   → MORTAR_PLUS, PULSE, MISSILE
PRODUCER → PRODUCER_FAST, SIEGE, MEDIC
```

升级跳转（父类型 → 直接子类型）共 **4 + 3×4 = 16** 个。

**② 类空间给了多少个槽？** 24 类里：1 个建塔（类 0）+ **15 个升级（类 1..15）** + 1 个降级 +
4 个超武 + 2 个基地升级 + 1 个 HOLD = 24。⇒ **升级槽 15 < 升级跳转 16**，必然少一个。

**③ 少的是哪个？** `decoder.CHANNEL_TO_TOWER_TYPE` 的 1..15 依次是
`HEAVY, HEAVY_PLUS, ICE, BEWITCH, QUICK, QUICK_PLUS, DOUBLE, SNIPER, MORTAR, MORTAR_PLUS,
PULSE, MISSILE, PRODUCER_FAST, PRODUCER_SIEGE, PRODUCER_MEDIC`
—— 战斗三支都是"根 + 3 孩子"（4 个各占一格），生产支只剩"3 个孩子"，
**根 `PRODUCER(4)` 没有槽**。所以缺的正是 `BASIC → PRODUCER`。

**④ 现在怎么糊过去的？** `ppo_v3_pos.tower_type_to_class()`（`ppo_v3_pos.py:208`）：

```python
m = {int(t): int(c) for c, t in CHANNEL_TO_TOWER_TYPE.items()}
m.setdefault(int(TowerType.PRODUCER), 13)   # PRODUCER 无位置网通道 ⇒ 归 13（官方同口径）
```

于是 **类 13 对应两个不同 op**：
* 选中类 13 且落在我方 `BASIC` 塔上 ⇒ `direct_child_class(BASIC, 13)` 返回 `PRODUCER(4)`
  ⇒ `UPGRADE_TOWER(tower_id, 4)` = **升一级塔（60 金）**；
* 选中类 13 且落在 `PRODUCER` 塔上 ⇒ 返回 `PRODUCER_FAST(41)` ⇒ **升二级塔（200 金）**。

`decode_action`/`rule_position` 的口径是"升级 = `(tower_id, **直接子类型**)`"（意图解码已关），
所以关掉意图解码不但没有消除这个别名，反而把它变成了"同一个类号、取决于落在哪座塔上"。

**⑤ 副作用清单**

| 影响 | 说明 |
|---|---|
| **能力** | 没丢：`basic→Producer` 仍能执行（走类 13），PPO 也确实在造生产塔 |
| **策略语义** | 丢了：模型**无法区分**"造一个生产塔"和"把生产塔升级"，两者共用一个 logit ⇒ 先验/熵/信用分配混在一起 |
| **统计（旧 run）** | `class_hist[13]` 混合 L1/L2 ⇒ 本文档 §5.8 只能单列『类13（歧义）』；**新 run 已可精确拆开（见 ⑦ B）** |
| **特征** | `fireable_features.FIREABLE_CHANNEL_TO_TOWER[13] = PRODUCER_FAST` ⇒ 成本/可负担特征按 200 金算、且要求 `41 ∈ TOWER_UPGRADE_TREE[塔型]` ⇒ 场上只有 BASIC 时它判**不可买**，而 `available_classes` 判**可用**（特征与可用性打架）。只在开 `AZAI_FEAT_FIREABLE` 时影响（现役 42 维特征没开） |
| **可用性证据** | `docs/diag_upgrade_availability_20261122.md`：类 1/5/9/**13** 在 16 局里各出现 4009 次（=49.3%，**恒同时出现**，因为同一座 BASIC 塔同时解锁），而 14/15 **从未可用** —— 正是"13 被当成生产支入口"的直接证据 |

**⑥ 修法菜单**

| 方案 | 成本 | 后果 | 状态 |
|---|---|---|---|
| **A. 只做文档 + 统计单列** | 0 | 不改动作空间、旧 ckpt 全兼容；"造/升生产塔"仍共用 logit | ✅ 已做 |
| **B. 采集端记真实跳转** | 小（只动 `ppo_v3_collect`/`ppo_v3_train`） | 从下个 run 起**精确**拆开 L1/L2，不动动作空间、**不破任何历史 ckpt** | ✅ **已落地（⑦）** |
| **C. 修成真 1:1**（16 跳转 ↔ 16 槽） | 大 | 要么扩到 **25 类**（head 变宽 ⇒ 旧 ckpt 不能续训），要么把某个冷门类让给 `PRODUCER`（改旧 ckpt 15 号通道语义） | ⛔ 暂缓 |
| **D. 按"父塔型"重编码** | 更大 | 最干净，但要重训 | ⛔ 暂缓 |

> **C/D 为什么暂缓**：两者都会让**历史 ckpt 不能续训**，而现在正在做 E6a / E6b 的对照
> （`ppo_v3_e6a_scratch_noexplore` 等臂还在跑），此刻换动作空间会把对照打断。等这批对照出结论再议。

**⑦ B 已落地（2026-11-21，`code/my_ai/az_intent/ppo_v3_collect.py`）**

* **记什么**：apply 之前读父塔型（`state.tower_by_id(op.arg0).tower_type`），
  和 op 的 `arg1`（`child_type`）组成 `(父塔型, 子塔型)` 直方图 `upg_trans_hist`
  （键 `"父:子"`，如 `"0:4"` = `BASIC→PRODUCER`）；每 iter 一行写进 `train.jsonl`。
* **三桶计数**（互斥，便于和看板对齐）：
  `upg_l1`（目标 < 10、且不是生产根）＋ `upg_producer_root`（`BASIC→PRODUCER`，就是被类 13 兼任的那一跳）
  ＋ `upg_l2`（目标 ≥ 10）＝ `upg_cls_hits`（`sum(class_hist[1:16])`）。
* **自检**：每局算 `upg_hist_mismatch = upg_cls_hits − (l1 + producer_root + l2)`，
  iter 级累加；非零就打印 `⚠️ upg_trans_hist 自检失败`。**只统计、不改任何训练行为**。
* **开关**：默认开；`--no-upg-hist` 关（写 `AZAI_UPG_HIST=0` 让 worker 继承）。
  关掉时 `train.jsonl` **不出现** `upg_*` 键（键集合与老版本一致）。
* **实测**（1 iter × 2 局冒烟，`training_history/_tmp_upghist_smoke`，验完已删）：

  ```
  upg_trans_hist = {'0:1': 1, '0:2': 8, '0:3': 6, '0:4': 5}
  upg_l1 = 15   upg_producer_root = 5   upg_l2 = 0
  自检: 15 + 5 + 0 = 20 = sum(class_hist[1:16]) = 1+8+6+5  ⇒ mismatch = 0
  ```
  `--no-upg-hist` 那一轮：`upg_*` 键 = `[]`，且两轮 `class_hist` 逐位相同（同 seed）⇒ 统计确实零副作用。

**⑧ 一条要更正的旧结论（用户指出）**

> 之前记的"E3 的二级升级 100% 是 PRODUCER_FAST"是**误读**。

真相（用 B 的数据可直接验证，老 run 也能从 `class_hist` 反推）：
* `e3_long` iter149：`升L1 = 0.3088%`、**`升L2 = 0.0000%`**、`类13 = 0.2727%`
  ⇒ 那 83 次"类 13"**全是 `BASIC → PRODUCER`（L1，60 金）**，不是 `PRODUCER → PRODUCER+`。
* 也就是说：**E3 一次二级（L1→L2）升级都没有**；真正的战斗塔二级升级（SNIPER/HEAVY+/…）是 **0**。
* 更强的说法：**我们的 AI 只把 BASIC 变成 Producer，从不升级到二级。**
  （`e6a` 也一样的形态：`升L2 = 0`；`docs/diag_upgrade_availability_20261122.md` 里"11 个二阶 `UP_*`
  里只有 HEAVY 的 3 个孩子各可用 11 次、其余 8 个一次都没有"也指向"二阶在部署时基本不存在"。）

> 结论：**这不是"我们看错了"，而是 `CHANNEL_TO_TOWER_TYPE` 只有 15 个升级槽却要覆盖 16 个跳转**
> —— 枚举时把 `PRODUCER` 漏掉了，然后用 `setdefault(PRODUCER, 13)` 兜住。
> 能力上没坏（生产塔造得出来），语义/统计/特征上有偏差。现在：
> **新 run 用 `upg_trans_hist` 精确拆（B 已落地）**；老 run 只能 `L1 / L2 / 类13(歧义)` 三列；
> 对局日志走 `child_type`，天生干净。
