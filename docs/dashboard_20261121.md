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
| **总览** `overview` | "正在跑 N 训练 + M 批次" + 每个在跑的 run/批次一张卡 | ①正在训练的 run ②正在跑的对局批次 ③最近 10 条完成的实验 | — | 一屏看完"现在在跑什么 + 刚跑完什么" |
| **PPO 训练** `ppo_train` | run 数 / 选中 run 的 iter+hold+ent+loss / 进度% | ①run 列表（35 个，18 列） ②选中 run 最近 100 个 iter | 12 条：`loss_pi / entropy / hold_pct / 建% / 拆% / 升级% / 闪% / clip_frac / approx_kl / decisions_per_s / wall_iter_s / r_sum_per_game` | 统计口径**直接复用** `check_progress.py` 的 `resolve_total()/stats()` |
| **对局批次** `ladder` | TAG 数 / 每个在跑的批次 / 选中批次的 AI0 胜负与 Δhp / 无效局 | ①最近 40 个 TAG（共 431 个目录） ②选中 TAG 的逐局结果（token/座位/胜负/verdict/回合/hp） | 每局 Δhp 柱状 + 每局回合数柱状 | 胜负从逐局 `RESULT` 重算，**不用 status.txt 的 W/L** |
| **H2H 评估** `h2h_eval` | 结果文件数 / 显著赢 / 显著输 / 最近一次 | ①`match_results/*.json` 一行一个（84 条） ②选中文件的 per-seed | 同一对照组下的 A 胜率演变（15 次） | 同时收 `h2h`（镜像 A/B）和 `vs_rule`（打外部 AI）两类 json |
| **实验日志/文档** `docs_log` | 文档数 / experiment_log 条目数 / 待填 result 数 / 最新实验 / 最新文档 | ①experiment_log 条目（993 条，可搜索） ②`docs/*.md`（463 篇，按 mtime） | — | 选中文档在"文本块"里原样渲染 markdown（不解析排版） |

真实数据举例（2026-11-21 14:31 时）：

* **总览**：`正在跑 0 训练 + 1 批次`；卡片 `批次 · M35_K2_PINK3 / 进度未知 / ETA — · 最后写入 25s 前 · 进度文件 8 个`；
  表里"正在跑的对局批次（1 个）"只有这一行。
* **PPO 训练**：选中 `ppo_v3_e3_long` → 150/150 iter，hold 46.4%，ent 0.455，loss_pi 0.0013，ckpt 15 个；
  曲线 12 张（策略熵从 0.79 单调降到 0.41 一眼可见）。
* **对局批次**：`M32_PPO_VS_TRUABASE` 16/16，逐局 16 个日志、有效 16、AI0 4W/12L = 25.0%、Δhp −5.12。
* **H2H 评估**：`m34_e3_iter150.json` A 胜率 75.0%（24W/8L），Wilson [57.9, 86.7]%，Δhp +8.09±2.00，
  配对 10/4/2/0，`pos_a=s1hp`；卡片"显著赢 24 份 / 显著输 16 份"。
* **实验日志**：`m34_E3_long_150iter`（commit `465ae84` dirty 4 files，exit 0，用时 33382s，result 待填）。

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
5. **"正在跑"的判据**：该任务的关键文件最近 **10 分钟内有写入**（训练看 `train.jsonl`，
   批次看 `progress/<TAG>/` 目录里**最新一个文件**的 mtime——`status.txt` 不一定存在，
   有些批次从头到尾只写 `az_progress_seed*.txt`；目录 mtime 只在新建文件时变，追加内容不改它）。
   超过 10 分钟只标黄（stale），不当成跑完。
6. **PPO 的 iter/ETA 与 `check_progress.py` 是同一套算法**（直接 import 它的 `stats()`），
   所以网页和命令行不会出现两个数。总 iter 数在跑完前来自 `training_history/runs/*/cmd.txt` 的 `--iters`。

---

## 6. 性能（430 个 progress 目录 / 2600+ 逐局日志 / 463 篇文档）

* **所有文件读取按 `(path, mtime, size)` 缓存**（`code/dash/cache.py` 的 `cached()`）：
  文件没变就直接用上次的解析结果。
* **目录列表按 TTL 缓存**（`dir_entries/list_files`，默认 3~10 s），用 `os.scandir` 一次拿到
  类型/mtime/size —— 不用对每个条目再 `stat`（`match_results/` 顶层有几千个条目，
  逐个 `Path.is_file()` 能吃掉 100 ms）。
* **`training_history/progress/` 的 431 个目录只 stat 最近改动的 40 个**（按目录 mtime 排序，
  `_common.status_index(limit)`），其余折叠不读；表格里还写了一句"其余历史目录折叠"。
* **逐局日志只读尾巴**（`tail_bytes(..., 64KB)` 里找 `RESULT` 行），`az_progress` 只读最后 4 KB。
* **聚合结果 memo**（3~5 s TTL）：`h2h_records / ppo_runs / doc_pages / experiment_entries`，
  因为一个 payload 里 cards/tables/series 会各要一次。
* **后台线程每 5 s 预热**"正在跑"的部分（总览 + 卡片），让 HTTP 走缓存。

实测（`curl -w %{time_total}`，缓存热了以后，2026-11-21 14:30）：

```
overview   0.016 s   7.7 KB      ppo_train  0.007 s   50 KB
ladder     0.021 s  16.7 KB      h2h_eval   0.004 s   35 KB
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
* **`status.txt` 缺失的批次**（例如只写 `az_progress` 的 `M35_K2_PINK3`）：`done/total` 显示"进度未知"，
  但"正在跑"和"逐局回合/HP"仍能显示（后者来自 `az_progress` 尾巴）。
* **逐局表只看最近 64 个日志**（`TOP_LOGS*4`），更早的局请用原始路径去 grep。
* **加/删来源文件后要重启服务**（import 只做一次）。前端 HTML 是 server.py 里的字符串，
  改完也要重启（不是 HMR）。
* **`check_progress_web.py`（上一个 agent 的 PPO 专用面板）保持原样不动**：`check_progress.py --web`
  行为不变（已回归测试 `-n` 与 `--web` 都正常）。两个页面并存，但**日常入口统一用 `code/dash.py`**。
* 页面没有鉴权，默认只绑 `127.0.0.1`；要给别的机器看就 `--host 0.0.0.0`（自己注意）。
* 时间一律**本地时间**；mtime 是文件系统给的，批次的"最后写入"取目录内最新文件。

### 为什么没有改造 `check_progress_web.py`

它是"PPO 专用"结构：`/api/runs` + `/api/progress?run=`，`app.js` 37 KB 里全是 PPO 专属的列选择，
表格靠把 `train.jsonl` 每行展平成列（`calc.*` 派生列）。硬塞第二个来源（对局批次）会把
`app.js` 变成 if-else 森林。所以：**保留它**（`check_progress.py --web` 继续用），
新看板用"来源注册表 + 统一渲染"重写；PPO 那块的**统计口径**直接 import `check_progress` 的函数，
避免两套算法漂移。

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
     ● 跑 批次 · M35_K2_PINK3                进度未知
         ETA — · 最后写入 25s 前 · 进度文件 8 个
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

---

## 9. 文件清单

| 文件 | 行数 | 作用 |
|---|---:|---|
| `code/dash.py` | 187 | **唯一入口**：`--list` / `--watch` / `--check` / 起服务 |
| `code/dash/__init__.py` | 9 | 包说明 + `REPO` |
| `code/dash/cache.py` | 176 | `(path,mtime,size)` 缓存 / 目录列表 / 尾部读取 / memo |
| `code/dash/registry.py` | 106 | 来源自动发现 + 实例管理 + `payload()` |
| `code/dash/server.py` | 673 | `http.server` 路由 + JSON API + **内联单页前端**（CSS/JS/SVG） |
| `code/dash/sources/base.py` | 153 | `Card/Table/Series/Text/Param` + `Source` 协议 + `@register` |
| `code/dash/sources/__init__.py` | 7 | 说明"加一个文件就多一个来源" |
| `code/dash/sources/_common.py` | 500 | 公共解析器（status.txt / RESULT / az_progress / H2H json / train.jsonl / experiment_log.md） |
| `code/dash/sources/overview.py` | 138 | 总览来源 |
| `code/dash/sources/ppo_train.py` | 185 | PPO 训练来源 |
| `code/dash/sources/ladder.py` | 206 | 对局批次来源 |
| `code/dash/sources/h2h_eval.py` | 122 | H2H 评估来源 |
| `code/dash/sources/docs_log.py` | 97 | 实验日志/文档来源 |
| `docs/dashboard_20261121.md` | 本文件 | 用法 / 怎么加来源 / 口径 / 限制 / 验收 |
