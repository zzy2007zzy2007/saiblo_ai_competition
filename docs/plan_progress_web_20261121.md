# 计划：训练进度可视化（`code/check_progress.py` → 左表 + 右图 + 自动刷新）

日期：2026-11-21
背景：`code/check_progress.py` 是纯文本进度查看器，每看一次要重跑一次命令，看不到趋势
（速度/熵/行为构成/闸门随时间怎么变）。本计划把它升级成"能一直挂着看的面板"。

## 目标

1. 保留原来的命令行输出（不破坏肌肉记忆和脚本用法）。
2. 新增一个**可视化版本**：左边是和现在一样的数字表，右边是图表。
3. 两边都支持**持续刷新**，不用每次手动重跑：
   - CLI：`--watch [秒]`，原地清屏重绘。
   - Web：页面按间隔自动轮询后端，数据变了就重画。

## 非目标

- 不改训练代码、不改 `training_history/` 的写入格式。
- 不做远程部署/鉴权（只监听 127.0.0.1，本机看）。
- 不引第三方库（matplotlib/plotly/CDN 都不需要），保证 `python code/check_progress_web.py`
  在任何环境直接能跑；图表用手写 canvas 绘制。

## 方案

### 文件

| 文件 | 作用 |
| --- | --- |
| `code/check_progress.py` | 重构：把统计逻辑抽成 `resolve_total() / ckpt_list() / stats()` 供复用；新增 `--watch` 与 `--web` |
| `code/check_progress_web.py` | 零依赖 HTTP 服务（`http.server`）+ JSON API + 静态文件 |
| `code/progress_web/index.html` | 页面骨架（顶栏 / 左侧表 / 右侧图表 / tooltip） |
| `code/progress_web/style.css` | 深色主题，可切浅色 |
| `code/progress_web/app.js` | 轮询、渲染表、canvas 折线图、悬停十字准线 |

### 后端 API

- `GET /api/runs` → `{runs:[{name, age_s, iters, size_mb}]}`（按 train.jsonl mtime 倒序）
- `GET /api/progress?run=<name>` → `{ok, run, stats, total, ckpts, ckpt_count, cols, rows}`
  - `cols/rows`：把 train.jsonl 每一行**展平**成数值列（顶层标量 + 一层嵌套 dict，
    如 `gates.*`、`adv_thirds.*`；`probe/profile/class_hist*` 跳过，太大且是快照）。
  - 额外派生列（`calc.*`）：`hold_pct / build_pct / downgrade_pct / upgrade_pct /
    lightning_pct / decisions_per_game`，公式与 CLI 表格完全一致
    （建% = class0、拆% = class16、升级% = class1..15、闪% = class17，均除以决策数）。
  - NaN/inf 一律转 `null`，避免 Python 写出 JS `JSON.parse` 不接受的 `NaN`。
- 静态文件：`/`、`/app.js`、`/style.css`（`Cache-Control: no-store`，改完刷新即生效）。

### 前端

- 顶栏：run 选择器（带"x 分钟前 / N iter"）、行数、时间窗、刷新间隔（关/2s/5s/10s/30s）、
  手动刷新、主题切换、当前数据时间戳。
- 概览条：进度条 + iter/总 iter + 决策累计 + 最近速度 + 均速 + ETA + 状态（>10min 未更新标黄）
  + ckpt 数量/最新；局长度趋势（最早 3 iter vs 最近 3 iter）。
- 左：数字表，列与 CLI 一致（iter/rollout/update/决策/决策-局/ent/HOLD%/建%/拆%/升级%/闪%/闸门），
  表头 sticky、最新一行高亮、横向可滚动。
- 右：图表（canvas，2 列网格，各自独立滚动）：
  1. 耗时/iter（总/rollout/train）
  2. 吞吐（采样 vs 更新，log 轴）
  3. 策略熵
  4. PPO 诊断（clip_frac% / approx_kl×1000 / ratio_p99）
  5. 行为构成（HOLD/建/拆/升级/闪 %）
  6. 局长度（决策/局）
  7. 奖励与强度代理（r_sum/局、G_abs_mean、dmg/局、coins_p50）
  8. loss/grad（loss_pi×1000、grad_norm、loss_v）
  9. 闸门 gates_pass（0-7 阶梯）
  10. 内存（rss_total_peak / buffer / mem_avail_min）
  11. 自定义指标（下拉框选任意数值列，方便临时查东西）
- 交互：任意图里悬停 → 所有图同步十字准线 + 该图 tooltip 显示各序列在该 iter 的值；
  图例显示"当前值"（悬停时显示悬停点的值）。
- 自动刷新：`setInterval`，只在 `rows.length` 变化时重画图表（避免闪烁），
  失败时顶栏状态变红并显示错误，不清空已有数据。

### 兼容

- 只读：与训练进程无写冲突（`train.jsonl` 最后一行可能写一半，`_load` 已容错）。
- `python code/check_progress.py` 输出保持原样；新增参数 `--watch [秒]`（默认 5）、`--web [其余参数]`。

## 验证

1. `python code/check_progress.py -n 3` 输出与改动前逐字一致（用当前正在跑的 `ppo_v3_e3_long` 比）。
2. `python code/check_progress.py --watch 3` 能原地刷新、Ctrl+C 正常退出。
3. 起 web 服务 → 用 playwright 打开截图核对：左表数字与 CLI 一致、11 张图画出来、
   悬停有 tooltip、无 console 报错；等一个 iter 落盘后确认自动刷新会更新。
4. 切换 run、切时间窗、切自定义指标、切主题都正常；窗口缩放后 canvas 不留模糊。

## 风险

- 轮询间隔太短 + 大 run：单次 payload ~200-400KB，本机可忽略；间隔默认 3-5s。
- 端口占用：默认 8765，冲突时 `--port` 指定。
- Windows 下 `webbrowser.open` 偶尔慢，不影响服务启动。

---

# 实现结果（2026-11-21，已跑通）

## 用法

```bash
# 1) 可视化面板（推荐，跑长跑的时候一直挂着）
python code/check_progress.py --web                 # 自动开浏览器 http://127.0.0.1:8765/
python code/check_progress_web.py --port 8800 --no-open
python code/check_progress_web.py training_history/ppo_v3_e3_long

# Windows 上双击也行（会开个黑窗口，关掉窗口 = 停止面板）
code\progress_panel.bat
code\progress_panel.bat --port 8800 training_history\ppo_v3_e3_long

# 2) 命令行，原地刷新（不用反复敲命令 / 外层套 while true）
python code/check_progress.py --watch 5             # 每 5s 清屏重绘，Ctrl+C 退出

# 3) 老用法不变，一次性输出
python code/check_progress.py -n 12
```

> 注意：不要用"agent 的后台 job"长期挂面板 —— 实测两次都在会话空闲后被回收
> （`exit code 1`、日志里连 traceback 都没有，说明是被外部终止而不是程序崩了）。
> 要长期看就在自己的终端里跑，或者用 `code\progress_panel.bat` 双击；
> 它纯只读，重启/关掉都不影响训练，丢了随时再开。

![面板（深色）](img/progress_panel_20261121.png)

## 实际做了什么

1. `check_progress.py` 里把统计逻辑抽成 `resolve_total() / ckpt_list() / stats(run, rows, total)`，
   CLI 和 web 两个入口共用同一套口径（不会出现"命令行说 82%、网页说 80%"）。
2. 顺手修了总 iter 数的识别：原来只按 `runs/<stamp>_<run名>` 的目录名后缀找 `--iters`，
   而实际跑长跑时目录名是 `20261121_035658_m34_E3_long_150iter`（和 `ppo_v3_e3_long` 对不上），
   于是永远显示"总数未知 / 没有 ETA"。现在多认一路：读 `cmd.txt` 里 `--out-dir` 的末段，
   对上就用。改完后当前 run 立刻显示 `125/150 (83.3%)` + ETA。
3. 新文件：`check_progress_web.py`（HTTP + JSON）、`progress_web/{index.html,style.css,app.js}`
   （前端，手写 canvas，零 CDN/零第三方依赖）。图表里"行为构成 (%)"用**对数轴**
   （固定 0.01%–100%）：HOLD ~46% 和 升级 ~1% 差两个量级，线性轴上小类全贴在底线上；
   0 值（例如禁闪电阶段）画在 0.01% 这条底线上，tooltip 里仍是真实的 0。
4. 页面：顶栏（run 选择 / 行数 / 时间窗 / 刷新间隔 / 主题 / 状态）+ 6 张概览卡
   （进度条、决策数、ETA、状态、ckpt、局长度）
   + **左侧只有数字表**（12 列，默认跟随最新行；点行 → 右侧明细切到那一 iter）
   + **右侧上方「iter 明细」**（该 iter 全部 133 个指标，可筛选、可隐藏空值、可折叠；
     点表格行会自动展开）
   + 右侧下方 11 张图（耗时、吞吐 log 轴、熵、PPO 诊断、行为构成、局长度、奖励/强度、
     loss/grad、闸门、内存、自定义指标）+ 悬停十字准线 / tooltip / 图例显示当前值。
   **局长度**和**策略熵**这两张图带一条最小二乘**虚线趋势线**，标题右侧显示斜率
   （`/iter`，按要求只给这两张）。拟合**只用当前时间窗内的点**：切到"最近 30"看到的就是
   最近 30 iter 的斜率（例：某 run 全程熵斜率 −0.0021/iter，但最近 30 iter 是 +0.0008/iter，
   说明熵是早期掉下来的、最近其实平了）。
5. 自动刷新：`/api/progress` 轮询（页面可切 关/2s/3s/5s/15s/30s），标签页标题也带进度百分比。
   **数据没变时不动 DOM**（只刷新卡片里的 age/ETA）：否则每 3s 重建一次 tbody 会让"点行"
   和悬停被打断（playwright 实测会报 element is not stable / detached）。

## 验证记录

- `python code/check_progress.py -n 3`：输出格式与改动前一致（只多了总数/ETA，因为第 2 条修了 bug）。
- `--watch 1` 跑 4 秒：日志里 7 次清屏 + 7 份完整报告 ⇒ 原地刷新正常。
- `--web` 经 `check_progress.py` 委托启动正常；`/`、`/style.css`、`/app.js`、`/api/progress`、
  `/api/runs` 均 200；不存在的 run 返回 404 + JSON error。
- 浏览器实测（playwright）：11 张图全部绘制、悬停 tooltip/十字线/图例联动正常、
  点行 → 右侧明细 133 项、明细折叠/展开（241px ↔ 36px，图表区 562px ↔ 767px）、run 切换
  （124 iter → 另一个 20/20 已完成的 run）、时间窗 30/全部、行数全部、自定义指标、深/浅主题、
  窄屏单列，**console 无报错**。
- 训练当时正在跑，页面每 3s 轮询，实测 iter 123 → 124 → 125 → 126 自动跟进（标题同步变化）。
- 布局改过一次：明细原来在左下，2026-11-21 按用户要求挪到右侧（图表上方），左侧只留数字表。

## 已知取舍

- payload 是整份 `train.jsonl` 展平后的矩阵（123 iter × 133 列 ≈ 150KB），不传 `probe`/`class_hist` 原始数组；
  如果以后 run 有几千 iter，需要改成只传新增行（现在是全量，简单优先）。
- 数字表默认跟随最新行（自动滚到底），点选某行后固定看那一行。
- 图表时间窗是"最近 N 个 iter"，不是按时间。
- 行为构成的对数轴底固定在 0.01%，低于它的值会被画在底线（tooltip/图例仍是真值）。

## 顺带发现的一个数据坑（2026-11-21）

`training_history/ppo_v4_e4_ban_release/train.jsonl` 里有 **40 行、iter 编号是 `0..19` 然后又是 `0..19`**：

```
20261121_021026_m34_E4a_ban17_20iter : ... --ban-classes 17 --iters 20 --out-dir training_history/ppo_v4_e4_ban_release
20261121_025802_m34_E4b_release_20iter: ... --resume training_history/ppo_v4_e4_ban_release/iter0020.pt --iters 20 --out-dir training_history/ppo_v4_e4_ban_release
```

两段训练写了**同一个 out-dir**，而 resume 后 iter 计数是从 0 重新开始的（没有 `--start-iter` 之类的接续），
所以这个 run 的曲线其实是两段拼起来的，x 轴会"倒回"一次。CLI 表格里也是同样表现（不是面板引入的问题）。

面板的处理：检测到 iter 编号回退就在图上画一条橙色竖虚线，并在左下角提示
"iter 编号回退 N 次（这个 run 的 train.jsonl 有多段）"。如果以后想让这种续跑更干净，
要么给 `--out-dir` 换目录、要么在训练脚本里支持从 ckpt 续 iter 编号。


