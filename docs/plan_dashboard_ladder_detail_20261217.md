# 对局批次（ladder）加「点批次 → 看详情」浮层

2026-12-17。用户：对局批次能不能像 PPO 那样点进去看每个批次的详细信息 —— 类似 IDE 里看
`az_progress_seed*.txt` 的逐局进度日志，以及 `status.txt` 的总进度。

## 现状
* `code/dash/sources/ladder.py` 的 `tables()[0]` = 批次 TAG 表（TAG / 目录 / done / total / in-flight / …），
  前端 `renderTables` 的单元格只会 `esc(v)` 成纯文本，**行不可点**。
* 进度文件：
  * `training_history/progress/<dir>/status.txt`（~10 行：tag/total/done/W/L/now/elapsed/eta/inflight/最近完成…）
  * `training_history/progress/<dir>/az_progress_seed<token>_<tag>.txt`（每回合一行，最多 512 行、~45 KB；
    格式 `round=0 HP0=50 HP1=50 G0=50 G1=50 P0=[…] P1=[…]`，最后一行可能 `terminal winner=… rounds=… hp=[…]`）
  * 逐局正式结果在 `match_results/ladder_logs/<TAG>/<token>.log`（已有 `_games_table`）。
* `_common.az_progress_tail(path)` 只读最后一行（给 in-flight 的回合数/HP 用）。
* 注意 token 口径：az_progress 文件名带 `_<tag>` 尾巴（镜像批还带 `_p0/_p1`）⇒
  `_games_table` 里 `prog[name[len("az_progress_seed"):-len(".txt")]]` 拿到的 key 是 `10_<tag>`，
  和 `ladder_games()` 的 token（`10`）**对不上**（潜在 bug，这次顺手在详情里用正规的 token 归一化，
  不动 `_games_table` 的旧逻辑以免影响别处）。

## 设计
**保持现有 ladder 页（卡片/图/两张表）不动**，加一个浮层：

1. `Table` 加可选字段 `detail: str = ""`（`to_dict` 带出去）——ladder 的批次表填 `detail="ladder"`。
2. 前端 `renderTables`：`t.detail === "ladder"` 的行加 `class="rowlink" data-ltag=…`，点击 → `openLadderDetail(tag)`。
3. 新 API `GET /api/ladder_detail?tag=<TAG>[&token=<tok>]`（`server.py` do_GET 里一个分支，
   数据在 `_common.ladder_detail(tag, token)`）：
   * 不让 token 缺省时带正文（26 个文件 ~900 KB 太大）：只返回**清单**（token、文件、行数、大小、
     mtime/age、是否终局、round/rounds、hp、winner、最后一行）；
   * `token=` 时再返回该局 `text`（整份；上限 1 MB）。
   * 另给 `status`: {exists, text(原文), parsed(parse_status 的结果：total/done/elapsed_s/eta_s/inflight/recent…)}。
   * token 归一化 `_az_token(name, tag)`：去 `az_progress_seed` 前缀、`.txt` 后缀；
     再去掉 `_<tag>`（末尾或中间，镜像批留下 `8755100_p0`）。
4. 前端浮层 `#ldet`（`openLadderDetail(tag)`）：
   * 头：`批次详情 · <tag>` + 「刷新」+「关闭（Esc）」；
   * 汇总一行（done/total、in-flight、elapsed、ETA、状态）——来自 `status.parsed`；
   * **status.txt 原文**（`<pre>`）；
   * **逐局进度日志**：左列每局一行（token + round/rounds + HP + 终局/进行中 + 行数），点一局 →
     右栏 `<pre>` 显示该局 `az_progress_seed*.txt` 全文（滚到底 = 最新回合）；默认选 mtime 最新的一局；
   * 点背景 / Esc 关闭。
5. CSS 加 `.rowlink`、`#ldet`、`.ldpre` 等。

## 验证
* `python code/dash.py --check` 五来源正常；`/api/ladder_detail?tag=c099_runnerup_7_22_20261217`（当前那个批次）
  返回 status 原文 + 26 个文件的清单；`&token=19r` 返回该局逐回合文本（32 行那种 / 或数百行）。
* Playwright：ladder 页点批次表任意一行 → 浮层出现、status.txt 文本在、左列有 26 局、点某局右栏出现日志；
  Esc 关闭。
* 回归：非 ladder 的表格（PPO/overview）没 `detail` 字段 → 行不可点；ladder 的逐局结果表不变。
