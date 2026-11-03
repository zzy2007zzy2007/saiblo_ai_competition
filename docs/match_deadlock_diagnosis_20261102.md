# 对局"死锁"诊断 —— 实为「夜间休眠 + 超时误触发」（2026-11-02）

结论先行：**不是死锁**。证据是"整批 stderr 在 01:37 同一时刻停住"——死锁是各局各自卡（不同时间停），
单点冻结（同一时刻停）只能是机器休眠。醒来后超时/看门狗把**休眠时间算成"已运行时间"**，误判超时 →
整批被 kill → 无 RESULT → 重试。下面给代码证据。

## 1. 超时用的钟：墙钟还是单调钟

| 位置 | 超时 | 用的钟 | 休眠后是否误触发 |
|---|---|---|---|
| `match_via_sdk.ProcIO.read`（单回合读 move，300s）| `MVS_TIMEOUT_SECONDS` | **`time.monotonic()`**（:462,:471）| 会（见 §2）|
| `_tmp_ladder` 总时长超时（2h）| `LADDER_TIMEOUT=7200` → `proc.wait(timeout=7200)`（:527）| **`time.monotonic()`**（`subprocess._time=time.monotonic`，已在本机 Python 3.13 实测）| 会 |
| `_tmp_ladder` 看门狗 stall（`--watchdog-stall-min`）| stall_min | **`time.time()` 墙钟**（:460 `now=time.time()`；idle=now-last_advance）| **必会**（墙钟必然走）|
| `runnerup_oracle` / `az_bridge_ai` 的 oracle/决策计时 | 10s / 决策计时 | `time.monotonic()` | 会（仅计时/超时）|

→ **match_via_sdk 的读超时已经是单调钟**（不是 `time.time()`）；唯一用墙钟做超时判定的，是
ladder 看门狗的 stall 检测。

## 2. 关键：Windows 上 `time.monotonic()`（QPC）休眠期间也走

父任务假设"单调钟休眠不涨"——**在 Windows 上不成立**。本机实测
`time.get_clock_info('monotonic') = QueryPerformanceCounter()`。QPC 基于 invariant TSC / HPET / ACPI-PM
这三类"always-on"硬件计数器，S3 休眠期间**继续计数** ⇒ 休眠 7h 后 `time.monotonic()` 也涨了 7h。

所以醒来第一刻 `monotonic() > deadline` 立即成立：
- `match_via_sdk` 的 300s 读超时 → 抛 TimeoutError → 局判 `verdict=timeout`（有 RESULT 行）。
- `_tmp_ladder` 的 7200s → `proc.wait` 抛 TimeoutExpired → `proc.kill()` **整局，无 RESULT**（:528-538）
  → `--retry-invalid` 从 round 0 重跑。**这正是"7 小时无 RESULT + 重试"。**

主杀手是 7200s 总时长超时（kill 后无 RESULT）；看门狗（若开了 `--watchdog-stall-min`）用墙钟，必定也误杀。
三者叠加 ⇒ 整批夜里白跑。

## 3. 最小修复

"改单调钟"**无效**（读超时和 7200s 已经是单调钟）。要修的是**把休眠时间从超时里剔除**：每个超时
轮询循环里记录上次采样，若**相邻两次采样的钟差超过"单次迭代不可能达到"的阈值**（如 >60s），判定
"进程被冻结过（休眠）"，把 deadline / 看门狗基线**重置到当前时刻**，不把冻结段算进超时。

具体三处（都是小改动，不动引擎）：
1. `_tmp_ladder`：把 `proc.wait(timeout=7200)` 换成带冻结检测的手写轮询（钟跳>60s 就重置 deadline）。
   过夜批次的**最快缓解**：`LADDER_TIMEOUT` 设超大/关闭（真死锁仍有 300s 读超时兜底）。
2. `match_via_sdk.ProcIO.read`：轮询里检测"单次 sleep(0.01) 迭代却过去了 >60s" ⇒ 重置 `deadline`。
3. `_tmp_ladder` 看门狗：检测墙钟跳（两次 watch 迭代间隔 > stall_min）⇒ 重置 `last_advance` 基线、不 kill。

> 注：真正"进程卡死（死锁）"时，进程**不会**醒来迭代，钟跳检测不会触发 ⇒ 300s 读超时仍能兜底真死锁，
> 不会因为加了冻结检测而漏掉真卡死。

## 结论（三句话）

① 超时**基本全是单调钟**：`match_via_sdk` 读超时和 `_tmp_ladder` 的 7200s 都用 `time.monotonic()`；
唯一用墙钟 `time.time()` 的是 ladder 看门狗 stall。
② 根因是**休眠误触发超时，但机制不是"墙钟跳"，而是 Windows 的 `time.monotonic()`=QPC 休眠期间也走**，
醒来后 deadline 立即过期 → 7200s kill 整局（无 RESULT）+ 300s 判 timeout ⇒ "死锁"是假象。
③ 修复 = **检测冻结并重置 deadline**（三次采样钟差>60s 即视为休眠），三处小改；"改成单调钟"无效。
