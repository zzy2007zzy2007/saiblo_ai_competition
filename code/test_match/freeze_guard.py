"""休眠冻结检测的纯函数（修复见 docs/match_deadlock_diagnosis_20261102.md）。

背景：Windows 上 `time.monotonic()`=QueryPerformanceCounter、`time.time()`=系统墙钟，
两者在 S3 休眠期间**都会走** ⇒ 机器夜里休眠 7h 后"已运行时间"虚增 7h，超时 deadline
在醒来第一刻就过期 ⇒ 7200s 总时长超时 / 300s 读超时 / 看门狗 stall 会误杀整批对局。

用法：每个轮询循环里记录上次采样 `last`、本次采样 `now`，调 `is_freeze_gap(last, now)`；
返回 True（= 期间被冻结过）就把 deadline / 基线重置到当前，不把冻结段算进超时。

为什么安全：真死锁时进程**不醒来迭代**，钟跳检测根本不触发 ⇒ 原超时仍兜底真卡死。
"""
FREEZE_GAP_SECONDS = 60.0   # 单次循环迭代不可能超过这个钟差；超过 = 进程被冻结过


def is_freeze_gap(last: float, now: float) -> bool:
    """相邻两次采样钟差 > FREEZE_GAP_SECONDS ⇒ 判定期间进程被冻结（休眠）。纯函数。"""
    return (now - last) > FREEZE_GAP_SECONDS
