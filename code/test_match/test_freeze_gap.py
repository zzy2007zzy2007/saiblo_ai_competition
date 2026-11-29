"""自测：休眠冻结检测（docs/match_deadlock_diagnosis_20261102.md 的修复）。

直接给 `is_freeze_gap` 传两个采样值，模拟"相邻两次采样间隔 7h"，确认：
  ① 能判定冻结（7h 间隔 -> True；正常 10s / 10ms 间隔 -> False）；
  ② 冻结后 deadline 会被重置（不把冻结段算进超时）。

纯离线、不起任何对局进程。输出保持 ASCII（Windows 默认 GBK 控制台避免 UnicodeEncodeError）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/test_match
from freeze_guard import FREEZE_GAP_SECONDS, is_freeze_gap  # noqa: E402


def main() -> int:
    # ① 判定冻结
    assert is_freeze_gap(0.0, 7 * 3600.0), "7h gap should be frozen"
    print("  [OK] 7h gap -> freeze detected")
    assert not is_freeze_gap(0.0, 10.0), "10s gap should not be frozen"
    print("  [OK] 10s gap -> not frozen")
    assert not is_freeze_gap(0.0, 0.01), "10ms gap should not be frozen"
    print("  [OK] 10ms gap (read poll step) -> not frozen")
    # 边界：用 `>` 不用 `>=`
    assert not is_freeze_gap(100.0, 100.0 + FREEZE_GAP_SECONDS), "exact threshold should not be frozen"
    print("  [OK] exact threshold -> not frozen (strict >)")
    assert is_freeze_gap(100.0, 100.0 + FREEZE_GAP_SECONDS + 1e-6), "slightly over threshold should be frozen"
    print("  [OK] slightly over threshold -> freeze detected")

    # ② 冻结后 deadline 重置（模拟 _wait_proc / ProcIO.read 的轮询逻辑）
    timeout = 300.0
    deadline, last = 100.0 + timeout, 100.0
    now = 100.01  # 正常轮询：推进 0.01s
    if not is_freeze_gap(last, now):
        deadline, last = deadline, now
    assert abs(deadline - 400.0) < 1e-9, "normal poll should not change deadline"
    print("  [OK] normal poll (0.01s step): deadline unchanged")

    now = last + 7 * 3600.0  # 休眠 7h
    if is_freeze_gap(last, now):
        deadline, last = now + timeout, now
    assert abs(deadline - (last + timeout)) < 1e-9, "after sleep deadline should reset to now+timeout"
    print("  [OK] after 7h sleep: deadline reset to now+timeout (frozen span not counted)")

    print("\nself-test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
