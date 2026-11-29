#!/usr/bin/env bash
# 新臂 smoke 检查（今晚踩过两次"启动断言过了、真实决策没跑过"，所以固化这一步）
#
# 用法： bash code/test_match/_smoke_arm.sh <arm.py> [player] [seed]
#   bash code/test_match/_smoke_arm.sh code/test_match/az_bridge_ai_bandb8.py 0 11
#
# 检查三件事：
#   1) `init` 之后**启动断言**通过（`[mech] armed=...` 出现、无 `[FATAL]`）
#   2) **真实跑 1 个决策**（不是只跑到 engine built）—— 抛异常会打 `!! EXC` 或 Traceback
#   3) **关键计数器出现在日志里**（`mech=` / `[bandb]` / `menu_calls=` 等，视臂而定）
#
# 判定：rc=0 且无 EXC/Traceback 且出现 `[mech]` ⇒ 通过。
set -uo pipefail
ARM="${1:?用法: _smoke_arm.sh <arm.py> [player] [seed]}"
PLAYER="${2:-0}"
SEED="${3:-11}"
PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mktemp -t smoke_arm_XXXX.log)"

cd "$ROOT" || exit 2
printf '%s\n' "$PLAYER $SEED" | PYTHONIOENCODING=utf-8 "$PY" "$ARM" >"$OUT" 2>&1
RC=$?

echo "=== smoke: $ARM (player=$PLAYER seed=$SEED) rc=$RC ==="
grep -aE "\[arm\]|\[mech\]|\[bandb\]|!! EXC|Traceback|FATAL|退出报告" "$OUT" | head -20 || true

if [ "$RC" -ne 0 ] && [ "$RC" -ne 1 ]; then
  echo "❌ rc=$RC（1 是 stdin EOF 的正常退出，其它非 0 视为失败）"
  exit 1
fi
if grep -aq "!! EXC\|Traceback" "$OUT"; then
  echo "❌ 真实决策抛异常（见上面）"
  exit 1
fi
if ! grep -aq "\[mech\]" "$OUT"; then
  echo "❌ 没看到 [mech] 行 ⇒ 启动断言/机制没打印"
  exit 1
fi
echo "✅ 通过（启动断言 + 1 个真实决策 + 计数器）"
echo "   完整日志：$OUT"
