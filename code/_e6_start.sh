#!/usr/bin/env bash
# 极薄的启动垫片：**只**为 `Start-Process`/计划任务这类"用 ASCII 路径起进程"的场合服务。
# 它做的事只有三件：切到仓库根、定住 EXPLORE_BETA、exec 真正的驱动 `code/run_e6_serial.sh`。
#
#   bash code/_e6_start.sh                 # 正式跑（β=0.0019，见 docs/e5a_verdict_and_e6_20261122.md §3.3）
#   bash code/_e6_start.sh --gate-only     # 只跑门禁自检
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export EXPLORE_BETA="${EXPLORE_BETA:-0.0019}"
export EXPLORE_EPS="${EXPLORE_EPS:-0.2}"
export EXPLORE_SCOPE="${EXPLORE_SCOPE:-all}"
exec bash code/run_e6_serial.sh "$@"
