#!/usr/bin/env bash
# 极薄的启动垫片：**只**为 `Start-Process`/计划任务这类"用 ASCII 路径起进程"的场合服务。
# 它做的事只有三件：切到仓库根、定住探索奖励的超参、exec 真正的驱动 `code/run_e6_serial.sh`。
#
#   bash code/_e6_start.sh                  # 完整链（E6a → E6b）
#   bash code/_e6_start.sh --arm=e6b        # 只跑 E6b（会先等 E6a 的 iter0120.pt）
#   bash code/_e6_start.sh --gate-only      # 只跑门禁自检
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export EXPLORE_BETA="${EXPLORE_BETA:-0.02}"          # 按 adv_std 标定（见 doc §3.3）
export EXPLORE_BETA_END="${EXPLORE_BETA_END:-0.00128}"   # 几何衰减终点 ≈ β0·0.5^(t/30)
export EXPLORE_EPS="${EXPLORE_EPS:-0.2}"
export EXPLORE_SCOPE="${EXPLORE_SCOPE:-all}"
exec bash code/run_e6_serial.sh "$@"
