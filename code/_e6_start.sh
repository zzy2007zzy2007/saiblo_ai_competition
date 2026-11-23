#!/usr/bin/env bash
# 极薄的启动垫片：**只**为 `Start-Process`/计划任务这类"用 ASCII 路径起进程"的场合服务。
# 它做的事只有三件：切到仓库根、定住探索奖励的超参、exec 真正的驱动 `code/run_e6_serial.sh`。
#
#   bash code/_e6_start.sh                  # 完整链（E6a → E6b）
#   bash code/_e6_start.sh --arm=e6b        # 只跑 E6b（会先等 E6a 的 iter0080.pt）
#   bash code/_e6_start.sh --gate-only      # 只跑门禁自检
#   bash code/_e6_start.sh --print-cmd      # 只打印两臂命令 + 现算的衰减表（不跑）
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# ⚠️ **这里的 export 会覆盖 `run_e6_serial.sh` 里的默认值** —— 改 β 要两处一起改。
# β=0.1：用户 2026-11-23 19:4x 决定"先试极端值再二分" ⇒ 差分/adv_std ≈ 24.6%（带宽靠上沿）
export EXPLORE_BETA="${EXPLORE_BETA:-0.1}"
# iters=80（不是 120）：β 半衰期 30 iter ⇒ t=79 已掉到 0.0161（峰值 16%）⇒ 再跑没信息
export EXPLORE_BETA_END="${EXPLORE_BETA_END:-0.0161}"
export EXPLORE_EPS="${EXPLORE_EPS:-0.2}"
# **scope=available**：类级激励与 all 等价，但没有那个 −1.44σ 的"催快"常数（实测差 1568×）
export EXPLORE_SCOPE="${EXPLORE_SCOPE:-available}"
exec bash code/run_e6_serial.sh "$@"
