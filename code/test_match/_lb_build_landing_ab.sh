#!/usr/bin/env bash
# 建塔落点「真对局」A/B 的驱动：三组配对（e3 vs rule / e3 vs inc / rule vs inc）。
#
# 用法（推荐走 run_logged，全路径 git-bash）：
#   "D:/Program Files/Git/bin/bash.exe" code/run_logged.sh lb_build_landing_ab \
#       code/test_match/_lb_build_landing_ab.sh
#
# 可覆盖的环境变量：
#   PY=/path/to/python  G1=64  G2=64  G3=32  WORKERS=2  START_SEED=42000
#   OUT_ROOT=training_history/runs   RUN_TAG=lb_build
#   GROUPS="e3:rule e3:inc rule:inc"   # 只跑其中几组
#
# ⚠️ CPU：机器上还有别的实验在跑，总进程上限 16。跑之前先数 `Get-Process python`：
#    >14 就等 60 s 再数（最多等 30 min），等到 ≤14 才开 --workers 2。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
G1="${G1:-64}"        # e3 vs rule 的 seed 数（×2 座位 = 128 局）
G2="${G2:-64}"        # e3 vs inc
G3="${G3:-32}"        # rule vs inc（次要，64 局）
WORKERS="${WORKERS:-2}"
START_SEED="${START_SEED:-42000}"
OUT_ROOT="${OUT_ROOT:-training_history/runs}"
RUN_TAG="${RUN_TAG:-lb_build}"
GROUPS="${GROUPS:-e3:rule e3:inc rule:inc}"
export PYTHONIOENCODING=utf-8

echo "== 0) 三臂等价性 selftest（三臂只在落点上不同） =="
"$PY" -u code/test_match/lb_build_landing_ab.py --selftest || exit 3

n=0
for g in $GROUPS; do
    A="${g%%:*}"
    B="${g##*:}"
    n=$((n + 1))
    case "$n" in
        1) SEEDS="$G1" ;;
        2) SEEDS="$G2" ;;
        3) SEEDS="$G3" ;;
        *) SEEDS="$G3" ;;
    esac
    echo
    echo "== ${n}) 真对局 A/B：A=${A} vs B=${B}，${SEEDS} seed × 2 座位 = $((SEEDS * 2)) 局 =="
    "$PY" -u code/test_match/lb_build_landing_ab.py \
        --a "$A" --b "$B" --seeds "$SEEDS" --workers "$WORKERS" \
        --start-seed "$START_SEED" --out "${OUT_ROOT}/${RUN_TAG}_${A}_vs_${B}" || exit 4
done

echo
echo "== 全部完成（${n} 组） =="
