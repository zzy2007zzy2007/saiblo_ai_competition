#!/usr/bin/env bash
# 闪电落点「单流 clone rollout Δhp_us@H」三组配对的驱动。
#
# 用法（推荐走 run_logged，全路径 git-bash）：
#   "D:/Program Files/Git/bin/bash.exe" code/run_logged.sh lb_lightning_s1hp32_vs_rule \
#       code/test_match/_lb_lightning_s1hp_ab.sh s1hp32 rule
#
# 可覆盖的环境变量：
#   PY=...  SEEDS=64  WORKERS=2  START_SEED=41000  TOPK=24  OUT=...
# 参数：$1 = A(挑战臂)  $2 = B(对照臂)，默认 s1hp32 / rule
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
SEEDS="${SEEDS:-64}"
WORKERS="${WORKERS:-2}"          # 机器上已有 13 进程的 A/B ⇒ 本批只用 2（总 ≤16）
START_SEED="${START_SEED:-41000}"
TOPK="${TOPK:-24}"
A_ARM="${1:-s1hp32}"
B_ARM="${2:-rule}"
OUT="${OUT:-training_history/runs/lb_lightning_${A_ARM}_vs_${B_ARM}}"
export PYTHONIOENCODING=utf-8

echo "== 真对局 A/B：A=${A_ARM} vs B=${B_ARM}｜${SEEDS} seed × 2 座位（paired sides）｜top-K=${TOPK} =="
"$PY" -u code/test_match/lb_lightning_s1hp_ab.py \
    --a "$A_ARM" --b "$B_ARM" \
    --seeds "$SEEDS" --workers "$WORKERS" --start-seed "$START_SEED" \
    --s1-topk "$TOPK" --out "$OUT"
