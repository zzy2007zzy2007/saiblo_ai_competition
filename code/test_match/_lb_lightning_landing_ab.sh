#!/usr/bin/env bash
# 闪电落点「真对局」A/B 的驱动：A = net(argmax) vs B = rule(敌蚁最多格)。
#
# 用法（推荐走 run_logged，全路径 git-bash）：
#   "D:/Program Files/Git/bin/bash.exe" code/run_logged.sh lb_lightning_landing_ab \
#       code/test_match/_lb_lightning_landing_ab.sh
#
# 可覆盖的环境变量：
#   PY=/path/to/python  SEEDS=64  WORKERS=4  OUT=training_history/runs/lb_lightning_landing
#   START_SEED=41000
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
SEEDS="${SEEDS:-64}"
WORKERS="${WORKERS:-4}"
START_SEED="${START_SEED:-41000}"
OUT="${OUT:-training_history/runs/lb_lightning_landing}"
export PYTHONIOENCODING=utf-8

echo "== 0) 两臂等价性 selftest（两臂只在落点上不同） =="
"$PY" -u code/test_match/lb_lightning_landing_ab.py --selftest || exit 3

echo
echo "== 1) 真对局 A/B：${SEEDS} seed × 2 座位（paired sides） =="
"$PY" -u code/test_match/lb_lightning_landing_ab.py \
    --seeds "$SEEDS" --workers "$WORKERS" --start-seed "$START_SEED" --out "$OUT"
