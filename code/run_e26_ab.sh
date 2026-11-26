#!/usr/bin/env bash
# **E26 串行跑批**：A(random) → B(x) → 两次 1-iter 复现自检。
# 一次只跑一个 8-worker 任务（不许并发；起跑前请确认系统里 python 进程 ≤ 6）。
#
# 用法：bash code/run_e26_ab.sh            # 全部
#       bash code/run_e26_ab.sh ab         # 只跑 A/B 两个 5-iter 臂
#       bash code/run_e26_ab.sh repro      # 只跑两次 1-iter 复现
set -u
cd "$(dirname "$0")/.."          # 本脚本在 code/ 下 ⇒ 回到 repo 根（out-dir / table 都是 repo 相对路径）

PY=D:/anaconda3/envs/pytorch-gpu/python.exe
COMMON=(
  code/my_ai/az_intent/ppo_v3_train.py
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
  --iters 5 --games-per-iter 32 --workers 8 --gamma 0.995 --minibatch 4096
  --ckpt-every 20 --seed 0 --device cuda
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0
  --goal-bias-eta-end 0.2 --explore-eps 50 --goal-bias-seat -1
  --goal-bias-pool 5,9,8 --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0
  --goal-bias-gate-eta 1 --goal-bias-table code/test_match/goal_bias_table_a1.json
)
REPRO_COMMON=(
  code/my_ai/az_intent/ppo_v3_train.py
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
  --iters 1 --games-per-iter 32 --workers 8 --gamma 0.995 --minibatch 4096
  --ckpt-every 20 --seed 0 --device cuda
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0
  --goal-bias-eta-end 0.2 --explore-eps 50 --goal-bias-seat -1
  --goal-bias-pool 5,9,8 --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0
  --goal-bias-gate-eta 1 --goal-bias-table code/test_match/goal_bias_table_a1.json
)
WHAT="${1:-all}"

if [ "$WHAT" = "all" ] || [ "$WHAT" = "ab" ]; then
  # ── A：random（s1hp + catalog 两个平局键都随机）────────────────────────────
  bash code/run_logged.sh E26_tiebreak_random env \
    AZAI_PPO_V3_POS_MAX_MS=2000 AZAI_S1HP_TIE_REC=1 \
    AZAI_S1HP_TIE_REC_DIR=training_history/_e26_tiebreak_random/_tie_rec \
    AZAI_S1HP_TIEBREAK=random AZAI_PPO_V3_CATALOG_TIEBREAK=random \
    "$PY" "${COMMON[@]}" --out-dir training_history/_e26_tiebreak_random
  RC_A=$?
  echo "[e26] A(random) rc=$RC_A"

  # ── B：默认（x / first）──────────────────────────────────────────────────
  bash code/run_logged.sh E26_tiebreak_x env \
    AZAI_PPO_V3_POS_MAX_MS=2000 AZAI_S1HP_TIE_REC=1 \
    AZAI_S1HP_TIE_REC_DIR=training_history/_e26_tiebreak_x/_tie_rec \
    "$PY" "${COMMON[@]}" --out-dir training_history/_e26_tiebreak_x
  RC_B=$?
  echo "[e26] B(x) rc=$RC_B"
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "repro" ]; then
  # ── 复现自检：A 的口径、各 1 iter、同 seed 两次 ────────────────────────────
  for TAG in a b; do
    DIR="training_history/_e26_repro_${TAG}"
    rm -rf "$DIR/_tie_rec"
    bash code/run_logged.sh "E26_repro_${TAG}" env \
      AZAI_PPO_V3_POS_MAX_MS=2000 AZAI_S1HP_TIE_REC=1 \
      AZAI_S1HP_TIE_REC_DIR="${DIR}/_tie_rec" \
      AZAI_S1HP_TIEBREAK=random AZAI_PPO_V3_CATALOG_TIEBREAK=random \
      "$PY" "${REPRO_COMMON[@]}" --out-dir "$DIR"
    echo "[e26] repro_${TAG} rc=$?"
  done
fi
