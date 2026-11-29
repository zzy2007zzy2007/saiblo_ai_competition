#!/usr/bin/env bash
# E22 = E21 + 两处：`--explore-f-shift 50`（f=1/(max(0,N−K)+ε)，剂量不再塌）+ `--explore-dose-min-pct 2.0`（护栏）。
# 用法：bash code/run_e22_fshift50.sh [β0]     默认 β0=2.0
#   ⚠️ β 默认从 E21 的 4.0 降到 **2.0**：冒烟实测 β=4 在 f-shift 下
#      `Σ|r_aux|/Σ|r_true| = 811%`（父 agent 的规则是">50% ⇒ 停、β 减半"）⇒ 按规则先减半；
#      若按"Σ 比 ≤50%"严格执行，线性外推要 β≈0.2（见 docs/e22_fshift50_20261123.md §2）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
BETA="${1:-2.0}"
echo "[e22] beta0=$BETA"
bash code/run_logged.sh e22_fshift50 \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 160 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --explore-beta "$BETA" --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --explore-f-shift 50 --explore-dose-min-pct 2.0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e22_fshift50
echo "EXIT=$?"
