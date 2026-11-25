#!/usr/bin/env bash
# E19：**E16 配置 + `--goal-bias-gate-eta 1`**，**不禁闪电**（= E18 去掉 `--ban-classes 17`）
# 用途：E19 vs E16 = "η 也门控"的单变量；E18 vs E19 = "禁闪电"的净效果。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e19_gateeta_noban \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e19_gateeta_noban
echo "EXIT=$?"
