#!/usr/bin/env bash
# E20 = **E8b + 低频动作奖励**（计数式探索奖金，带覆盖门控 + 达标后退火）；
# **不开 goal-bias、不 ban**（单变量）。
# 用法：bash code/run_e20_lowfreq_reward.sh <β0>
#   β0 来自 `code/run_e20_beta_calib.sh` 的标定表（目标 r_aux_std/adv_std ∈ 10-25%）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
BETA="${1:?用法: bash code/run_e20_lowfreq_reward.sh <beta0>}"
echo "[e20] beta0=$BETA"
bash code/run_logged.sh e20_lowfreq_reward \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --explore-beta "$BETA" --explore-eps 0.2 --explore-scope available \
  --explore-beta-end 0 \
  --explore-beta-gate-min-count 60 --explore-focus-classes 1,5,9,8,17 \
  --explore-beta-gate-eta-scale 1 \
  --out-dir training_history/ppo_v3_e20_lowfreq_reward
echo "EXIT=$?"
