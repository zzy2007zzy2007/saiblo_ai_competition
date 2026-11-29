#!/usr/bin/env bash
# **E25f = E25e 的配置从零跑 120 iter**（用户 2026-11-26 拍板）。
# 目的：**"自发率（none 组 L2）随训练上升吗"** —— 按 iter 分段（0-40 / 40-80 / 80-120）看。
#
# 为什么**从零**（不用续训）：
#   E25e/E25g 的 ckpt 是**补 `gb_gate_anchor` 之前**存的 ⇒ 续训会把 `p_eff` 从 0.2412 塌到 0.0098
#   （2026-11-26 真实规模续训测试实测）。E25f 自己会存带 anchor 的 ckpt ⇒ **它的 iter0040 才是
#   第一个能做"逐位续训"验证的 ckpt**（那条验证在中途插，见 `_tmp_e25f_resume_check.sh`）。
#
# 配置 = E25e 逐字（γ0.995 · K₁=150 · linear 退火 · 3 类池 5,9,8 · seat -1 · c0 0.06 · eps 50 ·
#        eta-end 0.2 · gate-eta 1 · a1 表 · **无奖励** · **无 ban**），只把 `--iters` 40 → 120。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e25f_g995_k150_120it \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 120 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape linear \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e25f_g995_k150_120it
echo "EXIT=$?"
