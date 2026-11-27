#!/usr/bin/env bash
# **E32 = count 模式从零跑 200 iter**（用户 2026-11-27 拍板：不用续训，避免"续训状态是否一致"这个额外变量）。
#
# 目的：**"自发 L2"（none 组）是不是只是训练不够久**。
#   锚：E30c（同配置、50 iter）的 0-50 段 none 组 = **0/1169**。
#   ⇒ 若 50-100 / 100-150 / 150-200 三段里冒出 1-3 个 none 组 L2 ⇒ "继续练有用"；
#   ⇒ 若三段全 0 ⇒ "1% 是能力上限"这个结论就硬了。
#
# 配置 = E30c 逐字不变（count · `--anneal-progress hits` · Mp=Mη=150 · c=3 · r=0 ·
#   pool 5,9,8 · a1 表 · **无奖励** · 无 coin shaping · 无 ban · γ0.995），只把 `--iters` 50 → 200。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e32_count_mp150_200it \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 200 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 \
  --anneal-none-weight 3 --anneal-residual 0 --anneal-progress hits \
  --goal-bias-c0 0.06 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 0 --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --explore-eps 50 --explore-beta 0 \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e32_count_mp150_200it
echo "EXIT=$?"
