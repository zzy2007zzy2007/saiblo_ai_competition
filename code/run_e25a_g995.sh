#!/usr/bin/env bash
# **E25a = γ 扫描（0.995）**：用户假设"二级塔是慢启动长持续的投资，γ=0.98 视界只有 50 回合
# ⇒ 回收期 >50 的投资被折成负值 ⇒ 死活不出 L2"。
# 配置 = E16（3 类池 5,9,8、K₁=50、两阶段、gate-eta 1、无 ban、无奖励）+ **只改 γ**（0.98 ⇒ 0.995）。
# 注：γ 不进 rollout（E12 已实测 iter0 逐位相同）⇒ 只有 update 不同 ⇒ 与 E16 是干净单变量。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e25a_g995 \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.995 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e25a_g995
echo "EXIT=$?"
