#!/usr/bin/env bash
# **E25g = E25e 只改 η 退火的形状**：`--goal-bias-anneal-shape gauss --goal-bias-anneal-M 20`。
# 动机（用户 2026-11-26）：奖励侧的 f 已经是高斯（`exp(−(N/M)²)`）⇒ η 的退火也用高斯，形状自洽。
#   `η_eff/η_table = r + (1−r)·exp(−(tis/M_t)²)`、`tis = t − t_open`、`r = --goal-bias-eta-end`
#   ⇒ 期望语义："练够之前几乎不动、之后快速撤"。
# ⚠️ **`M` 的取值经过一次纠正**：最初定的 M=12 被自检表否掉 —— 它在 tis=12 就掉到 0.494
#   （而 linear 同期 0.700）⇒ **"中段就撤、尾部贴底"，比 linear 还早**，与意图相反。
#   `M=20` 才是"前 3/4 保持、后 1/4 快速贴底"：tis=8 ⇒ 0.88（vs linear 0.80）、tis=12 ⇒ 0.76（vs 0.70）、
#   tis=16 ⇒ 0.62（vs 0.60）、tis=20 ⇒ 0.49（vs 0.50）、tis=26 ⇒ 0.35（vs 0.35）
#   （`code/test_match/_selftest_gauss_anneal.py` 的表里可直接核）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e25g_g995_k150_gaussanneal \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.995 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape gauss --goal-bias-anneal-M 20 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e25g_g995_k150_gaussanneal
echo "EXIT=$?"
