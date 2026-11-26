#!/usr/bin/env bash
# **E25d = E25a 只改一个数**：`--goal-bias-min-count 50 → 300`（γ 仍 0.995）。
#
# 为什么 K₁=300（用户 2026-11-26 判断"K₁=50 太低，样本量不够学一个动作"）：
#   · 类 8 速率 ~10 次/iter ⇒ K₁=300 在 40 iter 内**不放行** ⇒ **全程 p_eff=0.5（满剂量）**
#   · 偏置局 ≈16/iter × 40 ≈ 640 局；其中 ~73% 有 L2 ⇒ **~470 次 L2 样本**（E25a 只有 ~260）
#   · none 组仍有 ~640 局（p=0.5 ⇒ 一半无偏置）可测"自发"
#   · K₁=50（iter 7 就放行）= "刚 50 个样本就宣布练够" ⇒ 明显偏低
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e25d_g995_k300 \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.995 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 300 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e25d_g995_k300
echo "EXIT=$?"
