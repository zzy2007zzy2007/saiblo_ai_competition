#!/usr/bin/env bash
# **E25f 续训**：从 `iter0080.pt` 接着跑到 **120**（`--iters-mode total` + **T 保持 120**）。
# 背景：E25f 跑到 81 iter 时**机器挂起**被杀（`建塔 s1hp 单次耗时 334099 ms > 2000 ms`，
#   与 E28d 同一时刻 ⇒ 环境事件，不是训练动力学）。这是**续训通路的第一次真实长跑使用**。
# ⚠️ T 必须保持 120（`--iters-mode total` 的用法陷阱：改 T 会改退火窗口）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
CKPT=training_history/ppo_v3_e25f_g995_k150_120it/iter0080.pt
[ -f "$CKPT" ] || { echo "❌ 没有 $CKPT"; exit 1; }
bash code/run_logged.sh e25f_resume80to120 \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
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
  --resume "$CKPT" \
  --out-dir training_history/ppo_v3_e25f_g995_k150_120it
echo "EXIT=$?"
