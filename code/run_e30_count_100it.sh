#!/usr/bin/env bash
# **E30 = count 模式 + 100 iter**（2026-11-27 v3 计划 §7 ⑤）
# 目标探索：`--anneal-mode count --anneal-Mp 150 --anneal-Meta 150 --anneal-none-weight 3 --anneal-residual 0`
#   ⇒ `w_i=exp(−(N_i/150)²)`、`w_none=3`、`P(none)=3/(3+Σw)`（初始 0.5）、`η_i=η_table_i·exp(−(N_i/150)²)`
#   **与 T 解耦**（T 只决定何时停；已自检：T=40 vs T=200 前 3 iter 0 差异）
# 奖励：`--explore-f gauss --explore-f-M1 300 --explore-r-aux raw --explore-beta 1.5`（常数幅度）
#   + `--explore-beta-loop 2 --explore-beta-loop-clamp-max 64`（可选：只按实测剂量微调幅度）
# 其余：γ0.995 · pool 5,9,8 · seat -1 · a1 表 · **无 ban** · **无 c0 曲线/无门控**（count 模式不需要）
#   8 worker · `--iters 100 --iters-mode total` · ckpt-every 10
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e30_count_100it \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 100 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 \
  --anneal-none-weight 3 --anneal-residual 0 --anneal-progress hits_or_draws \
  --goal-bias-c0 0.06 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 0 --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --explore-eps 50 --explore-beta 1.5 --explore-beta-eps 0.2 --explore-scope available \
  --explore-f gauss --explore-f-M1 300 --explore-r-aux raw \
  --explore-beta-loop 2 --explore-beta-loop-clamp-max 64 \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e30_count_100it
echo "EXIT=$?"
