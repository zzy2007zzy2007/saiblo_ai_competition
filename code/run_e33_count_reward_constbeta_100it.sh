#!/usr/bin/env bash
# **E33 = count 模式 + 低频动作奖励，但关掉闭环（常数 β）**，100 iter，8 worker。
#
# 用户 2026-11-27 决定"先跑有奖励的"。E32r 唯一的错在**闭环**：
#   `--explore-beta-loop 2` 要把 `dose_std_env` 钉在 17.5%，而 `dose = β·Δf`、`Δf` 随 `N` 自然衰减
#   （这正是设计要的退火）⇒ 闭环只能把 β 推高来补 ⇒ 实测 β：1.5 → 26.7 → 69.9 → **87.8**（26 iter）。
#   ⇒ **关掉闭环 + 常数 β=1.5** ⇒ 剂量随 `f` **自己**衰减到 0（正确语义）。
#
# 关键验收（前 3 iter）：
#   ① **β 必须恒 = 1.5**（若变了 ⇒ loop 没关干净）
#   ② `dose_std_env` 从 ~11% 起**单调下降**（= "奖励随 f 自然退火"成立，E32r 从未有过）
#   ③ 报"低频奖励/局"、`P(none)`、`N_8`
#
# ⚠️ **不要** `--explore-beta-loop`、**不要** `--explore-beta-end`（β 全程常数 1.5）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e33_count_reward_constbeta_100it \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 100 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 \
  --anneal-none-weight 3 --anneal-residual 0 --anneal-progress hits \
  --goal-bias-c0 0.06 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 0 --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --explore-eps 50 --explore-beta 1.5 --explore-beta-eps 0.2 --explore-scope available \
  --explore-f gauss --explore-f-M1 300 --explore-r-aux raw \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e33_count_reward_constbeta_100it
echo "EXIT=$?"
