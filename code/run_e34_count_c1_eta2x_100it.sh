#!/usr/bin/env bash
# **E34 = count 模式 + 无奖励 + 更多偏置局（c=1）+ 更强偏置（η×2）**，100 iter，8 worker。
#
# 用户 2026-11-27 定的方向：**不用奖励、不用课程，直接"更多偏置局 + 更强偏置"**。
# 相对 E32（无奖励基线）只改两个数：
#   ① `--anneal-none-weight 3 → 1`   ⇒ 初始 `P(none) = c/(c+|pool|) = 1/(1+3) = 0.25`（75% 局带偏置）
#   ② η 表换成 **`goal_bias_table_a1_eta2x.json`**（每个 `eta` ×2：L1 10.8→21.6、L2 13.2→26.4、
#      LIGHTNING 10.0→20.0）⇒ 目标 8 的 `lg_target` 从 **+7.2227 → +14.4454**
#
# 其余逐字同 E32：count · `--anneal-progress hits` · Mp=Mη=150 · r=0 · γ0.995 · pool 5,9,8 ·
#   seat -1 · a1 表 · **无奖励**（`--explore-beta 0`）· 无 coin shaping · 无 ban
#
# 判据：**`N_8` 的斜率**（锚：E30c 无奖励 ~2.3/iter、E25e ~6/iter）⇒ 目标明显 > 3/iter；
#       另报 `P(none)`（应 ≈0.25 起）、`n_avail(8)`、`upg_l2`、`coins_p90`、`lg_target`（验 ≈+14.4）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e34_count_c1_eta2x_100it \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 100 --iters-mode total --games-per-iter 32 --workers 8 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --anneal-mode count --anneal-Mp 150 --anneal-Meta 150 \
  --anneal-none-weight 1 --anneal-residual 0 --anneal-progress hits \
  --goal-bias-c0 0.06 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 0 --goal-bias-table code/test_match/goal_bias_table_a1_eta2x.json \
  --explore-eps 50 --explore-beta 0 \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e34_count_c1_eta2x_100it
echo "EXIT=$?"
