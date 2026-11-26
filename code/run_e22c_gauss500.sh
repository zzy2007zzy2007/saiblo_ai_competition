#!/usr/bin/env bash
# E22c = **gauss 口径**（`f_i = exp(−(N_i/M)²)`，M=500）+ **K₁ 提到 150** + 同一套带护栏。
#
# 与 E22b（share、K₁=50）的差别（用户 2026-11-26 拍板）：
#   ① `--explore-f gauss --explore-f-M 500`（M 的选法见 `_e22c_gauss_M_sim.py`）
#   ② `--explore-beta 1.8`（gauss M=500 实测 β=20 ⇒ dose 273% ⇒ 线性换算 β≈1.8 命中 ~25% 上沿，
#      给"adv_std_env 漂移"留余量；E22b 用 β=1.5 时 17.9% → 后期掉到 11.6%）
#   ③ `--goal-bias-min-count 150`（K₁ 50 → 150）
#      理由：M=500 的"练够"门槛是 500 次，而 K₁=50 让偏置在 50 次就退 ⇒ 奖励拿不到供给。
#      实测类 8 速率 ~1.5-2 次/iter ⇒ K₁=150 约在 **iter 75-100** 才打开 ⇒ 前 3/4 的 iter 偏置满剂量。
#      ⚠️ 代价：E22c 相对 E22b **同时改了两件事**（f 形式 + K₁）⇒ 与 E22b 的对比只能当**趋势**；
#         单变量对照仍是 E22b（share、K₁=50）。
#   其余与 E22b 完全相同（40 iter、eps 50/0.2、scope available、beta-end 0、K₂=150、
#   focus 1,5,9,8,17、护栏 "10,25"、无 ban）
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e22c_gauss500_k150 \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --explore-beta 1.8 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --explore-f gauss --explore-f-M 500 --explore-dose-band-pct "10,25" --explore-dose-min-pct 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e22c_gauss500_k150
echo "EXIT=$?"
