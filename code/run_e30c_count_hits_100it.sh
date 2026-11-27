#!/usr/bin/env bash
# **E30c = count 模式（修好 η 重复乘 + 单位口径之后）+ 无奖励 + a1 表 + pool 5,9,8**，100 iter。
#
# 与 E30b 的差别（除代码修复外）：
#   `--anneal-progress hits`（**默认 = 用户的设计**：`N_i` 只算**真正执行**的次数，失败/仅被点名不计）
#   ⇒ 不可达的类（早期 SNIPER）会表现为 **`P(none)` 卡在一个平台**（可观测信号），而不是被 draws 掩盖。
#
# 判据：`n_avail(8)` 非零的 iter 比例（E25e = 28/40）· `upg_l2` · `coins_p90`（应 ~130 而不是 459）
#       以及 `P(none)` 的平台值（= c/(c+Σw)，Σw 由哪些类贡献要能说清）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e30c_count_hits_100it \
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
  --explore-eps 50 --explore-beta 0 \
  --explore-dose-min-pct 0 \
  --out-dir training_history/ppo_v3_e30c_count_hits_100it
echo "EXIT=$?"
