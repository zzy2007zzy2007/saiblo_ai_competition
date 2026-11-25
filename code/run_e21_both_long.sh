#!/usr/bin/env bash
# E21 = **阶段一（goal-bias + hit 门控）+ 阶段二（低频奖励）同时开**，长跑 160 iter。
#
# 为什么两个机制要同时开（用户 2026-11-25 拍板）：
#   · 阶段一供样本：**无 goal-bias 时类 8（SNIPER）40 iter 一次都不会被执行**（E8b 实测 = 0）
#     ⇒ 奖励里的 `r_aux` 只对**被选中**的类发放 ⇒ 阶段二单独开时对 SNIPER **发不到**（这是 E20 的硬伤）。
#   · 阶段二做内化：logit 偏置只改采样、撤掉就没（E14/E15/E16 的"拐杖"结论）；
#     进 reward → advantage → policy gradient 才可能**写回策略**。
#   · K₂=150 > K₁=50（阶段二在阶段一之后）；且 150 必须 ≤ 阶段一在 160 iter 内能供到的 hit
#     （E11b 40 iter 就 218 次 ⇒ 160 iter 应远超 150）。
#
# ⚠️ `--explore-eps` 被两个机制共用 ⇒ 必须用 `--explore-beta-eps 0.2` **把奖励的 f 的 ε 分开**：
#    goal-bias 的 `w_j=1/(N_j+ε)` 要 ε≈50（否则 Σw 一个 iter 就塌）；奖励的 `f(N)=1/(N+ε)` 要 ε≈0.2
#    （否则 N~10³-10⁵ 时差值≈0、奖励失效）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
bash code/run_logged.sh e21_both_long \
  env AZAI_PPO_V3_POS_MAX_MS=2000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 160 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --explore-beta 4.0 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/ppo_v3_e21_both_long
echo "EXIT=$?"
