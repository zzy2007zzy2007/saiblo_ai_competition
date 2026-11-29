#!/usr/bin/env bash
# **E25b = γ=0.999**（E25a 配置只改 γ；K₁=50 保持与 E25a 同口径）。
# ⚠️ 风险：γ↑ 让回报方差更大、critic 更难（E25a 的 γ=0.995 早期 EV 只有 0.036）
#   ⇒ **先跑 2 iter 看 `explained_var`**：< 0.02 就记"γ 太大不可用"并停（不等 40 iter 白跑）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
COMMON="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
--games-per-iter 32 --workers 8 --minibatch 4096 --ckpt-every 20 --seed 0 --device cuda \
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 \
--goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
--goal-bias-table code/test_match/goal_bias_table_a1.json"

echo "=== 冒烟：γ=0.999 跑 2 iter（看 explained_var） ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
  --gamma 0.999 --iters 2 --out-dir training_history/_e25b_smoke > training_history/_e25b_smoke.log 2>&1
echo "rc=$?"
"$P" -u _tmp_dump_keys.py training_history/_e25b_smoke \
  explained_var,v_target_std,ratio_p99,clip_frac,upg_l2,coins_p90,entropy 2>&1 | tail -10
