#!/usr/bin/env bash
# **E28d 重跑**（去拐杖检验）：上次跑到 7 iter 时**机器挂起**被杀（`s1hp 334099 ms`），
# 而它 `--ckpt-every 10` 且从 iter20 起 ⇒ 没来得及存 ckpt ⇒ **从 E28b 的 iter0020 重来一次**（只需 ~12 min）。
# 其余完全同 `run_e28d_crutch_off.sh`：`--explore-beta 0`（关奖励）、`--iters 30 --iters-mode total`（T 与 E28b 相同）、4 worker。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
CKPT=training_history/ppo_v3_e28b_raw_clamp64/iter0020.pt
[ -f "$CKPT" ] || { echo "❌ 没有 $CKPT"; exit 1; }
rm -rf training_history/ppo_v3_e28d_crutch_off
bash code/run_logged.sh e28d_crutch_off_v2 \
  env AZAI_PPO_V3_POS_MAX_MS=20000 D:/anaconda3/envs/pytorch-gpu/python.exe \
  code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 30 --iters-mode total --games-per-iter 32 --workers 4 --gamma 0.995 \
  --minibatch 4096 --ckpt-every 10 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 150 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-anneal-shape gauss --goal-bias-anneal-M2 60 \
  --explore-beta 0 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --resume "$CKPT" \
  --out-dir training_history/ppo_v3_e28d_crutch_off
echo "EXIT=$?"
