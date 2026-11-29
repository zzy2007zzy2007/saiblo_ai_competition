#!/usr/bin/env bash
# E21 起跑前的三个冒烟（10 min）：
#   A. 不设 `--explore-beta-eps`（ε 沿用 `--explore-eps 0.2`）
#   B. 设 `--explore-beta-eps 0.2`（同一个 ε）
#      ⇒ A vs B 的 jsonl 数值应**逐位相同**（只多一个 `explore_beta_eps` 键）
#   C. E21 的真实配置（goal-bias + 奖励双开），1 iter 16 局
#      ⇒ 检查 ① 类 8 真的被执行 ② r_aux_std/adv_std ∈ 10-25% ③ explore_beta_gate_min 在涨
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
BASE="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 --gamma 0.98 --minibatch 4096 --ckpt-every 20 --seed 0 --device cuda"

echo "=== A: 不设 beta-eps ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $BASE \
  --iters 1 --games-per-iter 8 --workers 4 \
  --explore-beta 4.0 --explore-eps 0.2 --explore-scope available \
  --out-dir training_history/_e21_smokeA > training_history/_e21_smokeA.log 2>&1
echo "rc=$?"

echo "=== B: 设 beta-eps=0.2（同一个 ε） ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $BASE \
  --iters 1 --games-per-iter 8 --workers 4 \
  --explore-beta 4.0 --explore-eps 0.2 --explore-beta-eps 0.2 --explore-scope available \
  --out-dir training_history/_e21_smokeB > training_history/_e21_smokeB.log 2>&1
echo "rc=$?"

echo "=== C: E21 真实配置（双开）1 iter / 16 局 ==="
env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $BASE \
  --iters 1 --games-per-iter 16 --workers 8 \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool "5,9,8" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --explore-beta 4.0 --explore-beta-eps 0.2 --explore-scope available \
  --explore-beta-end 0 --explore-beta-gate-min-count 150 \
  --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
  --goal-bias-table code/test_match/goal_bias_table_a1.json \
  --out-dir training_history/_e21_smokeC > training_history/_e21_smokeC.log 2>&1
echo "rc=$?"

echo; echo "=== A vs B 逐字段比对 ==="
"$P" -u code/test_match/_e21_smoke_diff.py
echo; echo "=== C 的读数 ==="
"$P" -u code/test_match/_e20_monitor.py training_history/_e21_smokeC
"$P" -u code/test_match/_e20_focus_reachable.py training_history/_e21_smokeC
