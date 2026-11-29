#!/usr/bin/env bash
# **count 模式自检的 a（time 键集合）与 e（续训）**（b 已通过：count 的 T=40 vs T=200 前 3 iter 0 差异）
#   a.  `--anneal-mode time`（默认）⇒ jsonl **没有** count 模式的键
#   e.  count 模式：跑 4 iter（ckpt 在 iter2）→ 从 `iter0002.pt` 续到 4（T 保持 40）
#       ⇒ iter2/3 的 `goal_bias_p_none`/`pick_prob`/`eta_applied`/`N_progress` 与不中断**逐位相同**
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_count_checks
mkdir -p "$OUT"
COMMON="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
--games-per-iter 8 --workers 4 --gamma 0.995 --minibatch 4096 --ckpt-every 2 --seed 0 --device cuda \
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 --goal-bias-min-count 0 \
--goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 --goal-bias-table code/test_match/goal_bias_table_a1.json"
CNT="--anneal-mode count --anneal-Mp 150 --anneal-Meta 150 --anneal-none-weight 3 --anneal-residual 0"

echo "=== a: time 模式（默认）跑 3 iter ==="
env AZAI_PPO_V3_POS_MAX_MS=20000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
  --iters 3 --out-dir "$OUT/time40" > "$OUT/time40.log" 2>&1
echo "  rc=$?"

echo "=== e1: count 模式跑 4 iter（不中断，作对照） ==="
env AZAI_PPO_V3_POS_MAX_MS=20000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON $CNT \
  --iters 4 --out-dir "$OUT/cnt4_ref" > "$OUT/cnt4_ref.log" 2>&1
echo "  rc=$?"

echo "=== e2: count 模式只跑 2 iter（存 ckpt） ==="
env AZAI_PPO_V3_POS_MAX_MS=20000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON $CNT \
  --iters 2 --out-dir "$OUT/cnt4_res" > "$OUT/cnt4_res1.log" 2>&1
echo "  rc=$?"

echo "=== e3: 从 iter0002.pt 续到 4（T 保持 40） ==="
env AZAI_PPO_V3_POS_MAX_MS=20000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON $CNT \
  --iters 4 --iters-mode total --resume "$OUT/cnt4_res/iter0002.pt" \
  --out-dir "$OUT/cnt4_res" > "$OUT/cnt4_res2.log" 2>&1
echo "  rc=$?"

echo
echo "=== 判定 ==="
"$P" -u _tmp_count_verify2.py
