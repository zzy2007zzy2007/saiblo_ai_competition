#!/usr/bin/env bash
# **a2 vs a1 的 5-iter 快测**（E16 配置：3 类池 5,9,8、K₁=50、gate-eta 1、无 ban、无奖励）
# 唯一变量 = `--goal-bias-table`（a2 / a1）。
# 判据（用户 2026-11-26 的指纹）：**若 HOLD 改成正权重 ⇒ 偏置局的 `coins_p90` 应上升**
#   （a1 的 E22b′ 是 128→56 崩）。另看 `upg_l2` 前 5 iter。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_a2_ab
mkdir -p "$OUT"
COMMON="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
--iters 5 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
--seed 0 --device cuda \
--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
--explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 \
--goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1"

for TB in a1 a2; do
  echo "=== table=$TB（5 iter）==="
  env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $COMMON \
    --goal-bias-table "code/test_match/goal_bias_table_${TB}.json" \
    --out-dir "$OUT/tbl_${TB}" > "$OUT/tbl_${TB}.log" 2>&1
  echo "rc=$?"
done

echo; echo "=== a1 vs a2（前 5 iter） ==="
"$P" -u _tmp_cmp_runs.py _a2_ab/tbl_a1 _a2_ab/tbl_a2 \
  coins_p90,coins_p50,upg_l2,upg_l1,hold_pct,entropy,coins_ge90_pct
echo; echo "=== 「偏置局 vs none 组」的每局 upg_l2（a2） ==="
"$P" -u code/test_match/_e18_none_group.py --arms E22b 2>/dev/null | head -4
