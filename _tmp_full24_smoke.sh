#!/usr/bin/env bash
# `goal_bias_table_full24.json` 的**冒烟**：1 iter / 8 局 / 4 workers，pool = 全部 24 类。
# 目的：证明"扩池 + 新表"能正常启动、表被正确加载（列数/哈希）、池子里的 24 个类都被抽到过。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_full24_smoke
mkdir -p "$OUT"

env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
  --iters 1 --games-per-iter 24 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 20 \
  --seed 0 --device cuda \
  --goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 \
  --explore-eps 50 --goal-bias-seat -1 \
  --goal-bias-pool "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23" \
  --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 \
  --goal-bias-table code/test_match/goal_bias_table_full24.json \
  --out-dir "$OUT" > training_history/_full24_smoke.log 2>&1
echo "rc=$?"

echo "=== 启动日志：表 / 池子 ==="
grep -e "goal_bias_table" -e "hash=" -e "pool=" -e "A1：目标条件探索" training_history/_full24_smoke.log | head -6
echo "=== 逐局抽到哪些目标 ==="
grep -e "逐局目标" training_history/_full24_smoke.log | head -2
echo "=== 汇总里 pool / targets ==="
"$P" -u _tmp_dump_keys.py "$OUT" goal_bias_pool,goal_bias_table_hash,goal_bias_none_pct,goal_bias_group_cnt 2>&1 | tail -8
