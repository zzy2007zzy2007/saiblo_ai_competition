#!/usr/bin/env bash
# E21 的 **β 重标定**：标定必须在 **E21 自己的动力学**里做。
# 为什么：E20 的标定（β=4 ⇒ 15.7%）是在**无 goal-bias** 的训练局上做的；E21 双开 goal-bias 后
# `adv_std` 从 2.68 涨到 19.6（7×）⇒ 同一个 β 的剂量比掉到 **4.9%**（实测 `_e21_smokeC`）。
# 所以这里在 E21 的真实配置下再扫 3 个 β，选回 10-25% 带内。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
BASE="--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 --gamma 0.98 --minibatch 4096 --ckpt-every 20 --seed 0 --device cuda"
GB="--goal-bias-c0 0.06 --goal-bias-c-grow 8 --goal-bias-avail-weight 0 --goal-bias-eta-end 0.2 --explore-eps 50 --goal-bias-seat -1 --goal-bias-pool 5,9,8 --goal-bias-min-count 50 --goal-bias-gate-fallback-frac 0 --goal-bias-gate-eta 1 --goal-bias-table code/test_match/goal_bias_table_a1.json"

for B in 8.0 12.0 20.0; do
  TAG=${B/./p}
  echo "=== beta=$B（E21 双开配置） ==="
  env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py $BASE $GB \
    --iters 1 --games-per-iter 16 --workers 8 \
    --explore-beta "$B" --explore-beta-eps 0.2 --explore-scope available \
    --explore-beta-end 0 --explore-beta-gate-min-count 150 \
    --explore-focus-classes "1,5,9,8,17" --explore-beta-gate-eta-scale 1 \
    --out-dir "training_history/_e21_calib/beta_${TAG}" > "training_history/_e21_calib/beta_${TAG}.log" 2>&1
  echo "rc=$?"
done

echo; echo "=== E21 协议下的剂量表 ==="
"$P" -u code/test_match/_e21_dose_table.py
