#!/usr/bin/env bash
# 追加两个 β 探针（1 iter），因为 {0.02..1.0} 全部欠剂量（最大只有 5.41%）。
set -u
cd /d/2026智能体大赛_新2_distill || exit 1
P=D:/anaconda3/envs/pytorch-gpu/python.exe
export PYTHONIOENCODING=utf-8
OUT=training_history/_e20_calib
mkdir -p "$OUT"
for B in 2.0 4.0; do
  D="$OUT/beta_${B/./p}"
  echo "=== beta=$B -> $D ==="
  env AZAI_PPO_V3_POS_MAX_MS=2000 "$P" -u code/my_ai/az_intent/ppo_v3_train.py \
    --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
    --iters 1 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 --ckpt-every 10 \
    --seed 0 --device cuda \
    --explore-beta "$B" --explore-eps 0.2 --explore-scope available \
    --out-dir "$D" > "$OUT/beta_${B/./p}.log" 2>&1
  echo "rc=$?"
done
"$P" -u code/test_match/_e20_beta_table.py
