#!/usr/bin/env bash
# Execute with: bash code/run_logged.sh <experiment-name> bash code/run_ppo_e3_adaptive_flat.sh smoke|long
set -euo pipefail

mode="${1:-smoke}"
case "$mode" in
  smoke)
    iters=1
    ckpt_every=1
    out_dir="training_history/ppo_e3_adaptive_b16_smoke_20261129"
    ;;
  long)
    iters=50
    ckpt_every=10
    out_dir="training_history/ppo_e3_adaptive_b16_50x64_20261129"
    ;;
  *)
    echo "usage: $0 smoke|long" >&2
    exit 2
    ;;
esac

export PYTHONIOENCODING=utf-8
export AZAI_PPO_V3_ADAPTIVE_B_PER_CAND=16
export AZAI_PPO_V3_ADAPTIVE_BETA=0.25
export AZAI_PPO_V3_ADAPTIVE_B_CAP=1024
export AZAI_PPO_V3_ADAPTIVE_LEAF_CKPT=checkpoints/posnet_A_k5_m32.pt
export AZAI_PPO_V3_POS_MAX_MS=20000

exec D:/anaconda3/envs/pytorch-gpu/python.exe -u code/my_ai/az_intent/ppo_v3_train.py \
  --arch small --pos-source adaptive_flat --head-mlp 64 \
  --critic vsep --gae-lam 1.0 --gamma 0.99 --aux-lambda 0.1 \
  --resume checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt \
  --resume-allow-missing-explore-state 1 \
  --iters "$iters" --iters-mode relative \
  --games-per-iter 64 --workers 8 --max-rounds 512 \
  --minibatch 4096 --ckpt-every "$ckpt_every" \
  --seed 31 --device cuda --out-dir "$out_dir"
