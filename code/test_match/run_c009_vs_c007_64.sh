#!/usr/bin/env bash
set -euo pipefail

COMMON='AZAI_PPO_CKPT=checkpoints/ppo_e3_s1hp_mlp_iter0150.pt;AZAI_PPO_TEMP=0;AZAI_PPO_POS_SOURCE=adaptive_flat;AZAI_PPO_DEVICE=cpu;AZAI_PPO_V3_POS_MAX_MS=20000;AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE=critic;AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt;AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH=8;AZAI_PPO_V3_ADAPTIVE_B_PER_CAND=16;AZAI_PPO_V3_ADAPTIVE_BETA=5;AZAI_PPO_V3_ADAPTIVE_B_CAP=1024;AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS=1,4,8;AZAI_PPO_V3_ADAPTIVE_PREFIX=1;AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE=full;AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES=100000;AZAI_FLAT_PROB_MODE=const;AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH=1;AZAI_FLAT_ACT_PROB=1;AZAI_PPO_V3_ADAPTIVE_SPARSE_ACTION_SOURCE=ppo_stats;AZAI_PPO_V3_ADAPTIVE_SPARSE_MLP_SELECT=sample'

PY='D:/anaconda3/envs/pytorch-gpu/python.exe'
OUT='training_history/c009_vs_c007_64_20261202'
SEEDS=()
for s in $(seq 100 131); do SEEDS+=("$s"); done

bash code/run_logged.sh c009_vs_c007_64_20261202 "$PY" -u code/test_match/ab_search_modes.py \
  --seeds "${SEEDS[@]}" --jobs 8 --paired-sides \
  --ai-script code/test_match/ppo_v3_ai.py \
  --flat-env "${COMMON};AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK=16;AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET=full" \
  --mcts-env "$COMMON" --out-dir "$OUT" --retry-invalid 1 --game-timeout-s 5400
