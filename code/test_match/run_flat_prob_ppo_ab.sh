#!/usr/bin/env bash
set -euo pipefail

# A = matched constant probability; B = incumbent decay. Both use the same
# E3 PPO top-1 class menu (single-operation positions plus HOLD).
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
COMMON='AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=ppo;AZAI_POSPIN_PPO_CKPT=training_history/ppo_v3_e3_long/iter0150.pt;AZAI_POSPIN_PPO_TOPK=1;AZAI_POSPIN_PPO_KPOS=8;AZAI_POSPIN_PPO_BUILD_SCORE=s1hp;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ACT_PROB=0.219418424;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53;AZAI_EXPECT_MECH=cand_fn;AZAI_VERIFY=1;AZAI_TRACE=1'
A="$COMMON;AZAI_FLAT_PROB_MODE=const"
B="$COMMON;AZAI_FLAT_PROB_MODE=decay"

"$PY" -u code/test_match/ab_search_modes.py \
  --seeds 8101000 8101001 8101002 8101003 8101004 8101005 8101006 8101007 \
  --jobs 8 --paired-sides --retry-invalid 1 --game-timeout-s 5400 \
  --flat-env "$A" --mcts-env "$B" \
  --out-dir match_results/flat_prob_ppo_const02194_vs_decay_16
