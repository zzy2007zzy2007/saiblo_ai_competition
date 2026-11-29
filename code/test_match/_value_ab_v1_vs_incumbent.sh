#!/usr/bin/env bash
# V₁（terminal 标签、256 局新数据重训，**只换 value_state**）vs 现役 —— 镜像 A/B（2026-11-11）。
#
#   A 臂 = checkpoints/v1_terminal_grafted.pt（graft_value_state.py 把 v1_terminal.pt 的 value_state
#          嫁接到现役，class/pos/backbone 逐位 = 现役 ⇒ 单变量 = 只换 value）。
#   B 臂 = 现役 checkpoints/posnet_A_k5_m32.pt（BASE 里已含）。
#   座位约定：A = 挑战臂（--flat-env）/ B = 现役（--mcts-env）。
#   目的：离线探针显示 V₁ 塔价崩（+0.589→−0.094）、蚁价涨（+0.621→+0.694），
#         真实对局看它到底更强还是更弱、行为会不会「卖塔 churn」。
#
# 用法（git-bash）：bash code/test_match/_value_ab_v1_vs_incumbent.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTDIR="match_results/value_v1_vs_incumbent_ab_20261111"
GRAFTED="checkpoints/v1_terminal_grafted.pt"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[v1ab] !! 读不到 BASE" >&2; exit 2; }

# 嫁接（只换 value_state；--verify 会自检 class/pos 逐位=现役、value 已换）
if [ ! -f "$GRAFTED" ]; then
    echo "[v1ab] 嫁接 V₁ 的 value_state → $GRAFTED"
    "$P" -u code/test_match/graft_value_state.py \
        --base checkpoints/posnet_A_k5_m32.pt \
        --arm training_history/value_retrain_v2/v1_terminal.pt \
        --out "$GRAFTED" || { echo "[v1ab] !! 嫁接失败" >&2; exit 2; }
fi
"$P" -u code/test_match/graft_value_state.py --verify "$GRAFTED" || { echo "[v1ab] !! 嫁接校验失败" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"
DUMP=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
A_ENV="$COMMON;AZAI_CKPT=$GRAFTED;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP"
B_ENV="$COMMON;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP"

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[v1ab] A(V₁ value_state) vs B(现役 valnet_A2)  镜像 A/B"
echo "[v1ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR"
echo "[v1ab] $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_v1ab"
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[v1ab] 结束 rc=$rc  $(date '+%F %T')"
