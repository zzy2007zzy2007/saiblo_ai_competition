#!/usr/bin/env bash
# COIN_ALPHA × K_KILL 组合试验（2026-11-08）：3 组镜像 A/B，每组 16 局（seeds 100-107 × 2 座位）。
#
#   A 臂（挑战）= 现役 v3 + 叶子系数；B 臂（对照）= 现役 v3（K_KILL=COIN_ALPHA=0）。
#   现役 v3 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（--flat-env）/ B = 现役（--mcts-env）。
#   方案：docs/plan_coin_kill_combo_20261108.md
#
# 用法（git-bash）：bash code/test_match/_coin_kill_combo_ab.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="match_results/coin_kill_combo_ab_20261108"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[combo] !! 读不到 BASE" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

# label | A 臂额外 env（叠加在 COMMON 上）
GROUPS="
g1|AZAI_LEAF_COIN_ALPHA=0.1
g2|AZAI_LEAF_KILL_K=0.01;AZAI_LEAF_COIN_ALPHA=0.1
g3|AZAI_LEAF_KILL_K=0.03;AZAI_LEAF_COIN_ALPHA=0.1
"

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[combo] COIN_ALPHA × K_KILL 组合试验（3 组镜像 A/B）"
echo "[combo] 现役 v3 = ... AZAI_FLAT_SPARSE_UCB=1 AZAI_SPARSE_UCB_PERDECISION=1"
echo "[combo] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[combo] $(date '+%F %T')"
echo "=============================================================="

for grp in $GROUPS; do
    label="${grp%%|*}"; extra="${grp#*|}"
    OUTDIR="$OUTROOT/$label"
    A_ENV="$COMMON;$extra"
    B_ENV="$COMMON"
    mkdir -p "$OUTDIR"
    echo ""
    echo "[combo] ── $label：A=+$extra  vs  B=现役 ──"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$label"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$A_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[combo] $label 结束 rc=$rc  $(date '+%F %T')"
done

echo ""
echo "[combo] 全部跑完 $(date '+%F %T')"
