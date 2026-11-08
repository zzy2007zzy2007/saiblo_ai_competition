#!/usr/bin/env bash
# per-decision 稀疏 UCB 树 vs per-candidate（现役）—— **只差树的形态**的配对 A/B（2026-11-08）。
#
#   A（per-decision）：AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1
#                      一棵树、根 = 决策点、根子 = 全部候选 bundle，根上 PUCT **动态分配**；
#                      总迭代 = 候选数 × 64（= 现役 48×64 = 3072，**同成本，不省**）。
#   B（per-candidate，现役）：AZAI_FLAT_SPARSE_UCB=1（不设 PERDECISION）
#                      每个候选一棵树、各 64 次迭代（**均匀分配**）。
#
# 两臂其余 env 逐字相同（BASE + AZAI_CAND_MODE=unified + AZAI_CAND_VERBOSE=1）。
# A 臂开 dump（`DUMP_CANDS=all` + `DUMP_TREES=0`）：根上 48 候选的 Q/N 就是"候选访问分布"。
# 方案：`docs/plan_sparse_ucb_perdecision_20261107.md`。
#
# 用法（git-bash）：bash code/test_match/_sparse_ucb_perdecision_ab.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTDIR="match_results/sparse_ucb_perdecision_vs_percandidate_ab_20261107"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[perdec] !! 读不到 BASE" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1"
A_ENV="$COMMON;AZAI_SPARSE_UCB_PERDECISION=1;AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump;AZAI_SPARSE_UCB_DUMP_CANDS=all;AZAI_SPARSE_UCB_DUMP_TREES=0"
B_ENV="$COMMON"

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[perdec] A(per-decision 树) vs B(per-candidate 现役)"
echo "[perdec] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR"
echo "[perdec] 总迭代都是 候选数×64（A 是根上动态分配、B 是每候选均匀 64）"
echo "[perdec] $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_pd"
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[perdec] 结束 rc=$rc  $(date '+%F %T')"

echo ""
echo "[perdec] 分析（胜负/Δhp/行为）："
echo "  $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py \\"
echo "      --out-dir $OUTDIR --stderr-tag pd --seeds $(echo $SEEDS | tr ' ' ',') \\"
echo "      --label-a 'A(per-decision)' --label-b 'B(per-candidate)' \\"
echo "      --json $OUTDIR/summary.json"
