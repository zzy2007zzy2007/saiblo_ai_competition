#!/usr/bin/env bash
# "单类 + Q 网" 分解消融（2026-11-05，terminal Q 网）：把 combo 拆成两个机制单独叠加。
# A1 = unified_single + class_prior（类先验，无 s2 混合）
# A2 = unified_single + s2_mix（s2 混合，无类先验）
# B  = 纯 unified_single（基线）
# 判定：哪个单独和单类叠加有加成、还是都打平（combo 已测：9W-7L 打平）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTROOT="match_results/unified_single_decomp_ab"
ARMS="${ARMS:-prior s2mix}"
W="${W:-0.3}"
CKPT="training_history/qnet_action/qnet_terminal.pt"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[usingle_decomp] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[usingle_decomp] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[usingle_decomp] A1(单类+类先验)/A2(单类+s2混合) vs B(纯单类)   arms=[$ARMS] w=$W"
echo "[usingle_decomp] seeds=[$SEEDS] jobs=$JOBS  Q网=$CKPT"
echo "[usingle_decomp] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[usingle_decomp] $(date '+%F %T')"
echo "=============================================================="

for ARM in $ARMS; do
    OUTDIR="$OUTROOT/$ARM"
    mkdir -p "$OUTDIR"
    case "$ARM" in
        prior) QEXTRA=";AZAI_QNET_CLASS_PRIOR=1" ;;
        s2mix) QEXTRA=";AZAI_QNET_S2_MIX=$W" ;;
        *) echo "[usingle_decomp] !! ARM=$ARM 不认识（prior|s2mix）" >&2; exit 2 ;;
    esac
    TAG="usingle_decomp_${ARM}"
    FLAT_ENV="$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1;AZAI_QNET_CKPT=$CKPT$QEXTRA"
    MCTS_ENV="$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$TAG"
    echo ""
    echo "[usingle_decomp] ── $ARM → $OUTDIR ──"
    echo "[usingle_decomp] A: unified_single + ${ARM}"
    echo "[usingle_decomp] B: 纯 unified_single"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$FLAT_ENV" --mcts-env "$MCTS_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[usingle_decomp] $ARM 结束 rc=$rc  $(date '+%F %T')"
done

echo ""
echo "[usingle_decomp] 分析："
for ARM in $ARMS; do
    echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTROOT/$ARM --stderr-tag usingle_decomp_${ARM} --label-a 'A(usingle+${ARM})' --label-b 'B(纯unified_single)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTROOT/$ARM/summary.json"
done
