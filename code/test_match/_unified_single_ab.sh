#!/usr/bin/env bash
# unified_single 消融：单类约束 vs unified / vs pin（2026-11-04）。
# 组1：A = unified_single（类bandit只采1类、3头钉同类）vs B = 原版 unified（16 局）
# 组2：A = unified_single vs B = pin（16 局）
# 判定：单类约束让 unified 变强/变弱？能不能逼近 pin。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTROOT="match_results/unified_single_ab"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[usingle] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[usingle] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[usingle] A(unified_single) vs B(unified/pin)   seeds=[$SEEDS] jobs=$JOBS"
echo "[usingle] A: AZAI_CAND_MODE=unified_single（类bandit只采1类、3头钉同类）"
echo "[usingle] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[usingle] $(date '+%F %T')"
echo "=============================================================="

for GRP in vs_unified vs_pin; do
    OUTDIR="$OUTROOT/$GRP"
    mkdir -p "$OUTDIR"
    case "$GRP" in
        vs_unified) B_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1" ;;
        vs_pin)     B_ENV="$BASE;AZAI_CAND_MODE=pin;AZAI_CAND_VERBOSE=1" ;;
        *) echo "[usingle] !! GRP=$GRP 不认识" >&2; exit 2 ;;
    esac
    TAG="usingle_${GRP}"
    FLAT_ENV="$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$TAG"
    echo ""
    echo "[usingle] ── $GRP → $OUTDIR ──"
    echo "[usingle] A: ... AZAI_CAND_MODE=unified_single"
    echo "[usingle] B: ... AZAI_CAND_MODE=${B_ENV##*AZAI_CAND_MODE=}"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$FLAT_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[usingle] $GRP 结束 rc=$rc  $(date '+%F %T')"
done

echo ""
echo "[usingle] 分析："
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTROOT/vs_unified --stderr-tag usingle_vs_unified --label-a 'A(unified_single)' --label-b 'B(unified)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTROOT/vs_unified/summary.json"
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTROOT/vs_pin --stderr-tag usingle_vs_pin --label-a 'A(unified_single)' --label-b 'B(pin)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTROOT/vs_pin/summary.json"
