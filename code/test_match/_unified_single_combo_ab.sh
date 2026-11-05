#!/usr/bin/env bash
# "单类 + Q 网先验" 叠加消融（2026-11-05，terminal Q 网）。
# A 臂 = AZAI_CAND_MODE=unified_single + AZAI_QNET_CLASS_PRIOR=1 + AZAI_QNET_S2_MIX=0.3。
# 组1：A vs unified_single（纯单类，无 Q 网）——看 Q 网先验在单类基础上还能不能再加成。
# 组2：A vs pin——看叠加后离 pin 多远（对照：unified_single 单独 3-13 输 pin）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTROOT="match_results/unified_single_combo_ab"
W="${W:-0.3}"
CKPT="training_history/qnet_action/qnet_terminal.pt"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[usingle_combo] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[usingle_combo] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[usingle_combo] A(unified_single+class_prior+s2_mix=$W) vs unified_single/pin"
echo "[usingle_combo] seeds=[$SEEDS] jobs=$JOBS  Q网=$CKPT"
echo "[usingle_combo] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[usingle_combo] $(date '+%F %T')"
echo "=============================================================="

for GRP in vs_usingle vs_pin; do
    OUTDIR="$OUTROOT/$GRP"
    mkdir -p "$OUTDIR"
    case "$GRP" in
        vs_usingle) B_ENV="$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1" ;;
        vs_pin)     B_ENV="$BASE;AZAI_CAND_MODE=pin;AZAI_CAND_VERBOSE=1" ;;
        *) echo "[usingle_combo] !! GRP=$GRP 不认识" >&2; exit 2 ;;
    esac
    TAG="usingle_combo_${GRP}"
    FLAT_ENV="$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1;AZAI_QNET_CKPT=$CKPT;AZAI_QNET_CLASS_PRIOR=1;AZAI_QNET_S2_MIX=$W"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$TAG"
    echo ""
    echo "[usingle_combo] ── $GRP → $OUTDIR ──"
    echo "[usingle_combo] A: unified_single + class_prior + s2_mix=$W"
    echo "[usingle_combo] B: AZAI_CAND_MODE=${B_ENV##*AZAI_CAND_MODE=}"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$FLAT_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[usingle_combo] $GRP 结束 rc=$rc  $(date '+%F %T')"
done

echo ""
echo "[usingle_combo] 分析："
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTROOT/vs_usingle --stderr-tag usingle_combo_vs_usingle --label-a 'A(usingle+Qnet)' --label-b 'B(unified_single)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTROOT/vs_usingle/summary.json"
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTROOT/vs_pin --stderr-tag usingle_combo_vs_pin --label-a 'A(usingle+Qnet)' --label-b 'B(pin)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTROOT/vs_pin/summary.json"
