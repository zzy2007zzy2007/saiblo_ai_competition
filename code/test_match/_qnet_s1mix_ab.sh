#!/usr/bin/env bash
# 实验：combo + s1_mix vs combo（2026-11-02，terminal Q 网，16 局）。
# A 臂 = 当前 combo 再加 s1 持久 Q 网项：class_prior=1 + s1_mix=0.3 + s2_mix=0.3。
# B 臂 = 当前 combo（无 s1_mix）：class_prior=1 + s2_mix=0.3。
# 目的：看 s1 阶段再加带权 Q 网项，有没有在 combo 基础上再增益。
# 判定 = A vs B 配对胜率 + 血差 t CI（8 对镜像）。
#
# 用法：
#   bash code/test_match/_qnet_s1mix_ab.sh    # 16 局 = seeds 100..107 × 2
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTDIR="match_results/qnet_s1mix_ab"
TAG="qs1mix"
W1="${W1:-0.3}"
W2="${W2:-0.3}"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[qs1mix] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[qs1mix] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

CKPT="training_history/qnet_action/qnet_terminal.pt"
mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[qs1mix] A(combo+s1_mix=$W1) vs B(combo, s2_mix=$W2)   seeds=[$SEEDS] jobs=$JOBS"
echo "[qs1mix] A: class_prior=1 + s1_mix=$W1 + s2_mix=$W2；B: class_prior=1 + s2_mix=$W2（无 s1_mix）"
echo "[qs1mix] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[qs1mix] $(date '+%F %T')"
echo "=============================================================="

FLAT_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_QNET_CKPT=$CKPT;AZAI_QNET_CLASS_PRIOR=1;AZAI_QNET_S1_MIX=$W1;AZAI_QNET_S2_MIX=$W2"
MCTS_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_QNET_CKPT=$CKPT;AZAI_QNET_CLASS_PRIOR=1;AZAI_QNET_S2_MIX=$W2"
export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_$TAG"
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$FLAT_ENV" --mcts-env "$MCTS_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[qs1mix] 结束 rc=$rc  $(date '+%F %T')"
echo "[qs1mix] 分析："
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTDIR --stderr-tag $TAG --label-a 'A(combo+s1mix)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTDIR/summary.json"
