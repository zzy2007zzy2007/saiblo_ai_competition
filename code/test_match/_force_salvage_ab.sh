#!/usr/bin/env bash
# 强制拆塔凑90放闪电 vs 原版 unified（2026-11-03）。
# A 臂 = 纯 unified + `AZAI_FORCE_SALVAGE_LIGHT=1`：cd==0 且 coins<90 时，强制降级拆塔
#   （按 tower_id 升序）直到 coins≥90 再放闪电；其余情况走正常 unified。最多 3 op（降级×2+闪电）。
# B 臂 = 原版 unified（无强制）。
# 判定：A 显著赢 ⇒ "拆塔凑90"有效；A 输/平 ⇒ 拆塔裸奔+手续费+HP折扣代价太大。
# 排在对局实验后面跑（--resume，16 局 = seeds 100..107 × 2）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTDIR="match_results/force_salvage_ab"
TAG="forcesalvage"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[fsalv] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[fsalv] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[fsalv] A(纯unified+强制拆塔放闪电) vs B(原版unified)   seeds=[$SEEDS] jobs=$JOBS"
echo "[fsalv] A: AZAI_CAND_MODE=unified + AZAI_FORCE_SALVAGE_LIGHT=1"
echo "[fsalv] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[fsalv] $(date '+%F %T')"
echo "=============================================================="

FLAT_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FORCE_SALVAGE_LIGHT=1"
MCTS_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1"
export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_$TAG"
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$FLAT_ENV" --mcts-env "$MCTS_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[fsalv] 结束 rc=$rc  $(date '+%F %T')"
echo "[fsalv] 分析："
echo "  $P -u code/test_match/analyze_force_salvage_ab.py --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTDIR/summary.json"
