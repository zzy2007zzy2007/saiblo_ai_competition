#!/usr/bin/env bash
# 只强制拆塔凑90（闪电让搜索自然决策） vs 原版 unified（2026-11-05）。
# 修正上一版 `_force_salvage_ab.sh` 的设计缺陷：之前 mode=1 会在凑够90后**强制在第一个高地格放闪电**
# （位置任意、跳过搜索），污染了"拆塔凑90值不值"的结论。本版 mode=2 **只强制拆塔、不放闪电**，
# 下一回合金币够了、cd 仍 0，搜索自然决策是否/在哪放闪电。
# A 臂 = 纯 unified + `AZAI_FORCE_SALVAGE_LIGHT=2`；B 臂 = 原版 unified（无强制）。
# 判定：A 显著赢 ⇒ 拆塔凑90（闪电让搜索放）有效；A 输/平 ⇒ 上一版结论不是闪电位置造成的。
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
OUTDIR="match_results/force_salvage_only_ab"
TAG="forcesalvageonly"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[fsalvonly] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[fsalvonly] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[fsalvonly] A(纯unified+只强制拆塔凑90) vs B(原版unified)   seeds=[$SEEDS] jobs=$JOBS"
echo "[fsalvonly] A: AZAI_CAND_MODE=unified + AZAI_FORCE_SALVAGE_LIGHT=2（不放闪电，搜索决策）"
echo "[fsalvonly] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[fsalvonly] $(date '+%F %T')"
echo "=============================================================="

FLAT_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FORCE_SALVAGE_LIGHT=2"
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
echo "[fsalvonly] 结束 rc=$rc  $(date '+%F %T')"
echo "[fsalvonly] 分析："
echo "  $P -u code/test_match/analyze_force_salvage_ab.py --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTDIR/summary.json"
