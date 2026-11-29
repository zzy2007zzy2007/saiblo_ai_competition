#!/usr/bin/env bash
# 只强制拆塔凑90 + 候选类只允许闪电/HOLD（不许建塔） vs 原版 unified（2026-11-05）。
# 在 `_force_salvage_only_ab.sh`（mode=2 只拆塔不放闪电）基础上，再加 `AZAI_CAND_LIGHT_HOLD_ONLY=1`：
# 阶段1 候选类池只留 闪电(17) + HOLD(23) ⇒ 拆完塔后搜索**不能再建塔锁钱**，
# 只能"攒钱→放闪电"或 HOLD。目的：隔离"钱锁在塔里"这个唯一变量，看闪电（智能落点）到底有没有用。
# A 臂 = 纯 unified + 强制拆塔(mode2) + 只允许闪电/HOLD；B 臂 = 原版 unified（无强制）。
# 判定：A 显著赢 ⇒ "拆塔凑90 + 不重建"（闪电智能落点）有效；否则 ⇒ 之前的"拆塔不值"不是闪电位置造成的。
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
OUTDIR="match_results/force_salvage_lh_ab"
TAG="forcesalvagelh"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[fsalvage_lh] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[fsalvage_lh] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[fsalvage_lh] A(纯unified+强制拆塔mode2+只闪电/HOLD) vs B(原版unified)   seeds=[$SEEDS] jobs=$JOBS"
echo "[fsalvage_lh] A: AZAI_CAND_MODE=unified + AZAI_FORCE_SALVAGE_LIGHT=2 + AZAI_CAND_LIGHT_HOLD_ONLY=1"
echo "[fsalvage_lh] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[fsalvage_lh] $(date '+%F %T')"
echo "=============================================================="

FLAT_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1"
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
echo "[fsalvage_lh] 结束 rc=$rc  $(date '+%F %T')"
echo "[fsalvage_lh] 分析："
echo "  $P -u code/test_match/analyze_force_salvage_ab.py --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTDIR/summary.json"
