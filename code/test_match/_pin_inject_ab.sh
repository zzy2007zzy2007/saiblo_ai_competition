#!/usr/bin/env bash
# 候选 vs 评估 注入诊断（2026-11-03）：A = 纯 unified + 注入 pin 动作，B = pin。
#
# A 臂 = `AZAI_CAND_MODE=unified`（纯 unified，不带任何 Q 网）+ 每个决策把 pin 会选的动作组
#   作为**额外候选**注入 unified 候选集，让阶段2 flat rollout 一起打分（不替换候选）。
#   pin 是确定性的（我们自己的 bridge）⇒ 用 `AZAI_ORACLE_INJECT=code/test_match/az_bridge_ai.py`
#   起一个 pin oracle 实例，`AZAI_ORACLE_MODE=pin` 把 oracle 会话切到 pin 模式（并清掉注入键防递归）。
# B 臂 = pin（现役）。
# 判定：A 显著变强 ⇒ 弱在"候选生成"；A 还是 0-8 ⇒ 弱在"评估"。
# 基线：纯 unified vs pin = 0-8（已有，不重跑）。
#
# 用法：
#   bash code/test_match/_pin_inject_ab.sh    # 16 局 = seeds 100..107 × 2
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTDIR="match_results/pin_inject_ab"
TAG="pininj"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[pininj] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[pininj] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
esac

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[pininj] A(纯unified+注入pin动作) vs B(pin)   seeds=[$SEEDS] jobs=$JOBS"
echo "[pininj] A: AZAI_CAND_MODE=unified + AZAI_ORACLE_INJECT=az_bridge_ai.py + AZAI_ORACLE_MODE=pin"
echo "[pininj] BASE 与 _us_vs_external.sh:68 逐字相同（${#BASE} 字符）"
echo "[pininj] $(date '+%F %T')"
echo "=============================================================="

FLAT_ENV="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_ORACLE_INJECT=code/test_match/az_bridge_ai.py;AZAI_ORACLE_MODE=pin;AZAI_ORACLE_TIMEOUT=120"
MCTS_ENV="$BASE;AZAI_CAND_MODE=pin;AZAI_CAND_VERBOSE=1"
export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_$TAG"
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$FLAT_ENV" --mcts-env "$MCTS_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[pininj] 结束 rc=$rc  $(date '+%F %T')"
echo "[pininj] 分析："
echo "  $P -u code/test_match/analyze_qnet_prior_ab.py --out-dir $OUTDIR --stderr-tag $TAG --label-a 'A(unified+pin动作)' --seeds $(echo $SEEDS | tr ' ' ',') --json $OUTDIR/summary.json"
