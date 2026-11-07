#!/usr/bin/env bash
# 稀疏 UCB 树 vs plain unified —— **纯搜索差异**的配对 A/B（2026-11-07）。
#
# 设计（用户 2026-11-07 拍板）：
#   A 臂 = BASE + AZAI_CAND_MODE=unified + AZAI_FLAT_SPARSE_UCB=1（稀疏 PUCT 树，默认参数
#          AZAI_SPARSE_UCB_ROUNDS=1,4,8 / c_puct=1.0 / 先验 stats_mlp_bce_e30.pt）
#   B 臂 = BASE + AZAI_CAND_MODE=unified（默认 flat rollout：random+decay(1,3)+share_prefix）
#   ⇒ 两臂**除 AZAI_FLAT_SPARSE_UCB 这一个开关外环境逐字相同**（同网 `posnet_A_k5_m32`、
#      同 `AZAI_MODE=pos-only`、同 `AZAI_POSPIN=mc_quiet` …）。
#   ⚠️ **不要**加 `AZAI_CAND_LIGHT_HOLD_ONLY` / `AZAI_FORCE_SALVAGE_LIGHT` / `AZAI_QNET_S2_MIX`
#      （那是另一条"硬编码"参照组，本次主实验是纯搜索对照）。
#   ⚠️ 该组对手是 plain unified（都是我们自己的 AI），不是外部 exe —— 所以不用
#      `_us_vs_external.sh` 的 ladder，而是 `ab_search_modes.py` 的 A/B 驱动（同 harness 同判据）。
#
# 判据：A 胜率（Wilson）、配对 Δhp（A−B，按 seed 先平均两座位）、行为（拆塔/闪电/建塔、
#       cd==0 时建塔比例）。分析脚本：`analyze_fireable_vs_hardcode_ab.py`（通用，A=日志后缀座位）。
#
# 用法（git-bash）：
#   bash code/test_match/_sparse_ucb_ab.sh
#   冒烟（24 回合截断，2 局）：ROUNDS_SMOKE=1 JOBS=2 SEEDS="100 101" bash code/test_match/_sparse_ucb_ab.sh
#   ⚠️ 单进程 8 jobs，启动前确认机器上没有别的对局在跑（`Get-CimInstance … match_via_sdk`）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-10800}"
OUTDIR="match_results/sparse_ucb_vs_unified_ab_20261107"
SUFFIX_TAG="${SUFFIX_TAG:-_spv}"          # trace/stderr 文件名后缀（分析脚本 --stderr-tag 用）

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[spv] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_MODE*) echo "[spv] !! BASE 里已含 AZAI_CAND_MODE ⇒ 停" >&2; exit 2 ;;
    *AZAI_FLAT_SPARSE_UCB*) echo "[spv] !! BASE 里已含 AZAI_FLAT_SPARSE_UCB ⇒ 停" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1"
# A 臂额外开**诊断 dump**（默认关；只写 JSONL，不改搜索行为 —— 见 docs/sparse_ucb_dump_format_20261107.md）
A_DUMP=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump;AZAI_SPARSE_UCB_DUMP_CANDS=chosen+hold"
A_ENV="$COMMON;AZAI_FLAT_SPARSE_UCB=1${A_DUMP:-}"
B_ENV="$COMMON"

mkdir -p "$OUTDIR"
echo "=============================================================="
echo "[spv] A(稀疏UCB树) vs B(plain unified：默认 flat rollout)"
echo "[spv] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR"
echo "[spv] BASE 与 _us_vs_external.sh 的 BASE 逐字相同（${#BASE} 字符）；"
echo "[spv] 两臂只差 AZAI_FLAT_SPARSE_UCB；稀疏参数用默认 rounds=1,4,8 / c_puct=1.0"
echo "[spv] $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1                 # stderr 带上 _p<seat> 后缀（行为分析要区分座位）
export AB_SEARCH_SUFFIX_TAG="$SUFFIX_TAG" # 并发批次唯一前缀，避免覆盖别人的 trace/stderr
"$P" -u code/test_match/ab_search_modes.py \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo "[spv] 结束 rc=$rc  $(date '+%F %T')"

echo ""
echo "[spv] 分析（胜负/Δhp/行为）："
echo "  $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py \\"
echo "      --out-dir $OUTDIR --stderr-tag ${SUFFIX_TAG#_} --seeds $(echo $SEEDS | tr ' ' ',') \\"
echo "      --label-a 'A(稀疏UCB树)' --label-b 'B(plain unified)' \\"
echo "      --json $OUTDIR/summary.json"
