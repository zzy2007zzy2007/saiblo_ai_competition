#!/usr/bin/env bash
# COIN_ALPHA × K_KILL 组合试验（2026-11-08）：3 组镜像 A/B，每组 16 局（seeds 100-107 × 2 座位）。
#
#   A 臂（挑战）= 现役 v3 + 叶子系数；B 臂（对照）= 现役 v3（K_KILL=COIN_ALPHA=0）。
#   现役 v3 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（--flat-env）/ B = 现役（--mcts-env）。
#   方案：docs/plan_coin_kill_combo_20261108.md
#
# 两种用法（都走 git-bash）：
#   ① sanity（冒烟，**短回合 + 3 组并行**，只验证不崩/env 生效/dump 落盘，不跑满）：
#        SEEDS="100" JOBS=2 ROUNDS=100 PARALLEL=1 bash code/test_match/_coin_kill_combo_ab.sh
#   ② 完整跑（**串行、跑满 512**）：
#        bash code/run_logged.sh coin_kill_combo_ab bash code/test_match/_coin_kill_combo_ab.sh
#   ⚠️ sanity 用 ROUNDS 截断 ⇒ 非 terminal ⇒ verdict=hp_tiebreak（不是 engine），这是预期、不是 bug。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="match_results/coin_kill_combo_ab_20261108"
# sanity 可覆盖（完整跑不设）：
#   ROUNDS=100  → 每局只跑 100 回合截断（快、够验证）；PARALLEL=1 → 3 组后台并行。
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
PARALLEL="${PARALLEL:-0}"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[combo] !! 读不到 BASE" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

# label | A 臂额外 env（叠加在 COMMON 上）
# ⚠️ 2026-11-08：**变量名不能叫 `GROUPS`** —— bash 里 `GROUPS` 是只读特殊数组（当前用户的
#   gid 列表），赋值会被静默忽略、`$GROUPS` 展开成 "197121" 这种 gid ⇒ for 循环只剩
#   一个假组 ⇒ `--ai0-env` 里塞进非法片段、每局 0 秒崩（实测踩到）。
GROUP_SPECS=(
    "g1|AZAI_LEAF_COIN_ALPHA=0.1"
    "g2|AZAI_LEAF_KILL_K=0.01;AZAI_LEAF_COIN_ALPHA=0.1"
    "g3|AZAI_LEAF_KILL_K=0.03;AZAI_LEAF_COIN_ALPHA=0.1"
)

# 先校验所有组定义（在 fork 之前，串行/并行都能拦住坏定义）
for spec in "${GROUP_SPECS[@]}"; do
    case "$spec" in
        *"|"*) ;;
        *) echo "[combo] !! 组定义解析失败（缺 '|'）: $spec" >&2; exit 2 ;;
    esac
    label="${spec%%|*}"; extra="${spec#*|}"
    [ -n "$label" ] && [ -n "$extra" ] || { echo "[combo] !! 组定义有空字段: $spec" >&2; exit 2; }
done

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[combo] COIN_ALPHA × K_KILL 组合试验（3 组镜像 A/B）"
echo "[combo] 现役 v3 = ... AZAI_FLAT_SPARSE_UCB=1 AZAI_SPARSE_UCB_PERDECISION=1"
echo "[combo] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[combo] rounds=${ROUNDS:-满(512)} parallel=$PARALLEL"
echo "[combo] $(date '+%F %T')"
echo "=============================================================="

run_group() {
    local spec="$1"
    local label="${spec%%|*}"; extra="${spec#*|}"
    local OUTDIR="$OUTROOT/$label"
    # 完整树 dump（口径同 K_TOWER/K_KILL A/B：DUMP=1 + CANDS=chosen + EVERY=4 + TREES=1 默认）。
    # A/B 各一个目录（dump_a / dump_b），事后按"中选候选的完整树"分析叶子值/候选 Q/机制。
    local DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
    local A_ENV="$COMMON;$extra;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
    local B_ENV="$COMMON;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
    [ "$A_ENV" = "$B_ENV" ] && { echo "[combo] !! $label 两臂 env 完全相同，A/B 无意义" >&2; return 2; }
    mkdir -p "$OUTDIR"
    echo ""
    echo "[combo] ── $label：A=+$extra  vs  B=现役 ──"
    echo "[combo] $label A 额外 env = $extra"
    echo "[combo] $label A_ENV = $A_ENV"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$label"
    "$P" -u code/test_match/ab_search_modes.py \
        $ROUNDS_ARG \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$A_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    local rc=${PIPESTATUS[0]}
    echo "[combo] $label 结束 rc=$rc  $(date '+%F %T')"
    return "$rc"
}

rc=0
if [ "$PARALLEL" = "1" ]; then
    # sanity 用：3 组后台并行（每组 jobs 要小，总进程 ≤16 核）
    PIDS=()
    for spec in "${GROUP_SPECS[@]}"; do
        run_group "$spec" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
        wait "$pid" || rc=1
    done
else
    # 完整跑用：串行
    for spec in "${GROUP_SPECS[@]}"; do
        run_group "$spec" || rc=1
    done
fi

echo ""
echo "[combo] 全部跑完 rc=$rc $(date '+%F %T')"
exit "$rc"
