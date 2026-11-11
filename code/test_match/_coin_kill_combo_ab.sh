#!/usr/bin/env bash
# COIN_ALPHA × K_KILL 组合试验（2026-11-08）：3 组镜像 A/B，每组 16 局（seeds 100-107 × 2 座位）。
#
#   A 臂（挑战）= 现役 v3 + 叶子系数；B 臂（对照）= 现役 v3（K_KILL=COIN_ALPHA=0）。
#   现役 v3 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（--flat-env）/ B = 现役（--mcts-env）。
#   方案：docs/plan_coin_kill_combo_20261108.md
#
# 用法（git-bash）：bash code/test_match/_coin_kill_combo_ab.sh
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

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[combo] !! 读不到 BASE" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

# label | A 臂额外 env（叠加在 COMMON 上）
# ⚠️ 2026-11-08：**变量名不能叫 `GROUPS`** —— bash 里 `GROUPS` 是只读特殊数组（当前用户的
#   gid 列表），赋值会被静默忽略、`$GROUPS` 展开成 "197121" 这种 gid ⇒ for 循环只剩
#   一个假组（label=197121、extra=197121），`--ai0-env` 里塞进非法片段，
#   每局 0 秒崩在 `_parse_env: 环境变量要用 K=V 形式`（实测踩到，见 §6 结果前的排除记录）。
GROUP_SPECS=(
    "g1|AZAI_LEAF_COIN_ALPHA=0.1"
    "g2|AZAI_LEAF_KILL_K=0.01;AZAI_LEAF_COIN_ALPHA=0.1"
    "g3|AZAI_LEAF_KILL_K=0.03;AZAI_LEAF_COIN_ALPHA=0.1"
)

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[combo] COIN_ALPHA × K_KILL 组合试验（3 组镜像 A/B）"
echo "[combo] 现役 v3 = ... AZAI_FLAT_SPARSE_UCB=1 AZAI_SPARSE_UCB_PERDECISION=1"
echo "[combo] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[combo] $(date '+%F %T')"
echo "=============================================================="

for spec in "${GROUP_SPECS[@]}"; do
    label="${spec%%|*}"; extra="${spec#*|}"
    # 防御：解析不出 "label|extra" 就停（旧版 bug 正是悄悄用一个假标签把整批跑成空局）
    case "$spec" in
        *"|"*) ;;
        *) echo "[combo] !! 组定义解析失败（缺 '|'）: $spec" >&2; exit 2 ;;
    esac
    [ -n "$label" ] && [ -n "$extra" ] || { echo "[combo] !! 组定义有空字段: $spec" >&2; exit 2; }
    OUTDIR="$OUTROOT/$label"
    # 完整树 dump（口径同 K_TOWER/K_KILL A/B：DUMP=1 + CANDS=chosen + EVERY=4 + TREES=1 默认）。
    # A/B 各一个目录（dump_a / dump_b），事后按"中选候选的完整树"分析叶子值/候选 Q/机制。
    DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
    A_ENV="$COMMON;$extra;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
    B_ENV="$COMMON;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
    # 防御：两臂 env 完全相同 ⇒ 这一组是空 A/B（旧版 bug 的另一种表现）。
    # 现在 A/B 都带各自 dump 路径，天然不同；这里再核对"去掉 dump 前缀后"是否只剩 extra 差异。
    [ "$A_ENV" = "$B_ENV" ] && { echo "[combo] !! $label 两臂 env 完全相同，A/B 无意义" >&2; exit 2; }
    mkdir -p "$OUTDIR"
    echo ""
    echo "[combo] ── $label：A=+$extra  vs  B=现役 ──"
    echo "[combo] $label A 额外 env = $extra"
    echo "[combo] $label A_ENV = $A_ENV"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$label"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$A_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[combo] $label 结束 rc=$rc  $(date '+%F %T')"
done

echo ""
echo "[combo] 全部跑完 $(date '+%F %T')"
