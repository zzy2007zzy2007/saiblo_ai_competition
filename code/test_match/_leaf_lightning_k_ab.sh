#!/usr/bin/env bash
# 闪电动作价值叶子系数 `AZAI_LEAF_LIGHTNING_K` × 3 档 vs 现役 —— 镜像 A/B（2026-11-12）。
#
# 背景：反事实差分探针测出「放闪电」的因果贡献 **+4.10 HP**（t=19、赢率 +20pp，四重口径稳定，
#   `docs/counterfactual_probe_20261112.md`）。这里把它做成叶子流量系数
#   `叶子值 += λ × 我方放闪电次数`，看「数据驱动的动作价值表」能不能复现/超过手写 K_KILL
#   （K=0.01 → 62.5%、闪电 +43%，`docs/perdecision_ant_value_tuning_20261107.md` §12）。
#   计划：`docs/plan_leaf_lightning_k_20261112.md`。
#
#   A 臂（挑战）= 现役 + `AZAI_LEAF_LIGHTNING_K=<λ>`，λ ∈ {0.05, 0.10, 0.20} = 1/2/4 HP
#                  （叶子值 [-1,1] = 20HP ⇒ +4.10HP 折算 0.205 值网单位，三档都取在它下方）；
#   B 臂（对照）= 现役（K_KILL = 0，即默认）。
#   ⚠️ A 臂**必须**关掉 K_KILL：闪光的 +4.1 HP 已含它带来的击杀，叠加会重复计击杀。
#      本脚本在启动前会硬校验 A_ENV 里没有 `AZAI_LEAF_KILL_K`。
#   现役 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（`--flat-env`）/ B = 现役（`--mcts-env`）；读 A 胜率 >50% 或 Δhp>0 = 挑战臂更好。
#   样本量：**32 局/档**（seeds 100-115 × 2 座位）—— 16 局只能分辨 ±25pp，噪声太大
#   （2026-11-12 追加要求）。三档合计 96 局，jobs=8 串行约 6-9 h。
#
# 用法（git-bash，一律走 run_logged）：
#   第一批（λ 三档 0.05/0.10/0.20，已跑完 2026-11-13）：
#       JOBS=4 PARALLEL=1 bash code/run_logged.sh leaf_lightning_k_ab bash code/test_match/_leaf_lightning_k_ab.sh
#   第二批（λ 两档极端 0.5/1.0；只有两组 ⇒ 每组 jobs=6、总 12 进程）：
#       LAMBDAS="0.5 1.0" JOBS=6 PARALLEL=1 bash code/run_logged.sh leaf_lightning_k_extreme_ab bash code/test_match/_leaf_lightning_k_ab.sh
#   sanity（短回合 + 3 组并行，只验证不崩/env 生效/dump 落盘）：
#       SEEDS="100" JOBS=2 ROUNDS=60 PARALLEL=1 bash code/test_match/_leaf_lightning_k_ab.sh
#   ⚠️ sanity 用 ROUNDS 截断 ⇒ 非 terminal ⇒ verdict=hp_tiebreak（不是 engine），这是预期。
#   ⚠️ sanity 跑完必须清掉 OUTROOT 再正式跑（否则 `--resume` 会把截断局当成"已有结果"）。
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="match_results/leaf_lightning_k_vs_incumbent_ab_20261112"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
PARALLEL="${PARALLEL:-0}"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[lk] !! 读不到 BASE" >&2; exit 2; }
# 现役不该带 K_KILL（A 臂要"闪电单开"）
case "$BASE" in *AZAI_LEAF_KILL_K*) echo "[lk] !! BASE 里出现了 AZAI_LEAF_KILL_K，先查清再跑" >&2; exit 2 ;; esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

# label | A 臂额外 env（叠加在 COMMON 上；**只有** AZAI_LEAF_LIGHTNING_K）
#
# λ 列表可由 `LAMBDAS` 覆盖（默认五档）。标签 = `lk` + λ×100 三位补零
# （0.05→lk005、0.1→lk010、0.2→lk020、0.5→lk050、1.0→lk100）。
#   第一批（2026-11-13 上午）：LAMBDAS="0.05 0.10 0.20" → 三档各 32 局；
#   第二批（同日晚）：            LAMBDAS="0.5 1.0"       → 两档极端值各 32 局（强度上界）。
LAMBDAS="${LAMBDAS:-0.05 0.10 0.20 0.5 1.0}"
GROUP_SPECS=()
for _lam in $LAMBDAS; do
    # 纯 bash 造标签（不要用 awk：Windows 的 git-bash/PowerShell 环境下不一定在 PATH 上）
    _int="${_lam%%.*}"
    _frac="${_lam#*.}"
    _frac="${_frac}00"
    _frac="${_frac:0:2}"
    _tag="$(printf '%d%02d' "$_int" "$((10#${_frac}))")"
    GROUP_SPECS+=("lk${_tag}|AZAI_LEAF_LIGHTNING_K=${_lam}")
done
unset _lam _int _frac _tag

# 先校验所有组定义（fork 之前，串行/并行都能拦住坏定义）
for spec in "${GROUP_SPECS[@]}"; do
    case "$spec" in *"|"*) ;; *) echo "[lk] !! 组定义解析失败（缺 '|'）: $spec" >&2; exit 2 ;; esac
    label="${spec%%|*}"; extra="${spec#*|}"
    [ -n "$label" ] && [ -n "$extra" ] || { echo "[lk] !! 组定义有空字段: $spec" >&2; exit 2; }
    case "$extra" in
        AZAI_LEAF_LIGHTNING_K=*) ;;
        *) echo "[lk] !! $label 的额外 env 不是纯 LIGHTNING_K: $extra" >&2; exit 2 ;;
    esac
    case "$extra" in
        *AZAI_LEAF_KILL_K*) echo "[lk] !! $label 带了 KILL_K（会与闪电 +4.1 重复计击杀）: $extra" >&2; exit 2 ;;
    esac
done
echo "[lk] BASE = $BASE"
echo "[lk] COMMON = $COMMON"

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[lk] 闪电动作价值叶子系数（AZAI_LEAF_LIGHTNING_K）× 3 档 vs 现役（K_KILL=0）"
echo "[lk] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[lk] rounds=${ROUNDS:-满(512)} parallel=$PARALLEL"
echo "[lk] $(date '+%F %T')"
echo "=============================================================="

run_group() {
    local spec="$1"
    local label="${spec%%|*}"; extra="${spec#*|}"
    local OUTDIR="$OUTROOT/$label"
    # 完整树 dump（口径同 K_KILL/BUILD_K 的 A/B：DUMP=1 + CANDS=chosen + EVERY=4 + TREES=1 默认）
    local DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
    local A_BASE="$COMMON;$extra"
    local B_BASE="$COMMON"
    local A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
    local B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
    [ "$A_BASE" = "$B_BASE" ] && { echo "[lk] !! $label 两臂 env 完全相同，A/B 无意义" >&2; return 2; }
    # 再确认"只差 LIGHTNING_K"：把 A_BASE 里那段 ;extra 摘掉后必须与 B_BASE 逐字相同
    local A_MINUS="${A_BASE/;$extra/}"
    [ "$A_MINUS" = "$B_BASE" ] || { echo "[lk] !! $label A/B 不只差一个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; return 2; }
    mkdir -p "$OUTDIR"
    echo ""
    echo "[lk] ── $label：A=+$extra  vs  B=现役(K_KILL=0) ──"
    echo "[lk] $label A_ENV = $A_ENV"
    echo "[lk] $label B_ENV = $B_ENV"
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
    echo "[lk] $label 结束 rc=$rc  $(date '+%F %T')"
    return "$rc"
}

rc=0
if [ "$PARALLEL" = "1" ]; then
    PIDS=()
    for spec in "${GROUP_SPECS[@]}"; do
        run_group "$spec" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
        wait "$pid" || rc=1
    done
else
    for spec in "${GROUP_SPECS[@]}"; do
        run_group "$spec" || rc=1
    done
fi

echo ""
echo "[lk] 全部跑完 rc=$rc $(date '+%F %T')"
exit "$rc"
