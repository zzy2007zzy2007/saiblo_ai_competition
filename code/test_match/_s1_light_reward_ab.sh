#!/usr/bin/env bash
# 阶段 1 闪电奖励 `AZAI_CAND_LIGHTNING_S1_REWARD` × 3 档 vs 现役 —— 镜像 A/B（2026-11-13）。
#
# 背景：`two_hypotheses_quant` §3.3 说「能放就放」只有 43.6%，其中 **34.3% 是闪电卡在阶段 1
#   的 bandit + top-k**（候选生成就被刷掉）；反事实差分测出闪电因果贡献 **+4.10 HP**
#   （`docs/counterfactual_probe_20261112.md`）。这里在**动作 rollout 分**上给含闪电（op 21）的
#   候选加固定偏置 λ，让它更容易进阶段 2 的 top-k。
#   与阶段 2 叶子奖励 `AZAI_LEAF_LIGHTNING_K` 正交：一个管「进不进菜单」，一个管「进了值不值」。
#   计划：`docs/plan_leaf_s1_lightning_20261113.md`；实现：`unified_cand._apply_light_reward`。
#
#   A 臂（挑战）= 现役 + `AZAI_CAND_LIGHTNING_S1_REWARD=<λ>`，λ ∈ {1, 2, 4}
#                  （量纲 = HP；反事实 +4.10 HP ⇒ 三档 = 1/4、1/2、1 倍）；
#   B 臂（对照）= 现役（λ=0，即默认）。
#   现役 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（`--flat-env`）/ B = 现役（`--mcts-env`）；读 A 胜率 >50% 或 Δhp>0 = 挑战臂更好。
#   样本量：**32 局/档**（seeds 100-115 × 2 座位）—— 16 局只能分辨 ±25pp，噪声太大。
#
# 用法（git-bash，一律走 run_logged）：
#   完整跑（3 组**并行**、每组 jobs=4 ⇒ 总 12 进程 ≤16 核；串行 3×jobs=8 更慢）：
#       JOBS=4 PARALLEL=1 bash code/run_logged.sh s1_light_reward_ab bash code/test_match/_s1_light_reward_ab.sh
#   sanity（短回合 + 3 组并行，只验证不崩/env 生效/dump 落盘）：
#       SEEDS="100" JOBS=2 ROUNDS=60 PARALLEL=1 bash code/test_match/_s1_light_reward_ab.sh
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
# 允许覆盖输出根（sanity 用，避免污染正式目录；`--resume` 会读已有结果）
OUTROOT="${OUTROOT:-match_results/s1_light_reward_vs_incumbent_ab_20261113}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
PARALLEL="${PARALLEL:-0}"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[slr] !! 读不到 BASE" >&2; exit 2; }
# 本实验只动「阶段 1 候选生成」这一个旋钮 ⇒ 不许与阶段 2 叶子奖励叠在一起（否则读不出归因）
case "$BASE" in
    *AZAI_LEAF_LIGHTNING_K*) echo "[slr] !! BASE 里出现了 AZAI_LEAF_LIGHTNING_K，先查清再跑" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

# label | A 臂额外 env（叠加在 COMMON 上；**只有** AZAI_CAND_LIGHTNING_S1_REWARD）
GROUP_SPECS=(
    "slr1|AZAI_CAND_LIGHTNING_S1_REWARD=1"
    "slr2|AZAI_CAND_LIGHTNING_S1_REWARD=2"
    "slr4|AZAI_CAND_LIGHTNING_S1_REWARD=4"
)

# 先校验所有组定义（fork 之前，串行/并行都能拦住坏定义）
for spec in "${GROUP_SPECS[@]}"; do
    case "$spec" in *"|"*) ;; *) echo "[slr] !! 组定义解析失败（缺 '|'）: $spec" >&2; exit 2 ;; esac
    label="${spec%%|*}"; extra="${spec#*|}"
    [ -n "$label" ] && [ -n "$extra" ] || { echo "[slr] !! 组定义有空字段: $spec" >&2; exit 2; }
    case "$extra" in
        AZAI_CAND_LIGHTNING_S1_REWARD=*) ;;
        *) echo "[slr] !! $label 的额外 env 不是纯 CAND_LIGHTNING_S1_REWARD: $extra" >&2; exit 2 ;;
    esac
    case "$extra" in
        *AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*)
            echo "[slr] !! $label 带了阶段 2 叶子奖励（会混淆归因）: $extra" >&2; exit 2 ;;
    esac
done
echo "[slr] BASE = $BASE"
echo "[slr] COMMON = $COMMON"

mkdir -p "$OUTROOT"
echo "=============================================================="
echo "[slr] 阶段 1 闪电奖励（AZAI_CAND_LIGHTNING_S1_REWARD）× 3 档 vs 现役（λ=0）"
echo "[slr] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[slr] rounds=${ROUNDS:-满(512)} parallel=$PARALLEL"
echo "[slr] $(date '+%F %T')"
echo "=============================================================="

run_group() {
    local spec="$1"
    local label="${spec%%|*}"; extra="${spec#*|}"
    local OUTDIR="$OUTROOT/$label"
    # 完整树 dump（口径同 lightning_k / K_KILL / BUILD_K 的 A/B：DUMP=1 + CANDS=chosen + EVERY=4 + TREES=1）
    local DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
    local A_BASE="$COMMON;$extra"
    local B_BASE="$COMMON"
    local A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
    local B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
    [ "$A_BASE" = "$B_BASE" ] && { echo "[slr] !! $label 两臂 env 完全相同，A/B 无意义" >&2; return 2; }
    # 再确认"只差 CAND_LIGHTNING_S1_REWARD"：把 A_BASE 里那段 ;extra 摘掉后必须与 B_BASE 逐字相同
    local A_MINUS="${A_BASE/;$extra/}"
    [ "$A_MINUS" = "$B_BASE" ] || { echo "[slr] !! $label A/B 不只差一个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; return 2; }
    mkdir -p "$OUTDIR"
    echo ""
    echo "[slr] ── $label：A=+$extra  vs  B=现役(λ=0) ──"
    echo "[slr] $label A_ENV = $A_ENV"
    echo "[slr] $label B_ENV = $B_ENV"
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
    echo "[slr] $label 结束 rc=$rc  $(date '+%F %T')"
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
echo "[slr] 全部跑完 rc=$rc $(date '+%F %T')"
exit "$rc"
