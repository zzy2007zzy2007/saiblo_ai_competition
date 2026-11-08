#!/usr/bin/env bash
# 优化阶梯：A(稀疏 UCB 树) vs B(flat rollout)，每档 16 局，两臂**只差 AZAI_FLAT_SPARSE_UCB**（2026-11-07）。
#
#   L0: AZAI_CAND_MODE=unified                                        （裸对照，已在另一批跑）
#   L1: AZAI_CAND_MODE=unified_single                                 （跨类修复）
#   L2: L1 + AZAI_FORCE_SALVAGE_LIGHT=2                                （强制拆塔凑金币）
#   L3: L2 + AZAI_CAND_LIGHT_HOLD_ONLY=1                               （cd==0 只许 闪电/HOLD）
#   L4: L3 + AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt
#          + AZAI_QNET_S2_MIX=0.3                                     （Q 网评分加权，最强）
#
# 其余一律 = `_us_vs_external.sh` 的 BASE（AZAI_CKPT=posnet_A_k5_m32 / AZAI_MODE=pos-only /
# AZAI_POSPIN=mc_quiet / AZAI_FLAT_HORIZON=16 / AZAI_FLAT_ROLLOUTS=64 …）。
#
# 关于 Q 网（L4）：`AZAI_QNET_S2_MIX` 的现役语义是
#     s2' = zscore_{候选集}(s2) + w · zscore_{候选集}(Q(s,bundle))
# 这段代码在 `FlatRolloutGreedy.search()` 里位于"候选打分循环之后"，只吃 `scores`
# ⇒ 对 flat（scores = 64 条叶子 V 均值）和稀疏 UCB（scores = 树根 W/N）**同一段代码、同一口径**，
# 不需要额外的钩子（实证：`code/test_match/smoke_sparse_ucb_qnetmix.py`）。
#
# 用法（git-bash）：bash code/test_match/_sparse_ucb_ladder_ab.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[ladder] !! 读不到 BASE" >&2; exit 2; }

# 每档的公共优化 env（两臂相同）；A 臂再追加 sparse + dump
declare -A RUNG=(
    [l1]="AZAI_CAND_MODE=unified_single"
    [l2]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2"
    [l3]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1"
    [l4]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt;AZAI_QNET_S2_MIX=0.3"
    # P1/P2 = 打 pin 的**绝对强度标尺**（B 臂 = BASE 默认 pin，不是"只差 sparse"的对照）
    [p1]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt;AZAI_QNET_S2_MIX=0.3"
    [p2]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt;AZAI_QNET_S2_MIX=0.3;AZAI_FEAT_FIREABLE=1;AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt"
    # P1-B = 同批次的**flat 对照**（L4 全套优化但用 flat rollout）vs pin ⇒ 让"稀疏 vs flat 打 pin"同批次可比
    [p1b]="AZAI_CAND_MODE=unified_single;AZAI_FORCE_SALVAGE_LIGHT=2;AZAI_CAND_LIGHT_HOLD_ONLY=1;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt;AZAI_QNET_S2_MIX=0.3"
)
declare -A OUTDIR=(
    [l1]="match_results/sparse_ucb_ladder_l1_vs_flat_20261107"
    [l2]="match_results/sparse_ucb_ladder_l2_vs_flat_20261107"
    [l3]="match_results/sparse_ucb_ladder_l3_vs_flat_20261107"
    [l4]="match_results/sparse_ucb_ladder_l4_vs_flat_20261107"
    [p1]="match_results/sparse_ucb_p1_vs_pin_20261107"
    [p2]="match_results/sparse_ucb_p2_fireable_vs_pin_20261107"
    [p1b]="match_results/sparse_ucb_p1b_flat_vs_pin_20261107"
)

for R in l1 l2 l3 l4 p1 p2 p1b; do
    OUT="${OUTDIR[$R]}"
    COMMON="$BASE;${RUNG[$R]};AZAI_CAND_VERBOSE=1"
    A_ENV="$COMMON;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_PATH=$OUT/dump;AZAI_SPARSE_UCB_DUMP_CANDS=chosen+hold"
    # P1/P2 的 B 臂 = 部署 pin；L1-L4 的 B 臂 = 同档 env；P1-B 的 A 臂是 **flat**（不设 sparse）+ B = pin
    case "$R" in
        p1|p1b|p2) B_ENV="$BASE;AZAI_CAND_VERBOSE=1" ;;
        *)         B_ENV="$COMMON" ;;
    esac
    if [ "$R" = "p1b" ]; then
        A_ENV="$COMMON"      # 只差"不设 AZAI_FLAT_SPARSE_UCB" ⇒ flat rollout
    fi
    mkdir -p "$OUT"
    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_$R"
    echo "=============================================================="
    echo "[ladder] $R → $OUT   ($(date '+%F %T'))"
    echo "[ladder] 公共优化: ${RUNG[$R]}"
    "$P" -u code/test_match/ab_search_modes.py \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUT" --flat-env "$A_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUT/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[ladder] $R 结束 rc=$rc  $(date '+%F %T')"
    case "$R" in p1|p1b|p2) LB="B(pin)" ;; *) LB="B(flat,$R)" ;; esac
    "$P" -u code/test_match/analyze_fireable_vs_hardcode_ab.py \
        --out-dir "$OUT" --stderr-tag "$R" --seeds "$(echo $SEEDS | tr ' ' ',')" \
        --label-a "A(sparse-UCB,$R)" --label-b "$LB" \
        --json "$OUT/summary.json" > "$OUT/summary.log" 2>&1
    echo "[ladder] $R 分析 → $OUT/summary.log"
done
echo "[ladder] 全部结束 $(date '+%F %T')"
