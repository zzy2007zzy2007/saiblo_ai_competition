#!/usr/bin/env bash
# 闪电落点改用「决策时现算 Δhp_us@H」 vs 现役 posnet 落点 —— 镜像 A/B（2026-11-17）。
#
# 背景（真对局证据）：
#   `docs/lightning_s1hp_vs_rule_20261117.md`：只闪电不建塔，`s1hp32` vs 规则 = **75.0% [69.4,79.9]**、Δhp **+7.00±0.78**（n=256）
#   `docs/lightning_s1hp_h_sweep_20261117.md`：剂量曲线 H=8/16/24/32/48/64 → 29.3/43.4/57.4/**75.0**/74.2/74.6
#     ⇒ **H=32 饱和**（再长只增加成本）；helper 默认 H=32/topK=24
#   机制：Δ 不只来自杀蚁 —— 风暴刷 15 回合"危险区"让蚂蚁绕路（`game.cpp:288-298` + `ant.cpp:130-141`）
#   接线：`docs/light_s1hp_wiring_20261117.md`（`unified_cand.py:553-596` 唯一落点接线点；零影响 11/11 逐位相同）
#
#   A 臂（挑战）= 现役 + `AZAI_CAND_LIGHT_S1HP=32`
#   B 臂（对照）= 现役
#
#   ⚠️ 只在 `AZAI_CAND_MODE=unified` 下生效（pin 路径没接）⇒ 忘了 unified，A 会静默等于 B。
#      跑完先查 A 臂 stderr 有没有 `light_s1hp=32`。
#   ⚠️ 每个对局占 3 个 python 进程（driver + 2 AI）⇒ 总进程 ≈ JOBS*3+1，项目上限 16 ⇒ **JOBS≤5**。
#
# 用法（git-bash 全路径）：
#   JOBS=4 bash code/run_logged.sh light_s1hp_ab bash code/test_match/_light_s1hp_ab.sh
#   sanity：SEEDS="100" JOBS=2 ROUNDS=40 OUTROOT=match_results/_sanity_light_s1hp_ab bash <本脚本>
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-4}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="${OUTROOT:-match_results/light_s1hp_vs_incumbent_ab_20261117}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
MAX_PY="${MAX_PY:-14}"
MAX_JOBS="${MAX_JOBS:-5}"
S1HP_H="${S1HP_H:-32}"

if [ "$JOBS" -gt "$MAX_JOBS" ]; then
    echo "[s1hp-ab] !! JOBS=$JOBS 会产生约 $((JOBS*3+1)) 个 python 进程（上限 16 ⇒ JOBS≤5）" >&2
    exit 4
fi
if [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
    _n_py="$(ps -W 2>/dev/null | grep -c -i 'python\.exe' || true)"; _n_py="${_n_py:-0}"
    echo "[s1hp-ab] 当前 python 进程数 = $_n_py（阈值 MAX_PY=$MAX_PY）"
    if [ "$_n_py" -ge "$MAX_PY" ]; then
        echo "[s1hp-ab] !! 机器上已有 $_n_py 个 python 进程 ⇒ 先等它们跑完（或确认后 SKIP_CPU_CHECK=1）" >&2
        exit 3
    fi
fi

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[s1hp-ab] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_LIGHT_S1HP*|*AZAI_CAND_LIGHT_RULE*|*AZAI_CAND_RESAMPLE*|*AZAI_CAND_BUILD_RULE*|*AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*|*AZAI_CAND_LIGHTNING_S1_REWARD*)
        echo "[s1hp-ab] !! BASE 里已有其它候选生成/闪电旋钮，先查清再跑" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"
A_EXTRA="AZAI_CAND_LIGHT_S1HP=$S1HP_H"
A_BASE="$COMMON;$A_EXTRA"
B_BASE="$COMMON"
A_MINUS="${A_BASE/;$A_EXTRA/}"
[ "$A_BASE" = "$B_BASE" ] && { echo "[s1hp-ab] !! 两臂 env 相同" >&2; exit 2; }
[ "$A_MINUS" = "$B_BASE" ] || { echo "[s1hp-ab] !! A/B 不只差一个变量" >&2; exit 2; }
case "$COMMON" in *AZAI_CAND_MODE=unified*) : ;; *) echo "[s1hp-ab] !! 缺 AZAI_CAND_MODE=unified" >&2; exit 2 ;; esac

OUTDIR="$OUTROOT/res"
DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
mkdir -p "$OUTDIR"

echo "=============================================================="
echo "[s1hp-ab] 闪电落点现算 Δhp（AZAI_CAND_LIGHT_S1HP=$S1HP_H）vs 现役 posnet 落点"
echo "[s1hp-ab] A_ENV = $A_ENV"
echo "[s1hp-ab] B_ENV = $B_ENV"
echo "[s1hp-ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR rounds=${ROUNDS:-满(512)} $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_lights1hp"
"$P" -u code/test_match/ab_search_modes.py \
    $ROUNDS_ARG \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo ""
echo "[s1hp-ab] 跑完 rc=$rc $(date '+%F %T')"

echo "[s1hp-ab] --- env 生效自检（A 臂 AI stderr 应出现 light_s1hp=$S1HP_H）---"
_n_log="$(ls match_results/ai*_seed*_lights1hp_*.stderr.log 2>/dev/null | wc -l)"
_n_hit="$(grep -l "light_s1hp=$S1HP_H" match_results/ai*_seed*_lights1hp_*.stderr.log 2>/dev/null | wc -l)"
_n_log="$(echo "$_n_log" | tr -dc '0-9')"; _n_log="${_n_log:-0}"
_n_hit="$(echo "$_n_hit" | tr -dc '0-9')"; _n_hit="${_n_hit:-0}"
echo "[s1hp-ab] 含 light_s1hp=$S1HP_H 的 AI 日志 = $_n_hit / $_n_log（一半是 A 臂）"
if [ "$_n_hit" -eq 0 ] 2>/dev/null; then
    echo "[s1hp-ab] !! env 没生效（检查 AZAI_CAND_MODE=unified）" >&2
fi
echo "[s1hp-ab] 分析： $P -u code/test_match/analyze_value_ab_behavior.py --dir $OUTDIR --seeds 100-115"
exit "$rc"
