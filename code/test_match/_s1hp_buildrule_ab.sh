#!/usr/bin/env bash
# 部署候选：**闪电落点现算 Δhp(H=32) + 建塔落点用战略序规则** vs 现役 —— 镜像 A/B（2026-11-17）。
#
#   A 臂（挑战）= 现役 + AZAI_CAND_LIGHT_S1HP=32 + AZAI_CAND_BUILD_RULE=1
#   B 臂（对照）= 现役
#
# 两处改动的证据都来自**隔离真对局**（只闪电 / 只建塔，不搜索）：
#   闪电：`docs/lightning_s1hp_vs_rule_20261117.md`    s1hp32 vs 规则 = 75.0% [69.4,79.9]、Δhp +7.00±0.78（n=256）
#         `docs/lightning_s1hp_h_sweep_20261117.md`   H 剂量曲线 → **32 饱和**（48/64 不升、成本 1.5-1.9×）
#   建塔：`docs/build_landing_ab_20261117.md`          rule vs 现役 = 77.3% [69.4,83.7]、Δhp +3.11±0.69（n=128）
#         （E3 训出来的网 vs 规则 = 41.0%，即"训练不如规则"）
#
# ⚠️ 已知混淆（读结果时必须知道，见 `docs/build_rule_wiring_20261117.md` §5.3）：
#   `build_rule=1` 会让**候选池变大**（13 → 26/28：关规则时 652 步就触发"48 次无新 bundle"早停，
#   开规则用满 1024 步），`p1_ms` 中位 248→315 ms（+27%）⇒ 效应里混了"搜索更充分"这一层。
#   若 A 赢，无法把收益单独归给"落点"；若要归因，另跑 `AZAI_CAND_STEPS_TOTAL=512` 的两臂对照。
#
# ⚠️ 两个 env 都只在 `AZAI_CAND_MODE=unified` 下生效（pin 路径没接）⇒ 忘了 unified 时 A 会静默等于 B。
#   跑完先查 A 臂 stderr 是否同时出现 `light_s1hp=32` 与 `build_rule=1`。
# ⚠️ 每个对局占 3 个 python 进程（driver + 2 AI）⇒ 总 ≈ JOBS*3+1，项目上限 16 ⇒ **JOBS≤5**。
#
# 用法（git-bash 全路径）：
#   JOBS=4 bash code/run_logged.sh s1hp_buildrule_ab bash code/test_match/_s1hp_buildrule_ab.sh
#   sanity：SEEDS="100" JOBS=2 ROUNDS=40 OUTROOT=match_results/_sanity_s1hp_br_ab bash <本脚本>
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-4}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="${OUTROOT:-match_results/s1hp_buildrule_vs_incumbent_ab_20261117}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
MAX_PY="${MAX_PY:-14}"
MAX_JOBS="${MAX_JOBS:-5}"
S1HP_H="${S1HP_H:-32}"

if [ "$JOBS" -gt "$MAX_JOBS" ]; then
    echo "[sbr-ab] !! JOBS=$JOBS 会产生约 $((JOBS*3+1)) 个 python 进程（上限 16 ⇒ JOBS≤5）" >&2
    exit 4
fi
if [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
    _n_py="$(ps -W 2>/dev/null | grep -c -i 'python\.exe' || true)"; _n_py="${_n_py:-0}"
    echo "[sbr-ab] 当前 python 进程数 = $_n_py（阈值 MAX_PY=$MAX_PY）"
    if [ "$_n_py" -ge "$MAX_PY" ]; then
        echo "[sbr-ab] !! 机器上已有 $_n_py 个 python 进程 ⇒ 先等它们跑完（或确认后 SKIP_CPU_CHECK=1）" >&2
        exit 3
    fi
fi

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[sbr-ab] !! 读不到 BASE" >&2; exit 2; }
case "$BASE" in
    *AZAI_CAND_LIGHT_S1HP*|*AZAI_CAND_BUILD_RULE*|*AZAI_CAND_LIGHT_RULE*|*AZAI_CAND_RESAMPLE*|*AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*|*AZAI_CAND_LIGHTNING_S1_REWARD*)
        echo "[sbr-ab] !! BASE 里已有其它候选生成/闪电/建塔旋钮，先查清再跑" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"
E1="AZAI_CAND_LIGHT_S1HP=$S1HP_H"
E2="AZAI_CAND_BUILD_RULE=1"
A_BASE="$COMMON;$E1;$E2"
B_BASE="$COMMON"
# 校验：把两项都摘掉应精确回到 B（= 只有这两个变量）
A_MINUS="${A_BASE/;$E2/}"; A_MINUS="${A_MINUS/;$E1/}"
[ "$A_BASE" = "$B_BASE" ] && { echo "[sbr-ab] !! 两臂 env 相同" >&2; exit 2; }
[ "$A_MINUS" = "$B_BASE" ] || { echo "[sbr-ab] !! A/B 不只差这两个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; exit 2; }
case "$COMMON" in *AZAI_CAND_MODE=unified*) : ;; *) echo "[sbr-ab] !! 缺 AZAI_CAND_MODE=unified" >&2; exit 2 ;; esac

OUTDIR="$OUTROOT/res"
DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
mkdir -p "$OUTDIR"

echo "=============================================================="
echo "[sbr-ab] 部署候选：闪电 s1hp($S1HP_H) + 建塔战略序规则  vs 现役"
echo "[sbr-ab] A_ENV = $A_ENV"
echo "[sbr-ab] B_ENV = $B_ENV"
echo "[sbr-ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR rounds=${ROUNDS:-满(512)} $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_s1hpbr"
"$P" -u code/test_match/ab_search_modes.py \
    $ROUNDS_ARG \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo ""
echo "[sbr-ab] 跑完 rc=$rc $(date '+%F %T')"

echo "[sbr-ab] --- env 生效自检（A 臂 AI stderr 应同时含 light_s1hp=$S1HP_H 与 build_rule=1）---"
_logs="match_results/ai*_seed*_s1hpbr_*.stderr.log"
_n_log="$(ls $_logs 2>/dev/null | wc -l)"; _n_log="$(echo "$_n_log" | tr -dc '0-9')"; _n_log="${_n_log:-0}"
_n_light="$(grep -l "light_s1hp=$S1HP_H" $_logs 2>/dev/null | wc -l)"; _n_light="$(echo "$_n_light" | tr -dc '0-9')"; _n_light="${_n_light:-0}"
_n_build="$(grep -l "build_rule=1" $_logs 2>/dev/null | wc -l)"; _n_build="$(echo "$_n_build" | tr -dc '0-9')"; _n_build="${_n_build:-0}"
echo "[sbr-ab] AI 日志 $_n_log 个；含 light_s1hp=$S1HP_H 的 $_n_light 个；含 build_rule=1 的 $_n_build 个（各应≈一半=A 臂）"
if [ "$_n_light" -eq 0 ] 2>/dev/null || [ "$_n_build" -eq 0 ] 2>/dev/null; then
    echo "[sbr-ab] !! 有 env 没生效（检查 AZAI_CAND_MODE=unified）" >&2
fi
echo "[sbr-ab] 分析： $P -u code/test_match/analyze_value_ab_behavior.py --dir $OUTDIR --seeds 100-115"
exit "$rc"
