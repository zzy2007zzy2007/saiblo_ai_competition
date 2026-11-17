#!/usr/bin/env bash
# 闪电落点改用「半径 3 内敌蚁最多」规则 vs 现役 posnet 落点 —— 镜像 A/B（2026-11-17）。
#
# 背景（真对局证据）：`docs/lightning_landing_net_vs_rule_20261117.md`
#   只闪电不建塔的真对局 A/B（256 局）：**规则臂胜率 67.2%**（net 32.8%，Wilson [27.4,38.8]）、
#   配对 Δhp **−3.20±0.76 HP**；两臂闪电次数相同（12.79 vs 12.81、转换率 100%）⇒ 差异纯来自落点。
#   机制：规则每发多命中（2.34 vs 3.15 只）⇒ 多击杀 ⇒ 多金币收入（击杀给币）⇒ 更多闪电（正循环）。
#   接线：`docs/light_rule_wiring_20261117.md`（`unified_cand.py:498-502` 唯一改动点；零影响已对拍）
#
#   A 臂（挑战）= 现役 + `AZAI_CAND_LIGHT_RULE=1`（闪电落点用规则，其它类仍走 posnet）
#   B 臂（对照）= 现役
#   现役 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1
#
#   ⚠️ **`AZAI_CAND_LIGHT_RULE` 只在 `AZAI_CAND_MODE=unified` + `AZAI_SEARCH=flat` 下生效**；
#      pin 路径（`bundle_mcts._topk_candidates`）没接 ⇒ 若忘了 unified，A 臂会静默等于 B 臂。
#      跑完务必先查 A 臂 stderr 里有没有 `light_rule=1` 再判胜负。
#   ⚠️ CPU 抢占：机器上还有采集在跑时脚本会退出（`MAX_PY`，默认 8）；确认空闲可 `SKIP_CPU_CHECK=1`。
#
# 用法（git-bash 全路径，一律走 run_logged）：
#   JOBS=8 bash code/run_logged.sh light_rule_ab bash code/test_match/_light_rule_ab.sh
#   sanity（短回合）：
#     SEEDS="100" JOBS=2 ROUNDS=60 OUTROOT=match_results/_sanity_light_rule_ab \
#         bash code/test_match/_light_rule_ab.sh
#   ⚠️ sanity 用 ROUNDS 截断 ⇒ verdict=hp_tiebreak 是预期；跑完清掉 OUTROOT 再正式跑。
#   分析：
#     D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_value_ab_behavior.py \
#         --dir <OUTROOT>/res --seeds 100-115
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="${OUTROOT:-match_results/light_rule_vs_incumbent_ab_20261117}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
MAX_PY="${MAX_PY:-8}"
# 2026-11-17：**每个对局占 3 个 python 进程**（`ab_search_modes` 的一个 game 子进程 + 2 个 AI 子进程）
#   ⇒ 总进程 ≈ JOBS*3 + 1。项目红线是**总进程 ≤16**（历史上 24 并发游戏出过 DPC_WATCHDOG 蓝屏）
#   ⇒ **JOBS≤5**。JOBS=8 实测 25 个进程，已被杀掉过一次。
MAX_JOBS="${MAX_JOBS:-5}"
if [ "$JOBS" -gt "$MAX_JOBS" ]; then
    cat >&2 <<EOF
[lr-ab] !! JOBS=$JOBS 会产生约 $((JOBS*3+1)) 个 python 进程，超过总进程上限 16（= JOBS≤5）。
[lr-ab]    JOBS=8 实测 25 个（历史蓝屏原因）。请用 JOBS=$MAX_JOBS 或更小；确认要强跑就 MAX_JOBS=99。
EOF
    exit 4
fi

if [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
    _n_py="$(ps -W 2>/dev/null | grep -c -i 'python\.exe' || true)"
    _n_py="${_n_py:-0}"
    echo "[lr-ab] 当前 python 进程数 = $_n_py（阈值 MAX_PY=$MAX_PY）"
    if [ "$_n_py" -ge "$MAX_PY" ]; then
        cat >&2 <<EOF
[lr-ab] !! 机器上已有 $_n_py 个 python 进程（多半是采集）⇒ 现在跑 A/B 会互相抢 CPU。
[lr-ab]    等采集跑完，或确认空闲后：SKIP_CPU_CHECK=1 ... 重新执行。
EOF
        exit 3
    fi
fi

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[lr-ab] !! 读不到 BASE" >&2; exit 2; }
# 只动「闪电落点」这一个旋钮 ⇒ 不许与闪电奖励/其它候选生成旋钮叠加（否则读不出归因）
case "$BASE" in
    *AZAI_CAND_LIGHT_RULE*|*AZAI_CAND_RESAMPLE*|*AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*|*AZAI_CAND_LIGHTNING_S1_REWARD*)
        echo "[lr-ab] !! BASE 里出现了闪电奖励/候选生成旋钮，先查清再跑" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"
A_EXTRA="AZAI_CAND_LIGHT_RULE=1"
A_BASE="$COMMON;$A_EXTRA"
B_BASE="$COMMON"
A_MINUS="${A_BASE/;$A_EXTRA/}"
[ "$A_BASE" = "$B_BASE" ] && { echo "[lr-ab] !! 两臂 env 完全相同" >&2; exit 2; }
[ "$A_MINUS" = "$B_BASE" ] || { echo "[lr-ab] !! A/B 不只差一个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; exit 2; }
# 硬校验：unified 必须在（否则 A 臂静默无效）
case "$COMMON" in *AZAI_CAND_MODE=unified*) : ;; *) echo "[lr-ab] !! COMMON 缺 AZAI_CAND_MODE=unified" >&2; exit 2 ;; esac

OUTDIR="$OUTROOT/res"
DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
mkdir -p "$OUTDIR"

echo "=============================================================="
echo "[lr-ab] 闪电落点规则（AZAI_CAND_LIGHT_RULE=1）vs 现役 posnet 落点"
echo "[lr-ab] BASE   = $BASE"
echo "[lr-ab] COMMON = $COMMON"
echo "[lr-ab] A_ENV  = $A_ENV"
echo "[lr-ab] B_ENV  = $B_ENV"
echo "[lr-ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR"
echo "[lr-ab] rounds=${ROUNDS:-满(512)}  $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_lightrule"
"$P" -u code/test_match/ab_search_modes.py \
    $ROUNDS_ARG \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo ""
echo "[lr-ab] 跑完 rc=$rc $(date '+%F %T')"

# ── env 生效自检（关键：不生效时 A==B，胜负无意义）────────────────────────────
#   ⚠️ `[unified] ... light_rule=1` 打在 **AI 子进程**的 stderr
#   （`match_results/ai{0,1}_*_seed*_lightrule_p{0,1}.stderr.log`），不是 harness 的 `res/seed*_p*.log`。
echo "[lr-ab] --- env 生效自检（A 臂 stderr 应出现 light_rule=1）---"
_n_log="$(ls match_results/ai*_seed*_lightrule_*.stderr.log 2>/dev/null | wc -l)"
_n_hit="$(grep -l 'light_rule=1' match_results/ai*_seed*_lightrule_*.stderr.log 2>/dev/null | wc -l)"
_n_log="$(echo "$_n_log" | tr -dc '0-9')"; _n_log="${_n_log:-0}"
_n_hit="$(echo "$_n_hit" | tr -dc '0-9')"; _n_hit="${_n_hit:-0}"
echo "[lr-ab] 含 light_rule=1 的 AI 日志个数 = $_n_hit / $_n_log（其中一半是 A 臂）"
if [ "$_n_hit" -eq 0 ] 2>/dev/null; then
    echo "[lr-ab] !! 没有任何 AI 日志出现 light_rule=1 ⇒ env 没生效（检查 AZAI_CAND_MODE=unified）" >&2
fi

echo "[lr-ab] 下一步（分析）："
echo "[lr-ab]   $P -u code/test_match/analyze_value_ab_behavior.py --dir $OUTDIR --seeds 100-115"
exit "$rc"
