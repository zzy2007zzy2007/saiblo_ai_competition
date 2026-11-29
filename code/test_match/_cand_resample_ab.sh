#!/usr/bin/env bash
# `AZAI_CAND_RESAMPLE=1`（decode shuffle + 不完整类组作废重采样）vs 现役 —— 镜像 A/B（2026-11-14）。
#
# 背景：探针证明「能放闪电但候选清单没有闪电」的 23.8% 里 **98.4%** 是阶段 1 的生成问题
#   （`docs/lightning_cand_missing_probe_20261114.md`）：`_decode_group` 按类号升序 decode +
#   逐条 `can_apply` 静默丢弃 ⇒ 闪电(17)排最后、前面的建塔/升级先把金币花光。
#   修法（设计 §7 / 计划 `docs/plan_cand_resample_20261114.md`）：
#     ① decode 顺序用**决策内随机流** shuffle（`self._rng`，状态指纹种子化 ⇒ 可复现）；
#     ② 不完整类组（有槽被真丢）**作废重采样**，不推进游标、不记账 N[c]（收敛到单类束）；
#     ③ 连续作废 8 次 ⇒ 单类束兜底（跳过位置已穷尽的形状），再不行才停。
#
#   A 臂（挑战）= 现役 + `AZAI_CAND_RESAMPLE=1`
#   B 臂（对照）= 现役（未设 = 0，逐位不变）
#   现役 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（`--flat-env`）/ B = 现役（`--mcts-env`）；
#            读 A 胜率 >50% 或 Δhp(A−B)>0 = 挑战臂更好（**别读反**）。
#   样本量：32 局（seeds 100-115 × 2 座位）—— 16 局只能分辨 ±25pp，噪声太大。
#
# ⚠️ CPU 抢占：这台机器上跑着 192 局采集（8 workers）时**不要**启动本 A/B。
#   脚本启动前会数 python 进程，≥ `MAX_PY`（默认 8）就退出；确认空闲后可用 `SKIP_CPU_CHECK=1` 强跑。
#
# 用法（git-bash，一律走 run_logged）：
#   完整 A/B：
#       JOBS=8 bash code/run_logged.sh cand_resample_ab bash code/test_match/_cand_resample_ab.sh
#   sanity（短回合，只验证不崩/env 生效/dump 落盘）：
#       SEEDS="100" JOBS=2 ROUNDS=60 OUTROOT=match_results/_sanity_cand_resample_ab \
#           bash code/test_match/_cand_resample_ab.sh
#   ⚠️ sanity 用 ROUNDS 截断 ⇒ 非 terminal ⇒ verdict=hp_tiebreak（不是 engine），这是预期。
#   ⚠️ sanity 跑完必须清掉 OUTROOT 再正式跑（否则 `--resume` 会把截断局当成"已有结果"）。
#   分析：
#       D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_cand_resample.py \
#           --root match_results/cand_resample_vs_incumbent_ab_20261114 \
#           --md-out docs/cand_resample_ab_20261114.md
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="${OUTROOT:-match_results/cand_resample_vs_incumbent_ab_20261114}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
MAX_PY="${MAX_PY:-8}"

# ── 0. CPU 抢占检查（192 局采集在跑时别启动）──────────────────────────────────
#   ⚠️ 不能用 `tasklist /FI ...`：git-bash 会把 `/FI` 当成路径来转换（`D:/Program Files/Git/FI`）。
#   `ps -W` 是 git-bash 自带、直接列 Windows 进程，不需要转义。实测采集在跑时 = 8~9。
if [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
    _n_py="$(ps -W 2>/dev/null | grep -c -i 'python\.exe' || true)"
    _n_py="${_n_py:-0}"
    echo "[crs-ab] 当前 python 进程数 = $_n_py（阈值 MAX_PY=$MAX_PY；采集在跑时通常 8~9）"
    if [ "$_n_py" -ge "$MAX_PY" ]; then
        cat >&2 <<EOF
[crs-ab] !! 机器上已有 $_n_py 个 python 进程（多半是 192 局采集）⇒ 现在跑 A/B 会互相抢 CPU。
[crs-ab]    等采集跑完，或确认空闲后：SKIP_CPU_CHECK=1 ... 重新执行。
[crs-ab]    （A/B 32 局 × 2 臂，jobs=$JOBS，正常需要 5-8 h。）
EOF
        exit 3
    fi
fi

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[crs-ab] !! 读不到 BASE" >&2; exit 2; }
# 本实验只动「阶段 1 候选生成」这一个旋钮 ⇒ 不许与阶段 1/2 的闪电奖励叠在一起（否则读不出归因）
case "$BASE" in
    *AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*|*AZAI_CAND_LIGHTNING_S1_REWARD*)
        echo "[crs-ab] !! BASE 里出现了闪电奖励，先查清再跑" >&2; exit 2 ;;
esac

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"
A_EXTRA="AZAI_CAND_RESAMPLE=1"
A_BASE="$COMMON;$A_EXTRA"
B_BASE="$COMMON"
A_MINUS="${A_BASE/;$A_EXTRA/}"
[ "$A_BASE" = "$B_BASE" ] && { echo "[crs-ab] !! 两臂 env 完全相同" >&2; exit 2; }
[ "$A_MINUS" = "$B_BASE" ] || { echo "[crs-ab] !! A/B 不只差一个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; exit 2; }

OUTDIR="$OUTROOT/res"
DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
mkdir -p "$OUTDIR"

echo "=============================================================="
echo "[crs-ab] decode shuffle + 不完整类组作废重采样（AZAI_CAND_RESAMPLE=1）vs 现役"
echo "[crs-ab] BASE   = $BASE"
echo "[crs-ab] COMMON = $COMMON"
echo "[crs-ab] A_ENV  = $A_ENV"
echo "[crs-ab] B_ENV  = $B_ENV"
echo "[crs-ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTDIR"
echo "[crs-ab] rounds=${ROUNDS:-满(512)}  $(date '+%F %T')"
echo "=============================================================="

export MVS_STDERR_SUFFIX=1
export AB_SEARCH_SUFFIX_TAG="_candresample"
"$P" -u code/test_match/ab_search_modes.py \
    $ROUNDS_ARG \
    --seeds $SEEDS --jobs "$JOBS" --paired-sides \
    --out-dir "$OUTDIR" \
    --flat-env "$A_ENV" --mcts-env "$B_ENV" \
    --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
    2>&1 | tee "$OUTDIR/_run.log"
rc=${PIPESTATUS[0]}
echo ""
echo "[crs-ab] 跑完 rc=$rc $(date '+%F %T')"
echo "[crs-ab] 下一步（分析）:"
echo "[crs-ab]   D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_cand_resample.py \\"
echo "[crs-ab]       --root $OUTROOT --md-out docs/cand_resample_ab_20261114.md"
exit "$rc"
