#!/usr/bin/env bash
# `AZAI_QMLP_LEAF_K=λ`（叶子值 `+= λ × Σ 路径动作 Q_mlp`）vs 现役 —— 镜像 A/B（2026-11-15）。
#
# 背景（`docs/plan_qmlp_leaf_20261115.md`）：
#   搜索的叶子只让值网看 (board, stats) ⇒ 对「这一路做了什么动作」是瞎的。
#   `AZAI_LEAF_LIGHTNING_K` 已证明「叶子补一个动作项」这条机制通（常数 × 流量计数）；
#   本臂把常数换成**从搜索 Q 蒸馏出来的小 MLP**（stats42 + action24 → 128 → 128 → 1，
#   **无 board CNN**，单次前向 ~42 µs）：
#       leaf_v += λ × Σ_{根→叶 路径上每个我方动作} Q_mlp(stats42(s_i), encode_ops(a_i))   含 HOLD
#
#   A 臂（挑战）= 现役 + `AZAI_QMLP_LEAF_K=<λ>` + `AZAI_QMLP_CKPT=<ckpt>`
#   B 臂（对照）= 现役（未设 ⇒ λ=0，逐位不变、零开销）
#   现役 = BASE + unified + AZAI_FLAT_SPARSE_UCB=1 + AZAI_SPARSE_UCB_PERDECISION=1。
#   座位约定：A = 挑战臂（`--flat-env`）/ B = 现役（`--mcts-env`）；
#            读 A 胜率 >50% 或 Δhp(A−B)>0 = 挑战臂更好（**别读反**）。
#   样本量：32 局（seeds 100-115 × 2 座位）。32 局/臂的 2SE ≈ ±18pp ⇒ 单看点估计会骗人。
#
# λ 三档（`LAMS`，默认 `0.1 0.2 0.05`）：0.1 是主档（= 计划里的中间档），0.2 是**唯一**可能压过
#   叶子噪声的档（决策内 ΣQ 的 std ≈ 0.016 ⇒ λ×它 = 0.0016/0.0032 值网单位），0.05 是下界对照。
#   ⚠️ 每一档都是**一次完整 A/B**（32 局 × 2 臂 = 64 局），三档 ≈ 3× 5-8 h。
#
# ⚠️ CPU 抢占：这台机器上跑着别的 A/B / 采集时**不要**启动本 A/B。
#   脚本启动前会数 python 进程，≥ `MAX_PY`（默认 4）就：
#     * `WAIT_CPU=1`（默认）：**每 120 s 轮询等待**，直到机器空下来再开跑；
#     * `WAIT_CPU=0`：直接 `exit 3`（照 `_cand_resample_ab.sh` 的行为）。
#   确认空闲后可 `SKIP_CPU_CHECK=1` 强跑。
#
# 用法（git-bash，一律走 run_logged）：
#   完整三档 A/B：
#       WAIT_CPU=1 bash code/run_logged.sh qmlp_leaf_ab bash code/test_match/_qmlp_leaf_ab.sh
#   只跑一档：
#       LAMS="0.1" bash code/run_logged.sh qmlp_leaf_ab_01 bash code/test_match/_qmlp_leaf_ab.sh
#   sanity（短回合，只验证不崩/env 生效/dump 落盘）：
#       SEEDS="100" JOBS=2 ROUNDS=60 OUTROOT=match_results/_sanity_qmlp_leaf_ab \
#           bash code/test_match/_qmlp_leaf_ab.sh
#   ⚠️ sanity 用 ROUNDS 截断 ⇒ 非 terminal ⇒ verdict=hp_tiebreak（不是 engine），这是预期。
#   ⚠️ sanity 跑完必须清掉 OUTROOT 再正式跑（否则 `--resume` 会把截断局当成"已有结果"）。
#   分析（每档一个 markdown）：
#       D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_qmlp_leaf.py \
#           --root match_results/qmlp_leaf_ab_20261115 --md-out docs/qmlp_leaf_ab_20261115.md
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-8}"
SEEDS="${SEEDS:-100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
RETRY="${RETRY:-1}"
GAME_TIMEOUT_S="${GAME_TIMEOUT_S:-14400}"
OUTROOT="${OUTROOT:-match_results/qmlp_leaf_ab_20261115}"
LAMS="${LAMS:-0.1 0.2 0.05}"
CKPT="${QMLP_CKPT:-checkpoints/qmlp_leaf_stats42_search.pt}"
ROUNDS_ARG=""
[ -n "${ROUNDS:-}" ] && ROUNDS_ARG="--rounds $ROUNDS"
MAX_PY="${MAX_PY:-4}"
WAIT_CPU="${WAIT_CPU:-1}"

# ── 0. CPU 抢占检查（别的 A/B / 采集在跑时不要启动；默认**等待**而不是退出）──────────
#   ⚠️ 不能用 `tasklist /FI ...`：git-bash 会把 `/FI` 当成路径来转换（`D:/Program Files/Git/FI`）。
#   `ps -W` 是 git-bash 自带、直接列 Windows 进程，不需要转义。
count_py() { ps -W 2>/dev/null | grep -c -i 'python\.exe' || true; }
if [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
    _n_py="$(count_py)"; _n_py="${_n_py:-0}"
    echo "[qmlp-ab] 当前 python 进程数 = $_n_py（阈值 MAX_PY=$MAX_PY）"
    if [ "$_n_py" -ge "$MAX_PY" ]; then
        if [ "$WAIT_CPU" != "1" ]; then
            cat >&2 <<EOF
[qmlp-ab] !! 机器上已有 $_n_py 个 python 进程 ⇒ 现在跑 A/B 会互相抢 CPU。
[qmlp-ab]    等它们跑完；或 WAIT_CPU=1（轮询等待）/ SKIP_CPU_CHECK=1（强跑）。
EOF
            exit 3
        fi
        echo "[qmlp-ab] 有 $_n_py 个 python 在跑 ⇒ WAIT_CPU=1：每 120 s 查一次，等机器空下来再开跑"
        while :; do
            sleep 120
            _n_py="$(count_py)"; _n_py="${_n_py:-0}"
            echo "[qmlp-ab] $(date '+%F %T') python 进程数 = $_n_py"
            [ "$_n_py" -lt "$MAX_PY" ] && break
        done
        echo "[qmlp-ab] CPU 空下来了（$_n_py < $MAX_PY）⇒ 开始"
    fi
fi

BASE="$(sed -n 's/^BASE="\(.*\)"$/\1/p' code/test_match/_us_vs_external.sh)"
[ -n "$BASE" ] || { echo "[qmlp-ab] !! 读不到 BASE" >&2; exit 2; }
# 本实验只动「叶子值的动作项」这一个旋钮 ⇒ 不许与别的动作项叠在一起（否则读不出归因）
case "$BASE" in
    *AZAI_LEAF_LIGHTNING_K*|*AZAI_LEAF_KILL_K*|*AZAI_LEAF_BUILD_K*|*AZAI_LEAF_TOWER_K*|\
    *AZAI_CAND_LIGHTNING_S1_REWARD*|*AZAI_QMLP_LEAF_K*)
        echo "[qmlp-ab] !! BASE 里已经出现了动作/闪电奖励项，先查清再跑" >&2; exit 2 ;;
esac
[ -f "$CKPT" ] || { echo "[qmlp-ab] !! 小 MLP ckpt 不存在: $CKPT" >&2; exit 2; }

COMMON="$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1"

echo "=============================================================="
echo "[qmlp-ab] 叶子 += λ × Σ 路径动作 Q_mlp（AZAI_QMLP_LEAF_K）vs 现役"
echo "[qmlp-ab] BASE   = $BASE"
echo "[qmlp-ab] COMMON = $COMMON"
echo "[qmlp-ab] ckpt   = $CKPT"
echo "[qmlp-ab] λ 档位 = [$LAMS]（每档一次完整 A/B：32 局镜像）"
echo "[qmlp-ab] seeds=[$SEEDS] jobs=$JOBS paired-sides out=$OUTROOT"
echo "[qmlp-ab] rounds=${ROUNDS:-满(512)}  $(date '+%F %T')"
echo "=============================================================="

rc_all=0
for LAM in $LAMS; do
    TAG="$(printf 'lam%s' "$(echo "$LAM" | tr -d '.')")"
    A_EXTRA="AZAI_QMLP_LEAF_K=$LAM;AZAI_QMLP_CKPT=$CKPT"
    A_BASE="$COMMON;$A_EXTRA"
    B_BASE="$COMMON"
    A_MINUS="${A_BASE/;$A_EXTRA/}"
    [ "$A_BASE" = "$B_BASE" ] && { echo "[qmlp-ab] !! 两臂 env 完全相同" >&2; exit 2; }
    [ "$A_MINUS" = "$B_BASE" ] || {
        echo "[qmlp-ab] !! A/B 不只差一个变量：A_MINUS=$A_MINUS vs B=$B_BASE" >&2; exit 2; }

    OUTDIR="$OUTROOT/$TAG/res"
    DUMP_COMMON=";AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"
    A_ENV="$A_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_a$DUMP_COMMON"
    B_ENV="$B_BASE;AZAI_SPARSE_UCB_DUMP_PATH=$OUTDIR/dump_b$DUMP_COMMON"
    mkdir -p "$OUTDIR"

    echo ""
    echo "--------------------------------------------------------------"
    echo "[qmlp-ab] λ=$LAM（tag=$TAG）  $(date '+%F %T')"
    echo "[qmlp-ab] A_ENV = $A_ENV"
    echo "[qmlp-ab] B_ENV = $B_ENV"
    echo "--------------------------------------------------------------"

    export MVS_STDERR_SUFFIX=1
    export AB_SEARCH_SUFFIX_TAG="_qmlp${TAG}"
    "$P" -u code/test_match/ab_search_modes.py \
        $ROUNDS_ARG \
        --seeds $SEEDS --jobs "$JOBS" --paired-sides \
        --out-dir "$OUTDIR" \
        --flat-env "$A_ENV" --mcts-env "$B_ENV" \
        --resume --retry-invalid "$RETRY" --game-timeout-s "$GAME_TIMEOUT_S" \
        2>&1 | tee "$OUTDIR/_run.log"
    rc=${PIPESTATUS[0]}
    echo "[qmlp-ab] λ=$LAM 跑完 rc=$rc $(date '+%F %T')"
    [ "$rc" -ne 0 ] && rc_all="$rc"

    # 档与档之间再过一次 CPU 检查（上一档可能留下僵尸/子进程）—— 只在 WAIT_CPU=1 时等待
    if [ "$WAIT_CPU" = "1" ] && [ "${SKIP_CPU_CHECK:-0}" != "1" ]; then
        while [ "$(count_py)" -ge "$MAX_PY" ]; do
            echo "[qmlp-ab] 下一档前等待 CPU（$(count_py) 个 python）$(date '+%F %T')"
            sleep 120
        done
    fi
done

echo ""
echo "[qmlp-ab] 全部档位跑完 rc=$rc_all $(date '+%F %T')"
echo "[qmlp-ab] 下一步（分析）:"
echo "[qmlp-ab]   $P -u code/test_match/analyze_qmlp_leaf.py \\"
echo "[qmlp-ab]       --root $OUTROOT --md-out docs/qmlp_leaf_ab_20261115.md"
exit "$rc_all"
