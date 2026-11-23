#!/usr/bin/env bash
# **E7 两臂串行驱动**（变体 B：logit 偏置 λ=200 vs λ=0）—— 用户明确要求**串行**
#   （8 GB 显存 + 31 GB 内存 + 16 核：一臂自己就要 ~2.6 GB 主进程 + 8 个 worker 进程）。
#
# 用法:
#   bash code/run_e7_serial.sh --wait-a   # 等 A 臂写满 40 个 iter → 门禁 → 起 B 臂（λ=0）
#   bash code/run_e7_serial.sh --only-b   # 不等，直接门禁 + 起 B 臂
#
# 两臂的公共命令（除 `--logit-bonus-*` 与 `--out-dir` 外**逐字相同**）：
#   --resume training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt
#   --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --critic vsep --aux-lambda 0
#   --arch small --pos-source s1hp --head-mlp 64 --device cuda --ckpt-every 10 --seed 0
#   --minibatch 4096        # ← 与 E6a/E6b 一致（默认 2048 ⇒ 与 E6a 的曲线不可比）
#   A 额外：--logit-bonus-lambda 200 --logit-bonus-counts-from-jsonl <E6a 的 train.jsonl>
#
# 为什么"等 A"用**数 train.jsonl 的行数**而不是查进程表：Windows 上 `wmic` 已被弃用、
# `tasklist` 只能看名字 ⇒ 按进程名判断"是不是 A 还在跑"很容易误判（会把 B 起在 A 还在跑的时候）。
# 行数到 40 是不可伪造的证据；再多等 90 s 让 8 个 worker 落干净。
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
LOG="$REPO/training_history/e7_serial_driver.log"
A_OUT="training_history/ppo_v3_e7a_logitbonus_l200"
B_OUT="training_history/ppo_v3_e7b_logitbonus_l000"
N_ITERS=40
COMMON=(--resume training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt
        --iters "$N_ITERS" --games-per-iter 32 --workers 8 --gamma 0.98 --critic vsep
        --aux-lambda 0 --arch small --pos-source s1hp --head-mlp 64 --device cuda
        --ckpt-every 10 --seed 0 --minibatch 4096)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

n_python() { tasklist //FI "IMAGENAME eq python.exe" 2>/dev/null | grep -c "python.exe" || true; }
n_iters() {
    local f="$1/train.jsonl"
    [ -f "$f" ] || { echo 0; return; }
    "$PY" -c "import sys;print(sum(1 for l in open(sys.argv[1],encoding='utf-8') if l.strip()))" "$f" 2>/dev/null || echo 0
}

gate() {                                  # $1 = 臂名
    local n; n="$(n_python)"
    log "=== gate before $1: python 进程数 = $n（要求 ≤ 6）==="
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"
    if [ "$n" -gt 6 ]; then
        for _ in $(seq 20); do sleep 30; n="$(n_python)"; [ "$n" -le 6 ] && break; done
        log "重试后 python 进程数 = $n"
        if [ "$n" -gt 6 ]; then log "✗ 仍然 > 6 ⇒ 放弃起臂"; return 1; fi
    fi
    log "✓ gate 通过（python 进程数 $n）"
    return 0
}

wait_arm_a() {
    log "=== 等 A 臂（$A_OUT）写满 $N_ITERS 个 iter（最多等 180 min）==="
    local k=0 c=0
    while [ "$k" -lt 180 ]; do
        c="$(n_iters "$A_OUT")"
        [ "$c" -ge "$N_ITERS" ] && break
        sleep 60; k=$((k + 1))
        [ $((k % 10)) -eq 0 ] && log "  …已等 ${k}min，A 现有 $c/$N_ITERS iter"
    done
    log "A 臂：$c/$N_ITERS iter"
    if [ "$c" -lt "$N_ITERS" ]; then log "✗ A 没跑满 ⇒ 不起 B（先查 A 的 output.log）"; return 1; fi
    log "再等 90 s 让 A 的 8 个 worker 落干净"; sleep 90
    return 0
}

run_b() {
    gate "e7b_logit_bonus_l000" || return 1
    log "=== 起 B 臂（λ=0，现役对照）==="
    bash code/run_logged.sh e7b_logit_bonus_l000 \
        env AZAI_PPO_V3_POS_MAX_MS=1500 "$PY" code/my_ai/az_intent/ppo_v3_train.py \
        "${COMMON[@]}" --out-dir "$B_OUT"
    local rc=$?
    log "B 臂结束 exit=$rc（iter 数 $(n_iters "$B_OUT")）"
    return $rc
}

case "${1:---wait-a}" in
    --wait-a) wait_arm_a && run_b ;;
    --only-b) gate "e7b_logit_bonus_l000" && run_b ;;
    *) echo "用法: bash code/run_e7_serial.sh [--wait-a|--only-b]" >&2; exit 2 ;;
esac
