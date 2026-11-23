#!/usr/bin/env bash
# E6 两臂 **串行** 驱动（用户明确要求：绝对不要并行 —— 8 GB 显存 + 31 GB 内存 + 16 核，
# 一臂自己就要吃掉 ~9 GB 内存峰值和 8 个 worker 进程）。
#
# 用法:
#   EXPLORE_BETA=0.001 bash code/run_e6_serial.sh      # 正式跑（E6a → 门禁 → E6b）
#   bash code/run_e6_serial.sh --gate-only             # 只跑一次门禁自检（不训练）
#
# 两臂的公共命令（除 `--out-dir` 与 `--explore-*` 外**逐字相同**）：
#   --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
#   --iters 120 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
#   --ckpt-every 10 --seed 0 --device cuda
#   **没有 `--resume`** ⇒ 从零；`arch=small` 从零训会把 `train_scope` 强制成 `full`
#   （`ppo_v3_train.py:117`，与 E5a 的 `head` 不同 —— E5a 是 resume，本次是整网从零）。
#
# 为什么要有这个脚本（而不是手动两次 `run_logged.sh`）：
#   E6 两臂各 ~7 h，**E6b 必须在 E6a 完全结束之后**才起。手动切臂需要一个整夜都在的终端；
#   这个驱动把"起臂前的门禁 → E6a → 门禁 → E6b"串成一条链，中途任何一臂失败就停，
#   不会出现"两臂同时抢同一张 GPU"的事故。
#
# 每次起臂前的门禁（`gate()`）：
#   ① `nvidia-smi` 的 **compute-apps** 里不能有别的进程占 >500 MiB；
#   ② 进程表里不能有别的 `ppo_v3_train` / `match_via_sdk` / `eval_ppo_v3` / `_tmp_ladder`
#      / `ab_search_modes`（= 别的训练或对局批次正在抢 CPU）；
#   ③ 无论过不过，都把 nvidia-smi 与 python 进程总数/总 RSS/可用内存记进
#      `training_history/e6_serial_driver.log`（= 用户要求的"起之前看一眼显存"）。
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8            # 不设 ⇒ 日志里的中文在 cp936 下乱码
PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
BETA="${EXPLORE_BETA:-0.001}"            # 见 docs/e5a_verdict_and_e6_20261122.md §3.3
EPS="${EXPLORE_EPS:-0.2}"
SCOPE="${EXPLORE_SCOPE:-all}"
DRIVER_LOG="$REPO/training_history/e6_serial_driver.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$DRIVER_LOG"; }

gate() {                                 # $1 = 臂名（只用于打印）
    log "=== gate before $1 ==="
    "$PY" "$REPO/code/_e6_gate.py" "$1" 2>&1 | tee -a "$DRIVER_LOG"
    return "${PIPESTATUS[0]}"
}

COMMON=(--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
        --iters 120 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096
        --ckpt-every 10 --seed 0 --device cuda)

# ⚠️ **必须带这个环境变量**：`ppo_v3_pos._check_slow` 的延迟看门狗默认 500 ms（用途是防
#    "引擎选错"：Python 引擎 3812 ms、C++ facade 107 ms）。E5a 在 **iter1 的采集**里撞上过一次
#    **单次 518 ms 的抖动**（iter0 正常）⇒ 把阈值提到 1500 ms（仍是 Python 引擎的 1/2.5 ⇒
#    看门狗的用途不变）。E6a 第一次启动（15:48:25）**又撞在同一条上**（iter1 的采集，
#    500 ms > 500 ms）⇒ 证据留档 `training_history/ppo_v3_e6a_scratch_noexplore_crash1/`。
POS_ENV=(env AZAI_PPO_V3_POS_MAX_MS=1500)

if [ "${1:-}" = "--gate-only" ]; then
    gate gate-only
    exit $?
fi

log "########## E6 串行开始（β(explore)=$BETA ε=$EPS scope=$SCOPE）##########"
nvidia-smi | tee -a "$DRIVER_LOG"

# ─────────────────────────── 臂 A：E6a 从零、无探索 ───────────────────────────
gate e6a || { log "❌ gate 未通过 ⇒ 不启动 E6a（先清掉别的批次）"; exit 1; }
log "▶▶▶ 启动 E6a（从零，无探索）"
bash code/run_logged.sh e6a_scratch_noexplore "${POS_ENV[@]}" "$PY" code/my_ai/az_intent/ppo_v3_train.py \
    "${COMMON[@]}" --out-dir training_history/ppo_v3_e6a_scratch_noexplore
rc=$?
log "◀◀◀ E6a 结束 rc=$rc"
if [ "$rc" -ne 0 ]; then
    log "❌ E6a 非零退出（rc=$rc）⇒ **不启动 E6b**（先看图：training_history/runs/*_e6a_*/output.log）"
    log "   已有的 ckpt（可用来 --resume 续训）: $(ls training_history/ppo_v3_e6a_scratch_noexplore/*.pt 2>/dev/null | tr '\n' ' ')"
    exit "$rc"
fi
if [ ! -f training_history/ppo_v3_e6a_scratch_noexplore/iter0120.pt ]; then
    log "❌ E6a 跑完但没找到 iter0120.pt ⇒ 不启动 E6b"
    exit 1
fi
log "✓ E6a 产物齐（iter0120.pt 在）"

# ─────────────────────────── 臂 B：E6b 从零 + 探索奖励 ───────────────────────
gate e6b || { log "❌ gate 未通过 ⇒ 不启动 E6b"; exit 1; }
log "▶▶▶ 启动 E6b（从零 + 计数式探索奖励 β=$BETA ε=$EPS scope=$SCOPE）"
bash code/run_logged.sh e6b_scratch_explore "${POS_ENV[@]}" "$PY" code/my_ai/az_intent/ppo_v3_train.py \
    "${COMMON[@]}" --explore-beta "$BETA" --explore-f inv --explore-eps "$EPS" \
    --explore-scope "$SCOPE" \
    --out-dir training_history/ppo_v3_e6b_scratch_explore
rc=$?
log "◀◀◀ E6b 结束 rc=$rc"
if [ "$rc" -ne 0 ]; then
    log "   已有的 ckpt（可用来 --resume 续训）: $(ls training_history/ppo_v3_e6b_scratch_explore/*.pt 2>/dev/null | tr '\n' ' ')"
fi
nvidia-smi | tee -a "$DRIVER_LOG"
log "########## E6 串行结束（E6a rc=0，E6b rc=$rc）##########"
exit "$rc"
