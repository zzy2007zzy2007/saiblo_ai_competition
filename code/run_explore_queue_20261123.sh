#!/usr/bin/env bash
# 探索实验队列：**E8b → E9 → E10 严格串行**（2026-11-23/24；接手上一轮失败的队列）。
#
# 用法:
#   bash code/run_explore_queue_20261123.sh                    # 三臂全跑（默认）
#   bash code/run_explore_queue_20261123.sh --arms=e8b         # 只跑 E8b
#   bash code/run_explore_queue_20261123.sh --arms=e9,e10      # 只跑后两臂
#   bash code/run_explore_queue_20261123.sh --print-cmd        # 只打印三臂命令（不跑）
#
# 三臂（**共同部分逐字相同**，只差开关）:
#   --arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0 \
#   --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096 \
#   --ckpt-every 10 --seed 0 --device cuda      且 env AZAI_PPO_V3_POS_MAX_MS=1500
#   ① E8b = 从零 + λ=0（同 commit 的**干净对照**）        → ppo_v3_e8b_scratch_control
#   ② E9  = 从零 + share 单边 λ=25                        → ppo_v3_e9_scratch_share25
#   ③ E10 = 从零 + 子集偏置（seat 0 ⇒ 同一局内真 A/B）    → ppo_v3_e10_subset_bias_p25
#     候选池 = 4 个 L1 升级（1/5/9）+ **SNIPER(8)** + 4 个超武（17-20）+ 2 个基地类（21/22）= 10 个。
#     ⚠️ `1,5,9,8,...` 里的 **8 = SNIPER** 是 2026-11-24 中途加的（父 agent/用户决定）：
#        `diag_l2_upgrade_value` 实测 QUICK→SNIPER 是**唯一两个口径都为正**的二级升级
#        （1a +2.30 / 1b +2.99），且亚军 4015 座 L2 塔全是 SNIPER ⇒ 放进池子零成本。
#        类 13 故意排除（歧义：BASIC→PRODUCER 与 PRODUCER→PRODUCER_FAST 共用类号）。
#
# 纪律（用户 2026-11-23 明确要求）:
#   · **串行**：一臂 `iter0040.pt` 落盘且进程退出后，才起下一臂（本脚本顺序执行 = 天然串行）
#   · **起臂前**打印并记录：python 进程数（≤6 才拿得到 8 workers）、bash 驱动数、gate 读数
#   · **起臂后**从 `output.log` 抓两行证据：`ResidentPool: workers=N` + 启动 banner（λ/f/one_sided/subset）
#   · **不留"等条件"的僵尸驱动**：所有等待都在本进程内的循环里（不再 detach 第二个脚本）
#   · 某臂 rc≠0 或 **30 分钟没有新 iter** ⇒ 按 PID 杀掉该臂 + 停止整队（**不盲目重试**）
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
DLOG="$REPO/training_history/explore_queue_20261123.log"
POS_ENV=(env AZAI_PPO_V3_POS_MAX_MS=1500)
COMMON=(--arch small --pos-source s1hp --head-mlp 64 --critic vsep --aux-lambda 0
        --iters 40 --games-per-iter 32 --workers 8 --gamma 0.98 --minibatch 4096
        --ckpt-every 10 --seed 0 --device cuda)

E8B="training_history/ppo_v3_e8b_scratch_control"
E9="training_history/ppo_v3_e9_scratch_share25"
E10="training_history/ppo_v3_e10_subset_bias_p25"
ARMS="e8b,e9,e10"
WAIT_MAX_S=$((30 * 60))          # 无新 iter 的容忍上限
PY_MAX=6                         # 起臂前 python 进程数上限（16 - 6 = 10 ≥ 8 workers）

while [ $# -gt 0 ]; do
    case "$1" in
        --arms=*)      ARMS="${1#--arms=}" ;;
        --print-cmd)   ARMS="print" ;;
        -h|--help)     sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "[driver] 不认识的参数 '$1'" >&2; exit 2 ;;
    esac
    shift
done

log() { echo "[$(date '+%F %T')] $*" | tee -a "$DLOG"; }

pycount() {
    powershell -NoProfile -Command \
        '(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count' \
        2>/dev/null | tr -d '\r\n '
}

#: bash 驱动现场（**只报**，不做判断 —— 判据在 gate 里）。`--arms=e6b` 那种残留驱动会出现在这里。
bashinfo() {
    local raw
    raw=$(powershell -NoProfile -Command \
        "Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | Select-Object -ExpandProperty CommandLine" \
        2>/dev/null | tr -d '\r')
    local n total
    total=$(printf '%s\n' "$raw" | grep -c . || true)
    n=$(printf '%s\n' "$raw" | grep -cE 'run_e6_serial|_e6_start|run_e7_serial|_e6_stop_at' || true)
    echo "bash.exe 共 ${total} 个（其中 e6/e7 残留驱动 ${n} 个）"
    if [ "${n:-0}" -gt 0 ]; then
        printf '%s\n' "$raw" | grep -E 'run_e6_serial|_e6_start|run_e7_serial|_e6_stop_at' \
            | sed 's/^/    残留驱动: /'
    fi
}

#: 按 PID 杀掉 "命令行含某 out-dir" 的 python 进程树（只在判 STALL 时用）
kill_arm() {
    local out="$1" pids pid
    pids=$(powershell -NoProfile -Command \
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*${out}*' } | Select-Object -ExpandProperty ProcessId" \
        2>/dev/null | tr -d '\r')
    for pid in $pids; do
        log "    kill PID $pid（$out）"
        powershell -NoProfile -Command "Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue" >/dev/null 2>&1
    done
    sleep 5
    log "    杀后 python 进程数 = $(pycount)"
}

print_cmd() {
    log "[driver] COMMON: ${COMMON[*]}"
    log "[driver] env:    ${POS_ENV[*]}"
    log "[driver] E8b : $PY code/my_ai/az_intent/ppo_v3_train.py ${COMMON[*]} --out-dir $E8B"
    log "[driver] E9  : $PY code/my_ai/az_intent/ppo_v3_train.py ${COMMON[*]} --logit-bonus-lambda 25 --logit-bonus-f share --logit-bonus-one-sided 1 --out-dir $E9"
    log "[driver] E10 : $PY code/my_ai/az_intent/ppo_v3_train.py ${COMMON[*]} --logit-bonus-f none --logit-bonus-subset-p 0.25 --logit-bonus-subset-k 2 --logit-bonus-subset-b 2.5 --logit-bonus-subset-pool 1,5,9,8,17,18,19,20,21,22 --logit-bonus-subset-seat 0 --out-dir $E10"
}

#: 一条臂：门禁 → 等进程数 ≤6 → 起臂 → 抓证据 → 等退出（内含 STALL 看门狗）→ 出读数
#  $1 = tag（也是 run_logged 的实验名）；$2 = out-dir；其余 = 额外参数
run_arm() {
    local tag="$1" out="$2"
    shift 2
    local t0 s0 t1 rc
    log "══════════ $tag：起臂前检查 ══════════"
    log "  [现场] $(bashinfo)"
    "$PY" "$REPO/code/_e6_gate.py" "$tag" 2>&1 | tee -a "$DLOG"
    local g="${PIPESTATUS[0]}"
    if [ "$g" -ne 0 ]; then
        log "❌ $tag 门禁未通过（rc=$g）⇒ **整队停止**（不清场不重试）"
        return 11
    fi
    local n i
    for i in $(seq 1 40); do
        n=$(pycount)
        log "  起臂前 python 进程数 = $n（上限 $PY_MAX；超了就拿不到 8 workers）"
        [ "${n:-99}" -le "$PY_MAX" ] && break
        sleep 15
    done
    [ "${n:-99}" -le "$PY_MAX" ] || { log "❌ python 进程数 $n > $PY_MAX ⇒ 不启动 $tag"; return 12; }

    mkdir -p "$out"
    t0=$(date '+%F %T'); s0=$(date +%s)
    log "▶▶▶ $tag 启动 $t0  out-dir=$out"
    log "▶▶▶ 命令: ${POS_ENV[*]} $PY code/my_ai/az_intent/ppo_v3_train.py ${COMMON[*]} $* --out-dir $out"
    bash code/run_logged.sh "$tag" "${POS_ENV[@]}" "$PY" \
        code/my_ai/az_intent/ppo_v3_train.py "${COMMON[@]}" "$@" --out-dir "$out" &
    local rpid=$!

    # ── 找到**本次**的 run 目录（run_logged 刚建的那个）──
    #   ⚠️ 只按 tag 取最新不够：同一臂重跑时会把**上一次**的目录取来（2026-11-24 实测踩到，
    #   E10 第一次崩掉后重起，抓到的是崩溃那次的 output.log）⇒ 用 meta.txt 里的 `start:` 逐字比对。
    local rd="" k
    for k in $(seq 1 60); do
        rd=$(ls -dt training_history/runs/*_"$tag" 2>/dev/null | head -1)
        if [ -n "$rd" ] && [ -f "$rd/output.log" ] \
           && grep -q "^start: ${t0}\$" "$rd/meta.txt" 2>/dev/null; then
            break
        fi
        rd=""
        sleep 2
    done
    log "  run_logged 目录: ${rd:-（没找到！）}"

    # ── 抓证据 + STALL 看门狗（**同一进程内的循环**，不 detach 第二个脚本）──
    local got_pool=0 got_banner=0 last_n=-1 last_chg seen_iter_max=-1 now line
    last_chg=$s0
    while kill -0 "$rpid" 2>/dev/null; do
        sleep 5
        now=$(date +%s)
        if [ -n "$rd" ] && [ -f "$rd/output.log" ]; then
            if [ "$got_pool" -eq 0 ]; then
                line=$(grep -m1 'ResidentPool: workers=' "$rd/output.log" 2>/dev/null || true)
                if [ -n "$line" ]; then
                    got_pool=1
                    log "  ✅ 池子: $(echo "$line" | sed 's/^\[collect\] //')"
                fi
            fi
            if [ "$got_banner" -eq 0 ]; then
                line=$(grep -m1 -E '\[train\] \*\*变体 (B|C)' "$rd/output.log" 2>/dev/null || true)
                if [ -n "$line" ]; then
                    got_banner=1
                    log "  ✅ banner: $(echo "$line" | sed 's/^\[train\] //')"
                elif grep -q '\[train\] device=' "$rd/output.log" 2>/dev/null \
                     && grep -q 'prealloc/shm\|\[train\] iter 0:' "$rd/output.log" 2>/dev/null; then
                    got_banner=1
                    log "  ✅ banner(λ=0 ⇒ 按设计不打变体 banner，整块不执行):" \
                        "$(grep -m1 '\[train\] device=' "$rd/output.log" | cut -c1-160)"
                fi
            fi
        fi
        # ── 新 iter 检测 ──
        if [ -f "$out/train.jsonl" ]; then
            local nn; nn=$(wc -l < "$out/train.jsonl" | tr -d ' ')
            if [ "$nn" != "$last_n" ]; then
                last_n=$nn; last_chg=$now
                if [ "$nn" -gt "$seen_iter_max" ] 2>/dev/null; then
                    seen_iter_max=$nn
                    log "  · iter 落盘 $nn/40（$(date '+%H:%M:%S')）"
                fi
            fi
        fi
        if [ $((now - last_chg)) -gt "$WAIT_MAX_S" ]; then
            log "❌❌ $tag **STALL**：$(( (now - last_chg) / 60 )) 分钟没有新 iter（iter 条数=$last_n）"
            log "   按 PID 杀掉该臂（**不重试、不继续下一臂**）"
            kill_arm "$out"
            kill -9 "$rpid" 2>/dev/null || true
            log "◀◀◀ $tag 被 STALL 看门狗终止（$(date '+%F %T')）"
            echo "$tag STALL iter=$last_n log=${rd:-?}/output.log" \
                > "$REPO/training_history/explore_queue_20261123_STALLED.txt"
            return 13
        fi
    done
    wait "$rpid" 2>/dev/null
    rc=$?
    t1=$(date '+%F %T')
    local dur=$(( $(date +%s) - s0 ))
    log "◀◀◀ $tag 结束 $t1（rc=$rc，用时 $((dur / 60)) 分 $((dur % 60)) 秒）"
    log "  证据复查：$( [ "$got_pool" -eq 1 ] && echo '池子行已抓到' || echo '❌ 池子行没抓到' )；" \
        "$( [ "$got_banner" -eq 1 ] && echo 'banner 已抓到' || echo '❌ banner 没抓到' )"
    log "  ckpt: $(ls "$out"/*.pt 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
    log "  train.jsonl 条数 = $( (wc -l < "$out/train.jsonl" 2>/dev/null || echo 0) | tr -d ' ' )"

    # ── 每臂结束**立刻**出读数（用户：别等全部跑完）──
    if [ -f "$out/train.jsonl" ]; then
        log "──── $tag 读数（判据 ①②③④）────"
        local -a vsarg=()
        if [ -f "$E8B/train.jsonl" ] && [ "$out" != "$E8B" ]; then vsarg=(--vs "$E8B"); fi
        "$PY" "$REPO/code/_explore_arm_readout.py" --dir "$out" "${vsarg[@]}" 2>&1 | tee -a "$DLOG"
        if [ -f "$out/subset_bias_games.csv" ]; then
            log "──── $tag 变体 C 在线因果读数（逐类 ΔHP）────"
            "$PY" "$REPO/code/my_ai/az_intent/analyze_logit_bonus.py" \
                --subset-causal "$out" 2>&1 | tee -a "$DLOG"
        fi
    fi

    if [ "$rc" -ne 0 ]; then
        log "❌ $tag rc=$rc ≠ 0 ⇒ **整队停止**（不重试；看 ${rd:-?}/output.log）"
        echo "$tag CRASH rc=$rc log=${rd:-?}/output.log" \
            > "$REPO/training_history/explore_queue_20261123_CRASH.txt"
        return "$rc"
    fi
    if [ ! -f "$out/iter0040.pt" ]; then
        log "❌ $tag 退出但**没有 iter0040.pt** ⇒ 整队停止"
        echo "$tag NO_ITER40 log=${rd:-?}/output.log" \
            > "$REPO/training_history/explore_queue_20261123_CRASH.txt"
        return 14
    fi
    log "✅ $tag 产物齐（iter0040.pt 在）"
    return 0
}

log "########## 探索队列开始（arms=$ARMS）$(date '+%F %T') ##########"
log "[driver] 现场: python=$(pycount) 个; $(bashinfo)"
log "[driver] COMMON=${COMMON[*]}"
log "[driver] env=${POS_ENV[*]}"

if [ "$ARMS" = "print" ]; then print_cmd; log "########## （--print-cmd，未启动任何训练）##########"; exit 0; fi

IFS=',' read -r -a ARM_LIST <<< "$ARMS"
for arm in "${ARM_LIST[@]}"; do
    case "$arm" in
        e8b) run_arm e8b_scratch_control        "$E8B" || exit $? ;;
        e9)  run_arm e9_scratch_share25         "$E9"  --logit-bonus-lambda 25 \
                     --logit-bonus-f share --logit-bonus-one-sided 1 || exit $? ;;
        e10) run_arm e10_subset_bias_p25        "$E10" --logit-bonus-f none \
                     --logit-bonus-subset-p 0.25 --logit-bonus-subset-k 2 \
                     --logit-bonus-subset-b 2.5 \
                     --logit-bonus-subset-pool 1,5,9,8,17,18,19,20,21,22 \
                     --logit-bonus-subset-seat 0 || exit $? ;;
        *)   log "❌ 不认识的臂 '$arm'（只支持 e8b/e9/e10）"; exit 2 ;;
    esac
done
log "########## 探索队列结束 $(date '+%F %T')（三臂全部完成）##########"
nvidia-smi | tee -a "$DLOG" >/dev/null
exit 0
