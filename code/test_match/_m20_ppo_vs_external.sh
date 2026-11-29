#!/usr/bin/env bash
# M20：**PPO 策略**（`code/test_match/ppo_bridge_ai.py`）打外部真对手（2026-11-19）
#
# 这是 `code/test_match/_us_vs_external.sh` 的**副本**（原脚本一行没改）：驱动 / token 语义 /
# `RESULT` 读取 / stderr 归档 / `--resume` 逻辑全部沿用 ⇒ 与搜索家族的历史读数**同源同口径**
# （那批：搜索家族 vs 亚军 = 1W-31L / 0W-16L / 4W-11L，见 docs/us_vs_champion_20261028.md）。
#
# 只改了三处（其余逐字相同）：
#   1. `--ai0` 从 `az_bridge_ai.py` 换成 **`${AZAI_BRIDGE:-code/test_match/ppo_bridge_ai.py}`**；
#   2. 环境里多了 PPO 的三件套（`AZAI_PPO_CKPT/POS_SOURCE/MODE` + 位置层上限 + 逐决策 dump）；
#      ⇒ BASE（搜索家族的配置）在这条臂里**无意义**，所以不再对 BASE 做"与历史逐字相同"的断言；
#   3. `OPP` 多了 `rule_v4`（Python `rv4_pkg`，**对照标尺**）与 `ppo`（A=B 对称性自检）两个选项；
#      输出目录独立成 `match_results/m20_ppo_vs_external`，日志目录仍用 `ladder_logs/<TAG>`。
#
# 用法：
#   # ① A=B 对称性（应 ~50%）
#   TAG=M20_AB OPP=ppo SEEDS="7 7r 8 8r" JOBS=4 bash code/test_match/_m20_ppo_vs_external.sh
#   # ② 对照标尺（vs rule_v4，应 70-90%；in-process 84.4%）
#   TAG=M20_VS_RV4 OPP=rule_v4 SEEDS="7 7r 8 8r 9 9r 10 10r" JOBS=6 bash code/test_match/_m20_ppo_vs_external.sh
#   # ③ 主测量（vs 亚军，16 局）
#   TAG=M20_VS_RUNNERUP OPP=runnerup JOBS=6 bash code/test_match/_m20_ppo_vs_external.sh
#   # 冒烟：ROUNDS=24 SEEDS="77" JOBS=1
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
JOBS="${JOBS:-6}"                       # 每局 = 裁判 + 我们 + 对手 ⇒ 6 ⇒ 12 个 python（≤16）
RETRY="${RETRY:-1}"
OPP="${OPP:-runnerup}"                  # runnerup|champion|rule_v4|ppo
SEEDS="${SEEDS:-7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r}"
ROUNDS="${ROUNDS:-}"
TAG="${TAG:-M20_PPO_VS_${OPP^^}}"
export LADDER_TIMEOUT="${LADDER_TIMEOUT:-7200}"
export MVS_TIMEOUT_SECONDS="${MVS_TIMEOUT_SECONDS:-600}"

CHAMP_REL="其他版本ai/ant-war2-magica-v3/magica_v3_O0.exe"
RU_REL="其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe"
ROOT_W="$(pwd -W | sed 's#/$##')"
CHAMP="$ROOT_W/$CHAMP_REL"
RU="$ROOT_W/$RU_REL"
BRIDGE="${AZAI_BRIDGE:-code/test_match/ppo_bridge_ai.py}"
BRIDGE_STEM="${AZAI_BRIDGE_STEM:-$(basename "$BRIDGE" .py)}"
case "$OPP" in
    champion) OPP_EXE="$CHAMP" ;;
    runnerup) OPP_EXE="$RU" ;;
    rule_v4)  OPP_EXE="$ROOT_W/code/test_match/rv4_pkg/main.py" ;;
    ppo)      OPP_EXE="$ROOT_W/$BRIDGE" ;;     # A=B 自检：同一个桥当对手
    mirror)   # 镜像 A/B：A=ai0=`${AZAI_BRIDGE}`（挑战臂）、B=ai1=`${AZAI_OPP_BRIDGE}`（现役/对照臂）
              OPP_EXE="$ROOT_W/${AZAI_OPP_BRIDGE:?OPP=mirror 需要 AZAI_OPP_BRIDGE=<对手桥的仓库相对路径>}" ;;
    *) echo "[m20] !! OPP=$OPP 不认识（runnerup|champion|rule_v4|ppo|mirror）" >&2; exit 2 ;;
esac

# ── PPO 臂的环境契约（`ppo_bridge_ai.py` 只认 env）───────────────────────────
# s1hp = 部署口径（M10/M11 一致）；POS_MAX_MS=2500 是"引擎选错/视界太大"的报警线，不是预算。
PPO_ENV="AZAI_PPO_CKPT=${AZAI_PPO_CKPT:-training_history/ppo_v3_m5_long/iter0200.pt}"
PPO_ENV="$PPO_ENV;AZAI_PPO_POS_SOURCE=${AZAI_PPO_POS_SOURCE:-s1hp}"
PPO_ENV="$PPO_ENV;AZAI_PPO_MODE=${AZAI_PPO_MODE:-sample}"
PPO_ENV="$PPO_ENV;AZAI_PPO_POS_MAX_MS=${AZAI_PPO_POS_MAX_MS:-2500}"
PPO_ENV="$PPO_ENV;AZAI_PPO_DEVICE=${AZAI_PPO_DEVICE:-cpu}"
PPO_ENV="$PPO_ENV;AZAI_PPO_LOG_EVERY=${AZAI_PPO_LOG_EVERY:-25}"
# `AZAI_PPO_TRACE=1`：每回合一行 hp/coins/towers/mismatch ⇒ **mismatch=0 可以逐局核对**
# （收尾 summary 常被 bridge 硬杀，只有周期性/trace 行不会丢）。
PPO_ENV="$PPO_ENV;AZAI_PPO_TRACE=${AZAI_PPO_TRACE:-1}"

OUTROOT="match_results/m20_ppo_vs_external"
LOGDIR="match_results/ladder_logs/$TAG"
DEC_DIR="$OUTROOT/$TAG/dec"
PPO_ENV="$PPO_ENV;AZAI_PPO_DEC_LOG=$DEC_DIR"

# ── overlay 白名单（2026-11-19 补）：之前漏了这三项 ⇒ overlay 变量传不到桥 ⇒ 静默跑成基线
#    `AZAI_M25_RULE`（2026-11-20 补）是镜像 A/B 的**臂开关**（`_m25_tie_arm.py` 读它）——
#    同一类坑：不在白名单里就会被下面的 `unset AZAI_*` 清掉、静默退回默认臂。
for _v in AZAI_PPO_OVERLAY AZAI_PPO_OVERLAY_MAX_DIST AZAI_PPO_OVERLAY_QUICK_MIN_COINS \
          AZAI_PPO_OVERLAY_SNIPER_MIN_COINS AZAI_PPO_OVERLAY_LIGHT_MAX_COINS AZAI_PPO_OVERLAY_LOG \
          AZAI_PPO_POS_TIEBREAK AZAI_M25_RULE \
AZAI_PPO_FORCE_UPGRADE_R AZAI_PPO_FORCE_UPGRADE_COINS \
AZAI_PPO_FORCE_UPGRADE_TARGETS AZAI_PPO_FORCE_UPGRADE_EVERY; do
    eval "_val=\${$_v:-}"
    [ -n "$_val" ] && PPO_ENV="$PPO_ENV;$_v=$_val"
done

# stderr / 进度文件名加后缀（照 `_us_vs_external.sh:102-106` 的理由）：`match_results/ai?_<label>_seed<N>.stderr.log`
# **不按 tag 分目录** ⇒ 同 seed 的旧批次会被**误读**成本批的（历史踩过）。加了后缀，本脚本
# 的 `stash_stderr` / `archive_stderr` / `finish` 才能**只认自己**的文件。
export MVS_STDERR_SUFFIX=1
export DSH_PROGRESS_SUFFIX="_${TAG}"

echo "=============================================================="
echo "[m20] 对手=$OPP  对手 exe=$OPP_EXE"
echo "[m20] 我们=$BRIDGE（stem=$BRIDGE_STEM）"
echo "[m20] TAG=$TAG  seeds=$SEEDS  jobs=$JOBS  retry=$RETRY  rounds=${ROUNDS:-<完整>}"
echo "[m20] PPO_ENV=$PPO_ENV"
echo "[m20] $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="

# ── 前置断言（任一失败立刻退出，别白跑几十分钟）──────────────────────────────
case "$OPP_EXE" in
    D:/*) echo "[m20] ✓ 对手路径是 D:/ 形态" ;;
    *)    echo "[m20] !! 对手路径不是 D:/ 形态: $OPP_EXE" >&2; exit 2 ;;
esac
[ -f "$OPP_EXE" ] || { echo "[m20] !! 对手不存在: $OPP_EXE" >&2; exit 2; }
if [ "$OPP" = "runnerup" ]; then
    for d in libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll; do
        [ -f "$(dirname "$OPP_EXE")/$d" ] || { echo "[m20] !! 缺 $d" >&2; exit 2; }
    done
fi
[ -f "$BRIDGE" ] || { echo "[m20] !! 我们的桥不存在: $BRIDGE" >&2; exit 2; }
_ckpt="$(echo "$PPO_ENV" | tr ';' '\n' | sed -n 's/^AZAI_PPO_CKPT=//p')"
[ -f "$_ckpt" ] || { echo "[m20] !! PPO ckpt 不存在: $_ckpt" >&2; exit 2; }
echo "[m20] ✓ 对手 + 我们的桥 + ckpt（$_ckpt）都在"

remaining_tokens() {
    local out="$1" tok
    for tok in $SEEDS; do
        if ! grep -q "verdict=engine" "$out/$tok.log" 2>/dev/null; then
            printf '%s ' "$tok"
        fi
    done
}

stash_stderr() {
    local why="$1" dest f
    dest="$OUTROOT/_stale/$why"
    mkdir -p "$dest"
    for f in match_results/ai?_*_seed*.stderr.log; do
        [ -f "$f" ] || continue
        case "$f" in
            *"_${TAG}"*) ;;
            *) continue ;;
        esac
        mv -f "$f" "$dest/" 2>/dev/null && echo "[m20]   旧 stderr 挪走: $(basename "$f") -> $dest/"
    done
}

archive_stderr() {
    local dir="$OUTROOT/$TAG/stderr" f base
    mkdir -p "$dir"
    for f in match_results/ai?_*_seed*.stderr.log; do
        [ -f "$f" ] || continue
        case "$f" in
            *"_${TAG}"*) ;;
            *) continue ;;
        esac
        base="$(basename "$f")"
        base="${base/_${TAG}/}"
        case "$base" in
            *champion*|*magica*) gzip -1 -c "$f" > "$dir/${base}.gz" 2>/dev/null ;;
            *)                   cp -f "$f" "$dir/$base" 2>/dev/null ;;
        esac
    done
    echo "[m20] stderr 归档 -> $dir（$(ls -1 "$dir" 2>/dev/null | wc -l) 个文件）"
}

# 逐局读数 + 硬断言（verdict=engine / 裁判侧 illegal=0 / 我们 illegal_total=0 / mismatch=0）
finish() {
    local tok base seat f resl dir verdict rounds hp0 hp1 ill wall fails=0
    local our_ill our_mis our_hold
    dir="$OUTROOT/$TAG/stderr"
    echo ""
    echo "-------- [$TAG] 逐局读数 --------"
    printf '  %-4s %-4s %-9s %-6s %-11s %-6s %-7s %-9s %-8s %-9s %-6s\n' \
        "tok" "座位" "verdict" "回合" "hp(我,敌)" "Δhp" "ill(裁判)" "ill(我们)" "mismatch" "HOLD率" "墙钟"
    for tok in $SEEDS; do
        base="${tok%r}"
        if [ "$tok" = "$base" ]; then seat=0; else seat=1; fi
        resl="$(grep -h "RESULT seed" "$LOGDIR/$tok.log" 2>/dev/null | tail -1)"
        verdict="$(echo "$resl" | grep -o 'verdict=[a-z_]*' | cut -d= -f2)"
        rounds="$(echo "$resl" | grep -o 'rounds=[0-9]*' | head -1 | cut -d= -f2)"
        hp0="$(echo "$resl" | sed -n 's/.*base_hp=\([0-9]*\),\([0-9]*\).*/\1/p')"
        hp1="$(echo "$resl" | sed -n 's/.*base_hp=\([0-9]*\),\([0-9]*\).*/\2/p')"
        ill="$(echo "$resl" | grep -o 'illegal=[0-9]*' | cut -d= -f2)"
        if [ "$seat" = "0" ]; then hp_ours="$hp0"; hp_opp="$hp1"; else hp_ours="$hp1"; hp_opp="$hp0"; fi
        f="$dir/ai${seat}_${BRIDGE_STEM}_seed${base}.stderr.log"
        our_ill="-"; our_mis="-"; our_hold="-"
        if [ -f "$f" ]; then
            our_ill="$(grep -o 'illegal_total=[0-9]*' "$f" | tail -1 | cut -d= -f2)"
            our_mis="$(grep -o 'mismatch=[0-9]*' "$f" | tail -1 | cut -d= -f2)"
            our_hold="$(grep -o 'hold=[0-9]*([0-9.]*%)' "$f" | tail -1)"
            our_hold="${our_hold#hold=}"
            [ -n "$our_ill" ] || our_ill="(无周期行)"
            [ -n "$our_mis" ] || our_mis="(无trace)"
            [ -n "$our_hold" ] || our_hold="-"
        fi
        # ⚠️ 原脚本这里用 `sed 's/.* //;s/ min//'`，在 `[7] rc=0  0.1 min` 上会把 `.* ` 贪婪吃到
        #    最后一个空格 ⇒ 只剩 "min"（原脚本的墙钟列其实一直是 `minm`）。这里改用 awk 取倒数第二字段。
        wall="$(grep -o "^\[$tok\] rc=[-0-9]* *[0-9.]* min" "$LOGDIR/_run.log" 2>/dev/null \
                | tail -1 | awk '{print $(NF-1)}')"
        printf '  %-4s %-4s %-9s %-6s %-11s %-6s %-7s %-9s %-8s %-9s %-6s\n' \
            "$tok" "P$seat" "${verdict:-无}" "${rounds:-?}" "${hp_ours:-?},${hp_opp:-?}" \
            "$( [ -n "${hp_ours:-}" ] && [ -n "${hp_opp:-}" ] && echo $((hp_ours - hp_opp)) || echo '?')" \
            "${ill:-?}" "$our_ill" "$our_mis" "$our_hold" "${wall:-?}m"
        [ "${verdict:-}" = "engine" ] || { echo "    !! $tok verdict=${verdict:-无}（不是 engine）"; fails=$((fails+1)); }
        [ "${ill:-x}" = "0" ] || { echo "    !! $tok 裁判侧 illegal=${ill:-?}（必须 0）"; fails=$((fails+1)); }
        case "$our_ill" in
            -|"(无周期行)") echo "    ⚠️ $tok 我们侧没有 illegal_total 周期行（日志被硬杀得太早）" ;;
            *) [ "$our_ill" = "0" ] || { echo "    !! $tok 我们侧 illegal_total=$our_ill（必须 0）"; fails=$((fails+1)); } ;;
        esac
        case "$our_mis" in
            -|"(无trace)") echo "    ⚠️ $tok 没有 mismatch trace（AZAI_PPO_TRACE 关？）" ;;
            *) [ "$our_mis" = "0" ] || { echo "    !! $tok 影子局面与裁判分歧 mismatch=$our_mis（桥接有问题）"; fails=$((fails+1)); } ;;
        esac
    done
    echo ""
    echo "-------- [$TAG] RESULT 行 --------"
    for tok in $SEEDS; do
        grep -h "RESULT seed" "$LOGDIR/$tok.log" 2>/dev/null | sed "s/^/  [$tok] /"
    done
    echo ""
    if [ "$fails" -eq 0 ]; then
        echo "[m20] ✅ [$TAG] 硬断言全过：verdict=engine / illegal=0（裁判侧+我们侧）/ mismatch=0"
    else
        echo "[m20] ❌ [$TAG] 有 $fails 条断言失败（见上面的 !!）"
    fi
    return "$fails"
}

# ── 起跑 ─────────────────────────────────────────────────────────────────────
mkdir -p "$LOGDIR" "$DEC_DIR"
# 先把继承来的 AZAI_* / AZAI_PPO_* 全部清掉，再 export 本臂的（否则臂之间互相继承开关）
for v in $(env | sed -n 's/^\(AZAI_[A-Za-z_0-9]*\)=.*/\1/p'); do unset "$v"; done
for kv in $(echo "$PPO_ENV" | tr ';' '\n'); do
    [ -n "$kv" ] && export "$kv"
done
echo "[m20] 环境自检 ✓ AZAI_PPO_CKPT=$AZAI_PPO_CKPT AZAI_PPO_MODE=$AZAI_PPO_MODE AZAI_PPO_TEMP=${AZAI_PPO_TEMP:-<未设⇒按MODE映射>} AZAI_PPO_POS_SOURCE=$AZAI_PPO_POS_SOURCE AZAI_PPO_DEC_LOG=$AZAI_PPO_DEC_LOG"

stash_stderr "${TAG}_$(date '+%Y%m%d_%H%M%S')"

attempt=0
while [ "$attempt" -le "$RETRY" ]; do
    todo="$(remaining_tokens "$LOGDIR")"
    if [ -z "${todo// /}" ]; then
        echo "[m20] [$TAG] 没有待跑的局（全部 verdict=engine）"
        break
    fi
    echo ""
    echo "[m20] [$TAG] 第 $((attempt+1)) 轮：待跑 = $todo  $(date '+%H:%M:%S')"
    for tok in $todo; do
        [ -f "$LOGDIR/$tok.log" ] || continue
        mkdir -p "$LOGDIR/_attempts"
        cp -f "$LOGDIR/$tok.log" "$LOGDIR/_attempts/$tok.attempt$attempt.log" 2>/dev/null
    done
    t0=$(date +%s)
    "$P" -u _tmp_ladder.py --tag="$TAG" --jobs="$JOBS" \
        --ai0="$BRIDGE" --ai1="$OPP_EXE" \
        ${ROUNDS:+--rounds="$ROUNDS"} $todo 2>&1 | tee -a "$LOGDIR/_run.log"
    rc=${PIPESTATUS[0]}
    t1=$(date +%s)
    echo "[m20] [$TAG] 第 $((attempt+1)) 轮结束 rc=$rc  $(( (t1-t0)/60 )) min  $(date '+%H:%M:%S')"
    attempt=$((attempt+1))
    [ "$rc" -ne 0 ] && echo "[m20] [$TAG] ⚠️ ladder rc=$rc（继续按 resume 逻辑补跑）"
done

archive_stderr
finish
RC_FIN=$?

# 汇总（胜率/W-L-D/每局墙钟/每决策 p50-p95/illegal/动作分布）
"$P" -u code/test_match/_m20_summarize.py --tag "$TAG" --opp "$OPP" \
    --logdir "$LOGDIR" --dec "$DEC_DIR" --stderr "$OUTROOT/$TAG/stderr" \
    --seeds "$SEEDS" --json "$OUTROOT/$TAG/summary.json" || true
RC_SUM=$?

echo ""
echo "=============================================================="
echo "[m20] 结束 $(date '+%Y-%m-%d %H:%M:%S')  TAG=$TAG  断言失败数=$RC_FIN"
echo "=============================================================="
exit "$RC_FIN"
