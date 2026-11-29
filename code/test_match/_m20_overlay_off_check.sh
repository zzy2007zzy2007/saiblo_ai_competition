#!/usr/bin/env bash
# M20b：`AZAI_PPO_OVERLAY=off` **逐位不变**的自检（2026-11-19）
#
# 为什么要它：overlay 是在 `ppo_bridge_ai.py` 里**装钩子**改决策的（过滤可用集 / 强制类），
# 一旦 off 时也走那条路，M20 的所有历史读数（0W-16L、Δhp −26.38）就不再可比。
# 结构性保证是"off ⇒ `_install_overlay` 直接 return，一个钩子都不装"，但**结构论证不是证据**，
# 所以这里真的跑一遍，逐个决策比：
#
#   臂 A = **改动前**的桥（`git show <BASE_COMMIT>:code/test_match/ppo_bridge_ai.py`）
#   臂 B = 改动前的桥**再跑一次** ⇒ 先证明这个对局是**确定性的**（不然下面的比较没有意义）
#   臂 C = **现在的**桥 + `AZAI_PPO_OVERLAY=off`
#
# 通过判据：A == B（确定性）且 A == C（逐位不变）。比的是 `AZAI_PPO_DEC_LOG` 的逐决策 JSONL
# （`op` 与 `ms` 都在里面；`op` 序列相同 = 决策序列相同），外加 RESULT 行。
#
# ⚠️ `BASE_COMMIT` 必须是 overlay **之前**的那个提交（默认 = M20 文档收尾的 `6e982ab`）。
# ⚠️ 用 `--rounds=40` 截断（只为比决策序列，不判胜负），一局 ~10 s。
#
# 用法：bash code/test_match/_m20_overlay_off_check.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
BASE_COMMIT="${BASE_COMMIT:-6e982ab}"
SEED="${SEED:-101}"
ROUNDS="${ROUNDS:-40}"
OPP="${OPP:-code/test_match/rv4_pkg/main.py}"
OUT="${OUT:-match_results/m20_overlay_off_check}"
PREV="${PREV:-code/test_match/_tmp_ppo_bridge_prev.py}"
CKPT="${AZAI_PPO_CKPT:-training_history/ppo_v3_m5_long/iter0200.pt}"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=============================================================="
echo "[off-check] BASE_COMMIT=$BASE_COMMIT  seed=$SEED rounds=$ROUNDS 对手=$OPP"
echo "[off-check] ckpt=$CKPT"
echo "=============================================================="

# ① 取出改动前的桥，**放到 code/test_match/ 下**（它按 `_HERE/ppo_v3_ai.py` 找同目录模块）
git show "$BASE_COMMIT:code/test_match/ppo_bridge_ai.py" > "$PREV" || {
    echo "[off-check] !! git show 失败（BASE_COMMIT=$BASE_COMMIT 里没有那个文件？）" >&2; exit 2; }
echo "[off-check] ✓ 改动前的桥 -> $PREV（$(wc -l < "$PREV") 行）"

run_arm() {
    local name="$1" bridge="$2" extra="$3"
    mkdir -p "$OUT/$name/dec"
    echo ""
    echo "[off-check] ---- 臂 $name：bridge=$bridge ${extra:-（无额外 env）}"
    env $extra \
        AZAI_PPO_CKPT="$CKPT" AZAI_PPO_MODE=sample AZAI_PPO_POS_SOURCE=s1hp AZAI_PPO_DEVICE=cpu \
        AZAI_PPO_DEC_LOG="$OUT/$name/dec" AZAI_PPO_LOG_EVERY=1000 \
        MVS_STDERR_SUFFIX=1 DSH_PROGRESS_SUFFIX="_offck_$name" MVS_TIMEOUT_SECONDS=600 \
        "$P" -u code/test_match/match_via_sdk.py --ai0="$bridge" --ai1="$OPP" \
        --rounds="$ROUNDS" "$SEED" > "$OUT/$name/run.log" 2>&1
    local rc=$?
    grep -h "RESULT seed" "$OUT/$name/run.log" | tail -1 | sed "s/^/[$name] /"
    echo "[off-check]     rc=$rc  决策数=$(cat "$OUT/$name"/dec/*.jsonl 2>/dev/null | grep -c '"tag": "dec"')"
    return "$rc"
}

run_arm prev  "$PREV"                                  "AZAI_PPO_OVERLAY=off"
run_arm prev2 "$PREV"                                  "AZAI_PPO_OVERLAY=off"
run_arm cur   "code/test_match/ppo_bridge_ai.py"       "AZAI_PPO_OVERLAY=off"
# 第四臂 `diag` = **装了仪表但一条规则都不改** ⇒ 决策序列必须与 off 逐字段相同
# （否则 O2a/O2b 的读数被"仪表本身"污染；2026-11-19 加 midfield 时补的这一臂）
run_arm diag  "code/test_match/ppo_bridge_ai.py"       "AZAI_PPO_OVERLAY=diag"

echo ""
echo "-------- 比对（逐决策 JSONL：只比 dec/round/seat/cls/navail/op，**剔除 ms**）--------"
# ⚠️ 不能直接 `diff` 两个 JSONL：里面有 `ms`（每决策墙钟）**必然不同**（踩过一次，
#    差点把"墙钟差别"当成"决策序列变了"）。这里只比决策相关的字段。
"$P" - "$OUT" <<'PY'
import glob, json, os, re, sys
out = sys.argv[1]

def decisions(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if r.get("tag") != "dec":
            continue
        rows.append((r.get("dec"), r.get("round"), r.get("seat"), r.get("cls"),
                     r.get("navail"), tuple(r["op"]) if r.get("op") else None))
    return rows

def result_fields(path):
    last = None
    for ln in open(path, encoding="utf-8", errors="replace"):
        if "RESULT seed" in ln:
            last = ln
    if last is None:
        return None
    # 标签（p0=/p1=）跟着**文件名**走（prev 那份的文件名不同）⇒ 只比判词与数值
    keys = ("winner_side", "verdict", "rounds", "base_hp", "coins", "illegal")
    out = {}
    for k in keys:
        m = re.search(rf"{k}=(\S+)", last)
        out[k] = m.group(1) if m else None
    return out

fail = 0
for f in sorted(glob.glob(os.path.join(out, "prev", "dec", "*.jsonl"))):
    base = os.path.basename(f)
    a = decisions(f)
    b = decisions(os.path.join(out, "prev2", "dec", base))
    c = decisions(os.path.join(out, "cur", "dec", base))
    if a == b:
        print(f"  OK  确定性 A==B: {base}（{len(a)} 个决策）")
    else:
        print(f"  FAIL 不确定性 A!=B: {base}")
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"       首个分歧 @idx{i}: prev={x} prev2={y}")
                break
        fail += 1
    if a == c:
        print(f"  OK  不变性 A==C(overlay=off): {base}（{len(a)} 个决策逐字段相同）")
    else:
        print(f"  FAIL A!=C: {base} ⇒ overlay=off 改变了决策序列")
        for i, (x, y) in enumerate(zip(a, c)):
            if x != y:
                print(f"       首个分歧 @idx{i}: prev={x} cur={y}")
                break
        if len(a) != len(c):
            print(f"       决策数也不同：prev={len(a)} cur={len(c)}")
        fail += 1
    d = decisions(os.path.join(out, "diag", "dec", base))
    if a == d:
        print(f"  OK  `diag`（只装仪表）== off: {base}（{len(a)} 个决策逐字段相同）")
    else:
        print(f"  FAIL `diag` != off: {base} ⇒ 仪表改变了决策（必须修）")
        for i, (x, y) in enumerate(zip(a, d)):
            if x != y:
                print(f"       首个分歧 @idx{i}: prev={x} diag={y}")
                break
        fail += 1

ra = result_fields(os.path.join(out, "prev", "run.log"))
for arm, tag in (("prev2", "A==B"), ("cur", "A==C"), ("diag", "A==D(diag)")):
    rb = result_fields(os.path.join(out, arm, "run.log"))
    if ra == rb:
        print(f"  OK  RESULT {tag}（判词/数值全等）：{ra}")
    else:
        print(f"  FAIL RESULT {tag}: prev={ra} {arm}={rb}")
        fail += 1
print("")
print(f"[off-check] {'✅ overlay=off 逐位不变（决策序列 + 判词全等）' if fail == 0 else f'❌ {fail} 项不一致'}")
sys.exit(1 if fail else 0)
PY
rc=$?
rm -f "$PREV"        # 临时副本用完就删（别留在仓库里被误用）
echo ""
echo "[off-check] 产物：$OUT/{prev,prev2,cur}/dec/*.jsonl   （比较结果见上）"
exit "$rc"
