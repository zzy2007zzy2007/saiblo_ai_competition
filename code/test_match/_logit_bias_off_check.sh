#!/usr/bin/env bash
# `AZAI_LOGIT_BIAS` **默认（不设）⇒ 逐位不变** 的自检（2026-11-27）
#
# 为什么要它：偏置是在 `ppo_v3_ai.py` 的**决策路径中间**（logits 已算出、`masked_log_softmax` 之前）
# 插的一段。即使代码结构上写着"bias 为空 ⇒ 那一段不执行"，**结构论证不是证据**
# （仓库历史上"配了/改了但静默不生效/静默变了"的事故一再用读数打脸）。所以这里真的跑一遍，逐个决策比：
#
#   臂 prev  = **改动前**的 `ppo_v3_ai.py`（`git show <BASE_COMMIT>:code/test_match/ppo_v3_ai.py`）
#   臂 prev2 = 同一份**再跑一次** ⇒ 先证明这个对局是**确定性的**（否则下面的比较没有意义）
#   臂 cur   = **现在的** `ppo_v3_ai.py` + **不设** `AZAI_LOGIT_BIAS` / `AZAI_MASK_CLASSES`
#
# 通过判据：`prev == prev2`（确定性）**且** `prev == cur`（逐位不变），
# 比的是 `AZAI_PPO_DEC_LOG` 的逐决策 JSONL（`dec/round/seat/cls/navail/op`，**剔除 `ms`**）+ RESULT 行。
# `ms`（每决策墙钟）必然不同，直接 `diff` 会把它误当"决策变了"（M20 踩过）。
#
# ⚠️ 用 `--rounds=${ROUNDS}` 截断（只为比决策序列，不判胜负），一局几十秒。
# 用法：bash code/test_match/_logit_bias_off_check.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 1
export PYTHONIOENCODING=utf-8

P="${PYTHON:-D:/anaconda3/envs/pytorch-gpu/python.exe}"
# 默认 = 本次改动**之前**的那个提交（`git log -1 --format=%h -- code/test_match/ppo_v3_ai.py`）
BASE_COMMIT="${BASE_COMMIT:-$(git log -1 --format=%h -- code/test_match/ppo_v3_ai.py)}"
SEED="${SEED:-101}"
ROUNDS="${ROUNDS:-40}"
OUT="${OUT:-match_results/logit_bias_off_check}"
PREV="${PREV:-code/test_match/_tmp_ppo_v3_ai_prev.py}"
CKPT="${AZAI_PPO_CKPT:-training_history/ppo_v3_e34c_c1_eta2x_m1500_100it/iter0080.pt}"
LOG_EVERY="${LOG_EVERY:-100000}"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=============================================================="
echo "[off-check] BASE_COMMIT=$BASE_COMMIT  seed=$SEED rounds=$ROUNDS"
echo "[off-check] ckpt=$CKPT"
echo "=============================================================="

git show "$BASE_COMMIT:code/test_match/ppo_v3_ai.py" > "$PREV" || {
    echo "[off-check] !! git show 失败（BASE_COMMIT=$BASE_COMMIT 里没有那个文件？）" >&2; exit 2; }
echo "[off-check] ✓ 改动前的 AI -> $PREV（$(wc -l < "$PREV") 行）"

# 两臂都用**同一个 ckpt**、同 seed、`s1hp` 位置层（= 正式对战的口径），只是 AI 脚本版本不同。
run_arm() {
    local name="$1" ai="$2"
    mkdir -p "$OUT/$name/dec0" "$OUT/$name/dec1"
    echo ""
    echo "[off-check] ---- 臂 $name：ai=$ai（AZAI_LOGIT_BIAS 未设）"
    env -u AZAI_LOGIT_BIAS -u AZAI_MASK_CLASSES \
        AZAI_PPO_CKPT="$CKPT" AZAI_PPO_MODE=sample AZAI_PPO_POS_SOURCE=s1hp \
        AZAI_PPO_DEVICE=cpu AZAI_PPO_DEC_LOG_EXTRA=1 AZAI_PPO_LOG_EVERY="$LOG_EVERY" \
        MVS_STDERR_SUFFIX=1 DSH_PROGRESS_SUFFIX="_offck_$name" MVS_TIMEOUT_SECONDS=900 \
        AZAI_PPO_DEC_LOG="$OUT/$name/dec0" \
        "$P" -u code/test_match/match_via_sdk.py \
        --ai0="$ai" --ai1="$ai" \
        --ai0-env="AZAI_PPO_DEC_LOG=$OUT/$name/dec0" \
        --ai1-env="AZAI_PPO_DEC_LOG=$OUT/$name/dec1" \
        --rounds="$ROUNDS" "$SEED" > "$OUT/$name/run.log" 2>&1
    local rc=$?
    grep -h "RESULT seed" "$OUT/$name/run.log" | tail -1 | sed "s/^/[$name] /"
    echo "[off-check]     rc=$rc  决策数=$(cat "$OUT/$name"/dec*/*.jsonl 2>/dev/null | grep -c '"tag": "dec"')"
    return "$rc"
}

# 注意：臂 cur 用的就是**当前仓库里的** `ppo_v3_ai.py`（默认路径）。绝不给它设偏置 env。
run_arm prev  "$PREV"
run_arm prev2 "$PREV"
run_arm cur   "code/test_match/ppo_v3_ai.py"

echo ""
echo "-------- 比对（逐决策 JSONL：只比 dec/round/seat/cls/navail/op，**剔除 ms**）--------"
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
    keys = ("winner_side", "verdict", "rounds", "base_hp", "coins", "illegal")
    o = {}
    for k in keys:
        m = re.search(rf"{k}=(\S+)", last)
        o[k] = m.group(1) if m else None
    return o

fail = 0
files = sorted(glob.glob(os.path.join(out, "prev", "dec0", "*.jsonl")))
if not files:
    print("  FAIL 没有 prev 臂的决策流水（局没跑起来？）")
    sys.exit(1)
for f in files:
    base = os.path.basename(f)
    a = decisions(f)
    pairs = [("确定性 prev==prev2", os.path.join(out, "prev2", "dec0", base)),
             ("不变性 prev==cur", os.path.join(out, "cur", "dec0", base))]
    for label, path in pairs:
        if not os.path.exists(path):
            print(f"  FAIL {label}: 缺文件 {path}")
            fail += 1
            continue
        b = decisions(path)
        if a == b:
            print(f"  OK  {label}: {base}（{len(a)} 个决策逐字段相同）")
        else:
            print(f"  FAIL {label}: {base}")
            n = min(len(a), len(b))
            for i in range(n):
                if a[i] != b[i]:
                    print(f"       首个分歧 @idx{i}: prev={a[i]} 对侧={b[i]}")
                    break
            if len(a) != len(b):
                print(f"       决策数也不同：prev={len(a)} 对侧={len(b)}")
            fail += 1
# p1 侧的流水（seat=1）也逐条比一遍
for f in sorted(glob.glob(os.path.join(out, "prev", "dec1", "*.jsonl"))):
    base = os.path.basename(f)
    a = decisions(f)
    b = decisions(os.path.join(out, "cur", "dec1", base))
    if a == b:
        print(f"  OK  不变性(另一侧) prev==cur: {base}（{len(a)} 个决策逐字段相同）")
    else:
        print(f"  FAIL 不变性(另一侧) prev!=cur: {base}")
        fail += 1

ra = result_fields(os.path.join(out, "prev", "run.log"))
for arm, tag in (("prev2", "prev==prev2"), ("cur", "prev==cur")):
    rb = result_fields(os.path.join(out, arm, "run.log"))
    if ra == rb:
        print(f"  OK  RESULT {tag}（判词/数值全等）：{ra}")
    else:
        print(f"  FAIL RESULT {tag}: prev={ra} {arm}={rb}")
        fail += 1
print("")
print(f"[off-check] {'✅ 默认（不设 AZAI_LOGIT_BIAS）逐位不变：决策序列 + RESULT 全等' if fail == 0 else f'❌ {fail} 项不一致'}")
sys.exit(1 if fail else 0)
PY
rc=$?
rm -f "$PREV"        # 临时副本用完就删（别留在仓库里被误用）
echo ""
echo "[off-check] 产物：$OUT/{prev,prev2,cur}/dec{0,1}/*.jsonl"
exit "$rc"
