# -*- coding: utf-8 -*-
"""count 模式自检 a/e 的判定（配套 `_tmp_count_checks2.sh`）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\2026智能体大赛_新2_distill")
sys.path.insert(0, r"D:\2026智能体大赛_新2_distill\code")
from my_ai.az_intent.ppo_v3_train import goal_bias_eta_scale  # noqa: E402

BASE = Path(r"D:\2026智能体大赛_新2_distill\training_history\_count_checks")
KEYS = ("goal_bias_p_none", "goal_bias_pick_prob", "goal_bias_eta_applied",
        "goal_bias_N_progress", "goal_bias_n_draw", "goal_bias_n_hit", "upg_l2")
FAIL = []


def rows(tag):
    f = BASE / tag / "train.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def chk(name, ok, detail=""):
    print(("  ✅ " if ok else "  ❌ ") + name + (("：" + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


print("a. time 模式的键集合")
t = rows("time40")
ks = set(t[0])
bad = [k for k in ("anneal_mode", "anneal_Mp", "anneal_M_eta", "anneal_none_weight",
                   "anneal_residual", "anneal_progress", "goal_bias_pick_prob",
                   "goal_bias_p_none", "goal_bias_eta_applied", "goal_bias_N_progress") if k in ks]
chk("time 模式**没有**任何 count 键", not bad, "多出 %s" % bad if bad else "键数 %d" % len(ks))
chk("time 模式仍有 goal_bias_p_eff", "goal_bias_p_eff" in ks)

print("\nb-rev. time 模式**依赖 T**（反向验证；纯函数层面）")
e40 = goal_bias_eta_scale(2, 40, 0.2)
e200 = goal_bias_eta_scale(2, 200, 0.2)
chk("time: η(t=2,T=40) ≠ η(t=2,T=200)", abs(e40 - e200) > 1e-6, "%.4f vs %.4f" % (e40, e200))

print("\ne. count 模式续训（iter2/3 vs 不中断）")
a = rows("cnt4_ref")
b = rows("cnt4_res")
print("  ref iters =", [r["iter"] for r in a], "| resumed iters =", [r["iter"] for r in b])
diffs = 0
for i in range(min(len(a), len(b))):
    if a[i]["iter"] < 2:
        continue
    for k in KEYS:
        if a[i].get(k) != b[i].get(k):
            diffs += 1
            print("   iter %d  %s: %s vs %s" % (a[i]["iter"], k, a[i].get(k), b[i].get(k)))
chk("续训后的 iter2/3 与不中断**逐位相同**", diffs == 0, "不同字段数 = %d" % diffs)

print()
print("RESULT: %s（%d 条失败）" % ("PASS" if not FAIL else "FAIL", len(FAIL)))
