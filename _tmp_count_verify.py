import json
from pathlib import Path
base = Path(r"D:\2026智能体大赛_新2_distill\training_history\_count_checks")
def rows(tag):
    f = base / tag / "train.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]

def cmp(a_tag, b_tag, n=3, keys=("goal_bias_p_none","goal_bias_pick_prob","goal_bias_eta_applied","goal_bias_N_progress","goal_bias_p_eff","upg_l2","coins_p90")):
    a, b = rows(a_tag)[:n], rows(b_tag)[:n]
    diffs = 0
    for i in range(min(len(a), len(b))):
        for k in keys:
            if a[i].get(k) != b[i].get(k):
                diffs += 1
                print("   iter %d  %s: %s vs %s" % (a[i]["iter"], k, a[i].get(k), b[i].get(k)))
    print("  %s vs %s：前 %d iter 的不同字段数 = %d" % (a_tag, b_tag, min(len(a),len(b)), diffs))
    return diffs

print("=== b. count 模式：T=40 vs T=200（前 3 iter 必须逐位相同）===")
d1 = cmp("cnt40", "cnt200")
print()
print("=== a. time 模式的键集合 ===")
t = rows("time40")
ks = set(t[0])
bad = [k for k in ("anneal_mode","goal_bias_pick_prob","goal_bias_p_none","goal_bias_eta_applied","goal_bias_N_progress") if k in ks]
print("  time40 键数 =", len(ks), "| 有 count 键？", bad if bad else "否 ✅")
print("  有 goal_bias_p_eff:", "goal_bias_p_eff" in ks)
print()
print("=== a'. count 模式必须有的键（cnt40 iter0）===")
r = rows("cnt40")[0]
for k in ("anneal_mode","anneal_Mp","anneal_M_eta","anneal_none_weight","anneal_residual","anneal_progress","goal_bias_pick_prob","goal_bias_p_none","goal_bias_eta_applied","goal_bias_N_progress"):
    print("  %-24s %s" % (k, r.get(k, "<absent>")))
