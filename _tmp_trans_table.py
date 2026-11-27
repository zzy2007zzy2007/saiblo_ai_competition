import json, collections
from pathlib import Path
arms = {"E25a":"ppo_v3_e25a_g995","E25e":"ppo_v3_e25e_g995_k150",
        "E28b":"ppo_v3_e28b_raw_clamp64","E28d":"ppo_v3_e28d_crutch_off",
        "E27":"ppo_v3_e27_m1_300_m2_60_100it"}
root = Path(r"D:\2026智能体大赛_新2_distill\training_history")
L2CHILD = {"21","22","23","31","32","33","41","42","43"}
for nm, d in arms.items():
    f = root / d / "train.jsonl"
    if not f.exists(): continue
    rows=[json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    tot = collections.Counter()
    for r in rows:
        for k,v in (r.get("upg_trans_hist") or {}).items():
            tot[k]+=int(v)
    n=len(rows)
    print("=== %s（%d iter）Σ upg_trans_hist = %d" % (nm, n, sum(tot.values())))
    for k,v in tot.most_common(12):
        child=k.split(":")[1] if ":" in k else "?"
        tag = " ← **L2**" if child in L2CHILD else ""
        print("   %-6s %5d  (%5.2f/iter)%s" % (k, v, v/n, tag))
    print()
