import json
p = r"D:\2026智能体大赛_新2_distill\training_history\ppo_v3_e28b_raw_clamp64\train.jsonl"
rows=[json.loads(l) for l in open(p,encoding="utf-8")]
print("iters=", len(rows))
hs=[]; cs=[]; l2=[]; ds=[]; bs=[]
for r in rows:
    hs.append((r.get("hold_pct") or 0)*10); cs.append(r.get("coins_p90") or 0)
    l2.append(r.get("upg_l2") or 0); ds.append(r.get("explore_dose_std_env_pct") or 0)
    bs.append(r.get("explore_beta") or 0)
    print("iter %2d hold=%5.0f‰ coins_p90=%6.1f upg_l2=%2s dose=%5.1f%% beta=%5.1f" % (
        r["iter"], (r.get("hold_pct") or 0)*10, r.get("coins_p90") or 0, r.get("upg_l2"),
        r.get("explore_dose_std_env_pct") or -1, r.get("explore_beta") or -1))
n=len(rows)
print("\n均值: hold=%.0f‰ coins_p90=%.1f upg_l2=%.1f/iter dose=%.1f%% beta=%.1f" % (
    sum(hs)/n, sum(cs)/n, sum(l2)/n, sum(ds)/n, sum(bs)/n))
okd=[d for d in ds[3:] if 10<=d<=25]
print("dose 在带内的比例（iter3+）= %d/%d" % (len(okd), len(ds[3:])))
