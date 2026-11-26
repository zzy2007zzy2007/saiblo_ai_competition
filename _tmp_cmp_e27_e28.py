import json
for name in ("ppo_v3_e28_raw_probe30", "ppo_v3_e27_m1_300_m2_60_100it"):
    p = r"D:\2026智能体大赛_新2_distill\training_history\%s\train.jsonl" % name
    rows=[json.loads(l) for l in open(p,encoding="utf-8")]
    print("=== %s ===" % name)
    for r in rows[:9]:
        print("iter %d  hold=%.1f‰  coins_p90=%6.1f  coins_p50=%5.1f  upg_l2=%2s  dose=%s" % (
            r["iter"], (r.get("hold_pct") or -1)*10, r.get("coins_p90") or -1,
            r.get("coins_p50") or -1, r.get("upg_l2"),
            ("%.2f%%" % r["explore_dose_std_env_pct"]) if r.get("explore_dose_std_env_pct") else "—"))
