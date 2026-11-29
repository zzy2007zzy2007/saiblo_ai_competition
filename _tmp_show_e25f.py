import json
rows=[json.loads(l) for l in open(r"D:\2026智能体大赛_新2_distill\training_history\ppo_v3_e25f_g995_k150_120it\train.jsonl",encoding="utf-8")]
for r in rows[19:23]:
    print("iter %d  p_eff=%.6f  eta=%.6f  upg_l2=%s" % (
        r["iter"], r.get("goal_bias_p_eff") or -1, r.get("goal_bias_eta_scale") or -1, r.get("upg_l2")))
