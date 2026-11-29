import json, csv
p = r"D:\2026智能体大赛_新2_distill\training_history\ppo_v3_e25e_g995_k150\train.jsonl"
rows=[json.loads(l) for l in open(p,encoding="utf-8")]
h = rows[20].get("upg_trans_hist") or {}
print("upg_trans_hist keys:", list(h.items())[:12])
print("sum:", sum(h.values()))
c = r"D:\2026智能体大赛_新2_distill\training_history\ppo_v3_e25e_g995_k150\goal_bias_games.csv"
with open(c,encoding="utf-8") as f:
    rd=list(csv.DictReader(f))
print("rows:", len(rd))
print("upg_sniper 非零行数:", sum(1 for r in rd if int(r["upg_sniper"] or 0)>0))
print("upg_sniper 总和:", sum(int(r["upg_sniper"] or 0) for r in rd))
print("upg_l2 总和:", sum(int(r["upg_l2"] or 0) for r in rd))
