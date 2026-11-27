import csv, json
from collections import Counter
from pathlib import Path
R = Path(r"D:\2026智能体大赛_新2_distill\training_history")
for nm in ("ppo_v3_e30c_count_hits_100it", "ppo_v3_e25e_g995_k150"):
    d = R / nm
    rows=[json.loads(l) for l in (d/"train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n = min(len(rows), 20)
    na8=[r.get("goal_bias_n_avail_UP_SNIPER") or 0 for r in rows[:n]]
    t8 = Counter()
    with open(d/"goal_bias_games.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("goal_cls") == "8":
                t8[int(r["iter"])] += 1
    print("=== %s ===" % nm)
    print("  前 %d iter: n_avail(8) 均值 %.1f、非零 %d/%d" % (n, sum(na8)/max(len(na8),1), sum(1 for x in na8 if x>0), len(na8)))
    print("  target=8 的局数（前 20）:", [t8.get(i,0) for i in range(n)], "| 均值 %.2f" % (sum(t8.get(i,0) for i in range(n))/n))
    print("  target=5 的局数（前 20）:", end=" ")
    t5 = Counter()
    with open(d/"goal_bias_games.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("goal_cls") == "5":
                t5[int(r["iter"])] += 1
    print([t5.get(i,0) for i in range(n)])
