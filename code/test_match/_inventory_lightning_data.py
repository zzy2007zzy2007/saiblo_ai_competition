"""粗查 `training_history/collect_v2_s1/` 的 256 局数据：里面有多少次闪电、字段够不够。

只做盘点，不做统计推断。用来决定 §1 的实测口径能不能落在 replay/ents 上。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D = REPO / "training_history" / "collect_v2_s1"


def main() -> None:
    reps = sorted(D.glob("*.replay.json"))
    print(f"replay 文件 {len(reps)}")
    op_counter = Counter()
    casts_per_game = []
    n_rounds = 0
    for rp in reps:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        steps = rep["steps"]
        n_rounds += len(steps)
        n_cast = 0
        for st in steps:
            for side in ("op0", "op1"):
                for op in st[side]:
                    op_counter[op[0]] += 1
                    if op[0] == 21:
                        n_cast += 1
        casts_per_game.append(n_cast)
    print(f"总回合 {n_rounds}；op 类型分布 {dict(sorted(op_counter.items()))}")
    print(f"闪电(op21) 总次数 {sum(casts_per_game)}；每局 {sum(casts_per_game) / max(len(reps), 1):.2f}；"
          f"有闪电的局 {sum(1 for c in casts_per_game if c)}/{len(reps)}")

    ents = sorted(D.glob("*.ents.jsonl"))
    print(f"\nents 文件 {len(ents)}")
    ep = ents[0]
    lines = ep.read_text(encoding="utf-8").splitlines()
    print(f"{ep.name}: {len(lines)} 行")
    recs = [json.loads(x) for x in lines]
    print("字段:", sorted(recs[0].keys()))
    # 检查敌方 effects 是否也在记录里
    own = Counter()
    for rec in recs:
        for e in rec["effects"]:
            own[(rec["player"], e[1])] += 1
    print("(记录视角 player, effect.player) 计数:", dict(sorted(own.items())))
    # ants / towers 元组长度
    la = Counter(len(a) for rec in recs for a in rec["ants"])
    lt = Counter(len(t) for rec in recs for t in rec["towers"])
    le = Counter(len(e) for rec in recs for e in rec["effects"])
    print("ants 元组长度分布:", dict(la), " towers:", dict(lt), " effects:", dict(le))
    # 每轮是否两个视角各一行
    rounds = Counter(rec["round"] for rec in recs)
    print(f"每轮行数分布: {dict(Counter(rounds.values()))}")
    # 抽样一条带蚁/塔/effect 的记录
    for rec in recs:
        if rec["ants"] and rec["towers"] and rec["effects"]:
            print("\n样例:", json.dumps({k: rec[k] for k in ("round", "player", "coins", "hp_us", "hp_opp", "die", "old")}))
            print("  ant[0..2]:", rec["ants"][:3])
            print("  tower[0..2]:", rec["towers"][:3])
            print("  effect[0..2]:", rec["effects"][:3])
            break


if __name__ == "__main__":
    main()
