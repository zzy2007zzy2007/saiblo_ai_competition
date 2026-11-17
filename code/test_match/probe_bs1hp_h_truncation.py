# -*- coding: utf-8 -*-
"""探针：H 变长时 HOLD 基线有多常跑进终局（截断）⇒ 解释 bs1hp64 为什么比 bs1hp32 差。

对规则 vs 规则的真对局，在每个"门控开"的决策点上：
  * 从 clone 起双方 idle 推进 H 回合，记录是否在中途 terminal、以及 hp_us 落在多少；
  * H = 16 / 32 / 48 / 64 各来一次，统计终局截断率与 hp_us 分布。
"""
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import lb_build_common as C                                    # noqa: E402
import lb_build_rule as rule_arm                               # noqa: E402

HS = (16, 32, 48, 64)


def main(seeds=(42000, 42001, 42002, 42003, 42004, 42005, 42006, 42007)):
    stat = {h: dict(n=0, term=0, hp=[], d_zero=0) for h in HS}
    for seed in seeds:
        st = C.new_state(seed)
        for rnd in range(1, 400):
            if st.terminal:
                break
            for pl in (0, 1):
                if st.terminal:
                    break
                cells = C.legal_cells(st, pl)
                fireable = C.build_fireable(st, pl)
                if fireable and cells.any():
                    for h in HS:
                        s = st.clone()
                        term = False
                        for _ in range(h):
                            if s.terminal:
                                term = True
                                break
                            s.advance_round()
                        term = term or s.terminal
                        d = stat[h]
                        d["n"] += 1
                        d["term"] += int(term)
                        d["hp"].append(int(s.bases[pl].hp))
                ops, _ = C.decide(st, pl, rule_arm.choose_cell)
                C.apply_ops(st, pl, ops)
            if st.terminal:
                break
            st.advance_round()
    print(f"决策点样本：{stat[HS[0]]['n']} 个（规则 vs 规则，{len(seeds)} 局）")
    print("| H | HOLD rollout 中途终局率 | hp_us 均值 | hp_us 中位 | hp_us=0 占比 |")
    print("|---|---|---|---|---|")
    for h in HS:
        d = stat[h]
        hp = d["hp"]
        print(f"| {h} | {d['term']/d['n']*100:.1f}% | {statistics.mean(hp):.1f} | "
              f"{statistics.median(hp):.0f} | {sum(1 for x in hp if x == 0)/len(hp)*100:.1f}% |")


if __name__ == "__main__":
    main()
