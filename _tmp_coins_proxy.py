"""M36 诊断：**终局金币**是不是"金币空转"的直接读数（只读日志，零成本）。

动机（父任务 2026-11-21）：unified 输的那次，终局金币 **56 vs 235** 是关键指标；
P3b 每回合建 2 拆 2 ⇒ 金币应当很低；BASE（HOLD 78%）应当很高。
与"闪电率"不同，**金币是臂自己的状态**（不直接依赖对手）——但要注明仍受局长影响。

对每个 `match_results/ladder_logs/<batch>`，从 RESULT 行取：
`winner/p0/p1/verdict/rounds/base_hp=a,b/coins=c0,c1` ⇒
* 每臂：局数、胜率、Δhp、**我方终局金币均值**、**每回合我方金币**（= 金币/回合，粗口径）；
* 跨臂 Spearman(我方终局金币, 胜率)。

⚠️ 混杂：不同批对手不同 ⇒ 只作粗筛；同批内比较才可靠。
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("match_results/ladder_logs")
RESULT = re.compile(
    r"RESULT seed=(\S+) p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?"
    r"verdict=(\S+) engine_winner=(\S+) rounds=(\d+) terminal=(\S+) base_hp=(\d+),(\d+) "
    r"coins=(\d+),(\d+)")


def collect() -> list[tuple[str, str, dict]]:
    rows = []
    for d in sorted(BASE.iterdir()):
        if not d.is_dir():
            continue
        per = defaultdict(lambda: {"n": 0, "win": 0, "dhp": [], "coins": [], "rounds": []})
        for f in sorted(d.glob("*.log")):
            tok = f.stem
            t = f.read_text(encoding="utf-8", errors="replace")
            for m in RESULT.finditer(t):
                if m.group(6) != "engine":
                    continue
                p0, p1, w = m.group(2), m.group(4), m.group(4)
                winner = m.group(4)
                ai0 = p1 if tok.endswith("r") else p0
                hp = (int(m.group(10)), int(m.group(11)))
                coins = (int(m.group(12)), int(m.group(13)))
                rnd = int(m.group(8))
                # 我方 = ai0（AI0 是挑战臂；本工具的"我方金币"= AI0 的金币）
                my_coin = coins[0] if ai0 == p0 else coins[1]
                my_hp = hp[0] if ai0 == p0 else hp[1]
                opp_hp = hp[1] if ai0 == p0 else hp[0]
                a = per[ai0]
                a["n"] += 1
                a["win"] += int(winner == ai0)
                a["dhp"].append(my_hp - opp_hp)
                a["coins"].append(my_coin)
                a["rounds"].append(rnd)
        for label, s in per.items():
            if s["n"]:
                rows.append((d.name, label, s))
    return rows


def main() -> int:
    rows = collect()
    hdr = (f"{'批次':22s} {'AI0 臂':26s} {'局':>3s} {'胜率':>7s} {'dhp':>7s} "
           f"{'**终局金币**':>11s} {'金币/回':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for batch, label, s in rows:
        c = float(np.mean(s["coins"]))
        r = float(np.mean(s["rounds"]))
        print(f"{batch[:22]:22s} {label[:26]:26s} {s['n']:3d} {100*s['win']/s['n']:6.1f}% "
              f"{np.mean(s['dhp']):+7.2f} {c:11.1f} {c/max(r,1):8.3f}")

    pts = [(float(np.mean(s["coins"])), 100 * s["win"] / s["n"], float(np.mean(s["rounds"])))
           for _b, _l, s in rows if s["n"] >= 4]
    if len(pts) >= 4:
        x = np.asarray([p[0] for p in pts])
        y = np.asarray([p[1] for p in pts])
        rnd = np.asarray([p[2] for p in pts])

        def rank(a):
            o = a.argsort()
            rk = np.empty_like(o, dtype=float)
            rk[o] = np.arange(len(a), dtype=float)
            return rk
        rho = float(np.corrcoef(rank(x), rank(y))[0, 1])
        rho_r = float(np.corrcoef(rank(rnd), rank(y))[0, 1])
        rho_partial = float(np.corrcoef(rank(x / np.maximum(rnd, 1)), rank(y))[0, 1])
        print(f"\n跨臂 Spearman(终局金币, 胜率) = {rho:+.3f}（n={len(pts)}）")
        print(f"对照 Spearman(局长, 胜率)      = {rho_r:+.3f}")
        print(f"Spearman(金币/回合, 胜率)      = {rho_partial:+.3f}  ← 扣掉局长后的版本")
        print("判据：>0.6 ⇒ 可靠的一阶代理（读日志即可筛）；<0.3 ⇒ 不成立。**混杂未控**，只作粗筛。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
