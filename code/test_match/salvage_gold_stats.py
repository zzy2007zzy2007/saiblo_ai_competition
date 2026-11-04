# -*- coding: utf-8 -*-
"""拆塔回收金币统计（2026-11-02）：等价金币 = coins + tower_full_salvage_value。

只读数据：training_history/collect_v2_s1/*.ents.jsonl（256 局，每决策点一行，
  towers=[id,player,x,y,type,hp]、coins=[p0,p1]、weapon_cd[p][1]=闪电冷却）。

口径：
  · 每个决策点 = 一局里某个玩家的一次决策（round, player）。
  · 等价金币 = coins + 拆光所有己方塔的回收总价值（权威 C++ 引擎整数运算，
    见 Ant-Game/game/src/coin.cpp income_tower_destroy / building.cpp downgrade）。
  · tower_full_salvage_value：全部塔降到 Basic，再按 HP 降序卖（最大化退款），
    与亚军 core_values.hpp:93-131 同算法。
  · cd==0 = 闪电冷却已好。
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training_history" / "collect_v2_s1"

LIGHT = 1          # weapon_cd 下标：闪电
LIGHT_COST = 90


def build_cost(n: int) -> int:
    # Ant-Game/game/src/coin.cpp tower_build_cost_for_count（15,30,45,90,135,...）
    n = max(int(n), 0)
    c = 15
    for _ in range(n // 2):
        c *= 3
    if n % 2 == 1:
        c *= 2
    return c


def max_hp(t: int) -> int:
    return 10 if t == 0 else 15


def upgrade_cost(t: int) -> int:
    return 60 if t < 10 else 200


def downgrade_target(t: int) -> int:
    return 0 if t == 0 else t // 10


def tower_full_salvage_value(towers) -> int:
    """towers: iterable of (type, hp)。拆光所有塔能回收的总金币（精确整数）。"""
    total = 0
    basics: list[int] = []
    for typ, hp in towers:
        cur = int(typ)
        hp = max(int(hp), 0)
        while cur != 0:
            total += (9 * upgrade_cost(cur) * hp) // (10 * max_hp(cur))
            prev_max = max_hp(cur)
            cur = downgrade_target(cur)
            new_max = max_hp(cur)
            hp = (max(1, (new_max * hp + prev_max - 1) // prev_max)
                  if prev_max > 0 else new_max)
        basics.append(hp)
    basics.sort(reverse=True)
    count = len(basics)
    for hp in basics:
        total += (9 * build_cost(count - 1) * hp) // (10 * 10)
        count -= 1
    return total


def quantiles(xs, ps=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = sorted(xs)
    n = len(xs)
    out = {}
    for p in ps:
        k = min(n - 1, max(0, int(p * n)))
        out[p] = xs[k]
    return out


def ascii_hist(xs, edges):
    # edges = 各桶上界（不含首尾），产生 len(edges)+1 个桶：
    #   [<edges[0], edges[0]..edges[1], ..., >=edges[-1]]
    counts = [0] * (len(edges) + 1)
    for x in xs:
        for i, e in enumerate(edges):
            if x < e:
                counts[i] += 1
                break
        else:
            counts[len(edges)] += 1
    return counts


def main() -> None:
    files = sorted(DATA.glob("az_selfplay_seed*.ents.jsonl"))
    n_games = len(files)

    coins_all: list[int] = []
    salvage_all: list[int] = []
    equiv_all: list[int] = []
    n_dec = 0
    n_tower_breakdown: Counter = Counter()   # 塔数 -> 决策数
    salvage_by_ntower: dict[int, list[int]] = {}

    # cd==0 子集
    cd0_coins: list[int] = []
    cd0_equiv: list[int] = []
    cd0_n = 0
    cd0_coins_ge90 = 0
    cd0_equiv_ge90 = 0
    cd0_salvage_rescue = 0   # coins<90 但 equiv>=90（拆塔就能放闪电）

    # 全体（不要求 cd==0）
    all_coins_lt90 = 0
    all_coins_lt45 = 0
    all_equiv_ge90 = 0
    all_rescue = 0           # coins<90 但 equiv>=90

    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            player = int(e["player"])
            coins = int(e["coins"][player])
            cd = int(e["weapon_cd"][player][LIGHT])
            my_towers = [(int(t[4]), int(t[5])) for t in (e.get("towers") or [])
                         if int(t[1]) == player]
            salvage = tower_full_salvage_value(my_towers)
            equiv = coins + salvage

            n_dec += 1
            coins_all.append(coins)
            salvage_all.append(salvage)
            equiv_all.append(equiv)

            nt = len(my_towers)
            n_tower_breakdown[nt] += 1
            salvage_by_ntower.setdefault(nt, []).append(salvage)

            if coins < 45:
                all_coins_lt45 += 1
            if coins < LIGHT_COST:
                all_coins_lt90 += 1
            if equiv >= LIGHT_COST:
                all_equiv_ge90 += 1
                if coins < LIGHT_COST:
                    all_rescue += 1

            if cd == 0:
                cd0_n += 1
                cd0_coins.append(coins)
                cd0_equiv.append(equiv)
                if coins >= LIGHT_COST:
                    cd0_coins_ge90 += 1
                if equiv >= LIGHT_COST:
                    cd0_equiv_ge90 += 1
                    if coins < LIGHT_COST:
                        cd0_salvage_rescue += 1

    P = print
    P(f"# 拆塔回收金币统计（{n_games} 局，{n_dec} 个决策点）")
    P()

    # 一致性 sanity（对照历史口径 96.2% <90、70.8% <45）
    P("## 0. 一致性 sanity（对照 free_exploration_strategy_arena_20261102.md）")
    P(f"- 决策点总数 = {n_dec}")
    P(f"- coins < 45  占比 = {100.0*all_coins_lt45/n_dec:.2f}%  (历史 70.8%)")
    P(f"- coins < 90  占比 = {100.0*all_coins_lt90/n_dec:.2f}%  (历史 96.2%)")
    P()

    P("## 1. 塔数分布（决策点）")
    for nt in sorted(n_tower_breakdown):
        P(f"  塔数={nt:2d}: {n_tower_breakdown[nt]:6d} ({100.0*n_tower_breakdown[nt]/n_dec:5.2f}%)")
    P()

    def dump(name, xs):
        q = quantiles(xs)
        P(f"  {name}: n={len(xs)}  mean={statistics.mean(xs):.2f} "
          f"median={q[0.5]} p10={q[0.1]} p25={q[0.25]} p75={q[0.75]} p90={q[0.9]} "
          f"min={min(xs)} max={max(xs)}")
        return q

    P("## 2. 等价金币 = coins + 拆塔回收（全体决策点）")
    dump("coins", coins_all)
    dump("salvage(回收)", salvage_all)
    q_eq = dump("equivalent(等价金币)", equiv_all)
    P()

    # 直方图
    edges = [15, 45, 60, 90, 120, 150, 200, 300]
    labels = ["<15", "15-44", "45-59", "60-89", "90-119", "120-149", "150-199", "200-299", ">=300"]
    P("## 3. 直方图（占全体决策点 %）")
    hdr = "  " + "".join(f"{lab:>9}" for lab in labels)
    P(hdr)
    for name, xs in (("coins   ", coins_all), ("salvage ", salvage_all), ("equivalent", equiv_all)):
        counts = ascii_hist(xs, edges)
        row = name + " " + "".join(f"{100.0*c/n_dec:8.2f}%" for c in counts)
        P(row)
    P()

    P("## 4. cd==0（闪电已好）时：≥90 的比例")
    P(f"- cd==0 决策点数 = {cd0_n} ({100.0*cd0_n/n_dec:.2f}% of all)")
    if cd0_n:
        P(f"- 只看当前金币 coins>=90  : {cd0_coins_ge90}/{cd0_n} = "
          f"{100.0*cd0_coins_ge90/cd0_n:.2f}%")
        P(f"- 等价金币 equiv>=90      : {cd0_equiv_ge90}/{cd0_n} = "
          f"{100.0*cd0_equiv_ge90/cd0_n:.2f}%")
        P(f"- 差（拆塔新增的「能放闪电」占比）= "
          f"{(cd0_equiv_ge90-cd0_coins_ge90)/cd0_n:.2%}pp")
        P(f"- 【拆塔就能放闪电】coins<90 但 equiv>=90（cd==0）: {cd0_salvage_rescue}/{cd0_n} = "
          f"{100.0*cd0_salvage_rescue/cd0_n:.2f}%")
    P()

    P("## 5. 全体（不限 cd）：coins<90 但 equiv>=90")
    P(f"- coins<90 的决策点 = {all_coins_lt90} ({100.0*all_coins_lt90/n_dec:.2f}%)")
    P(f"- 其中 equiv>=90（拆光塔就够 90）: {all_rescue} "
      f"= 全体 {100.0*all_rescue/n_dec:.2f}% / coins<90 的 {100.0*all_rescue/max(1,all_coins_lt90):.2f}%")
    P()

    P("## 6. 按塔数的平均回收（salvage）")
    for nt in sorted(salvage_by_ntower):
        xs = salvage_by_ntower[nt]
        P(f"  塔数={nt:2d}: 决策 {len(xs):6d}  回收 mean={statistics.mean(xs):7.2f} "
          f"median={statistics.median(xs):5.0f} max={max(xs):5d}")


if __name__ == "__main__":
    main()
