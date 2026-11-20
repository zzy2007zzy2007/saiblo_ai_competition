# -*- coding: utf-8 -*-
"""M24：塔"存活期掉血 vs 轮换成本"分析（读 `AZAI_PPO_OVERLAY=diag` 的逐塔 JSON）。

数据：`AZAI_PPO_OVERLAY_LOG` 目录下 `overlay_seed<N>_p<座位>.json`（每局一个文件，每决策重写）。
本脚本**只读**，输出：

1. 掉血速率（`hp/max_hp` / 回合）的分布（p50/p90）+ "存活期掉到 <87% 的塔占比"；
2. 深度（x 轴）vs 掉血 + 敌蚁密度代理 vs 掉血；
3. 卖出残值率分布（1.0 / 0.9-1 / 0.5-0.9 / <0.5）⇒"满血就拆"还是"残了才拆"；
4. 两种套利口径：
   * **A 卖出时点**：本来就要卖的塔，早卖到 87% 线 vs 实际卖点 ⇒ `0.9·P·(f_early − f_end)`；
   * **B 留 vs 拆重放**（纯残值）：`0.9·P·d^N(1−f) − P(1−0.9f)` ⇒ 恒 −10%·P（取整后 −13.3%）。

用法：
  $P code/test_match/analyze_m24_tower_rotation.py \
     --dir match_results/m24_tower_rotation/logs \
     --json match_results/m24_tower_rotation/m24_tower_rotation.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

#: 轮换盈亏平衡残值率（名义口径：轮换固定成本 13.3%）
THETA = 0.87
#: 带 0.9 残值因子后的真实阈值：0.9·(1−f) = 0.133 ⇒ f = 0.852
THETA_TRUE = 1.0 - 0.133 / 0.9


def build_cost(n: int) -> int:
    """引擎 `coin.cpp::tower_build_cost_for_count`（15/30/45/90/135/270/405…）。"""
    n = max(int(n), 0)
    c = 15
    for _ in range(n // 2):
        c *= 3
    if n % 2 == 1:
        c *= 2
    return c


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[k]


def desc(xs, label, unit=""):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return f"  {label}: n=0"
    return (f"  {label}: n={len(xs)} mean={statistics.mean(xs):.4f}{unit} "
            f"p50={q(xs, 0.5):.4f} p90={q(xs, 0.9):.4f} max={max(xs):.4f}{unit}")


def bucket_frac(f):
    if f is None:
        return "?"
    if f >= 0.999:
        return "1.0"
    if f >= 0.9:
        return "0.9-1"
    if f >= 0.5:
        return "0.5-0.9"
    return "<0.5"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--min-life", type=int, default=3,
                    help="算掉血速率时只取存活 >= 这么多回合的塔（短命的观测点太少）")
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("overlay_seed*_p*.json"))
    if not files:
        raise SystemExit(f"[m24] {args.dir} 下没有 overlay_*.json")

    games = []
    towers = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        seed, player = int(d["seed"]), int(d["player"])
        ts = d.get("towers") or []
        for t in ts:
            t = dict(t)
            t["_seed"], t["_player"] = seed, player
            towers.append(t)
        games.append({"seed": seed, "player": player, "file": f.name,
                      "mode": d.get("mode"), "decisions": d.get("decisions"),
                      "n_towers": len(ts),
                      "econ": d.get("econ"), "tower_life": d.get("tower_life"),
                      "midfield": d.get("midfield")})
    n_games = len(games)
    P = print

    P(f"# M24 塔存活期掉血 vs 轮换成本（{n_games} 局 {len(towers)} 座塔）")
    P("")
    P("## 0. 数据来源与自检")
    for g in games:
        P(f"  seed={g['seed']:>3} P{g['player']} mode={g['mode']} decisions={g['decisions']} "
          f"towers={g['n_towers']} life={g['tower_life']}")
    bad = [g for g in games if g["mode"] != "diag"]
    P(f"  ⇒ 非 diag 的文件: {len(bad)}（必须是 0，否则读数混了别臂）")
    P("")

    ends = {}
    for t in towers:
        ends[t["end"]] = ends.get(t["end"], 0) + 1
    P("## 1. 塔的结束方式")
    for k, v in sorted(ends.items(), key=lambda kv: -kv[1]):
        P(f"  {k:14s}: {v:4d} ({100.0 * v / len(towers):5.1f}%)")
    P("")

    # ── Q1 掉血速率 ─────────────────────────────────────────────────────────
    P("## 2. Q1 掉血速率（`hp/max_hp` 每回合掉多少）")
    all_rate = [t["dmg_taken"] / max(t["life"], 1) for t in towers]
    drop_rate = [t["drop_per_round"] for t in towers]
    P(desc(all_rate, "dmg_taken/life（含被打断的锯齿）"))
    P(desc(drop_rate, "drop_per_round（首观→最低）"))
    long_ = [t for t in towers if int(t.get("life") or 0) >= args.min_life]
    P("")
    P(f"  只取存活 >= {args.min_life} 回合的塔（n={len(long_)}，避免「刚建就拆」稀释）：")
    P(desc([t["dmg_taken"] / max(t["life"], 1) for t in long_], "  dmg_taken/life"))
    untouched = [t for t in towers if float(t.get("frac_min") or 1.0) >= 0.999]
    P("")
    P(f"  **完全没掉血**的塔: {len(untouched)}/{len(towers)} = "
      f"{100.0 * len(untouched) / len(towers):.1f}%")
    below = [t for t in towers if float(t.get("frac_min") or 1.0) < THETA]
    below_true = [t for t in towers if float(t.get("frac_min") or 1.0) < THETA_TRUE]
    P(f"  存活期掉到 < {THETA:.2f}（名义盈亏平衡）的塔: {len(below)}/{len(towers)} = "
      f"**{100.0 * len(below) / len(towers):.1f}%**")
    P(f"  存活期掉到 < {THETA_TRUE:.3f}（带 0.9 残值因子的真阈值）的塔: "
      f"{len(below_true)}/{len(towers)} = {100.0 * len(below_true) / len(towers):.1f}%")
    P("")
    P("  按存活回合分组（掉血速率 / 掉到 <87% 的比例）：")
    P(f"    {'life 桶':>10} {'n':>4} {'rate p50':>9} {'rate p90':>9} {'<87% 占比':>10} {'frac_min p50':>13}")
    for lo, hi in ((0, 2), (3, 5), (6, 9), (10, 19), (20, 10 ** 9)):
        g = [t for t in towers if lo <= int(t.get("life") or 0) <= hi]
        if not g:
            continue
        r = [t["dmg_taken"] / max(t["life"], 1) for t in g]
        b = [t for t in g if float(t.get("frac_min") or 1.0) < THETA]
        lab = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        P(f"    {lab:>10} {len(g):>4} {q(r, 0.5):>9.4f} "
          f"{q(r, 0.9):>9.4f} {100.0 * len(b) / len(g):>9.1f}% "
          f"{q([float(t.get('frac_min') or 1.0) for t in g], 0.5):>13.3f}")
    P("")

    # ── Q2 深度 vs 掉血 ─────────────────────────────────────────────────────
    P("## 3. Q2 深度（x 轴）vs 掉血 —— 靠前的塔掉得更快吗？")
    P(f"    {'depth':>5} {'n':>4} {'rate p50':>9} {'rate p90':>9} {'frac_end p50':>12} "
      f"{'near_sum p50':>12} {'life p50':>8}")
    by_depth = {}
    for t in towers:
        by_depth.setdefault(int(t["depth"]), []).append(t)
    for d in sorted(by_depth):
        g = by_depth[d]
        r = [x["dmg_taken"] / max(x["life"], 1) for x in g]
        P(f"    {d:>5} {len(g):>4} {q(r, 0.5):>9.4f} {q(r, 0.9):>9.4f} "
          f"{q([x['frac_end'] for x in g], 0.5):>12.3f} "
          f"{q([int(x.get('near_sum') or 0) for x in g], 0.5):>12.1f} "
          f"{q([int(x.get('life') or 0) for x in g], 0.5):>8.1f}")
    # 相关性：深度 vs 掉血速率（Spearman，容忍并列的秩）
    def spearman(a, b):
        def ranks(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2.0 + 1
                for k in range(i, j + 1):
                    rk[order[k]] = avg
                i = j + 1
            return rk
        ra, rb = ranks(a), ranks(b)
        ma, mb = statistics.mean(ra), statistics.mean(rb)
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
        return num / den if den else float("nan")

    dep = [int(t["depth"]) for t in towers]
    rate = [t["dmg_taken"] / max(t["life"], 1) for t in towers]
    near = [int(t.get("near_sum") or 0) for t in towers]
    P("")
    P(f"  Spearman(depth, 掉血速率) = {spearman(dep, rate):+.3f}  (n={len(dep)})")
    P(f"  Spearman(depth, near_sum) = {spearman(dep, near):+.3f}")
    P(f"  Spearman(near_sum, 掉血速率) = {spearman(near, rate):+.3f}")
    front = [t for t in towers if int(t["depth"]) >= 5]
    back = [t for t in towers if int(t["depth"]) <= 3]
    if front and back:
        rf = [t["dmg_taken"] / max(t["life"], 1) for t in front]
        rb2 = [t["dmg_taken"] / max(t["life"], 1) for t in back]
        bf = [t for t in front if float(t.get("frac_min") or 1.0) < THETA]
        bb = [t for t in back if float(t.get("frac_min") or 1.0) < THETA]
        P(f"  深度>=5（靠前，n={len(front)}）: rate p50={q(rf, 0.5):.4f} "
          f"<87% 占比={100.0 * len(bf) / len(front):.1f}%")
        P(f"  深度<=3（靠后，n={len(back)}）: rate p50={q(rb2, 0.5):.4f} "
          f"<87% 占比={100.0 * len(bb) / len(back):.1f}%")
    P("")
    P("  建塔深度直方图（正确口径；旧 y 轴口径已作废）：")
    hist = {}
    for t in towers:
        hist[int(t["depth"])] = hist.get(int(t["depth"]), 0) + 1
    tot = sum(hist.values())
    for d in sorted(hist):
        P(f"    depth={d}: {hist[d]:4d} ({100.0 * hist[d] / tot:5.1f}%)  {'#' * int(60 * hist[d] / tot)}")
    P("")
    lat_hist = {}
    for t in towers:
        lat_hist[int(t["lat"])] = lat_hist.get(int(t["lat"]), 0) + 1
    P(f"  横向 y 分布（n={tot}）：" + " ".join(f"{y}:{lat_hist[y]}" for y in sorted(lat_hist)))
    P("")

    # ── Q3 我们什么时候拆 ───────────────────────────────────────────────────
    P("## 4. Q3 我们什么时候拆（卖出时残值率）")
    sold = [t for t in towers if t["end"] == "self_downgrade" and t.get("sale")]
    basic_sold = [t for t in sold if int(t["sale"]["level"]) == 0]
    up_sold = [t for t in sold if int(t["sale"]["level"]) > 0]
    P(f"  卖出总数 {len(sold)}（Basic 消失 {len(basic_sold)} + 升级降级 {len(up_sold)}）；"
      f"按座位/局数归一 = {len(sold) / n_games:.2f} 次卖/局")
    b = {}
    for t in basic_sold:
        k = bucket_frac(float(t["sale"]["frac"]))
        b[k] = b.get(k, 0) + 1
    P(f"  卖出残值率分布（Basic，n={len(basic_sold)}）:")
    for k in ("1.0", "0.9-1", "0.5-0.9", "<0.5"):
        v = b.get(k, 0)
        P(f"    {k:>8}: {v:4d} ({100.0 * v / max(1, len(basic_sold)):5.1f}%)")
    P(f"    卖出残值率 p50 = {q([float(t['sale']['frac']) for t in basic_sold], 0.5):.3f}"
      if basic_sold else "    无 Basic 卖出")
    # "满血就拆" vs "残了才拆"
    full = sum(1 for t in basic_sold if float(t["sale"]["frac"]) >= 0.999)
    P(f"    满血（1.0）就拆: {full}/{len(basic_sold)} = "
      f"{100.0 * full / max(1, len(basic_sold)):.1f}%")
    if up_sold:
        P(f"  升级塔降级的残值率 p50 = "
          f"{q([float(t['sale']['frac']) for t in up_sold], 0.5):.3f}（n={len(up_sold)}，"
          f"level={sorted({int(t['sale']['level']) for t in up_sold})}）")
    # 回收效率：refund / price
    eff = [float(t["sale"]["frac_of_price"]) for t in basic_sold]
    P(f"  卖出实收/单位价 p50 = {q(eff, 0.5):.3f}（满血理论 0.9；取整后 13/15=0.867）"
      if eff else "  无 Basic 卖出")
    P("")

    # ── Q4 套利 ────────────────────────────────────────────────────────────
    P("## 5. Q4 套利空间")
    # A. 卖出时点套利
    gains, gains_by_game = [], {}
    n_late = 0
    for t in basic_sold:
        tr = t.get("btrace") or []
        if not tr:
            continue
        fracs = [h[1] / max(h[2], 1) for h in tr]
        f_end = fracs[-1]
        early = [f for f in fracs if f >= THETA]
        if not early:
            continue
        f_early = max(early)
        if f_early <= f_end + 1e-9:
            continue
        price = int(t["sale"]["unit_price"])
        gain = 0.9 * price * (f_early - f_end)
        gains.append(gain)
        n_late += 1
        gains_by_game.setdefault((t["_seed"], t["_player"]), 0.0)
        gains_by_game[(t["_seed"], t["_player"])] += gain
    P(f"  **A. 卖出时点套利**（本来就要卖的塔，早卖到 {THETA} 线 vs 实际卖点）：")
    P(f"    晚卖的塔: {n_late}/{len(basic_sold)} = "
      f"{100.0 * n_late / max(1, len(basic_sold)):.1f}% 的 Basic 卖出")
    if gains:
        P(f"    每座晚卖塔的收益: p50={q(gains, 0.5):.2f} 金币，合计 {sum(gains):.1f}")
        tot_by_game = sum(gains_by_game.values()) / n_games
        P(f"    **平均每局净收益 = {tot_by_game:+.2f} 金币/局**"
          f"（全部 {n_games} 局摊，只有 {len(gains_by_game)} 局有）")
    else:
        P("    没有「晚卖」的塔（全部在满血/高残值时卖出）")
    P("")
    # B. 留 vs 拆重放（纯残值口径）
    P("  **B. 留 vs 立刻拆重放**（纯残值口径，`0.9·P·d^N(1−f) − P(1−0.9f)`）：")
    P(f"    ⚠️ 代数上恒等于 **−10%·P**（= 取整后 −13.3%·P），**与 f、N、掉血速率全都无关**：")
    P("       拆重放的收益最多是 `0.9P(1−f)`（把残值补满），成本是 `P(1−0.9f)`；")
    P("       两者相减只剩 `0.9P − P = −0.1P`。因为**残值只有 90%**。")
    for f in (1.0, 0.9, 0.7, 0.5, 0.2):
        price = 15
        cost_ = price * (1 - 0.9 * f)
        gain_ = 0.9 * price * (1.0 - f)
        P(f"        f={f:.1f}: 补满残值收益={gain_:5.2f} 拆建成本={cost_:5.2f} ⇒ 净={gain_ - cost_:+5.2f}"
          f"（占价 {100.0 * (gain_ - cost_) / price:+.1f}%）")
    P("    ⇒ **HP 只影响残值，不影响战斗力**（塔掉血不掉伤害；M17b 实测被啃死 0 次）")
    P("       ⇒ 重置 HP 本身**永远不赚钱**；轮换唯一可能的正当理由 = **换位置**。")
    P("")

    # ── 汇总额外读数 ───────────────────────────────────────────────────────
    P("## 6. 其它汇总")
    P(f"  塔总数/局 = {len(towers) / n_games:.2f}；卖出/局 = {len(sold) / n_games:.2f}；"
      f"被啃死/局 = {sum(1 for t in towers if t['end'] == 'killed') / n_games:.2f}；"
      f"活到终局/局 = {sum(1 for t in towers if t['end'] == 'alive_end') / n_games:.2f}")
    econs = [g["econ"] for g in games if g.get("econ")]
    if econs:
        P(f"  收入/回合 p50 = {q([e.get('income_per_round') for e in econs if e.get('income_per_round')], 0.5):.2f}；"
          f"支出比 p50 = {q([e.get('spend_ratio') for e in econs if e.get('spend_ratio')], 0.5):.2f}")

    # ── §7 机制：受伤/死亡是不是同一批塔？深度与"死亡率"的关系 ──────────────
    P("")
    P("## 7. 机制：**掉血**与**死亡**是同一批塔吗？")
    damaged = [t for t in towers if float(t.get("frac_min") or 1.0) < 0.999]
    killed = [t for t in towers if t["end"] == "killed"]
    both = [t for t in damaged if t["end"] == "killed"]
    P(f"  受过伤的塔 {len(damaged)}（{100.0 * len(damaged) / len(towers):.1f}%）；"
      f"其中被啃死 {len(both)}；受伤后还活着（被我们卖掉/终局）{len(damaged) - len(both)}")
    P(f"  被啃死的塔 {len(killed)}；其中「死前从未被观测到掉血」（一回合内从满血到 0）"
      f" = {sum(1 for t in killed if float(t.get('frac_min') or 1.0) >= 0.999)}")
    P(f"  ⇒ 19/19 那个巧合：`<87%` 的塔 {len(below)} 座，`killed` 的塔 {len(killed)} 座，"
      f"交集 {len(both)} 座")
    dmg_vals = [1.0 - float(t.get("frac_min") or 1.0) for t in damaged]
    P(f"  受过伤的塔的累计伤害（占 max_hp）：p50={q(dmg_vals, 0.5):.3f} "
      f"p90={q(dmg_vals, 0.9):.3f} max={max(dmg_vals):.3f}（n={len(damaged)}）")
    # 观测到的血量值只有几个离散档（一次攻击 = 5 点 ⇒ 10/10 → 5/10 → 0）
    hp_pairs = {}
    for t in towers:
        for h in (t.get("btrace") or []):
            k = f"{h[1]}/{h[2]}"
            hp_pairs[k] = hp_pairs.get(k, 0) + 1
    P("  观测到的 hp/max_hp 取值分布（前 8 个）：" +
      " ".join(f"{k}:{v}" for k, v in sorted(hp_pairs.items(), key=lambda kv: -kv[1])[:8]))
    P("")
    P("  深度 vs **被啃死率**（比「掉血速率相关性」更有力的位置效应检验）：")
    P(f"    {'depth':>5} {'n':>4} {'killed':>7} {'死亡率':>8} {'受伤率':>8}")
    for d in sorted(by_depth):
        g = by_depth[d]
        k = sum(1 for t in g if t["end"] == "killed")
        dm = sum(1 for t in g if float(t.get("frac_min") or 1.0) < 0.999)
        P(f"    {d:>5} {len(g):>4} {k:>7} {100.0 * k / len(g):>7.1f}% {100.0 * dm / len(g):>7.1f}%")

    # ── §8 我们已经在付的轮换费（"少建少拆"能省多少）────────────────────────
    P("")
    P("## 8. 我们**已经在付**的轮换费（「少建少拆」的空间）")
    fee = 0.0
    fee_by_game = {}
    for t in basic_sold:
        s = t["sale"]
        f = int(s["unit_price"]) - int(s["refund"])
        fee += f
        fee_by_game[(t["_seed"], t["_player"])] = fee_by_game.get((t["_seed"], t["_player"]), 0) + f
    P(f"  Basic 卖出 {len(basic_sold)} 次；Σ(单位价 − 实收) = {fee:.0f} 金币")
    P(f"  **平均轮换费 = {fee / n_games:.2f} 金币/局**（= 每次卖建往返的 {100.0 * fee / max(1, sum(int(t['sale']['unit_price']) for t in basic_sold)):.1f}% 的价）")
    if econs:
        inc = [e.get("income_total_est") or 0 for e in econs]
        P(f"  同期估算总收入 p50 = {q(inc, 0.5):.0f} ⇒ 轮换费占收入 "
          f"{100.0 * (fee / n_games) / max(1e-9, q(inc, 0.5)):.2f}%")
    # 卖出-建造配对：卖 32.9 次/局 vs 建 35.6 次/局
    P(f"  建 {len(towers) / n_games:.1f} 座/局 vs 卖 {len(sold) / n_games:.1f} 次/局 "
      f"⇒ 几乎每座塔都被我们主动拆掉过")
    # 一致性：per-tower 的 end 计数 vs 桥自己写的 tower_life 聚合
    mism = []
    for g in games:
        tl = g.get("tower_life") or {}
        gk = sum(1 for t in towers if t["_seed"] == g["seed"] and t["_player"] == g["player"]
                 and t["end"] == "killed")
        if tl.get("n_killed") is not None and int(tl["n_killed"]) != gk:
            mism.append((g["seed"], g["player"], tl.get("n_killed"), gk))
        gs = sum(1 for t in towers if t["_seed"] == g["seed"] and t["_player"] == g["player"]
                 and t["end"] == "self_downgrade")
        if tl.get("n_self_downgraded") is not None and int(tl["n_self_downgraded"]) != gs:
            mism.append((g["seed"], g["player"], "self", tl.get("n_self_downgraded"), gs))
    P(f"  自检：逐塔 `end` 计数 vs 桥内 `tower_life` 聚合 —— 不一致 {len(mism)} 处 {mism[:3]}")

    if args.json:
        out = {
            "n_games": n_games,
            "files": [g["file"] for g in games],
            "theta": THETA, "theta_true": THETA_TRUE,
            "end_counts": ends,
            "n_towers": len(towers),
            "rate": {"mean": statistics.mean(all_rate) if all_rate else None,
                     "p50": q(all_rate, 0.5), "p90": q(all_rate, 0.9),
                     "max": max(all_rate) if all_rate else None},
            "pct_frac_min_lt_theta": 100.0 * len(below) / len(towers),
            "pct_untouched": 100.0 * len(untouched) / len(towers),
            "sale_frac_buckets": b,
            "n_basic_sold": len(basic_sold),
            "n_upgrade_sold": len(up_sold),
            "sold_per_game": len(sold) / n_games,
            "arb_A": {"n_late": n_late,
                      "pct_late": 100.0 * n_late / max(1, len(basic_sold)),
                      "gain_p50": q(gains, 0.5) if gains else None,
                      "gain_per_game": (sum(gains) / n_games) if gains else 0.0},
            "arb_B_identity": "gain - cost = -0.1 * price (irrespective of f)",
            "spearman_depth_rate": spearman(dep, rate),
            "spearman_depth_near": spearman(dep, near),
            "build_depth_hist": {str(k): v for k, v in sorted(hist.items())},
            "build_lat_hist": {str(k): v for k, v in sorted(lat_hist.items())},
            "games": [{k: v for k, v in g.items() if k != "midfield"} for g in games],
            "towers": towers,
        }
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        P("")
        P(f"  JSON -> {p}")


if __name__ == "__main__":
    main()
