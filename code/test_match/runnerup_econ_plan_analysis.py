"""亚军 plan 级 dump 的经济特征实测（只读分析，零训练）。

数据：`match_results/ai*_runnerup_seed*.stderr.log`，由 `ANTGAME_CPP_BASELINE_DEBUG=plans`
打开后亚军每回合把**所有候选 plan** 逐条打到 stderr（`lure_strategy_v4_decision.hpp` 的
`{"kind":"plan",...}` 行）。每条含：

    heuristic / score_before_heuristic(=mean rollout score) / score(=两者之和)
    mean_money_raw / mean_tower_value_raw (= 终局时刻的 coins 与 salvage)
    mean_base_hp_raw / mean_worker_threat_raw / mean_combat_threat_raw ...

于是可以**直接读出**（不需要重跑、不需要复刻价值函数）：

  ① 亚军实际让价值函数看到的「等价金币」= mean_money_raw + mean_tower_value_raw；
  ② money_decay_threshold=400 的分段到底触发过几次；
  ③ hold_bonus=80 到底改变了多少决策（把 hold 计划的 +80 抹掉重排，看 top1 翻不翻）；
  ④ 花费类 plan（建塔/升级/闪电/卖塔）相对 HOLD 的 rollout 分差（= 花钱的真实摩擦）。

用法：
    PY=D:/anaconda3/envs/pytorch-gpu/python.exe
    $PY -u code/test_match/runnerup_econ_plan_analysis.py --limit 12 \
        --out match_results/runnerup_econ_20261105/plan_analysis.txt
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MATCH = REPO / "match_results"


def quantiles(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    if not xs:
        return {}
    s = sorted(xs)
    n = len(s)
    out = {}
    for q in qs:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        out[q] = s[idx]
    return out


def fmt_q(label, xs, unit=""):
    if not xs:
        return f"  {label}: (空)"
    q = quantiles(xs)
    return (
        f"  {label}: n={len(xs)} mean={statistics.fmean(xs):.1f} "
        + " ".join(f"p{int(k*100)}={v}{unit}" for k, v in q.items())
        + f" max={max(xs)}{unit}"
    )


def plan_class(p):
    """把 plan 名/key 归到经济语义类。"""
    key = p["key"]
    if key == "hold":
        return "HOLD"
    first = p.get("first", "") or ""
    ops = [tok for tok in first.split("|")]
    types = set()
    for op in ops:
        parts = op.strip().split()
        if not parts:
            continue
        types.add(parts[0])
    if "21" in types or p.get("has_lightning_hint"):
        return "闪电"
    if "11" in types and "13" in types:
        return "卖+建"
    if "11" in types:
        return "建塔"
    if "12" in types:
        return "升级"
    if "13" in types:
        return "降级/卖"
    if "22" in types or "23" in types or "24" in types:
        return "其它武器"
    if "31" in types:
        return "升产速"
    if "32" in types:
        return "升蚁"
    return "其它"


def parse_log(path: Path, stats):
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        decisions = defaultdict(list)
        for line in fh:
            if not line.startswith('{"kind":"plan"'):
                continue
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue
            decisions[(p.get("serial"), p.get("round"))].append(p)

    for (_serial, _round), plans in decisions.items():
        if not plans:
            continue
        by_score = sorted(plans, key=lambda p: -p["score"])
        top1 = by_score[0]
        top2 = by_score[1] if len(by_score) > 1 else None

        hold = next((p for p in plans if p["key"] == "hold"), None)
        nonhold = [p for p in plans if p["key"] != "hold"]
        best_nonhold = max(nonhold, key=lambda p: p["score"]) if nonhold else None

        stats["decisions"] += 1
        stats["plans_per_decision"].append(len(plans))
        # ① 等价金币（终局时刻，价值函数真正看到的那个量）
        eq = top1["mean_money_raw"] + top1["mean_tower_value_raw"]
        stats["eq_top1"].append(eq)
        stats["salv_top1"].append(top1["mean_tower_value_raw"])
        stats["cash_top1"].append(top1["mean_money_raw"])
        for p in plans:
            e = p["mean_money_raw"] + p["mean_tower_value_raw"]
            stats["eq_all_plans"].append(e)
            stats["kink_all"] += 1 if e > 400 else 0
            stats["kink_all_n"] += 1
        # 分项占分比
        tot = top1["score_before_heuristic"]
        if tot > 0:
            stats["share_money"].append(top1["mean_money_score"] / tot)
            stats["share_hp"].append(top1["mean_base_hp_score"] / tot)
            stats["share_threat"].append(
                (-top1["mean_worker_threat_score"] - top1["mean_combat_threat_score"]) / tot
            )
            stats["share_tower"].append(top1["mean_tower_value_score"] / tot)

        # ② 谁被选中
        cls = plan_class(top1)
        stats["chosen_class"][cls] += 1
        if cls != "HOLD":
            stats["chosen_nonhold"] += 1
        # ③ hold_bonus 的作用：抹掉 HOLD 的 +80 重排
        if hold is not None:
            hb = hold["heuristic"]
            def score0(p):
                return p["score"] - (hb if p["key"] == "hold" else 0.0)
            alt = max(plans, key=score0)
            if alt["key"] == "hold" and top1["key"] != "hold":
                stats["flip_nonhold_to_hold"] += 1
            elif alt["key"] != "hold" and top1["key"] == "hold":
                stats["flip_hold_to_nonhold"] += 1
            stats["hold_bonus_values"].append(hb)
            if best_nonhold is not None:
                stats["best_nonhold_minus_hold"].append(
                    best_nonhold["score_before_heuristic"] - hold["score_before_heuristic"]
                )
                stats["best_nonhold_minus_hold_net"].append(
                    best_nonhold["score"] - hold["score"]
                )
                stats["hold_eq"].append(hold["mean_money_raw"] + hold["mean_tower_value_raw"])
        # ④ top1/top2 分差（hold_bonus 要能起作用，分差得在 80 量级内）
        if top2 is not None:
            stats["margin_top1_top2"].append(top1["score"] - top2["score"])
            stats["margin_abs"].append(abs(top1["score"] - top2["score"]))
        # ⑤ 每个类的一条"最好 plan 的 rollout 分 − HOLD 的 rollout 分"
        if hold is not None:
            per_cls_best = {}
            for p in plans:
                c = plan_class(p)
                if c == "HOLD":
                    continue
                if c not in per_cls_best or p["score_before_heuristic"] > per_cls_best[c]["score_before_heuristic"]:
                    per_cls_best[c] = p
            for c, p in per_cls_best.items():
                stats["cls_gap"][c].append(p["score_before_heuristic"] - hold["score_before_heuristic"])
                stats["cls_gap_net"][c].append(p["score"] - hold["score"])
                stats["cls_eq"][c].append(p["mean_money_raw"] + p["mean_tower_value_raw"])
                stats["cls_heur"][c].append(p["heuristic"])
        # ⑥ 闪电 plan 存在与得分
        for p in plans:
            if "lightning_" in (p.get("lightning_name") or "") or (p.get("first") or "").startswith("21"):
                stats["lightning_plans"] += 1
                stats["lightning_scores"].append(p["score_before_heuristic"])
                stats["lightning_bonus"].append(p["mean_lightning_bonus_raw"])

        # ⑦ 折点验证：同回合任意两条 plan 的 ΔS(经济分) / Δeq
        if hold is not None:
            hold_eq = hold["mean_money_raw"] + hold["mean_tower_value_raw"]
            hold_s = hold["mean_money_score"] + hold["mean_tower_value_score"]
            for p in nonhold:
                deq = (p["mean_money_raw"] + p["mean_tower_value_raw"]) - hold_eq
                ds = (p["mean_money_score"] + p["mean_tower_value_score"]) - hold_s
                if abs(deq) <= 3.0:
                    continue
                eq2 = p["mean_money_raw"] + p["mean_tower_value_raw"]
                ratio = ds / deq
                stats["slope_all"].append(ratio)
                if max(eq2, hold_eq) < 380:
                    stats["slope_below"].append(ratio)
                if min(eq2, hold_eq) > 430:
                    stats["slope_above"].append(ratio)

        # ⑧ 建塔 gap 随财富（HOLD 的 eq 分桶）
        eq_h = hold["mean_money_raw"] + hold["mean_tower_value_raw"] if hold is not None else None
        if eq_h is not None:
            builds = [
                p for p in nonhold
                if (p.get("first") or "").startswith("11") and "13" not in (p.get("first") or "")
            ]
            if builds:
                b = max(builds, key=lambda p: p["score_before_heuristic"])
                bucket = min(int(eq_h // 200) * 200, 800)
                stats["build_gap_by_eq"][bucket].append(
                    b["score_before_heuristic"] - hold["score_before_heuristic"]
                )
                stats["build_deq_by_eq"][bucket].append(
                    (b["mean_money_raw"] + b["mean_tower_value_raw"]) - eq_h
                )
        # ⑨ rollouts 分配
        stats["plans_per_decision"].append(len(plans))
        stats["rollouts_per_decision"].append(sum(p["rollouts"] for p in plans))
        for p in plans:
            stats["rollouts_by_cls"][plan_class(p)].append(p["rollouts"])


def new_stats():
    return {
        "decisions": 0,
        "chosen_nonhold": 0,
        "flip_nonhold_to_hold": 0,
        "flip_hold_to_nonhold": 0,
        "kink_all": 0,
        "kink_all_n": 0,
        "lightning_plans": 0,
        "chosen_class": Counter(),
        "cls_gap": defaultdict(list),
        "cls_gap_net": defaultdict(list),
        "cls_eq": defaultdict(list),
        "cls_heur": defaultdict(list),
        "plans_per_decision": [],
        "rollouts_per_decision": [],
        "rollouts_by_cls": defaultdict(list),
        "slope_all": [],
        "slope_below": [],
        "slope_above": [],
        "build_gap_by_eq": defaultdict(list),
        "build_deq_by_eq": defaultdict(list),
        "eq_top1": [],
        "cash_top1": [],
        "salv_top1": [],
        "eq_all_plans": [],
        "hold_eq": [],
        "share_money": [],
        "share_hp": [],
        "share_threat": [],
        "share_tower": [],
        "hold_bonus_values": [],
        "best_nonhold_minus_hold": [],
        "best_nonhold_minus_hold_net": [],
        "margin_top1_top2": [],
        "margin_abs": [],
        "lightning_scores": [],
        "lightning_bonus": [],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12, help="取最大的 N 个日志（每个 = 一整局）")
    ap.add_argument("--glob", default="*runnerup*.stderr.log")
    ap.add_argument("--out", default="match_results/runnerup_econ_20261105/plan_analysis.txt")
    args = ap.parse_args()

    logs = sorted(
        [p for p in MATCH.glob(args.glob) if p.stat().st_size > 100_000],
        key=lambda p: -p.stat().st_size,
    )[: args.limit]
    if not logs:
        print("没有可用的 plan dump 日志", file=sys.stderr)
        return 1

    stats = new_stats()
    used = []
    for path in logs:
        before = stats["decisions"]
        parse_log(path, stats)
        n = stats["decisions"] - before
        used.append((path.name, n, path.stat().st_size / 1e6))
        print(f"[log] {path.name}  decisions={n}  {path.stat().st_size/1e6:.1f}MB", flush=True)

    out = []
    w = out.append
    w("=" * 78)
    w("亚军 plan 级 dump 实测（ANTGAME_CPP_BASELINE_DEBUG=plans）")
    w("=" * 78)
    w(f"日志数={len(used)}  决策点={stats['decisions']}  plan 行={stats['kink_all_n']}")
    for name, n, mb in used:
        w(f"  {name:44s} decisions={n:5d} {mb:7.1f}MB")
    w("")
    w("— ① 等价金币（价值函数真正看到的 coins + salvage，取 top1 plan 的终局均值）—")
    w(fmt_q("equivalent_money", stats["eq_top1"]))
    w(fmt_q("  其中 cash", stats["cash_top1"]))
    w(fmt_q("  其中 salvage", stats["salv_top1"]))
    w(fmt_q("HOLD plan 的 equivalent", stats["hold_eq"]))
    kink_pct = 100.0 * stats["kink_all"] / max(stats["kink_all_n"], 1)
    w(f"  全部 plan 行里 equivalent > 400（money_decay 折点）: {stats['kink_all']}/{stats['kink_all_n']} = {kink_pct:.3f}%")
    w("")
    w("— ② 终点分构成（top1 plan，占 score_before_heuristic 的比例）—")
    for key, label in (
        ("share_hp", "base_hp 项"),
        ("share_money", "money 项（含 tower_value）"),
        ("share_tower", "  └ tower_value 部分"),
        ("share_threat", "threat 项（负）"),
    ):
        xs = stats[key]
        if xs:
            w(f"  {label}: mean={100*statistics.fmean(xs):.2f}%  median={100*statistics.median(xs):.2f}%")
    w("")
    w("— ③ hold_bonus=80 改变了多少决策 —")
    w(f"  被选中的类分布: {dict(stats['chosen_class'].most_common())}")
    w(f"  HOLD 被选中: {stats['decisions'] - stats['chosen_nonhold']}/{stats['decisions']}"
      f" = {100.0*(stats['decisions']-stats['chosen_nonhold'])/max(stats['decisions'],1):.2f}%")
    w(f"  抹掉 +80 重排后 top1 翻转: HOLD→非HOLD {stats['flip_hold_to_nonhold']} 次, "
      f"非HOLD→HOLD {stats['flip_nonhold_to_hold']} 次, "
      f"合计 {100.0*(stats['flip_hold_to_nonhold']+stats['flip_nonhold_to_hold'])/max(stats['decisions'],1):.2f}%")
    w(fmt_q("|top1−top2| 分差", stats["margin_abs"]))
    xs = stats["margin_abs"]
    if xs:
        for th in (20, 40, 80, 160, 320):
            c = sum(1 for v in xs if v < th)
            w(f"    |top1−top2| < {th:3d}: {c}/{len(xs)} = {100.0*c/len(xs):.2f}%")
    w("")
    w("— ④ 各类 plan（该类最好的一条）相对 HOLD 的 rollout 分差 —")
    w("   gap_before = plan 的 mean_rollout_score − HOLD 的 mean_rollout_score")
    w("   gap_net    = 加上各自 heuristic 后的分差（>0 表示该类赢）")
    for c in sorted(stats["cls_gap"], key=lambda k: -len(stats["cls_gap"][k])):
        g = stats["cls_gap"][c]
        gn = stats["cls_gap_net"][c]
        heur = stats["cls_heur"][c]
        eqc = stats["cls_eq"][c]
        w(f"  [{c}] n={len(g)}")
        w(f"    gap_before: mean={statistics.fmean(g):+.1f} median={statistics.median(g):+.1f} "
          f"p10={sorted(g)[int(0.1*(len(g)-1))]:+.1f} p90={sorted(g)[int(0.9*(len(g)-1))]:+.1f}")
        w(f"    gap_net:    mean={statistics.fmean(gn):+.1f} median={statistics.median(gn):+.1f} "
          f">0 的比例={100.0*sum(1 for v in gn if v>0)/len(gn):.2f}%")
        w(f"    heuristic(该类): mean={statistics.fmean(heur):+.1f} max={max(heur):+.1f}")
        w(f"    equivalent_money(该类): median={statistics.median(eqc):.0f}")
    w("")
    w("— ⑤ 闪电 plan —")
    w(f"  出现的闪电 plan 行数: {stats['lightning_plans']}")
    w(fmt_q("闪电 plan 的 rollout 分", stats["lightning_scores"]))
    w(fmt_q("闪电 counterfactual bonus", stats["lightning_bonus"]))
    w("")
    w("— ⑥ 折点验证：ΔS(经济分)/Δeq（同回合两条 plan 相减）—")
    for key, label in (
        ("slope_all", "全样本"),
        ("slope_below", "两条 eq 都 <380"),
        ("slope_above", "两条 eq 都 >430"),
    ):
        xs = stats[key]
        if xs:
            w(f"  {label}: n={len(xs)} median={statistics.median(xs):.2f} "
              f"p10={sorted(xs)[int(0.1*(len(xs)-1))]:.2f} p90={sorted(xs)[int(0.9*(len(xs)-1))]:.2f}")
    w("  （价值函数规定 eq<400 斜率 10、eq>400 斜率 8 ⇒ 上面应看到 10.00 / 8.00）")
    w("")
    w("— ⑦ 建塔 gap 随财富（HOLD 的 eq 分桶，建塔 plan − HOLD，未加先验）—")
    for b in sorted(stats["build_gap_by_eq"]):
        g = stats["build_gap_by_eq"][b]
        d = stats["build_deq_by_eq"][b]
        w(f"  eq {b:4d}-{b+199:4d}: n={len(g):5d} gap median={statistics.median(g):+7.1f} "
          f"mean={statistics.fmean(g):+7.1f}  Δeq median={statistics.median(d):+6.1f}")
    w("")
    w("— ⑧ rollouts 分配（hold_bonus 也进 UCB 均值 ⇒ 会挤占采样预算）—")
    w(fmt_q("每决策 plan 数", stats["plans_per_decision"]))
    w(fmt_q("每决策总 rollouts", stats["rollouts_per_decision"]))
    for c in sorted(stats["rollouts_by_cls"], key=lambda k: -len(stats["rollouts_by_cls"][k])):
        v = sorted(stats["rollouts_by_cls"][c])
        w(f"  [{c}] n={len(v)} rollouts median={v[len(v)//2]} p10={v[int(0.1*(len(v)-1))]} "
          f"p90={v[int(0.9*(len(v)-1))]} max={v[-1]}")
    w("")
    text = "\n".join(out) + "\n"
    print(text)
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"[wrote] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
