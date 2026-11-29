"""从 `sparse_ucb` dump 里统计"闪电决策"（`root_state.can_light=true`）的树内行为（2026-11-07）。

回答两件事（阶梯 A/B 的辅助判据）：
  ① **树内**：在 HOLD 候选那棵树（根 = 原局面）上，`Q(闪电 17)` 相对 `Q(建塔 0) / Q(降级 16) / Q(HOLD 23)`
     排第几、平均差多少 —— 这是 PUCT 自己累积出来的动作价值；
  ② **最终决策**：这些决策里，被选中的候选**含闪电**的比例（以及"选中候选恰好是闪电候选"的比例），
     与 `Q(17)` 排名对照 ⇒ 看"树里知道闪电好"能不能传到"真的放出去"。

用法：
    python code/test_match/analyze_sparse_ucb_dump_light.py \
        --dump match_results/sparse_ucb_vs_unified_ab_20261107/dump \
        --json match_results/sparse_ucb_vs_unified_ab_20261107/dump_light.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

LIGHT, BUILD, DOWN, HOLD = 17, 0, 16, 23      # 类轴（root_children 的 cls）
LIGHT_OP, BUILD_OP = 21, 11                   # op_type 轴（bundle/classes 里的数）
# ⚠️ 两套编号别混：类 17 = 闪电（动作池），op_type 21 = USE_LIGHTNING_STORM；
#    类 21 = 升产速，它的 op_type 是 31 —— 所以"选中里有没有闪电"必须查 op_type 21。


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="dump 目录或单个 .jsonl")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]

    n_dec = n_light = n_has17 = 0
    rows = []
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            n_dec += 1
            rs = d.get("root_state") or {}
            if not rs.get("can_light"):
                continue
            n_light += 1
            cands = d.get("cands") or []
            hold_tree = None
            for c in cands:
                if not c.get("bundle"):
                    hold_tree = c
            if hold_tree is None:
                continue
            q = {x["cls"]: x for x in (hold_tree.get("root_children") or [])}
            if LIGHT not in q:
                continue
            n_has17 += 1
            chosen = next((c for c in cands if c.get("chosen")), None)
            chosen_classes = set((chosen or {}).get("classes") or [])
            qs = {k: q[k]["q"] for k in q if k in (LIGHT, BUILD, DOWN, HOLD) and q[k]["n"] > 0}
            if LIGHT in qs:
                order = sorted(qs, key=lambda k: -qs[k])
                rank = order.index(LIGHT) + 1
            else:
                rank = None
            rows.append({
                "file": f.name, "round": d.get("round"), "player": d.get("player"),
                "coins": (rs.get("coins") or [None, None]),
                "q_light": (q[LIGHT]["q"] if LIGHT in q else None),
                "n_light": (q[LIGHT]["n"] if LIGHT in q else None),
                "q_build": (q[BUILD]["q"] if BUILD in q else None),
                "n_build": (q[BUILD]["n"] if BUILD in q else None),
                "q_down": (q[DOWN]["q"] if DOWN in q else None),
                "q_hold": (q[HOLD]["q"] if HOLD in q else None),
                "rank_light": rank, "n_ranked": len(qs),
                "chosen_classes": sorted(chosen_classes),
                "chosen_is_light": bool(LIGHT_OP in chosen_classes),
                "chosen_is_build": bool(BUILD_OP in chosen_classes),
                "chosen_score": (chosen or {}).get("score"),
                "hold_tree_score": hold_tree.get("score"),
            })

    print(f"[dump] {len(files)} 文件 / {n_dec} 个决策；can_light=true {n_light} 个；"
          f"其中 HOLD 树里有类 17 的 {n_has17} 个")
    if not rows:
        return 0
    dl = [r["q_light"] - r["q_build"] for r in rows
          if r["q_light"] is not None and r["q_build"] is not None]
    dh = [r["q_light"] - r["q_hold"] for r in rows
          if r["q_light"] is not None and r["q_hold"] is not None]
    dd = [r["q_light"] - r["q_down"] for r in rows
          if r["q_light"] is not None and r["q_down"] is not None]
    ranks = [r["rank_light"] for r in rows if r["rank_light"]]
    print(f"  Q(闪电) 均值 {st.mean([r['q_light'] for r in rows if r['q_light'] is not None]):+.4f}")
    if dl:
        print(f"  Q(闪)−Q(建) 均值 {st.mean(dl):+.4f}（{sum(1 for x in dl if x > 0)}/{len(dl)} 为正）")
    if dd:
        print(f"  Q(闪)−Q(降) 均值 {st.mean(dd):+.4f}（{sum(1 for x in dd if x > 0)}/{len(dd)} 为正）")
    if dh:
        print(f"  Q(闪)−Q(持) 均值 {st.mean(dh):+.4f}（{sum(1 for x in dh if x > 0)}/{len(dh)} 为正）")
    if ranks:
        print(f"  闪电在 {{闪,建,降,持}} 里的 Q 名次：均值 {st.mean(ranks):.2f}；"
              f"排第 1 的 {sum(1 for x in ranks if x == 1)}/{len(ranks)}")
    n_sel = sum(1 for r in rows if r["chosen_is_light"])
    print(f"  **最终选中含闪电(op_type {LIGHT_OP})** {n_sel}/{len(rows)} = "
          f"{100.0*n_sel/len(rows):.1f}%")
    # 树内 Q(闪) 排第 1 的那些决策里，最终真的放了闪电吗？
    top = [r for r in rows if r["rank_light"] == 1]
    if top:
        hit = sum(1 for r in top if r["chosen_is_light"])
        print(f"  细分：Q(闪) 排第 1 的 {len(top)} 个决策里，选中含闪电 {hit}"
              f"（{100.0*hit/len(top):.1f}%）；选中含建塔 "
              f"{sum(1 for r in top if r['chosen_is_build'])}")
    n_bld = sum(1 for r in rows if r["chosen_is_build"])
    print(f"  最终选中含建塔(op_type {BUILD_OP}) {n_bld}/{len(rows)} = "
          f"{100.0*n_bld/len(rows):.1f}%")
    print(f"  （选中候选的种类分布：", end="")
    from collections import Counter
    c = Counter(tuple(r["chosen_classes"]) for r in rows)
    print("; ".join(f"{k}:{v}" for k, v in c.most_common(5)) + "）")
    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({"n_dec": n_dec, "n_light": n_light, "n_has17": n_has17,
                                  "rows": rows, "files": [f.name for f in files]},
                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
