"""阶段1（unified 候选生成）在**能放闪电的回合**到底给了哪些候选？—— dump 分析器（2026-11-07）。

回答用户的问题：**"闪电传不到"是不是阶段1 的锅（跟稀疏树无关）？**

用法（先用 `AZAI_SPARSE_UCB_DUMP_CANDS=all` + `AZAI_SPARSE_UCB_DUMP_TREES=0` + `AZAI_SPARSE_UCB_DUMP_CD0=1`
跑出"候选清单"形态的 dump，然后）：

    python code/test_match/analyze_sparse_ucb_cand_light.py --dump <dump 目录或文件> --json out.json

统计口径（每个 `can_light=true` 的决策）：
  · `n_cand` = 该决策的候选总数（unified 的 K）；
  · **单独闪电** = `len(bundle)==1` 且该 op 是闪电（`op_type == USE_LIGHTNING_STORM`）；
    ⚠️ 注意有两套编号：**op_type 21 = 闪电**，而**类 17 = 闪电**（dump 的 `classes` 是 op_type）。
  · **含闪电的动作组** = `len(bundle)>1` 且其中含闪电 op；
  · **不含闪电** = 其余；
  · 另外报：分数最高的那个候选属于哪一类、最好那个"单独闪电"候选在全 48 个里排第几。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

LIGHT_OP = 21          # USE_LIGHTNING_STORM（op_type 轴）
BUILD_OP = 11
DOWN_OP = 13
UPGRADE_OP = 12


def kind_of(bundle: list) -> str:
    ops = [int(x[0]) for x in (bundle or [])]
    has_light = LIGHT_OP in ops
    if not ops:
        return "hold"
    if has_light:
        return "light_single" if len(ops) == 1 else "light_bundle"
    return "no_light"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]

    decisions = []
    n_dec = n_light = 0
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
            cands = []
            for c in (d.get("cands") or []):
                cands.append({"kind": kind_of(c.get("bundle") or []),
                              "score": c.get("score"),
                              "bundle": c.get("bundle") or [],
                              "chosen": bool(c.get("chosen"))})
            if not cands:
                continue
            decisions.append({"file": f.name, "round": d.get("round"),
                              "player": d.get("player"),
                              "coins": (rs.get("coins") or [None, None]),
                              "cands": cands})

    print(f"[dump] {len(files)} 文件 / {n_dec} 个决策；can_light=true {n_light} 个；"
          f"带候选清单的 {len(decisions)} 个")
    if not decisions:
        return 0

    # ── ① 每决策的候选构成 ────────────────────────────────────────────────
    n_single = [sum(1 for c in d["cands"] if c["kind"] == "light_single") for d in decisions]
    n_bundle = [sum(1 for c in d["cands"] if c["kind"] == "light_bundle") for d in decisions]
    n_nolight = [sum(1 for c in d["cands"] if c["kind"] == "no_light") for d in decisions]
    n_hold = [sum(1 for c in d["cands"] if c["kind"] == "hold") for d in decisions]
    n_cand = [len(d["cands"]) for d in decisions]
    print(f"\n[1] 每决策候选数：中位 {st.median(n_cand):.0f}（min {min(n_cand)}, max {max(n_cand)}）")
    for nm, arr in (("单独闪电", n_single), ("含闪电动作组(>1 op)", n_bundle),
                    ("不含闪电", n_nolight), ("HOLD", n_hold)):
        zero = sum(1 for x in arr if x == 0)
        print(f"  {nm:<18} 每决策均值 {st.mean(arr):5.2f}  中位 {st.median(arr):4.0f}  "
              f"为 0 的决策 {zero}/{len(arr)}（{100.0*zero/len(arr):.0f}%）  合计 {sum(arr)}")

    # ── ② 分数对比（同一决策内；跨决策直接比分数没意义，故按决策做差）──────
    print("\n[2] 分数（同一决策内比较；不同决策之间分数不可比）")
    rows = []
    for d in decisions:
        by = {k: [c["score"] for c in d["cands"] if c["kind"] == k and c["score"] is not None]
              for k in ("light_single", "light_bundle", "no_light")}
        best = {k: (max(v) if v else None) for k, v in by.items()}
        allsc = [c["score"] for c in d["cands"] if c["score"] is not None]
        top = max(allsc) if allsc else None
        # 最好的"单独闪电"在全候选里的名次（1=最高）
        rank_single = None
        if by["light_single"]:
            s = max(by["light_single"])
            rank_single = 1 + sum(1 for x in allsc if x > s + 1e-12)
        top_kind = None
        if top is not None:
            for c in d["cands"]:
                if c["score"] is not None and abs(c["score"] - top) < 1e-12:
                    top_kind = c["kind"]
                    break
        chosen = next((c for c in d["cands"] if c["chosen"]), None)
        rows.append(dict(round=d["round"], player=d["player"], n=len(d["cands"]),
                         best_single=best["light_single"], best_bundle=best["light_bundle"],
                         best_nolight=best["no_light"], top_kind=top_kind,
                         rank_single=rank_single,
                         chosen_kind=(chosen or {}).get("kind"),
                         chosen_score=(chosen or {}).get("score")))
    ck = Counter(r["top_kind"] for r in rows if r["top_kind"])
    print(f"  分数最高的候选属于：{dict(ck)}")
    ck2 = Counter(r["chosen_kind"] for r in rows if r["chosen_kind"])
    print(f"  实际被选中的候选属于：{dict(ck2)}")
    rk = [r["rank_single"] for r in rows if r["rank_single"]]
    if rk:
        print(f"  最好的'单独闪电'候选名次：中位 {st.median(rk):.0f}，第 1 名 "
              f"{sum(1 for x in rk if x == 1)}/{len(rk)}，前 3 名 {sum(1 for x in rk if x <= 3)}/{len(rk)}")
    for k, lab in (("best_single", "单独闪电"), ("best_bundle", "含闪电组"),
                   ("best_nolight", "不含闪电")):
        v = [r[k] for r in rows if r[k] is not None]
        if v:
            print(f"  该组最好分的均值（{lab}）：{st.mean(v):+.4f}（n={len(v)}）")
    # 配对差：同一决策里 best_single − best_nolight / best_single − best_bundle
    d1 = [r["best_single"] - r["best_nolight"] for r in rows
          if r["best_single"] is not None and r["best_nolight"] is not None]
    d2 = [r["best_single"] - r["best_bundle"] for r in rows
          if r["best_single"] is not None and r["best_bundle"] is not None]
    if d1:
        print(f"  Δ(最好单独闪电 − 最好不含闪电) 均值 {st.mean(d1):+.4f}"
              f"（{sum(1 for x in d1 if x > 0)}/{len(d1)} 为正）")
    if d2:
        print(f"  Δ(最好单独闪电 − 最好含闪电组) 均值 {st.mean(d2):+.4f}"
              f"（{sum(1 for x in d2 if x > 0)}/{len(d2)} 为正）")

    # ── ③ 结论式判据 ─────────────────────────────────────────────────────
    no_single = sum(1 for x in n_single if x == 0)
    print(f"\n[3] 判据：**{len(decisions) - no_single}/{len(decisions)}** 个'能放闪电'的决策里，"
          f"阶段1 **产出了**至少一个'单独闪电'候选；"
          f"{no_single} 个完全没有（{100.0*no_single/len(decisions):.0f}%）")
    print(f"    含闪电（单独或动作组）的候选：{len(decisions) - sum(1 for d in decisions if not any(c['kind'].startswith('light') for c in d['cands']))}"
          f"/{len(decisions)} 个决策里至少有一个")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({"n_dec": n_dec, "n_light": n_light, "rows": rows,
                                  "n_single": n_single, "n_bundle": n_bundle,
                                  "n_nolight": n_nolight, "files": [f.name for f in files]},
                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
