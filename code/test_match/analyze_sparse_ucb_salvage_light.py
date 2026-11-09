"""值网认不认"拆塔凑够 90 → 放闪电"这条路？（2026-11-08）

问题：在 **`cd==0` 但 `coins < 90`**（能量好了但钱不够）的决策点，per-decision 树的候选里会有
"拆塔回收金币"（`op_type 13`）的候选；它的子树里可能凑够 90 币、长出"放闪电"（`op_type 21`）的分支。
**值网给这些"闪电分支"的叶子评分，比同子树的其它分支、以及非拆塔动作的叶子更高还是更低？**

数据：`AZAI_SPARSE_UCB_DUMP_NEEDY=1`（只落"cd==0 ∧ coins<90"的决策）+ `TREES=1`（完整树，带 `leaf_v`）。
产物：`training_history/logs/_salvage_dump/*.jsonl`。树是 **per-decision** 形态：
根 = 决策点（id 0），根子 = 各候选（`cls` = 候选下标、`op` = 该候选的整个 bundle）。

三组叶子：
  · **A** = 拆塔候选（bundle 含 `op_type 13`）的子树里、**路径上出现过 `op_type 21`** 的叶子；
  · **B** = 拆塔候选的子树里、路径上**没有**闪电的叶子；
  · **C** = 非拆塔候选的所有叶子。
比较 A vs B（同子树）与 A vs C（跨动作类型），跨局面用**决策内配对**（分数只在同一决策内可比）。

用法：
    python code/test_match/analyze_sparse_ucb_salvage_light.py \
        --dump training_history/logs/_salvage_dump --json training_history/logs/_salvage_stats.json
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

LIGHT_OP = 21       # USE_LIGHTNING_STORM
DOWN_OP = 13        # DOWNGRADE_TOWER


def analyze_decision(d: dict) -> dict | None:
    cands = d.get("cands") or []
    tree = None
    for c in cands:
        if c.get("tree"):
            tree = c["tree"]
            break
    if not tree:
        return None
    nodes = {int(n["id"]): n for n in (tree.get("nodes") or [])}
    in_edge = {}
    for e in (tree.get("edges") or []):
        ch = e.get("child")
        if ch is not None:
            in_edge[int(ch)] = e

    A, B, C = [], [], []
    n_down = 0
    down_cls = set()
    n_light_edge_under_down = 0   # 拆塔候选子树里"有闪电边"的决策内计数

    def ops_of(e):
        return [int(x[0]) for x in (e.get("op") or [])]

    # 先统计候选类型
    cand_edges = {}
    for e in (tree.get("edges") or []):
        if int(e.get("parent", -1)) == 0:
            cand_edges[int(e["cls"])] = e
            if DOWN_OP in ops_of(e):
                down_cls.add(int(e["cls"]))
    n_down = len(down_cls)

    light_seen_under_down = False
    for nid, n in nodes.items():
        lv = n.get("leaf_v")
        if lv is None or nid == 0:
            continue
        # 向上走到根，收集路径上的边
        path = []
        cur = nid
        guard = 0
        while cur in in_edge and guard < 64:
            e = in_edge[cur]
            path.append(e)
            cur = int(e["parent"])
            guard += 1
        if cur != 0 or not path:
            continue
        cand_edge = path[-1]            # 根 → 候选
        sub = path[:-1]                 # 严格在候选之下
        cand_ops = ops_of(cand_edge)
        is_down = DOWN_OP in cand_ops
        light_in_sub = any(LIGHT_OP in ops_of(e) for e in sub)
        light_in_cand = LIGHT_OP in cand_ops
        if is_down and light_in_sub:
            A.append(float(lv))
            light_seen_under_down = True
        elif is_down:
            B.append(float(lv))
        else:
            C.append(float(lv))
        if light_in_cand:
            # 候选自己就是"放闪电"（或含闪电的 bundle）：单独标记，不算 A/B
            pass
    if light_seen_under_down:
        n_light_edge_under_down = 1
    return dict(A=A, B=B, C=C, n_down=n_down,
                coins=[int(x) for x in ((d.get("root_state") or {}).get("coins") or [0, 0])],
                cd=[int(x) for x in ((d.get("root_state") or {}).get("cd_light") or [0, 0])],
                player=int(d.get("player", -1)), round=int(d.get("round", -1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]

    decs, n_lines = [], 0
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
            n_lines += 1
            r = analyze_decision(d)
            if r:
                decs.append(r)

    print(f"[dump] {len(files)} 文件 / {n_lines} 个决策（needy 过滤后）；带完整树的 {len(decs)} 个")
    if not decs:
        return 0
    with_down = [d for d in decs if d["n_down"] > 0]
    with_A = [d for d in decs if d["A"]]
    print(f"  含拆塔候选的决策：{len(with_down)}/{len(decs)} "
          f"({100.0*len(with_down)/len(decs):.1f}%)")
    print(f"  **拆塔候选子树里真的长出'放闪电'分支的决策：{len(with_A)}/{len(decs)} "
          f"({100.0*len(with_A)/len(decs):.1f}%)**")

    def stats(v):
        if not v:
            return "—"
        return (f"n={len(v):>5}  均值 {st.mean(v):+.4f}  中位 {st.median(v):+.4f}  "
                f"sd {st.pstdev(v):.4f}  [{min(v):+.3f}, {max(v):+.3f}]")

    A = [x for d in decs for x in d["A"]]
    B = [x for d in decs for x in d["B"]]
    C = [x for d in decs for x in d["C"]]
    print("\n===== 三组叶子的 leaf_v（V 网评分，越大越看好）=====")
    print(f"  A 拆塔候选 + 路径有闪电 : {stats(A)}")
    print(f"  B 拆塔候选、路径无闪电   : {stats(B)}")
    print(f"  C 非拆塔候选的所有叶子   : {stats(C)}")
    if A and B:
        d1 = st.mean(A) - st.mean(B)
        print(f"\n  Δ(mean A − mean B) = {d1:+.4f} ⇒ 闪电分支比'同子树的非闪电分支'"
              f"{'更**高**' if d1 > 0 else '更**低**'}")
    if A and C:
        d2 = st.mean(A) - st.mean(C)
        print(f"  Δ(mean A − mean C) = {d2:+.4f} ⇒ 闪电分支比'非拆塔动作'的叶子"
              f"{'更**高**' if d2 > 0 else '更**低**'}")

    def paired(xs, ys, name):
        diffs = [st.mean(d[xs]) - st.mean(d[ys]) for d in decs if d[xs] and d[ys]]
        if not diffs:
            print(f"  [{name}] 无可配对决策（A 组为空）")
            return
        m = st.mean(diffs)
        se = (st.pstdev(diffs) / len(diffs) ** 0.5) if len(diffs) > 1 else float("nan")
        pos = sum(1 for x in diffs if x > 0)
        print(f"  [{name}] n={len(diffs)} 个决策  决策内均值差 {m:+.4f} ± {se:.4f}(se)  "
              f"{pos}/{len(diffs)} 为正")

    print("\n===== 决策内配对（同一决策里比；跨局面分数不可比）=====")
    paired("A", "B", "A(拆塔+闪电) − B(拆塔无闪电)")
    paired("A", "C", "A(拆塔+闪电) − C(非拆塔)")
    paired("B", "C", "B(拆塔无闪电) − C(非拆塔)")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({
            "n_decisions": len(decs), "n_with_down": len(with_down),
            "n_with_light_under_down": len(with_A),
            "meanA": (st.mean(A) if A else None), "meanB": (st.mean(B) if B else None),
            "meanC": (st.mean(C) if C else None),
            "nA": len(A), "nB": len(B), "nC": len(C), "A": A, "B": B, "C": C,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
