"""把"拆塔攒钱→放闪电"这条链在**树里**看清楚（三个问题，2026-11-08）。

用 per-decision v3 的完整树 dump（每个叶子带 state 摘要 + `leaf_v` + 树结构）。
dump 结构：`cands[i]["tree"]` 是**决策级**树，根的子节点 = **各候选 bundle**（`op` 里就是该候选的动作）。

Q1 **能放（cd==0 ∧ coins≥90）时放闪电的比例**：argmax 落在"含 op 21 的候选"上的比例。
Q2 **needy（cd==0 ∧ coins<90）时各类候选子树里"闪电"出现频率**：
   按候选 bundle 类型分组（拆塔/降级 13、建塔 11、升级 12、HOLD 空、其它），
   统计每个候选**子树里** op 21 边的数量（有≥1 的比例、均值）。
Q3 **路径上有闪电的叶子 `leaf_v` 是不是更高**：决策内配对（同一决策里 有闪电路径 vs 无），
   同时给出叶子处的敌方蚁数 / 我方基地血（杀蚁是否显形、值网认不认）。

用法：
    python code/test_match/analyze_lightning_chain.py --dumps <a> <b> [<c>] --names "uniform" "prob" "KILL0.01"
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12


def _summ(x):
    if not x:
        return None
    ants = x.get("ants")
    hp = x.get("hp") or x.get("base_hp")
    if ants is None or hp is None:
        return None
    return ants, hp


def load(dump: Path):
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
    out = []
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
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            out.append(dict(
                cd=int((rs.get("cd_light") or [0, 0])[p]),
                coins=int((rs.get("coins") or [0, 0])[p]),
                player=p, tree=ch["tree"], chosen=int(d.get("chosen_index", -1)),
                bundle=[int(x[0]) for x in (ch.get("bundle") or [])],
            ))
    return out


def q1(decs, label):
    can = [d for d in decs if d["cd"] == 0 and d["coins"] >= 90]
    if not can:
        return (0, 0)
    fired = sum(1 for d in can if LIGHT in d["bundle"])
    print(f"  [{label}] 能放决策 {len(can)} 个 → argmax 选闪电 **{fired}/{len(can)} = "
          f"{100.0*fired/len(can):.1f}%**")
    return len(can), fired


def q2(decs, label):
    buckets = {"拆塔/降级": [], "建塔": [], "升级": [], "HOLD": [], "其它": []}
    for d in decs:
        if d["cd"] != 0 or d["coins"] >= 90:
            continue          # 只看 needy
        t = d["tree"]
        kids = {}
        for e in (t.get("edges") or []):
            kids.setdefault(int(e["parent"]), []).append(e)
        root_kids = kids.get(0, [])
        for e in root_kids:
            ops = [int(x[0]) for x in (e.get("op") or [])]
            if DOWN in ops:
                k = "拆塔/降级"
            elif BUILD in ops:
                k = "建塔"
            elif UPGRADE in ops:
                k = "升级"
            elif not ops:
                k = "HOLD"
            else:
                k = "其它"
            # 子树里 op21 边的数量
            n_light = 0
            stack = [int(e["child"])] if e.get("child") is not None else []
            guard = 0
            while stack and guard < 4000:
                cur = stack.pop()
                guard += 1
                for ce in kids.get(cur, []):
                    if LIGHT in [int(y[0]) for y in (ce.get("op") or [])]:
                        n_light += 1
                    if ce.get("child") is not None:
                        stack.append(int(ce["child"]))
            buckets[k].append(n_light)
    print(f"  [{label}] needy 决策 {sum(1 for d in decs if d['cd'] == 0 and d['coins'] < 90)} 个；"
          f"各类候选子树里**闪电边**：")
    print(f"    {'候选类型':<12}{'候选数':>7}{'有闪电的比例':>13}{'闪电边均值':>11}{'中位':>6}")
    for k, xs in buckets.items():
        if not xs:
            continue
        print(f"    {k:<12}{len(xs):>7}{100.0*sum(1 for x in xs if x > 0)/len(xs):>12.1f}%"
              f"{S.mean(xs):>11.3f}{S.median(xs):>6.1f}")
    return buckets


def q3(decs, label):
    diffs, ea, hp, dl = [], [], [], []
    n_dec = 0
    for d in decs:
        t = d["tree"]
        p = d["player"]
        q = 1 - p
        kids = {}
        for e in (t.get("edges") or []):
            kids.setdefault(int(e["parent"]), []).append(e)
        in_edge = {}
        for e in (t.get("edges") or []):
            if e.get("child") is not None:
                in_edge[int(e["child"])] = e
        # ends 权重
        nodes = {int(n["id"]): n for n in (t.get("nodes") or [])}
        ends = {}
        for nid, nd in nodes.items():
            cn = sum(int(x.get("n") or 0) for x in kids.get(nid, []))
            ends[nid] = int(nd.get("n") or 0) - cn
        yes, no = [], []      # (light?, leaf_v, enemy ants, our hp)
        for lf in (t.get("leaves") or []):
            if lf.get("leaf_v") is None:
                continue
            cur, path, g = int(lf["node"]), [], 0
            while cur in in_edge and g < 64:
                e = in_edge[cur]
                path.append(e)
                cur = int(e["parent"])
                g += 1
            if cur != 0 or not path:
                continue
            has_light = any(LIGHT in [int(y[0]) for y in (e.get("op") or [])] for e in path)
            ws = ends.get(int(lf["node"]), 0)
            if ws <= 0:
                continue
            info = _summ(lf.get("info") or {})
            rec = (float(lf["leaf_v"]), ws,
                   (info[0][q] if info else None), (info[1][p] if info else None))
            (yes if has_light else no).append(rec)
        if not yes or not no:
            continue
        n_dec += 1

        def wmean(rs, i):
            rs2 = [r for r in rs if r[i] is not None]
            tot = sum(r[1] for r in rs2) or 1
            return sum(r[i] * r[1] for r in rs2) / tot

        diffs.append(wmean(yes, 0) - wmean(no, 0))
        ea.append((wmean(yes, 2), wmean(no, 2)))
        hp.append((wmean(yes, 3), wmean(no, 3)))
        dl.append((len(yes), len(no)))
    if not diffs:
        print(f"  [{label}] 无可用样本")
        return
    print(f"  [{label}] 含闪电路径 vs 不含的叶子（**决策内配对**，{n_dec} 个决策有两侧样本）：")
    print(f"    leaf_v 差（有闪电 − 无）：均值 **{S.mean(diffs):+.4f}**、中位 {S.median(diffs):+.4f}、"
          f"为正的决策占 {100.0*sum(1 for x in diffs if x > 0)/len(diffs):.1f}%")
    de = [a - b for a, b in ea if a is not None and b is not None]
    dh = [a - b for a, b in hp if a is not None and b is not None]
    if de:
        print(f"    叶子处**敌方蚁**差（有−无）：{S.mean(de):+.3f}（负 = 闪电路径敌方蚁更少）")
    if dh:
        print(f"    叶子处**我方基地血**差：{S.mean(dh):+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    a = ap.parse_args()
    names = a.names or [Path(x).parent.name + "/" + Path(x).name for x in a.dumps]
    sets = []
    for nm, p in zip(names, a.dumps):
        q = Path(p)
        q = q if q.is_absolute() else (REPO / q)
        sets.append((nm, load(q)))

    print("===== Q1 能放时放闪电的比例 =====")
    for nm, d in sets:
        q1(d, nm)

    print("\n===== Q2 needy 时各类候选子树里'闪电'出现频率 =====")
    for nm, d in sets:
        q2(d, nm)

    print("\n===== Q3 路径带闪电的叶子 leaf_v 是否更高（决策内配对）=====")
    for nm, d in sets:
        q3(d, nm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
