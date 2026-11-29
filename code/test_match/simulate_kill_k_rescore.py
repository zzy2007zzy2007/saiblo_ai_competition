"""离线 re-score：**K_KILL 能不能让闪电压过建塔 / 让拆塔翻过建塔-HOLD**（2026-11-08）。

用**已 dump 的完整树**（每节点 `s` + 每叶子 `info`），离线给叶子加 `K_KILL × 击杀数`，
自底向上重算候选 `Q'`，再看 argmax 有没有翻。**比候选 Q，不比叶子组**（§8 的教训）。

### 击杀数的近似口径（dump 里没有 ant_id/age，只能近似）
`击杀 ≈ 消失 − 抵达`，其中
* `消失 = max(0, 敌方蚁数(parent) − 敌方蚁数(child))`（**低估**：同一步里孵化的新蚁会抵消掉一部分）；
* `抵达 = max(0, 我方基地血(parent) − 我方基地血(child))`；
* **老死忽略**（工蚁 age≥65，在 16 回合里占比很小；用户已同意此近似）。

两段累计：
* **树内**：沿 根→候选→…→叶子 的每条边逐步累加；
* **尾巴**：叶子节点自己的 `s`（推进前）→ 叶子 `info`（推进到 horizon 后）这一大段近似累加。
⚠️ 这是**低估**的口径（孵化 + 老死都没算进去），所以"翻了"的结论是保守的；"没翻"也可能是被低估导致的。

### 两类决策
* **能放就放**（`cd==0 ∧ coins≥90`）：比较 best **闪电候选**（bundle 含 op 21）vs best **建塔候选**（含 11、不含 13/21）；
* **拆塔攒钱**（`cd==0 ∧ coins<90`）：比较 best **拆塔候选**（含 13）vs best **建塔/HOLD 候选**（不含 13）。

用法：
    python code/test_match/simulate_kill_k_rescore.py \
        --dump match_results/leaf_ant_k_only_vs_incumbent_ab_20261107/g1_kant005/dump_b
"""
from __future__ import annotations

import argparse
import json
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOWN, LIGHT, BUILD = 13, 21, 11
KS = (0.01, 0.03, 0.05)


def _pick(d, *ks):
    for k in ks:
        if k in d:
            return d[k]
    return None


def _summ(x):
    if not x:
        return None
    ants = _pick(x, "ants")
    hp = _pick(x, "hp", "base_hp")
    if ants is None or hp is None:
        return None
    return dict(ants=ants, hp=hp)


def decision_info(d):
    """→ dict(kind, cands{cls: dict(q, ops, kills)})，kills = 每个候选按 ends 加权的平均击杀数。"""
    rs = d.get("root_state") or {}
    p = int(d.get("player", -1))
    if p not in (0, 1):
        return None
    cd = _pick(rs, "cd_light") or [0, 0]
    coins = _pick(rs, "coins") or [0, 0]
    if int(cd[p]) != 0:
        return None
    kind = "can_light" if int(coins[p]) >= 90 else "needy"
    tree = None
    for c in (d.get("cands") or []):
        if c.get("tree"):
            tree = c["tree"]
            break
    if not tree:
        return None
    nodes = {int(n["id"]): n for n in (tree.get("nodes") or [])}
    s_of = {nid: _summ(nd.get("s")) for nid, nd in nodes.items()}
    kids = {}
    for e in (tree.get("edges") or []):
        kids.setdefault(int(e["parent"]), []).append(e)
    in_edge = {}
    for e in (tree.get("edges") or []):
        if e.get("child") is not None:
            in_edge[int(e["child"])] = e
    leaf_info = {}
    for lf in (tree.get("leaves") or []):
        inf = _summ(lf.get("info") or {})
        if lf.get("leaf_v") is None or inf is None:
            continue
        leaf_info[int(lf["node"])] = (float(lf["leaf_v"]), inf)

    q = 1 - p

    def kills_step(a, b):
        if a is None or b is None:
            return 0.0
        d_en = max(0, int(a["ants"][q]) - int(b["ants"][q]))
        arr = max(0, int(a["hp"][p]) - int(b["hp"][p]))
        return float(max(0, d_en - arr))

    # 每个叶子的：路径击杀（树内）+ 尾巴击杀 + leaf_v
    per_leaf = {}
    for nid, (lv, inf) in leaf_info.items():
        cur, path, g = nid, [], 0
        while cur in in_edge and g < 64:
            e = in_edge[cur]
            path.append(e)
            cur = int(e["parent"])
            g += 1
        if cur != 0 or not path:
            continue
        k_tree = 0.0
        for e in path:
            k_tree += kills_step(s_of.get(int(e["parent"])), s_of.get(int(e["child"])))
        k_tail = kills_step(s_of.get(nid), inf)
        per_leaf[nid] = dict(cls=int(path[-1]["cls"]), kills=k_tree + k_tail, lv=lv)

    # ends 权重（每个节点"迭代在此结束"次数）
    ends = {}
    for nid, nd in nodes.items():
        cn = sum(int(e.get("n") or 0) for e in kids.get(nid, []))
        ends[nid] = int(nd.get("n") or 0) - cn

    cands = {}
    for e in kids.get(0, []):
        cls = int(e["cls"])
        n = int(e.get("n") or 0)
        if n <= 0:
            continue
        # 该候选子树的叶子（按 ends 权重加权）
        tot = 0.0
        ksum, lsum = 0.0, 0.0
        for nid, rec in per_leaf.items():
            if rec["cls"] != cls:
                continue
            w = ends.get(nid, 0)
            if w <= 0:
                continue
            tot += w
            ksum += w * rec["kills"]
            lsum += w * rec["lv"]
        if tot <= 0:
            continue
        cands[cls] = dict(q=float(e.get("w") or 0) / n,
                          ops=[int(x[0]) for x in (e.get("op") or [])],
                          kills=ksum / tot, lv=lsum / tot)
    return dict(kind=kind, player=p, cands=cands)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]

    decs = []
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
            r = decision_info(d)
            if r and r["cands"]:
                decs.append(r)
    n_can = sum(1 for d in decs if d["kind"] == "can_light")
    n_need = sum(1 for d in decs if d["kind"] == "needy")
    print(f"[dump] {len(files)} 文件 / 可分析决策 {len(decs)}（能放闪电 {n_can}、needy {n_need}）")

    def best(cands, pred):
        xs = [(c, v) for c, v in cands.items() if pred(v["ops"])]
        return max(xs, key=lambda kv: kv[1]["q"]) if xs else None

    print("\n===== ① 能放就放：闪电候选 vs 建塔候选（Q' 谁高）=====")
    print(f"{'K_KILL':>7}{'n':>7}{'闪电原本就赢':>13}{'闪烁翻盘':>10}{'闪电Q与建塔Q中位差':>20}")
    rows_can = [d for d in decs if d["kind"] == "can_light"]
    for K in (0.0,) + KS:
        n = win = flip = 0
        diffs = []
        for d in rows_can:
            bl = best(d["cands"], lambda o: LIGHT in o)
            bb = best(d["cands"], lambda o: BUILD in o and DOWN not in o and LIGHT not in o)
            if not bl or not bb:
                continue
            n += 1
            ql = bl[1]["q"] + K * bl[1]["kills"]
            qb = bb[1]["q"] + K * bb[1]["kills"]
            diffs.append(ql - qb)
            if ql >= qb:
                win += 1
        base = None
        if K == 0.0:
            base = win
            print(f"{K:>7.2f}{n:>7}{100.0*win/max(1,n):>12.1f}%{'-':>10}"
                  f"{STATS.median(diffs) if diffs else float('nan'):>+20.4f}")
        else:
            fl = win - (base or 0)
            print(f"{K:>7.2f}{n:>7}{100.0*win/max(1,n):>12.1f}%{fl:>+10d}"
                  f"{STATS.median(diffs) if diffs else float('nan'):>+20.4f}")

    print("\n===== ② 拆塔攒钱：拆塔候选 vs 建塔/HOLD 候选（Q' 谁高）=====")
    print(f"{'K_KILL':>7}{'n':>7}{'拆塔原本就赢':>13}{'净增':>8}{'拆塔Q与对手Q中位差':>20}")
    rows_need = [d for d in decs if d["kind"] == "needy"]
    base = None
    for K in (0.0,) + KS:
        n = win = 0
        diffs = []
        for d in rows_need:
            bd = best(d["cands"], lambda o: DOWN in o)
            bn = best(d["cands"], lambda o: DOWN not in o)
            if not bd or not bn:
                continue
            n += 1
            qd = bd[1]["q"] + K * bd[1]["kills"]
            qn = bn[1]["q"] + K * bn[1]["kills"]
            diffs.append(qd - qn)
            if qd >= qn:
                win += 1
        if K == 0.0:
            base = win
            print(f"{K:>7.2f}{n:>7}{100.0*win/max(1,n):>12.1f}%{'-':>8}"
                  f"{STATS.median(diffs) if diffs else float('nan'):>+20.4f}")
        else:
            print(f"{K:>7.2f}{n:>7}{100.0*win/max(1,n):>12.1f}%{win-(base or 0):>+8d}"
                  f"{STATS.median(diffs) if diffs else float('nan'):>+20.4f}")

    print("\n===== 参考：各类候选的'每子树击杀数'（ends 加权均值）=====")
    print(f"{'类型':<12}{'n 候选':>9}{'击杀均值':>10}{'击杀中位':>10}")
    buckets = {"闪电": [], "建塔": [], "拆塔": [], "HOLD": []}
    for d in decs:
        for c, v in d["cands"].items():
            o = v["ops"]
            if LIGHT in o:
                buckets["闪电"].append(v["kills"])
            elif DOWN in o:
                buckets["拆塔"].append(v["kills"])
            elif BUILD in o:
                buckets["建塔"].append(v["kills"])
            elif not o:
                buckets["HOLD"].append(v["kills"])
    for nm, xs in buckets.items():
        if xs:
            print(f"{nm:<12}{len(xs):>9}{STATS.mean(xs):>10.2f}{STATS.median(xs):>10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
