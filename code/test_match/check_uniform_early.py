"""uniform vs prob 的早期 sanity check（按 dump 里真实字段）2026-11-08。

dump 结构（per-decision）：
* `cands[i]["prior_vec"] = {"p": [...]}` —— 每个根候选的先验（**长度 = 候选数**）
* `tree.edges[parent==0]` —— 根候选：`cls`(候选序号)、`n`(访问)、`op`(该候选的 bundle)、`q`
* `cands[i]["classes"]` 在 per-decision 模式下为空 ⇒ 用 `op` 判类型（21=闪电、11=建塔、13=拆塔、[]=HOLD）

输出：两臂的 ①prior 是否均匀 ②能放闪电时闪电候选的访问占比 ③argmax 分布
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIGHT, DOWN, BUILD = 21, 13, 11


def scan(path: Path):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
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
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            pv = ch.get("prior_vec") or {}
            pvals = pv.get("p") or []
            kids = [e for e in (ch["tree"].get("edges") or []) if int(e.get("parent", -1)) == 0]
            if not kids or not pvals:
                continue
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            cd = (rs.get("cd_light") or [0, 0])[p]
            coins = (rs.get("coins") or [0, 0])[p]
            nvis = [int(e.get("n") or 0) for e in kids]
            total = sum(nvis) or 1
            ops = [[int(x[0]) for x in (e.get("op") or [])] for e in kids]
            light_i = [i for i, o in enumerate(ops) if LIGHT in o]
            # **内部节点**的先验分布（决策根的先验在 per-decision 形态下是候选占比，两臂都一样）
            inner = [float(e.get("prior") or 0.0) for e in (ch["tree"].get("edges") or [])
                     if int(e.get("parent", -1)) != 0]
            b = ch.get("bundle") or []
            btypes = [int(x[0]) for x in b]
            rows.append(dict(
                cd=int(cd), coins=int(coins), n=len(kids),
                pmin=min(pvals), pmax=max(pvals), psum=sum(pvals),
                uni=(max(pvals) - min(pvals)) < 1e-9,
                frac_light=(sum(nvis[i] for i in light_i) / total) if light_i else None,
                n_light_cand=len(light_i),
                frac_hold=(sum(nvis[i] for i, o in enumerate(ops) if not o) / total),
                inner_prior_med=(S.median(inner) if inner else None),
                inner_prior_max=(max(inner) if inner else None),
                inner_heavy=(sum(1 for x in inner if x > 0.5) / len(inner)) if inner else None,
                bundle=btypes,
            ))
    return rows


def report(rows, label):
    if not rows:
        print(f"[{label}] 空")
        return
    uni = 100.0 * sum(1 for r in rows if r["uni"]) / len(rows)
    print(f"\n[{label}] {len(rows)} 决策 | 决策根 prior 全均匀 {uni:.1f}% "
          f"(min/max 中位 {S.median([r['pmin'] for r in rows]):.4f}/"
          f"{S.median([r['pmax'] for r in rows]):.4f})")
    inner = [r for r in rows if r["inner_prior_med"] is not None]
    if inner:
        print(f"  **内部节点先验**：中位 {S.median([r['inner_prior_med'] for r in inner]):.4f}、"
              f"最大值的均值 {S.mean([r['inner_prior_max'] for r in inner]):.4f}、"
              f"先验>0.5 的边占比 {100*S.mean([r['inner_heavy'] for r in inner]):.1f}%")
    can = [r for r in rows if r["cd"] == 0 and r["coins"] >= 90]
    print(f"  **能放闪电（cd==0 ∧ coins≥90）的决策：{len(can)} 个**"
          f"（占全部 {100.0*len(can)/max(1,len(rows)):.1f}%）")
    if can:
        n = max(1, len(can))
        nl_can = sum(1 for r in can if LIGHT in r["bundle"])
        nh_can = sum(1 for r in can if not r["bundle"])
        nb_can = sum(1 for r in can if BUILD in r["bundle"] and LIGHT not in r["bundle"])
        nd_can = sum(1 for r in can if DOWN in r["bundle"] and LIGHT not in r["bundle"])
        print(f"    **能放时 argmax：闪电 {100*nl_can/n:.1f}%（{nl_can}/{n}）** | "
              f"HOLD {100*nh_can/n:.1f}% | 建塔 {100*nb_can/n:.1f}% | 拆塔 {100*nd_can/n:.1f}%")
        nl_v = sum(1 for r in can if LIGHT in r["bundle"])
        n_nolight_cand = sum(1 for r in can if r["frac_light"] is None)
        print(f"    能放时 argmax 选闪电的 **释放率 = 闪电决策/能放决策 = "
              f"{nl_v}/{n} = {100*nl_v/n:.1f}%**（另有 {n_nolight_cand} 个能放决策连闪电候选都没有）")
        sub = [r for r in can if r["frac_light"] is not None]
        if sub:
            print(f"    能放且**有闪电候选**的 {len(sub)} 个：闪电候选访问占比 中位 "
                  f"**{100*S.median([r['frac_light'] for r in sub]):.1f}%** / "
                  f"均值 {100*S.mean([r['frac_light'] for r in sub]):.1f}%；"
                  f"其中 argmax 选闪电 {sum(1 for r in sub if LIGHT in r['bundle'])}/{len(sub)}")
    nl = sum(1 for r in rows if LIGHT in r["bundle"])
    nb = sum(1 for r in rows if BUILD in r["bundle"] and LIGHT not in r["bundle"])
    nd = sum(1 for r in rows if DOWN in r["bundle"] and LIGHT not in r["bundle"])
    nh = sum(1 for r in rows if not r["bundle"])
    print(f"  全决策 argmax：HOLD {100*nh/len(rows):.1f}% | 建塔 {100*nb/len(rows):.1f}% | "
          f"拆塔 {100*nd/len(rows):.1f}% | 闪电 {100*nl/len(rows):.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args()
    out = []
    for p in (a.a, a.b):
        q = Path(p)
        q = q if q.is_absolute() else (REPO / q)
        out.append(scan(q))
    report(out[0], "A")
    report(out[1], "B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
