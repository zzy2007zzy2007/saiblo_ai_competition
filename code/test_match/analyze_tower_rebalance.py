"""为什么"叶子塔数"是 HOLD 2.24 > 建塔 1.95 > 闪电 1.65 > 拆塔 1.00？（2026-11-08）

假设：叶子塔数不是"候选建/拆了多少"，而是"**候选的立即变化 + 后续稀疏 play 的再平衡**"的混合量：
  * 建塔候选：立即 +1，但后续 play 觉得塔够 ⇒ 卖塔 ⇒ 叶子反而低于 HOLD；
  * HOLD 候选：立即 0，后续 play 觉得该建 ⇒ 补建；
  * 拆塔候选：立即 −1，后续 3 个稀疏回合里没重建 ⇒ 最低。

用 §7.11 动态（K_TOWER=0）的完整树验证：对每个候选
  * **立即塔变化** = 候选子节点（打完 bundle 后那个节点）的 `s.tow` − 根节点的 `s.tow`
  * **后续 play 的操作占比** = 该候选子树里所有**子边**（带 `n>0`）的 op 里 op11 / op13 / 空(HOLD) 的访问占比
  * **后续 Δ塔** = 叶子的 `tow`（ends 加权）− 候选子节点 `tow`
  * **叶子塔数** = ends 加权

用法：
    python code/test_match/analyze_tower_rebalance.py --dump-root training_history/logs/_dyn_tree_k0
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12


def kind(ops) -> str:
    s = set(int(x) for x in ops)
    if LIGHT in s:
        return "闪电"
    if DOWN in s and BUILD in s:
        return "拆塔+建塔"
    if DOWN in s:
        return "拆塔/降级"
    if BUILD in s:
        return "建塔"
    if UPGRADE in s:
        return "升级"
    if not s:
        return "HOLD"
    return "其它"


def tow_of(node, player):
    s = (node or {}).get("s") or {}
    tow = s.get("tow")
    if isinstance(tow, (list, tuple)):
        return float(tow[player])
    return float(tow or 0)


def leaf_tow(lf, player):
    info = lf.get("info") or {}
    tow = info.get("tow")
    if isinstance(tow, (list, tuple)):
        return float(tow[player])
    return float(tow or 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-root", default="training_history/logs/_dyn_tree_k0")
    a = ap.parse_args()
    root = Path(a.dump_root)
    root = root if root.is_absolute() else (REPO / root)
    files = sorted(root.rglob("*.jsonl"))
    print(f"[dump] {len(files)} 个文件（{root}）")

    acc = defaultdict(lambda: dict(n=0, imm=[], post=[], leaf=[], root=[],
                               v11=0.0, v13=0.0, vhold=0.0, vt=0.0))
    n_dec = 0
    for f in files:
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            d = json.loads(ln)
            if d.get("kind") != "decision":
                continue
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            p = int(d.get("player", 0))
            t = ch["tree"]
            nodes = {int(n["id"]): n for n in (t.get("nodes") or [])}
            kids = {}
            for e in (t.get("edges") or []):
                kids.setdefault(int(e["parent"]), []).append(e)
            in_edge = {}
            for e in (t.get("edges") or []):
                if e.get("child") is not None:
                    in_edge[int(e["child"])] = e
            if 0 not in nodes:
                continue
            n_dec += 1
            root_tow = tow_of(nodes[0], p)
            for e in kids.get(0, []):
                cn = int(e.get("n") or 0)
                if cn <= 0:
                    continue
                k = kind([int(x[0]) for x in (e.get("op") or [])])
                child_id = int(e["child"]) if e.get("child") is not None else None
                if child_id is None or child_id not in nodes:
                    continue
                child_tow = tow_of(nodes[child_id], p)
                # 子树内所有子边的**访问**（用父边 n 加权不好取，直接按边 n 计）
                v11 = v13 = vh = vt = 0.0
                stack = [child_id]
                guard = 0
                while stack and guard < 20000:
                    cur = stack.pop()
                    guard += 1
                    for ce in kids.get(cur, []):
                        m = int(ce.get("n") or 0)
                        ops = [int(x[0]) for x in (ce.get("op") or [])]
                        vt += m
                        if BUILD in ops:
                            v11 += m
                        elif DOWN in ops:
                            v13 += m
                        elif not ops:
                            vh += m
                        if ce.get("child") is not None:
                            stack.append(int(ce["child"]))
                # 叶子（ends 加权）
                ends = {}
                for nid, nd in nodes.items():
                    cn2 = sum(int(x.get("n") or 0) for x in kids.get(nid, []))
                    ends[nid] = int(nd.get("n") or 0) - cn2
                tot = 0.0
                lsum = 0.0
                for lf in (t.get("leaves") or []):
                    if lf.get("leaf_v") is None:
                        continue
                    cur, g2 = int(lf["node"]), 0
                    ok = False
                    while cur in in_edge and g2 < 64:
                        e2 = in_edge[cur]
                        if int(e2.get("parent", -1)) == 0:
                            ok = (cur == child_id) or (int(e2["child"]) == child_id)
                            break
                        cur = int(e2["parent"])
                        g2 += 1
                    # 上面逻辑脆弱 ⇒ 改用路径法：看根边是否是本候选
                    cur, g2, first = int(lf["node"]), 0, None
                    while cur in in_edge and g2 < 64:
                        e2 = in_edge[cur]
                        first = e2
                        cur = int(e2["parent"])
                        g2 += 1
                    if cur != 0 or first is None or int(first["cls"]) != int(e["cls"]):
                        continue
                    w = ends.get(int(lf["node"]), 0)
                    if w <= 0:
                        continue
                    tot += w
                    lsum += w * leaf_tow(lf, p)
                if tot <= 0:
                    continue
                rec = acc[k]
                rec["n"] += 1
                rec["root"].append(root_tow)
                rec["imm"].append(child_tow - root_tow)
                rec["leaf"].append(lsum / tot)
                rec["post"].append(lsum / tot - child_tow)
                if vt > 0:
                    rec["v11"] += v11 / vt
                    rec["v13"] += v13 / vt
                    rec["vhold"] += vh / vt
                    rec["vt"] += 1

    print(f"[dump] {n_dec} 个决策")
    print(f"\n{'候选类型':<12}{'n':>6}{'根塔数':>8}{'立即Δ塔':>10}{'后续Δ塔':>10}{'叶子塔数':>10}"
          f"{'op11建塔%':>11}{'op13卖塔%':>11}{'HOLD%':>8}")
    order = sorted(acc.items(), key=lambda kv: -kv[1]["n"])
    for k, r in order:
        if r["n"] == 0:
            continue
        nv = max(1, r["vt"])
        print(f"{k:<12}{r['n']:>6}{S.mean(r['root']):>8.2f}{S.mean(r['imm']):>+10.2f}"
              f"{S.mean(r['post']):>+10.2f}{S.mean(r['leaf']):>10.2f}"
              f"{100*r['v11']/nv:>10.1f}%{100*r['v13']/nv:>10.1f}%{100*r['vhold']/nv:>7.1f}%")
    print("\n注：'立即Δ塔' = 候选子节点塔数 − 根塔数；'后续Δ塔' = 叶子塔数 − 候选子节点塔数；")
    print("    op11/op13/HOLD% = 该候选**子树内所有子边**按访问次数（边 n）加权的操作占比。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
