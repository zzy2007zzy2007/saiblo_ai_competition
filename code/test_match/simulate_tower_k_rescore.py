"""离线 re-score 扫描 `K_TOWER`（叶子 `v += K×我方塔数`）2026-11-08。

对每个决策：`Q'_c = Σ_leaves(c) w·(leaf_v + K×tow_leaf) / Σw`（ends 加权），重新 argmax。
同时给出**各动作类型的 Q 位移** `ΔQ(type) = Q'(K) − Q(0)`，用来和 §7.7 的 TD 偏差对齐：
建塔 TD ≈ +0.017（高估）、拆塔 ≈ −0.009（低估）⇒ 看哪个 K 能把它们推回 0。

用法：
    python code/test_match/simulate_tower_k_rescore.py \
        --dumps <uniform A> <uniform B> --ks -0.005 -0.01 -0.02 -0.03
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LIGHT, DOWN, BUILD, UPGRADE = 21, 13, 11, 12


def kind(ops) -> str:
    s = set(ops)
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
    if not ops:
        return "HOLD"
    return "其它"


def load(dump: Path):
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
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
            rs = d.get("root_state") or {}
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            ch = next((c for c in (d.get("cands") or []) if c.get("tree")), None)
            if not ch:
                continue
            t = ch["tree"]
            kids = {}
            for e in (t.get("edges") or []):
                kids.setdefault(int(e["parent"]), []).append(e)
            roots = kids.get(0, [])
            if not roots:
                continue
            in_edge = {}
            for e in (t.get("edges") or []):
                if e.get("child") is not None:
                    in_edge[int(e["child"])] = e
            nodes = {int(n["id"]): n for n in (t.get("nodes") or [])}
            ends = {}
            for nid, nd in nodes.items():
                cn = sum(int(x.get("n") or 0) for x in kids.get(nid, []))
                ends[nid] = int(nd.get("n") or 0) - cn
            # 叶子 → (cls, leaf_v, tow, w)
            per = defaultdict(list)
            for lf in (t.get("leaves") or []):
                if lf.get("leaf_v") is None:
                    continue
                w = ends.get(int(lf["node"]), 0)
                if w <= 0:
                    continue
                cur, path, g = int(lf["node"]), [], 0
                while cur in in_edge and g < 64:
                    e = in_edge[cur]
                    path.append(e)
                    cur = int(e["parent"])
                    g += 1
                if cur != 0 or not path:
                    continue
                info = lf.get("info") or {}
                tow = info.get("tow")
                if isinstance(tow, (list, tuple)):
                    tow = tow[p]
                per[int(path[-1]["cls"])].append((w, float(lf["leaf_v"]), float(tow or 0)))
            cands = []
            for e in roots:
                cls = int(e["cls"])
                n = int(e.get("n") or 0)
                if n <= 0 or cls not in per:
                    continue
                ws = per[cls]
                tot = sum(x[0] for x in ws) or 1
                cands.append(dict(
                    kind=kind([int(x[0]) for x in (e.get("op") or [])]),
                    q=float(e.get("w") or 0.0) / n,
                    lv=sum(x[0] * x[1] for x in ws) / tot,
                    tow=sum(x[0] * x[2] for x in ws) / tot,
                    n=n))
            if cands:
                decs.append(dict(cd=int((rs.get("cd_light") or [0, 0])[p]),
                                 coins=int((rs.get("coins") or [0, 0])[p]), cands=cands))
    return decs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--ks", nargs="+", type=float,
                    default=[-0.005, -0.01, -0.02, -0.03])
    a = ap.parse_args()
    decs = []
    for d in a.dumps:
        p = Path(d)
        p = p if p.is_absolute() else (REPO / p)
        decs.extend(load(p))
    print(f"[dump] {len(decs)} 个决策")

    kinds = ("HOLD", "建塔", "拆塔/降级", "拆塔+建塔", "升级", "闪电", "其它")
    base = Counter()
    for d in decs:
        best = max(d["cands"], key=lambda c: c["q"])
        base[best["kind"]] += 1
    n = len(decs)

    print(f"\n===== K_TOWER 扫描（{n} 个决策）=====")
    hdr = f"{'K':>8}" + "".join(f"{k:>11}" for k in kinds) + f"{'Δ建塔':>9}{'Δ拆塔':>8}{'ΔHOLD':>8}"
    print(hdr)
    print(f"{'0':>8}" + "".join(f"{100*base.get(k,0)/n:>10.1f}%" for k in kinds) + f"{'':>9}{'':>8}{'':>8}")
    res = {}
    for K in a.ks:
        c = Counter()
        dq = defaultdict(list)
        for d in decs:
            best, bk = -1e9, None
            for cd in d["cands"]:
                q2 = cd["lv"] + K * cd["tow"]
                dq[cd["kind"]].append(q2 - cd["q"])
                if q2 > best:
                    best, bk = q2, cd["kind"]
            c[bk] += 1
        res[K] = (c, {k: S.mean(v) for k, v in dq.items() if v})
        print(f"{K:>8.3f}" + "".join(f"{100*c.get(k,0)/n:>10.1f}%" for k in kinds)
              + f"{100*(c.get('建塔',0)-base.get('建塔',0))/n:>+8.2f}pp"
              f"{100*(c.get('拆塔/降级',0)-base.get('拆塔/降级',0))/n:>+7.2f}pp"
              f"{100*(c.get('HOLD',0)-base.get('HOLD',0))/n:>+7.2f}pp")

    print(f"\n===== 各 K 下 Q 的位移（ΔQ = Q'(K) − Q(0)，用来对 TD 偏差）=====")
    print(f"{'K':>8}{'建塔':>10}{'拆塔/降级':>11}{'HOLD':>9}{'闪电':>9}{'升级':>9}"
          f"{'建塔TD残差':>12}{'拆塔TD残差':>12}")
    TD = {"建塔": 0.0173, "拆塔/降级": -0.0088}
    for K in a.ks:
        _c, dqs = res[K]
        print(f"{K:>8.3f}" +
              "".join(f"{dqs.get(k, 0.0):>+10.4f}" if i == 0 else f"{dqs.get(k, 0.0):>+11.4f}"
                      for i, k in enumerate(("建塔", "拆塔/降级", "HOLD", "闪电", "升级")))
              + f"{TD['建塔'] + dqs.get('建塔', 0.0):>+12.4f}"
              f"{TD['拆塔/降级'] + dqs.get('拆塔/降级', 0.0):>+12.4f}")
    print("\n（'TD残差' = §7.7 的 TD 偏差 + ΔQ；接近 0 即该 K 把偏差抵消掉）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
