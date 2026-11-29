"""机制拆解：A/B/C 三组叶子**处**的蚂蚁/基地情况（2026-11-08）。

承接 `analyze_sparse_ucb_salvage_light.py`（只比 leaf_v）。这里把 leaf_v 的组间差异拆到
"叶子的局面长什么样"上——用的是 dump 里新加的字段：

* `tree.leaves[i].info` = **叶子评估时那个局面**（已推进到 horizon）的摘要：
  `ants` 蚂蚁数 / `ahp` 蚂蚁总血量 / `tow` 塔数 / `hp` 基地血 / `coins` / `cd` / `r`；
* `tree.nodes[i].s` = **任意节点**处的同一份摘要（per-decision 完整树，dump 时全量记录）。

三组（同 `analyze_sparse_ucb_salvage_light.py`）：
  **A** 拆塔候选（bundle 含 `op_type 13`）+ 路径出现 `op_type 21`
  **B** 拆塔候选、路径无闪电
  **C** 非拆塔候选

要回答：
  ① A vs B：**"放闪电杀蚁"在 16 回合后的叶子上到底显没显形**（敌方蚂蚁数/总血量少了吗）？
  ② B vs C：**"拆塔丢掉塔的拖住蚂蚁的能力"显没显形**（敌方蚂蚁更多？我方基地血更低？）？

用法：
    python code/test_match/analyze_sparse_ucb_salvage_leaffeat.py \
        --dump training_history/logs/_salvage_dump --json training_history/logs/_salvage_leaffeat.json
"""
from __future__ import annotations

import argparse
import json
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

LIGHT_OP, DOWN_OP = 21, 13


def _norm_info(inf: dict) -> dict | None:
    """统一叶子/节点的局面摘要键名。两套都认（早期 dump 用长键、现在用 `state_summary` 短键）：
    ants / ahp(=ant_hp) / tow(=towers) / hp(=base_hp) / coins / cd / r(=round)。"""
    if not inf:
        return None
    def pick(*ks):
        for k in ks:
            if k in inf:
                return inf[k]
        return None
    ants = pick("ants")
    ahp = pick("ahp", "ant_hp")
    tow = pick("tow", "towers")
    hp = pick("hp", "base_hp")
    coins = pick("coins")
    if None in (ants, ahp, tow, hp, coins):
        return None
    return {"ants": ants, "ahp": ahp, "tow": tow, "hp": hp,
            "coins": coins, "cd": pick("cd"), "r": pick("r", "round")}


def leaf_rows(d: dict):
    """返回 [(group, info_dict)]：group ∈ {A,B,C}；info = 叶子处（已推进到 horizon）的局面摘要。"""
    tree = None
    for c in (d.get("cands") or []):
        if c.get("tree"):
            tree = c["tree"]
            break
    if not tree:
        return []
    in_edge = {}
    for e in (tree.get("edges") or []):
        ch = e.get("child")
        if ch is not None:
            in_edge[int(ch)] = e
    out = []
    for lf in (tree.get("leaves") or []):
        nid = int(lf.get("node", -1))
        info = _norm_info(lf.get("info") or {})
        if info is None:
            continue
        path, cur, guard = [], nid, 0
        while cur in in_edge and guard < 64:
            e = in_edge[cur]
            path.append(e)
            cur = int(e["parent"])
            guard += 1
        if cur != 0 or not path:
            continue
        cand_ops = [int(x[0]) for x in (path[-1].get("op") or [])]
        sub_ops = [int(x[0]) for e in path[:-1] for x in (e.get("op") or [])]
        is_down = DOWN_OP in cand_ops
        has_light = LIGHT_OP in sub_ops
        g = ("A" if has_light else "B") if is_down else "C"
        out.append((g, info))
    return out


FEATS = {
    "敌方蚂蚁数": lambda inf, p: inf["ants"][1 - p],
    "敌方蚂蚁总血量": lambda inf, p: inf["ahp"][1 - p],
    "我方蚂蚁数": lambda inf, p: inf["ants"][p],
    "我方基地血": lambda inf, p: inf["hp"][p],
    "敌方基地血": lambda inf, p: inf["hp"][1 - p],
    "我方塔数": lambda inf, p: inf["tow"][p],
    "我方金币": lambda inf, p: inf["coins"][p],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    p = Path(a.dump)
    p = p if p.is_absolute() else (REPO / p)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]

    per_dec = []   # [{"player": p, "A": [info...], "B": [...], "C": [...]}]
    n_lines = 0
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
            rows = leaf_rows(d)
            if not rows:
                continue
            rec = {"player": int(d.get("player", -1)), "A": [], "B": [], "C": []}
            for g, info in rows:
                rec[g].append(info)
            per_dec.append(rec)

    print(f"[dump] {len(files)} 文件 / {n_lines} 个决策；带叶子局面摘要的 {len(per_dec)} 个")
    nA = sum(len(r["A"]) for r in per_dec)
    nB = sum(len(r["B"]) for r in per_dec)
    nC = sum(len(r["C"]) for r in per_dec)
    print(f"  叶子数：A {nA} / B {nB} / C {nC}")

    def gstats(g, fn):
        vals = [fn(inf, r["player"]) for r in per_dec for inf in r[g]]
        return vals

    print("\n===== 三组叶子处的局面（均值 / 中位）=====")
    print(f"  {'特征':<16}{'A':>18}{'B':>18}{'C':>18}")
    for nm, fn in FEATS.items():
        cells = []
        for g in ("A", "B", "C"):
            v = gstats(g, fn)
            cells.append(f"{STATS.mean(v):8.2f} / {STATS.median(v):7.1f}" if v else "—")
        print(f"  {nm:<16}{cells[0]:>18}{cells[1]:>18}{cells[2]:>18}")

    def paired(g1, g2, fn, nm):
        ds = []
        for r in per_dec:
            if r[g1] and r[g2]:
                ds.append(STATS.mean([fn(i, r["player"]) for i in r[g1]])
                          - STATS.mean([fn(i, r["player"]) for i in r[g2]]))
        if not ds:
            return None
        se = STATS.pstdev(ds) / len(ds) ** 0.5 if len(ds) > 1 else float("nan")
        return dict(name=nm, n=len(ds), mean=STATS.mean(ds), se=se,
                    pos=sum(1 for x in ds if x > 0),
                    t=(STATS.mean(ds) / se if se and se == se and se > 1e-12 else float("nan")))

    print("\n===== 决策内配对（同一决策里比）=====")
    for g1, g2, title in (("A", "B", "A(拆塔+闪电) − B(拆塔无闪电)"),
                          ("B", "C", "B(拆塔无闪电) − C(非拆塔)"),
                          ("A", "C", "A(拆塔+闪电) − C(非拆塔)")):
        print(f"\n  [{title}]")
        for nm, fn in FEATS.items():
            r = paired(g1, g2, fn, nm)
            if r is None:
                print(f"    {nm:<16} 无配对")
                continue
            print(f"    {nm:<16} n={r['n']:>4}  差 {r['mean']:+8.3f} ± {r['se']:.3f}(se)  "
                  f"t≈{r['t']:+6.2f}  {r['pos']}/{r['n']} 为正")

    if a.json:
        jp = Path(a.json)
        jp = jp if jp.is_absolute() else (REPO / jp)
        out = {"n_decisions": len(per_dec), "nA": nA, "nB": nB, "nC": nC,
               "means": {nm: {g: (STATS.mean(gstats(g, fn)) if gstats(g, fn) else None)
                              for g in ("A", "B", "C")} for nm, fn in FEATS.items()},
               "paired": {f"{g1}-{g2}": {nm: paired(g1, g2, fn, nm) for nm, fn in FEATS.items()}
                          for g1, g2 in (("A", "B"), ("B", "C"), ("A", "C"))}}
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n[json] -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
