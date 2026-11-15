#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""「奖励闪电 ⇒ 拆塔凑钱放闪电？」的 **dump（搜索树）侧**读数 —— 第 2 个机制读数（2026-11-15）。

只读 `match_results/**/dump_{a,b}/sparse_ucb_dump_p*.jsonl`
（`AZAI_SPARSE_UCB_DUMP=1` + `DUMP_CANDS=chosen` + `DUMP_EVERY=4`，v3 格式）。
**不跑对局**。格式见 `docs/sparse_ucb_dump_format_20261107.md`；本脚本只用

  · `root_state`：`coins[2]` / `cd_light[2]` / `round_index`；
  · `cands[]`：每个根候选的 `bundle`（`[[op_type, arg0, arg1], ...]`）与 `chosen`；
  · **唯一**带 `tree` 的候选（=chosen）里的 `tree`：`nodes` / `edges` / `leaves`。

⚠️ 关键结构事实（实测，2026-11-15）：`DUMP_CANDS=chosen` 只写**一个** `tree`，但那个 tree
是**整个根决策树**——`tree.edges` 里 `parent==0` 的边**正好等于**根候选数（如 30 个候选 →
30 条根边），每条边带 `n/w/q`。所以「拆塔候选子树里有没有闪电」是能直接读的：
   根边 op 含 13 ⇒ 拆塔候选；从该边往下 DFS 是否出现「我方 mover 且 op 含 21」的边。
（`op` 是 op_type 轴：11 建塔 / 12 升级 / 13 拆塔 / 21 闪电 / 22 EMP / 23 护盾 / 24 回避。）

三个 A vs B 读数（都按根状态分层，**只比同层**，否则 cd/金币分布差异会冒充"机制"）：
  ②a `拆塔候选子树里出现闪电`：`cd==0 ∧ coins<90`（= 需要凑钱）的决策里，拆塔候选的子树
      含我方闪电边的比例、以及这些子树里闪电边的访问占比；
  ②b `搜索是否把「拆塔→能放闪电」连起来`：同层里 q(拆塔候选且子树能摸到闪电) −
      q(拆塔候选且摸不到闪电)；>0 = 搜索给"能解锁闪电的拆塔"更高分（=真的联起来了）；
  ②c `够得着时放不放`：`cd==0 ∧ coins≥90`（= 本来就有钱）的决策里，最终选中含闪电的比例。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_lightning_salvage_dump.py \
      --json match_results/.../salvage_dump.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

OP_DOWN, OP_LIGHT, OP_BUILD = 13, 21, 11
LIGHT_COST = 90

DATASETS: dict[str, dict] = {
    "lightning_k λ=1.0 (lk100)": dict(
        base="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk100",
        cfg_key="lightning_k", a_val=1.0, b_val=0.0),
    "lightning_k λ=0.5 (lk050)": dict(
        base="match_results/leaf_lightning_k_vs_incumbent_ab_20261112/lk050",
        cfg_key="lightning_k", a_val=0.5, b_val=0.0),
    "qmlp_leaf λ=0.2 (lam02)": dict(
        base="match_results/qmlp_leaf_ab_20261115/lam02/res",
        cfg_key="qmlp_leaf_k", a_val=0.2, b_val=0.0),
}


def t_ci(xs):
    _T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
            8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
            30: 2.042, 60: 2.000, 120: 1.980}
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 4
    mean = S.mean(xs)
    if n < 2:
        return (mean, float("nan"), float("nan"), float("nan"))
    se = S.stdev(xs) / math.sqrt(n)
    df = n - 1
    keys = sorted(_T95)
    tv = _T95[keys[-1]]
    for a, b in zip(keys, keys[1:]):
        if a <= df <= b:
            tv = _T95[a] + (_T95[b] - _T95[a]) * (df - a) / (b - a)
            break
    return (mean, se, mean - tv * se, mean + tv * se)


def analyse_decision(d: dict) -> dict | None:
    """一个决策点 -> 轻量读数（不保留 tree）。"""
    rs = d.get("root_state") or {}
    me = d.get("player")
    if me not in (0, 1):
        return None
    coins = (rs.get("coins") or [None, None])[me]
    cd = (rs.get("cd_light") or [None, None])[me]
    cs = d.get("cands") or []
    chosen = next((c for c in cs if c.get("chosen")), None)
    if chosen is None or not chosen.get("tree"):
        return None
    tree = chosen["tree"]
    nodes = {nd["id"]: nd for nd in tree.get("nodes") or []}
    edges = tree.get("edges") or []
    if not nodes or not edges:
        return None

    def is_mine(nid: int) -> bool:
        nd = nodes.get(nid)
        return bool(nd) and nd.get("mover") == me

    def ops_of(e):
        return [op[0] for op in (e.get("op") or [])]

    # 根边（= 根候选）
    root_edges = [e for e in edges if e.get("parent") == 0]
    n_root = len(root_edges)
    down_root = [e for e in root_edges if OP_DOWN in ops_of(e)]
    light_root = [e for e in root_edges if OP_LIGHT in ops_of(e)]

    # DFS：给每条边标"路径上是否出现过我方的拆塔边"
    kids = collections.defaultdict(list)
    for e in edges:
        kids[e["parent"]].append(e)
    # 每个节点的「路径上是否已有我方拆塔」+ 该子树的闪电访问
    light_by_subtree = {}          # 根边 child -> 该子树内我方闪电边数
    light_visits_by_subtree = {}
    n_my_light = n_my_light_visits = 0
    n_my_edges = n_my_edges_visits = 0
    chain_down_then_light = 0      # 我方"先拆塔、后闪电"的闪电边数
    light_depths = []
    feasible_nodes = 0             # 我方节点里 cd==0 ∧ coins≥90（树内"够放"的节点）
    stack = [(0, False, None)]     # (node, path_has_my_down, root_child_id)
    while stack:
        nid, has_down, rc = stack.pop()
        for e in kids.get(nid, []):
            if not is_mine(nid):
                # 对手节点上的边 = 对手的动作；对"我方的链"不计
                stack.append((e["child"], has_down, rc if nid != 0 else e["child"]))
                continue
            ops = ops_of(e)
            my_down = OP_DOWN in ops
            is_light = OP_LIGHT in ops
            n_my_edges += 1
            n_my_edges_visits += int(e.get("n") or 0)
            if is_light:
                n_my_light += 1
                n_my_light_visits += int(e.get("n") or 0)
                light_depths.append(nodes[e["parent"]].get("ply"))
                if has_down:
                    chain_down_then_light += 1
                if rc is not None:
                    light_by_subtree[rc] = light_by_subtree.get(rc, 0) + 1
                    light_visits_by_subtree[rc] = (light_visits_by_subtree.get(rc, 0)
                                                   + int(e.get("n") or 0))
            stack.append((e["child"], has_down or my_down,
                          rc if nid != 0 else e["child"]))
    # 我方节点的"够放"计数
    for nd in nodes.values():
        if nd.get("mover") != me:
            continue
        s = nd.get("s") or {}
        cc = (s.get("coins") or [None, None])[me]
        cd_ = (s.get("cd") or [None, None])[me]
        if cc is None or cd_ is None:
            continue
        if cd_ == 0 and cc >= LIGHT_COST:
            feasible_nodes += 1

    # 拆塔根候选：子树里有没有我方闪电 + 它的 q
    down_cands = []
    for e in down_root:
        rc = e["child"]
        down_cands.append(dict(
            q=e.get("q"), n=e.get("n"),
            sub_light=light_by_subtree.get(rc, 0),
            sub_light_visits=light_visits_by_subtree.get(rc, 0),
        ))
    # 根候选分类（按 bundle 里的 op_type）：拆塔 / 建塔 / 升级 / 空(hold) / 其他
    root_by_class = {}
    for e in root_edges:
        ops = ops_of(e)
        if OP_DOWN in ops:
            cls = "down"
        elif OP_BUILD in ops:
            cls = "build"
        elif 12 in ops:
            cls = "upgrade"
        elif not ops:
            cls = "hold"
        else:
            cls = "other"
        rc = e["child"]
        root_by_class.setdefault(cls, []).append(
            (light_by_subtree.get(rc, 0) > 0, int(e.get("n") or 0), e.get("q"),
             light_visits_by_subtree.get(rc, 0)))
    chosen_ops = [op[0] for op in (chosen.get("bundle") or [])]

    return dict(
        round_no=d.get("round"), player=me,
        coins=coins, cd=cd,
        n_root=n_root, n_down_root=len(down_root), n_light_root=len(light_root),
        n_iters=d.get("n_iters"),
        chosen_down=(OP_DOWN in chosen_ops), chosen_light=(OP_LIGHT in chosen_ops),
        chosen_build=(OP_BUILD in chosen_ops), chosen_hold=(not chosen_ops),
        n_my_edges=n_my_edges, n_my_light=n_my_light,
        my_light_visit_share=(n_my_light_visits / n_my_edges_visits
                              if n_my_edges_visits else float("nan")),
        chain_down_then_light=chain_down_then_light,
        feasible_nodes=feasible_nodes,
        light_depth=(S.mean(light_depths) if light_depths else float("nan")),
        down_cands=down_cands,
        root_by_class=root_by_class,
    )


def scan(dumpdir: Path) -> tuple[list[dict], list[dict]]:
    rows, files = [], []
    for f in sorted(dumpdir.glob("*.jsonl")):
        cfg = None
        n_dec = 0
        with f.open(encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.startswith("{"):
                    continue
                try:
                    d = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                k = d.get("kind")
                if k == "header":
                    cfg = d.get("cfg")
                    continue
                if k != "decision":
                    continue
                n_dec += 1
                r = analyse_decision(d)
                if r is not None:
                    r["file"] = f.name
                    rows.append(r)
        files.append(dict(file=f.name, n_dec=n_dec, cfg=cfg))
    return rows, files


def pool(rows: list[dict], key: str) -> float:
    xs = [r[key] for r in rows if r[key] == r[key]]
    return S.mean(xs) if xs else float("nan")


def frac(rows: list[dict], pred) -> tuple[float, int, int]:
    k = sum(1 for r in rows if pred(r))
    return (100.0 * k / len(rows) if rows else float("nan"), k, len(rows))


def report_line(s: str, out: list[str]) -> None:
    print(s, flush=True)
    out.append(s)


def report(name: str, ra: list[dict], rb: list[dict], fa: list[dict], fb: list[dict],
           out: list[str]) -> dict:
    report_line("", out)
    report_line("=" * 100, out)
    report_line(f"################ {name}", out)
    for tag, rows, files in (("A(挑战)", ra, fa), ("B(现役)", rb, fb)):
        cds = collections.Counter((f["cfg"] or {}).get("lightning_k", "?") for f in files)
        cqs = collections.Counter((f["cfg"] or {}).get("qmlp_leaf_k", "?") for f in files)
        report_line(f"  {tag}: {len(files)} 个 dump 文件 / {len(rows)} 个可用决策；"
                    f"cfg lightning_k={dict(cds)} qmlp_leaf_k={dict(cqs)} "
                    f"dump_every={(files[0]['cfg'] or {}).get('dump_every') if files else '?'}", out)
    # 分层
    def layer(rows, mode):
        if mode == "all":
            return rows
        if mode == "cd0":
            return [r for r in rows if r["cd"] == 0]
        if mode == "poor":      # cd 好了但没钱 → 需要凑钱
            return [r for r in rows if r["cd"] == 0 and r["coins"] < LIGHT_COST]
        if mode == "rich":      # 本来就有钱
            return [r for r in rows if r["cd"] == 0 and r["coins"] >= LIGHT_COST]
        raise ValueError(mode)

    out_json = {}
    report_line("", out)
    report_line("  ── 分层样本量（决策数）──", out)
    report_line(f"  {'层':<28}{'A':>8}{'B':>8}", out)
    for mode, label in (("all", "全部决策"), ("cd0", "cd==0（闪电可用）"),
                        ("poor", "cd==0 ∧ coins<90（要凑钱）"),
                        ("rich", "cd==0 ∧ coins≥90（本来有钱）")):
        report_line(f"  {label:<28}{len(layer(ra, mode)):>8}{len(layer(rb, mode)):>8}", out)

    # ②a 拆塔候选子树里的闪电
    report_line("", out)
    report_line("②a 拆塔候选子树里的闪电（chosen 模式，树=整个根决策树）", out)
    report_line(f"  {'层':<28}{'臂':<8}{'有拆塔候选%':>12}{'拆塔子树含闪%':>14}"
                 f"{'闪访问占比%':>13}{'我方闪电边/决策':>16}", out)
    for mode, label in (("poor", "cd0∧coins<90（要凑钱）"), ("rich", "cd0∧coins≥90（有钱）")):
        for tag, rows in (("A", layer(ra, mode)), ("B", layer(rb, mode))):
            withdown = [r for r in rows if r["down_cands"]]
            p_has = frac(rows, lambda r: r["n_down_root"] > 0)[0]
            p_sub = frac(withdown, lambda r: any(c["sub_light"] > 0 for c in r["down_cands"]))[0]
            vshare = 100.0 * pool([r for r in rows if r["my_light_visit_share"] ==
                                   r["my_light_visit_share"]], "my_light_visit_share")
            report_line(f"  {label:<28}{tag:<8}{p_has:>12.1f}{p_sub:>14.1f}"
                        f"{vshare:>13.2f}{pool(rows, 'n_my_light'):>16.3f}", out)
    report_line("  说明：「有拆塔候选%」= 根候选里有含 op 13 的比例（分母=该层决策数）；"
                "「拆塔子树含闪%」分母=有拆塔候选的决策", out)

    # ②b 搜索有没有把「拆塔→闪电」连起来（q 差）
    report_line("", out)
    report_line("②b 拆塔候选的 q：子树能摸到闪电 vs 摸不到（同层内比较）", out)
    report_line(f"  {'层':<28}{'臂':<8}{'能摸到闪电的拆塔候选':>22}{'q(能)':>9}{'q(摸不到)':>10}"
                 f"{'Δq':>9}{'赢的比例':>10}", out)
    for mode, label in (("poor", "cd0∧coins<90（要凑钱）"), ("rich", "cd0∧coins≥90（有钱）")):
        for tag, rows in (("A", layer(ra, mode)), ("B", layer(rb, mode))):
            withl, without = [], []
            for r in rows:
                for c in r["down_cands"]:
                    if c.get("q") is None:
                        continue
                    (withl if c["sub_light"] > 0 else without).append(c["q"])
            win = (100.0 * sum(1 for x in withl if x > S.mean(without)) / len(withl)
                   if withl and without else float("nan"))
            dq = (S.mean(withl) - S.mean(without)) if withl and without else float("nan")
            report_line(f"  {label:<28}{tag:<8}{len(withl):>22}{S.mean(withl) if withl else float('nan'):>9.4f}"
                        f"{S.mean(without) if without else float('nan'):>10.4f}{dq:>+9.4f}"
                        f"{win:>10.1f}", out)
    report_line("  Δq > 0 = 搜索给「拆完之后子树里能放闪电」的拆塔候选更高的 Q（= 把两步连起来了）。"
                "「赢的比例」= 这些 q 高于对侧均值的比例", out)

    # ②c 够得着时放不放 + 树内可行的闪电节点
    report_line("", out)
    report_line("②c 决策结果与树内「够放闪电」的节点", out)
    report_line(f"  {'层':<28}{'臂':<8}{'选中含闪电%':>12}{'选中含拆塔%':>12}{'选中 HOLD%':>12}"
                 f"{'根候选含闪电%':>14}{'树内够放节点/决策':>18}{'链(拆→闪)边/决策':>18}", out)
    for mode, label in (("rich", "cd0∧coins≥90（有钱）"), ("poor", "cd0∧coins<90（要凑钱）"),
                        ("all", "全部")):
        for tag, rows in (("A", layer(ra, mode)), ("B", layer(rb, mode))):
            report_line(
                f"  {label:<28}{tag:<8}"
                f"{frac(rows, lambda r: r['chosen_light'])[0]:>12.2f}"
                f"{frac(rows, lambda r: r['chosen_down'])[0]:>12.1f}"
                f"{frac(rows, lambda r: r['chosen_hold'])[0]:>12.1f}"
                f"{frac(rows, lambda r: r['n_light_root'] > 0)[0]:>14.1f}"
                f"{pool(rows, 'feasible_nodes'):>18.2f}"
                f"{pool(rows, 'chain_down_then_light'):>18.3f}", out)
    report_line("  说明：闪电/拆塔 的 op_type 是 21 / 13；「树内够放节点」= 树里我方节点中 "
                "cd==0∧coins≥90 的个数；「链边」= 我方闪电边里祖先路径上出现过我方拆塔边的条数", out)

    # ── ②d 按**根金币**分层（A/B 的 coins 分布不同，不分层就是拿苹果比橘子）──
    report_line("", out)
    report_line("②d 按根金币分层（只取 cd==0 的决策）：拆塔候选子树里的闪电 vs 金币", out)
    BANDS = ((0, 30), (30, 60), (60, 90), (90, 10 ** 9))
    report_line(f"  {'coins 区间':<14}{'臂':<4}{'决策':>7}{'有拆塔候选%':>12}{'拆塔子树含闪%':>14}"
                 f"{'闪电边/决策':>12}{'闪访问占比%':>12}{'选中含闪电%':>12}{'选中含拆塔%':>12}", out)
    for lo, hi in BANDS:
        for tag, rows in (("A", ra), ("B", rb)):
            sel = [r for r in rows if r["cd"] == 0 and r["coins"] is not None
                   and lo <= r["coins"] < hi]
            if not sel:
                continue
            wd = [r for r in sel if r["down_cands"]]
            report_line(
                f"  {f'[{lo},{hi if hi < 10**9 else chr(8734)})':<14}{tag:<4}{len(sel):>7}"
                f"{frac(sel, lambda r: r['n_down_root'] > 0)[0]:>12.1f}"
                f"{frac(wd, lambda r: any(c['sub_light'] > 0 for c in r['down_cands']))[0]:>14.1f}"
                f"{pool(sel, 'n_my_light'):>12.2f}"
                f"{100 * pool(sel, 'my_light_visit_share'):>12.2f}"
                f"{frac(sel, lambda r: r['chosen_light'])[0]:>12.2f}"
                f"{frac(sel, lambda r: r['chosen_down'])[0]:>12.1f}", out)

    # ── ②e 没钱（cd==0 ∧ coins<90）时，闪电是从**哪一类根分支**摸到的 ──
    for plabel, plo, phi in (("cd==0 ∧ 0≤coins<90（全要凑钱）", 0, LIGHT_COST),
                             ("cd==0 ∧ 60≤coins<90（差一次拆塔就到 90）", 60, LIGHT_COST)):
        report_line("", out)
        report_line(f"②e {plabel}：各类根候选的子树里「能摸到我方闪电」的比例（合并候选）", out)
        report_line(f"  {'根候选类':<10}{'臂':<4}{'候选数':>8}{'子树含闪%':>10}{'均访问':>8}"
                     f"{'含闪候选访问占比%':>20}{'该类占总访问%':>14}", out)
        for cls in ("down", "build", "upgrade", "hold", "other"):
            for tag, rows in (("A", ra), ("B", rb)):
                tot = n_light = 0
                v_all = v_light = 0
                for r in rows:
                    if r["cd"] != 0 or r["coins"] is None or not (plo <= r["coins"] < phi):
                        continue
                    for (has, n, q, lv) in r["root_by_class"].get(cls, []):
                        tot += 1
                        v_all += n
                        if has:
                            n_light += 1
                            v_light += n
                if not tot:
                    continue
                report_line(f"  {cls:<10}{tag:<4}{tot:>8}{100.0 * n_light / tot:>10.1f}"
                            f"{(v_all / tot):>8.2f}"
                            f"{(100.0 * v_light / v_all if v_all else float('nan')):>20.2f}", out)
        report_line("  「均访问」= 该类每个候选平均被访问的迭代数；"
                    "「含闪候选访问占比」= 该类里含闪候选吃掉的访问 / 该类总访问", out)

    # ── ②f 配对：同一决策里「拆塔候选含闪 vs 不含闪」的 q 差（只取两种都有的决策）──
    report_line("", out)
    report_line("②f 配对 Δq（同一决策内，拆塔候选:子树含闪 − 不含闪）", out)
    for lo, hi, lab in ((0, LIGHT_COST, "cd0 ∧ coins<90"), (60, LIGHT_COST, "cd0 ∧ 60≤coins<90")):
        for tag, rows in (("A(挑战)", ra), ("B(现役)", rb)):
            diffs, pref = [], 0
            n_pairs = 0
            for r in rows:
                if r["cd"] != 0 or r["coins"] is None or not (lo <= r["coins"] < hi):
                    continue
                w = [c["q"] for c in r["down_cands"] if c["sub_light"] > 0 and c.get("q") is not None]
                wo = [c["q"] for c in r["down_cands"] if c["sub_light"] == 0 and c.get("q") is not None]
                if not w or not wo:
                    continue
                n_pairs += 1
                diffs.append(S.mean(w) - S.mean(wo))
            m, _se, l, h = t_ci(diffs) if diffs else (float("nan"),) * 4
            report_line(f"  {lab:<20}{tag:<8} 决策数 {n_pairs:>5}  Δq 配对均值 {m:+.4f} "
                        f"t95 [{l:+.4f},{h:+.4f}]", out)
    report_line("  Δq > 0 = 这个决策里「拆完之后子树能放闪电」的拆塔候选被搜索打得更高分（= 两步连上了）", out)

    for mode in ("all", "cd0", "poor", "rich"):
        rows_a, rows_b = layer(ra, mode), layer(rb, mode)
        out_json[mode] = dict(
            n_A=len(rows_a), n_B=len(rows_b),
            A=dict(chosen_light=frac(rows_a, lambda r: r["chosen_light"])[0],
                   chosen_down=frac(rows_a, lambda r: r["chosen_down"])[0],
                   root_light=frac(rows_a, lambda r: r["n_light_root"] > 0)[0],
                   down_sub_light=frac([r for r in rows_a if r["down_cands"]],
                                       lambda r: any(c["sub_light"] > 0
                                                     for c in r["down_cands"]))[0],
                   n_down_sub_light=sum(1 for r in rows_a if r["down_cands"]
                                        and any(c["sub_light"] > 0 for c in r["down_cands"])),
                   n_with_down=sum(1 for r in rows_a if r["down_cands"]),
                   light_visit_share=pool(rows_a, "my_light_visit_share"),
                   n_my_light=pool(rows_a, "n_my_light"),
                   feasible=pool(rows_a, "feasible_nodes"),
                   chain=pool(rows_a, "chain_down_then_light")),
            B=dict(chosen_light=frac(rows_b, lambda r: r["chosen_light"])[0],
                   chosen_down=frac(rows_b, lambda r: r["chosen_down"])[0],
                   root_light=frac(rows_b, lambda r: r["n_light_root"] > 0)[0],
                   down_sub_light=frac([r for r in rows_b if r["down_cands"]],
                                       lambda r: any(c["sub_light"] > 0
                                                     for c in r["down_cands"]))[0],
                   n_down_sub_light=sum(1 for r in rows_b if r["down_cands"]
                                        and any(c["sub_light"] > 0 for c in r["down_cands"])),
                   n_with_down=sum(1 for r in rows_b if r["down_cands"]),
                   light_visit_share=pool(rows_b, "my_light_visit_share"),
                   n_my_light=pool(rows_b, "n_my_light"),
                   feasible=pool(rows_b, "feasible_nodes"),
                   chain=pool(rows_b, "chain_down_then_light")),
        )
    return out_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--max-files", type=int, default=0, help="调试用：每个 dump 目录只读前 N 个文件")
    a = ap.parse_args()
    out: list[str] = []
    report_line("=" * 100, out)
    report_line("「奖励闪电 ⇒ 拆塔凑钱放闪电？」dump（搜索树）侧读数（只读已有数据；不跑对局）", out)
    report_line("A = 挑战臂（dump_a，奖励项 λ>0），B = 现役（dump_b，λ=0）", out)
    report_line("=" * 100, out)
    all_json = {}
    for name, ds in DATASETS.items():
        if a.only and a.only not in name:
            continue
        base = REPO / ds["base"]
        ra, fa = scan(base / "dump_a")
        rb, fb = scan(base / "dump_b")
        all_json[name] = report(name, ra, rb, fa, fb, out)
    if a.json:
        p = Path(a.json)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_json, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[json] {p}")
    if a.md_out:
        p = Path(a.md_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
        print("[md] " + str(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
