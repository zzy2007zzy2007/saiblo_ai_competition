"""K_ANT=0.144 为什么"刷卖塔"而不是"放闪电"？—— 机制定位（2026-11-08）。

两条假设（用户提）：
  A. 敌方蚂蚁**被杀了**（闪电/塔）= 好的减少；
  B. 敌方蚂蚁**走到我方基地后消失**（卖塔后没人拖住）= 坏的减少。
`K_ANT·(我方蚁 − 敌方蚁)` 只看**叶子处的存量差**，分不清 A/B ⇒ 可能"谁让敌方蚁变少就奖谁"。

本脚本两段：

【一】树级（`--dumps`）：对 g3 的 needy 决策，按候选类型（拆塔 / 建塔 / HOLD / 含闪电路径）
     统计**叶子处**的：敌方蚁数、我方蚁数、我方基地血、敌方基地血、以及 K 真正奖的 `(我方−敌方)`。
     若"拆塔候选"的叶子是 **敌方蚁少 + 我方基地血低** ⇒ 说明它奖励的是 B（蚁到基地）。

【二】事件研究（`--game-dir` + trace/progress 日志）：找出 K 臂做 DOWNGRADE 的回合，
     看之后 1~4 回合**敌方蚁数**与**我方基地血**怎么变（对照组：BUILD 回合）。
     若"拆塔后敌方蚁明显变少、我方基地血同时掉" ⇒ B 成立。

用法：
  python code/test_match/analyze_kant_sell_tower.py --dumps <g3>/dump_a --arm-name A(K=0.144)
  python code/test_match/analyze_kant_sell_tower.py --game-dir <g3> --progress-dir training_history/progress/g3_kant144_*
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as STATS
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOWN, LIGHT, BUILD = 13, 21, 11
RE_PROG = re.compile(r"round=(\d+) HP0=(\d+) HP1=(\d+) G0=(\d+) G1=(\d+) P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OP = re.compile(r"([A-Z_]+)\(")
RE_ANTS = re.compile(r"\[round (\d+)\] ants=\[(.*)\]")
RE_TOWERS = re.compile(r"\[round (\d+)\] towers=\[(.*)\]")


# ───────────────────────── 一、树级 ─────────────────────────
def tree_part(dump: Path, arm: str):
    files = sorted(dump.glob("*.jsonl")) if dump.is_dir() else [dump]
    groups = {"拆塔": [], "建塔": [], "HOLD": [], "含闪电路径": []}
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
            cd = (rs.get("cd_light") or [0, 0])
            coins = (rs.get("coins") or [0, 0])
            if int(cd[p]) != 0 or int(coins[p]) >= 90:
                continue
            tree = None
            for c in (d.get("cands") or []):
                if c.get("tree"):
                    tree = c["tree"]
                    break
            if not tree:
                continue
            kids = {}
            for e in (tree.get("edges") or []):
                kids.setdefault(int(e["parent"]), []).append(e)
            info = {}
            for lf in (tree.get("leaves") or []):
                inf = lf.get("info") or {}
                if lf.get("leaf_v") is None or not inf:
                    continue
                ants = inf.get("ants")
                hp = inf.get("hp") or inf.get("base_hp")
                if ants is None or hp is None:
                    continue
                info[int(lf["node"])] = (ants, hp)
            ends = {}
            for nid, nd in {int(n["id"]): n for n in (tree.get("nodes") or [])}.items():
                cn = sum(int(e.get("n") or 0) for e in kids.get(nid, []))
                ends[nid] = int(nd.get("n") or 0) - cn
            in_edge = {}
            for e in (tree.get("edges") or []):
                if e.get("child") is not None:
                    in_edge[int(e["child"])] = e
            # 每个候选的叶子聚合
            per = {}
            for nid, (ants, hp) in info.items():
                w = ends.get(nid, 0)
                if w <= 0:
                    continue
                cur, path = nid, []
                g = 0
                while cur in in_edge and g < 64:
                    e = in_edge[cur]
                    path.append(e)
                    cur = int(e["parent"])
                    g += 1
                if cur != 0 or not path:
                    continue
                cls = int(path[-1]["cls"])
                light = LIGHT in [int(x[0]) for e in path[:-1] for x in (e.get("op") or [])]
                per.setdefault(cls, dict(w=0, ea=0.0, oa=0.0, ohp=0.0, ehp=0.0, light=False))
                agg = per[cls]
                q = 1 - p
                agg["w"] += w
                agg["ea"] += w * ants[q]
                agg["oa"] += w * ants[p]
                agg["ohp"] += w * hp[p]
                agg["ehp"] += w * hp[q]
                agg["light"] = agg["light"] or light
            for e in kids.get(0, []):
                cls = int(e["cls"])
                if cls not in per:
                    continue
                agg = per[cls]
                w = max(1, agg["w"])
                ops = [int(x[0]) for x in (e.get("op") or [])]
                rec = dict(ea=agg["ea"] / w, oa=agg["oa"] / w,
                           ohp=agg["ohp"] / w, ehp=agg["ehp"] / w)
                if DOWN in ops:
                    groups["拆塔"].append(rec)
                elif BUILD in ops:
                    groups["建塔"].append(rec)
                elif not ops:
                    groups["HOLD"].append(rec)
                if agg["light"]:
                    groups["含闪电路径"].append(rec)

    print(f"\n===== 树级：{arm} 的 needy 决策里各类候选的**叶子局面**（按访问加权）=====")
    print(f"{'候选类型':<14}{'n':>7}{'敌方蚁':>8}{'我方蚁':>8}{'我方−敌方':>10}"
          f"{'我方基地血':>10}{'敌方基地血':>11}")
    for nm, rs in groups.items():
        if not rs:
            continue
        ea = STATS.mean([r["ea"] for r in rs])
        oa = STATS.mean([r["oa"] for r in rs])
        oh = STATS.mean([r["ohp"] for r in rs])
        eh = STATS.mean([r["ehp"] for r in rs])
        print(f"{nm:<14}{len(rs):>7}{ea:>8.2f}{oa:>8.2f}{oa - ea:>+10.2f}{oh:>10.1f}{eh:>11.1f}")
    return groups


# ───────────────────────── 二、事件研究 ─────────────────────────
def load_progress(path: Path):
    out = {}
    for ln in path.open(encoding="utf-8", errors="replace"):
        m = RE_PROG.search(ln)
        if not m:
            continue
        r = int(m.group(1))
        out[r] = dict(hp=(int(m.group(2)), int(m.group(3))),
                      gold=(int(m.group(4)), int(m.group(5))),
                      ops=(RE_OP.findall(m.group(6)), RE_OP.findall(m.group(7))))
    return out


def load_trace(path: Path):
    ants, towers = {}, {}
    for ln in path.open(encoding="utf-8", errors="replace"):
        m = RE_ANTS.search(ln)
        if m:
            r = int(m.group(1))
            body = m.group(2)
            rows = re.findall(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+)", body)
            ants[r] = [(int(p), int(hp)) for (_, p, _x, _y, hp) in rows]
            continue
        m = RE_TOWERS.search(ln)
        if m:
            r = int(m.group(1))
            body = m.group(2)
            towers[r] = [(int(p), int(t)) for (_, p, _x, _y, t, _) in
                         re.findall(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)", body)]
    return ants, towers


def event_study(game_dir: Path, prog_dir: Path, horizon: int = 4):
    logs = sorted(game_dir.glob("seed*_p?.log"))
    rows = []
    for lg in logs:
        m = re.match(r"seed(\d+)_p(\d)", lg.stem)
        if not m:
            continue
        seed, a_seat = int(m.group(1)), int(m.group(2))
        prog = list(prog_dir.glob(f"az_progress_seed{seed}_*_p{a_seat}.txt"))
        if not prog:
            continue
        P = load_progress(prog[0])
        ants, towers = load_trace(lg)
        if not P or not ants:
            continue
        b_seat = 1 - a_seat

        def enemy_ants(r):
            return sum(1 for (p, hp) in ants.get(r, []) if p == b_seat)

        def hp_a(r):
            return P[r]["hp"][a_seat] if r in P else None

        def tow_a(r):
            return sum(1 for (p, t) in towers.get(r, []) if p == a_seat)

        for r in sorted(P):
            ops = P[r]["ops"][a_seat]
            kind = "DOWN" if "DOWNGRADE" in ops else ("BUILD" if "BUILD" in ops else None)
            if kind is None:
                continue
            if r + horizon not in ants or r not in ants:
                continue
            ea0, ea1 = enemy_ants(r), enemy_ants(r + horizon)
            h0, h1 = hp_a(r), hp_a(r + horizon)
            if h0 is None or h1 is None:
                continue
            rows.append(dict(game=lg.stem, round=r, kind=kind,
                             d_enemy_ants=ea1 - ea0, d_hp=h1 - h0,
                             d_towers=tow_a(r + horizon) - tow_a(r),
                             enemy_ants=ea0, hp=h0))
    if not rows:
        print("\n[event] 没有可用样本")
        return
    print(f"\n===== 事件研究：K 臂某个动作之后 {horizon} 回合的变化（{len(rows)} 个事件）=====")
    print(f"{'动作':<8}{'n':>6}{'Δ敌方蚁数':>11}{'Δ我方基地血':>12}{'Δ我方塔数':>10}"
          f"{'动作时敌方蚁':>13}{'动作时我方血':>13}")
    for kind in ("DOWN", "BUILD"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"{kind:<8}{len(rs):>6}"
              f"{STATS.mean([r['d_enemy_ants'] for r in rs]):>+11.2f}"
              f"{STATS.mean([r['d_hp'] for r in rs]):>+12.2f}"
              f"{STATS.mean([r['d_towers'] for r in rs]):>+10.2f}"
              f"{STATS.mean([r['enemy_ants'] for r in rs]):>13.2f}"
              f"{STATS.mean([r['hp'] for r in rs]):>13.1f}")
    # 关机指标：拆塔后"敌方蚁变少且我方血掉了"的比例
    ds = [r for r in rows if r["kind"] == "DOWN"]
    if ds:
        both = sum(1 for r in ds if r["d_enemy_ants"] < 0 and r["d_hp"] < 0)
        print(f"\n  拆塔后 {horizon} 回合内：敌方蚁减少 {sum(1 for r in ds if r['d_enemy_ants'] < 0)}/{len(ds)}；"
              f"我方血下降 {sum(1 for r in ds if r['d_hp'] < 0)}/{len(ds)}；"
              f"**两者同时发生 {both}/{len(ds)} ({100.0*both/len(ds):.0f}%)**")
        print("  （若'同时发生'占比高 ⇒ 敌方蚁的减少伴随我方掉血 = 蚁走到了基地，而不是被塔/闪电杀）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--game-dir")
    ap.add_argument("--progress-dir", nargs="*", default=[])
    ap.add_argument("--horizon", type=int, default=4)
    a = ap.parse_args()
    if a.dumps:
        names = a.names or [Path(p).parent.parent.name + "/" + Path(p).name for p in a.dumps]
        for nm, p in zip(names, a.dumps):
            pp = Path(p)
            pp = pp if pp.is_absolute() else (REPO / pp)
            tree_part(pp, nm)
    if a.game_dir and a.progress_dir:
        gd = Path(a.game_dir)
        gd = gd if gd.is_absolute() else (REPO / gd)
        pdirs = []
        for d in a.progress_dir:
            pp = Path(d)
            pp = pp if pp.is_absolute() else (REPO / pp)
            pdirs.append(pp)
        # 合并所有 progress 目录下的文件
        tmp = Path("__merged__")
        files = []
        for d in pdirs:
            files.extend(sorted(d.glob("az_progress_seed*.txt")))
        print(f"[progress] {len(files)} 个文件")
        if files:
            # 直接按文件逐个处理
            rows = []
            for f in files:
                seed_m = re.search(r"seed(\d+)_", f.name)
                seat_m = re.search(r"_p(\d)\.txt$", f.name)
                if not (seed_m and seat_m):
                    continue
                seed, a_seat = int(seed_m.group(1)), int(seat_m.group(1))
                lg = gd / f"seed{seed}_p{a_seat}.log"
                if not lg.exists():
                    continue
                P = load_progress(f)
                ants, towers = load_trace(lg)
                if not P or not ants:
                    continue
                b_seat = 1 - a_seat
                for r in sorted(P):
                    ops = P[r]["ops"][a_seat]
                    kind = ("DOWN" if "DOWNGRADE" in ops
                            else ("BUILD" if "BUILD" in ops else None))
                    if kind is None or (r + a.horizon) not in ants or r not in ants:
                        continue
                    ea0 = sum(1 for (p, _h) in ants[r] if p == b_seat)
                    ea1 = sum(1 for (p, _h) in ants[r + a.horizon] if p == b_seat)
                    if r not in P or (r + a.horizon) not in P:
                        continue
                    h0, h1 = P[r]["hp"][a_seat], P[r + a.horizon]["hp"][a_seat]
                    tow0 = sum(1 for (p, _t) in towers.get(r, []) if p == a_seat)
                    tow1 = sum(1 for (p, _t) in towers.get(r + a.horizon, []) if p == a_seat)
                    rows.append(dict(kind=kind, d_enemy_ants=ea1 - ea0, d_hp=h1 - h0,
                                     d_towers=tow1 - tow0, enemy_ants=ea0, hp=h0))
            if rows:
                print(f"\n===== 事件研究：K 臂动作后 {a.horizon} 回合（{len(rows)} 个事件）=====")
                print(f"{'动作':<8}{'n':>6}{'Δ敌方蚁数':>11}{'Δ我方基地血':>12}{'Δ我方塔数':>10}")
                for kind in ("DOWN", "BUILD"):
                    rs = [r for r in rows if r["kind"] == kind]
                    if not rs:
                        continue
                    print(f"{kind:<8}{len(rs):>6}"
                          f"{STATS.mean([r['d_enemy_ants'] for r in rs]):>+11.2f}"
                          f"{STATS.mean([r['d_hp'] for r in rs]):>+12.2f}"
                          f"{STATS.mean([r['d_towers'] for r in rs]):>+10.2f}")
                ds = [r for r in rows if r["kind"] == "DOWN"]
                if ds:
                    both = sum(1 for r in ds if r["d_enemy_ants"] < 0 and r["d_hp"] < 0)
                    print(f"\n  拆塔后：敌方蚁减少 {sum(1 for r in ds if r['d_enemy_ants'] < 0)}/{len(ds)}；"
                          f"我方血下降 {sum(1 for r in ds if r['d_hp'] < 0)}/{len(ds)}；"
                          f"**同时发生 {both}/{len(ds)} ({100.0*both/len(ds):.0f}%)**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
