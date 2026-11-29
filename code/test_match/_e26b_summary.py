# -*- coding: utf-8 -*-
"""**E26b 汇总**：部署侧平局键 `random`(A) vs `x`(B) 的胜负 / Δhp / 座位 / 非法与中止 /
建塔落点分布（座位归一）/ 逐决策墙钟。

只读日志，不跑对局。两种布局都吃：

    # ① 镜像（`ab_search_modes.py --paired-sides` 的 out-dir；文件名 seed<N>_p<side>.log，
    #    side = **A 侧坐的座位**）
    python code/test_match/_e26b_summary.py --mirror-dir match_results/e26b_deploy_tiebreak_random

    # ② 外战（`_tmp_ladder.py --tag=...`）；A 侧座位由 `p0(<label>)` 里的 label 反查
    python code/test_match/_e26b_summary.py --ladder-tag E26B_TIEBREAK_VS_RUNNERUP \\
        --a-label az_bridge_ai_m51_tierandom

口径（与 `docs/pos_tiebreak_random_20261126.md` / `_m51_tiebreak_ab.py` 一致，别读反）：
* **A = 被测试臂**（random），B = 现役（x）；`胜率` 一律是 **A 视角**；
* `Δhp = hp_A − hp_B`（各自基地终局血量）⇒ **正 = A 更好**；
* 有效局 = `verdict=engine`（`analyze_paired.py` §4 口径）；
* 落点归一：座位 1 用 `R(x,y)=(17−x+(y%2), 18−y)` 折到自家视角（`reflect()` 直接从
  `_m51_tiebreak_ab.py` 复用，那边有 `HIGHLAND_CELLS` 几何自检）。
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "_m51_ab", ROOT / "code/test_match/_m51_tiebreak_ab.py")
_m51 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m51)
reflect, check_geometry, pct = _m51.reflect, _m51.check_geometry, _m51.pct
OP_RE, ARG_RE, DEC_RE, ROUND_RE = _m51.OP_RE, _m51.ARG_RE, _m51.DEC_RE, _m51.ROUND_RE

RESULT_RE = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S*)\s+winner_side=(p[01]|draw|none)\s+"
    r"verdict=(\S+)\s+engine_winner=(\S+)\s+rounds=(\d+)\s+terminal=(\w+)\s+"
    r"base_hp=(-?\d+),(-?\d+)\s+coins=(-?\d+),(-?\d+)(?:\s+illegal=(-?\d+))?")
LAT_RE = re.compile(r"\[lat\] seed=(\d+)\s+(.*)$")
LAT_SIDE_RE = re.compile(r"p([01]) n=(\d+) p50=(-?\d+) p95=(-?\d+) p99=(-?\d+) max=(-?\d+)")
BOARD = 19


def legal_min_x() -> int:
    """归一后合法建塔区的 min x（座位 1 先 reflect）——`dx = 归一 x − 这个值`。"""
    try:
        sys.path.insert(0, str(ROOT / "Ant-Game"))
        from SDK.utils.constants import HIGHLAND_CELLS
        xs = [x for x, _ in HIGHLAND_CELLS[0]]
        xs += [reflect(x, y)[0] for x, y in HIGHLAND_CELLS[1]]
        return min(xs)
    except Exception as exc:      # noqa: BLE001
        print(f"[geo] ⚠️ 拿不到 HIGHLAND_CELLS（{exc}）⇒ dx 用经验最小值")
        return -1


def scan(path: Path) -> dict:
    """一局日志 → 结构化读数（座位/胜负/血量/建塔/墙钟）。"""
    g = dict(seed=None, labels={}, winner_side=None, verdict=None, rounds=None, terminal=None,
             hp={}, coins={}, illegal=0, illegal_lines=0, builds=[], lat={})
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "ILLEGAL" in line:
            g["illegal_lines"] += 1
        if "RESULT" in line:
            m = RESULT_RE.search(line)
            if m:
                g["seed"] = int(m.group(1))
                g["labels"] = {0: m.group(2), 1: m.group(3)}
                g["winner_side"] = m.group(5)
                g["verdict"] = m.group(6)
                g["rounds"] = int(m.group(8))
                g["terminal"] = m.group(9)
                g["hp"] = {0: int(m.group(10)), 1: int(m.group(11))}
                g["coins"] = {0: int(m.group(12)), 1: int(m.group(13))}
                g["illegal"] = int(m.group(14) or 0)
            continue
        if " p0(" in line or " p1(" in line:
            m = DEC_RE.search(line)
            if m:
                seat = int(m.group(1))
                g["labels"].setdefault(seat, m.group(2).strip())
                rm = ROUND_RE.search(line)
                rnd = int(rm.group(1)) if rm else -1
                for om in OP_RE.finditer(line):
                    if om.group(1) != "BUILD_TOWER":
                        continue
                    args = {int(a): int(b) for a, b in ARG_RE.findall(om.group(2))}
                    x, y = args.get(0, -1), args.get(1, -1)
                    if 0 <= x < BOARD and 0 <= y < BOARD:
                        g["builds"].append((seat, rnd, x, y))
            continue
        m = LAT_RE.search(line)
        if m:
            for sm in LAT_SIDE_RE.finditer(m.group(2)):
                g["lat"][int(sm.group(1))] = dict(
                    n=int(sm.group(2)), p50=int(sm.group(3)), p95=int(sm.group(4)),
                    p99=int(sm.group(5)), max=int(sm.group(6)))
    return g


def load_games(args) -> tuple[list[dict], str]:
    """返回 (games, 布局说明)。每个 game 补上 `a_seat`。"""
    games = []
    if args.mirror_dir:
        d = ROOT / args.mirror_dir
        logs = sorted(d.glob("seed*_p*.log"))
        if not logs:
            raise SystemExit(f"!! {d} 里没有 seed*_p*.log")
        for p in logs:
            m = re.search(r"_p([01])\.log$", p.name)
            a_seat = int(m.group(1))
            g = scan(p)
            g["token"] = p.stem
            if g["seed"] is None:
                g["seed"] = int(re.search(r"seed(\d+)", p.name).group(1))
            g["a_seat"] = a_seat
            games.append(g)
        return games, f"镜像布局（ab_search_modes）：A 座位取自文件名，{len(logs)} 局"
    d = ROOT / "match_results" / "ladder_logs" / args.ladder_tag
    logs = sorted(p for p in d.glob("*.log") if p.name != "_run.log")
    if not logs:
        raise SystemExit(f"!! {d} 里没有日志")
    for p in logs:
        g = scan(p)
        g["token"] = p.stem
        a_seat = next((s for s, lab in g["labels"].items() if lab == args.a_label), None)
        if a_seat is None:
            raise SystemExit(f"!! {p.name}: 找不到 A 侧 label={args.a_label}（labels={g['labels']}）")
        g["a_seat"] = a_seat
        games.append(g)
    return games, f"ladder 布局（tag={args.ladder_tag}）：A 座位取自 label，{len(logs)} 局"


def entropy_cells(counter: collections.Counter) -> float:
    tot = sum(counter.values())
    if not tot:
        return float("nan")
    return -sum((v / tot) * math.log(v / tot) for v in counter.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--ladder-tag", default="")
    ap.add_argument("--a-label", default="az_bridge_ai_m51_tierandom")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if not args.mirror_dir and not args.ladder_tag:
        raise SystemExit("!! 给 --mirror-dir 或 --ladder-tag")

    ok_geo = check_geometry()
    gmin = legal_min_x()
    games, layout = load_games(args)
    print(f"\n=== {layout} ===")

    rows = []
    for g in games:
        a_seat, b_seat = g["a_seat"], 1 - g["a_seat"]
        ws, hp = g["winner_side"], g["hp"]
        valid = (g["verdict"] == "engine" and ws in ("p0", "p1") and len(hp) == 2)
        a_win = (ws == f"p{a_seat}") if valid else None
        dhp = (hp[a_seat] - hp[b_seat]) if valid else None
        rows.append(dict(token=g["token"], seed=g["seed"], a_seat=a_seat, valid=valid,
                         a_win=a_win, dhp=dhp, hp=hp, rounds=g["rounds"], terminal=g["terminal"],
                         verdict=g["verdict"], illegal_lines=g["illegal_lines"],
                         lat=g["lat"], builds=g["builds"]))
    rows.sort(key=lambda r: (r["seed"], r["token"]))

    print(f"{'token':10s} {'seed':4s} {'A座':4s} {'胜方':5s} {'verdict':9s} {'回合':5s} "
          f"{'hpA':4s} {'hpB':4s} {'Δhp':6s} {'A建':4s} {'B建':4s}")
    for r in rows:
        a_seat = r["a_seat"]
        nb = collections.Counter(s for s, _r, _x, _y in r["builds"])
        print(f"{r['token']:10s} {r['seed']:<4d} {'P%d' % a_seat:4s} "
              f"{str(r['verdict'] if not r['valid'] else ('A' if r['a_win'] else 'B')):5s} "
              f"{str(r['verdict']):9s} {str(r['rounds']):5s} "
              f"{str(r['hp'].get(a_seat, '-')):4s} {str(r['hp'].get(1 - a_seat, '-')):4s} "
              f"{('%+.0f' % r['dhp']) if r['dhp'] is not None else '-':6s} "
              f"{nb.get(a_seat, 0):4d} {nb.get(1 - a_seat, 0):4d}")

    valid_rows = [r for r in rows if r["valid"]]
    n_all, n_val = len(rows), len(valid_rows)
    wins = sum(1 for r in valid_rows if r["a_win"])
    losses = n_val - wins
    wr = 100.0 * wins / n_val if n_val else float("nan")
    print(f"\n=== 胜负（A = 挑战臂 = 平局键 random）===")
    print(f"有效局 {n_val}/{n_all}（verdict=engine）；作废/中止: "
          + (", ".join(f"{k}×{v}" for k, v in collections.Counter(
              r["verdict"] for r in rows if r["verdict"] != "engine").items()) or "无"))
    print(f"A: {wins}W-{losses}L  胜率 {wr:.1f}%  (n={n_val})  "
          f"±2SE={2 * 100 * math.sqrt(0.25 / max(1, n_val)):.1f}pp")
    for seat in (0, 1):
        s = [r for r in valid_rows if r["a_seat"] == seat]
        w = sum(1 for r in s if r["a_win"])
        print(f"   A 坐 P{seat}: {w}W-{len(s) - w}L = "
              f"{(100.0 * w / len(s)) if s else float('nan'):.1f}%  (n={len(s)})")
    n_ill = sum(1 for r in rows if r["illegal_lines"])
    print(f"非法 op：{sum(r['illegal_lines'] for r in rows)} 行 / {n_ill} 局"
          f"（`ILLEGAL` 计数行；0 = 没有任何非法操作被引擎拒绝）")

    dh = [r["dhp"] for r in valid_rows if r["dhp"] is not None]
    if dh:
        m = sum(dh) / len(dh)
        se = (math.sqrt(sum((v - m) ** 2 for v in dh) / (len(dh) - 1)) / math.sqrt(len(dh))
              if len(dh) > 1 else float("nan"))
        print(f"\n=== Δhp(A−B)（正 = A 更好）===")
        print(f"逐局: mean {m:+.2f} ± {se:.2f}(se)  median {pct(dh, 0.5):+.1f}  "
              f"min {min(dh):+.0f}  max {max(dh):+.0f}  95%CI [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}]")
        by_seed = collections.defaultdict(list)
        for r in valid_rows:
            by_seed[r["seed"]].append(r["dhp"])
        paired = [sum(v) / len(v) for v in by_seed.values()]
        mp = sum(paired) / len(paired)
        sep = (math.sqrt(sum((v - mp) ** 2 for v in paired) / (len(paired) - 1))
               / math.sqrt(len(paired)) if len(paired) > 1 else float("nan"))
        print(f"按 seed 配对（每 seed 两座位取均值）: mean {mp:+.2f} ± {sep:.2f}(se)  "
              f"95%CI [{mp - 1.96 * sep:+.2f}, {mp + 1.96 * sep:+.2f}]  (n={len(paired)} seed)")
        for seat in (0, 1):
            v = [r["dhp"] for r in valid_rows if r["a_seat"] == seat]
            if len(v) > 1:
                mv = sum(v) / len(v)
                sev = math.sqrt(sum((x - mv) ** 2 for x in v) / (len(v) - 1)) / math.sqrt(len(v))
                print(f"   A 坐 P{seat}: {mv:+.2f} ± {sev:.2f}(se)  (n={len(v)})")

    # ── 建塔落点（座位归一）──────────────────────────────────────────────
    print(f"\n=== 建塔落点（座位归一；dx = 归一 x − {gmin if gmin >= 0 else '经验最小值'}"
          f"，dx=0 = 贴自家基地那一列）===")
    if not ok_geo:
        print("⚠️ 几何自检没过 ⇒ 归一的 x 不可信")
    stat = {}
    for key, seat_of in (("A", lambda r: r["a_seat"]), ("B", lambda r: 1 - r["a_seat"])):
        cells = collections.Counter()
        raw_x = {0: collections.Counter(), 1: collections.Counter()}
        dxs: list[int] = []
        n_build = 0
        for r in valid_rows:
            seat = seat_of(r)
            for s, _rnd, x, y in r["builds"]:
                if s != seat:
                    continue
                n_build += 1
                raw_x[seat][x] += 1
                nx, ny = (reflect(x, y) if seat == 1 else (x, y))
                cells[(nx, ny)] += 1
                if gmin >= 0:
                    dxs.append(nx - gmin)
        if not n_build:
            print(f"\n[{key}] 没有建塔记录")
            continue
        tot = sum(cells.values())
        xs = [x for (x, _y), v in cells.items() for _ in range(v)]
        dx_cnt = collections.Counter(dxs)
        exp_h = math.exp(entropy_cells(cells))
        hot = max(cells.values())
        stat[key] = dict(builds=n_build, games=len(valid_rows),
                         mean_dx=(sum(dxs) / len(dxs)) if dxs else None,
                         dx_hist={int(k): v for k, v in sorted(dx_cnt.items())},
                         dx0_pct=(100.0 * dx_cnt.get(0, 0) / len(dxs)) if dxs else None,
                         exp_h=exp_h, n_cells=len(cells), hot_pct=100.0 * hot / tot,
                         x_hist={int(k): v for k, v in sorted(collections.Counter(xs).items())},
                         raw_x_by_seat={s: {int(k): v for k, v in sorted(c.items())}
                                        for s, c in raw_x.items()})
        print(f"\n[{key}] 建塔 {n_build} 次（{len(valid_rows)} 局，{n_build / max(1, len(valid_rows)):.1f}/局）")
        print(f"  归一 x: mean {sum(xs) / len(xs):.2f}  p10 {pct(xs, 0.10):.1f} / "
              f"p50 {pct(xs, 0.5):.1f} / p90 {pct(xs, 0.90):.1f}")
        print("  归一 x 直方图: " + "  ".join(f"x={k}:{v}({100.0 * v / tot:.1f}%)"
                                              for k, v in sorted(collections.Counter(xs).items())))
        if dxs:
            print(f"  **dx=0 占比 {100.0 * dx_cnt.get(0, 0) / len(dxs):.1f}%**  "
                  f"dx 均值 {sum(dxs) / len(dxs):.2f}  dx 直方图: "
                  + "  ".join(f"{k}:{100.0 * v / len(dxs):.1f}%" for k, v in sorted(dx_cnt.items())))
        print(f"  有效落点 exp(H) = {exp_h:.2f}；出现过的格数 {len(cells)}；"
              f"最热单格占比 {100.0 * hot / tot:.2f}%")

    # ── 逐决策墙钟（MVS_DEC_LAT=1）──────────────────────────────────────
    print("\n=== 逐决策墙钟（MVS_DEC_LAT=1；3s/手 那条规则的实测读数）===")
    lat_stat = {}
    for key, seat_of in (("A 侧", lambda r: r["a_seat"]), ("B 侧", lambda r: 1 - r["a_seat"])):
        p95s, p50s, maxs, ns = [], [], [], 0
        for r in valid_rows:
            d = r["lat"].get(seat_of(r))
            if d:
                p95s.append(d["p95"])
                p50s.append(d["p50"])
                maxs.append(d["max"])
                ns += d["n"]
        if not p95s:
            print(f"  [{key}] 没有 [lat] 行（MVS_DEC_LAT 没开？）")
            continue
        lat_stat[key] = dict(games=len(p95s), decisions=ns,
                             p50_med=pct(p50s, 0.5), p95_med=pct(p95s, 0.5),
                             p95_max=max(p95s), max_dec=max(maxs))
        print(f"  [{key}] {len(p95s)} 局 / 每局 n≈{ns // max(1, len(p95s))} 手："
              f"p50 中位 {pct(p50s, 0.5):.0f}ms；**p95 中位 {pct(p95s, 0.5):.0f}ms（最差局 {max(p95s):.0f}ms）**；"
              f"单次最慢 {max(maxs):.0f}ms")

    # ── 判据（只有镜像批次才有"要不要打亚军"这条判据）─────────────────────
    if args.mirror_dir:
        print("\n=== 判据 ===")
        valid_rows = [r for r in rows if r["valid"]]
        if valid_rows:
            m_dh = (sum(dh) / len(dh)) if dh else float("nan")
            print(f"  A 胜率 {wr:.1f}% ≥ 40% ? {'✅ 是' if wr >= 40.0 else '❌ 否'}"
                  f"；Δhp {m_dh:+.2f} ≥ −2 ? {'✅ 是' if m_dh >= -2 else '❌ 否'}")
            print("  ⇒ " + ("**A（random）不弱** ⇒ 按任务书去打亚军 16 局"
                            if (wr >= 40.0 or m_dh >= -2)
                            else "**A（random）明显更弱** ⇒ 不建议切换部署默认"))
            if n_val < 16:
                print(f"  ⚠️ 样本不足（n={n_val} < 16）")

    if args.json:
        out = ROOT / args.json
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(layout=layout, n_all=n_all, n_valid=n_val, a_wins=wins, a_losses=losses,
                       a_winrate=wr, verdicts=dict(collections.Counter(r["verdict"] for r in rows)),
                       illegal_lines=sum(r["illegal_lines"] for r in rows),
                       dhp_mean=(sum(dh) / len(dh)) if dh else None,
                       dhp_se=(math.sqrt(sum((v - sum(dh) / len(dh)) ** 2 for v in dh)
                                         / (len(dh) - 1)) / math.sqrt(len(dh))) if len(dh) > 1 else None,
                       by_seat={str(s): dict(w=sum(1 for r in valid_rows if r["a_seat"] == s and r["a_win"]),
                                             n=sum(1 for r in valid_rows if r["a_seat"] == s))
                                for s in (0, 1)},
                       build=stat, latency=lat_stat,
                       games=[{k: v for k, v in r.items() if k != "builds"} for r in rows])
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[json] → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
