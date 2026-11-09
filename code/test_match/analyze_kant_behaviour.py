"""K_ANT-only 镜像 A/B 的行为/基地血/杀蚁观测（2026-11-08）。

对两个 dump 目录（A=K=0，B=K_ANT=k, K_HP=0，双方 per-decision v3 + 完整树 + 每节点 state）：

* **行为**：中选候选里 闪电(21)/拆塔(13)/建塔(11)/HOLD 的比例；
* **基地血轨迹**：用每次决策的 `root_state.base_hp[我方]`，按"对局进度 4 等分"给均值 + 斜率
  （斜率 = (末值−首值)/回合跨度；负得越快说明崩得越快）；
* **蚂蚁**：`root_state.n_ants[我方/敌方]` 的均值（敌方蚂蚁均值低 ⇒ 杀得多/压制得狠）；
* **needy 里"拆塔→闪电"占比**：从树里取（拆塔候选赢 且 其贪婪子树路径出现 op_type 21）；
* 每局一行，再给两臂的均值对比。

用法：
    python code/test_match/analyze_kant_behaviour.py \
        --a <g>/dump_a --b <g>/dump_b --label-b "K_ANT=0.05"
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


def scan(path: Path):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    per_game = []
    for f in files:
        decs = []
        for ln in f.open(encoding="utf-8", errors="replace"):
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            decs.append(d)
        if not decs:
            continue
        decs.sort(key=lambda d: int(d.get("round", 0)))
        n = len(decs)
        n_l = n_d = n_b = n_h = 0
        hp, eps, eant, mant = [], [], [], []
        needy = needy_dl = 0
        for d in decs:
            p = int(d.get("player", -1))
            if p not in (0, 1):
                continue
            rs = d.get("root_state") or {}
            hps = rs.get("base_hp") or [0, 0]
            hp.append(int(hps[p]))
            eps.append(int(d.get("round", 0)))
            na = rs.get("n_ants") or [0, 0]
            mant.append(int(na[p]))
            eant.append(int(na[1 - p]))
            ch = next((c for c in (d.get("cands") or []) if c.get("chosen")), None)
            ops = [int(x[0]) for x in ((ch or {}).get("bundle") or [])]
            if not ops:
                n_h += 1
            if LIGHT in ops:
                n_l += 1
            if DOWN in ops:
                n_d += 1
            if BUILD in ops:
                n_b += 1
            # needy + 拆塔→闪电（从树里取）
            cd = (rs.get("cd_light") or [0, 0])
            coins = (rs.get("coins") or [0, 0])
            tree = None
            for c in (d.get("cands") or []):
                if c.get("tree"):
                    tree = c["tree"]
                    break
            if tree and int(cd[p]) == 0 and int(coins[p]) < 90:
                needy += 1
                kids = {}
                for e in (tree.get("edges") or []):
                    kids.setdefault(int(e["parent"]), []).append(e)
                cand = {}
                for e in kids.get(0, []):
                    cn = int(e.get("n") or 0)
                    if cn <= 0:
                        continue
                    cls = int(e["cls"])
                    ops_c = [int(x[0]) for x in (e.get("op") or [])]
                    light = False
                    cur = int(e["child"]) if e.get("child") is not None else None
                    g = 0
                    while cur is not None and g < 32:
                        g += 1
                        subs = [x for x in kids.get(cur, []) if int(x.get("n") or 0) > 0]
                        if not subs:
                            break
                        best = max(subs, key=lambda x: float(x.get("w") or 0)
                                   / max(1, int(x.get("n") or 1)))
                        if LIGHT in [int(y[0]) for y in (best.get("op") or [])]:
                            light = True
                            break
                        cur = int(best["child"]) if best.get("child") is not None else None
                    cand[cls] = dict(q=float(e.get("w") or 0) / cn, ops=ops_c, light=light)
                if cand:
                    bd = max(cand.items(), key=lambda kv: kv[1]["q"])
                    if DOWN in bd[1]["ops"]:
                        if bd[1]["light"]:
                            needy_dl += 1
        if not hp:
            continue
        span = max(1, eps[-1] - eps[0])
        q = max(1, len(hp) // 4)
        per_game.append(dict(
            file=f.name, n=n,
            rate_light=100.0 * n_l / n, rate_down=100.0 * n_d / n,
            rate_build=100.0 * n_b / n, rate_hold=100.0 * n_h / n,
            hp_first=hp[0], hp_last=hp[-1],
            hp_q=[STATS.mean(hp[i * q:(i + 1) * q]) for i in range(4)],
            hp_slope=(hp[-1] - hp[0]) / span,
            enemy_ants=STATS.mean(eant), my_ants=STATS.mean(mant),
            needy=needy,
            needy_dl_pct=(100.0 * needy_dl / needy if needy else float("nan")),
        ))
    return per_game


def summarize(games, label):
    def m(k):
        v = [g[k] for g in games if g[k] == g[k]]
        return STATS.mean(v) if v else float("nan")

    print(f"\n[{label}] {len(games)} 局")
    print(f"  决策数 {m('n'):.0f} | 闪电 {m('rate_light'):.2f}% | 拆塔 {m('rate_down'):.2f}% "
          f"| 建塔 {m('rate_build'):.2f}% | HOLD {m('rate_hold'):.2f}%")
    print(f"  基地血 首 {m('hp_first'):.1f} → 末 {m('hp_last'):.1f} | 斜率 {m('hp_slope'):+.3f}/回合"
          f" | 四段 {['%.1f' % x for x in [STATS.mean([g['hp_q'][i] for g in games]) for i in range(4)]]}")
    print(f"  蚂蚁均值：我方 {m('my_ants'):.2f} / 敌方 {m('enemy_ants'):.2f}")
    nd = [g for g in games if g["needy"] > 0]
    if nd:
        print(f"  needy 决策 {STATS.mean([g['needy'] for g in nd]):.0f}/局；"
              f"其中'拆塔→闪电'占比 {STATS.mean([g['needy_dl_pct'] for g in nd]):.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="K=0")
    ap.add_argument("--label-b", default="B")
    a = ap.parse_args()
    pa = Path(a.a)
    pa = pa if pa.is_absolute() else (REPO / pa)
    pb = Path(a.b)
    pb = pb if pb.is_absolute() else (REPO / pb)
    A, B = scan(pa), scan(pb)
    summarize(A, a.label_a)
    summarize(B, a.label_b)

    print("\n===== 差值（B − A）=====")
    def d(k):
        va = [g[k] for g in A if g[k] == g[k]]
        vb = [g[k] for g in B if g[k] == g[k]]
        return (STATS.mean(vb) - STATS.mean(va)) if va and vb else float("nan")
    for k, nm, fmt in (("rate_light", "闪电率(pp)", "{:+.2f}"),
                       ("rate_down", "拆塔率(pp)", "{:+.2f}"),
                       ("rate_build", "建塔率(pp)", "{:+.2f}"),
                       ("rate_hold", "HOLD率(pp)", "{:+.2f}"),
                       ("hp_last", "最终基地血", "{:+.2f}"),
                       ("hp_slope", "基地血斜率", "{:+.4f}"),
                       ("enemy_ants", "敌方蚂蚁均值", "{:+.3f}"),
                       ("my_ants", "我方蚂蚁均值", "{:+.3f}"),
                       ("needy_dl_pct", "'拆塔→闪电'占比(pp)", "{:+.2f}")):
        print(f"  {nm:<20}{fmt.format(d(k))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
