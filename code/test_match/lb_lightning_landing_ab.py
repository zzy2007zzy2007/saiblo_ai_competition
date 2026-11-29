# -*- coding: utf-8 -*-
"""**闪电落点真对局 A/B**：A = 网络 argmax（`lb_lightning_net.py`）vs B = 规则敌蚁最多格
（`lb_lightning_rule.py`）。除"落点怎么选"以外，两臂的代码**逐字相同**（同一个共享内核
`lb_lightning_common.py`；`--selftest` 负责证明这一点）。

为什么要这个实验：`docs/e3_landing_probe_20261117.md` 的落点探针用 idle 落点口径
（动态范围只有 ±0.5 HP），读出 rule +4.388 / net +4.000 HP —— **那个口径不可信**。
这里直接拿**真对局胜负**当裁判。

对局循环 = `GameStateFacade.initial(seed)` + 两臂轮流决策 + `advance_round`
（与 `code/test_match/match_via_sdk.py` 的裁判、`fast_arena.py` 的循环**同一个 pybind C++ 引擎**）。
不跑搜索（每决策只有一次前向/一次规则打分）⇒ 单局亚秒级 ⇒ 几十局只要分钟级。

座位约定（与仓库其它 A/B 一致）：**A = 挑战臂 = net**，B = 规则臂。
`--paired-sides`（默认）：每个 seed 打 2 局（A 坐 0 / A 坐 1）⇒ 消掉先手/对称偏差。
A 胜率 > 50% ⇒ 网络更好。

用法：
    python code/test_match/lb_lightning_landing_ab.py --selftest
    python code/test_match/lb_lightning_landing_ab.py --seeds 64 --workers 4 \\
        --out training_history/runs/lb_lightning_landing
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lb_lightning_common as C   # noqa: E402


# ══════════════════════════════════════════════════════════════════════════
# worker（spawn：每个进程各自懒加载位置网）
# ══════════════════════════════════════════════════════════════════════════
def _job(args):
    seed, a_seat = args
    import lb_lightning_net as net_arm
    import lb_lightning_rule as rule_arm
    return C.play_game(seed, a_seat, net_arm, rule_arm)


def _binom_two_sided(k: int, n: int) -> float:
    """精确二项两尾 p（H0: p=0.5）。"""
    if n <= 0:
        return 1.0
    def _pmf(i):
        return math.comb(n, i) * (0.5 ** n)
    obs = _pmf(k)
    return float(min(1.0, sum(_pmf(i) for i in range(n + 1) if _pmf(i) <= obs + 1e-12)))


# ══════════════════════════════════════════════════════════════════════════
# 汇总
# ══════════════════════════════════════════════════════════════════════════
def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    wins = sum(1 for r in rows if r["win_a"])
    loss = sum(1 for r in rows if (not r["win_a"]) and r["winner"] is not None)
    draws = n - wins - loss
    lo, hi = C.wilson_ci(wins, n)

    # 配对：同一 seed 的两局（座位互换）先平均，再以 seed 为单位统计
    by_seed: dict[int, list[dict]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)
    d_seed = [statistics.mean(x["margin_a"] for x in v) for v in by_seed.values()]
    m, half, se = C.mean_ci(d_seed)
    pos = sum(1 for d in d_seed if d > 0)
    neg = sum(1 for d in d_seed if d < 0)
    zer = len(d_seed) - pos - neg

    def _arm_mean(key, arm):
        xs = [r[arm][key] for r in rows]
        return float(statistics.mean(xs)) if xs else 0.0

    casts_a, casts_b = _arm_mean("casts", "A"), _arm_mean("casts", "B")
    kills_a, kills_b = _arm_mean("kills_lo", "A"), _arm_mean("kills_lo", "B")
    kills_hi_a, kills_hi_b = _arm_mean("kills_hi", "A"), _arm_mean("kills_hi", "B")
    gate_a, gate_b = _arm_mean("gate_open", "A"), _arm_mean("gate_open", "B")
    casts_rel = (abs(casts_a - casts_b) / max((casts_a + casts_b) / 2.0, 1e-9))

    # 落点分布（按座位镜像归一到"我方视角"：座位 1 的 x → 18-x，两侧基地方向一致）
    from SDK.utils.constants import MAP_SIZE

    def _norm_cell(seat, x, y):
        return (int(x), int(y)) if seat == 0 else (int(MAP_SIZE - 1 - x), int(y))

    dist: dict[str, dict] = {"A": {}, "B": {}}
    for r in rows:
        for arm in ("A", "B"):
            for x, y in r[arm]["cells"]:
                k = "%d,%d" % _norm_cell(r[arm]["seat"], x, y)
                dist[arm][k] = dist[arm].get(k, 0) + 1

    def _top(d, k=8):
        return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    # 机制核对：击杀多的一方是不是赢的一方？座位有没有偏？
    kills_diff = [r["A"]["kills_lo"] - r["B"]["kills_lo"] for r in rows]
    agree = sum(1 for r in rows
                if (r["margin_a"] > 0) == (r["A"]["kills_lo"] > r["B"]["kills_lo"]))
    seat_split = {}
    for seat in (0, 1):
        xs = [r["margin_a"] for r in rows if r["a_seat"] == seat]
        if xs:
            w = sum(1 for r in rows if r["a_seat"] == seat and r["win_a"])
            mm, mh, _ = C.mean_ci(xs)
            seat_split[str(seat)] = dict(n=len(xs), a_wins=w,
                                         a_win_rate=w / len(xs),
                                         win_ci95=list(C.wilson_ci(w, len(xs))),
                                         mean_margin=mm, margin_ci95_half=mh)

    out = dict(
        n_games=n, n_seeds=len(by_seed),
        kills_per_cast=dict(A=kills_a / max(casts_a, 1e-9), B=kills_b / max(casts_b, 1e-9)),
        kills_winner_agreement=(agree / n if n else 0.0),
        margin_a_when_A_kills_more=(float(statistics.mean(
            [r["margin_a"] for r in rows if r["A"]["kills_lo"] > r["B"]["kills_lo"]])) if any(
            r["A"]["kills_lo"] > r["B"]["kills_lo"] for r in rows) else 0.0),
        margin_a_when_B_kills_more=(float(statistics.mean(
            [r["margin_a"] for r in rows if r["B"]["kills_lo"] > r["A"]["kills_lo"]])) if any(
            r["B"]["kills_lo"] > r["A"]["kills_lo"] for r in rows) else 0.0),
        kills_diff_mean=float(statistics.mean(kills_diff)),
        seat_split=seat_split,
        a_wins=wins, b_wins=loss, draws=draws,
        a_win_rate=(wins / n if n else 0.0),
        win_ci95=[lo, hi],
        rounds_mean=float(statistics.mean(r["rounds"] for r in rows)),
        ms_mean=float(statistics.mean(r["ms"] for r in rows)),
        dhcp_paired=dict(mean=m, ci95_half=half, se=se,
                         pos=pos, neg=neg, zero=zer,
                         binom_p=_binom_two_sided(max(pos, neg), pos + neg)),
        dhcp_overall=float(statistics.mean(r["margin_a"] for r in rows)),
        casts_per_game=dict(A=casts_a, B=casts_b, rel_diff=casts_rel),
        kills_lo_per_game=dict(A=kills_a, B=kills_b),
        kills_hi_per_game=dict(A=kills_hi_a, B=kills_hi_b),
        gate_open_per_game=dict(A=gate_a, B=gate_b),
        coins_end_mean=dict(A=_arm_mean("coins_end", "A"), B=_arm_mean("coins_end", "B")),
        n_hit_at_cast=dict(A=_arm_mean("n_hit", "A"), B=_arm_mean("n_hit", "B")),
        dist_own_base=dict(A=_arm_mean("dist_own", "A"), B=_arm_mean("dist_own", "B")),
        dist_foe_base=dict(A=_arm_mean("dist_foe", "A"), B=_arm_mean("dist_foe", "B")),
        bad_cell=dict(A=sum(r["A"]["bad_cell"] for r in rows),
                      B=sum(r["B"]["bad_cell"] for r in rows)),
        engine_reject=dict(A=sum(r["A"]["engine_reject"] for r in rows),
                           B=sum(r["B"]["engine_reject"] for r in rows)),
        landing_top=dict(A=_top(dist["A"]), B=_top(dist["B"])),
        landing_distinct=dict(A=len(dist["A"]), B=len(dist["B"])),
    )
    return out


def report(s: dict) -> str:
    L = []
    L.append("=" * 78)
    L.append("闪电落点 A/B（真对局）：A = net(argmax)  vs  B = rule(敌蚁最多格)")
    L.append("=" * 78)
    L.append(f"局数 {s['n_games']}（{s['n_seeds']} seed × 2 座位）｜"
             f"终局回合 {s['rounds_mean']:.1f}｜单局 {s['ms_mean']:.0f} ms")
    L.append("")
    L.append("── ① 胜负 / 血量 ────────────────────────────────────────────────")
    L.append(f"A(net) 胜率 = {s['a_wins']}/{s['n_games']} = {s['a_win_rate']*100:.1f}%  "
             f"Wilson95% CI [{s['win_ci95'][0]*100:.1f}%, {s['win_ci95'][1]*100:.1f}%]")
    L.append(f"B(rule) 胜 {s['b_wins']}，平 {s['draws']}")
    d = s["dhcp_paired"]
    L.append(f"Δhp(A−B) 配对（seed 为单位，n={s['n_seeds']}）= {d['mean']:+.2f} "
             f"± {d['ci95_half']:.2f} (95%CI, se={d['se']:.2f})；"
             f"符号 +{d['pos']}/-{d['neg']}/={d['zero']}，二项 p={d['binom_p']:.4f}")
    L.append(f"Δhp 逐局均值 = {s['dhcp_overall']:+.2f}")
    L.append("")
    L.append("── ② 闪电机会 / 击杀（两臂必须机会均等） ──────────────────────")
    c = s["casts_per_game"]
    L.append(f"闪电次数/局 ： A(net) {c['A']:.2f}   B(rule) {c['B']:.2f}   "
             f"相对差 {c['rel_diff']*100:.1f}%")
    L.append(f"门控打开/局 ： A {s['gate_open_per_game']['A']:.2f}   "
             f"B {s['gate_open_per_game']['B']:.2f}（= 能放却没放的检查基准）")
    k = s["kills_lo_per_game"]
    kh = s["kills_hi_per_game"]
    L.append(f"闪电击杀/局 ： A {k['A']:.2f} (上界 {kh['A']:.2f})   "
             f"B {k['B']:.2f} (上界 {kh['B']:.2f})")
    L.append(f"落点命中数/次（半径3内敌蚁）： A {s['n_hit_at_cast']['A']:.2f}   "
             f"B {s['n_hit_at_cast']['B']:.2f}")
    L.append(f"到己方基地距离/次： A {s['dist_own_base']['A']:.1f}   "
             f"B {s['dist_own_base']['B']:.1f}｜到敌方基地： "
             f"A {s['dist_foe_base']['A']:.1f}   B {s['dist_foe_base']['B']:.1f}")
    L.append(f"终局金币： A {s['coins_end_mean']['A']:.0f}   B {s['coins_end_mean']['B']:.0f}")
    L.append(f"选到非法格： {s['bad_cell']}｜引擎拒收： {s['engine_reject']}")
    L.append("")
    L.append("── ②b 机制核对 ────────────────────────────────────────────────")
    L.append(f"每次闪电击杀： A {s['kills_per_cast']['A']:.2f}   B {s['kills_per_cast']['B']:.2f}"
             f"（击杀差 A−B 均值 {s['kills_diff_mean']:+.2f}/局）")
    L.append(f"「击杀多的一方 = 赢的一方」占比 {s['kills_winner_agreement']*100:.1f}%；"
             f"A 击杀更多时 Δhp {s['margin_a_when_A_kills_more']:+.2f}，"
             f"B 击杀更多时 Δhp {s['margin_a_when_B_kills_more']:+.2f}")
    L.append("座位拆分：" + "；".join(
        f"a_seat={k} n={v['n']} A 胜率={v['a_win_rate']*100:.1f}%"
        f"[{v['win_ci95'][0]*100:.1f}%,{v['win_ci95'][1]*100:.1f}%] "
        f"Δhp={v['mean_margin']:+.2f}±{v['margin_ci95_half']:.2f}"
        for k, v in s["seat_split"].items()))
    L.append("")
    L.append("── ③ 落点分布（座位归一，top8） ─────────────────────────────────")
    for arm in ("A", "B"):
        L.append(f"{arm}: 不同格 {s['landing_distinct'][arm]} 个；"
                 f"top = " + ", ".join(f"({k})×{v}" for k, v in s["landing_top"][arm]))
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=64, help="seed 数（每 seed 打 2 局）")
    ap.add_argument("--start-seed", type=int, default=41000)
    ap.add_argument("--workers", type=int, default=4, help="进程数（机器上已有采集，别超过 12 总数）")
    ap.add_argument("--out", default="training_history/runs/lb_lightning_landing")
    ap.add_argument("--selftest", action="store_true", help="只跑两臂等价性/差异性证明")
    ap.add_argument("--analyze", nargs="+", default=None,
                    help="只汇总已有的 rows.jsonl（可给多个目录，例如两次独立 seed 批次合并）")
    ap.add_argument("--single-side", action="store_true", help="只打 A 坐 0（不做座位镜像）")
    a = ap.parse_args()

    if a.analyze:
        rows = []
        for d in a.analyze:
            p = Path(d) / "rows.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        print(f"[analyze] {len(rows)} 局，来自：{', '.join(a.analyze)}", flush=True)
        s = summarize(rows)
        txt = report(s)
        print(txt, flush=True)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary_combined.json").write_text(
            json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "report_combined.txt").write_text(txt + "\n", encoding="utf-8")
        print(f"\n[analyze] 已写 {out}/summary_combined.json + report_combined.txt", flush=True)
        return 0

    if a.selftest:
        t0 = time.time()
        r = C.selftest()
        print(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"[selftest] PASS（{time.time()-t0:.1f}s）—— 两臂在真对局每个决策点上"
              f"只差落点：门控/合法性/op 类型全同，{r['cells_diff']} 次选到不同格、"
              f"{r['cells_same']} 次相同")
        return 0

    jobs = []
    for i in range(a.seeds):
        seed = a.start_seed + i
        jobs.append((seed, 0))
        if not a.single_side:
            jobs.append((seed, 1))

    t0 = time.time()
    print(f"[ab] {len(jobs)} 局（{a.seeds} seed × {1 if a.single_side else 2} 座位），"
          f"workers={a.workers}", flush=True)
    rows: list[dict] = []
    if a.workers <= 1:
        for j in jobs:
            rows.append(_job(j))
            if len(rows) % 16 == 0:
                print(f"[ab] {len(rows)}/{len(jobs)} 局 {time.time()-t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(_job, jobs, chunksize=2):
                rows.append(r)
                if len(rows) % 16 == 0:
                    print(f"[ab] {len(rows)}/{len(jobs)} 局 {time.time()-t0:.0f}s", flush=True)

    s = summarize(rows)
    s["elapsed_s"] = time.time() - t0
    s["argv"] = " ".join(sys.argv)
    txt = report(s)
    print(txt, flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n[ab] 已写 {out}/rows.jsonl + summary.json + report.txt", flush=True)

    # 机会均等告警
    if s["casts_per_game"]["rel_diff"] > 0.10:
        print("!! 警告：两臂闪电次数相对差 > 10% —— 按 bug 查（共同门控下唯一正当机制是"
              "闪电击杀带来的金币反馈；看 gate_open / coins_end 是否解释了它）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
