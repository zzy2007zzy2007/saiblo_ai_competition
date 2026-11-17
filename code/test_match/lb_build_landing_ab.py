# -*- coding: utf-8 -*-
"""**建塔落点真对局 A/B**：`e3`（E3 小位置网）vs `rule`（战略序）vs `inc`（现役位置网）
vs `bs1hp<H>` / `bs1hp<H>K<K>`（**决策时现算 Δhp**，见 `docs/plan_build_s1hp_20261117.md`）。

除「落点怎么选」以外，三个臂的代码**逐字相同**（同一个共享内核 `lb_build_common.py`；
`--selftest` 负责证明这一点）。

为什么要这个实验：`docs/e3_landing_probe_20261117.md` §2.2 说得很清楚——反事实探针的
**1a 档（双方 HOLD 到终局）在建塔类上动态范围只有 ±0.5 HP**，「这个口径量不出建塔落点」。
这里把口径换成**真对局胜负**（双方都真的在建塔、真的打），直接读建塔落点的价码。

对局循环 = `GameStateFacade.initial(seed)` + 两臂轮流决策 + `advance_round`
（与 `code/test_match/match_via_sdk.py` 的裁判、`fast_arena.py` 的循环**同一个 pybind C++ 引擎**）。
不跑搜索（每决策只有一次前向 / 一次规则打分）⇒ 单局秒级。

座位约定（与仓库其它 A/B 一致）：**A = 被测试/挑战臂，B = 对照臂**。
`--paired-sides`（默认）：每个 seed 打 2 局（A 坐 0 / A 坐 1）⇒ 消掉先手/对称偏差。
A 胜率 > 50% 或 Δhp(A−B) > 0 ⇒ A 更好。

**选格重合率（本实验的关键诊断）**：每个决策点额外算一次「对面那个臂此刻会选哪一格」
但**不落子**（`play_game(shadow=True)`）⇒ 两臂在同**一批真对局状态**上配对比较选格。
`e3↔rule` 的重合率若 >95%，两臂其实在做同一件事 ⇒ 胜负就是噪声。

用法：
    python code/test_match/lb_build_landing_ab.py --selftest
    python code/test_match/lb_build_landing_ab.py --a e3 --b rule --seeds 64 --workers 2 \\
        --out training_history/runs/lb_build_e3_vs_rule
    python code/test_match/lb_build_landing_ab.py --analyze <dir1> [<dir2>] --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lb_build_common as C                                        # noqa: E402
from lb_lightning_landing_ab import _binom_two_sided               # noqa: E402

ARMS = ("e3", "rule", "inc")            # 任务书的三臂
ARMS_EXTRA = ("rule_off1",)             # 补充臂（回答"首塔选错今天还成立吗"）
# 现算 Δhp 臂（决策时 clone rollout；`docs/plan_build_s1hp_20261117.md`）：
#   `bs1hp<H>`（K=1）/ `bs1hp<H>K<K>`（K 条 RNG 偏移平均）—— 这两个是**实例**臂，
#   每局一个新实例（每局统计各自归集），由 `make_arm(spec, seed=...)` 造。
ARMS_S1HP = ("bs1hp<H>", "bs1hp<H>K<K>", "bs1hp<H>sel12")
_BS1HP_RE = re.compile(r"^bs1hp(\d+)(?:k(\d+))?(sel12)?$")   # bs1hp32 / bs1hp32k8 / bs1hp32sel12
_BS1HP_ALT_RE = re.compile(r"^bs1hpk(\d+)x(\d+)(sel12)?$")   # bs1hpk32x8（任务书写法）


# ══════════════════════════════════════════════════════════════════════════
# 臂解析
# ══════════════════════════════════════════════════════════════════════════
def parse_s1hp_spec(spec: str):
    """`bs1hp<H>` / `bs1hp<H>K<K>` / `bs1hpK<H>x<K>`，任一可加 `sel12` 后缀（训练语料那 12 格）
    → `(horizon, n_off, cells_mode)`；不是 s1hp 臂 ⇒ None。"""
    s = spec.strip().lower()
    m = _BS1HP_RE.match(s) or _BS1HP_ALT_RE.match(s)
    if not m:
        return None
    mode = "train12" if (s.endswith("sel12")) else "all"
    return int(m.group(1)), int(m.group(2) or 1), mode


def make_arm(spec: str, seed: int = 0):
    spec = spec.strip().lower()
    if spec == "e3":
        import lb_build_e3 as m
        return m
    if spec == "rule":
        import lb_build_rule as m
        return m
    if spec == "inc":
        import lb_build_inc as m
        return m
    if spec == "rule_off1":
        import lb_build_rule_off1 as m
        return m
    hk = parse_s1hp_spec(spec)
    if hk is not None:
        import lb_build_s1hp as m
        h, k, mode = hk
        return m.make_arm(horizon=h, n_off=k, topk=m.TOPK_DEFAULT, seed=int(seed),
                          cells_mode=(m.CELLS_TRAIN12 if mode == "train12" else m.CELLS_ALL))
    raise SystemExit(f"未知臂名 {spec!r}（可选 {' / '.join(ARMS + ARMS_EXTRA + ARMS_S1HP)}）")


# ══════════════════════════════════════════════════════════════════════════
# worker（spawn：每个进程各自懒加载网络 / 各自切 rng 变体）
# ══════════════════════════════════════════════════════════════════════════
def _job(args):
    seed, a_seat, a_spec, b_spec, ch, shadow, arm_stats = args
    arm_a = make_arm(a_spec, seed=int(seed))
    arm_b = make_arm(b_spec, seed=int(seed))
    return C.play_game(int(seed), int(a_seat), arm_a, arm_b, shadow=bool(shadow),
                       ch=int(ch), arm_stats=bool(arm_stats))


# ══════════════════════════════════════════════════════════════════════════
# 汇总
# ══════════════════════════════════════════════════════════════════════════
def _agg_arm_stats(rows: list[dict], arm: str):
    """把「有 `snapshot()` 的臂」（= 现算 Δhp 臂）的每局统计池化。

    返回 `None` 表示这一侧没有这种臂（`rule`/`e3`/`inc` 都是模块臂）。
    """
    ss = []
    for r in rows:
        a = r[arm].get("arm_stats")
        if isinstance(a, dict) and "error" not in a and int(a.get("n_dec", 0)) > 0:
            ss.append(a)
    if not ss:
        return None
    n_dec = sum(int(s["n_dec"]) for s in ss)
    d_n = sum(int(s["d_n"]) for s in ss)
    d_sum = sum(float(s.get("d_sum", s["d_mean"] * s["d_n"])) for s in ss)
    d_sq = sum(float(s.get("d_sqsum", 0.0)) for s in ss)
    mean = (d_sum / d_n) if d_n else 0.0
    sd = (max(0.0, d_sq / d_n - mean * mean) ** 0.5) if d_n else 0.0
    t_list = [x for s in ss for x in s.get("t_ms_list", [])]
    t_list.sort()

    def _pct(xs, q):
        if not xs:
            return 0.0
        i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
        return float(xs[i])

    def _w(key):
        return sum(float(s[key]) * int(s["n_dec"]) for s in ss) / n_dec if n_dec else 0.0

    return dict(
        name=ss[0]["name"], horizon=ss[0]["horizon"], n_off=ss[0]["n_off"],
        topk=ss[0]["topk"], rng_used=bool(ss[0].get("rng_used")),
        cells_mode=str(ss[0].get("cells_mode", "all")),
        n_sampled_per_dec=((sum(int(s.get("n_sampled", 0)) for s in ss) / n_dec)
                           if n_dec else 0.0),
        n_drop_illegal=int(sum(int(s.get("n_drop_illegal", 0)) for s in ss)),
        n_games=len(ss), n_dec=n_dec,
        n_dec_per_game=n_dec / len(ss),
        n_cells_mean=_w("n_cells_mean"), n_rollout=int(sum(int(s["n_rollout"]) for s in ss)),
        n_rollout_per_dec=((sum(int(s["n_rollout"]) for s in ss) / n_dec) if n_dec else 0.0),
        n_empty=int(sum(int(s["n_empty"]) for s in ss)),
        n_no_score=int(sum(int(s["n_no_score"]) for s in ss)),
        apply_fail=int(sum(int(s["apply_fail"]) for s in ss)),
        n_same_rule=int(sum(int(s["n_same_rule"]) for s in ss)),
        same_rule_rate=(sum(int(s["n_same_rule"]) for s in ss) / n_dec if n_dec else 0.0),
        same_rule_ci95=list(C.wilson_ci(sum(int(s["n_same_rule"]) for s in ss), n_dec)) if n_dec else [0, 0],
        n_tie_max=int(sum(int(s["n_tie_max"]) for s in ss)),
        tie_max_rate=(sum(int(s["n_tie_max"]) for s in ss) / n_dec if n_dec else 0.0),
        n_tie_all=int(sum(int(s["n_tie_all"]) for s in ss)),
        tie_all_rate=(sum(int(s["n_tie_all"]) for s in ss) / n_dec if n_dec else 0.0),
        n_pos_best=int(sum(int(s["n_pos_best"]) for s in ss)),
        pos_best_rate=(sum(int(s["n_pos_best"]) for s in ss) / n_dec if n_dec else 0.0),
        d_mean=float(mean), d_sd=float(sd), d_n=int(d_n),
        d_nonzero=int(sum(int(s["d_nonzero"]) for s in ss)),
        d_nonzero_rate=(sum(int(s["d_nonzero"]) for s in ss) / d_n if d_n else 0.0),
        d_min=float(min(s["d_min"] for s in ss)),
        d_max=float(max(s["d_max"] for s in ss)),
        d_best_mean=float(sum(float(s["d_best_mean"]) * int(s["n_dec"]) for s in ss) / n_dec) if n_dec else 0.0,
        spread_mean=_w("spread_mean"),
        n_distinct_mean=_w("n_distinct_mean"),
        hold_mean=_w("hold_mean"),
        t_ms_mean=(sum(t_list) / len(t_list) if t_list else 0.0),
        t_ms_p50=_pct(t_list, 0.50), t_ms_p95=_pct(t_list, 0.95),
        t_ms_max=(max(t_list) if t_list else 0.0),
        t_ms_per_game=(sum(t_list) / len(ss) if ss else 0.0),
        t_pre_ms_mean=_w("t_pre_ms_mean"), t_roll_ms_mean=_w("t_roll_ms_mean"),
    )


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

    def _arm_mean(key, arm):
        xs = [r[arm][key] for r in rows]
        return float(statistics.mean(xs)) if xs else 0.0

    def _arm_sum(key, arm):
        return float(sum(r[arm][key] for r in rows))

    builds_a, builds_b = _arm_mean("builds", "A"), _arm_mean("builds", "B")
    builds_rel = abs(builds_a - builds_b) / max((builds_a + builds_b) / 2.0, 1e-9)

    # 落点分布（按座位镜像归一到「我方视角」：座位 1 的 x → 18-x，两侧基地方向一致）
    from SDK.utils.constants import MAP_SIZE

    def _norm_cell(seat, x, y):
        return (int(x), int(y)) if int(seat) == 0 else (int(MAP_SIZE - 1 - x), int(y))

    dist: dict[str, dict] = {"A": {}, "B": {}}
    sdist: dict[str, dict] = {"A": {}, "B": {}}
    for r in rows:
        for arm in ("A", "B"):
            seat = r[arm]["seat"]
            for x, y in r[arm]["cells"]:
                k = "%d,%d" % _norm_cell(seat, x, y)
                dist[arm][k] = dist[arm].get(k, 0) + 1
            for x, y in r[arm]["shadow_cells"]:
                k = "%d,%d" % _norm_cell(seat, x, y)
                sdist[arm][k] = sdist[arm].get(k, 0) + 1

    def _top(d, k=8):
        return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    # 选格重合率：**同一决策点、同一座位**上，「对手臂（影子）会选哪一格」 vs 「本臂实际落子」
    #   `A` 桶 = A 的决策点（座位 a_seat），那里影子算的是 B；`B` 桶反之。两桶都是 A↔B 的比较。
    ov = {}
    tot_cmp = tot_same = tot_dec = 0
    for arm in ("A", "B"):
        cmp_n = int(_arm_sum("shadow_cmp", arm))
        same = int(_arm_sum("shadow_same", arm))
        other = "B" if arm == "A" else "A"
        other_name = (rows[0]["B"]["arm"] if arm == "A" else rows[0]["A"]["arm"])
        ov[arm] = dict(dec_at=arm, shadow_arm=other_name, n_dec=int(_arm_sum("shadow_n", arm)),
                       n_cmp=cmp_n, n_same=same,
                       rate=(same / cmp_n if cmp_n else 0.0),
                       ci95=list(C.wilson_ci(same, cmp_n)) if cmp_n else [0.0, 0.0])
        _ = other
        tot_cmp += cmp_n
        tot_same += same
        tot_dec += int(_arm_sum("shadow_n", arm))
    ov["pooled"] = dict(dec_at="A+B", shadow_arm=f"{rows[0]['A']['arm']}↔{rows[0]['B']['arm']}",
                        n_dec=tot_dec, n_cmp=tot_cmp, n_same=tot_same,
                        rate=(tot_same / tot_cmp if tot_cmp else 0.0),
                        ci95=list(C.wilson_ci(tot_same, tot_cmp)) if tot_cmp else [0.0, 0.0])

    # 耗时
    def _dec_ms(arm):
        tot = _arm_sum("dec_ms_sum", arm)
        nd = _arm_sum("n_dec", arm)
        return dict(mean_ms=(tot / nd if nd else 0.0),
                    p50_ms=_arm_mean("dec_ms_p50", arm),
                    p95_ms=_arm_mean("dec_ms_p95", arm))

    def _sh_ms(arm):
        tot = _arm_sum("shadow_ms_sum", arm)
        nd = _arm_sum("shadow_ms_n", arm)
        return (tot / nd) if nd else 0.0

    seat_split = {}
    for seat in (0, 1):
        xs = [r["margin_a"] for r in rows if r["a_seat"] == seat]
        if xs:
            w = sum(1 for r in rows if r["a_seat"] == seat and r["win_a"])
            mm, mh, _ = C.mean_ci(xs)
            seat_split[str(seat)] = dict(n=len(xs), a_wins=w, a_win_rate=w / len(xs),
                                         win_ci95=list(C.wilson_ci(w, len(xs))),
                                         mean_margin=mm, margin_ci95_half=mh)

    return dict(
        n_games=n, n_seeds=len(by_seed), a_arm=rows[0]["A"]["arm"], b_arm=rows[0]["B"]["arm"],
        build_ch=int(rows[0].get("ch", C.BUILD_CH)),
        s1hp_stats=dict(A=_agg_arm_stats(rows, "A"), B=_agg_arm_stats(rows, "B")),
        a_wins=wins, b_wins=loss, draws=draws,
        a_win_rate=(wins / n if n else 0.0), win_ci95=[lo, hi],
        rounds_mean=float(statistics.mean(r["rounds"] for r in rows)),
        ms_mean=float(statistics.mean(r["ms"] for r in rows)),
        dhcp_paired=dict(mean=m, ci95_half=half, se=se,
                         pos=sum(1 for d in d_seed if d > 0),
                         neg=sum(1 for d in d_seed if d < 0),
                         zero=sum(1 for d in d_seed if d == 0),
                         binom_p=_binom_two_sided(
                             max(sum(1 for d in d_seed if d > 0),
                                 sum(1 for d in d_seed if d < 0)),
                             sum(1 for d in d_seed if d != 0))),
        dhcp_overall=float(statistics.mean(r["margin_a"] for r in rows)),
        hp_end_mean=dict(
            A=float(statistics.mean(r["hp"][r["a_seat"]] for r in rows)),
            B=float(statistics.mean(r["hp"][1 - r["a_seat"]] for r in rows))),
        builds_per_game=dict(A=builds_a, B=builds_b, rel_diff=builds_rel),
        gate_open_per_game=dict(A=_arm_mean("gate_open", "A"), B=_arm_mean("gate_open", "B")),
        n_dec_per_game=dict(A=_arm_mean("n_dec", "A"), B=_arm_mean("n_dec", "B")),
        towers_end=dict(A=_arm_mean("towers_end", "A"), B=_arm_mean("towers_end", "B")),
        coins_spent=dict(A=_arm_mean("coins_spent", "A"), B=_arm_mean("coins_spent", "B")),
        coins_end_mean=dict(A=_arm_mean("coins_end", "A"), B=_arm_mean("coins_end", "B")),
        dist_own_base=dict(A=_arm_mean("dist_own", "A"), B=_arm_mean("dist_own", "B")),
        dist_foe_base=dict(A=_arm_mean("dist_foe", "A"), B=_arm_mean("dist_foe", "B")),
        shadow_dist_own=dict(A=_arm_mean("shadow_dist_own", "A"),
                             B=_arm_mean("shadow_dist_own", "B")),
        shadow_dist_foe=dict(A=_arm_mean("shadow_dist_foe", "A"),
                             B=_arm_mean("shadow_dist_foe", "B")),
        overlap=ov,
        dec_cost=dict(A=_dec_ms("A"), B=_dec_ms("B")),
        shadow_cost_ms=dict(A=_sh_ms("A"), B=_sh_ms("B")),
        bad_cell=dict(A=int(_arm_sum("bad_cell", "A")), B=int(_arm_sum("bad_cell", "B"))),
        engine_reject=dict(A=int(_arm_sum("engine_reject", "A")),
                           B=int(_arm_sum("engine_reject", "B"))),
        no_cell=dict(A=int(_arm_sum("no_cell", "A")), B=int(_arm_sum("no_cell", "B"))),
        landing_top=dict(A=_top(dist["A"]), B=_top(dist["B"])),
        landing_distinct=dict(A=len(dist["A"]), B=len(dist["B"])),
        shadow_top=dict(A=_top(sdist["A"]), B=_top(sdist["B"])),
        shadow_distinct=dict(A=len(sdist["A"]), B=len(sdist["B"])),
        seat_split=seat_split,
    )


def report(s: dict) -> str:
    A, B = s["a_arm"], s["b_arm"]
    L = []
    L.append("=" * 80)
    L.append(f"建塔落点真对局 A/B：A = {A}(挑战)  vs  B = {B}(对照)   "
             f"[类通道 {s['build_ch']}]")
    L.append("=" * 80)
    L.append(f"局数 {s['n_games']}（{s['n_seeds']} seed × 2 座位）｜"
             f"终局回合 {s['rounds_mean']:.1f}｜单局 {s['ms_mean']:.0f} ms")
    L.append("")
    L.append("── ① 胜负 / 血量 ────────────────────────────────────────────────")
    L.append(f"A({A}) 胜率 = {s['a_wins']}/{s['n_games']} = {s['a_win_rate']*100:.1f}%  "
             f"Wilson95% CI [{s['win_ci95'][0]*100:.1f}%, {s['win_ci95'][1]*100:.1f}%]")
    L.append(f"B({B}) 胜 {s['b_wins']}，平 {s['draws']}")
    d = s["dhcp_paired"]
    L.append(f"Δhp(A−B) 配对（seed 为单位，n={s['n_seeds']}）= {d['mean']:+.2f} "
             f"± {d['ci95_half']:.2f} (95%CI, se={d['se']:.2f})；"
             f"符号 +{d['pos']}/-{d['neg']}/={d['zero']}，二项 p={d['binom_p']:.4f}")
    L.append(f"Δhp 逐局均值 = {s['dhcp_overall']:+.2f}｜终局基地血 "
             f"A {s['hp_end_mean']['A']:.1f} / B {s['hp_end_mean']['B']:.1f}")
    L.append("")
    L.append("── ② 建塔机会 / 次数（三臂共用门控 ⇒ 必须接近） ─────────────────")
    c = s["builds_per_game"]
    L.append(f"建塔次数/局 ： A({A}) {c['A']:.2f}   B({B}) {c['B']:.2f}   "
             f"相对差 {c['rel_diff']*100:.1f}%"
             + ("  ⚠️ >10% ⇒ 按 bug 查门控路径" if c["rel_diff"] > 0.10 else ""))
    L.append(f"门控打开/局 ： A {s['gate_open_per_game']['A']:.2f}   "
             f"B {s['gate_open_per_game']['B']:.2f}｜决策点/局 ： "
             f"A {s['n_dec_per_game']['A']:.1f}   B {s['n_dec_per_game']['B']:.1f}")
    for arm, nm in (("A", A), ("B", B)):
        lhs = s["gate_open_per_game"][arm]
        rhs = (s["builds_per_game"][arm] + s["no_cell"][arm] / max(s["n_games"], 1)
               + s["bad_cell"][arm] / max(s["n_games"], 1)
               + s["engine_reject"][arm] / max(s["n_games"], 1))
        L.append(f"机会一致性  ： {nm} 门控开/局 {lhs:.2f} = 建成 {s['builds_per_game'][arm]:.2f}"
                 f" + 无格/非法/拒收 {rhs - s['builds_per_game'][arm]:.2f}"
                 f" ⇒ 门控→落子路径{'无分叉' if abs(lhs - rhs) < 1e-9 else '**有分叉，必须查**'}")
    L.append(f"终局塔数/局 ： A {s['towers_end']['A']:.2f}   B {s['towers_end']['B']:.2f}｜"
             f"建塔花费 ： A {s['coins_spent']['A']:.0f}   B {s['coins_spent']['B']:.0f}｜"
             f"终局金币 ： A {s['coins_end_mean']['A']:.0f}   B {s['coins_end_mean']['B']:.0f}")
    L.append("")
    L.append("── ③ 选格重合率（同决策点/同座位影子对照，关键诊断） ─────────")
    for arm, nm, other in (("A", A, B), ("B", B, A)):
        o = s["overlap"][arm]
        L.append(f"在 {nm} 的决策点上（座位 {arm}）：影子 {other} 与 {nm} 选**同一格** "
                 f"{o['n_same']}/{o['n_cmp']} = {o['rate']*100:.1f}%  "
                 f"95%CI [{o['ci95'][0]*100:.1f}%, {o['ci95'][1]*100:.1f}%]"
                 f"（影子给出合法格 {o['n_dec']} 次）")
    p = s["overlap"]["pooled"]
    L.append(f"**合并（{A} ↔ {B}）= {p['n_same']}/{p['n_cmp']} = {p['rate']*100:.1f}%  "
             f"95%CI [{p['ci95'][0]*100:.1f}%, {p['ci95'][1]*100:.1f}%]**"
             + ("  ⇒ 两臂几乎在做同一件事，胜负只能读成噪声" if p["rate"] > 0.95 else ""))
    L.append("")
    L.append("── ④ 落点分布（座位归一，top8） ─────────────────────────────────")
    for arm, nm in (("A", A), ("B", B)):
        o = s["overlap"][arm]
        L.append(f"{nm} 实际落点：不同格 {s['landing_distinct'][arm]} 个；"
                 f"top = " + ", ".join(f"({k})×{v}" for k, v in s["landing_top"][arm]))
        L.append(f"  影子({o['shadow_arm']}) 在 {nm} 座位上的选格：不同格 "
                 f"{s['shadow_distinct'][arm]} 个；"
                 f"top = " + ", ".join(f"({k})×{v}" for k, v in s["shadow_top"][arm]))
    L.append(f"到己方基地距离/次： A {s['dist_own_base']['A']:.2f}   B {s['dist_own_base']['B']:.2f}"
             f"｜到敌方基地： A {s['dist_foe_base']['A']:.2f}   B {s['dist_foe_base']['B']:.2f}")
    L.append(f"影选格到己方基地 ： A {s['shadow_dist_own']['A']:.2f}   "
             f"B {s['shadow_dist_own']['B']:.2f}｜到敌方基地： "
             f"A {s['shadow_dist_foe']['A']:.2f}   B {s['shadow_dist_foe']['B']:.2f}"
             f"（影选格按**该决策点的座位**算距离 ⇒ 与上面一行同口径）")
    L.append("")
    L.append("── ⑤ 成本 ──────────────────────────────────────────────────────")
    L.append(f"单局 {s['ms_mean']:.0f} ms；单决策（choose_cell）："
             f"A 均 {s['dec_cost']['A']['mean_ms']:.2f} / p50 {s['dec_cost']['A']['p50_ms']:.2f}"
             f" / p95 {s['dec_cost']['A']['p95_ms']:.2f} ms，"
             f"B 均 {s['dec_cost']['B']['mean_ms']:.2f} / p50 {s['dec_cost']['B']['p50_ms']:.2f}"
             f" / p95 {s['dec_cost']['B']['p95_ms']:.2f} ms")
    L.append(f"影子前向（诊断开销，非部署成本）：A {s['shadow_cost_ms']['A']:.2f} ms/"
             f"次，B {s['shadow_cost_ms']['B']:.2f} ms/次")
    L.append("")
    L.append("── ⑥ 合法性 ────────────────────────────────────────────────────")
    L.append(f"选到非法格： A {s['bad_cell']['A']}   B {s['bad_cell']['B']}"
             f"｜引擎拒收： A {s['engine_reject']['A']}   B {s['engine_reject']['B']}"
             f"｜门控开但无格： A {s['no_cell']['A']}   B {s['no_cell']['B']}")
    # ── ⑦ 现算 Δhp 臂的分数体检（只有那一侧的臂有 snapshot 时才印）
    st = s.get("s1hp_stats") or {}
    if st.get("A") or st.get("B"):
        L.append("")
        L.append("── ⑦ 现算 Δhp 分数体检（clone rollout@H；只对被测试的 s1hp 臂） ──")
        for arm, nm in (("A", A), ("B", B)):
            q = st.get(arm)
            if not q:
                continue
            L.append(f"{nm}：H={q['horizon']} K={q['n_off']} topk={q['topk']}"
                     f"｜候选模式 **{q['cells_mode']}**"
                     f"（{q['d_n']/max(1, q['n_dec']):.1f} 候选/决策"
                     f"（合法格 {q['n_cells_mean']:.1f}）× {q['n_off']} 条偏移 = "
                     f"{q['n_rollout_per_dec']:.1f} 次 clone-rollout/决策）"
                     f"｜rng偏移={'开' if q['rng_used'] else '关'}")
            if q["cells_mode"] != "all":
                L.append(f"  抽样：每决策 {q['n_sampled_per_dec']:.1f} 格、"
                         f"**越界/不在合法集 {q['n_drop_illegal']} 格**")
            L.append(f"  决策 {q['n_dec']} 次（{q['n_dec_per_game']:.1f}/局）｜"
                     f"候选总数 {q['d_n']}｜apply_fail {q['apply_fail']}"
                     f"｜空/无分 {q['n_empty']}/{q['n_no_score']}")
            L.append(f"  Δ = hp_us(格) − hp_us(HOLD)，池化：mean {q['d_mean']:+.3f} "
                     f"sd {q['d_sd']:.3f} min {q['d_min']:+.2f} max {q['d_max']:+.2f}"
                     f"｜非零率 {q['d_nonzero_rate']*100:.1f}%"
                     f"｜被选中格 Δ 均值 {q['d_best_mean']:+.3f}")
            L.append(f"  并列：最大 Δ 不唯一 {q['n_tie_max']} 次 = {q['tie_max_rate']*100:.1f}%；"
                     f"**全部候选 Δ 相同** {q['n_tie_all']} 次 = {q['tie_all_rate']*100:.1f}%"
                     f"｜每次决策不同 Δ 值 {q['n_distinct_mean']:.1f}/{q['n_cells_mean']:.1f}"
                     f"｜Δ 极差/决策 {q['spread_mean']:.2f}")
            L.append(f"  最佳 Δ > 0（「建这格比 HOLD 好」）的决策占比 "
                     f"{q['pos_best_rate']*100:.1f}%｜HOLD hp_us@{q['horizon']} 均值 "
                     f"{q['hold_mean']:.1f}")
            L.append(f"  **选中格 == 规则首格** {q['n_same_rule']}/{q['n_dec']} = "
                     f"{q['same_rule_rate']*100:.1f}% "
                     f"95%CI [{q['same_rule_ci95'][0]*100:.1f}%, "
                     f"{q['same_rule_ci95'][1]*100:.1f}%]"
                     + ("  ⇒ >95%：两臂其实在做同一件事" if q["same_rule_rate"] > 0.95 else ""))
            L.append(f"  单决策 choose_cell：mean {q['t_ms_mean']:.1f} / p50 "
                     f"{q['t_ms_p50']:.1f} / p95 {q['t_ms_p95']:.1f} / max "
                     f"{q['t_ms_max']:.1f} ms（其中预筛 {q['t_pre_ms_mean']:.3f} ms、"
                     f"rollout {q['t_roll_ms_mean']:.1f} ms）｜该臂决策耗时合计 "
                     f"{q['t_ms_per_game']/1000:.2f} s/局")
    L.append("座位拆分：" + "；".join(
        f"a_seat={k} n={v['n']} A 胜率={v['a_win_rate']*100:.1f}%"
        f"[{v['win_ci95'][0]*100:.1f}%,{v['win_ci95'][1]*100:.1f}%] "
        f"Δhp={v['mean_margin']:+.2f}±{v['margin_ci95_half']:.2f}"
        for k, v in s["seat_split"].items()))
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="e3",
                    help=f"挑战臂（{' / '.join(ARMS + ARMS_EXTRA + ARMS_S1HP)}）")
    ap.add_argument("--b", default="rule",
                    help=f"对照臂（{' / '.join(ARMS + ARMS_EXTRA + ARMS_S1HP)}）")
    ap.add_argument("--seeds", type=int, default=64, help="seed 数（每 seed 打 2 局）")
    ap.add_argument("--start-seed", type=int, default=42000)
    ap.add_argument("--workers", type=int, default=2, help="进程数（机器上有别的实验，别超）")
    ap.add_argument("--build-ch", type=int, default=C.BUILD_CH,
                    help=f"位置网类通道（默认 {C.BUILD_CH} = 建 BASIC；11 = 升级到 HEAVY_PLUS，"
                         "基本不会 fire，只用于证明任务书里的‘类 11’是 op 类型号）")
    ap.add_argument("--no-shadow", action="store_true", help="关掉影子诊断（省 1 次前向/决策点）")
    ap.add_argument("--no-arm-stats", action="store_true",
                    help="关掉臂级统计（默认开：只对**有 snapshot() 的臂**生效，"
                         "`rule`/`e3`/`inc` 的行内容逐字节不变）")
    ap.add_argument("--out", default="training_history/runs/lb_build_landing")
    ap.add_argument("--selftest", action="store_true", help="只跑三臂等价性/差异性证明")
    ap.add_argument("--analyze", nargs="+", default=None,
                    help="只汇总已有的 rows.jsonl（可给多个目录）")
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
        if int(a.build_ch) != C.BUILD_CH:
            raise SystemExit("--selftest 只在默认类通道上跑（换通道臂的语义会变）")
        t0 = time.time()
        r = C.selftest()
        print(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"[selftest] PASS（{time.time()-t0:.1f}s）—— 三臂在真对局每个决策点上只差落点："
              f"门控/合法性/op 类型全同，{r['cells_diff']} 次有臂选到不同格、"
              f"{r['cells_same']} 次三臂全同；合法格最多 {r['n_legal_max']} 个")
        return 0

    jobs = []
    for i in range(a.seeds):
        seed = a.start_seed + i
        jobs.append((seed, 0, a.a, a.b, a.build_ch, not a.no_shadow, not a.no_arm_stats))
        if not a.single_side:
            jobs.append((seed, 1, a.a, a.b, a.build_ch, not a.no_shadow, not a.no_arm_stats))

    t0 = time.time()
    print(f"[ab] {len(jobs)} 局（{a.seeds} seed × {1 if a.single_side else 2} 座位），"
          f"A={a.a} B={a.b} ch={a.build_ch} workers={a.workers} "
          f"shadow={not a.no_shadow} arm_stats={not a.no_arm_stats}", flush=True)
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

    if s["builds_per_game"]["rel_diff"] > 0.10:
        print("!! 警告：两臂建塔次数相对差 > 10% —— 按 bug 查门控路径（共同门控下唯一正当"
              "机制是「塔位 ⇒ 击杀 ⇒ 金币」的反馈，看 gate_open / coins_end 是否解释它）",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
