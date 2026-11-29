# -*- coding: utf-8 -*-
"""per-decision vs per-candidate 稀疏 UCB 树：cd==0 时每局「等价金币」统计（2026-11-07）。

数据：`training_history/progress/sparse_ucb_perdecision_vs_percandidate_ab_20261107_20261108_233842/`
（16 局 = seeds 100..107 × 2 座位，文件名 `az_progress_seed<seed>_pd_p<side>.txt`，
  `_pd_` = 本批 A 臂是 per-decision，`_p<side>` = A 臂（per-decision）坐哪个座位）。
配对语义（`ab_search_modes.py --paired-sides`）：同一 trace 里 A 坐一侧、B(per-candidate) 坐另一侧。

口径（与 `code/test_match/arm_salvage_gold.py` 完全一致）：
  · replay 重建每回合局面（seed + op 历史，C++ GameStateFacade），逐回合校验 HP/金币与 trace 一致；
  · 等价金币 = coins + tower_full_salvage_value（拆光己方塔按 HP 降序卖，权威 C++ 整数式）；
  · cd==0 = 闪电冷却已好（`weapon_cooldowns[side][1] == 0`）。

用法：
    python -u code/test_match/perdecision_cd0_equivalent_gold.py
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "test_match"))
sys.path.insert(0, str(REPO / "code" / "cpp_engine"))
sys.path.insert(0, str(REPO / "Ant-Game"))

import os  # noqa: E402
try:
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass

from arm_salvage_gold import replay, arm_stats, paired_delta, LIGHT_COST  # noqa: E402
from salvage_gold_stats import quantiles  # noqa: E402

PROGRESS = REPO / "training_history" / "progress" / \
    "sparse_ucb_perdecision_vs_percandidate_ab_20261107_20261108_233842"

SEEDS = list(range(100, 108))


def cd0_equiv_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["cd_light"] == 0]


def summarize(rows: list[dict]) -> dict:
    cd0 = cd0_equiv_rows(rows)
    n = len(rows)
    n0 = len(cd0)
    coins = [r["coins"] for r in cd0]
    salv = [r["salvage"] for r in cd0]
    equiv = [r["equiv"] for r in cd0]
    return {
        "n": n,
        "n_cd0": n0,
        "cd0_share": 100.0 * n0 / n if n else 0.0,
        "coins_ge90_cd0": sum(1 for c in coins if c >= LIGHT_COST),
        "equiv_ge90_cd0": sum(1 for e in equiv if e >= LIGHT_COST),
        "rescue_cd0": sum(1 for r in cd0 if r["coins"] < LIGHT_COST <= r["equiv"]),
        "med_coins": statistics.median(coins) if coins else 0.0,
        "mean_coins": statistics.mean(coins) if coins else 0.0,
        "med_salv": statistics.median(salv) if salv else 0.0,
        "mean_salv": statistics.mean(salv) if salv else 0.0,
        "med_equiv": statistics.median(equiv) if equiv else 0.0,
        "mean_equiv": statistics.mean(equiv) if equiv else 0.0,
        "q_equiv": quantiles(equiv) if equiv else None,
        "q_coins": quantiles(coins) if coins else None,
    }


def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def main() -> int:
    lines: list[str] = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    games = []
    diverge_total = 0
    for seed in SEEDS:
        for side in (0, 1):
            f = PROGRESS / f"az_progress_seed{seed}_pd_p{side}.txt"
            if not f.exists():
                P(f"!! 缺文件: {f.name}")
                continue
            g = replay(f, side)
            games.append(g)
            diverge_total += g["diverge"]
            P(f"  seed{seed}_p{side}: A坐P{side}  决策点={len(g['rows']):4d} "
              f"回合={g['rounds']:4d} divergence={g['diverge']} bad_lines={g['bad_lines']} "
              f"A赢={g['our_win']}")

    P()
    P(f"# per-decision(A) vs per-candidate(B)：cd==0 时的等价金币（{len(games)} 局）")
    P(f"  replay divergence 合计 = {diverge_total}")
    P()

    # A 臂 = rows（我方），B 臂 = opp_rows（同局对手）
    stA = arm_stats(games, "rows")
    stB = arm_stats(games, "opp_rows")
    sumA = summarize([r for g in games for r in g["rows"]])
    sumB = summarize([r for g in games for r in g["opp_rows"]])

    def block(name, s, opp):
        P(f"## {name}  （{s['n_games']} 局 / {s['n_rows']} 个决策点）")
        P(f"  cd==0 决策点 = {s['n_cd0']} ({pct(s['n_cd0'], s['n_rows']):.1f}% of all)")
        P(f"  全体(不限cd) coins>=90 = {pct(s['coins_ge90'], s['n_rows']):.2f}%"
          f"   等价>=90 = {pct(s['equiv_ge90'], s['n_rows']):.2f}%")
        o = opp
        P(f"  cd==0 时等价金币：median={o['med_equiv']:.0f} mean={o['mean_equiv']:.1f} "
          f"p10={o['q_equiv'][0.1]:.0f} p25={o['q_equiv'][0.25]:.0f} "
          f"p75={o['q_equiv'][0.75]:.0f} p90={o['q_equiv'][0.9]:.0f}")
        P(f"  cd==0 时现金      ：median={o['med_coins']:.0f} mean={o['mean_coins']:.1f}")
        P(f"  cd==0 时锁塔回收  ：median={o['med_salv']:.0f} mean={o['mean_salv']:.1f}")
        P(f"  cd==0 时 coins>=90      : {o['coins_ge90_cd0']:5d}/{o['n_cd0']} = "
          f"{pct(o['coins_ge90_cd0'], o['n_cd0']):6.2f}%")
        P(f"  cd==0 时 等价金币>=90  : {o['equiv_ge90_cd0']:5d}/{o['n_cd0']} = "
          f"{pct(o['equiv_ge90_cd0'], o['n_cd0']):6.2f}%   "
          f"(+{pct(o['equiv_ge90_cd0'] - o['coins_ge90_cd0'], o['n_cd0']):.2f}pp)")
        P(f"  cd==0 时 现金<90但拆光就够90: {o['rescue_cd0']:5d}/{o['n_cd0']} = "
          f"{pct(o['rescue_cd0'], o['n_cd0']):6.2f}%")
        P()

    block("A = per-decision（稀疏 UCB 每决策）", stA, sumA)
    block("B = per-candidate（稀疏 UCB 每候选）", stB, sumB)

    # 逐局明细
    P("## 逐局：cd==0 时的等价金币（A vs 同局 B）")
    P(f"  {'token':<12}{'A座':>4}{'A cd0':>6}{'A等价中位':>9}{'A等价均值':>9}"
      f"{'A>=90':>7}{'B cd0':>6}{'B等价中位':>9}{'B等价均值':>9}{'B>=90':>7}{'Δ中位(A-B)':>11}")
    per_game = []
    for g in sorted(games, key=lambda x: (x["seed"], x["side"])):
        a = summarize(g["rows"])
        b = summarize(g["opp_rows"])
        per_game.append((g, a, b))
        dmed = a["med_equiv"] - b["med_equiv"]
        P(f"  seed{g['seed']}_p{g['side']:<3}{g['side']:>4}{a['n_cd0']:>6}"
          f"{a['med_equiv']:>9.0f}{a['mean_equiv']:>9.1f}"
          f"{pct(a['equiv_ge90_cd0'], a['n_cd0']):>6.2f}%"
          f"{b['n_cd0']:>6}{b['med_equiv']:>9.0f}{b['mean_equiv']:>9.1f}"
          f"{pct(b['equiv_ge90_cd0'], b['n_cd0']):>6.2f}%"
          f"{dmed:>+11.1f}")
    P()

    # A vs B 配对（以局为单位，cd==0 等价金币的中位差）
    P("## A vs B 配对（每局一个 Δ = A 的 cd==0 等价金币中位 − B 的）")
    deltas = []
    for g, a, b in per_game:
        deltas.append(a["med_equiv"] - b["med_equiv"])
    n = len(deltas)
    m = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / (n ** 0.5) if n > 1 else 0.0
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    P(f"  n={n}  mean={m:+.1f}  sd={sd:.1f}  se={se:.1f}  "
      f"A更高 {pos} 局 / A更低 {neg} 局")
    # 也对比「等价金币>=90 比例」的逐局差
    deltas_ratio = [100.0 * (a['equiv_ge90_cd0'] / a['n_cd0']) - 100.0 * (b['equiv_ge90_cd0'] / b['n_cd0'])
                    for g, a, b in per_game if a['n_cd0'] and b['n_cd0']]
    if deltas_ratio:
        P(f"  Δ(等价金币>=90 占比, pp) 逐局: {['%+.1f' % d for d in deltas_ratio]}")
        P(f"     mean={statistics.mean(deltas_ratio):+.1f}pp  "
          f"A更高 {sum(1 for d in deltas_ratio if d > 0)} / A更低 {sum(1 for d in deltas_ratio if d < 0)}")
    P()

    out = REPO / "match_results" / "sparse_ucb_perdecision_vs_percandidate_ab_20261107" / \
        "perdecision_cd0_equivalent_gold.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}", flush=True)
    return 0 if diverge_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
