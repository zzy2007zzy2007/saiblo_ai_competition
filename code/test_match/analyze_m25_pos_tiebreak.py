# -*- coding: utf-8 -*-
"""M25-prep：**位置层平局结构**分析（读 `AZAI_PPO_OVERLAY=posdiag` 的 `posdiag.rows`）。

回答四件事（分座位，因为 P0/P1 的深度含义相反）：
1. **平局率** = 最高分被 ≥2 个格共享的建塔决策比例；
2. 平局时**按 −x 选**（= 现役 `max(key=(score,−x,−y))`）的比例，以及 `chosen x == 全体候选最小 x` 的比例；
3. 分数分布：`score > 0` 的格占比、全 0 决策占比、`max_score` 分布；
4. 三个备选平局规则（`mid` / `maxcov` / `nearant`）以及"候选先限中间带"（`band`）会**改选**的比例
   —— 这个数 = "改规则能带来多少行为变化"的上界。

用法：
  $P code/test_match/analyze_m25_pos_tiebreak.py --dir match_results/m25_pos_tiebreak/logs \
     --json match_results/m25_pos_tiebreak/pos_tiebreak.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("overlay_seed*_p*.json"))
    if not files:
        raise SystemExit(f"[m25] {args.dir} 下没有 overlay_*.json")

    P = print
    games, rows = [], []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        pd = d.get("posdiag") or {}
        g = {"seed": d["seed"], "player": d["player"], "mode": d.get("mode"),
             "n_dec": pd.get("n_dec", 0), "n_tie": pd.get("n_tie", 0),
             "n_all_zero": pd.get("n_all_zero", 0), "n_empty": pd.get("n_empty", 0),
             "n_minx_all": pd.get("n_minx_all", 0),
             "n_mid_tied_diff": pd.get("n_mid_tied_diff", 0),
             "n_band_diff": pd.get("n_band_diff", 0),
             "n_maxcov_diff": pd.get("n_maxcov_diff", 0),
             "n_nearant_diff": pd.get("n_nearant_diff", 0)}
        games.append(g)
        for r in (pd.get("rows") or []):
            r = dict(r)
            r["_seed"], r["_player"] = d["seed"], d["player"]
            rows.append(r)

    n_games = len(games)
    P(f"# M25-prep 位置层平局结构（{n_games} 局，{len(rows)} 次建塔决策）")
    P("")
    P("## 0. 自检")
    bad = [g for g in games if g["mode"] != "posdiag"]
    P(f"  非 posdiag 的文件 = {len(bad)}（必须 0）")
    for g in games:
        P(f"  seed={g['seed']:>3} P{g['player']} 建塔决策={g['n_dec']:>3} 平局={g['n_tie']:>3} "
          f"全零={g['n_all_zero']:>3} chosen==最小x = {g['n_minx_all']:>3}")
    P("")

    for pl in (0, 1):
        rs = [r for r in rows if r["_player"] == pl]
        if not rs:
            continue
        n = len(rs)
        P(f"## P{pl}（n={n} 次建塔决策）")
        tie = [r for r in rs if int(r["n_tie"]) >= 2]
        P(f"  1. **平局率** = {len(tie)}/{n} = **{100.0 * len(tie) / n:.1f}%**")
        P(f"     平局数分布：" + " ".join(
            f"{k}:{v}" for k, v in (
                ("1", len([r for r in rs if int(r["n_tie"]) == 1])),
                ("2", len([r for r in rs if int(r["n_tie"]) == 2])),
                ("3-5", len([r for r in rs if 3 <= int(r["n_tie"]) <= 5])),
                ("6-10", len([r for r in rs if 6 <= int(r["n_tie"]) <= 10])),
                ("11+", len([r for r in rs if 11 <= int(r["n_tie"])])),
            )))
        nz = [r for r in rs if int(r["n_pos"]) == 0]
        P(f"  2. **全 0 决策**（所有候选 Δhp 都是 0，规则完全由平局决定）= "
          f"{len(nz)}/{n} = **{100.0 * len(nz) / n:.1f}%**")
        mxa = [r for r in rs if r["is_minx_all"]]
        P(f"  3. **选中的 x == 全体候选的最小 x** = {len(mxa)}/{n} = "
          f"**{100.0 * len(mxa) / n:.1f}%**")
        P(f"     平局时按 −x 选（`chosen` 就是平局格里 x 最小的）= 构造保证；"
          f"平局档里含中间带格的比例 = "
          f"{100.0 * len([r for r in tie if r['mid_tied'] is not None]) / max(1, len(tie)):.1f}%")
        ms = [r["max_score"] for r in rs if r["max_score"] is not None]
        P(f"  4. max_score：p50={q(ms, 0.5):.1f} p90={q(ms, 0.9):.1f} max={max(ms):.1f}"
          f"；n_pos p50={q([r['n_pos'] for r in rs], 0.5):.0f} / n_cand p50={q([r['n_cand'] for r in rs], 0.5):.0f}")
        P(f"     x 分布（chosen_x）：" + " ".join(
            f"{x}:{len([r for r in rs if int(r['chosen_x']) == x])}"
            for x in sorted({int(r["chosen_x"]) for r in rs})) )
        for key, lab in (("mid_tied", "mid（平局格里取中间带）"),
                         ("band_best", "band（候选先限中间带 5-7 / 11-13）"),
                         ("maxcov", "maxcov（平局格里 2 格内敌蚁最多）"),
                         ("nearant", "nearant（平局格里离最近敌蚁最近）")):
            diff = [r for r in rs if r.get(key) is not None and r[key] != r["chosen"]]
            have = [r for r in rs if r.get(key) is not None]
            P(f"  5. 备选规则 `{lab}`：可判定的 {len(have)}/{n}，其中**会改选** "
              f"{len(diff)} = {100.0 * len(diff) / n:.1f}%（占可判定 {100.0 * len(diff) / max(1, len(have)):.1f}%）")
        P("")

    tie_all = [r for r in rows if int(r["n_tie"]) >= 2]
    P(f"## 全样本（n={len(rows)}）：平局率 {100.0 * len(tie_all) / len(rows):.1f}%；"
      f"全 0 决策 {100.0 * len([r for r in rows if int(r['n_pos']) == 0]) / len(rows):.1f}%；"
      f"chosen==最小x {100.0 * len([r for r in rows if r['is_minx_all']]) / len(rows):.1f}%")
    P("")
    P("## 判据（任务书预注册）")
    tie_rate = 100.0 * len(tie_all) / len(rows)
    verdict = ("平局率 > 50% ⇒ **位置层基本退化** ⇒ 先做「换平局规则」"
               if tie_rate > 50.0 else
               ("平局率 < 20% ⇒ 位置层真的在选 ⇒ 直接跑 M25" if tie_rate < 20.0 else
                "平局率 20-50% ⇒ 灰区（按退化处理但先看一眼 band/maxcov 的改选率）"))
    P(f"  **平局率 {tie_rate:.1f}%** ⇒ {verdict}")

    if args.json:
        out = {"n_games": n_games, "n_dec": len(rows),
               "tie_rate": tie_rate,
               "all_zero_rate": 100.0 * len([r for r in rows if int(r["n_pos"]) == 0]) / len(rows),
               "minx_all_rate": 100.0 * len([r for r in rows if r["is_minx_all"]]) / len(rows),
               "games": games, "rows": rows}
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        P(f"  JSON -> {p}")


if __name__ == "__main__":
    main()
