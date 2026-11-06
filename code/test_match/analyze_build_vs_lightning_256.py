"""值网在**真实决策点**上到底怎么判 build vs lightning？—— 直接读 256 局采集的候选分。

数据
----
`training_history/collect_v2_s1/*.cand.jsonl`：每个决策点（与同名 `.npz` 行对齐）记录
  `cand`（候选 op 列表）、`s1`（**阶段 1 = 确定性 idle rollout 到 horizon=16 再取叶值网**
  = 部署真正用的那个叶子分）、`s2`（阶段 2 随机 rollout 分）、`Q`/`N`（bandit）。
=> **`s1` 就是「打这一手 -> 16 回合 -> 值网」的分数**，单位与值网一致（V，x20 = HP）。
   所以「值网判 build > lightning」这件事可以直接在真实决策点上量，不需要造状态。

本脚本回答
----------
1. 闪电（op 21）候选出现在多少决策点里、什么时候出现（金币/cd/敌蚁数）。
2. 在**同一决策点**里同时有「建塔候选」和「闪电候选」时，`s1` 差多少（HP）。
3. 决策点固定效应回归 `ds1 = b_coin*dcoins + b_tower*dtowers`，**按 cd 分层**
   => 叶子上的金币价在 cd=0 与 cd>0 各是多少（假说 1 的叶子版）、叶子上一座塔值多少
   （假说 2 的叶子版）。

用法：
    python code/test_match/analyze_build_vs_lightning_256.py
    ... --limit 32
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

DATA = REPO / "training_history" / "collect_v2_s1"
HP = 20.0
OP_BUILD, OP_UPGRADE, OP_DOWN, OP_LIGHT = 11, 12, 13, 21


def build_cost(n: int) -> int:
    n = max(int(n), 0)
    c = 15
    for _ in range(n // 2):
        c *= 3
    if n % 2 == 1:
        c *= 2
    return c


def op_income(ops, tower_count: int):
    """按引擎 `_operation_income` 复算这串 op 的净金币流（买的为负、卖的为正）。"""
    inc = 0
    n = tower_count
    for op in ops:
        t = int(op[0])
        if t == OP_BUILD:
            inc -= build_cost(n)
            n += 1
        elif t == OP_DOWN:
            inc += int(0.9 * build_cost(max(n - 1, 0)))
            n -= 1
        elif t == OP_UPGRADE:
            inc -= 60 if int(op[2]) < 10 else 200
        elif t == OP_LIGHT:
            inc -= 90
    return inc, n


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="match_results/analyze_build_vs_lightning_256.txt")
    a = ap.parse_args()

    files = sorted(DATA.glob("az_selfplay_seed*.cand.jsonl"))
    if a.limit:
        files = files[:a.limit]
    print(f"[数据] {len(files)} 局")

    recs = []          # 每个「候选」一行（相对 HOLD 的差分）
    decs = []          # 每个决策点一行（best build vs lightning）
    n_with_light = 0
    for fi, cf in enumerate(files):
        stem = cf.name[:-len(".cand.jsonl")]
        z = np.load(DATA / (stem + ".npz"))
        stats = z["stats"]
        ents = [json.loads(x) for x in
                open(DATA / (stem + ".ents.jsonl"), encoding="utf-8")]
        lines = [json.loads(x) for x in open(cf, encoding="utf-8")]
        assert len(lines) == len(stats)
        for i, d in enumerate(lines):
            p = int(d["player"])
            cand = d["cand"]
            s1 = np.asarray(d["s1"], float)
            s2 = np.asarray(d["s2"], float)
            coins = int(round(float(stats[i, 22]) * 300))
            cd = int(round(float(stats[i, 26]) * 35))
            n_tower = int(round(float(stats[i, 9])))
            n_enemy = sum(1 for x in ents[i]["ants"] if int(x[1]) != p and float(x[4]) > 0)
            hold_idx = [k for k, c in enumerate(cand) if len(c) == 0]
            s1_hold = float(s1[hold_idx[0]]) if hold_idx else np.nan
            kinds = []
            for c in cand:
                ts = {int(o[0]) for o in c}
                kinds.append("light" if OP_LIGHT in ts else
                             "build" if OP_BUILD in ts else
                             "sell" if OP_DOWN in ts else
                             "upg" if OP_UPGRADE in ts else
                             "hold" if not c else "other")
            light_idx = [k for k, kk in enumerate(kinds) if kk == "light"]
            build_idx = [k for k, kk in enumerate(kinds) if kk == "build"]
            if light_idx:
                n_with_light += 1
            if light_idx and build_idx:
                li = light_idx[0]
                bi = max(build_idx, key=lambda k: s1[k])
                bj = max(build_idx, key=lambda k: s2[k])
                decs.append(dict(game=stem, row=i, coins=coins, cd=cd,
                                 n_enemy=n_enemy, n_tower=n_tower,
                                 s1_light=float(s1[li]), s1_build=float(s1[bi]),
                                 s2_light=float(s2[li]), s2_build=float(s2[bj]),
                                 s1_hold=s1_hold,
                                 s2_hold=float(s2[hold_idx[0]]) if hold_idx else np.nan,
                                 n_build=len(build_idx), n_cand=len(cand),
                                 dcoins_build=float(op_income(cand[bi], n_tower)[0]),
                                 dcoins_light=float(op_income(cand[li], n_tower)[0])))
            if hold_idx:
                h = hold_idx[0]
                for k, c in enumerate(cand):
                    if k == h:
                        continue
                    inc, nt = op_income(c, n_tower)
                    recs.append(dict(game=stem, row=i, kind=kinds[k], cd=cd, coins=coins,
                                     n_enemy=n_enemy, n_tower=n_tower,
                                     ds1=float(s1[k] - s1[h]),
                                     ds2=float(s2[k] - s2[h]),
                                     dcoins=float(inc), dtower=float(nt - n_tower)))
        if (fi + 1) % 32 == 0:
            print(f"  ... {fi + 1}/{len(files)} 局，候选级 {len(recs)} 行")

    print(f"[样本] 候选级 {len(recs)} 行；有闪电候选的决策点 {n_with_light}；"
          f"同时有 build/lightning 的决策点 {len(decs)}")

    rep = []

    def P(s=""):
        print(s)
        rep.append(s)

    P("=" * 112)
    P("1. 闪电候选在真实菜单里的出现条件")
    P("=" * 112)
    if recs:
        R = {k: [r for r in recs if r["kind"] == k] for k in ("build", "light", "sell", "upg")}
        P(f"  候选级样本：建塔 {len(R['build'])}、闪电 {len(R['light'])}、"
          f"卖塔 {len(R['sell'])}、升级 {len(R['upg'])}（共 {len(recs)}）")
        for k, nm in (("light", "闪电候选"), ("build", "建塔候选")):
            if not R[k]:
                continue
            c = np.array([r["coins"] for r in R[k]], float)
            cd = np.array([r["cd"] for r in R[k]], float)
            nn = np.array([r["n_enemy"] for r in R[k]], float)
            P(f"  {nm}：金币 中位 {np.median(c):.0f}（p10 {np.percentile(c, 10):.0f}/"
              f"p90 {np.percentile(c, 90):.0f}）；cd==0 占 {100 * (cd == 0).mean():.0f}%；"
              f"敌蚁中位 {np.median(nn):.0f}")

    P("\n" + "=" * 112)
    P("2. 同一决策点里 build vs lightning 的**叶子分差**（s1 = 部署真正打分的那条）")
    P("=" * 112)
    if decs:
        d1 = np.array([(d["s1_build"] - d["s1_light"]) for d in decs]) * HP
        d2 = np.array([(d["s2_build"] - d["s2_light"]) for d in decs]) * HP
        dh = np.array([(d["s1_hold"] - d["s1_light"]) for d in decs]) * HP
        coins = np.array([d["coins"] for d in decs], float)
        cds = np.array([d["cd"] for d in decs], float)
        P(f"  n={len(decs)}（同一决策点里两个候选都在）")
        P(f"  s1(best build) - s1(light) = 中位 **{np.median(d1):+.3f} HP**，均值 {d1.mean():+.3f}，"
          f"σ {d1.std():.2f}，SE {d1.std() / np.sqrt(len(d1)):.3f}，build 赢 "
          f"{100 * (d1 > 0).mean():.0f}%")
        P(f"  s2(best build) - s2(light) = 中位 {np.median(d2):+.3f} HP，均值 {d2.mean():+.3f}，"
          f"build 赢 {100 * (d2 > 0).mean():.0f}%")
        P(f"  s1(HOLD) - s1(light)       = 中位 {np.nanmedian(dh):+.3f} HP，"
          f"均值 {np.nanmean(dh):+.3f}，HOLD 赢 {100 * np.nanmean(dh > 0):.0f}%"
          f"（n={int(np.isfinite(dh).sum())}）")
        P(f"  这些点的金币 中位 {np.median(coins):.0f}；cd==0 占 {100 * (cds == 0).mean():.0f}%")
        P(f"  建塔候选的金币成本 中位 {np.median([d['dcoins_build'] for d in decs]):.0f} 币；"
          f"闪电 {np.median([d['dcoins_light'] for d in decs]):.0f} 币")

    P("\n" + "=" * 112)
    P("3. 叶子上的价目表：决策点固定效应回归 ds1 = b_coin*dcoins + b_tower*dtowers")
    P("=" * 112)
    if recs:
        name_map = {"build": "建塔", "light": "闪电", "sell": "卖塔", "upg": "升级"}

        def groups_of(sub):
            g = collections.defaultdict(list)
            for i, r in enumerate(sub):
                g[(r["game"], r["row"])].append(i)
            return g

        def fit(sub, ykey="ds1"):
            if len(sub) < 80:
                return None
            y = np.array([r[ykey] for r in sub], float)
            X = np.array([[r["dcoins"], r["dtower"]] for r in sub], float)
            g = groups_of(sub)
            yd, Xd = y.copy(), X.copy()
            keep = np.ones(len(sub), bool)
            for idx in g.values():
                if len(idx) < 2:
                    keep[idx] = False
                    continue
                yd[idx] -= y[idx].mean()
                Xd[idx] -= X[idx].mean(axis=0)
            Xd, yd = Xd[keep], yd[keep]
            if len(yd) < 80:
                return None
            beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
            resid = yd - Xd @ beta
            s2_ = (resid ** 2).sum() / max(len(yd) - 3, 1)
            cov = s2_ * np.linalg.pinv(Xd.T @ Xd)
            se = np.sqrt(np.diag(cov))
            return beta, se, len(yd)

        for label, sub in (("全部", recs),
                           ("cd==0", [r for r in recs if r["cd"] == 0]),
                           ("cd>0", [r for r in recs if r["cd"] > 0]),
                           ("金币<60", [r for r in recs if r["coins"] < 60]),
                           ("金币>=60", [r for r in recs if r["coins"] >= 60]),
                           ("cd==0&币90-150", [r for r in recs
                                               if r["cd"] == 0 and 90 <= r["coins"] <= 150]),
                           ("cd>0&币90-150", [r for r in recs
                                              if r["cd"] > 0 and 90 <= r["coins"] <= 150]),
                           ("去掉闪电候选", [r for r in recs if r["kind"] != "light"]),
                           ("只有建塔/卖塔", [r for r in recs if r["kind"] in ("build", "sell")])):
            for yk in ("ds1", "ds2"):
                out = fit(sub, yk)
                if out is None:
                    continue
                beta, se, n = out
                P(f"  [{label:<14}] {yk}: b_coin = {beta[0] * HP * 100:+.3f} HP/100币"
                  f"（SE {se[0] * HP * 100:.3f}），b_tower = {beta[1] * HP:+.3f} HP/座"
                  f"（SE {se[1] * HP:.3f}），n={n}")
            P("")
        P("  读法：b_coin 是**叶子上**的边际金币价；b_tower 是**叶子上**一座塔的边际价值"
          "（含「塔被提议在好格子」的选择效应 => 会比定局面反事实高）。")

    P("\n" + "=" * 112)
    P("4. 按候选类型看平均叶子分（相对 HOLD，HP）")
    P("=" * 112)
    if recs:
        for k in ("build", "light", "sell", "upg"):
            sub = [r for r in recs if r["kind"] == k]
            if len(sub) < 20:
                continue
            y = np.array([r["ds1"] for r in sub]) * HP
            g = groups_of(sub)
            yd = y.copy()
            keep = np.ones(len(sub), bool)
            for idx in g.values():
                if len(idx) < 2:
                    keep[idx] = False
                    continue
                yd[idx] -= y[idx].mean()
            P(f"  {name_map[k]:<4} n={len(sub):<7} ds1 中位 {np.median(y):+.3f} HP"
              f"（去决策点均值后 {np.median(yd[keep]):+.3f}），"
              f"金币成本中位 {np.median([r['dcoins'] for r in sub]):.0f} 币")

    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rep) + "\n", encoding="utf-8")
    if decs:
        np.savez(REPO / "match_results" / "build_vs_lightning_256.npz",
                 **{k: np.array([d[k] for d in decs], float)
                    for k in ("coins", "cd", "n_enemy", "n_tower", "s1_light", "s1_build",
                              "s2_light", "s2_build", "s1_hold", "dcoins_build")})
    print(f"\n[落盘] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
