"""COIN_ALPHA × K_KILL 组合试验（2026-11-08）的 **dump 层**分析：候选分 / 叶子值。

问题（父任务）：
  · g1（COIN 单独）是否让 **HOLD/降级** 候选的叶子值相对抬升（= 更囤币）？
  · g2/g3（组合）是否让 **闪电** 候选的叶子值抬升（= 更放闪电）？
  · 建塔/升级 候选的叶子值有没有被压？

口径（**关键**，否则会误读）：
  * `cands[i].score` = 该候选那棵树的根 `W/N` = **该候选所有迭代叶子值的均值**（同一决策内所有候选
    用同一套 `_leaf_values_with` 打分）⇒ **同一决策内候选之间的 score 差 = 叶子值差**，可以直接比。
  * `HOLD` 候选 = `classes == []` 的那个候选（不改变局面 ⇒ 它的 score ≈ 当前局面的叶子值基线）。
    "某类候选的叶子值抬升" 用 **Δscore(类 − HOLD)** 度量：扣掉"局面本身值多少"的共同项。
  * 只 dump 了 **中选候选** 的完整树（`DUMP_CANDS=chosen`，与 K_TOWER/K_KILL A/B 同口径）⇒
    `tree.leaves[].leaf_v` 只能看中选候选那棵树；非中选候选只有 `score`（够用）。
  * 统计单位 = **一个 dump 文件 = 一局的单座位**（`p<pid>.jsonl`）；先按文件求均值，再跨文件 t95。
    ⚠️ dump 文件名里没有 seed ⇒ A/B 只能按文件**非配对**比；且 A/B 对局中途就会分叉，
    局面分布不同 ⇒ 另按"能否放闪电 / 金币档 / 塔数档"分层，并把分层表一起打出来。

用法：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_coin_kill_combo_dump.py \
        --root match_results/coin_kill_combo_ab_20261108 --groups g1,g2,g3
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

# 类轴（root_classes / cands[].classes 里的数）：17=闪电、0=建塔、16=降级、23=HOLD、1=升HEAVY…
CLS_LIGHT, CLS_BUILD, CLS_DOWN, CLS_HOLD = 17, 0, 16, 23
OP_LIGHT, OP_BUILD, OP_UPG, OP_DOWN = 21, 11, 12, 13

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t_ci(xs: list[float]) -> tuple[float, float, float, float]:
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 4
    m = S.mean(xs)
    if n < 2:
        return (m, float("nan"), float("nan"), float("nan"))
    se = S.stdev(xs) / math.sqrt(n)
    df = n - 1
    if df in _T95:
        tv = _T95[df]
    else:
        keys = sorted(_T95)
        tv = _T95[keys[-1]]
        for a, b in zip(keys, keys[1:]):
            if a <= df <= b:
                tv = _T95[a] + (_T95[b] - _T95[a]) * (df - a) / (b - a)
                break
    return (m, se, m - tv * se, m + tv * se)


def cand_type(classes: list[int]) -> str:
    """候选类型（'combo' = 同时含多类动作）。"""
    s = set(classes)
    if not classes:
        return "HOLD"
    if OP_LIGHT in s:
        return "LIGHT" if len(s) == 1 else "LIGHT+"
    if OP_BUILD in s:
        return "BUILD" if len(s) == 1 else "BUILD+"
    if OP_UPG in s:
        return "UPG" if len(s) == 1 else "UPG+"
    if OP_DOWN in s:
        return "DOWN" if len(s) == 1 else "DOWN+"
    return "other"


def coins_bucket(c: int) -> str:
    if c < 30:
        return "<30"
    if c < 60:
        return "30-59"
    if c < 90:
        return "60-89"
    return ">=90"


def new_acc() -> dict:
    return dict(n_dec=0, coins=[], can_light=0, cd0=0, n_tow=[], n_ants=[],
                cand_n=collections.Counter(), cand_score=collections.defaultdict(list),
                chosen_type=collections.Counter(),
                # 同一决策内的相对差（只在该决策下两类候选都存在时记）
                d_light_hold=[], d_build_hold=[], d_upg_hold=[], d_down_hold=[],
                d_light_build=[],
                # 分层：{(stratum): {key: [..]}}
                strat=collections.defaultdict(lambda: collections.defaultdict(list)),
                # 中选候选那棵树的叶子值
                leaf_mean=[], leaf_n=[],
                # can_light ∧ coins≥90 的决策里，选中含闪电的比例
                light_zone=0, light_zone_chosen_light=0)


def scan_file(path: Path, acc: dict) -> None:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if d.get("kind") != "decision":
                continue
            cands = d.get("cands") or []
            chosen = next((c for c in cands if c.get("chosen")), None)
            if chosen is None:
                continue
            rs = d.get("root_state") or {}
            me = int(d.get("player", 0))
            coins = (rs.get("coins") or [0, 0])[me]
            cd = (rs.get("cd_light") or [-1, -1])[me]
            tow = (rs.get("n_towers") or [0, 0])[me]
            ants = (rs.get("n_ants") or [0, 0])[me]
            can_light = bool(rs.get("can_light"))

            acc["n_dec"] += 1
            acc["coins"].append(coins)
            acc["n_tow"].append(tow)
            acc["n_ants"].append(ants)
            acc["can_light"] += int(can_light)
            acc["cd0"] += int(cd == 0)
            ctype = cand_type(chosen.get("classes") or [])
            acc["chosen_type"][ctype] += 1
            strat_ok = f"can_light={int(can_light)}|coins={coins_bucket(coins)}|towers={min(tow, 3)}"

            # 中选候选那棵树的叶子值
            tree = chosen.get("tree") or {}
            lv = [x.get("leaf_v") for x in (tree.get("leaves") or [])
                  if x.get("leaf_v") is not None]
            if lv:
                acc["leaf_mean"].append(S.mean(lv))
                acc["leaf_n"].append(len(lv))

            # 各类型候选：数量 + 该类型的最好 score（同一类型可能多个候选）
            best: dict[str, float] = {}
            for c in cands:
                t = cand_type(c.get("classes") or [])
                acc["cand_n"][t] += 1
                sc = c.get("score")
                if sc is None:
                    continue
                acc["cand_score"][t].append(float(sc))
                if t not in best or float(sc) > best[t]:
                    best[t] = float(sc)

            if can_light and coins >= 90:
                acc["light_zone"] += 1
                if OP_LIGHT in (chosen.get("classes") or []):
                    acc["light_zone_chosen_light"] += 1

            def rel(a: str, b: str, key: str) -> None:
                if a in best and b in best:
                    v = best[a] - best[b]
                    acc[key].append(v)
                    acc["strat"][strat_ok][key].append(v)

            rel("LIGHT", "HOLD", "d_light_hold")
            rel("BUILD", "HOLD", "d_build_hold")
            rel("UPG", "HOLD", "d_upg_hold")
            rel("DOWN", "HOLD", "d_down_hold")
            rel("LIGHT", "BUILD", "d_light_build")


def summarize(files_per_acc: list[dict]) -> dict:
    """把逐文件 acc 汇总成 dict（每个指标：逐文件均值 → mean ± t95）。"""
    keys = ("d_light_hold", "d_build_hold", "d_upg_hold", "d_down_hold", "d_light_build")

    def per_file_mean(acc: dict, key: str) -> float | None:
        xs = acc[key]
        return S.mean(xs) if xs else None

    out: dict = dict(n_files=len(files_per_acc))
    tot = new_acc()
    for a in files_per_acc:
        for k in ("n_dec", "can_light", "cd0", "light_zone", "light_zone_chosen_light"):
            tot[k] += a[k]
        tot["coins"].extend(a["coins"])
        tot["n_tow"].extend(a["n_tow"])
        tot["n_ants"].extend(a["n_ants"])
        tot["leaf_mean"].extend(a["leaf_mean"])
        tot["leaf_n"].extend(a["leaf_n"])
        tot["cand_n"].update(a["cand_n"])
        tot["chosen_type"].update(a["chosen_type"])
        for t, xs in a["cand_score"].items():
            tot["cand_score"][t].extend(xs)
        for sk, kv in a["strat"].items():
            for key, xs in kv.items():
                tot["strat"][sk][key].extend(xs)
    out["total"] = tot
    # 每指标：跨文件（n=16）的 mean/t95
    for k in keys:
        vals = [per_file_mean(a, k) for a in files_per_acc]
        vals = [v for v in vals if v is not None]
        out[k] = dict(n_files=len(vals), mean=t_ci(vals)[0],
                      ci=t_ci(vals)[2:], raw=vals)
    lm = [S.mean(a["leaf_mean"]) if a["leaf_mean"] else None for a in files_per_acc]
    lm = [v for v in lm if v is not None]
    out["leaf_mean"] = dict(n_files=len(lm), mean=t_ci(lm)[0], ci=t_ci(lm)[2:])
    out["files"] = files_per_acc
    return out


def fmt_ci(x: dict, scale: float = 1.0, nd: int = 4) -> str:
    if not x["n_files"]:
        return "n/a"
    lo, hi = x["ci"]
    return f"{x['mean']*scale:+.{nd}f} [{lo*scale:+.{nd}f},{hi*scale:+.{nd}f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="match_results/coin_kill_combo_ab_20261108")
    ap.add_argument("--groups", default="g1,g2,g3")
    ap.add_argument("--json", default="")
    ap.add_argument("--md-out", default="", help="把表 3/表 4 以 markdown 落到文件（给文档用）")
    ap.add_argument("--strata", action="store_true", help="额外打印分层表（默认打印）")
    a = ap.parse_args()

    root = Path(a.root)
    root = root if root.is_absolute() else REPO / root
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]

    res: dict = {}
    for g in groups:
        res[g] = {}
        for arm, sub in (("A", "dump_a"), ("B", "dump_b")):
            d = root / g / sub
            files = sorted(d.glob("*.jsonl")) if d.is_dir() else []
            accs = []
            for f in files:
                acc = new_acc()
                scan_file(f, acc)
                if acc["n_dec"]:
                    accs.append(acc)
            res[g][arm] = summarize(accs)
            print(f"[scan] {g}/{arm}: {len(accs)} 个非空 dump 文件"
                  f"（目录内 {len(files)} 个）", flush=True)

    KIND = ("HOLD", "LIGHT", "LIGHT+", "BUILD", "BUILD+", "UPG", "UPG+", "DOWN", "DOWN+", "other")
    for g in groups:
        A, B = res[g]["A"], res[g]["B"]
        print(f"\n{'='*100}\n=== {g}：dump 层（候选分 = 该候选树根 W/N = 叶子值均值；A=挑战臂 / B=现役）===\n{'='*100}")
        ta, tb = A["total"], B["total"]
        print(f"  决策数 A={ta['n_dec']} / B={tb['n_dec']}；"
              f"金币均值 A={S.mean(ta['coins']):.1f} / B={S.mean(tb['coins']):.1f}；"
              f"can_light 占比 A={100*ta['can_light']/max(1,ta['n_dec']):.1f}% / "
              f"B={100*tb['can_light']/max(1,tb['n_dec']):.1f}%；"
              f"闪电冷却=0 占比 A={100*ta['cd0']/max(1,ta['n_dec']):.1f}% / "
              f"B={100*tb['cd0']/max(1,tb['n_dec']):.1f}%")

        print("\n  ── ① 中选候选的类型分布（占决策数%）──")
        print(f"    {'类型':<8}{'A':>16}{'B':>16}{'A−B(pp)':>10}")
        for k in KIND:
            fa = 100 * ta["chosen_type"].get(k, 0) / max(1, ta["n_dec"])
            fb = 100 * tb["chosen_type"].get(k, 0) / max(1, tb["n_dec"])
            if fa == 0 and fb == 0:
                continue
            print(f"    {k:<8}{fa:>15.2f}%{fb:>15.2f}%{fa-fb:>+10.2f}")

        print("\n  ── ② 候选生成构成（每决策的候选个数，按类型）──")
        print(f"    {'类型':<8}{'A 个/决策':>12}{'B 个/决策':>12}")
        for k in KIND:
            ca = ta["cand_n"].get(k, 0) / max(1, ta["n_dec"])
            cb = tb["cand_n"].get(k, 0) / max(1, tb["n_dec"])
            if ca == 0 and cb == 0:
                continue
            print(f"    {k:<8}{ca:>12.3f}{cb:>12.3f}")

        print("\n  ── ③ 叶子值（同一决策内的候选分差；Δscore(类 − HOLD)，正 = 该类比『不做』更值）──")
        print(f"    {'指标':<22}{'A: mean[t95] (n文件)':>38}{'B: mean[t95] (n文件)':>38}")
        label = {"d_light_hold": "score(闪电)−score(HOLD)",
                 "d_build_hold": "score(建塔)−score(HOLD)",
                 "d_upg_hold": "score(升级)−score(HOLD)",
                 "d_down_hold": "score(降级)−score(HOLD)",
                 "d_light_build": "score(闪电)−score(建塔)"}
        for k in ("d_light_hold", "d_build_hold", "d_upg_hold", "d_down_hold", "d_light_build"):
            sa, sb = A[k], B[k]
            la = f"{fmt_ci(sa)} (n={sa['n_files']})"
            lb = f"{fmt_ci(sb)} (n={sb['n_files']})"
            print(f"    {label[k]:<22}{la:>38}{lb:>38}")
            if sa["n_files"] and sb["n_files"]:
                print(f"    {'  → A−B':<22}{(sa['mean']-sb['mean']):>+22.4f}"
                      f"   （两侧各自 95%CI 不含 0 才有方向性）")

        print("\n  ── ④ 各类候选 score 的**绝对值**均值（同一决策内可比，跨决策只作参考）──")
        print(f"    {'类型':<8}{'A mean':>12}{'B mean':>12}{'n_cand A':>10}{'n_cand B':>10}")
        for k in KIND:
            xa = ta["cand_score"].get(k) or []
            xb = tb["cand_score"].get(k) or []
            if not xa and not xb:
                continue
            ma = f"{S.mean(xa):+.4f}" if xa else "n/a"
            mb = f"{S.mean(xb):+.4f}" if xb else "n/a"
            print(f"    {k:<8}{ma:>12}{mb:>12}{len(xa):>10}{len(xb):>10}")

        print("\n  ── ⑤ 中选候选那棵树的叶子值（tree.leaves[].leaf_v 的均值）──")
        print(f"    A: {fmt_ci(A['leaf_mean'])}（n={A['leaf_mean']['n_files']} 文件）")
        print(f"    B: {fmt_ci(B['leaf_mean'])}（n={B['leaf_mean']['n_files']} 文件）")
        print(f"    → A−B = {A['leaf_mean']['mean']-B['leaf_mean']['mean']:+.4f}"
              "（g1 的机械项 α·coins/300 ≈ +0.03/90 金币，方向性看分层表）")

        print("\n  ── ⑥ can_light ∧ 金币≥90 的决策里，选中含闪电的比例 ──")
        za, zb = ta["light_zone"], tb["light_zone"]
        print(f"    A: {ta['light_zone_chosen_light']}/{za} = "
              f"{(100*ta['light_zone_chosen_light']/za if za else float('nan')):.1f}%")
        print(f"    B: {tb['light_zone_chosen_light']}/{zb} = "
              f"{(100*tb['light_zone_chosen_light']/zb if zb else float('nan')):.1f}%")

        # ── 分层（can_light × 金币档 × 塔数档）──
        def dd(key: str) -> float:
            return (A[key]["mean"] - B[key]["mean"]) \
                if (A[key]["n_files"] and B[key]["n_files"]) else float("nan")

        print("\n  ── ⑥b 关键判读（下面的数是 A−B 的『Δscore(类−HOLD)』之差）──")
        print("    方向提示：α>0 时『花钱类候选』的叶子值涨得比 HOLD 少 ⇒ Δscore(花钱−HOLD) 变**负**；")
        print("              K>0 时闪电/建塔（能杀蚁的）叶子值涨得多 ⇒ Δscore(闪电−HOLD) 变**正**。")
        print(f"      囤币倾向（负=更囤）：建塔 {dd('d_build_hold'):+.4f} / 升级 {dd('d_upg_hold'):+.4f}"
              f" / 降级 {dd('d_down_hold'):+.4f}")
        print(f"      放闪电倾向（正=更放）：闪电−HOLD {dd('d_light_hold'):+.4f}"
              f" / 闪电−建塔 {dd('d_light_build'):+.4f}")

        print("\n  ── ⑦ 分层 Δscore(闪电−HOLD) / Δscore(降级−HOLD) / Δscore(闪电−建塔) ──")
        strata = sorted({k for a in (A["total"], B["total"]) for k in a["strat"]})
        printed = 0
        for sk in strata:
            lines = []
            for key in ("d_light_hold", "d_down_hold", "d_light_build",
                        "d_build_hold", "d_upg_hold"):
                va = A["total"]["strat"].get(sk, {}).get(key) or []
                vb = B["total"]["strat"].get(sk, {}).get(key) or []
                if len(va) < 5 and len(vb) < 5:
                    continue
                fa = f"{S.mean(va):+.4f}(n={len(va)})" if va else "n/a"
                fb = f"{S.mean(vb):+.4f}(n={len(vb)})" if vb else "n/a"
                lines.append(f"      {key:<16} A {fa:<20} B {fb}")
            if not lines:
                continue
            printed += 1
            print(f"\n    局面 = {sk}")
            print("\n".join(lines))
        if not printed:
            print("    （没有样本 ≥5 的分层）")

    if a.json:
        p = Path(a.json)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)

        def slim(d: dict) -> dict:
            out = {}
            for g, arms in d.items():
                out[g] = {}
                for arm, s in arms.items():
                    out[g][arm] = {
                        "n_files": s["n_files"],
                        "total": {k: (v if not isinstance(v, (collections.Counter, dict)) else
                                      (dict(v) if isinstance(v, collections.Counter) else
                                       {kk: vv for kk, vv in v.items()}))
                                  for k, v in s["total"].items()
                                  if k not in ("strat", "cand_score", "coins", "n_tow", "n_ants",
                                               "leaf_mean", "leaf_n")},
                        **{k: {"n_files": s[k]["n_files"], "mean": s[k]["mean"],
                               "ci": s[k]["ci"]}
                           for k in ("d_light_hold", "d_build_hold", "d_upg_hold",
                                     "d_down_hold", "d_light_build")},
                        "leaf_mean": {"n_files": s["leaf_mean"]["n_files"],
                                      "mean": s["leaf_mean"]["mean"],
                                      "ci": s["leaf_mean"]["ci"]},
                        "cand_score_mean": {k: S.mean(v) for k, v in s["total"]["cand_score"].items() if v},
                    }
            return out

        p.write_text(json.dumps(slim(res), ensure_ascii=False, indent=1, default=str),
                     encoding="utf-8")
        print(f"\n[json] -> {p}")

    if a.md_out:
        md: list[str] = []
        md.append(f"<!-- 自动生成：analyze_coin_kill_combo_dump.py --root {root.name} -->")
        md.append("\n**表 3｜dump 层：候选分（=该候选树根 W/N = 该候选叶子值均值）**"
                  "——同一决策内候选之间可比，Δscore(X−HOLD) 正 = 该类动作比『不出手』更值\n")
        md.append("| 组 | 臂 | dump 文件 | 决策数 | Δscore(闪电−HOLD) | Δscore(闪电−建塔) | "
                  "Δscore(建塔−HOLD) | Δscore(升级−HOLD) | Δscore(降级−HOLD) | "
                  "中选树叶子值均值 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for g in groups:
            for arm in ("A", "B"):
                s = res[g][arm]
                t = s["total"]
                def cell(k: str) -> str:
                    x = s[k]
                    if not x["n_files"]:
                        return "n/a"
                    return (f"{x['mean']:+.4f} "
                            f"[{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}] (n文件={x['n_files']})")
                md.append(f"| `{g}` | {arm} | {s['n_files']} | {t['n_dec']} | "
                          f"{cell('d_light_hold')} | {cell('d_light_build')} | "
                          f"{cell('d_build_hold')} | {cell('d_upg_hold')} | "
                          f"{cell('d_down_hold')} | {s['leaf_mean']['mean']:+.4f} |")
        md.append("\n**表 4｜dump 层：中选候选构成 + 闪电区命中率**\n")
        md.append("| 组 | 臂 | HOLD | 建塔类 | 升级类 | 降级类 | 闪电类 | "
                  "can_light∧金币≥90 决策数 | 其中选中含闪电 |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for g in groups:
            for arm in ("A", "B"):
                t = res[g][arm]["total"]
                n = max(1, t["n_dec"])

                def pct(pref: str) -> str:
                    v = sum(c for k, c in t["chosen_type"].items() if k.startswith(pref))
                    return f"{100*v/n:.1f}%"
                z = t["light_zone"]
                zr = f"{t['light_zone_chosen_light']}/{z} = " \
                     f"{100*t['light_zone_chosen_light']/z:.1f}%" if z else "0"
                md.append(f"| `{g}` | {arm} | {pct('HOLD')} | {pct('BUILD')} | "
                          f"{pct('UPG')} | {pct('DOWN')} | {pct('LIGHT')} | {z} | {zr} |")
        md.append("\n> 口径：`DUMP_CANDS=chosen`（与 K_TOWER/K_KILL A/B 同口径）⇒ 只有中选候选有"
                  "完整树（`tree.leaves[].leaf_v`）；但每行 `cands` 里**所有候选都带 `score`**"
                  "（= 各自树根 W/N = 该候选所有迭代叶子值均值），所以『候选之间比叶子值』用 Δscore。"
                  "HOLD 候选 = `classes==[]` 的那个。统计单位 = 一个 dump 文件（= 一局单座位），"
                  "先按文件求均值再跨文件 t95；dump 文件名不含 seed ⇒ A/B 非配对。")
        mp = Path(a.md_out)
        mp = mp if mp.is_absolute() else REPO / mp
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\n[md] -> {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
