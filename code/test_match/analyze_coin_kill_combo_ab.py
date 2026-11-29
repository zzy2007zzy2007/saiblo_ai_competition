"""COIN_ALPHA × K_KILL 组合试验（2026-11-08）分析：胜率 / Δhp / 行为。

方案：`docs/plan_coin_kill_combo_20261108.md`
产物：`match_results/coin_kill_combo_ab_20261108/{g1,g2,g3}/seed*_p*.log`（ab_search_modes --paired-sides）
      行为：`--trace-ops` 的对局日志（`towers=` / `ants=`）+ `training_history/progress/<tag>_<stamp>/`
      的逐回合进度（`round=N HP0=.. G0=.. P0=[BUILD(..)] P1=[..]`）。

座位约定（**别读反**）：文件名 `seed<seed>_p<a>.log` 里的 `a` = A 臂（挑战臂）坐的座位。
  A = 挑战臂（ab_search_modes 的 --flat-env），B = 现役（--mcts-env）。
  A 胜率 >50% 或 Δhp(A−B) >0 ⇒ 挑战臂更好。

读数：
  1. 每组 A 胜率（W-L，**只有 verdict=engine 算有效局**）+ Wilson 95% CI；
  2. 配对 Δhp（按 seed 把两座位平均；t 95% CI）；
  3. 行为（口径与 `analyze_tower_k_behavior.py` / `analyze_killk_kills.py` 一致）：
     建塔/拆塔/升级 每百回合、HOLD%、闪电每百回合、平均塔数、击杀/局、基地血末值、崩速/回合、
     决策前金币 ≥90 的占比（"攒到 90"）。

用法（git-bash / pwsh 均可）：
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_coin_kill_combo_ab.py
    # 只要某一组：--groups g1
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import statistics as S
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VALID_VERDICT = "engine"
DEFAULT_ROOT = "match_results/coin_kill_combo_ab_20261108"
DEFAULT_PROGRESS_ROOT = "training_history/progress"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

RE_PROG = re.compile(
    r"round=(\d+) HP0=(-?\d+) HP1=(-?\d+) G0=(-?\d+) G1=(-?\d+)\s+"
    r"P0=\[(.*?)\]\s+P1=\[(.*?)\]")
RE_OPNAME = re.compile(r"([A-Z_]+)\(")
RE_TOW = re.compile(r"\[round (\d+)\] towers=\[(.*)\]")
RE_TOW_ITEM = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)")
RE_ANTS = re.compile(r"\[round (\d+)\] ants=\[(.*)\]")
RE_ANT = re.compile(r"\((\d+),\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+)")

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
        20: 2.086, 30: 2.042, 60: 2.000, 120: 1.980}


def t_ci(xs: list[float]) -> tuple[float, float, float, float]:
    """(mean, se, lo95, hi95)；n<2 时 CI 为 nan。"""
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 4
    mean = S.mean(xs)
    if n < 2:
        return (mean, float("nan"), float("nan"), float("nan"))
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
    return (mean, se, mean - tv * se, mean + tv * se)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def load_ladder():
    spec = importlib.util.spec_from_file_location("ladder_for_ckc", REPO / "_tmp_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def find_progress(progress_root: Path, group: str, seed: int, side: int,
                  tag: str | None = None) -> Path | None:
    """`<progress_root>/<group>_<stamp>/az_progress_seed<seed>_<tag>_p<side>.txt`。

    `tag` 缺省 = group。⚠️ 2026-11-12 加：有些驱动脚本用 `AB_SEARCH_SUFFIX_TAG` 让 progress
    **文件名**的 tag 与目录前缀不同（例：目录 `value_v1_vs_incumbent_ab_20261111_<stamp>/`、
    文件里是 `az_progress_seed100_v1ab_p0.txt`），所以拆出 `tag` 参数（缺省行为不变）。
    同一 tag 跑过多批（sanity + 正式）⇒ 只取 **mtime 最新** 的那份。
    """
    tag = tag or group
    pat = f"az_progress_seed{seed}_{tag}_p{side}.txt"
    best: Path | None = None
    for d in progress_root.glob(f"{group}_*"):
        if not d.is_dir():
            continue
        f = d / pat
        if f.is_file() and (best is None or f.stat().st_mtime > best.stat().st_mtime):
            best = f
    return best


def kills_from_trace(log_path: Path, hp_by_round: dict[int, tuple[int, int]]) -> dict[int, int]:
    """逐回合归因击杀（口径抄 `analyze_killk_kills.py`）：
    `击杀 = len(消失) − 老死(工蚁 age≥65) − 抵达基地(对方基地血下降数)`，按 pl（击杀方）累加。
    """
    ants: dict[int, list[tuple[int, int, int, int, int]]] = {}
    try:
        fh = log_path.open(encoding="utf-8", errors="replace")
    except OSError:
        return {0: 0, 1: 0}
    with fh:
        for ln in fh:
            mm = RE_ANTS.search(ln)
            if not mm:
                continue
            ants[int(mm.group(1))] = [
                (int(i), int(p), int(h), int(k), int(ag))
                for (i, p, _x, _y, h, k, ag) in RE_ANT.findall(mm.group(2))]
    kills = {0: 0, 1: 0}
    for r in sorted(ants):
        if (r + 1) not in ants or r not in hp_by_round or (r + 1) not in hp_by_round:
            continue
        for pl in (0, 1):
            en = 1 - pl
            before = {i: (h, k, ag) for (i, p, h, k, ag) in ants[r] if p == en}
            after = {i for (i, p, _h, _k, _ag) in ants[r + 1] if p == en}
            gone = [(h, k, ag) for i, (h, k, ag) in before.items() if i not in after]
            if not gone:
                continue
            old = sum(1 for (_h, k, ag) in gone if k == 0 and ag >= 65)
            arr = max(0, hp_by_round[r][pl] - hp_by_round[r + 1][pl])
            kills[pl] += max(0, len(gone) - old - arr)
    return kills


def towers_from_trace(log_path: Path) -> dict[int, tuple[int, int]]:
    """`[round N] towers=[(id, player, x, y, type, hp), ...]` ⇒ {round: (塔数P0, 塔数P1)}。"""
    out: dict[int, tuple[int, int]] = {}
    try:
        fh = log_path.open(encoding="utf-8", errors="replace")
    except OSError:
        return out
    with fh:
        for ln in fh:
            mm = RE_TOW.search(ln)
            if not mm:
                continue
            items = RE_TOW_ITEM.findall(mm.group(2))
            out[int(mm.group(1))] = (sum(1 for it in items if int(it[1]) == 0),
                                     sum(1 for it in items if int(it[1]) == 1))
    return out


def analyze_group(group: str, root: Path, progress_root: Path, seeds: list[int], ladder,
                  progress_tag: str | None = None) -> dict:
    gdir = root / group
    rows: list[dict] = []
    invalid: list[tuple[str, str]] = []
    missing: list[str] = []
    # 行为聚合：A/B 各一份
    agg = {k: dict(rounds=0, ops=collections.Counter(), dec=0, n90=0,
                   tow=[], hp_last=[], slope=[], kills=[], tgames=0, ncoins=0, coins=[])
           for k in ("A", "B")}

    for seed in seeds:
        for side in (0, 1):
            label = f"seed{seed}_p{side}"
            log = gdir / f"{label}.log"
            if not log.is_file():
                missing.append(label)
                continue
            g = ladder.read_game(log, str(seed))
            verdict = g.get("verdict")
            if verdict != VALID_VERDICT:
                invalid.append((label, str(verdict)))
                continue
            hp = g.get("hp") or (0, 0)
            ws = g.get("winner_side")
            a_seat = side
            a_won = (ws == ("p0" if a_seat == 0 else "p1"))
            rows.append(dict(seed=seed, side=side, label=label, a_seat=a_seat,
                             winner_side=ws, rounds=g.get("rounds"),
                             a_won=a_won, a_hp=hp[a_seat], b_hp=hp[1 - a_seat],
                             dhp=hp[a_seat] - hp[1 - a_seat]))

            # ── 行为：progress（op / HP / 金币）+ trace（塔 / 蚁）──
            pf = find_progress(progress_root, group, seed, side, progress_tag)
            hp_by_round: dict[int, tuple[int, int]] = {}
            if pf is None:
                continue
            with pf.open(encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    mm = RE_PROG.search(ln)
                    if not mm:
                        continue
                    r = int(mm.group(1))
                    hp_by_round[r] = (int(mm.group(2)), int(mm.group(3)))
                    coins = (int(mm.group(4)), int(mm.group(5)))
                    ops_pair = (RE_OPNAME.findall(mm.group(6)), RE_OPNAME.findall(mm.group(7)))
                    for key, seat in (("A", a_seat), ("B", 1 - a_seat)):
                        d = agg[key]
                        d["rounds"] += 1
                        d["dec"] += 1
                        ops = ops_pair[seat]
                        if not ops:
                            d["ops"]["HOLD"] += 1
                        for x in ops:
                            d["ops"][x] += 1
                        d["ncoins"] += 1
                        c = coins[seat]
                        d["coins"].append(c)
                        if c >= 90:
                            d["n90"] += 1
            tow = towers_from_trace(log)
            common = sorted(set(tow) & set(hp_by_round))
            if common:
                for key, seat in (("A", a_seat), ("B", 1 - a_seat)):
                    d = agg[key]
                    d["tow"].extend([tow[r][seat] for r in common])
                    d["hp_last"].append(hp_by_round[common[-1]][seat])
                    span = max(1, common[-1] - common[0])
                    d["slope"].append((hp_by_round[common[-1]][seat]
                                       - hp_by_round[common[0]][seat]) / span)
            kills = kills_from_trace(log, hp_by_round)
            for key, seat in (("A", a_seat), ("B", 1 - a_seat)):
                agg[key]["kills"].append(kills[seat])
                agg[key]["tgames"] += 1

    n = len(rows)
    wins = sum(1 for r in rows if r["a_won"])
    rate = wins / n if n else float("nan")
    w_lo, w_hi = wilson(wins, n)
    by_seed: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    paired = [S.mean([x["dhp"] for x in by_seed[s]]) for s in seeds if len(by_seed.get(s, [])) == 2]
    dhp_m, dhp_se, dhp_lo, dhp_hi = t_ci(paired)

    def beh(key: str) -> dict:
        d = agg[key]
        nr = max(1, d["rounds"])
        return dict(
            rounds=d["rounds"], games=d["tgames"],
            build_per100=100 * d["ops"].get("BUILD", 0) / nr,
            down_per100=100 * d["ops"].get("DOWNGRADE", 0) / nr,
            upg_per100=100 * d["ops"].get("UPGRADE", 0) / nr,
            light_per100=100 * d["ops"].get("LIGHTNING", 0) / nr,
            light_per_game=(d["ops"].get("LIGHTNING", 0) / d["tgames"]) if d["tgames"] else float("nan"),
            hold_pct=100 * d["ops"].get("HOLD", 0) / nr,
            towers=(S.mean(d["tow"]) if d["tow"] else float("nan")),
            kills_per_game=(S.mean(d["kills"]) if d["kills"] else float("nan")),
            hp_last=(S.mean(d["hp_last"]) if d["hp_last"] else float("nan")),
            slope=(S.mean(d["slope"]) if d["slope"] else float("nan")),
            coins_mean=(S.mean(d["coins"]) if d["coins"] else float("nan")),
            n90_pct=(100 * d["n90"] / d["ncoins"]) if d["ncoins"] else float("nan"),
            ops=dict(d["ops"]),
        )

    return dict(group=group, n=n, wins=wins, losses=n - wins, rate=rate,
                wilson=[w_lo, w_hi], rows=rows, invalid=invalid, missing=missing,
                paired_dhp=paired, dhp_mean=dhp_m, dhp_se=dhp_se,
                # 基地血末值 = RESULT 行的 base_hp（权威值，终局那一刻），A/B 各一
                hp_final_A=(S.mean([r["a_hp"] for r in rows]) if rows else float("nan")),
                hp_final_B=(S.mean([r["b_hp"] for r in rows]) if rows else float("nan")),
                dhp_t95=[dhp_lo, dhp_hi], A=beh("A"), B=beh("B"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--progress-root", default=DEFAULT_PROGRESS_ROOT)
    ap.add_argument("--progress-tag", default="",
                    help="progress **文件名**里的 tag（缺省=group；驱动脚本用 AB_SEARCH_SUFFIX_TAG "
                         "导致文件名 tag 与目录前缀不同时才需要，例 --progress-tag v1ab）")
    ap.add_argument("--groups", default="g1,g2,g3")
    ap.add_argument("--seeds", default="100-107")
    ap.add_argument("--json", default="")
    ap.add_argument("--md-out", default="", help="把表 1/表 2 以 markdown 落到文件（给文档用）")
    args = ap.parse_args()

    root = Path(args.root)
    root = root if root.is_absolute() else REPO / root
    proot = Path(args.progress_root)
    proot = proot if proot.is_absolute() else REPO / proot
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    seeds = parse_seeds(args.seeds)
    ladder = load_ladder()

    res = [analyze_group(g, root, proot, seeds, ladder, a.progress_tag or None) for g in groups]

    print(f"=== COIN_ALPHA × K_KILL 组合试验（{root.name}）seeds {seeds[0]}..{seeds[-1]} × 2 座位 ===")
    print("座位约定：A = 挑战臂（--flat-env），B = 现役（--mcts-env）；"
          "A 胜率>50% 或 Δhp(A−B)>0 ⇒ 挑战臂更好\n")
    print("── 1) 胜率（有效局口径 verdict=engine）与配对 Δhp ──")
    print(f"  {'组':<4}{'n':>3}{'有效/计划':>10}{'W-L':>9}{'A 胜率':>9}{'Wilson95':>17}"
          f"{'Δhp配对':>9}{'t95':>17}{'无效':>5}")
    for r in res:
        planned = len(seeds) * 2
        wl = f"{r['wins']}W-{r['losses']}L"
        valid_s = f"{r['n']}/{planned}"
        t95 = (f"[{r['dhp_t95'][0]:+.1f},{r['dhp_t95'][1]:+.1f}]"
               if len(r["paired_dhp"]) > 1 else "n/a")
        rate = f"{r['rate']:>8.1%}" if r["n"] else "    n/a"
        wil = (f"[{r['wilson'][0]:.3f},{r['wilson'][1]:.3f}]" if r["n"] else "n/a")
        print(f"  {r['group']:<4}{r['n']:>3}{valid_s:>10}{wl:>9}{rate}"
              f"{wil:>17}{r['dhp_mean']:>+9.1f}{t95:>17}{len(r['invalid']):>5}")
        if r["invalid"]:
            print(f"       无效局: {', '.join(f'{l}({v})' for l, v in r['invalid'])}")
        if r["missing"]:
            print(f"       缺日志: {', '.join(r['missing'])}")

    print("\n── 2) 逐组逐局 Δhp（A−B，按座位）──")
    for r in res:
        if not r["rows"]:
            continue
        print(f"  [{r['group']}] " + "  ".join(
            f"{x['label']}:{x['dhp']:+d}" for x in r["rows"]))
        unpaired = [x["dhp"] for x in r["rows"]]
        print(f"        不配对 mean={S.mean(unpaired):+.1f} median={S.median(unpaired):+.1f} "
              f"min={min(unpaired):+d} max={max(unpaired):+d}；"
              f"配对(按 seed 平均) mean={r['dhp_mean']:+.1f} n={len(r['paired_dhp'])}")

    print("\n── 3) 行为（per-100-round 口径；A=挑战臂 / B=现役）──")
    print(f"  {'组':<4}{'臂':<3}{'局数':>5}{'回合':>6}{'塔数':>7}{'建塔':>7}{'拆塔':>7}"
          f"{'升级':>7}{'HOLD%':>7}{'闪电/百回':>10}{'闪电/局':>8}{'击杀/局':>8}"
          f"{'金币均值':>9}{'≥90%':>7}{'血末值':>8}{'崩速':>8}")
    for r in res:
        for key in ("A", "B"):
            b = r[key]
            nm = "A" if key == "A" else "B"
            print(f"  {r['group']:<4}{nm:<3}{b['games']:>5}{b['rounds']:>6}{b['towers']:>7.2f}"
                  f"{b['build_per100']:>7.1f}{b['down_per100']:>7.1f}{b['upg_per100']:>7.1f}"
                  f"{b['hold_pct']:>7.1f}{b['light_per100']:>10.2f}{b['light_per_game']:>8.2f}"
                  f"{b['kills_per_game']:>8.1f}{b['coins_mean']:>9.1f}{b['n90_pct']:>7.1f}"
                  f"{b['hp_last']:>8.1f}{b['slope']:>+8.3f}")
    print("  （另：基地血末值按 RESULT 行的 base_hp 计 — "
          + "；".join(f"{r['group']}: A={r['hp_final_A']:.1f} B={r['hp_final_B']:.1f} "
                      f"差={r['hp_final_A']-r['hp_final_B']:+.1f}" for r in res) + "）")

    out = dict(seeds=seeds, groups=groups, root=str(root),
               results=[dict(kv for kv in r.items() if kv[0] != "rows") | {
                   "rows": r["rows"]} for r in res])
    if args.json:
        p = Path(args.json)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[json] -> {p}")

    if args.md_out:
        md: list[str] = []
        md.append(f"<!-- 自动生成：analyze_coin_kill_combo_ab.py --root {root.name} -->")
        md.append("\n**表 1｜胜率与配对 Δhp**（有效局口径 = 日志 `verdict=engine`；"
                  "A=挑战臂，B=现役）\n")
        md.append("| 组 | 有效/计划 | 胜率 | W-L | Wilson 95% | Δhp 配对均值 | t95 |")
        md.append("|---|---|---|---|---|---|---|")
        for r in res:
            planned = len(seeds) * 2
            t95 = (f"[{r['dhp_t95'][0]:+.1f}, {r['dhp_t95'][1]:+.1f}]"
                   if len(r["paired_dhp"]) > 1 else "n/a")
            md.append(f"| `{r['group']}` | {r['n']}/{planned} | "
                      f"{r['rate']:.1%} | {r['wins']}W-{r['losses']}L | "
                      f"[{r['wilson'][0]:.3f}, {r['wilson'][1]:.3f}] | "
                      f"{r['dhp_mean']:+.1f} | {t95} |")
        md.append("\n**表 2｜行为**（per-100-round；塔数/击杀/血/崩速为局均）\n")
        md.append("| 组 | 臂 | 局数 | 平均塔数 | 建塔 | 拆塔 | 升级 | HOLD% | 闪电/百回合 | "
                  "闪电/局 | 击杀/局 | 金币均值 | 决策前≥90金币% | 基地血末值(trace) | 崩速/回合 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in res:
            for key in ("A", "B"):
                b = r[key]
                md.append(f"| `{r['group']}` | {key} | {b['games']} | {b['towers']:.2f} | "
                          f"{b['build_per100']:.1f} | {b['down_per100']:.1f} | "
                          f"{b['upg_per100']:.1f} | {b['hold_pct']:.1f} | "
                          f"{b['light_per100']:.2f} | {b['light_per_game']:.2f} | "
                          f"{b['kills_per_game']:.1f} | {b['coins_mean']:.1f} | "
                          f"{b['n90_pct']:.1f} | {b['hp_last']:.1f} | {b['slope']:+.3f} |")
        md.append("\n**表 2b｜基地血末值（RESULT 行 base_hp 均值，权威终局值）**\n")
        md.append("| 组 | A 末值 | B 末值 | A−B |")
        md.append("|---|---|---|---|")
        for r in res:
            md.append(f"| `{r['group']}` | {r['hp_final_A']:.1f} | {r['hp_final_B']:.1f} | "
                      f"{r['hp_final_A']-r['hp_final_B']:+.1f} |")
        md.append("\n> 口径：建塔=op11 / 拆塔=op13 / 升级=op12 / 闪电=op21，均为「该臂每 100 个"
                  "决策回合出现次数」；HOLD% = 该臂空 op（不出手）的回合占比；击杀 = 逐回合"
                  "「消失 − 老死(age≥65) − 抵达基地」归因（抄 `analyze_killk_kills.py`）。")
        mp = Path(args.md_out)
        mp = mp if mp.is_absolute() else REPO / mp
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\n[md] -> {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
