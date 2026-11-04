"""强制拆塔凑90放闪电 vs 原版 unified 分析（A=强制拆塔放闪电，B=原版 unified）。

主读数：
  1. A 胜率（Wilson 95%）+ 血差 Δhp（按 seed 配对 t 95%）。
  2. 行为：A 臂强制拆塔次数（downs）、强制放闪电次数（lightning）、攒90占比 —— 从 stderr 的
     `[salvage] round=.. downs=.. coins_before=.. coins_after=.. lightning=1` 行统计。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_force_salvage_ab.py \
      --seeds 100-107 [--json match_results/force_salvage_ab/summary.json]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTDIR = REPO / "match_results" / "force_salvage_ab"
VALID_VERDICT = "engine"
STDERR_TAG = "forcesalvage"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def _load_ladder():
    spec = importlib.util.spec_from_file_location("ladder_for_fsalv", REPO / "_tmp_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _parse_seeds(spec: str) -> list[int]:
    out = []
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


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def t_ci(xs, z=None):
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 4
    mean = st.mean(xs)
    if n == 1:
        return (mean, float("nan"), mean, mean)
    sd = st.stdev(xs)
    se = sd / math.sqrt(n)
    if z is None:
        _T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086,
              30: 2.042, 60: 2.000, 120: 1.980}
        df = n - 1
        tv = _T.get(df, 2.0)
        z = tv
    return (mean, se, mean - z * se, mean + z * se)


# [salvage] round=123 downs=2 coins_before=34 coins_after=101 lightning=1
RE_SALVAGE = re.compile(r"\[salvage\] round=\d+ downs=(?P<downs>\d+) "
                        r"coins_before=\d+ coins_after=\d+ lightning=(?P<light>\d+)")


def _salvage_stats(stderr_path: Path) -> dict:
    out = dict(events=0, downs=0, lightning=0)
    try:
        txt = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for ln in txt.splitlines():
        m = RE_SALVAGE.search(ln)
        if m:
            out["events"] += 1
            out["downs"] += int(m.group("downs"))
            out["lightning"] += int(m.group("light"))
    return out


RE_ACT = re.compile(r"\[act\] round=(?P<r>\d+) n=(?P<n>\d+) ops=\[(?P<ops>.*?)\]")
RE_OP = re.compile(r"\((\d+), (-?\d+), (-?\d+)\)")
RE_ROUND = re.compile(r"\[azai\] round=(?P<r>\d+) hp=\[(?P<h0>-?\d+), (?P<h1>-?\d+)\] "
                      r"coins=\[(?P<c0>-?\d+), (?P<c1>-?\d+)\]")


def _behavior(stderr_path: Path, seat: int) -> dict:
    out = dict(decisions=0, holds=0, ops=collections.Counter(), n90=0, n_coins=0)
    try:
        txt = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for ln in txt.splitlines():
        m = RE_ACT.search(ln)
        if m:
            out["decisions"] += 1
            ops = [(int(a), int(b), int(c)) for a, b, c in RE_OP.findall(m.group("ops"))]
            if not ops:
                out["holds"] += 1
            for (t, _a, _b) in ops:
                out["ops"][t] += 1
            continue
        m = RE_ROUND.search(ln)
        if m:
            coins = int(m.group("c0" if seat == 0 else "c1"))
            out["n_coins"] += 1
            if coins >= 90:
                out["n90"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-107")
    ap.add_argument("--out-dir", default=str(OUTDIR))
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    seeds = _parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    ladder = _load_ladder()

    rows = []
    missing, invalid = [], []
    for seed in seeds:
        for side in (0, 1):
            label = f"seed{seed}_p{side}"
            log_path = out_dir / f"{label}.log"
            if not log_path.is_file():
                missing.append(label)
                continue
            g = ladder.read_game(log_path, str(seed))
            verdict = g.get("verdict")
            if verdict != VALID_VERDICT:
                invalid.append((label, str(verdict)))
                continue
            hp = g.get("hp") or (0, 0)
            ws = g.get("winner_side")
            a_seat = side
            a_won = (ws == ("p0" if a_seat == 0 else "p1"))
            a_hp = hp[a_seat]
            b_hp = hp[1 - a_seat]
            rows.append(dict(seed=seed, side=side, label=label, winner_side=ws,
                             rounds=g.get("rounds"), a_won=a_won, dhp=a_hp - b_hp,
                             a_hp=a_hp, b_hp=b_hp))

    n_valid = len(rows)
    wins = sum(1 for r in rows if r["a_won"])
    losses = sum(1 for r in rows if not r["a_won"])
    rate = wins / n_valid if n_valid else float("nan")
    w_lo, w_hi = wilson(wins, n_valid)

    by_seed = collections.defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    paired_dhp = []
    for seed in seeds:
        gs = by_seed.get(seed, [])
        if len(gs) == 2:
            paired_dhp.append(st.mean([g["dhp"] for g in gs]))
    mean_dhp, se_dhp, dhp_lo, dhp_hi = t_ci(paired_dhp)

    print(f"=== A(强制拆塔放闪电) vs B(原版 unified)：{n_valid} 局 A/B（seeds "
          f"{seeds[0]}..{seeds[-1]} × 2 座位）===")
    print(f"有日志 {n_valid + len(invalid) + len(missing)} 有效 {n_valid} 无效 {len(invalid)} 缺 {len(missing)}")
    if missing:
        print(f"  缺日志: {missing}")
    if invalid:
        print(f"  无效: {invalid}")
    print(f"\n--- ① A 胜率 ---")
    print(f"  {wins}W-{losses}L / {n_valid} 局 = {rate:.4f}  Wilson 95% = [{w_lo:.4f}, {w_hi:.4f}]")
    print(f"\n--- ② 血差 Δhp = A_hp − B_hp ---")
    print(f"  按 seed 配对（n={len(paired_dhp)} 对）: mean={mean_dhp:+.1f}  "
          f"t95=[{dhp_lo:+.1f}, {dhp_hi:+.1f}]  (se={se_dhp:.1f})")
    if rows:
        all_dhp = [r["dhp"] for r in rows]
        print(f"  参考（{len(all_dhp)} 局不配对）: mean={st.mean(all_dhp):+.1f}  median={st.median(all_dhp):+.1f}")

    print("\n--- 逐局 ---")
    for r in rows:
        print(f"  {r['label']} P{r['side']} {'A' if r['a_won'] else 'B'} "
              f"rounds={r['rounds']} A_hp={r['a_hp']} B_hp={r['b_hp']} Δhp={r['dhp']:+d}")

    # ── 行为（A 臂强制拆塔/放闪电 + 双方 op 构成 + 攒90）────────────────────
    print("\n--- ③ 行为 ---")
    agg = {"A": dict(decisions=0, holds=0, ops=collections.Counter(), n90=0, n_coins=0),
           "B": dict(decisions=0, holds=0, ops=collections.Counter(), n90=0, n_coins=0)}
    salv = dict(events=0, downs=0, lightning=0)
    stderr_dir = REPO / "match_results"
    for seed in seeds:
        for side in (0, 1):
            a_seat = side
            a_file = stderr_dir / (f"ai{a_seat}_az_bridge_ai_seed{seed}_{STDERR_TAG}_p{side}.stderr.log")
            b_file = stderr_dir / (f"ai{1 - a_seat}_az_bridge_ai_seed{seed}_{STDERR_TAG}_p{side}.stderr.log")
            ba = _behavior(a_file, a_seat)
            bb = _behavior(b_file, 1 - a_seat)
            ss = _salvage_stats(a_file)
            for k, v in ba.items():
                if k == "ops":
                    agg["A"]["ops"].update(v)
                else:
                    agg["A"][k] += v
            for k, v in bb.items():
                if k == "ops":
                    agg["B"]["ops"].update(v)
                else:
                    agg["B"][k] += v
            for k in salv:
                salv[k] += ss[k]

    print(f"  A 臂强制拆塔放闪电事件 = {salv['events']}，累计拆塔 {salv['downs']} 次、放闪电 {salv['lightning']} 次")
    a_dec, b_dec = agg["A"]["decisions"], agg["B"]["decisions"]
    print(f"  决策 A={a_dec} B={b_dec}")
    print(f"  闪电(op21) 发出: A={agg['A']['ops'].get(21, 0)}  B={agg['B']['ops'].get(21, 0)}")
    print(f"  降级(op13) 发出: A={agg['A']['ops'].get(13, 0)}  B={agg['B']['ops'].get(13, 0)}")
    print(f"  建塔(op11) 发出: A={agg['A']['ops'].get(11, 0)}  B={agg['B']['ops'].get(11, 0)}")
    print(f"  HOLD: A={agg['A']['holds']}  B={agg['B']['holds']}")
    if agg["A"]["n_coins"] and agg["B"]["n_coins"]:
        print(f"  攒到90: A={agg['A']['n90']}/{agg['A']['n_coins']} = {100.0*agg['A']['n90']/agg['A']['n_coins']:.1f}%   "
              f"B={agg['B']['n90']}/{agg['B']['n_coins']} = {100.0*agg['B']['n90']/agg['B']['n_coins']:.1f}%")

    out = dict(
        seeds=seeds, n_valid=n_valid, missing=missing, invalid=invalid,
        wins=wins, losses=losses, rate=rate, wilson=[w_lo, w_hi],
        paired_dhp=paired_dhp, dhp_mean=mean_dhp, dhp_t95=[dhp_lo, dhp_hi],
        salvage=salv,
        behavior_A=dict(decisions=a_dec, holds=agg["A"]["holds"], ops=dict(agg["A"]["ops"]),
                        n90=agg["A"]["n90"], n_coins=agg["A"]["n_coins"]),
        behavior_B=dict(decisions=b_dec, holds=agg["B"]["holds"], ops=dict(agg["B"]["ops"]),
                        n90=agg["B"]["n90"], n_coins=agg["B"]["n_coins"]),
    )
    if args.json:
        p = Path(args.json)
        if not p.is_absolute():
            p = REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[json] -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
