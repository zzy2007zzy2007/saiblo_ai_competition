"""pin 动作注入诊断分析（A = 纯 unified + 注入 pin 动作 vs B = pin）。

主读数：
  1. A 臂胜率（Wilson 95%）+ 血差 Δhp（按 seed 配对 t 95%）——判定"候选问题 vs 评估问题"。
  2. **注入的 pin 动作被选中/一致率**：从 A 臂 stderr 的 `[oracle] inject round=... hit=...` 统计
     `hit`（我们最终动作 == pin 这一手）、`new`（新增候选）、`dup`（与已有候选重复）、
     `hit_sel`（注入的额外候选被搜索选中，`[oracle] 🎯 注入命中` 行）。

用法：
  D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_pin_inject_ab.py \
      --seeds 100-107 [--json match_results/pin_inject_ab/summary.json]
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
OUTDIR = REPO / "match_results" / "pin_inject_ab"
VALID_VERDICT = "engine"
STDERR_TAG = "pininj"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def _load_ladder():
    spec = importlib.util.spec_from_file_location("ladder_for_pininj", REPO / "_tmp_ladder.py")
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


# [oracle] inject round=0 action=((11,5,11),(11,4,2)) dup=0 new=1 chosen=((11,5,3),(11,5,11)) hit=0
RE_INJECT = re.compile(r"\[oracle\] inject round=\d+ action=.*? dup=(?P<dup>\S+) "
                       r"new=(?P<new>\S+) chosen=.*? hit=(?P<hit>\S+)")
RE_HIT_SEL = re.compile(r"\[oracle\] 🎯 注入命中")


def _inject_stats(stderr_path: Path) -> dict:
    out = dict(rounds=0, hit=0, new=0, dup=0, hit_sel=0)
    try:
        txt = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for ln in txt.splitlines():
        m = RE_INJECT.search(ln)
        if m:
            out["rounds"] += 1
            if m.group("hit") == "1":
                out["hit"] += 1
            if m.group("new") == "1":
                out["new"] += 1
            elif m.group("dup") == "1":
                out["dup"] += 1
            continue
        if RE_HIT_SEL.search(ln):
            out["hit_sel"] += 1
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

    print(f"=== A(纯unified+注入pin动作) vs B(pin)：{n_valid} 局 A/B（seeds "
          f"{seeds[0]}..{seeds[-1]} × 2 座位）===")
    print(f"有日志 {n_valid + len(invalid) + len(missing)} 有效 {n_valid} 无效 {len(invalid)} 缺 {len(missing)}")
    if missing:
        print(f"  缺日志: {missing}")
    if invalid:
        print(f"  无效: {invalid}")
    print(f"\n--- ① A 臂胜率 ---")
    print(f"  {wins}W-{losses}L / {n_valid} 局 = {rate:.4f}  Wilson 95% = [{w_lo:.4f}, {w_hi:.4f}]")
    print(f"\n--- ② 血差 Δhp = A_hp − B_hp ---")
    print(f"  按 seed 配对（n={len(paired_dhp)} 对）: mean={mean_dhp:+.1f}  "
          f"t95=[{dhp_lo:+.1f}, {dhp_hi:+.1f}]  (se={se_dhp:.1f})")
    if rows:
        all_dhp = [r["dhp"] for r in rows]
        print(f"  参考（{len(all_dhp)} 局不配对）: mean={st.mean(all_dhp):+.1f}  median={st.median(all_dhp):+.1f}")

    print("\n--- 逐局 ---")
    for r in rows:
        print(f"  {r['label']} P{r['side']} {'A' if r['a_won'] else 'B(pin)'} "
              f"rounds={r['rounds']} A_hp={r['a_hp']} B_hp={r['b_hp']} Δhp={r['dhp']:+d}")

    # ── 注入统计（从 A 臂 stderr）────────────────────────────────────────────
    print("\n--- ③ 注入的 pin 动作被选中/一致率（A 臂 stderr）---")
    agg = dict(rounds=0, hit=0, new=0, dup=0, hit_sel=0)
    stderr_dir = REPO / "match_results"
    for seed in seeds:
        for side in (0, 1):
            a_seat = side
            a_file = stderr_dir / (f"ai{a_seat}_az_bridge_ai_seed{seed}_{STDERR_TAG}_p{side}.stderr.log")
            s = _inject_stats(a_file)
            for k in agg:
                agg[k] += s[k]
    n_r = agg["rounds"]
    if n_r:
        print(f"  注入回合数 = {n_r}")
        print(f"  hit（最终动作==pin这一手）: {agg['hit']}/{n_r} = {100.0*agg['hit']/n_r:.1f}%")
        print(f"  new（pin动作是新增候选）: {agg['new']}/{n_r} = {100.0*agg['new']/n_r:.1f}%")
        print(f"  dup（pin动作与已有候选重复）: {agg['dup']}/{n_r} = {100.0*agg['dup']/n_r:.1f}%")
        print(f"  hit_sel（注入的额外候选被搜索选中）: {agg['hit_sel']}/{n_r} = "
              f"{100.0*agg['hit_sel']/n_r:.1f}%")
    else:
        print("  无 [oracle] inject 行（oracle 未启用或全 NA）")

    out = dict(
        seeds=seeds, n_valid=n_valid, missing=missing, invalid=invalid,
        wins=wins, losses=losses, rate=rate, wilson=[w_lo, w_hi],
        paired_dhp=paired_dhp, dhp_mean=mean_dhp, dhp_t95=[dhp_lo, dhp_hi],
        inject=agg,
        hit_rate=(agg["hit"] / n_r) if n_r else None,
        new_rate=(agg["new"] / n_r) if n_r else None,
        dup_rate=(agg["dup"] / n_r) if n_r else None,
        hit_sel_rate=(agg["hit_sel"] / n_r) if n_r else None,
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
