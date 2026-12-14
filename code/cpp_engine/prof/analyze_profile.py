"""Analyze per-phase CSV output from code/cpp_engine/prof/profile_phases.cpp.

Usage:
    python code/cpp_engine/prof/analyze_profile.py _tmp/prof/p1.csv [_tmp/prof/p2.csv ...]

Prints markdown tables:
  - per-phase us/round, share, p50/p90 (whole run and by game stage)
  - round cost vs ant count / tower count (trend)
"""
from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict

PHASES = [
    ("attack", "attack_cyc"),
    ("move.cache", "cache_cyc"),
    ("move.loop", "moveloop_cyc"),
    ("teleport", "teleport_cyc"),
    ("pheromone", "pheromone_cyc"),
    ("manage", "manage_cyc"),
    ("generate", "generate_cyc"),
    ("age", "age_cyc"),
    ("coin", "coin_cyc"),
    ("items", "items_cyc"),
]


def load(path):
    tsc_hz = None
    rows = []
    with open(path, newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
        text = "".join(lines)
    # tsc_hz from the '#' comment line
    with open(path) as f:
        for ln in f:
            if ln.startswith("# tsc_hz="):
                tsc_hz = float(ln.split("=", 1)[1])
                break
    if tsc_hz is None:
        raise SystemExit(f"{path}: missing tsc_hz")
    for r in csv.DictReader(text.splitlines()):
        d = {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in r.items()}
        if d["ended"]:
            # next_round() returned early: marks after manage_ants are unset,
            # so the trailing phase deltas underflow.  Treat them as zero.
            for _, key in PHASES:
                if d[key] < 0 or d[key] > 10**12:
                    d[key] = 0
            if d["round_cyc"] < 0 or d["round_cyc"] > 10**12:
                d["round_cyc"] = 0
            d["choose_cyc"] = 0
            d["resolve_cyc"] = 0
        rows.append(d)
    return tsc_hz, rows


def us(cycles, tsc_hz):
    return cycles * 1e6 / tsc_hz


def summarize(name, rows, tsc_hz, out):
    n = len(rows)
    total = sum(r["round_cyc"] for r in rows)
    out.append(f"### {name}: {n} rounds, mean total {us(total / n, tsc_hz):.1f} us/round\n")
    out.append("| phase | us/round (mean) | share | p50 | p90 |")
    out.append("|---|---:|---:|---:|---:|")
    for label, key in PHASES:
        vals = [r[key] for r in rows]
        s = sum(vals)
        p50 = statistics.median(vals)
        p90 = sorted(vals)[int(0.9 * (n - 1))]
        out.append(
            f"| {label} | {us(s / n, tsc_hz):.2f} | {100.0 * s / total:.1f}% | "
            f"{us(p50, tsc_hz):.2f} | {us(p90, tsc_hz):.2f} |"
        )
    # sub-splits inside move_loop
    for label, key in (("  of which choose_ant_move", "choose_cyc"),
                       ("  of which resolve_ant_step", "resolve_cyc")):
        s = sum(r[key] for r in rows)
        out.append(f"| {label} | {us(s / n, tsc_hz):.2f} | {100.0 * s / total:.1f}% | - | - |")
    other = total - sum(sum(r[k] for r in rows) for _, k in PHASES)
    out.append(f"| other (round++/judge/loop) | {us(other / n, tsc_hz):.2f} | "
               f"{100.0 * other / total:.1f}% | - | - |")
    out.append("")
    # counters
    calls = sum(r["choose_calls"] for r in rows)
    builds = sum(r["cache_builds"] for r in rows)
    out.append(f"- choose_ant_move calls/round = {calls / n:.2f}; "
               f"enhanced-cache FULL rebuilds/round = {builds / n:.2f}")
    per_build = sum(r["cache_cyc"] for r in rows) / builds if builds else 0
    out.append(f"- cache build cost = {us(per_build, tsc_hz):.2f} us per rebuild")
    per_choose = sum(r["choose_cyc"] for r in rows) / calls if calls else 0
    out.append(f"- choose_ant_move cost = {us(per_choose, tsc_hz):.2f} us per call")
    out.append("")


def binned(rows, tsc_hz, key, edges, out, title):
    out.append(f"### {title}\n")
    out.append(f"| {key} bin | rounds | mean round us | mean ants | mean towers | cache us | choose us | pheromone us |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    buckets = defaultdict(list)
    for r in rows:
        v = r[key]
        b = None
        for lo, hi in edges:
            if lo <= v <= hi:
                b = f"{lo}-{hi}"
                break
        if b is None:
            b = f">{edges[-1][1]}"
        buckets[b].append(r)
    for lo, hi in edges:
        b = f"{lo}-{hi}"
        if b not in buckets:
            continue
        rs = buckets[b]
        n = len(rs)
        out.append(
            f"| {b} | {n} | {us(sum(r['round_cyc'] for r in rs) / n, tsc_hz):.1f} | "
            f"{sum(r['ants'] for r in rs) / n:.1f} | {sum(r['towers'] for r in rs) / n:.1f} | "
            f"{us(sum(r['cache_cyc'] for r in rs) / n, tsc_hz):.1f} | "
            f"{us(sum(r['choose_cyc'] for r in rs) / n, tsc_hz):.1f} | "
            f"{us(sum(r['pheromone_cyc'] for r in rs) / n, tsc_hz):.1f} |"
        )
    out.append("")


def main(paths):
    all_rows = []
    out = []
    for p in paths:
        tsc_hz, rows = load(p)
        out.append(f"## {p}\n")
        summarize("whole game", rows, tsc_hz, out)
        stages = [("early (1-40)", lambda r: r["round"] <= 40),
                  ("mid (41-120)", lambda r: 41 <= r["round"] <= 120),
                  ("late (121+)", lambda r: r["round"] > 120)]
        for name, pred in stages:
            sub = [r for r in rows if pred(r)]
            if sub:
                summarize(name, sub, tsc_hz, out)
        binned(rows, tsc_hz, "towers", [(0, 4), (5, 10), (11, 20), (21, 30), (31, 99)],
               out, "round cost vs tower count")
        binned(rows, tsc_hz, "ants", [(0, 10), (11, 30), (31, 60), (61, 100), (101, 999)],
               out, "round cost vs ant count")
        all_rows.extend(rows)
    if len(paths) > 1:
        # pooled tsc_hz from first file is fine (same machine)
        tsc_hz, _ = load(paths[0])
        out.append("## pooled (all files)\n")
        summarize("pooled", all_rows, tsc_hz, out)
    text = "\n".join(out)
    print(text)
    with open("_tmp/prof/analysis.md", "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
