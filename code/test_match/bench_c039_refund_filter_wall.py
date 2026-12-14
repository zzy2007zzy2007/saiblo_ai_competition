"""Measure the complete refund QUICK supplement on the frozen C035 roots."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np

import c032_lightning_timing as cohort
from collect_c030_demolish_build_offline import score_action, setup_bridge
from collect_c034_refund_quick import refund_groups
from collect_c035_refund_quick_terminal import _group_legality
from collect_c039_refund_quick_prefilter import ROOT, SOURCES, action_key


BENCH_OUT = ROOT / "c039_refund_quick_prefilter_20261210/wall"
PREFILTER_RESULTS = ROOT / "c039_refund_quick_prefilter_20261210/formal/comparison.jsonl"
RECHECK_SALTS = (59, 61)


def benchmark_filter(searcher, state, row, ordinary, mode):
    rnd, player = row["round"], row["player"]
    started = time.perf_counter()
    groups = refund_groups(state, player)
    if groups != row["groups"]:
        raise RuntimeError("Refund groups differ from the frozen C035 inventory")
    singles = {action_key(action): action for action in [[], *ordinary, *([g[0]] for g in groups)]}

    def score(action, salt):
        return score_action(searcher, state, player, rnd, action, salt)[0]

    best_single = max(singles.values(), key=lambda action: score(action, 53))
    if best_single != row["finalists"]["best_single"]:
        raise RuntimeError("Best single differs from the frozen C035 control")
    if mode == "full_n64":
        group = max(groups, key=lambda action: score(action, 53))
    else:
        q = searcher.idle_rollout_values(state, player, [action_key(g) for g in groups], horizon=16)
        if len(q) != len(groups) or not np.isfinite(q).all():
            raise RuntimeError("Quiet candidate evaluation is invalid")
        group = groups[int(np.argmax(q))]
    controls = {action_key(action): action for action in ([], row["stock"], best_single)}
    gaps = {}
    for salt in RECHECK_SALTS:
        q = score(group, salt)
        gaps[str(salt)] = q - max(score(action, salt) for action in controls.values())
    remains_legal = _group_legality(state, player, group)["ok"]
    return {"selected": group, "gate": bool(remains_legal and min(gaps.values()) > 0.0),
            "gate_gaps": gaps, "seconds": time.perf_counter() - started,
            "discovery_singles": len(singles), "distinct_gate_controls": len(controls)}


def run(bridge, row, quiet_expected, index):
    seed, player, rnd = row["seed"], row["player"], row["round"]
    path = cohort.ROOT / row["path"]
    state = next(state for _, p, state in cohort.c027.replay_decisions(path, seed, {rnd}) if p == player)
    searcher, _, _ = bridge.build_engine(seed, player)
    base_started = time.perf_counter()
    stock = cohort._source_stock(searcher, state, player, rnd, row["stock"])
    base_seconds = time.perf_counter() - base_started
    ordinary = [action for action in stock["menu"] if len(action) <= 1]
    order = ("full_n64", "quiet_h16") if index % 2 == 0 else ("quiet_h16", "full_n64")
    arms = {mode: benchmark_filter(searcher, state, row, ordinary, mode) for mode in order}
    for mode, expected, gate in (("full_n64", row["finalists"]["refund_quick"], row["c035_screen"]["terminal_gate_pass"]),
                                  ("quiet_h16", quiet_expected["selected"], quiet_expected["gate"])):
        if arms[mode]["selected"] != expected or arms[mode]["gate"] != gate:
            raise RuntimeError(f"{mode} benchmark differs from frozen result for {seed} r{rnd} p{player}")
    return {"seed": seed, "player": player, "round": rnd, "groups": len(row["groups"]),
            "base_seconds": base_seconds, "modes": arms}


def summarize(rows):
    timings = {"base_c002": [r["base_seconds"] for r in rows],
               "full_extra": [r["modes"]["full_n64"]["seconds"] for r in rows],
               "quiet_extra": [r["modes"]["quiet_h16"]["seconds"] for r in rows],
               "quiet_total": [r["base_seconds"] + r["modes"]["quiet_h16"]["seconds"] for r in rows]}
    costs = {mode: {"median_seconds": median(values), "max_seconds": max(values),
                    "total_seconds": sum(values)} for mode, values in timings.items()}
    return {"roots": len(rows), "costs": costs,
            "quiet_extra_wall_reduction": 1 - costs["quiet_extra"]["total_seconds"] / costs["full_extra"]["total_seconds"],
            "gate_pass_counts": {mode: sum(row["modes"][mode]["gate"] for row in rows)
                                 for mode in ("full_n64", "quiet_h16")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=BENCH_OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    planned = [json.loads(line) for line in SOURCES["c035"].read_text(encoding="utf-8").splitlines()]
    learned = [json.loads(line) for line in PREFILTER_RESULTS.read_text(encoding="utf-8").splitlines()]
    expected = {(r["seed"], r["round"], r["player"]): r["methods"]["quiet_h16"]
                for r in learned if r["source"] == "c035"}
    if len(planned) != 12 or len(expected) != 12:
        raise RuntimeError("Incorrect C035 benchmark cohort")
    if args.smoke:
        planned = planned[:1]
    bridge, _ = setup_bridge()
    rows = []
    with (args.out_dir / "wall.jsonl").open("w", encoding="utf-8") as stream:
        for i, row in enumerate(planned):
            result = run(bridge, row, expected[row["seed"], row["round"], row["player"]], i)
            rows.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"[root {i+1}/{len(planned)}] {row['c035_id']} gate={result['modes']['quiet_h16']['gate']}", flush=True)
    summary = summarize(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
