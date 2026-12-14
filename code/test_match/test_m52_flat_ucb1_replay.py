#!/usr/bin/env python3
"""Replay smoke for C024 equal-budget UCB1 vs exact C002 fixed rollout."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code" / "test_match")]
sys.path.insert(0, str(ROOT / "code" / "cpp_engine"))
_DLL_HANDLES = []
if hasattr(os, "add_dll_directory"):
    _DLL_HANDLES.append(os.add_dll_directory(str(ROOT / "code" / "cpp_engine")))
    _DLL_HANDLES.append(os.add_dll_directory(r"C:/mingw64/bin"))
os.environ["AZAI_ROLLOUT_SAMPLES"] = "1"
os.environ["AZAI_M52_UCB1_C"] = "1.5"
os.environ.pop("AZAI_M52_KPOS", None)
os.environ.pop("AZAI_M52_UCB1_BUDGET_ARMS", None)
os.environ.pop("AZAI_FLAT_CLASS_LOGP_BONUS_HP", None)

from collect_m52_c002_downgrade_veto_gap import SOURCE_DIR, setup_c002  # noqa: E402
from probe_m52_flat_top1_stability import ACTION_RE, OP_RE  # noqa: E402
from replay_adaptive_decisions import replay_decisions  # noqa: E402
import my_ai.az_intent.flat_rollout_greedy as flat_mod  # noqa: E402


FAMILY_BY_OP = {11: "BUILD", 13: "DOWNGRADE", 21: "LIGHTNING"}
TARGET_FAMILIES = ("BUILD", "LIGHTNING", "DOWNGRADE", "HOLD")


def _bundle_key(bundle):
    return tuple(tuple(int(x) for x in op) for op in (bundle or ()))


def _family(bundle):
    return "HOLD" if not bundle else FAMILY_BY_OP.get(int(bundle[0][0]), "OTHER")


def main():
    bridge = setup_c002()
    candidates = []
    for path in sorted(SOURCE_DIR.glob("seed*_p*.log")):
        match = re.fullmatch(r"seed(\d+)_p([01])\.log", path.name)
        if not match:
            continue
        game = {"path": path, "seed": int(match.group(1))}
        player = int(match.group(2))
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            action_match = ACTION_RE.match(line)
            if action_match is None or int(action_match.group(2)) != player:
                continue
            ops = [tuple(map(int, x)) for x in OP_RE.findall(action_match.group(3))]
            actual = "HOLD" if not ops else FAMILY_BY_OP.get(ops[0][0], "OTHER")
            if actual in TARGET_FAMILIES:
                candidates.append({"game": game, "round": int(action_match.group(1)),
                                   "player": player, "actual": actual})

    results = []
    remaining = set(TARGET_FAMILIES)
    repeated_dynamic_check = False
    for target in candidates:
        if target["actual"] not in remaining:
            continue
        game, rnd, player = target["game"], target["round"], target["player"]
        state = next((st for r, pl, st in replay_decisions(
            game["path"], int(game["seed"]), {rnd}) if r == rnd and pl == player), None)
        if state is None:
            raise RuntimeError(f"missing replay root {game['path'].name} r{rnd} P{player}")
        searcher, _, _ = bridge.build_engine(int(game["seed"]), player)
        if (int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16
                or searcher.flat_ucb1_c != 1.5):
            raise RuntimeError("C024 smoke wrapper did not build N64/H16/UCB1(c=1.5)")

        searcher.flat_ucb1_c = 0.0
        searcher._decision_idx = rnd
        t0 = time.perf_counter()
        fixed = searcher.search(state, player, temperature=1e-6)
        fixed_s = time.perf_counter() - t0
        fixed_bundles = [_bundle_key(b) for b in fixed.bundles]
        fixed_samples = [list(x or []) for x in searcher.last_samples]
        fixed_scores = np.asarray(searcher.last_scores).copy()
        fixed_choice = int(fixed.chosen_index)

        searcher.flat_ucb1_c = 1.5
        searcher._decision_idx = rnd
        t0 = time.perf_counter()
        adaptive = searcher.search(state, player, temperature=1e-6)
        adaptive_s = time.perf_counter() - t0
        adaptive_bundles = [_bundle_key(b) for b in adaptive.bundles]
        adaptive_samples = [list(x or []) for x in searcher.last_samples]
        budget = searcher.last_flat_ucb1
        adaptive_scores = np.asarray(searcher.last_scores).copy()
        m = len(adaptive_bundles)
        if fixed_bundles != adaptive_bundles:
            raise RuntimeError(f"candidate order changed at {game['path'].name} r{rnd}")
        if budget is None:
            # A one-action menu must keep the original fixed path and its cost.
            if m != 1 or len(adaptive_samples) != 1 or len(adaptive_samples[0]) != 64:
                raise RuntimeError("single-candidate C024 fallback changed C002's fixed 64 samples")
            counts, rng_arm_ids = [64], [0]
            prefix_nodes = 0
        else:
            if budget["budget"] != m * 64 or sum(budget["counts"]) != m * 64:
                raise RuntimeError(f"budget mismatch: {budget}")
            if len(set(budget["rng_arm_ids"])) != m:
                raise RuntimeError(f"RNG arm IDs collide: {budget['rng_arm_ids']}")
            counts, rng_arm_ids = budget["counts"], budget["rng_arm_ids"]
            prefix_nodes = budget["prefix_nodes"]
            if budget["advances"] != max(0, prefix_nodes - m):
                raise RuntimeError("C024 unique prefix advance count is inconsistent")
        for i, n in enumerate(counts):
            if len(adaptive_samples[i]) != n:
                raise RuntimeError(f"sample count mismatch for arm {i}: {len(adaptive_samples[i])} != {n}")
            compare_n = min(64, n)
            if compare_n and not np.allclose(fixed_samples[i][:compare_n],
                                             adaptive_samples[i][:compare_n],
                                             rtol=1e-6, atol=1e-5):
                err = float(np.max(np.abs(np.asarray(fixed_samples[i][:compare_n])
                                          - np.asarray(adaptive_samples[i][:compare_n]))))
                raise RuntimeError(f"legacy RNG-prefix sample mismatch arm={i} err={err}")
        families = [_family(b) for b in adaptive_bundles]
        if target["actual"] in families:
            remaining.discard(target["actual"])
        if budget is not None and not repeated_dynamic_check:
            # Repeating the exact root and decision index must reproduce all
            # allocation counts, values (including namespaced sample IDs), and choice.
            searcher._decision_idx = rnd
            repeated = searcher.search(state, player, temperature=1e-6)
            if (searcher.last_flat_ucb1["counts"] != counts
                    or not np.array_equal(adaptive_scores, np.asarray(searcher.last_scores))
                    or any(not np.allclose(a, b, rtol=1e-6, atol=1e-5)
                           for a, b in zip(adaptive_samples, searcher.last_samples))
                    or int(repeated.chosen_index) != int(adaptive.chosen_index)):
                raise RuntimeError("C024 replay is not deterministic at the same root")
            repeated_dynamic_check = True
        row = {
            "source_log": game["path"].name, "seed": int(game["seed"]),
            "player": player, "round": rnd, "logged_action_family": target["actual"],
            "candidate_families": families, "candidate_order_equal": True,
            "candidate_count": m, "fixed_budget": m * 64,
            "adaptive_counts": counts, "rng_arm_ids": rng_arm_ids,
            "prefix_nodes": prefix_nodes,
            "unique_prefix_advances": max(0, prefix_nodes - m),
            "fixed_selected_family": families[fixed_choice],
            "adaptive_selected_family": families[int(adaptive.chosen_index)],
            "scores_close_on_shared_samples": bool(np.allclose(fixed_scores,
                [float(np.mean(x)) for x in fixed_samples], rtol=1e-6, atol=1e-5)),
            "adaptive_mean_matches_samples": bool(np.allclose(adaptive_scores,
                [float(np.mean(x)) for x in adaptive_samples], rtol=1e-6, atol=1e-5)),
            "fixed_search_s": fixed_s, "adaptive_search_s": adaptive_s,
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not remaining:
            break

    if remaining:
        raise RuntimeError(f"could not cover candidate families with replay smoke roots: {sorted(remaining)}")
    output = ROOT / "training_history" / "m52_flat_ucb1_replay_smoke_20261209.json"
    output.write_text(json.dumps({"source_dir": str(SOURCE_DIR), "coefficient_hp": 1.5,
                                  "warm": 4, "batch": 8, "budget": "m*64",
                                  "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
