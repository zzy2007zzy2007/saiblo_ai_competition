#!/usr/bin/env python3
"""Exercise C055's installed search wrapper on frozen accepted/rejected roots."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "CUDA_VISIBLE_DEVICES": "", "AZAI_TORCH_THREADS": "1"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))

import numpy as np  # noqa: E402
import audit_autonomous_rebuild_groups as audit  # noqa: E402
import az_bridge_ai_m52_c055_quiet_rebuild as c055  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
import replay_adaptive_decisions as replay  # noqa: E402
from c002_branch_common import state_fingerprint  # noqa: E402

DEFAULT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_replay_validation.json"
OUT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_wrapper_integration.json"


def _ops(result):
    return [c027._bundle_ops(bundle) for bundle in result.bundles]


def _replay(row, games):
    game = games[row["source_path"]]
    pl = int(row["player"])
    found = [st for rnd, side, st in replay.replay_decisions(
        game["path"], int(row["seed"]), {int(row["round"])})
        if int(rnd) == int(row["round"]) and int(side) == pl]
    if len(found) != 1:
        raise RuntimeError(f"expected one replay state for {row['source_path']} r{row['round']}")
    return found[0]


def run(validation_path: Path = DEFAULT, out_path: Path = OUT) -> dict:
    started = time.perf_counter()
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    autonomous_path = ROOT / "training_history/demolish_build_position_rank_20261212/autonomous_rebuild.json"
    autonomous = json.loads(autonomous_path.read_text(encoding="utf-8"))
    stock_by_identity = {(int(r["seed"]), int(r["player"]), int(r["round"])): r["c002_stock_ops"]
                         for r in autonomous["roots"]}
    rows = validation["roots"]
    selected = []
    for seat in (0, 1):
        accept = next((r for r in rows if int(r["player"]) == seat and r["accepted"]), None)
        if accept:
            selected.append(("accepted", accept))
    reject = next((r for r in rows if r["reason"] == "score_not_strictly_better"), None)
    if reject:
        selected.append(("score_gate_rejected", reject))
    if not selected:
        raise RuntimeError("no frozen roots available for wrapper integration")

    games = {g["source_path"]: g for g in audit._source_games()}
    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checks = []
    for label, row in selected:
        seed, player, rnd = int(row["seed"]), int(row["player"]), int(row["round"])
        state = _replay(row, games)
        state_before = state_fingerprint(state)
        base, _, _ = bridge.build_engine(seed, player)
        wrapped, _, _ = bridge.build_engine(seed, player)
        wrapped._decision_idx = rnd
        c055.install_c055(wrapped, enabled=True)
        if not getattr(wrapped, "_c055_quiet_rebuild_installed", False):
            raise RuntimeError("C055 search wrapper did not install")

        base._decision_idx = rnd
        base_result = base.search(state, player, temperature=1e-6)
        base_menu = _ops(base_result)
        base_scores = np.asarray(base.last_scores, dtype=np.float64).copy()
        base_stock = base_menu[int(base_result.chosen_index)]
        wrapped_result = wrapped.search(state, player, temperature=1e-6)
        wrapped_menu = _ops(wrapped_result)
        wrapped_scores = np.asarray(wrapped.last_scores, dtype=np.float64)
        if wrapped_menu[:len(base_menu)] != base_menu:
            raise RuntimeError(f"C055 modified the original menu at seed={seed} P{player} r{rnd}")
        if not np.array_equal(base_scores, wrapped_scores):
            raise RuntimeError(f"C055 modified original C002 scores at seed={seed} P{player} r{rnd}")
        if (int(base.rollout_seed) != int(wrapped.rollout_seed)
                or int(base._decision_idx) != int(wrapped._decision_idx)):
            raise RuntimeError(f"C055 modified C002 search RNG/index at seed={seed} P{player} r{rnd}")
        if base_stock != stock_by_identity[(seed, player, rnd)]:
            raise RuntimeError(f"integration C002 stock reconstruction differs at seed={seed} P{player} r{rnd}")
        if row["accepted"]:
            expected = row["selected_group"]
            if (len(wrapped_menu) != len(base_menu) + 1 or wrapped_menu[-1] != expected
                    or wrapped_menu[int(wrapped_result.chosen_index)] != expected
                    or int(wrapped_result.chosen_index) != len(base_menu)):
                raise RuntimeError(f"C055 failed to append/choose its group at seed={seed} P{player} r{rnd}")
            legality = c030.group_check(state, player, expected)
            child = state.clone()
            _, full_n = child._g.apply_operation_list(player, expected)
            if not legality["valid"] or int(full_n) != 2:
                raise RuntimeError(f"C055 appended group is not fully native legal at seed={seed} P{player} r{rnd}")
            branch_check = {"appended_selected_group": True, "group": expected,
                            "cold_full_legal": True, "original_menu_prefix_preserved": True,
                            "original_scores_preserved": True}
        else:
            if (wrapped_menu != base_menu or int(wrapped_result.chosen_index) != int(base_result.chosen_index)
                    or wrapped_result.chosen_bundle != base_result.chosen_bundle
                    or not np.array_equal(wrapped_result.visit_policy, base_result.visit_policy)):
                raise RuntimeError(f"C055 changed rejected stock action at seed={seed} P{player} r{rnd}")
            branch_check = {"stock_fallback_exact": True, "original_menu_preserved": True,
                            "original_scores_preserved": True}
        if state_fingerprint(state) != state_before:
            raise RuntimeError(f"C055 wrapper mutated replay state/RNG at seed={seed} P{player} r{rnd}")
        checks.append({"case": label, "expected_reason": row["reason"], "seed": seed,
            "player": player, "round": rnd, "stock_action": base_stock,
            "result_menu_n": len(wrapped_menu), "base_menu_n": len(base_menu),
            "rollout_seed_unchanged": int(base.rollout_seed) == int(wrapped.rollout_seed),
            "decision_index_unchanged": int(base._decision_idx) == int(wrapped._decision_idx),
            **branch_check})
        print(f"[c055-wrapper] case={label} seed={seed} P{player} r{rnd} "
              f"stock_menu={len(base_menu)} result_menu={len(wrapped_menu)} verified", flush=True)

    output = {"validation": str(validation_path), "selected_cases": len(checks),
              "cases": checks, "elapsed_s": time.perf_counter() - started}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_cases": len(checks), "cases": checks, "output": str(out_path)},
                     ensure_ascii=False, indent=2), flush=True)
    return output


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for name in ("validation", "out"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, ROOT / path)
    run(args.validation, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
