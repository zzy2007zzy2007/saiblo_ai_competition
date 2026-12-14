#!/usr/bin/env python3
"""Replay the frozen autonomous rebuild roots against the C055 deployment helper."""
from __future__ import annotations

import json
import hashlib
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
from c002_branch_common import state_fingerprint  # noqa: E402

ARTIFACT = ROOT / "training_history/demolish_build_position_rank_20261212/autonomous_rebuild.json"
OUT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_replay_validation.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _ops_key(ops):
    return tuple(tuple(int(v) for v in op) for op in ops)


def _stock(searcher, state, player: int, rnd: int):
    searcher._decision_idx = int(rnd)
    result = searcher.search(state, player, temperature=1e-6)
    menu = [c027._bundle_ops(bundle) for bundle in result.bundles]
    stock = menu[int(result.chosen_index)]
    return result, menu, stock, np.asarray(searcher.last_scores, dtype=np.float64).copy()


def _same_c002_off(bridge, state, seed: int, player: int, rnd: int) -> dict:
    base, _, _ = bridge.build_engine(seed, player)
    off, _, _ = bridge.build_engine(seed, player)
    c055.install_c055(off, enabled=False)
    if getattr(off, "_c055_quiet_rebuild_installed", False):
        raise RuntimeError("C055 disabled searcher was unexpectedly wrapped")
    base_state_before = state_fingerprint(state)
    off_state_before = state_fingerprint(state)
    base_result, base_menu, base_stock, base_scores = _stock(base, state, player, rnd)
    off_result, off_menu, off_stock, off_scores = _stock(off, state, player, rnd)
    same = (base_menu == off_menu and base_stock == off_stock
            and int(base_result.chosen_index) == int(off_result.chosen_index)
            and np.array_equal(base_scores, off_scores)
            and int(base.rollout_seed) == int(off.rollout_seed))
    if not same or state_fingerprint(state) != base_state_before or state_fingerprint(state) != off_state_before:
        raise RuntimeError(f"C055 disabled path differs from C002 at seed={seed} P{player} r{rnd}")
    return {"verified": True, "menu_n": len(base_menu), "stock_action": base_stock,
            "score_count": len(base_scores), "score_arrays_equal": True}


def run(artifact_path: Path = ARTIFACT, out_path: Path = OUT) -> dict:
    started = time.perf_counter()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    roots = artifact.get("roots", [])
    if len(roots) != 16 or len({r["source_path"] for r in roots}) != 16:
        raise RuntimeError("expected 16 frozen roots, one per source game")
    games = {g["source_path"]: g for g in audit._source_games()}
    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    checks, off_checks = [], {}
    totals = {"accepted": 0, "score_gate_skips": 0, "deadline_skips": 0,
              "other_skips": 0, "native_legal": 0}
    for i, row in enumerate(roots, 1):
        game = games[row["source_path"]]
        seed, player, rnd = int(row["seed"]), int(row["player"]), int(row["round"])
        state = audit._replay_one(game, rnd)
        state_before = state_fingerprint(state)
        searcher, _, _ = bridge.build_engine(seed, player)
        started_decision = time.perf_counter()
        result, menu, stock_ops, stock_scores = _stock(searcher, state, player, rnd)
        if stock_ops != row["c002_stock_ops"] or len(menu) != int(row["c002_stock_menu_n"]):
            raise RuntimeError(f"C002 menu/action reconstruction mismatch at {row['source_path']} r{rnd}: "
                               f"{stock_ops} vs {row['c002_stock_ops']}")
        deadline = started_decision + c055.SOFT_SECONDS
        proposal = c055.propose_quiet_rebuild(searcher, state, player, stock_ops, deadline=deadline)
        if proposal.get("candidate_groups_n") != int(row["candidate_groups_n"]):
            raise RuntimeError(f"C055 candidate count differs from frozen audit at {row['source_path']} r{rnd}: "
                               f"{proposal.get('candidate_groups_n')} vs {row['candidate_groups_n']}")
        expected_ops = [_ops_key(g["ops"]) for g in row["candidate_range"]]
        actual_ops = [_ops_key(g) for g in proposal.get("candidate_group_ops", [])]
        if expected_ops != actual_ops:
            raise RuntimeError(f"C055 candidate IDs/order differ at {row['source_path']} r{rnd}")
        quiet_ops = proposal.get("selected_group")
        if quiet_ops != row["selected_actions"]["quiet_h16"]:
            raise RuntimeError(f"C055 quiet selection differs from artifact at {row['source_path']} r{rnd}: "
                               f"{quiet_ops} vs {row['selected_actions']['quiet_h16']}")
        expected_id = next(i for i, candidate in enumerate(row["candidate_range"])
                           if candidate["is_quiet_selected"])
        if int(proposal["selected_candidate_index"]) != expected_id:
            raise RuntimeError(f"C055 selected candidate ID differs at {row['source_path']} r{rnd}: "
                               f"{proposal['selected_candidate_index']} vs {expected_id}")
        legality = c030.group_check(state, player, quiet_ops)
        if not legality["valid"]:
            raise RuntimeError(f"C055 selected group failed dry/cold legality: {legality}")
        child = state.clone()
        _, accepted_n = child._g.apply_operation_list(player, quiet_ops)
        if int(accepted_n) != 2:
            raise RuntimeError(f"C055 selected group failed native full apply: accepted={accepted_n}")
        if state_fingerprint(state) != state_before:
            raise RuntimeError(f"C055 changed replay root/RNG at {row['source_path']} r{rnd}")
        totals["native_legal"] += 1
        if proposal["accepted"]:
            totals["accepted"] += 1
        elif proposal["reason"] == "score_not_strictly_better":
            totals["score_gate_skips"] += 1
        elif proposal["reason"] == "deadline":
            totals["deadline_skips"] += 1
        else:
            totals["other_skips"] += 1
        check = {"source_path": row["source_path"], "opponent": row["opponent"], "seed": seed,
            "player": player, "round": rnd, "c002_action_exact": stock_ops == row["c002_stock_ops"],
            "c002_menu_n": len(menu), "candidate_groups_n": proposal["candidate_groups_n"],
            "candidate_set_exact": True, "quiet_action_exact": True, "cold_and_full_native_legal": True,
            "selected_candidate_id": proposal["selected_candidate_id"],
            "accepted": bool(proposal["accepted"]), "reason": proposal["reason"],
            "selected_group": quiet_ops, "stock_score_hp": proposal.get("stock_rescore_hp"),
            "group_score_hp": proposal.get("group_rescore_hp"), "delta_hp": proposal.get("delta_vs_stock_hp"),
            "elapsed_s": proposal.get("elapsed_s"), "state_rng_unchanged": True}
        checks.append(check)
        if player not in off_checks:
            off_checks[player] = {"seed": seed, "round": rnd,
                                  **_same_c002_off(bridge, state, seed, player, rnd)}
        print(f"[c055-replay] {i}/16 opp={row['opponent']} seed={seed} P{player} r{rnd} "
              f"groups={proposal['candidate_groups_n']} reason={proposal['reason']} "
              f"delta={proposal.get('delta_vs_stock_hp')} elapsed={proposal.get('elapsed_s'):.3f}s", flush=True)

    if {r["player"] for r in checks} != {0, 1}:
        raise RuntimeError("frozen roots do not cover both seats")
    output = {"artifact": str(artifact_path), "artifact_sha256": _sha256(artifact_path),
        "frozen_roots": len(roots), "by_seat": {str(p): sum(int(r["player"]) == p for r in checks) for p in (0, 1)},
        "totals": totals, "off_path_exact_c002": {str(p): v for p, v in sorted(off_checks.items())},
        "elapsed_s": time.perf_counter() - started, "roots": checks}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "roots"} | {"output": str(out_path)},
                     ensure_ascii=False, indent=2), flush=True)
    return output


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for name in ("artifact", "out"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, ROOT / path)
    run(args.artifact, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
