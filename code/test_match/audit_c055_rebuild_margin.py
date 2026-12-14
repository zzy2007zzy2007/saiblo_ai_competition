#!/usr/bin/env python3
"""Independent same-state rescoring of stratified, adopted C055 rebuilds."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "CUDA_VISIBLE_DEVICES": "", "AZAI_TORCH_THREADS": "1"})
sys.path.insert(0, str(ROOT / "code" / "test_match"))

import numpy as np  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
import collect_c030_demolish_build_offline as c030  # noqa: E402
import replay_adaptive_decisions as replay  # noqa: E402
from c002_branch_common import state_fingerprint  # noqa: E402

LABEL = "az_bridge_ai_m52_c055_quiet_rebuild"
TAG = "c055_quiet_rebuild_champion_8750940_20261212"
AUDIT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_champion_candidate_audit.json"
MOVES = ROOT / "training_history/demolish_build_position_rank_20261212/c055_native_rebuild_frequency.json"
OUT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_margin_rescore.json"
LOG_DIR = ROOT / "match_results/ladder_logs" / TAG
SALTS = (17801, 17802, 17803)
STRATA = ("reverse_gap_le_4", "nonreverse_delta_le_0_10", "nonreverse_delta_ge_0_50")
ACTION_RE = re.compile(r"^\s*(?:\d+:\s*)?\[round (\d+)\] p([01])\([^)]*\).*? -> \[(.*)\]$")
OP_RE = re.compile(r"<OperationType\.[A-Z_]+:\s*(\d+)>,\s*arg0=(-?\d+),\s*arg1=(-?\d+)")
C055_ROW_RE = re.compile(r"^\[c055\] (\{.*\})\s*$")


def _key_ops(ops) -> list[list[int]]:
    return [[int(v) for v in op] for op in (ops or [])]


def _sha(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _parse_c055_game(path: Path) -> dict:
    old = c027.LABEL
    c027.LABEL = LABEL
    try:
        return c027._parse_game(path)
    finally:
        c027.LABEL = old


def _source_games() -> dict[tuple[int, int], dict]:
    games = {}
    for seed in range(8750940, 8750948):
        for suffix, seat in (("", 0), ("r", 1)):
            path = LOG_DIR / f"{seed}{suffix}.log"
            game = _parse_c055_game(path)
            if int(game["seed"]) != seed or int(game["player"]) != seat:
                raise RuntimeError(f"source game identity mismatch: {path} player={game['player']} expected={seat}")
            games[(seed, seat)] = game
    if len(games) != 16:
        raise RuntimeError(f"expected 16 completed C055 games, got {len(games)}")
    return games


def _read_telemetry(path: Path) -> dict[tuple[int, int, int], dict]:
    rows = {}
    if not path.exists():
        raise FileNotFoundError(path)
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        match = C055_ROW_RE.match(line)
        if not match:
            continue
        row = ast.literal_eval(match.group(1))
        if not isinstance(row, dict) or "r" not in row or "p" not in row:
            raise RuntimeError(f"malformed C055 telemetry {path}:{line_no}")
        seed_match = re.search(r"_seed(\d+)_", path.name)
        if not seed_match:
            raise RuntimeError(f"could not derive seed from {path.name}")
        key = int(seed_match.group(1)), int(row["p"]), int(row["r"])
        if key in rows:
            raise RuntimeError(f"duplicate C055 decision telemetry {key}")
        row.update({"seed": key[0], "seat": key[1], "round": key[2], "path": str(path), "line": line_no})
        rows[key] = row
    return rows


def _native_moves() -> dict[tuple[int, int, int], dict]:
    payload = json.loads(MOVES.read_text(encoding="utf-8"))
    result = {}
    games = payload.get("C055", {}).get("games", [])
    if len(games) != 16:
        raise RuntimeError(f"native movement artifact expected 16 C055 games, got {len(games)}")
    for game in games:
        key = int(game["seed"]), int(game["seat"])
        for move in game.get("moves", []):
            move_key = (*key, int(move["round"]))
            if move_key in result:
                raise RuntimeError(f"duplicate native movement {move_key}")
            result[move_key] = move
    return result


def _category(move: dict, delta: float) -> str | None:
    reverse_gap = move.get("reverse_gap")
    if reverse_gap is not None and int(reverse_gap) <= 4:
        return "reverse_gap_le_4"
    if reverse_gap is None and delta <= 0.10:
        return "nonreverse_delta_le_0_10"
    if reverse_gap is None and delta >= 0.50:
        return "nonreverse_delta_ge_0_50"
    return None


def _load_roots(audit_path: Path) -> tuple[list[dict], dict]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    checks = audit["runtime"]["accepted_sdk_checks"]
    if len(checks) != int(audit["runtime"]["adopted"]):
        raise RuntimeError("accepted SDK check count does not equal audited adoption count")
    checks_by_key = {}
    for check in checks:
        if not check.get("verified") or int(check.get("sdk_matches", 0)) != 1:
            raise RuntimeError(f"C055 accepted SDK action was not verified: {check}")
        key = int(check["seed"]), int(check["seat"]), int(check["round"])
        if key in checks_by_key:
            raise RuntimeError(f"duplicate accepted C055 key: {key}")
        checks_by_key[key] = check

    telemetry_paths = {Path(check["telemetry"]) for check in checks}
    telemetry_by_key = {}
    for path in sorted(telemetry_paths):
        for key, row in _read_telemetry(path).items():
            if key in telemetry_by_key:
                raise RuntimeError(f"duplicate C055 telemetry across source files {key}")
            telemetry_by_key[key] = row

    moves = _native_moves()
    adopted = []
    for key, check in checks_by_key.items():
        seed, seat, rnd = key
        row = telemetry_by_key.get(key)
        move = moves.get(key)
        if row is None or row.get("reason") != "accepted":
            raise RuntimeError(f"accepted audit row has no exact accepted telemetry: {key}")
        if _key_ops(row.get("group")) != _key_ops(check["group"]):
            raise RuntimeError(f"accepted telemetry group differs from SDK audit {key}")
        if move is None:
            raise RuntimeError(f"accepted SDK action is missing from native movement artifact: {key}")
        if _key_ops(row["group"]) != [[13, _key_ops(row["group"])[0][1], -1],
                                      [11, int(move["destination"][0]), int(move["destination"][1])]]:
            raise RuntimeError(f"native movement destination does not match adopted group {key}")
        delta = float(row["delta"])
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError(f"accepted row has invalid/nonpositive deployment delta {key}: {delta}")
        stratum = _category(move, delta)
        if stratum:
            adopted.append({"seed": seed, "seat": seat, "round": rnd, "key": key,
                "group": _key_ops(row["group"]), "stock": _key_ops(row["stock"]),
                "source_delta_hp": delta, "source_q_group_hp": float(row["q_group"]),
                "source_q_stock_hp": float(row["q_stock"]), "candidate_id": row.get("candidate_id"),
                "source_sdk_check": check, "native_move": move, "stratum": stratum,
                "source_path": str(LOG_DIR / f"{seed}{'r' if seat == 1 else ''}.log")})
    return adopted, {"audit": audit, "checks_by_key": checks_by_key, "telemetry": telemetry_by_key,
                     "moves": moves, "native_move_count": len(moves)}


def _freeze_one_per_game(eligible: list[dict]) -> tuple[list[dict], dict]:
    buckets: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in eligible:
        game_key = (row["stratum"], int(row["seed"]), int(row["seat"]))
        buckets[game_key].append(row)
    selected, counts = [], {}
    for stratum in STRATA:
        games = sorted((k for k in buckets if k[0] == stratum), key=lambda k: (k[1], k[2]))
        for game_key in games:
            seq = buckets[game_key]
            seq.sort(key=lambda row: (_sha(
                f"c055-rebuild-margin-v1|{stratum}|{row['seed']}|{row['seat']}|{row['round']}"),
                int(row["round"])))
            selected.append(seq[0])
        counts[stratum] = {"eligible_roots": sum(len(v) for k, v in buckets.items() if k[0] == stratum),
            "source_games": len(games), "frozen_roots": len(games),
            "rule": "one SHA-256 minimum per (stratum, seed, C055 seat), before independent scoring"}
    selected.sort(key=lambda row: (STRATA.index(row["stratum"]), int(row["seed"]), int(row["seat"]), int(row["round"])))
    return selected, counts


def _replay_states(game: dict, rounds: set[int]) -> dict[int, object]:
    player = int(game["player"])
    states = {int(rnd): state for rnd, side, state in replay.replay_decisions(
        game["path"], int(game["seed"]), rounds) if int(side) == player and int(rnd) in rounds}
    if states.keys() != rounds:
        missing = sorted(rounds - states.keys())
        raise RuntimeError(f"source native replay missing {game['path']} decisions {missing}")
    return states


def _stock(searcher, state, seat: int, rnd: int) -> tuple[list[list[int]], list[list[list[int]]]]:
    searcher._decision_idx = int(rnd)
    result = searcher.search(state, seat, temperature=1e-6)
    bundles = [c027._bundle_ops(bundle) for bundle in result.bundles]
    chosen = bundles[int(result.chosen_index)]
    return _key_ops(chosen), [_key_ops(bundle) for bundle in bundles]


def _check_group(state, seat: int, ops: list[list[int]], label: str) -> None:
    check = c030.group_check(state, seat, ops)
    if not check["valid"]:
        raise RuntimeError(f"{label} failed native dry/cold group check: {check}")
    clone = state.clone()
    _, accepted = clone._g.apply_operation_list(seat, ops)
    if int(accepted) != len(ops):
        raise RuntimeError(f"{label} full native apply accepted {accepted}/{len(ops)}")


def _score_root(root: dict, state, game: dict, bridge) -> dict:
    seed, seat, rnd = root["seed"], root["seat"], root["round"]
    group, stock = root["group"], root["stock"]
    before = state_fingerprint(state)
    tower = state.tower_by_id(int(group[0][1]))
    if tower is None or int(tower.player) != seat or int(tower.tower_type) != 0:
        raise RuntimeError(f"demolished tower is not the expected C055 BASIC at {root['key']}")
    origin = [int(tower.x), int(tower.y)]
    destination = [int(group[1][1]), int(group[1][2])]
    native = root["native_move"]
    if origin != [int(x) for x in native["origin"]] or destination != [int(x) for x in native["destination"]]:
        raise RuntimeError(f"native movement origin/destination differs from replayed SDK group {root['key']}")
    if int(native.get("old_type", -1)) != 0:
        raise RuntimeError(f"native movement was not a BASIC downgrade at {root['key']}")
    logged = game["actions"].get((rnd, seat))
    if _key_ops(logged) != group:
        raise RuntimeError(f"source SDK action differs from accepted C055 group {root['key']}: {logged} vs {group}")

    searcher, _, _ = bridge.build_engine(seed, seat)
    if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64):
        raise RuntimeError(f"unexpected C002 scoring config N={searcher.rollouts_per_candidate} H={searcher.horizon}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("C002 G99 critic is not configured")
    original_rollout_seed = int(searcher.rollout_seed)
    if original_rollout_seed != 53:
        raise RuntimeError(f"C002 deployment rollout seed differs: {original_rollout_seed} vs fixed seed 53")
    shadow = copy(searcher)
    shadow.critic_leaf = copy(searcher.critic_leaf)
    reconstructed_stock, menu = _stock(searcher, state, seat, rnd)
    if reconstructed_stock != stock:
        raise RuntimeError(f"C002 stock differs from logged C055 source at {root['key']}: {reconstructed_stock} vs {stock}")

    _check_group(state, seat, group, "adopted C055 group")
    _check_group(state, seat, stock, "original C002 stock")
    shadow._critic_root_round = int(state.round_index)
    shadow._critic_hp_now = float(state.bases[seat].hp - state.bases[1-seat].hp)
    source_group_score, _, _ = c030.score_action(shadow, state, seat, rnd, group, 53, lightweight_menu=True)
    source_stock_score, _, _ = c030.score_action(shadow, state, seat, rnd, stock, 53, lightweight_menu=True)
    source_delta_reconstructed = float(source_group_score - source_stock_score)
    if abs(source_delta_reconstructed - root["source_delta_hp"]) > 1e-5:
        raise RuntimeError(f"seed 53 source delta mismatch at {root['key']}: replay={source_delta_reconstructed} "
                           f"telemetry={root['source_delta_hp']}")

    per_salt = {}
    for salt in SALTS:
        q_group, group_s, group_nodes = c030.score_action(shadow, state, seat, rnd, group, salt,
                                                          lightweight_menu=True)
        q_stock, stock_s, stock_nodes = c030.score_action(shadow, state, seat, rnd, stock, salt,
                                                          lightweight_menu=True)
        per_salt[str(salt)] = {"group_score_hp": float(q_group), "stock_score_hp": float(q_stock),
            "delta_hp": float(q_group - q_stock), "group_elapsed_s": float(group_s),
            "stock_elapsed_s": float(stock_s), "group_nodes": int(group_nodes), "stock_nodes": int(stock_nodes),
            "candidate_id_group": 0, "candidate_id_stock": 0}
    after = state_fingerprint(state)
    if before != after:
        raise RuntimeError(f"native root state/RNG fingerprint changed during audit at {root['key']}")
    salt_deltas = [per_salt[str(salt)]["delta_hp"] for salt in SALTS]
    return {"seed": seed, "seat": seat, "round": rnd, "source_path": root["source_path"],
        "stratum": root["stratum"], "native_reverse_gap": native.get("reverse_gap"),
        "group": group, "stock": stock, "candidate_id": root["candidate_id"],
        "source_delta_hp": root["source_delta_hp"], "reconstructed_seed53_delta_hp": source_delta_reconstructed,
        "source_delta_reconstruction_error_hp": source_delta_reconstructed - root["source_delta_hp"],
        "independent_salts": per_salt, "mean_independent_delta_hp": statistics.mean(salt_deltas),
        "independent_delta_signs": ["positive" if d > 0 else "negative" if d < 0 else "tie" for d in salt_deltas],
        "independent_positive_all_three": all(d > 0 for d in salt_deltas),
        "source_minus_independent_delta_hp": root["source_delta_hp"] - statistics.mean(salt_deltas),
        "reconstructed_c002_stock_exact": True, "source_sdk_and_native_movement_exact": True,
        "stock_and_group_full_native_accept": True, "state_rng_unchanged": True,
        "state_fingerprint": before[0], "native_rng": before[1], "menu_n": len(menu)}


def _summary(rows: list[dict]) -> dict:
    deltas = [float(row["mean_independent_delta_hp"]) for row in rows]
    source_gap = [float(row["source_minus_independent_delta_hp"]) for row in rows]
    signs = Counter("positive" if d > 0 else "negative" if d < 0 else "tie" for d in deltas)
    by_seed = {}
    for seed in sorted({int(r["seed"]) for r in rows}):
        group = [r for r in rows if int(r["seed"]) == seed]
        ds = [float(r["mean_independent_delta_hp"]) for r in group]
        by_seed[str(seed)] = {"roots": len(group), "mean_delta_hp": statistics.mean(ds),
            "positive_roots": sum(d > 0 for d in ds), "tie_roots": sum(d == 0 for d in ds),
            "negative_roots": sum(d < 0 for d in ds),
            "source_minus_independent_mean_hp": statistics.mean(float(r["source_minus_independent_delta_hp"]) for r in group)}
    by_seat = {}
    for seat in (0, 1):
        group = [r for r in rows if int(r["seat"]) == seat]
        ds = [float(r["mean_independent_delta_hp"]) for r in group]
        by_seat[str(seat)] = {"roots": len(group), "mean_delta_hp": statistics.mean(ds) if ds else None,
            "positive_roots": sum(d > 0 for d in ds), "tie_roots": sum(d == 0 for d in ds),
            "negative_roots": sum(d < 0 for d in ds)}
    return {"roots": len(rows), "mean_delta_hp": statistics.mean(deltas) if deltas else None,
        "median_delta_hp": statistics.median(deltas) if deltas else None,
        "positive_roots": signs["positive"], "tie_roots": signs["tie"], "negative_roots": signs["negative"],
        "positive_all_three_salts": sum(bool(r["independent_positive_all_three"]) for r in rows),
        "mean_source_delta_hp": statistics.mean(float(r["source_delta_hp"]) for r in rows) if rows else None,
        "mean_source_minus_independent_hp": statistics.mean(source_gap) if source_gap else None,
        "max_abs_seed53_reconstruction_error_hp": max((abs(float(r["source_delta_reconstruction_error_hp"])) for r in rows), default=None),
        "by_seat": by_seat, "by_seed": by_seed}


def run(audit_path: Path = AUDIT, moves_path: Path = MOVES, out_path: Path = OUT) -> dict:
    started = time.perf_counter()
    eligible, sources = _load_roots(audit_path)
    selected, sample_counts = _freeze_one_per_game(eligible)
    if not selected:
        raise RuntimeError("no roots meet any prespecified C055 margin stratum")
    games = _source_games()
    states_by_game = {}
    roots_by_game: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in selected:
        roots_by_game[(int(row["seed"]), int(row["seat"]))].append(row)
    for game_key, roots in roots_by_game.items():
        game = games[game_key]
        states_by_game[game_key] = _replay_states(game, {int(r["round"]) for r in roots})
    bridge, torch = c030.setup_bridge()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    rows_by_stratum = defaultdict(list)
    for i, root in enumerate(selected, 1):
        key = int(root["seed"]), int(root["seat"])
        state = states_by_game[key][int(root["round"])]
        result = _score_root(root, state, games[key], bridge)
        rows_by_stratum[root["stratum"]].append(result)
        avg = result["mean_independent_delta_hp"]
        salt_text = ",".join(f"{result['independent_salts'][str(salt)]['delta_hp']:+.3f}" for salt in SALTS)
        print(f"[c055-margin] {i}/{len(selected)} stratum={root['stratum']} seed={root['seed']} "
              f"P{root['seat']} r{root['round']} source={root['source_delta_hp']:+.3f} "
              f"independent={avg:+.3f} salts={salt_text}", flush=True)

    summaries = {stratum: {**sample_counts[stratum], **_summary(rows_by_stratum[stratum])}
                 for stratum in STRATA}
    all_rows = [row for stratum in STRATA for row in rows_by_stratum[stratum]]
    output = {"source_audit": str(audit_path), "source_movement_artifact": str(moves_path),
        "source_adopted_count": len(sources["checks_by_key"]), "source_native_move_count": sources["native_move_count"],
        "sample_rule": "pre-score deterministic SHA-256 minimum per (stratum, source game seed, C055 seat); max one per game per stratum",
        "strata": summaries, "overall": _summary(all_rows), "salts": list(SALTS),
        "scoring": {"N": 64, "H": 16, "gamma": .99, "candidate_index": 0,
                    "method": "C030 score_action; fixed action vs original C002 stock, common salt per pair"},
        "elapsed_s": time.perf_counter() - started, "roots": all_rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"elapsed_s": output["elapsed_s"], "sample_counts": sample_counts,
                      "strata": summaries, "overall": output["overall"], "output": str(out_path)},
                     ensure_ascii=False, indent=2), flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--moves", type=Path, default=MOVES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.audit, args.moves, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
