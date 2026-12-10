#!/usr/bin/env python3
"""Extract exact replay states and single-operation BUILD/DOWNGRADE expert labels.

This is a CPU-only, single-process dataset tool. It replays the current 64 C002
ladder logs through the native C++ engine, checks terminal winner/HP against
each source record, and stores feature/mask/label rows only for expert single
BUILD or DOWNGRADE actions. HOLD and multi-op states are counted, not stored.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

OP_BUILD = 11
OP_DOWNGRADE = 13
TARGET_OPS = {OP_BUILD, OP_DOWNGRADE}
SPLIT_SEED = 20261210
SPLIT_NAME = "expert-single-action-seed-split-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_by_seed(seeds: list[int]) -> dict[int, str]:
    """Stable 14/5/5 seed split, stratified by available expert/source cohort."""
    strata = {
        "runnerup_only": [s for s in seeds if 7 <= s <= 14],
        "both_opponents": [s for s in seeds if 15 <= s <= 22],
        "champion_only": [s for s in seeds if 23 <= s <= 30],
    }
    quota = {
        "runnerup_only": (5, 2, 1),
        "both_opponents": (5, 1, 2),
        "champion_only": (4, 2, 2),
    }
    assignment: dict[int, str] = {}
    for cohort, members in strata.items():
        keyed = sorted(
            members,
            key=lambda seed: hashlib.sha256(
                f"{SPLIT_SEED}:{cohort}:{seed}".encode("ascii")
            ).digest(),
        )
        n_train, n_val, n_test = quota[cohort]
        if len(keyed) != n_train + n_val + n_test:
            raise RuntimeError(f"unexpected seed inventory for {cohort}: {keyed}")
        for seed in keyed[:n_train]:
            assignment[seed] = "train"
        for seed in keyed[n_train:n_train + n_val]:
            assignment[seed] = "validation"
        for seed in keyed[n_train + n_val:]:
            assignment[seed] = "locked_test"
    return assignment


def _is_cold_legal(state, player: int, triple: list[int], operation) -> bool:
    if not state.can_apply_operation(player, operation):
        return False
    cold = getattr(state._g, "can_apply_cold", None)
    return True if cold is None else bool(cold(int(player), triple, []))


def _legal_masks(state, player: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    masks = np.zeros((2, 19, 19), dtype=np.uint8)
    legal_count = np.zeros(2, dtype=np.int16)
    for x, y in HIGHLAND_CELLS[int(player)]:
        triple = [OP_BUILD, int(x), int(y)]
        op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
        if _is_cold_legal(state, player, triple, op):
            masks[0, int(x), int(y)] = 1
            legal_count[0] += 1
    for tower in state.towers_of(int(player)):
        triple = [OP_DOWNGRADE, int(tower.tower_id), -1]
        op = Operation(OperationType.DOWNGRADE_TOWER, int(tower.tower_id), -1)
        if _is_cold_legal(state, player, triple, op):
            masks[1, int(tower.x), int(tower.y)] = 1
            legal_count[1] += 1
    return masks, legal_count


def _decision_context(player: int):
    from SDK.utils.turns import DecisionContext
    return DecisionContext.for_player(int(player))


def _catalog_ranks(state, player: int, legal_masks: np.ndarray, catalog):
    """Score official simple BUILD/DOWNGRADE candidates, then intersect with exact native masks."""
    from SDK.utils.constants import OperationType

    rank = np.full((2, 19, 19), -1, dtype=np.int16)
    score_map = np.zeros((2, 19, 19), dtype=np.float32)
    kept_counts = np.zeros(2, dtype=np.int16)
    generators = (catalog._build_candidates, catalog._downgrade_candidates)
    expected_types = (OP_BUILD, OP_DOWNGRADE)
    tower_by_id = {int(t.tower_id): t for t in state.towers_of(int(player))}
    for slot, (generator, expected_type) in enumerate(zip(generators, expected_types)):
        by_xy: dict[tuple[int, int], float] = {}
        for bundle in generator(state, int(player)):
            if len(bundle.operations) != 1:
                continue
            op = bundle.operations[0]
            if int(op.op_type) != expected_type:
                continue
            if expected_type == OP_BUILD:
                x, y = int(op.arg0), int(op.arg1)
            else:
                tower = tower_by_id.get(int(op.arg0))
                if tower is None:
                    continue
                x, y = int(tower.x), int(tower.y)
            if not legal_masks[slot, x, y]:
                continue
            key = (x, y)
            by_xy[key] = max(float(bundle.score), by_xy.get(key, float("-inf")))
        ordered = sorted(by_xy.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
        for idx, ((x, y), score) in enumerate(ordered):
            rank[slot, x, y] = idx
            score_map[slot, x, y] = score
        kept_counts[slot] = len(ordered)
    return rank, score_map, kept_counts


def _extract_game(game: dict, feat, source_meta: dict, catalog=None) -> tuple[dict, dict]:
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    seed = int(game["seed"])
    c002_player = int(game["player"])
    expert_player = 1 - c002_player
    actions = game["actions"]
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    counters: Counter[str] = Counter()
    rows: dict[str, list] = {
        "board": [], "stats": [], "legal_mask": [], "legal_count": [],
        "action_type": [], "action_xy": [], "chosen_op": [], "round": [],
        "player": [], "expert": [], "opponent": [], "seat": [], "source_group": [],
        "seed": [], "game_id": [], "split": [], "c002_source_winner": [],
    }
    if catalog is not None:
        rows.update({"catalog_rank": [], "catalog_score": [], "catalog_count": []})
    inventory_by_op: Counter[str] = Counter()
    expected_rounds = int(game["rounds"])
    if len(actions) != expected_rounds * 2:
        raise RuntimeError(
            f"action trace count mismatch {game['game']}: {len(actions)} != {expected_rounds * 2}"
        )

    for round_index in range(expected_rounds):
        if state.terminal or int(state.round_index) != round_index:
            raise RuntimeError(
                f"premature terminal/round mismatch {game['game']}: "
                f"r={round_index}, engine_round={state.round_index}, terminal={state.terminal}"
            )
        for player in (0, 1):
            key = (round_index, player)
            if key not in actions:
                raise RuntimeError(f"missing action {game['game']} r{round_index} p{player}")
            triples = actions[key]
            if player == expert_player:
                counters["expert_decisions"] += 1
                if len(triples) == 0:
                    counters["expert_hold_decisions"] += 1
                elif len(triples) > 1:
                    counters["expert_multiop_decisions"] += 1
                else:
                    op_type, arg0, arg1 = map(int, triples[0])
                    inventory_by_op[str(op_type)] += 1
                    counters["expert_singleop_decisions"] += 1
                    if op_type in TARGET_OPS:
                        masks, legal_count = _legal_masks(state, player)
                        by_id = {int(tower.tower_id): tower for tower in state.towers_of(player)}
                        if op_type == OP_BUILD:
                            x, y = arg0, arg1
                            slot = 0
                            operation = Operation(OperationType.BUILD_TOWER, x, y)
                        else:
                            tower = by_id.get(arg0)
                            if tower is None:
                                raise RuntimeError(
                                    f"unknown downgrade tower id {arg0}: {game['game']} r{round_index}"
                                )
                            x, y = int(tower.x), int(tower.y)
                            slot = 1
                            operation = Operation(OperationType.DOWNGRADE_TOWER, arg0, arg1)
                        triple = [op_type, arg0, arg1]
                        if not _is_cold_legal(state, player, triple, operation):
                            raise RuntimeError(
                                f"expert target is not C++ dry/cold legal: {game['game']} "
                                f"r{round_index} p{player} op={triple}"
                            )
                        if not int(masks[slot, x, y]):
                            raise RuntimeError(
                                f"expert target missing from legal location mask: {game['game']} "
                                f"r{round_index} p{player} op={triple} xy={(x, y)}"
                            )
                        observation = feat.encode_observation(
                            state, player, np.zeros(96, dtype=np.int8),
                            context=_decision_context(player),
                        )
                        rows["board"].append(np.asarray(observation["board"], dtype=np.float16))
                        rows["stats"].append(np.asarray(observation["stats"], dtype=np.float16))
                        rows["legal_mask"].append(masks)
                        rows["legal_count"].append(legal_count)
                        if catalog is not None:
                            cat_rank, cat_score, cat_count = _catalog_ranks(state, player, masks, catalog)
                            rows["catalog_rank"].append(cat_rank)
                            rows["catalog_score"].append(cat_score)
                            rows["catalog_count"].append(cat_count)
                        rows["action_type"].append(op_type)
                        rows["action_xy"].append((x, y))
                        rows["chosen_op"].append((op_type, arg0, arg1))
                        rows["round"].append(round_index)
                        rows["player"].append(player)
                        rows["expert"].append("champion" if game["opponent"] == "champion" else "runnerup")
                        rows["opponent"].append(game["opponent"])
                        rows["seat"].append(player)
                        rows["source_group"].append(game["source_group"])
                        rows["seed"].append(seed)
                        rows["game_id"].append(game["game"])
                        rows["split"].append(source_meta["seed_split"]["seed_to_split"][str(seed)])
                        rows["c002_source_winner"].append(bool(game["c002_win"]))
                        counters["eligible_single_build_or_downgrade"] += 1
                        counters["target_build"] += int(op_type == OP_BUILD)
                        counters["target_downgrade"] += int(op_type == OP_DOWNGRADE)
                        counters["eligible_legal_build_positions"] += int(legal_count[0])
                        counters["eligible_legal_downgrade_towers"] += int(legal_count[1])
                    else:
                        counters[f"expert_single_other_op_{op_type}"] += 1
            operations = [Operation(OperationType(int(k)), int(a0), int(a1))
                          for k, a0, a1 in triples]
            state.apply_operation_list(player, operations)
        state.advance_round()

    terminal_hp = [int(state._g.base_hp(0)), int(state._g.base_hp(1))]
    terminal_winner = int(state._g.winner())
    expected_winner = int(str(game["winner_side"])[1:])
    if not state.terminal:
        raise RuntimeError(f"replay did not reach terminal state: {game['game']}")
    if terminal_hp != [int(x) for x in game["base_hp"]] or terminal_winner != expected_winner:
        raise RuntimeError(
            f"terminal mismatch {game['game']}: engine hp/winner={terminal_hp}/{terminal_winner}, "
            f"log={game['base_hp']}/{expected_winner}"
        )
    counters["terminal_exact_match"] = 1
    meta = {
        "game": game["game"], "source_path": str(game["path"].relative_to(ROOT)),
        "source_group": game["source_group"], "opponent": game["opponent"],
        "seed": seed, "seed_split": source_meta["seed_split"]["seed_to_split"][str(seed)],
        "c002_player": c002_player, "expert_player": expert_player,
        "rounds": expected_rounds, "terminal_hp": terminal_hp,
        "terminal_winner": terminal_winner, "source_c002_win": bool(game["c002_win"]),
        "decision_census": dict(counters),
        "singleop_inventory_by_operation_type": dict(inventory_by_op),
        "rows": len(rows["action_type"]), "source_sha256": sha256_file(game["path"]),
    }
    arrays = {
        "board": np.asarray(rows["board"], dtype=np.float16).reshape(-1, 28, 19, 19),
        "stats": np.asarray(rows["stats"], dtype=np.float16).reshape(-1, 42),
        "legal_mask": np.asarray(rows["legal_mask"], dtype=np.uint8).reshape(-1, 2, 19, 19),
        "legal_count": np.asarray(rows["legal_count"], dtype=np.int16).reshape(-1, 2),
        "action_type": np.asarray(rows["action_type"], dtype=np.int8),
        "action_xy": np.asarray(rows["action_xy"], dtype=np.int8).reshape(-1, 2),
        "chosen_op": np.asarray(rows["chosen_op"], dtype=np.int16).reshape(-1, 3),
        "round": np.asarray(rows["round"], dtype=np.int16),
        "player": np.asarray(rows["player"], dtype=np.int8),
        "expert": np.asarray(rows["expert"], dtype="U8"),
        "opponent": np.asarray(rows["opponent"], dtype="U8"),
        "seat": np.asarray(rows["seat"], dtype=np.int8),
        "source_group": np.asarray(rows["source_group"], dtype="U24"),
        "seed": np.asarray(rows["seed"], dtype=np.int16),
        "game_id": np.asarray(rows["game_id"], dtype="U80"),
        "split": np.asarray(rows["split"], dtype="U12"),
        "c002_source_winner": np.asarray(rows["c002_source_winner"], dtype=np.uint8),
    }
    if catalog is not None:
        arrays.update({
            "catalog_rank": np.asarray(rows["catalog_rank"], dtype=np.int16).reshape(-1, 2, 19, 19),
            "catalog_score": np.asarray(rows["catalog_score"], dtype=np.float32).reshape(-1, 2, 19, 19),
            "catalog_count": np.asarray(rows["catalog_count"], dtype=np.int16).reshape(-1, 2),
        })
    cheap_coverage = {}
    for op_type, slot, name in ((OP_BUILD, 0, "BUILD"), (OP_DOWNGRADE, 1, "DOWNGRADE")):
        selected = np.flatnonzero(arrays["action_type"] == op_type)
        legal_sizes = [int(arrays["legal_count"][row, slot]) for row in selected]
        if any(count <= 0 for count in legal_sizes):
            raise RuntimeError(f"eligible {name} label has empty legal set: {game['game']}")
        n = len(selected)
        cheap_coverage[name] = {
            "eligible_rows": n,
            "mean_legal_locations_or_towers": float(np.mean(legal_sizes)) if n else None,
            "median_legal_locations_or_towers": float(np.median(legal_sizes)) if n else None,
            "uniform_random_legal_topk_expected_hits": {
                str(k): (float(np.mean([min(k, count) / count for count in legal_sizes])) if n else None)
                for k in (1, 2, 4)
            },
            "expert_label_masked_legal_fraction": 1.0,
        }
    meta["cheap_coverage_baseline"] = cheap_coverage
    return arrays, meta


def _make_split(seeds: list[int]) -> dict:
    split = _split_by_seed(seeds)
    return {
        "algorithm": SPLIT_NAME,
        "seed_salt": SPLIT_SEED,
        "seed_to_split": {str(k): v for k, v in sorted(split.items())},
        "counts": dict(Counter(split.values())),
        "rule": "All games, opponents, seats and tokens with a shared base seed stay in one split.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="training_history/expert_single_actions_20261210")
    parser.add_argument("--limit-games", type=int, default=0,
                        help="small phase check only; 0 extracts all 64 games")
    parser.add_argument("--phase-test", action="store_true",
                        help="require --limit-games 1 and assert arrays/masks/labels")
    parser.add_argument("--catalog-baselines", action="store_true",
                        help="store official simple ActionCatalog rank maps intersected with C++ legal masks")
    args = parser.parse_args()
    if args.phase_test and args.limit_games != 1:
        parser.error("--phase-test requires --limit-games 1")

    os.environ["AZAI_FEAT_FIREABLE"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from SDK.utils.features import FeatureExtractor
    from SDK.utils.actions import ActionCatalog
    import c032_lightning_timing as c032

    games = c032._games()
    if len(games) != 64:
        raise RuntimeError(f"expected 64 source games, found {len(games)}")
    seeds = sorted({int(game["seed"]) for game in games})
    split_meta = _make_split(seeds)
    source_rows = []
    for game in games:
        source_rows.append({
            "game": game["game"], "source_path": str(game["path"].relative_to(ROOT)),
            "source_group": game["source_group"], "opponent": game["opponent"],
            "seed": int(game["seed"]), "player": int(game["player"]),
            "source_c002_win": bool(game["c002_win"]),
            "rounds": int(game["rounds"]), "base_hp": [int(x) for x in game["base_hp"]],
            "log_sha256": sha256_file(game["path"]),
        })
    out_dir = (ROOT / args.out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"output already exists; choose a fresh --out-dir: {out_dir}")
    if not out_dir.parent.exists():
        out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.with_name(out_dir.name + ".building")
    if staging.exists():
        raise FileExistsError(f"staging output already exists; inspect manually: {staging}")
    staging.mkdir(parents=False)

    native_spec = importlib.util.find_spec("native_game")
    engine_path = Path(native_spec.origin).resolve() if native_spec and native_spec.origin else None
    manifest = {
        "schema_version": 1,
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version,
        "platform": platform.platform(),
        "tool": str(Path(__file__).resolve().relative_to(ROOT)),
        "tool_sha256": sha256_file(Path(__file__).resolve()),
        "feature_extractor": "Ant-Game/SDK/utils/features.py::FeatureExtractor",
        "feature_extractor_sha256": sha256_file(ROOT / "Ant-Game" / "SDK" / "utils" / "features.py"),
        "facade_sha256": sha256_file(ROOT / "code/my_ai/az_intent/game_state_facade.py"),
        "engine_module": str(engine_path) if engine_path else None,
        "engine_module_sha256": sha256_file(engine_path) if engine_path and engine_path.is_file() else None,
        "source_games_expected": len(games),
        "source_game_count_requested": min(args.limit_games, len(games)) if args.limit_games else len(games),
        "seed_split": split_meta,
        "source_games": source_rows,
        "operation_types": {"BUILD_TOWER": OP_BUILD, "DOWNGRADE_TOWER": OP_DOWNGRADE},
        "feature_shapes": {"board": [28, 19, 19], "stats": [42]},
        "legal_mask_shape": [2, 19, 19],
        "legal_mask_channels": ["BUILD_TOWER", "DOWNGRADE_TOWER"],
        "stored_rows": "Only actual expert single-op BUILD/DOWNGRADE states; HOLD/multi-op boards are not stored.",
        "phase_test": bool(args.phase_test),
        "catalog_baselines": bool(args.catalog_baselines),
        "catalog_baseline": "ActionCatalog._build_candidates/_downgrade_candidates; scores intersected with exact native legal masks"
                            if args.catalog_baselines else "not stored",
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    feat = FeatureExtractor(max_actions=96)
    catalog = ActionCatalog(max_actions=96) if args.catalog_baselines else None
    selected = games[:args.limit_games] if args.limit_games else games
    all_census = Counter()
    census_by_opponent_split: dict[str, Counter] = {}
    labels_by_opponent_split: dict[str, Counter] = {}
    legal_sizes_by_cohort: dict[str, dict[str, list[int]]] = {}
    random_hits_by_cohort: dict[str, dict[str, Counter]] = {}
    game_results = []
    try:
        for index, game in enumerate(selected, start=1):
            arrays, meta = _extract_game(game, feat, manifest, catalog)
            out_path = staging / (game["source_group"] + "__" + Path(game["game"]).stem + ".npz")
            if out_path.exists():
                raise FileExistsError(out_path)
            np.savez_compressed(out_path, **arrays)
            meta["dataset_file"] = out_path.name
            meta["dataset_sha256"] = sha256_file(out_path)
            game_results.append(meta)
            all_census.update(meta["decision_census"])
            cohort = f"{game['opponent']}::{manifest['seed_split']['seed_to_split'][str(game['seed'])]}"
            census_by_opponent_split.setdefault(cohort, Counter()).update(meta["decision_census"])
            for op_type, slot, name in ((OP_BUILD, 0, "BUILD"), (OP_DOWNGRADE, 1, "DOWNGRADE")):
                selected_rows = np.flatnonzero(arrays["action_type"] == op_type)
                labels_by_opponent_split.setdefault(cohort, Counter())[name] += len(selected_rows)
                legal_sizes_by_cohort.setdefault(cohort, {}).setdefault(name, [])
                random_hits_by_cohort.setdefault(cohort, {}).setdefault(name, Counter())
                for row in selected_rows:
                    count = int(arrays["legal_count"][row, slot])
                    legal_sizes_by_cohort[cohort][name].append(count)
                    for k in (1, 2, 4):
                        random_hits_by_cohort[cohort][name][k] += min(k, count) / count
            print(
                f"[{index}/{len(selected)}] {game['game']} seed={game['seed']} "
                f"expert={game['opponent']} rows={meta['rows']} "
                f"single={meta['decision_census'].get('expert_singleop_decisions', 0)} "
                f"multi={meta['decision_census'].get('expert_multiop_decisions', 0)} "
                f"hp={meta['terminal_hp']} winner=p{meta['terminal_winner']} replay=exact",
                flush=True,
            )
            if args.phase_test:
                if meta["rows"] <= 0:
                    raise RuntimeError("phase test game produced no eligible BUILD/DOWNGRADE rows")
                if not np.isfinite(arrays["board"]).all() or not np.isfinite(arrays["stats"]).all():
                    raise RuntimeError("phase test features contain nonfinite values")
                if np.any(arrays["legal_mask"].sum(axis=(1, 2, 3)) == 0):
                    raise RuntimeError("phase test produced a sample without legal masked locations")
                for row in range(meta["rows"]):
                    op_type = int(arrays["action_type"][row])
                    slot = 0 if op_type == OP_BUILD else 1
                    x, y = map(int, arrays["action_xy"][row])
                    if arrays["legal_mask"][row, slot, x, y] != 1:
                        raise RuntimeError(f"phase test label not masked legal at row {row}")
                if catalog is not None and (
                    not np.isfinite(arrays["catalog_score"]).all()
                    or np.any(arrays["catalog_rank"][arrays["catalog_rank"] >= 0] < 0)
                ):
                    raise RuntimeError("phase test catalog scores/ranks invalid")
                print("[phase-test] exact terminal replay, finite features, shapes, labels and masks: PASS", flush=True)

        result = {
            "games_processed": len(game_results),
            "full_source_count": len(games),
            "census": dict(all_census),
            "census_by_opponent_and_split": {
                key: dict(value) for key, value in sorted(census_by_opponent_split.items())
            },
            "eligible_label_rows_by_opponent_and_split": {
                key: dict(value) for key, value in sorted(labels_by_opponent_split.items())
            },
            "cheap_coverage_baseline_by_opponent_and_split": {
                cohort: {
                    name: {
                        "eligible_rows": len(legal_sizes_by_cohort[cohort][name]),
                        "mean_legal_locations_or_towers": float(np.mean(legal_sizes_by_cohort[cohort][name])),
                        "median_legal_locations_or_towers": float(np.median(legal_sizes_by_cohort[cohort][name])),
                        "uniform_random_legal_topk_expected_hits": {
                            str(k): random_hits_by_cohort[cohort][name][k] / len(legal_sizes_by_cohort[cohort][name])
                            for k in (1, 2, 4)
                        },
                        "expert_label_masked_legal_fraction": 1.0,
                    }
                    for name in legal_sizes_by_cohort[cohort]
                }
                for cohort in sorted(legal_sizes_by_cohort)
            },
            "games": game_results,
            "coverage_baselines": {
                "expert_action_in_engine_legal_mask": "100% by construction and asserted per stored target",
                "learned_or_C002_menu_coverage": "NOT_RUN: this extraction phase does not train or score proposals",
                "ordinary_menu_reconstruction": "NOT_RUN: avoid expensive C002 S1HP per-frame work at this stage",
            },
        }
        (staging / "census.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["games_processed"] = len(game_results)
        manifest["dataset_rows"] = sum(meta["rows"] for meta in game_results)
        manifest["completion"] = "complete" if len(game_results) == len(games) else "phase_test_subset"
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.replace(out_dir)
        print(f"[done] output={out_dir} games={len(game_results)} rows={manifest['dataset_rows']} census={dict(all_census)}", flush=True)
    except BaseException:
        # Keep staging for diagnosis; do not discard partially produced source evidence.
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
