#!/usr/bin/env python3
"""Compare S1HP and frozen C042 BUILD-position ranks after an exact DOWNGRADE."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import evaluate_c042_tower_group_beam as c042  # noqa: E402
import evaluate_c050_c042_group_coverage as c050  # noqa: E402

DEFAULT_C050 = c050.DEFAULT_AUDIT
DEFAULT_DATASET = ROOT / "training_history/c042_expert_tower_groups_20261210/formal"
DEFAULT_CKPT = c050.DEFAULT_CKPT


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _feature_batch(state, player: int):
    extractor = c042.FeatureExtractor(max_actions=96)
    zeros = c042.np.zeros(96, dtype=c042.np.int8)
    context = c042.collector._decision_context(player)
    obs = extractor.encode_observation(state, player, zeros, context=context)
    board = c042.np.asarray(obs["board"], dtype=c042.np.float16)
    stats = c042.np.asarray(obs["stats"], dtype=c042.np.float16)
    mask, _ = c042.collector.masks_for_prefix(state, player, [])
    return board, stats, mask


def _rank(rows, score_key: str):
    return sorted(rows, key=lambda r: (-float(r[score_key]), tuple(r["xy"])))


def _evaluate(model, device, state, player: int, true_ops: list[list[int]],
              *, source: str, opponent: str, seed: int, round_no: int) -> dict:
    started = time.perf_counter()
    true_ops = [[int(v) for v in op] for op in true_ops]
    if len(true_ops) != 2 or [op[0] for op in true_ops] != [c042.collector.DOWNGRADE, c042.collector.BUILD]:
        raise ValueError(f"expected exact DOWNGRADE->BUILD group, got {true_ops}")
    if not c042._legal_group(state, player, true_ops):
        raise RuntimeError(f"recorded group fails native full-list legality: {source} seed={seed} r{round_no}")

    down = true_ops[0]
    tower = next((t for t in state.towers_of(player) if int(t.tower_id) == int(down[1])), None)
    if tower is None:
        raise RuntimeError(f"downgrade target absent at preaction root: {down}")
    down_xy = (int(tower.x), int(tower.y))
    target_xy = (int(true_ops[1][1]), int(true_ops[1][2]))

    # Use the exact collector prefix candidate set after the fixed native-legal downgrade.
    candidates = [(c, x, y, op) for c, x, y, op in c042.collector.prefix_candidates(state, player, [down])
                  if int(c) == 0]
    strict = []
    dropped_full_acceptance = []
    after = state.clone()
    _, accepted = after._g.apply_operation_list(int(player), [down])
    if int(accepted) != 1:
        raise RuntimeError(f"native replay rejected fixed downgrade prefix {down}")
    for _channel, x, y, op in candidates:
        op = [int(v) for v in op]
        if not bool(state._g.can_apply_cold(int(player), op, [down])):
            continue
        full_probe = state.clone()
        _, full_accepted = full_probe._g.apply_operation_list(int(player), [down, op])
        if int(full_accepted) != 2:
            dropped_full_acceptance.append({"xy": [int(x), int(y)], "accepted": int(full_accepted)})
            continue
        if not bool(after._g.can_apply_cold(int(player), op, [])):
            continue
        strict.append({"xy": (int(x), int(y)), "op": op})
    strict_by_xy = {r["xy"]: r for r in strict}
    if len(strict_by_xy) != len(strict):
        raise RuntimeError("collector returned duplicate BUILD coordinates")
    if target_xy not in strict_by_xy:
        raise RuntimeError(f"true BUILD target absent from shared strict legal set: {target_xy}; source={source}")
    from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp
    import numpy as np
    cells = np.zeros((19, 19), dtype=bool)
    for row in strict:
        x, y = row["xy"]
        cells[x, y] = True
    t0 = time.perf_counter()
    scores = score_cells_s1hp(after, int(player), cells, horizon=32, topk=0,
                               make_op=make_build_op, prescreen=False)
    s1hp_ms = (time.perf_counter() - t0) * 1000.0
    s1hp_xy = {(int(x), int(y)): float(v) for (x, y), v in scores.items()}
    missing_s1hp = sorted(set(strict_by_xy) - set(s1hp_xy))
    extra_s1hp = sorted(set(s1hp_xy) - set(strict_by_xy))
    if missing_s1hp or extra_s1hp:
        explanation = "S1HP scorer returned a different domain despite receiving the strict candidate mask"
        if missing_s1hp:
            explanation += f"; missing={missing_s1hp[:12]} (n={len(missing_s1hp)})"
        if extra_s1hp:
            explanation += f"; extra={extra_s1hp[:12]} (n={len(extra_s1hp)})"
        explanation += "; likely score_cells_s1hp/build simulation filters cells internally; these are reported as domain mismatch, never model misses"
    else:
        explanation = None
    shared = sorted(set(strict_by_xy) & set(s1hp_xy))
    if target_xy not in shared:
        raise RuntimeError(f"S1HP omitted target BUILD cell {target_xy}; {explanation}")

    # Run C042's frozen position head from the original root features, conditioned on the exact prefix.
    board, stats, root_mask = _feature_batch(state, player)
    feat, stats_t, _logp, _group_classes, _top = c042._predict_sequences(
        model, board, stats, root_mask, device)
    seq_id = c042.SEQUENCES.index((1, 0))
    pos_rows = c042._position_log_probs(model, feat, stats_t, seq_id, [down],
                                        state, player, 0, device)
    c042_xy = {(int(cell[1]), int(cell[2])): float(logp)
               for logp, _op, cell in pos_rows}
    missing_c042 = sorted(set(strict_by_xy) - set(c042_xy))
    extra_c042 = sorted(set(c042_xy) - set(strict_by_xy))
    if missing_c042 or extra_c042:
        raise RuntimeError(f"C042 conditional position domain differs from strict legal set: missing={missing_c042[:12]} extra={extra_c042[:12]}")

    rows = []
    for xy in shared:
        rows.append({"xy": list(xy), "op": strict_by_xy[xy]["op"],
            "s1hp_score": s1hp_xy[xy], "c042_logp": c042_xy[xy],
            "is_target": xy == target_xy, "is_same_cell": xy == down_xy})
    s1hp_ranked = _rank(rows, "s1hp_score")
    c042_ranked = _rank(rows, "c042_logp")
    hybrid_ranked = sorted(rows, key=lambda r: (-r["s1hp_score"], -r["c042_logp"], tuple(r["xy"])))
    target_rank = lambda ranked: next(i + 1 for i, r in enumerate(ranked) if r["is_target"])
    best_score = max(s1hp_xy.values())
    tied_best = [xy for xy, score in s1hp_xy.items() if score == best_score]
    row = {"source": source, "opponent": opponent, "seed": int(seed), "seat": int(player),
        "round": int(round_no), "downgrade": down, "downgrade_xy": list(down_xy),
        "true_build": true_ops[1], "target_xy": list(target_xy), "same_cell_rebuild": target_xy == down_xy,
        "native_full_sequence_dropped_coords": dropped_full_acceptance,
        "native_full_sequence_dropped_n": len(dropped_full_acceptance),
        "strict_legal_build_coords": len(strict_by_xy), "scorer_coords": len(s1hp_xy),
        "shared_coords": len(shared), "s1hp_missing_coords": missing_s1hp,
        "s1hp_extra_coords": extra_s1hp, "s1hp_domain_note": explanation,
        "c042_missing_coords": missing_c042, "c042_extra_coords": extra_c042,
        "s1hp_target_rank": target_rank(s1hp_ranked), "c042_target_rank": target_rank(c042_ranked),
        "s1hp_c042_tiebreak_target_rank": target_rank(hybrid_ranked),
        "target_delta_hp_vs_s1hp_best": best_score - s1hp_xy[target_xy],
        "s1hp_best_tie_count": len(tied_best), "s1hp_best_tie_coords": [list(xy) for xy in sorted(tied_best)],
        "rank_at": {str(k): {"s1hp": target_rank(s1hp_ranked) <= k,
                              "c042": target_rank(c042_ranked) <= k,
                              "s1hp_c042_tiebreak": target_rank(hybrid_ranked) <= k}
                    for k in (1, 4, 8, 16, 24)},
        "timing_ms": {"s1hp": s1hp_ms, "total": (time.perf_counter() - started) * 1000.0},
        "rankings": {"s1hp": s1hp_ranked, "c042": c042_ranked, "s1hp_then_c042_tiebreak": hybrid_ranked}}
    return row


def _c050_rows(audit: Path, limit: int | None, *, source_name: str = "c050_first_six",
               expected_count: int | None = None, expected_opponent: str | None = None):
    audited = c050._load_targets(audit)
    if expected_opponent is not None and any(target["opponent"] != expected_opponent for target in audited):
        raise RuntimeError(f"expected all audited roots versus {expected_opponent}")
    eligible_n = sum([int(op[0]) for op in target["sdk_action"]] ==
                     [c042.collector.DOWNGRADE, c042.collector.BUILD] for target in audited)
    rows = []
    for target in audited:
        ops = [[int(v) for v in op] for op in target["sdk_action"]]
        if [op[0] for op in ops] != [c042.collector.DOWNGRADE, c042.collector.BUILD]:
            continue
        state = c050._replay_state(Path(target["game_log"]), target["seed"], target["seat"], target["round"])
        rows.append((state, target["seat"], ops, source_name, target["opponent"], target["seed"], target["round"]))
        if limit is not None and len(rows) >= limit:
            break
    if limit is None and expected_count is not None and len(rows) != expected_count:
        raise RuntimeError(f"expected {expected_count} exact DOWNGRADE->BUILD groups, got {len(rows)}")
    return rows, {"audited_multiop_denominator": len(audited), "strict_downgrade_build_groups": eligible_n,
                  "other_supported_multiop_groups": len(audited) - eligible_n,
                  "replay_attempted": len(rows), "replay_failures": 0}


def _locked_rows(dataset: Path, limit: int | None):
    manifest, jobs = c042._load_locked(dataset, smoke=False)
    locked = [g for g in manifest["games"] if g["split"] == "locked_test"]
    denominator = inexpressible = exact_order = 0
    for entry in locked:
        with c042.np.load(dataset / entry["shard"]) as z:
            lengths = c042.np.diff(z["op_offsets"])
            channels = z["channels"].astype(c042.np.int64)
            for i, length in enumerate(lengths):
                if int(length) <= 1:
                    continue
                denominator += 1
                seq = tuple(int(c) for c in channels[i, :int(length)])
                if any(c < 0 for c in seq):
                    inexpressible += 1
                elif seq == (1, 0):
                    exact_order += 1
    rows = []
    for entry, game, rounds, _board, _stats, _masks, chans, xy, raw_ops, offsets in jobs:
        wanted = {int(r) for r in rounds if tuple(int(c) for c in chans[int(r), :int(offsets[int(r)+1]-offsets[int(r)])]) == (1, 0)}
        if not wanted:
            continue
        states = {}
        for rnd, player, state in c042.c027.replay_decisions(Path(game["path"]), int(game["seed"]), wanted):
            if int(player) == int(entry["player"]) and int(rnd) in wanted:
                states[int(rnd)] = state
        missing = wanted - states.keys()
        if missing:
            raise RuntimeError(f"locked-test replay missing roots {entry['shard']}: {sorted(missing)}")
        for rnd in sorted(wanted):
            left, right = int(offsets[rnd]), int(offsets[rnd + 1])
            ops = c042._actual_group(raw_ops[left:right].astype(int), chans[rnd, :right-left], xy[rnd, :right-left], states[rnd], int(entry["player"]))
            if [op[0] for op in ops] != [c042.collector.DOWNGRADE, c042.collector.BUILD]:
                raise RuntimeError("locked C042 DOWNGRADE->BUILD channel archive mismatch")
            rows.append((states[rnd], int(entry["player"]), ops, "c042_locked_test", str(entry["opponent"]), int(game["seed"]), rnd))
            if limit is not None and len(rows) >= limit:
                return rows, manifest, {"locked_test_multiop_denominator": denominator,
                    "inexpressible_multiop_groups": inexpressible, "strict_downgrade_build_groups": exact_order,
                    "other_expressible_multiop_groups": denominator - inexpressible - exact_order,
                    "replay_attempted": len(rows), "replay_failures": 0}
    return rows, manifest, {"locked_test_multiop_denominator": denominator,
        "inexpressible_multiop_groups": inexpressible, "strict_downgrade_build_groups": exact_order,
        "other_expressible_multiop_groups": denominator - inexpressible - exact_order,
        "replay_attempted": len(rows), "replay_failures": 0}


def _summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows), "same_cell_n": sum(r["same_cell_rebuild"] for r in rows),
           "different_cell_n": sum(not r["same_cell_rebuild"] for r in rows)}
    for subset_name, subset in [("all", rows), ("same_cell", [r for r in rows if r["same_cell_rebuild"]]),
                                ("different_cell", [r for r in rows if not r["same_cell_rebuild"]])]:
        out[subset_name] = {"n": len(subset), "rank_at": {str(k): {
            name: sum(r["rank_at"][str(k)][name] for r in subset) for name in
            ("s1hp", "c042", "s1hp_c042_tiebreak")} for k in (1, 4, 8, 16, 24)},
            "median_rank": {name: statistics.median(r[key] for r in subset) if subset else None
                for name, key in (("s1hp", "s1hp_target_rank"), ("c042", "c042_target_rank"),
                                  ("s1hp_c042_tiebreak", "s1hp_c042_tiebreak_target_rank"))},
            "mean_target_delta_hp_vs_s1hp_best": statistics.mean(r["target_delta_hp_vs_s1hp_best"] for r in subset) if subset else None,
            "mean_s1hp_best_tie_count": statistics.mean(r["s1hp_best_tie_count"] for r in subset) if subset else None,
            "mean_strict_legal_coords": statistics.mean(r["strict_legal_build_coords"] for r in subset) if subset else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("c050", "c050_champion", "locked", "both"), default="both")
    ap.add_argument("--c050-audit", type=Path, default=DEFAULT_C050)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap roots per source; smoke only")
    args = ap.parse_args()
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "AZAI_FEAT_FIREABLE": "0"})
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    model = c042.ExpertTowerGroups().to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if int(ckpt.get("epoch", -1)) != 8:
        raise RuntimeError(f"expected frozen C042 epoch 8, got {ckpt.get('epoch')}")
    model.load_state_dict(ckpt["state_dict"])
    started = time.perf_counter()
    sources = {}
    source_diagnostics = {}
    if args.source in ("c050", "both"):
        sources["c050_first_six"], source_diagnostics["c050_first_six"] = _c050_rows(args.c050_audit, args.limit)
    if args.source == "c050_champion":
        sources["c050_champion"], source_diagnostics["c050_champion"] = _c050_rows(
            args.c050_audit, args.limit, source_name="c050_champion", expected_count=196,
            expected_opponent="champion")
    if args.source in ("locked", "both"):
        locked, manifest, source_diagnostics["c042_locked_test"] = _locked_rows(args.dataset, args.limit)
        sources["c042_locked_test"] = locked
    records = []
    replays = {"c050_first_six": 0, "c042_locked_test": 0}
    if args.source == "c050_champion":
        replays["c050_champion"] = 0
    for source, items in sources.items():
        for i, (state, player, ops, _src, opponent, seed, rnd) in enumerate(items, 1):
            replays[source] += 1
            row = _evaluate(model, device, state, player, ops, source=source,
                            opponent=opponent, seed=seed, round_no=rnd)
            records.append(row)
            print(f"[position-rank] {source} {i}/{len(items)} opp={opponent} seed={seed} P{player} r{rnd} "
                  f"target-rank S1HP={row['s1hp_target_rank']} C042={row['c042_target_rank']} "
                  f"hybrid={row['s1hp_c042_tiebreak_target_rank']} legal={row['strict_legal_build_coords']}", flush=True)
    out = {"source": args.source, "checkpoint": str(args.checkpoint), "checkpoint_sha256": _sha256(args.checkpoint),
        "checkpoint_epoch": int(ckpt["epoch"]), "dataset": str(args.dataset),
        "dataset_manifest_engine_sha256": manifest.get("engine_sha256") if args.source in ("locked", "both") else None,
        "replayed_roots": replays, "source_denominators_and_replays": source_diagnostics,
        "n_roots": len(records), "elapsed_s": time.perf_counter() - started,
        "domain_rule": "same strict cold-legal BUILD coordinate set after applying exact DOWNGRADE; final exact two-op native acceptance checked",
        "s1hp": {"horizon": 32, "leaf": "HP", "topk": 0, "prescreen": False, "context": "clone after exact downgrade prefix"},
        "c042": {"epoch": 8, "model": "conditional BUILD position log-probability for exact (DOWNGRADE, BUILD) sequence from original root features; prefix is exact downgrade"},
        "summary": _summarize(records),
        "by_source_opponent": {f"{source}/{opp}": _summarize([r for r in records if r["source"] == source and r["opponent"] == opp])
                               for source, opp in sorted({(r["source"], r["opponent"]) for r in records})},
        "by_source_seed": {f"{source}/{seed}": _summarize([r for r in records if r["source"] == source and r["seed"] == seed])
                            for source, seed in sorted({(r["source"], r["seed"]) for r in records})},
        "roots": records}
    if args.source == "c050_champion":
        out["by_source_seat"] = {f"{source}/P{seat}": _summarize([r for r in records if r["source"] == source and r["seat"] == seat])
                                 for source, seat in sorted({(r["source"], r["seat"]) for r in records})}
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "roots"} | {"output": str(out_path)}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
