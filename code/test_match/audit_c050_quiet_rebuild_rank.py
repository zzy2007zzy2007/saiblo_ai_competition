#!/usr/bin/env python3
"""Rank adopted C050 champion rebuilds with silent H16/H32 C002 critic scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import collect_c030_demolish_build_offline as c030  # noqa: E402
import evaluate_c042_tower_group_beam as c042  # noqa: E402

DEFAULT_RANKS = ROOT / "training_history/demolish_build_position_rank_20261212/champion_c050.json"
DEFAULT_AUDIT = ROOT / "match_results/ladder_logs/c050_oracle_transfer_champion_8750700_20261212/audit_vs_c002_with_proposals.json"
DEFAULT_OUT = ROOT / "training_history/demolish_build_position_rank_20261212/champion_quiet_g99.json"
RESCORE_SALTS = (17601, 17602, 17603)
MAX_PER_SEAT_SEED = 2


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _group_check(state, player: int, ops: list[list[int]]) -> None:
    accepted = []
    after = state.clone()
    for op in ops:
        op = [int(x) for x in op]
        if not bool(state._g.can_apply_cold(player, op, accepted)):
            raise RuntimeError(f"cold legality failed for prefix={accepted} op={op}")
        accepted.append(op)
    _, count = after._g.apply_operation_list(player, ops)
    if int(count) != len(ops):
        raise RuntimeError(f"native full-list accepted {count}/{len(ops)} ops: {ops}")


def _state_signature(state) -> tuple:
    return (int(state.round_index), tuple(int(x) for x in state.coins),
        tuple((int(b.hp), int(b.generation_level), int(b.ant_level)) for b in state.bases),
        tuple(sorted((int(t.tower_id), int(t.player), int(t.x), int(t.y), int(t.tower_type), int(t.hp),
                      int(t.level), float(t.cooldown_clock)) for t in state.towers)),
        tuple(sorted((int(a.ant_id), int(a.player), int(a.x), int(a.y), int(a.hp), int(a.kind), int(a.level),
                      int(a.age), bool(a.frozen), int(a.behavior)) for a in state.ants)),
        tuple(int(x) for x in state._g.weapon_cds(0)), tuple(int(x) for x in state._g.weapon_cds(1)),
        int(state._g.rng_state_now()))


def _score_checked(searcher, state, player: int, rnd: int, ops: list[list[int]], salt: int):
    before = (int(searcher.rollout_seed), bool(searcher.only_extra), searcher.candidate_fn,
              searcher.extra_bundles)
    score, elapsed, nodes = c030.score_action(searcher, state, player, rnd, ops, salt, lightweight_menu=True)
    after = (int(searcher.rollout_seed), bool(searcher.only_extra), searcher.candidate_fn,
             searcher.extra_bundles)
    if before[:3] != after[:3] or before[3] != after[3]:
        raise RuntimeError("score_action failed to restore rollout seed/menu state")
    return score, elapsed, nodes


def _quiet_order(searcher, state, player: int, down: list[int], candidates: list[dict], horizon: int):
    bundles = [tuple(tuple(int(v) for v in op) for op in [down, row["op"]]) for row in candidates]
    started = time.perf_counter()
    values = searcher.idle_rollout_values(state, player, bundles, horizon=horizon)
    elapsed = time.perf_counter() - started
    import math
    if len(values) != len(candidates) or not all(math.isfinite(float(v)) for v in values):
        raise RuntimeError(f"invalid batched quiet scores H{horizon}: n={len(values)} expected={len(candidates)}")
    scored = [{"xy": row["xy"], "op": row["op"], "score_hp": float(score),
               "is_target": row["is_target"]} for row, score in zip(candidates, values)]
    scored.sort(key=lambda r: (-float(r["score_hp"]), tuple(r["xy"])))
    target_rank = next(i + 1 for i, row in enumerate(scored) if row["is_target"])
    return scored, target_rank, elapsed


def _sample_roots(rows: list[dict]) -> list[dict]:
    by_group = defaultdict(list)
    for row in rows:
        by_group[(int(row["seed"]), int(row["seat"]))].append(row)
    selected = []
    for identity, group in sorted(by_group.items()):
        ordered = sorted(group, key=lambda r: hashlib.sha256(
            f"champion-c050-quiet-v1|{identity[0]}|{identity[1]}|{int(r['round'])}".encode()).hexdigest())
        selected.extend(ordered[:MAX_PER_SEAT_SEED])
    return selected


def _summary_deltas(rows: list[dict]) -> dict:
    methods = ("quiet_h16", "quiet_h32", "s1hp_h32")
    out = {}
    for method in methods:
        diffs = [float(r["independent_rescore"][method][str(s)]["delta_vs_actual_hp"])
                 for r in rows for s in RESCORE_SALTS]
        by_seed = {}
        for seed in sorted({int(r["seed"]) for r in rows}):
            vals = [float(r["independent_rescore"][method][str(s)]["delta_vs_actual_hp"])
                    for r in rows if int(r["seed"]) == seed for s in RESCORE_SALTS]
            by_seed[str(seed)] = {"n": len(vals), "mean_delta_hp": statistics.mean(vals) if vals else None,
                                  "positive": sum(x > 0 for x in vals), "negative": sum(x < 0 for x in vals),
                                  "ties": sum(x == 0 for x in vals)}
        out[method] = {"n_root_salt_pairs": len(diffs), "mean_delta_hp": statistics.mean(diffs) if diffs else None,
            "median_delta_hp": statistics.median(diffs) if diffs else None,
            "positive": sum(x > 0 for x in diffs), "negative": sum(x < 0 for x in diffs),
            "ties": sum(x == 0 for x in diffs), "by_seed": by_seed}
    return out


def run(rank_path: Path, audit_path: Path, out_path: Path) -> dict:
    started = time.perf_counter()
    ranks = json.loads(rank_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if ranks.get("n_roots") != 196 or ranks.get("source") != "c050_champion":
        raise RuntimeError("expected the verified 196-root champion_c050 position audit")
    candidate = audit.get("candidate", {})
    native = candidate.get("native_results", {})
    if audit.get("complete") is not True or candidate.get("diagnostics_valid") is not True or native.get("opponent") != "champion":
        raise RuntimeError("source audit is not a complete champion audit")
    logs = {(int(r["seed"]), int(r["seat"])): Path(r["log"]) for r in native["rows"]}
    if len(logs) != 16:
        raise RuntimeError(f"expected 16 source game logs, got {len(logs)}")

    requested = defaultdict(set)
    for row in ranks["roots"]:
        key = (int(row["seed"]), int(row["seat"]))
        if key not in logs:
            raise RuntimeError(f"missing source log identity {key}")
        requested[(str(logs[key]), key[0])].add(int(row["round"]))
    states = {}
    for (log, seed), rounds in requested.items():
        for rnd, player, state in c042.c027.replay_decisions(Path(log), seed, rounds):
            if int(rnd) in rounds:
                states[(log, seed, int(player), int(rnd))] = state

    bridge, torch_ref = c030.setup_bridge()
    torch_ref.set_num_threads(1)
    torch_ref.set_num_interop_threads(1)
    torch_ref.backends.cudnn.allow_tf32 = False
    torch_ref.backends.cuda.matmul.allow_tf32 = False
    records = []
    timing_by_horizon = {"16": {"score_s": 0.0, "candidates": 0},
                         "32": {"score_s": 0.0, "candidates": 0}}
    for i, source in enumerate(ranks["roots"], 1):
        seed, player, rnd = int(source["seed"]), int(source["seat"]), int(source["round"])
        log = str(logs[(seed, player)])
        state = states.get((log, seed, player, rnd))
        if state is None or int(state.round_index) != rnd:
            raise RuntimeError(f"native replay missing/misaligned root seed={seed} P{player} r{rnd}")
        down = [int(x) for x in source["downgrade"]]
        actual = [int(x) for x in source["true_build"]]
        if [down[0], actual[0]] != [c042.collector.DOWNGRADE, c042.collector.BUILD]:
            raise RuntimeError(f"unexpected action family at {seed} P{player} r{rnd}")
        tower = next((t for t in state.towers_of(player) if int(t.tower_id) == down[1]), None)
        if tower is None or [int(tower.x), int(tower.y)] != source["downgrade_xy"]:
            raise RuntimeError(f"downgrade identity/coordinate mismatch at {seed} P{player} r{rnd}")
        _group_check(state, player, [down, actual])

        archived = source["rankings"]["s1hp"]
        expected = {(int(r["xy"][0]), int(r["xy"][1])): [int(x) for x in r["op"]] for r in archived}
        after = state.clone()
        _, accepted = after._g.apply_operation_list(player, [down])
        if int(accepted) != 1:
            raise RuntimeError(f"native engine rejected downgrade prefix {down}")
        strict = {}
        for _channel, x, y, op in c042.collector.prefix_candidates(state, player, [down]):
            if int(_channel) != 0:
                continue
            op = [int(v) for v in op]
            if not bool(state._g.can_apply_cold(player, op, [down])):
                continue
            probe = state.clone()
            _, full_n = probe._g.apply_operation_list(player, [down, op])
            if int(full_n) != 2 or not bool(after._g.can_apply_cold(player, op, [])):
                continue
            strict[(int(x), int(y))] = op
        if strict != expected:
            raise RuntimeError(f"strict native domain differs from stored position audit at {seed} P{player} r{rnd}; "
                               f"missing={sorted(set(strict)-set(expected))[:5]} extra={sorted(set(expected)-set(strict))[:5]}")
        candidates = [{"xy": list(xy), "op": op, "is_target": op == actual} for xy, op in strict.items()]
        if not any(r["is_target"] for r in candidates):
            raise RuntimeError("recorded actual build missing from strict shared candidate set")
        s1hp_order = [tuple(r["xy"]) for r in archived]
        if len(s1hp_order) != len(strict) or len(set(s1hp_order)) != len(strict):
            raise RuntimeError("stored S1HP order is incomplete or duplicated")
        s1hp_top = list(s1hp_order[0])

        root_timing = {}
        quiet_rankings = {}
        state_before_scoring = _state_signature(state)
        searcher, _, _ = bridge.build_engine(seed, player)
        if (int(searcher.horizon), int(searcher.rollouts_per_candidate)) != (16, 64):
            raise RuntimeError(f"expected canonical holdout engine N64/H16, got N{searcher.rollouts_per_candidate}/H{searcher.horizon}")
        critic = getattr(searcher, "critic_leaf", None)
        if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
            raise RuntimeError("canonical G99 critic missing")
        searcher._critic_root_round = int(state.round_index)
        searcher._critic_hp_now = float(state.bases[player].hp - state.bases[1-player].hp)
        for horizon in (16, 32):
            ordered, target_rank, elapsed = _quiet_order(searcher, state, player, down, candidates, horizon)
            quiet_rankings[horizon] = ordered
            root_timing[str(horizon)] = {"scoring_s": elapsed, "mean_ms_per_candidate": elapsed * 1000 / len(candidates),
                                         "method": "batched deterministic idle_rollout_values"}
            timing_by_horizon[str(horizon)]["score_s"] += elapsed
            timing_by_horizon[str(horizon)]["candidates"] += len(candidates)
            if target_rank < 1:
                raise RuntimeError("impossible target rank")
        if _state_signature(state) != state_before_scoring:
            raise RuntimeError(f"native state/RNG changed during quiet scoring at {seed} P{player} r{rnd}")
        actual_xy = tuple(source["target_xy"])
        s1hp_rank = s1hp_order.index(actual_xy) + 1
        rec = {"seed": seed, "seat": player, "round": rnd, "opponent": source["opponent"],
            "downgrade": down, "actual_build": actual, "actual_xy": list(actual_xy),
            "candidate_n": len(strict), "target_rank": {"s1hp_h32": s1hp_rank,
                "quiet_h16": next(i + 1 for i, r in enumerate(quiet_rankings[16]) if r["is_target"]),
                "quiet_h32": next(i + 1 for i, r in enumerate(quiet_rankings[32]) if r["is_target"])},
            "rank_at": {},
            "top1": {"s1hp_h32": [int(x) for x in s1hp_top],
                "quiet_h16": quiet_rankings[16][0]["xy"], "quiet_h32": quiet_rankings[32][0]["xy"]},
            "quiet_rankings": {str(h): quiet_rankings[h] for h in (16, 32)}, "timing": root_timing}
        for k in (1, 4, 8):
            rec["rank_at"][str(k)] = {"s1hp_h32": int(s1hp_rank <= k),
                "quiet_h16": int(rec["target_rank"]["quiet_h16"] <= k),
                "quiet_h32": int(rec["target_rank"]["quiet_h32"] <= k)}
        records.append(rec)
        if i % 10 == 0 or i == len(ranks["roots"]):
            print(f"[quiet-rank] {i}/{len(ranks['roots'])} seed={seed} P{player} r{rnd} candidates={len(strict)} "
                  f"target ranks S1HP/H16/H32={s1hp_rank}/{rec['target_rank']['quiet_h16']}/{rec['target_rank']['quiet_h32']} "
                  f"root_s={root_timing['16']['scoring_s'] + root_timing['32']['scoring_s']:.2f}", flush=True)

    sample_sources = _sample_roots(records)
    sample_keys = {(r["seed"], r["seat"], r["round"]) for r in sample_sources}
    sample_rows = [r for r in records if (r["seed"], r["seat"], r["round"]) in sample_keys]
    rank_source_by_key = {(int(r["seed"]), int(r["seat"]), int(r["round"])): r for r in ranks["roots"]}
    rescore_started = time.perf_counter()
    for j, row in enumerate(sample_rows, 1):
        key = (row["seed"], row["seat"], row["round"])
        source = rank_source_by_key[key]
        log = str(logs[(row["seed"], row["seat"])])
        state = states[(log, row["seed"], row["seat"], row["round"])]
        down = row["downgrade"]
        targets = {"quiet_h16": row["top1"]["quiet_h16"], "quiet_h32": row["top1"]["quiet_h32"],
                   "s1hp_h32": row["top1"]["s1hp_h32"]}
        xy_to_op = {tuple(r["xy"]): [int(x) for x in r["op"]] for r in source["rankings"]["s1hp"]}
        actual_xy = tuple(row["actual_xy"])
        all_xy = {name: tuple(xy) for name, xy in targets.items()}
        all_xy["actual"] = actual_xy
        unique_ops = {}
        for xy in all_xy.values():
            unique_ops[xy] = [down, xy_to_op[xy]]
        scores = {name: {} for name in all_xy}
        searcher, _, _ = bridge.build_engine(row["seed"], row["seat"])
        state_before_rescore = _state_signature(state)
        for salt in RESCORE_SALTS:
            for xy, ops in unique_ops.items():
                score, elapsed, nodes = _score_checked(searcher, state, row["seat"], row["round"], ops, salt)
                row.setdefault("independent_rescore_timing_s", 0.0)
                row["independent_rescore_timing_s"] += elapsed
                for name, action_xy in all_xy.items():
                    if action_xy == xy:
                        scores[name][str(salt)] = score
        if _state_signature(state) != state_before_rescore:
            raise RuntimeError(f"native state/RNG changed during independent rescore at {key}")
        row["independent_rescore"] = {}
        for name, xy in targets.items():
            row["independent_rescore"][name] = {str(salt): {"selected_score_hp": scores[name][str(salt)],
                "actual_score_hp": scores["actual"][str(salt)],
                "delta_vs_actual_hp": scores[name][str(salt)] - scores["actual"][str(salt)]}
                for salt in RESCORE_SALTS}
        print(f"[quiet-rescore] {j}/{len(sample_rows)} seed={row['seed']} P{row['seat']} r{row['round']} "
              f"unique_actions={len(unique_ops)}", flush=True)

    summary = {"n": len(records), "sample_n": len(sample_rows), "coverage_at": {}, "median_target_rank": {},
        "by_seed": {}, "by_seat": {}}
    for k in (1, 4, 8):
        summary["coverage_at"][str(k)] = {name: sum(r["rank_at"][str(k)][name] for r in records)
            for name in ("s1hp_h32", "quiet_h16", "quiet_h32")}
    for name in ("s1hp_h32", "quiet_h16", "quiet_h32"):
        summary["median_target_rank"][name] = statistics.median(r["target_rank"][name] for r in records)
    for field, values in (("seed", sorted({r["seed"] for r in records})), ("seat", [0, 1])):
        group_key = "by_seed" if field == "seed" else "by_seat"
        for value in values:
            subset = [r for r in records if r[field] == value]
            summary[group_key][str(value)] = {"n": len(subset), "coverage_at_4": {
                name: sum(r["rank_at"]["4"][name] for r in subset)
                for name in ("s1hp_h32", "quiet_h16", "quiet_h32")},
                "median_target_rank": {name: statistics.median(r["target_rank"][name] for r in subset)
                    for name in ("s1hp_h32", "quiet_h16", "quiet_h32")}}
    summary["independent_rescore_vs_actual"] = _summary_deltas(sample_rows)
    summary["independent_rescore_elapsed_s"] = time.perf_counter() - rescore_started
    output = {"source_position_audit": str(rank_path), "source_position_audit_sha256": _sha256(rank_path),
        "source_match_audit": str(audit_path), "source_match_audit_sha256": _sha256(audit_path),
        "n_roots": len(records), "rescore_salts": list(RESCORE_SALTS),
        "static_scoring": {"method": "idle_rollout_values, deterministic one idle leaf per group", "gamma": .99, "horizons": [16, 32],
            "ties": "ascending build coordinate", "batched_per_root": True,
            "timing_by_horizon": timing_by_horizon},
        "sample_rule": f"per seed and seat select up to {MAX_PER_SEAT_SEED} roots by SHA-256 of identity, seed, seat, round; independent of scores and outcomes",
        "rescore": {"rollouts_per_candidate": 64, "horizon": 16, "gamma": .99,
            "method": "C030 score_action with singleton candidate index 0; common rollout stream per salt; deduplicated shared actions",
            "elapsed_s": time.perf_counter() - rescore_started},
        "summary": summary, "roots": records}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "timing_by_horizon": timing_by_horizon,
        "total_elapsed_s": time.perf_counter() - started, "output": str(out_path)}, ensure_ascii=False, indent=2), flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, default=DEFAULT_RANKS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    for name in ("ranks", "audit", "out"):
        value = getattr(args, name)
        if not value.is_absolute():
            setattr(args, name, ROOT / value)
    run(args.ranks, args.audit, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
