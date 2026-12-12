#!/usr/bin/env python3
"""Offline C042 generation coverage for executed C050 multi-operation proposals."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import evaluate_c042_tower_group_beam as c042  # noqa: E402

DEFAULT_AUDIT = ROOT / "match_results/ladder_logs/c050_oracle_runnerup_8750500_20261211/audit_first_six.json"
DEFAULT_CKPT = ROOT / "training_history/c042_tower_group_training_20261210/formal/proposal.pt"
WIDTH = 4
CHANNEL_NAMES = {c042.collector.BUILD: "BUILD", c042.collector.DOWNGRADE: "DOWNGRADE",
                 c042.collector.QUICK: "QUICK"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sequence_name(ops: list[list[int]]) -> str:
    names = []
    for op in ops:
        kind, _target, arg = map(int, op)
        if kind == c042.collector.QUICK:
            names.append("QUICK" if arg == c042.collector.QUICK_TYPE else f"UPGRADE_TO_{arg}")
        else:
            names.append(CHANNEL_NAMES.get(kind, f"OP{kind}"))
    return ">".join(names)


def _support_status(ops: list[list[int]]) -> tuple[bool, list[str], tuple[int, ...] | None]:
    reasons = []
    if len(ops) > c042.collector.MAX_STEPS:
        reasons.append("length_over_3")
    seq = []
    for op in ops:
        if len(op) != 3:
            reasons.append("malformed_operation")
            continue
        kind, _, arg = map(int, op)
        if kind == c042.collector.BUILD:
            seq.append(0)
        elif kind == c042.collector.DOWNGRADE:
            seq.append(1)
        elif kind == c042.collector.QUICK and arg == c042.collector.QUICK_TYPE:
            seq.append(2)
        else:
            reasons.append("unsupported_opcode_or_upgrade_type")
    if len(ops) <= c042.collector.MAX_STEPS and len(seq) == len(ops):
        try:
            c042.SEQUENCES.index(tuple(seq))
        except ValueError:
            reasons.append("sequence_class_missing")
    return not reasons, sorted(set(reasons)), (tuple(seq) if len(seq) == len(ops) else None)


def _replay_state(path: Path, seed: int, seat: int, round_no: int):
    states = [state for rnd, player, state in c042.c027.replay_decisions(path, seed, {round_no})
              if int(rnd) == round_no and int(player) == seat]
    if len(states) != 1:
        raise RuntimeError(f"expected one replay state for {path.name} seed={seed} P{seat} r{round_no}, got {len(states)}")
    return states[0]


def _features(state, player: int):
    extractor = c042.FeatureExtractor(max_actions=96)
    zeros = c042.np.zeros(96, dtype=c042.np.int8)
    context = c042.collector._decision_context(player)
    obs = extractor.encode_observation(state, player, zeros, context=context)
    # C042 shards store float16 board/stats; the evaluator promotes these exact values to fp32.
    board = c042.np.asarray(obs["board"], dtype=c042.np.float16)
    stats = c042.np.asarray(obs["stats"], dtype=c042.np.float16)
    root_mask, _ = c042.collector.masks_for_prefix(state, player, [])
    return board, stats, root_mask


def _candidate_row(seq_id: int, seq_logp: float, score: float, ops: list[list[int]],
                   true_group: list[list[int]], legal: bool) -> dict:
    return {"sequence_id": int(seq_id), "sequence": list(c042.SEQUENCES[int(seq_id)]),
            "sequence_logp": float(seq_logp), "joint_score": float(score), "ops": ops,
            "exact_match": ops == true_group, "native_legal": bool(legal)}


def _evaluate_root(model, device, root_record: dict) -> dict:
    root_started = time.perf_counter()
    seed, seat = int(root_record["seed"]), int(root_record["seat"])
    round_no = int(root_record["round"])
    game_path = Path(root_record["game_log"])
    state = _replay_state(game_path, seed, seat, round_no)
    true_group = [[int(x) for x in op] for op in root_record["sdk_action"]]
    if true_group != [[int(x) for x in op] for op in root_record["proposal"]]:
        raise RuntimeError(f"audited proposal differs from SDK action at seed={seed} P{seat} r{round_no}")
    if not c042._legal_group(state, seat, true_group):
        raise RuntimeError(f"audited executed group fails replayed native legality at seed={seed} P{seat} r{round_no}")

    supported, unsupported_reasons, true_seq = _support_status(true_group)
    typesig = _sequence_name(true_group)
    row = {"seed": seed, "seat": seat, "round": round_no, "opponent": root_record["opponent"],
           "source_game": str(game_path), "true_group": true_group, "opcode_sequence": typesig,
           "group_length": len(true_group), "supported_by_c042": supported,
           "unsupported_reasons": unsupported_reasons,
           "native_true_group_legal": True}
    if not supported:
        row.update({"evaluated": False, "coverage": None})
        return row

    prep_start = time.perf_counter()
    board, stats, root_mask = _features(state, seat)
    feat, stats_t, logp, group_classes, global_top = c042._predict_sequences(
        model, board, stats, root_mask, device)
    prep_ms = (time.perf_counter() - prep_start) * 1000.0
    true_class = c042._group_class(c042.np.asarray(true_seq, dtype=c042.np.int64))
    top_global = [int(x) for x in global_top]
    top_group = group_classes[:WIDTH]
    global_top1 = int(top_global[0])
    global_seq = c042.SEQUENCES[global_top1] if global_top1 < len(c042.SEQUENCES) else ()
    true_group_rank = next((i + 1 for i, (sid, _) in enumerate(group_classes) if int(sid) == true_class), None)
    true_group_top4 = true_group_rank is not None and true_group_rank <= WIDTH

    free_start = time.perf_counter()
    free_beams = []
    generated_count = legal_count = 0
    for sid, seq_logp in top_group:
        beam = c042._beam_for_sequence(model, feat, stats_t, int(sid), state, seat, device, width=WIDTH)
        for pos_logp, ops, _cells in beam:
            legal = c042._legal_group(state, seat, ops)
            generated_count += 1
            legal_count += int(legal)
            free_beams.append(_candidate_row(int(sid), float(seq_logp),
                float(seq_logp + pos_logp), ops, true_group, legal))
    free_beams.sort(key=lambda r: (-r["joint_score"], tuple(tuple(op) for op in r["ops"])))
    free_legal = [r for r in free_beams if r["native_legal"]]
    free_ms = (time.perf_counter() - free_start) * 1000.0

    cond_start = time.perf_counter()
    true_seq_beam = c042._beam_for_sequence(model, feat, stats_t, true_class, state, seat, device, width=WIDTH)
    true_seq_candidates = []
    for pos_logp, ops, _cells in true_seq_beam:
        true_seq_candidates.append(_candidate_row(true_class, 0.0, float(pos_logp), ops, true_group,
                                                   c042._legal_group(state, seat, ops)))
    cond_legal = [r for r in true_seq_candidates if r["native_legal"]]
    cond_ms = (time.perf_counter() - cond_start) * 1000.0
    gate_group = len(global_seq) > 1
    gate_beam = next((r for r in free_beams if r["sequence_id"] == global_top1), None) if gate_group else None
    row.update({"evaluated": True, "true_sequence": list(true_seq), "true_sequence_id": true_class,
        "global_top4_labels": [{"label": int(sid), "sequence": (list(c042.SEQUENCES[int(sid)])
                                  if int(sid) < len(c042.SEQUENCES) else []),
                                "logp": float(logp[int(sid)])} for sid in top_global],
        "global_top1_label": global_top1, "global_top1_sequence": list(global_seq),
        "global_gate_fires_group": bool(gate_group),
        "global_gate_sequence_exact": bool(gate_group and global_top1 == true_class),
        "target_sequence_in_global_top4_labels": bool(true_class in top_global),
        "global_gate_free_beam_exact": bool(gate_beam and gate_beam["exact_match"]),
        "target_sequence_rank_among_group_classes": true_group_rank,
        "target_sequence_in_group_top4": bool(true_group_top4),
        "free_candidates_generated": generated_count, "free_candidates_native_legal": legal_count,
        "free_candidate_native_legal_rate": legal_count / generated_count if generated_count else None,
        "free_top1_exact": bool(free_legal and free_legal[0]["ops"] == true_group),
        "free_top4_exact": any(r["ops"] == true_group for r in free_legal[:WIDTH]),
        "free_true_group_rank": next((i + 1 for i, r in enumerate(free_legal) if r["ops"] == true_group), None),
        "free_top4": free_legal[:WIDTH], "free_generated_top4_raw": free_beams[:WIDTH],
        "known_true_sequence_candidates_generated": len(true_seq_candidates),
        "known_true_sequence_candidates_legal": len(cond_legal),
        "known_true_sequence_native_legal_rate": len(cond_legal) / len(true_seq_candidates) if true_seq_candidates else None,
        "known_true_sequence_top1_exact": bool(cond_legal and cond_legal[0]["ops"] == true_group),
        "known_true_sequence_top4_exact": any(r["ops"] == true_group for r in cond_legal[:WIDTH]),
        "known_true_sequence_rank": next((i + 1 for i, r in enumerate(cond_legal) if r["ops"] == true_group), None),
        "known_true_sequence_top4": cond_legal[:WIDTH],
        "timing_ms": {"features_and_global_order": prep_ms, "free_beams": free_ms,
                      "known_sequence_beam": cond_ms, "total": prep_ms + free_ms + cond_ms}})
    row["timing_ms"]["end_to_end"] = (time.perf_counter() - root_started) * 1000.0
    return row


def _summary(rows: list[dict]) -> dict:
    total = len(rows)
    supported = [r for r in rows if r["supported_by_c042"]]
    unsupported = [r for r in rows if not r["supported_by_c042"]]
    def metric(key: str, subset: list[dict] = supported):
        return {"n": len(subset), "count": sum(bool(r.get(key)) for r in subset),
                "rate": sum(bool(r.get(key)) for r in subset) / len(subset) if subset else None,
                "full_multiop_denominator": total,
                "full_multiop_rate": sum(bool(r.get(key)) for r in subset) / total if total else None}
    seq_counts = Counter(r["opcode_sequence"] for r in rows)
    unsupported_reasons = Counter(reason for r in unsupported for reason in r["unsupported_reasons"])
    by_sequence = {}
    for seq in sorted(seq_counts):
        subset = [r for r in rows if r["opcode_sequence"] == seq]
        by_sequence[seq] = {"n": len(subset), "supported": sum(r["supported_by_c042"] for r in subset),
            "unsupported": sum(not r["supported_by_c042"] for r in subset),
            **{key: sum(bool(r.get(key)) for r in subset if r["evaluated"]) for key in
               ("global_gate_fires_group", "global_gate_sequence_exact", "global_gate_free_beam_exact",
                "target_sequence_in_global_top4_labels",
                "target_sequence_in_group_top4", "free_top1_exact", "free_top4_exact",
                "known_true_sequence_top1_exact", "known_true_sequence_top4_exact")}}
    legal_candidates = sum(int(r.get("free_candidates_native_legal", 0)) for r in supported)
    generated_candidates = sum(int(r.get("free_candidates_generated", 0)) for r in supported)
    cond_legal = sum(int(r.get("known_true_sequence_candidates_legal", 0)) for r in supported)
    cond_generated = sum(int(r.get("known_true_sequence_candidates_generated", 0)) for r in supported)
    timing = [r["timing_ms"]["total"] for r in supported]
    end_to_end = [r["timing_ms"]["end_to_end"] for r in supported]
    return {"total_executed_multiop_groups": total, "supported_by_c042": len(supported),
        "unsupported_by_c042": len(unsupported), "unsupported_reasons": dict(unsupported_reasons),
        "by_exact_opcode_family": by_sequence,
        "coverage_supported_denominator": {key: metric(key) for key in
            ("global_gate_fires_group", "global_gate_sequence_exact", "global_gate_free_beam_exact",
             "target_sequence_in_global_top4_labels",
             "target_sequence_in_group_top4", "free_top1_exact", "free_top4_exact",
             "known_true_sequence_top1_exact", "known_true_sequence_top4_exact")},
        "free_generated_native_legality": {"legal": legal_candidates, "generated": generated_candidates,
            "rate": legal_candidates / generated_candidates if generated_candidates else None},
        "known_sequence_native_legality": {"legal": cond_legal, "generated": cond_generated,
            "rate": cond_legal / cond_generated if cond_generated else None},
        "timing_ms": {"n": len(timing), "mean": statistics.mean(timing) if timing else None,
            "median": statistics.median(timing) if timing else None,
            "total": sum(timing), "end_to_end_mean": statistics.mean(end_to_end) if end_to_end else None,
            "end_to_end_total": sum(end_to_end)}}


def _load_targets(audit_path: Path) -> list[dict]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    candidate = audit.get("candidate", {})
    native = candidate.get("native_results", {})
    champion_transfer = (audit.get("complete") is True and audit.get("native_results_complete") is True
                        and candidate.get("diagnostics_valid") is True and native.get("opponent") == "champion")
    if not candidate.get("diagnostics_valid") or not native.get("complete"):
        raise RuntimeError("C050 audit must have valid diagnostics and complete native terminal games")
    valid_keys = {(int(r["seed"]), int(r["seat"])) for r in candidate["native_results"]["rows"]}
    logs = {(int(r["seed"]), int(r["seat"])): Path(r["log"])
            for r in candidate["native_results"]["rows"]}
    targets = []
    seen = set()
    for game in candidate["diagnostics"]:
        seed, seat = int(game["seed"]), int(game["seat"])
        if (seed, seat) not in valid_keys:
            raise RuntimeError(f"diagnostic game is missing audited terminal row: seed={seed} P{seat}")
        checks = game["sdk_operation_match"].get("checks", [])
        steps = {int(s["round"]): s for s in game["oracle"].get("details", [])}
        for check in checks:
            if not check.get("new_hit") or len(check.get("proposal", [])) <= 1:
                continue
            rnd = int(check["round"])
            key = (seed, seat, rnd)
            if key in seen:
                raise RuntimeError(f"duplicate audited new+hit group {key}")
            seen.add(key)
            step = steps.get(rnd)
            if not step or step.get("new") != 1 or step.get("hit") != 1:
                raise RuntimeError(f"audit step flags disagree with SDK new+hit row {key}")
            proposal = [[int(x) for x in op] for op in check["proposal"]]
            if proposal != check.get("sdk_action") or proposal != check.get("chosen"):
                raise RuntimeError(f"new+hit proposal does not exactly match SDK operation triples {key}")
            targets.append({"seed": seed, "seat": seat, "round": rnd,
                "opponent": candidate["native_results"]["opponent"], "proposal": proposal,
                "sdk_action": check["sdk_action"], "game_log": str(logs[(seed, seat)])})
    if champion_transfer:
        expected_seeds = list(range(8750700, 8750708))
        if len(native["rows"]) != 16 or sorted({int(r["seed"]) for r in native["rows"]}) != expected_seeds:
            raise RuntimeError("champion transfer source must contain seeds 8750700-8750707 and 16 native games")
    elif len(native["rows"]) != 6 or sorted(
            {int(r["seed"]) for r in native["rows"]}) != [8750500, 8750501, 8750502]:
        raise RuntimeError("source must be the audited first six C050 games at seeds 8750500-8750502")
    if not targets:
        raise RuntimeError("no audited new+hit multi-operation C050 groups found")
    expected_count = 266 if champion_transfer else 71
    if len(targets) != expected_count:
        label = "champion transfer" if champion_transfer else "first-six"
        raise RuntimeError(f"{label} audit expected {expected_count} executed multi-operation new+hit groups; got {len(targets)}")
    return targets


def run(audit_path: Path, checkpoint: Path, out_path: Path, *, limit: int | None = None) -> dict:
    run_started = time.perf_counter()
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "AZAI_FEAT_FIREABLE": "0"})
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42042)
    device = torch.device("cpu")
    model = c042.ExpertTowerGroups().to(device).eval()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    if int(ckpt.get("epoch", -1)) != 8:
        raise RuntimeError(f"expected frozen C042 epoch 8, got {ckpt.get('epoch')!r}")
    model.load_state_dict(ckpt["state_dict"])
    targets = _load_targets(audit_path)
    selected = targets if limit is None else targets[:limit]
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    rows = []
    for i, target in enumerate(selected, 1):
        row = _evaluate_root(model, device, target)
        rows.append(row)
        print(f"[coverage] {i}/{len(selected)} seed={row['seed']} P{row['seat']} r{row['round']} "
              f"seq={row['opcode_sequence']} supported={row['supported_by_c042']} "
              f"free_top4={row.get('free_top4_exact')} known_top4={row.get('known_true_sequence_top4_exact')}", flush=True)
    supported = [r for r in rows if r["supported_by_c042"]]
    all_groups_summary = _summary(rows)
    summary = {"source_audit": str(audit_path), "source_audit_complete": True,
        "c042_checkpoint": str(checkpoint), "c042_checkpoint_sha256": _sha256(checkpoint),
        "c042_checkpoint_epoch": int(ckpt["epoch"]), "device": "cpu", "torch_threads": 1,
        "beam_width": WIDTH, "c042_scope": "up to 3 BUILD/DOWNGRADE/QUICK operations; QUICK upgrade only",
        "feature_input_convention": "C042 FeatureExtractor; root board/stats cast to float16 then promoted by frozen evaluator; uint8 native root mask",
        "denominator_note": "unsupported multi-operation groups remain misses in full denominator; supported-denominator rates shown separately",
        "groups_evaluated": len(rows), "groups_supported": len(supported),
        "summary": all_groups_summary,
        "elapsed_s": time.perf_counter() - run_started,
        "by_opponent": {opp: _summary([r for r in rows if r["opponent"] == opp])
                        for opp in sorted({r["opponent"] for r in rows})},
        "roots": rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"groups_evaluated": len(rows), "groups_supported": len(supported),
        "total": all_groups_summary, "by_opponent": summary["by_opponent"], "output": str(out_path)},
        ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT,
        help="first-six C050 full-record diagnostic audit JSON")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="evaluate first N audited groups (smoke)")
    args = parser.parse_args()
    audit_path, checkpoint, out_path = _resolve_path(args.audit), _resolve_path(args.checkpoint), _resolve_path(args.out)
    run(audit_path, checkpoint, out_path, limit=args.limit)
    return 0


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
