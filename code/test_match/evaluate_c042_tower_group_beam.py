"""Offline native-prefix beam evaluation for the frozen C042 tower-group model."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "AZAI_FEAT_FIREABLE": "0",
                   "AZAI_S1HP_H": "32", "AZAI_S1HP_TOPK": "0", "AZAI_S1HP_LEAF_SOURCE": "hp",
                   "AZAI_S1HP_TIEBREAK": "x"})
for p in (ROOT, ROOT / "code", ROOT / "Ant-Game", ROOT / "code" / "test_match"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402
from my_ai.az_intent.expert_tower_groups import CELLS, SEQUENCES, OTHER, ExpertTowerGroups  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402
import collect_expert_tower_groups as collector  # noqa: E402
from SDK.utils.features import FeatureExtractor  # noqa: E402

OP_BY_CHANNEL = {0: collector.BUILD, 1: collector.DOWNGRADE, 2: collector.QUICK}
CHANNEL_BY_OP = {v: k for k, v in OP_BY_CHANNEL.items()}
WIDTH = 4
S1HP_H = 32


def _source_key(path: str) -> str:
    return str(path).replace("\\", "/").lower()


def _load_locked(dataset: Path, smoke: bool):
    if smoke:
        dataset = ROOT / "training_history/c042_expert_tower_groups_20261210/smoke"
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    games = [g for g in c032._games()]
    game_by_path = {_source_key(g["source_path"]): g for g in games}
    jobs = []
    for entry in manifest["games"]:
        if not smoke and entry["split"] != "locked_test":
            continue
        game = game_by_path.get(_source_key(entry["source"]))
        if game is None:
            raise RuntimeError(f"source game absent from canonical archive: {entry['source']}")
        with np.load(dataset / entry["shard"]) as z:
            lengths = np.diff(z["op_offsets"])
            channels = z["channels"].astype(np.int64)
            groups = np.where(lengths > 1)[0]
            groups = [int(i) for i in groups if np.all(channels[i, :lengths[i]] >= 0)]
            if groups:
                jobs.append((entry, game, groups, z["board"].copy(), z["stats"].copy(),
                             z["legal_mask"].copy(), channels.copy(), z["xy"].copy(),
                             z["raw_ops"].copy(), z["op_offsets"].copy()))
    return manifest, jobs


def _group_class(channels: np.ndarray) -> int:
    seq = tuple(int(x) for x in channels)
    try:
        return SEQUENCES.index(seq)
    except ValueError as exc:
        raise RuntimeError(f"unsupported sequence {seq}") from exc


def _actual_group(raw_ops: np.ndarray, channels: np.ndarray, xy: np.ndarray,
                  state, player: int) -> list[list[int]]:
    ops = []
    for channel, (x, y) in zip(channels, xy):
        kind = OP_BY_CHANNEL[int(channel)]
        x, y = int(x), int(y)
        if kind == collector.BUILD:
            op = [kind, x, y]
        else:
            probe = state.clone()
            if ops:
                _, accepted = probe._g.apply_operation_list(int(player), ops)
                if int(accepted) != len(ops):
                    raise RuntimeError(f"archived prefix rejected while reconstructing group: {ops}")
            found = [int(t.tower_id) for t in probe.towers_of(player)
                     if int(t.x) == x and int(t.y) == y]
            if len(found) != 1:
                raise RuntimeError(f"tower position not unique at {(x, y)}")
            op = [kind, found[0], -1 if kind == collector.DOWNGRADE else collector.QUICK_TYPE]
        if not bool(state._g.can_apply_cold(int(player), op, ops)):
            raise RuntimeError(f"archive label step illegal under native ordered prefix: {ops} + {op}")
        ops.append(op)
    # Ensure derived operation IDs agree with the archived action block.
    if not ops or len(ops) != len(channels):
        raise RuntimeError("failed to reconstruct target operation group")
    return ops


def _operation_position(state, player: int, op: list[int]) -> tuple[int, int]:
    if op[0] == collector.BUILD:
        return int(op[1]), int(op[2])
    tower = next((t for t in state.towers_of(player) if int(t.tower_id) == int(op[1])), None)
    if tower is None:
        raise RuntimeError(f"operation references missing tower {op}")
    return int(tower.x), int(tower.y)


def _legal_group(state, player: int, ops: list[list[int]]) -> bool:
    prefix = []
    for op in ops:
        if not bool(state._g.can_apply_cold(int(player), op, prefix)):
            return False
        prefix.append(op)
    clone = state.clone()
    _, accepted = clone._g.apply_operation_list(int(player), ops)
    return int(accepted) == len(ops)


def _predict_sequences(model, board, stats, root_mask, device):
    with torch.no_grad():
        b = torch.as_tensor(board[None], device=device, dtype=torch.float32)
        s = torch.as_tensor(stats[None], device=device, dtype=torch.float32)
        m = torch.as_tensor(root_mask[None], device=device, dtype=torch.bool)
        feat, logits = model.encode(b, s, m)
    logp = torch.log_softmax(logits[0].float(), dim=0).cpu().numpy()
    legal = [(i, float(logp[i])) for i, seq in enumerate(SEQUENCES) if len(seq) >= 2 and np.isfinite(logp[i])]
    legal.sort(key=lambda x: (-x[1], x[0]))
    all_rank = np.argsort(-np.nan_to_num(logp, nan=-np.inf), kind="stable")
    return feat, s, logp, legal, [int(x) for x in all_rank[:WIDTH]]


def _position_log_probs(model, feat, stats_t, sequence_id: int, prefix_ops: list[list[int]],
                         state, player: int, channel: int, device):
    candidates = [(c, x, y, op) for c, x, y, op in collector.prefix_candidates(state, player, prefix_ops)
                  if int(c) == int(channel)]
    if not candidates:
        return []
    coords = [_operation_position(state, player, op) for _, _, _, op in candidates]
    prefix_xy = [_operation_position(state, player, op) for op in prefix_ops]
    prefix_ids = [x * 19 + y for x, y in prefix_xy] + [CELLS] * (2 - len(prefix_xy))
    pref = torch.as_tensor([prefix_ids], device=device, dtype=torch.long)
    seq = torch.as_tensor([sequence_id], device=device, dtype=torch.long)
    with torch.no_grad():
        logits = model.position_logits(feat, stats_t, seq, pref, len(prefix_ops))[0, channel].flatten()
    ids = torch.as_tensor([x * 19 + y for x, y in coords], device=device, dtype=torch.long)
    scores = logits[ids].float()
    probs = torch.log_softmax(scores, dim=0).cpu().numpy()
    return [(float(lp), list(op), (int(c), int(x), int(y)))
            for lp, (c, x, y, op) in zip(probs, candidates)]


def _beam_for_sequence(model, feat, stats_t, seq_id, state, player, device, width=WIDTH):
    seq = SEQUENCES[int(seq_id)]
    beam = [(0.0, [], [])]
    for step, channel in enumerate(seq):
        expanded = []
        for score, ops, cells in beam:
            for logp, op, cell in _position_log_probs(model, feat, stats_t, seq_id, ops,
                                                       state, player, channel, device):
                new_ops = ops + [op]
                expanded.append((score + logp, new_ops, cells + [cell]))
        expanded.sort(key=lambda x: (-x[0], tuple(tuple(op) for op in x[1])))
        beam = expanded[:width]
        if not beam:
            break
    return beam


def _s1hp_oracle_sequence(state, player: int, sequence: tuple[int, ...]):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.light_s1hp import score_cells_s1hp, make_build_op

    prefix = []
    chosen = []
    timings = []
    for channel in sequence:
        before = state.clone()
        if prefix:
            _, accepted = before._g.apply_operation_list(int(player), prefix)
            if int(accepted) != len(prefix):
                raise RuntimeError(f"S1HP prefix rejected: {prefix}")
        candidates = [(c, x, y, op) for c, x, y, op in collector.prefix_candidates(state, player, prefix)
                      if int(c) == int(channel)]
        if not candidates:
            return None, timings
        cells = np.zeros((19, 19), dtype=bool)
        for _, x, y, _ in candidates:
            cells[x, y] = True
        tower_by_xy = {(int(t.x), int(t.y)): int(t.tower_id) for t in before.towers_of(player)}
        if channel == 0:
            make_op = make_build_op
        elif channel == 1:
            make_op = lambda x, y: Operation(OperationType.DOWNGRADE_TOWER, tower_by_xy[(int(x), int(y))], -1)
        else:
            make_op = lambda x, y: Operation(OperationType.UPGRADE_TOWER, tower_by_xy[(int(x), int(y))], collector.QUICK_TYPE)
        t0 = time.perf_counter()
        scores = score_cells_s1hp(before, player, cells, horizon=S1HP_H, topk=0,
                                  make_op=make_op, prescreen=False)
        timings.append((time.perf_counter() - t0) * 1000.0)
        if not scores:
            return None, timings
        coord = min(scores, key=lambda xy: (-scores[xy], xy[0], xy[1]))
        op = next(op for _, x, y, op in candidates if (int(x), int(y)) == coord)
        prefix.append(op)
        chosen.append(op)
    return (chosen if _legal_group(state, player, chosen) else None), timings


def _root_rows(jobs, model, device, limit: int | None, include_s1hp: bool):
    feat_extractor = FeatureExtractor(max_actions=96)
    zeros = np.zeros(96, dtype=np.int8)
    results = []
    records = []
    total_states = 0
    start = time.perf_counter()
    for entry, game, rounds, board, stats, masks, chans, xy, raw_ops, offsets in jobs:
        wanted = set(rounds)
        states = {}
        for rnd, player, state in c027.replay_decisions(Path(game["path"]), int(game["seed"]), wanted):
            if int(player) == int(entry["player"]) and int(rnd) in wanted:
                states[int(rnd)] = state
        missing = wanted - states.keys()
        if missing:
            raise RuntimeError(f"missing SDK replay roots {entry['shard']}: {sorted(missing)}")
        context = collector._decision_context(int(entry["player"]))
        for rnd in rounds:
            if limit is not None and len(records) >= limit:
                break
            state = states[rnd]
            player = int(entry["player"])
            left, right = int(offsets[rnd]), int(offsets[rnd + 1])
            true_ops = raw_ops[left:right].astype(int).tolist()
            true_ch = chans[rnd, :len(true_ops)]
            true_xy = xy[rnd, :len(true_ops)]
            true_seq = tuple(int(x) for x in true_ch)
            if len(true_ops) <= 1 or any(x < 0 for x in true_seq):
                continue
            true_group = _actual_group(true_ops, true_ch, true_xy, state, player)
            if true_group != [[int(v) for v in op] for op in true_ops]:
                raise RuntimeError(f"archive tower-id mismatch {entry['shard']} round {rnd}: {true_group} != {true_ops}")
            if not _legal_group(state, player, true_group):
                raise RuntimeError(f"teacher group fails exact cold/whole-list legal check: {entry['shard']} r{rnd}")

            # Re-encode root with the exact collector feature path; compare to stored half precision shard.
            encoded = feat_extractor.encode_observation(state, player, zeros, context=context)
            if not np.array_equal(np.asarray(encoded["board"], dtype=np.float16), board[rnd]) or \
                    not np.array_equal(np.asarray(encoded["stats"], dtype=np.float16), stats[rnd]):
                raise RuntimeError(f"replayed features differ from frozen shard: {entry['shard']} r{rnd}")
            root_mask = masks[rnd, 0]
            feat, statst, logp, all_group_classes, top_all = _predict_sequences(
                model, board[rnd], stats[rnd], root_mask, device)
            top_group_classes = all_group_classes[:WIDTH]
            global_top = int(top_all[0])
            global_seq = SEQUENCES[global_top] if global_top < len(SEQUENCES) else ()
            gate_group = len(global_seq) > 1
            true_class = _group_class(true_ch)
            true_class_in_top4 = true_class in top_all
            true_class_group_rank = next((i + 1 for i, (seq_id, _) in enumerate(all_group_classes)
                                          if seq_id == true_class), None)

            oracle_model_t0 = time.perf_counter()
            oracle_model_beam = _beam_for_sequence(model, feat, statst, true_class, state, player, device)
            oracle_model_legal = [r for r in oracle_model_beam
                                  if _legal_group(state, player, r[1])]
            oracle_model_top4 = oracle_model_legal[:4]
            oracle_model_ms = (time.perf_counter() - oracle_model_t0) * 1000.0

            beam_groups = []
            model_start = time.perf_counter()
            for seq_id, seq_logp in top_group_classes:
                beam = _beam_for_sequence(model, feat, statst, seq_id, state, player, device)
                for pos_logp, ops, cells in beam:
                    legal = _legal_group(state, player, ops)
                    beam_groups.append({"score": float(seq_logp + pos_logp), "ops": ops,
                                        "sequence_id": int(seq_id), "cells": cells, "legal": legal})
            beam_groups.sort(key=lambda z: (-z["score"], tuple(tuple(op) for op in z["ops"])))
            legal_beam = [r for r in beam_groups if r["legal"]]
            model_ms = (time.perf_counter() - model_start) * 1000.0
            top4_groups = legal_beam[:4]
            predicted_sequence = global_seq if gate_group else ()
            gate_beam = next((r for r in beam_groups if r["sequence_id"] == global_top), None) if gate_group else None
            gate_exact = bool(gate_beam and gate_beam["ops"] == true_group)
            rank_of_true = next((i + 1 for i, r in enumerate(legal_beam) if r["ops"] == true_group), None)

            fixed_order = []
            prefix = []
            for channel in true_seq:
                options = [(c, x, y, op) for c, x, y, op in collector.prefix_candidates(state, player, prefix)
                           if int(c) == int(channel)]
                if not options:
                    break
                # Fixed common motif baseline: first legal action in generator order.
                op = options[0][3]
                prefix = prefix + [op]
                fixed_order.append(op)
            fixed_exact = fixed_order == true_group and _legal_group(state, player, fixed_order)

            s1hp_group, s1hp_steps_ms = (None, [])
            if include_s1hp:
                s1hp_group, s1hp_steps_ms = _s1hp_oracle_sequence(state, player, true_seq)
            record = {"opponent": str(entry["opponent"]), "seed": int(entry["seed"]),
                      "shard": str(entry["shard"]), "round": int(rnd), "true_group": true_group,
                      "true_sequence": list(true_seq), "true_sequence_id": int(true_class),
                      "true_sequence_in_order_top4": bool(true_class_in_top4),
                      "true_sequence_rank_group_classes": true_class_group_rank,
                      "true_sequence_in_top4_group_classes": bool(true_class_group_rank is not None and true_class_group_rank <= WIDTH),
                      "unconditional_top1_label": int(global_top), "unconditional_top1_is_group": bool(gate_group),
                      "unconditional_top1_group_matches": bool(gate_group and global_top == true_class),
                      "unconditional_gate_group_exact": gate_exact,
                      "self_beam_candidates": legal_beam, "self_beam_generated_n": len(beam_groups),
                      "self_beam_top1_exact": bool(legal_beam and legal_beam[0]["ops"] == true_group),
                      "self_beam_top4_exact": any(r["ops"] == true_group for r in top4_groups),
                      "self_beam_true_rank": rank_of_true,
                      "self_beam_true_sequence_coverage": bool(true_class_group_rank is not None and true_class_group_rank <= WIDTH),
                      "self_beam_legal_n": sum(bool(r["legal"]) for r in beam_groups),
                      "self_beam_n": len(beam_groups), "model_beam_ms": model_ms,
                      "oracle_order_model_top1_exact": bool(oracle_model_legal and oracle_model_legal[0][1] == true_group),
                      "oracle_order_model_top4_exact": any(r[1] == true_group for r in oracle_model_top4),
                      "oracle_order_model_legal_n": len(oracle_model_legal),
                      "oracle_order_model_generated_n": len(oracle_model_beam),
                      "oracle_order_model_ms": oracle_model_ms,
                      "fixed_true_order_first_legal_exact": bool(fixed_exact),
                      "s1hp_oracle_order_group": s1hp_group,
                      "s1hp_oracle_order_exact": s1hp_group == true_group if include_s1hp else None,
                      "s1hp_ms_by_step": s1hp_steps_ms}
            records.append(record)
            total_states += 1
            if total_states % 25 == 0 or total_states == 1:
                print(f"[eval] roots={total_states} opp={entry['opponent']} elapsed={time.perf_counter()-start:.1f}s",
                      flush=True)
        if limit is not None and len(records) >= limit:
            break
    return records


def _summarize(records):
    out = {"n": len(records)}
    if not records:
        return out
    for key in ("unconditional_top1_is_group", "unconditional_top1_group_matches",
                "unconditional_gate_group_exact", "true_sequence_in_order_top4",
                "true_sequence_in_top4_group_classes", "self_beam_true_sequence_coverage",
                "self_beam_top1_exact", "self_beam_top4_exact", "fixed_true_order_first_legal_exact",
                "s1hp_oracle_order_exact", "oracle_order_model_top1_exact",
                "oracle_order_model_top4_exact"):
        vals = [r[key] for r in records if r[key] is not None]
        out[key] = {"n": len(vals), "count": int(sum(vals)), "rate": float(np.mean(vals)) if vals else None}
    beam_n = sum(int(r["self_beam_n"]) for r in records)
    beam_legal = sum(int(r["self_beam_legal_n"]) for r in records)
    out["generated_group_legal_rate"] = {"legal": beam_legal, "total": beam_n,
                                         "rate": beam_legal / beam_n if beam_n else None}
    out["mean_beam_candidates"] = float(np.mean([r["self_beam_n"] for r in records]))
    out["mean_beam_generated"] = float(np.mean([r["self_beam_generated_n"] for r in records]))
    oracle_n = sum(int(r["oracle_order_model_generated_n"]) for r in records)
    oracle_legal = sum(int(r["oracle_order_model_legal_n"]) for r in records)
    out["oracle_order_model_legal_rate"] = {"legal": oracle_legal, "total": oracle_n,
                                            "rate": oracle_legal / oracle_n if oracle_n else None}
    out["mean_oracle_order_model_ms"] = float(np.mean([r["oracle_order_model_ms"] for r in records]))
    out["mean_model_beam_ms"] = float(np.mean([r["model_beam_ms"] for r in records]))
    s1hp_times = [x for r in records for x in r["s1hp_ms_by_step"]]
    out["s1hp_calls"] = len(s1hp_times)
    out["mean_s1hp_ms_per_step"] = float(np.mean(s1hp_times)) if s1hp_times else None
    out["sequence_counts"] = {str(k): sum(tuple(r["true_sequence"]) == k for r in records)
                              for k in sorted({tuple(r["true_sequence"]) for r in records})}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "training_history/c042_expert_tower_groups_20261210/formal")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="cap positive roots, in manifest order")
    parser.add_argument("--no-s1hp", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42042)
    device = torch.device(args.device)
    model = ExpertTowerGroups().to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    manifest, jobs = _load_locked(args.dataset, args.smoke)
    if args.smoke:
        # The smoke run uses its one-game smoke checkpoint and matching shard by design.
        _, jobs = _load_locked(args.dataset, smoke=True)
    t0 = time.perf_counter()
    records = _root_rows(jobs, model, device, limit=(1 if args.smoke else args.limit),
                         include_s1hp=not args.no_s1hp)
    elapsed = time.perf_counter() - t0
    out = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": ckpt.get("epoch"),
           "dataset_manifest": str((ROOT / "training_history/c042_expert_tower_groups_20261210/smoke"
                                     if args.smoke else args.dataset) / "manifest.json"),
           "manifest_engine_sha256": manifest.get("engine_sha256"),
           "manifest_collector_sha256": manifest.get("collector_sha256"),
           "beam_width": WIDTH, "position_sequence_classes": "best 4 group-order classes, then width-4 prefix beam per class; global class gate reported separately",
           "model_position_score": "legal-position log-softmax accumulated with order log-probability",
           "s1hp": {"enabled": not args.no_s1hp, "horizon": S1HP_H, "leaf": "HP", "topk": 0,
                    "sequence": "oracle true ordered channel sequence; greedy positions, each prefix applied to clone"},
           "n_roots": len(records), "elapsed_s": elapsed,
           "summary_by_opponent": {opp: _summarize([r for r in records if r["opponent"] == opp])
                                   for opp in sorted({r["opponent"] for r in records})},
           "summary_all": _summarize(records), "records": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
