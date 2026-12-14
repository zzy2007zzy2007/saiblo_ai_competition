#!/usr/bin/env python3
"""Collect M52 PPO-critic scores along exact flat-rollout prefix trees.

Decision points are selected from the archived 120-point C002 M52 replay sample.
The observer is opt-in on FlatRolloutGreedy and exposes the already-built tree;
this module does not change rollout generation or RNG ordering.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "code", ROOT / "code" / "test_match",
           ROOT / "code" / "cpp_engine", ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from probe_m52_flat_top1_stability import (  # noqa: E402
    LOG_DIR, ROOT as _ROOT, _parse_log,
)
from replay_adaptive_decisions import replay_decisions  # noqa: E402

SOURCE = ROOT / "training_history" / "m52_flat_top1_stability_n512_20261208" / "raw.jsonl"
OUT_DIR = ROOT / "training_history" / "m52_critic_depthwise_20261208"
FAMILY_CLS = {"BUILD": 0, "LIGHTNING": 17, "DOWNGRADE": 16}
FAMILY_OP = {"BUILD": 11, "LIGHTNING": 21, "DOWNGRADE": 13}


def read_source_rows() -> list[dict]:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 120:
        raise RuntimeError(f"expected 120 source decisions, got {len(rows)}: {SOURCE}")
    return rows


def choose_targets(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """Round-robin across games for each declared menu family."""
    chosen = []
    for family in ("BUILD", "LIGHTNING", "DOWNGRADE"):
        by_game: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if family in row.get("candidate_families", ()):
                by_game[str(row["game_log"])].append(row)
        rng = random.Random(seed + FAMILY_CLS[family])
        for seq in by_game.values():
            rng.shuffle(seq)
        keys = sorted(by_game)
        selected = []
        while len(selected) < per_class:
            progressed = False
            for key in keys:
                if by_game[key]:
                    selected.append(by_game[key].pop(0))
                    progressed = True
                    if len(selected) >= per_class:
                        break
            if not progressed:
                break
        if len(selected) < per_class:
            raise RuntimeError(f"not enough {family} points in source: {len(selected)} < {per_class}")
        for row in selected:
            chosen.append({**row, "declared_family": family})
    return chosen


def make_legal_downgrade_positions(state, player: int, menu) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """All actual legal tower downgrades: catalog order first, then tower_id."""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.ppo_v3_pos import _op_to_pos

    legal = []
    for tower in sorted(state.towers_of(int(player)), key=lambda t: int(t.tower_id)):
        op = Operation(OperationType.DOWNGRADE_TOWER, int(tower.tower_id))
        if state.can_apply_operation(int(player), op):
            legal.append(_op_to_pos(op))
    legal_set = set(legal)
    catalog = [tuple(map(int, p)) for p in menu._catalog_positions(state, int(player), 16)]
    ordered = [p for p in catalog if p in legal_set]
    seen = set(ordered)
    ordered.extend(p for p in legal if p not in seen)
    return ordered, catalog


def point_positions(searcher, state, player: int, family: str) -> tuple[list[tuple[int, int, int]], int, dict]:
    from my_ai.az_intent import ppo_v3_pos as P

    menu = getattr(searcher, "candidate_fn", None)
    if menu is None or not hasattr(menu, "positions"):
        raise RuntimeError("M52 searcher has no PpoMenu candidate_fn")
    probs = menu.class_probs(state, int(player))
    if not probs:
        raise RuntimeError("PpoMenu returned no usable classes")
    declared_cls = max(probs, key=probs.get)
    expected = FAMILY_CLS[family]
    if int(declared_cls) != expected:
        raise RuntimeError(f"source says {family} but replay top class is {declared_cls}")
    if family == "DOWNGRADE":
        positions, catalog = make_legal_downgrade_positions(state, player, menu)
        source_name = "all_can_apply_legal_towers; catalog order then tower_id"
    else:
        positions = [tuple(map(int, x)) for x in menu.positions(state, int(player), expected)]
        catalog = []
        source_name = ("PpoMenu S1HP all-legal rank" if family == "BUILD"
                       else "PpoMenu density-top24 then H32 S1HP rerank")
    if not positions:
        raise RuntimeError(f"empty {family} position menu at r{state.round_index} p{player}")
    if family != "DOWNGRADE" and len(positions) > 16:
        raise RuntimeError(f"{family} returned {len(positions)} positions; expected top16")
    for pos in positions:
        op = P._pos_to_operation(pos)
        if op is None or not state.can_apply_operation(int(player), op):
            raise RuntimeError(f"candidate failed legality at root: {pos}")
    return positions, int(declared_cls), {"candidate_source": source_name,
        "catalog_positions": [list(x) for x in catalog], "all_legal_count": len(positions)}


def configure_gpu(critic, use_gpu: bool) -> str:
    import torch

    if not use_gpu or not torch.cuda.is_available():
        critic.batch_size = 512
        return "cpu"
    policy = critic.policy
    original_forward_value = policy.forward_value
    device = torch.device("cuda:0")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    policy.to(device).eval()
    # CriticLeaf.values remains the canonical caller; this adapter only moves
    # its already-batched CPU feature tensors to the selected device.
    policy.forward_value = lambda obs: original_forward_value(
        {key: value.to(device) for key, value in obs.items()})
    critic.batch_size = 512
    return str(device)


def score_candidate_tree(searcher, state, player: int, pos: tuple[int, int, int] | None,
                         candidate_index: int, decision_idx: int, horizon: int,
                         n_samples: int) -> dict:
    """Run M52's exact tree sampler, score all unique nodes by actual depth."""
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType
    from my_ai.az_intent.critic_leaf import hp_diff

    root_round = int(state.round_index)
    hp_now = hp_diff(state, int(player))
    searcher._critic_root_round = root_round
    searcher._critic_hp_now = hp_now
    child = state.clone()
    if pos is not None:
        op = Operation(OperationType(int(pos[0])), int(pos[1]), int(pos[2]))
        child.apply_operation_list(int(player), [op])
    if int(player) == 1:
        child.advance_round()

    # Match FlatRolloutGreedy._expand's per-candidate/per-sample RNG stream.
    base = ((int(searcher.rollout_seed) * 1000003 + int(decision_idx)) * 100003
            + int(candidate_index) * 101)
    rngs = [np.random.default_rng(base + k) for k in range(int(n_samples))]
    if searcher._rng_on:
        rngs = [(rng, np.random.default_rng(base + 500003 + k))
                for k, rng in enumerate(rngs)]

    captured: dict = {}
    def observer(states, node_depths, paths):
        by_depth: list[list[int]] = [[] for _ in range(horizon + 1)]
        for node_id, depth in node_depths.items():
            if int(depth) <= horizon:
                by_depth[int(depth)].append(int(node_id))
        node_values: dict[int, float] = {}
        depth_counts = []
        depth_offsets = []
        for depth, ids in enumerate(by_depth):
            ids.sort()
            depth_counts.append(len(ids))
            if not ids:
                depth_offsets.append(-1)
                continue
            nodes = [states[node_id] for node_id in ids]
            offsets = {int(node.round_index) - root_round for node in nodes}
            if len(offsets) != 1:
                raise RuntimeError(f"depth {depth} has inconsistent round offsets: {offsets}")
            depth_offsets.append(offsets.pop())
            values = searcher._leaf_values(nodes, int(player))
            node_values.update({node_id: float(value) for node_id, value in zip(ids, values)})
        scores = np.zeros((int(n_samples), horizon + 1), dtype=np.float32)
        valid = np.zeros((int(n_samples), horizon + 1), dtype=np.bool_)
        actual_depth = np.zeros(int(n_samples), dtype=np.int16)
        actual_round_offset = np.zeros(int(n_samples), dtype=np.int16)
        terminal_at_end = np.zeros(int(n_samples), dtype=np.bool_)
        if len(paths) != int(n_samples):
            raise RuntimeError(f"tree paths {len(paths)} != requested samples {n_samples}")
        for i, path in enumerate(paths):
            if not path:
                raise RuntimeError(f"empty path sample {i}")
            actual = len(path) - 1
            if actual > horizon:
                raise RuntimeError(f"actual depth {actual} > horizon {horizon}")
            actual_depth[i] = actual
            end_state = states[int(path[-1])]
            actual_round_offset[i] = int(end_state.round_index) - root_round
            terminal_at_end[i] = bool(end_state.terminal)
            for depth in range(horizon + 1):
                node_id = int(path[min(depth, actual)])
                scores[i, depth] = node_values[node_id]
                valid[i, depth] = depth <= actual
        captured.update(scores=scores, valid=valid, actual_depth=actual_depth,
                        actual_round_offset=actual_round_offset,
                        terminal_at_end=terminal_at_end,
                        node_counts=np.asarray(depth_counts, dtype=np.int16),
                        depth_round_offset=np.asarray(depth_offsets, dtype=np.int16),
                        n_unique_nodes=len(states),
                        tree_depths=np.asarray([node_depths[k] for k in sorted(node_depths)], dtype=np.int16))

    prior = getattr(searcher, "_depthwise_observer", None)
    searcher._depthwise_observer = observer
    t0 = time.perf_counter()
    try:
        searcher._tree_rollout_value(child, int(player), rngs)
    finally:
        if prior is None:
            delattr(searcher, "_depthwise_observer")
        else:
            searcher._depthwise_observer = prior
    captured["wall_s"] = time.perf_counter() - t0
    captured["root_round"] = root_round
    captured["root_hp_diff"] = hp_now
    captured["decision_idx"] = int(decision_idx)
    return captured


def _prepare_engine():
    # Importing the wrapper pins the same checkpoints and M52 mechanism as the
    # completed comparison; then explicitly widen only the sampled position menu.
    import az_bridge_ai_m52_criticleaf as wrapper
    os.environ.update({
        "AZAI_FLAT_ROLLOUTS": "512", "AZAI_FLAT_ROUNDS": "524288",
        "AZAI_FLAT_HORIZON": "32", "AZAI_FLAT_BATCH": "512",
        "AZAI_FLAT_SHARE_PREFIX": "1", "AZAI_FLAT_ROLLOUT_MODE": "random",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_FLAT_SEED": "53",
        "AZAI_POSPIN_PPO_KPOS": "16", "AZAI_S1HP_H": "32",
        "AZAI_PPO_V3_S1HP_H": "32", "AZAI_TRACE": "0", "AZAI_VERIFY": "0",
    })
    return wrapper.az_bridge_ai


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "collect"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--target-file", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.samples != 512 or args.horizon != 32:
        raise SystemExit("registered run requires exactly 512 samples and H=32")
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = read_source_rows()
    selected = (json.loads(args.target_file.read_text(encoding="utf-8"))
                if args.target_file else
                choose_targets(rows, 1 if args.phase == "smoke" else args.per_class, args.seed))
    if args.phase == "smoke":
        selected.sort(key=lambda r: (r["declared_family"], r["game_log"], r["round"]))
    # Reuse exact seed/seat/log source and C++ SDK decision replay.
    games_by_name = {}
    for row in selected:
        path = LOG_DIR / row["game_log"]
        if path.name not in games_by_name:
            games_by_name[path.name] = _parse_log(path)
    by_game: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_game[row["game_log"]].append(row)

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "collect" and args.workers > 1 and args.target_file is None:
        started = time.perf_counter()
        n_workers = min(int(args.workers), len(selected))
        shard_rows = [selected[i::n_workers] for i in range(n_workers)]
        processes, handles, shard_dirs = [], [], []
        for shard, shard_selected in enumerate(shard_rows):
            part_dir = out_dir / f"part_{shard:02d}"
            part_dir.mkdir(parents=True, exist_ok=True)
            shard_dirs.append(part_dir)
            target_path = part_dir / "targets.json"
            target_path.write_text(json.dumps(shard_selected, ensure_ascii=False), encoding="utf-8")
            handle = (part_dir / "worker.log").open("w", encoding="utf-8")
            handles.append(handle)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "collect",
                   "--target-file", str(target_path), "--out-dir", str(part_dir),
                   "--samples", str(args.samples), "--horizon", str(args.horizon),
                   "--seed", str(args.seed), "--per-class", str(args.per_class), "--cpu"]
            processes.append(subprocess.Popen(cmd, cwd=str(ROOT), stdout=handle,
                                              stderr=subprocess.STDOUT, env=os.environ.copy()))
        last_seen = [0] * n_workers
        while any(proc.poll() is None for proc in processes):
            for i, part_dir in enumerate(shard_dirs):
                try:
                    lines = (part_dir / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    lines = []
                if len(lines) > last_seen[i]:
                    fresh = lines[last_seen[i]:]
                    last_seen[i] = len(lines)
                    for line in fresh:
                        if line.startswith("[collect]") or "[depthwise] output=" in line:
                            print(f"[worker{i}] {line}", flush=True)
            time.sleep(2)
        for handle in handles:
            handle.close()
        failures = [(i, proc.returncode) for i, proc in enumerate(processes) if proc.returncode]
        if failures:
            for i, rc in failures:
                print(f"[worker{i}] exit={rc}", flush=True)
                print((shard_dirs[i] / "worker.log").read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
            raise RuntimeError(f"depthwise worker failures: {failures}")
        merged_points, merged_nodes, merged_candidates, merged_wall = [], 0, 0, 0.0
        for i, part_dir in enumerate(shard_dirs):
            part_meta = json.loads((part_dir / "metadata.json").read_text(encoding="utf-8"))
            for point in part_meta["points"]:
                point["npz"] = f"part_{i:02d}/{point['npz']}"
                merged_points.append(point)
            merged_nodes += int(part_meta["n_unique_tree_nodes_scored"])
            merged_candidates += int(part_meta["n_candidates_completed"])
            merged_wall += float(part_meta["wall_s"])
        merged_points.sort(key=lambda p: (p["declared_family"], p["source_game"], p["round"]))
        merged = {"source_raw": str(SOURCE), "n_points_requested": len(selected),
            "n_points_completed": len(merged_points), "n_candidates_completed": merged_candidates,
            "n_unique_tree_nodes_scored": merged_nodes, "rollouts_per_candidate": args.samples,
            "horizon": args.horizon, "rollout_seed": 53, "workers": n_workers,
            "critic_device": "cpu", "critic_gamma": 0.99,
            "critic_checkpoint": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
            "max_total_rounds_configured": 524288,
            "depth_semantics": "0=after candidate apply and P1 initial advance; d>=1 after d rollout advances",
            "terminal_padding": "carry final HP score; valid_depth=false after actual_depth",
            "critic_score": "CriticLeaf.values: hp_diff(leaf)+gamma^(leaf.round_index-root_round)*V(leaf); terminal=hp_diff(leaf)",
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "wall_s_sum_workers": merged_wall, "wall_s_elapsed": time.perf_counter() - started,
            "points": merged_points}
        (out_dir / "metadata.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: merged[k] for k in ("n_points_completed", "n_candidates_completed",
            "n_unique_tree_nodes_scored", "workers", "wall_s_sum_workers", "wall_s_elapsed")},
            ensure_ascii=False), flush=True)
        print(f"[depthwise] merged output={out_dir}", flush=True)
        return
    bridge = _prepare_engine()
    metadata = {"source_raw": str(SOURCE), "n_points_requested": len(selected),
        "samples": int(args.samples), "horizon": int(args.horizon),
        "rollout_mode": "random", "random_side": "opponent", "prob_mode": "decay",
        "decay_c": 1.0, "decay_k": 3.0, "rollout_seed": 53,
        "max_total_rounds_configured": 524288,
        "depth_semantics": "0=after candidate apply and P1 initial advance; d>=1 after d rollout advances",
        "terminal_padding": "carry final HP score; valid_depth=false after actual_depth",
        "critic_score": "CriticLeaf.values: hp_diff(leaf)+gamma^(leaf.round_index-root_round)*V(leaf); terminal=hp_diff(leaf)",
        "points": []}
    use_gpu = not args.cpu and torch.cuda.is_available()
    records_by_key = {(r["game_log"], int(r["round"])): r for r in rows}
    total_candidates = total_node_scores = 0
    for game_name, targets in sorted(by_game.items()):
        game = games_by_name[game_name]
        wanted = {int(r["round"]) for r in targets}
        states = {(rnd, pl): st for rnd, pl, st in replay_decisions(
            game["path"], game["seed"], wanted) if pl == int(game["baseline_player"])}
        searcher, _, _ = bridge.build_engine(int(game["seed"]), int(game["baseline_player"]))
        if int(searcher.horizon) != 32 or int(searcher.rollouts_per_candidate) != 512:
            raise RuntimeError(f"engine config mismatch H={searcher.horizon} N={searcher.rollouts_per_candidate}")
        if searcher.critic_leaf is None:
            raise RuntimeError("M52 CriticLeaf is not armed")
        device = configure_gpu(searcher.critic_leaf, use_gpu)
        for row in sorted(targets, key=lambda r: (int(r["round"]), r["declared_family"])):
            key = (int(row["round"]), int(row["player"]))
            state = states.get(key)
            if state is None:
                raise RuntimeError(f"replay state missing {game_name} r{key[0]} p{key[1]}")
            family = row["declared_family"]
            positions, declared_cls, pos_meta = point_positions(searcher, state, key[1], family)
            old_positions = [tuple(map(int, b[0])) for b in row["ordered_candidates"] if b]
            old_family_positions = [p for p in old_positions if p[0] == FAMILY_OP[family]]
            if family != "DOWNGRADE" and old_family_positions[:8] != positions[:min(8, len(old_family_positions))]:
                raise RuntimeError(f"old top8 ordering changed at {game_name} r{key[0]} {family}")
            if family == "DOWNGRADE":
                old_legal = [p for p in old_family_positions if p in positions]
                if old_legal and old_legal != positions[:len(old_legal)]:
                    raise RuntimeError(f"catalog downgrade prefix order mismatch at {game_name} r{key[0]}")
            if args.phase == "smoke":
                positions = positions[:1]
            nc = len(positions)
            scores = np.zeros((nc, args.samples, args.horizon + 1), dtype=np.float32)
            valid = np.zeros((nc, args.samples, args.horizon + 1), dtype=np.bool_)
            actual_depth = np.zeros((nc, args.samples), dtype=np.int16)
            actual_round_offset = np.zeros((nc, args.samples), dtype=np.int16)
            terminal_at_end = np.zeros((nc, args.samples), dtype=np.bool_)
            node_counts = np.zeros((nc, args.horizon + 1), dtype=np.int16)
            depth_round_offsets = np.full((nc, args.horizon + 1), -1, dtype=np.int16)
            unique_nodes = []
            elapsed = []
            for ci, pos in enumerate(positions):
                result = score_candidate_tree(searcher, state, key[1], pos, ci,
                    int(key[0]) + 1, args.horizon, args.samples)
                scores[ci] = result["scores"]
                valid[ci] = result["valid"]
                actual_depth[ci] = result["actual_depth"]
                actual_round_offset[ci] = result["actual_round_offset"]
                terminal_at_end[ci] = result["terminal_at_end"]
                node_counts[ci] = result["node_counts"]
                depth_round_offsets[ci] = result["depth_round_offset"]
                unique_nodes.append(int(result["n_unique_nodes"]))
                total_node_scores += int(result["n_unique_nodes"])
                elapsed.append(float(result["wall_s"]))
                total_candidates += 1
            rec_id = f"{len(metadata['points']):03d}_{family.lower()}_{game_name.removesuffix('.log')}_r{key[0]}_p{key[1]}"
            npz_name = rec_id + ".npz"
            point_meta = {"id": rec_id, "source_game": game_name, "seed": int(row["seed"]),
                "seat": int(key[1]), "round": int(key[0]), "decision_idx": int(key[0]) + 1,
                "declared_family": family, "declared_class": declared_cls,
                "n_candidates": nc, "candidate_positions": [list(p) for p in positions],
                "source_candidate_families": row["candidate_families"],
                "source_logged_action": row["logged_actual_ops"], "npz": npz_name,
                "shape": list(scores.shape), "critic_device": device,
                "unique_tree_nodes_per_candidate": unique_nodes,
                "candidate_tree_wall_s": elapsed,
                "root_round": int(state.round_index),
                "root_player": int(key[1]), "root_hp_diff": float(searcher._critic_hp_now),
                **pos_meta}
            metadata["points"].append(point_meta)
            np.savez_compressed(out_dir / npz_name,
                scores=scores, valid_depth=valid, actual_depth=actual_depth,
                actual_round_offset=actual_round_offset, terminal_at_end=terminal_at_end,
                node_counts_by_depth=node_counts, depth_round_offset=depth_round_offsets)
            print(f"[{args.phase}] {len(metadata['points'])} {family} {game_name} r{key[0]} p{key[1]} "
                  f"candidates={nc} device={device} points={total_node_scores} "
                  f"wall={sum(elapsed):.1f}s", flush=True)
            if args.phase == "smoke":
                # H16 parity on the first candidate where the historical menu and
                # seed index overlap. The baseline is stored by candidate index.
                if family == "DOWNGRADE":
                    pos_to_old = {tuple(map(int, b[0])): i for i, b in enumerate(row["ordered_candidates"]) if b}
                    old_idx = pos_to_old.get(tuple(positions[0]))
                else:
                    old_idx = 0
                if old_idx is not None:
                    baseline = np.asarray(row["leaf_values"][old_idx], dtype=np.float64)
                    got = scores[0, :, 16].astype(np.float64)
                    max_error = float(np.max(np.abs(got - baseline)))
                    passed = bool(np.allclose(got, baseline, rtol=0.0, atol=1e-3))
                else:
                    max_error, passed = None, False
                metadata["points"][-1]["h16_parity"] = {"baseline_candidate_index": old_idx,
                    "allclose_atol_1e-3": passed, "max_abs_error_hp": max_error}
                if old_idx is None or not passed:
                    raise RuntimeError(f"H16 baseline parity failed for {family}: {max_error}")
    metadata.update({"n_points_completed": len(metadata["points"]),
                     "n_candidates_completed": total_candidates,
                     "n_unique_tree_nodes_scored": total_node_scores,
                     "wall_s": float(sum(sum(p["candidate_tree_wall_s"]) for p in metadata["points"])),
                     "critic_gamma": float(searcher.critic_leaf.gamma),
                     "critic_checkpoint": searcher.critic_leaf.ckpt,
                     "torch_cuda_available": bool(torch.cuda.is_available()),
                     "torch_version": str(torch.__version__)})
    out_json = out_dir / ("smoke.json" if args.phase == "smoke" else "metadata.json")
    out_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ("n_points_completed", "n_candidates_completed",
        "n_unique_tree_nodes_scored", "wall_s", "critic_gamma", "critic_checkpoint", "torch_cuda_available")},
        ensure_ascii=False), flush=True)
    print(f"[depthwise] output={out_dir}", flush=True)


if __name__ == "__main__":
    main()
