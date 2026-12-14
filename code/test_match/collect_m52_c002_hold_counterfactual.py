#!/usr/bin/env python3
"""Offline C002 counterfactuals for actual HOLD decisions with PPO top-1 HOLD."""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))

from probe_m52_flat_top1_stability import ACTION_RE, OP_RE  # noqa: E402
from replay_adaptive_decisions import replay_decisions  # noqa: E402
from collect_m52_critic_depthwise import score_candidate_tree, configure_gpu  # noqa: E402

SOURCE_DIR = ROOT / "training_history" / "m52_c021_flat32_h32_vs_c002_flat64_h16_32g_20261209"
OUT = ROOT / "training_history" / "m52_c002_hold_counterfactual_20261209"
HOLD_CLS = 23
STAGES = ((0, 160, "early"), (161, 340, "mid"), (341, 9999, "late"))


def parse_game(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    specs = {}
    for arm, env in re.findall(r"\[bridge\] AI([01]) spec: .*?env=(\{.*\})\s*$", text, re.M):
        specs[int(arm)] = ast.literal_eval(env)
    if set(specs) != {0, 1}:
        raise RuntimeError(f"missing arm envs: {path}")
    # Paired-side files are named by the side occupied by AI0. C002 is AI1 otherwise.
    match = re.fullmatch(r"seed(\d+)_p([01])\.log", path.name)
    if not match:
        raise RuntimeError(f"unexpected replay log name: {path.name}")
    seed, side0 = int(match.group(1)), int(match.group(2))
    base_arm = 1 if side0 == 0 else 0
    base_player = 1 - side0
    env = specs[base_arm]
    if env.get("AZAI_LEAF_CRITIC_CKPT") != "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt":
        raise RuntimeError(f"not canonical G99 C002 side in {path.name}: {env}")
    actions = {}
    for line in text.splitlines():
        m = ACTION_RE.match(line)
        if not m:
            continue
        rnd, pl, repr_ops = int(m.group(1)), int(m.group(2)), m.group(3)
        ops = [tuple(map(int, x)) for x in OP_RE.findall(repr_ops)]
        if repr_ops.strip() and not ops:
            raise RuntimeError(f"bad op parse {path.name} round={rnd} player={pl}")
        actions[(rnd, pl)] = ops
    holds = [r for (r, pl), ops in sorted(actions.items()) if pl == base_player and not ops]
    return {"path": path, "seed": seed, "player": base_player, "holds": holds,
            "actions": actions, "side0": side0}


def stages(round_no: int) -> str:
    return next(name for lo, hi, name in STAGES if lo <= round_no <= hi)


def setup_engine():
    # M52 wrapper's explicit override pins N/H before it imports the bridge.
    os.environ.update({
        "AZAI_M52_ROLLOUTS": "128", "AZAI_M52_HORIZON": "16",
        "AZAI_LEAF_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_LEAF_CRITIC_GAMMA": "0.99", "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_TORCH_THREADS": "1", "AZAI_VERIFY": "0", "AZAI_TRACE": "0",
        "AZAI_FLAT_BATCH": "128", "AZAI_FLAT_ROUNDS": "131072",
        "AZAI_FLAT_SEED": "53", "AZAI_FLAT_SHARE_PREFIX": "1",
        "AZAI_FLAT_ROLLOUT_MODE": "random", "AZAI_FLAT_RANDOM_SIDE": "opponent",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_POSPIN_PPO_KPOS": "8",
        "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
    })
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    import az_bridge_ai_m52_criticleaf as wrapper
    return wrapper.az_bridge_ai, torch


def rank_classes(probs: dict[int, float]) -> list[tuple[int, float]]:
    # Match PpoMenu.__call__: Python's stable sort preserves macro order on ties.
    return sorted(probs.items(), key=lambda item: -item[1])


def candidates_for(searcher, state, player: int):
    menu = searcher.candidate_fn
    probs = menu.class_probs(state, player)
    ordered = rank_classes(probs)
    if not ordered or ordered[0][0] != HOLD_CLS:
        return {"top_class": ordered[0][0] if ordered else None, "probs": ordered,
                "runner_class": None, "positions": [], "runnerup_has_positions": False}
    # Exact second class only. If it cannot produce a legal position, do not
    # silently substitute a lower-ranked class.
    cls, prob = ordered[1] if len(ordered) > 1 else (None, None)
    if cls is None or int(cls) == HOLD_CLS:
        return {"top_class": HOLD_CLS, "probs": ordered, "runner_class": cls,
                "positions": [], "runnerup_has_positions": False}
    from my_ai.az_intent import ppo_v3_pos as P
    raw_positions = menu.positions(state, player, int(cls))
    legal_positions = []
    for pos in raw_positions:
        pos = tuple(map(int, pos))
        op = P._pos_to_operation(pos)
        if op is None or not state.can_apply_operation(int(player), op):
            continue
        legal_positions.append(pos)
    return {"top_class": HOLD_CLS, "probs": ordered,
            "runner_class": int(cls), "runner_prob": float(prob),
            "positions": legal_positions[:8],
            "runnerup_has_positions": bool(legal_positions),
            "runnerup_positions_before_final_legality_guard": len(raw_positions)}


def evenly_choose(rows: list[dict], limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    bins: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        bins[(row["stage"], row["game"])].append(row)
    for seq in bins.values():
        rng.shuffle(seq)
    keys = sorted(bins, key=lambda k: (k[0], k[1]))
    rng.shuffle(keys)
    chosen = []
    # First cover stages × games, then allow second points from a game.
    while len(chosen) < limit:
        progressed = False
        for key in keys:
            if bins[key]:
                chosen.append(bins[key].pop())
                progressed = True
                if len(chosen) == limit:
                    break
        if not progressed:
            break
    return chosen


def inventory(games: list[dict], bridge) -> tuple[list[dict], dict]:
    pool = []
    audit = {"actual_logged_hold_decisions": sum(len(g["holds"]) for g in games),
             "sampled_logged_hold_decisions": 0,
             "logged_hold_top1": 0, "logged_hold_veto_or_other": 0,
             "logged_hold_top1_with_runnerup": 0,
             "top1_hold_exact_runnerup_without_legal_position": 0, "selected_points": 0,
             "games": len(games)}
    for game in games:
        # Up to 4 actual HOLD turns per stage and game, shuffled deterministically.
        rng = random.Random(game["seed"] * 101 + game["side0"])
        samples = []
        for stage in ("early", "mid", "late"):
            stage_holds = [r for r in game["holds"] if stages(r) == stage]
            rng.shuffle(stage_holds)
            samples.extend((r, stage) for r in stage_holds[:4])
        wanted = {r for r, _ in samples}
        audit["sampled_logged_hold_decisions"] += len(samples)
        states = {(r, pl): state for r, pl, state in replay_decisions(
            game["path"], game["seed"], wanted) if pl == game["player"]}
        searcher, _, _ = bridge.build_engine(game["seed"], game["player"])
        for rnd, stage in samples:
            state = states.get((rnd, game["player"]))
            if state is None:
                raise RuntimeError(f"missing replay state {game['path'].name} r{rnd}")
            info = candidates_for(searcher, state, game["player"])
            if info["top_class"] != HOLD_CLS:
                audit["logged_hold_veto_or_other"] += 1
                continue
            audit["logged_hold_top1"] += 1
            if info["positions"]:
                audit["logged_hold_top1_with_runnerup"] += 1
            else:
                audit["top1_hold_exact_runnerup_without_legal_position"] += 1
                continue
            pool.append({"game": game["path"].name, "seed": game["seed"],
                "player": game["player"], "round": rnd, "stage": stage,
                "runner_class": info["runner_class"], "runner_prob": info["runner_prob"],
                "runner_class_probs": [[int(c), float(p)] for c, p in info["probs"]],
                "positions": [list(p) for p in info["positions"]],
                "candidate_count": len(info["positions"])})
    selected = evenly_choose(pool, min(64, len(pool)), 20261209)
    audit["pool_top1_hold_with_runnerup"] = len(pool)
    audit["selected_points"] = len(selected)
    return selected, audit


def run_point(row: dict, game: dict, state, bridge, use_gpu: bool, n: int) -> dict:
    from my_ai.az_intent.critic_leaf import hp_diff
    rnd, player = int(row["round"]), int(row["player"])
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    if searcher.horizon != 16 or searcher.rollouts_per_candidate != 128:
        raise RuntimeError(f"expected C002 H16/N128, got H{searcher.horizon}/N{searcher.rollouts_per_candidate}")
    if searcher.critic_leaf is None or abs(float(searcher.critic_leaf.gamma) - 0.99) > 1e-10:
        raise RuntimeError("canonical G99 CriticLeaf not armed")
    device = configure_gpu(searcher.critic_leaf, use_gpu)
    searcher._critic_root_round = int(state.round_index)
    searcher._critic_hp_now = float(hp_diff(state, player))
    # Empty HOLD keeps deployment candidate index 0. Counterfactual stage-1
    # positions follow it, so all RNG streams are reproducible and independent.
    candidates = [None] + [tuple(p) for p in row["positions"]]
    arrays = {key: [] for key in ("scores", "valid", "actual_depth", "actual_round_offset", "terminal_at_end")}
    walls, node_counts = [], []
    for ci, pos in enumerate(candidates):
        res = score_candidate_tree(searcher, state, player, pos, ci,
                                   rnd + 1, 16, n)
        for key in arrays:
            arrays[key].append(res["valid"] if key == "valid" else res[key])
        walls.append(float(res["wall_s"]))
        node_counts.append(int(res["n_unique_nodes"]))
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    meta = {**row, "npz": f"{row['game'].replace('.log','')}_r{rnd}_p{player}.npz",
        "id": f"{row['game'].replace('.log','')}_r{rnd}_p{player}",
        "root_round": int(state.round_index), "root_hp_diff": float(hp_diff(state, player)),
        "critic_device": device, "candidate_wall_s": walls, "unique_nodes": node_counts,
        "candidate_positions_with_hold_first": [None] + row["positions"],
        "depth_semantics": "0=post candidate/P1 advance; d>=1 after d opponent-side advances",
        "seat_offset": "critic gamma exponent uses leaf round_index minus decision root_round",
        "actual_C002_hold_64_is_first_half_of_candidate0": True}
    return arrays, meta


def worker(target_file: Path, out_dir: Path, samples: int):
    bridge, torch = setup_engine()
    use_gpu = torch.cuda.is_available()
    target_rows = json.loads(target_file.read_text(encoding="utf-8"))
    games = {p.name: parse_game(p) for p in SOURCE_DIR.glob("seed*_p*.log")}
    out_dir.mkdir(parents=True, exist_ok=True)
    points = []
    by_game = defaultdict(list)
    for row in target_rows:
        by_game[row["game"]].append(row)
    completed = 0
    for game_name, target_rows_for_game in sorted(by_game.items()):
        game = games[game_name]
        wanted = {int(row["round"]) for row in target_rows_for_game}
        states = {(r, p): state for r, p, state in replay_decisions(
            game["path"], game["seed"], wanted) if p == game["player"]}
        for row in sorted(target_rows_for_game, key=lambda x: int(x["round"])):
            state = states.get((int(row["round"]), int(row["player"])))
            if state is None:
                raise RuntimeError(f"missing replayed state {game_name} r{row['round']}")
            arrays, meta = run_point(row, game, state, bridge, use_gpu, samples)
            with (out_dir / meta["npz"]).open("wb") as f:
                np.savez_compressed(f, **arrays)
            points.append(meta)
            completed += 1
            print(f"[collect] {completed}/{len(target_rows)} {row['game']} r{row['round']} p{row['player']} "
                  f"runner={row['runner_class']} npos={row['candidate_count']} device={meta['critic_device']} "
                  f"wall={sum(meta['candidate_wall_s']):.1f}s", flush=True)
    (out_dir / "metadata.json").write_text(json.dumps({"points": points,
        "samples_per_candidate": samples, "candidate_order": "HOLD index0 then runner-up stage1 positions",
        "critic_checkpoint": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "critic_gamma": 0.99, "torch_cuda_available": bool(use_gpu),
        "torch_version": str(torch.__version__)}, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_points(points: list[dict], out_dir: Path) -> dict:
    from collections import Counter
    from pathlib import PurePosixPath
    class_counts = Counter(int(p["runner_class"]) for p in points)
    rows = []
    heldout_gaps = []
    selection_gaps = []
    for p in points:
        npz_path = out_dir / PurePosixPath(p["npz"])
        with np.load(npz_path) as data:
            vals = data["scores"][:, :, 16].astype(np.float64)
        if vals.shape != (int(p["candidate_count"]) + 1, 128):
            raise RuntimeError(f"bad result array shape {p['npz']}: {vals.shape}")
        if not np.isfinite(vals).all():
            raise RuntimeError(f"non-finite score {p['npz']}")
        selection_means = vals[:, :64].mean(axis=1)
        heldout_means = vals[:, 64:].mean(axis=1)
        # np.argmax uses first-in-order ties, matching stable candidate order.
        best_idx = 1 + int(np.argmax(selection_means[1:]))
        sel_delta = float(selection_means[best_idx] - selection_means[0])
        val_delta = float(heldout_means[best_idx] - heldout_means[0])
        selection_gaps.append(sel_delta)
        heldout_gaps.append(val_delta)
        rows.append({"id": p["id"], "game": p["game"], "seed": p["seed"],
            "seat": p["player"], "round": p["round"], "stage": p["stage"],
            "runner_class": p["runner_class"], "candidate_count": p["candidate_count"],
            "selection_best_candidate_index": best_idx, "selection_delta_hp": sel_delta,
            "heldout_delta_hp": val_delta, "c002_n64_hold_mean_hp": float(selection_means[0])})
    n = len(points)
    best_heldout = {
        "positive": sum(x > 0 for x in heldout_gaps),
        "tie": sum(x == 0 for x in heldout_gaps),
        "negative": sum(x < 0 for x in heldout_gaps),
        "ge_0_25": sum(x >= 0.25 for x in heldout_gaps),
        "ge_0_5": sum(x >= 0.5 for x in heldout_gaps),
        "ge_1": sum(x >= 1.0 for x in heldout_gaps),
        "mean_delta_hp": float(np.mean(heldout_gaps)),
    }
    gates = {}
    for threshold in (0.0, 0.25, 0.5, 1.0):
        switched = [val for sel, val in zip(selection_gaps, heldout_gaps) if sel >= threshold]
        gains = [val if sel >= threshold else 0.0 for sel, val in zip(selection_gaps, heldout_gaps)]
        gates[str(threshold)] = {"switched": len(switched), "switch_rate": len(switched) / max(n, 1),
            "heldout_positive": sum(v > 0 for v in switched),
            "heldout_tie": sum(v == 0 for v in switched),
            "heldout_negative": sum(v < 0 for v in switched),
            "heldout_positive_rate": sum(v > 0 for v in switched) / max(len(switched), 1),
            "heldout_negative_rate": sum(v < 0 for v in switched) / max(len(switched), 1),
            "net_mean_gain_all_points_hp": float(np.mean(gains)) if gains else 0.0}
    result = {"n_points": n, "runner_up_class_counts": dict(sorted(class_counts.items())),
        "selection_fold_best_candidate_heldout": best_heldout,
        "selection_gate_results": gates,
        "heldout_threshold_prevalence_is_best_pos_minus_hold_without_selection_gate": True,
        "point_rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "collect"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--target-file", type=Path)
    args = ap.parse_args()
    if args.samples != 128:
        ap.error("registered design uses N=128 for independent 64/64 folds")
    torch_threads = 1
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(torch_threads)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.target_file is not None:
        worker(args.target_file, out_dir, args.samples)
        return
    games = [parse_game(p) for p in sorted(SOURCE_DIR.glob("seed*_p*.log"))]
    if len(games) != 32:
        raise RuntimeError(f"expected 32 recent C021/C002 game logs, got {len(games)}")
    bridge, torch = setup_engine()
    selected, audit = inventory(games, bridge)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps({"audit": audit, "selected": selected},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[inventory] {json.dumps(audit)}", flush=True)
    if len(selected) < 48:
        raise RuntimeError(f"only {len(selected)} eligible points; target was 48–64")
    if args.phase == "smoke":
        selected = selected[:1]
        one = out_dir / "smoke_target.json"
        one.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
        # N=128 collection includes the canonical N=64 HOLD baseline on its prefix.
        worker(one, out_dir / "smoke", 128)
        # Explicitly validate deployed C002's HOLD-only N64 score against the
        # first 64 values from the N128 trace with identical seed/index.
        import numpy as np
        point = json.loads((out_dir / "smoke" / "metadata.json").read_text(encoding="utf-8"))["points"][0]
        with np.load(out_dir / "smoke" / point["npz"]) as data:
            scores = data["scores"]
            if scores.shape[0] != 9 or scores.shape[1] != 128 or scores.shape[2] != 17:
                raise RuntimeError(f"smoke shape mismatch: {scores.shape}")
            if not np.isfinite(scores).all():
                raise RuntimeError("smoke produced non-finite HOLD/runner-up scores")
            hold64_prefix = scores[0, :64, 16].copy()
        first = selected[0]
        game = parse_game(SOURCE_DIR / first["game"])
        rnd, player = int(first["round"]), int(first["player"])
        state = next(s for r, p, s in replay_decisions(game["path"], game["seed"], {rnd})
                     if r == rnd and p == player)
        searcher, _, _ = bridge.build_engine(game["seed"], player)
        from collect_m52_critic_depthwise import score_candidate_tree
        reference = score_candidate_tree(searcher, state, player, None, 0,
                                        rnd + 1, 16, 64)["scores"][:, 16]
        prefix_error = float(np.max(np.abs(hold64_prefix - reference)))
        if not np.allclose(hold64_prefix, reference, rtol=0.0, atol=1e-3):
            raise RuntimeError(f"N64 helper prefix mismatch max_abs={prefix_error}")
        # Compare with an ordinary production search call on a HOLD-only menu.
        searcher.rollouts_per_candidate = 64
        searcher.candidate_fn = lambda _s, _p, _k: [()]
        searcher._decision_idx = rnd
        stock_result = searcher.search(state, player, temperature=1e-6)
        if len(stock_result.bundles) != 1 or not searcher.last_scores.size:
            raise RuntimeError(f"canonical HOLD-only search yielded {stock_result.bundles}")
        stock_error = abs(float(searcher.last_scores[0]) - float(reference.mean()))
        if stock_error > 1e-3:
            raise RuntimeError(f"stock search vs N64 helper mismatch abs={stock_error}")
        print(f"[smoke] HOLD H16/G99; shape={scores.shape}; N64 prefix maxerr={prefix_error:.6g}; "
              f"stock-search maxerr={stock_error:.6g}; "
              f"runner_up_class={point['runner_class']} positions={point['candidate_count']}", flush=True)
        return
    started = time.perf_counter()
    n_workers = min(args.workers, len(selected))
    parts = [selected[i::n_workers] for i in range(n_workers)]
    procs, handles = [], []
    for idx, rows in enumerate(parts):
        part = out_dir / f"part_{idx:02d}"
        part.mkdir(parents=True, exist_ok=True)
        target = part / "targets.json"
        target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        handle = (part / "worker.log").open("w", encoding="utf-8")
        handles.append(handle)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "collect",
               "--samples", "128", "--target-file", str(target), "--out-dir", str(part)]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        done = sum(p.poll() is not None for p in procs)
        print(f"[workers] finished={done}/{n_workers} elapsed={time.perf_counter()-started:.0f}s", flush=True)
    for f in handles:
        f.close()
    failed = [(i, p.returncode) for i, p in enumerate(procs) if p.returncode]
    if failed:
        raise RuntimeError(f"worker failures: {failed}")
    merged = []
    for idx in range(n_workers):
        part = out_dir / f"part_{idx:02d}"
        md = json.loads((part / "metadata.json").read_text(encoding="utf-8"))
        for point in md["points"]:
            point["npz"] = f"part_{idx:02d}/{point['npz']}"
            merged.append(point)
    (out_dir / "metadata.json").write_text(json.dumps({"points": merged,
        "n_points": len(merged), "samples_per_candidate": 128, "workers": n_workers,
        "wall_elapsed_s": time.perf_counter()-started,
        "inventory": audit, "critic_gamma": 0.99,
        "critic_checkpoint": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "canonical_N64_hold_reference": "candidate0 first64 samples"}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    result = summarize_points(merged, out_dir)
    print(f"[collect] complete={len(merged)} workers={n_workers} wall={time.perf_counter()-started:.1f}s", flush=True)
    print(f"[summary] {json.dumps({k:v for k,v in result.items() if k != 'point_rows'})}", flush=True)


if __name__ == "__main__":
    main()
