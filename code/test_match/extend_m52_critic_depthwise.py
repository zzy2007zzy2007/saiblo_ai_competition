#!/usr/bin/env python3
"""Collect 48 new points and write a relative-path manifest with the first 24."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from collect_m52_critic_depthwise import (
    OUT_DIR as FIRST_DIR,
    ROOT,
    SOURCE,
    choose_targets,
    read_source_rows,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("training_history/m52_critic_depthwise_72_20261208"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    if not 1 <= args.workers <= 10:
        raise SystemExit("workers must be 1..10")
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    first = json.loads((FIRST_DIR / "metadata.json").read_text(encoding="utf-8"))
    rows = read_source_rows()
    prior_keys = {
        (p["source_game"], int(p["seat"]), int(p["round"]), p["declared_family"])
        for p in first["points"]
    }
    ordered = choose_targets(rows, 24, args.seed)
    fresh = []
    for family in ("BUILD", "LIGHTNING", "DOWNGRADE"):
        candidates = [r for r in ordered if r["declared_family"] == family
                      and (r["game_log"], int(r["player"]), int(r["round"]), family) not in prior_keys]
        # The original round-robin covers games/seats. Promote a rich downgrade
        # option from the same inventory when it is absent from the first 24.
        if family == "DOWNGRADE":
            selected_keys = {(r["game_log"], int(r["player"]), int(r["round"])) for r in candidates}
            rich = [r for r in rows if family in r.get("candidate_families", ())
                    and (r["game_log"], int(r["player"]), int(r["round"]), family) not in prior_keys
                    and sum(1 for b in r.get("ordered_candidates", ())
                            if b and int(b[0][0]) == 13) > 1]
            rich.sort(key=lambda r: (r["game_log"], int(r["round"]), int(r["player"])))
            for row in rich:
                key = (row["game_log"], int(row["player"]), int(row["round"]))
                if key not in selected_keys:
                    if len(candidates) >= 16:
                        candidates[-1] = row
                    else:
                        candidates.append(row)
                    selected_keys.add(key)
                    break
        if len(candidates) != 16:
            raise RuntimeError(f"expected 16 new {family} points, got {len(candidates)}")
        fresh.extend({**row, "declared_family": family} for row in candidates)
    fresh_keys = [(r["game_log"], int(r["player"]), int(r["round"]), r["declared_family"]) for r in fresh]
    if len(set(fresh_keys)) != 48 or set(fresh_keys) & prior_keys:
        raise RuntimeError("new-point keys duplicate each other or the original collection")
    target_path = out_dir / "new_targets.json"
    target_path.write_text(json.dumps(fresh, ensure_ascii=False), encoding="utf-8")
    workers = min(args.workers, len(fresh))
    shard_rows = [fresh[i::workers] for i in range(workers)]
    started = time.perf_counter()
    procs, handles, shard_dirs = [], [], []
    for shard, selected in enumerate(shard_rows):
        part = out_dir / f"part_{shard:02d}"
        part.mkdir(parents=True, exist_ok=True)
        shard_dirs.append(part)
        target = part / "targets.json"
        target.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
        log = (part / "worker.log").open("w", encoding="utf-8")
        handles.append(log)
        cmd = [sys.executable, str(ROOT / "code/test_match/collect_m52_critic_depthwise.py"),
               "--phase", "collect", "--target-file", str(target), "--out-dir", str(part),
               "--samples", "512", "--horizon", "32", "--seed", str(args.seed), "--cpu"]
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                     env=os.environ.copy()))
        print(f"[launch] worker={shard} points={len(selected)} target={target}", flush=True)
    while any(p.poll() is None for p in procs):
        time.sleep(10)
        print("[progress] " + ", ".join(f"w{i}={'running' if p.poll() is None else p.returncode}"
                                          for i, p in enumerate(procs)), flush=True)
    for h in handles:
        h.close()
    failures = [(i, p.returncode) for i, p in enumerate(procs) if p.returncode]
    if failures:
        for i, _ in failures:
            print((shard_dirs[i] / "worker.log").read_text(encoding="utf-8", errors="replace")[-5000:])
        raise RuntimeError(f"collector worker failures: {failures}")

    new_points, new_candidates, new_nodes = [], 0, 0
    for i, part in enumerate(shard_dirs):
        meta = json.loads((part / "metadata.json").read_text(encoding="utf-8"))
        new_candidates += int(meta["n_candidates_completed"])
        new_nodes += int(meta["n_unique_tree_nodes_scored"])
        for point in meta["points"]:
            point["npz"] = f"part_{i:02d}/{point['npz']}"
            point["collection"] = "new_48"
            new_points.append(point)
    first_points = []
    for point in first["points"]:
        p = dict(point)
        p["npz"] = f"../{FIRST_DIR.name}/{point['npz']}"
        p["collection"] = "original_24"
        first_points.append(p)
    all_points = first_points + new_points
    counts = {f: sum(p["declared_family"] == f for p in all_points)
              for f in ("BUILD", "LIGHTNING", "DOWNGRADE")}
    if len(all_points) != 72 or counts != {f: 24 for f in counts}:
        raise RuntimeError(f"unified point counts invalid: n={len(all_points)} counts={counts}")
    all_points.sort(key=lambda p: (p["declared_family"], p["source_game"], p["round"], p["seat"]))
    manifest = {
        "source_raw": str(SOURCE), "n_points_requested": 72, "n_points_completed": 72,
        "n_new_points": 48, "n_candidates_completed": int(first["n_candidates_completed"]) + new_candidates,
        "n_new_candidates_completed": new_candidates,
        "n_unique_tree_nodes_scored": int(first["n_unique_tree_nodes_scored"]) + new_nodes,
        "n_new_unique_tree_nodes_scored": new_nodes, "rollouts_per_candidate": 512,
        "horizon": 32, "rollout_seed": 53, "workers_new_collection": workers,
        "critic_device": "cpu", "critic_gamma": first["critic_gamma"],
        "critic_checkpoint": first["critic_checkpoint"],
        "first_collection_manifest": f"../{FIRST_DIR.name}/metadata.json",
        "new_collection_dir": ".", "npz_paths_relative_to": str(out_dir),
        "family_point_counts": counts, "wall_s_elapsed_new": time.perf_counter() - started,
        "points": all_points,
    }
    (out_dir / "metadata.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "new_metadata.json").write_text(json.dumps({**manifest, "points": new_points},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("n_points_completed", "n_new_candidates_completed",
          "n_candidates_completed", "n_unique_tree_nodes_scored", "family_point_counts",
          "workers_new_collection", "wall_s_elapsed_new")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
