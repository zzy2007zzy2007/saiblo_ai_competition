"""Replay frozen M52 roots with the expert group trigger and exact native legality."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_c043_group_trigger import ROOT, features, fit_model, load_tables
from collect_c034_refund_quick import refund_groups
from collect_expert_tower_groups import FeatureExtractor, collect_game, sources
from SDK.utils.constants import HIGHLAND_CELLS


def build_group_inventory(state, player):
    cold = state._g.can_apply_cold
    relocate = False
    rebuild = False
    for tower in state.towers_of(player):
        if int(tower.tower_type) != 0:
            continue
        down = [13, int(tower.tower_id), -1]
        if not cold(player, down, []):
            continue
        original = (int(tower.x), int(tower.y))
        rebuild |= cold(player, [11, *original], [down])
        if not relocate:
            relocate = any((int(x), int(y)) != original and cold(player, [11, int(x), int(y)], [down])
                           for x, y in HIGHLAND_CELLS[player])
        if relocate and rebuild:
            break
    return relocate, rebuild


def scan(game, feat, model, threshold, out_dir, stream):
    player = game["player"]
    row = collect_game({**game, "player": 1 - player}, feat, out_dir, "locked_test")
    with np.load(out_dir / row["shard"]) as arrays:
        _, geometry = features(arrays, player)
        scores = model.predict_proba(geometry)[:, 1]
    eligible = {}
    total = Counter(decisions=len(scores), triggers=int((scores >= threshold).sum()))
    for rnd, score in enumerate(scores):
        ops = game["actions"][rnd, player]
        if not ops or (len(ops) == 1 and ops[0][0] == 13):
            eligible[rnd] = not ops
            total["hold_or_single_down"] += 1
            total["hold_or_single_down_triggers"] += bool(score >= threshold)
    seen = set()
    for rnd, side, state in sources.c027.replay_decisions(game["path"], game["seed"], set(eligible)):
        if side != player:
            continue
        seen.add(rnd)
        relocate, rebuild = build_group_inventory(state, player)
        quick = bool(refund_groups(state, player))
        triggered = bool(scores[rnd] >= threshold)
        for label, present in (("relocate", relocate), ("rebuild", rebuild),
                               ("rebuild_only", rebuild and not relocate), ("refund_quick", quick),
                               ("any_group", relocate or rebuild or quick)):
            total[label] += present
            total[label + "_triggered"] += present and triggered
        rec = {"seed": game["seed"], "token": game["token"], "source_path": game["source_path"],
               "opponent": game["opponent"], "round": rnd, "player": player, "hold": eligible[rnd],
               "relocate": relocate, "rebuild": rebuild, "refund_quick": quick, "score": float(scores[rnd]),
               "triggered": triggered}
        stream.write(json.dumps(rec) + "\n")
    if seen != set(eligible):
        raise RuntimeError(f"Incomplete root replay: {game['path']}")
    return {"source": game["source_path"], "replay": row, "counts": dict(total)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    dataset = ROOT / "training_history/c042_expert_tower_groups_20261210/formal"
    tables = load_tables(dataset)
    model = fit_model(tables["champion", "train"], "geometry")
    prior = json.loads((ROOT / "training_history/c043_expert_group_trigger_20261210/metrics.json")
                       .read_text(encoding="utf-8"))["champion"]["geometry"]
    threshold = prior["test_at_val_f1"]["threshold"]
    test = tables["champion", "locked_test"]
    test_scores = model.predict_proba(test["geometry"])[:, 1]
    if not np.isclose((test_scores >= threshold).mean(), prior["test_at_val_f1"]["trigger_rate"], atol=1e-10):
        raise RuntimeError("C043 frozen model did not reproduce its original trigger rate")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    held_out = {row["source"] for row in manifest["games"] if row["split"] == "locked_test"}
    games = [game for game in sources._games() if game["source_path"] in held_out]
    if len(games) != 14:
        raise RuntimeError(f"Expected 14 held-out games, got {len(games)}")
    feat = FeatureExtractor(max_actions=96)
    totals = defaultdict(Counter)
    results = []
    with (args.out_dir / "roots.jsonl").open("w", encoding="utf-8") as stream:
        for game in games:
            result = scan(game, feat, model, threshold, args.out_dir, stream)
            totals[game["opponent"]].update(result["counts"])
            results.append(result)
            print(f"[{len(results)}/{len(games)}] {result['source']} {result['counts']}", flush=True)
    report = {"threshold": threshold, "totals": totals, "games": results}
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[summary] {json.dumps(totals)}", flush=True)


if __name__ == "__main__":
    main()
