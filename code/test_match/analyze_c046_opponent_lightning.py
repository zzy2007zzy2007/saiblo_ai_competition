"""Fit direct/refund lightning timing and audit fixed target rules on expert traces."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss  # noqa: E402

import c032_lightning_timing as sources  # noqa: E402
from collect_expert_single_actions import _split_by_seed  # noqa: E402
from SDK.utils.constants import LIGHTNING_STORM_ANT_DAMAGE, MAP_SIZE, PLAYER_BASES  # noqa: E402
from SDK.utils.geometry import hex_distance  # noqa: E402

# Native LightingStorm only checks rectangular coordinate bounds. The center
# may be outside the hex's playable terrain, even though ants and towers may not.
CELLS = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)]
CELL_INDEX = {cell: i for i, cell in enumerate(CELLS)}
DISTANCES = np.asarray([[hex_distance(*a, *b) for b in CELLS] for a in CELLS], dtype=np.uint8)
IN_RANGE = DISTANCES <= 3
FUNDING = ("direct", "one_refund", "two_refunds")


def funding_window(state, player):
    if state.weapon_cooldowns[player][1] != 0:
        return None
    cold = state._g.can_apply_cold
    target = [21, 9, 9]
    if cold(player, target, []):
        return 0
    downs = [[13, int(t.tower_id), -1] for t in state.towers_of(player)
             if cold(player, [13, int(t.tower_id), -1], [])]
    if any(cold(player, target, [down]) for down in downs):
        return 1
    if any(a != b and cold(player, b, [a]) and cold(player, target, [a, b])
           for a in downs for b in downs):
        return 2
    return None


def state_features(state, player, funding):
    enemy = 1 - player
    ants = [ant for ant in state.ants if ant.hp > 0]
    own_ants = sum(ant.player == player for ant in ants)
    opposing_ants = [ant for ant in ants if ant.player == enemy and (ant.x, ant.y) in CELL_INDEX]
    towers = state.towers_of(enemy)
    ant_cells = [CELL_INDEX[ant.x, ant.y] for ant in opposing_ants]
    tower_cells = [CELL_INDEX[t.x, t.y] for t in towers if (t.x, t.y) in CELL_INDEX]
    occupancy = IN_RANGE[:, ant_cells]
    density = occupancy.sum(axis=1)
    weights = np.asarray([1 + 0.5 * (ant.hp <= LIGHTNING_STORM_ANT_DAMAGE)
                          + 0.5 * (hex_distance(ant.x, ant.y, *PLAYER_BASES[player]) <= 6)
                          for ant in opposing_ants], dtype=np.float32)
    tactical = occupancy @ weights + 0.55 * IN_RANGE[:, tower_cells].sum(axis=1)
    bases = state.bases
    row = [int(state.round_index), int(funding), int(state.coins[player]), int(state.coins[enemy]),
           int(bases[player].hp), int(bases[enemy].hp), len(state.towers_of(player)), len(towers),
           own_ants, len(opposing_ants), float(density.max()), float(tactical.max())]
    return row, {"density": density, "weighted": tactical}


def target_metrics(scores, actual):
    ref = CELL_INDEX.get(tuple(actual))
    if ref is None:
        return {"covered": False, "top1": False, "top8": False, "within_two": False}
    ranking = np.argsort(-scores, kind="stable")
    return {"covered": True, "top1": bool(ranking[0] == ref), "top8": bool(ref in ranking[:8]),
            "within_two": bool(DISTANCES[ranking[0], ref] <= 2)}


def collect(games, splits, output):
    rows = []
    counts = Counter()
    with (output / "roots.jsonl").open("w", encoding="utf-8") as stream:
        for game in games:
            player = 1 - game["player"]
            actions = {r: ops for (r, side), ops in game["actions"].items() if side == player}
            seen = set()
            for rnd, side, state in sources.c027.replay_decisions(game["path"], game["seed"], set(actions)):
                if side != player:
                    continue
                seen.add(rnd)
                ops = actions[rnd]
                idx = next((i for i, op in enumerate(ops) if op[0] == 21), None)
                if idx is not None and not state._g.can_apply_cold(player, ops[idx], ops[:idx]):
                    raise RuntimeError(f"Native lightning label rejected: {game['path']} r{rnd}")
                funding = funding_window(state, player)
                if funding is None and idx is None:
                    continue
                features, location = state_features(state, player, funding if funding is not None else 3)
                targets = {k: target_metrics(v, ops[idx][1:]) for k, v in location.items()} if idx is not None else None
                row = {"source": game["source_path"], "opponent": game["opponent"], "seed": game["seed"],
                       "split": splits[game["seed"]], "player": player, "round": rnd, "funding": funding,
                       "cast": idx is not None, "features": features, "target_metrics": targets}
                stream.write(json.dumps(row) + "\n")
                rows.append(row)
                counts[game["opponent"], "casts"] += idx is not None
                counts[game["opponent"], "eligible"] += funding is not None
            if seen != set(actions):
                raise RuntimeError(f"Incomplete replay {game['path']}")
    if counts != Counter({("champion", "casts"): 253, ("runnerup", "casts"): 137,
                          ("champion", "eligible"): 5659, ("runnerup", "eligible"): 10886}):
        raise RuntimeError(f"Frozen lightning inventory changed: {counts}")
    return rows


def fit(rows, output):
    reports = {}
    for opponent in ("champion", "runnerup"):
        subset = [r for r in rows if r["opponent"] == opponent]
        train = [r for r in subset if r["split"] == "train" and r["funding"] is not None]
        rates = [float(np.mean([r["cast"] for r in train if r["funding"] == f])) for f in range(len(FUNDING))]
        model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=9,
                                               min_samples_leaf=30, l2_regularization=1.0,
                                               early_stopping=False, random_state=34046)
        model.fit([r["features"] for r in train], [r["cast"] for r in train])
        report = {"train_rates": dict(zip(FUNDING, rates)), "validation": {}, "locked_test": {}}
        for split in ("validation", "locked_test"):
            data = [r for r in subset if r["split"] == split]
            eligible = [r for r in data if r["funding"] is not None]
            y = [r["cast"] for r in eligible]
            raw = [rates[r["funding"]] for r in eligible]
            learned = model.predict_proba([r["features"] for r in eligible])[:, 1]
            all_casts = [r for r in data if r["cast"]]
            report[split] = {"n": len(y), "eligible_casts": sum(y), "all_casts": len(all_casts),
                             "funding": {name: {"n": sum(r["funding"] == j for r in eligible),
                                                "casts": sum(r["funding"] == j and r["cast"] for r in eligible)}
                                         for j, name in enumerate(FUNDING)},
                             "timing": {key: {"ap": float(average_precision_score(y, sc)),
                                              "brier": float(brier_score_loss(y, sc)),
                                              "mean_pred": float(np.mean(sc))}
                                        for key, sc in (("funding_rate", raw), ("model", learned))},
                             "location": {key: {metric: sum(r["target_metrics"][key][metric] for r in all_casts)
                                                for metric in ("covered", "top1", "top8", "within_two")}
                                          for key in ("density", "weighted")}}
        joblib.dump(model, output / f"{opponent}_timing.joblib")
        reports[opponent] = report
        print(f"[{opponent}] {json.dumps(report)}", flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    games = sources._games()
    splits = _split_by_seed(sorted({game["seed"] for game in games}))
    rows = collect(games, splits, args.out_dir)
    report = fit(rows, args.out_dir)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
