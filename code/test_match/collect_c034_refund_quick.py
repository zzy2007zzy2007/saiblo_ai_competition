"""Compare refund-funded QUICK upgrades on fixed archived C002 roots."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

import c032_lightning_timing as cohort
from collect_c030_demolish_build_offline import score_action, setup_bridge


SELECTION_SEED = 34034
DISCOVERY_SALT = 53
RECHECK_SALTS = (59, 61)
OUT = cohort.ROOT / "training_history" / "c034_refund_quick_20261210"


def refund_groups(state, player):
    basics = sorted(int(t.tower_id) for t in state.towers_of(player) if int(t.tower_type) == 0)
    if len(basics) < 2:
        return []
    cold = state._g.can_apply_cold
    downs = [[13, tower, -1] for tower in basics if cold(player, [13, tower, -1], [])]
    groups = []
    for tower in basics:
        upgrade = [12, tower, 2]
        if cold(player, upgrade, []):
            continue
        for down in downs:
            if down[1] != tower and cold(player, upgrade, [down]):
                groups.append([down, upgrade])
    return groups


def inventory(games):
    strata = defaultdict(list)
    index = {}
    for game in games:
        path, player = game["source_path"], game["player"]
        index[path] = game
        targets = {rnd for (rnd, side), ops in game["actions"].items()
                   if side == player and (not ops or len(ops) == 1 and ops[0][0] == 13)}
        for rnd, side, state in cohort.c027.replay_decisions(game["path"], game["seed"], targets):
            if side != player:
                continue
            groups = refund_groups(state, player)
            if groups:
                stage = min(rnd // 128, 2)
                strata[game["opponent"], player, stage].append({
                    "path": path, "opponent": game["opponent"], "seed": game["seed"],
                    "round": rnd, "player": player, "stage": stage,
                    "stock": game["actions"][rnd, player], "groups": groups,
                })
    return strata, index


def select_roots(strata, per_opponent, *, selection_seed=SELECTION_SEED):
    rng = random.Random(selection_seed)
    chosen = []
    for opponent in sorted({key[0] for key in strata}):
        buckets = []
        for key in sorted(strata):
            if key[0] == opponent:
                rows = list(strata[key])
                rng.shuffle(rows)
                buckets.append(deque(rows))
        counts = Counter()
        while sum(counts.values()) < per_opponent:
            before = sum(counts.values())
            for bucket in buckets:
                while bucket and counts[bucket[0]["seed"]] >= 2:
                    bucket.popleft()
                if bucket:
                    row = bucket.popleft()
                    chosen.append(row)
                    counts[row["seed"]] += 1
                    if sum(counts.values()) == per_opponent:
                        break
            if sum(counts.values()) == before:
                raise RuntimeError(f"Insufficient refund roots for {opponent}")
    return chosen


def quiet_tower_trace(state, player, group):
    clone = state.clone()
    _, accepted = clone._g.apply_operation_list(player, group)
    if accepted != 2:
        raise RuntimeError(f"Expected two accepted operations, got {accepted}: {group}")
    down_id = group[0][1]
    up_id = group[1][1]
    towers = {int(t.tower_id): t for t in clone.towers_of(player)}
    if down_id in towers or up_id not in towers or int(towers[up_id].tower_type) != 2:
        raise RuntimeError(f"Incorrect post-group tower state: {group}")
    surviving_rounds = 0
    confirmed_cooldown_resets = 0
    for _ in range(16):
        if clone.terminal:
            break
        before = next((t for t in clone.towers_of(player) if int(t.tower_id) == up_id), None)
        if before is None:
            break
        clone.advance_round()
        after = next((t for t in clone.towers_of(player) if int(t.tower_id) == up_id), None)
        if after is None:
            break
        surviving_rounds += 1
        confirmed_cooldown_resets += before.cooldown_clock < 1 and after.cooldown_clock == 1
    return {"surviving_resolutions": surviving_rounds,
            "observable_cooldown_resets_lower_bound": confirmed_cooldown_resets}


def compare(row, game, bridge):
    rnd, player = row["round"], row["player"]
    state = next(state for _, side, state in cohort.c027.replay_decisions(
        game["path"], game["seed"], {rnd}) if side == player)
    groups = refund_groups(state, player)
    if groups != row["groups"]:
        raise RuntimeError(f"Refund legality changed between replays: {row['path']} r{rnd}")
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    stock = cohort._source_stock(searcher, state, player, rnd, row["stock"])
    ordinary = [action for action in stock["menu"] if len(action) <= 1]
    singles = [[], *ordinary, *([group[0]] for group in groups)]
    unique = {tuple(map(tuple, action)): action for action in [*singles, *groups]}

    def scores(actions, salt):
        return [score_action(searcher, state, player, rnd, action, salt)[0] for action in actions]

    discovery = dict(zip(unique, scores(list(unique.values()), DISCOVERY_SALT)))
    best_group = max(groups, key=lambda action: discovery[tuple(map(tuple, action))])
    best_single = max(singles, key=lambda action: discovery[tuple(map(tuple, action))])
    finalists = {"refund_quick": best_group, "best_single": best_single, "hold": [],
                 "stock": row["stock"], "group_down_only": [best_group[0]]}
    return {
        **row, "replayed_stock": stock, "finalists": finalists,
        "discovery": [{"action": unique[k], "q": value} for k, value in discovery.items()],
        "rechecks": {salt: dict(zip(finalists, scores(list(finalists.values()), salt)))
                     for salt in RECHECK_SALTS},
        "quiet_quick_trace": quiet_tower_trace(state, player, best_group),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bridge, _ = setup_bridge()
    strata, index = inventory(cohort._games())
    roots = select_roots(strata, 1 if args.smoke else 24)
    (args.out_dir / "roots.json").write_text(json.dumps(roots, indent=2), encoding="utf-8")
    print(f"[inventory] {dict((str(k), len(v)) for k, v in strata.items())}", flush=True)
    with (args.out_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
        for count, row in enumerate(roots, 1):
            try:
                result = {**compare(row, index[row["path"]], bridge), "valid": True}
            except RuntimeError as error:
                result = {**row, "valid": False, "error": str(error)}
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"[root {count}/{len(roots)}] {row['opponent']} seed={row['seed']} "
                  f"r{row['round']} p{row['player']} groups={len(row['groups'])} "
                  f"valid={result['valid']} {result.get('error', '')}", flush=True)
            if args.smoke and not result["valid"]:
                raise RuntimeError(result["error"])


if __name__ == "__main__":
    main()
