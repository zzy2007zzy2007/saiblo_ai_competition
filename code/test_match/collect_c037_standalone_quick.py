"""Audit affordable standalone QUICK upgrades on archived C002 HOLD roots."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import c032_lightning_timing as cohort
from collect_c030_demolish_build_offline import score_action, setup_bridge
from collect_c034_refund_quick import select_roots


OUT = cohort.ROOT / "training_history/c037_standalone_quick_20261210"
SELECTION_SEED = 34037
HORIZONS = (16, 32)
RECHECK_SALTS = (59, 61)


def quick_candidates(state, player):
    cold = state._g.can_apply_cold
    towers = sorted(int(t.tower_id) for t in state.towers_of(player) if int(t.tower_type) == 0)
    return [[[12, tower, 2]] for tower in towers if cold(player, [12, tower, 2], [])]


def inventory(games):
    strata = defaultdict(list)
    for game in games:
        player = game["player"]
        holds = {rnd for (rnd, side), ops in game["actions"].items() if side == player and not ops}
        for rnd, side, state in cohort.c027.replay_decisions(game["path"], game["seed"], holds):
            if side != player:
                continue
            actions = quick_candidates(state, player)
            if actions:
                phase = min(rnd // 128, 3)
                strata["champion", player, phase].append({
                    "opponent": "champion", "path": game["source_path"], "seed": game["seed"],
                    "round": rnd, "player": player, "phase": phase, "quick_candidates": actions,
                })
    return strata


def quiet_survival(state, player, action):
    clone = state.clone()
    _, accepted = clone._g.apply_operation_list(player, action)
    tower_id = action[0][1]

    def quick_present():
        return any(int(t.tower_id) == tower_id and int(t.tower_type) == 2 for t in clone.towers_of(player))

    if accepted != 1 or not quick_present():
        raise RuntimeError(f"Standalone QUICK operation did not apply: {action}")
    survived = 0
    while survived < max(HORIZONS) and not clone.terminal:
        clone.advance_round()
        if not quick_present():
            break
        survived += 1
    return survived


def compare(root, game, bridge):
    rnd, player = root["round"], root["player"]
    state = next(state for _, side, state in cohort.c027.replay_decisions(
        game["path"], game["seed"], {rnd}) if side == player)
    if quick_candidates(state, player) != root["quick_candidates"]:
        raise RuntimeError("Standalone QUICK candidate inventory changed")
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    stock = cohort._source_stock(searcher, state, player, rnd, [])
    discovery = [score_action(searcher, state, player, rnd, action, 53)[0]
                 for action in root["quick_candidates"]]
    winner = max(range(len(discovery)), key=discovery.__getitem__)
    finalists = {"quick": root["quick_candidates"][winner], "hold": []}
    nonhold = [(action, score) for action, score in zip(stock["menu"], stock["scores"])
               if len(action) == 1]
    if nonhold:
        finalists["best_stock_nonhold"] = max(nonhold, key=lambda item: item[1])[0]
    rechecks = {}
    for horizon in HORIZONS:
        searcher.horizon = horizon
        rechecks[str(horizon)] = {
            str(salt): {key: score_action(searcher, state, player, rnd, action, salt)[0]
                        for key, action in finalists.items()} for salt in RECHECK_SALTS
        }
    passes = all(r["quick"] - r["hold"] >= 0.5 and r["quick"] >= r.get("best_stock_nonhold", -float("inf"))
                 for r in rechecks["32"].values())
    return {**root, "valid": True, "stock": stock, "discovery_salt53_hp": discovery,
            "finalists": finalists, "rechecks": rechecks, "h32_root_gate": passes,
            "quiet_quick_surviving_resolutions": quiet_survival(state, player, finalists["quick"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    games = [game for game in cohort._games() if game["opponent"] == "champion"]
    by_path = {game["source_path"]: game for game in games}
    bridge, _ = setup_bridge()
    strata = inventory(games)
    roots = select_roots(strata, 24, selection_seed=SELECTION_SEED)
    if args.smoke:
        roots = [next(row for row in roots if row["player"] == seat) for seat in (0, 1)]
    (args.out_dir / "roots.json").write_text(json.dumps(roots, indent=2), encoding="utf-8")
    size = {f"p{p}/phase{phase}": len(rows) for (_, p, phase), rows in strata.items()}
    print(f"[inventory] {size} selected={len(roots)}", flush=True)
    counts = Counter()
    pass_seeds = set()
    with (args.out_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
        for i, root in enumerate(roots, 1):
            try:
                result = compare(root, by_path[root["path"]], bridge)
            except RuntimeError as exc:
                if args.smoke:
                    raise
                result = {**root, "valid": False, "error": str(exc)}
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            counts["valid" if result["valid"] else "invalid"] += 1
            if result.get("h32_root_gate"):
                counts["gate_roots"] += 1
                pass_seeds.add(root["seed"])
            print(f"[root {i}/{len(roots)}] seed={root['seed']} p{root['player']} r{root['round']} "
                  f"valid={result['valid']} gate={result.get('h32_root_gate')} {result.get('error', '')}", flush=True)
    summary = {"inventory": size, "planned": len(roots), **dict(counts), "gate_seeds": sorted(pass_seeds),
               "terminal_followup_gate": not args.smoke and counts["gate_roots"] >= 6 and len(pass_seeds) >= 5}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[result] {summary}", flush=True)


if __name__ == "__main__":
    main()
