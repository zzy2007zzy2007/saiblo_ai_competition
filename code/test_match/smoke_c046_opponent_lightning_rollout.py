"""Exercise grouped opponent lightning outside the live flat rollout path."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

import c032_lightning_timing as sources
from analyze_c046_opponent_lightning import CELLS, state_features
from collect_c030_demolish_build_offline import score_action, setup_bridge

MASK64 = (1 << 64) - 1


def independent_draw(rng, round_idx):
    # Canonical flat uses NumPy's PCG64; deriving this draw leaves its stream intact.
    state = rng.bit_generator.state
    if state["bit_generator"] != "PCG64":
        raise RuntimeError("Lightning diagnostics require canonical PCG64 rollout seeds")
    x = (state["state"]["state"] + (round_idx + 1) * 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) * (1.0 / (1 << 64))


def ordered_lightning(sim, player, target):
    cold = sim._g.can_apply_cold
    if cold(player, target, []):
        return 0, [target]
    towers = sim.towers_of(player)
    n_towers = len(towers)
    options = sorted((sim.destroy_tower_income(n_towers, tower) if int(tower.tower_type) == 0
                      else sim.downgrade_tower_income(tower.tower_type, tower), int(tower.tower_id))
                     for tower in towers)
    downs = [[13, tower, -1] for _, tower in options if cold(player, [13, tower, -1], [])]
    for down in downs:
        if cold(player, target, [down]):
            return 1, [down, target]
    for first in downs:
        for second in downs:
            if first != second and cold(player, second, [first]) and cold(player, target, [first, second]):
                return 2, [first, second, target]
    return None, None


def apply_group(sim, side, group):
    _, accepted = sim._g.apply_operation_list(side, group)
    sim._cache.clear()
    if int(accepted) != len(group):
        raise RuntimeError(f"Native simulator rejected a validated lightning group: p{side} {group}")


def install(searcher, rates, counts):
    original = searcher._random_actions
    searcher.rollout_share_prefix = False
    if not any(rates):
        return
    cap = max(rates)

    def lightning_response(sim, rng, ctx, root_player=None, round_idx=0):
        side = 1 - int(root_player)
        if searcher._prob_for_round(round_idx) <= 0 or sim.weapon_cooldowns[side][1] != 0:
            return original(sim, rng, ctx, root_player, round_idx)
        draw = independent_draw(rng, round_idx)
        if draw >= cap:
            return original(sim, rng, ctx, root_player, round_idx)
        counts["tested"] += 1
        funding, group = ordered_lightning(sim, side, [21, 9, 9])
        if funding is None or draw >= rates[funding]:
            return original(sim, rng, ctx, root_player, round_idx)
        _, scores = state_features(sim, side, funding)
        target = [21, *CELLS[int(np.argmax(scores["density"]))]]
        if not sim._g.can_apply_cold(side, target, group[:-1]):
            raise RuntimeError(f"In-bounds lightning target rejected: p{side} {target}")
        group[-1] = target
        searcher._decide_actions(sim, rng, ctx, root_player, round_idx)
        apply_group(sim, side, group)
        counts[f"cast_{funding}"] += 1
        return [(side, *op) for op in group]

    searcher._random_actions = lightning_response


def load_fixture(index, record):
    g = index[record["token"]]
    rnd, side = record["round"], record["player"]
    state = next(s for _, p, s in sources.c027.replay_decisions(g["path"], g["seed"], {rnd}) if p == side)
    actual = next(op for op in record["raw_ops"] if op[0] == 21)
    funding, group = ordered_lightning(state, side, actual)
    if funding is None:
        return funding, group
    cloned = state.clone()
    apply_group(cloned, side, group)
    if cloned.weapon_cooldowns[side][1] == 0 or state.weapon_cooldowns[side][1] != 0:
        raise RuntimeError("Lightning did not apply solely to the cloned fixture")
    return funding, group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = sources.ROOT / "training_history"
    casts = json.loads((root / "expert_opponent_lightning_inventory_20261210.json").read_text(encoding="utf-8"))["casts"]
    index = {g["token"]: g for g in sources._games() if g["opponent"] == "champion"}
    fixtures = {}
    for record in casts:
        if record["opponent"] != "champion":
            continue
        funding, group = load_fixture(index, record)
        if funding is not None:
            key = f"p{record['player']}_funding{funding}"
            fixtures.setdefault(key, {"record": record, "group": group})
        if len(fixtures) == 6:
            break
    if len(fixtures) != 6:
        raise RuntimeError(f"Missing native fixture: {fixtures.keys()}")

    report = []
    bridge, _ = setup_bridge()
    rates_dict = json.loads((root / "c046_opponent_lightning_full_domain_20261210/summary.json").read_text(
        encoding="utf-8"))["champion"]["train_rates"]
    rates = [rates_dict[k] for k in ("direct", "one_refund", "two_refunds")]
    for fixture in fixtures.values():
        g = index[fixture["record"]["token"]]
        player = g["player"]
        rnd = fixture["record"]["round"]
        if player == 1:
            # P1 sees this round's P0 lightning already applied. Use the
            # preceding P1 decision to exercise P0's response next round.
            rnd -= 1
        state = next(s for _, p, s in sources.c027.replay_decisions(g["path"], g["seed"], {rnd}) if p == player)
        searcher, _, _ = bridge.build_engine(g["seed"], player)
        stock = sources._source_stock(searcher, state, player, rnd, g["actions"][rnd, player])
        actions = list({json.dumps(a): a for a in ([], stock["action"], *stock["menu"][:2])}.values())
        measured = {}
        for name, rate in (("canonical_tree", None), ("off_direct", [0.0] * 3), ("on_direct", rates)):
            searcher, _, _ = bridge.build_engine(g["seed"], player)
            counts = Counter()
            if rate is not None:
                install(searcher, rate, counts)
            start = time.perf_counter()
            values = [score_action(searcher, state, player, rnd, a, 53)[0] for a in actions]
            measured[name] = {"scores": values, "seconds": time.perf_counter() - start, "counts": dict(counts)}
        if measured["canonical_tree"]["scores"] != measured["off_direct"]["scores"]:
            raise RuntimeError(f"Canonical tree/direct score mismatch for {g['token']} r{rnd}")
        row = {"token": g["token"], "round": rnd, "player": player, "actions": actions, "arms": measured}
        report.append(row)
        print(f"[smoke] {json.dumps(row)}", flush=True)
    for side in (0, 1):
        if not any(r["player"] == side and any(key.startswith("cast_") for key in r["arms"]["on_direct"]["counts"])
                   for r in report):
            raise RuntimeError(f"No opponent lightning applied to P{side}'s rollouts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"fixtures": fixtures, "rates": rates, "smoke": report}, stream, indent=2)


if __name__ == "__main__":
    main()
