"""Replay paired one-action PUCT matches. A = flat/challenger, B = mcts/control.

Example: python code/test_match/analyze_paired_gold.py training_history/run_dir
Use --first-seed and --pairs for an independent check of the planned seed range.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("code/cpp_engine", "code", "Ant-Game")]

from my_ai.az_intent.game_state_facade import GameStateFacade
from SDK.backend.model import Operation
from SDK.utils.constants import OperationType, SuperWeaponType, SUPER_WEAPON_STATS


LS = SuperWeaponType.LIGHTNING_STORM
COST = SUPER_WEAPON_STATS[LS].cost
PROBE = Operation(OperationType.USE_LIGHTNING_STORM, 9, 9)
ROW = re.compile(r"^\s*\[round (\d+)\] p([01])\([^)]+\) .*? -> \[(.*)\]$", re.M)
OP = re.compile(r"Operation\(op_type=<OperationType\.\w+: (\d+)>, arg0=(-?\d+), arg1=(-?\d+)\)")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(path, seed, a_seat):
    text = path.read_text(encoding="utf-8")
    results = re.findall(r"^\s*RESULT (seed=.*)$", text, re.M)
    check(len(results) == 1, "expected a single RESULT")
    result = dict(pair.split("=", 1) for pair in results[0].split() if "=" in pair)
    check(result["seed"] == str(seed) and result["verdict"] == "engine"
          and result["terminal"] == "True" and result["illegal"] == "0", "invalid result")
    side = int(result["engine_winner"])
    check(side in (0, 1) and result["winner_side"] == f"p{side}", "ambiguous winner")
    specs = re.findall(r"^\[bridge\] AI([01]) spec: .*?env=(.*)$", text, re.M)
    check([i for i, _ in specs] == ["0", "1"], "missing seat assignments")
    arms = [ast.literal_eval(v) for _, v in specs]
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    counts = [Counter(), Counter()]
    last = [None, None]
    short_since = [None, None]
    decisions = 0
    for r, seat, raw in ROW.findall(text):
        r, seat = int(r), int(seat)
        check((r, seat) == divmod(decisions, 2) and r == state.round_index
              and not state.terminal, f"unexpected decision at {r}/{seat}")
        decisions += 1
        ops = []
        if raw:
            match = OP.fullmatch(raw)
            check(match, f"expected one native operation or HOLD at {r}/{seat}")
            kind, x, y = map(int, match.groups())
            ops.append(Operation(OperationType(kind), x, y))
        t = int(ops[0].op_type) if ops else 0
        c = counts[seat]
        gold = int(state.coins[seat])
        cd = int(state.weapon_cooldowns[seat, LS])
        legal = state.can_apply_operation(seat, PROBE)
        check(legal == (cd == 0 and gold >= COST), f"lightning mask mismatch {r}/{seat}")
        c["decisions"] += 1
        c["gold"] += gold
        c["legal"] += legal
        c["build"] += t == 11
        c["sell"] += t == 13
        c["upgrade"] += t == 12
        if last[seat] is not None:
            # First decision off cooldown after each cast. Include incomplete
            # intervals if a game ends before the next cast.
            if r - last[seat] == SUPER_WEAPON_STATS[LS].cooldown:
                check(cd == 0, f"unexpected cooldown {r}/{seat}")
                c["expiry"] += 1
                c["short"] += gold < COST
                c["immediate"] += t == 21
                if gold < COST:
                    short_since[seat] = r
                    c["short_gold"] += gold
                    c["short_sell"] += t == 13
                    c["short_build"] += t == 11
            if cd == 0:
                c["poor"] += gold < COST
                c["skip"] += legal and t != 21
        if t == 21:
            check(legal, f"illegal cast {r}/{seat}")
            if short_since[seat] is not None:
                c["short_complete"] += 1
                c["short_delay"] += r - short_since[seat]
                short_since[seat] = None
            c["casts"] += 1
            if last[seat] is not None:
                c["interval"] += r - last[seat]
                c["gaps"] += 1
            else:
                c["first"] += r
                c["has_cast"] += 1
            last[seat] = r
        state.apply_operation_list(seat, ops)
        if t in (11, 12, 13):
            c["tower_net"] += gold - int(state.coins[seat])
        if seat == 1:
            state.advance_round()
    hp = [int(b.hp) for b in state.bases]
    check(state.terminal and decisions == 2 * int(result["rounds"])
          and hp == list(map(int, result["base_hp"].split(",")))
          and list(state.coins) == list(map(int, result["coins"].split(","))), "replay drift")
    for seat, c in enumerate(counts):
        c.update(games=1, wins=int(side == seat), hp=hp[seat] - hp[1-seat])
    return [(arms[i], counts[i]) for i in (a_seat, 1 - a_seat)]


# Ratios are computed over pooled observations, including within each bootstrap.
METRICS = [
    ("win_pct", "wins", "games", 100),
    ("hp_margin", "hp", "games", 1),
    ("rounds", "decisions", "games", 1),
    ("casts_per_1k", "casts", "decisions", 1000),
    ("first_cast_round_0based", "first", "has_cast", 1),
    ("cast_gap_rounds", "interval", "gaps", 1),
    ("mean_gold", "gold", "decisions", 1),
    ("short_at_expiry_pct", "short", "expiry", 100),
    ("gold_if_short_at_expiry", "short_gold", "short", 1),
    ("sell_if_short_at_expiry_pct", "short_sell", "short", 100),
    ("build_if_short_at_expiry_pct", "short_build", "short", 100),
    ("delay_if_short_completed", "short_delay", "short_complete", 1),
    ("cast_at_expiry_pct", "immediate", "expiry", 100),
    ("cast_if_legal_pct", "casts", "legal", 100),
    ("post_first_poor_cd0_per_1k", "poor", "decisions", 1000),
    ("post_first_skip_legal_per_1k", "skip", "decisions", 1000),
    ("build_per_1k", "build", "decisions", 1000),
    ("sell_or_downgrade_per_1k", "sell", "decisions", 1000),
    ("upgrade_per_1k", "upgrade", "decisions", 1000),
    ("tower_net_cost_per_1k", "tower_net", "decisions", 1000),
]


def summarize(directory, seeds, draws, rng_seed):
    names = {f"seed{k}_p{a}.log" for k in seeds for a in (0, 1)}
    actual = {p.name for p in directory.glob("seed*_p?.log")}
    check(names == actual, f"missing or extra logs: {sorted(names ^ actual)}")
    specs = None
    by_seed = []
    for k in seeds:
        games = []
        for a in (0, 1):
            path = directory / f"seed{k}_p{a}.log"
            try:
                match = replay(path, k, a)
            except Exception as exc:
                raise ValueError(f"{path}: {exc}") from exc
            env = [item[0] for item in match]
            if specs is None:
                specs = env
            check(env == specs, f"{path}: inconsistent A/B configs")
            games.append([item[1] for item in match])
        by_seed.append(games)
    keys = sorted({key for _, num, den, _ in METRICS for key in (num, den)})
    data = np.array([[[[arm[key] for key in keys] for arm in game] for game in pair]
                     for pair in by_seed], dtype=np.int64)
    # Keep both games and both players together on every draw.
    pair_totals = data.sum(axis=1)
    weights = np.random.default_rng(rng_seed).multinomial(
        len(seeds), np.full(len(seeds), 1 / len(seeds)), size=draws)
    resampled = (weights @ pair_totals.reshape(len(seeds), -1)).reshape(draws, 2, -1)
    totals = pair_totals.sum(axis=0)
    metrics = {}
    for name, numerator, denominator, scale in METRICS:
        i, j = keys.index(numerator), keys.index(denominator)
        with np.errstate(invalid="ignore"):
            values = scale * totals[:, i] / totals[:, j]
            samples = scale * resampled[:, :, i] / resampled[:, :, j]
        diffs = samples[:, 0] - samples[:, 1]
        valid = diffs[np.isfinite(diffs)]
        metrics[name] = dict(A=float(values[0]) if np.isfinite(values[0]) else None,
                             B=float(values[1]) if np.isfinite(values[1]) else None,
                             A_minus_B=float(values[0]-values[1]) if np.isfinite(values).all() else None,
                             delta_ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
                             valid_draws=len(valid))
    # A win rate is also useful on its own (A-B equals twice the edge over 50%).
    win_pct = 100 * resampled[:, 0, keys.index("wins")] / (2 * len(seeds))
    return dict(seeds=seeds, draws=draws, rng_seed=rng_seed, env_A_B=specs,
                totals_A_B=[dict(zip(keys, row.tolist())) for row in totals],
                A_wins_as_p0_p1=data[:, :, 0, keys.index("wins")].sum(axis=0).tolist(),
                A_win_pct_ci95=np.percentile(win_pct, [2.5, 97.5]).tolist(),
                A_hp_margin_ci95=np.percentile(resampled[:, 0, keys.index("hp")] /
                                              (2 * len(seeds)), [2.5, 97.5]).tolist(),
                metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--draws", type=int, default=50000)
    parser.add_argument("--rng-seed", type=int, default=14)
    args = parser.parse_args()
    check(args.draws > 0, "draws must be positive")
    if args.first_seed is not None and args.pairs is not None:
        seeds = list(range(args.first_seed, args.first_seed + args.pairs))
    elif args.first_seed is None and args.pairs is None:
        meta = json.loads((args.directory / "_progress.json").read_text(encoding="utf8"))
        seeds = sorted({g["seed"] for g in meta["games"].values()})
    else:
        parser.error("pass --first-seed and --pairs together")
    check(seeds, "no paired seeds found")
    print(json.dumps(summarize(args.directory, seeds, args.draws, args.rng_seed),
                     indent=2, allow_nan=False))
