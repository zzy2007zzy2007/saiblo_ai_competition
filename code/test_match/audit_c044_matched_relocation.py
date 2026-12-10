"""Compare C030 relocation scores above and below the frozen C043 gate."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from statistics import mean

import c032_lightning_timing as sources
from collect_c030_demolish_build_offline import _inventory_group_options, collect_root, setup_bridge, stage_of, tower_basic

SEED = 34044
METRICS = ("heldout_group_vs_best_single_hp", "heldout_group_vs_stock_hp")


def select_pairs(path):
    by_game = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["relocate"]:
            by_game[row["source_path"]].append(row)
    rng = random.Random(SEED)
    pairs = []
    missing = []
    for game, rows in sorted(by_game.items()):
        options = []
        low = [r for r in rows if not r["triggered"]]
        for high in (r for r in rows if r["triggered"]):
            rnd = high["round"]
            near = [r for r in low if r["hold"] == high["hold"] and r["round"] // 128 == rnd // 128
                    and abs(r["round"] - rnd) <= 24]
            if near:
                options.append((high, min(near, key=lambda r: (abs(r["round"] - rnd), r["round"]))))
        if options:
            high, low = rng.choice(options)
            pairs.append({"source_path": game, "opponent": high["opponent"], "triggered": high, "control": low})
        else:
            missing.append(game)
    return pairs, missing


def score_root(root, state, game, bridge, output):
    rnd, player = root["round"], root["player"]
    ops = game["actions"][rnd, player]
    basic = [tower for tower in state.towers_of(player) if tower_basic(tower)]
    unlock, already = _inventory_group_options(state, player, basic)
    row = {**root, "id": f"{root['opponent']}_{root['token']}_r{rnd}", "game": game["game"],
           "stage": stage_of(rnd), "source_action_family": "HOLD" if root["hold"] else "DOWNGRADE",
           "selection_stratum": "triggered" if root["triggered"] else "control", "logged_ops": ops,
           "source_c002_win": game["c002_win"], "has_cash_unlock_group": bool(unlock),
           "has_already_legal_group": bool(already)}
    start = time.perf_counter()
    try:
        result = collect_root(row, game, state, bridge, output)
    except RuntimeError as exc:
        return {**row, "valid": False, "reason": str(exc)}
    if not result["valid"]:
        return {**row, **result}
    detail = json.loads((output / f"{row['id']}.json").read_text(encoding="utf-8"))
    finalist = dict(zip(detail["finalist_indices"], detail["finalist_scores_hp"]))
    group = finalist[result["selected_action_indices"]["best_group"]]
    single = finalist[result["selected_action_indices"]["best_single"]]
    margins = [a - b for a, b in zip(group, single)]
    return {**row, **{key: result[key] for key in (*METRICS, "valid", "selected_actions", "best_group_unlock")},
            "candidate_count": len(result["action_candidates"]), "margins": margins,
            "all_salts_positive": all(gap > 0 for gap in margins), "wall_s": time.perf_counter() - start}


def summarize(results):
    report = {}
    for opponent in ("champion", "runnerup"):
        rows = [pair for pair in results if pair["opponent"] == opponent]
        pairs = [pair for pair in rows if pair["triggered"]["valid"] and pair["control"]["valid"]]
        stats = {"attempted_pairs": len(rows), "valid_pairs": len(pairs)}
        if pairs:
            for key in ("triggered", "control"):
                group = [pair[key] for pair in pairs]
                stats[key] = {metric: mean(row[metric] for row in group) for metric in (*METRICS, "wall_s", "candidate_count")}
                stats[key]["all_salts_positive"] = sum(row["all_salts_positive"] for row in group)
                stats[key]["positive_seats"] = sorted({row["player"] for row in group if row["all_salts_positive"]})
            stats["paired_difference"] = {metric: stats["triggered"][metric] - stats["control"][metric] for metric in METRICS}
        report[opponent] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    source = sources.ROOT / "training_history/c043_expert_group_trigger_20261210/m52_transfer/roots.jsonl"
    pairs, missing = select_pairs(source)
    (args.out_dir / "pairs.json").write_text(json.dumps({"pairs": pairs, "missing": missing}, indent=2), encoding="utf-8")
    games = {game["source_path"]: game for game in sources._games()}
    bridge, _ = setup_bridge()
    results = []
    with (args.out_dir / "paired_scores.jsonl").open("w", encoding="utf-8") as stream:
        for pair in pairs:
            game = games[pair["source_path"]]
            roots = {pair[key]["round"]: (key, pair[key]) for key in ("triggered", "control")}
            result = {"source_path": pair["source_path"], "opponent": pair["opponent"]}
            for rnd, player, state in sources.c027.replay_decisions(game["path"], game["seed"], set(roots)):
                if player == game["player"]:
                    key, root = roots[rnd]
                    result[key] = score_root(root, state, game, bridge, args.out_dir)
            results.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"[{len(results)}/{len(pairs)}] {pair['source_path']} "
                  f"high={result['triggered'].get(METRICS[0])} low={result['control'].get(METRICS[0])}", flush=True)
    summary = summarize(results)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
