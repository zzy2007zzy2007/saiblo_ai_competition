"""Compare opponent-lightning rollouts against fixed, strict terminal branches."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import time

import c032_lightning_timing as sources
from collect_c030_demolish_build_offline import score_action, setup_bridge
from smoke_c046_opponent_lightning_rollout import install

SALTS = (53, 59, 61)
VARIANTS = ("canonical_direct", "frequency_lightning")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_terminal(game, spec, log, action):
    p, rnd = spec["player"], spec["round"]
    raw = sources._parse_result(log.read_text(encoding="utf-8", errors="replace"))
    prefix, note = sources.c027._check_prefix(game, log, rnd, p)
    actual = sources.c027._trace_actions(log).get((rnd, p))
    if (raw is None or raw["seed"] != game["seed"] or raw["verdict"] != "engine" or not raw["terminal"]
            or raw["illegal"] != 0 or not prefix or actual != action):
        raise RuntimeError(f"Invalid terminal branch: {log}, result={raw}, prefix={note}, action={actual}")
    return raw["base_hp"][p] - raw["base_hp"][1 - p]


def fixed_roots(history):
    index = {game["source_path"]: game for game in sources._games()}
    timing = history / "c032_lightning_timing_20261210"
    roots = []
    for root in read(timing / "roots.json"):
        if (root["opponent"], root["family"]) != ("champion", "HOLD"):
            continue
        game = index[root["source_path"]]
        actions = [root["stock_action"], root["now_action"]]
        logs = [list(timing.glob(f"champion_batch*/raw/{root['id']}_{name}.log"))
                for name in ("stock", "now")]
        if any(len(paths) != 1 for paths in logs):
            raise RuntimeError(f"Expected two fresh champion terminal paths for {root['id']}: {logs}")
        actual = [checked_terminal(game, root, paths[0], action) for paths, action in zip(logs, actions)]
        roots.append((game, root, actions, actual))
    ru = history / "c031_rollout_policy_terminal_calibration_20261210/inventory.json"
    for root in read(ru)["roots"]:
        if not root["terminal_subset"]:
            continue
        labels = root["branch_labels"]
        game = index[labels["stock"]["branch_log"]]
        actions = [root[key] for key in ("stock_action", "runner_up_action", "outside_action")]
        actual = [checked_terminal(game, root, sources.ROOT / labels[key]["branch_log"], action)
                  for key, action in zip(("stock", "menu_runner_up", "outside_menu"), actions)]
        if actual != [root["source_final_hp_diff_c002"] + labels[key]["delta_terminal_hp"]
                      for key in ("stock", "menu_runner_up", "outside_menu")]:
            raise RuntimeError(f"Changed runner-up terminal labels at {root['id']}")
        roots.append((game, root, actions, actual))
    if Counter(r[0]["opponent"] for r in roots) != {"champion": 4, "runnerup": 12}:
        raise RuntimeError("Wrong frozen terminal inventory")
    return roots


def score_root(bridge, game, spec, actions, terminal_hp, rates):
    rnd, p, seed = spec["round"], spec["player"], spec["seed"]
    state = next(s for _, side, s in sources.c027.replay_decisions(game["path"], seed, {rnd}) if side == p)
    if sources.c027.state_fingerprint(state) != (spec["expected_state_sha256"], spec["engine_rng_state"]):
        raise RuntimeError(f"Wrong native state for {spec['id']}")
    searcher, _, _ = bridge.build_engine(seed, p)
    sources._source_stock(searcher, state, p, rnd, actions[0])
    scored = {}
    for name, arm_rates in zip(VARIANTS, ([0.0] * 3, rates)):
        searcher, _, _ = bridge.build_engine(seed, p)
        counts = Counter()
        install(searcher, arm_rates, counts)
        start = time.perf_counter()
        values = [[score_action(searcher, state, p, rnd, action, salt)[0] for salt in SALTS] for action in actions]
        q = list(map(mean, values))
        chosen = max(range(len(q)), key=q.__getitem__)
        differences = [(q[i] - q[j], terminal_hp[i] - terminal_hp[j])
                       for i, j in itertools.combinations(range(len(q)), 2) if abs(terminal_hp[i] - terminal_hp[j]) >= 3]
        scored[name] = {"q_by_salt": values, "mean_q": q, "chosen": chosen, "timing_s": time.perf_counter() - start,
                        "regret_hp": max(terminal_hp) - terminal_hp[chosen], "informative_pairs": len(differences),
                        "direction_hits": sum(0.5 if pred == 0 else float(pred * actual > 0)
                                              for pred, actual in differences), "counts": dict(counts)}
    return {"id": spec["id"], "opponent": game["opponent"], "seed": seed, "round": rnd, "player": p,
            "actions": actions, "terminal_hp": terminal_hp, "variants": scored}


def summarize(rows):
    summary = {}
    for opponent in ("champion", "runnerup"):
        cohort = [row for row in rows if row["opponent"] == opponent]
        summary[opponent] = {"roots": len(cohort), "choice_changes": sum(
            row["variants"][VARIANTS[0]]["chosen"] != row["variants"][VARIANTS[1]]["chosen"] for row in cohort)}
        for variant in VARIANTS:
            arms = [row["variants"][variant] for row in cohort]
            counts = sum((Counter(row["counts"]) for row in arms), Counter())
            summary[opponent][variant] = {"mean_regret_hp": mean(row["regret_hp"] for row in arms),
                                          "direction_hits": sum(row["direction_hits"] for row in arms),
                                          "pairs": sum(row["informative_pairs"] for row in arms),
                                          "seconds": sum(row["timing_s"] for row in arms), "counts": dict(counts)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    history = sources.ROOT / "training_history"
    roots = fixed_roots(history)
    specs = read(history / "c046_opponent_lightning_full_domain_20261210/summary.json")
    rates = {name: [spec["train_rates"][k] for k in ("direct", "one_refund", "two_refunds")]
             for name, spec in specs.items()}
    bridge, _ = setup_bridge()
    rows = []
    with (args.out_dir / "roots.jsonl").open("w", encoding="utf-8") as stream:
        for game, root, actions, actual in roots:
            row = score_root(bridge, game, root, actions, actual, rates[game["opponent"]])
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            rows.append(row)
            print(f"[{len(rows)}/{len(roots)}] {row['id']} actual={actual} "
                  f"choices={[arm['chosen'] for arm in row['variants'].values()]}", flush=True)
    summary = summarize(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
