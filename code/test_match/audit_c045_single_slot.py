"""Audit C036's fixed single-slot proposals on the same roots as C044."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import c032_lightning_timing as sources
from collect_c030_demolish_build_offline import score_action
from smoke_c036_macro_proposal import MODEL, MODEL_SHA, _setup

MODES = ("learned", "build_first")


def audit_root(bridge, menus, state, game, rnd, player, c044):
    searcher, _, _ = bridge.build_engine(game["seed"], player)
    base = sources._source_stock(searcher, state, player, rnd, game["actions"][rnd, player])
    original_menu = searcher.candidate_fn
    probs = original_menu.class_probs(state, player)
    first = max(probs, key=probs.get)
    result = {"seed": game["seed"], "player": player, "round": rnd, "source": game["source_path"],
              "opponent": game["opponent"], "top1_class": first, "stock": base["action"], "arms": {}}
    if first not in (16, 23):
        return result
    for mode, menu in menus.items():
        searcher.candidate_fn = menu
        searcher._decision_idx = rnd
        trial = searcher.search(state, player, temperature=1e-6)
        decoded = [sources.c027._bundle_ops(bundle) for bundle in trial.bundles]
        n = len(base["menu"])
        if decoded[:n] != base["menu"] or list(searcher.last_scores[:n]) != base["scores"] or len(decoded) not in (n, n + 1):
            raise RuntimeError(f"{mode} altered C002 candidates or scores at r{rnd} p{player}")
        extra = decoded[n] if len(decoded) > n else None
        if extra is not None and (len(extra) != 1 or not sources.c027._is_legal(state, player, extra[0])):
            raise RuntimeError(f"{mode} emitted invalid extra at r{rnd} p{player}")
        result["arms"][mode] = {
            "extra": extra, "adopted": extra is not None and trial.chosen_index == n,
            "selected_class": menu.last_macro_extra.get("selected_class") if extra else None,
            "matches_c044_best_single": extra is not None and extra == c044["selected_actions"]["best_single"],
        }
    searcher.candidate_fn = original_menu
    for salt in (59, 61):
        compared = {json.dumps(base["action"]): score_action(searcher, state, player, rnd, base["action"], salt)[0]}
        for arm in result["arms"].values():
            extra = arm["extra"]
            if extra is None:
                continue
            key = json.dumps(extra)
            if key not in compared:
                compared[key] = score_action(searcher, state, player, rnd, extra, salt)[0]
            arm.setdefault("heldout_gaps_hp", []).append(compared[key] - compared[json.dumps(base["action"])])
    return result


def summarize(rows):
    totals = {}
    for opponent in ("champion", "runnerup"):
        cohort = [row for row in rows if row["opponent"] == opponent]
        eligible = [row for row in cohort if row["arms"]]
        paired = [row for row in eligible if all(arm["extra"] for arm in row["arms"].values())]
        report = {"roots": len(cohort), "eligible": len(eligible), "same_extra": sum(
            row["arms"]["learned"]["extra"] == row["arms"]["build_first"]["extra"] for row in paired),
            "both_have_extra": len(paired), "top1_classes": dict(Counter(row["top1_class"] for row in cohort))}
        for mode in MODES:
            arms = [row["arms"][mode] for row in eligible if row["arms"][mode]["extra"] is not None]
            report[mode] = {"n": len(arms), "adopted": sum(x["adopted"] for x in arms),
                            "matched_c044_best_single": sum(x["matches_c044_best_single"] for x in arms),
                            "mean_heldout_gain_hp": mean(mean(x["heldout_gaps_hp"]) for x in arms) if arms else None,
                            "positive_both_salts": sum(min(x["heldout_gaps_hp"]) > 0 for x in arms),
                            "classes": dict(Counter(x["selected_class"] for x in arms))}
        totals[opponent] = report
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    source = sources.ROOT / "training_history/c044_matched_relocation_20261210/checked/paired_scores.jsonl"
    pairs = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if len(pairs) != 14:
        raise RuntimeError(f"Expected 14 frozen C044 pairs, got {len(pairs)}")
    index = {game["source_path"]: game for game in sources._games()}
    bridge = _setup()
    from pos_menu_ppo import PpoMenu
    menus = {mode: PpoMenu("training_history/ppo_v3_e3_long/iter0150.pt", topk_cls=1, k_pos=8,
                          build_score="s1hp", macro_extra_mode=mode, macro_extra_ckpt=MODEL,
                          macro_extra_sha256=MODEL_SHA) for mode in MODES}
    rows = []
    with (args.out_dir / "roots.jsonl").open("w", encoding="utf-8") as stream:
        for pair in pairs:
            game = index[pair["source_path"]]
            target = {pair[key]["round"]: pair[key] for key in ("triggered", "control")}
            for rnd, player, state in sources.c027.replay_decisions(game["path"], game["seed"], set(target)):
                if player == game["player"]:
                    row = audit_root(bridge, menus, state, game, rnd, player, target[rnd])
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
                    print(f"[{len(rows)}/28] {game['token']} r{rnd} p{player} cls={row['top1_class']} "
                          f"extras={[arm['extra'] for arm in row['arms'].values()]}", flush=True)
    if len(rows) != 28:
        raise RuntimeError("Incomplete C045 replay")
    summary = summarize(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
