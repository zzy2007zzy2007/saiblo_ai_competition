"""Audit one pressure-filtered exact-legal DOWNGRADE slot on frozen C002 roots."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "test_match"))
sys.path.insert(0, str(ROOT))

import collect_c002_downgrade_veto_build as c002  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402
from collect_c030_demolish_build_offline import score_action  # noqa: E402
import branch_c002_vs_runnerup as c027  # noqa: E402

ROOTS = ROOT / "training_history/c002_downgrade_veto_build_20261210/roots.json"
RAW = ROOT / "training_history/c002_downgrade_veto_build_20261210/raw.jsonl"
SALTS = (59, 61)
PRESSURE_THRESHOLD = 1.5


def _bundle_ops(bundles):
    return c027._bundle_ops(bundles)


def _candidate_downgrade(state, player: int, stock_menu: list[list[list[int]]], catalog):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    menu_ids = {int(op[1]) for bundle in stock_menu for op in bundle
                if int(op[0]) == int(OperationType.DOWNGRADE_TOWER)}
    audit = {"owned_towers": len(state.towers_of(player)), "exact_legal_towers": 0,
             "pressure_filtered_exact_legal_towers": 0, "outside_stock_menu_towers": 0,
             "ranked_candidates": []}
    ranked = []
    for tower in state.towers_of(player):
        tid, x, y = int(tower.tower_id), int(tower.x), int(tower.y)
        triple = [13, tid, -1]
        op = Operation(OperationType.DOWNGRADE_TOWER, tid, -1)
        cold_legal = bool(state._g.can_apply_cold(int(player), triple, []))
        sdk_legal = bool(state.can_apply_operation(int(player), op))
        if cold_legal != sdk_legal:
            raise RuntimeError(f"cold/SDK legality mismatch for DOWNGRADE {triple}: {cold_legal}/{sdk_legal}")
        if not cold_legal:
            continue
        audit["exact_legal_towers"] += 1
        pressure = float(catalog._local_enemy_pressure(state, int(player), x, y))
        if pressure <= PRESSURE_THRESHOLD:
            continue
        audit["pressure_filtered_exact_legal_towers"] += 1
        if tid in menu_ids:
            continue
        audit["outside_stock_menu_towers"] += 1
        refund = float(state.operation_income(int(player), op))
        slot = float(state.slot_priority(int(player), x, y))
        score = refund * 0.04 - slot * 0.3 - float(tower.level) * 3.0
        ranked.append({"op": triple, "tower_id": tid, "xy": [x, y], "refund": refund,
                       "slot_priority": slot, "level": int(tower.level), "pressure": pressure,
                       "pressure_filtered": True, "score": score})
    ranked.sort(key=lambda row: (-float(row["score"]), int(row["tower_id"])))
    audit["ranked_candidates"] = ranked
    audit["selected"] = ranked[0] if ranked else None
    return audit


def _score_full_menu(searcher, state, player: int, rnd: int, extra: list[int] | None):
    searcher.rollout_seed = 53
    searcher._decision_idx = int(rnd)
    if hasattr(searcher, "only_extra"):
        searcher.only_extra = False
    # ``extra`` is one operation triple.  The search API expects one bundle
    # containing that operation, preserving singleton indexing for salts.
    bundles = [tuple(tuple(int(v) for v in op) for op in [extra])] if extra else None
    result = searcher.search(state, int(player), temperature=1e-6, extra_bundles=bundles)
    ops = [_bundle_ops(bundle) for bundle in result.bundles]
    scores = [float(v) for v in searcher.last_scores]
    if len(ops) != len(scores) or not scores:
        raise RuntimeError("bundle/score mismatch in full menu scoring")
    if int(searcher.last_rollouts) != 64:
        raise RuntimeError(f"expected N64 per candidate, got last_rollouts={searcher.last_rollouts}")
    return ops, scores, _bundle_ops(result.chosen_bundle)


def _evaluate_root(bridge, catalog, game, archived, raw, state, smoke=False):
    from my_ai.az_intent.light_s1hp import s1hp_tiebreak
    from my_ai.az_intent import ppo_v3_pos as P

    player, rnd, seed = int(game["player"]), int(archived["round"]), int(game["seed"])
    searcher, _, _ = bridge.build_engine(seed, player)
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError("C047 engine is not N64/H16")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - .99) > 1e-10:
        raise RuntimeError("C047 G99 critic missing")
    menu = searcher.candidate_fn
    if (int(menu.topk_cls), int(menu.k_pos), menu.build_score) != (1, 8, "s1hp") or \
            int(P.S1HP_H) != 32 or s1hp_tiebreak() != "x":
        raise RuntimeError("C047 baseline C002 top1/KPOS8/S1HP-H32 config mismatch")
    probs = menu.class_probs(state, player)
    ranked_classes = sorted(probs.items(), key=lambda x: -float(x[1]))
    if not ranked_classes or int(ranked_classes[0][0]) != 16 or 0 not in probs:
        raise RuntimeError(f"frozen root top1/legal BUILD drift: {ranked_classes}")
    if archived.get("action") != [] or raw.get("stock_chosen") != []:
        raise RuntimeError("frozen C002 source action is no longer HOLD")

    stock_ops, stock_scores, stock_chosen = _score_full_menu(searcher, state, player, rnd, None)
    logged_ops = [[ [int(v) for v in op] for op in bundle] for bundle in raw["stock_menu"]]
    if stock_ops != logged_ops or stock_chosen != []:
        raise RuntimeError(f"C002 baseline menu/action drift: {stock_ops} chosen={stock_chosen}")
    logged_scores = [float(x) for x in raw["stock_scores_seed53_hp"]]
    if len(stock_scores) != len(logged_scores) or any(abs(a-b) > 1e-8 for a,b in zip(stock_scores, logged_scores)):
        raise RuntimeError(f"C002 seed53 score drift at {raw['id']}: {stock_scores} != {logged_scores}")

    downgrade_audit = _candidate_downgrade(state, player, stock_ops, catalog)
    build_triple = [int(v) for v in raw["build_s1hp_h32_rank1_ops"]]
    if not bool(state._g.can_apply_cold(player, build_triple, [])) or \
            not state.can_apply_operation(player, P._pos_to_operation(tuple(build_triple))):
        raise RuntimeError(f"frozen BUILD baseline is not exact legal: {build_triple}")
    build_positions = menu.positions(state, player, 0)
    first_op = P._pos_to_operation(tuple(build_positions[0])) if build_positions else None
    if first_op is None or [int(first_op.op_type), int(first_op.arg0), int(first_op.arg1)] != build_triple:
        raise RuntimeError(f"S1HP BUILD first-legal baseline changed: {build_triple}")

    selected = downgrade_audit["selected"]
    augmented = {}
    if selected is not None:
        aug_ops, aug_scores, aug_chosen = _score_full_menu(searcher, state, player, rnd, selected["op"])
        if aug_ops[:-1] != stock_ops or aug_ops[-1] != [selected["op"]]:
            raise RuntimeError(f"DOWNGRADE injection changed old menu/order at {raw['id']}")
        if len(aug_scores) != len(stock_scores) + 1 or any(
                abs(a - b) > 1e-8 for a, b in zip(stock_scores, aug_scores[:-1])):
            raise RuntimeError(f"DOWNGRADE injection changed old seed53 scores at {raw['id']}")
        augmented["downgrade"] = {"ops": [selected["op"]], "score_seed53": aug_scores[-1],
                                   "adopted_seed53": aug_chosen == [selected["op"]],
                                   "old_menu_scores_identical": True,
                                   "candidate_count": len(aug_ops), "rollouts": 64}
    build_aug_ops, build_aug_scores, build_aug_chosen = _score_full_menu(
        searcher, state, player, rnd, build_triple)
    if build_aug_ops[:-1] != stock_ops or build_aug_ops[-1] != [build_triple]:
        raise RuntimeError(f"BUILD injection changed old menu/order at {raw['id']}")
    if len(build_aug_scores) != len(stock_scores) + 1 or any(
            abs(a - b) > 1e-8 for a, b in zip(stock_scores, build_aug_scores[:-1])):
        raise RuntimeError(f"BUILD injection changed old seed53 scores at {raw['id']}")
    logged_build_score = float(raw["build_score_seed53_augmented_hp"])
    if abs(build_aug_scores[-1] - logged_build_score) > 1e-8:
        raise RuntimeError(f"BUILD seed53 score drift at {raw['id']}")
    augmented["build"] = {"ops": [build_triple], "score_seed53": build_aug_scores[-1],
                           "adopted_seed53": build_aug_chosen == [build_triple],
                           "old_menu_scores_identical": True,
                           "candidate_count": len(build_aug_ops), "rollouts": 64}

    paired_scores = {}
    if selected is not None:
        for salt in SALTS:
            action_scores = {}
            for name, ops in (("HOLD", []), ("DOWNGRADE", [selected["op"]]), ("BUILD", [build_triple])):
                score, elapsed, nodes = score_action(searcher, state, player, rnd, ops, salt, lightweight_menu=True)
                action_scores[name] = {"score_hp": score, "elapsed_s": elapsed, "nodes": nodes}
            # Cross-check the archived HOLD/BUILD control against this exact N64/H16 replay.
            old = raw["diagnostic_equal_n_common_random_by_action"][str(salt)]
            for name in ("HOLD", "BUILD"):
                if abs(float(old[name]) - float(action_scores[name]["score_hp"])) > 1e-7:
                    raise RuntimeError(f"salt{salt} {name} score drift at {raw['id']}")
            action_scores["DOWNGRADE_minus_HOLD"] = action_scores["DOWNGRADE"]["score_hp"] - action_scores["HOLD"]["score_hp"]
            action_scores["BUILD_minus_HOLD"] = action_scores["BUILD"]["score_hp"] - action_scores["HOLD"]["score_hp"]
            action_scores["DOWNGRADE_minus_BUILD"] = action_scores["DOWNGRADE"]["score_hp"] - action_scores["BUILD"]["score_hp"]
            paired_scores[str(salt)] = action_scores

    return {"id": raw["id"], "opponent": str(archived["opponent"]), "seed": seed,
            "split": str(archived["split"]), "source_path": str(archived["source_path"]),
            "round": rnd, "player": player, "top1_class": 16, "top1_prob": float(ranked_classes[0][1]),
            "stock_menu": stock_ops, "stock_scores_seed53_hp": stock_scores,
            "stock_chosen": stock_chosen, "stock_hold_score_seed53_hp": stock_scores[stock_ops.index([])],
            "exact_legal_downgrade_inventory": downgrade_audit, "build_baseline_ops": [build_triple],
            "augmented": augmented, "paired_salt_scores": paired_scores,
            "both_extras_available": selected is not None, "candidate_selection_rule":
            "among exact-cold-legal owned-tower DOWNGRADEs with local_enemy_pressure>1.5 and absent from stock menu, maximize refund*.04-slot_priority*.3-level*3, then minimum tower_id",
            "config": {"N": 64, "H": 16, "gamma": float(critic.gamma), "menu": "C002 top1/KPOS8, BUILD S1HP H32",
                       "salts": list(SALTS), "pressure_threshold": PRESSURE_THRESHOLD}}


def summarize(rows):
    out = {}
    for opponent in ("champion", "runnerup"):
        cohort = [r for r in rows if r["opponent"] == opponent]
        paired = [r for r in cohort if r["both_extras_available"]]
        d_roots = [r for r in cohort if r["augmented"].get("downgrade")]
        by_salt = {}
        for salt in map(str, SALTS):
            ds = [r["paired_salt_scores"][salt]["DOWNGRADE_minus_HOLD"] for r in d_roots]
            bs = [r["paired_salt_scores"][salt]["BUILD_minus_HOLD"] for r in d_roots]
            db = [r["paired_salt_scores"][salt]["DOWNGRADE_minus_BUILD"] for r in paired]
            by_salt[salt] = {"n_downgrade": len(ds), "mean_downgrade_minus_hold_hp": mean(ds) if ds else None,
                             "downgrade_beats_hold": sum(x > 0 for x in ds),
                             "n_both_available": len(db),
                             "mean_downgrade_minus_build_hp_both_available": mean(db) if db else None,
                             "downgrade_beats_build": sum(x > 0 for x in db),
                             "n_build": len(bs), "mean_build_minus_hold_hp": mean(bs) if bs else None}
        by_d = [all(r["paired_salt_scores"][str(s)]["DOWNGRADE_minus_HOLD"] > 0 for s in SALTS)
                for r in d_roots]
        by_b = [all(r["paired_salt_scores"][str(s)]["BUILD_minus_HOLD"] > 0 for s in SALTS)
                for r in paired]
        by_db = [all(r["paired_salt_scores"][str(s)]["DOWNGRADE_minus_BUILD"] > 0 for s in SALTS)
                 for r in paired]
        inventory = {key: sum(int(r["exact_legal_downgrade_inventory"][key]) for r in cohort)
                     for key in ("owned_towers", "exact_legal_towers", "pressure_filtered_exact_legal_towers",
                                 "outside_stock_menu_towers")}
        out[opponent] = {"roots": len(cohort), "pressure_filtered_extra_available": len(d_roots),
                         "both_extras_available": len(paired), "downgrade_adopted_seed53": sum(
                             r["augmented"]["downgrade"]["adopted_seed53"] for r in d_roots),
                         "build_adopted_seed53": sum(r["augmented"]["build"]["adopted_seed53"] for r in cohort),
                         "downgrade_positive_both_salts_vs_hold": sum(by_d),
                         "build_positive_both_salts_vs_hold": sum(by_b),
                         "downgrade_beats_build_both_salts": sum(by_db),
                         "mean_downgrade_seed53_hp": mean(r["augmented"]["downgrade"]["score_seed53"] for r in d_roots) if d_roots else None,
                         "mean_build_seed53_hp": mean(r["augmented"]["build"]["score_seed53"] for r in cohort) if cohort else None,
                         "inventory": inventory, "by_salt": by_salt,
                         "candidate_absence_reasons": dict(Counter(
                             "no_filtered_exact_legal_outside_menu" if not r["both_extras_available"] else "available"
                             for r in cohort))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=False)
    roots = json.loads(ROOTS.read_text(encoding="utf-8"))
    raw_rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line]
    if len(roots) != 64 or len(raw_rows) != 64:
        raise RuntimeError(f"C047 frozen input size changed roots={len(roots)} raw={len(raw_rows)}")
    raw_by_id = {r["id"]: r for r in raw_rows}
    if set(raw_by_id) != {r["root_id"] for r in roots}:
        raise RuntimeError("C047 root/raw identities differ")
    roots = sorted(roots, key=lambda r: (r["opponent"], int(r["seed"]), int(r["player"]), int(r["round"])))
    games = {(g["source_group"], g["game"]): g for g in c032._games()}
    bridge = c002.setup_bridge()
    from SDK.utils.actions import ActionCatalog
    catalog = ActionCatalog(max_actions=96)
    if args.smoke:
        # Exercise the injected-candidate path in smoke mode. Select the first
        # frozen root with a pressure-filtered, exact-legal tower outside stock.
        smoke_root = None
        for archived in roots:
            game = games[tuple(archived["game_key"])]
            rnd, player = int(archived["round"]), int(archived["player"])
            for rr, pp, state in c027.replay_decisions(Path(game["path"]), int(game["seed"]), {rnd}):
                if int(rr) == rnd and int(pp) == player:
                    raw = raw_by_id[archived["root_id"]]
                    if _candidate_downgrade(state, player, raw["stock_menu"], catalog)["selected"]:
                        smoke_root = archived
                    break
            if smoke_root is not None:
                break
        roots = [smoke_root] if smoke_root is not None else roots[:1]
    results = []
    started = time.perf_counter()
    for i, archived in enumerate(roots, 1):
        game = games[tuple(archived["game_key"])]
        rnd, player = int(archived["round"]), int(archived["player"])
        found = None
        for rr, pp, state in c027.replay_decisions(Path(game["path"]), int(game["seed"]), {rnd}):
            if int(rr) == rnd and int(pp) == player:
                found = state
                break
        if found is None:
            raise RuntimeError(f"C047 root state not found {archived['root_id']}")
        row = _evaluate_root(bridge, catalog, game, archived, raw_by_id[archived["root_id"]], found,
                             smoke=args.smoke)
        results.append(row)
        selected = row["exact_legal_downgrade_inventory"]["selected"]
        print(f"[root {i}/{len(roots)}] {row['id']} down={'none' if selected is None else selected['op']} "
              f"pressure={None if selected is None else round(selected['pressure'],3)} "
              f"paired={row['both_extras_available']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        with (out_dir / "roots.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    summary = {"plan": "docs/plan_c047_exact_legal_downgrade_slot_20261210.md",
               "smoke": bool(args.smoke), "roots": len(results), "expected_roots": 64,
               "source_roots": str(ROOTS.relative_to(ROOT)), "source_raw": str(RAW.relative_to(ROOT)),
               "runtime_s": time.perf_counter() - started, "n64_h16_g99": True,
               "extra_action_scoring": "actual C002 Flat N64/H16/G99 with singleton candidate index zero and paired salts 59/61",
               "seed53_full_menu": "stock plus one extra; old bundle ordering and all old scores asserted unchanged",
               "summary_by_opponent": summarize(results)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
