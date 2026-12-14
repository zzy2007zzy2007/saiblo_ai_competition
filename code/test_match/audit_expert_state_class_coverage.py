#!/usr/bin/env python3
"""Read-only M52 masked macro-class coverage on archived expert states."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "training_history" / "expert_state_class_coverage_20261210"
SPLIT_MANIFEST = ROOT / "training_history" / "expert_single_actions_20261210_catalog" / "manifest.json"
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402


def _map_action_families(triples: list[list[int]], state, player: int) -> tuple[list[int], list[str]]:
    """Map each logged operation to its semantic M52 macro class; never map unknown to HOLD."""
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.utils.constants import OperationType

    out: list[int] = []
    failures: list[str] = []
    super_map = {21: 17, 22: 18, 23: 19, 24: 20}
    for index, triple in enumerate(triples):
        op_type, arg0, arg1 = map(int, triple)
        if op_type == int(OperationType.BUILD_TOWER):
            cls = 0
        elif op_type == int(OperationType.UPGRADE_TOWER):
            cls = P.tower_type_to_class().get(arg1)
            if cls is None:
                failures.append(f"op{index}:unknown_upgrade_target:{arg1}")
        elif op_type == int(OperationType.DOWNGRADE_TOWER):
            cls = 16
        elif op_type in super_map:
            cls = super_map[op_type]
        elif op_type == int(OperationType.UPGRADE_GENERATION_SPEED):
            cls = 21
        elif op_type == int(OperationType.UPGRADE_GENERATED_ANT):
            cls = 22
        else:
            cls = None
            failures.append(f"op{index}:unmapped_op_type:{op_type}")
        if cls is not None:
            out.append(int(cls))
    if not triples:
        return [23], []
    return sorted(set(out)), failures


def _seed_split(seed_to_split: dict[str, str], seed: int) -> str:
    try:
        return seed_to_split[str(int(seed))]
    except KeyError as exc:
        raise RuntimeError(f"seed {seed} missing from frozen expert split") from exc


def _cluster_ci(subset: list[dict], metric: str, replicates: int = 5000) -> list[float] | None:
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in subset:
        by_seed[int(row["seed"])].append(row)
    seeds = sorted(by_seed)
    if len(seeds) < 2:
        return None
    def hit(row: dict) -> bool:
        if metric == "top1":
            return row["top1"] in row["semantic_families"]
        if metric == "top2":
            return any(c in row["semantic_families"] for c in row["top2"])
        if metric == "top3":
            return any(c in row["semantic_families"] for c in row["top3"])
        if metric == "frequency":
            return row["frequency_top1"] in row["semantic_families"]
        if metric == "frequency_nonhold_prior":
            return row["frequency_top1_nonhold_prior"] in row["semantic_families"]
        if metric == "mask":
            return bool(row["teacher_all_legal"])
        raise ValueError(metric)

    positives = np.asarray([sum(hit(row) for row in by_seed[seed]) for seed in seeds], dtype=np.float64)
    totals = np.asarray([len(by_seed[seed]) for seed in seeds], dtype=np.float64)
    rng = np.random.default_rng(20261210)
    sampled = rng.integers(0, len(seeds), size=(replicates, len(seeds)))
    draws = positives[sampled].sum(axis=1) / totals[sampled].sum(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _summarize(rows: list[dict], train_counts: dict[str, Counter]) -> dict:
    result: dict = {"by_opponent_split": {}, "by_opponent_split_family": {},
                    "c002_veto": {}, "translation": {}, "directed_disagreements": {}}
    opponents = sorted({r["opponent"] for r in rows})
    splits = sorted({r["split"] for r in rows})
    for opponent in opponents:
        for split in splits:
            group = [r for r in rows if r["opponent"] == opponent and r["split"] == split
                     and r["actor_role"] == "expert"]
            if not group:
                continue
            stats = {}
            for label, subset in (("all_decisions", [r for r in group if r["translation_complete"]]),
                                  ("single_op", [r for r in group if r["decision_kind"] == "single"
                                                  and r["translation_complete"]]),
                                  ("multi_op", [r for r in group if r["decision_kind"] == "multi"
                                                 and r["translation_complete"]]),
                                  ("all_decisions_no_hold", [r for r in group
                                                              if r["translation_complete"]
                                                              and r["decision_kind"] != "hold"])):
                if subset:
                    stats[label] = _score_rows(
                        subset, with_ci=(split == "locked_test" and label in
                                         ("single_op", "all_decisions", "all_decisions_no_hold")))
            result["by_opponent_split"][f"{opponent}/{split}"] = stats
            for cls in sorted({c for r in group for c in r["semantic_families"]}):
                subset = [r for r in group if r["translation_complete"]
                          and ((r["decision_kind"] == "single" and r["semantic_families"] == [cls])
                               or (r["decision_kind"] == "hold" and cls == 23))]
                if subset:
                    result["by_opponent_split_family"][f"{opponent}/{split}/class_{cls}"] = {
                        "n": len(subset), **_score_rows(subset, with_ci=False),
                    }
                single = [r for r in group if r["decision_kind"] == "single"
                          and r["translation_complete"] and r["semantic_families"] == [cls]]
                if single:
                    top1_counts = Counter(int(r["top1"]) for r in single)
                    top1_top2_build = sum(r["top1"] == 23 and len(r["top2"]) > 1 and r["top2"][1] == 0
                                          for r in single)
                    result["directed_disagreements"][f"{opponent}/{split}/teacher_class_{cls}"] = {
                        "n": len(single),
                        "m52_top1_hits_teacher": top1_counts.get(cls, 0),
                        "m52_top1_predicted_class_counts": {str(k): int(v) for k, v in sorted(top1_counts.items())},
                        "m52_top2_hits_teacher": sum(cls in r["top2"] for r in single),
                        "m52_top3_hits_teacher": sum(r["teacher_best_rank"] is not None
                                                     and r["teacher_best_rank"] <= 3 for r in single),
                        "rank_1_2_3_4plus": {
                            str(rank): sum(r["teacher_best_rank"] == rank for r in single)
                            for rank in (1, 2, 3)
                        } | {"4+": sum(r["teacher_best_rank"] is not None
                                        and r["teacher_best_rank"] >= 4 for r in single)},
                        "c022_hold_top1_runnerup_build_gate": top1_top2_build,
                    }

    for opponent in opponents:
        group = [r for r in rows if r["opponent"] == opponent and r["actor_role"] == "expert"]
        result["translation"][opponent] = {
            "decisions": len(group),
            "hold": sum(r["decision_kind"] == "hold" for r in group),
            "single": sum(r["decision_kind"] == "single" for r in group),
            "multi": sum(r["decision_kind"] == "multi" for r in group),
            "translation_complete": sum(r["translation_complete"] for r in group),
            "partial_translation": sum(r["decision_kind"] == "multi" and r["semantic_families"]
                                        and not r["translation_complete"] for r in group),
            "translation_failed": sum(not r["translation_complete"] for r in group),
            "family_unavailable_in_m52_mask": sum(not r["teacher_all_legal"] for r in group
                                                   if r["translation_complete"]),
        }
    for opponent in opponents:
        group = [r for r in rows if r["opponent"] == opponent and r["actor_role"] == "c002"]
        if not group:
            continue
        total = len(group)
        result["c002_veto"][opponent] = {
            "decisions": total,
            "actual_hold": sum(r["decision_kind"] == "hold" for r in group),
            "top1_hold": sum(r["top1"] == 23 for r in group),
            "top1_hold_actual_nonhold": sum(r["top1"] == 23 and r["decision_kind"] != "hold" for r in group),
            "top1_nonhold_actual_hold_veto": sum(r["top1"] != 23 and r["decision_kind"] == "hold" for r in group),
            "top1_downgrade_actual_hold": sum(r["top1"] == 16 and r["decision_kind"] == "hold" for r in group),
            "top1_downgrade_hold_with_build_legal": sum(r["top1"] == 16 and r["decision_kind"] == "hold"
                                                         and 0 in r["legal_classes"] for r in group),
            "top1_in_actual_family_set": sum(r["top1"] in r["semantic_families"] for r in group),
            "actual_family_translated": sum(r["translation_complete"] for r in group),
            "action_translation_failures": sum(not r["translation_complete"] for r in group),
            "veto_rate_given_nonhold_top1": (sum(r["top1"] != 23 and r["decision_kind"] == "hold" for r in group)
                                               / max(1, sum(r["top1"] != 23 for r in group))),
            "split_counts": dict(Counter(r["split"] for r in group)),
            "by_seat": {
                str(seat): {
                    "decisions": sum(r["player"] == seat for r in group),
                    "top1_nonhold_actual_hold_veto": sum(r["player"] == seat and r["top1"] != 23
                                                          and r["decision_kind"] == "hold" for r in group),
                    "top1_downgrade_hold_with_build_legal": sum(r["player"] == seat and r["top1"] == 16
                                                                 and r["decision_kind"] == "hold"
                                                                 and 0 in r["legal_classes"] for r in group),
                }
                for seat in (0, 1)
            },
            "by_split": {
                split: {
                    "decisions": sum(r["split"] == split for r in group),
                    "top1_nonhold_decisions": sum(r["split"] == split and r["top1"] != 23 for r in group),
                    "top1_nonhold_actual_hold_veto": sum(r["split"] == split and r["top1"] != 23
                                                          and r["decision_kind"] == "hold" for r in group),
                    "veto_rate_given_nonhold_top1": (
                        sum(r["split"] == split and r["top1"] != 23 and r["decision_kind"] == "hold"
                            for r in group)
                        / max(1, sum(r["split"] == split and r["top1"] != 23 for r in group))),
                    "top1_downgrade_actual_hold_build_legal": sum(
                        r["split"] == split and r["top1"] == 16 and r["decision_kind"] == "hold"
                        and 0 in r["legal_classes"] for r in group),
                }
                for split in splits
            },
        }
    result["train_only_frequency_counts"] = {
        opponent: {str(k): int(v) for k, v in sorted(counts.items())}
        for opponent, counts in train_counts.items()
    }
    return result


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(float(x) for x in values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def _score_rows(evaluated: list[dict], *, with_ci: bool = False) -> dict:
    n = len(evaluated)
    return {
        "masked_family_available_n": sum(bool(r["teacher_all_legal"]) for r in evaluated),
        "masked_family_available_rate": sum(bool(r["teacher_all_legal"]) for r in evaluated) / n,
        "m52_top1_any_family_hit": sum(r["top1"] in r["semantic_families"] for r in evaluated) / n,
        "m52_top2_any_family_hit": sum(any(c in r["semantic_families"] for c in r["top2"])
                                        for r in evaluated) / n,
        "m52_top3_any_family_hit": sum(any(c in r["semantic_families"] for c in r["top3"])
                                        for r in evaluated) / n,
        "m52_top1_all_families_hit": sum(set(r["semantic_families"]).issubset({r["top1"]})
                                          for r in evaluated) / n,
        "frequency_top1_any_family_hit": sum(r["frequency_top1"] in r["semantic_families"]
                                              for r in evaluated) / n,
        "frequency_top1_nonhold_prior_any_family_hit": sum(r["frequency_top1_nonhold_prior"] in r["semantic_families"]
                                                    for r in evaluated) / n,
        "frequency_top2_any_family_hit": sum(any(c in r["semantic_families"] for c in r["frequency_top2"])
                                             for r in evaluated) / n,
        "m52_top1_margin_mean": sum(r["top1_margin"] for r in evaluated) / n,
        "m52_top1_margin_median": _median([r["top1_margin"] for r in evaluated]),
        "teacher_best_prob_mean": sum(r["teacher_best_prob"] for r in evaluated) / n,
        "top1_minus_teacher_best_prob_mean": sum(r["top1_prob"] - r["teacher_best_prob"]
                                                  for r in evaluated) / n,
        "teacher_rank_median": _median([r["teacher_best_rank"] for r in evaluated]),
        "seed_count": len({r["seed"] for r in evaluated}),
        "seeds": sorted({r["seed"] for r in evaluated}),
        "m52_top1_seed_cluster_95ci": _cluster_ci(evaluated, "top1") if with_ci else None,
        "m52_top2_seed_cluster_95ci": _cluster_ci(evaluated, "top2") if with_ci else None,
        "m52_top3_seed_cluster_95ci": _cluster_ci(evaluated, "top3") if with_ci else None,
        "frequency_top1_seed_cluster_95ci": _cluster_ci(evaluated, "frequency") if with_ci else None,
        "frequency_top1_nonhold_prior_seed_cluster_95ci": _cluster_ci(evaluated, "frequency_nonhold_prior") if with_ci else None,
        "mask_seed_cluster_95ci": _cluster_ci(evaluated, "mask") if with_ci else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--limit-games", type=int, default=0, help="diagnostic smoke only; 0 means full cohort")
    ap.add_argument("--from-raw", default="", help="recompute aggregate summary from an existing raw.jsonl")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if not args.from_raw and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep this CPU-only and bounded even when launched from another shell.
    os.environ["AZAI_TORCH_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("AZAI_LEAF_CRITIC_CKPT", "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")
    os.environ.setdefault("AZAI_LEAF_CRITIC_GAMMA", "0.99")
    os.environ.setdefault("AZAI_LEAF_CRITIC_HP_SCALE", "1.0")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    seed_to_split = manifest["seed_split"]["seed_to_split"]
    if args.from_raw:
        raw_file = Path(args.from_raw)
        if not raw_file.is_absolute():
            raw_file = ROOT / raw_file
        rows = [json.loads(line) for line in raw_file.read_text(encoding="utf-8").splitlines() if line]
        train_counts: dict[str, Counter] = defaultdict(Counter)
        for row in rows:
            if "top3" not in row:
                row["top3"] = [int(c) for c in row["legal_classes"][:3]]
            if row["actor_role"] == "expert" and row["split"] == "train" and row["translation_complete"]:
                for family in row["semantic_families"]:
                    train_counts[row["opponent"]][int(family)] += 1
        for row in rows:
            counts = train_counts[row["opponent"]]
            frequency_rank = sorted(row["legal_classes"], key=lambda c: (-counts[int(c)], int(c)))
            row["frequency_top1"] = int(frequency_rank[0]) if frequency_rank else None
            row["frequency_top2"] = [int(x) for x in frequency_rank[:2]]
            nonhold_prior = sorted(row["legal_classes"],
                                   key=lambda c: (-(0 if int(c) == 23 else counts[int(c)]), int(c)))
            row["frequency_top1_nonhold_prior"] = int(nonhold_prior[0]) if nonhold_prior else None
            row["frequency_top2_nonhold_prior"] = [int(x) for x in nonhold_prior[:2]]
        summary = _summarize(rows, train_counts)
        summary.update({
            "schema_version": 1,
            "tool": "code/test_match/audit_expert_state_class_coverage.py",
            "split_algorithm": manifest["seed_split"]["algorithm"],
            "seed_to_split": seed_to_split,
            "source_games": len({(r["opponent"], r["seed"], r["game"]) for r in rows}),
            "decision_rows": len(rows),
            "raw_jsonl": str(raw_file.relative_to(ROOT)),
            "limitations": [
                "Teacher family coverage is behavior imitation, not action value or strength.",
                "The locked-test seed groups are small and labels were previously examined in the single-op proposal audit.",
                "Top-k coverage treats any family in a multi-op action block as a hit; it does not reconstruct within-block sequencing.",
                "The C002 census compares logged action families to current masked class probabilities; no N64/H16 stock search replay was run.",
            ],
        })
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[summary] rows={len(rows)} raw={raw_file}", flush=True)
        for key, value in summary["by_opponent_split"].items():
            print(f"[metric] {key} {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}", flush=True)
        print(f"[directed] {json.dumps(summary['directed_disagreements'], ensure_ascii=False, separators=(',', ':'))}", flush=True)
        print(f"[c002_veto] {json.dumps(summary['c002_veto'], ensure_ascii=False, separators=(',', ':'))}", flush=True)
        print(f"[translation] {json.dumps(summary['translation'], ensure_ascii=False, separators=(',', ':'))}", flush=True)
        return 0
    bridge = c032._setup_bridge()
    games = c032._games()
    if args.limit_games:
        games = games[:int(args.limit_games)]
    rows: list[dict] = []
    train_counts: dict[str, Counter] = defaultdict(Counter)
    started = time.monotonic()
    print(f"[inventory] games={len(games)} split={manifest['seed_split']['algorithm']} "
          "torch_threads=1 workers=1", flush=True)
    for game_index, game in enumerate(games, start=1):
        seed = int(game["seed"])
        split = _seed_split(seed_to_split, seed)
        c002_player = int(game["player"])
        expert_player = 1 - c002_player
        searcher, _, _ = bridge.build_engine(seed, c002_player)
        menu = searcher.candidate_fn
        if menu is None or int(getattr(menu, "topk_cls", -1)) != 1:
            raise RuntimeError(f"expected C002 top-1 PpoMenu: {game['game']}")
        wanted = set(range(int(game["rounds"])))
        game_rows = 0
        for rnd, player, state in c027.replay_decisions(game["path"], seed, wanted):
            player = int(player)
            action = game["actions"].get((int(rnd), player))
            if action is None:
                raise RuntimeError(f"missing source action {game['game']} r{rnd} p{player}")
            families, failures = _map_action_families(action, state, player)
            decision_kind = "hold" if not action else ("single" if len(action) == 1 else "multi")
            role = "c002" if player == c002_player else "expert"
            probs = menu.class_probs(state, player)
            if not probs or 23 not in probs:
                raise RuntimeError(f"missing masked class distribution/HOLD {game['game']} r{rnd} p{player}")
            ranked = sorted(((int(c), float(p)) for c, p in probs.items()), key=lambda item: (-item[1], item[0]))
            legal_classes = [c for c, _ in ranked]
            top1, top2 = ranked[0][0], [c for c, _ in ranked[:2]]
            teacher_rank = min((i + 1 for i, (c, _) in enumerate(ranked) if c in families), default=None)
            teacher_probs = [p for c, p in ranked if c in families]
            teacher_best_prob = max(teacher_probs, default=0.0)
            teacher_all_legal = bool(families) and set(families).issubset(set(legal_classes))
            row = {
                "opponent": game["opponent"], "source_group": game["source_group"],
                "seed": seed, "split": split, "game": game["game"], "round": int(rnd),
                "player": player, "actor_role": role, "decision_kind": decision_kind,
                "action": action, "semantic_families": families,
                "translation_complete": not failures, "translation_failures": failures,
                "legal_classes": legal_classes, "teacher_all_legal": teacher_all_legal,
                "teacher_any_legal": bool(set(families) & set(legal_classes)),
                "top1": top1, "top2": top2,
                "top3": [c for c, _ in ranked[:3]],
                "top1_prob": ranked[0][1], "top2_prob": ranked[1][1] if len(ranked) > 1 else 0.0,
                "top1_margin": ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0),
                "teacher_best_prob": teacher_best_prob, "teacher_best_rank": teacher_rank,
                "class_probs": {str(c): p for c, p in ranked},
            }
            rows.append(row)
            if role == "expert" and split == "train" and row["translation_complete"]:
                # Count a distinct class once per observed operation block; HOLD is an explicit class.
                for family in families:
                    train_counts[game["opponent"]][int(family)] += 1
            game_rows += 1
        if game_rows != int(game["rounds"]) * 2:
            raise RuntimeError(f"decision census size mismatch {game['game']}: {game_rows}")
        print(f"[game {game_index}/{len(games)}] {game['game']} opponent={game['opponent']} "
              f"seed={seed} split={split} decisions={game_rows}", flush=True)

    for row in rows:
        counts = train_counts[row["opponent"]]
        frequency_rank = sorted(row["legal_classes"], key=lambda c: (-counts[int(c)], int(c)))
        row["frequency_top1"] = int(frequency_rank[0]) if frequency_rank else None
        row["frequency_top2"] = [int(x) for x in frequency_rank[:2]]
        # Keep the exact legal mask; this ablation only zeros HOLD's train count.
        nonhold_prior = sorted(row["legal_classes"],
                               key=lambda c: (-(0 if int(c) == 23 else counts[int(c)]), int(c)))
        row["frequency_top1_nonhold_prior"] = int(nonhold_prior[0]) if nonhold_prior else None
        row["frequency_top2_nonhold_prior"] = [int(x) for x in nonhold_prior[:2]]

    raw_path = out_dir / "raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = _summarize(rows, train_counts)
    summary.update({
        "schema_version": 1,
        "tool": "code/test_match/audit_expert_state_class_coverage.py",
        "split_algorithm": manifest["seed_split"]["algorithm"],
        "seed_to_split": seed_to_split,
        "source_games": len(games), "decision_rows": len(rows),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "source_terminal_validated_by": "existing expert_single_actions_20261210_catalog manifest (64/64 C++ terminal exact)",
        "limitations": [
            "Teacher family coverage is behavior imitation, not action value or strength.",
            "The locked-test seed groups are small and labels were previously examined in the single-op proposal audit.",
            "Top-k coverage treats any family in a multi-op action block as a hit; it does not reconstruct within-block sequencing.",
        ],
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary] rows={len(rows)} elapsed={summary['elapsed_seconds']}s raw={raw_path}", flush=True)
    for key, value in summary["by_opponent_split"].items():
        print(f"[metric] {key} {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}", flush=True)
    print(f"[c002_veto] {json.dumps(summary['c002_veto'], ensure_ascii=False, separators=(',', ':'))}", flush=True)
    print(f"[translation] {json.dumps(summary['translation'], ensure_ascii=False, separators=(',', ':'))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
