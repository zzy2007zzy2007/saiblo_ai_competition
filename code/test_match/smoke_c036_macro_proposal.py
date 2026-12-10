#!/usr/bin/env python3
"""Same-root smoke for C036 learned and BUILD-first equal-slot menus."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "training_history" / "expert_state_class_coverage_20261210" / "raw.jsonl"
MODEL = "training_history/expert_macro_proposal_20261210/formal/expert_macro_proposal.pt"
MODEL_SHA = "09b3957aa35e9ef0ca572855466fac6a0fe245cba72651d13f5a8d612efa2bd1"
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game",
           ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402


def _setup():
    for key in list(os.environ):
        if key.startswith("AZAI_"):
            os.environ.pop(key, None)
    os.environ.update({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "AZAI_TORCH_THREADS": "1",
        "AZAI_LEAF_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_LEAF_CRITIC_GAMMA": "0.99", "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_POSPIN_PPO_CKPT": "training_history/ppo_v3_e3_long/iter0150.pt",
        "AZAI_POSPIN_PPO_TOPK": "1", "AZAI_POSPIN_PPO_KPOS": "8",
        "AZAI_POSPIN_PPO_HOLD": "1", "AZAI_POSPIN_PPO_BUILD_SCORE": "s1hp",
        "AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT": "",
        "AZAI_FLAT_ROLLOUTS": "64", "AZAI_FLAT_HORIZON": "16",
        "AZAI_FLAT_SEED": "53", "AZAI_FLAT_ROUNDS": "49152",
        "AZAI_FLAT_BATCH": "32", "AZAI_FLAT_SHARE_PREFIX": "1",
        "AZAI_FLAT_ROLLOUT_MODE": "random", "AZAI_FLAT_RANDOM_SIDE": "opponent",
        "AZAI_FLAT_PROB_MODE": "decay", "AZAI_FLAT_DECAY_C": "1.0",
        "AZAI_FLAT_DECAY_K": "3.0", "AZAI_S1HP_TIEBREAK": "x",
        "AZAI_TRACE": "0", "AZAI_VERIFY": "0",
    })
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return c027._setup_bridge()


def _ops(bundles):
    return [c027._bundle_ops(b) for b in bundles]


def _prepare_root(bridge, game_map, row):
    from pos_menu_ppo import PpoMenu

    game = game_map[(row["source_group"], row["game"])]
    rnd, player = int(row["round"]), int(row["player"])
    state_map = {(r, p): state for r, p, state in c027.replay_decisions(
        Path(game["source_path"]), int(game["seed"]), {rnd})}
    state = state_map.get((rnd, player))
    if state is None:
        raise RuntimeError(f"missing archived C++ state {game['source_path']} r{rnd} p{player}")
    searcher, _, _ = bridge.build_engine(int(game["seed"]), player)
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError("smoke engine is not C002 N64/H16")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - 0.99) > 1e-10:
        raise RuntimeError("smoke engine does not have G99 CriticLeaf")

    default_menu = searcher.candidate_fn
    default_probs = default_menu.class_probs(state, player)
    e3_ranked = sorted(default_probs.items(), key=lambda kv: -float(kv[1]))
    top1 = int(e3_ranked[0][0])
    if top1 != int(row["top1"]) or top1 not in (16, 23):
        raise RuntimeError(f"archived/recomputed trigger mismatch: archived={row['top1']} now={top1}")
    base_bundles = default_menu(state, player, 1)
    base_ops = _ops(base_bundles)

    def make(mode):
        return PpoMenu(
            "training_history/ppo_v3_e3_long/iter0150.pt", topk_cls=1, k_pos=8, build_score="s1hp",
            macro_extra_mode=mode, macro_extra_ckpt=MODEL, macro_extra_sha256=MODEL_SHA)

    off_menu = make("off")
    learned_menu = make("learned")
    build_first_menu = make("build_first")
    off_ops = _ops(off_menu(state, player, 1))
    learned_bundles = learned_menu(state, player, 1)
    learned_ops = _ops(learned_bundles)
    build_bundles = build_first_menu(state, player, 1)
    build_ops = _ops(build_bundles)
    if off_ops != base_ops:
        raise RuntimeError("C036 off does not reproduce the stock C002 menu")
    if learned_ops[:len(base_ops)] != base_ops or build_ops[:len(base_ops)] != base_ops:
        raise RuntimeError("C036 changed an existing C002 menu operation/order")
    if len(learned_ops) not in (len(base_ops), len(base_ops) + 1):
        raise RuntimeError("C036-A did not add zero or one candidate")
    if len(build_ops) not in (len(base_ops), len(base_ops) + 1):
        raise RuntimeError("C036-B did not add zero or one candidate")
    for mode, ops in (("learned", learned_ops), ("build_first", build_ops)):
        if len(ops) == len(base_ops) + 1 and not c027._is_legal(state, player, ops[-1][0]):
            raise RuntimeError(f"C036 {mode} proposal is not exact native legal")

    rec = {
        "opponent": row["opponent"], "source_group": row["source_group"],
        "game": row["game"], "seed": int(game["seed"]), "player": player,
        "round": rnd, "trigger_top1": top1, "archived_action": row["action"],
        "base_menu_count": len(base_ops), "base_menu": base_ops,
        "off_disabled_menu_parity": True,
        "arms": {
            "learned": {"candidate_count": len(learned_ops), "added": len(learned_ops) - len(base_ops),
                        "added_operation": learned_ops[-1] if len(learned_ops) > len(base_ops) else None,
                        "proposal": learned_menu.last_macro_extra,
                        "menu_latency_ms": learned_menu.macro_extra_times_ms[-1]
                        if learned_menu.macro_extra_times_ms else 0.0,
                        "model_latency_ms": learned_menu.macro_extra_model_times_ms[-1]
                        if learned_menu.macro_extra_model_times_ms else 0.0},
            "build_first": {"candidate_count": len(build_ops), "added": len(build_ops) - len(base_ops),
                            "added_operation": build_ops[-1] if len(build_ops) > len(base_ops) else None,
                            "proposal": build_first_menu.last_macro_extra,
                            "menu_latency_ms": build_first_menu.macro_extra_times_ms[-1]
                            if build_first_menu.macro_extra_times_ms else 0.0,
                            "model_latency_ms": build_first_menu.macro_extra_model_times_ms[-1]
                            if build_first_menu.macro_extra_model_times_ms else 0.0},
        },
    }
    return {"rec": rec, "searcher": searcher, "state": state, "round": rnd,
            "default_menu": default_menu, "off_menu": off_menu,
            "learned_menu": learned_menu, "build_first_menu": build_first_menu,
            "base_ops": base_ops, "learned_ops": learned_ops, "build_ops": build_ops}


def _stage2_check(prepared):
    import time

    rec = prepared["rec"]
    searcher, state, rnd = prepared["searcher"], prepared["state"], prepared["round"]
    player = int(rec["player"])
    default_menu, off_menu = prepared["default_menu"], prepared["off_menu"]
    learned_menu = prepared["learned_menu"]
    build_first_menu = prepared["build_first_menu"]
    base_ops, learned_ops, build_ops = prepared["base_ops"], prepared["learned_ops"], prepared["build_ops"]
    # Exercise the actual FlatRolloutGreedy path. Candidate index and old scores
    # must stay fixed; each successful arm adds only one action.
    start = time.perf_counter()
    searcher.candidate_fn = default_menu
    searcher.rollout_seed = 53
    searcher._decision_idx = rnd
    base_result = searcher.search(state, player, temperature=1e-6)
    base_score = [float(x) for x in searcher.last_scores]
    chosen = _ops([base_result.chosen_bundle])[0]
    searcher.candidate_fn = off_menu
    searcher.rollout_seed = 53
    searcher._decision_idx = rnd
    off_result = searcher.search(state, player, temperature=1e-6)
    off_scores = [float(x) for x in searcher.last_scores]
    if _ops([off_result.chosen_bundle])[0] != chosen or off_scores != base_score:
        raise RuntimeError("C036 off changed the C002 root action or scores")

    arm_results = {}
    for name, menu, expected_ops in (("learned", learned_menu, learned_ops),
                                     ("build_first", build_first_menu, build_ops)):
        searcher.candidate_fn = menu
        searcher.rollout_seed = 53
        searcher._decision_idx = rnd
        arm_start = time.perf_counter()
        result = searcher.search(state, player, temperature=1e-6)
        arm_elapsed = (time.perf_counter() - arm_start) * 1000.0
        actual_ops = _ops(result.bundles)
        scores = [float(x) for x in searcher.last_scores]
        if actual_ops != expected_ops or actual_ops[:len(base_ops)] != base_ops:
            raise RuntimeError(f"C036 {name} menu changed between preview and stage-2 search")
        if any(abs(a - b) > 1e-10 for a, b in zip(base_score, scores[:len(base_score)])):
            raise RuntimeError(f"C036 {name} changed a stock candidate's rollout score")
        if len(actual_ops) == len(base_ops) + 1 and int(searcher.last_rollouts) != 64:
            raise RuntimeError("C036 extra candidate did not receive N64")
        arm_results[name] = {
            "stage2_elapsed_ms": arm_elapsed,
            "old_stock_scores_identical": True,
        }
    rec["stock_action"] = chosen
    rec["arms"]["learned"].update(arm_results["learned"])
    rec["arms"]["build_first"].update(arm_results["build_first"])
    rec["elapsed_stage2_ms"] = (time.perf_counter() - start) * 1000.0
    return rec


def main() -> int:
    bridge = _setup()
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line]
    candidates = [r for r in rows if r["actor_role"] == "c002" and r["split"] == "train"
                  and r["decision_kind"] == "hold" and r["top1"] in (16, 23)
                  and any(0 <= int(cls) <= 16 for cls in r["legal_classes"])]
    candidates.sort(key=lambda r: (r["opponent"], int(r["seed"]),
                                   int(r["player"]), int(r["round"])))
    games = c032._games()
    game_map = {(g["source_group"], g["game"]): g for g in games}
    chosen_roots = {}
    different_root = None
    for row in candidates:
        trigger = int(row["top1"])
        if trigger in chosen_roots and different_root is not None:
            continue
        prepared = _prepare_root(bridge, game_map, row)
        rec = prepared["rec"]
        a = rec["arms"]["learned"]["proposal"]
        b = rec["arms"]["build_first"]["proposal"]
        class_diff = (a or {}).get("selected_class") != (b or {}).get("selected_class")
        rec["learned_vs_rule_class_diff"] = bool(class_diff)
        print(f"[smoke] top1={trigger} {row['opponent']} seed={row['seed']} p{row['player']} r{row['round']} "
              f"base={rec['base_menu_count']} A={rec['arms']['learned']['added']}:{(a or {}).get('selected_class')} "
              f"B={rec['arms']['build_first']['added']}:{(b or {}).get('selected_class')} "
              f"diff={int(class_diff)}", flush=True)
        valid_both = bool(rec["arms"]["learned"]["added"] and rec["arms"]["build_first"]["added"])
        if valid_both:
            chosen_roots.setdefault(trigger, prepared)
            if class_diff and different_root is None:
                different_root = prepared
        if set(chosen_roots) == {16, 23} and different_root is not None:
            break
    if set(chosen_roots) != {16, 23}:
        raise RuntimeError(f"failed to smoke both top1 HOLD/DOWNGRADE triggers: {sorted(chosen_roots)}")
    if different_root is None:
        raise RuntimeError("no smoke root produced different learned vs BUILD-first proposal classes")
    stage_roots = list(chosen_roots.values())
    if all(different_root is not root for root in stage_roots):
        stage_roots.append(different_root)
    results = [_stage2_check(prepared) for prepared in stage_roots]
    out = ROOT / "training_history" / "c036_macro_proposal_smoke_20261210"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"rows": results, "required_trigger_roots": {
        str(k): {"seed": v["rec"]["seed"], "player": v["rec"]["player"], "round": v["rec"]["round"],
                 "learned": v["rec"]["arms"]["learned"]["proposal"],
                 "build_first": v["rec"]["arms"]["build_first"]["proposal"]}
        for k, v in chosen_roots.items()},
        "different_proposal_root": next({"seed": r["seed"], "player": r["player"], "round": r["round"],
                                         "trigger_top1": r["trigger_top1"],
                                         "learned": r["arms"]["learned"]["proposal"],
                                         "build_first": r["arms"]["build_first"]["proposal"]}
                                        for r in results if r["learned_vs_rule_class_diff"]),
        "rows_scored": len(results), "all_original_menus_preserved": all(
            r["off_disabled_menu_parity"] and r["arms"]["learned"]["old_stock_scores_identical"]
            and r["arms"]["build_first"]["old_stock_scores_identical"] for r in results)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[complete] rows={len(results)} output={out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
