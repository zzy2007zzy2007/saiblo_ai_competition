#!/usr/bin/env python3
"""Fixed C002 H16/N64 scores for BUILD at DOWNGRADE-veto HOLD roots."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_downgrade_veto_build_20261210"
RAW_AUDIT = ROOT / "training_history" / "expert_state_class_coverage_20261210" / "raw.jsonl"
for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game",
           ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402
import c032_lightning_timing as c032  # noqa: E402

TARGETS = {"champion": 32, "runnerup": 32}
SALTS = (59, 61)


def setup_bridge():
    # Strip inherited experiment switches so this replay is pinned to C002.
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


def _stage(round_no: int) -> str:
    return "early" if round_no <= 160 else ("mid" if round_no <= 340 else "late")


def _raw_eligible() -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in RAW_AUDIT.read_text(encoding="utf-8").splitlines() if line]
    rows = [r for r in rows if r["actor_role"] == "c002" and r["decision_kind"] == "hold"
            and r["top1"] == 16 and 0 in r["legal_classes"]]
    inventory = {op: sum(r["opponent"] == op for r in rows) for op in TARGETS}
    return rows, inventory


def _select_roots(rows: list[dict]) -> list[dict]:
    rng = random.Random(20261210)
    # One root per archived game, so both seats and both roots per base seed are
    # represented whenever the source files contain the expected paired seats.
    per_game: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        per_game[(row["source_group"], row["game"])].append(row)
    by_op_stage_seat: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for (source_group, game), candidates in per_game.items():
        opponent = candidates[0]["opponent"]
        stages = defaultdict(list)
        for row in candidates:
            stages[_stage(int(row["round"]))].append(row)
        for stage, seq in stages.items():
            row = rng.choice(seq)
            row = {**row, "game_key": [source_group, game], "stage": stage}
            by_op_stage_seat[(opponent, stage, int(row["player"]))].append(row)
    for seq in by_op_stage_seat.values():
        rng.shuffle(seq)

    chosen: list[dict] = []
    selected_games: set[tuple[str, str]] = set()
    seed_counts: Counter = Counter()
    op_counts = Counter()
    strata = [(stage, seat) for stage in ("early", "mid", "late") for seat in (0, 1)]
    # Round-robin stage × seat, one row per archived game, cap 32/opponent and
    # two roots per base seed. If any stratum is sparse, remaining strata fill.
    for opponent, target in TARGETS.items():
        while op_counts[opponent] < target:
            advanced = False
            for stage, seat in strata:
                seq = by_op_stage_seat[(opponent, stage, seat)]
                while seq:
                    row = seq.pop()
                    gkey = tuple(row["game_key"])
                    if gkey in selected_games or seed_counts[(opponent, int(row["seed"]))] >= 2:
                        continue
                    selected_games.add(gkey)
                    seed_counts[(opponent, int(row["seed"]))] += 1
                    op_counts[opponent] += 1
                    chosen.append(row)
                    advanced = True
                    break
                if op_counts[opponent] >= target:
                    break
            if not advanced:
                break
        if op_counts[opponent] < target:
            raise RuntimeError(f"only selected {op_counts[opponent]}/{target} roots for {opponent}")
    return chosen


def _op_triple(pos) -> list[int]:
    from my_ai.az_intent import ppo_v3_pos as P
    op = P._pos_to_operation(tuple(map(int, pos)))
    if op is None:
        raise RuntimeError(f"position did not map to operation: {pos}")
    return [int(op.op_type), int(op.arg0), int(op.arg1)]


def _bundle_ops(bundle) -> list[list[int]]:
    return c027._bundle_ops(bundle)


def _score_result(searcher, state, player: int, round_no: int, *, seed: int,
                  extra=None, only_extra: bool = False):
    searcher.rollout_seed = int(seed)
    searcher._decision_idx = int(round_no)
    searcher.only_extra = bool(only_extra)
    result = searcher.search(state, player, temperature=1e-6,
                             extra_bundles=extra)
    bundles = [_bundle_ops(b) for b in result.bundles]
    scores = [float(x) for x in searcher.last_scores]
    if len(bundles) != len(scores) or not bundles:
        raise RuntimeError(f"bundle-score mismatch: {len(bundles)} / {len(scores)}")
    if int(searcher.last_rollouts) != 64:
        raise RuntimeError(f"C002 rollout count changed: {searcher.last_rollouts}")
    return bundles, scores, _bundle_ops(result.chosen_bundle)


def _score_root(bridge, game: dict, row: dict, state) -> dict:
    from my_ai.az_intent import ppo_v3_pos as P
    searcher, _, _ = bridge.build_engine(int(game["seed"]), int(game["player"]))
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError(f"expected C002 N64/H16, got N{searcher.rollouts_per_candidate}/H{searcher.horizon}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - 0.99) > 1e-10:
        raise RuntimeError("canonical G99 C002 critic is not armed")
    menu = searcher.candidate_fn
    if int(menu.topk_cls) != 1 or int(menu.k_pos) != 8 or menu.build_score != "s1hp":
        raise RuntimeError("C002 top1/KPOS8/S1HP settings are not active")
    from my_ai.az_intent.light_s1hp import s1hp_tiebreak
    if int(P.S1HP_H) != 32 or P.pos_source_build() != "s1hp" or s1hp_tiebreak() != "x":
        raise RuntimeError("expected deterministic BUILD S1HP/H32 position ranking")
    probs = menu.class_probs(state, int(game["player"]))
    ranked = sorted(probs.items(), key=lambda kv: -float(kv[1]))
    if not ranked or int(ranked[0][0]) != 16 or 0 not in probs:
        raise RuntimeError(f"root no longer matches top1 DOWNGRADE + legal BUILD: {ranked}")
    if row["action"] != []:
        raise RuntimeError(f"archived C002 action is not HOLD: {row}")

    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    build_positions = menu.positions(state, int(game["player"]), 0)
    build_op = next((pos for pos in build_positions
                     if pos and c027._is_legal(state, int(game["player"]), _op_triple(pos))), None)
    if build_op is None:
        raise RuntimeError("S1HP/H32 returned no exact-legal BUILD candidate")
    build_triple = _op_triple(build_op)
    if build_triple[0] != int(OperationType.BUILD_TOWER):
        raise RuntimeError(f"BUILD position mapped to wrong op: {build_triple}")

    # Stock C002 menu (seed 53): require archived HOLD and retain the best
    # scored legal non-HOLD downgrade as the same-root comparator.
    stock_bundles, stock_scores, stock_chosen = _score_result(
        searcher, state, int(game["player"]), int(row["round"]), seed=53)
    if stock_chosen != []:
        raise RuntimeError(f"stock C002 did not reproduce archived HOLD: {stock_chosen}")
    holds = [i for i, b in enumerate(stock_bundles) if not b]
    downs = [i for i, b in enumerate(stock_bundles)
             if len(b) == 1 and b[0][0] == int(OperationType.DOWNGRADE_TOWER)]
    if len(holds) != 1:
        raise RuntimeError(f"expected one stock HOLD bundle, got {stock_bundles}")
    hold_i = holds[0]
    down_i = max(downs, key=lambda i: stock_scores[i]) if downs else None
    best_down = stock_bundles[down_i] if down_i is not None else None

    # Add exactly one BUILD proposal after the unchanged stock menu. Rechecking
    # old scores verifies both arm menu stability and the 64-rollout marginal cost.
    augmented_bundles, augmented_scores, _ = _score_result(
        searcher, state, int(game["player"]), int(row["round"]), seed=53,
        extra=[(tuple(build_op),)])
    if augmented_bundles[:-1] != stock_bundles or augmented_bundles[-1] != [build_triple]:
        raise RuntimeError("BUILD injection changed stock menu/order or was not appended once")
    if any(abs(a - b) > 1e-10 for a, b in zip(stock_scores, augmented_scores[:-1])):
        raise RuntimeError("stock candidate scores changed after appending one candidate")
    build_budget53 = augmented_scores[-1]

    # Equal-N/H common-random diagnostics: each action is scored as candidate 0
    # with the same seed/decision index, so HOLD, best DOWNGRADE and BUILD use
    # identical rollout stream keys within each salt.
    action_bundles = {"HOLD": [], "BUILD": [build_triple]}
    if best_down is not None:
        action_bundles["DOWNGRADE"] = best_down
    diagnostics = {}
    searcher.only_extra = True
    for salt in SALTS:
        scored = {}
        for name in ("HOLD", "DOWNGRADE", "BUILD"):
            if name not in action_bundles:
                continue
            bundles, scores, chosen = _score_result(
                searcher, state, int(game["player"]), int(row["round"]), seed=salt,
                extra=[action_bundles[name]], only_extra=True)
            if len(bundles) != 1 or bundles[0] != action_bundles[name] or chosen != action_bundles[name]:
                raise RuntimeError(f"single-action common-random arm mismatch {name}: {bundles} {chosen}")
            scored[name] = scores[0]
        if "DOWNGRADE" not in scored:
            scored["q_build_minus_downgrade"] = None
        else:
            scored["q_build_minus_downgrade"] = scored["BUILD"] - scored["DOWNGRADE"]
        scored["q_build_minus_hold"] = scored["BUILD"] - scored["HOLD"]
        diagnostics[str(salt)] = scored

    return {
        **row, "root_round": int(state.round_index), "root_player": int(game["player"]),
        "stock_menu_count": len(stock_bundles), "stock_menu": stock_bundles,
        "stock_scores_seed53_hp": stock_scores, "stock_chosen": stock_chosen,
        "stock_hold_score_seed53_hp": stock_scores[hold_i],
        "stock_best_downgrade_score_seed53_hp": stock_scores[down_i] if down_i is not None else None,
        "stock_best_downgrade_ops": best_down, "stock_downgrade_count": len(downs),
        "build_s1hp_h32_rank1_ops": build_triple, "build_ranked_menu": [_op_triple(p) for p in build_positions],
        "build_score_seed53_augmented_hp": build_budget53,
        "augmented_candidate_count": len(augmented_bundles),
        "extra_candidate_rollouts": 64, "extra_candidate_round_budget_max": 64 * 16,
        "augmented_stock_scores_identical_seed53": True,
        "diagnostic_equal_n_common_random_by_action": diagnostics,
        "config": {"N": 64, "H": 16, "gamma": float(critic.gamma), "source_menu_salt": 53,
                   "diagnostic_salts": list(SALTS), "position_class_source": P.pos_source_build(),
                   "s1hp_horizon": int(P.S1HP_H), "kpos": int(menu.k_pos)},
    }


def prepare(out_dir: Path) -> dict:
    raw_rows, eligible_counts = _raw_eligible()
    if eligible_counts != {"champion": 5281, "runnerup": 6228}:
        raise RuntimeError(f"source audit eligibility changed: {eligible_counts}")
    roots = _select_roots(raw_rows)
    games = c032._games()
    game_ids = {(g["source_group"], g["game"]): g for g in games}
    selected_by_op = Counter(r["opponent"] for r in roots)
    seats = Counter((r["opponent"], int(r["player"])) for r in roots)
    stages = Counter((r["opponent"], r["stage"]) for r in roots)
    seeds = Counter((r["opponent"], int(r["seed"])) for r in roots)
    for row in roots:
        key = tuple(row["game_key"])
        if key not in game_ids:
            raise RuntimeError(f"selected root source file missing in canonical source set: {key}")
        row["source_path"] = game_ids[key]["source_path"]
        row["root_id"] = f"{row['opponent']}_{row['seed']}_{row['player']}_r{row['round']}"
    inventory = {"method": "one fixed root per archived C002 game; deterministic stage × seat round-robin",
                 "selection_seed": 20261210, "eligible_source_roots": eligible_counts,
                 "selected_count": dict(selected_by_op), "selected_by_opponent_seat": {
                     f"{op}/p{seat}": n for (op, seat), n in sorted(seats.items())},
                 "selected_by_opponent_stage": {f"{op}/{stage}": n for (op, stage), n in sorted(stages.items())},
                 "selected_by_opponent_seed": {f"{op}/{seed}": n for (op, seed), n in sorted(seeds.items())},
                 "source_games": len(games), "selected_roots": roots}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "roots.json").write_text(json.dumps(roots, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[inventory] eligible={eligible_counts} selected={dict(selected_by_op)} "
          f"seat={dict(seats)} stage={dict(stages)}", flush=True)
    return inventory


def _score_roots(out_dir: Path, *, smoke: bool = False) -> list[dict]:
    roots = json.loads((out_dir / "roots.json").read_text(encoding="utf-8"))
    if smoke:
        roots = [min(roots, key=lambda r: (r["opponent"] != "champion", int(r["round"])))]
    bridge = setup_bridge()
    games = {(g["source_group"], g["game"]): g for g in c032._games()}
    result_rows = []
    failures = Counter()
    for i, row in enumerate(roots, 1):
        game = games[tuple(row["game_key"])]
        rnd = int(row["round"])
        states = {(r, p): state for r, p, state in c027.replay_decisions(
            Path(game["source_path"]), int(game["seed"]), {rnd})}
        state = states.get((rnd, int(game["player"])))
        if state is None:
            failures["missing_state"] += 1
            print(f"[skip] {row['root_id']} missing exact replay state", flush=True)
            continue
        try:
            record = _score_root(bridge, game, row, state)
        except Exception as exc:
            failures[f"{type(exc).__name__}:{exc}"] += 1
            print(f"[skip] {row['root_id']} {type(exc).__name__}: {exc}", flush=True)
            if smoke:
                raise
            continue
        record["id"] = row["root_id"]
        record["source_path"] = row["source_path"]
        result_rows.append(record)
        print(f"[score] {i}/{len(roots)} {row['root_id']} class=DOWNGRADE stock=HOLD "
              f"build={record['build_s1hp_h32_rank1_ops'][1:]} "
              f"dQbh={record['diagnostic_equal_n_common_random_by_action']['59']['q_build_minus_hold']:+.3f}/"
              f"{record['diagnostic_equal_n_common_random_by_action']['61']['q_build_minus_hold']:+.3f} "
              f"down={'yes' if record['stock_downgrade_count'] else 'none'}", flush=True)
    out_path = out_dir / ("smoke.jsonl" if smoke else "raw.jsonl")
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                                for r in result_rows), encoding="utf-8")
    print(f"[complete] scored={len(result_rows)}/{len(roots)} failures={dict(failures)} raw={out_path}", flush=True)
    return result_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("smoke", "collect"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.phase == "smoke":
        if not (out_dir / "roots.json").exists():
            prepare(out_dir)
        _score_roots(out_dir, smoke=True)
    else:
        if not (out_dir / "roots.json").exists():
            prepare(out_dir)
        records = _score_roots(out_dir)
        if not records:
            raise RuntimeError("no candidate roots passed exact replay and score checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
