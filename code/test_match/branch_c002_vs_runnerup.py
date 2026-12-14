#!/usr/bin/env python3
"""Branch C002's one live action inside a real C002-versus-runner-up game."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "match_results" / "ladder_logs" / "C002_M52_RU_15_22_J8_20261203"
OUT_DEFAULT = ROOT / "training_history" / "c002_runnerup_same_state_branch_20261209"
M52_AI = ROOT / "code" / "test_match" / "az_bridge_ai_m52_criticleaf.py"
RU_AI = (ROOT / "其他版本ai" / "saiblo-30th-AI" / "Game1" / "antgame_ai_cpp"
         / "cpp_lure_v4" / "build" / "ai_cpp_lure_v4.exe")
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
POSITION_CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"
STAGES = ((0, 160, "early"), (161, 340, "mid"), (341, 9999, "late"))
FAMILY_OP = {"BUILD": 11, "LIGHTNING": 21, "DOWNGRADE_VETO": 0}
FAMILY_CLASS = {"BUILD": 0, "LIGHTNING": 17, "DOWNGRADE_VETO": 16}
LABEL = "az_bridge_ai_m52_criticleaf"

for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import replay_adaptive_decisions as replay_module  # noqa: E402
from c002_branch_common import operation_triples, state_fingerprint  # noqa: E402

# Some Windows SDK subprocess logs render the Chinese "原文" label through a
# legacy code page. Match the stable round/player/operation delimiters instead.
ACTION_RE = re.compile(r"^\s*(?:\d+:\s*)?\[round (\d+)\] p([01])\([^)]*\).*? -> \[(.*)\]$")
OP_RE = replay_module.OP_RE
replay_module.ACTION_RE = ACTION_RE
replay_decisions = replay_module.replay_decisions


def stage_of(rnd: int) -> str:
    return next(name for lo, hi, name in STAGES if lo <= rnd <= hi)


def _parse_game(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) "
                      r"winner_side=(\S+) verdict=(\S+) engine_winner=(\S+) "
                      r"rounds=(\d+) terminal=(\w+) base_hp=(\d+),(\d+).*?illegal=(\d+)", text)
    if not match:
        raise RuntimeError(f"source result missing: {path}")
    seed, p0, p1, winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = match.groups()
    if verdict != "engine" or terminal != "True" or int(illegal) != 0:
        raise RuntimeError(f"source game not a valid full engine result: {path.name} {match.groups()}")
    if (p0 == LABEL) == (p1 == LABEL):
        raise RuntimeError(f"expected exactly one C002 side in {path.name}: {p0}, {p1}")
    player = 0 if p0 == LABEL else 1
    is_r = path.stem.endswith("r")
    actions = {}
    for line in text.splitlines():
        m = ACTION_RE.match(line)
        if m is None:
            continue
        rnd, pl, ops_txt = int(m[1]), int(m[2]), m[3]
        ops = [[int(kind), int(a0), int(a1)] for kind, a0, a1 in OP_RE.findall(ops_txt)]
        if ops_txt.strip() and not ops:
            raise RuntimeError(f"unparsed operation line in {path.name} r{rnd} p{pl}: {ops_txt}")
        actions[(rnd, pl)] = ops
    return {
        "path": path, "game": path.name, "seed": int(seed), "player": player,
        "runnerup_first": is_r, "winner": winner, "winner_side": winner_side,
        "rounds": int(rounds), "base_hp": [int(hp0), int(hp1)],
        "c002_win": winner_side == f"p{player}", "actions": actions,
    }


def _setup_bridge():
    os.environ.update({
        "AZAI_LEAF_CRITIC_CKPT": CRITIC,
        "AZAI_LEAF_CRITIC_GAMMA": "0.99",
        "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_TORCH_THREADS": "1",
        "AZAI_TRACE": "0",
        "AZAI_VERIFY": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    import az_bridge_ai_m52_criticleaf as wrapper
    return wrapper.az_bridge_ai


def _bundle_ops(bundle) -> list[list[int]]:
    if not bundle:
        return []
    from my_ai.az_intent import ppo_v3_pos as P
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    out = []
    for item in bundle:
        if isinstance(item, Operation):
            op = item
        else:
            op = P._pos_to_operation(tuple(int(x) for x in item))
        if op is None:
            raise RuntimeError(f"candidate position could not map to an operation: {item}")
        out.append([int(op.op_type), int(op.arg0), int(op.arg1)])
    return out


def _top_class(menu, state, player: int):
    probs = menu.class_probs(state, player)
    ranked = sorted(probs.items(), key=lambda kv: -float(kv[1]))
    return probs, ranked


def _is_legal(state, player: int, triple: list[int]) -> bool:
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    op = Operation(OperationType(int(triple[0])), int(triple[1]), int(triple[2]))
    if not state.can_apply_operation(player, op):
        return False
    cold = getattr(state._g, "can_apply_cold", None)
    if cold is not None:
        return bool(cold(int(player), triple, []))
    return True


def _choose_outside(menu, state, player: int, ranked_classes, ordinary: list[list[list[int]]], family: str):
    from my_ai.az_intent import ppo_v3_pos as P
    ordinary_keys = {json.dumps(x, separators=(",", ":")) for x in ordinary}
    if family == "DOWNGRADE_VETO":
        preferred_cls = FAMILY_CLASS[family]
    else:
        preferred_cls = int(ranked_classes[0][0]) if ranked_classes else None
    # Extend only the chosen class's usual position ranking, leaving the live KPOS8 menu untouched.
    if preferred_cls is not None:
        old_k = int(menu.k_pos)
        try:
            menu.k_pos = max(old_k + 1, 64)
            expanded = menu.positions(state, player, int(preferred_cls))
        finally:
            menu.k_pos = old_k
        for pos in expanded:
            op = P._pos_to_operation(pos)
            if op is None:
                continue
            triple = [int(op.op_type), int(op.arg0), int(op.arg1)]
            key = json.dumps([triple], separators=(",", ":"))
            if key not in ordinary_keys and _is_legal(state, player, triple):
                return {"action": [triple], "source": "next_same_class_position", "class": int(preferred_cls)}
    # If the exact second class is HOLD/already represented or lacks a legal
    # position, choose the highest-ranked masked legal class with a genuinely
    # out-of-menu operation. Record its rank; do not confuse it with class #2.
    for rank, (cls_raw, prob) in enumerate(ranked_classes[1:], start=2):
        cls = int(cls_raw)
        if cls == 23 or cls == preferred_cls:
            continue
        positions = menu.positions(state, player, cls)
        for pos in positions:
            op = P._pos_to_operation(pos)
            if op is None:
                continue
            triple = [int(op.op_type), int(op.arg0), int(op.arg1)]
            if json.dumps([triple], separators=(",", ":")) not in ordinary_keys and _is_legal(state, player, triple):
                return {"action": [triple], "source": "highest_ranked_outside_legal_class",
                        "class": cls, "class_rank": rank, "class_probability": float(prob)}
    return None


def _search_root(bridge, game: dict, row: dict, state) -> tuple[dict | None, str | None]:
    import numpy as np
    from my_ai.az_intent.critic_leaf import CriticLeaf

    searcher, _, _ = bridge.build_engine(game["seed"], game["player"])
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError(f"expected C002 N64/H16, got N{searcher.rollouts_per_candidate}/H{searcher.horizon}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - 0.99) > 1e-10:
        raise RuntimeError("canonical G99 C002 critic is not armed")
    searcher._decision_idx = int(row["round"])
    result = searcher.search(state, game["player"], temperature=1e-6)
    ordinary = [_bundle_ops(b) for b in result.bundles]
    chosen_idx = int(result.chosen_index)
    chosen = ordinary[chosen_idx] if 0 <= chosen_idx < len(ordinary) else []
    if chosen != row["actual_ops"]:
        return None, f"stock_action_mismatch historical={row['actual_ops']} replay={chosen}"
    scores = np.asarray(searcher.last_scores, dtype=np.float64)
    if len(scores) != len(ordinary):
        raise RuntimeError(f"menu/score size mismatch at {row['game']} r{row['round']}: {len(ordinary)} vs {len(scores)}")
    ranked = sorted((i for i in range(len(ordinary)) if i != chosen_idx and np.isfinite(scores[i])),
                    key=lambda i: (-float(scores[i]), i))
    if not ranked:
        return None, "ordinary_menu_has_no_distinct_runner_up"
    runner_idx = ranked[0]
    if ordinary[runner_idx] == chosen:
        return None, "ordinary_runner_up_duplicates_stock_action"
    menu = searcher.candidate_fn
    probs, ranked_classes = _top_class(menu, state, game["player"])
    outside = _choose_outside(menu, state, game["player"], ranked_classes, ordinary, row["family"])
    if outside is None:
        return None, "no_legal_action_outside_ordinary_menu"
    if outside["action"] == chosen or outside["action"] == ordinary[runner_idx]:
        return None, "outside_action_duplicate"
    fingerprint, rng_state = state_fingerprint(state)
    root = {
        **row,
        "expected_state_sha256": fingerprint,
        "engine_rng_state": rng_state,
        "stock_action": chosen,
        "chosen_index": chosen_idx,
        "stock_score_hp": float(scores[chosen_idx]),
        "runner_up_action": ordinary[runner_idx],
        "runner_up_index": runner_idx,
        "runner_up_score_hp": float(scores[runner_idx]),
        "runner_up_gap_hp": float(scores[chosen_idx] - scores[runner_idx]),
        "outside_action": outside["action"],
        "outside_source": outside["source"],
        "outside_class": outside["class"],
        "outside_class_rank": outside.get("class_rank", 1),
        "outside_class_probability": outside.get("class_probability"),
        "outside_is_in_ordinary_menu": False,
        "menu_actions": ordinary,
        "menu_scores_hp": [float(x) for x in scores],
        "ppo_top_class": int(ranked_classes[0][0]) if ranked_classes else None,
        "ppo_second_class": int(ranked_classes[1][0]) if len(ranked_classes) > 1 else None,
        "source_full_winner": game["winner"],
        "source_c002_win": bool(game["c002_win"]),
        "source_final_hp": game["base_hp"],
        "source_final_hp_diff_c002": (game["base_hp"][game["player"]]
                                      - game["base_hp"][1 - game["player"]]),
    }
    return root, None


def _candidate_row(game: dict, rnd: int, ops: list[list[int]], family: str, ppo_top: int | None = None) -> dict:
    return {
        "id": f"s{game['seed']}_{'p' + str(game['player'])}_{rnd}_{family.lower()}",
        "game": game["game"], "seed": game["seed"], "player": game["player"],
        "runnerup_first": game["runnerup_first"], "round": int(rnd),
        "stage": stage_of(int(rnd)), "family": family,
        "actual_ops": ops, "ppo_top_class": ppo_top,
        "source_winner": game["winner"], "source_c002_win": game["c002_win"],
    }


def _game_pool(game: dict) -> tuple[list[dict], list[dict]]:
    build_light = []
    holds = []
    for (rnd, pl), ops in sorted(game["actions"].items()):
        if pl != game["player"]:
            continue
        if len(ops) == 1 and ops[0][0] == 11:
            build_light.append(_candidate_row(game, rnd, ops, "BUILD"))
        elif len(ops) == 1 and ops[0][0] == 21:
            build_light.append(_candidate_row(game, rnd, ops, "LIGHTNING"))
        elif not ops:
            holds.append(_candidate_row(game, rnd, ops, "DOWNGRADE_VETO"))
    return build_light, holds


def _round_robin_order(rows: list[dict], salt: int) -> list[dict]:
    rng = random.Random(salt)
    by_stage_game: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_stage_game[(row["stage"], row["game"])].append(row)
    for seq in by_stage_game.values():
        rng.shuffle(seq)
    stage_lists: dict[str, list[dict]] = defaultdict(list)
    for stage in ("early", "mid", "late"):
        games = [g for s, g in by_stage_game if s == stage]
        rng.shuffle(games)
        while True:
            progressed = False
            for game in games:
                seq = by_stage_game[(stage, game)]
                if seq:
                    stage_lists[stage].append(seq.pop())
                    progressed = True
            if not progressed:
                break
    out = []
    while any(stage_lists.values()):
        for stage in ("early", "mid", "late"):
            if stage_lists[stage]:
                out.append(stage_lists[stage].pop(0))
    return out


def prepare(out_dir: Path, target_per_family: int = 12) -> dict:
    bridge = _setup_bridge()
    games = [_parse_game(p) for p in sorted(SOURCE.glob("*.log"))]
    if len(games) != 16:
        raise RuntimeError(f"expected 16 source full-game logs, got {len(games)} at {SOURCE}")
    game_map = {g["game"]: g for g in games}
    family_pools = {"BUILD": [], "LIGHTNING": [], "DOWNGRADE_VETO": []}
    for game in games:
        executed, holds = _game_pool(game)
        for row in executed:
            family_pools[row["family"]].append(row)
        # Class-only audit over every actual HOLD decision in these full logs.
        searcher, _, _ = bridge.build_engine(game["seed"], game["player"])
        if searcher.candidate_fn is None:
            raise RuntimeError("C002 has no PPO menu")
        hold_rounds = {int(r["round"]) for r in holds}
        if not hold_rounds:
            continue
        for rnd, player, state in replay_decisions(game["path"], game["seed"], hold_rounds):
            if player != game["player"]:
                continue
            row = next((r for r in holds if r["round"] == rnd), None)
            if row is None:
                raise RuntimeError(f"hold state absent from source inventory: {game['game']} r{rnd}")
            _, ranked = _top_class(searcher.candidate_fn, state, player)
            if ranked and int(ranked[0][0]) == 16:
                family_pools["DOWNGRADE_VETO"].append(row)
        print(f"[inventory] {game['game']} player={game['player']} "
              f"BUILD/LIGHT={len(executed)} downgrade_veto_so_far={len(family_pools['DOWNGRADE_VETO'])}", flush=True)

    counts = {fam: len(rows) for fam, rows in family_pools.items()}
    print(f"[inventory] eligible={counts}", flush=True)
    all_roots: list[dict] = []
    failures = Counter()
    used_keys = set()
    valid_per_family = {}
    for fi, family in enumerate(("BUILD", "LIGHTNING", "DOWNGRADE_VETO")):
        ordered = _round_robin_order(family_pools[family], 20261209 + fi)
        by_game_states = {}
        chosen = []
        # Try round-robin candidates until we have the target number of exact stock replays.
        for row in ordered:
            key = (row["game"], row["player"], row["round"])
            if key in used_keys:
                continue
            game = game_map[row["game"]]
            if row["game"] not in by_game_states:
                wanted = {int(x["round"]) for x in ordered if x["game"] == row["game"]}
                by_game_states[row["game"]] = {
                    (r, p): state for r, p, state in replay_decisions(game["path"], game["seed"], wanted)
                    if p == game["player"]
                }
            state = by_game_states[row["game"]].get((row["round"], row["player"]))
            if state is None:
                failures["missing_replay_state"] += 1
                continue
            root, reason = _search_root(bridge, game, row, state)
            if root is None:
                failures[reason or "unknown"] += 1
                continue
            chosen.append(root)
            used_keys.add(key)
            if len(chosen) >= target_per_family:
                break
        valid_per_family[family] = len(chosen)
        all_roots.extend(chosen)
        print(f"[prepare] {family} valid={len(chosen)}/{target_per_family}", flush=True)

    # Four roots per family continue to actual terminal; selection is deterministic and outcome-blind.
    for family in ("BUILD", "LIGHTNING", "DOWNGRADE_VETO"):
        fam_roots = [r for r in all_roots if r["family"] == family]
        rng = random.Random(20261210 + FAMILY_CLASS[family])
        order = _round_robin_order(fam_roots, 20261212 + FAMILY_CLASS[family])
        terminal_ids = {r["id"] for r in order[::max(1, len(order) // 4)][:4]} if order else set()
        # In the unlikely event spacing produced fewer, backfill by shuffled stable order.
        if len(terminal_ids) < min(4, len(fam_roots)):
            fallback = fam_roots[:]
            rng.shuffle(fallback)
            terminal_ids.update(r["id"] for r in fallback[:min(4, len(fam_roots))])
        for root in fam_roots:
            root["terminal_subset"] = root["id"] in terminal_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    inventory = {
        "source": str(SOURCE.relative_to(ROOT)), "source_games": len(games),
        "eligible_counts": counts, "selected_counts": valid_per_family,
        "selected_root_count": len(all_roots), "failures": dict(failures),
        "selected_roots": all_roots,
        "limitations": "source runs are historical full games; exact baseline roots require stock search replay and live prefix action parity",
    }
    (out_dir / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "roots.json").write_text(json.dumps(all_roots, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare] selected={len(all_roots)} by_family={valid_per_family} failures={dict(failures)}", flush=True)
    return inventory


def _trace_actions(path: Path) -> dict[tuple[int, int], list[list[int]]]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = ACTION_RE.match(line)
        if not m:
            continue
        rnd, player, ops_text = int(m[1]), int(m[2]), m[3]
        ops = [[int(k), int(a0), int(a1)] for k, a0, a1 in OP_RE.findall(ops_text)]
        if ops_text.strip() and not ops:
            raise RuntimeError(f"cannot parse action trace {path} r{rnd} p{player}")
        out[(rnd, player)] = ops
    return out


def _source_prefix(game: dict, round_no: int, player: int) -> dict:
    return {k: v for k, v in game["actions"].items()
            if k[0] < round_no or (k[0] == round_no and k[1] < player)}


def _check_prefix(game: dict, branch_log: Path, round_no: int, player: int) -> tuple[bool, str]:
    actual = _trace_actions(branch_log)
    expected = _source_prefix(game, round_no, player)
    mismatches = [(key, expected[key], actual.get(key)) for key in expected if actual.get(key) != expected[key]]
    missing = [key for key in expected if key not in actual]
    if mismatches or missing:
        return False, f"prefix mismatch={len(mismatches)} missing={len(missing)} first={mismatches[:1] or missing[:1]}"
    return True, f"matched_prefix_actions={len(expected)}"


def _branch_stderr(seed: int, suffix: str) -> list[Path]:
    return sorted((ROOT / "match_results").glob(f"ai*_az_bridge_ai_m52_criticleaf_seed{seed}_{suffix}.stderr.log"))


def _hp_diff_at(log_path: Path, seed: int, player: int, round_no: int, fallback: int | None = None):
    """Read C002-perspective HP at an absolute round from a trace, or terminal HP."""
    try:
        for rnd, side, state in replay_decisions(log_path, seed, {int(round_no)}):
            if rnd == int(round_no) and side == int(player):
                return int(state._g.base_hp(player)) - int(state._g.base_hp(1 - player)), "round"
    except (ValueError, KeyError):
        pass
    return fallback, "terminal_or_unavailable"


def _run_one(root: dict, variant: str, max_rounds: int, raw_dir: Path, tag_prefix: str) -> dict:
    game_path = SOURCE / root["game"]
    game = _parse_game(game_path)
    action = root["runner_up_action"] if variant == "menu_runner_up" else root["outside_action"]
    job_id = f"{root['id']}_{variant}_r{max_rounds}"
    tag = f"{tag_prefix}_{job_id}".replace("-", "_")
    spec_path = raw_dir / "specs" / f"{job_id}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "id": job_id, "seed": int(root["seed"]), "player": int(root["player"]),
        "round": int(root["round"]), "expected_stock": root["stock_action"],
        "expected_state_sha256": root["expected_state_sha256"], "replacement": action,
    }
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    env_values = {
        "AZAI_LEAF_CRITIC_CKPT": CRITIC,
        "AZAI_LEAF_CRITIC_GAMMA": "0.99",
        "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
        "AZAI_BRANCH_SPEC": str(spec_path.resolve()),
    }
    ai_env = ";".join(f"{k}={v}" for k, v in env_values.items())
    ai_seat = 0  # match_via_sdk's AI0 is C002 even when runnerup_first reverses engine seats.
    token = f"{root['seed']}r" if root["runnerup_first"] else str(root["seed"])
    cmd = [sys.executable, "-u", str(ROOT / "code" / "test_match" / "match_via_sdk.py"),
           "--trace-ops", f"--rounds={int(max_rounds)}", f"--ai0={M52_AI}", f"--ai1={RU_AI}",
           f"--ai{ai_seat}-env={ai_env}", token]
    env = os.environ.copy()
    env.update({"MVS_STDERR_SUFFIX": "1", "MVS_DEC_LAT": "1", "DSH_PROGRESS_SUFFIX": f"_{tag}"})
    out_path = raw_dir / f"{job_id}.log"
    t0 = time.monotonic()
    try:
        with out_path.open("wb") as output:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=output,
                                  stderr=subprocess.STDOUT, timeout=5400, check=False)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        rc = 124
    elapsed = time.monotonic() - t0
    prefix_ok, prefix_note = _check_prefix(game, out_path, int(root["round"]), int(root["player"]))
    text = out_path.read_text(encoding="utf-8", errors="replace")
    result_match = re.search(r"RESULT seed=\d+ .*?winner=(\S+) winner_side=(\S+) verdict=(\S+) "
                             r"engine_winner=(\S+) rounds=(\d+) terminal=(\w+) "
                             r"base_hp=(\d+),(\d+).*?illegal=(\d+)", text)
    marker_paths = _branch_stderr(int(root["seed"]), tag)
    marker_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in marker_paths)
    applied = f"[branch] applied id={job_id} " in marker_text
    root_action_seen = _trace_actions(out_path).get((int(root["round"]), int(root["player"]))) == action
    valid = rc == 0 and prefix_ok and applied and root_action_seen and result_match is not None
    rec = {
        "job_id": job_id, "root_id": root["id"], "variant": variant,
        "family": root["family"], "game": root["game"], "seed": root["seed"],
        "player": root["player"], "round": root["round"], "stage": root["stage"],
        "source_c002_win": root["source_c002_win"], "replacement": action,
        "returncode": rc, "elapsed_s": elapsed, "prefix_exact": prefix_ok,
        "prefix_note": prefix_note, "branch_marker": applied,
        "root_action_seen": root_action_seen, "stderr_files": [str(p.relative_to(ROOT)) for p in marker_paths],
        "log": str(out_path.relative_to(ROOT)), "valid": valid,
    }
    if result_match:
        winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = result_match.groups()
        rec.update({"winner": winner, "winner_side": winner_side, "verdict": verdict,
                    "engine_winner": engine_winner, "rounds": int(rounds),
                    "terminal": terminal == "True", "base_hp": [int(hp0), int(hp1)],
                    "illegal": int(illegal), "c002_hp_diff": int(hp0) - int(hp1)
                    if int(root["player"]) == 0 else int(hp1) - int(hp0)})
        source_hp_at_cutoff, source_hp_basis = _hp_diff_at(
            game_path, int(root["seed"]), int(root["player"]), int(rec["rounds"]),
            int(root["source_final_hp_diff_c002"]))
        h48_round = min(512, int(root["round"]) + 48)
        # --rounds=N reports exact HP at round N without logging a decision
        # there; an early terminal before N is absorbing and its final HP is
        # also the H48 endpoint. Full terminal traces beyond H48 need replay.
        branch_h48_fallback = (rec["c002_hp_diff"]
                               if rec["rounds"] == h48_round
                               or (rec["terminal"] and rec["rounds"] < h48_round)
                               else None)
        branch_h48, branch_h48_basis = _hp_diff_at(
            out_path, int(root["seed"]), int(root["player"]), h48_round,
            branch_h48_fallback)
        source_h48, source_h48_basis = _hp_diff_at(
            game_path, int(root["seed"]), int(root["player"]), h48_round,
            int(root["source_final_hp_diff_c002"]))
        rec.update({"source_hp_diff_at_branch_endpoint": source_hp_at_cutoff,
                    "source_hp_endpoint_basis": source_hp_basis,
                    "branch_h48_round": h48_round,
                    "branch_h48_hp_diff": branch_h48,
                    "branch_h48_basis": branch_h48_basis,
                    "source_h48_hp_diff": source_h48,
                    "source_h48_basis": source_h48_basis,
                    "delta_hp_h48_vs_source": (branch_h48 - source_h48)
                    if branch_h48 is not None and source_h48 is not None else None})
        if rec["illegal"] != 0:
            rec["valid"] = False
    else:
        rec["result_missing"] = True
    if not prefix_ok:
        rec["valid"] = False
    return rec


def _identity_smoke(root: dict, raw_dir: Path, tag_prefix: str) -> dict:
    """Run a short no-hook control then a one-shot branch through the same root."""
    game = _parse_game(SOURCE / root["game"])
    end_round = min(512, int(root["round"]) + 1)
    base_id = f"{root['id']}_baseline_smoke_r{end_round}"
    suffix = f"_{tag_prefix}_{base_id}"
    base_path = raw_dir / f"{base_id}.log"
    token = f"{root['seed']}r" if root["runnerup_first"] else str(root["seed"])
    baseline_env = ";".join((f"AZAI_LEAF_CRITIC_CKPT={CRITIC}",
                             "AZAI_LEAF_CRITIC_GAMMA=0.99", "AZAI_LEAF_CRITIC_HP_SCALE=1.0"))
    cmd = [sys.executable, "-u", str(ROOT / "code" / "test_match" / "match_via_sdk.py"),
           "--trace-ops", f"--rounds={end_round}", f"--ai0={M52_AI}", f"--ai1={RU_AI}",
           f"--ai0-env={baseline_env}", token]
    env = os.environ.copy(); env.update({"MVS_STDERR_SUFFIX": "1", "DSH_PROGRESS_SUFFIX": suffix})
    with base_path.open("wb") as output:
        rc0 = subprocess.run(cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                             timeout=1800, check=False).returncode
    prefix_ok, prefix_note = _check_prefix(game, base_path, int(root["round"]), int(root["player"]))
    actual = _trace_actions(base_path).get((int(root["round"]), int(root["player"])))
    if rc0 != 0 or not prefix_ok or actual != root["stock_action"]:
        raise RuntimeError(f"baseline smoke failed rc={rc0} prefix={prefix_note} stock={actual} expected={root['stock_action']}")
    # Identity intervention proves the one-shot hook and shared state hash independently of a changed outcome.
    identity = {**root, "runner_up_action": root["stock_action"]}
    identity_rec = _run_one(identity, "menu_runner_up", end_round, raw_dir, tag_prefix + "_identity")
    if not identity_rec["branch_marker"] or not identity_rec["prefix_exact"] or not identity_rec["root_action_seen"]:
        raise RuntimeError(f"identity branch smoke failed: {identity_rec}")
    replacement = root["outside_action"]
    variant_root = {**root, "outside_action": replacement}
    branch_rec = _run_one(variant_root, "outside", end_round, raw_dir, tag_prefix + "_changed")
    if not branch_rec["branch_marker"] or not branch_rec["prefix_exact"] or not branch_rec["root_action_seen"]:
        raise RuntimeError(f"changed branch smoke failed: {branch_rec}")
    return {"baseline_log": str(base_path.relative_to(ROOT)), "baseline_prefix": prefix_note,
            "baseline_stock_action": actual, "identity_branch": identity_rec, "changed_branch": branch_rec}


def _run_batch(roots: list[dict], raw_dir: Path, workers: int, tag_prefix: str) -> list[dict]:
    jobs = []
    for root in roots:
        # A terminal-subset continuation also supplies its H48 endpoint from
        # the same trace, so each (root,variant) is played exactly once.
        horizon = 512 if root.get("terminal_subset") else min(512, int(root["round"]) + 48)
        jobs.extend(((root, "menu_runner_up", horizon), (root, "outside", horizon)))
    results = []
    result_path = raw_dir / "branch_results.jsonl"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] phase=single_continuation jobs={len(jobs)} workers={workers}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, root, variant, horizon, raw_dir,
                               f"{tag_prefix}_{'TERM' if root.get('terminal_subset') else 'H48'}")
                   for root, variant, horizon in jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            rec = fut.result()
            results.append(rec)
            with result_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            print(f"[progress] {done}/{len(jobs)} {rec['job_id']} valid={rec['valid']} "
                  f"rounds={rec.get('rounds')} prefix={rec['prefix_exact']} branch={rec['branch_marker']} "
                  f"wall={rec['elapsed_s'] / 60:.1f}m", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prepare", "smoke", "run"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target-per-family", type=int, default=12)
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.workers < 1 or args.workers > 8:
        ap.error("workers must be between 1 and 8")
    if args.phase == "prepare":
        prepare(out_dir, args.target_per_family)
        return 0
    roots_path = out_dir / "roots.json"
    roots = json.loads(roots_path.read_text(encoding="utf-8"))
    if args.phase == "smoke":
        eligible = [r for r in roots if r.get("outside_action") is not None]
        if not eligible:
            raise RuntimeError("no selected root has an outside-menu action for smoke")
        early = [r for r in eligible if r["stage"] == "early"]
        smoke_root = min(early or eligible, key=lambda r: int(r["round"]))
        raw_dir = out_dir / "smoke"
        raw_dir.mkdir(parents=True, exist_ok=True)
        rec = _identity_smoke(smoke_root, raw_dir, "C027_SMOKE")
        (raw_dir / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[smoke] root={smoke_root['id']} r{smoke_root['round']} result=PASS", flush=True)
        return 0
    raw_dir = out_dir / "raw"
    branches = _run_batch(roots, raw_dir, args.workers, "C027")
    summary = {
        "roots": len(roots), "selected_by_family": dict(Counter(r["family"] for r in roots)),
        "branch_jobs": len(branches), "branch_valid": sum(bool(r["valid"]) for r in branches),
        "h48_hp_comparisons": sum(r.get("delta_hp_h48_vs_source") is not None for r in branches),
        "terminal_jobs": sum(bool(r.get("terminal_subset")) for r in roots) * 2,
        "terminal_valid": sum(bool(r["valid"] and r.get("terminal")) for r in branches),
        "terminal_roots": sum(bool(r.get("terminal_subset")) for r in roots),
        "source_replay": str(SOURCE.relative_to(ROOT)), "critic_gamma": 0.99,
        "branch_policy": "single root action replaced; both persistent agents continue under normal policies",
        "historical_actions_after_branch_used": False,
        "continuations_per_root_variant": 1,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    # Prefix fidelity failures are recorded as excluded observations, not collector crashes.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
