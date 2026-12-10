#!/usr/bin/env python3
"""C032: same-state C002 Lightning timing branches on archived terminal games."""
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
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "training_history" / "c032_lightning_timing_20261210"
SOURCE_DIRS = {
    "runnerup_7_14": ROOT / "match_results" / "ladder_logs" / "E3_G99_CRITICLEAF_VS_RUNNERUP_16",
    "runnerup_15_22": ROOT / "match_results" / "ladder_logs" / "C002_M52_RU_15_22_J8_20261203",
    "champion_15_30": ROOT / "match_results" / "ladder_logs" / "C002_M52_CHAMP_15_30_J8_20261203",
}
M52_AI = ROOT / "code" / "test_match" / "az_bridge_ai_m52_criticleaf.py"
RU_AI = (ROOT / "其他版本ai" / "saiblo-30th-AI" / "Game1" / "antgame_ai_cpp"
         / "cpp_lure_v4" / "build" / "ai_cpp_lure_v4.exe")
CHAMP_AI = ROOT / "其他版本ai" / "ant-war2-magica-v3" / "magica_v3_O0.exe"
CRITIC = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
MAX_WORKERS = 8
HOLD_ROOTS = {"21r": 63, "22r": 74, "28": 109, "29r": 314}
SELECTION_SEED = 32032

for _p in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import branch_c002_vs_runnerup as c027  # noqa: E402


def _setup_bridge():
    return c027._setup_bridge()


def _games() -> list[dict]:
    out = []
    for group, folder in SOURCE_DIRS.items():
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob("*.log")):
            game = c027._parse_game(path)
            game["source_path"] = str(path.relative_to(ROOT))
            game["source_group"] = group
            game["token"] = path.stem
            game["opponent"] = "champion" if group.startswith("champion") else "runnerup"
            out.append(game)
    return sorted(out, key=lambda g: (g["opponent"], g["seed"], g["player"], g["token"]))


def _timing_stage(rnd: int) -> str:
    return "early" if int(rnd) <= 160 else "later"


def _legal_lightning_positions(menu, state, player: int) -> list[list[int]]:
    from my_ai.az_intent import ppo_v3_pos as P
    positions = menu.positions(state, int(player), 17)
    rows = []
    for pos in positions:
        op = P._pos_to_operation(pos)
        if op is None or int(op.op_type) != 21:
            continue
        triple = [21, int(op.arg0), int(op.arg1)]
        if triple not in rows and c027._is_legal(state, int(player), triple):
            rows.append(triple)
    return rows


def _source_stock(searcher, state, player: int, rnd: int, actual: list[list[int]]) -> dict:
    if int(searcher.rollouts_per_candidate) != 64 or int(searcher.horizon) != 16:
        raise RuntimeError(f"C002 scorer changed: N={searcher.rollouts_per_candidate} H={searcher.horizon}")
    critic = getattr(searcher, "critic_leaf", None)
    if critic is None or abs(float(critic.gamma) - 0.99) > 1e-10:
        raise RuntimeError("C002 G99 leaf critic is not armed")
    searcher._decision_idx = int(rnd)
    result = searcher.search(state, int(player), temperature=1e-6)
    index = int(result.chosen_index)
    chosen_bundle = result.bundles[index] if 0 <= index < len(result.bundles) else []
    chosen = c027._bundle_ops(chosen_bundle)
    if chosen != actual:
        raise RuntimeError(f"canonical C002 mismatch at r{rnd} p{player}: source={actual} replay={chosen}")
    return {"action": chosen, "score": float(searcher.last_scores[index]),
            "menu": [c027._bundle_ops(x) for x in result.bundles],
            "scores": [float(x) for x in searcher.last_scores]}


def _score_lightning_only(searcher, state, player: int, rnd: int,
                          candidates: list[list[int]]) -> dict:
    import numpy as np
    if not candidates:
        return {"action": None, "score": None, "scores": [], "candidate_count": 0}
    old_idx = int(getattr(searcher, "_decision_idx", 0))
    old_only = bool(getattr(searcher, "only_extra", False))
    old_mc_root = getattr(searcher, "_mc_root", None)
    old_last = {key: value for key, value in vars(searcher).items() if key.startswith("last_")}
    try:
        searcher.set_only_extra(True)
        searcher._decision_idx = int(rnd)
        extra = [[list(triple)] for triple in candidates]
        result = searcher.search(state, int(player), temperature=1e-6, extra_bundles=extra)
        scores = np.asarray(searcher.last_scores, dtype=np.float64)
        if len(result.bundles) != len(candidates) or len(scores) != len(candidates):
            raise RuntimeError(f"lightning scorer menu mismatch: candidates={len(candidates)} "
                               f"bundles={len(result.bundles)} scores={len(scores)}")
        finite = [i for i, score in enumerate(scores) if np.isfinite(score)]
        if not finite:
            raise RuntimeError("all Lightning-only scores are nonfinite")
        best = max(finite, key=lambda i: (float(scores[i]), -i))
        return {"action": [candidates[best]], "score": float(scores[best]),
                "scores": [float(x) for x in scores], "candidate_count": len(candidates),
                "chosen_index": best, "positions": candidates}
    finally:
        searcher._decision_idx = old_idx
        searcher.set_only_extra(old_only)
        searcher._mc_root = old_mc_root
        for key, value in old_last.items():
            setattr(searcher, key, value)


def _state_for(game: dict, rnd: int, player: int):
    wanted = (int(rnd), int(player))
    for got_rnd, got_player, state in c027.replay_decisions(
            ROOT / game["source_path"], int(game["seed"]), {int(rnd)}):
        if (int(got_rnd), int(got_player)) == wanted:
            return state
    raise RuntimeError(f"source root state missing: {game['source_path']} r{rnd} p{player}")


def _inventory_rows(bridge, games: list[dict]) -> tuple[list[dict], dict]:
    inventory, candidates = [], []
    reason_counts = Counter()
    for game in games:
        searcher, _, _ = bridge.build_engine(int(game["seed"]), int(game["player"]))
        menu = searcher.candidate_fn
        if menu is None or int(getattr(menu, "k_pos", -1)) != 8:
            raise RuntimeError(f"expected C002 KPOS8 for {game['source_path']}: {getattr(menu, 'k_pos', None)}")
        own_rounds = {int(r) for r, p in game["actions"] if int(p) == int(game["player"])}
        rows_for_game = []
        for rnd, player, state in c027.replay_decisions(
                ROOT / game["source_path"], int(game["seed"]), own_rounds):
            if int(player) != int(game["player"]) or (int(rnd), int(player)) not in game["actions"]:
                continue
            actual = game["actions"][(int(rnd), int(player))]
            if actual and not (len(actual) == 1 and int(actual[0][0]) == 21):
                continue
            if int(rnd) > 470:
                continue
            hp_diff = int(state.bases[int(player)].hp) - int(state.bases[1 - int(player)].hp)
            if abs(hp_diff) > 5:
                continue
            light = _legal_lightning_positions(menu, state, int(player))
            if not light:
                reason_counts["no_legal_top8_lightning"] += 1
                continue
            if actual and actual[0] not in light:
                reason_counts["stock_lightning_not_in_top8"] += 1
                continue
            fingerprint, rng_state = c027.state_fingerprint(state)
            rows_for_game.append({
                "source_path": game["source_path"], "source_group": game["source_group"],
                "opponent": game["opponent"], "token": game["token"], "game": game["game"],
                "seed": int(game["seed"]), "player": int(player), "runnerup_first": bool(game["runnerup_first"]),
                "round": int(rnd), "timing_stage": _timing_stage(int(rnd)),
                "stock_action": actual, "family": "LIGHTNING" if actual else "HOLD",
                "hp_diff_at_root": hp_diff, "coins": int(state.coins[int(player)]),
                "lightning_cooldown": int(state.weapon_cooldowns[int(player)][1]),
                "lightning_positions": light, "expected_state_sha256": fingerprint,
                "engine_rng_state": int(rng_state), "source_c002_win": bool(game["c002_win"]),
                "source_winner": game["winner"], "source_final_hp": game["base_hp"],
                "source_final_hp_diff_c002": int(game["base_hp"][int(player)] - game["base_hp"][1 - int(player)]),
            })
        inventory.append({
            "source_path": game["source_path"], "source_group": game["source_group"],
            "opponent": game["opponent"], "token": game["token"], "seed": game["seed"],
            "player": game["player"], "eligible_root_count": len(rows_for_game),
            "hold_roots": sum(r["family"] == "HOLD" for r in rows_for_game),
            "lightning_roots": sum(r["family"] == "LIGHTNING" for r in rows_for_game),
        })
        candidates.extend(rows_for_game)
    summary = {
        "source_games": len(games), "eligible_states": len(candidates),
        "by_opponent_family": {
            op: {fam: sum(r["opponent"] == op and r["family"] == fam for r in candidates)
                 for fam in ("LIGHTNING", "HOLD")} for op in ("runnerup", "champion")},
        "by_player_family": {
            str(p): {fam: sum(r["player"] == p and r["family"] == fam for r in candidates)
                     for fam in ("LIGHTNING", "HOLD")} for p in (0, 1)},
        "by_timing_stage": {stage: sum(r["timing_stage"] == stage for r in candidates)
                            for stage in ("early", "later")},
        "reason_counts": dict(reason_counts),
    }
    return candidates, {"inventory": inventory, "summary": summary}


def _select_lightning(candidates: list[dict], opponent: str, excluded_tokens: set[str],
                      rng: random.Random, used_seeds: set[int]) -> list[dict]:
    selected = []
    for player, stage in product((0, 1), ("early", "later")):
        cell = [r for r in candidates if r["opponent"] == opponent and r["family"] == "LIGHTNING"
                and int(r["player"]) == player and r["timing_stage"] == stage
                and r["token"] not in excluded_tokens]
        by_token: dict[str, list[dict]] = defaultdict(list)
        for row in cell:
            by_token[row["token"]].append(row)
        games = list(by_token)
        rng.shuffle(games)
        for token in games:
            rng.shuffle(by_token[token])
        choice = next((by_token[token][0] for token in games
                       if int(by_token[token][0]["seed"]) not in used_seeds), None)
        if choice is None:
            raise RuntimeError(f"C032 eligible inventory cannot fill {opponent} P{player}/{stage} "
                               f"with a distinct seed; eligible_games={len(games)}")
        selected.append(choice)
        used_seeds.add(int(choice["seed"]))
    return selected


def prepare(out_dir: Path) -> dict:
    bridge = _setup_bridge()
    games = _games()
    candidates, audit = _inventory_rows(bridge, games)
    rng = random.Random(SELECTION_SEED)
    holds = []
    by_token: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        if row["opponent"] == "champion":
            by_token[row["token"]].append(row)
    for token, rnd in HOLD_ROOTS.items():
        rows = [r for r in by_token.get(token, []) if int(r["round"]) == int(rnd) and r["family"] == "HOLD"]
        if len(rows) != 1:
            raise RuntimeError(f"expected exactly one audited champion HOLD at {token} r{rnd}, got {len(rows)}")
        holds.append(rows[0])
    hold_tokens = {r["token"] for r in holds}
    ru = _select_lightning(candidates, "runnerup", set(), rng, set())
    champ = _select_lightning(candidates, "champion", hold_tokens, rng, {int(r["seed"]) for r in holds})
    roots = holds + ru + champ
    game_by_path = {g["source_path"]: g for g in games}
    inspected = []
    for root in roots:
        game = game_by_path[root["source_path"]]
        state = _state_for(game, int(root["round"]), int(root["player"]))
        searcher, _, _ = bridge.build_engine(int(root["seed"]), int(root["player"]))
        stock = _source_stock(searcher, state, int(root["player"]), int(root["round"]), root["stock_action"])
        root["stock_action"] = stock["action"]
        root["stock_score_hp"] = stock["score"]
        root["stock_menu_actions"] = stock["menu"]
        root["stock_menu_scores_hp"] = stock["scores"]
        root["id"] = f"{root['opponent']}_{root['token']}_p{root['player']}_r{root['round']}_{root['family'].lower()}"
        if root["family"] == "HOLD":
            root["now_score"] = _score_lightning_only(
                searcher, state, int(root["player"]), int(root["round"]), root["lightning_positions"])
            root["now_action"] = root["now_score"]["action"]
            next_own = sorted(int(r) for r, p in game["actions"]
                              if int(p) == int(root["player"]) and int(r) > int(root["round"]))
            root["next_own_round"] = next_own[0] if next_own else None
            root["defer_reuse_stock"] = False
            root["defer_stock_action"] = None
            if next_own:
                next_state = _state_for(game, int(next_own[0]), int(root["player"]))
                source_next = game["actions"][(int(next_own[0]), int(root["player"]))]
                next_light = _legal_lightning_positions(searcher.candidate_fn, next_state, int(root["player"]))
                next_stock = _source_stock(searcher, next_state, int(root["player"]), int(next_own[0]), source_next)
                root["defer_score"] = _score_lightning_only(
                    searcher, next_state, int(root["player"]), int(next_own[0]), next_light)
                root["defer_stock_action"] = source_next
                root["defer_reuse_stock"] = bool(source_next == root["defer_score"]["action"]
                                                  and len(source_next) == 1 and source_next[0][0] == 21)
                root["next_stock_action"] = next_stock["action"]
                root["next_lightning_positions"] = next_light
                root["next_state_sha256"], root["next_engine_rng_state"] = c027.state_fingerprint(next_state)
        else:
            if not root["stock_action"] or root["stock_action"][0] not in root["lightning_positions"]:
                raise RuntimeError(f"archived stock Lightning outside top8 at {root['id']}")
            root["now_action"] = root["stock_action"]
            root["now_reuse_stock"] = True
            root["defer_reuse_stock"] = False
            next_own = sorted(int(r) for r, p in game["actions"]
                              if int(p) == int(root["player"]) and int(r) > int(root["round"]))
            root["next_own_round_source"] = next_own[0] if next_own else None
        root["source_result"] = {
            "winner": game["winner"], "winner_side": game["winner_side"],
            "rounds": game["rounds"], "hp": game["base_hp"], "c002_win": game["c002_win"],
            "illegal": 0, "verdict": "engine", "terminal": True,
        }
        inspected.append(root)
    if len(inspected) != 12 or sum(r["family"] == "HOLD" for r in inspected) != 4:
        raise RuntimeError(f"unexpected C032 selected cohort: {len(inspected)} roots")
    if len({r["source_path"] for r in inspected}) != 12:
        raise RuntimeError("C032 selected more than one root from a source game")
    selection = {
        "selection_seed": SELECTION_SEED,
        "rule": "four exhaustive champion HOLD roots; per opponent one Lightning in each P0/P1 x early/later cell; seeded shuffle of games/roots; unique seeds within each Lightning cohort; avoid champion HOLD source games",
        "roots": inspected,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(audit["inventory"], ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "inventory_summary.json").write_text(json.dumps(audit["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "roots.json").write_text(json.dumps(inspected, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {"roots": len(inspected), "by_opponent": {}, "by_family": {},
              "unique_seed_count": len({int(r["seed"]) for r in inspected}),
              "hold_defer_reuse_stock": sum(bool(r.get("defer_reuse_stock")) for r in holds),
              "hold_defer_requires_new_branch": sum(not bool(r.get("defer_reuse_stock")) for r in holds),
              "formal_new_jobs": 0}
    for group in ("runnerup", "champion"):
        counts["by_opponent"][group] = sum(r["opponent"] == group for r in inspected)
    for family in ("LIGHTNING", "HOLD"):
        counts["by_family"][family] = sum(r["family"] == family for r in inspected)
    for p in (0, 1):
        counts.setdefault("by_player", {})[str(p)] = sum(int(r["player"]) == p for r in inspected)
    counts["formal_new_jobs"] = len(_jobs(inspected))
    (out_dir / "prepare_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps({"inventory": audit["summary"], "selected": counts,
                      "root_ids": [r["id"] for r in inspected]}, indent=2), flush=True)
    return counts


RESULT_RE = re.compile(r"RESULT seed=(\d+) .*?winner=(\S+) winner_side=(\S+) verdict=(\S+) "
                       r"engine_winner=(\S+) rounds=(\d+) terminal=(\w+) "
                       r"base_hp=(\d+),(\d+).*?illegal=(\d+)")


def _parse_result(text: str) -> dict | None:
    m = RESULT_RE.search(text)
    if not m:
        return None
    seed, winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = m.groups()
    return {"seed": int(seed), "winner": winner, "winner_side": winner_side, "verdict": verdict,
            "engine_winner": engine_winner, "rounds": int(rounds), "terminal": terminal == "True",
            "base_hp": [int(hp0), int(hp1)], "illegal": int(illegal)}


def _branch_spec(root: dict, variant: str, job_id: str) -> dict:
    follow = None
    replacement = (root["now_action"] if variant == "now" else
                   root["stock_action"] if variant == "stock" else [])
    if variant == "defer":
        follow = {"kind": "lightning", "class_id": 17, "max_positions": 8}
    elif variant not in ("now", "stock"):
        raise ValueError(variant)
    return {"id": job_id, "seed": root["seed"], "player": root["player"],
            "round": root["round"], "expected_stock": root["stock_action"],
            "expected_state_sha256": root["expected_state_sha256"],
            "replacement": replacement, "followup": follow}


def _run_one(root: dict, variant: str, out_dir: Path, tag_prefix: str,
             max_seconds: int = 5400, smoke: bool = False,
             recovery_path: Path | None = None) -> dict:
    out_dir = out_dir.resolve()
    job_id = f"{root['id']}_{variant}"
    tag = f"{tag_prefix}_{job_id}".replace("-", "_")
    spec_path = out_dir / "specs" / f"{job_id}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec = _branch_spec(root, variant, job_id)
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    env_values = {"AZAI_LEAF_CRITIC_CKPT": CRITIC, "AZAI_LEAF_CRITIC_GAMMA": "0.99",
                  "AZAI_LEAF_CRITIC_HP_SCALE": "1.0", "AZAI_BRANCH_SPEC": str(spec_path.resolve()),
                  "AZAI_TORCH_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    ai_env = ";".join(f"{k}={v}" for k, v in env_values.items())
    opponent = str(RU_AI if root["opponent"] == "runnerup" else CHAMP_AI)
    cmd = [sys.executable, "-u", str(ROOT / "code" / "test_match" / "match_via_sdk.py"),
           "--trace-ops", f"--ai0={M52_AI}", f"--ai1={opponent}", f"--ai0-env={ai_env}", str(root["token"])]
    if smoke:
        cmd.insert(3, f"--rounds={int(root['round']) + 4}")
    env = os.environ.copy()
    env.update({"MVS_STDERR_SUFFIX": "1",
                "DSH_PROGRESS_SUFFIX": f"_C032_{tag}", "MVS_TIMEOUT_SECONDS": "1800"})
    env.pop("MVS_RECOVER_OPS_JSON", None)
    if recovery_path is not None:
        env["MVS_RECOVER_OPS_JSON"] = str(recovery_path.resolve())
    if root["opponent"] == "champion":
        env["MVS_MAGICA_DLL_DIR"] = "C:/mingw64/bin"
    out_path = out_dir / f"{job_id}.log"
    started = time.monotonic()
    try:
        with out_path.open("wb") as output:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=output,
                                  stderr=subprocess.STDOUT, timeout=max_seconds, check=False)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        rc = 124
    elapsed = time.monotonic() - started
    game = c027._parse_game(ROOT / root["source_path"])
    prefix_ok, prefix_note = c027._check_prefix(
        {**game, "source_path": root["source_path"]}, out_path, int(root["round"]), int(root["player"]))
    text = out_path.read_text(encoding="utf-8", errors="replace")
    result = _parse_result(text)
    stderr_paths = sorted((ROOT / "match_results").glob(
        f"ai*_az_bridge_ai_m52_criticleaf_seed{root['seed']}_C032_{tag}.stderr.log"))
    stderr_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in stderr_paths)
    marker = f"[branch] applied id={job_id} " in stderr_text
    trace = c027._trace_actions(out_path)
    replacement = spec["replacement"]
    root_seen = trace.get((int(root["round"]), int(root["player"]))) == replacement
    follow_lines = [line.strip() for line in stderr_text.splitlines() if "[branch_followup]" in line]
    applied = next((line for line in follow_lines
                    if f"[branch_followup] applied id={job_id} " in line and "kind=lightning" in line), None)
    follow_round = None
    follow_action = None
    if applied:
        match = re.search(r"kind=lightning round=(\d+).*?action=(\[\[.*?\]\])", applied)
        if match:
            follow_round = int(match.group(1))
            try:
                follow_action = json.loads(match.group(2))
            except json.JSONDecodeError:
                pass
    follow_trace_ok = bool(follow_round is not None and follow_action is not None
                           and trace.get((follow_round, int(root["player"]))) == follow_action
                           and follow_round == int(root["round"]) + 1)
    final_follow = next((line for line in reversed(follow_lines) if " final " in line), None)
    next_own = min((rnd for rnd, player in trace
                    if player == int(root["player"]) and rnd > int(root["round"])), default=None)
    if variant != "defer":
        follow_status = "not_applicable"
    elif applied:
        follow_status = "applied" if follow_trace_ok else "applied_trace_mismatch"
    elif result and result["terminal"] and next_own is None:
        follow_status = "terminal_before_next_own_turn"
    elif any("unavailable" in line for line in follow_lines):
        follow_status = "unavailable"
    else:
        follow_status = "missing_follow_marker"
    terminal_ok = bool(result and result["terminal"] and result["verdict"] == "engine"
                       and result["illegal"] == 0)
    valid = bool(rc == 0 and prefix_ok and marker and root_seen
                 and (terminal_ok or (smoke and result and result["illegal"] == 0))
                 and (variant != "defer" or follow_status in
                      ("applied", "terminal_before_next_own_turn", "unavailable")))
    rec = {"job_id": job_id, "root_id": root["id"], "variant": variant,
           "source_path": root["source_path"], "source_group": root["source_group"],
           "opponent": root["opponent"], "seed": root["seed"], "player": root["player"],
           "round": root["round"], "family": root["family"], "returncode": rc,
           "elapsed_s": elapsed, "prefix_exact": prefix_ok, "prefix_note": prefix_note,
           "branch_marker": marker, "root_action_expected": replacement, "root_action_seen": root_seen,
           "followup_status": follow_status, "followup_line": applied,
           "followup_final_line": final_follow, "followup_round": follow_round,
           "followup_action": follow_action, "followup_trace_exact": follow_trace_ok,
           "next_own_round_in_trace": next_own,
           "stderr_files": [str(p.relative_to(ROOT)) for p in stderr_paths],
           "log": str(out_path.relative_to(ROOT)), "valid": valid}
    if result:
        rec.update(result)
        rec["c002_hp_diff"] = int(result["base_hp"][int(root["player"])]
                                   - result["base_hp"][1 - int(root["player"])])
        rec["c002_win"] = result["winner_side"] == f"p{root['player']}"
    return rec


def _collect_existing(root: dict, variant: str, out_dir: Path, tag_prefix: str) -> dict:
    """Validate a completed raw SDK log after a launcher-side collector failure."""
    out_dir = out_dir.resolve()
    job_id = f"{root['id']}_{variant}"
    tag = f"{tag_prefix}_{job_id}".replace("-", "_")
    spec_path = out_dir / "specs" / f"{job_id}.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out_path = out_dir / f"{job_id}.log"
    if not out_path.is_file():
        raise FileNotFoundError(out_path)
    game = c027._parse_game(ROOT / root["source_path"])
    prefix_ok, prefix_note = c027._check_prefix(
        {**game, "source_path": root["source_path"]}, out_path, int(root["round"]), int(root["player"]))
    text = out_path.read_text(encoding="utf-8", errors="replace")
    result = _parse_result(text)
    stderr_paths = sorted((ROOT / "match_results").glob(
        f"ai*_az_bridge_ai_m52_criticleaf_seed{root['seed']}_C032_{tag}.stderr.log"))
    stderr_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in stderr_paths)
    marker = f"[branch] applied id={job_id} " in stderr_text
    trace = c027._trace_actions(out_path)
    replacement = spec["replacement"]
    root_seen = trace.get((int(root["round"]), int(root["player"]))) == replacement
    follow_lines = [line.strip() for line in stderr_text.splitlines() if "[branch_followup]" in line]
    applied = next((line for line in follow_lines
                    if f"[branch_followup] applied id={job_id} " in line and "kind=lightning" in line), None)
    follow_round = follow_action = None
    if applied:
        match = re.search(r"kind=lightning round=(\d+).*?action=(\[\[.*?\]\])", applied)
        if match:
            follow_round = int(match.group(1))
            follow_action = json.loads(match.group(2))
    follow_trace_ok = bool(follow_round is not None and follow_action is not None
                           and trace.get((follow_round, int(root["player"]))) == follow_action
                           and follow_round == int(root["round"]) + 1)
    final_follow = next((line for line in reversed(follow_lines) if " final " in line), None)
    next_own = min((rnd for rnd, player in trace
                    if player == int(root["player"]) and rnd > int(root["round"])), default=None)
    if variant != "defer":
        follow_status = "not_applicable"
    elif applied:
        follow_status = "applied" if follow_trace_ok else "applied_trace_mismatch"
    elif result and result["terminal"] and next_own is None:
        follow_status = "terminal_before_next_own_turn"
    elif any("unavailable" in line for line in follow_lines):
        follow_status = "unavailable"
    else:
        follow_status = "missing_follow_marker"
    terminal_ok = bool(result and result["terminal"] and result["verdict"] == "engine"
                       and result["illegal"] == 0)
    valid = bool(prefix_ok and marker and root_seen and terminal_ok
                 and (variant != "defer" or follow_status in
                      ("applied", "terminal_before_next_own_turn", "unavailable")))
    rec = {"job_id": job_id, "root_id": root["id"], "variant": variant,
           "opponent": root["opponent"], "seed": root["seed"], "player": root["player"],
           "round": root["round"], "family": root["family"], "returncode": None,
           "sdk_exit_code_captured": False, "launcher_exit": 1,
           "prefix_exact": prefix_ok, "prefix_note": prefix_note, "branch_marker": marker,
           "root_action_expected": replacement, "root_action_seen": root_seen,
           "followup_status": follow_status, "followup_line": applied,
           "followup_final_line": final_follow, "followup_round": follow_round,
           "followup_action": follow_action, "followup_trace_exact": follow_trace_ok,
           "next_own_round_in_trace": next_own,
           "stderr_files": [str(p.relative_to(ROOT)) for p in stderr_paths],
           "log": str(out_path.relative_to(ROOT)), "valid_raw": valid, "valid": valid}
    if result:
        rec.update(result)
        rec["c002_hp_diff"] = int(result["base_hp"][int(root["player"])]
                                   - result["base_hp"][1 - int(root["player"])])
        rec["c002_win"] = result["winner_side"] == f"p{root['player']}"
    return rec


def collect_existing(roots: list[dict], out_dir: Path, tag_prefix: str,
                     variants_by_root: dict[str, list[str]]) -> dict:
    """Rebuild summary JSONL from completed SDK logs; does not launch games."""
    results = []
    for root in roots:
        for variant in variants_by_root[root["id"]]:
            rec = _collect_existing(root, variant, out_dir / "raw", tag_prefix)
            results.append(rec)
            print(f"[collect] {rec['job_id']} valid_raw={rec['valid_raw']} "
                  f"terminal={rec.get('terminal')} rounds={rec.get('rounds')} "
                  f"prefix={rec['prefix_exact']} root={rec['root_action_seen']} "
                  f"followup={rec['followup_status']}", flush=True)
    result_path = out_dir / "raw" / "branch_results.jsonl"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
                           encoding="utf-8")
    summary = {"roots": len(roots), "raw_branches": len(results),
               "valid_raw_branches": sum(bool(r["valid_raw"]) for r in results),
               "invalid_raw_jobs": [r["job_id"] for r in results if not r["valid_raw"]],
               "launcher_exit": 1, "launcher_exit_reason": "post-game Windows relative_path collection error",
               "sdk_exit_code_captured": False,
               "followup_status": dict(Counter(r["followup_status"] for r in results
                                                if r["variant"] == "defer")),
               "records": results}
    (out_dir / "collection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    print(f"[collection-summary] {json.dumps({k:v for k,v in summary.items() if k!='records'}, ensure_ascii=False)}",
          flush=True)
    return summary


def _source_record(root: dict) -> dict:
    game = c027._parse_game(ROOT / root["source_path"])
    trace = c027._trace_actions(ROOT / root["source_path"])
    root_seen = trace.get((int(root["round"]), int(root["player"]))) == root["stock_action"]
    next_own = root.get("next_own_round") if root["family"] == "HOLD" else root.get("next_own_round_source")
    next_action = trace.get((int(next_own), int(root["player"]))) if next_own is not None else None
    same_next = bool(root.get("defer_reuse_stock"))
    return {"job_id": f"{root['id']}_stock", "root_id": root["id"], "variant": "stock",
            "source_path": root["source_path"], "source_group": root["source_group"],
            "opponent": root["opponent"], "seed": root["seed"], "player": root["player"],
            "round": root["round"], "family": root["family"], "returncode": 0,
            "elapsed_s": None, "prefix_exact": root_seen, "root_action_seen": root_seen,
            "followup_status": ("source_lightning" if root["family"] == "HOLD" and next_action
                                and len(next_action) == 1 and next_action[0][0] == 21 else "not_applicable"),
            "followup_round": next_own if same_next else None,
            "followup_action": next_action, "followup_trace_exact": same_next,
            "next_own_round_in_trace": next_own, "log": root["source_path"],
            "valid": bool(root_seen and game["winner"] and game["base_hp"]),
            "verdict": "engine", "terminal": True, "illegal": 0,
            "winner": game["winner"], "winner_side": game["winner_side"], "rounds": game["rounds"],
            "base_hp": game["base_hp"], "c002_hp_diff": int(game["base_hp"][int(root["player"])]
                                                              - game["base_hp"][1 - int(root["player"])]),
            "c002_win": bool(game["c002_win"])}


def _bootstrap_seed(rows: list[dict], field: str, seed: int = 32032, n: int = 20000) -> list[float] | None:
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(float(row[field]))
    if len(by_seed) < 2:
        return None
    rng = random.Random(seed)
    clusters = list(by_seed.values())
    means = []
    for _ in range(n):
        sample = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        values = [v for cluster in sample for v in cluster]
        means.append(sum(values) / len(values))
    means.sort()
    return [means[int(0.025 * n)], means[int(0.975 * n)]]


def _comparison(roots: list[dict], results: list[dict], out_dir: Path) -> dict:
    import statistics
    by_key = {(r["root_id"], r["variant"]): r for r in results}
    rows = []
    for root in roots:
        stock = by_key.get((root["id"], "stock"))
        now = by_key.get((root["id"], "now"), stock if root["family"] == "LIGHTNING" else None)
        defer = by_key.get((root["id"], "defer"),
                           stock if root["family"] == "HOLD" and root.get("defer_reuse_stock") else None)
        if stock is None or now is None or defer is None:
            continue
        row = {"root_id": root["id"], "opponent": root["opponent"], "seed": int(root["seed"]),
               "player": int(root["player"]), "round": int(root["round"]), "stage": root["timing_stage"],
               "family": root["family"], "stock_action": root["stock_action"],
               "now_action": root["now_action"], "defer_reuse_stock": bool(root.get("defer_reuse_stock")),
               "stock_hp_diff": stock.get("c002_hp_diff"), "now_hp_diff": now.get("c002_hp_diff"),
               "defer_hp_diff": defer.get("c002_hp_diff"), "stock_win": stock.get("c002_win"),
               "now_win": now.get("c002_win"), "defer_win": defer.get("c002_win"),
               "defer_status": defer.get("followup_status"),
               "now_vs_stock_hp": now["c002_hp_diff"] - stock["c002_hp_diff"],
               "defer_vs_stock_hp": defer["c002_hp_diff"] - stock["c002_hp_diff"],
               "defer_vs_now_hp": defer["c002_hp_diff"] - now["c002_hp_diff"],
               "now_vs_stock_win_flip": now.get("c002_win") != stock.get("c002_win"),
               "defer_vs_stock_win_flip": defer.get("c002_win") != stock.get("c002_win")}
        rows.append(row)
    pairs = {}
    for field in ("now_vs_stock_hp", "defer_vs_stock_hp", "defer_vs_now_hp"):
        values = [float(r[field]) for r in rows]
        pairs[field] = {"n": len(values), "mean": statistics.mean(values) if values else None,
                        "median": statistics.median(values) if values else None,
                        "positive_equal_negative": [sum(v > 0 for v in values), sum(v == 0 for v in values),
                                                    sum(v < 0 for v in values)],
                        "seed_cluster_bootstrap_95": _bootstrap_seed(rows, field)}
    strata = {}
    for family in ("HOLD", "LIGHTNING"):
        subset = [r for r in rows if r["family"] == family]
        strata[family] = {"n": len(subset),
                          "now_vs_stock_mean": statistics.mean(r["now_vs_stock_hp"] for r in subset) if subset else None,
                          "defer_vs_stock_mean": statistics.mean(r["defer_vs_stock_hp"] for r in subset) if subset else None,
                          "defer_vs_now_mean": statistics.mean(r["defer_vs_now_hp"] for r in subset) if subset else None}
    summary = {"n_roots": len(rows), "paired_hp": pairs, "by_root_family": strata,
               "root_comparisons": rows,
               "new_branches": sum(r["variant"] != "stock" for r in results),
               "all_valid": len(rows) == len(roots) and all(r["valid"] for r in results)}
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _jobs(roots: list[dict]) -> list[tuple[dict, str]]:
    jobs = []
    for root in roots:
        if root["family"] == "HOLD":
            jobs.append((root, "now"))
            if not root.get("defer_reuse_stock"):
                jobs.append((root, "defer"))
        else:
            jobs.append((root, "defer"))
    return jobs


def _champion_recovery_schedule(root: dict, out_dir: Path) -> Path:
    """Archive Magica's exact actions through the C002 intervention root."""
    game = c027._parse_game(ROOT / root["source_path"])
    actions = game["actions"]
    champion_side = 1 - int(root["player"])
    rows = []
    for rnd in range(int(root["round"]) + 1):
        champion_key = (rnd, champion_side)
        c002_key = (rnd, int(root["player"]))
        if champion_key not in actions:
            raise RuntimeError(f"missing archived champion action {root['id']} {champion_key}")
        c002_ops = actions.get(c002_key)
        if rnd < int(root["round"]) and c002_ops is None:
            raise RuntimeError(f"missing archived C002 prefix action {root['id']} {c002_key}")
        rows.append({"round": rnd, f"p{champion_side}_ops": actions[champion_key],
                     f"p{int(root['player'])}_ops": c002_ops if rnd < int(root["round"]) else None})
    schedule = {"seed": int(root["seed"]), "rounds": rows}
    recovery_dir = out_dir / "recovery"
    recovery_dir.mkdir(parents=True, exist_ok=True)
    path = recovery_dir / f"{root['id']}.json"
    path.write_text(json.dumps(schedule, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_recovered_champion(roots: list[dict], out_dir: Path, workers: int) -> dict:
    """Run fresh champion controls and interventions from exact recovered prefixes."""
    if not roots or any(r["opponent"] != "champion" for r in roots):
        raise ValueError("recovered champion batch requires champion-only roots")
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be 1..{MAX_WORKERS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for root in roots:
        schedule = _champion_recovery_schedule(root, out_dir)
        if root["family"] == "HOLD":
            variants = ("stock", "now", "defer")
        else:
            # For an archived Lightning root, stock and now are the same root action.
            variants = ("stock", "defer")
        jobs.extend((root, variant, schedule) for variant in variants)
    result_path = out_dir / "branch_results.jsonl"
    result_path.write_text("", encoding="utf-8")
    print(f"[C032-recovered] roots={len(roots)} new_jobs={len(jobs)} workers={workers} "
          f"fresh_identity_controls={len(roots)}", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, root, variant, out_dir / "raw", "C032_RECOVERED",
                               5400, False, schedule): (root, variant)
                   for root, variant, schedule in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            rec = future.result()
            root, variant = futures[future]
            rec["recovery_prefix_rounds"] = int(root["round"]) + 1
            rec["fresh_recovered_control"] = variant == "stock"
            rec["archive_stock_hp_diff"] = int(root["source_final_hp"][int(root["player"])]
                                               - root["source_final_hp"][1 - int(root["player"])])
            results.append(rec)
            with result_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[progress-recovered] {done}/{len(jobs)} {rec['job_id']} "
                  f"valid={rec['valid']} terminal={rec.get('terminal')} "
                  f"rounds={rec.get('rounds')} followup={rec['followup_status']} "
                  f"elapsed={rec['elapsed_s']/60:.1f}m", flush=True)
    by_key = {(r["root_id"], r["variant"]): r for r in results}
    comparisons = []
    for root in roots:
        stock = by_key[(root["id"], "stock")]
        now = by_key.get((root["id"], "now"), stock)
        defer = by_key[(root["id"], "defer")]
        comparisons.append({"root_id": root["id"], "seed": root["seed"], "player": root["player"],
                            "round": root["round"], "family": root["family"],
                            "archive_hp_diff": stock["archive_stock_hp_diff"],
                            "fresh_stock_hp_diff": stock.get("c002_hp_diff"),
                            "now_hp_diff": now.get("c002_hp_diff"), "defer_hp_diff": defer.get("c002_hp_diff"),
                            "now_minus_fresh_stock": now.get("c002_hp_diff", 0) - stock.get("c002_hp_diff", 0),
                            "defer_minus_fresh_stock": defer.get("c002_hp_diff", 0) - stock.get("c002_hp_diff", 0),
                            "defer_minus_now": defer.get("c002_hp_diff", 0) - now.get("c002_hp_diff", 0),
                            "stock_valid": stock["valid"], "now_valid": now["valid"], "defer_valid": defer["valid"],
                            "defer_status": defer["followup_status"]})
    summary = {"roots": len(roots), "new_jobs": len(jobs),
               "valid_terminal_jobs": sum(bool(r["valid"]) for r in results),
               "invalid_jobs": [r["job_id"] for r in results if not r["valid"]],
               "followup_status": dict(Counter(r["followup_status"] for r in results if r["variant"] == "defer")),
               "comparison_roots": comparisons,
               "control_note": "fresh recovered identity-stock; archived terminal shown descriptively only"}
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary-recovered] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def smoke(roots: list[dict], out_dir: Path) -> dict:
    smoke_dir = out_dir / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    holds = [r for r in roots if r["family"] == "HOLD"]
    lightning = [r for r in roots if r["family"] == "LIGHTNING"]
    jobs = []
    if holds and lightning:
        hold = next((r for r in holds if int(r["player"]) == 1), holds[0])
        light = next((r for r in lightning if int(r["player"]) == 0), lightning[0])
        jobs = [(hold, "now"), (light, "defer")]
    elif lightning:
        jobs = [(lightning[0], "defer")]
    else:
        raise RuntimeError("no C032 smoke-eligible roots")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_run_one, root, variant, smoke_dir, "C032_SMOKE",
                               max_seconds=300, smoke=True) for root, variant in jobs]
        results = [future.result() for future in futures]
    for row in results:
        if not row["valid"]:
            raise RuntimeError(f"C032 smoke failed: {row}")
        if row["variant"] == "defer" and row["followup_status"] != "applied":
            raise RuntimeError(f"C032 delayed Lightning smoke did not apply: {row}")
    summary = {"results": results}
    (smoke_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run(roots: list[dict], out_dir: Path, workers: int) -> dict:
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be 1..{MAX_WORKERS}")
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(roots)
    result_path = raw_dir / "branch_results.jsonl"
    result_path.write_text("", encoding="utf-8")
    results = [_source_record(root) for root in roots]
    with result_path.open("a", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[C032] roots={len(roots)} new_jobs={len(jobs)} workers={workers} source_reused={len(roots)}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, root, variant, raw_dir, "C032_FORMAL"): (root, variant)
                   for root, variant in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            rec = future.result()
            results.append(rec)
            with result_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[progress] {done}/{len(jobs)} {rec['job_id']} valid={rec['valid']} "
                  f"terminal={rec.get('terminal')} rounds={rec.get('rounds')} "
                  f"followup={rec['followup_status']} elapsed={rec['elapsed_s']/60:.1f}m", flush=True)
    comp = _comparison(roots, results, out_dir)
    new_results = [r for r in results if r["variant"] != "stock"]
    summary = {"roots": len(roots), "new_jobs": len(jobs), "records": len(results),
               "valid_new_branches": sum(bool(r["valid"]) for r in new_results),
               "invalid_new_branches": [r["job_id"] for r in new_results if not r["valid"]],
               "source_reused": sum(r["variant"] == "stock" and r["valid"] for r in results),
               "followup_status": dict(Counter(r["followup_status"] for r in results if r["variant"] == "defer")),
               "workers": workers, "comparison_roots": comp["n_roots"],
               "comparison_all_valid": comp["all_valid"], "paired_hp": comp["paired_hp"]}
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prepare", "smoke", "run", "collect"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--subset", choices=("all", "runnerup", "champion"), default="all")
    ap.add_argument("--roots-file", type=Path, default=None)
    ap.add_argument("--fresh-recovered", action="store_true",
                    help="run champion-only fresh stock/now/defer continuations with archived Magica prefix recovery")
    ap.add_argument("--root-ids", default=None,
                    help="optional comma-separated root IDs for resumable batches")
    args = ap.parse_args()
    if args.phase == "prepare":
        prepare(args.out_dir)
        return 0
    root_path = args.roots_file or (args.out_dir / "roots.json")
    if not root_path.is_file():
        raise FileNotFoundError(f"run --phase prepare first: {root_path}")
    roots = json.loads(root_path.read_text(encoding="utf-8"))
    if args.subset != "all":
        roots = [row for row in roots if row["opponent"] == args.subset]
        if not roots:
            raise RuntimeError(f"no roots for requested subset={args.subset}")
    if args.root_ids:
        wanted = set(args.root_ids.split(","))
        roots = [row for row in roots if row["id"] in wanted]
        if {row["id"] for row in roots} != wanted:
            raise RuntimeError(f"unknown requested root IDs: {sorted(wanted - {row['id'] for row in roots})}")
    if args.phase == "smoke":
        smoke(roots, args.out_dir)
        return 0
    if args.phase == "collect":
        if args.fresh_recovered:
            variants = {r["id"]: ((["stock", "now", "defer"] if r["family"] == "HOLD"
                                   else ["stock", "defer"])) for r in roots}
            tag_prefix = "C032_RECOVERED"
        elif args.subset == "runnerup":
            variants = {r["id"]: ["defer"] for r in roots}
            tag_prefix = "C032_FORMAL"
        else:
            raise RuntimeError("collect requires --fresh-recovered or --subset runnerup")
        summary = collect_existing(roots, args.out_dir, tag_prefix, variants)
        return 0 if summary["valid_raw_branches"] == summary["raw_branches"] else 2
    summary = (run_recovered_champion(roots, args.out_dir, args.workers) if args.fresh_recovered
               else run(roots, args.out_dir, args.workers))
    if args.fresh_recovered:
        return 0 if summary["valid_terminal_jobs"] == summary["new_jobs"] else 2
    return 0 if summary["valid_new_branches"] == summary["new_jobs"] and summary["comparison_all_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
