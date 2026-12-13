"""Strict, single-process audit of paired top-1 PPO + S1HP mirror logs."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

from audit_external_paired import read_engine_result
from audit_m52_actor_mirror import _path_key, _seed_values
from replay_adaptive_decisions import GameStateFacade, Operation, OperationType, ROOT


LABEL = "ppo_v3_ai"
COMMON = {"AZAI_PPO_POS_SOURCE": "s1hp", "AZAI_PPO_TEMP": "0", "AZAI_PPO_DEVICE": "cpu",
          "AZAI_PPO_TORCH_THREADS": "1", "AZAI_FEAT_FAST_BOARD": "1"}
ACTION = re.compile(r"^\s*\[round (\d+)\] p([01])\(ppo_v3_ai\) 原文=(.+?) -> (\[.*\])$", re.M)
SUMMARY = re.compile(r"^\[bridge\] illegal-summary seed=(\d+) cold=False illegal_total=0 "
                     r"checked_ops=(\d+) holds=p0:(\d+),p1:(\d+) by_side=\{0:0,1:0\} "
                     r"by_kind=\{\} mismatch=0 .* rounds=(\d+)$", re.M)


def verify_config(text, seed, a_seat, actors, intervention=None):
    if (f"[bridge] max_rounds=512  seeds=[({seed}, False, '{seed}')]" not in text or
            "[bridge] judge=cpp_engine (in-process GameStateFacade)" not in text):
        raise ValueError("expected one unswapped SDK seed and native judge")
    for i in (0, 1):
        scripts = re.findall(rf"^\[bridge\] AI{i}=(.+)$", text, re.M)
        specs = re.findall(rf"^\[bridge\] AI{i} spec: args=\[\] cwd=None env=(.+)$", text, re.M)
        if (len(scripts) != 1 or _path_key(scripts[0]) != _path_key(ROOT / "code/test_match/ppo_v3_ai.py")
                or len(specs) != 1):
            raise ValueError(f"bad AI{i} entry point or spec")
        env = ast.literal_eval(specs[0])
        arm = "A" if i == a_seat else "B"
        expected = COMMON.copy()
        if intervention:
            expected["AZAI_PPO_FUTURE_INPUT"] = intervention if arm == "A" else "real"
        if _path_key(env.pop("AZAI_PPO_CKPT")) != _path_key(actors[arm]) or env != expected:
            raise ValueError(f"AI{i} does not match {arm} checkpoint or direct top-1 S1HP recipe")


def parse_action(raw, rendered):
    lines = ast.literal_eval(raw).splitlines()
    if lines == ["0"]:
        ops = []
    elif len(lines) == 2 and lines[0] == "1":
        tokens = list(map(int, lines[1].split()))
        op = Operation(OperationType(tokens[0]), *tokens[1:])
        if op.to_protocol_tokens() != tokens:
            raise ValueError(f"bad operand count in {raw}")
        ops = [op]
    else:
        raise ValueError(f"expected single action or HOLD, got {raw}")
    if repr(ops) != rendered:
        raise ValueError(f"SDK output differs from raw action {raw}")
    return ops


def audit_game(path, seed, seat, actors, intervention=None):
    text = path.read_text(encoding="utf-8")
    verify_config(text, seed, seat, actors, intervention)
    if intervention:
        # Experiment launchers use AB_SEARCH_SUFFIX_TAG equal to the run directory name.
        for player in (0, 1):
            suffix = f"{seed}{path.parent.name}_p{seat}"
            stderr = ROOT / "match_results" / f"ai{player}_{LABEL}_seed{suffix}.stderr.log"
            startup = stderr.read_text(encoding="utf-8", errors="replace")
            mode = intervention if player == seat else "real"
            if re.findall(r"^\[ppo\] AZAI_PPO_FUTURE_INPUT=(\S+)$", startup, re.M) != [mode]:
                raise ValueError(f"missing or unexpected future mode in {stderr}")
            if f"[ppo] init: player={player} seed={seed} " not in startup:
                raise ValueError(f"wrong seed or seat in {stderr}")
            if "⇒ 本回合 HOLD" in startup or "Traceback" in startup:
                raise ValueError(f"policy failure in {stderr}")
    result = read_engine_result(path, seed, seat, LABEL, LABEL)
    n = result["rounds"]
    counts = {arm: {"all": Counter(), "first200": Counter(), "first_lightning": None} for arm in actors}
    game = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    checked, holds = 0, [0, 0]
    for i, match in enumerate(ACTION.finditer(text)):
        rnd, side = map(int, match.group(1, 2))
        if divmod(i, 2) != (rnd, side) or game.round_index != rnd or game.terminal:
            raise ValueError(f"out-of-order or post-terminal action at r{rnd} p{side}")
        ops = parse_action(*match.group(3, 4))
        checked += len(ops)
        holds[side] += int(not ops)
        arm = counts["A" if side == seat else "B"]
        name = ops[0].op_type.name if ops else "HOLD"
        arm["all"][name] += 1
        if rnd < 200:
            arm["first200"][name] += 1
        if name == "USE_LIGHTNING_STORM" and arm["first_lightning"] is None:
            arm["first_lightning"] = rnd
        game.apply_operation_list(side, ops)
        if side == 1:
            game.advance_round()
    summary = [tuple(map(int, m.groups())) for m in SUMMARY.finditer(text)]
    if summary != [(seed, checked, *holds, n)] or checked + sum(holds) != 2*n:
        raise ValueError("operation/HOLD totals do not match the bridge or round count")
    if (not game.terminal or game.round_index != n or game.winner != result["winner_side"]
            or game._g.base_hp(seat) != result["hp"] or game._g.base_hp(1-seat) != result["opponent_hp"]):
        raise ValueError("native replay disagrees with SDK result")
    return {**result, "arms": counts}


def outcomes(games):
    wins = sum(g["win"] for g in games)
    return {"games": len(games), "a_wins": wins, "b_wins": len(games)-wins,
            "a_win_rate": wins/len(games), "mean_hp_a_minus_b": mean(g["hp_diff"] for g in games)}


def actions(games, arm):
    rows = [g["arms"][arm] for g in games]
    first = [r["first_lightning"] for r in rows if r["first_lightning"] is not None]
    result = {"games_without_lightning": len(rows)-len(first),
              "median_first_lightning_round": median(first) if first else None}
    for window in ("first200", "all"):
        counts = sum((r[window] for r in rows), Counter())
        result[window] = {"decisions": sum(counts.values()), "HOLD": counts["HOLD"],
                          **{kind.name: counts[kind.name] for kind in OperationType}}
    return result


def audit(directory, seeds, actors, intervention=None):
    if intervention not in (None, "repeat_board", "repeat_stats", "repeat_both"):
        raise ValueError("unknown future input intervention")
    same = _path_key(actors["A"]) == _path_key(actors["B"])
    if same != bool(intervention):
        raise ValueError("identical checkpoints required only for future input interventions")
    expected = {f"seed{s}_p{p}.log" for s in seeds for p in (0, 1)}
    files = {path.name for path in directory.glob("seed*_p*.log")}
    if files != expected:
        raise ValueError(f"missing logs {sorted(expected-files)}, unexpected logs {sorted(files-expected)}")
    games, pairs = [], []
    for seed in seeds:
        pair = []
        for seat in (0, 1):
            path = directory / f"seed{seed}_p{seat}.log"
            try:
                pair.append(audit_game(path, seed, seat, actors, intervention))
            except Exception as exc:
                raise ValueError(f"{path}: {exc}") from exc
        games.extend(pair)
        pairs.append({"seed": seed, "a_wins": sum(g["win"] for g in pair),
                      "mean_hp_a_minus_b": mean(g["hp_diff"] for g in pair)})
    wins = Counter(p["a_wins"] for p in pairs)
    summary = {**outcomes(games), "min_rounds": min(g["rounds"] for g in games),
               "by_a_seat": {s: outcomes([g for g in games if g["seat"] == s]) for s in (0, 1)},
               "paired": {"a_sweeps": wins[2], "b_sweeps": wins[0], "split": wins[1],
                          "mean_hp_a_minus_b": mean(p["mean_hp_a_minus_b"] for p in pairs)},
               "actions": {arm: actions(games, arm) for arm in actors}}
    recipe = COMMON.copy()
    if intervention:
        recipe["AZAI_PPO_FUTURE_INPUT"] = {"A": intervention, "B": "real"}
    return {"actors": actors, "recipe": recipe, "summary": summary, "pairs": pairs, "games": games}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--a", required=True, help="challenge checkpoint as logged by the SDK")
    parser.add_argument("--b", required=True, help="control checkpoint as logged by the SDK")
    parser.add_argument("--seeds", type=_seed_values, required=True, help="inclusive range or comma-separated")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--a-future-input", choices=("repeat_board", "repeat_stats", "repeat_both"))
    args = parser.parse_args()
    report = audit(args.directory, args.seeds, {"A": args.a, "B": args.b}, args.a_future_input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2))
