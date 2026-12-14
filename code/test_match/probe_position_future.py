"""Replay paired SDK games and measure position changes at fixed decisions."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

from audit_quiet_future_mirror import (
    ACTION, COMMON, GameStateFacade, LABEL, ROOT, _path_key, _seed_values,
    outcomes, parse_action, read_engine_result,
)
from my_ai.az_intent.ppo_position_future import FuturePositionNet, future_inputs, load_position_checkpoint
from my_ai.az_intent.ppo_position_train import C, P, legal_position_ops


def check_policies(path, text, seed, seat, args, control_future):
    for player in (0, 1):
        expected = args.checkpoint if player == seat else args.control
        specs = re.findall(rf"^\[bridge\] AI{player} spec: args=\[\] cwd=None env=(.+)$", text, re.M)
        if len(specs) != 1:
            raise ValueError(f"missing AI{player} spec in {path}")
        env = ast.literal_eval(specs[0])
        if _path_key(env.pop("AZAI_PPO_CKPT")) != _path_key(args.actor):
            raise ValueError(f"unexpected class actor in {path}")
        if expected and _path_key(env.pop("AZAI_PPO_POSITION_CKPT")) != _path_key(expected):
            raise ValueError(f"unexpected position net in {path}")
        if env != COMMON:
            raise ValueError(f"unexpected settings in {path}: {env}")
        suffix = f"{seed}{path.parent.name}_p{seat}"
        stderr = ROOT / "match_results" / f"ai{player}_{LABEL}_seed{suffix}.stderr.log"
        log = stderr.read_text(encoding="utf-8", errors="replace")
        if ("⇒ 本回合 HOLD" in log or "Traceback" in log
                or f"[ppo] init: player={player} seed={seed} " not in log):
            raise ValueError(f"startup or policy failure in {stderr}")
        modes = re.findall(r"position_top1=on ckpt=(.+?) future=(True|False)", log)
        if expected:
            if (len(modes) != 1 or _path_key(modes[0][0]) != _path_key(expected)
                    or modes[0][1] != str(player == seat or control_future)):
                raise ValueError(f"wrong position policy in {stderr}")
        elif modes:
            raise ValueError(f"expected S1HP in {stderr}")


@torch.inference_mode()
def probe(game, seat, op, model, counts, *, verify_choice=True):
    cls = P._op_class(op)
    if cls not in (0, 16, 17):
        return
    choices = legal_position_ops(game, seat, cls)
    if len(choices) < 2:
        return
    cells = sorted(choices)
    obs = C.default_feat().encode_observation(game, seat, np.zeros(96))
    _, current = C.quantize_board(obs["board"], "fp16")
    board = torch.from_numpy(current)[None]
    inputs = {k: torch.from_numpy(v)[None] for k, v in future_inputs(game, seat).items()}
    repeat = board.half()[:, None].expand_as(inputs["future_board"])
    stats = torch.as_tensor(obs["stats"]).half()[None, None].expand_as(inputs["future_stats"])

    def pick(net, **kwargs):
        scores = net(board, **kwargs)["action_map"][0, cls]
        return cells[int(scores[tuple(zip(*cells))].argmax())]

    real = pick(model, **inputs)
    if verify_choice and choices[real].to_protocol_tokens() != op.to_protocol_tokens():
        raise ValueError(f"replay disagrees with deployed position at round {game.round_index} seat {seat}")
    row = counts[cls]
    row["n"] += 1
    row["old_diff"] += int(pick(model.base) != real)
    for label, change in (("repeat_board", dict(future_board=repeat)),
                          ("repeat_stats", dict(future_stats=stats)),
                          ("repeat_both", dict(future_board=repeat, future_stats=stats))):
        row[label] += int(pick(model, **(inputs | change)) != real)


def probe_training(shard, n_games, model):
    """Condition on the recorded class, not its sampled position."""
    from replay_min import ShardReader
    from replay_adaptive_decisions import Operation, OperationType

    counts = defaultdict(Counter)
    with ShardReader(shard) as reader:
        for i in range(n_games):
            replay = reader.get_game(k=i)
            game = GameStateFacade.initial(seed=replay["seed"], cold_handle_rule_illegal=False)
            for rnd, p0, p1 in replay["rounds"]:
                if game.round_index != rnd or game.terminal:
                    raise ValueError(f"bad replay at game {i}, round {rnd}")
                for seat, tokens in enumerate((p0, p1)):
                    ops = [Operation(OperationType(t[0]), *t[1:]) for t in tokens]
                    if any(not game.can_apply_operation(seat, op) for op in ops) or len(ops) > 1:
                        raise ValueError(f"invalid position PPO action in game {i}, round {rnd}")
                    if seat == i % 2 and ops:
                        probe(game, seat, ops[0], model, counts, verify_choice=False)
                    game.apply_operation_list(seat, ops)
                    if game.terminal:
                        break
                if not game.terminal:
                    game.advance_round()
    return dict(shard=str(shard), n_games=n_games, changed=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--directory", type=Path)
    source.add_argument("--training-shard", type=Path)
    parser.add_argument("--training-games", type=int, default=8)
    parser.add_argument("--seeds", type=_seed_values)
    parser.add_argument("--checkpoint", required=True, help="A: future position net")
    parser.add_argument("--actor", default="checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")
    parser.add_argument("--control", help="B: legacy or future position net (omit for S1HP)")
    parser.add_argument("--probe-pairs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_position_checkpoint(args.checkpoint)
    if not isinstance(model, FuturePositionNet):
        parser.error("A must be a quiet-future position checkpoint")
    if args.training_shard:
        report = probe_training(args.training_shard, args.training_games, model)
        report["checkpoint"] = args.checkpoint
        print(json.dumps(report))
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return
    if not args.seeds:
        parser.error("--directory requires --seeds")
    control = load_position_checkpoint(args.control) if args.control else None
    control_future = isinstance(control, FuturePositionNet)
    control_counts = defaultdict(Counter)
    counts = defaultdict(Counter)
    games = []
    for i, seed in enumerate(args.seeds):
        for seat in (0, 1):
            path = args.directory / f"seed{seed}_p{seat}.log"
            result = read_engine_result(path, seed, seat, LABEL, LABEL)
            game = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
            text = path.read_text(encoding="utf-8")
            check_policies(path, text, seed, seat, args, control_future)
            for j, match in enumerate(ACTION.finditer(text)):
                rnd, side = map(int, match.group(1, 2))
                if divmod(j, 2) != (rnd, side) or game.terminal:
                    raise ValueError(f"bad decision order in {path}")
                ops = parse_action(*match.group(3, 4))
                if ops and side == seat and i < args.probe_pairs:
                    probe(game, seat, ops[0], model, counts)
                elif ops and control_future and i < args.probe_pairs:
                    probe(game, side, ops[0], control, control_counts)
                game.apply_operation_list(side, ops)
                if side == 1:
                    game.advance_round()
            if (not game.terminal or game.round_index != result["rounds"]
                    or game.winner != result["winner_side"] or game._g.base_hp(seat) != result["hp"]
                    or game._g.base_hp(1-seat) != result["opponent_hp"]):
                raise ValueError(f"terminal mismatch in {path}")
            games.append(result)
    summary = dict(overall=outcomes(games), by_seat=[outcomes(games[j::2]) for j in (0, 1)],
                   pair_wins=Counter(int(a["win"]) + int(b["win"])
                                     for a, b in zip(games[::2], games[1::2])),
                   changed=counts, probe_pairs=min(len(args.seeds), args.probe_pairs))
    if control_future:
        summary["control_changed"] = control_counts
    print(json.dumps(summary, ensure_ascii=False))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(summary=summary, games=games, checkpoint=args.checkpoint,
                       control=args.control), f, indent=2)


if __name__ == "__main__":
    main()
