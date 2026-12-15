"""Shared candidate scoring and one-seat collection for PPO leaf scoring."""
from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from . import ppo_leaf_menu as menu_ops
from . import ppo_v3_pos as P
from .critic_leaf import hp_diff
from .ppo_leaf_model import joint_logp
from .ppo_v3_collect import (assert_cpp_engine, default_feat, diff_view, make_facade,
                             masked_log_softmax)


def _observation(state, player: int, feat):
    raw = feat.encode_observation(state, int(player), np.zeros(96, dtype=np.float32))
    board16 = np.asarray(raw["board"], dtype=np.float16)
    stats16 = np.asarray(raw["stats"], dtype=np.float16)
    return board16, stats16


def _class_logp(actor, state, player: int, feat):
    macro = tuple(int(c) for c in getattr(actor, "macro_classes", P.macro_classes()))
    av = P.available_classes(state, int(player), macro=macro)
    mask = np.zeros(len(macro), dtype=bool)
    for slot, _cls in av:
        mask[int(slot)] = True
    if not mask.any():
        raise RuntimeError(f"no legal class at player={player}, round={state.round_index}")
    board16, stats16 = _observation(state, player, feat)
    device = next(actor.parameters()).device
    obs = {"board": torch.from_numpy(board16.astype(np.float32))[None].to(device),
           "stats": torch.from_numpy(stats16.astype(np.float32))[None].to(device)}
    with torch.inference_mode():
        logits = actor(obs).reshape(-1)
        logp = masked_log_softmax(logits[None], torch.as_tensor(mask, device=device)[None])[0]
    cls_logp = {macro[i]: float(logp[i].item()) for i in np.flatnonzero(mask)}
    return cls_logp, av, board16, stats16


def score_candidates(net, actor, critic, state, player: int, feat, *,
                     tau_class: float = 1., tau_pos: float = .5):
    """Return menu, root tensors, candidate scores and joint distribution."""
    class_logp, av, board16, stats16 = _class_logp(actor, state, player, feat)
    menu = menu_ops.build_menu(state, player, class_logp, critic, feat,
                               k=2, add_hold=False, horizon=16)
    value = menu_ops.root_value(critic, board16, stats16)
    device = next(net.parameters()).device if net is not None else next(actor.parameters()).device
    cls = torch.as_tensor(menu["cls"], dtype=torch.long, device=device)
    roots = torch.zeros(len(cls), dtype=torch.long, device=device)
    base = torch.as_tensor(menu["base"], dtype=torch.float32, device=device)
    if net is None:
        correction = torch.zeros_like(base)
    else:
        with torch.inference_mode():
            correction = net(
                torch.from_numpy(board16.astype(np.float32))[None].to(device),
                torch.from_numpy(stats16.astype(np.float32))[None].to(device),
                torch.as_tensor(menu["leaf_board"], dtype=torch.float32, device=device),
                torch.as_tensor(menu["leaf_stats"], dtype=torch.float32, device=device),
                torch.as_tensor(menu["aux"], dtype=torch.float32, device=device),
                roots,
                torch.as_tensor(menu["terminal"], dtype=torch.bool, device=device),
            )
    scores = base + correction
    logp, class_lp, pos_lp, class_entropy, conditional_entropy = joint_logp(
        scores, cls, roots, 1, tau_class=float(tau_class), tau_pos=float(tau_pos))
    return menu, board16, stats16, float(value), scores, (logp, class_lp, pos_lp,
                                                          class_entropy, conditional_entropy)


def _sample_candidate(menu, probs, gen: torch.Generator) -> tuple[int, float]:
    logp, class_lp, pos_lp, _hc, _hp = probs
    classes = np.asarray(menu["cls"], dtype=np.int64)
    unique = list(dict.fromkeys(int(c) for c in classes))
    first = [int(np.flatnonzero(classes == c)[0]) for c in unique]
    class_probs = class_lp[first].detach().float().cpu().exp()
    class_choice = int(torch.multinomial(class_probs, 1, generator=gen).item())
    cls = unique[class_choice]
    indexes = np.flatnonzero(classes == cls).tolist()
    p = pos_lp[indexes].detach().float().cpu().exp()
    local = int(torch.multinomial(p, 1, generator=gen).item())
    choice = int(indexes[local])
    return choice, float(logp[choice].item())


def greedy_candidate(menu, scores) -> int:
    """Global maximum is equivalent to max class maximum then max within class."""
    return int(torch.argmax(scores).item())


def _choose_c015(actor, state, player, feat):
    class_logp, av, _board, _stats = _class_logp(actor, state, player, feat)
    cls = max(class_logp, key=lambda c: class_logp[c])
    op, _snap = P.step_decision(state, int(player), int(cls), av=av,
                                macro=tuple(int(c) for c in getattr(actor, "macro_classes", P.macro_classes())))
    return op


def _raw_op(op):
    return None if op is None else (int(op.op_type), int(op.arg0), int(op.arg1))


def collect_game(net, actor, critic, seed, seat, *, max_rounds=512,
                 tau_class=1., tau_pos=.5, action_seed=0, record_replay=False,
                 self_play=False):
    """Collect one seat vs C015, or both seats under a shared self-play policy."""
    seat = int(seat)
    if seat not in (0, 1) or int(max_rounds) < 1:
        raise ValueError("seat must be 0/1 and max_rounds positive")
    actor.eval()
    if net is not None:
        net.eval()
    torch.set_num_threads(1)
    feat = default_feat()
    state = make_facade(int(seed), what="ppo_leaf collection")
    assert_cpp_engine(state, what=f"ppo_leaf start seed={seed}")
    generators = {seat: torch.Generator(device="cpu").manual_seed(int(action_seed))}
    if self_play:
        # Separate streams make each seat's samples independent of the other's
        # decision count while keeping the original fixed-opponent stream intact.
        generators = {player: torch.Generator(device="cpu").manual_seed(
            int(action_seed) + 10000000 * int(player)) for player in (0, 1)}
    rows: list[dict[str, Any]] = []
    replay: list[list[list[list[int]]]] = []
    pending: dict[int, tuple[int, int] | None] = {0: None, 1: None}
    timing = defaultdict(float)

    def settle(player: int):
        item = pending[int(player)]
        if item is None:
            return
        row_index, diff_before = item
        rows[row_index]["reward"] = float(diff_view(state, player) - diff_before)
        pending[int(player)] = None

    for _round in range(int(max_rounds)):
        if state.terminal:
            break
        assert_cpp_engine(state, what=f"ppo_leaf round={state.round_index}")
        round_ops: list[list[list[int]]] = [[], []]
        for player in (0, 1):
            if state.terminal:
                break
            if self_play or player == seat:
                settle(player)
                t0 = time.perf_counter()
                menu, board, stats, value, scores, probs = score_candidates(
                    net, actor, critic, state, player, feat,
                    tau_class=tau_class, tau_pos=tau_pos)
                choice, logp = _sample_candidate(menu, probs, generators[player])
                op = P._pos_to_operation(menu["ops"][choice])
                if op is not None and not state.can_apply_operation(player, op):
                    raise RuntimeError(f"selected op failed native legality: {menu['ops'][choice]}")
                row = {"board": board.copy(), "stats": stats.copy(), "menu": menu,
                       "choice": int(choice), "logp": float(logp), "reward": 0.0,
                       "value": float(value), "seat": int(player)}
                rows.append(row)
                pending[player] = (len(rows) - 1, int(diff_view(state, player)))
                timing["decision_s"] += time.perf_counter() - t0
            else:
                op = _choose_c015(actor, state, player, feat)
            state.apply_operation_list(player, [] if op is None else [op])
            if op is not None:
                round_ops[player].append([int(v) for v in op.to_protocol_tokens()])
        if record_replay:
            replay.append(round_ops)
        state.advance_round()
    terminal = bool(state.terminal)
    settle(0)
    settle(1)
    hp_diff_final = int(state.bases[seat].hp) - int(state.bases[1 - seat].hp)
    winner = None if state.winner is None else int(state.winner)
    summary = {"seed": int(seed), "seat": seat,
               "win": int(winner == seat), "winner": winner,
               "hp_diff": hp_diff_final, "terminal": terminal,
               "rounds": int(state.round_index), "decisions": len(rows),
               "decisions_by_seat": {str(p): sum(int(r["seat"]) == p for r in rows)
                                      for p in (0, 1)},
               "timing": dict(timing)}
    if record_replay:
        summary["replay"] = {"seed": int(seed), "history": replay,
                             "n_rounds": len(replay), "terminal": terminal,
                             "truncated": not terminal}
    return rows, summary
