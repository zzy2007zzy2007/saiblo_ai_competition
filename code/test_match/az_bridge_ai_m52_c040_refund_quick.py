#!/usr/bin/env python3
"""C002 with an opt-in, time-limited refund-then-QUICK supplement."""

from __future__ import annotations

import os
import sys
import time
from copy import copy
from dataclasses import replace

import numpy as np

os.environ["AZAI_LEAF_CRITIC_CKPT"] = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
os.environ["AZAI_LEAF_CRITIC_GAMMA"] = "0.99"
os.environ["AZAI_PPO_V3_S1HP_H"] = "32"
os.environ["AZAI_S1HP_H"] = "32"
os.environ["AZAI_S1HP_TIEBREAK"] = "x"
os.environ["AZAI_POSPIN_PPO_HOLD"] = "1"
os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"] = "0"

import az_bridge_ai_m52_criticleaf as m52  # noqa: E402
from collect_c030_demolish_build_offline import score_action  # noqa: E402
from collect_c034_refund_quick import refund_groups  # noqa: E402
from collect_c035_refund_quick_terminal import _group_legality  # noqa: E402

SOFT_SECONDS = 7.5


def action_key(action):
    return tuple(tuple(int(value) for value in op) for op in action)


class DeadlineReached(Exception):
    pass


def screen_refund(searcher, state, player, stock, menu, deadline):
    """Return the selected group, its two margins, and the gate outcome."""
    if len(menu) > 4 or (stock and (len(stock) != 1 or stock[0][0] != 13)):
        return None, [], "stock_gate"

    def check_deadline():
        if time.perf_counter() >= deadline:
            raise DeadlineReached

    def score(action, salt):
        check_deadline()
        q, _, _ = score_action(searcher, state, player, int(state.round_index), action, salt)
        check_deadline()
        return q

    try:
        check_deadline()
        groups = refund_groups(state, player)
        if not groups:
            return None, [], "no_group"
        singles = {action_key(a): a for a in [[], *menu, *[[g[0]] for g in groups]] if len(a) <= 1}
        check_deadline()
        quiet = searcher.idle_rollout_values(state, player, [action_key(g) for g in groups], horizon=16)
        if len(quiet) != len(groups) or not np.isfinite(quiet).all():
            raise ValueError("invalid quiet scores")
        group = groups[int(np.argmax(quiet))]
        best_single = max(singles.values(), key=lambda action: score(action, 53))
        controls = {action_key(a): a for a in ([], stock, best_single)}
        margins = []
        for salt in (59, 61):
            q = score(group, salt)
            margins.append(q - max(score(action, salt) for action in controls.values()))
            if margins[-1] <= 0:
                return group, margins, "score_gate"
        if not _group_legality(state, player, group)["ok"]:
            return group, margins, "legality_gate"
        check_deadline()
        return group, margins, "accepted"
    except DeadlineReached:
        return None, [], "deadline"


def enable_refund_search(searcher):
    critic = getattr(searcher, "critic_leaf", None)
    if (searcher.horizon, searcher.rollouts_per_candidate) != (16, 64) or critic is None or critic.gamma != 0.99:
        raise RuntimeError("C040 requires C002 H16/N64/G99")
    stock_search = searcher.search
    shadow = copy(searcher)
    shadow.critic_leaf = copy(critic)

    def search(state, player, *args, **kwargs):
        started = time.perf_counter()
        ordinary = stock_search(state, player, *args, **kwargs)
        if getattr(searcher, "mc_last_explicit", None) is not None:
            return ordinary
        stock = [list(op) for op in ordinary.chosen_bundle]
        menu = [[list(op) for op in action] for action in ordinary.bundles]
        try:
            group, margins, reason = screen_refund(shadow, state, player, stock, menu, started + SOFT_SECONDS)
        except (RuntimeError, ValueError) as exc:
            print(f"[c040] r={state.round_index} p={player} screening error: {exc}", file=sys.stderr, flush=True)
            return ordinary
        if reason not in {"stock_gate", "no_group"}:
            print(f"[c040] r={state.round_index} p={player} reason={reason} "
                  f"menu={len(menu)} stock={stock} group={group} margins={margins} "
                  f"seconds={time.perf_counter() - started:.3f}", file=sys.stderr, flush=True)
        if reason != "accepted":
            return ordinary
        bundle = action_key(group)
        index = len(ordinary.bundles)
        policy = np.zeros(index + 1, dtype=ordinary.visit_policy.dtype)
        policy[index] = 1
        return replace(ordinary, bundles=[*ordinary.bundles, bundle], chosen_bundle=bundle,
                       chosen_index=index, visit_policy=policy,
                       intent_counts=[*ordinary.intent_counts, [{}, {}, {}]])

    searcher.search = search


def main():
    bridge = m52.az_bridge_ai
    if os.environ.get("AZAI_C040_REFUND_QUICK", "0") == "1":
        original_build = bridge.build_engine

        def build(seed, player):
            searcher, model, features = original_build(seed, player)
            enable_refund_search(searcher)
            return searcher, model, features

        bridge.build_engine = build
    return bridge.main()


if __name__ == "__main__":
    raise SystemExit(main())
