"""Opponent models for quiet-prior PUCT. All backed values use root HP units."""
from time import perf_counter

import numpy as np
import torch

from .critic_leaf import hp_diff
from .ppo_leaf_collect import _class_logp
from .ppo_leaf_menu import _values, build_menu
from .ppo_leaf_model import joint_logp
from .ppo_v3_pos import _pos_to_operation, HOLD_CLS
from .quiet_prior import Config, Node


def _step(state, player, triple):
    """Apply exactly one SDK turn, including the P1 round boundary."""
    child = state.clone()
    op = _pos_to_operation(triple)
    if op is not None and not child.can_apply_operation(player, op):
        raise RuntimeError(f"illegal P{player} tree action {triple}")
    child.apply_operation_list(player, [] if op is None else [op])
    if player == 1:
        child.advance_round()
    return child


def _opponent_values(node, leaves, player, critic, feat, root_round):
    """Keep opponent's ranking/P. Re-evaluate retained leaves for root Q.

    Node.select maximizes, so its opponent edges store negative root scores.
    The critic need not be antisymmetric under player exchange.
    """
    live = []
    zeros = np.zeros(96)
    for e in node.edges:
        leaf = leaves[e.index]
        e.q0 = -float(hp_diff(leaf, player))
        if not leaf.terminal:
            obs = feat.encode_observation(leaf, player, zeros)
            live.append((e, leaf.round_index - root_round, obs))
    if live:
        values = _values(critic, np.stack([o["board"] for _, _, o in live]),
                         np.stack([o["stats"] for _, _, o in live]))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite response values")
        for (e, delta, _), v in zip(live, values):
            e.q0 -= float(critic.gamma ** delta * v)
    node.mean = sum(e.q0 for e in node.edges) / len(node.edges)


def _reply_probs(menu):
    """Full C085 menu, including positions outside the tree's top K."""
    cls = torch.as_tensor(menu["cls"], dtype=torch.long)
    logp = joint_logp(torch.as_tensor(menu["base"]), cls, torch.zeros_like(cls),
                      1, tau_class=.5, tau_pos=.25)[0]
    return logp.double().softmax(0).numpy()


def search_response(actor, critic, feat, state, player, cfg=Config(), *, mode, seed=0):
    if mode not in ("Reply16", "Alt16", "Sample16"):
        raise ValueError(mode)
    alternate = mode == "Alt16"
    sample = mode == "Sample16"
    rng = np.random.default_rng([int(seed), int(player), int(state.round_index)]) if sample else None
    distributions = {}
    branches = {}
    max_actions = 2 * cfg.depth - 1 if alternate else cfg.depth
    start = perf_counter()
    deadline = start + cfg.limit_ms / 1000 if cfg.limit_ms else float("inf")
    stats = dict(expanded=0, scored=0, rounds=0, replay=0, repeat=0, eval_s=0.,
                 max_depth=0, dropped_hold=0, dropped_class=0, timeout=False,
                 opponent_calls=0, opponent_moves=0, reply_draws=0)
    longest = 0.

    def expand(st, side, *, greedy=False):
        nonlocal longest
        t = perf_counter()
        offset = 0 if greedy else st.round_index - state.round_index
        other = side != player
        logp = _class_logp(actor, st, side, feat)[0]
        menu = build_menu(st, side, logp, critic, feat,
                          horizon=16 if greedy else cfg.horizon - offset,
                          root_depth=offset, keep_leaves=other and not greedy)
        node = Node(st, menu, cfg)
        if other:
            stats["opponent_calls"] += 1
            if not greedy:
                _opponent_values(node, menu.pop("states"), player, critic, feat,
                                 state.round_index)
        elapsed = perf_counter() - t
        longest = max(longest, elapsed)
        stats["eval_s"] += elapsed
        stats["expanded"] += 1
        if not menu["forced"] or offset or (other and not greedy):
            stats["scored"] += len(menu["ops"])
            stats["rounds"] += int(round(menu["aux"][:, 28].sum() * 16))
        lost = set(menu["cls"]) - {menu["cls"][e.index] for e in node.edges}
        stats["dropped_class"] += int(bool(lost))
        stats["dropped_hold"] += int(HOLD_CLS in lost)
        return node, menu

    root, menu = expand(state, player)
    for _ in range(cfg.budget if cfg.depth > 1 and not menu["forced"] else 0):
        path = []
        node, side = root, player
        for depth in range(1, max_actions + 1):
            edge = node.select(cfg)
            sign = 1 if side == player else -1
            path.append((edge, sign))
            if edge.end is not None:
                stats["repeat"] += 1
                v = edge.end
                break
            if depth == max_actions:
                v = edge.end = sign * edge.q0
                break
            next_side = 1 - side if alternate else player
            if sample and depth == 1:
                # Each root edge owns one chance distribution. Only the root
                # action accrues PUCT visits, never the sampled response.
                if edge.index not in distributions:
                    if perf_counter() + 2 * longest >= deadline:
                        stats["timeout"] = True
                        break
                    pending = _step(state, player, edge.op)
                    stats["replay"] += pending.round_index - state.round_index
                    if pending.terminal:
                        v = edge.end = float(hp_diff(pending, player))
                        break
                    _, replies = expand(pending, 1 - player, greedy=True)
                    distributions[edge.index] = pending, replies["ops"], _reply_probs(replies)
                pending, ops, probs = distributions[edge.index]
                index = int(rng.choice(len(ops), p=probs))
                stats["reply_draws"] += 1
                key = edge.index, index
                if key in branches:
                    cached = branches[key]
                    if isinstance(cached, Node):
                        node = cached
                        continue
                    stats["repeat"] += 1
                    v = cached
                    break
                if perf_counter() + longest >= deadline:
                    stats["timeout"] = True
                    break
                child = _step(pending, 1 - player, ops[index])
                stats["opponent_moves"] += 1
                stats["replay"] += child.round_index - pending.round_index
                if child.terminal:
                    v = branches[key] = float(hp_diff(child, player))
                else:
                    subtree, _ = expand(child, player)
                    branches[key] = subtree
                    v = subtree.edges[0].q0
                break
            if edge.child is not None:
                node, side = edge.child, next_side
                continue
            reply = not alternate and depth == 1
            if perf_counter() + (2 if reply else 1) * longest >= deadline:
                stats["timeout"] = True
                break
            child = _step(node.state, side, edge.op)
            if side != player:
                stats["opponent_moves"] += 1
            if not alternate and not child.terminal:
                move = None
                if reply:
                    response, _ = expand(child, 1 - player, greedy=True)
                    move = response.edges[0].op
                    stats["opponent_moves"] += 1
                child = _step(child, 1 - player, move)
            stats["replay"] += child.round_index - node.state.round_index
            if child.terminal:
                v = edge.end = float(hp_diff(child, player))
            else:
                edge.child, _ = expand(child, next_side)
                best = max(e.q0 for e in edge.child.edges)
                v = best if next_side == player else -best
            break
        if stats["timeout"] or perf_counter() >= deadline:
            stats["timeout"] = True
            break
        stats["max_depth"] = max(stats["max_depth"], len(path))
        for edge, sign in path:
            edge.n += 1
            edge.total += sign * v

    visits = [0] * len(menu["ops"])
    for e in root.edges:
        visits[e.index] = e.n

    def rank(e):
        return e.value(cfg, root.mean), e.q0, -e.index

    best = max(root.edges, key=lambda e: (e.n, *rank(e)))
    stats.update(visits=visits, q_choice=max(root.edges, key=rank).index,
                 elapsed_s=perf_counter()-start, prior=[e.prior for e in root.edges],
                 kept=[e.index for e in root.edges], q=[rank(e)[0] for e in root.edges])
    return menu, best.index, stats
