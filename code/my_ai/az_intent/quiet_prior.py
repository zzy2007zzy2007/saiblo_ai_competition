"""Single-player PUCT with a common quiet endpoint and two optional priors."""
from dataclasses import dataclass
from math import exp, isfinite, sqrt
from time import perf_counter

import numpy as np
import torch

from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType

from .critic_leaf import hp_diff
from .ppo_leaf_collect import _class_logp
from .ppo_leaf_menu import build_menu
from .ppo_v3_pos import _pos_to_operation, HOLD_CLS


LIGHTNING = SuperWeaponType.LIGHTNING_STORM


def gold_penalty(coins, cooldown, weight):
    """HP cost of being short of lightning funds at the quiet endpoint."""
    cost = SUPER_WEAPON_STATS[LIGHTNING].cost
    return weight * max(0., (cost - coins) / cost) * exp(-cooldown / 5.)


@dataclass(frozen=True)
class Config:
    budget: int = 16
    use_p: bool = True
    use_q: bool = True
    width: int = 4
    depth: int = 3
    horizon: int = 16
    tau: float = 1.
    cpuct: float = 2.
    weight: float = 1.
    limit_ms: float = 0.
    gold_weight: float = 0.

    def __post_init__(self):
        if not (0 < self.depth <= self.horizon and self.width > 0 and self.budget >= 0
                and self.tau > 0 and self.cpuct >= 0 and self.weight > 0 and self.limit_ms >= 0
                and self.gold_weight >= 0 and isfinite(self.gold_weight)
                and all(map(isfinite, (self.tau, self.cpuct, self.weight, self.limit_ms)))):
            raise ValueError(self)


@dataclass
class Edge:
    index: int
    op: object
    q0: float
    prior: float
    n: int = 0
    total: float = 0.
    child: object = None
    end: float | None = None

    def value(self, cfg, mean):
        w = cfg.weight if cfg.use_q else 0.
        return (w * self.q0 + self.total) / (w + self.n) if w + self.n else mean


class Node:
    def __init__(self, state, menu, cfg):
        self.state = state
        scores = menu["base"]
        ids = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:cfg.width]
        peak = float(scores[ids[0]])
        weights = [exp((float(scores[i]) - peak) / cfg.tau) if cfg.use_p else 1. for i in ids]
        norm = sum(weights)
        self.edges = [Edge(i, menu["ops"][i], float(scores[i]), w / norm)
                      for i, w in zip(ids, weights)]
        self.mean = sum(e.q0 for e in self.edges) / len(ids)

    def select(self, cfg):
        scale = cfg.cpuct * sqrt(1 + sum(e.n for e in self.edges))
        return max(self.edges, key=lambda e: (e.value(cfg, self.mean)
                                             + scale * e.prior / (1 + e.n), -e.index))


@torch.inference_mode()
def _correct(net, board, features, menu):
    """Use the same rounded observations as PPO replay, before the top-K cut."""
    device = next(net.parameters()).device
    delta = net(
        torch.as_tensor(board[None], device=device),
        torch.as_tensor(features[None], device=device),
        torch.as_tensor(menu["leaf_board"], device=device),
        torch.as_tensor(menu["leaf_stats"], device=device),
        torch.as_tensor(menu["aux"], device=device),
        torch.zeros(len(menu["ops"]), dtype=torch.long, device=device),
        torch.as_tensor(menu["terminal"], dtype=torch.bool, device=device),
    )
    return menu["base"] + delta.cpu().numpy()


class _Trace:
    """One row per distinct source of Q mass, indexed by local node and action."""

    def __init__(self):
        self.nodes = []
        self.weights = {}

    def register(self, node, board, features, menu, base):
        node.trace_id = len(self.nodes)
        self.nodes.append((board, features, menu, base))

    def init_root(self, root, weight):
        self.slots = {e.index: j for j, e in enumerate(root.edges)}
        for e in root.edges:
            self.weights[self.slots[e.index], 0, e.index] = weight

    def backup(self, root_edge, node, edge):
        key = self.slots[root_edge.index], node.trace_id, edge.index
        self.weights[key] = self.weights.get(key, 0.) + 1.

    def export(self):
        parents = {}
        arms, parent, weight, base = [], [], [], []
        rows = {k: [] for k in ("leaf_board", "leaf_stats", "aux", "terminal")}
        for (slot, node_id, index), count in self.weights.items():
            _, _, menu, raw = self.nodes[node_id]
            arms.append(slot)
            parent.append(parents.setdefault(node_id, len(parents)))
            weight.append(count)
            base.append(raw[index])
            for k, values in rows.items():
                values.append(menu[k][index])
        return dict(board=np.stack([self.nodes[i][0] for i in parents]),
                    stats=np.stack([self.nodes[i][1] for i in parents]),
                    parent=np.asarray(parent, dtype=np.int64),
                    arm=np.asarray(arms, dtype=np.int64),
                    weight=np.asarray(weight, dtype=np.float32),
                    base=np.asarray(base, dtype=np.float32),
                    **{k: np.stack(values) for k, values in rows.items()})


def search(actor, critic, feat, state, player, cfg=Config(), *, net=None, trace=False):
    if trace and (not cfg.use_q or cfg.weight <= 0):
        raise ValueError("PPO trace needs a positive Q prior")
    record = _Trace() if trace else None
    start = perf_counter()
    deadline = start + cfg.limit_ms / 1000 if cfg.limit_ms else float("inf")
    stats = dict(expanded=0, scored=0, rounds=0, replay=0, repeat=0, eval_s=0.,
                 max_depth=0, dropped_hold=0, dropped_class=0, timeout=False)
    longest = 0.

    def expand(st, depth):
        nonlocal longest
        t = perf_counter()
        logp, _, board, features = _class_logp(actor, st, player, feat)
        menu = build_menu(st, player, logp, critic, feat, horizon=cfg.horizon-depth,
                          root_depth=depth, keep_leaves=bool(cfg.gold_weight))
        if cfg.gold_weight:
            for i, leaf in enumerate(menu.pop("states")):
                if not leaf.terminal:
                    menu["base"][i] -= gold_penalty(
                        leaf.coins[player], leaf.weapon_cooldowns[player, LIGHTNING],
                        cfg.gold_weight)
        raw = menu["base"]
        if net is not None and (depth or not menu["forced"]):
            menu["base"] = _correct(net, board, features, menu)
        node = Node(st, menu, cfg)
        if record is not None:
            record.register(node, board, features, menu, raw)
        elapsed = perf_counter() - t
        longest = max(longest, elapsed)
        stats["eval_s"] += elapsed
        stats["expanded"] += 1
        if depth or not menu["forced"]:
            stats["scored"] += len(menu["ops"])
            stats["rounds"] += int(round(menu["aux"][:, 28].sum() * 16))
        lost = set(menu["cls"]) - {menu["cls"][e.index] for e in node.edges}
        stats["dropped_class"] += int(bool(lost))
        stats["dropped_hold"] += int(HOLD_CLS in lost)
        return node, menu

    root, menu = expand(state, 0)
    if record is not None:
        record.init_root(root, cfg.weight)
    for _ in range(cfg.budget if cfg.depth > 1 and not menu["forced"] else 0):
        path = []
        node = root
        for depth in range(1, cfg.depth + 1):
            edge = node.select(cfg)
            path.append(edge)
            if edge.end is not None:
                stats["repeat"] += 1
                v = edge.end
                break
            if depth == cfg.depth:
                v = edge.end = edge.q0
                break
            if edge.child is None:
                if perf_counter() + longest >= deadline:
                    stats["timeout"] = True
                    break
                child = node.state.clone()
                op = _pos_to_operation(edge.op)
                if op is not None:
                    if not child.can_apply_operation(player, op):
                        raise RuntimeError(f"illegal tree edge {edge.op}")
                    child.apply_operation_list(player, [op])
                child.advance_round()
                stats["replay"] += 1
                if child.terminal:
                    v = edge.end = float(hp_diff(child, player))
                    # The quiet rollout from this edge stopped at this same terminal.
                    if record is not None and (not record.nodes[node.trace_id][2]["terminal"][edge.index]
                                               or v != edge.q0):
                        raise RuntimeError("terminal edge and quiet endpoint disagree")
                else:
                    edge.child, _menu = expand(child, depth)
                    # The first expansion backs up its best candidate, not the
                    # incoming edge. This source remains valid after deeper visits.
                    node = edge.child
                    edge = node.edges[0]
                    v = edge.q0
                break
            node = edge.child
        if stats["timeout"] or perf_counter() >= deadline:
            stats["timeout"] = True
            break
        stats["max_depth"] = max(stats["max_depth"], len(path))
        if record is not None:
            record.backup(path[0], node, edge)
        for edge in path:
            edge.n += 1
            edge.total += v

    visits = [0] * len(menu["ops"])
    for e in root.edges:
        visits[e.index] = e.n
    def rank(e):
        return e.value(cfg, root.mean), e.q0, -e.index
    best = max(root.edges, key=lambda e: (e.n, *rank(e)))
    if record is not None:
        menu["trace"] = None if menu["forced"] else record.export()
    stats.update(visits=visits, q_choice=max(root.edges, key=rank).index,
                 elapsed_s=perf_counter()-start, prior=[e.prior for e in root.edges],
                 kept=[e.index for e in root.edges], q=[rank(e)[0] for e in root.edges])
    return menu, best.index, stats
