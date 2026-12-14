#!/usr/bin/env python3
"""Offline wide-edge PUCT study; reuses frozen roots and labels from C002 sparse PUCT."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_sparse_puct_wide_20261211"
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import c002_sparse_puct_offline as narrow  # noqa: E402
from my_ai.az_intent import sparse_ucb as su  # noqa: E402


class WideAlignedTree(narrow.AlignedTree):
    """Concrete internal op edges; each edge gets its class prior mass / option count."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.options: dict[int, list[tuple[int, list[tuple[int, int, int]]]]] = {}
        self.branch_of: dict[int, int] = {}
        self.class_candidates = Counter()
        self.lightning_menus = Counter()
        self.lightning_candidate_positions = Counter()
        self.lightning_expansions = Counter()
        self.lightning_coin_nodes = defaultdict(list)
        self.root_branch_kind: dict[int, str] = {}
        self.root_lightning_expansions = Counter()

    def _cold_legal(self, state, player: int, triple: list[int]) -> bool:
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType
        try:
            dry = bool(state.can_apply_operation(player,
                Operation(OperationType(int(triple[0])), int(triple[1]), int(triple[2]))))
            cold_fn = getattr(getattr(state, "_g", None), "can_apply_cold", None)
            cold = bool(cold_fn(int(player), triple, [])) if cold_fn is not None else dry
            return dry and cold and dry == cold
        except Exception:
            return False

    def _legal_options(self, node, cls: int) -> list[list[int]]:
        from my_ai.az_intent import ppo_v3_pos as P
        if cls == su.HOLD:
            return [[]]
        if cls == 17:
            # Engine-valid positions span the full 19x19 coordinate square.
            from SDK.backend.model import Operation
            from SDK.utils.constants import MAP_SIZE, OperationType
            from my_ai.az_intent.light_s1hp import enemy_count_grid
            grid = enemy_count_grid(node.state, int(node.mover))
            positions = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)]
            positions.sort(key=lambda xy: (-float(grid[xy[0], xy[1]]), xy[0], xy[1]))
            ops = [[int(OperationType.USE_LIGHTNING_STORM), x, y] for x, y in positions]
            branch = self.branch_of.get(id(node), -1)
            self.lightning_menus[(branch, int(node.mover))] += 1
            legal = []
            for op in ops:
                if self._cold_legal(node.state, int(node.mover), op):
                    legal.append(op)
                    if len(legal) == 3:
                        break
            self.lightning_candidate_positions[(branch, int(node.mover))] += len(legal)
            if legal:
                side = int(node.mover)
                self.lightning_coin_nodes[branch].append({"side": side,
                    "round": int(node.state.round_index), "coins": int(node.state.coins[side]),
                    "ops": legal})
            return legal
        if cls in (21, 22):
            one = su.sample_op_for_class(node.state, int(node.mover), int(cls), self.rng)
            triples = [] if one is None else [[int(t), int(a), int(b)] for t,a,b in one]
        else:
            candidates = P._random_candidate_ops(node.state, int(node.mover), int(cls))
            triples = [[int(op.op_type), int(op.arg0), int(op.arg1)] for op in candidates]
        if len(triples) > 3:
            order = self.rng.permutation(len(triples))
            triples = [triples[int(i)] for i in order]
        good, seen = [], set()
        for op in triples:
            key = tuple(op)
            if key in seen:
                continue
            seen.add(key)
            if self._cold_legal(node.state, int(node.mover), op):
                good.append(op)
                if len(good) == 3:
                    break
        return good

    def _prepare(self, node):
        self._align(node)
        if node.cand_root:
            return super()._prepare(node)
        if node.classes is not None:
            return
        if node.state.terminal:
            node.classes, node.priors = [0], np.asarray([1.0], dtype=np.float64)
            self.options[id(node)] = [(su.HOLD, [])]
            return
        legal_mask = su.class_legal_mask(node.state, int(node.mover), self.cfg.mask_mode)
        legal = [int(x) for x in np.flatnonzero(legal_mask)]
        if su.HOLD not in legal:
            legal.append(su.HOLD)
        stats = self._stats42(node.state, int(node.mover))
        raw = np.asarray(self._prior.probs(stats)[legal], dtype=np.float64)
        raw = np.maximum(raw, 0.0)
        if not np.isfinite(raw).all() or raw.sum() <= 1e-12:
            raw = np.ones(len(legal), dtype=np.float64)
        class_mass = {cls: float(v / raw.sum()) for cls, v in zip(legal, raw)}
        non_hold = sorted((c for c in legal if c != su.HOLD), key=lambda c: (-class_mass[c], c))[:2]
        kept = [su.HOLD] + non_hold
        if 17 in legal and 17 not in kept:
            kept.append(17)
        rows: list[tuple[int, list[tuple[int, int, int]]]] = []
        weights = []
        for cls in kept:
            options = self._legal_options(node, cls)
            if not options:
                continue
            # Dedupe concrete legal edge values within this state.
            unique = []
            seen = set()
            for op in options:
                key = tuple(op)
                if key not in seen:
                    seen.add(key)
                    unique.append(tuple(int(x) for x in op))
            if not unique:
                continue
            rows.append((int(cls), unique))
            weights.append(class_mass.get(cls, 0.0))
        if not rows or all(cls != su.HOLD for cls, _ in rows):
            rows.insert(0, (su.HOLD, [()]))
            weights.insert(0, 1.0)
        total = sum(weights)
        weights = [w / total for w in weights] if total > 0 else [1.0 / len(rows)] * len(rows)
        options_by_id, priors = [], []
        for (cls, ops), mass in zip(rows, weights):
            each = mass / len(ops)
            for op in ops:
                options_by_id.append((cls, list(op)))
                priors.append(each)
        node.classes = list(range(len(options_by_id)))
        node.priors = np.asarray(priors, dtype=np.float64)
        self.options[id(node)] = options_by_id
        for cls, ops in rows:
            self.class_candidates[(int(node.mover), int(cls))] += len(ops)

    def _make_op(self, node, cls):
        if node.state.terminal:
            return []
        option_rows = self.options.get(id(node), [])
        if int(cls) < 0 or int(cls) >= len(option_rows):
            raise RuntimeError(f"wide edge id is unmapped: {cls}")
        original_class, op = option_rows[int(cls)]
        if not op:
            return []
        self.internal_action_attempts[(int(node.mover), int(op[0]))] += 1
        return [op]

    def _expand(self, node, edge):
        if node.cand_root:
            branch = int(edge.cls)
            action = [list(op) for op in edge.op]
            self.root_branch_kind[branch] = ("HOLD" if not action else
                "DOWNGRADE" if any(int(op[0]) == 13 for op in action) else
                "LIGHTNING" if any(int(op[0]) == 21 for op in action) else "OTHER")
        else:
            branch = self.branch_of.get(id(node), -1)
        if edge.op and any(int(op[0]) == 21 for op in edge.op):
            if node.cand_root:
                self.root_lightning_expansions[branch] += 1
            else:
                self.lightning_expansions[(branch, int(node.mover))] += 1
        child = super()._expand(node, edge)
        self.branch_of[id(child)] = branch
        return child


def _tree_result(root, state, bridge, budgets, tree_class):
    trees = []
    def factory(*args, **kwargs):
        tree = tree_class(*args, **kwargs)
        trees.append(tree)
        return tree
    row = narrow.score_root(root, state, bridge, budgets, tree_factory=factory)
    if tree_class is WideAlignedTree:
            for budget, tree in zip(sorted(set(budgets)), trees):
                record = row["puct"][str(budget)]
                branch_data = {}
                for idx, kind in tree.root_branch_kind.items():
                    coin_rows = tree.lightning_coin_nodes.get(idx, [])
                    branch_data[str(idx)] = {"candidate_name": root["action_names"][idx],
                        "root_kind": kind, "candidate_action": root["actions"][idx],
                        "root_visits": record["visits"][idx],
                        "internal_lightning_menu_nodes_by_side": {
                            f"p{s}": tree.lightning_menus.get((idx, s), 0) for s in (0,1)},
                        "legal_lightning_candidate_positions_by_side": {
                            f"p{s}": tree.lightning_candidate_positions.get((idx, s), 0) for s in (0,1)},
                        "internal_lightning_expansions_by_side": {
                            f"p{s}": tree.lightning_expansions.get((idx, s), 0) for s in (0,1)},
                        "root_lightning_edge_expansions": tree.root_lightning_expansions.get(idx, 0),
                        "internal_lightning_coins_and_positions": coin_rows,
                        "demolish_branch_saw_internal_own_lightning": bool(kind == "DOWNGRADE" and
                            tree.lightning_expansions.get((idx, int(root["player"])), 0) > 0)}
                record["wide_meta"] = {"actual_internal_candidate_count_by_side_class":
                        {f"p{s}_c{c}": n for (s,c),n in tree.class_candidates.items()},
                    "root_branch_kind": tree.root_branch_kind, "root_branches": branch_data,
                    "actual_expanded_ops_by_side_type": {f"p{s}_{c}": n for (s,c),n in tree.actor_ops.items()},
                    "cold_generated_rejects_by_side_class": {f"p{s}_c{c}": n for (s,c),n in tree.generated_cold_rejects.items()},
                    "engine_apply_rejects_by_side_type": {f"p{s}_op{c}": n for (s,c),n in tree.engine_apply_rejects.items()}}
    return row


def score_both(root, state, bridge, wide_budgets, include_narrow=True):
    narrow_row = _tree_result(root, state, bridge, [128], narrow.AlignedTree) if include_narrow else None
    wide_row = _tree_result(root, state, bridge, wide_budgets, WideAlignedTree)
    row = wide_row
    if narrow_row:
        row["narrow128"] = narrow_row["puct"]["128"]
    row["wide"] = row.pop("puct")
    # Keep the original flat scores from the same exact root/seat for all comparisons.
    if narrow_row:
        row["flat"] = narrow_row["flat"]
    return row


def _rank(row, score):
    scores = score["q_hp"]
    i = max(range(len(scores)), key=lambda k: (scores[k] if scores[k] is not None else -float("inf"), -k))
    name = row["action_names"][i]
    actual = row["outcomes"][name]
    hp = [row["outcomes"][n]["terminal_hp_diff"] for n in row["action_names"]]
    pair = []
    for a in range(len(scores)):
        for b in range(a+1,len(scores)):
            actual_d = hp[a]-hp[b]
            if abs(actual_d) < 3:
                continue
            pred_d = scores[a]-scores[b]
            pair.append(1.0 if pred_d*actual_d > 0 else (.5 if pred_d == 0 else 0.0))
    return {"index": i, "name": name, "q_hp": scores[i], "terminal_hp_diff": actual["terminal_hp_diff"],
            "win": actual["terminal_win"], "regret_hp": max(hp)-actual["terminal_hp_diff"],
            "outside_menu": bool(row["outside_menu"][i]), "informative_pair_scores": pair}


def _summary(rows, budget):
    out = {}
    for cohort in ("c002_downgrade_hold", "c031_terminal", "all"):
        rs = rows if cohort == "all" else [r for r in rows if r["cohort"] == cohort]
        if not rs:
            continue
        arms = {"flat_n64": [_rank(r, r["flat"]["64"]) for r in rs],
                "narrow_n128": [_rank(r, r["narrow128"]) for r in rs],
                "wide_n128": [_rank(r, r["wide"]["128"]) for r in rs],
                f"wide_n{budget}": [_rank(r, r["wide"][str(budget)]) for r in rs]}
        out[cohort] = {}
        for key, data in arms.items():
            regs = [x["regret_hp"] for x in data]
            pair = [v for x in data for v in x["informative_pair_scores"]]
            out[cohort][key] = {"n":len(data), "mean_regret_hp":statistics.mean(regs),
                "median_regret_hp":statistics.median(regs), "best_action_hits":sum(x["regret_hp"]==0 for x in data),
                "selected_mean_terminal_hp_diff":statistics.mean(x["terminal_hp_diff"] for x in data),
                "selected_wins":sum(x["win"] for x in data), "outside_menu_selections":sum(x["outside_menu"] for x in data),
                "informative_pairs_abs_delta_ge3":len(pair),
                "informative_pair_order_score_tie_half":statistics.mean(pair) if pair else None}
    return out


def _calibration(roots, bridge, out):
    pool = [r for r in roots if r["cohort"] == "c031_calibration"]
    selected = []
    for fam in ("BUILD", "LIGHTNING", "DOWNGRADE_VETO"):
        for p in (0,1):
            selected.append(next(r for r in pool if r["family"]==fam and int(r["player"])==p))
    rows = []
    for j, root in enumerate(selected,1):
        row = score_both(root, narrow._replay_state(root), bridge, [64,128,256], include_narrow=True)
        rows.append(row)
        (out / "calibration_scores.jsonl").open("a",encoding="utf-8").write(json.dumps(row,ensure_ascii=False)+"\n")
        print(f"[calibrate] {j}/{len(selected)} {root['id']}",flush=True)
    ratios = {}
    for n in (64,128,256):
        vals=[r["wide"][str(n)]["wall_s"]/max(1e-9,r["flat"]["64"]["wall_s"]) for r in rows]
        ratios[str(n)]={"median_wide_over_flat64":statistics.median(vals),"ratios":vals}
    leaf_gain = statistics.median(r["wide"]["256"]["leaf_evals"]-r["wide"]["128"]["leaf_evals"] for r in rows)
    if ratios["256"]["median_wide_over_flat64"] < .8 and leaf_gain > 0:
        for j, root in enumerate(selected):
            row = score_both(root, narrow._replay_state(root), bridge, [512], include_narrow=False)
            rows[j]["wide"]["512"] = row["wide"]["512"]
        vals=[r["wide"]["512"]["wall_s"]/max(1e-9,r["flat"]["64"]["wall_s"]) for r in rows]
        ratios["512"]={"median_wide_over_flat64":statistics.median(vals),"ratios":vals}
    choices=[int(n) for n in ratios]
    budget=min(choices,key=lambda n:(abs(ratios[str(n)]["median_wide_over_flat64"]-1),n))
    summary={"roots":[r["id"] for r in selected],"wall_ratios":ratios,"median_leaf_gain_256_vs_128":leaf_gain,
        "chosen_wide_budget":budget,"wall_match_achieved":.8<=ratios[str(budget)]["median_wide_over_flat64"]<=1.2,
        "narrow128_median_over_flat64":statistics.median(r["narrow128"]["wall_s"]/max(1e-9,r["flat"]["64"]["wall_s"]) for r in rows),
        "selection":"wide visits per root candidate with median wall ratio nearest flat N64; conditionally add 512 only when 256 ratio <0.8 and leaf count rises"}
    (out/"calibration_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"calibration_scores.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    return summary


def run(phase, out):
    roots=narrow.load_roots()
    bridge=narrow._setup_bridge()
    out.mkdir(parents=True,exist_ok=True)
    if phase=="smoke":
        chosen=[next(r for r in roots if r["id"]=="champion_19_0_r427"),
                next(r for r in roots if r["id"]=="champion_24_1_r380"),
                next(r for r in roots if r["cohort"]=="c031_terminal")]
        budgets=[64,128]
    elif phase=="calibrate":
        return _calibration(roots,bridge,out)
    else:
        cal=json.loads((out.parent/"calibrate"/"calibration_summary.json").read_text(encoding="utf-8"))
        selected_budget=int(cal["chosen_wide_budget"])
        budgets=sorted(set([128,selected_budget]))
        chosen=[r for r in roots if r["cohort"] in ("c002_downgrade_hold","c031_terminal")]
    rows=[]
    path=out/"scores.jsonl"
    path.write_text("",encoding="utf-8")
    for i,root in enumerate(chosen,1):
        row=score_both(root,narrow._replay_state(root),bridge,budgets,include_narrow=True)
        rows.append(row)
        with path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(f"[root] {i}/{len(chosen)} {root['id']} wide={budgets} visits="+
              str(row['wide'][str(budgets[-1])]['visits']),flush=True)
    budget=(selected_budget if phase=="run" else budgets[-1])
    arms={"flat_n64":[r["flat"]["64"] for r in rows],
          "narrow_n128":[r["narrow128"] for r in rows],
          "wide_n128":[r["wide"]["128"] for r in rows],
          "wide_selected":[r["wide"][str(budget)] for r in rows]}
    summary={"phase":phase,"roots":len(rows),"wide_budget":budget,"arms":_summary(rows,budget),
        "timing":{key:{"median_s":statistics.median(x["wall_s"] for x in data),
            "p95_s":float(np.percentile([x["wall_s"] for x in data],95)),
            "median_engine_advances":statistics.median(x["engine_advances"] for x in data),
            "median_unique_leaf_evals":statistics.median(x["leaf_evals"] if "leaf_evals" in x else x["leaf_value_evals"] for x in data),
            "median_critic_network_states":statistics.median(x["critic_network_states"] for x in data)}
            for key,data in arms.items()},
        "root_reads":[{"id":r["id"],"flat":_rank(r,r["flat"]["64"]),"narrow128":_rank(r,r["narrow128"]),
            "wide128":_rank(r,r["wide"]["128"]),"wide_selected":_rank(r,r["wide"][str(budget)])} for r in rows]}
    (out/("smoke_summary.json" if phase=="smoke" else "run_summary.json")).write_text(
        json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase",choices=("smoke","calibrate","run"),required=True)
    ap.add_argument("--out-dir",type=Path,default=OUT)
    args=ap.parse_args()
    phase_dir=args.out_dir/args.phase
    result=run(args.phase,phase_dir)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
