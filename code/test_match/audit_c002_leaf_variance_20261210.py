#!/usr/bin/env python3
"""Offline decomposition of canonical C002 direct-path rollout leaf scores."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training_history" / "c002_leaf_variance_20261210"
C031 = ROOT / "training_history" / "c031_rollout_policy_terminal_calibration_20261210"
SALTS = (53, 59, 61)
sys.path.insert(0, str(ROOT / "code" / "test_match"))
import collect_c031_rollout_policy_terminal_calibration as c031


def summarize(stats):
    """Root/candidate/salt-level sample variance decomposition, then aggregate."""
    groups = defaultdict(list)
    for row in stats:
        groups[(row["family"], row["terminal_subset"], row["candidate"])].append(row)
    out = {}
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        vals = {k: np.asarray([r[k] for r in rows], float) for k in ("var_x", "var_y", "two_cov", "var_total")}
        out["|".join(map(str, key))] = {
            "root_candidate_salt_groups": len(rows),
            "leaf_samples": int(sum(r["n"] for r in rows)),
            "zero_x_var_groups": sum(r["var_x"] == 0 for r in rows),
            "zero_y_var_groups": sum(r["var_y"] == 0 for r in rows),
            "zero_total_var_groups": sum(r["var_total"] == 0 for r in rows),
            "mean_var_x": float(vals["var_x"].mean()),
            "mean_var_y": float(vals["var_y"].mean()),
            "mean_signed_2cov": float(vals["two_cov"].mean()),
            "mean_var_total": float(vals["var_total"].mean()),
            "aggregate_identity_error": float(np.mean(vals["var_total"] - vals["var_x"] - vals["var_y"] - vals["two_cov"])),
        }
    return out


def main():
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    out_dir = OUT
    inventory_path = C031 / "inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    else:
        inventory = c031.validate_dataset(include_states=True, out_dir=C031)
    if inventory.get("c027_roots") != 36 or inventory.get("terminal_roots") != 12:
        raise RuntimeError("C031 validated root inventory does not match expected 36/12")
    bridge, torch = c031.setup_bridge()
    torch.set_num_threads(1)
    from my_ai.az_intent.critic_leaf import hp_diff

    leaf_records, group_stats, parity, candidates_meta = [], [], [], []
    started = time.perf_counter()
    for ri, root in enumerate(inventory["roots"]):
        ref = next(iter(sorted(C031.glob(f"part_*/{root['id']}.json"))), None)
        if ref is None or not ref.exists():
            raise RuntimeError(f"missing C031 canonical score row: {ref}")
        c031_row = json.loads(ref.read_text(encoding="utf-8"))
        state_rows = [s for rr, pp, s in c031.c027.replay_decisions(
            c031.SOURCE_ROOT / root["game"],
            int(root["seed"]), {int(root["round"])})
            if int(rr) == int(root["round"]) and int(pp) == int(root["player"])]
        if len(state_rows) != 1:
            raise RuntimeError(f"root replay sample mapping invalid: {root['id']} ({len(state_rows)})")
        state = state_rows[0]
        fp, rng = c031.c027.state_fingerprint(state)
        if fp != root["expected_state_sha256"] or rng != int(root["engine_rng_state"]):
            raise RuntimeError(f"root fingerprint/RNG mismatch: {root['id']}")
        searcher, _, _ = bridge.build_engine(int(root["seed"]), int(root["player"]))
        if not (searcher.horizon == 16 and searcher.rollouts_per_candidate == 64 and
                abs(searcher.critic_leaf.gamma - .99) < 1e-10):
            raise RuntimeError(f"canonical scorer config mismatch: {root['id']}")
        searcher.rollout_share_prefix = False
        trio = [root["stock_action"], root["runner_up_action"], root["outside_action"]]
        extras = [tuple(tuple(int(x) for x in op) for op in action) for action in trio]
        searcher.set_only_extra(True)
        searcher.set_extra_bundles(extras)
        records = []
        old_leaf = searcher._leaf_values
        active_candidate = {"index": 0}
        def capture(states, player):
            scores = old_leaf(states, player)
            idx = active_candidate["index"]
            if idx >= 3 or len(states) != 64:
                raise RuntimeError(f"expected one 64-state direct batch per candidate, got index={idx} n={len(states)}")
            for j, (st, score) in enumerate(zip(states, scores)):
                x = hp_diff(st, int(player))
                y = 0.0 if bool(st.terminal) else float(score) - x
                records.append({"candidate_index": idx, "leaf_index": j, "x_hp_diff": x,
                                "y_discounted_critic_hp": y, "combined_hp": float(score),
                                "leaf_round": int(st.round_index), "terminal_leaf": bool(st.terminal)})
            active_candidate["index"] += 1
            return scores
        searcher._leaf_values = capture
        for salt in SALTS:
            records.clear()
            active_candidate["index"] = 0
            searcher.rollout_seed = int(salt)
            searcher._decision_idx = int(root["round"])
            result = searcher.search(state, int(root["player"]), temperature=1e-6)
            if [c031.c027._bundle_ops(b) for b in result.bundles] != trio:
                raise RuntimeError(f"candidate mapping changed: {root['id']}")
            if active_candidate["index"] != 3:
                raise RuntimeError(f"expected three candidate leaf batches: {root['id']} salt={salt}")
            q = np.asarray(searcher.last_scores, dtype=float)
            c031_q = np.asarray(c031_row["q_scores_hp"][0][SALTS.index(salt)], dtype=float)
            delta = float(np.max(np.abs(q - c031_q)))
            parity.append({"root_id": root["id"], "salt": salt, "max_abs_q_delta_hp": delta})
            if delta > 2e-5:
                raise RuntimeError(f"C031 Q parity failed: {root['id']} salt={salt} delta={delta}")
            if len(records) != 3 * 64:
                raise RuntimeError(f"leaf capture shape mismatch {root['id']} salt={salt}: {len(records)}")
            candidates_meta.append({"root_id": root["id"], "salt": salt,
                                   "candidate_order": ["stock", "menu_runner_up", "outside_menu"],
                                   "candidate_score_means": q.tolist()})
            for ci, name in enumerate(("stock", "menu_runner_up", "outside_menu")):
                rr = [x for x in records if x["candidate_index"] == ci]
                if len(rr) != 64 or any(x["leaf_index"] != i for i, x in enumerate(rr)):
                    raise RuntimeError(f"candidate/sample order invalid: {root['id']} {salt} {name}")
                x = np.asarray([r["x_hp_diff"] for r in rr])
                y = np.asarray([r["y_discounted_critic_hp"] for r in rr])
                z = np.asarray([r["combined_hp"] for r in rr])
                if abs(float(z.mean()) - float(q[ci])) > 2e-5:
                    raise RuntimeError(f"leaf mean does not reconstruct Q: {root['id']} {salt} {name}")
                group_stats.append({"root_id": root["id"], "family": root["family"],
                    "terminal_subset": bool(root["terminal_subset"]), "seed": int(root["seed"]),
                    "candidate": name, "salt": int(salt), "n": len(rr),
                    "var_x": float(np.var(x, ddof=1)), "var_y": float(np.var(y, ddof=1)),
                    "two_cov": float(2*np.cov(x, y, ddof=1)[0, 1]),
                    "var_total": float(np.var(z, ddof=1)),
                    "mean_x": float(x.mean()), "mean_y": float(y.mean()),
                    "mean_total": float(z.mean()), "terminal_leaves": int(sum(r["terminal_leaf"] for r in rr))})
                for sample_idx, r in enumerate(rr):
                    leaf_records.append({"root_id": root["id"], "family": root["family"],
                        "terminal_subset": bool(root["terminal_subset"]), "seed": int(root["seed"]),
                        "candidate": name, "salt": int(salt), "sample": sample_idx, **r})
        searcher._leaf_values = old_leaf
        print(f"[root] {ri+1}/36 {root['id']} terminal={root['terminal_subset']} parity_max="
              f"{max(p['max_abs_q_delta_hp'] for p in parity if p['root_id']==root['id']):.3g}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "leaf_samples.npz", x=np.asarray([r["x_hp_diff"] for r in leaf_records], np.float32),
        y=np.asarray([r["y_discounted_critic_hp"] for r in leaf_records], np.float32),
        combined=np.asarray([r["combined_hp"] for r in leaf_records], np.float32))
    (out_dir / "leaf_samples.jsonl").write_text("\n".join(json.dumps(r, separators=(",",":")) for r in leaf_records)+"\n", encoding="utf-8")
    (out_dir / "group_stats.json").write_text(json.dumps(group_stats, indent=2), encoding="utf-8")
    (out_dir / "parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({
        "roots": 36, "true_terminal_roots": 12, "salts": list(SALTS),
        "candidate_order": ["stock", "menu_runner_up", "outside_menu"],
        "sample_groups": len(group_stats), "leaf_samples": len(leaf_records),
        "max_c031_q_parity_error_hp": max(p["max_abs_q_delta_hp"] for p in parity),
        "max_leaf_mean_reconstruction_error_hp": max(abs(r["mean_total"]-(r["mean_x"]+r["mean_y"])) for r in group_stats),
        "elapsed_s": time.perf_counter()-started,
        "variance_decomposition": summarize(group_stats)}, indent=2), encoding="utf-8")
    print(f"[done] roots=36 groups={len(group_stats)} samples={len(leaf_records)} "
          f"parity_max={max(p['max_abs_q_delta_hp'] for p in parity):.3g} "
          f"elapsed={time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
