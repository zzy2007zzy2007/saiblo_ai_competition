"""Sample ordered per-candidate M52 flat rollout values from replayed C002 states.

The replay source is the completed C020 mirror: the side with an empty
AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT is the unchanged C002 control.  Set
AZAI_ROLLOUT_SAMPLES before importing the bridge/search modules.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "AZAI_TORCH_THREADS"):
    os.environ[_k] = "1"
os.environ.update({
    "AZAI_ROLLOUT_SAMPLES": "1",
    "AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT": "",
    "AZAI_LEAF_CRITIC_CKPT": "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
    "AZAI_LEAF_CRITIC_GAMMA": "0.99",
    "AZAI_LEAF_CRITIC_HP_SCALE": "1.0",
    "AZAI_FLAT_ROLLOUTS": "256",
    "AZAI_FLAT_ROUNDS": "131072",
    "AZAI_FLAT_SEED": "53",
    "AZAI_TRACE": "0",
    "AZAI_VERIFY": "0",
    "AZAI_FLAT_VERBOSE": "0",
    "AZAI_CAND_VERBOSE": "0",
})

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "code", ROOT / "code" / "test_match",
           ROOT / "code" / "cpp_engine", ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from replay_adaptive_decisions import replay_decisions  # noqa: E402

LOG_DIR = ROOT / "training_history" / "m52_lightning_qdistill_top24_ab_20261208"
OUT_DIR = ROOT / "training_history" / "m52_flat_top1_stability_20261208"
ACTION_RE = re.compile(r"^\s*\[round (\d+)\] p([01])\([^)]*\) 原文=.*? -> \[(.*)\]$")
OP_RE = re.compile(r"Operation\(op_type=<OperationType\.\w+: (\d+)>, arg0=(-?\d+), arg1=(-?\d+)\)")
ENV_RE = re.compile(r"^\[bridge\] AI([01]) spec: .*?env=(\{.*\})\s*$", re.M)
CHECKPOINTS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
FAMILY_BY_OP = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHTNING"}


def _parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    envs = {int(m.group(1)): ast.literal_eval(m.group(2)) for m in ENV_RE.finditer(text)}
    if set(envs) != {0, 1}:
        raise ValueError(f"{path.name}: expected both arm env specs, got {sorted(envs)}")
    baseline = [pl for pl, env in envs.items()
                if not str(env.get("AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT", "")).strip()]
    if len(baseline) != 1:
        raise ValueError(f"{path.name}: could not identify unique C002 side: {baseline}")
    actions: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for line in text.splitlines():
        m = ACTION_RE.match(line)
        if not m:
            continue
        r, pl = int(m.group(1)), int(m.group(2))
        ops_repr = m.group(3)
        actions[(r, pl)] = [tuple(map(int, x)) for x in OP_RE.findall(ops_repr)]
        if ops_repr.strip() and not actions[(r, pl)]:
            raise ValueError(f"{path.name}: failed to parse operations at round {r} p{pl}")
    seed_m = re.fullmatch(r"seed(\d+)_p([01])\.log", path.name)
    if not seed_m:
        raise ValueError(f"unexpected log name {path.name}")
    return {"path": path, "seed": int(seed_m.group(1)), "side0": int(seed_m.group(2)),
            "baseline_player": baseline[0], "actions": actions}


def _actual_family(ops: list[tuple[int, int, int]]) -> str:
    if not ops:
        return "HOLD"
    return FAMILY_BY_OP.get(ops[0][0], "OTHER")


def inventory(log_dir: Path) -> tuple[list[dict], Counter]:
    games, counts = [], Counter()
    for path in sorted(log_dir.glob("seed*_p*.log")):
        game = _parse_log(path)
        p = int(game["baseline_player"])
        turns = []
        for (r, pl), ops in sorted(game["actions"].items()):
            if pl == p:
                cat = _actual_family(ops)
                turns.append({"round": r, "player": p, "actual_ops": ops, "actual_family": cat})
                counts[cat] += 1
        game["turns"] = turns
        games.append(game)
    return games, counts


def _pick_targets(games: list[dict], limit: int, seed: int) -> list[dict]:
    """Stratify by logged chosen action family and round-robin over games."""
    families = ("BUILD", "LIGHTNING", "DOWNGRADE", "HOLD", "UPGRADE", "OTHER")
    grouped: dict[str, dict[str, list[dict]]] = {f: {} for f in families}
    for game in games:
        key = game["path"].name
        for turn in game["turns"]:
            fam = turn["actual_family"]
            grouped.setdefault(fam, {}).setdefault(key, []).append({**turn, "game": game})
    rng = random.Random(seed)
    per_game: dict[str, list[dict]] = {}
    active = []
    for fam in families:
        groups = grouped.get(fam, {})
        if not groups:
            continue
        active.append(fam)
        per_game[fam] = []
        for game_key, items in sorted(groups.items()):
            rng.shuffle(items)
        # Seed-stratified round-robin so category samples span games/seats.
        keys = sorted(groups)
        offsets = {key: 0 for key in keys}
        while True:
            advanced = False
            for key in keys:
                i = offsets[key]
                if i < len(groups[key]):
                    per_game[fam].append(groups[key][i])
                    offsets[key] += 1
                    advanced = True
            if not advanced:
                break
    if not active:
        return []
    quota = {fam: limit // len(active) for fam in active}
    for fam in active[:limit % len(active)]:
        quota[fam] += 1
    chosen: list[dict] = []
    remaining: list[dict] = []
    for fam in active:
        avail = per_game[fam]
        take = min(quota[fam], len(avail))
        chosen.extend(avail[:take])
        remaining.extend(avail[take:])
    # Refill unused family quotas evenly, preserving family/game stratification.
    while len(chosen) < limit and remaining:
        item = remaining.pop(0)
        chosen.append(item)
    return sorted(chosen, key=lambda x: (x["game"]["path"].name, x["round"]))[:limit]


def _bundle_key(bundle) -> list[list[int]]:
    return [[int(x) for x in op] for op in (bundle or ())]


def _op_class(bundle) -> list[int]:
    if not bundle:
        from my_ai.az_intent.ppo_v3_pos import HOLD_CLS
        return [int(HOLD_CLS)]
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent import ppo_v3_pos as p
    out = []
    for op in bundle:
        try:
            typ, a0, a1 = (int(x) for x in op)
            cls = p._op_class(Operation(OperationType(typ), a0, a1))
            out.append(-1 if cls is None else int(cls))
        except Exception:
            out.append(-1)
    return out


def _prefix_stats(samples: list[list[float]], full_index: int) -> dict:
    import numpy as np
    n = min((len(x) for x in samples), default=0)
    if n == 0:
        return {"n": 0, "checkpoints": {}, "stable_k": None, "full_argmax": full_index}
    mat = np.asarray([x[:n] for x in samples], dtype=np.float64)
    cp = {}
    regrets = {}
    winners = []
    for k in range(1, n + 1):
        scores = mat[:, :k].mean(axis=1)
        idx = int(np.argmax(scores))
        winners.append(idx)
        regrets[str(k)] = float(np.max(mat.mean(axis=1)) - mat[:, :n].mean(axis=1)[idx])
        if k in CHECKPOINTS:
            agrees_full = idx == full_index
            cp[str(k)] = {"argmax_index": idx, "agrees_with_full": agrees_full,
                          f"agrees_with_{n}": agrees_full,
                          "agrees_with_256": idx == int(np.argmax(mat[:, :min(256, n)].mean(axis=1))),
                          "regret_hp": regrets[str(k)]}
    stable_k = next((k for k in range(1, n + 1)
                     if all(idx == full_index for idx in winners[k - 1:])), None)
    return {"n": n, "checkpoints": cp, "stable_k": stable_k,
            "full_argmax": full_index, "argmax_256": int(np.argmax(mat[:, :min(256, n)].mean(axis=1))),
            "prefix_regret_hp": regrets}


def _make_searcher(bridge, seed: int, player: int, rollouts: int = 256):
    searcher, model, feat = bridge.build_engine(int(seed), int(player))
    if int(getattr(searcher, "rollouts_per_candidate", -1)) != int(rollouts):
        raise RuntimeError(f"configured rollout count is {searcher.rollouts_per_candidate}, expected {rollouts}")
    if int(getattr(searcher, "max_total_rounds", -1)) != 131072:
        raise RuntimeError(f"configured flat round cap is {searcher.max_total_rounds}, expected 131072")
    return searcher, model, feat


def _point_record(searcher, state, game: dict, turn: dict, result=None, rollouts: int = 256) -> dict:
    import numpy as np
    player, rnd = int(turn["player"]), int(turn["round"])
    # M52 calls search once on every turn; search() increments before building
    # candidate/rollout RNG keys, so round r starts from index r and uses r+1.
    if result is None:
        searcher._decision_idx = rnd
        t0 = time.perf_counter()
        result = searcher.search(state, player, temperature=1e-6)
        elapsed = time.perf_counter() - t0
    else:
        elapsed = 0.0
    candidates = [_bundle_key(b) for b in result.bundles]
    raw_samples = getattr(searcher, "last_samples", None)
    if raw_samples is None or len(raw_samples) != len(candidates):
        raise RuntimeError(f"last_samples missing/misaligned at {game['path'].name} r{rnd}")
    raw_samples = [[float(v) for v in (x or [])] for x in raw_samples]
    scores = [float(x) for x in np.asarray(searcher.last_scores).tolist()]
    if any(len(x) != int(rollouts) for x in raw_samples):
        raise RuntimeError(f"not {rollouts} samples per candidate at {game['path'].name} r{rnd}: "
                           f"{[len(x) for x in raw_samples]}")
    means = [float(np.mean(x)) for x in raw_samples]
    score_parity = bool(np.allclose(np.asarray(scores), np.asarray(means), rtol=1e-12, atol=1e-12))
    full_index = int(np.argmax(np.asarray(scores))) if scores else 0
    chosen = candidates[full_index] if candidates else []
    deployed_index = int(getattr(result, "chosen_index", full_index))
    deployed_candidate = candidates[deployed_index] if 0 <= deployed_index < len(candidates) else []
    actual_ops = [[int(x) for x in op] for op in turn["actual_ops"]]
    pref = _prefix_stats(raw_samples, full_index)
    candidate_classes = [_op_class(b) for b in result.bundles]
    candidate_families = []
    for b in candidates:
        candidate_families.append("HOLD" if not b else FAMILY_BY_OP.get(b[0][0], "OTHER"))
    classes = sorted({c for row in candidate_classes for c in row if c >= 0})
    actual_match_full = chosen == actual_ops
    actual_match_64 = (pref.get("checkpoints", {}).get("64", {}).get("argmax_index") is not None
                       and candidates[pref["checkpoints"]["64"]["argmax_index"]] == actual_ops)
    return {
        "game_log": game["path"].name, "seed": int(game["seed"]), "side0": int(game["side0"]),
        "player": player, "seat": f"P{player}", "round": rnd, "decision_idx_used": rnd + 1,
        "logged_actual_family": turn["actual_family"], "logged_actual_ops": actual_ops,
        "candidate_count": len(candidates), "candidate_classes": candidate_classes,
        "menu_class_ids": classes, "candidate_families": candidate_families,
        "ordered_candidates": candidates, "samples_per_candidate": int(rollouts),
        "leaf_values": raw_samples, f"scores_{rollouts}": scores,
        f"sample_means_{rollouts}": means,
        "score_mean_parity": score_parity, "full_argmax_index": full_index,
        "full_argmax_candidate": chosen, "search_chosen_index": deployed_index,
        "search_chosen_candidate": deployed_candidate,
        "logged_action_matches_full": actual_match_full,
        "logged_action_matches_256": (candidates[int(np.argmax([np.mean(x[:min(256, len(x))]) for x in raw_samples]))]
                                       == actual_ops if candidates else actual_ops == []),
        "logged_action_matches_deployed": deployed_candidate == actual_ops,
        "logged_action_matches_prefix64": actual_match_64,
        "prefix": pref, "wall_s": elapsed,
    }


def _summary(records: list[dict], rollouts: int = 256) -> dict:
    import numpy as np
    accepted = [r for r in records if r.get("candidate_count", 0) > 1]
    out = {"n_attempted": len(records), "n_multi_candidate": len(accepted),
           "n_single_candidate": len(records) - len(accepted),
           "n_games": len({r["game_log"] for r in records}),
           "n_seed_seat": len({(r["seed"], r["player"]) for r in records}),
           "seat_counts": dict(Counter(r["seat"] for r in records)),
           "n_score_mean_parity": sum(bool(r["score_mean_parity"]) for r in accepted),
           "n_logged_action_match_prefix64": sum(bool(r["logged_action_matches_prefix64"]) for r in accepted),
           "n_logged_action_match_256": sum(bool(r["logged_action_matches_256"]) for r in accepted),
           "n_logged_action_match_full": sum(bool(r["logged_action_matches_full"]) for r in accepted),
           "n_logged_action_match_prefix64_all": sum(bool(r["logged_action_matches_prefix64"]) for r in records),
           "n_logged_action_match_256_all": sum(bool(r["logged_action_matches_256"]) for r in records),
           "prefix_agreement": {}, "class_summary": {}, "round_coverage": {},
           "stable_k": {}, "hp_regret": {}, "holdout_second_half_agreement": {},
           "logged_action_family_counts": dict(Counter(r["logged_actual_family"] for r in accepted))}
    for k in CHECKPOINTS:
        pairs = [(r, r["prefix"]["checkpoints"][str(k)]) for r in accepted
                 if str(k) in r["prefix"]["checkpoints"]]
        vals = [v for _, v in pairs]
        regrets = [v["regret_hp"] for v in vals]
        agreement_rate = (sum(v.get(f"agrees_with_{rollouts}", v["agrees_with_full"])
                              for v in vals) / len(vals)
                          if vals else None)
        agreement_256 = (sum(v.get("agrees_with_256", v["argmax_index"] == r["prefix"]["argmax_256"])
                             for r, v in pairs) / len(pairs) if pairs else None)
        out["prefix_agreement"][str(k)] = {
            "n": len(vals), "agreement_rate": (sum(v["agrees_with_full"] for v in vals) / len(vals)
                                                 if vals else None),
            f"agreement_rate_{rollouts}": agreement_rate,
            "agreement_rate_vs_256": agreement_256,
            "mean_hp_regret": float(np.mean(regrets)) if regrets else None,
            "p90_hp_regret": float(np.percentile(regrets, 90)) if regrets else None,
        }
    def _stats(rows):
        stable = [int(r["prefix"]["stable_k"]) for r in rows if r["prefix"]["stable_k"] is not None]
        return {"n": len(rows), f"n_stable_by_{rollouts}": len(stable),
                f"n_unstable_by_{rollouts}": sum(r["prefix"]["stable_k"] is None for r in rows),
                "stable_median": float(np.median(stable)) if stable else None,
                "stable_p90": float(np.percentile(stable, 90)) if stable else None}
    class_groups = defaultdict(list)
    for r in accepted:
        for cls in r["menu_class_ids"]:
            class_groups[str(cls)].append(r)
    out["class_summary"] = {k: _stats(v) for k, v in sorted(class_groups.items(), key=lambda kv: int(kv[0]))}
    families = sorted({fam for r in accepted for fam in r["candidate_families"]})
    out["candidate_family_presence_summary"] = {
        fam: _stats([r for r in accepted if fam in r["candidate_families"]]) for fam in families}
    # A disjoint reference: compare the first-half prefixes against the second
    # half, not against a mean that reuses the same samples.
    half = int(rollouts) // 2
    for k in (32, 64, 128, 256):
        rows = []
        regrets = []
        for r in accepted:
            import numpy as np
            mat = np.asarray(r["leaf_values"], dtype=np.float64)
            if mat.shape[1] != int(rollouts) or mat.shape[0] <= 1 or k > half:
                continue
            heldout = mat[:, half:rollouts].mean(axis=1)
            prefix = mat[:, :k].mean(axis=1)
            idx = int(np.argmax(prefix))
            rows.append(int(idx == int(np.argmax(heldout))))
            regrets.append(float(np.max(heldout) - heldout[idx]))
        out.setdefault("holdout_second_half_agreement", {})[str(k)] = {
            "n": len(rows), "agreement_count": sum(rows),
            "agreement_rate": (sum(rows) / len(rows)) if rows else None,
            "mean_hp_regret_vs_holdout": float(np.mean(regrets)) if regrets else None,
        }
    for label, predicate in (("r000_063", lambda r: r < 64),
                             ("r064_127", lambda r: 64 <= r < 128),
                             ("r128_255", lambda r: 128 <= r < 256),
                             ("r256_plus", lambda r: r >= 256)):
        rows = [r for r in accepted if predicate(r["round"])]
        out["round_coverage"][label] = {"n": len(rows), "n_seed_seat": len({(r["seed"], r["player"]) for r in rows})}
    out["stable_k"] = _stats(accepted)
    out["hp_regret"] = {k: v["mean_hp_regret"] for k, v in out["prefix_agreement"].items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("inventory", "smoke", "collect", "summarize"), required=True)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "raw.jsonl")
    ap.add_argument("--summary-out", type=Path, default=OUT_DIR / "summary.json")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--rollouts", type=int, default=256)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    if args.rollouts <= 0:
        ap.error("--rollouts must be positive")
    if args.out == OUT_DIR / "raw.jsonl":
        args.out = args.out_dir / "raw.jsonl"
    if args.summary_out == OUT_DIR / "summary.json":
        args.summary_out = args.out_dir / "summary.json"

    games, counts = inventory(args.log_dir)
    print(f"[inventory] games={len(games)} C002 turns={sum(counts.values())} "
          f"families={dict(counts)}", flush=True)
    if args.phase == "inventory":
        return

    if args.phase == "summarize":
        records = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()]
        for rec in records:
            rec["candidate_classes"] = [_op_class(b) for b in rec["ordered_candidates"]]
            rec["menu_class_ids"] = sorted({c for row in rec["candidate_classes"] for c in row if c >= 0})
        # Rewrite canonical raw rows with class IDs decoded from SDK Operation objects.
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                                    for r in records), encoding="utf-8")
        summary = _summary(records, args.rollouts)
        summary.update({"rollouts_per_candidate": args.rollouts, "flat_round_cap": 131072,
                        "rollout_seed": 53, "candidate_max_expected": 9,
                        "sampling_is_stratified_by_logged_action_family": True,
                        "population_estimate_caveat": "stratified sample is not weighted to natural gameplay family frequencies",
                        "prefix_checkpoints": CHECKPOINTS, "source_log_dir": str(args.log_dir),
                        "raw_path": str(args.out), "history_decision_index": "round+1"})
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return

    import numpy as np
    import torch
    torch.set_num_threads(1)
    from my_ai.az_intent import flat_rollout_greedy as flat_mod
    import az_bridge_ai_m52_criticleaf as bridge_wrapper
    bridge = bridge_wrapper.az_bridge_ai
    # The M52 wrapper pins the historical 64/49152 defaults; this diagnostic
    # explicitly raises only its sampling count and work cap after wrapper setup.
    os.environ["AZAI_FLAT_ROLLOUTS"] = str(args.rollouts)
    os.environ["AZAI_FLAT_ROUNDS"] = "131072"
    if not flat_mod._REC_SAMPLES:
        raise RuntimeError("AZAI_ROLLOUT_SAMPLES was not set before flat module import")

    targets = _pick_targets(games, 1 if args.phase == "smoke" else args.limit, args.seed)
    if args.phase == "smoke":
        # Find a multi-family non-HOLD actual action first; use it for exact parity.
        targets.sort(key=lambda x: (x["actual_family"] == "HOLD", x["game"]["path"].name, x["round"]))
    by_log: dict[Path, list[dict]] = defaultdict(list)
    for turn in targets:
        by_log[turn["game"]["path"]].append(turn)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == "smoke":
        game = targets[0]["game"]
        turn = targets[0]
        state = next(st for r, pl, st in replay_decisions(game["path"], game["seed"], {turn["round"]})
                     if r == turn["round"] and pl == turn["player"])
        searcher, _, _ = _make_searcher(bridge, game["seed"], turn["player"], args.rollouts)
        flat_mod._REC_SAMPLES = False
        searcher._decision_idx = turn["round"]
        no_capture = searcher.search(state, turn["player"], temperature=1e-6)
        scores0 = np.asarray(searcher.last_scores).copy()
        bundles0 = [_bundle_key(b) for b in no_capture.bundles]
        chosen0 = int(no_capture.chosen_index)
        flat_mod._REC_SAMPLES = True
        searcher._decision_idx = turn["round"]
        with_capture = searcher.search(state, turn["player"], temperature=1e-6)
        scores1 = np.asarray(searcher.last_scores).copy()
        bundles1 = [_bundle_key(b) for b in with_capture.bundles]
        sample_counts = [len(x or []) for x in (searcher.last_samples or [])]
        rec = _point_record(searcher, state, game, turn, result=with_capture, rollouts=args.rollouts)
        result = {"game": game["path"].name, "seed": game["seed"], "player": turn["player"],
                  "round": turn["round"], "n_candidates": len(bundles1),
                  "candidate_order_equal": bundles0 == bundles1,
                  "scores_exact_equal": bool(np.array_equal(scores0, scores1)),
                  "chosen_index_equal": chosen0 == int(with_capture.chosen_index),
                  "sample_counts": sample_counts,
                  "prefix64_matches_logged": rec["logged_action_matches_prefix64"],
                  "record": rec}
        print(json.dumps({k: v for k, v in result.items() if k != "record"} | {
            "full_argmax": rec["full_argmax_candidate"],
            "prefix64_matches_logged": rec["logged_action_matches_prefix64"],
            "logged_ops": rec["logged_actual_ops"],
            "candidate_count": rec["candidate_count"],
        }, ensure_ascii=False, indent=2), flush=True)
        (args.out.parent / "smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if not (result["candidate_order_equal"] and result["scores_exact_equal"]
                and result["chosen_index_equal"] and all(n == args.rollouts for n in sample_counts)):
            raise SystemExit("smoke failed capture parity")
        return

    flat_mod._REC_SAMPLES = True
    records: list[dict] = []
    with args.out.open("w", encoding="utf-8") as fh:
        done = 0
        for log_path, turns in sorted(by_log.items(), key=lambda kv: str(kv[0])):
            game = turns[0]["game"]
            wanted = {t["round"] for t in turns}
            states = {(r, pl): st for r, pl, st in replay_decisions(log_path, game["seed"], wanted)
                      if pl == game["baseline_player"]}
            searcher, _, _ = _make_searcher(bridge, game["seed"], game["baseline_player"], args.rollouts)
            for turn in sorted(turns, key=lambda x: x["round"]):
                state = states.get((turn["round"], turn["player"]))
                if state is None:
                    raise RuntimeError(f"replay state missing: {log_path.name} r{turn['round']}")
                rec = _point_record(searcher, state, game, turn, rollouts=args.rollouts)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
                records.append(rec)
                done += 1
                if done % 8 == 0 or done == len(targets):
                    print(f"[collect] {done}/{len(targets)} multi={sum(r['candidate_count']>1 for r in records)} "
                          f"prefix64_match={sum(r['logged_action_matches_prefix64'] for r in records)} "
                          f"elapsed={sum(r['wall_s'] for r in records):.1f}s", flush=True)
    summary = _summary(records, args.rollouts)
    summary.update({"rollouts_per_candidate": args.rollouts, "flat_round_cap": 131072,
                    "rollout_seed": 53, "candidate_max_expected": 9,
                    "sampling_is_stratified_by_logged_action_family": True,
                    "population_estimate_caveat": "stratified sample is not weighted to natural gameplay family frequencies",
                    "prefix_checkpoints": CHECKPOINTS, "source_log_dir": str(args.log_dir),
                    "raw_path": str(args.out), "history_decision_index": "round+1"})
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
