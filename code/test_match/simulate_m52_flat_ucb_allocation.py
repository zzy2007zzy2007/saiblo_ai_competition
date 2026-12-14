"""Offline equal-budget UCB1 vs uniform allocation on saved M52 leaf samples."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "training_history" / "m52_flat_top1_stability_20261208" / "raw.jsonl"
DEFAULT_OUT = ROOT / "training_history" / "m52_flat_top1_stability_20261208"
KS = (8, 16, 32, 64)
CS = (0.1, 0.2, 0.5, 1.0)
WARMS = (1, 2, 4)
DEFAULT_CAP = 128
BOOTSTRAP_SEED = 20261208


def load_rows(path: Path, limit: int = 0, required_samples: int = 2 * DEFAULT_CAP) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("candidate_count", 0)) <= 1:
            continue
        values = row["leaf_values"]
        if (len(values) != int(row["candidate_count"])
                or any(len(x) < required_samples for x in values)
                or len({len(x) for x in values}) != 1):
            raise ValueError(f"leaf matrix needs equal-length arms with >= {required_samples} samples at {row['game_log']} r{row['round']}")
        rows.append(row)
    return rows[:limit] if limit else rows


def allocate_uniform(online: list[list[float]], k: int, cap: int = DEFAULT_CAP) -> dict:
    m = len(online)
    if k > cap:
        raise ValueError(f"uniform K={k} exceeds per-arm cap {cap}")
    counts = [k] * m
    sums = [sum(x[:k]) for x in online]
    return _allocation_result(counts, sums, m * k, m * k, m, "uniform", cap)


def allocate_ucb(online: list[list[float]], k: int, c: float, warm: int,
                 batch: int = 1, cap: int = DEFAULT_CAP) -> dict:
    m = len(online)
    budget = m * k
    if warm * m > budget:
        raise ValueError(f"warm={warm} exceeds K={k} initial allocation")
    counts = [warm] * m
    sums = [sum(online[i][:warm]) for i in range(m)]
    used = m * warm
    while used < budget:
        block = min(batch, budget - used)
        pending = [0] * m
        for _ in range(block):
            t = used + sum(pending) + 1
            indexes = []
            for i in range(m):
                n_eff = counts[i] + pending[i]
                if n_eff >= cap:
                    indexes.append(float("-inf"))
                else:
                    mean = sums[i] / counts[i]
                    bonus = float(c) * math.sqrt(math.log(max(1, t)) / n_eff)
                    indexes.append(mean + bonus)
            if not any(math.isfinite(x) for x in indexes):
                break
            pending[int(np.argmax(np.asarray(indexes, dtype=np.float64)))] += 1
        n_pending = sum(pending)
        if n_pending == 0:
            break
        # Reveal this batch only after its pending virtual counts have been assigned.
        for i, n in enumerate(pending):
            if n:
                sums[i] += sum(online[i][counts[i]:counts[i] + n])
                counts[i] += n
        used += n_pending
    return _allocation_result(counts, sums, used, budget, m,
                              "ucb" if batch == 1 else f"ucb_batch{batch}", cap)


def _allocation_result(counts: list[int], sums: list[float], used: int,
                       budget: int, m: int, policy: str, cap: int = DEFAULT_CAP) -> dict:
    means = [s / n for s, n in zip(sums, counts)]
    selected = int(np.argmax(np.asarray(means, dtype=np.float64)))
    return {"policy": policy, "counts": counts, "means": means,
            "selected": selected, "used": int(used), "budget": int(budget),
            "cap_hit": any(n >= cap for n in counts),
            "cap_arms": sum(n >= cap for n in counts),
            "budget_fraction": float(used / budget) if budget else 1.0}


def evaluate(row: dict, allocation: dict, ref_start: int, eval_cap: int) -> dict:
    vals = np.asarray(row["leaf_values"], dtype=np.float64)
    held = vals[:, ref_start:ref_start + eval_cap].mean(axis=1)
    full = vals.mean(axis=1)
    selected = int(allocation["selected"])
    held_best, full_best = int(np.argmax(held)), int(np.argmax(full))
    return {
        **allocation,
        "ref_start": ref_start,
        "heldout_best": held_best,
        "heldout_agree": selected == held_best,
        "heldout_regret": float(np.max(held) - held[selected]),
        "full_reference_best": full_best,
        "full_reference_agree": selected == full_best,
        "full_reference_regret": float(np.max(full) - full[selected]),
        **({"full256_best": full_best, "full256_agree": selected == full_best,
            "full256_regret": float(np.max(full) - full[selected])} if vals.shape[1] == 256 else {}),
    }


def simulate(rows: list[dict], include_batch8: bool = True,
             online_cap: int = DEFAULT_CAP) -> list[dict]:
    details = []
    for row_idx, row in enumerate(rows):
        all_values = [[float(v) for v in x] for x in row["leaf_values"]]
        m = len(all_values)
        for fold, online_start, ref_start in ((f"first{online_cap}", 0, online_cap),
                                               (f"last{online_cap}", online_cap, 0)):
            online = [v[online_start:online_start + online_cap] for v in all_values]
            for k in KS:
                policies = [("uniform", None, None, 1, allocate_uniform(online, k, online_cap))]
                for c in CS:
                    for warm in WARMS:
                        policies.append(("ucb", c, warm, 1,
                                         allocate_ucb(online, k, c, warm, batch=1, cap=online_cap)))
                if include_batch8:
                    policies.append(("ucb_batch8", 0.2, 4, 8,
                                     allocate_ucb(online, k, 0.2, 4, batch=8, cap=online_cap)))
                for policy, c, warm, batch, allocation in policies:
                    ev = evaluate(row, allocation, ref_start, online_cap)
                    details.append({
                        "row_idx": row_idx, "game_log": row["game_log"],
                        "seed": int(row["seed"]), "player": int(row["player"]),
                        "round": int(row["round"]), "logged_action_family": row["logged_actual_family"],
                        "candidate_families": row["candidate_families"], "m": m,
                        "fold": fold, "K": k, "policy": policy,
                        "c_hp": c, "warm": warm, "batch": batch,
                        **ev,
                    })
    return details


def _summary_group(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    regrets = np.asarray([r["heldout_regret"] for r in rows], dtype=np.float64)
    return {
        "n": n,
        "agreement": float(np.mean([r["heldout_agree"] for r in rows])),
        "agreement_count": int(sum(r["heldout_agree"] for r in rows)),
        "mean_regret_hp": float(regrets.mean()),
        "median_regret_hp": float(np.median(regrets)),
        "p90_regret_hp": float(np.percentile(regrets, 90)),
        "full_reference_agreement": float(np.mean([r["full_reference_agree"] for r in rows])),
        "mean_full_reference_regret_hp": float(np.mean([r["full_reference_regret"] for r in rows])),
        **({"full256_agreement": float(np.mean([r["full256_agree"] for r in rows])),
            "mean_full256_regret_hp": float(np.mean([r["full256_regret"] for r in rows]))}
           if "full256_agree" in rows[0] else {}),
        "cap_hit_count": int(sum(r["cap_hit"] for r in rows)),
        "cap_hit_rate": float(np.mean([r["cap_hit"] for r in rows])),
        "mean_cap_arms": float(np.mean([r["cap_arms"] for r in rows])),
        "mean_budget_fraction": float(np.mean([r["budget_fraction"] for r in rows])),
        "mean_pulls": float(np.mean([r["used"] for r in rows])),
    }


def summarize(details: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in details:
        key = (row["fold"], row["K"], row["policy"], row["c_hp"], row["warm"], row["batch"])
        groups[key].append(row)
    table = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        fold, k, policy, c, warm, batch = key
        table.append({"fold": fold, "K": k, "policy": policy,
                      "c_hp": c, "warm": warm, "batch": batch,
                      **_summary_group(rows)})
    return {"groups": table}


def paired_cluster_bootstrap(details: list[dict], k: int, fold: str | None,
                             reps: int = 2000) -> dict:
    """Paired UCB(c=.2,warm=4) minus uniform, resampling whole game logs."""
    chosen = [r for r in details if r["K"] == k and (fold is None or r["fold"] == fold)
              and r["policy"] in ("uniform", "ucb")
              and (r["policy"] == "uniform" or (r["c_hp"] == 0.2 and r["warm"] == 4))]
    by_point = defaultdict(dict)
    for r in chosen:
        by_point[(r["fold"], r["row_idx"])][r["policy"]] = r
    paired = []
    for (_, row_idx), d in by_point.items():
        if set(d) != {"uniform", "ucb"}:
            continue
        paired.append((d["ucb"]["game_log"],
                       d["ucb"]["heldout_regret"] - d["uniform"]["heldout_regret"],
                       int(d["ucb"]["heldout_agree"]) - int(d["uniform"]["heldout_agree"])))
    clusters = sorted({x[0] for x in paired})
    rng = random.Random(BOOTSTRAP_SEED + int(k) + (0 if fold is None else (1 if fold.startswith("first") else 2)))
    regret_diffs, agree_diffs = [], []
    by_cluster = {g: [x for x in paired if x[0] == g] for g in clusters}
    for _ in range(reps):
        sample_groups = [rng.choice(clusters) for _ in clusters]
        sample = [x for g in sample_groups for x in by_cluster[g]]
        if not sample:
            continue
        regret_diffs.append(float(np.mean([x[1] for x in sample])))
        agree_diffs.append(float(np.mean([x[2] for x in sample])))
    def ci(xs):
        return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else [None, None]
    return {"K": k, "fold": fold or "both", "n_paired_decision_folds": len(paired),
            "n_game_log_clusters": len(clusters),
            "mean_regret_difference_ucb_minus_uniform": float(np.mean([x[1] for x in paired])) if paired else None,
            "cluster_bootstrap_95_regret_ci": ci(regret_diffs),
            "agreement_difference_ucb_minus_uniform": float(np.mean([x[2] for x in paired])) if paired else None,
            "cluster_bootstrap_95_agreement_ci": ci(agree_diffs),
            "bootstrap_reps": reps}


def paired_batch32_vs_uniform64(details: list[dict], fold: str | None,
                                reps: int = 2000) -> dict:
    chosen = [r for r in details if (fold is None or r["fold"] == fold)
              and ((r["policy"] == "ucb_batch8" and r["K"] == 32)
                   or (r["policy"] == "uniform" and r["K"] == 64))]
    by_point = defaultdict(dict)
    for r in chosen:
        by_point[(r["fold"], r["row_idx"])][(r["policy"], r["K"])] = r
    paired = []
    for (_, _), d in by_point.items():
        if set(d) != {("ucb_batch8", 32), ("uniform", 64)}:
            continue
        left, right = d[("ucb_batch8", 32)], d[("uniform", 64)]
        paired.append((left["game_log"],
                       left["heldout_regret"] - right["heldout_regret"],
                       int(left["heldout_agree"]) - int(right["heldout_agree"])))
    clusters = sorted({x[0] for x in paired})
    rng = random.Random(BOOTSTRAP_SEED + 832 + (0 if fold is None else (1 if fold.startswith("first") else 2)))
    boot_regret, boot_agree = [], []
    by_cluster = {g: [x for x in paired if x[0] == g] for g in clusters}
    for _ in range(reps):
        sample = [x for g in [rng.choice(clusters) for _ in clusters] for x in by_cluster[g]]
        if sample:
            boot_regret.append(float(np.mean([x[1] for x in sample])))
            boot_agree.append(float(np.mean([x[2] for x in sample])))
    def ci(xs):
        return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else [None, None]
    return {"comparison": "batch8 K32 minus uniform K64", "fold": fold or "both",
            "n_paired_decision_folds": len(paired), "n_game_log_clusters": len(clusters),
            "mean_regret_difference_hp": float(np.mean([x[1] for x in paired])) if paired else None,
            "cluster_bootstrap_95_regret_ci": ci(boot_regret),
            "agreement_difference": float(np.mean([x[2] for x in paired])) if paired else None,
            "cluster_bootstrap_95_agreement_ci": ci(boot_agree), "bootstrap_reps": reps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--detail-out", type=Path)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--online-cap", type=int, default=DEFAULT_CAP,
                    help="samples per arm in each online/reference split (default: 128)")
    ap.add_argument("--limit", type=int, default=0, help="small smoke subset")
    ap.add_argument("--no-batch8", action="store_true")
    args = ap.parse_args()
    if args.online_cap <= 0:
        raise SystemExit("--online-cap must be positive")
    suffix = "" if args.online_cap == DEFAULT_CAP else f"_cap{args.online_cap}"
    detail_out = args.detail_out or DEFAULT_OUT / f"ucb_simulation_detail{suffix}.jsonl"
    summary_out = args.summary_out or DEFAULT_OUT / f"ucb_simulation_summary{suffix}.json"
    rows = load_rows(args.input, limit=args.limit, required_samples=2 * args.online_cap)
    if not rows:
        raise SystemExit("no multi-candidate rows")
    print(f"[load] decisions={len(rows)} folds=2 per-arm-online-cap={args.online_cap} K={KS} "
          f"c={CS} warm={WARMS}", flush=True)
    details = simulate(rows, include_batch8=not args.no_batch8, online_cap=args.online_cap)
    detail_out.parent.mkdir(parents=True, exist_ok=True)
    with detail_out.open("w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = summarize(details)
    summary["paired_cluster_bootstrap"] = [
        paired_cluster_bootstrap(details, k, fold)
        for k in (16, 32, 64) for fold in (f"first{args.online_cap}", f"last{args.online_cap}", None)]
    summary["batch32_vs_uniform64_bootstrap"] = [
        paired_batch32_vs_uniform64(details, fold)
        for fold in (f"first{args.online_cap}", f"last{args.online_cap}", None)]
    samples = len(rows[0]["leaf_values"][0])
    first_fold, last_fold = f"first{args.online_cap}", f"last{args.online_cap}"
    summary.update({"source_raw": str(args.input), "decision_count": len(rows),
                    "folds": {first_fold: {"online": f"0:{args.online_cap}",
                                            "reference": f"{args.online_cap}:{2 * args.online_cap}"},
                              last_fold: {"online": f"{args.online_cap}:{2 * args.online_cap}",
                                          "reference": f"0:{args.online_cap}"}},
                    "raw_samples_per_arm": samples,
                    "per_arm_online_cap": args.online_cap, "K_values": KS, "c_values_hp": CS,
                    "warm_visits": WARMS, "batch8_method": "pending virtual counts; stale observed means within batch",
                    "tie_break": "first candidate in original menu order",
                    "final_recommendation": "argmax observed mean; UCB index only allocates future samples",
                    "detail_out": str(detail_out)})
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision_count": len(rows), "detail_out": str(detail_out),
                      "summary_out": str(summary_out),
                      "primary": [x for x in summary["groups"]
                                  if x["fold"] == first_fold and x["policy"] in ("uniform", "ucb_batch8")
                                  and (x["policy"] == "uniform" or (x["c_hp"] == 0.2 and x["warm"] == 4))],
                      "paired": summary["paired_cluster_bootstrap"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
