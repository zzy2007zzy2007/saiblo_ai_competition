"""Estimate the sampling noise of the stored stage-2 score (s2 = mean of 64 leaf values).

Recomputes, for a handful of real decisions, the s2 of up to three candidates
(best lightning / HOLD / best build) with several **rollout seeds** (the collection
used 53).  Different seeds = independent sample paths ⇒ the sd across seeds is the
estimator's noise sd.  Seed 53 must reproduce the stored s2 exactly (it does).

Usage:
  python code/test_match/measure_s2_noise.py [--n-dec 12] [--seeds 53,54,55,56,57]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
          ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dump_rollout_tree as d                                          # noqa: E402
from my_ai.az_intent.flat_rollout_greedy import FlatRolloutGreedy      # noqa: E402
from my_ai.fireable_features import FeatureExtractor                        # noqa: E402
from my_ai.az_intent.az_selfplay import load_three_models              # noqa: E402

DATA = ROOT / "training_history" / "collect_v2_s1"
OUT = ROOT / "training_history" / "rollout_softmax_value_20261105"
CFG = d.CFG


def load_all_records():
    recs = []
    for f in sorted(DATA.glob("*.cand.jsonl")):
        seed = int(f.name.replace("az_selfplay_seed", "").replace(".cand.jsonl", ""))
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines()):
            c = json.loads(ln)
            if not c.get("cand") or c.get("s2") is None:
                continue
            recs.append((seed, i, c))
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dec", type=int, default=12)
    ap.add_argument("--seeds", default="53,54,55,56,57")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    rng = np.random.default_rng(args.seed)

    recs = load_all_records()
    # castable-with-lightning decisions
    pool = []
    ents_cache = {}
    for (seed, i, c) in recs:
        pl = int(c["player"])
        if seed not in ents_cache:
            ep = DATA / f"az_selfplay_seed{seed}.ents.jsonl"
            ents_cache[seed] = [json.loads(x) for x in ep.read_text(encoding="utf-8").splitlines()]
        e = ents_cache[seed][i]
        coins = int(e["coins"][pl])
        cd = int(e["weapon_cd"][pl][1])
        if coins >= 90 and cd == 0 and any(21 in [int(t[0]) for t in (b or ())] for b in c["cand"]):
            pool.append((seed, i, c, e))
    pick = [pool[j] for j in rng.choice(len(pool), size=min(args.n_dec, len(pool)), replace=False)]
    print(f"pool(castable+lightning)={len(pool)} picked={len(pick)} seeds={seeds}")

    _, _, value_model = load_three_models(str(ROOT / "checkpoints/posnet_A_k5_m32.pt"))
    value_model.eval()
    searcher = FlatRolloutGreedy(lambda s, p: None, **CFG,
                                 value_model=value_model,
                                 feature_extractor=FeatureExtractor(max_actions=96))

    rows = []
    for (seed, i, c, e) in pick:
        pl = int(c["player"])
        rnd = int(c["round"])
        cand, s2 = c["cand"], np.asarray(c["s2"], float)
        kinds = [[int(t[0]) for t in (b or ())] for b in cand]
        is_l = np.array([21 in k for k in kinds])
        is_h = np.array([len(k) == 0 for k in kinds])
        is_b = np.array([11 in k for k in kinds])
        picks = {}
        if is_l.any():
            picks["best_light"] = int(np.argmax(np.where(is_l, s2, -np.inf)))
        if is_h.any():
            picks["hold"] = int(np.argmax(np.where(is_h, s2, -np.inf)))
        if is_b.any():
            picks["best_build"] = int(np.argmax(np.where(is_b, s2, -np.inf)))
        st = d.replay_state(seed, rnd, pl)
        if int(st.coins[pl]) != int(e["coins"][pl]):
            print(f"  !! replay mismatch seed={seed} r={rnd} p={pl}")
            continue
        for role, idx in picks.items():
            child = d.child_for(st, pl, cand[idx])
            vals = []
            for rs in seeds:
                base = ((rs * 1000003 + (i + 1)) * 100003 + idx * 101)
                rngs = [np.random.default_rng(base + k) for k in range(64)]
                vals.append(searcher._tree_rollout_value(child, pl, rngs))
            vals = np.asarray(vals)
            rows.append(dict(seed=seed, rnd=rnd, player=pl, role=role, idx=idx,
                             stored=float(s2[idx]), vals=vals.tolist(),
                             diff53=float(vals[0] - s2[idx])))
        print(f"  seed{seed} r{rnd} p{pl}: " + ", ".join(
            f"{r['role']}[{r['idx']}] stored {r['stored']:+.4f} seed-sd {np.std(r['vals'], ddof=1):.4f}"
            for r in rows[-len(picks):]), flush=True)

    print("\n=== per-role noise ===")
    for role in ("best_light", "hold", "best_build"):
        rs = [r for r in rows if r["role"] == role]
        if not rs:
            continue
        sds = [float(np.std(r["vals"], ddof=1)) for r in rs]
        print(f"  {role:<11} n={len(rs):3d}  mean sd across seeds = {np.mean(sds):.4f} "
              f"(median {np.median(sds):.4f}, max {np.max(sds):.4f})")
    d53 = [abs(r["diff53"]) for r in rows]
    print(f"  |seed53 recompute - stored| max = {max(d53):.6f} (should be ~0 ⇒ exact)")
    (OUT / "s2_noise.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote {OUT/'s2_noise.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
