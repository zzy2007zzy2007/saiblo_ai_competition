"""Compare independent searches and a frozen position model on the same roots."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from repeat_q_teacher import DATA, CACHE, MODEL
from my_ai.az_intent.train_adaptive_position_distill import (
    load_rows, manifest, batches, logits_for,
)
from my_ai.az_intent.ppo_position_future import load_position_checkpoint
from my_ai.az_intent.distill_future_cache import FutureCache


def compare(pred, target):
    rank = np.argsort(-pred, axis=1, kind="stable")
    best = target.max(1)
    out = {}
    for k in (1, 8, 24):
        loss = best - np.take_along_axis(target, rank[:, :k], axis=1).max(1)
        out[f"hit{k}"] = (loss == 0).astype(float)
        out[f"regret{k}"] = loss
        out[f"within0.1_{k}"] = loss <= .1
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(2)
    _, files = manifest(DATA, (), (9, 10, 11))
    net = load_position_checkpoint(MODEL, device=args.device).eval()
    rows = load_rows(files, q_temperature=0.25)
    cache = FutureCache(CACHE, files)
    ix = np.flatnonzero(rows["cls"] == 17)
    pred, fresh, games, checks, quiet, random_only = [], [], [], [], [], []
    for i, path in enumerate(files):
        with np.load(path) as src, np.load(args.repeat / path.name) as z:
            ids = np.flatnonzero(src["cls"] == 17)
            np.testing.assert_array_equal(ids, z["ids"])
            ops, offsets, values = src["candidate_ops"], src["offsets"], src["quiet"]
            visits, means = src["random_visits"], src["q"].astype(float)
            for j in ids:
                lo, hi = offsets[j:j+2]
                xy = ops[lo:hi, 1:3].astype(int)
                row = np.full(361, -np.inf, dtype=np.float32)
                row[xy[:, 0]*19 + xy[:, 1]] = values[lo:hi]
                quiet.append(row)
                # Original adaptive allocation still depends on quiet.
                n = visits[lo:hi].astype(float)
                assert n.min() > 0
                r = row.copy()
                r[xy[:, 0]*19 + xy[:, 1]] = ((n+1)*means[lo:hi] - values[lo:hi])/n
                random_only.append(r)
            fresh.append(z["q"])
            checks.extend(z["errors"])
            games.extend([i]*len(ids))
    for start in range(0, len(ix), 128):
        b, c, mask, _, future = batches(rows, ix[start:start+128], args.device, "q", cache)
        pred.append(logits_for(net, b, c, mask, future).cpu().numpy())
    netq, q1, q2 = np.concatenate(pred), rows["q"][ix], np.concatenate(fresh)
    np.testing.assert_array_equal(np.isfinite(q1), np.isfinite(q2))
    np.testing.assert_array_equal(np.isfinite(q1), np.isfinite(quiet))
    assert np.isfinite(q1).sum(1).min() >= 24 and len(games) == len(ix)
    res = dict(n=len(ix), games=len(files), controls=len(checks), max_error=max(checks),
               tied_best=float(((q1 == q1.max(1, keepdims=True)).sum(1)>1).mean()))
    games = np.asarray(games)
    counts = np.bincount(games, minlength=len(files))
    boot = np.random.default_rng(20261214).multinomial(len(files), np.ones(len(files))/len(files), 10000)

    def interval(x):
        means = (boot @ np.bincount(games, weights=x, minlength=len(files))) / (boot @ counts)
        return np.quantile(means, [.025, .975]).tolist()

    a, b = compare(q1, q2), compare(q2, q1)
    m1, m2 = compare(netq, q1), compare(netq, q2)
    random_q = np.asarray(random_only)
    for label, data in (("orig_to_repeat", a), ("repeat_to_orig", b), ("net_orig", m1),
                        ("quiet_orig", compare(np.asarray(quiet), q1)),
                        ("quiet_random_only", compare(np.asarray(quiet), random_q)),
                        ("net_random_only", compare(netq, random_q)),
                        ("net_repeat", m2), ("quiet_repeat", compare(np.asarray(quiet), q2)),
                        ("net_two_search_mean", compare(netq, (q1+q2)/2))):
        res[label] = {key: float(val.mean()) for key, val in data.items()}
        res[label]["ci24"] = interval(data["hit24"])
    res["ci_repeat_minus_net24"] = interval(a["hit24"]-m2["hit24"])
    res["net_hits_both24"] = float((m1["hit24"] * m2["hit24"]).mean())
    res["net_misses_both24"] = float(((1-m1["hit24"]) * (1-m2["hit24"])).mean())
    res["by_agreement"] = {}
    for same in (True, False):
        subset = (a["hit1"] == float(same))
        if subset.any():
            res["by_agreement"][str(same)] = dict(n=int(subset.sum()),
                net_recall24=float(m2["hit24"][subset].mean()),
                mean_repeat_gap=float(a["regret1"][subset].mean()))
    print(json.dumps(res, indent=2))
    (args.repeat/"metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
