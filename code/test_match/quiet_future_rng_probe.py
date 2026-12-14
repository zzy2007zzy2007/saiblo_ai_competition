"""Reroll only the cloned quiet trajectory on an audited frozen PPO decision panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

# This configures single-thread CPU inference before NumPy and torch are imported.
import quiet_future_frozen_decisions as panel
import numpy as np
import torch

from match_via_sdk import state_to_text
from probe_rng_reseed import bootstrap_rng, derive_rng_state, state_digest


def score(model, inputs, mask):
    logits = model(inputs).reshape(-1).double()
    logp = panel.masked_log_softmax(logits, mask)[mask].numpy()
    if not np.isfinite(logp).all():
        raise ValueError("non-finite legal probabilities")
    return logp


def checked_roots(model, feat, refs):
    for ref, (seed, seat, rnd, phase, state) in zip(refs, panel.frozen_roots(), strict=True):
        key = (seed, seat, rnd, phase, panel.state_fingerprint(state)[0])
        if key != tuple(ref[k] for k in ("seed", "seat", "round", "phase", "root")):
            raise ValueError(f"replay root mismatch {key}")
        legal = panel.available_classes(state, seat, macro=model.macro_classes)
        if [c for _, c in legal] != ref["legal"]:
            raise ValueError(f"legal mask mismatch {key}")
        mask = torch.zeros(len(model.macro_classes), dtype=torch.bool)
        mask[[i for i, _ in legal]] = True
        obs = feat.encode_observation(state, seat, np.zeros(96))
        board, stats = (np.asarray(obs[k], dtype=np.float32) for k in ("board", "stats"))
        yield ref, state, mask, board, stats


def reroll(model, feat, root, k):
    ref, state, mask, board, stats = root
    seat = ref["seat"]
    dp = f"{ref['seed']}|{seat}|{ref['round']}"
    before = state_digest(state)
    text = state_to_text(state)
    real = np.asarray(ref["logp"]["full16"])
    p = np.exp(real)
    best = int(real.argmax())
    rngs = {state._g.get_rng_state()}
    samples = []
    for j in range(k):
        stream = derive_rng_state(dp, j)
        if stream in rngs:
            raise ValueError(f"duplicate stream at {dp}")
        rngs.add(stream)
        alt = state.clone()
        alt._g.set_rng_state(stream)
        if alt._g.get_rng_state() != stream or state_to_text(alt) != text:
            raise ValueError(f"invalid clone at {dp}")
        # Use the original board, stats and legal mask. The clone supplies only
        # the 16 future frames, with its own terminal padding and validity bits.
        inputs = panel.actor_observation(model, alt, seat, feat, board, stats)
        alt_logp = score(model, inputs, mask)
        q = np.exp(alt_logp)
        samples.append({"rng": stream, "frames": int(inputs["future_valid"].sum()),
                        "top": ref["legal"][int(alt_logp.argmax())], "logp": alt_logp.tolist(),
                        "tv": float(np.abs(q-p).sum()/2), "kl_alt_real": float(q @ (alt_logp-real)),
                        "kl_real_alt": float(p @ (real-alt_logp)), "abs_top_dp": abs(q[best]-p[best])})
    if state_digest(state) != before or panel.state_fingerprint(state)[0] != ref["root"]:
        raise ValueError(f"root mutation at {dp}")
    return {**{name: ref[name] for name in ("seed", "seat", "round", "phase", "root", "legal", "frames")},
            "top": ref["top"]["full16"], "logp": real.tolist(), "samples": samples}


def summarize(rows, same_frames=None):
    pairs = [(r, s) for r in rows for s in r["samples"]
             if same_frames is None or (r["frames"] == s["frames"]) == same_frames]
    changed = [(r, s) for r, s in pairs if r["top"] != s["top"]]
    result = {"roots": len({(r["root"], r["seat"]) for r, _ in pairs}), "pairs": len(pairs),
              "changed": len(changed), "roots_changed": len({(r["root"], r["seat"]) for r, _ in changed}),
              "real_to_alt": dict(Counter(f"{r['top']}->{s['top']}" for r, s in changed))}
    if pairs:
        result["disagreement"] = len(changed)/len(pairs)
        for key in ("kl_alt_real", "kl_real_alt", "tv", "abs_top_dp"):
            x = [s[key] for _, s in pairs]
            result[key] = {"mean": np.mean(x), "p95": np.quantile(x, .95), "max": max(x)}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    if args.k < 1 or args.out.resolve() == args.reference.resolve():
        parser.error("need positive K and distinct input and output files")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    engine = bootstrap_rng(False)
    if not engine["has_set_rng_state"] or not engine["has_get_rng_state"]:
        raise RuntimeError("missing RNG variant")
    data = args.reference.read_bytes()
    ref = json.loads(data)
    spec = ref["models"]["full16"]
    path = Path(spec["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("checkpoint hash mismatch")
    model = panel.load_policy_from_ckpt(str(path))[0]
    if not model.quiet_future or len(ref["rows"]) != 768:
        raise ValueError("expected full16 model and complete 768-root panel")
    feat = panel.default_feat()
    # Reject drift in the RNG-enabled engine before applying any intervention.
    for row, state, mask, board, stats in checked_roots(model, feat, ref["rows"]):
        inputs = panel.actor_observation(model, state, row["seat"], feat, board, stats)
        logp = score(model, inputs, mask)
        if (not np.array_equal(logp, row["logp"]["full16"]) or
                row["frames"] != int(inputs["future_valid"].sum()) or
                row["top"]["full16"] != row["legal"][int(logp.argmax())]):
            raise ValueError(f"true-stream mismatch at {row['root']}")
    print("Validated 768 true-stream roots, legal masks, frame counts and exact legal logp.")
    rows = []
    for root in checked_roots(model, feat, ref["rows"]):
        rows.append(reroll(model, feat, root, args.k))
        if len(rows) % 96 == 0:
            print(f"{len(rows)}/768 roots complete")
    summary = {"all": summarize(rows), "same_frames": summarize(rows, True),
               "different_frames": summarize(rows, False)}
    for field in ("seat", "phase", "seed"):
        for value in sorted({row[field] for row in rows}):
            summary[f"{field}_{value}"] = summarize([row for row in rows if row[field] == value])
    report = {"model": spec, "engine": engine, "k": args.k, "reference": str(args.reference),
              "reference_sha256": hashlib.sha256(data).hexdigest(), "summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
