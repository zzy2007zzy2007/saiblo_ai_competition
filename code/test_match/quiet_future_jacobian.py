"""Exact grouped Jacobians of legal action probabilities on a saved quiet panel."""
import argparse
import hashlib
import json
from pathlib import Path

import quiet_future_frozen_decisions as panel
from quiet_future_frozen_decisions import np, torch


def spectrum(gram):
    energy = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0)
    total = energy.sum().item()
    return dict(fro=total**0.5, top3=energy[:3].sqrt().tolist(),
                first_share=energy[0].item()/total if total else None)


def measure(policy, x, row):
    names = ("board", "stats")
    inputs, directions = [], []
    valid = x["future_valid"][0]
    for name in names:
        key = "future_" + name
        raw = x[key]
        repeat = raw.clone()
        repeat[0, valid] = x[name][0].to(raw.dtype)
        inputs.append(raw.detach().float().requires_grad_())
        directions.append(repeat.float() - inputs[-1].detach())
        x[key] = inputs[-1]
    ids = [policy.macro_classes.index(c) for c in row["legal"]]
    logits = policy(x)[0, ids].double()
    prob = logits.detach().softmax(-1)
    base = prob.detach().numpy()
    np.testing.assert_allclose(base, np.exp(row["logp"]["full16"]), atol=1e-7)
    jac = [[], []]
    for i, value in enumerate(logits):
        grads = torch.autograd.grad(value, inputs, retain_graph=i+1 < len(logits))
        for k, g in enumerate(grads):
            jac[k].append(g.flatten())
    softmax = prob.diag() - prob.outer(prob)
    metrics = {}
    for k, name in enumerate(names):
        other = np.exp(row["logp"]["repeat_" + name])
        count = int(valid.sum()) * inputs[k][0, 0].numel()
        centered = torch.stack(jac[k]).double()
        centered -= centered.mean(0, keepdim=True)
        # Softmax annihilates the common logit shift. Use its exact local
        # derivative to reuse the same backward passes for both spectra.
        jp = softmax @ centered
        metrics[name] = spectrum(jp @ jp.T)
        metrics[name].update(centered_logits=spectrum(centered @ centered.T),
                             per_input=metrics[name]["fro"] / np.sqrt(count),
                             linear_tv=0.5*(jp @ directions[k].flatten().double()).abs().sum().item(),
                             actual_tv=np.abs(other - base).sum()/2)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = json.loads(args.reference.read_text(encoding="utf8"))
    ck = data["models"]["full16"]
    assert hashlib.sha256(Path(ck["file"]).read_bytes()).hexdigest() == ck["sha256"]
    policy = panel.load_policy_from_ckpt(ck["file"])[0].eval().requires_grad_(False)
    feat = panel.default_feat()
    rows = []
    for row, (seed, seat, rnd, _, state) in zip(data["rows"], panel.frozen_roots(), strict=True):
        assert (seed, seat, rnd) == (row["seed"], row["seat"], row["round"])
        obs = feat.encode_observation(state, seat, np.zeros(96))
        x = panel.actor_observation(policy, state, seat, feat,
                                    *[np.asarray(obs[k], dtype=np.float32) for k in ("board", "stats")])
        rows.append(dict(seed=seed, seat=seat, round=rnd, legal=len(row["legal"]), **measure(policy, x, row)))
    summary = {}
    for name in ("board", "stats"):
        summary[name] = {key: float(np.mean([r[name][key] for r in rows]))
                         for key in ("fro", "per_input", "linear_tv", "actual_tv")}
        groups = {}
        for label, subset in [("two", [r for r in rows if r["legal"] == 2]),
                              ("three_plus", [r for r in rows if r["legal"] >= 3])]:
            group = groups[label] = {"n": len(subset)}
            for kind in ("prob", "centered_logits"):
                items = [r[name] if kind == "prob" else r[name][kind] for r in subset]
                shares = [a["first_share"] for a in items if a["first_share"] is not None]
                group[kind] = dict(mean_top=[float(np.mean(values))
                                             for values in zip(*(a["top3"] for a in items))],
                                   mean_first_share=float(np.mean(shares)) if shares else None,
                                   active=len(shares))
        summary[name]["spectra"] = groups
    args.output.write_text(json.dumps(dict(model=ck, summary=summary, rows=rows), allow_nan=False),
                           encoding="utf8")
    print(len(rows), summary)


if __name__ == "__main__":
    main()
