"""Exact grouped Jacobians of legal action probabilities on a saved quiet panel."""
import argparse
import hashlib
import json
from pathlib import Path

import quiet_future_frozen_decisions as panel
from quiet_future_frozen_decisions import np, torch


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
    prob = policy(x)[0, ids].double().softmax(-1)
    base = prob.detach().numpy()
    np.testing.assert_allclose(base, np.exp(row["logp"]["full16"]), atol=1e-7)
    square = np.zeros(2)
    linear = np.zeros(2)
    for i, value in enumerate(prob):
        grads = torch.autograd.grad(value, inputs, retain_graph=i+1 < len(prob))
        for k, g in enumerate(grads):
            square[k] += g.square().sum().item()
            linear[k] += 0.5 * abs((g * directions[k]).sum().item())
    metrics = {}
    for k, name in enumerate(names):
        other = np.exp(row["logp"]["repeat_" + name])
        count = int(valid.sum()) * inputs[k][0, 0].numel()
        metrics[name] = dict(fro=np.sqrt(square[k]), per_input=np.sqrt(square[k] / count),
                             linear_tv=linear[k], actual_tv=np.abs(other - base).sum()/2)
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
        rows.append(dict(seed=seed, seat=seat, round=rnd, **measure(policy, x, row)))
    summary = {}
    for name in ("board", "stats"):
        summary[name] = {key: float(np.mean([r[name][key] for r in rows])) for key in rows[0][name]}
    args.output.write_text(json.dumps(dict(model=ck, summary=summary, rows=rows), allow_nan=False),
                           encoding="utf8")
    print(len(rows), summary)


if __name__ == "__main__":
    main()
