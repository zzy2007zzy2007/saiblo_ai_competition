"""PPO on fixed search traces, with one softmax over the retained root arms."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import zlib

import numpy as np
import torch


OBS = 28 * 19 * 19 + 42
ALIGNMENT_TOL = 1e-4


def pack(trace, q, choice, logp, seat):
    """Own a compact copy of one decision. Drop all references to its search tree."""
    q = np.array(q, dtype=np.float64, copy=True)
    p, n = len(trace["board"]), len(trace["leaf_board"])
    if (q.ndim != 1 or not 0 <= choice < len(q) or seat not in (0, 1)
            or not np.isfinite(q).all() or not math.isfinite(logp)):
        raise ValueError("Invalid root action, Q or logp")
    # One allocation per trace for FP32 metadata. Columns 0/1 hold exact small
    # integers, shifted to global indices only while assembling a microbatch.
    meta = np.empty((n, 37), dtype=np.float32)
    for i, key in enumerate(("parent", "arm", "weight", "base", "terminal")):
        meta[:, i] = trace[key]
    meta[:, 5:] = trace["aux"]
    parent, arm, weight = meta[:, :3].T
    if (not np.isfinite(meta).all() or (weight <= 0).any()
            or (parent < 0).any() or (parent >= p).any() or (parent != parent.astype(int)).any()
            or (arm < 0).any() or (arm >= len(q)).any() or (arm != arm.astype(int)).any()
            or not np.bincount(arm.astype(int), minlength=len(q)).all()):
        raise ValueError("Invalid trace indices, missing arm, or invalid scores")
    obs = np.empty((p+n, OBS), dtype=np.float16)
    for part, key in ((obs[:p], ""), (obs[p:], "leaf_")):
        part[:, :-42] = trace[key+"board"].reshape(len(part), -1)
        part[:, -42:] = trace[key+"stats"]
    return dict(blob=zlib.compress(memoryview(obs), level=1), meta=meta,
                n=n, p=p, q=q, choice=int(choice), logp=float(logp), seat=int(seat))


def _micros(rows, ids, budget):
    """Keep each root and all its contributors together."""
    batch, count = [], 0
    for i in ids:
        row = rows[i]
        if batch and count + row["n"] > budget:
            yield batch
            batch, count = [], 0
        batch.append(row)
        count += row["n"]
    if batch:
        yield batch


def _decode(batch):
    parents = sum(r["p"] for r in batch)
    leaves = sum(r["n"] for r in batch)
    width = max(len(r["q"]) for r in batch)
    obs = np.empty((parents+leaves, OBS), dtype=np.float16)
    meta = np.empty((leaves, 37), dtype=np.float32)
    roots = np.zeros((len(batch), width+4), dtype=np.float64)
    ip = il = 0
    for i, row in enumerate(batch):
        p, n = row["p"], row["n"]
        buf = np.frombuffer(zlib.decompress(row["blob"]), np.float16).reshape(p+n, OBS)
        obs[ip:ip+p] = buf[:p]
        obs[parents+il:parents+il+n] = buf[p:]
        local = meta[il:il+n]
        local[:] = row["meta"]
        local[:, 0] += ip
        local[:, 1] += i * width
        roots[i, :4] = row["choice"], row["logp"], row["normalized"], len(row["q"])
        roots[i, 4:4+len(row["q"])] = row["q"]
        il += n
        ip += p
    return obs, meta, roots, parents


def _prepared(batches, pool):
    if pool is None:
        yield from map(_decode, batches)
        return
    previous = None
    for batch in batches:
        current = pool.submit(_decode, batch)
        if previous is not None:
            yield previous.result()
        previous = current
    if previous is not None:
        yield previous.result()


def weighted_q(scores, indices, weights, size):
    """Fixed counts include the root prior. Unused padding slots receive zero."""
    w = weights.double()
    sums = w.new_zeros(size).scatter_add_(0, indices, scores.double() * w)
    counts = w.new_zeros(size).scatter_add_(0, indices, w)
    return sums / counts.masked_fill(counts == 0, 1.)


def correction_mse(correction, meta, root_count, width):
    """Each retained nonterminal source counts once within its decision."""
    decision = meta[:, 1].long() // width
    return weighted_q(correction.square(), decision, meta[:, 4] == 0, root_count)


def _forward(net, prepared, device, tau, *, regularize=False):
    obs, meta, roots, p = prepared
    x = torch.from_numpy(obs).to(device).float()
    board, stats = x[:, :-42].reshape(-1, 28, 19, 19), x[:, -42:]
    m = torch.from_numpy(meta).to(device)
    correction = net(board[:p], stats[:p], board[p:], stats[p:], m[:, 5:],
                     m[:, 0].long(), m[:, 4].bool())
    root = torch.from_numpy(roots).to(device)
    chosen, old, adv, count = root[:, :4].T
    original = root[:, 4:]
    q = weighted_q(m[:, 3] + correction, m[:, 1].long(), m[:, 2],
                   original.numel()).view_as(original)
    pad = torch.arange(q.size(1), device=device)[None, :] >= count[:, None]
    lp = (q / tau).masked_fill(pad, -torch.inf).log_softmax(dim=1)
    entropy = -(lp.exp() * lp.masked_fill(pad, 0.)).sum(dim=1)
    selected = lp.gather(1, chosen.long()[:, None]).squeeze(1)
    result = selected, entropy, old, adv, q, original, correction
    if regularize:
        return (*result, correction_mse(correction, m, *q.shape))
    return result


def update(net, optimizer, rows, args, iteration):
    """Check every old Q and sampled probability before the first gradient step."""
    if not rows or min(args.tau, args.leaf_budget, args.minibatch, args.epochs) <= 0:
        raise ValueError("Need active decisions and positive PPO budgets and temperature")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [r.copy() for r in rows]
    stats = {}
    for seat in (0, 1):
        group = [r for r in rows if r["seat"] == seat]
        a = np.array([r["adv"] for r in group], dtype=np.float64)
        if not len(a) or not np.isfinite(a).all():
            raise ValueError(f"No usable advantages for seat {seat}")
        mean, std = float(a.mean()), float(a.std())
        stats[f"adv{seat}_mean"] = mean
        stats[f"adv{seat}_std"] = std
        for row, value in zip(group, (a-mean)/max(std, 1e-8)):
            row["normalized"] = value

    context = ThreadPoolExecutor(max_workers=1) if getattr(args, "prefetch", False) else nullcontext()
    with context as pool:
        def batches(ids):
            return _prepared(_micros(rows, ids, args.leaf_budget), pool)

        net.eval()
        errors = []
        count = sum(r["n"] for r in rows)
        corr = torch.zeros(2, device=args.device, dtype=torch.float64)
        with torch.no_grad():
            for batch in batches(range(len(rows))):
                lp, _, old, _, q, ref, f = _forward(net, batch, args.device, args.tau)
                errors.append(torch.stack(((q-ref).abs().amax(1), (lp-old).abs()), dim=1))
                corr += torch.stack((f.abs().sum(), (f.abs() > 2.95).sum()))
        err = torch.cat(errors).cpu().numpy()
        qmax, lmax = map(float, err.max(axis=0))
        if not np.isfinite(err).all() or max(qmax, lmax) > ALIGNMENT_TOL:
            raise RuntimeError(f"Pre-update mismatch: max Q error {qmax}, max logp error {lmax}")
        stats.update(q_max_error=qmax, ratio_epoch0_logerr=lmax,
                     q_error_p99=float(np.percentile(err[:, 0], 99)),
                     logp_error_p99=float(np.percentile(err[:, 1], 99)),
                     mean_abs_correction=float(corr[0])/count, saturated_frac=float(corr[1])/count)

        net.train()
        rng = np.random.default_rng([args.seed, iteration])
        totals = torch.zeros(5, device=args.device, dtype=torch.float64)
        norms = []
        coefficient = getattr(args, "correction_l2", 0.)
        mse_sum = totals.new_zeros(())
        for _ in range(args.epochs):
            order = rng.permutation(len(rows))
            for j in range(0, len(rows), args.minibatch):
                ids = order[j:j+args.minibatch]
                optimizer.zero_grad(set_to_none=True)
                for batch in batches(ids):
                    lp, entropy, old, adv, *extra = _forward(
                        net, batch, args.device, args.tau, regularize=bool(coefficient))
                    diff = lp-old
                    ratio = diff.exp()
                    bounded = ratio.clamp(1-args.clip, 1+args.clip)
                    loss = -torch.minimum(ratio * adv, bounded * adv)
                    objective = loss - args.ent * entropy
                    if coefficient:
                        mse = extra[-1]
                        objective = objective + coefficient * mse
                        mse_sum += mse.detach().sum()
                    (objective.sum()/len(ids)).backward()
                    with torch.no_grad():
                        totals += torch.stack((loss.sum(), entropy.sum(), (ratio-1-diff).sum(),
                                               ((ratio-1).abs() > args.clip).sum(), -lp.sum()))
                norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
                optimizer.step()
    means = (totals/(args.epochs*len(rows))).tolist()
    stats.update(zip(("loss_pi", "entropy", "approx_kl", "clip_frac", "sample_nll"), means))
    stats["grad_norm"] = float(torch.stack(norms).mean())
    stats["weight_decay"] = optimizer.param_groups[0].get("weight_decay", 0.)
    stats["correction_l2"] = coefficient
    stats["loss_correction_l2"] = coefficient * float(mse_sum) / (args.epochs * len(rows))
    return stats
