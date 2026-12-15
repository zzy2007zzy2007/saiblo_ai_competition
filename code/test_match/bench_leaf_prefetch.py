"""Time CPU unpack, transfer and full PPO updates on a real self-play game."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from my_ai.az_intent import ppo_leaf_train as t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--seed", type=int, default=20262750)
    a = p.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ck["config"], device="cuda")
    t.init_worker()
    _, rows = t.gather((0, a.seed, args, {k:v.numpy() for k,v in ck["model_state"].items()}))
    batches = list(t.micros(rows, np.arange(len(rows)), args.leaf_budget))
    print("roots, leaves, microbatches", len(rows), sum(r["n"] for r in rows), len(batches))

    def setup():
        net = t.LeafScorer().cuda()
        net.load_state_dict(ck["model_state"])
        opt = torch.optim.Adam(net.parameters())
        opt.load_state_dict(deepcopy(ck["optimizer"]))
        return net, opt

    def stamp():
        torch.cuda.synchronize()
        return perf_counter()

    def run(prefetch):
        net, opt = setup()
        args.prefetch = prefetch
        copy = [r.copy() for r in rows]
        start = stamp()
        stats = t.update(net, opt, copy, args, ck["iter"])
        print("full update", prefetch, stamp()-start, stats["approx_kl"])
        return torch.cat([p.detach().cpu().flatten() for p in net.parameters()])

    run(False)
    net, opt = setup()
    times = np.zeros(4)
    for batch in batches:
        tick = [stamp()]
        prep = t.unpack_boards(batch)
        tick.append(stamp())
        data = t.tensors(batch, "cuda", prep)
        tick.append(stamp())
        logp, hc, hp, *_ = t.forward(net, data, args)
        tick.append(stamp())
        (-logp.sum()-.001*(hc+hp).sum()).backward()
        tick.append(stamp())
        times += np.diff(tick)
    print("one pass seconds: CPU unpack, transfer+meta, forward, backward", times)
    ref = run(False)
    for flag in (True,True,False,True,False):
        new = run(flag)
        print("max weight error", float((ref-new).abs().max()))
        torch.testing.assert_close(new, ref, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    main()
