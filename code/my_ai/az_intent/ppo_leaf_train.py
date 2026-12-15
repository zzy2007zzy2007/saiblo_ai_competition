"""PPO on the joint distribution over class and concrete quiet leaves."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / 'Ant-Game', ROOT / 'code', ROOT / 'code/cpp_engine'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent import live_progress
from my_ai.az_intent.ppo_leaf_model import LeafScorer, joint_logp

ACTOR = ROOT / 'checkpoints/ppo_e3_s1hp_mlp_iter0150.pt'
CRITIC = ROOT / 'checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt'
WORKER = {}
FORMAT = 'ppo_leaf/1'
OBS = 28*19*19 + 42


def init_worker():
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_train import load_ckpt
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.critic_leaf import load_critic_leaf
    actor, _ = load_ckpt(str(ACTOR), device='cpu')
    critic = load_critic_leaf(ckpt=str(CRITIC), feature_extractor=default_feat(),
                              gamma=0.99, hp_scale=1., batch_size=64)
    WORKER.update(actor=actor.eval().requires_grad_(False), critic=critic)


def pack(row, advantage):
    m = row['menu']
    n = len(m['cls'])
    data = np.empty((1+n, OBS), dtype=np.float16)
    data[0, :-42] = row['board'].reshape(-1)
    data[0, -42:] = row['stats'].reshape(-1)
    data[1:, :-42] = m['leaf_board'].reshape(n, -1)
    data[1:, -42:] = m['leaf_stats']
    return dict(blob=zlib.compress(memoryview(data), level=1), n=n, adv=advantage,
                seat=int(row['seat']), logp=float(row['logp']), choice=int(row['choice']),
                **{k: m[k] for k in ('base','aux','terminal','cls')})


def reverse_returns(rows, gamma):
    """One discount per same-seat decision, including forced turns."""
    returns = [0., 0.]
    for row in reversed(rows):
        seat = int(row['seat'])
        returns[seat] = float(row['reward']) + gamma * returns[seat]
        yield row, returns[seat]


def gather(job):
    from my_ai.az_intent.ppo_leaf_collect import collect_game
    idx, seed, args, weights = job
    net = LeafScorer(root_only=args.root_only)
    net.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()})
    seat = 0 if args.self_play else idx % 2
    t0 = time.perf_counter()
    rows, summary = collect_game(net.eval(), WORKER['actor'], WORKER['critic'], seed, seat,
                                 max_rounds=args.max_rounds, self_play=args.self_play, tau_class=args.tau_class,
                                 tau_pos=args.tau_pos, action_seed=seed + 100000000)
    t1 = time.perf_counter()
    active, combos, actions = [], Counter(), Counter()
    timing = Counter(summary.get('timing', {}))
    nforced = fallback = 0
    seat_counts = [0, 0]
    rewards = [0., 0.]
    for r, g in reverse_returns(rows, args.gamma):
        seat_counts[r['seat']] += 1
        rewards[r['seat']] += r['reward']
        m = r['menu']
        timing.update(m['timing'])
        fallback += int(m['fallback'])
        labels = list(dict.fromkeys(map(int, m['cls'])))
        combos[','.join(map(str,labels))] += 1
        actions[int(m['cls'][r['choice']])] += 1
        if len(m['cls']) == 1 or np.all(m['terminal']):
            nforced += 1
            continue
        active.append(pack(r, g - float(r['value'])))
        active[-1]['game'] = idx
    if args.self_play and (min(seat_counts) == 0 or rewards != [summary['hp_diff'], -summary['hp_diff']]):
        raise RuntimeError(f"invalid self-play trajectory {seed=} {seat_counts=} {rewards=}")
    meta = dict(game=idx, seed=seed, seat=seat, win=float(summary['win']),
                seat_counts=seat_counts, seat_rewards=rewards,
                hp_diff=float(summary['hp_diff']), decisions=len(rows), forced=nforced,
                fallback=fallback, combos=dict(combos), actions=dict(actions),
                winner=summary.get('winner'), terminal=summary['terminal'],
                timing=dict(timing), collect_s=t1-t0, pack_s=time.perf_counter()-t1)
    return meta, active[::-1]


def micros(rows, ids, budget):
    start = count = 0
    for j, i in enumerate(ids):
        n = rows[i]['n']
        if count and count+n > budget:
            yield [rows[k] for k in ids[start:j]]
            count, start = 0, j
        count += n
    if count:
        yield [rows[k] for k in ids[start:]]


def unpack_boards(rows):
    counts = np.array([r['n'] for r in rows], dtype=np.int64)
    n = int(counts.sum())
    obs = np.empty((len(rows)+n, OBS), dtype=np.float16)
    at = len(rows)
    for j, r in enumerate(rows):
        a = np.frombuffer(zlib.decompress(r['blob']), dtype=np.float16).reshape(-1, OBS)
        obs[j] = a[0]
        obs[at:at+r['n']] = a[1:]
        at += r['n']
    return counts, obs


def prepared_batches(batches, pool=None):
    """Keep at most two future CPU batches in flight, preserving shuffle order."""
    if pool is None:
        for batch in batches:
            yield batch, None
        return
    pending = []
    for batch in batches:
        pending.append((batch, pool.submit(unpack_boards, batch)))
        if len(pending) == 2:
            current, future = pending.pop(0)
            yield current, future.result()
    for current, future in pending:
        yield current, future.result()


def tensors(rows, device, prepared=None):
    counts, obs = unpack_boards(rows) if prepared is None else prepared
    x = torch.from_numpy(obs).to(device).float()
    def cat(k):
        return torch.from_numpy(np.concatenate([r[k] for r in rows])).to(device)
    root, leaf = x[:len(rows)], x[len(rows):]
    ri = torch.from_numpy(np.repeat(np.arange(len(rows)), counts)).to(device)
    chosen = torch.from_numpy(np.cumsum(counts)-counts+np.array([r['choice'] for r in rows])).to(device)
    old, adv = torch.tensor([[r['logp'], r['adv']] for r in rows],
                            dtype=torch.float32, device=device).unbind(1)
    inputs = (root[:,:-42].reshape(-1,28,19,19), root[:,-42:],
              leaf[:,:-42].reshape(-1,28,19,19), leaf[:,-42:],
              cat('aux').float(), ri, cat('terminal').bool())
    return inputs, cat('base').float(), cat('cls').long(), chosen, old, adv


def forward(net, data, args):
    inputs, base, cls, chosen, old, adv = data
    correction = net(*inputs)
    scores = base + correction
    joint, lc, lp, hc, hp = joint_logp(scores, cls, inputs[-2], len(chosen),
                                       args.tau_class, args.tau_pos)
    return joint[chosen], hc, hp, correction, scores, lc[chosen], lp[chosen]


def position_centers(rows):
    """Estimate baselines only on other games with a real position choice."""
    groups = {}
    for row in rows:
        row['pos_center'] = 0.
        cls = int(row['cls'][row['choice']])
        if np.count_nonzero(row['cls'] == cls) > 1:
            groups.setdefault((row['seat'], cls), []).append(row)
    report = {}
    for (seat, cls), group in groups.items():
        adv = np.asarray([r['adv'] for r in group], dtype=np.float64)
        games = np.asarray([r['game'] for r in group], dtype=np.int64)
        n = np.bincount(games)
        sums = np.bincount(games, weights=adv)
        other = len(group) - n[games]
        center = np.where(other > 0, (adv.sum() - sums[games]) / (other + 32.), 0.)
        for row, b in zip(group, center):
            row['pos_center'] = float(b)
        report[f'{seat}/{cls}'] = dict(n=len(group), games=int((n>0).sum()),
            mean=float(adv.mean()), baseline=float(center.mean()),
            ms_before=float(np.mean(adv**2)), ms_after=float(np.mean((adv-center)**2)))
    return report


def policy_loss(ratio, adv, pos_logp, center, clip):
    """Keep the original joint PPO gate. Modify only the position score gradient."""
    bounded = ratio.clamp(1-clip, 1+clip)
    loss = -torch.minimum(ratio*adv, bounded*adv)
    if center is None:
        return loss
    with torch.no_grad():
        active = torch.where(adv >= 0, ratio <= 1+clip, ratio >= 1-clip)
        correction = torch.where(active, ratio*center, 0.)
    return loss + correction * (pos_logp - pos_logp.detach())


def update(net, optimizer, rows, args, iteration):
    if getattr(args, 'prefetch', False):
        with ThreadPoolExecutor(max_workers=1) as pool:
            return _update(net, optimizer, rows, args, iteration, pool)
    return _update(net, optimizer, rows, args, iteration, None)


def _update(net, optimizer, rows, args, iteration, pool):
    if not rows:
        raise RuntimeError('no trainable decisions')
    stats = {}
    for seat in [0, 1]:
        group = [r for r in rows if r['seat'] == seat]
        if not group:
            raise RuntimeError(f'no active decisions for seat {seat}')
        adv = np.array([r['adv'] for r in group])
        stats[f'adv{seat}_mean'] = float(adv.mean())
        stats[f'adv{seat}_std'] = float(adv.std())
        for r,v in zip(group, (adv-adv.mean())/max(adv.std(),1e-8)):
            r['adv'] = float(v)
    centered = getattr(args, 'position_center', False)
    if centered:
        stats['position_center'] = position_centers(rows)
    err = 0.
    changed = flipped = sampled_second = n_two = 0
    changes = Counter()
    within_loss = 0.
    class_gaps = []
    abs_corr = saturated = n_leaves = 0
    net.eval()
    with torch.no_grad():
        for batch, prepared in prepared_batches(micros(rows, np.arange(len(rows)), args.leaf_budget), pool):
            data = tensors(batch, args.device, prepared)
            logp, hc, hp, f, scores, lc, lp = forward(net, data, args)
            err = max(err, (logp-data[-2]).abs().max().item())
            if not torch.isfinite(logp).all() or not torch.isfinite(scores).all():
                raise FloatingPointError('nonfinite scores or logp')
            abs_corr += float(f.abs().sum())
            saturated += int((f.abs()>2.95).sum())
            n_leaves += len(f)
            vals = scores.cpu().numpy()
            j = 0
            for r in batch:
                s, c = vals[j:j+r['n']], r['cls']
                j += r['n']
                ib, im = int(r['base'].argmax()), int(s.argmax())
                changed += int(ib != im)
                flipped += int(c[im] != c[ib])
                if c[im] != c[ib]:
                    changes[f'{c[ib]}->{c[im]}'] += 1
                pick = r['choice']
                within_loss += float(s[c==c[pick]].max()-s[pick])
                if np.any(c != c[0]):
                    n_two += 1
                    sampled_second += int(c[r['choice']] != c[0])
                    class_gaps.append(abs(s[c==c[0]].max()-s[c!=c[0]].max()))
    if err > .01:
        raise RuntimeError(f'pre-update joint logp mismatch {err}')
    stats.update(ratio_epoch0_logerr=err, mean_abs_correction=abs_corr/n_leaves,
                 saturated_frac=saturated/n_leaves, greedy_action_change=changed/len(rows),
                 greedy_class_change=flipped/len(rows), two_class=n_two,
                 second_class_rate=sampled_second/max(1,n_two), class_changes=dict(changes),
                 sampled_position_gap=within_loss/len(rows),
                 median_class_gap=float(np.median(class_gaps)) if n_two else 0.,
                 gap_over6=float((np.asarray(class_gaps)>6).mean()) if n_two else 0.)
    net.train()
    rng = np.random.default_rng([args.seed, iteration])
    totals = torch.zeros(6, device=args.device)
    norms = []
    for _ in range(args.epochs):
        order = rng.permutation(len(rows))
        for j in range(0,len(rows),args.minibatch):
            ids = order[j:j+args.minibatch]
            optimizer.zero_grad(set_to_none=True)
            for batch, prepared in prepared_batches(micros(rows, ids, args.leaf_budget), pool):
                data = tensors(batch, args.device, prepared)
                logp, hc, hp, _, _, _, pos_logp = forward(net, data, args)
                old, adv = data[-2:]
                diff = logp-old
                ratio = diff.exp()
                center = adv.new_tensor([r['pos_center'] for r in batch]) if centered else None
                pg = policy_loss(ratio, adv, pos_logp, center, args.clip)
                ((pg-args.ent*(hc+hp)).sum()/len(ids)).backward()
                with torch.no_grad():
                    totals += torch.stack([pg.sum(),hc.sum(),hp.sum(),(ratio-1-diff).sum(),
                                           ((ratio-1).abs()>args.clip).sum(),(-logp).sum()])
            norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            optimizer.step()
    means = (totals/(args.epochs*len(rows))).tolist()
    stats.update(zip(('loss_pi','class_entropy','pos_entropy','approx_kl','clip_frac','sample_nll'),means))
    stats['entropy'] = means[1]+means[2]
    stats['grad_norm'] = float(torch.stack(norms).mean())
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--root-only', action='store_true')
    p.add_argument('--self-play', action='store_true', help='train both seats; report wins/HP for P0')
    p.add_argument('--prefetch', action='store_true', help='decode next microbatch while training')
    p.add_argument('--position-center', action='store_true',
                   help='subtract other-game seat/class baseline from position gradients')
    p.add_argument('--device', default='cuda')
    for name, value in dict(iters=2, games=8, workers=8, seed=20261214, max_rounds=512,
                            epochs=4, minibatch=512, leaf_budget=1536).items():
        p.add_argument('--'+name.replace('_','-'), type=int, default=value)
    for name, value in dict(gamma=.99, tau_class=1., tau_pos=.5, clip=.1, ent=.001, lr=1e-4).items():
        p.add_argument('--'+name.replace('_','-'), type=float, default=value)
    args = p.parse_args()
    if (args.games < 2 or args.games % 2 or not 1 <= args.workers <= 16
            or min(args.iters,args.epochs,args.leaf_budget,args.minibatch,args.max_rounds,
                   args.tau_class,args.tau_pos,args.lr) <= 0 or not 0 < args.clip < 1):
        p.error('invalid settings: games must be even; use positive budgets')
    for key, value in dict(AZAI_PPO_V3_POS_SOURCE='s1hp', AZAI_S1HP_H='32',
                           AZAI_PPO_V3_POS_SOURCE_LIGHT='follow',
                           AZAI_PPO_V3_S1HP_H='32', AZAI_S1HP_TOPK='24',
                           AZAI_S1HP_LEAF_SOURCE='hp', AZAI_S1HP_TIEBREAK='x').items():
        os.environ[key] = value
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    config = {k: v for k,v in vars(args).items() if k not in ('iters','out_dir','resume','workers','device','prefetch')}
    config.update(actor_sha=hashlib.sha256(ACTOR.read_bytes()).hexdigest(),
                  critic_sha=hashlib.sha256(CRITIC.read_bytes()).hexdigest())
    net = LeafScorer(root_only=args.root_only).to(args.device)
    optimizer = torch.optim.Adam(net.parameters(),lr=args.lr,betas=(.9,.95))
    start = 0
    if args.resume:
        blob = torch.load(args.resume, map_location='cpu', weights_only=False)
        previous = blob['config'].copy()
        # Allow an explicit switch from fixed opponent to self-play, never silently revert.
        previous['self_play'] = previous.get('self_play', False) or args.self_play
        previous['position_center'] = previous.get('position_center', False) or args.position_center
        if blob['format'] != FORMAT or config != previous:
            raise ValueError('resume recipe or frozen weights mismatch')
        net.load_state_dict(blob['model_state'])
        optimizer.load_state_dict(blob['optimizer'])
        start = blob['iter']
    if start >= args.iters:
        p.error('--iters is the total iteration count')
    info = dict(config=config, start=start, iters=args.iters, workers=args.workers, prefetch=args.prefetch,
                parameters=sum(p.numel() for p in net.parameters()))
    (out/'config.json').write_text(json.dumps(info,indent=2), encoding='utf8')
    print(info,flush=True)
    with mp.get_context('spawn').Pool(args.workers,initializer=init_worker) as pool:
        for it in range(start, args.iters):
            t = time.perf_counter()
            weights = {k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
            jobs = [(i,args.seed+it*args.games+i,args,weights) for i in range(args.games)]
            by_game = {}
            tracker = live_progress.Tracker(out/'live.json', iter=it,total=args.games)
            try:
                for meta, game in pool.imap_unordered(gather,jobs):
                    by_game[meta['game']] = (meta,game)
                    tracker.advance(1,meta['decisions'])
                    print(f"[collect] iter={it} {len(by_game)}/{args.games} "
                          f"game={meta['game']} steps={meta['decisions']} "
                          f"elapsed={time.perf_counter()-t:.1f}s", flush=True)
            finally:
                tracker.finish('update')
            meta = [by_game[i][0] for i in range(args.games)]
            rows = [r for i in range(args.games) for r in by_game[i][1]]
            counts = np.array([r['n'] for r in rows])
            per_class = Counter()
            combos = Counter()
            timing = Counter()
            for m in meta:
                per_class.update(m['actions'])
                combos.update(m['combos'])
                timing.update(m['timing'])
            (out/f'games{it:04}.json').write_text(json.dumps(meta,indent=1), encoding='utf8')
            t1 = time.perf_counter()
            stats = dict(iter=it, games=args.games, decisions=sum(m['decisions'] for m in meta),
                         self_play=args.self_play, result_view='p0' if args.self_play else 'training_seat',
                         seat_counts=[sum(m['seat_counts'][i] for m in meta) for i in (0,1)],
                         active_by_seat=[sum(r['seat']==i for r in rows) for i in (0,1)],
                         active=len(rows), leaves=int(counts.sum()), mean_candidates=float(counts.mean()),
                         p95_candidates=float(np.percentile(counts,95)), max_candidates=int(counts.max()),
                         board_mib=sum(len(r['blob']) for r in rows)/2**20,
                         wins=sum(m['win'] for m in meta),
                         hp_diff=float(np.mean([m['hp_diff'] for m in meta])),
                         fallback=sum(m['fallback'] for m in meta), actions=dict(per_class),
                         pairs=dict(combos.most_common(12)), timing=dict(timing), rollout_s=t1-t)
            print('[rollout]',json.dumps(stats),flush=True)
            if args.device.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats()
            stats.update(update(net,optimizer,rows,args,it))
            if args.device.startswith('cuda'):
                stats['cuda_mib'] = torch.cuda.max_memory_allocated()/2**20
            ck = dict(format=FORMAT, iter=it+1, root_only=args.root_only, config=config,
                      optimizer=optimizer.state_dict(), model_state=net.state_dict())
            path = out/f'iter{it+1:04}.pt'
            torch.save(ck, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            stats.update(update_s=time.perf_counter()-t1,wall_iter_s=time.perf_counter()-t)
            with (out/'train.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(stats,allow_nan=False),file=f)
            print('[train]', json.dumps(stats),flush=True)
            del rows, by_game, game
    live_progress.clear(out/'live.json')
    print('done',out,flush=True)


if __name__ == '__main__':
    main()
