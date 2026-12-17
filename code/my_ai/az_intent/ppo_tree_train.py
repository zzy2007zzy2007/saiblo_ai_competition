"""Self-play PPO on C090's root Q softmax, holding search traces fixed per update."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ('code', 'Ant-Game', 'code/cpp_engine')]
from my_ai.az_intent import live_progress
from my_ai.az_intent.ppo_leaf_train import (
    ACTOR, CRITIC, WORKER, LeafScorer, init_worker, reverse_returns,
)
from my_ai.az_intent.ppo_tree_update import pack, update
from my_ai.az_intent.ppo_leaf_menu import root_value
from my_ai.az_intent.ppo_v3_collect import default_feat, diff_view, make_facade
from my_ai.az_intent.ppo_v3_pos import _pos_to_operation
from my_ai.az_intent.quiet_prior import Config, search
from SDK.utils.constants import SuperWeaponType, SUPER_WEAPON_STATS

FORMAT = 'ppo_tree_leaf/1'
LS = SuperWeaponType.LIGHTNING_STORM


@torch.inference_mode()
def gather(job):
    idx, seed, args, weights = job
    actor, critic = WORKER['actor'], WORKER['critic']
    net = LeafScorer().eval()
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    feat = default_feat()
    state = make_facade(seed, what='tree PPO')
    cfg = Config(budget=args.budget)
    rng = [torch.Generator().manual_seed(100000000 + 2*seed + p) for p in (0, 1)]
    rows, actions, audit = [], Counter(), Counter()
    pending = [None, None]
    last_cast = [None, None]

    def settle(p):
        if pending[p] is not None:
            row, before = pending[p]
            row['reward'] = diff_view(state, p) - before
            pending[p] = None

    for _ in range(args.max_rounds):
        if state.terminal:
            break
        for p in (0, 1):
            settle(p)
            menu, greedy, info = search(actor, critic, feat, state, p, cfg, net=net, trace=True)
            kept = info['kept']
            q = torch.tensor(info['q'], dtype=torch.float32)
            lp = (q / args.tau).log_softmax(0)
            slot = int(torch.multinomial(lp.exp(), 1, generator=rng[p])) if len(kept) > 1 else 0
            choice = kept[slot]
            cls = int(menu['cls'][choice])
            actions[cls] += 1
            trace = menu['trace']
            if trace is not None and len(kept) > 1 and not trace['terminal'].all():
                row = pack(trace, q.numpy(), slot, float(lp[slot]), p)
                row['value'] = root_value(critic, trace['board'][0], trace['stats'][0])
                row['game'] = idx
            else:
                # Keep the time step in Monte Carlo returns even without a trainable score.
                row = dict(seat=p)
            rows.append(row)
            pending[p] = row, diff_view(state, p)
            audit['sample_changed'] += int(choice != greedy)
            audit['q_changed'] += int(kept[int(q.argmax())] != greedy)
            audit['visits'] += sum(info['visits'])
            audit['expanded'] += info['expanded']
            audit['forced'] += int(menu['forced'])
            audit['gold'] += int(state.coins[p])
            if last_cast[p] is not None and state.round_index - last_cast[p] == SUPER_WEAPON_STATS[LS].cooldown:
                audit['expiry'] += 1
                audit['short'] += int(state.coins[p] < SUPER_WEAPON_STATS[LS].cost)
            if cls == 17:
                last_cast[p] = state.round_index
            op = _pos_to_operation(menu['ops'][choice])
            if op is not None and not state.can_apply_operation(p, op):
                raise RuntimeError(f'illegal action {seed=} {p=} {op=}')
            state.apply_operation_list(p, [] if op is None else [op])
        state.advance_round()
    settle(0)
    settle(1)
    hp = diff_view(state, 0)
    if [sum(r['reward'] for r in rows if r['seat'] == p) for p in (0, 1)] != [hp, -hp]:
        raise RuntimeError(f'reward drift at {seed=}')
    if audit['visits'] != args.budget * (len(rows) - audit['forced']):
        raise RuntimeError(f'unexpected visit budget at {seed=}')
    active = []
    for row, g in reverse_returns(rows, args.gamma):
        if 'value' in row:
            row['adv'] = g - row.pop('value')
            active.append(row)
    summary = dict(game=idx, seed=seed, decisions=len(rows), terminal=bool(state.terminal),
                   win=int(state.winner == 0), hp_diff=hp, actions=dict(actions), audit=dict(audit))
    return summary, active


def iteration(pool, net, optimizer, args, it):
    start = time.perf_counter()
    out = args.out_dir
    weights = {k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    jobs = [(i, args.seed+it*args.games+i, args, weights) for i in range(args.games)]
    tracker = live_progress.Tracker(out/'live.json', iter=it, total=args.games)
    games = {}
    try:
        for meta, game in pool.imap_unordered(gather, jobs):
            games[meta['game']] = meta, game
            tracker.advance(1, meta['decisions'])
            print(f"[collect] iter={it} {len(games)}/{args.games} steps={meta['decisions']} "
                  f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    finally:
        tracker.finish('update')
    meta, chunks = zip(*(games[i] for i in range(args.games)))
    (out/f'games{it:04}.json').write_text(json.dumps(meta, indent=1), encoding='utf8')
    rows = [r for chunk in chunks for r in chunk]
    if not rows:
        raise ValueError('no trainable decisions')
    actions, audit = Counter(), Counter()
    for m in meta:
        actions.update(m['actions'])
        audit.update(m['audit'])
    n = sum(actions.values())
    t = time.perf_counter()
    stats = dict(iter=it, games=args.games, decisions=n, active=len(rows),
                 actions=dict(actions), audit=dict(audit), self_play=True, result_view='p0',
                 wins=sum(m['win'] for m in meta), hp_diff=float(np.mean([m['hp_diff'] for m in meta])),
                 terminal_games=sum(m['terminal'] for m in meta),
                 mean_gold=audit['gold']/n, lightning_per_1k=1000*actions[17]/n,
                 short_at_expiry=audit['short']/audit['expiry'] if audit['expiry'] else None,
                 mean_sources=sum(r['n'] for r in rows)/len(rows),
                 board_mib=sum(len(r['blob']) for r in rows)/2**20, rollout_s=t-start)
    print('[rollout]', json.dumps(stats), flush=True)
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    stats.update(update(net, optimizer, rows, args, it))
    if args.device.startswith('cuda'):
        stats['gpu_peak_mib'] = torch.cuda.max_memory_allocated()/2**20
    stats.update(update_s=time.perf_counter()-t, wall_iter_s=time.perf_counter()-start)
    return stats


def make_optimizer(net, lr, weight_decay):
    if weight_decay:
        return torch.optim.AdamW(net.parameters(), lr=lr, betas=(.9,.95), weight_decay=weight_decay)
    return torch.optim.Adam(net.parameters(), lr=lr, betas=(.9,.95))


def resume_config(config):
    # Checkpoints before the regularization experiments had both coefficients off.
    return dict({'correction_l2': 0., 'weight_decay': 0.}, **config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prefetch', action=argparse.BooleanOptionalAction, default=True)
    for key, default in dict(iters=2, games=8, workers=8, seed=20261700, budget=16, max_rounds=512,
                             epochs=4, minibatch=512, leaf_budget=1536, gamma=.99, tau=1.,
                             clip=.1, ent=.001, lr=1e-4, correction_l2=0., weight_decay=0.).items():
        parser.add_argument('--'+key.replace('_','-'), type=type(default), default=default)
    args = parser.parse_args()
    if (not 1 <= args.workers <= 16 or not 0 < args.gamma <= 1 or not 0 < args.clip < 1
            or not all(0 <= x < float('inf') for x in (args.correction_l2, args.weight_decay))
            or min(args.games,args.budget,args.max_rounds,args.epochs,args.minibatch,
                   args.leaf_budget,args.tau,args.lr) <= 0):
        parser.error('invalid training configuration')
    os.environ['AZAI_FEAT_FAST_BOARD'] = '1'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    config = {k:v for k,v in vars(args).items()
              if k not in ('iters','out_dir','resume','workers','device','prefetch','leaf_budget')}
    config.update(search=asdict(Config(budget=args.budget)), fast_board=True,
                  actor_sha=hashlib.sha256(ACTOR.read_bytes()).hexdigest(),
                  critic_sha=hashlib.sha256(CRITIC.read_bytes()).hexdigest())
    net = LeafScorer().to(args.device)
    optimizer = make_optimizer(net, args.lr, args.weight_decay)
    start = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        if saved['format'] != FORMAT or resume_config(saved['config']) != config:
            raise ValueError('resume recipe mismatch')
        net.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['iter']
    if start >= args.iters:
        parser.error('iters must exceed the number already trained')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    info = dict(config=config, args=vars(args), start=start)
    (args.out_dir/'config.json').write_text(json.dumps(info, default=str, indent=2), encoding='utf8')
    print(info, flush=True)
    with mp.get_context('spawn').Pool(args.workers, initializer=init_worker) as pool:
        for it in range(start, args.iters):
            stats = iteration(pool, net, optimizer, args, it)
            line = json.dumps(stats, allow_nan=False)
            path = args.out_dir/f'iter{it+1:04}.pt'
            torch.save(dict(format=FORMAT, config=config, iter=it+1,
                            model_state=net.state_dict(), optimizer=optimizer.state_dict()),
                       path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            with (args.out_dir/'train.jsonl').open('a', encoding='utf8') as f:
                print(line, file=f)
            print('[train]', line, flush=True)
    live_progress.clear(args.out_dir/'live.json')


if __name__ == '__main__':
    main()
