"""Check that candidate-count microbatches weight real decisions equally."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from my_ai.az_intent.ppo_leaf_train import (LeafScorer, forward, pack, tensors, micros,
                                            prepared_batches, reverse_returns)


def test_returns():
    rows = [dict(seat=s, reward=r) for s,r in [(0,1),(1,-1),(0,4),(1,-4),(0,8),(1,-8)]]
    assert [g for _,g in reverse_returns(rows,.5)] == [-8,8,-8,8,-5,5]
    assert [g for _,g in reverse_returns(rows[::2],.5)] == [8,8,5]


def test_collection():
    from my_ai.az_intent.ppo_leaf_train import init_worker, WORKER
    from my_ai.az_intent.ppo_leaf_collect import collect_game
    init_worker()
    net = LeafScorer().eval()
    def run(dual):
        return collect_game(net, WORKER['actor'], WORKER['critic'], 8765432, 0,
                            self_play=dual, max_rounds=10, action_seed=313)
    fixed,_ = run(False)
    dual,summary = run(True)
    assert [r['seat'] for r in fixed] == [0]*10
    assert [r['seat'] for r in dual] == [0,1]*10
    assert dual[0]['choice'] == fixed[0]['choice']
    for s in (0,1):
        assert sum(r['reward'] for r in dual[s::2]) == (1-2*s)*summary['hp_diff']


def test_gradient():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    rng = np.random.default_rng(19)
    net = LeafScorer()
    torch.nn.init.normal_(net.head[-1].weight, std=.05)
    args = SimpleNamespace(tau_class=1., tau_pos=.5)
    rows = []
    for n in (2, 25, 4, 271, 10):
        menu = dict(cls=np.asarray([23]+[17]*(n-1)), aux=rng.normal(size=(n,32)).astype('f'),
                    terminal=np.zeros(n,bool),base=rng.normal(size=n).astype('f'),
                    leaf_board=rng.normal(size=(n,28,19,19)).astype('e'),
                    leaf_stats=rng.normal(size=(n,42)).astype('e'))
        row = dict(menu=menu,seat=0,choice=n-1,logp=-1.,board=menu['leaf_board'][0],
                   stats=menu['leaf_stats'][0])
        rows.append(pack(row,float(rng.normal())))

    batches = list(micros(rows, [1,4,3,2,0], 32))
    with ThreadPoolExecutor(max_workers=1) as pool:
        for expected, (batch, prepared) in zip(batches, prepared_batches(batches, pool), strict=True):
            assert batch is expected
            torch.testing.assert_close(tensors(batch,'cpu',prepared), tensors(batch,'cpu'),
                                       rtol=0, atol=0)

    def gradient(budget):
        model=deepcopy(net)
        for group in micros(rows, np.arange(len(rows)),budget):
            data=tensors(group,'cpu')
            logp,hc,hp,*_=forward(model,data,args)
            loss=(-logp*data[-1]-.001*(hc+hp)).sum()/len(rows)
            loss.backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    torch.testing.assert_close(gradient(32),gradient(1000),atol=1e-6,rtol=1e-4)


if __name__ == '__main__':
    test_returns()
    test_gradient()
    test_collection()
    print('microbatch, returns and collection passed')
