"""Check that candidate-count microbatches weight real decisions equally."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from my_ai.az_intent.ppo_leaf_train import LeafScorer, forward, pack, tensors, micros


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
    test_gradient()
    print('microbatch equivalence passed')
