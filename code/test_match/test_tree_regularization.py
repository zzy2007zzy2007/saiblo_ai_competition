"""CPU checks for independent tree PPO regularizers."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import ppo_leaf_ai  # set up SDK import paths
from my_ai.az_intent.ppo_tree_train import make_optimizer, resume_config
from my_ai.az_intent.ppo_tree_update import correction_mse, pack, update


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, *inputs):
        return self.value * (~inputs[-1]).float()


class RegularizationTests(unittest.TestCase):
    def test_per_decision(self):
        meta = torch.zeros(5, 5)
        meta[:, 1] = torch.tensor([0, 1, 1, 4, 8])
        meta[:, 2] = torch.tensor([3, 50, 1, 4, 1])
        meta[:, 4] = torch.tensor([0, 0, 1, 0, 1])
        x = torch.tensor([1., 3., 9., 2., 5.], requires_grad=True)
        loss = correction_mse(x, meta, 3, 4)
        self.assertEqual(loss.tolist(), [5., 4., 0.])
        loss.sum().backward()
        self.assertEqual(x.grad.tolist(), [1., 3., 0., 4., 0.])

    def test_legacy_resume(self):
        old = dict(seed=11)
        new = dict(old, correction_l2=0., weight_decay=0.)
        self.assertEqual(resume_config(old), new)
        self.assertNotEqual(resume_config(dict(new, correction_l2=.01)), new)
        self.assertNotEqual(resume_config(dict(new, weight_decay=.1)), new)

    def test_update(self):
        rows = []
        for seat, n in enumerate((2, 3)):
            trace = dict(board=np.zeros((1, 28, 19, 19)), stats=np.zeros((1, 42)),
                         leaf_board=np.zeros((n, 28, 19, 19)), leaf_stats=np.zeros((n, 42)),
                         parent=np.zeros(n), arm=np.arange(n), terminal=np.zeros(n),
                         base=np.zeros(n), weight=np.ones(n), aux=np.zeros((n, 32)))
            rows.append(dict(pack(trace, np.ones(n), 0, -np.log(n), seat), adv=0.))
        for coeff, wd in ((0., 0.), (.01, 0.), (0., .1)):
            args = SimpleNamespace(tau=1., leaf_budget=3, epochs=1, minibatch=2, seed=42,
                                   device="cpu", clip=.1, ent=.001, correction_l2=coeff)
            net = Constant()
            opt = make_optimizer(net, .001, wd)
            self.assertIs(type(opt), torch.optim.AdamW if wd else torch.optim.Adam)
            stats = update(net, opt, rows, args, 0)
            self.assertAlmostEqual(stats["loss_correction_l2"], coeff)
            self.assertAlmostEqual(stats["weight_decay"], wd)
            self.assertAlmostEqual(stats["grad_norm"], 2 * coeff)
            self.assertAlmostEqual(net.value.item(), .999 if coeff else 1 - .001 * wd, places=6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
