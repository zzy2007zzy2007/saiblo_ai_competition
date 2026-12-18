"""Standalone CPU checks for the PPO leaf correction model and ragged policy."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from my_ai.az_intent.ppo_leaf_model import LeafScorer, joint_logp


def reference(scores, cls, root, n_roots, tc, tp):
    """Independent loop version, including gradient flow through tied maxima."""
    class_lp = torch.zeros_like(scores)
    pos_lp = torch.zeros_like(scores)
    hc, hp = [], []
    for r in range(n_roots):
        masks = [(root == r) & (cls == c) for c in cls[root == r].unique()]
        if not masks:
            hc.append(scores.new_zeros(()))
            hp.append(scores.new_zeros(()))
            continue
        logits = torch.stack([torch.amax(scores[m]) for m in masks]) / tc
        lp = logits.log_softmax(dim=0)
        hc.append(-(lp.exp() * lp).sum())
        entropy = 0.
        for m, log_prob in zip(masks, lp):
            class_lp[m] = log_prob
            pos = (scores[m] / tp).log_softmax(dim=0)
            pos_lp[m] = pos
            entropy = entropy - log_prob.exp() * (pos.exp() * pos).sum()
        hp.append(entropy)
    return class_lp + pos_lp, class_lp, pos_lp, torch.stack(hc), torch.stack(hp)


class LeafTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(1214)

    def test_uniform_and_forced(self):
        cls = torch.tensor([17] * 24 + [23, 23, 13, 13])
        root = torch.tensor([0] * 25 + [1, 2, 2])
        scores = torch.zeros(len(cls), requires_grad=True)
        joint, c, p, hc, hp = joint_logp(scores, cls, root, 4)
        torch.testing.assert_close(joint[:24].exp().sum(), torch.tensor(.5))
        torch.testing.assert_close(joint[24].exp(), torch.tensor(.5))
        torch.testing.assert_close(hc, torch.tensor([math.log(2), 0., 0., 0.]))
        torch.testing.assert_close(hp, torch.tensor([math.log(24) / 2, 0., math.log(2), 0.]))
        self.assertEqual(p[24].item(), 0.)
        self.assertEqual(joint[25].item(), 0.)
        self.assertEqual(c[26].item(), 0.)
        joint[25].backward()
        self.assertTrue(torch.equal(scores.grad, torch.zeros_like(scores)))

    def test_tied_amax(self):
        scores = torch.tensor([3., -1., 3., 3.], requires_grad=True)
        _, lp, _, _, _ = joint_logp(scores, torch.tensor([0, 0, 23, 0]), torch.zeros(4, dtype=torch.long), 1)
        lp[0].backward()
        torch.testing.assert_close(scores.grad, torch.tensor([.25, 0., -.5, .25]))

    def test_ragged_values_gradients_and_equivariance(self):
        root = torch.tensor([2, 0, 1, 2, 0, 0, 2, 2, 1, 0, 0])
        cls = torch.tensor([13, 17, 0, 13, 17, 17, 21, 22, 0, 23, 17])
        s = torch.tensor([2., 0., -3., 2., 1., 1., -4., 1., 5., -2., 1.],
                         dtype=torch.float64, requires_grad=True)
        args = (cls, root, 4, .7, .39)
        actual = joint_logp(s, *args)
        expected = reference(s, *args)
        weights = [torch.randn_like(x) for x in actual]
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        grads = [torch.autograd.grad(sum((w * v).sum() for w, v in zip(weights, output)), s)[0]
                 for output in (actual, expected)]
        torch.testing.assert_close(*grads)
        perm = torch.randperm(len(s))
        shifted = s + torch.tensor([100., -70., 33.])[root]
        moved = joint_logp(shifted[perm], cls[perm], root[perm], 4, .7, .39)
        for i, (a, b) in enumerate(zip(actual, moved)):
            torch.testing.assert_close(a[perm] if i < 3 else a, b)

    def test_extremes_and_positive_advantage(self):
        cls = torch.tensor([23, 17, 17, 17])
        root = torch.zeros_like(cls)
        s = torch.tensor([1000., -1000., 1000., 999.], requires_grad=True)
        result = joint_logp(s, cls, root, 1)
        self.assertTrue(all(torch.isfinite(v).all() for v in result))
        logp = result[0][3]
        ratio = (logp - logp.detach()).exp()
        self.assertEqual(ratio.item(), 1.)
        grad = torch.autograd.grad(-ratio, s)[0]
        updated = joint_logp(s - .01 * grad, cls, root, 1)[0]
        self.assertGreater(updated[3].item(), logp.item())
        with self.assertRaises(ValueError):
            joint_logp(s, cls, root, 1, tau_pos=0)
        with self.assertRaises(RuntimeError):
            joint_logp(s, cls + 24, root, 2)

    def test_network(self):
        model = LeafScorer()
        self.assertEqual(model.cells.unique().numel(), 271)
        board, stats = torch.randn(3, 28, 19, 19).half(), torch.randn(3, 42).half()
        root = torch.tensor([2, 1, 0, 1, 0, 2])
        n = len(root)
        leaf = torch.randn(n, 28, 19, 19).half()
        ls, aux = torch.randn(n, 42).half(), torch.randn(n, 32)
        terminal = torch.tensor([True, False, True, False, False, False])
        args = (board, stats, leaf, ls, aux, root, terminal)
        self.assertTrue(torch.equal(model(*args), torch.zeros(n)))
        torch.nn.init.normal_(model.head[-1].weight, std=.2)
        y = model(*args)
        self.assertTrue((y.abs() <= 3).all() and (y[terminal] == 0).all())
        self.assertTrue((y[~terminal] != 0).any())
        perm = torch.randperm(n)
        reordered = model(board, stats, *(arg[perm] for arg in args[2:]))
        torch.testing.assert_close(y[perm], reordered)
        y[terminal].sum().backward(retain_graph=True)
        self.assertTrue(all((p.grad == 0).all() for p in model.parameters()))
        y.sum().backward()
        self.assertGreater(model.board[0].weight.grad.abs().sum().item(), 0.)
        self.assertGreater(model.stats[0].weight.grad.abs().sum().item(), 0.)

        ablation = LeafScorer(root_only=True)
        ablation.load_state_dict(model.state_dict())
        aux_changed = aux.clone()
        aux_changed[:, 28:31] = torch.nan
        baseline = ablation(*args)
        altered = ablation(board, stats, leaf * torch.nan, ls * torch.nan, aux_changed, root, terminal)
        torch.testing.assert_close(baseline, altered)
        self.assertTrue((baseline[terminal] == 0).all())
        self.assertFalse(torch.equal(baseline, y))


if __name__ == "__main__":
    unittest.main()
