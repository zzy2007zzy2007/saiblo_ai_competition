"""Trace and gradient checks for frozen-search PPO."""
import unittest

import numpy as np
import torch

import ppo_leaf_ai as sdk
from my_ai.az_intent import ppo_tree_update as update
from my_ai.az_intent.ppo_leaf_model import LeafScorer
from my_ai.az_intent.ppo_leaf_train import WORKER, init_worker
from my_ai.az_intent.ppo_v3_collect import default_feat
from my_ai.az_intent.quiet_prior import Config, search


class TreeTests(unittest.TestCase):
    def test_weighted_q(self):
        x = torch.tensor([4., 8., 2., 5.], requires_grad=True)
        q = update.weighted_q(x, torch.tensor([0, 0, 0, 1]), torch.tensor([1, 3, 1, 7]), 3)
        self.assertEqual(q.tolist(), [6., 5., 0.])
        (q[0] - q[1]).backward()
        torch.testing.assert_close(x.grad, torch.tensor([.2, .6, .2, -1.]))

    def test_replay(self):
        init_worker()
        torch.manual_seed(234)
        net = LeafScorer().eval()
        zero = LeafScorer().eval()
        torch.nn.init.normal_(net.head[-1].weight, std=.3)
        feat = default_feat()
        st = sdk.PPO.GameState.initial(seed=8754501, cold_handle_rule_illegal=False)
        batch = []
        for r in range(24):
            if r in (0, 23):
                for seat, budget in ((0, 16), (1, 128)):
                    args = WORKER['actor'], WORKER['critic'], feat, st, seat, Config(budget=budget)
                    _, old, ref = search(*args)
                    _, idx, check = search(*args, net=zero, trace=True)
                    self.assertEqual((idx, check['visits'], check['q']),
                                     (old, ref['visits'], ref['q']))
                    menu, _, info = search(*args, net=net, trace=True)
                    trace = menu['trace']
                    count = np.bincount(trace['arm'], weights=trace['weight'])
                    np.testing.assert_array_equal(count, 1 + np.array(info['visits'])[info['kept']])
                    lp = torch.tensor(info['q']).log_softmax(0)
                    row = update.pack(trace, info['q'], 0, float(lp[0]), seat)
                    row['normalized'] = 0.
                    batch.append(row)
            st.advance_round()
        lp, _, old, _, q, ref, _ = update._forward(net, update._decode(batch), 'cpu', 1.)
        torch.testing.assert_close(q, ref, rtol=0, atol=1e-5)
        torch.testing.assert_close(lp, old, rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
