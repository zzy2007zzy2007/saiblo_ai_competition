"""Single-thread CPU regression tests for the quiet-future actor. Run this file directly."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from my_ai.az_intent.ppo_quiet_future import QuietFutureBranch
from my_ai.az_intent.ppo_v3 import Policy
from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt


class QuietStconvTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(762)
        self.current = torch.randn(3, 74)
        self.board = torch.randn(3, 28, 19, 19)
        self.future = torch.randn(3, 16, 28, 19, 19)
        self.stats = torch.randn(3, 16, 42)
        # Include an odd terminal prefix and a completely padded sequence.
        self.valid = torch.arange(16)[None, :] < torch.tensor([16, 5, 0])[:, None]
        self.branch = QuietFutureBranch("stconv")
        # A nonzero readout makes the sensitivity and masking tests meaningful.
        self.branch.head[2].reset_parameters()

    def test_padding_and_gradients(self):
        args = (self.current, self.future, self.stats, self.valid)
        with torch.no_grad():
            expected = self.branch(*args, current_board=self.board)
        self.future[~self.valid] = float("nan")
        self.stats[~self.valid] = float("nan")
        for x in (self.future, self.stats, self.board):
            x.requires_grad_()
        actual = self.branch(*args, current_board=self.board)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        for x in (self.future, self.stats):
            self.assertEqual(x.grad[~self.valid].count_nonzero().item(), 0)
            # In particular, frame 5 survives both levels of pairwise downsampling.
            self.assertTrue((x.grad[self.valid].flatten(1).abs().sum(1) > 0).all())
        self.assertTrue((self.board.grad.flatten(1).abs().sum(1) > 0).all())
        for name, param in self.branch.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)

    @torch.no_grad()
    def test_order_and_current_board(self):
        args = (self.current, self.future, self.stats, self.valid)
        with self.assertRaisesRegex(ValueError, "current_board"):
            self.branch(*args)
        baseline = self.branch(*args, current_board=self.board)
        self.assertFalse(torch.allclose(baseline, self.branch(*args, current_board=-self.board)))
        for frames in (self.future, self.stats):
            with self.subTest(shape=frames.shape):
                frames[0, [0, 1]] = frames[0, [1, 0]]
                modified = self.branch(*args, current_board=self.board)
                frames[0, [0, 1]] = frames[0, [1, 0]]
                self.assertFalse(torch.allclose(baseline[0], modified[0]))
                torch.testing.assert_close(baseline[1:], modified[1:], rtol=0, atol=0)

    @torch.no_grad()
    def test_zero_delta_and_policy_checkpoint(self):
        policy = Policy(arch="small", head_mlp=64, critic="vsep", device="cpu").eval()
        obs = dict(board=self.board, stats=self.current[:, 32:], future_board=self.future.half(),
                   future_stats=self.stats.half(), future_valid=self.valid)
        base = policy(obs)
        policy.enable_quiet_future("stconv")
        torch.testing.assert_close(policy(obs), base, rtol=0, atol=0)
        policy.quiet_future_branch.head[2].reset_parameters()
        expected = policy(obs)
        self.assertFalse(torch.allclose(expected, base))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            save_ckpt(path, policy, meta={"train_scope": "quiet-only", "gamma": 0.99})
            restored, _ = load_ckpt(path)
            restored.eval()
        self.assertEqual(restored.quiet_future_branch.variant, "stconv")
        torch.testing.assert_close(restored(obs), expected, rtol=0, atol=0)
        single = {k: v[1] for k, v in obs.items()}
        torch.testing.assert_close(restored(single), expected[1], atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_legacy_branches(self):
        legacy, _ = load_ckpt(ROOT / "checkpoints/c066_e3_quiet_balanced_frozen48.pt")
        self.assertEqual(legacy.quiet_future_branch.variant, "balanced")
        plain = QuietFutureBranch()
        plain.head[2].reset_parameters()
        for branch in (plain, legacy.quiet_future_branch):
            args = (self.current, self.future, self.stats, self.valid)
            torch.testing.assert_close(branch(*args), branch(*args, current_board=self.board),
                                       rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
