"""CPU checks for the SDK's quiet-future input controls."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

stdout = sys.stdout
try:
    import ppo_v3_ai as sdk
finally:
    sys.stdout = stdout  # The SDK reserves stdout for its binary protocol.


class FutureInputTest(unittest.TestCase):
    def test_validate_before_play(self):
        with patch.dict(os.environ):
            os.environ.pop(sdk.FUTURE_ENV, None)
            self.assertEqual(sdk._future_input_mode(None), "real")
            for value in ("", "repeat", "repeat_board", "repeat_stats", "repeat_both"):
                os.environ[sdk.FUTURE_ENV] = value
                with self.assertRaisesRegex(ValueError, sdk.FUTURE_ENV):
                    sdk.PpoDecider(None, None, (), seed=1, player=0, temp=0)

    def test_padding_and_dtype(self):
        obs = {"board": torch.ones(28, 19, 19), "stats": torch.arange(42).float(),
               "future_board": torch.full((16, 28, 19, 19), -1, dtype=torch.float16),
               "future_stats": torch.full((16, 42), -2, dtype=torch.float16),
               "future_valid": torch.arange(16) < 5}
        self.assertIs(sdk._future_input(obs, "real"), obs)
        for key in ("board", "stats"):
            field = "future_" + key
            expected = obs[field].clone()
            changed = sdk._future_input(obs, "repeat_" + key)
            torch.testing.assert_close(obs[field], expected)
            expected[:5] = obs[key]
            torch.testing.assert_close(changed[field], expected)
            for k in obs.keys() - {field}:
                self.assertIs(changed[k], obs[k])

    @torch.inference_mode()
    def test_sdk_matches_panel_replacement(self):
        from my_ai.az_intent.ppo_cls_prior import actor_observation
        from my_ai.az_intent.ppo_v3_collect import default_feat

        path = Path(__file__).resolve().parents[2] / "checkpoints/c066_e3_quiet_balanced_frozen48.pt"
        policy, _ = sdk.load_policy_from_ckpt(str(path))
        seed = 8752000
        state = sdk.GameState.initial(seed=seed, cold_handle_rule_illegal=False)
        feat = default_feat()
        obs = feat.encode_observation(state, 0, np.zeros(96))
        panel = actor_observation(policy, state, 0, feat, obs["board"], obs["stats"])
        seen = []
        handle = policy.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        self.addCleanup(handle.remove)
        with patch.dict(os.environ), patch.dict(sdk.STATS, dec_times=[], class_hist=[0]*24):
            for mode in ("real", "repeat_board", "repeat_stats", "repeat_both"):
                os.environ[sdk.FUTURE_ENV] = mode
                decider = sdk.PpoDecider(policy, feat, policy.macro_classes,
                                         seed=seed, player=0, temp=0)
                decider.step_decision = lambda *a, **kw: (None, None)
                decider(state)
        self.assertEqual(len(seen), 4)
        real = {k: v[0] for k, v in panel.items()}
        torch.testing.assert_close(seen[0], real, rtol=0, atol=0)
        combined = dict(real)
        for key, actual in zip(("board", "stats"), seen[1:]):
            field = "future_" + key
            expected = real[field].clone()
            expected[real["future_valid"]] = real[key].to(expected.dtype)
            self.assertFalse(torch.equal(expected, real[field]))
            combined[field] = expected
            torch.testing.assert_close(actual, {**real, field: expected}, rtol=0, atol=0)
        torch.testing.assert_close(seen[3], combined, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
