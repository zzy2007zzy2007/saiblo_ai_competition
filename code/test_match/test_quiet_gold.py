"""C100 gold-score checks on native C099 roots, CPU E3/G99 weights."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_leaf_ai as sdk
from my_ai.az_intent import quiet_prior as quiet
from my_ai.az_intent.critic_leaf import load_critic_leaf
from my_ai.az_intent.ppo_leaf_collect import default_feat
from my_ai.az_intent.ppo_leaf_menu import build_menu
from my_ai.az_intent.ppo_v3_pos import assert_cpp_engine


class GoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.actor, _ = sdk.PPO.load_policy_from_ckpt(
            str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
        cls.feat = default_feat()
        cls.critic = load_critic_leaf(
            ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
            feature_extractor=cls.feat, gamma=.99, hp_scale=1., batch_size=64)

    def test_penalty(self):
        for gold in (90, 91, 200):
            self.assertEqual(quiet.gold_penalty(gold, 0, 3), 0)
        self.assertEqual(quiet.gold_penalty(0, 0, 0), 0)
        self.assertEqual(quiet.gold_penalty(0, 0, 3), 3)
        self.assertEqual(quiet.gold_penalty(45, 0, 3), 1.5)
        self.assertAlmostEqual(quiet.gold_penalty(45, 5, 3), 1.5 / math.e)
        self.assertLess(quiet.gold_penalty(0, 19, 3), .068)
        for value in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                quiet.Config(gold_weight=value)

    def test_fixed_roots(self):
        state = sdk.PPO.GameState.initial(seed=8754501, cold_handle_rule_illegal=False)
        assert_cpp_engine(state, what="C100 gold tests")
        roots = []
        while not state.terminal:
            if state.round_index in (0, 5, 12, 19, 20, 28, 33):
                roots.append(state.clone())
            last = state.clone()
            state.advance_round()
        roots.append(last)
        changed = 0
        for seat in (0, 1):
            depths = set()
            lightning = terminal = penalized = 0

            def capture(*args, **kwargs):
                nonlocal lightning, terminal, penalized
                menu = build_menu(*args, **kwargs)
                depths.add(kwargs["root_depth"])
                expected = menu["base"].copy()
                for i, leaf in enumerate(menu["states"]):
                    if leaf.terminal:
                        terminal += 1
                        continue
                    coins = int(leaf.coins[seat])
                    cd = int(leaf.weapon_cooldowns[seat, 1])
                    cost = max(0, 90 - coins) / 30 * math.exp(-cd / 5)
                    if menu["cls"][i] == 17 and not kwargs["root_depth"]:
                        self.assertEqual(cd, 19)
                        self.assertLess(cost, .068)
                        lightning += 1
                    expected[i] -= cost
                    penalized += int(cost > .1)
                snapshots.append((menu, expected))
                return menu

            for root in roots:
                args = self.actor, self.critic, self.feat, root, seat
                before = sdk.PPO.state_to_text(root)
                with patch.object(quiet, "gold_penalty", side_effect=AssertionError):
                    ref, old, stats = quiet.search(*args, quiet.Config(budget=128))
                    zero, same, zstats = quiet.search(*args, quiet.Config(budget=128, gold_weight=0))
                np.testing.assert_array_equal(ref["base"], zero["base"])
                self.assertEqual((old, stats["visits"]), (same, zstats["visits"]))
                snapshots = []
                with patch.object(quiet, "build_menu", side_effect=capture), patch.object(
                        quiet, "gold_penalty", wraps=quiet.gold_penalty) as penalty:
                    menu, new, info = quiet.search(*args, quiet.Config(budget=128, gold_weight=3))
                self.assertEqual(ref["ops"], menu["ops"])
                self.assertEqual(len(snapshots), info["expanded"])
                self.assertEqual(penalty.call_count, sum(
                    int((~m["terminal"]).sum()) for m, _ in snapshots))
                for m, expected in snapshots:
                    np.testing.assert_allclose(m["base"], expected, atol=1e-5, rtol=0)
                self.assertEqual(sum(info["visits"]), 0 if menu["forced"] else 128)
                self.assertEqual(sdk.PPO.state_to_text(root), before)
                changed += int(new != old)
            self.assertEqual(depths, {0, 1, 2})
            self.assertGreater(min(lightning, terminal, penalized), 0)
            print(f"seat={seat} lightning={lightning} terminal={terminal} penalty_gt_0.1={penalized}")
        print(f"choice changes on quiet fixtures: {changed}/{2 * len(roots)}")


if __name__ == "__main__":
    unittest.main()
