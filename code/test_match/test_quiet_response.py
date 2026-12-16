"""Run with the SDK Python environment and CPU E3/G99 checkpoints."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_leaf_ai as sdk
from my_ai.az_intent import ppo_v3_pos as pos, quiet_response as response
from my_ai.az_intent.critic_leaf import hp_diff, load_critic_leaf
from my_ai.az_intent.ppo_leaf_collect import _class_logp, default_feat
from my_ai.az_intent.ppo_leaf_menu import build_menu, root_value
from my_ai.az_intent.quiet_prior import Config, Node

MODES = ("Reply16", "Alt16", "Sample16")


def apply_reference(state, player, triple):
    op = pos._pos_to_operation(triple)
    state.apply_operation_list(player, [] if op is None else [op])
    if player == 1:
        state.advance_round()


class ResponseTests(unittest.TestCase):
    @classmethod
    def menu(cls, st, player, delta=0, internal=False):
        logp = _class_logp(cls.actor, st, player, cls.feat)[0]
        return build_menu(st, player, logp, cls.critic, cls.feat,
                          horizon=16 - delta, root_depth=delta, keep_leaves=internal)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.actor, _ = sdk.PPO.load_policy_from_ckpt(
            str(sdk._path("checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")), device="cpu")
        cls.feat = default_feat()
        cls.critic = load_critic_leaf(
            ckpt=str(sdk._path("checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")),
            feature_extractor=cls.feat, gamma=.99, hp_scale=1., batch_size=64)
        st = sdk.PPO.GameState.initial(seed=8754500, cold_handle_rule_illegal=False)
        pos.assert_cpp_engine(st, what="response tests")
        cls.first = {}
        while not st.terminal:
            for p in (0, 1):
                menu = cls.menu(st, p)
                if not menu["forced"] and p not in cls.first:
                    cls.first[p] = st.clone()
                if not p:
                    cls.last = st.clone()
                apply_reference(st, p, menu["ops"][int(np.argmax(menu["base"]))])

    def run_search(self, state, p, mode, budget):
        before = sdk.PPO.state_to_text(state)
        unmodified = state.clone()
        ref = self.menu(state, p)
        result = response.search_response(self.actor, self.critic, self.feat,
                                          state, p, Config(budget=budget), mode=mode, seed=123)
        menu, idx, info = result
        self.assertEqual(sdk.PPO.state_to_text(state), before)
        after = state.clone()
        for _ in range(16):
            if unmodified.terminal:
                break
            unmodified.advance_round()
            after.advance_round()
            self.assertEqual(sdk.PPO.state_to_text(unmodified), sdk.PPO.state_to_text(after))
        self.assertEqual(ref["ops"], menu["ops"])
        np.testing.assert_array_equal(menu["cls"], ref["cls"])
        np.testing.assert_allclose(menu["base"], ref["base"], atol=1e-5, rtol=0)
        self.assertEqual(sum(info["visits"]), 0 if ref["forced"] else budget)
        self.assertEqual(info["visits"][idx], max(info["visits"]))
        self.assertFalse(info["timeout"])
        return result

    def test_step_seat_and_operation_order(self):
        st = self.first[0].clone()
        expected = st.clone()
        for p in (0, 1):
            triple = next(t for t in self.menu(st, p)["ops"] if t is not None)
            apply_reference(expected, p, triple)
            before = sdk.PPO.state_to_text(st)
            child = response._step(st, p, triple)
            self.assertEqual(before, sdk.PPO.state_to_text(st))
            self.assertEqual(child.round_index, st.round_index + p)
            self.assertEqual(sdk.PPO.state_to_text(expected), sdk.PPO.state_to_text(child))
            st = child

    def test_zero_and_full_budget(self):
        for p in (0, 1):
            for mode in MODES:
                with self.subTest(p=p, mode=mode):
                    st = self.first[p]
                    menu, idx, info = self.run_search(st, p, mode, 0)
                    self.assertEqual(idx, int(np.argmax(menu["base"])))
                    self.assertEqual((info["opponent_calls"], info["opponent_moves"]), (0, 0))
                    _, _, full = self.run_search(st, p, mode, 16)
                    self.assertGreater(full["opponent_calls"], 0)
                    self.assertGreater(full["opponent_moves"], 0)
                    if mode == "Reply16":
                        self.assertEqual(full["opponent_calls"], np.count_nonzero(full["visits"]))
                        self.assertEqual(full["opponent_moves"], full["opponent_calls"])

    def test_first_backup_and_reply(self):
        for p in (0, 1):
            st = self.first[p]
            ref = self.menu(st, p)
            idx = int(np.argmax(ref["base"]))
            child = st.clone()
            apply_reference(child, p, ref["ops"][idx])
            # The opponent ranks locally, then minimizes root utility among those retained.
            opp = self.menu(child, 1 - p, delta=p, internal=True)
            _, chosen, alt = self.run_search(st, p, "Alt16", 1)
            self.assertEqual(chosen, idx)
            q = alt["q"][alt["kept"].index(idx)]
            values = []
            for i in np.argsort(-opp["base"], kind="stable")[:4]:
                z = opp["states"][i]
                v = float(hp_diff(z, p))
                if not z.terminal:
                    self.assertEqual(z.round_index - st.round_index, 16)
                    obs = self.feat.encode_observation(z, p, np.zeros(96))
                    v += self.critic.gamma ** 16 * root_value(self.critic, obs["board"], obs["stats"])
                values.append(v)
            self.assertAlmostEqual(q, (float(ref["base"][idx]) + min(values)) / 2, delta=1e-4)
            # Reply16 always gives the responder their full local H16.
            local = self.menu(child, 1 - p)
            reply = local["ops"][int(np.argmax(local["base"]))]
            with patch.object(response, "_step", wraps=response._step) as step:
                self.run_search(st, p, "Reply16", 1)
                actions = [(call.args[1], call.args[2]) for call in step.call_args_list]
                self.assertEqual(actions[:2], [(p, ref["ops"][idx]), (1 - p, reply)])

    def test_opponent_selection_and_singleton(self):
        # Root utilities +4 and -2 become -4 and +2 for the opponent.
        cfg = Config(cpuct=0)
        node = Node(None, dict(ops=[None, (1, 2, 3)], base=[-4., 2.]), cfg)
        self.assertEqual(node.select(cfg).index, 1)
        singleton = Node(None, dict(ops=[None], base=[-3.]), cfg)
        edge = singleton.select(cfg)
        self.assertEqual((edge.prior, edge.value(cfg, singleton.mean)), (1., -3.))
        for p in (0, 1):
            st = self.first[p]
            forced = build_menu(st, p, {pos.HOLD_CLS: 0.}, self.critic, self.feat,
                                horizon=16, root_depth=0, keep_leaves=True)
            self.assertTrue(forced["forced"])
            self.assertGreater(forced["aux"][0, 28], 0)

    def test_reply_probabilities(self):
        # Class odds 2:1 and within-build position odds 3:1.
        menu = dict(cls=np.array([0, 23, 0]),
                    base=np.array([0., -.5*np.log(2.), -.25*np.log(3.)]),
                    ops=[(11, 1, 2), None, (11, 2, 3)], forced=False)
        np.testing.assert_allclose(response._reply_probs(menu), [.5, 1/3, 1/6], atol=1e-7)
        menu["base"][:] = 1000.
        np.testing.assert_allclose(response._reply_probs(menu), [.25, .5, .25], atol=1e-7)

    def test_sample_reproducibility_and_cache(self):
        for p in (0, 1):
            st = self.first[p]
            _, choice, a = self.run_search(st, p, "Sample16", 16)
            _, again, b = self.run_search(st, p, "Sample16", 16)
            self.assertEqual(choice, again)
            for key in ("visits", "q", "reply_draws", "opponent_calls", "opponent_moves"):
                np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(a["reply_draws"], 16)
            self.assertEqual(a["opponent_calls"], np.count_nonzero(a["visits"]))
            self.assertLessEqual(a["opponent_calls"], a["opponent_moves"])
            self.assertLessEqual(a["opponent_moves"], 16)
            # Deterministic draw isolates cache reuse from RNG luck.
            def first_only(menu):
                return (np.arange(len(menu["ops"])) == 0).astype(float)
            with patch.object(response, "_reply_probs", side_effect=first_only):
                _, _, fixed = self.run_search(st, p, "Sample16", 16)
            self.assertEqual(fixed["reply_draws"], 16)
            self.assertEqual(fixed["opponent_calls"], np.count_nonzero(fixed["visits"]))
            self.assertEqual(fixed["opponent_moves"], fixed["opponent_calls"])
            self.assertLess(fixed["opponent_moves"], fixed["reply_draws"])

    def test_final_seat_no_extra_reply(self):
        # The last C085 root had its P0 action applied before P1 considers a reply.
        st = self.last.clone()
        m = self.menu(st, 0)
        apply_reference(st, 0, m["ops"][int(np.argmax(m["base"]))])
        for mode in MODES:
            menu, _, stats = self.run_search(st, 1, mode, 16)
            self.assertEqual((stats["opponent_calls"], stats["opponent_moves"]), (0, 0))
            if mode == 'Sample16':
                self.assertEqual(stats['reply_draws'], 0)
            for i, n in enumerate(stats["visits"]):
                if not n:
                    continue
                child = st.clone()
                apply_reference(child, 1, menu["ops"][i])
                self.assertTrue(child.terminal)
                q = stats["q"][stats["kept"].index(i)]
                self.assertAlmostEqual(q, hp_diff(child, 1), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
