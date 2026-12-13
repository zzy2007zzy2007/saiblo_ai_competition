"""C077 root-menu regression tests on native states. Only class rankings are stubbed."""
import io
import os
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from replay_adaptive_decisions import GameStateFacade, Operation, OperationType
from pos_menu_ppo import PpoMenu
from my_ai.az_intent import ppo_v3_pos as P


SWITCH = "AZAI_POSPIN_NO_BASIC_PRODUCER"


class ProducerMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = GameStateFacade.initial(seed=42, cold_handle_rule_illegal=False)
        for _ in range(90):
            state.advance_round()

        def apply(op):
            assert state.can_apply_operation(0, op)
            state.apply_operation_list(0, [op])
            state.advance_round()
            return state.clone()

        cls.basic = apply(Operation(OperationType.BUILD_TOWER, 4, 2))
        cls.producer = apply(Operation(OperationType.UPGRADE_TOWER, 0, 4))
        cls.mixed = apply(Operation(OperationType.BUILD_TOWER, 4, 3))

    def menu(self, state, ranking, flag="1", k=8):
        legal = {c for _, c in P.available_classes(state, 0)}
        self.assertTrue(set(ranking) <= legal)
        log = io.StringIO()
        with patch.dict(os.environ), redirect_stderr(log):
            if flag is None:
                os.environ.pop(SWITCH, None)
            else:
                os.environ[SWITCH] = flag
            menu = PpoMenu(k_pos=k)
            menu.class_probs = lambda *_: {c: 0.5**i for i, c in enumerate(ranking)}
            result = menu(state, 0)
            self.assertEqual(menu(state, 0), result)
            self.assertEqual(menu.n_hit, 1)
        return result, log.getvalue().splitlines()

    def test_disabled_and_fallthrough(self):
        for flag in (None, "0"):
            self.assertEqual(self.menu(self.basic, [13, 23], flag), ([((12, 0, 4),), ()], []))
        hold, lines = self.menu(self.basic, [13, 23])
        self.assertEqual(hold, [()])
        self.assertEqual(lines, [
            "[pospin=ppo] C077 AZAI_POSPIN_NO_BASIC_PRODUCER=1",
            "[pospin=ppo] C077 round=91 player=0 original_top1=13 selected_top1=23 removed=1",
        ])
        alt, lines = self.menu(self.basic, [13, 1, 23])
        self.assertEqual(alt, [((12, 0, 1),), ()])
        self.assertIn("selected_top1=1", lines[1])

    def test_class13_keeps_fast(self):
        self.assertEqual(P.tower_type_to_class()[4], 13)
        self.assertEqual(P.tower_type_to_class()[41], 13)
        for state in (self.producer, self.mixed):
            result, lines = self.menu(state, [13, 23])
            self.assertEqual(result, [((12, 0, 41),), ()])
            if state is self.mixed:
                self.assertIn("original_top1=13 selected_top1=13 removed=1", lines[1])
            else:
                self.assertEqual(len(lines), 1)
        # A legal FAST below the original cap must replace a removed target 4.
        with patch.object(PpoMenu, "_catalog_positions", return_value=[(12, 1, 4), (12, 0, 41)]):
            self.assertEqual(self.menu(self.mixed, [13, 23], k=1)[0], [((12, 0, 41),), ()])

    def test_unrelated_top_choice_and_invalid_switch(self):
        for ranking in ([23, 13], [1, 13, 23], [14, 13, 23], [15, 13, 23]):
            expected, _ = self.menu(self.mixed, ranking, "0")
            result, lines = self.menu(self.mixed, ranking)
            self.assertEqual(result, expected)
            self.assertEqual(len(lines), 1)
        with patch.dict(os.environ, {SWITCH: "bad"}), self.assertRaises(ValueError):
            PpoMenu()


if __name__ == "__main__":
    unittest.main(verbosity=2)
