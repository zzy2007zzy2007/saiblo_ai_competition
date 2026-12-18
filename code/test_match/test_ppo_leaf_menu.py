"""CPU smoke test for joint PPO leaf menus against native states and CriticLeaf."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    sys.path.insert(0, str(path))

from my_ai.az_intent import ppo_v3_pos as P
from my_ai.az_intent.critic_leaf import hp_diff, load_critic_leaf
from my_ai.az_intent.game_state_facade import GameStateFacade
from my_ai.az_intent.light_s1hp import score_cells_s1hp_with_meta
from my_ai.az_intent.ppo_leaf_menu import build_menu, root_value
from my_ai.az_intent.ppo_v3_collect import default_feat


def check(state, p, logp, critic, feat, **kw):
    before = (state.round_index, state.coins, state._g.rng_state_now())
    m = build_menu(state, p, logp, critic, feat, **kw)
    assert before == (state.round_index, state.coins, state._g.rng_state_now())
    n = len(m["ops"])
    assert n == len(set(m["ops"])) and n > 1
    assert m["leaf_board"].shape == (n, 28, 19, 19)
    assert m["leaf_stats"].shape == (n, 42)
    assert m["leaf_board"].dtype == m["leaf_stats"].dtype == np.float16
    assert m["aux"].shape == (n, 32) and m["cls"].dtype == np.int64
    assert m["base"].dtype == m["aux"].dtype == np.float32
    assert np.array_equal(m["aux"][:, :24], np.eye(24)[m["cls"]])
    leaves = []
    for i, (c, triple) in enumerate(zip(m["cls"], m["ops"])):
        leaf = state.clone()
        if triple is not None:
            op = P._pos_to_operation(triple)
            assert leaf.can_apply_operation(p, op) and P._op_class(op) == c
            leaf.apply_operation_list(p, [op])
        for _ in range(kw.get("horizon", 16)):
            if leaf.terminal:
                break
            leaf.advance_round()
        assert m["terminal"][i] == leaf.terminal
        assert m["aux"][i, 28] == (leaf.round_index - state.round_index) / 16
        obs = feat.encode_observation(leaf, p, np.zeros(96))
        for key in ("board", "stats"):
            assert np.array_equal(m["leaf_" + key][i], obs[key].astype(np.float16))
        leaves.append(leaf)
    ref = critic.values(leaves, p, root_round=state.round_index, hp_now=hp_diff(state, p))
    np.testing.assert_allclose(m["base"], ref, rtol=0, atol=5e-6)
    np.testing.assert_allclose(m["aux"][:, 30], (ref - hp_diff(state, p)) / 10, atol=1e-6)
    return m


def main():
    torch.set_num_threads(1)
    os.environ["AZAI_S1HP_LEAF_SOURCE"] = "critic"
    os.environ["AZAI_S1HP_CRITIC_CKPT"] = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
    feat = default_feat()
    critic = load_critic_leaf(ckpt="checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
                              feature_extractor=feat, batch_size=16)
    state = GameStateFacade.initial(seed=42)
    only = build_menu(state, 0, {23: 0.}, critic, feat)
    assert only["ops"] == [None] and only["forced"] and not critic.n_states
    fallback = build_menu(state, 0, {16: -1., 23: -2., 0: -3.}, critic, feat)
    assert fallback["fallback"] == 1 and fallback["ops"][0] is None
    for _ in range(120):
        state.advance_round()
    for p in (0, 1):
        obs = feat.encode_observation(state, p, np.zeros(96))
        v = root_value(critic, obs["board"], obs["stats"])
        assert abs(critic.values([state], p)[0] - hp_diff(state, p) - v) < 1e-6
        m = check(state, p, {0: -1., 17: -1., 23: -2.}, critic, feat, add_hold=True)
        assert sum(m["cls"] == 0) == 33 and m["ops"][-1] is None
        assert m["cls"][0] == 0 and sum(m["cls"] == 17) == 24
        scores, meta = score_cells_s1hp_with_meta(state, p, P._position_mask(state, p)[17],
                                                  horizon=16, topk=24)
        assert [t[1:] for t in m["ops"][-25:-1]] == meta["prescreen"]
        np.testing.assert_allclose(m["base"][-25:-1] - m["base"][-1],
                                   [scores[t[1:]] for t in m["ops"][-25:-1]], atol=1e-5)
        base = check(state, p, {21: -1., 22: -2.}, critic, feat)
        assert not base["aux"][:, 24:27].any()
        towers = state.clone()
        for c in (0, 13, 0):
            op = next(o for o in P._random_candidate_ops(towers, p, c)
                      if towers.can_apply_operation(p, o))
            towers.apply_operation_list(p, [op])
            towers.advance_round()
        moves = check(towers, p, {13: -1., 16: -2.}, critic, feat)
        assert {t[2] for c, t in zip(moves["cls"], moves["ops"]) if c == 13} == {4, 41}
        assert sum(moves["cls"] == 16) == 2
        for i, t in enumerate(moves["ops"]):
            tower = towers.tower_by_id(t[1])
            np.testing.assert_allclose(moves["aux"][i, 24:27], [tower.x / 9 - 1, tower.y / 9 - 1, 1])
    extra = check(state, 0, {19: -1., 23: -2.}, critic, feat, horizon=2)
    assert sum(extra["cls"] == 19) == 271
    while not state.terminal:
        last = state.clone()
        state.advance_round()
    final = check(last, 1, {23: -1., 21: -2.}, critic, feat)
    assert final["terminal"][0] and final["aux"][0, 28] < 1
    print("PASS: H16 both seats, critic parity, masks, class 13, terminal and forced menus")


if __name__ == "__main__":
    main()
