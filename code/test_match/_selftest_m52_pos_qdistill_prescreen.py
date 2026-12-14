"""Lightweight checks for M52's opt-in Q-ranked lightning prescreen."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for item in (ROOT, ROOT / "Ant-Game", ROOT / "code"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

os.environ["AZAI_S1HP_TIEBREAK"] = "x"

from my_ai.az_intent.position_distill_infer import AdaptivePositionDistill  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import BUILD_CLS  # noqa: E402
from pos_menu_ppo import LIGHT_QDISTILL_TOPK, PpoMenu  # noqa: E402


CKPT = ROOT / "checkpoints/position_q_distill_expanded_20261201.pt"


class FakeFeat:
    def encode_observation(self, state, player, _zeros):
        return {"board": np.zeros((28, 19, 19), dtype=np.float16)}


class FakeState:
    def can_apply_operation(self, player, op, *_args):
        return True


class ConstantScores:
    checkpoint = "fixture-equal-scores"

    def score_state(self, state, player, feat, cls):
        return np.zeros((19, 19), dtype=np.float32)


def _fake_score_fn(calls):
    def score(state, player, cells, **kwargs):
        mask = np.asarray(cells, dtype=bool)
        xy = list(zip(*np.nonzero(mask)))
        calls.append((mask.copy(), dict(kwargs)))
        # Unique scores make the stage-2 candidate ordering deterministic.
        return {(int(x), int(y)): float(361 - (int(x) * 19 + int(y))) for x, y in xy}
    return score


def _prepared(menu: PpoMenu) -> PpoMenu:
    menu._pol = object()     # avoid loading a policy for an isolated position-path check
    menu._feat = FakeFeat()
    menu._light_qdistill = ConstantScores()
    return menu


def main() -> int:
    if not CKPT.is_file():
        raise FileNotFoundError(CKPT)
    real = AdaptivePositionDistill(CKPT)
    scores = real.score_state(FakeState(), 0, FakeFeat(), 17)
    assert scores.shape == (19, 19) and np.isfinite(scores).all()
    print(f"[ckpt] loaded Q-distill checkpoint; map={scores.shape} finite=1")

    state = FakeState()
    full_masks = np.ones((24, 19, 19), dtype=bool)
    score_calls = []
    menu = _prepared(PpoMenu("unused", k_pos=8, light_qdistill_ckpt=str(CKPT)))
    menu._light_qdistill = real
    with patch("my_ai.decoder.make_position_masks", return_value=full_masks), \
         patch("my_ai.az_intent.light_s1hp.score_cells_s1hp", _fake_score_fn(score_calls)):
        selected = menu.positions(state, 0, 17)
    mask, kwargs = score_calls[-1]
    actual_top24 = sorted(((x, y) for x in range(19) for y in range(19)),
                          key=lambda xy: (-float(scores[xy]), xy[0], xy[1]))[:LIGHT_QDISTILL_TOPK]
    expected_stage2 = sorted(actual_top24)[:8]
    actual_mask_xy = {(x, y) for x in range(19) for y in range(19) if mask[x, y]}
    assert mask.sum() == 24 and actual_mask_xy == set(actual_top24)
    assert kwargs.get("topk") == 0 and kwargs.get("prescreen") is False
    assert len(selected) == 8 and [(p[1], p[2]) for p in selected] == expected_stage2
    print("[q-top24] real Q map ranks 361 legal cells; exactly its top 24 reach S1HP; "
          "S1HP reranks to 8 menu positions")

    # Exact network ties are resolved by x/y, independent of the prior S1HP tie mode.
    tie_calls = []
    tie_menu = _prepared(PpoMenu("unused", k_pos=8, light_qdistill_ckpt=str(CKPT)))
    with patch("my_ai.decoder.make_position_masks", return_value=full_masks), \
         patch("my_ai.az_intent.light_s1hp.score_cells_s1hp", _fake_score_fn(tie_calls)):
        tie_menu.positions(state, 0, 17)
    tie_mask = tie_calls[-1][0]
    expected_ties = [(x, y) for x in range(19) for y in range(19)][:LIGHT_QDISTILL_TOPK]
    assert [(x, y) for x in range(19) for y in range(19) if tie_mask[x, y]] == expected_ties
    print("[ties] equal float32 logits deterministically choose ascending (x,y)")

    # No switch: the old S1HP path keeps its default ant-density Top-24 call.
    default_calls = []
    default_menu = _prepared(PpoMenu("unused", k_pos=8))
    with patch("my_ai.decoder.make_position_masks", return_value=full_masks), \
         patch("my_ai.az_intent.light_s1hp.score_cells_s1hp", _fake_score_fn(default_calls)):
        default_menu.positions(state, 0, 17)
    default_mask, default_kwargs = default_calls[-1]
    assert default_mask.sum() == 361
    assert "topk" not in default_kwargs and "prescreen" not in default_kwargs
    print("[default] 361 legal cells go through unchanged default S1HP ant-density prescreen")

    # Enabling the lightning Q switch does not change BUILD's all-cell S1HP path.
    build_calls = []
    build_menu = _prepared(PpoMenu("unused", k_pos=8, light_qdistill_ckpt=str(CKPT)))
    with patch("my_ai.decoder.make_position_masks", return_value=full_masks), \
         patch("my_ai.az_intent.light_s1hp.score_cells_s1hp", _fake_score_fn(build_calls)):
        build_menu.positions(state, 0, BUILD_CLS)
    build_mask, build_kwargs = build_calls[-1]
    assert build_mask.sum() == 361 and build_kwargs.get("prescreen") is False
    assert "topk" not in build_kwargs
    print("[build] still scores all legal positions with the existing S1HP BUILD path")

    try:
        PpoMenu("unused", posnet_ckpt="legacy-posnet.pt", light_qdistill_ckpt=str(CKPT))
    except ValueError as exc:
        assert "conflicts" in str(exc)
    else:
        raise AssertionError("overlapping cls-17 position nets were not rejected")
    print("[guard] overlapping cls-17 position-network sources are rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
