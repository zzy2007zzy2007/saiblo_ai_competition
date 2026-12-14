"""Small integration check for optional adaptive-flat distillation sidecars."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.ppo_v3_adaptive_distill import position_decider, save_game  # noqa: E402
from my_ai.az_intent.ppo_v3_collect import _play_games, default_feat, make_facade  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (  # noqa: E402
    available_classes, set_random_game_seed, step_decision,
)
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402


def main() -> None:
    os.environ.update({
        "AZAI_PPO_V3_POS_SOURCE": "adaptive_flat",
        "AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE": "critic",
        "AZAI_PPO_V3_ADAPTIVE_CRITIC_CKPT":
            "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
        "AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH": "8",
        "AZAI_PPO_V3_ADAPTIVE_B_PER_CAND": "16",
        "AZAI_PPO_V3_ADAPTIVE_B_CAP": "1024",
        "AZAI_PPO_V3_ADAPTIVE_BETA": "5",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS": "1,4,8",
        "AZAI_PPO_V3_ADAPTIVE_SPARSE_BOTH": "0",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX": "1",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE": "full",
        "AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES": "100000",
        "AZAI_FLAT_PROB_MODE": "const",
        "AZAI_FLAT_ACT_PROB": "1",
    })
    seed = 7000003
    state = make_facade(seed, what="adaptive distill test")
    macro = list(range(24))
    for _ in range(60):
        av = available_classes(state, 0, macro=macro)
        if any(c == 0 for _, c in av):
            break
        state.advance_round()
    else:
        raise AssertionError("build class never became available")

    set_random_game_seed(seed)
    old_op, _ = step_decision(state.clone(), 0, 0, av=av, macro=macro)
    set_random_game_seed(seed)
    new_op, _, extra = position_decider(state.clone(), 0, 0, av, macro, None, None)
    old_key = (int(old_op.op_type), int(old_op.arg0), int(old_op.arg1))
    new_key = (int(new_op.op_type), int(new_op.arg0), int(new_op.arg1))
    assert new_key == old_key
    tr = extra["adaptive_distill"]
    assert tuple(tr["candidates"][tr["selected"]]) == old_key
    assert len(tr["q"]) == len(tr["quiet"]) == len(tr["random_visits"]) == len(tr["candidates"])

    obs = default_feat().encode_observation(state, 0, np.zeros(96))
    row = {"board": np.asarray(obs["board"], dtype=np.float32),
           "stats": np.asarray(obs["stats"], dtype=np.float32), "cls": 0, "player": 0,
           "round": int(state.round_index), "op": old_key, "adaptive_distill": tr}
    with tempfile.TemporaryDirectory() as tmp:
        n, nbytes = save_game([row], seed=seed, game_id=20001, out_dir=tmp)
        assert n == 1 and nbytes > 0 and "adaptive_distill" not in row
        files = list(Path(tmp).glob("*.npz"))
        assert len(files) == 1
        with np.load(files[0], allow_pickle=False) as data:
            assert int(data["policy_iter"]) == 2
            assert data["board"].shape == (1, 28, 19, 19)
            assert data["board"].dtype == np.float16
            assert int(data["offsets"][-1]) == len(tr["candidates"])
            assert tuple(data["candidate_ops"][int(data["selected"][0])]) == old_key
            assert int(data["random_visits"].sum()) == int(data["random_budget"][0])
        print(f"[distill-test] class=0 m={len(tr['candidates'])} "
              f"selected={new_key} sidecar_bytes={nbytes}")

    if "--collector" in sys.argv:
        policy, _ = load_ckpt(ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt",
                              device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["AZAI_PPO_V3_ADAPTIVE_DISTILL_DIR"] = tmp
            rows, stats = _play_games(policy, [seed], [20001], 64, default_feat(), None)
            assert len(rows) > 0 and int(stats[0]["adaptive_distill_samples"]) > 0
            assert all("adaptive_distill" not in row for row in rows)
            files = list(Path(tmp).glob("*.npz"))
            assert len(files) == 1
            with np.load(files[0], allow_pickle=False) as data:
                assert len(data["board"]) == int(stats[0]["adaptive_distill_samples"])
                assert len(data["q"]) == int(data["offsets"][-1])
            print(f"[distill-test] collector rows={len(rows)} "
                  f"samples={stats[0]['adaptive_distill_samples']} "
                  f"bytes={stats[0]['adaptive_distill_bytes']}")


if __name__ == "__main__":
    main()
