"""Decision-level smoke for adaptive quiet top-k screening (no game engine)."""
from __future__ import annotations

import json
import os
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace

from my_ai.az_intent import adaptive_flat_pos as af

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Ant-Game"))


class State:
    def __init__(self, marker=-1):
        self.round_index = 10
        self.terminal = False
        self.marker = marker

    def clone(self):
        return State(self.marker)

    def apply_operation_list(self, player, ops):
        self.marker = ops[0].arg1

    def advance_round(self):
        pass


def run(topk: str | None, mode: str | None, n: int, trace_dir: Path):
    for key in ("AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK", "AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET",
                "AZAI_PPO_V3_ADAPTIVE_ROLLOUT_LOG_DIR", "AZAI_PPO_V3_ADAPTIVE_PREFIX",
                "AZAI_PPO_V3_ADAPTIVE_SPARSE_ROUNDS", "AZAI_PPO_V3_ADAPTIVE_LEAF_SOURCE"):
        os.environ.pop(key, None)
    if topk is not None:
        os.environ["AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK"] = topk
    if mode is not None:
        os.environ["AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET"] = mode
    os.environ["AZAI_PPO_V3_ADAPTIVE_ROLLOUT_LOG_DIR"] = str(trace_dir)
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"
    os.environ["AZAI_PPO_V3_ADAPTIVE_B_CAP"] = "1024"
    ops = [SimpleNamespace(op_type=11, arg0=0, arg1=i) for i in range(n)]
    def sim(op, sample):
        return (op.arg1, sample)
    def evaluate(leaves, player):
        return [float(1000 - i + (sample % 3) * .01) for i, sample in leaves]
    selected, detail = af.select(State(), 0, 0, game_seed=123, candidates=ops,
                                 simulate=sim, evaluate=evaluate, return_detail=True)
    row = json.loads((trace_dir / "seed123_p0.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert len(row["candidates"]) == n == row["candidate_count"]
    assert len(row["initial_scores"]) == n == len(row["final_q"]) == len(row["visits"])
    active = row["active_original_ids"]
    assert row["final_top1"] == detail["selected"] == ops.index(selected)
    assert all(row["visits"][i] == 0 for i in set(range(n)) - set(active))
    assert all(row["final_q"][i] is None for i in set(range(n)) - set(active))
    assert all(r["candidate"] in active for r in row["rollouts"])
    assert len(row["rollouts"]) == row["random_budget"] == detail["random"]
    return row, detail


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        off, _ = run(None, None, 20, root / "off")
        full, _ = run("16", "full", 20, root / "full")
        short, _ = run("16", "short", 20, root / "short")
        small, _ = run("16", "short", 12, root / "small")
        assert off["active_original_ids"] == list(range(20)) and off["random_budget"] == 320
        assert full["active_original_ids"] == list(range(16)) and full["random_budget"] == 320
        assert short["active_original_ids"] == list(range(16)) and short["random_budget"] == 256
        assert small["active_original_ids"] == list(range(12)) and small["random_budget"] == 192
        # Exercise the real prefix simulator with uniquely marked candidate
        # roots. Random opponent actions are patched to HOLD; evaluator records
        # the marker seen in every quiet and sampled leaf.
        import my_ai.az_intent.ppo_v3_pos as pos
        old_action, old_prob = pos._flatroll_opp_action, pos._flatroll_prob
        try:
            pos._flatroll_opp_action = lambda *args, **kwargs: None
            pos._flatroll_prob = lambda _r: 0.0
            for key in ("AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK", "AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET",
                        "AZAI_PPO_V3_ADAPTIVE_ROLLOUT_LOG_DIR", "AZAI_PPO_V3_ADAPTIVE_PREFIX"):
                os.environ.pop(key, None)
            os.environ["AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK"] = "16"
            os.environ["AZAI_PPO_V3_ADAPTIVE_QUIET_TOPK_BUDGET"] = "short"
            os.environ["AZAI_PPO_V3_ADAPTIVE_ROLLOUT_LOG_DIR"] = str(root / "prefix")
            os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX"] = "1"
            os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_MODE"] = "full"
            os.environ["AZAI_PPO_V3_ADAPTIVE_PREFIX_MAX_NODES"] = "1000"
            os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = "1"
            os.environ["AZAI_PPO_V3_ADAPTIVE_B_CAP"] = "1024"
            os.environ["AZAI_PPO_V3_ADAPTIVE_B_PER_CAND"] = "16"
            ops = [SimpleNamespace(op_type=11, arg0=0, arg1=i) for i in range(20)]
            seen = []
            def eval_states(leaves, _player):
                seen.extend(int(st.marker) for st in leaves)
                return [float(st.marker) for st in leaves]
            selected, detail = af.select(State(), 0, 0, game_seed=321, candidates=ops,
                                         evaluate=eval_states, return_detail=True)
            row = json.loads((root / "prefix" / "seed321_p0.jsonl").read_text().splitlines()[-1])
            expected = list(range(19, 3, -1))
            assert detail["active_original_ids"] == expected, detail["active_original_ids"]
            assert set(seen[:20]) == set(range(20))
            assert set(seen[20:]).issubset(set(expected)), set(seen[20:]) - set(expected)
            assert row["active_original_ids"] == expected and row["random_budget"] == 256
            assert all(r["candidate"] in expected for r in row["rollouts"])
            assert selected.arg1 in expected
        finally:
            pos._flatroll_opp_action, pos._flatroll_prob = old_action, old_prob
        print("adaptive quiet top-k decision smoke: PASS")


if __name__ == "__main__":
    main()
