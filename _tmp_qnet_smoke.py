import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
for _p in (_REPO / "Ant-Game", _REPO / "code", _REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 基础 env（复用 BASE 的 flat 相关部分）
os.environ.update({
    "AZAI_CKPT": "checkpoints/posnet_A_k5_m32.pt",
    "AZAI_SEARCH": "flat",
    "AZAI_K": "48",
    "AZAI_CAND_MODE": os.environ.get("SMOKE_CAND_MODE", "unified"),
    "AZAI_FLAT_ROLLOUTS": "64",
    "AZAI_FLAT_HORIZON": "16",
    "AZAI_FLAT_BATCH": "32",
    "AZAI_FLAT_ROLLOUT_MODE": "random",
    "AZAI_FLAT_RANDOM_SIDE": "opponent",
    "AZAI_FLAT_PROB_MODE": "decay",
    "AZAI_FLAT_DECAY_C": "1.0",
    "AZAI_FLAT_DECAY_K": "3.0",
    "AZAI_FLAT_ROUNDS": "49152",
    "AZAI_FLAT_SEED": "53",
    "AZAI_FLAT_SHARE_PREFIX": "1",
    "AZAI_CAND_VERBOSE": "1",
    "AZAI_MODE": "pos-only",
    "AZAI_POSPIN": "mc_quiet",
    "AZAI_SKIP1": "1",
    "AZAI_MC_EVERY": "1",
    "AZAI_MC_ROOTONLY": "1",
    "AZAI_MC_CELLS": "4",
    "AZAI_MC_HORIZON": "16",
    "AZAI_MC_SCORE": "net",
    "AZAI_MC_NET_SAMPLES": "4",
    "AZAI_TCLASS": "0.5",
    "AZAI_TPOS": "1.0",
    "AZAI_TEMP": "1e-6",
    "AZAI_POSPRIOR": "off",
    "AZAI_TORCH_THREADS": "1",
    "AZAI_QNET_CKPT": os.environ.get("SMOKE_QNET_CKPT", "training_history/qnet_action/qnet_terminal.pt"),
    "AZAI_QNET_CLASS_PRIOR": os.environ.get("SMOKE_CLASS_PRIOR", "1"),
    "AZAI_QNET_S2_MIX": os.environ.get("SMOKE_S2_MIX", "0"),
})

import numpy as np  # noqa
from az_bridge_ai import build_engine  # noqa
from SDK.backend.engine import GameState  # noqa

mcts, model, feat = build_engine(100, 0)
st = GameState.initial(seed=100)
for i in range(6):
    st.advance_round()
    res = mcts.search(st, 0)
    cs = mcts.last_cand_stats
    print(f"[smoke] dec{i} coins={st.coins[0]} n_cand={cs.get('n_cand')} "
          f"chosen={res.chosen_bundle} 升级={cs.get('n_upg')} HOLD={cs.get('has_hold')}")
    if cs.get("Q"):
        topq = sorted(cs["Q"], key=lambda c: -cs["Q"][c])[:5]
        print(f"        Q(前5)=" + " ".join(f"{c}:{cs['Q'][c]:+.2f}" for c in topq))
print("[smoke] OK")
