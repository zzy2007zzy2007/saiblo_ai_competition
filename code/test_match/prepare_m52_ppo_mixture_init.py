#!/usr/bin/env python3
"""Build and verify an initialization checkpoint for the M52 PPO mixture trial."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "code", ROOT / "code/cpp_engine", ROOT / "Ant-Game"):
    sys.path.insert(0, str(path))

from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade
from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    actor_path = ROOT / "checkpoints/ppo_e3_s1hp_mlp_iter0150.pt"
    critic_path = ROOT / "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
    actor, _ = load_ckpt(actor_path)
    critic_reference, critic_meta = load_ckpt(critic_path)
    merged, _ = load_ckpt(critic_path)
    if (actor.arch != "small" or actor.critic != "none" or merged.critic != "vsep"
            or actor.macro_classes != merged.macro_classes or float(critic_meta["gamma"]) != .99):
        raise ValueError("M52 actor or critic metadata changed")
    actor_state = actor.state_dict()
    value_state = {name: tensor for name, tensor in critic_reference.state_dict().items()
                   if name.startswith("value_head.")}
    merged.load_state_dict({**actor_state, **value_state}, strict=True)
    source = {"actor": str(actor_path.relative_to(ROOT)), "actor_sha256": sha256(actor_path),
              "critic": str(critic_path.relative_to(ROOT)), "critic_sha256": sha256(critic_path)}
    save_ckpt(args.out, merged, meta={"train_scope": "full", "aux_lambda": 0.0, "gamma": .99,
                                    "gae_lam": 1.0, "vf_coef": critic_meta["vf_coef"], "iter": 0,
                                    "warm_prior": source})
    loaded, loaded_meta = load_ckpt(args.out)
    for policy in (actor, critic_reference, loaded):
        policy.eval()
    state = make_facade(713, what="PPO mixture checkpoint parity")
    with torch.inference_mode():
        for player in (0, 1):
            obs = default_feat().encode_observation(state, player, np.zeros(96))
            torch.testing.assert_close(loaded(obs), actor(obs), rtol=0, atol=0)
            torch.testing.assert_close(loaded.forward_value(obs), critic_reference.forward_value(obs),
                                       rtol=0, atol=0)
    if loaded_meta["opt_state"] is not None:
        raise RuntimeError("mixed weights must start with fresh optimizer state")
    print(f"[init] actor logits and critic values exact for both seats; Adam=fresh; source={source}")
    print(f"[init] {args.out} sha256={sha256(args.out)}")


if __name__ == "__main__":
    main()
