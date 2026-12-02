"""Focused smoke test for the hybrid PPO actor on a real C++ game.

Run from the repository root with the project's PyTorch Python:
    python code/test_match/test_ppo_hybrid_actor.py --rounds 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "Ant-Game", ROOT / "code" / "cpp_engine"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent import ppo_v3_collect as C  # noqa: E402
from my_ai.az_intent.ppo_hybrid_observation import ENTITY_SHAPE  # noqa: E402
from my_ai.az_intent.ppo_v3 import PPOTrainer, Policy  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--rounds", type=int, default=4,
                        help="short real-game rollout length (both seats decide each round)")
    parser.add_argument("--critic", choices=("vsep", "none"), default="vsep")
    parser.add_argument("--hybrid-m", type=int, choices=(0, 16), default=0)
    parser.add_argument("--hybrid-rope", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    torch.set_num_threads(1)

    policy = Policy(arch="hybrid", critic=args.critic, hybrid_m=args.hybrid_m,
                    hybrid_rope=args.hybrid_rope, device="cpu", seed=args.seed)
    policy.eval()
    expected = 62776 + args.hybrid_m * 32
    actual = sum(p.numel() for p in policy.enc.parameters()) + sum(
        p.numel() for p in policy.class_head.parameters())
    if actual != expected:
        raise AssertionError(f"expected {expected} actor parameters, got {actual}")

    # Worker spec/state roundtrip uses the same strict loader as collection workers.
    spec = C.policy_spec(policy, ckpt_path=None)
    rebuilt = C.build_policy({**spec, "device": "cpu"},
                             {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                             seed=args.seed + 1).eval()

    stats: dict = {}
    rows = C.collect_game_policy(policy, args.seed, max_rounds=args.rounds, game_id=0,
                                 aux=None, stats_out=stats)
    if not rows:
        raise AssertionError("real C++ game produced no rollout rows")
    for i, row in enumerate(rows):
        entity = np.asarray(row["entities"], dtype=np.float32)
        if entity.shape != ENTITY_SHAPE or not np.isfinite(entity).all():
            raise AssertionError(f"row {i}: invalid entities shape/data: {entity.shape}")
    print(f"[hybrid] rollout rows={len(rows)} rounds={args.rounds} engine={stats.get('engine')} "
          f"entities={ENTITY_SHAPE}", flush=True)

    # Verify strict worker reconstruction preserves the actor distribution on an actual state.
    first = rows[0]
    obs = {"board": torch.as_tensor(first["board"]).unsqueeze(0),
           "stats": torch.as_tensor(first["stats"]).unsqueeze(0),
           "entities": torch.as_tensor(first["entities"]).unsqueeze(0)}
    with torch.no_grad():
        max_delta = float((policy(obs) - rebuilt(obs)).abs().max())
        perm = torch.randperm(obs["entities"].shape[1], generator=torch.Generator().manual_seed(17))
        reordered = {**obs, "entities": obs["entities"][:, perm]}
        torch.testing.assert_close(policy(obs), policy(reordered), atol=1e-6, rtol=1e-5)
    if max_delta > 1e-7:
        raise AssertionError(f"strict spec/state roundtrip changed logits: max delta={max_delta}")
    print(f"[hybrid] worker spec strict roundtrip max|Δlogits|={max_delta:.3e}", flush=True)

    buf = C.rows_to_buffer(rows, n_macro=len(policy.macro_classes))
    if "entities" not in buf.tensors():
        raise AssertionError("hybrid entities missing from rollout buffer")
    trainer = PPOTrainer(policy, device="cpu", seed=args.seed)
    dry = trainer.update(buf, epochs=1, minibatch=max(1, min(16, len(rows))),
                        apply=False, aux=None, critic=args.critic,
                        gamma=1.0, lam=1.0)
    ratio_dev = float(dry["ratio_dev_max"])
    if ratio_dev > 1e-5:
        raise AssertionError(f"no-update PPO logp consistency failed: ratio deviation={ratio_dev}")
    print(f"[hybrid] no-update PPO ratio_dev_max={ratio_dev:.3e}", flush=True)

    updated = trainer.update(buf, epochs=1, minibatch=max(1, min(16, len(rows))),
                             apply=True, aux=None, critic=args.critic,
                             gamma=1.0, lam=1.0)
    if not bool(updated.get("applied")):
        raise AssertionError("PPO update did not apply")
    print(f"[hybrid] update applied={updated['applied']} loss_pi={updated['loss_pi']:.6g} "
          f"loss_v={updated.get('loss_v')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
