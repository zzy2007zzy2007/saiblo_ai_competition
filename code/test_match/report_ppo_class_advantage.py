"""Report raw PPO advantage by executed action class from a saved rollout buffer.

The value network must be the checkpoint used *before* collecting this batch.
For the E3 no-Q recipe (GAE lambda=1), A_t = discounted return - V(s_t).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from my_ai.az_intent.ppo_v3 import compute_gae, compute_returns  # noqa: E402
from my_ai.az_intent.ppo_v3_collect import load_buffer  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT  # noqa: E402
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--ckpt", required=True, help="Checkpoint just before this rollout")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--iter", type=int, required=True, help="Zero-based training JSONL iter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    policy, meta = load_ckpt(args.ckpt, device=args.device)
    if policy.critic == "none":
        raise ValueError("Checkpoint has no critic")
    buf = load_buffer(args.buffer)
    cols = buf.tensors()
    n = int(cols["reward"].numel())
    if torch.any(cols["q_center"] != 0):
        raise ValueError("Expected no-Q buffer with q_center==0")
    if abs(float(args.gamma) - 0.99) > 1e-12:
        raise ValueError("This probe is registered for gamma=0.99")

    policy.eval()
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            v = policy.forward_value({
                "board": cols["board"][start:end].to(args.device),
                "stats": cols["stats"][start:end].to(args.device),
            })
            values.append(v.detach().double().cpu())
    value = torch.cat(values)
    advantage = compute_gae(cols, value, gamma=args.gamma, lam=1.0)
    mc = compute_returns(cols, gamma=args.gamma)
    telescope_error = float((advantage - (mc - value)).abs().max())
    if telescope_error > 1e-8:
        raise AssertionError(f"GAE(lambda=1) does not match G-V: {telescope_error}")

    rows = [json.loads(line) for line in Path(args.train_jsonl).open(encoding="utf-8")]
    ref = next(row for row in rows if int(row["iter"]) == args.iter)
    hist = [int((cols["macro_id"] == slot).sum()) for slot in range(len(policy.macro_classes))]
    hist_class = [0] * len(ref["class_hist"])
    for slot, cls in enumerate(policy.macro_classes):
        hist_class[int(cls)] = hist[slot]
    game_ids = cols["game_id"].numpy()
    n_games = int(np.unique(game_ids).size)
    seat0 = cols["seat"] == 0
    reward_seat0_per_game = float(cols["reward"][seat0].sum()) / n_games
    checks = {
        "decisions_equal": n == int(ref["decisions"]),
        "class_hist_equal": hist_class == ref["class_hist"],
        "games_equal": n_games == int(ref["games"]),
        "reward_seat0_equal": abs(reward_seat0_per_game - float(ref["r_sum_per_game"])) < 1e-7,
    }
    out_rows = []
    action = cols["macro_id"].numpy()
    a_np = advantage.numpy()
    for slot, cls in enumerate(policy.macro_classes):
        picked = a_np[action == slot]
        if not len(picked):
            continue
        out_rows.append({
            "class_id": int(cls), "class_name": CLASS_SHORT.get(int(cls), str(cls)),
            "n": int(len(picked)), "mean": float(np.mean(picked)),
            "median": float(np.median(picked)),
            "positive": int(np.count_nonzero(picked > 0)),
            "negative": int(np.count_nonzero(picked < 0)),
            "zero": int(np.count_nonzero(picked == 0)),
            "positive_pct": 100.0 * float(np.mean(picked > 0)),
            "negative_pct": 100.0 * float(np.mean(picked < 0)),
        })
    out = {
        "checkpoint": str(args.ckpt), "buffer": str(args.buffer),
        "iter": args.iter, "gamma": args.gamma, "gae_lam": 1.0,
        "critic": policy.critic, "aux_lambda": 0.0, "checkpoint_iter": meta.get("iter"),
        "n_decisions": n, "n_games": n_games,
        "reward_seat0_per_game": reward_seat0_per_game,
        "reproduction_checks": checks, "exact_reproduction": all(checks.values()),
        "gae_telescope_max_abs_error": telescope_error,
        "classes": out_rows,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"iter={args.iter} decisions={n} games={n_games} checks={checks}")
    print(f"GAE(lambda=1) vs G-V max error={telescope_error:.3g}")
    print("class  name                 n       mean     median    +%     -%")
    for row in out_rows:
        print(f"{row['class_id']:>5}  {row['class_name']:<19} {row['n']:>6} "
              f"{row['mean']:>+9.4f} {row['median']:>+9.4f} "
              f"{row['positive_pct']:>6.1f} {row['negative_pct']:>6.1f}")
    print(f"JSON: {dest}")


if __name__ == "__main__":
    main()
