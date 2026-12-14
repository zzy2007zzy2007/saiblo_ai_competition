"""Replay one fixed real hybrid rollout across CUDA PPO minibatch sizes.

The script first collects and saves a rollout once, then reloads the same initial
checkpoint and a fresh optimizer for each candidate. It intentionally changes no
production defaults.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "Ant-Game", ROOT / "code" / "cpp_engine"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent import ppo_v3_collect as C  # noqa: E402
from my_ai.az_intent.ppo_v3 import PPOTrainer, masked_log_softmax  # noqa: E402
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def _masked_logps(policy: torch.nn.Module, buf: Any, *, chunk: int = 128,
                  device: str = "cuda") -> torch.Tensor:
    """Run forward in a bounded batch and return CPU masked log probabilities."""
    cols = buf.tensors()
    n = int(cols["reward"].shape[0])
    out: list[torch.Tensor] = []
    policy.eval()
    for start in range(0, n, int(chunk)):
        stop = min(start + int(chunk), n)
        obs = {k: cols[k][start:stop].to(device, non_blocking=False)
               for k in ("board", "stats", "entities") if k in cols}
        mask = cols["avail_mask"][start:stop].to(device)
        logits = policy(obs)
        out.append(masked_log_softmax(logits, mask).float().cpu())
    return torch.cat(out, dim=0)


def _max_action_ratio_dev(logps: torch.Tensor, buf: Any) -> float:
    cols = buf.tensors()
    new = logps.gather(1, cols["macro_id"].view(-1, 1)).squeeze(1)
    ratio = torch.exp(new - cols["logp_old"].float())
    return float((ratio - 1.0).abs().max())


def _masked_kl(old_logps: torch.Tensor, new_logps: torch.Tensor) -> float:
    p = old_logps.exp()
    # Masked entries have logp=-inf, hence exactly zero probability. Avoid 0*(-inf - x).
    term = torch.where(p > 0, p * (old_logps - new_logps), torch.zeros_like(p))
    return float(term.sum(dim=1).double().mean())


def _load_initial(ckpt: Path, device: str):
    policy, meta = load_ckpt(str(ckpt), device=device)
    policy.eval()
    policy.device = torch.device(device)
    if (policy.arch != "hybrid" or policy.hybrid_m != 0 or policy.hybrid_rope
            or policy.critic != "vsep"):
        raise ValueError("initial checkpoint must be hybrid M=0/no-RoPE with critic=vsep")
    return policy, meta


def collect_once(args: argparse.Namespace, ckpt: Path, buffer_path: Path) -> tuple[int, dict]:
    """Collect one shared-memory rollout from the chosen checkpoint and save it."""
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "catalog"
    policy, meta = _load_initial(ckpt, "cpu")
    spec = C.policy_spec(policy, ckpt_path=None, board_dtype="fp16")
    state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    base = int(args.seed) * 1_000_000 + int(args.iter_index) * 1000
    seeds = [base + i for i in range(int(args.games))]
    pool = C.ResidentPool(spec, state, workers=int(args.workers), aux_lam=0.0,
                          device="cpu", verbose=True)
    try:
        buf, games, timing = pool.collect_prealloc(
            state, seeds, n_macro=len(policy.macro_classes), max_rounds=int(args.max_rounds),
            game_id0=int(args.iter_index) * 10000, board_dtype="fp16", ipc="shm",
            verify=True)
    finally:
        pool.close()
    C.save_buffer(buf, buffer_path)
    n = len(buf)
    entity_counts = (buf.tensors()["entities"][:, :, 0].ne(0).sum(dim=1).cpu().numpy()
                     if "entities" in buf.tensors() else np.zeros(0, dtype=np.int64))
    report = {
        "checkpoint": str(ckpt), "checkpoint_sha256": _hash_file(ckpt),
        "checkpoint_iter": meta.get("iter"), "seed_base": base, "games_requested": len(seeds),
        "games_collected": len(games), "decisions": n,
        "entity_count_max": int(entity_counts.max()) if entity_counts.size else 0,
        "entity_count_p95": float(np.percentile(entity_counts, 95)) if entity_counts.size else 0.0,
        "board_dtype": str(buf.board_dtype), "buffer_path": str(buffer_path),
        "worker_count": int(pool.workers), "collect_timing": timing,
        "game_summaries": [{k: g.get(k) for k in (
            "seed", "decisions", "rounds", "terminal", "illegal", "engine", "wall_s")}
            for g in games],
    }
    return n, report


def run_candidate(args: argparse.Namespace, ckpt: Path, buf: Any, minibatch: int,
                  idx: int) -> dict[str, Any]:
    device = "cuda"
    policy, meta = _load_initial(ckpt, device)
    # Establish the initial distribution in bounded chunks; its peak is excluded from update peaks.
    old_logps = _masked_logps(policy, buf, chunk=128, device=device)
    ratio_dev = _max_action_ratio_dev(old_logps, buf)
    trainer = PPOTrainer(policy, device=device, seed=int(args.trainer_seed))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    alloc_before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    log = trainer.update(
        buf, epochs=1, minibatch=int(minibatch), apply=True, clip=0.2, ent_coef=0.01,
        aux_lam=0.0, lr_head=3e-4, gamma=0.99, lam=1.0, critic="vsep", vf_coef=0.5,
        engine="cpp_native")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    new_logps = _masked_logps(policy, buf, chunk=128, device=device)
    final_kl = _masked_kl(old_logps, new_logps)
    result = {
        "minibatch_requested": int(minibatch), "minibatch_effective": min(int(minibatch), len(buf)),
        "samples": len(buf), "epochs": 1,
        # PPO's `n_minibatch` log field is the batch size, not the optimizer-step count.
        "optimizer_steps": int(np.ceil(len(buf) / min(int(minibatch), len(buf)))),
        "update_s": float(elapsed), "decisions_per_s": float(len(buf) / max(elapsed, 1e-12)),
        "epoch0_ratio_dev_max_cuda": ratio_dev,
        "approx_kl": float(log["approx_kl"]), "clip_frac": float(log["clip_frac"]),
        "grad_norm": float(log["grad_norm"]), "ratio_p99": float(log["ratio_p99"]),
        "entropy": float(log["entropy"]), "exact_masked_kl_initial_to_updated": final_kl,
        "cuda_allocated_before_update_bytes": int(alloc_before),
        "cuda_reserved_before_update_bytes": int(reserved_before),
        "cuda_peak_allocated_bytes": int(peak_alloc),
        "cuda_peak_reserved_bytes": int(peak_reserved), "applied": bool(log.get("applied")),
        "outcome": "ok",
    }
    del trainer, policy, old_logps, new_logps
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--iter-index", type=int, default=50,
                    help="offset used in the PPO trainer's deterministic seed formula")
    ap.add_argument("--trainer-seed", type=int, default=940501)
    ap.add_argument("--batch-sizes", default="128,512,1024,2048,4096")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    ckpt = Path(args.ckpt)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    buffer_path = out / "rollout_buffer.pt"
    result_path = out / "benchmark.json"
    if buffer_path.exists():
        raise FileExistsError(f"refusing to reuse a stale buffer: {buffer_path}")

    n, collection = collect_once(args, ckpt, buffer_path)
    buf = C.load_buffer(buffer_path)
    if len(buf) != n or "entities" not in buf.tensors():
        raise AssertionError("saved hybrid buffer failed reload or lacks entities")
    print(f"[bench] fixed rollout: {len(buf)} decisions, entities max/p95="
          f"{collection['entity_count_max']}/{collection['entity_count_p95']:.0f}, "
          f"checkpoint_iter={collection['checkpoint_iter']}", flush=True)

    candidates: list[dict[str, Any]] = []
    for idx, raw in enumerate(str(args.batch_sizes).split(",")):
        minibatch = int(raw.strip())
        if minibatch <= 0:
            raise ValueError(f"invalid minibatch {raw!r}")
        try:
            result = run_candidate(args, ckpt, buf, minibatch, idx)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            result = {"minibatch_requested": minibatch, "samples": len(buf),
                      "outcome": "oom", "error": str(exc)}
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            result = {"minibatch_requested": minibatch, "samples": len(buf),
                      "outcome": "oom", "error": str(exc)}
        candidates.append(result)
        print(f"[bench] {json.dumps(result, ensure_ascii=False, sort_keys=True)}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    blob = {
        "checkpoint": collection["checkpoint"], "checkpoint_sha256": collection["checkpoint_sha256"],
        "collection": collection, "fixed_config": {
            "arch": "hybrid", "hybrid_m": 0, "hybrid_rope": False, "train_scope": "full",
            "critic": "vsep", "gamma": 0.99, "gae_lam": 1.0, "aux_lambda": 0.0,
            "position_source": "catalog", "board_dtype": "fp16", "epochs": 1,
            "lr": 3e-4, "clip": 0.2, "ent_coef": 0.01, "trainer_seed": args.trainer_seed,
        },
        "candidates": candidates,
    }
    result_path.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] result → {result_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
