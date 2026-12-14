"""Independent, full-network PPO for conditional action positions (classes 0..20).

The class policy is a frozen E3 checkpoint. Collection reuses ppo_v3_collect's
engine, observation, class sampling, and two-seat reward accounting. The
position policy and its optimizer are independent of the class policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "Ant-Game", ROOT / "code", ROOT / "code" / "cpp_engine"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent import ppo_v3_collect as C  # noqa: E402
from my_ai.az_intent import ppo_v3_pos as P  # noqa: E402
from my_ai.az_intent import ppo_position_future as F  # noqa: E402
from my_ai.az_intent import live_progress  # noqa: E402 —— 采样实时进度（<run>/live.json）
from my_ai.az_intent.ppo_v3 import compute_returns  # noqa: E402
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402
from my_ai.az_intent.train_pos_rng import make_small_posnet  # noqa: E402

FORMAT = "ppo_independent_position/1"
FUTURE_FORMAT = "ppo_independent_position_future/1"
POSITION_CLASSES = frozenset(range(21))
# Rollout is CPU, update is CUDA. Their convolution kernels can disagree even
# at identical weights; keep the CPU logp as a diagnostic and cap this gap.
MAX_EPOCH0_LOGERR = 1e-2
_WORKER: dict[str, Any] = {}


def legal_position_ops(state: Any, player: int, cls: int) -> dict[tuple[int, int], Any]:
    """Enumerate actual C++-legal operations and require one op per map cell."""
    if cls not in POSITION_CLASSES:
        raise ValueError(f"class {cls} has no position")
    out: dict[tuple[int, int], Any] = {}
    if cls in range(17, 21):
        from SDK.backend.model import Operation
        from SDK.utils.constants import OperationType

        op_type = getattr(OperationType, P._SUPER_SCORE[cls][1])
        possible = (Operation(op_type, x, y) for x in range(19) for y in range(19))
    else:
        possible = P._random_candidate_ops(state, player, cls)
    for op in possible:
        if not state.can_apply_operation(int(player), op):
            continue
        if P._op_class(op) != cls:
            raise AssertionError(f"candidate class mismatch: {cls}, {op}")
        if cls in range(1, 17):
            tower = state.tower_by_id(int(op.arg0))
            if tower is None:
                raise AssertionError(f"missing tower id {op.arg0}")
            xy = (int(tower.x), int(tower.y))
        else:
            xy = (int(op.arg0), int(op.arg1))
        if not (0 <= xy[0] < 19 and 0 <= xy[1] < 19):
            raise AssertionError(f"out-of-board position {xy}")
        if xy in out and P._op_to_pos(out[xy]) != P._op_to_pos(op):
            raise RuntimeError(f"class {cls}, cell {xy} maps to multiple legal operations")
        out[xy] = op
    return out


def position_logp(logits: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    """Use the same mask/temperature in collection and PPO update."""
    if logits.shape[-2:] != (19, 19) or mask.shape[-2:] != (19, 19):
        raise ValueError("position logits and mask must end in (19,19)")
    flat = (logits / temperature).reshape(-1, 361)
    legal = mask.reshape(-1, 361).bool()
    if not bool(legal.any(dim=1).all()):
        raise ValueError("empty legal position mask")
    return torch.log_softmax(flat.masked_fill(~legal, -torch.inf), dim=-1)


def make_decider(net: torch.nn.Module, train_seat: int, temperature: float,
                 quiet_future: bool = False):
    def decide(state, player, cls, av, macro, board, generator):
        if player != train_seat or cls not in POSITION_CLASSES:
            op, snap = P.step_decision(state, player, cls, av=av, macro=macro)
            return op, snap, {"pos_active": False, "pos_train_seat": player == train_seat}
        candidates = legal_position_ops(state, player, cls)
        if not candidates:
            raise P.DecodeMismatchError(f"available class {cls} has no legal position")
        mask = np.zeros((19, 19), dtype=np.bool_)
        for xy in candidates:
            mask[xy] = True
        future = F.future_inputs(state, player) if quiet_future else None
        with torch.no_grad():
            board_t = torch.from_numpy(np.asarray(board, dtype=np.float32))[None]
            inputs = {k: torch.from_numpy(v[None]) for k, v in future.items()} if future else {}
            logits = net(board_t, **inputs)["action_map"][0, cls]
            logp = position_logp(logits[None], torch.from_numpy(mask)[None], temperature)[0]
            cell = int(torch.multinomial(logp.exp(), 1, generator=generator).item())
        xy = (cell // 19, cell % 19)
        chosen = candidates[xy]
        op, snap = P.step_decision(state, player, cls, av=av, macro=macro,
                                   pos_fn=lambda *_: P._op_to_pos(chosen))
        if P._op_to_pos(op) != P._op_to_pos(chosen):
            raise AssertionError("executed op differs from sampled position")
        extra = {"pos_active": True, "pos_train_seat": True,
                           "pos_class": cls, "pos_xy": xy,
                           "pos_legal_mask": mask, "pos_logp_old": float(logp[cell]),
                           "pos_n_legal": len(candidates)}
        if future is not None:
            extra.update(future)
        return op, snap, extra
    return decide


def _worker_init(class_ckpt: str, aux_lam: float, temperature: float):
    torch.set_num_threads(1)
    policy, _ = load_ckpt(class_ckpt, device="cpu")
    policy.eval()
    policy.requires_grad_(False)
    aux = C.AuxReward(lam=aux_lam) if aux_lam else None
    _WORKER.update(policy=policy, aux=aux, temperature=temperature)


def _collect_job(job):
    (seed, game_id, train_seat, pos_state, max_rounds, record_replay,
     quiet_future, future_variant) = job
    net = (F.make_position_net(future=True, variant=future_variant) if quiet_future
           else make_small_posnet(dropout=0.0))
    net.load_state_dict(pos_state, strict=True)
    net.eval()
    stats: dict[str, Any] = {}
    rows = C.collect_game_policy(
        _WORKER["policy"], seed, game_id=game_id, max_rounds=max_rounds,
        aux=_WORKER["aux"], stats_out=stats, board_dtype="fp16",
        position_decider=make_decider(net, train_seat, _WORKER["temperature"], quiet_future),
        record_replay=record_replay)
    return rows, stats


def _collect_job_idx(pair):
    """`(idx, job)` → `(idx, _collect_job(job))`（顶层函数，可 pickle；给 imap_unordered 用）。"""
    idx, job = pair
    return int(idx), _collect_job(job)


def position_advantages(rows: list[dict], gamma: float, aux_lam: float,
                        shrink: float) -> tuple[torch.Tensor, dict[str, Any]]:
    rewards = torch.tensor([float(r["reward"]) + aux_lam * float(r["q_center"])
                            for r in rows], dtype=torch.float64)
    cols = {"reward": rewards,
            "seat": torch.tensor([r["seat"] for r in rows]),
            "game_id": torch.tensor([r["game_id"] for r in rows])}
    returns = compute_returns(cols, gamma=gamma)
    active = torch.tensor([bool(r["pos_active"]) for r in rows])
    classes = torch.tensor([int(r.get("pos_class", -1)) for r in rows])
    raw = returns[active]
    if not len(raw):
        raise RuntimeError("rollout has no position decisions")
    labels = classes[active]
    global_mean = raw.mean()
    adv = raw.clone()
    summary: dict[str, Any] = {}
    for cls in range(21):
        take = labels == cls
        n = int(take.sum())
        if n:
            mean = raw[take].mean()
            baseline = (n * mean + shrink * global_mean) / (n + shrink)
            adv[take] -= baseline
            summary[str(cls)] = {"n": n, "raw_mean": float(mean),
                                 "raw_std": float(raw[take].std(unbiased=False)),
                                 "adv_mean": float(adv[take].mean())}
        else:
            summary[str(cls)] = {"n": 0, "trained": False}
    return adv.float(), summary


def update_position(net: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    rows: list[dict], *, gamma: float, aux_lam: float, shrink: float,
                    temperature: float, clip: float, ent_coef: float, epochs: int,
                    minibatch: int, device: str) -> dict[str, Any]:
    active_rows = [r for r in rows if r["pos_active"]]
    adv, by_class = position_advantages(rows, gamma, aux_lam, shrink)
    board = torch.from_numpy(np.stack([r["board"] for r in active_rows])).to(device=device, dtype=torch.float32)
    cls = torch.tensor([r["pos_class"] for r in active_rows], device=device, dtype=torch.long)
    cell = torch.tensor([r["pos_xy"][0] * 19 + r["pos_xy"][1] for r in active_rows],
                        device=device, dtype=torch.long)
    mask = torch.from_numpy(np.stack([r["pos_legal_mask"] for r in active_rows])).to(device)
    rollout_old = torch.tensor([r["pos_logp_old"] for r in active_rows], device=device)
    adv = adv.to(device)
    net.eval()  # dropout/BN state must agree between single-state rollout and batches
    quiet_future = isinstance(net, F.FuturePositionNet)

    def forward_rows(indices: torch.Tensor) -> torch.Tensor:
        future = {}
        if quiet_future:
            # Future tensors are large; keep them in the rows on CPU and stage only
            # this minibatch on the accelerator.
            rows_ix = indices.detach().cpu().tolist()
            for key in ("future_board", "future_stats", "future_valid"):
                future[key] = torch.from_numpy(np.stack([active_rows[i][key] for i in rows_ix])).to(device)
        output = net(board[indices], **future)
        return output["action_map"][torch.arange(len(indices), device=device), cls[indices]]

    at = torch.empty(len(cls), device=device)
    with torch.no_grad():
        if quiet_future:
            for ix in torch.arange(len(cls), device=device).split(minibatch):
                logits = forward_rows(ix)
                at[ix] = position_logp(logits, mask[ix], temperature).gather(1, cell[ix, None])[:, 0]
        else:
            # Preserve the legacy board-only path, including its single full-batch
            # epoch-zero check and therefore its exact normalization behavior.
            logits = net(board)["action_map"][torch.arange(len(cls), device=device), cls]
            at = position_logp(logits, mask, temperature).gather(1, cell[:, None])[:, 0]
        initial_error = float((at - rollout_old).abs().max())
    if initial_error > MAX_EPOCH0_LOGERR:
        raise RuntimeError(f"position ratio@epoch0 mismatch: max |new-old logp|={initial_error:.6g}")
    # PPO updates run on this device. Use its pre-update distribution as the
    # denominator so epoch 0 starts at ratio=1; the CPU behavior gap is checked above.
    old = at.detach()
    metrics = {"n_position": len(active_rows), "ratio_epoch0_logerr": initial_error,
               "by_class": by_class}
    kl_values, ent_values, clip_values = [], [], []
    for epoch in range(epochs):
        for ix in torch.randperm(len(cls), device=device).split(minibatch):
            scores = forward_rows(ix)
            logp = position_logp(scores, mask[ix], temperature)
            taken = logp.gather(1, cell[ix][:, None])[:, 0]
            ratio = (taken - old[ix]).exp()
            surrogate = torch.minimum(ratio * adv[ix],
                                      ratio.clamp(1 - clip, 1 + clip) * adv[ix])
            prob = logp.exp()
            entropy = -(prob * torch.where(torch.isfinite(logp), logp,
                                           torch.zeros_like(logp))).sum(dim=1).mean()
            loss = -surrogate.mean() - ent_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            kl_values.append(float((old[ix] - taken).mean().detach()))
            ent_values.append(float(entropy.detach()))
            clip_values.append(float(((ratio - 1).abs() > clip).float().mean().detach()))
    metrics.update(approx_kl=float(np.mean(kl_values)), entropy=float(np.mean(ent_values)),
                   clip_frac=float(np.mean(clip_values)))
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--class-ckpt", default=str(ROOT / "checkpoints/ppo_e3_s1hp_mlp_iter0150.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "training_history/ppo_independent_position"))
    ap.add_argument("--resume", default="", help="resume a position checkpoint; --iters is total target")
    ap.add_argument("--quiet-future", action="store_true",
                    help="train the frozen-base position model with silent future observations")
    ap.add_argument("--future-variant", choices=("linear", "conv3d"), default="linear",
                    help="silent-future spatial encoder variant (default: linear)")
    ap.add_argument("--init-position", default="",
                    help="old position checkpoint used to initialize the frozen base for --quiet-future")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--games-per-iter", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=C.DEFAULT_MAX_ROUNDS)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--aux-lambda", type=float, default=0.1)
    ap.add_argument("--class-baseline-shrink", type=float, default=8.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--save-replays", action="store_true",
                    help="save one RPLS shard per iter under <out-dir>/replays (default off)")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if not (1 <= args.workers <= 12 and args.games_per_iter >= args.workers):
        ap.error("workers must be 1..12 and games-per-iter >= workers")
    if not args.quiet_future and args.future_variant != "linear":
        ap.error("--future-variant conv3d requires --quiet-future")
    if args.temperature <= 0 or args.class_baseline_shrink < 0 or not (0 < args.clip < 1):
        ap.error("invalid temperature, shrink, or PPO clip")
    if not Path(args.class_ckpt).is_file():
        ap.error(f"missing class checkpoint: {args.class_ckpt}")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.environ["PYTHONIOENCODING"] = "utf-8"  # Windows spawn workers print Unicode diagnostics
    os.environ["AZAI_PPO_V3_COIN_SHAPE_BETA"] = "0"
    os.environ["AZAI_PPO_V3_BAN_CLASSES"] = ""
    os.environ["AZAI_PPO_V3_AUX_LAMBDA"] = str(args.aux_lambda)
    os.environ["AZAI_PPO_V3_BAN_DOWNGRADE_BUILDING"] = "0"
    os.environ["AZAI_PPO_V3_POS_RERANK"] = "0"
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"
    for key in ("AZAI_PPO_V3_POS_SOURCE_BUILD", "AZAI_PPO_V3_POS_SOURCE_LIGHT",
                "AZAI_PPO_V3_POS_SOURCE_DOWNGRADE", "AZAI_PPO_V3_POS_SOURCE_UPGRADE"):
        os.environ.pop(key, None)
    class_hash = hashlib.sha256(Path(args.class_ckpt).read_bytes()).hexdigest()
    class_blob = torch.load(args.class_ckpt, map_location="cpu", weights_only=False)
    macro = tuple(int(c) for c in class_blob["spec"]["macro"])
    ckpt_format = FUTURE_FORMAT if args.quiet_future else FORMAT
    net = (F.make_position_net(future=True, variant=args.future_variant) if args.quiet_future
           else make_small_posnet(dropout=0.0)).to(args.device).eval()
    if args.quiet_future and not args.resume:
        if not args.init_position:
            ap.error("--quiet-future requires --init-position for a cold start")
        if not Path(args.init_position).is_file():
            ap.error(f"missing initial position checkpoint: {args.init_position}")
        init_blob = torch.load(args.init_position, map_location="cpu", weights_only=False)
        if init_blob.get("format") != FORMAT:
            ap.error(f"--init-position must be a {FORMAT} checkpoint")
        initial_net = F.load_position_checkpoint(args.init_position, device="cpu")
        net.base.load_state_dict(initial_net.state_dict(), strict=True)
        del initial_net
    if args.quiet_future:
        for param in net.base.parameters():
            param.requires_grad_(False)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"class_sha256": class_hash, "format": ckpt_format}
    start_iter = 1
    if args.resume:
        previous = torch.load(args.resume, map_location=args.device, weights_only=False)
        if previous.get("format") != ckpt_format:
            raise ValueError("resume checkpoint has the wrong format")
        old_cfg = previous["config"]
        controlled = ("class_sha256", "seed", "games_per_iter", "max_rounds", "gamma",
                      "aux_lambda", "class_baseline_shrink", "temperature", "clip",
                      "ent_coef", "lr", "epochs", "minibatch")
        changed = [k for k in controlled if old_cfg[k] != config[k]]
        if old_cfg.get("future_variant", "linear") != config["future_variant"]:
            changed.append("future_variant")
        if changed:
            raise ValueError(f"resume changes training distribution or optimizer: {changed}")
        if args.quiet_future:
            config["init_position"] = old_cfg.get("init_position", args.init_position)
        net.load_state_dict(previous["model_state"], strict=True)
        optimizer.load_state_dict(previous["optimizer_state"])
        if "torch_rng_state" not in previous:
            raise ValueError("resume checkpoint has no RNG state")
        torch.set_rng_state(previous["torch_rng_state"].cpu())
        if args.device.startswith("cuda") and previous.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in previous["cuda_rng_states"]])
        start_iter = int(previous["iter"]) + 1
    print(json.dumps({"config": config, "position_params": sum(p.numel() for p in net.parameters())},
                     ensure_ascii=False), flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_worker_init,
                  initargs=(args.class_ckpt, args.aux_lambda, args.temperature)) as pool, \
            (out / "train.jsonl").open("a" if args.resume else "w", encoding="utf-8") as log:
        for iteration in range(start_iter, args.iters + 1):
            state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            jobs = [(args.seed + (iteration - 1) * args.games_per_iter + i,
                     (iteration - 1) * args.games_per_iter + i, i % 2, state, args.max_rounds,
                     bool(args.save_replays), bool(args.quiet_future), args.future_variant)
                    for i in range(args.games_per_iter)]
            # 采样阶段实时进度（看板读 <run>/live.json 显示"本轮采样 12/32 局"）。
            # 用 imap_unordered 拿"完成一局就回调"，再按 job 下标复位 ⇒ `results` 与
            # `pool.map` **顺序完全一致**（训练语义零变化）。
            live = out / "live.json"
            trk = live_progress.Tracker(live, iter=iteration, total=len(jobs))
            results = [None] * len(jobs)
            for idx, res in pool.imap_unordered(_collect_job_idx, list(enumerate(jobs))):
                results[idx] = res
                n_rows = len(res[0]) if res and res[0] else 0
                trk.advance(1, n_rows)
            trk.finish("update")        # 写 phase=update 并停掉心跳
            if args.save_replays:
                replay_stats = [st for _game_rows, st in results]
                replay_path = C.write_replay_shard(
                    replay_stats, out, iter_index=iteration, run_name=out.name,
                    config_id=("ppo_independent_position_future;pos=s1hp" if args.quiet_future
                               else "ppo_independent_position;pos=s1hp"),
                    notes=f"max_rounds={int(args.max_rounds)}")
                if replay_path is None:
                    raise RuntimeError(f"--save-replays enabled but iter {iteration} returned no replays")
                for _st in replay_stats:
                    _st.pop("replay", None)
                print(f"[position] replay shard -> {replay_path}", flush=True)
            rows = [r for game_rows, _ in results for r in game_rows]
            metrics = update_position(net, optimizer, rows, gamma=args.gamma,
                                      aux_lam=args.aux_lambda,
                                      shrink=args.class_baseline_shrink,
                                      temperature=args.temperature, clip=args.clip,
                                      ent_coef=args.ent_coef, epochs=args.epochs,
                                      minibatch=args.minibatch, device=args.device)
            own = [r for r in rows if r["pos_train_seat"]]
            for slot, cls in enumerate(macro):
                if cls in POSITION_CLASSES:
                    metrics["by_class"][str(cls)].update(
                        available=sum(bool(r["avail_mask"][slot]) for r in own),
                        selected=sum(r["cls"] == cls for r in own))
            metrics.update(iter=iteration, games=len(results), decisions=len(rows),
                           train_seat_hist=dict(Counter(r["seat"] for r in rows if r["pos_active"])),
                           illegal=sum(st["illegal"] for _, st in results),
                           hp_final=[st["hp_final"] for _, st in results],
                           r_env_abs=sum(st["r_env_abs_sum"] for _, st in results),
                           aux_abs=sum(st["aux_abs_sum"] for _, st in results))
            line = json.dumps(metrics, ensure_ascii=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            torch.save({"format": ckpt_format,
                        "model_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(), "config": config,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_states": (torch.cuda.get_rng_state_all()
                                            if args.device.startswith("cuda") else None),
                        "iter": iteration, "metrics": metrics}, out / f"iter{iteration:04d}.pt")
    live_progress.clear(out / "live.json")      # 跑完就把实时进度删掉（看板立刻不显示那张卡）
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
