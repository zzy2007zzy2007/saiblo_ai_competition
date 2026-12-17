"""SDK protocol AI for the joint PPO class/position leaf scorer."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "Ant-Game"):
    sys.path.insert(0, str(_p))

# Reuse the established PPO SDK framing, operation parser and state text codec.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_v3_ai as PPO  # noqa: E402


def _path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (REPO / p).resolve()


def _load_leaf(path: str, device: str):
    if not path:
        return None, "<zero-correction>"
    import torch
    from my_ai.az_intent.ppo_leaf_model import LeafScorer

    resolved = _path(path)
    blob = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or blob.get("format") not in ("ppo_leaf/1", "ppo_tree_leaf/1"):
        raise ValueError(f"unrecognized leaf checkpoint: {resolved}")
    if blob["format"] == "ppo_tree_leaf/1" and os.environ.get("AZAI_QUIET_PUCT") not in ("PQ16", "PQ128"):
        raise ValueError("tree leaf checkpoints require PQ16 or PQ128")
    net = LeafScorer(root_only=bool(blob.get("root_only", False)))
    net.load_state_dict(blob["model_state"], strict=True)
    net.to(torch.device(device)).eval()
    return net, str(resolved)


def _decision(net, actor, critic, feat, state, player: int, *, seed=0, counters=None):
    from my_ai.az_intent.ppo_leaf_collect import greedy_candidate, score_candidates
    from my_ai.az_intent.ppo_v3_pos import _pos_to_operation

    if os.environ.get("AZAI_QUIET_PUCT"):
        from my_ai.az_intent.quiet_prior import Config, search
        raw = os.environ["AZAI_QUIET_PUCT"]
        if net is not None and raw not in ("PQ16", "PQ128"):
            raise ValueError("leaf corrections are supported only for PQ16 and PQ128")
        if raw in ("PQ128", "Gold128"):
            cfg = Config(budget=128, gold_weight=3. if raw == "Gold128" else 0.)
        elif raw == "D5B32":
            cfg = Config(depth=5, budget=32)
        elif raw in ("Reply16", "Alt16", "ReplyD5B32", "Sample16", "Sample128", "Reply128"):
            from functools import partial
            from my_ai.az_intent.quiet_response import search_response
            if raw in ("Sample128", "Reply128"):
                cfg = Config(budget=128, limit_ms=2700)
                mode = "Sample16" if raw == "Sample128" else "Reply16"
            elif raw == "ReplyD5B32":
                cfg, mode = Config(depth=5, budget=32), "Reply16"
            else:
                cfg, mode = Config(), raw
            search = partial(search_response, mode=mode, seed=seed)
        elif raw in ("PQ16", "P16", "Q16", "none16"):
            cfg = Config(use_p="P" in raw, use_q="Q" in raw)
        else:
            cfg = Config(**json.loads(raw))
        kwargs = {} if net is None else {"net": net}
        menu, choice, stats = search(actor, critic, feat, state, player, cfg, **kwargs)
        if counters is not None:
            for key in ("expanded", "rounds", "replay", "opponent_calls", "opponent_moves",
                        "reply_draws", "repeat"):
                counters[key] = counters.get(key, 0) + stats.get(key, 0)
            counters["visits"] = counters.get("visits", 0) + sum(stats["visits"])
            counters["timeouts"] = counters.get("timeouts", 0) + int(stats["timeout"])
            counters["forced"] = counters.get("forced", 0) + int(menu["forced"])
        if os.environ.get("AZAI_QUIET_TRACE"):
            PPO._log("quiet=" + json.dumps(stats))
    else:
        menu, _board, _stats, _value, scores, _probs = score_candidates(
            net, actor, critic, state, int(player), feat, tau_class=1., tau_pos=.5)
        choice = greedy_candidate(menu, scores)
    triple = menu["ops"][choice]
    op = _pos_to_operation(triple)
    if op is not None and not state.can_apply_operation(int(player), op):
        raise RuntimeError(f"selected menu operation is illegal: choice={choice}, op={triple}")
    return [] if op is None else [op], int(menu["cls"][choice]), choice, len(menu["cls"])


def main() -> int:
    import torch
    from my_ai.az_intent.critic_leaf import load_critic_leaf
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.ppo_v3_pos import assert_cpp_engine, engine_tag

    torch.set_num_threads(int(os.environ.get("AZAI_PPO_LEAF_THREADS", "1")))
    io = PPO.ProtocolIO()
    init = io.recv_line()
    if init is None:
        PPO._log("!! missing init line")
        return 1
    player, seed = (int(v) for v in init.split())
    device = os.environ.get("AZAI_PPO_LEAF_DEVICE", "cpu").strip() or "cpu"
    actor_path = os.environ.get("AZAI_PPO_LEAF_ACTOR_CKPT",
                               "checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")
    critic_path = os.environ.get("AZAI_PPO_LEAF_CRITIC_CKPT",
                                 "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")
    leaf_path = os.environ.get("AZAI_PPO_LEAF_CKPT", "").strip()
    actor_path = str(_path(actor_path))
    critic_path = str(_path(critic_path))
    started = time.perf_counter()
    actor, actor_meta = PPO.load_policy_from_ckpt(actor_path, device=device)
    net, resolved_leaf = _load_leaf(leaf_path, device)
    feat = default_feat()
    critic = load_critic_leaf(ckpt=critic_path, feature_extractor=feat,
                              gamma=0.99, hp_scale=1.0, batch_size=64)
    # CriticLeaf's batch evaluator supplies CPU tensors; keep its frozen head on CPU.
    state = PPO.GameState.initial(seed=seed,
                                  cold_handle_rule_illegal=bool(getattr(PPO.MVS, "COLD_ILLEGAL", False)))
    assert_cpp_engine(state, what="ppo_leaf SDK init")
    PPO._log(f"init: player={player} seed={seed} engine={engine_tag(state)} "
             f"actor={actor_path} actor_iter={actor_meta.get('iter')} "
             f"critic={critic_path} leaf_ckpt={resolved_leaf} "
             f"leaf_iter={(torch.load(_path(leaf_path), map_location='cpu', weights_only=False).get('iter') if leaf_path else 'zero')} "
             f"quiet={os.environ.get('AZAI_QUIET_PUCT', 'off')} device={device} load_s={time.perf_counter()-started:.1f}")
    n_decisions = 0
    counters = {}
    mismatch = 0
    times = []
    try:
        while not state.terminal:
            if player == 0:
                t0 = time.perf_counter()
                ops, cls, choice, nmenu = _decision(net, actor, critic, feat, state, 0,
                                                   seed=seed, counters=counters)
                times.append(time.perf_counter() - t0)
                io.send_ops(ops)
                PPO.MVS.check_ops(state, 0, ops, PPO.ILLEGAL_STATS, seed=seed,
                                  round_index=int(state.round_index), tag="leaf_self", cold=False,
                                  log=PPO._log)
                state.apply_operation_list(0, ops)
                opp = io.recv_ops()
                if opp is None:
                    break
                PPO.MVS.check_ops(state, 1, opp, PPO.ILLEGAL_STATS, seed=seed,
                                  round_index=int(state.round_index), tag="opponent", cold=False,
                                  log=PPO._log)
                state.apply_operation_list(1, opp)
            else:
                opp = io.recv_ops()
                if opp is None:
                    break
                PPO.MVS.check_ops(state, 0, opp, PPO.ILLEGAL_STATS, seed=seed,
                                  round_index=int(state.round_index), tag="opponent", cold=False,
                                  log=PPO._log)
                state.apply_operation_list(0, opp)
                t0 = time.perf_counter()
                ops, cls, choice, nmenu = _decision(net, actor, critic, feat, state, 1,
                                                   seed=seed, counters=counters)
                times.append(time.perf_counter() - t0)
                io.send_ops(ops)
                PPO.MVS.check_ops(state, 1, ops, PPO.ILLEGAL_STATS, seed=seed,
                                  round_index=int(state.round_index), tag="leaf_self", cold=False,
                                  log=PPO._log)
                state.apply_operation_list(1, ops)
            n_decisions += 1
            if os.environ.get("AZAI_PPO_LEAF_TRACE", "0") == "1":
                PPO._log(f"decision={n_decisions} round={state.round_index} class={cls} "
                         f"choice={choice}/{nmenu} op={ops!r} score_s={times[-1]:.3f}")
            state.advance_round()
            expected = PPO.state_to_text(state)
            count = len(expected.split("\n")) - 1
            got = []
            for _ in range(count):
                line = io.recv_line()
                if line is None:
                    got = []
                    break
                got.append(line)
            if not got and not state.terminal:
                break
            if "\n".join(got) + "\n" != expected:
                mismatch += 1
    except BrokenPipeError:
        PPO._log("bridge closed pipe during normal game finish")
    finally:
        hp = [int(b.hp) for b in state.bases]
        summary = {"seed": seed, "player": player, "rounds": int(state.round_index),
                   "terminal": bool(state.terminal), "hp": hp, "decisions": n_decisions,
                   "mismatch": mismatch, "actor_ckpt": actor_path, "search": counters,
                   "critic_ckpt": critic_path, "leaf_ckpt": resolved_leaf,
                   "max_decision_s": max(times, default=0.),
                   "over_3s": sum(t >= 3. for t in times),
                   "mean_decision_s": (sum(times) / len(times) if times else None)}
        PPO._log("[summary] " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
