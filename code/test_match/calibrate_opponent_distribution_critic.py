"""Offline calibration of the deployed G99 Vsep critic on archived C002 games.

This is an opt-in research tool. It does not modify production defaults. It
replays source action logs through the C++ facade, creates per-seat discounted
future HP-increment labels, then fine-tunes only the existing Vsep value head.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "code", ROOT / "code" / "cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402
from my_ai.az_intent.critic_leaf import CriticLeaf, hp_diff  # noqa: E402
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent.ppo_v3 import compute_returns  # noqa: E402
from my_ai.az_intent.ppo_v3_train import load_ckpt  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

GAMMA = 0.99
STRIDE = 4
BASE_CKPT = ROOT / "checkpoints" / "ppo_e3_vsep_g99_tierandom_iter0050.pt"
LABEL = "az_bridge_ai_m52_criticleaf"
ACTION_RE = re.compile(r"^\s*(?:\d+:\s*)?\[round (\d+)\] p([01])\([^)]*\).*? -> \[(.*)\]$")
OP_RE = re.compile(r"Operation\(op_type=<OperationType\.\w+: (\d+)>, arg0=(-?\d+), arg1=(-?\d+)\)")
RESULT_RE = re.compile(
    r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) winner_side=(\S+) "
    r"verdict=(\S+) engine_winner=(\S+) rounds=(\d+) terminal=(\w+) "
    r"base_hp=(-?\d+),(-?\d+).*?illegal=(\d+)"
)
SOURCES = (
    ("runnerup", ROOT / "match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16", 7, 14),
    ("runnerup", ROOT / "match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203", 15, 22),
    ("champion", ROOT / "match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203", 15, 30),
)
SPLIT_SEEDS = {
    "train": {"runnerup": set(range(7, 13)), "champion": set(range(23, 29))},
    "validation": {"runnerup": {13, 14}, "champion": {29, 30}},
    "reserved": {"runnerup": set(range(15, 23)), "champion": set(range(15, 23))},
}


def _parse_log(path: Path, opponent: str, lo: int, hi: int) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = list(RESULT_RE.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one RESULT in {path}, got {len(matches)}")
    m = matches[0]
    seed, p0, p1, winner, winner_side, verdict, engine_winner, rounds, terminal, hp0, hp1, illegal = m.groups()
    seed, rounds = int(seed), int(rounds)
    if not lo <= seed <= hi:
        raise ValueError(f"seed {seed} outside declared range {lo}..{hi}: {path}")
    if (p0 == LABEL) == (p1 == LABEL):
        raise ValueError(f"expected exactly one C002 side in {path.name}: {p0}, {p1}")
    c002_player = 0 if p0 == LABEL else 1
    if verdict != "engine" or terminal != "True" or int(illegal) != 0:
        raise ValueError(f"not a complete legal engine result in {path.name}: {m.group(0)}")
    actions: dict[tuple[int, int], list[Operation]] = {}
    for line in text.splitlines():
        am = ACTION_RE.match(line)
        if am is None:
            continue
        rnd, player, raw = int(am[1]), int(am[2]), am[3]
        operations = [Operation(OperationType(int(kind)), int(a0), int(a1))
                      for kind, a0, a1 in OP_RE.findall(raw)]
        if raw.strip() and not operations:
            raise ValueError(f"unparsed operation text in {path.name} r{rnd} p{player}: {raw}")
        key = (rnd, player)
        if key in actions:
            raise ValueError(f"duplicate action row {key} in {path.name}")
        actions[key] = operations
    expected = {(rnd, p) for rnd in range(rounds) for p in (0, 1)}
    if set(actions) != expected:
        missing = sorted(expected - set(actions))[:5]
        extra = sorted(set(actions) - expected)[:5]
        raise ValueError(f"incomplete action trace {path.name}: missing={missing}, extra={extra}")
    return {
        "path": path, "opponent": opponent, "seed": seed, "c002_player": c002_player,
        "winner": winner, "winner_side": winner_side, "engine_winner": int(engine_winner),
        "rounds": rounds, "terminal": True, "base_hp": [int(hp0), int(hp1)],
        "c002_win": winner_side == f"p{c002_player}", "actions": actions,
    }


def _inventory() -> list[dict[str, Any]]:
    games = []
    for opponent, folder, lo, hi in SOURCES:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        files = sorted(folder.glob("*.log"), key=lambda p: p.name)
        for path in files:
            rec = _parse_log(path, opponent, lo, hi)
            seed = int(rec["seed"])
            split = next((name for name, groups in SPLIT_SEEDS.items()
                          if seed in groups[opponent]), None)
            if split is None:
                raise ValueError(f"source seed lacks frozen split: {opponent}/{seed}")
            rec["split"] = split
            games.append(rec)
    ids = [(g["opponent"], g["seed"], g["c002_player"]) for g in games]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate opponent/seed/C002-seat source game")
    counts = {s: sum(g["split"] == s for g in games) for s in SPLIT_SEEDS}
    expected = {"train": 24, "validation": 8, "reserved": 32}
    if counts != expected:
        raise ValueError(f"frozen source inventory counts drifted: {counts} != {expected}")
    return games


def _diffs_by_seat(states: list[dict[int, GameStateFacade]], terminal_state: GameStateFacade):
    terminal_d = [hp_diff(terminal_state, p) for p in (0, 1)]
    returns: list[np.ndarray] = []
    for player in (0, 1):
        seq = [hp_diff(st[player], player) for st in states]
        rewards = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
        rewards.append(terminal_d[player] - seq[-1])
        target = np.zeros(len(seq), dtype=np.float64)
        g = 0.0
        for i in range(len(seq) - 1, -1, -1):
            g = rewards[i] + GAMMA * g
            target[i] = g
        returns.append(target)
    return returns


def _extract_game(rec: dict[str, Any], feat: FeatureExtractor, *, stride: int):
    actions = rec["actions"]
    rounds = int(rec["rounds"])
    state = GameStateFacade.initial(seed=int(rec["seed"]), cold_handle_rule_illegal=False)
    decisions: list[dict[int, GameStateFacade]] = []
    sampled: list[tuple[int, int, dict[str, np.ndarray]]] = []
    dry_mismatch_count = 0
    checked_ops = 0
    for rnd in range(rounds):
        if state.terminal or int(state.round_index) != rnd:
            raise RuntimeError(f"source round/state drift before round {rnd} in {rec['path'].name}")
        side_states = {0: state.clone()}
        if rnd % stride == 0:
            obs = feat.encode_observation(state, 0, np.zeros(96, dtype=np.float32))
            sampled.append((rnd, 0, {k: np.asarray(obs[k], dtype=np.float32) for k in ("board", "stats")}))
        for side in (0, 1):
            if side == 1:
                side_states[1] = state.clone()
                if rnd % stride == 0:
                    obs = feat.encode_observation(state, 1, np.zeros(96, dtype=np.float32))
                    sampled.append((rnd, 1, {k: np.asarray(obs[k], dtype=np.float32) for k in ("board", "stats")}))
            ops = actions[(rnd, side)]
            pending: list[Operation] = []
            for op in ops:
                dry_ok = state.can_apply_operation(side, op, pending=pending)
                cold_check = getattr(state._g, "can_apply_cold", None)
                if cold_check is not None:
                    triple = [int(op.op_type), int(op.arg0), int(op.arg1)]
                    pending_raw = [[int(x.op_type), int(x.arg0), int(x.arg1)] for x in pending]
                    cold_ok = bool(cold_check(side, triple, pending_raw))
                    if dry_ok != cold_ok:
                        dry_mismatch_count += 1
                    if not cold_ok:
                        raise RuntimeError(f"cold-illegal replay op {triple} in {rec['path'].name} r{rnd} p{side}")
                elif not dry_ok:
                    raise RuntimeError(f"illegal replay op {op} in {rec['path'].name} r{rnd} p{side}")
                pending.append(op)
            if ops:
                accepted = state._g.apply_operation_list(
                    side, [[int(op.op_type), int(op.arg0), int(op.arg1)] for op in ops])
                accepted_count = int(accepted[1]) if isinstance(accepted, tuple) else len(ops)
                if accepted_count != len(ops):
                    raise RuntimeError(f"engine accepted only {accepted_count}/{len(ops)} source ops "
                                       f"in {rec['path'].name} r{rnd} p{side}")
                checked_ops += accepted_count
                state._cache.clear()
        decisions.append(side_states)
        state.advance_round()
        if state.terminal:
            if rnd != rounds - 1:
                raise RuntimeError(f"source ended early at r{rnd}, log says {rounds}: {rec['path'].name}")
            break
    if not state.terminal or int(state.round_index) != rounds:
        raise RuntimeError(f"source did not reproduce terminal round {rounds}: {rec['path'].name} got {state.round_index}")
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    if hp != rec["base_hp"] or int(state.winner) != int(rec["engine_winner"]):
        raise RuntimeError(f"terminal mismatch {rec['path'].name}: replay hp/winner={hp}/{state.winner}, log={rec['base_hp']}/{rec['engine_winner']}")
    returns = _diffs_by_seat(decisions, state)
    row_by_key = {(rnd, side): (obs, float(returns[side][rnd]))
                  for rnd, side, obs in sampled}
    # Preserve state features only at fixed absolute rounds; labels use every decision.
    boards, stats, targets, opponents, seeds, players, round_ids, game_ids = [], [], [], [], [], [], [], []
    for rnd, side, obs in sampled:
        _, target = row_by_key[(rnd, side)]
        if obs["stats"].shape != (42,):
            raise ValueError(f"deployment stats dimension drift in {rec['path'].name}: {obs['stats'].shape}")
        boards.append(obs["board"])
        stats.append(obs["stats"])
        targets.append(target)
        opponents.append(0 if rec["opponent"] == "runnerup" else 1)
        seeds.append(int(rec["seed"]))
        players.append(side)
        round_ids.append(rnd)
        game_ids.append(rec["path"].stem)
    return {
        "board": np.asarray(boards, dtype=np.float32),
        "stats": np.asarray(stats, dtype=np.float32),
        "target": np.asarray(targets, dtype=np.float32),
        "opponent": np.asarray(opponents, dtype=np.int8),
        "seed": np.asarray(seeds, dtype=np.int32),
        "player": np.asarray(players, dtype=np.int8),
        "round": np.asarray(round_ids, dtype=np.int16),
        "game": np.asarray(game_ids, dtype="U16"),
        "replayed_rounds": rounds,
        "replayed_hp": hp,
        "replayed_winner": int(state.winner),
        "dry_vs_cold_legality_mismatches": dry_mismatch_count,
        "engine_accepted_ops": checked_ops,
    }


def _returns_self_check() -> None:
    rewards = np.asarray([1.5, -2.0, 3.25], dtype=np.float64)
    manual = np.zeros(3, dtype=np.float64)
    g = 0.0
    for i in range(2, -1, -1):
        g = float(rewards[i]) + GAMMA * g
        manual[i] = g
    cols = {"reward": rewards, "game_id": np.zeros(3, dtype=np.int64),
            "seat": np.zeros(3, dtype=np.int64)}
    actual = compute_returns(cols, gamma=GAMMA, lam=1.0).cpu().numpy()
    if not np.array_equal(actual, manual):
        raise AssertionError(f"manual return differs from PPO compute_returns: {manual} != {actual}")
    print(f"[selfcheck] return_index=exact gamma={GAMMA} r0={manual[0]:.8f}", flush=True)


def _leaf_equation_self_check() -> None:
    class _DummyPolicy:
        value_head = object()

        @staticmethod
        def forward_value(_obs):
            import torch
            return torch.tensor([2.0], dtype=torch.float32)

    class _DummyState:
        def __init__(self, *, terminal=False):
            self.bases = [type("B", (), {"hp": 12})(), type("B", (), {"hp": 7})()]
            self.round_index = 13
            self.terminal = terminal

    class _DummyFeatures:
        @staticmethod
        def encode_observation(_state, _player, _context):
            return {"board": np.zeros((28, 19, 19), dtype=np.float32),
                    "stats": np.zeros(42, dtype=np.float32)}

    leaf = _DummyState(terminal=False)
    critic = CriticLeaf(_DummyPolicy(), _DummyFeatures(), ckpt="selfcheck", gamma=GAMMA)
    expected = 5.0 + (GAMMA ** 3) * 2.0
    actual = float(critic.values([leaf], 0, root_round=10)[0])
    terminal = float(critic.values([_DummyState(terminal=True)], 0, root_round=10)[0])
    if abs(actual - expected) > 1e-6 or terminal != 5.0:
        raise AssertionError(f"leaf equation mismatch: nonterminal={actual}/{expected}, terminal={terminal}")
    print(f"[selfcheck] leaf_equation=exact nonterminal={actual:.8f} terminal_hp=5.0", flush=True)


def _write_inventory(games: list[dict[str, Any]], out_dir: Path) -> None:
    safe = [{k: g[k] for k in ("opponent", "seed", "c002_player", "split", "rounds", "base_hp", "c002_win")}
            | {"path": str(g["path"].relative_to(ROOT))} for g in games]
    (out_dir / "source_inventory.json").write_text(json.dumps(safe, indent=2), encoding="utf-8")


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    err = pred - y
    var = float(np.mean((y - np.mean(y)) ** 2)) if len(y) else float("nan")
    return {"n": int(len(y)), "mse": float(np.mean(err * err)),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(1.0 - np.mean(err * err) / var) if var > 0 else float("nan")}


def _predict(policy, board: np.ndarray, stats: np.ndarray, *, device: str = "cpu") -> np.ndarray:
    import torch

    policy.eval()
    vals = []
    with torch.no_grad():
        for start in range(0, len(board), 256):
            b = torch.from_numpy(board[start:start + 256]).to(device=device, dtype=torch.float32)
            s = torch.from_numpy(stats[start:start + 256]).to(device=device, dtype=torch.float32)
            vals.append(policy.forward_value({"board": b, "stats": s}).detach().cpu().numpy().reshape(-1))
    return np.concatenate(vals).astype(np.float64) if vals else np.zeros(0, dtype=np.float64)


def _evaluation(rows: dict[str, np.ndarray], train: dict[str, np.ndarray], e3: np.ndarray,
                pred: np.ndarray) -> dict[str, Any]:
    y = rows["target"].astype(np.float64)
    train_y = train["target"].astype(np.float64)
    global_mean = float(train_y.mean())
    phase = np.where(rows["round"] < 128, 0, np.where(rows["round"] < 256, 1, 2))
    train_phase = np.where(train["round"] < 128, 0, np.where(train["round"] < 256, 1, 2))
    opp_names = {0: "runnerup", 1: "champion"}
    phase_names = {0: "early_0_127", 1: "mid_128_255", 2: "late_256_plus"}
    strat_mean = np.empty(len(y), dtype=np.float64)
    train_groups = {}
    for o in (0, 1):
        for ph in (0, 1, 2):
            vals = train_y[(train["opponent"] == o) & (train_phase == ph)]
            if not len(vals):
                raise RuntimeError(f"missing train-only mean cell: {opp_names[o]}/{phase_names[ph]}")
            train_groups[(o, ph)] = float(vals.mean())
    for i, (o, ph) in enumerate(zip(rows["opponent"], phase)):
        strat_mean[i] = train_groups[(int(o), int(ph))]
    metrics: dict[str, Any] = {"n": int(len(y)), "macro_opponent_mse": {}, "by_opponent": {},
                               "by_opponent_phase": {}, "train_baselines": {
                                   "global_mean": global_mean,
                                   "opponent_phase_means": {f"{opp_names[o]}:{phase_names[ph]}": v
                                                             for (o, ph), v in train_groups.items()},
                               }}
    values = {"prototype": pred, "e3": e3, "train_global_mean": np.full(len(y), global_mean),
              "train_opponent_phase_mean": strat_mean}
    for model, p in values.items():
        metrics["by_opponent"][model] = {}
        per_opp = []
        for o in (0, 1):
            mask = rows["opponent"] == o
            m = _metrics(y[mask], p[mask])
            metrics["by_opponent"][model][opp_names[o]] = m
            per_opp.append(m["mse"])
            metrics["by_opponent_phase"][model] = metrics["by_opponent_phase"].get(model, {})
            for ph in (0, 1, 2):
                pm = mask & (phase == ph)
                metrics["by_opponent_phase"][model][f"{opp_names[o]}:{phase_names[ph]}"] = _metrics(y[pm], p[pm])
        metrics["macro_opponent_mse"][model] = float(np.mean(per_opp))
    return metrics


def _seed_bootstrap(rows: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray, *, reps: int = 10000):
    rng = np.random.default_rng(903110)
    seeds = {}
    for opp_id in (0, 1):
        ids = sorted(int(s) for s in np.unique(rows["seed"][rows["opponent"] == opp_id]))
        if len(ids) < 2:
            raise ValueError(f"too few validation seed clusters for opponent {opp_id}: {ids}")
        # Each resampled unit contains both seats and all sampled rounds for one seed/opponent.
        diffs = []
        for seed in ids:
            m = (rows["seed"] == seed) & (rows["opponent"] == opp_id)
            diffs.append(float(np.mean((a[m] - rows["target"][m]) ** 2)
                               - np.mean((b[m] - rows["target"][m]) ** 2)))
        seeds["runnerup" if opp_id == 0 else "champion"] = {str(s): d for s, d in zip(ids, diffs)}
    dist = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        per_opp = []
        for key in ("runnerup", "champion"):
            vals = np.asarray(list(seeds[key].values()), dtype=np.float64)
            per_opp.append(float(np.mean(rng.choice(vals, size=len(vals), replace=True))))
        dist[i] = float(np.mean(per_opp))
    return {"estimand": "prototype MSE minus E3 MSE; equal opponent weight; resample seed clusters within opponent",
            "per_seed_cluster_mse_delta": seeds,
            "mean": float(np.mean(dist)), "ci95_percentile": [float(x) for x in np.quantile(dist, [0.025, 0.975])],
            "bootstrap_reps": reps, "seed": 903110}


def _direct_leaf_parity(policy, feat, sample_state: GameStateFacade, player: int) -> float:
    import torch

    critic = CriticLeaf(policy, feat, ckpt=str(BASE_CKPT), gamma=GAMMA, hp_scale=1.0)
    output = critic.values([sample_state], player, root_round=sample_state.round_index)[0]
    leaf_increment = float(output - hp_diff(sample_state, player))
    obs = feat.encode_observation(sample_state, player, np.zeros(96, dtype=np.float32))
    with torch.no_grad():
        direct = float(policy.forward_value({"board": torch.from_numpy(np.asarray(obs["board"], dtype=np.float32)),
                                             "stats": torch.from_numpy(np.asarray(obs["stats"], dtype=np.float32))}).item())
    delta = abs(leaf_increment - direct)
    if delta > 1e-5:
        raise AssertionError(f"E3 baseline differs from deployment CriticLeaf by {delta}")
    return delta


def _extract(games: list[dict[str, Any]], out_dir: Path, feat: FeatureExtractor, *, smoke: bool = False):
    bins: dict[str, list[dict[str, np.ndarray]]] = {"train": [], "validation": []}
    meta_rows = []
    selected_games = games
    if smoke:
        selected_games = []
        for split in ("train", "validation"):
            for opponent in ("runnerup", "champion"):
                candidate = next(g for g in games if g["split"] == split and g["opponent"] == opponent)
                selected_games.append(candidate)
    for rec in selected_games:
        if rec["split"] == "reserved":
            continue
        print(f"[replay] {rec['split']} {rec['opponent']} seed={rec['seed']} p{rec['c002_player']} "
              f"rounds={rec['rounds']} file={rec['path'].name}", flush=True)
        rows = _extract_game(rec, feat, stride=STRIDE)
        bins[rec["split"]].append(rows)
        meta_rows.append({"opponent": rec["opponent"], "seed": rec["seed"],
                          "c002_player": rec["c002_player"], "split": rec["split"],
                          "source": str(rec["path"].relative_to(ROOT)),
                          "rounds": rows["replayed_rounds"], "hp": rows["replayed_hp"],
                          "winner": rows["replayed_winner"], "sampled_rows": int(len(rows["target"])),
                          "engine_accepted_ops": rows["engine_accepted_ops"],
                          "dry_vs_cold_legality_mismatches": rows["dry_vs_cold_legality_mismatches"]})
    merged = {}
    for split, games_rows in bins.items():
        if games_rows:
            keys = ("board", "stats", "target", "opponent", "seed", "player", "round", "game")
            merged[split] = {k: np.concatenate([g[k] for g in games_rows], axis=0) for k in keys}
    if not smoke and (set(merged) != {"train", "validation"}):
        raise RuntimeError(f"missing train/validation rows: {merged.keys()}")
    return merged, meta_rows


def _train(base_policy, train: dict[str, np.ndarray], valid: dict[str, np.ndarray], out_dir: Path):
    import torch

    torch.manual_seed(20261210)
    np_rng = np.random.default_rng(20261210)
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("ODC_DEVICE", "cpu") == "cuda" else "cpu")
    base_policy.to(device)
    base_policy.eval()
    for param in base_policy.parameters():
        param.requires_grad_(False)
    for param in base_policy.value_head.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.Adam(base_policy.value_head.parameters(), lr=3e-4, weight_decay=0.0)
    train_y = train["target"].astype(np.float32)
    best = {"score": float("inf"), "epoch": 0, "state": None}
    history = []
    patience, stale = 10, 0
    epochs, batch_size = 80, 256
    for epoch in range(1, epochs + 1):
        base_policy.value_head.train()
        order = np_rng.permutation(len(train_y))
        train_losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            board = torch.from_numpy(train["board"][idx]).to(device=device, dtype=torch.float32)
            stats = torch.from_numpy(train["stats"][idx]).to(device=device, dtype=torch.float32)
            target = torch.from_numpy(train_y[idx]).to(device=device, dtype=torch.float32)
            pred = base_policy.value_head(board, stats)
            loss = torch.mean((pred - target) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        base_policy.eval()
        pred_valid = _predict(base_policy, valid["board"], valid["stats"], device=str(device))
        # Selection score is equal-weight runner-up/champion validation MSE.
        opp_losses = []
        for opp_id in (0, 1):
            m = valid["opponent"] == opp_id
            if not np.any(m):
                raise RuntimeError(f"validation has no rows for opponent={opp_id}")
            opp_losses.append(float(np.mean((pred_valid[m] - valid["target"][m]) ** 2)))
        score = float(np.mean(opp_losses))
        row = {"epoch": epoch, "train_mse": float(np.mean(train_losses)),
               "validation_macro_opponent_mse": score,
               "validation_runnerup_mse": opp_losses[0], "validation_champion_mse": opp_losses[1]}
        history.append(row)
        print(f"[train] epoch={epoch:03d} train_mse={row['train_mse']:.5f} "
              f"val_macro_mse={score:.5f} val_ru={opp_losses[0]:.5f} val_champ={opp_losses[1]:.5f}", flush=True)
        if score < best["score"] - 1e-8:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in base_policy.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"[train] early_stop epoch={epoch} patience={patience}", flush=True)
                break
    if best["state"] is None:
        raise RuntimeError("no best prototype checkpoint recorded")
    base_policy.load_state_dict(best["state"], strict=True)
    base_policy.eval()
    base_policy.to("cpu")
    return base_policy, {"best_epoch": best["epoch"], "best_validation_macro_mse": best["score"],
                         "epochs_run": len(history), "patience": patience, "max_epochs": epochs,
                         "batch_size": batch_size, "optimizer": "Adam(value_head only)",
                         "lr": 3e-4, "weight_decay": 0.0, "seed": 20261210,
                         "device": str(device), "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "all"), required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.setdefault("AZAI_FEAT_FIREABLE", "0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _returns_self_check()
    _leaf_equation_self_check()
    games = _inventory()
    _write_inventory(games, out_dir)
    print(f"[inventory] games={len(games)} split_counts="
          f"{json.dumps({s: sum(g['split']==s for g in games) for s in SPLIT_SEEDS})}", flush=True)
    feature_extractor = FeatureExtractor(max_actions=96)
    data, source_rows = _extract(games, out_dir, feature_extractor, smoke=args.phase == "smoke")
    if args.phase == "smoke":
        ckpt, meta = load_ckpt(str(BASE_CKPT), device="cpu")
        if ckpt.critic != "vsep" or abs(float(meta.get("gamma", GAMMA)) - GAMMA) > 1e-9:
            raise RuntimeError(f"unexpected baseline critic config: critic={ckpt.critic}, meta={meta}")
        # Smoke needs one live facade state from a just-replayed source for deployment parity.
        sample = next(g for g in games if g["split"] != "reserved")
        st = GameStateFacade.initial(seed=int(sample["seed"]), cold_handle_rule_illegal=False)
        parity = _direct_leaf_parity(ckpt, feature_extractor, st, sample["c002_player"])
        print(f"[smoke] replayed_games={len(source_rows)} direct_leaf_abs_error={parity:.3g} "
              f"vsep_params={ckpt.value_head.n_params()}", flush=True)
        print(f"[done] phase=smoke wall_s={time.perf_counter()-start:.2f}", flush=True)
        return

    train, valid = data["train"], data["validation"]
    print(f"[dataset] train_rows={len(train['target'])} validation_rows={len(valid['target'])} "
          f"round_stride={STRIDE} board={train['board'].shape[1:]} stats={train['stats'].shape[1]}", flush=True)
    np.savez_compressed(out_dir / "train_validation.npz", **{
        **{f"train_{k}": v for k, v in train.items()},
        **{f"validation_{k}": v for k, v in valid.items()},
    })
    (out_dir / "replay_manifest.json").write_text(json.dumps(source_rows, indent=2), encoding="utf-8")
    ckpt, ckpt_meta = load_ckpt(str(BASE_CKPT), device="cpu")
    if ckpt.critic != "vsep" or abs(float(ckpt_meta.get("gamma", GAMMA)) - GAMMA) > 1e-9:
        raise RuntimeError(f"baseline checkpoint mismatch: critic={ckpt.critic}, metadata={ckpt_meta}")
    # Confirm the frozen E3 network uses the identical deployment leaf equation and feature encoding.
    # Reconstruct one simple synthetic state and directly compare the future-V component.
    first_meta = source_rows[0]
    source_game = next(g for g in games if g["split"] == first_meta["split"] and
                       g["opponent"] == first_meta["opponent"] and g["seed"] == first_meta["seed"] and
                       g["c002_player"] == first_meta["c002_player"])
    st = GameStateFacade.initial(seed=int(source_game["seed"]), cold_handle_rule_illegal=False)
    parity = _direct_leaf_parity(ckpt, feature_extractor, st, source_game["c002_player"])
    print(f"[parity] baseline CriticLeaf future-V match abs_error={parity:.3g}", flush=True)
    e3_pred = _predict(ckpt, valid["board"], valid["stats"])
    base_eval = _evaluation(valid, train, e3_pred, e3_pred)
    (out_dir / "e3_baseline_metrics.json").write_text(json.dumps(base_eval, indent=2), encoding="utf-8")
    prototype, fit_info = _train(ckpt, train, valid, out_dir)
    proto_pred = _predict(prototype, valid["board"], valid["stats"])
    evaluation = _evaluation(valid, train, e3_pred, proto_pred)
    evaluation["prototype_minus_e3_seed_bootstrap"] = _seed_bootstrap(valid, proto_pred, e3_pred)
    macro = evaluation["macro_opponent_mse"]
    gate = (macro["prototype"] <= 0.95 * macro["e3"] and
            macro["prototype"] <= 0.95 * macro["train_global_mean"] and
            all(evaluation["by_opponent"]["prototype"][opp]["mse"] <=
                1.10 * evaluation["by_opponent"]["e3"][opp]["mse"]
                for opp in ("runnerup", "champion")))
    summary = {
        "task": "offline opponent-distribution value calibration; no matches/deployment change",
        "base_checkpoint": str(BASE_CKPT.relative_to(ROOT)), "base_checkpoint_sha256": hashlib.sha256(BASE_CKPT.read_bytes()).hexdigest(),
        "gamma": GAMMA, "gamma_target_index": "one factor per same-seat decision; terminal bootstrap zero",
        "deployment_equation": "hp_diff(leaf) + gamma^round_delta * V(leaf); nonterminal only",
        "sample_stride_absolute_round": STRIDE,
        "source_game_counts": {s: sum(g["split"] == s for g in games) for s in SPLIT_SEEDS},
        "source_row_counts": {s: int(len(data[s]["target"])) for s in ("train", "validation")},
        "source_games_replayed": source_rows,
        "fit": fit_info,
        "evaluation": evaluation,
        "predeclared_gate_passed": bool(gate),
        "predeclared_gate": "prototype macro-opponent validation MSE <=0.95x E3 and train-global-mean; neither opponent >1.10x E3",
        "limitation": "validation has four seed clusters (two/opponent); descriptive only; reserved 15-22 untouched for later C027 rank check",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    val_seed = np.column_stack((valid["seed"], valid["opponent"], valid["player"], valid["round"],
                                valid["target"], e3_pred, proto_pred)).astype(np.float64)
    np.save(out_dir / "validation_predictions.npy", val_seed)
    blob = torch.load(str(BASE_CKPT), map_location="cpu", weights_only=False)
    blob["policy_state"] = prototype.state_dict()
    blob["iter"] = "opponent_distribution_prototype_20261210"
    blob["log"] = {"source": "archived C002 vs runner-up/champion", "gamma": GAMMA,
                   "target": "future discounted same-seat HP-difference increments",
                   "best_epoch": fit_info["best_epoch"], "predeclared_gate_passed": bool(gate)}
    torch.save(blob, out_dir / "critic_prototype_vsep_g99.pt")
    print(f"[result] macro_mse prototype={macro['prototype']:.5f} e3={macro['e3']:.5f} "
          f"train_mean={macro['train_global_mean']:.5f} gate={gate}", flush=True)
    for model in ("prototype", "e3", "train_global_mean", "train_opponent_phase_mean"):
        print(f"[metrics] model={model} " + json.dumps(evaluation["by_opponent"][model], sort_keys=True), flush=True)
    print(f"[done] phase=all wall_s={time.perf_counter()-start:.2f} output={out_dir}", flush=True)


if __name__ == "__main__":
    main()
