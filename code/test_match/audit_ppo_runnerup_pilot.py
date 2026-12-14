"""Read-only preflight for the paired eight-iteration PPO pilot arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {
    "iters": 8, "games_per_iter": 8, "runnerup_games_per_iter": 2,
    "update_decisions_per_iter": 2048, "update_sample_n": 2048,
    "update_sample_n_seat0": 1024, "update_sample_n_seat1": 1024,
    "update_optimizer_steps": 16, "epochs": 4, "n_minibatch": 512,
    "train_scope": "full", "arch": "small", "head_mlp": 64,
    "critic": "vsep", "gamma": 0.99, "gae_lam": 1.0,
    "lambda": 0.0, "lr": 1e-4, "pos_source": "s1hp",
    "engine": ["cpp_native"], "workers_max": 8, "base_seed": 740,
}
REQUIRED_GATES = ("ratio_epoch0", "clip_frac", "approx_kl", "ratio_p99", "entropy", "decoder")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fail(issues: list[str], message: str) -> None:
    issues.append(message)


def _as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _check_summary(summary: Any, arm: str, issues: list[str]) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        _fail(issues, f"{arm}: summary.json missing or not an object")
        return None
    for key in ("iters", "games_per_iter", "workers", "train_scope", "lambda"):
        if key not in summary:
            _fail(issues, f"{arm}: summary missing {key}")
    if summary.get("iters") != EXPECTED["iters"]:
        _fail(issues, f"{arm}: summary iters={summary.get('iters')!r}, expected 8")
    if summary.get("games_per_iter") != EXPECTED["games_per_iter"]:
        _fail(issues, f"{arm}: summary games_per_iter={summary.get('games_per_iter')!r}, expected 8")
    workers = _as_int(summary.get("workers"))
    if not 1 <= workers <= EXPECTED["workers_max"]:
        _fail(issues, f"{arm}: summary workers={summary.get('workers')!r}, expected 1..8")
    if summary.get("train_scope") != EXPECTED["train_scope"]:
        _fail(issues, f"{arm}: summary train_scope={summary.get('train_scope')!r}")
    try:
        lambda_ok = math.isclose(float(summary.get("lambda")), EXPECTED["lambda"], abs_tol=1e-12)
    except (TypeError, ValueError):
        lambda_ok = False
    if not lambda_ok:
        _fail(issues, f"{arm}: summary lambda={summary.get('lambda')!r}, expected 0")
    if not str(summary.get("device", "")).lower().startswith("cuda:"):
        _fail(issues, f"{arm}: summary device is not CUDA: {summary.get('device')!r}")
    if summary.get("iters_with_failed_gate") != 0:
        _fail(issues, f"{arm}: summary reports failed gates={summary.get('iters_with_failed_gate')!r}")
    gates = summary.get("gates_all_pass")
    if not isinstance(gates, dict):
        _fail(issues, f"{arm}: summary missing gates_all_pass")
    else:
        for name in REQUIRED_GATES:
            if gates.get(name) != "PASS":
                _fail(issues, f"{arm}: summary gate {name}={gates.get(name)!r}, expected PASS")
        if gates.get("hold_pct") not in ("PASS", "N/A"):
            _fail(issues, f"{arm}: summary gate hold_pct={gates.get('hold_pct')!r}, expected PASS/N/A")
    return summary


def _check_record(rec: dict[str, Any], arm: str, iter_no: int,
                  expected_runnerups: int, issues: list[str]) -> dict[str, Any]:
    prefix = f"{arm} iter{iter_no}"
    if _as_int(rec.get("iter")) != iter_no:
        _fail(issues, f"{prefix}: record index is {rec.get('iter')!r}")
    checks = {
        "update_decisions_per_iter": EXPECTED["update_decisions_per_iter"],
        "update_sample_n": EXPECTED["update_sample_n"],
        "update_sample_n_seat0": EXPECTED["update_sample_n_seat0"],
        "update_sample_n_seat1": EXPECTED["update_sample_n_seat1"],
        "update_optimizer_steps": EXPECTED["update_optimizer_steps"],
        "epochs": EXPECTED["epochs"], "n_minibatch": EXPECTED["n_minibatch"],
        "train_scope": EXPECTED["train_scope"], "arch": EXPECTED["arch"],
        "head_mlp": EXPECTED["head_mlp"], "critic": EXPECTED["critic"],
        "pos_source": EXPECTED["pos_source"],
    }
    for key, value in checks.items():
        if rec.get(key) != value:
            _fail(issues, f"{prefix}: {key}={rec.get(key)!r}, expected {value!r}")
    for key in ("gamma", "gae_lam", "lambda", "lr"):
        try:
            ok = math.isclose(float(rec.get(key)), float(EXPECTED[key]), rel_tol=0, abs_tol=1e-12)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            _fail(issues, f"{prefix}: {key}={rec.get(key)!r}, expected {EXPECTED[key]}")
    if rec.get("engine") != EXPECTED["engine"]:
        _fail(issues, f"{prefix}: engine={rec.get('engine')!r}, expected cpp_native")
    if not str(rec.get("device", "")).lower().startswith("cuda:"):
        _fail(issues, f"{prefix}: update device is not CUDA: {rec.get('device')!r}")
    if _as_int(rec.get("update_sample_seed")) != EXPECTED["base_seed"] + iter_no:
        _fail(issues, f"{prefix}: sampler seed={rec.get('update_sample_seed')!r}, expected {740 + iter_no}")

    gates = rec.get("gates")
    if not isinstance(gates, dict):
        _fail(issues, f"{prefix}: missing per-iteration gates")
    else:
        for name in REQUIRED_GATES:
            if gates.get(name) is not True:
                _fail(issues, f"{prefix}: applicable gate {name}={gates.get(name)!r}")
        if gates.get("hold_pct") not in (None, True):
            _fail(issues, f"{prefix}: hold_pct gate unexpected value {gates.get('hold_pct')!r}")
        pass_count = sum(value is True for value in gates.values())
        if rec.get("gates_pass") != pass_count:
            _fail(issues, f"{prefix}: gates_pass={rec.get('gates_pass')!r}, counted {pass_count}")

    games = rec.get("single_seat_games")
    if not isinstance(games, list) or len(games) != EXPECTED["games_per_iter"]:
        _fail(issues, f"{prefix}: expected 8 single-seat game records")
        games = games if isinstance(games, list) else []
    if any(not isinstance(g, dict) for g in games):
        _fail(issues, f"{prefix}: malformed single-seat game row")
        games = [g for g in games if isinstance(g, dict)]
    seat_counts = {seat: sum(_as_int(g.get("train_seat")) == seat for g in games) for seat in (0, 1)}
    if seat_counts != {0: 4, 1: 4}:
        _fail(issues, f"{prefix}: learner seats are not balanced: {seat_counts}")
    runnerup_games = sum(str(g.get("opponent_policy", "")).lower() == "runnerup" for g in games)
    selfplay_games = sum(str(g.get("opponent_policy", "")).lower() == "selfplay" for g in games)
    if runnerup_games != expected_runnerups or selfplay_games != 8 - expected_runnerups:
        _fail(issues, f"{prefix}: opponents runnerup/selfplay={runnerup_games}/{selfplay_games}, "
              f"expected {expected_runnerups}/{8 - expected_runnerups}")
    nonterminal = [_as_int(g.get("seed")) for g in games if g.get("terminal") is not True]
    if nonterminal:
        _fail(issues, f"{prefix}: nonterminal games {nonterminal}")
    for game_index, game in enumerate(games):
        expected_seed = EXPECTED["base_seed"] * 1_000_000 + iter_no * 1_000 + game_index
        if _as_int(game.get("seed")) != expected_seed:
            _fail(issues, f"{prefix}: game {game_index} seed={game.get('seed')!r}, expected {expected_seed}")
        if _as_int(game.get("train_seat")) != game_index % 2:
            _fail(issues, f"{prefix}: game {game_index} train_seat={game.get('train_seat')!r}, "
                  f"expected {game_index % 2}")
        expected_policy = ("runnerup" if expected_runnerups == 2 and game_index < 2 else "selfplay")
        if str(game.get("opponent_policy", "")).lower() != expected_policy:
            _fail(issues, f"{prefix}: game {game_index} opponent={game.get('opponent_policy')!r}, "
                  f"expected {expected_policy}")
        if _as_int(game.get("training_decisions")) < 0:
            _fail(issues, f"{prefix}: game {game_index} has invalid training_decisions")
        if _as_int(game.get("winner")) not in (0, 1):
            _fail(issues, f"{prefix}: game {game_index} has no terminal winner")
        hp = game.get("hp_final")
        if not isinstance(hp, list) or len(hp) != 2:
            _fail(issues, f"{prefix}: game {game_index} has invalid final HP")
    decisions = sum(max(0, _as_int(g.get("training_decisions"), 0)) for g in games)
    if _as_int(rec.get("decisions")) != decisions:
        _fail(issues, f"{prefix}: decisions={rec.get('decisions')!r}, game rows sum to {decisions}")
    return {"iter": iter_no, "games": len(games), "terminal_games": len(games) - len(nonterminal),
            "runnerup_games": runnerup_games, "selfplay_games": selfplay_games,
            "learner_seats": seat_counts, "decisions": decisions,
            "update_rows": rec.get("update_sample_n"),
            "optimizer_steps": rec.get("update_optimizer_steps"),
            "rounds_per_game": rec.get("rounds_per_game"),
            "wall_iter_s": rec.get("wall_iter_s"), "wall_rollout_s": rec.get("wall_rollout_s"),
            "wall_train_s": rec.get("wall_train_s"), "gates_pass": rec.get("gates_pass")}


def audit_arm(directory: Path, arm: str, expected_runnerups: int) -> dict[str, Any]:
    issues: list[str] = []
    train_path, summary_path = directory / "train.jsonl", directory / "summary.json"
    rows = []
    try:
        for line_no, line in enumerate(train_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                _fail(issues, f"{arm}: invalid train.jsonl line {line_no}: {exc}")
                continue
            if not isinstance(row, dict):
                _fail(issues, f"{arm}: train.jsonl line {line_no} is not an object")
                continue
            rows.append(row)
    except (OSError, UnicodeError) as exc:
        _fail(issues, f"{arm}: cannot read train.jsonl: {exc}")
    if len(rows) != EXPECTED["iters"]:
        _fail(issues, f"{arm}: found {len(rows)} train rows, expected 8 complete iterations")
    row_by_iter: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            it = int(row["iter"])
        except (KeyError, TypeError, ValueError):
            _fail(issues, f"{arm}: row missing valid iter")
            continue
        if it in row_by_iter:
            _fail(issues, f"{arm}: duplicate iter {it}")
        row_by_iter[it] = row
    if set(row_by_iter) != set(range(EXPECTED["iters"])):
        _fail(issues, f"{arm}: iteration indices are {sorted(row_by_iter)}, expected 0..7")
    per_iter = [_check_record(row_by_iter[it], arm, it, expected_runnerups, issues)
                for it in sorted(row_by_iter)]

    summary = None
    try:
        summary = _check_summary(_read_json(summary_path), arm, issues)
    except OSError as exc:
        _fail(issues, f"{arm}: cannot read summary.json: {exc}")
    except (UnicodeError, json.JSONDecodeError) as exc:
        _fail(issues, f"{arm}: invalid summary.json: {exc}")

    ckpt = directory / "iter0008.pt"
    sha256 = None
    if not ckpt.is_file():
        _fail(issues, f"{arm}: missing final iter0008.pt")
    else:
        digest = hashlib.sha256()
        with ckpt.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        sha256 = digest.hexdigest()
    rounds = [float(r["rounds_per_game"]) for r in rows
              if isinstance(r.get("rounds_per_game"), (int, float))]
    games_total = sum(_as_int(r.get("games"), 0) for r in rows)
    worker_count = _as_int((summary or {}).get("workers"), 0)
    return {
        "arm": arm, "directory": str(directory), "ready": not issues,
        "issues": issues, "iterations": per_iter, "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256,
        "aggregate": {
            "iterations_present": len(rows), "games": games_total,
            "workers": worker_count or None,
            "terminal_games": sum(x["terminal_games"] for x in per_iter),
            "runnerup_games": sum(x["runnerup_games"] for x in per_iter),
            "selfplay_games": sum(x["selfplay_games"] for x in per_iter),
            "update_rows": sum(int(x["update_rows"] or 0) for x in per_iter),
            "optimizer_steps": sum(int(x["optimizer_steps"] or 0) for x in per_iter),
            "estimated_game_rounds": round(sum(float(x) * 8 for x in rounds), 3),
            "mean_rounds_per_game": (sum(rounds) / len(rounds) if rounds else None),
            "wall_iter_s": sum(float(r.get("wall_iter_s", 0.0)) for r in rows),
            "wall_rollout_s": sum(float(r.get("wall_rollout_s", 0.0)) for r in rows),
            "wall_train_s": sum(float(r.get("wall_train_s", 0.0)) for r in rows),
            "summary_failed_gates": (None if summary is None else summary.get("iters_with_failed_gate")),
        },
    }


def audit(control_dir: Path, mixture_dir: Path) -> dict[str, Any]:
    control = audit_arm(control_dir, "control", expected_runnerups=0)
    mixture = audit_arm(mixture_dir, "mixture", expected_runnerups=2)
    issues = []
    c_by_iter = {x["iter"]: x for x in control["iterations"]}
    m_by_iter = {x["iter"]: x for x in mixture["iterations"]}
    paired_iters = []
    c_rows = {int(r["iter"]): r for r in _load_rows(control_dir) if isinstance(r.get("iter"), int)}
    m_rows = {int(r["iter"]): r for r in _load_rows(mixture_dir) if isinstance(r.get("iter"), int)}
    for it in range(EXPECTED["iters"]):
        cr, mr = c_rows.get(it), m_rows.get(it)
        if cr is None or mr is None:
            issues.append(f"iter{it}: cannot compare arms because one row is missing")
            continue
        cseed = _as_int(cr.get("update_sample_seed")) - it
        mseed = _as_int(mr.get("update_sample_seed")) - it
        if cseed != EXPECTED["base_seed"] or mseed != EXPECTED["base_seed"] or cseed != mseed:
            issues.append(f"iter{it}: arm sampler base seeds differ/wrong: control={cseed}, mixture={mseed}")
        cg = cr.get("single_seat_games") or []
        mg = mr.get("single_seat_games") or []
        c_ids = [(_as_int(g.get("seed")), _as_int(g.get("train_seat"))) for g in cg if isinstance(g, dict)]
        m_ids = [(_as_int(g.get("seed")), _as_int(g.get("train_seat"))) for g in mg if isinstance(g, dict)]
        if c_ids != m_ids:
            issues.append(f"iter{it}: paired game seeds/learner seats differ between arms")
        paired_iters.append({"iter": it, "base_seed_control": cseed, "base_seed_mixture": mseed,
                             "paired_games": len(set(c_ids) & set(m_ids)),
                             "seed_seat_pairs_match": c_ids == m_ids,
                             "control_runnerup_games": c_by_iter.get(it, {}).get("runnerup_games"),
                             "mixture_runnerup_games": m_by_iter.get(it, {}).get("runnerup_games")})
    ready = bool(control["ready"] and mixture["ready"] and not issues)
    return {"plan": "docs/plan_ppo_runnerup_mixture_20261211.md",
            "next_phase_ready": ready, "arm_pairing_issues": issues,
            "paired_seed_seat_checks": paired_iters,
            "control": control, "mixture": mixture}


def _load_rows(directory: Path) -> list[dict[str, Any]]:
    try:
        return [row for line in (directory / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip() for row in [json.loads(line)] if isinstance(row, dict)]
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path,
                        default=Path("training_history/ppo_runnerup_mixture_20261211/pilot_control"))
    parser.add_argument("--mixture-dir", type=Path,
                        default=Path("training_history/ppo_runnerup_mixture_20261211/pilot_mixed"))
    parser.add_argument("--out", type=Path,
                        help="optional new JSON summary path (exclusive create); omitted means stdout only")
    args = parser.parse_args(argv)
    report = audit(_resolve(args.control_dir), _resolve(args.mixture_dir))
    if args.out:
        out = _resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps({"next_phase_ready": report["next_phase_ready"],
                      "arm_pairing_issues": report["arm_pairing_issues"],
                      "control": report["control"], "mixture": report["mixture"]},
                     ensure_ascii=False, indent=2))
    return 0 if report["next_phase_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
