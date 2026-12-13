"""Strict, read-only audit for paired M52 actor-mirror games.

Only SDK terminal verdicts count. Startup stderr is checked per game and seat
for the requested actor, fixed critic, and M52 search configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_external_paired import interval, read_engine_result  # noqa: E402

PLAYER_LABEL = "az_bridge_ai_m52_criticleaf"
EXPECTED_CRITIC_PATH = "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"
EXPECTED_CRITIC_KIND = "vsep"
EXPECTED_GAMMA = 0.99
EXPECTED_HP_SCALE = 1.0

INIT_RE = re.compile(r"\[azai\]\s+init:\s+player=(\d+)\s+seed=(\d+)")
ACTOR_RE = re.compile(r"\[pospin=ppo\].*?ckpt=(\S+)")
LEAF_RE = re.compile(
    r"\[leaf\]\s+LEAF_SRC=(\S+)\s+CKPT=(\S+)\s+critic=(\S+).*?"
    r"\bgamma=([0-9.eE+-]+)\s+hp_scale=([0-9.eE+-]+)"
)
FLAT_RE = re.compile(r"\[azai\]\s+engine=flat rollouts=64 horizon=16 batch=32 eval=net(?:\s|$)")
PPO_MENU_RE = re.compile(
    r"\[pospin=ppo\].*?topk_cls=1,\s+k_pos=8,\s+build_score=s1hp[;；]\s*"
    r"闪电预筛=s1hp_ant_density\(topk=24\)"
)
TIEBREAK_RE = re.compile(r"\[s1hp\]\s+S1HP_TIEBREAK=x(?:\s|（|,|$)")
MENU_RE = re.compile(
    r"\bstage1_ppo=(\d+) dec_n=(\d+) menu_calls=(\d+) menu_empty=(\d+) "
    r"menu_hold=(\d+) hold_enabled=([01])(?=\s|$)"
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def _path_key(path: str | Path) -> str:
    return os.path.normcase(str(_resolve(path)))


def _seed_values(spec: str) -> list[int]:
    text = str(spec).strip()
    match = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", text)
    if match:
        start, end = map(int, match.groups())
        if end < start:
            raise ValueError("seed range end must be >= start")
        return list(range(start, end + 1))
    if re.fullmatch(r"\d+(?:,\d+)*", text):
        values = [int(x) for x in text.split(",")]
        if len(set(values)) != len(values):
            raise ValueError("seed list contains duplicates")
        return values
    raise ValueError("use an inclusive range such as 8750000-8750007 or comma-separated seeds")


def _one_match(pattern: re.Pattern[str], text: str, label: str) -> re.Match[str]:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {label} startup record, found {len(matches)}")
    return matches[0]


def _audit_hold(text: str, expected: int) -> dict[str, int]:
    """Check each cumulative menu trace. With extra HOLD off, PPO can still choose HOLD."""
    traces = MENU_RE.findall(text)
    if not traces or len(traces) != text.count("hold_enabled=") or len(traces) != text.count("stage1_ppo="):
        raise ValueError("missing, malformed or duplicate hold_enabled/menu telemetry")
    previous_hold = 0
    for n, values in enumerate(traces, 1):
        ppo, decisions, calls, empty, hold, enabled = map(int, values)
        if enabled != expected:
            raise ValueError(f"decision {n}: hold_enabled={enabled}, expected {expected}")
        if (ppo, decisions, calls, empty) != (n, n, n, 0):
            raise ValueError(f"decision {n}: inconsistent PPO menu counters {values}")
        if hold - previous_hold not in (0, 1) or (expected and hold != calls):
            raise ValueError(f"decision {n}: inconsistent menu_hold={hold}")
        previous_hold = hold
    return {"hold_enabled": expected, "markers": len(traces), "menu_calls": len(traces),
            "menu_empty": 0, "menu_hold": previous_hold, "menu_without_hold": len(traces)-previous_hold}


def _audit_startup(path: Path, *, seed: int, player: int, actor: Path,
                   expected_hold: int | None = None) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    init = _one_match(INIT_RE, text, "init")
    actual_player, actual_seed = map(int, init.groups())
    if (actual_player, actual_seed) != (player, seed):
        raise ValueError(f"startup identity mismatch: player={actual_player} seed={actual_seed}; "
                         f"expected player={player} seed={seed}")
    actual_actor_raw = _one_match(ACTOR_RE, text, "PPO actor").group(1)
    if _path_key(actual_actor_raw) != _path_key(actor):
        raise ValueError(f"actor mismatch: startup={actual_actor_raw!r}, expected={str(actor)!r}")
    leaf = _one_match(LEAF_RE, text, "critic leaf")
    source, critic_raw, critic_kind, gamma_raw, scale_raw = leaf.groups()
    gamma, hp_scale = float(gamma_raw), float(scale_raw)
    if source != "critic":
        raise ValueError(f"leaf source is {source!r}, expected 'critic'")
    if _path_key(critic_raw) != _path_key(EXPECTED_CRITIC_PATH):
        raise ValueError(f"critic checkpoint mismatch: {critic_raw!r}")
    if critic_kind != EXPECTED_CRITIC_KIND:
        raise ValueError(f"critic kind is {critic_kind!r}, expected {EXPECTED_CRITIC_KIND!r}")
    if abs(gamma - EXPECTED_GAMMA) > 1e-8 or abs(hp_scale - EXPECTED_HP_SCALE) > 1e-8:
        raise ValueError(f"critic scale mismatch: gamma={gamma}, hp_scale={hp_scale}")
    _one_match(FLAT_RE, text, "fixed flat search (N64/H16/batch32/net)")
    _one_match(PPO_MENU_RE, text, "PPO top-1 S1HP menu (KPOS8/lightning density top-24)")
    _one_match(TIEBREAK_RE, text, "S1HP_TIEBREAK=x")
    menu = {} if expected_hold is None else {"menu": _audit_hold(text, expected_hold)}
    return {**menu, "stderr": str(path), "player": actual_player, "seed": actual_seed,
            "actor": actual_actor_raw, "critic": critic_raw, "critic_kind": critic_kind,
            "gamma": gamma, "hp_scale": hp_scale,
            "search": "flat N64/H16 batch32 eval=net", "ppo_menu": "top1 KPOS8 S1HP lightning_density_top24",
            "s1hp_tiebreak": "x"}


def _stderr_path(stderr_dir: Path, ai: int, seed: int, tag: str, a_seat: int) -> Path:
    return stderr_dir / (f"ai{ai}_{PLAYER_LABEL}_seed{seed}{tag}_p{a_seat}.stderr.log")


def audit(run_dir: Path, seeds: list[int], actor_a: Path, actor_b: Path,
          stderr_dir: Path, stderr_tag: str, *, hold_off_a: bool = False,
          hold_off_a_vs_baseline: bool = False) -> dict[str, Any]:
    if hold_off_a and hold_off_a_vs_baseline:
        raise ValueError("select only one HOLD audit mode")
    check_hold = hold_off_a or hold_off_a_vs_baseline
    if hold_off_a:
        digest = hashlib.sha256(_resolve(actor_a).read_bytes()).hexdigest()
        if digest != hashlib.sha256(_resolve(actor_b).read_bytes()).hexdigest():
            raise ValueError("--hold-off-a requires identical actor checkpoints")
    # The suffix denotes A's seat for the paired game, not the AI process id.
    tag = stderr_tag.strip()
    if tag and not tag.startswith("_"):
        tag = "_" + tag
    games: list[dict[str, Any]] = []
    invalid_results: list[dict[str, Any]] = []
    invalid_wiring: list[dict[str, Any]] = []

    for seed in seeds:
        for a_seat in (0, 1):
            game_log = run_dir / f"seed{seed}_p{a_seat}.log"
            game: dict[str, Any] = {"seed": seed, "a_seat": a_seat,
                                    "log": str(game_log), "startup": []}
            # In ab_search_modes AI0 is always P0 and AI1 is always P1.
            # When A is P0, AI0=A; when A is P1, AI1=A.
            expected_by_ai = {a_seat: actor_a, 1 - a_seat: actor_b}
            wiring_errors = []
            for ai in (0, 1):
                player = ai
                stderr = _stderr_path(stderr_dir, ai, seed, tag, a_seat)
                try:
                    rec = _audit_startup(stderr, seed=seed, player=player, actor=expected_by_ai[ai],
                                         expected_hold=int(ai != a_seat) if check_hold else None)
                    rec["ai"] = ai
                    game["startup"].append(rec)
                except (OSError, UnicodeError, ValueError) as exc:
                    reason = f"ai{ai}: {exc}"
                    wiring_errors.append(reason)
                    invalid_wiring.append({"seed": seed, "a_seat": a_seat,
                                           "ai": ai, "stderr": str(stderr), "reason": str(exc)})
            try:
                # Reuse the shared SDK-result parser. It requires verdict=engine,
                # terminal=True, zero illegal moves, consistent winner, and native HP.
                result = read_engine_result(game_log, seed, a_seat,
                                            PLAYER_LABEL, PLAYER_LABEL)
                game["result"] = result
                if check_hold:
                    for rec in game["startup"]:
                        if rec["menu"]["markers"] != result["rounds"]:
                            reason = f"ai{rec['ai']}: HOLD trace count differs from native round count"
                            wiring_errors.append(reason)
                            invalid_wiring.append({"seed": seed, "a_seat": a_seat, "ai": rec["ai"],
                                                   "stderr": rec["stderr"], "reason": reason})
            except (OSError, UnicodeError, ValueError, KeyError) as exc:
                reason = str(exc)
                game["result_error"] = reason
                invalid_results.append({"seed": seed, "a_seat": a_seat,
                                        "log": str(game_log), "reason": reason})
            game["wiring_valid"] = not wiring_errors
            if wiring_errors:
                game["wiring_errors"] = wiring_errors
            games.append(game)

    native_valid = [g["result"] for g in games if "result" in g]
    # A native terminal result is not attributable to A/B unless both startup
    # actors and their fixed evaluation context were verified for that game.
    valid = [g["result"] for g in games if "result" in g and g["wiring_valid"]]
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in valid:
        by_seed.setdefault(int(row["seed"]), []).append(row)
    paired = []
    for seed in seeds:
        rows = by_seed.get(seed, [])
        if len(rows) != 2 or {int(r["seat"]) for r in rows} != {0, 1}:
            continue
        a_wins = sum(int(r["win"]) for r in rows)
        paired.append({"seed": seed, "games": 2, "a_wins": a_wins,
                       "a_win_rate": a_wins / 2.0,
                       "mean_a_minus_b_hp": mean(float(r["hp_diff"]) for r in rows),
                       "hp_diff_by_a_seat": {str(r["seat"]): int(r["hp_diff"]) for r in rows}})
    complete_results = len(native_valid) == 2 * len(seeds)
    wiring_complete = not invalid_wiring and len(games) == 2 * len(seeds) and all(
        g["wiring_valid"] for g in games)
    all_complete = complete_results and wiring_complete
    report = {
        "protocol": "A is the requested actor_a; B is actor_b; A seat is encoded by _p0/_p1",
        "run_dir": str(run_dir), "stderr_dir": str(stderr_dir), "stderr_tag": tag,
        "seeds": seeds, "expected_games": 2 * len(seeds),
        "actors": {"A": str(actor_a), "B": str(actor_b)},
        "fixed_critic": {"path": EXPECTED_CRITIC_PATH, "kind": EXPECTED_CRITIC_KIND,
                         "gamma": EXPECTED_GAMMA, "hp_scale": EXPECTED_HP_SCALE},
        "wiring_complete": wiring_complete, "invalid_wiring": invalid_wiring,
        "results_complete": complete_results, "native_valid_games": len(native_valid),
        "valid_games": len(valid),
        "excluded_native_games_due_to_wiring": sum(
            "result" in g and not g["wiring_valid"] for g in games),
        "invalid_results": invalid_results,
        "a_wins": sum(int(r["win"]) for r in valid),
        "a_win_rate": mean(float(r["win"]) for r in valid) if valid else None,
        "mean_a_minus_b_hp": mean(float(r["hp_diff"]) for r in valid) if valid else None,
        "by_a_seat": {str(seat): {"games": sum(int(r["seat"]) == seat for r in valid),
                                  "wins": sum(int(r["seat"]) == seat and int(r["win"]) == 1
                                              for r in valid),
                                  "mean_a_minus_b_hp": (mean(float(r["hp_diff"]) for r in valid
                                                               if int(r["seat"]) == seat)
                                                        if any(int(r["seat"]) == seat for r in valid)
                                                        else None)} for seat in (0, 1)},
        "complete_seed_pairs": len(paired),
        "paired_summary": {
            "mean_seed_a_win_rate": mean(p["a_win_rate"] for p in paired) if paired else None,
            "seed_cluster_win_rate_ci": interval([p["a_win_rate"] for p in paired]),
            "mean_seed_hp_diff": mean(p["mean_a_minus_b_hp"] for p in paired) if paired else None,
            "seed_cluster_hp_ci": interval([p["mean_a_minus_b_hp"] for p in paired]),
            "by_seed": paired},
        "games": games, "complete": all_complete,
        "validity_rule": "only read_engine_result SDK verdict=engine, terminal=True, illegal=0 counts; progress/cutoff scores are ignored",
    }
    if check_hold:
        report["hold_off_a"] = True
        report["require_same_actor"] = hold_off_a
        if hold_off_a:
            report["actor_sha256"] = digest
        report["protocol"] = "A disables extra HOLD, B enables it. _p0/_p1 encodes A's seat."
        report["menu_summary"] = {}
        for arm, expected in (("A", 0), ("B", 1)):
            menus = [rec["menu"] for g in games if g["wiring_valid"] and "result" in g
                     for rec in g["startup"] if int(rec["ai"] != g["a_seat"]) == expected]
            totals = {k: sum(m[k] for m in menus)
                      for k in ("markers", "menu_calls", "menu_empty", "menu_hold", "menu_without_hold")}
            report["menu_summary"][arm] = {"hold_enabled": expected, "games": len(menus), **totals,
                                          "menu_hold_rate": totals["menu_hold"]/totals["menu_calls"] if menus else None}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="ab_search_modes output directory with seedN_p0.log/seedN_p1.log")
    parser.add_argument("--seed-range", "--seed", "--seeds", dest="seed_range", required=True,
                        help="inclusive START-END, e.g. 8750000-8750007; comma-separated values also work")
    parser.add_argument("--a-actor", type=Path, required=True,
                        help="A/challenge actor checkpoint path")
    parser.add_argument("--b-actor", type=Path, required=True,
                        help="B/baseline actor checkpoint path (explicit to avoid implicit baseline drift)")
    parser.add_argument("--stderr-tag", required=True,
                        help="DSH_PROGRESS_SUFFIX tag used by the run, e.g. _PPOMIX_WIRING")
    hold = parser.add_mutually_exclusive_group()
    hold.add_argument("--hold-off-a", action="store_true",
                      help="Require identical checkpoints and per-decision extra HOLD A=0, B=1")
    hold.add_argument("--hold-off-a-vs-baseline", action="store_true",
                      help="Allow different actors and require per-decision extra HOLD A=0, B=1")
    parser.add_argument("--stderr-dir", type=Path, default=ROOT / "match_results",
                        help="startup stderr directory (default: repo match_results)")
    parser.add_argument("--out", type=Path,
                        help="optional new JSON report path; omitted means stdout only")
    args = parser.parse_args(argv)
    try:
        seeds = _seed_values(args.seed_range)
    except ValueError as exc:
        parser.error(str(exc))
    if not seeds:
        parser.error("seed range is empty")
    run_dir, stderr_dir = _resolve(args.run_dir), _resolve(args.stderr_dir)
    actor_a, actor_b = _resolve(args.a_actor), _resolve(args.b_actor)
    for label, path in (("A actor", actor_a), ("B actor", actor_b)):
        if not path.is_file():
            parser.error(f"{label} checkpoint does not exist: {path}")
    try:
        report = audit(run_dir, seeds, actor_a, actor_b, stderr_dir, args.stderr_tag,
                       hold_off_a=args.hold_off_a, hold_off_a_vs_baseline=args.hold_off_a_vs_baseline)
    except ValueError as exc:
        parser.error(str(exc))
    if args.out:
        out = _resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
