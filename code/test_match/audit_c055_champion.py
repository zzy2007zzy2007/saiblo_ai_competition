#!/usr/bin/env python3
"""Read-only audit of C055 runtime telemetry and optional paired external results.

Live mode is a snapshot: decisions without a complete telemetry line and games
without a valid native terminal RESULT are excluded from their respective
denominators and listed as pending. It never asserts that expected games have
finished.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_external_paired as paired  # noqa: E402

DEFAULT_LOGS = ROOT / "match_results/ladder_logs/c055_quiet_rebuild_champion_8750940_20261212"
DEFAULT_OUT = ROOT / "training_history/demolish_build_position_rank_20261212/c055_champion_audit.json"
EXPECTED_SEEDS = range(8750940, 8750948)
EXPECTED = {"enabled": 1, "cutoff_round_gt": 160, "N": 64, "H": 16,
            "gamma": 0.99, "salt": 53, "soft_deadline_s": 7.5}
OP_NAMES = {
    "HOLD": 0, "UPGRADE_TOWER": 12, "DOWNGRADE_TOWER": 13,
    "BUILD_TOWER": 11, "USE_LIGHTNING_STORM": 21,
}
SDK_OP = re.compile(
    r"<OperationType\.([A-Z_]+):\s*(\d+)>,\s*arg0=(-?\d+),\s*arg1=(-?\d+)"
)
SDK_ACT = re.compile(r"\[round (\d+)\] p([01])\(([^)]*)\).*?-> \[(.*)\]$")
C055_DICT = re.compile(r"^\[c055\] (\{.*\})\s*$")
STARTUP = re.compile(r"^\[c055\] enabled=(\d+) cutoff_round_gt=(\d+) N=(\d+) H=(\d+) gamma=([0-9.]+) salt=(\d+) soft_deadline_s=([0-9.]+)")


def pctl(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def input_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and
                  (p.name.endswith(".log") or p.name.endswith(".stderr.log")))


def parse_ops(rendered: str) -> list[list[int]]:
    result = []
    for name, code, arg0, arg1 in SDK_OP.findall(rendered):
        op_code = int(code)
        if OP_NAMES.get(name, op_code) != op_code:
            raise ValueError(f"operation enum/code mismatch: {name}={code}")
        result.append([op_code, int(arg0), int(arg1)])
    return result


def parse_logs(directory: Path, stderr_dir: Path, tag: str, live: bool,
               seeds: range = EXPECTED_SEEDS) -> dict:
    game_paths = [p for p in input_files(directory)
                  if re.fullmatch(r"\d+r?\.log", p.name)]
    stderr_paths = sorted(stderr_dir.glob(f"*az_bridge_ai_m52_c055_quiet_rebuild*{tag}*.stderr.log")) if stderr_dir.exists() else []
    paths = game_paths + stderr_paths
    startup_rows = []
    decisions = []
    sdk_actions: dict[tuple[int, int, int], list[dict]] = {}
    telemetry_files: set[str] = set()
    errors = []
    for path in paths:
        try:
            lines = read_text(path).splitlines()
        except OSError as exc:
            errors.append({"path": str(path), "error": str(exc)})
            continue
        if live and path in stderr_paths and lines and not read_text(path).endswith(("\n", "\r")):
            lines = lines[:-1]
        for line_no, line in enumerate(lines, 1):
            sm = STARTUP.search(line)
            if sm:
                enabled, cutoff, n, h, gamma, salt, deadline = sm.groups()
                startup_rows.append({"path": str(path), "line": line_no, "enabled": int(enabled),
                    "cutoff_round_gt": int(cutoff), "N": int(n), "H": int(h),
                    "gamma": float(gamma), "salt": int(salt), "soft_deadline_s": float(deadline)})
                startup_rows[-1]["matches_expected"] = all(startup_rows[-1][key] == value for key, value in EXPECTED.items())
            dm = C055_DICT.search(line)
            if dm:
                try:
                    row = ast.literal_eval(dm.group(1))
                    if not isinstance(row, dict) or "r" not in row or "p" not in row:
                        raise ValueError("telemetry is not a decision dictionary")
                    row = dict(row)
                    row.update({"path": str(path), "line": line_no})
                    seed_match = re.search(r"_seed(\d+)(?:_|\.)", path.name)
                    if seed_match:
                        row["seed"] = int(seed_match.group(1))
                    decisions.append(row)
                    telemetry_files.add(str(path))
                except (ValueError, SyntaxError) as exc:
                    errors.append({"path": str(path), "line": line_no, "error": f"bad C055 row: {exc}"})
            am = SDK_ACT.search(line)
            if am:
                rnd, seat, player_name, rendered = int(am.group(1)), int(am.group(2)), am.group(3), am.group(4)
                if player_name == "az_bridge_ai_m52_c055_quiet_rebuild":
                    game_seed = re.fullmatch(r"(\d+)r?\.log", path.name)
                    if game_seed is None:
                        continue
                    seed = int(game_seed.group(1))
                    try:
                        ops = parse_ops(rendered)
                    except ValueError as exc:
                        errors.append({"path": str(path), "line": line_no, "error": str(exc)})
                        continue
                    sdk_actions.setdefault((seed, rnd, seat), []).append({"ops": ops, "path": str(path), "line": line_no})

    checks = []
    mismatches = []
    for row in decisions:
        if row.get("reason") != "accepted":
            continue
        rnd, seat = int(row["r"]), int(row["p"])
        seed = row.get("seed")
        emitted = sdk_actions.get((int(seed), rnd, seat), []) if seed is not None else []
        group = row.get("group")
        matches = [action for action in emitted if action["ops"] == group]
        ok = len(matches) == 1
        checks.append({"seed": seed, "round": rnd, "seat": seat, "group": group, "sdk_matches": len(matches), "verified": ok,
                       "telemetry": row.get("path"), "sdk_log": matches[0]["path"] if matches else None})
        if not ok:
            mismatches.append({"round": rnd, "seat": seat, "group": group,
                               "emitted": [a["ops"] for a in emitted], "match_count": len(matches)})

    reasons = Counter(str(row.get("reason", "<missing>")) for row in decisions)
    screen = [float(row["screen_s"]) for row in decisions if isinstance(row.get("screen_s"), (int, float))]
    total = [float(row["total_s"]) for row in decisions if isinstance(row.get("total_s"), (int, float))]
    accepted_by_seat = Counter(str(row["p"]) for row in decisions if row.get("reason") == "accepted")
    below_cutoff = [{"seed": row.get("seed"), "seat": int(row["p"]), "round": int(row["r"]),
                     "path": row["path"]} for row in decisions if int(row["r"]) <= EXPECTED["cutoff_round_gt"]]
    startup_coverage = set()
    for row in startup_rows:
        filename = Path(row["path"]).name
        ai_match = re.match(r"ai([01])_", filename)
        seed_match = re.search(r"_seed(\d+)(?:_|\.)", filename)
        if ai_match and seed_match:
            startup_coverage.add((int(seed_match.group(1)), int(ai_match.group(1))))
    return {
        "log_dir": str(directory), "files_scanned": len(paths), "telemetry_files": sorted(telemetry_files),
        "startup_rows": startup_rows,
        "startup_matches_expected": [row["matches_expected"] for row in startup_rows],
        "startup_coverage_ai_by_seed": [{"seed": seed, "ai_process": ai}
             for seed, ai in sorted(startup_coverage)],
        "startup_coverage_missing": [{"seed": seed, "ai_process": ai}
             for seed in seeds for ai in (0, 1) if (seed, ai) not in startup_coverage],
        "cutoff_round_gt": EXPECTED["cutoff_round_gt"], "decisions_at_or_below_cutoff": below_cutoff,
        "decision_rows": len(decisions), "by_seat": {str(seat): sum(int(row["p"]) == seat for row in decisions)
                                                          for seat in (0, 1)},
        "accepted_by_seat": {str(seat): int(accepted_by_seat[str(seat)]) for seat in (0, 1)},
        "reason_counts": dict(sorted(reasons.items())),
        "adopted": reasons.get("accepted", 0), "deadline": reasons.get("deadline", 0),
        "errors": sum(reason.startswith("error_") for reason in reasons.elements()),
        "rescore_pairs": sum(isinstance(row.get("q_group"), (int, float)) and
                              isinstance(row.get("q_stock"), (int, float)) for row in decisions),
        "estimated_n64_rescore_calls": 2 * sum(isinstance(row.get("q_group"), (int, float)) and
                              isinstance(row.get("q_stock"), (int, float)) for row in decisions),
        "estimated_n64_rescore_rollouts": 128 * sum(isinstance(row.get("q_group"), (int, float)) and
                              isinstance(row.get("q_stock"), (int, float)) for row in decisions),
        "quiet_screen_group_candidates": sum(int(row.get("groups", 0) or 0) for row in decisions),
        "accepted_sdk_checks": checks, "accepted_sdk_verified": sum(c["verified"] for c in checks),
        "accepted_sdk_mismatches": mismatches,
        "timing_s": {"screen": {"n": len(screen), "p50": pctl(screen, .50), "p95": pctl(screen, .95), "max": max(screen) if screen else None},
                     "total": {"n": len(total), "p50": pctl(total, .50), "p95": pctl(total, .95), "max": max(total) if total else None}},
        "diagnostic_errors": errors,
    }


def audit_games(log_dir: Path, baseline_dir: Path | None, live: bool,
                candidate_label: str, baseline_label: str, seeds: range = EXPECTED_SEEDS,
                opponent_label: str = "champion") -> dict:
    arms = {"c055": {}, "c002": {}}
    all_pending = []
    for name, directory, label in (("c055", log_dir, candidate_label), ("c002", baseline_dir, baseline_label)):
        if directory is None:
            continue
        rows = []
        invalid = []
        pending = []
        for seed in seeds:
            for seat, suffix in ((0, ""), (1, "r")):
                path = directory / f"{seed}{suffix}.log"
                try:
                    rows.append(paired.read_engine_result(path, seed, seat, label, opponent_label))
                except (FileNotFoundError, UnicodeError, ValueError, KeyError) as exc:
                    status = "not_yet_written" if not path.exists() else "incomplete_or_invalid_terminal"
                    item = {"seed": seed, "seat": seat, "path": str(path), "status": status, "reason": str(exc)}
                    (pending if status == "not_yet_written" and live else invalid).append(item)
        if live:
            all_pending.extend({"arm": name, **item} for item in [*pending, *invalid])
        result = {"label": name, "expected_games": len(seeds) * 2,
                  "valid_terminal_games": len(rows), "wins": sum(r["win"] for r in rows),
                  "win_rate": sum(r["win"] for r in rows) / len(rows) if rows else None,
                  "mean_hp_diff": statistics.mean(r["hp_diff"] for r in rows) if rows else None,
                  "by_seat": {str(s): {"games": sum(r["seat"] == s for r in rows),
                                      "wins": sum(r["seat"] == s and r["win"] for r in rows)} for s in (0, 1)},
                  "pending_games": pending if live else [], "invalid_or_incomplete": invalid, "rows": rows}
        arms[name] = result
    comparison = None
    if baseline_dir is not None:
        comparison = paired.paired_effect(arms["c055"], arms["c002"], seeds)
    return {"mode": "live_snapshot" if live else "strict_full", "arms": arms,
            "paired": comparison, "pending_games": all_pending}


def command_evidence(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {"path": str(path) if path else None, "available": False}
    command = read_text(path)
    required = ["AZAI_C055_QUIET_REBUILD=1", "AZAI_M52_HORIZON=16", "AZAI_M52_ROLLOUTS=64",
                "AZAI_LEAF_CRITIC_GAMMA=0.99", "AZAI_LEAF_CRITIC_CKPT=checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt"]
    return {"path": str(path), "available": True,
            "expected_env_present": {item: item in command for item in required},
            "all_expected_env_present": all(item in command for item in required),
            "note": "launcher command evidence; runtime startup stderr is audited separately"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS)
    ap.add_argument("--stderr-dir", type=Path, default=ROOT / "match_results")
    ap.add_argument("--tag", default="c055_quiet_rebuild_champion_8750940_20261212")
    ap.add_argument("--baseline-dir", type=Path, help="optional C002 control logs for the same seeds")
    ap.add_argument("--seed-start", type=int, default=EXPECTED_SEEDS.start)
    ap.add_argument("--seed-count", type=int, default=len(EXPECTED_SEEDS))
    ap.add_argument("--opponent-label", default="champion")
    ap.add_argument("--candidate-label", default="az_bridge_ai_m52_c055_quiet_rebuild")
    ap.add_argument("--baseline-label", default="az_bridge_ai_m52_criticleaf")
    ap.add_argument("--run-command", type=Path, default=ROOT / "training_history/runs/20261212_142343_c055_quiet_rebuild_champion_8750940_20261212/cmd.txt")
    ap.add_argument("--live", action="store_true", help="snapshot mode: pending/nonterminal games are excluded, never treated as failures")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.seed_count <= 0:
        ap.error("--seed-count must be positive")
    seeds = range(args.seed_start, args.seed_start + args.seed_count)
    telemetry = parse_logs(args.logs_dir, args.stderr_dir, args.tag, args.live, seeds)
    result = {"expected_config": EXPECTED, "launcher_command": command_evidence(args.run_command),
              "runtime": telemetry, "games": audit_games(args.logs_dir, args.baseline_dir, args.live,
                  args.candidate_label, args.baseline_label, seeds, args.opponent_label)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"[c055-audit] telemetry_rows={telemetry['decision_rows']} accepted={telemetry['adopted']} "
          f"sdk_verified={telemetry['accepted_sdk_verified']}/{len(telemetry['accepted_sdk_checks'])} "
          f"deadline={telemetry['deadline']} errors={telemetry['errors']} mode={'live' if args.live else 'strict'} "
          f"report={args.out}")
    print(f"[c055-audit] launcher_config={result['launcher_command'].get('all_expected_env_present')} "
          f"startup_rows={len(telemetry['startup_rows'])} pending_games={len(result['games']['pending_games'])}")
    if telemetry["accepted_sdk_mismatches"] or telemetry["diagnostic_errors"]:
        return 1
    if not args.live:
        expected_startup = (bool(telemetry["startup_rows"]) and all(telemetry["startup_matches_expected"])
                            and not telemetry["startup_coverage_missing"])
        if not expected_startup:
            print("[c055-audit] strict failure: missing/mismatched startup telemetry or seed-seat coverage", file=sys.stderr)
            return 1
        if telemetry["decisions_at_or_below_cutoff"]:
            print("[c055-audit] strict failure: C055 decision at/below cutoff", file=sys.stderr)
            return 1
        for arm in result["games"]["arms"].values():
            if arm and (arm["valid_terminal_games"] != arm["expected_games"] or arm["invalid_or_incomplete"]):
                print("[c055-audit] strict failure: requested arm is incomplete", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
