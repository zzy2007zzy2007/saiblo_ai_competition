#!/usr/bin/env python3
"""Read-only audit of C050 oracle-proposal matches and paired C002 controls."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_external_paired as paired  # noqa: E402
import audit_m52_actor_mirror as m52  # noqa: E402
import analyze_inject_vs_runnerup as inject  # noqa: E402

M52_LABEL = "az_bridge_ai_m52_criticleaf"
RUNNERUP_LABEL = "runnerup"
C002_ACTOR = ROOT / "training_history/ppo_v3_e3_long/iter0150.pt"
STEP_RE = re.compile(
    r"\[oracle\]\s+inject round=(\d+) action=(.*?) dup=(\S+) new=(\S+) "
    r"chosen=(.*?) hit=(\S+)\s*$"
)
SDK_LINE_RE = re.compile(r"\[round (\d+)\]\s+p([01])\(([^)]+)\).*?-> \[(.*)\]")
SDK_OP_RE = re.compile(
    r"Operation\(op_type=<OperationType\.(\w+): (-?\d+)>, "
    r"arg0=(-?\d+), arg1=(-?\d+)\)"
)
ROUND_RE = re.compile(r"\[azai\]\s+round=(\d+)\b")
STATS_RE = re.compile(r"\[oracle\]\s+注入(?:累计|统计):")
DISCARD_RE = re.compile(r"\[oracle\]\s+proposal_discard round=(\d+) family=build action=(.*)$")
TYPE_NAMES = {11: "BUILD_TOWER", 12: "UPGRADE_TOWER", 13: "DOWNGRADE_TOWER",
              21: "USE_LIGHTNING_STORM", 22: "USE_EMP_BLASTER", 23: "USE_DEFLECTOR",
              24: "USE_EMERGENCY_EVASION", 31: "UPGRADE_GENERATION_SPEED",
              32: "UPGRADE_GENERATED_ANT"}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def _seeds(spec: str) -> list[int]:
    match = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", str(spec).strip())
    if match:
        start, end = map(int, match.groups())
        if end < start:
            raise ValueError("seed range end must be >= start")
        return list(range(start, end + 1))
    if re.fullmatch(r"\d+(?:,\d+)*", str(spec).strip()):
        values = [int(x) for x in str(spec).split(",")]
        if len(values) != len(set(values)):
            raise ValueError("seed list contains duplicates")
        return values
    raise ValueError("use an inclusive range such as 8750500-8750507")


def _parse_action(raw: str) -> list[list[int]]:
    try:
        value = ast.literal_eval(raw.strip())
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid operation-group literal {raw!r}") from exc
    if value == () or value == []:
        return []
    if isinstance(value, (tuple, list)) and len(value) == 3 and all(isinstance(x, int) for x in value):
        value = (value,)
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"operation group is not a sequence: {value!r}")
    result = []
    for op in value:
        if not isinstance(op, (tuple, list)) or len(op) != 3 or not all(isinstance(x, int) for x in op):
            raise ValueError(f"malformed operation triple: {op!r}")
        result.append([int(x) for x in op])
    return result


def _sdk_ops(raw: str) -> list[list[int]]:
    found = [[int(kind), int(a0), int(a1)] for _, kind, a0, a1 in SDK_OP_RE.findall(raw)]
    if raw.strip() and "Operation(" in raw and not found:
        raise ValueError(f"could not parse SDK Operation list: {raw!r}")
    return found


def _steps(path: Path, seed: int, seat: int, *, expect_enabled: bool,
           require_build_only: bool = False) -> dict[str, Any]:
    parsed = inject.parse_stderr(path)
    if not parsed.get("exists"):
        return {"stderr": str(path), "valid": False, "errors": ["missing stderr"], "details": []}
    text = path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    enabled = text.count("注入已启用")
    expected_count = 1 if expect_enabled else 0
    if enabled != expected_count:
        errors.append(f"expected {expected_count} oracle activation records; found {enabled}")
    if expect_enabled and (text.count("注入已停用") or "永久停用" in text or "启用失败" in text):
        errors.append("oracle activation/disable failure marker present")
    if expect_enabled and not text.count(f"seed={seed} player={seat} timeout="):
        errors.append(f"activation identity does not name seed={seed} player={seat}")
    if require_build_only and "proposal family gate enabled: family=build" not in text:
        errors.append("build-only proposal family gate startup confirmation missing")
    if not require_build_only and ("proposal family gate enabled:" in text
                                   or "proposal_discard " in text
                                   or "proposal_family=" in text):
        errors.append("unexpected proposal-family filter evidence; use --require-build-only for this arm")
    if not expect_enabled and "AZAI_ORACLE_INJECT 为空" not in text:
        errors.append("C002 did not log that oracle injection is disabled")

    steps = []
    seen_rounds: set[int] = set()
    for line_no, line in enumerate(text.splitlines(), 1):
        if "[oracle] inject round=" not in line:
            continue
        match = STEP_RE.search(line)
        if not match:
            errors.append(f"malformed oracle step line {line_no}")
            continue
        round_no = int(match.group(1))
        if round_no in seen_rounds:
            errors.append(f"duplicate candidate reply record at round {round_no}")
        seen_rounds.add(round_no)
        try:
            action = _parse_action(match.group(2))
            chosen = _parse_action(match.group(5))
        except ValueError as exc:
            errors.append(f"round {round_no}: {exc}")
            continue
        dup, new, hit = match.group(3), match.group(4), match.group(6)
        if dup not in ("0", "1") or new not in ("0", "1") or hit not in ("0", "1"):
            errors.append(f"round {round_no}: non-binary dup/new/hit {dup}/{new}/{hit}")
            continue
        if dup == new or not action:
            errors.append(f"round {round_no}: expected non-HOLD proposal with exactly one of dup/new")
        if require_build_only and not any(op[0] == 11 for op in action):
            errors.append(f"round {round_no}: accepted proposal contains no BUILD_TOWER: {action}")
        if (int(hit) == 1) != (chosen == action):
            errors.append(f"round {round_no}: hit flag disagrees with proposal/chosen action")
        steps.append({"round": round_no, "line": line_no, "action": action,
                      "chosen": chosen, "dup": int(dup), "new": int(new), "hit": int(hit)})
    if not expect_enabled and steps:
        errors.append("oracle inject records present in C002 control arm")
    query_failures = int(parsed.get("inj_fail_lines", 0))
    if query_failures:
        errors.append(f"oracle query failure/sync lines: {query_failures}")
    cumulative = parsed.get("inj_stats", {})
    parse_floor = int(cumulative.get("asks", 0))
    if expect_enabled and (parse_floor == 0 or parse_floor != int(cumulative.get("ok", 0))):
        errors.append("oracle cumulative queries missing or not all successful")

    stats_lines = [(i, line) for i, line in enumerate(text.splitlines()) if STATS_RE.search(line)]
    latest_stats_line = stats_lines[-1][0] if stats_lines else None
    discarded = []
    for line_no, line in enumerate(text.splitlines(), 1):
        match = DISCARD_RE.search(line)
        if not match:
            continue
        try:
            action = _parse_action(match.group(2))
        except ValueError as exc:
            errors.append(f"malformed build-family discarded bundle line {line_no}: {exc}")
            continue
        if not action:
            errors.append(f"line {line_no}: discarded proposal is empty")
        if any(op[0] == 11 for op in action):
            errors.append(f"line {line_no}: discarded proposal contains BUILD_TOWER: {action}")
        discarded.append({"round": int(match.group(1)), "line": line_no, "action": action})
    all_rounds = [s["round"] for s in steps] + [d["round"] for d in discarded]
    if len(all_rounds) != len(set(all_rounds)):
        errors.append("accepted and discarded proposals have duplicate/overlapping round IDs")
    cumulative_discarded = [d for d in discarded
                            if latest_stats_line is not None and d["line"] - 1 <= latest_stats_line]
    coverage_start = 0 if latest_stats_line is None else latest_stats_line + 1
    trailing_rounds = [int(m.group(1)) for line in text.splitlines()[coverage_start:]
                       if (m := ROUND_RE.search(line))]
    if require_build_only:
        logged_discarded = int(cumulative.get("proposal_discarded", -1))
        if latest_stats_line is not None and logged_discarded != len(cumulative_discarded):
            errors.append(f"discarded proposal log/count mismatch through latest stats: "
                          f"logs={len(cumulative_discarded)} stats={logged_discarded}")
        if latest_stats_line is not None and not trailing_rounds:
            covered_steps = sum(s["line"] - 1 <= latest_stats_line for s in steps)
            accounted = (covered_steps + len(cumulative_discarded) + int(cumulative.get("skipped_hold", 0))
                         + int(cumulative.get("illegal", 0)))
            if parse_floor != accounted:
                errors.append(f"complete query accounting mismatch: ok={parse_floor} accepted={covered_steps} "
                              f"discarded={len(cumulative_discarded)} skipped_hold={cumulative.get('skipped_hold', 0)} "
                              f"illegal={cumulative.get('illegal', 0)}")
    return {"stderr": str(path), "valid": not errors, "errors": errors,
            "activation_records": enabled, "steps": len(steps), "details": steps,
            "step_counts": {"new": sum(s["new"] == 1 for s in steps),
                "dup": sum(s["dup"] == 1 for s in steps), "hit": sum(s["hit"] == 1 for s in steps),
                "new_hit": sum(s["new"] == 1 and s["hit"] == 1 for s in steps)},
            "query_failures": query_failures,
            "latest_cumulative_stats": cumulative, "decision_time_seconds": parsed.get("dec"),
            "discarded_proposals": len(discarded), "discarded_details": discarded,
            "latest_cumulative_line_number": None if latest_stats_line is None else latest_stats_line + 1,
            "uncovered_rounds_after_latest_cumulative": trailing_rounds,
            "type_counts": _type_counts(steps)}


def _type_counts(steps: list[dict]) -> dict[str, Any]:
    proposed, adopted, groups = Counter(), Counter(), Counter()
    for step in steps:
        signature = []
        for op in step["action"]:
            name = TYPE_NAMES.get(op[0], f"OP_{op[0]}")
            proposed[name] += 1
            signature.append(name)
            if step["new"] == 1 and step["hit"] == 1:
                adopted[name] += 1
        if signature:
            groups["+".join(signature)] += 1
    return {"proposed_operations": dict(sorted(proposed.items())),
            "new_and_hit_operations": dict(sorted(adopted.items())),
            "proposal_group_shapes": dict(sorted(groups.items()))}


def _audit_arm(directory: Path, stderr_dir: Path, seeds: list[int], stderr_tag: str,
               *, expect_oracle: bool, opponent_label: str,
               require_build_only: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    arm = paired.audit_arm(directory, seeds, M52_LABEL, opponent_label)
    diagnostics = []
    for seed in seeds:
        for seat in (0, 1):
            path = _stderr_path(stderr_dir, seat, seed, stderr_tag)
            try:
                startup = m52._audit_startup(path, seed=seed, player=seat, actor=C002_ACTOR)
            except (OSError, UnicodeError, ValueError) as exc:
                startup = {"valid": False, "error": str(exc), "stderr": str(path)}
                errors.append(f"seed {seed} P{seat}: startup mismatch: {exc}")
            candidate_stderr = _steps(path, seed, seat, expect_enabled=expect_oracle,
                                      require_build_only=require_build_only)
            if expect_oracle and not candidate_stderr.get("activation_records"):
                errors.append(f"seed {seed} P{seat}: expected oracle-enabled arm")
            if not expect_oracle and candidate_stderr.get("activation_records"):
                errors.append(f"seed {seed} P{seat}: oracle active in C002 control arm")
            if not expect_oracle and candidate_stderr.get("steps"):
                errors.append(f"seed {seed} P{seat}: oracle steps present in C002 control arm")
            if candidate_stderr.get("errors"):
                errors.extend(f"seed {seed} P{seat}: {e}" for e in candidate_stderr["errors"])
            log = directory / (f"{seed}.log" if seat == 0 else f"{seed}r.log")
            try:
                operation_check = _match_sdk_steps(log, seat, candidate_stderr.get("details", []))
            except (OSError, UnicodeError, ValueError) as exc:
                operation_check = {"valid": False, "errors": [str(exc)], "checks": []}
            if not operation_check["valid"]:
                errors.extend(f"seed {seed} P{seat}: {e}" for e in operation_check["errors"])
            diagnostics.append({"seed": seed, "seat": seat, "startup": startup,
                "oracle": candidate_stderr, "sdk_operation_match": operation_check})
    return {"directory": str(directory), "stderr_tag": stderr_tag,
            "expected_oracle_enabled": expect_oracle, "native_results": arm,
            "diagnostics": diagnostics, "errors": errors,
            "diagnostics_valid": not errors}


def _stderr_path(stderr_dir: Path, ai: int, seed: int, tag: str) -> Path:
    suffix = tag if tag.startswith("_") else f"_{tag}"
    return stderr_dir / f"ai{ai}_{M52_LABEL}_seed{seed}{suffix}.stderr.log"


def _match_sdk_steps(log_path: Path, seat: int, steps: list[dict]) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    sdk_by_round: dict[int, list[list[int]]] = {}
    sdk_count: Counter[int] = Counter()
    for line in text.splitlines():
        match = SDK_LINE_RE.search(line)
        if not match:
            continue
        round_no, player, label, raw = match.groups()
        if int(player) == seat and label == M52_LABEL:
            sdk_count[int(round_no)] += 1
            sdk_by_round[int(round_no)] = _sdk_ops(raw)
    checks, errors = [], []
    for step in steps:
        round_no = int(step["round"])
        if sdk_count[round_no] != 1:
            errors.append(f"round {round_no}: expected one SDK action record for P{seat}, found {sdk_count[round_no]}")
            continue
        actual = sdk_by_round[round_no]
        same_chosen = actual == step["chosen"]
        same_new_hit = not (step["new"] == 1 and step["hit"] == 1) or actual == step["action"]
        if not same_chosen:
            errors.append(f"round {round_no}: chosen action {step['chosen']} != SDK action {actual}")
        if not same_new_hit:
            errors.append(f"round {round_no}: new+hit proposal {step['action']} != SDK action {actual}")
        checks.append({"round": round_no, "proposal": step["action"], "chosen": step["chosen"],
                       "sdk_action": actual, "new_hit": step["new"] == 1 and step["hit"] == 1,
                       "chosen_matches_sdk": same_chosen, "new_hit_matches_sdk": same_new_hit})
    return {"valid": not errors, "steps_checked": len(checks), "errors": errors, "checks": checks}


def audit(candidate_dir: Path, stderr_dir: Path, seeds: list[int], candidate_tag: str,
          baseline_dir: Path | None = None, baseline_tag: str | None = None, *,
          opponent_label: str = RUNNERUP_LABEL, require_build_only: bool = False) -> dict[str, Any]:
    candidate = _audit_arm(candidate_dir, stderr_dir, seeds, candidate_tag,
                           expect_oracle=True, opponent_label=opponent_label,
                           require_build_only=require_build_only)
    report: dict[str, Any] = {"seeds": seeds, "candidate": candidate, "baseline": None, "paired_effect": None}
    if baseline_dir is not None:
        if not baseline_tag:
            raise ValueError("baseline stderr tag is required with baseline-dir")
        baseline = _audit_arm(baseline_dir, stderr_dir, seeds, baseline_tag,
                              expect_oracle=False, opponent_label=opponent_label)
        report["baseline"] = baseline
        report["paired_effect"] = paired.paired_effect(candidate["native_results"],
            baseline["native_results"], seeds)
    report["diagnostics_valid"] = candidate["diagnostics_valid"] and (
        report["baseline"] is None or report["baseline"]["diagnostics_valid"])
    report["native_results_complete"] = candidate["native_results"]["complete"] and (
        report["baseline"] is None or report["baseline"]["native_results"]["complete"])
    report["complete"] = report["diagnostics_valid"] and report["native_results_complete"] and (
        report["baseline"] is not None and report["paired_effect"]["complete"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True,
                        help="SDK `seed.log`/`seedr.log` folder for C050")
    parser.add_argument("--baseline-dir", type=Path,
                        help="optional matched C002 SDK log folder")
    parser.add_argument("--stderr-dir", type=Path, default=ROOT / "match_results")
    parser.add_argument("--seeds", default="8750500-8750507",
                        help="inclusive seed range or comma list; supports smaller covered blocks")
    parser.add_argument("--candidate-stderr-tag", default="C050A_8750500")
    parser.add_argument("--baseline-stderr-tag", default="C050B_8750500")
    parser.add_argument("--opponent-label", default=RUNNERUP_LABEL,
                        help="SDK label for the actual opponent, independent of the proposal source")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="allow nonterminal smoke logs; never counts them as match results")
    parser.add_argument("--require-build-only", action="store_true",
                        help="require candidate startup gate and audit accepted/discarded proposal families")
    parser.add_argument("--out", type=Path, help="optional new JSON report path (exclusive create)")
    args = parser.parse_args()
    try:
        seeds = _seeds(args.seeds)
        report = audit(_resolve(args.candidate_dir), _resolve(args.stderr_dir), seeds,
            args.candidate_stderr_tag,
            None if args.baseline_dir is None else _resolve(args.baseline_dir), args.baseline_stderr_tag,
            opponent_label=args.opponent_label, require_build_only=args.require_build_only)
    except ValueError as exc:
        parser.error(str(exc))
    if args.out:
        out = _resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(f"[audit] seeds={len(seeds)} diagnostics_valid={report['diagnostics_valid']} "
          f"native_results_complete={report['native_results_complete']} complete={report['complete']}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    complete = report["diagnostics_valid"] and (args.diagnostic_only or report["complete"])
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
