"""Paired native replay and lightning accounting for C055, C056 and C057."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import audit_c050_sniper_trajectory as native
from audit_c055_champion import C055_DICT, STARTUP
from audit_external_paired import read_engine_result
from my_ai.az_intent.game_state_facade import GameStateFacade
from SDK.utils.constants import MAX_ROUND, SUPER_WEAPON_STATS, SuperWeaponType

LABEL = "az_bridge_ai_m52_c055_quiet_rebuild"
LATE = 161
STORM = SuperWeaponType.LIGHTNING_STORM
COST = int(SUPER_WEAPON_STATS[STORM].cost)
STOCK = re.compile(r"^\[c055\] r=(\d+) p=(\d+) reason=(\w+) stock=(\[.*\]) total_s=")
ARMS = ("candidate", "baseline")


def telemetry(path: Path, seat: int, actions: dict) -> tuple[str, dict]:
    """Verify exactly one post-cutoff decision per round, including stock-only returns."""
    records = {}
    versions = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if startup := STARTUP.match(line):
                if startup.groups()[:2] != ("1", "160"):
                    raise ValueError(f"{path}: unexpected enable flag or cutoff")
                versions.append("C055")
                continue
            elif line.startswith("[c056] joint_build=1"):
                versions.append("C056")
            elif line.startswith("[c057] lightning_reserve=1"):
                versions.append("C057")
            if match := C055_DICT.match(line):
                row = ast.literal_eval(match[1])
            elif match := STOCK.match(line):
                row = dict(r=int(match[1]), p=int(match[2]), reason=match[3],
                           stock=ast.literal_eval(match[4]))
            elif line.startswith("[c055] "):
                raise ValueError(f"{path}: invalid C055 telemetry {line[:120]}")
            else:
                continue
            r = row["r"]
            if r in records or row["p"] != seat or r not in actions:
                raise ValueError(f"{path}: duplicate or invalid decision at {r}")
            expected = row["group"] if row["reason"] == "accepted" else row["stock"]
            if actions[r][seat] != expected:
                raise ValueError(f"{path}: SDK action differs from deployment at {r}")
            records[r] = row
    if versions not in (["C055"], ["C055", "C056"], ["C055", "C057"]):
        raise ValueError(f"{path}: unexpected startup {versions}")
    if records.keys() != set(range(LATE, len(actions))):
        raise ValueError(f"{path}: incomplete or out-of-range deployment records")
    return versions[-1], records


def reserve_check(state, seat: int, cd: int, version: str, row: dict) -> bool:
    """Independently replay the proposed group even when the wrapper vetoed it."""
    veto = row["reason"] == "lightning_reserve"
    if version != "C057" or row["reason"] not in (
            "accepted", "score_not_strictly_better", "lightning_reserve"):
        if veto or "reserve_min" in row:
            raise ValueError(f"Unexpected reserve telemetry at {row['r']}")
        return False
    child = state.clone()
    group = row["group"]
    if [op[0] for op in group] != [13, 11]:
        raise ValueError(f"Invalid C057 group at {row['r']}")
    _, accepted = child._g.apply_operation_list(seat, group)
    coins = int(child._g.coin(seat))
    minimum = 0 if state.round_index + cd >= MAX_ROUND else max(0, COST - 3 * (cd // 2))
    if (accepted != len(group) or row["lightning_cd"] != cd or row["reserve_min"] != minimum
            or row["coins_after"] != coins or veto != (coins < minimum)):
        raise ValueError(f"Invalid C057 reserve telemetry at {row['r']}")
    return True


def replay(path: Path, result: dict, stderr_dir: Path) -> tuple[dict, dict, list]:
    seed, seat = result["seed"], result["seat"]
    actions = native._parse_actions(path)
    if set(actions) != set(range(result["rounds"])) or any(set(a) != {0, 1} for a in actions.values()):
        raise ValueError(f"{path}: incomplete SDK actions")
    stderr = stderr_dir / f"ai{seat}_{LABEL}_seed{seed}_{path.parent.name}.stderr.log"
    version, records = telemetry(stderr, seat, actions)
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    last_quick, discrepancies, observations = {}, [], []
    for r in range(result["rounds"]):
        for p in (0, 1):
            ops = actions[r][p]
            if p == seat:
                pre = int(state.coins[p])
                cd = int(state.weapon_cooldowns[p, STORM])
                available = cd == 0 and pre >= COST
                if available != native._cold(state, p, [21, 9, 9]):
                    raise ValueError(f"{path}: storm availability mismatch at {r}")
                row = records.get(r, {"reason": "before_cutoff"})
                checked = reserve_check(state, seat, cd, version, row)
            native._apply_checked(state, p, ops, r, p, 0, last_quick, {}, discrepancies)
            if p == seat:
                spend = pre - int(state.coins[p])
                kinds = [op[0] for op in ops]
                added_single = kinds == [11] and row["reason"] == "accepted"
                veto = row["reason"] == "lightning_reserve"
                if veto and kinds not in ([], [13]):
                    raise ValueError(f"{path}: unexpected reserve fallback at {r}")
                observations.append(dict(
                    decisions=1, coins=pre, ready=cd == 0, ready_unaffordable=cd == 0 and pre < COST,
                    available=available, fired=21 in kinds, single=kinds == [11],
                    single_spend=spend if kinds == [11] else 0, added_single=added_single,
                    added_single_spend=spend if added_single else 0, downgrades=kinds == [13],
                    refund=-spend if kinds == [13] else 0, rebuild=kinds == [13, 11],
                    rebuild_spend=spend if kinds == [13, 11] else 0, reserve_checks=checked,
                    reserve_veto=veto, reserve_veto_to_hold=veto and not kinds,
                    reserve_veto_to_downgrade=veto and kinds == [13], actual_hold=not kinds))
        state.advance_round()
    hp = [int(state.bases[p].hp) for p in (seat, 1 - seat)]
    if (not state.terminal or state.winner != result["winner_side"]
            or hp != [result["hp"], result["opponent_hp"]]):
        raise ValueError(f"{path}: replay terminal mismatch")
    details = dict(version=version, terminal=result, dry_cold_differences=len(discrepancies),
                   reasons=Counter(row["reason"] for row in records.values()))
    return details, actions, observations


def totals(items) -> Counter:
    result = Counter()
    for item in items:
        result.update(item)
    return result


def opponent_limits(path: Path, r: int) -> list[str] | None:
    if not path.is_file():
        return None
    marker = f"[MCTS:TimeLimit] round={r} ".encode()
    end = f"[Policy] Collect: round={r + 1} ".encode()
    limits = []
    with path.open("rb") as stream:
        for line in stream:
            if marker in line:
                limits.append(line.decode(errors="replace").strip())
            if end in line:
                break
    return limits


def compare(paths: dict, results: dict, stderr_dir: Path, opponent: str) -> dict:
    games = {arm: replay(paths[arm], results[arm], stderr_dir) for arm in ARMS}
    end = min(res["rounds"] for res in results.values())
    a, b = (games[arm][1] for arm in ARMS)
    first = next(((r, p) for r in range(end) for p in (0, 1) if a[r][p] != b[r][p]), None)
    seat = results["candidate"]["seat"]
    row = dict(seed=results["candidate"]["seed"], seat=seat, common_end_exclusive=end,
               early_equal=first is None or first[0] >= LATE, first=None)
    if first:
        r, p = first
        row["first"] = dict(r=r, p=p, own=p == seat, candidate=a[r][p], baseline=b[r][p])
        if p != seat:
            prefix = f"ai{p}_{opponent}_seed{row['seed']}_"
            row["first"]["opponent_time_limits"] = {
                arm: opponent_limits(stderr_dir / f"{prefix}{path.parent.name}.stderr.log", r)
                for arm, path in paths.items()}
    for arm, (details, _, observations) in games.items():
        row[arm] = dict(details, early=totals(observations[:LATE]),
                        common=totals(observations[LATE:end]), full_late=totals(observations[LATE:]))
    return row


def summary(rows: list) -> dict:
    output = {}
    for arm in ARMS:
        versions = {row[arm]["version"] for row in rows}
        if len(versions) > 1:
            raise ValueError(f"Mixed versions for {arm}: {versions}")
        output[arm] = {window: totals(row[arm][window] for row in rows)
                       for window in ("early", "common", "full_late")}
        output[arm]["version"] = next(iter(versions), None)
        output[arm]["wins"] = sum(row[arm]["terminal"]["win"] for row in rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--stderr-dir", type=Path, default=native.ROOT / "match_results")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--opponent-label", default="champion")
    parser.add_argument("--live", action="store_true", help="List pairs missing a terminal result separately")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("expected a positive seed count")
    dirs = dict(candidate=args.candidate_dir, baseline=args.baseline_dir)
    rows, pending, complete_seeds = [], [], []
    for seed in range(args.seed_start, args.seed_start + args.seed_count):
        count = 0
        for seat, suffix in enumerate(("", "r")):
            paths = {arm: directory / f"{seed}{suffix}.log" for arm, directory in dirs.items()}
            results = {}
            for arm, path in paths.items():
                if args.live and (not path.exists() or not any(
                        line.lstrip().startswith("RESULT ") for line in path.read_text(encoding="utf8").splitlines())):
                    continue
                results[arm] = read_engine_result(path, seed, seat, LABEL, args.opponent_label)
            if len(results) != 2:
                pending.append(dict(seed=seed, seat=seat, missing=sorted(paths.keys() - results.keys())))
                continue
            rows.append(compare(paths, results, args.stderr_dir, args.opponent_label))
            count += 1
        if count == 2:
            complete_seeds.append(seed)
    identical = [row for row in rows if row["early_equal"]]
    report = dict(method="Early SDK r=0..160. Common r=161..min(rounds)-1. Full late r>=161. Coins sum pre-action gold.",
                  directories={arm: str(path) for arm, path in dirs.items()},
                  complete=not pending, expected_pairs=args.seed_count * 2, compared_pairs=len(rows),
                  complete_seeds=complete_seeds, pending=pending, summary=summary(rows),
                  early_equal_pairs=len(identical), early_equal_summary=summary(identical), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"compared={len(rows)}/{args.seed_count * 2} early_equal={len(identical)} complete_seeds={complete_seeds}")
    for arm, result in report["summary"].items():
        print(arm, result["version"], "common", dict(result["common"]))


if __name__ == "__main__":
    main()
