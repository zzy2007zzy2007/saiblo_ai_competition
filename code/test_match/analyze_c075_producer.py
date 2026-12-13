"""C075 producer audit. Replay SDK operations with event probes in a temporary C++ copy.

Only the optional --out file persists. No match, checkpoint or engine is changed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from statistics import mean, median

from audit_external_paired import read_engine_result
from replay_adaptive_decisions import ACTION_RE, OP_RE

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "code/cpp_engine"
MIRROR = ROOT / "training_history/c075_vs_c002_m52_8752300_20261213"
LOGS = ROOT / "match_results/ladder_logs"
LABEL = "az_bridge_ai_m52_criticleaf"
TYPES = {4, 41, 42, 43}
BATCHES = [
    (MIRROR, 8752300, 32, "C075", "C002"),
    (LOGS / "c075_runnerup_7_22_20261213", 7, 16, "C075", "runnerup"),
    (LOGS / "E3_G99_CRITICLEAF_VS_RUNNERUP_16", 7, 8, "C002", "runnerup"),
    (LOGS / "C002_M52_RU_15_22_J8_20261203", 15, 8, "C002", "runnerup"),
]

# Use the same operations as binding.cpp. Keep the entire half-turn in one
# validation call, and reject a replay rather than skipping an illegal action.
MAIN = r"""
#include "game.hpp"
#include <iostream>
extern int probe_phase;
int main() {
    Game g;
    int seed, n;
    std::cin >> seed >> n;
    g.init_game(seed, "enhanced", false);
    for (int r=0; r<n; ++r) {
        if (g.is_ended() || g.get_round()!=r) return 2;
        for (probe_phase=0; probe_phase<2; ++probe_phase) {
            std::vector<Operation> ops;
            int k, t, a, b;
            if (!(std::cin>>k)) return 3;
            while (k--) {
                if (!(std::cin>>t>>a>>b)) return 4;
                if (t==11 || (21<=t && t<=24)) ops.emplace_back(t,-1,-1,a,b);
                else if (t==12) ops.emplace_back(t,a,b,-1,-1);
                else if (t==13) ops.emplace_back(t,a,-1,-1,-1);
                else ops.emplace_back(t,-1,-1,-1,-1);
            }
            std::string err;
            if (!g.apply_operation(ops, probe_phase, err)) {
                std::cerr << r << " p" << probe_phase << " " << err;
                return 5;
            }
        }
        g.next_round();
        std::cout<<"S "<<g.get_round();
        for (auto t:g.tower_snapshot())
            std::cout<<" "<<t[0]<<" "<<t[3]<<" "<<t[1]<<" "<<t[2]<<" "<<t[4]<<" "<<t[5];
        std::cout<<" "<<g.coin(0)<<" "<<g.coin(1)<<"\n";
    }
    std::cout<<"Z "<<g.is_ended()<<" "<<g.get_round()<<" "<<g.get_winner()
             <<" "<<g.get_base_hp(0)<<" "<<g.get_base_hp(1)
             <<" "<<g.coin(0)<<" "<<g.coin(1)<<"\n";
}
"""


def build(tmp):
    # Observe exact source ID at spawn and settled damage at manage_ants().
    # Adjacent cells can overlap. Inferring source or arrival from final
    # positions would also miss the game-ending partial settlement.
    for folder in ("include", "src"):
        shutil.copytree(ENGINE / folder, tmp / folder)
    shutil.copy2(ENGINE / "m1_support.cpp", tmp)
    game = tmp / "src/game.cpp"
    src = game.read_text(encoding="utf-8")

    def inject(anchor, code):
        nonlocal src
        if src.count(anchor) != 1:
            raise RuntimeError(f"check engine event site: {anchor!r}")
        src = src.replace(anchor, code + "\n" + anchor)

    for action, tower, target in [
        ("tower.upgrade(TowerType(op.get_args()));", "tower", "op.get_args()"),
        ("defensive_tower->downgrade(new_type);", "(*defensive_tower)", "int(new_type)"),
    ]:
        inject(action, f'printf("U %d %d %d %d %d %d %d\\n", round, player, id, '
               f'int({tower}.get_type()), {target}, {tower}.get_x(), {tower}.get_y());')
    for statement, var, reason in [
        ("\n            tower.set_destroy();", "tower", "lightning"),
        ("\n            other.set_destroy();", "other", "combat_blast"),
        ("\n        tower.set_destroy();", "tower", "ant_attack"),
    ]:
        inject(statement, f'\nif ({var}.is_producer()) printf("{reason} %d %d %d\\n", '
               f'round, probe_phase, {var}.get_id());')
    inject("ants.back().trail_cells = {Pos(cell.first, cell.second)};",
           r'printf("B %d %d %d %d %d %d %d %d\n", round, tower.get_player(), tower.get_id(), '
           r'int(tower.get_type()), ant_id, int(kind), cell.first, cell.second);')
    for status in ("Success", "Fail", "TooOld"):
        anchor = re.findall(r"ant_it->get_status\(\) == Ant::Status::" + status + r"\)\s*\{", src)
        if len(anchor) != 1:
            raise RuntimeError(f"check ant removal site: {status}")
        src = src.replace(anchor[0], anchor[0] + f'\nprintf("{status} %d %d %d\\n", '
                          'round, ant_it->get_id(), ant_it->get_player());')
    game.write_text("#include <cstdio>\nint probe_phase;\n" + src, encoding="utf-8")
    (tmp / "probe.cpp").write_text(MAIN, encoding="ascii")
    sources = "game ant map building coin item operation aco comm_judger output".split()
    exe = tmp / ("probe.exe" if os.name == "nt" else "probe")
    # Avoid a different libstdc++ from the Python environment on Windows.
    link = ["-static"] if os.name == "nt" else []
    subprocess.run(["g++", *link, "-std=c++17", "-O2", "-ffp-contract=off", "-Iinclude",
                    *(f"src/{s}.cpp" for s in sources), "m1_support.cpp", "probe.cpp",
                    "-o", exe.name], cwd=tmp, check=True, env=dict(os.environ, TMP=str(tmp), TEMP=str(tmp)))
    return exe


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def replay(exe, directory, seed, seat, a, b):
    mirror = directory == MIRROR
    path = directory / (f"seed{seed}_p{seat}.log" if mirror else f"{seed}{'r' if seat else ''}.log")
    result = read_engine_result(path, seed, seat, LABEL, LABEL if mirror else b)
    n = result["rounds"]
    log = path.read_text(encoding="utf-8")
    require("[bridge] judge=cpp_engine" in log, "unexpected judge")
    if mirror:
        for p, actor in ((seat, "c074_e3_quiet_balanced_frozen96.pt"),
                         (1-seat, "ppo_v3_e3_long/iter0150.pt")):
            require(re.search(rf"^\[bridge\] AI{p} spec: .*AZAI_M52_ACTOR_CKPT.*{re.escape(actor)}'",
                              log, re.M), "unexpected mirror actor")
    payload = [seed, n]
    states = {}
    decisions = 0
    for line in log.splitlines():
        m = ACTION_RE.match(line)
        if m:
            require((int(m[1]), int(m[2])) == divmod(decisions, 2), f"decision {decisions}")
            ops = OP_RE.findall(m[3])
            require(m[3].count("Operation(") == len(ops) and (ops or not m[3]), line)
            payload.append(len(ops))
            payload.extend(x for op in ops for x in op)
            decisions += 1
        elif " towers=[" in line and " coins=[" in line:
            r, *values = map(int, re.findall(r"-?\d+", line))
            require(r not in states, f"duplicate snapshot {r}")
            states[r] = values
        elif line.strip().startswith("RESULT "):
            coins = list(map(int, re.search(r"coins=(-?\d+),(-?\d+)", line).groups()))
    require(decisions == 2*n, f"incomplete trace ({decisions}/{2*n})")
    proc = subprocess.run([exe], input=" ".join(map(str, payload)), text=True,
                          cwd=exe.parent, capture_output=True)
    require(proc.returncode == 0, f"probe {proc.returncode}: {proc.stderr}")
    hp = [result["hp"], result["opponent_hp"]]
    if seat == 1:
        hp.reverse()
    expected = [1, n, result["winner_side"], *hp, *coins]
    active, pending = {}, {}
    episodes = [[], []]
    arrivals = [0, 0]
    checked, terminal = 0, None

    def close(tid, r, phase, reason):
        e = active.pop(tid)
        e.update(end=r, phase=phase, reason=reason,
                 lifetime=r-e["start"]+int(phase == 2))

    for line in proc.stdout.splitlines():
        event, *fields = line.split()
        v = list(map(int, fields))
        if event == "U":
            r, p, tid, old, new, x, y = v
            if old not in TYPES and new not in TYPES:
                continue
            if old not in TYPES:
                require(tid not in active and old == 0 and new == 4, line)
                active[tid] = dict(tower=tid, player=p, xy=[x, y], start=r, changes=[], ants=[])
                episodes[p].append(active[tid])
            e = active[tid]
            require(p == e["player"] and (not e["changes"] or e["changes"][-1][2] == old), line)
            e["changes"].append([r, old, new])
            if new not in TYPES:
                close(tid, r, p, "downgrade")
        elif event in ("lightning", "combat_blast", "ant_attack"):
            r, phase, tid = v
            close(tid, r, phase, event)
        elif event == "B":
            r, p, tid, level, aid, kind, x, y = v
            e = active[tid]
            require(aid not in pending and p == e["player"] and level == e["changes"][-1][2], line)
            ant = dict(id=aid, born=r, type=level, xy=[x, y], kind=("worker", "combat")[kind],
                       fate="censored")
            e["ants"].append(ant)
            pending[aid] = (p, ant)
        elif event in ("Success", "Fail", "TooOld"):
            r, aid, p = v
            arrivals[p] += int(event == "Success")
            if aid in pending:
                owner, ant = pending.pop(aid)
                require(owner == p and r > ant["born"], line)
                ant.update(fate=event, end=r, lifetime=r-ant["born"])
        elif event == "S":
            r, *values = v
            require(r == checked+1 and values == states.pop(r, None), f"SDK towers/coins round {r}")
            current = {values[i]: values[i+4] for i in range(0, len(values)-2, 6)
                       if values[i+4] in TYPES}
            require(current == {tid: e["changes"][-1][2] for tid, e in active.items()}, line)
            checked += 1
        elif event == "Z":
            terminal = v
        else:
            raise ValueError(line)
    require(not states and checked == n and terminal == expected, f"{terminal=} {expected=} {checked=}")
    for tid in list(active):
        close(tid, n, None, "censored")
    for side in episodes:
        for e in side:
            e["counts"] = ant_counts(e["ants"])
    for owner, ant in pending.values():
        ant["observed_rounds"] = n-1-ant["born"]
    for p, team, other in ((seat, a, b), (1-seat, b, a)):
        yield dict(team=team, opponent=other, seat=p, seed=seed, rounds=n,
                   win=int(result["winner_side"] == p), hp_diff=hp[p]-hp[1-p],
                   all_arrivals=arrivals[p], episodes=episodes[p], log=str(path.relative_to(ROOT)))


def ant_counts(ants):
    counts = Counter(a["fate"] for a in ants)
    return dict(born=len(ants), arrived=counts["Success"], failed=counts["Fail"],
                too_old=counts["TooOld"], censored=counts["censored"],
                arrival_per_birth=counts["Success"]/len(ants) if ants else None)


def summary(rows):
    episodes = [e for row in rows for e in row["episodes"]]
    lives = [e["lifetime"] for e in episodes]
    ants = [ant for e in episodes for ant in e["ants"]]
    total = ant_counts(ants)
    return dict(games=len(rows), wins=sum(row["win"] for row in rows),
                mean_hp_diff=mean(row["hp_diff"] for row in rows) if rows else None,
                all_arrivals=sum(row["all_arrivals"] for row in rows),
                episodes=len(episodes), no_birth=sum(not e["ants"] for e in episodes),
                tower_rounds=sum(lives), median_lifetime=median(lives) if lives else None,
                reasons=Counter(e["reason"] for e in episodes),
                upgrades=Counter(new for e in episodes for r, old, new in e["changes"] if new > old),
                births_per_game=len(ants)/len(rows) if rows else None,
                arrived_per_game=total["arrived"]/len(rows) if rows else None,
                total=total, by_kind={k: ant_counts([a for a in ants if a["kind"] == k])
                                     for k in ["worker", "combat"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON file, including episodes and fate records")
    parser.add_argument("--smoke", action="store_true", help="first seed pair of each of four batches")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("output already exists")
    rows = []
    temp = "C:/Temp" if os.name == "nt" and Path("C:/Temp").is_dir() else None
    with tempfile.TemporaryDirectory(dir=temp) as d:
        exe = build(Path(d))
        for directory, first, count, a, b in BATCHES:
            print("checking", directory.name, flush=True)
            for i in range(2 if args.smoke else 2*count):
                seed, seat = first+i//2, i%2
                try:
                    rows.extend(replay(exe, directory, seed, seat, a, b))
                except Exception as exc:
                    raise RuntimeError(f"{directory.name} {seed=} {seat=}") from exc
    groups = defaultdict(list)
    for row in rows:
        groups[row["team"] + "_vs_" + row["opponent"]].append(row)
    report = {}
    for name, group in groups.items():
        report[name] = dict(all=summary(group),
                            with_producer=summary([r for r in group if r["episodes"]]),
                            without_producer=summary([r for r in group if not r["episodes"]]),
                            by_seat={p: summary([r for r in group if r["seat"] == p]) for p in (0, 1)})
        print(name, json.dumps(report[name]["all"]))
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(dict(smoke=args.smoke, games_checked=len(rows)//2, summary=report, rows=rows,
                           notes=[
                               "Association only. Groups include both seats of each replay.",
                               "Zero-based rounds. changes=[round,old,new]. One episode spans producer subtypes.",
                               "Lifetime counts settlement starts including the fatal settlement, excluding "
                               "action-phase destruction. Phase 0/1 is the acting seat, 2 settlement, null terminal.",
                               "Censored towers at end n and ants not settled by termination remain in denominators.",
                               "Ant kind at birth. Only manage_ants Success events count as arrivals. "
                               "Birth happens after movement, so the first possible arrival is born+1.",
                               "All SDK tower/coin snapshots and terminal HP, winner, rounds and coins verified. "
                               "Actor labels use audited batch paths and mirror SDK actor specs."
                           ]), out, indent=2)


if __name__ == "__main__":
    main()
