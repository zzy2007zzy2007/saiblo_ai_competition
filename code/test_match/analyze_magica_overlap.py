"""Compare backed-up Magica paths with the ordered actions in SDK match logs."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
ACTION = re.compile(r"\s*\[round (\d+)\] p([01])\(([^)]*)\) 原文=(.+?) -> ")


def _group(ops):
    out = []
    for op in ops:
        if not 1 <= len(op) <= 3 or not all(type(v) is int for v in op):
            raise ValueError(f"bad operation {op!r}")
        out.append(tuple(op) + (-1,) * (3 - len(op)))
    return tuple(out)


def _parse_actions(raw):
    lines = ast.literal_eval(raw).strip().splitlines()
    if not lines or int(lines[0]) != len(lines) - 1:
        raise ValueError(f"bad operation count {raw!r}")
    return _group([list(map(int, row.split())) for row in lines[1:]])


def read_match(path, seed, seat):
    actions, result = {}, {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            m = ACTION.match(line)
            if m:
                t, p, label, raw = m.groups()
                key = (int(t), int(p))
                if key in actions:
                    raise ValueError(f"{path}: duplicate actions at {key}")
                actions[key] = (label, _parse_actions(raw))
            elif line.strip().startswith("RESULT seed="):
                if result:
                    raise ValueError(f"{path}: multiple results")
                result = dict(re.findall(r"(\w+)=(\S+)", line))
    if (result.get("seed") != str(seed) or result.get("verdict") not in ("engine", "hp_tiebreak")
            or result.get("illegal") != "0" or "magica" not in result[f"p{seat}"].lower()):
        raise ValueError(f"{path}: missing or invalid SDK result / champion seat {result}")
    n = int(result["rounds"])
    if n < 1 or len(actions) != 2 * n or any(
            t >= n or label != result[f"p{p}"] for (t, p), (label, _) in actions.items()):
        raise ValueError(f"{path}: incomplete rounds or inconsistent labels")
    return [(actions[t, 0][1], actions[t, 1][1]) for t in range(n)], result


def read_trace(path, n):
    by_root = defaultdict(list)
    seen = set()
    markers = set()
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            t, sim = row["root"], row["sim"]
            if not 0 <= t < n or sim < -1 or (t, sim) in seen:
                raise ValueError(f"{path}:{line_no}: duplicate or invalid root/sim {t}/{sim}")
            seen.add((t, sim))
            if sim == -1:
                if row["rounds"]:
                    raise ValueError(f"{path}:{line_no}: nonempty root marker")
                markers.add(t)
            else:
                by_root[t].append(tuple((_group(a), _group(b)) for a, b in row["rounds"]))
    if not markers or not set(by_root).issubset(markers):
        raise ValueError(f"{path}: missing search markers")
    return markers, by_root


def _rate(hits, total):
    return hits / total if total else None


def _distribution(counts):
    n = sum(counts.values())
    return {"n": n, "mean": _rate(sum(x * count for x, count in counts.items()), n),
            "max": max(counts, default=None), "hist": dict(sorted(counts.items()))}


class Prefix:
    """Count a path once per reachable depth and a root once per reachable depth."""

    def __init__(self):
        self.lengths = Counter()
        self.hits = Counter()
        self.root_lengths = Counter()
        self.best = Counter()
        self.full_paths = self.full_roots = 0
        self.full_eligible_paths = self.full_eligible_roots = 0
        self.uniform_root_mean = self.uniform_root_full = 0.

    def record(self, pairs):
        longest = best = 0
        full = eligible = False
        count = prefix_sum = n_full = n_eligible = 0
        for length, prefix, complete in pairs:
            if length == 0:
                continue
            longest = max(longest, length)
            best = max(best, prefix)
            self.lengths[length] += 1
            self.hits[prefix] += 1
            count += 1
            prefix_sum += prefix
            if complete:
                n_eligible += 1
                n_full += prefix == length
                eligible = True
                self.full_eligible_paths += 1
                self.full_paths += prefix == length
                full |= prefix == length
        if longest:
            self.uniform_root_mean += prefix_sum / count
            if n_eligible:
                self.uniform_root_full += n_full / n_eligible
            self.root_lengths[longest] += 1
            self.best[best] += 1
            self.full_eligible_roots += eligible
            self.full_roots += full

    def report(self):
        paths = sum(self.lengths.values())
        roots = sum(self.root_lengths.values())
        depth = {}
        for h in range(1, max(self.lengths, default=0) + 1):
            p, a, r, b = [sum(count for x, count in counts.items() if x >= h)
                          for counts in (self.lengths, self.hits, self.root_lengths, self.best)]
            depth[h] = dict(paths=p, path_hits=a, path_rate=_rate(a, p),
                            roots=r, root_hits=b, root_rate=_rate(b, r))
        return dict(paths=paths, roots=roots, path_prefix=_distribution(self.hits),
                    mean_uniform_root=_rate(self.uniform_root_mean, roots),
                    full_uniform_root=_rate(self.uniform_root_full, self.full_eligible_roots),
                    root_best_prefix=_distribution(self.best), path_length=_distribution(self.lengths),
                    root_max_length=_distribution(self.root_lengths), full_paths=self.full_paths,
                    full_eligible_paths=self.full_eligible_paths, full_eligible_roots=self.full_eligible_roots,
                    full_path_rate=_rate(self.full_paths, self.full_eligible_paths), full_roots=self.full_roots,
                    full_root_rate=_rate(self.full_roots, self.full_eligible_roots), depth=depth)


def _prefix(sim, actual, seat, both, *, start=0, hold=False):
    for j in range(start, len(sim)):
        own, other = ((), ()) if hold else (sim[j][seat], sim[j][1 - seat])
        # The real P0 action is observed before P1 searches at the root.
        if own != actual[j][seat] or (both and (j or seat == 0) and other != actual[j][1 - seat]):
            return j - start
    return len(sim) - start


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.metrics = {kind + "_" + side: Prefix()
                        for kind in ("inclusive", "future", "future_hold")
                        for side in ("self", "both")}
        self.metrics["continuous_both"] = Prefix()
        self.metrics["next_action_self"] = Prefix()

    def add(self, actual, seat, paths, searched):
        c = self.counts
        c["decisions"] += 1
        c["searched"] += searched
        c["root_hold"] += not actual[0][seat]
        c["backups"] += len(paths)
        c["empty_paths"] += sum(not p for p in paths)
        c["truncated_paths"] += sum(len(p) > len(actual) for p in paths)
        sims = [p for p in paths if p]
        matched = [s for s in sims if s[0][seat] == actual[0][seat]]
        c["sim_future_rounds"] += sum(len(s)-1 for s in sims)
        c["sim_future_opponent_actions"] += sum(bool(pair[1-seat]) for s in sims for pair in s[1:])
        c["sim_unobserved_root_replies"] += sum(bool(s[0][1]) for s in sims if seat == 0)
        c["complete_root_paths"] += len(sims)
        c["self_match_paths"] += len(matched)
        c["roots_without_complete_path"] += not sims
        c["roots_without_self_match_given_path"] += bool(sims) and not matched
        c["roots_with_self_match"] += bool(matched)
        c["self_match_without_future"] += bool(matched) and (
            len(actual) == 1 or not any(len(s) > 1 for s in matched))
        if seat == 0:
            hits = sum(s[0][1] == actual[0][1] for s in matched)
            c["p0_reply_paths"] += len(matched)
            c["p0_reply_hits"] += hits
            c["p0_reply_roots"] += bool(matched)
            c["p0_reply_root_hits"] += hits > 0
        else:
            c["p1_observed_p0_disagreements"] += sum(s[0][0] != actual[0][0] for s in sims)
        def windows(source, both, start=0, hold=False):
            for s in source:
                visible = s[:len(actual)]
                yield (len(visible) - start, _prefix(visible, actual, seat, both, start=start, hold=hold),
                       len(visible) == len(s))

        # For P0, a wrong reply at t breaks the sequence before t+1.
        self.metrics["continuous_both"].record(
            (n, hit if seat or s[0][1] == actual[0][1] else 0, complete)
            for s, (n, hit, complete) in zip(matched, windows(matched, True, start=1)))
        if len(actual) > 1 and actual[1][seat]:
            self.metrics["next_action_self"].record(windows(matched, False, start=1))
        for side, both in (("self", False), ("both", True)):
            self.metrics["inclusive_" + side].record(
                windows(sims, both))
            for key, hold in (("future_", False), ("future_hold_", True)):
                self.metrics[key + side].record(
                    windows(matched, both, start=1, hold=hold))

    def report(self):
        c = self.counts
        return dict(counts=dict(c), root_reply_p0=dict(
            paths=c["p0_reply_paths"], path_hits=c["p0_reply_hits"],
            path_rate=_rate(c["p0_reply_hits"], c["p0_reply_paths"]),
            roots=c["p0_reply_roots"], root_hits=c["p0_reply_root_hits"],
            root_rate=_rate(c["p0_reply_root_hits"], c["p0_reply_roots"])),
            metrics={k: metric.report() for k, metric in self.metrics.items()})


def analyze(log_dir, trace_dir):
    total = Summary()
    groups = {key: Summary() for key in ("hold", "nonhold", "p0", "p1")}
    games = {}
    for path in sorted(log_dir.glob("*.log")):
        m = re.fullmatch(r"(\d+)(r?)", path.stem)
        if not m:
            continue
        seed = int(m[1])
        seat = 0 if m[2] else 1
        actual, result = read_match(path, seed, seat)
        markers, paths = read_trace(trace_dir / f"{seed}_{seat}.jsonl", len(actual))
        single = Summary()
        for t, pair in enumerate(actual):
            bucket = groups["nonhold" if pair[seat] else "hold"]
            for group in (total, single, bucket, groups[f"p{seat}"]):
                group.add(actual[t:], seat, paths[t], t in markers)
        games[path.stem] = dict(seat=seat, result=result, **single.report())
    if not games:
        raise ValueError(f"no SDK match logs in {log_dir}")
    return dict(log_dir=str(log_dir), trace_dir=str(trace_dir), games=games,
                combined=total.report(), groups={k: v.report() for k, v in groups.items()},
                notes=[
                    "inclusive starts at t; P1's known P0 root action is ignored.",
                    "future starts at t+1 given a matching own root action, regardless of opponent reply.",
                    "future_hold predicts no actions over the identical eligible windows.",
                    "Only positive observed lengths count. Prefixes stop at game end. Full-hit rates exclude truncated paths.",
                    "At depth h, count only paths/roots reaching h; a hit is one continuous prefix.",
                    "Full root hit means at least one entire eligible path matched, even if short.",
                    "Rates are fractions. Repeated simulations are retained.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(ROOT / "match_results" / "ladder_logs" / args.tag, args.trace_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"games={len(report['games'])} counts={report['combined']['counts']}")
    for name, metric in report["combined"]["metrics"].items():
        print(name, "paths", metric["paths"], "roots", metric["roots"],
              "mean", metric["path_prefix"]["mean"], "best_mean", metric["root_best_prefix"]["mean"])


if __name__ == "__main__":
    main()
