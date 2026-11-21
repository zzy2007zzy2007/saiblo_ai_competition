"""M35 诊断：**"每回合闪电次数" vs 强度的跨臂对照表**（只读现有裁判日志，不跑对局）。

用法： python _tmp_m35_lightning_table.py

对每个 `match_results/ladder_logs/<batch>`：
* 从裁判日志算每臂的 ops/round、BUILD/UPGRADE/DOWNGRADE/LIGHTNING 占比；
* 从 RESULT 行算每臂的胜率（`ai0_label` 按 token 后缀判定）、Δhp；
* ⇒ **闪电/回合 = LIGHTNING% × ops/round**，与胜率并列。

⚠️ 混杂声明：不同批次的对手/座位/局长不同 ⇒ **只能同批内比较**；跨批的秩相关仅作**粗筛**参考。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("match_results/ladder_logs")
ROUND_OP = re.compile(r"\[round (\d+)\] p(\d)\(([^)]+)\) 原文=.*?-> \[(.*?)\]\s*$")
OPTYPE = re.compile(r"op_type=<OperationType\.(\w+): (\d+)>")
RESULT = re.compile(
    r"RESULT seed=(\S+) p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?"
    r"verdict=(\S+) engine_winner=(\S+) rounds=(\d+) terminal=(\S+) base_hp=(\d+),(\d+)")


def batch_stats(d: Path) -> dict:
    ops = defaultdict(list)
    kinds = defaultdict(Counter)
    wins = defaultdict(lambda: [0, 0, []])          # label -> [win, n, dhp list]
    for f in sorted(d.glob("*.log")):
        tok = f.stem
        t = f.read_text(encoding="utf-8", errors="replace")
        for line in t.splitlines():
            m = ROUND_OP.search(line)
            if m:
                label = m.group(3).strip()
                ks = [k for k, _v in OPTYPE.findall(m.group(4))]
                ops[label].append(len(ks))
                for k in ks:
                    kinds[label][k] += 1
        for m in RESULT.finditer(t):
            if m.group(6) != "engine":
                continue
            p0, p1, w = m.group(2), m.group(3), m.group(4)
            ai0 = p1 if tok.endswith("r") else p0
            hp = (int(m.group(10)), int(m.group(11)))
            dhp = hp[0] - hp[1] if ai0 == p0 else hp[1] - hp[0]
            for lbl in (p0, p1):
                pass
            wins[ai0][1] += 1
            wins[ai0][2].append(dhp)
            if w == ai0:
                wins[ai0][0] += 1
    out = {}
    for label in set(list(ops) + list(wins)):
        o = np.asarray(ops.get(label, [0.0]), dtype=float)
        kk = kinds.get(label, Counter())
        tot = max(sum(kk.values()), 1)
        light = kk.get("LIGHTNING", kk.get("USE_LIGHTNING_STORM", 0))
        w, n, dh = wins.get(label, [0, 0, []])
        out[label] = {
            "ops": float(o.mean()), "light_pct": 100.0 * light / tot,
            "light_per_round": (100.0 * light / tot / 100.0) * float(o.mean()),
            "build_pct": 100.0 * kk.get("BUILD_TOWER", 0) / tot,
            "down_pct": 100.0 * kk.get("DOWNGRADE_TOWER", 0) / tot,
            "upg_pct": 100.0 * kk.get("UPGRADE_TOWER", 0) / tot,
            "wr": (100.0 * w / n) if n else float("nan"),
            "n": n, "dhp": (sum(dh) / len(dh)) if dh else float("nan"),
        }
    return out


def main() -> int:
    rows = []
    for d in sorted(BASE.iterdir()):
        if not d.is_dir() or not list(d.glob("*.log")):
            continue
        for label, s in batch_stats(d).items():
            rows.append((d.name, label, s))
    hdr = (f"{'批次':22s} {'臂':26s} {'局':>3s} {'胜率':>7s} {'dhp':>7s} "
           f"{'ops/回':>6s} {'LIGHT%':>6s} {'**闪/回**':>8s} {'BUILD%':>6s} {'DOWN%':>6s} {'UPG%':>5s}")
    print(hdr)
    print("-" * len(hdr))
    for batch, label, s in rows:
        print(f"{batch[:22]:22s} {label[:26]:26s} {s['n']:3d} {s['wr']:6.1f}% {s['dhp']:+7.2f} "
              f"{s['ops']:6.2f} {s['light_pct']:5.1f}% {s['light_per_round']:8.4f} "
              f"{s['build_pct']:5.1f}% {s['down_pct']:5.1f}% {s['upg_pct']:4.1f}%")

    # ── 跨臂秩相关（粗筛；混杂已声明）────────────────────────────────────
    pts = [(s["light_per_round"], s["wr"]) for _b, _l, s in rows
           if s["n"] >= 4 and np.isfinite(s["wr"])]
    if len(pts) >= 4:
        x = np.asarray([p[0] for p in pts])
        y = np.asarray([p[1] for p in pts])

        def rank(a):
            order = a.argsort()
            r = np.empty_like(order, dtype=float)
            r[order] = np.arange(len(a), dtype=float)
            return r
        rho = float(np.corrcoef(rank(x), rank(y))[0, 1])
        print(f"\n跨臂 Spearman(闪/回, 胜率) = {rho:+.3f}（n={len(pts)}；**混杂未控**，只作粗筛）")
        print("⚠️ 不同批次的对手/座位/局长不同 ⇒ 真正的结论只能来自同批内比较。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
