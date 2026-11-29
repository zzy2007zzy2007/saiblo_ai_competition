"""从 A/B 的驱动日志快速汇总胜负 / 配对 dhp（`ab_search_modes.py` 的 out-dir）。

不依赖 `analyze_fireable_vs_hardcode_ab.py`（那个还要重放行为），只做"最快速的一眼读数"，
用于链条跑到一半时看进度。判据口径相同：只有 `verdict=engine` 算有效局；
A = 日志文件名里的座位后缀 `_p<k>`。

用法：
    python code/test_match/summarize_ab_logs.py match_results/<out-dir>
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize_ab_logs.py <out-dir>")
    out_dir = Path(sys.argv[1])
    out_dir = out_dir if out_dir.is_absolute() else (REPO / out_dir)
    if not out_dir.is_dir():
        raise SystemExit(f"not a dir: {out_dir}")

    rows = []
    for f in sorted(out_dir.glob("seed*_p*.log")):
        m = re.match(r"seed(\d+)_p(\d)", f.stem)
        if not m:
            continue
        seed, side = int(m.group(1)), int(m.group(2))
        txt = f.read_text(encoding="utf-8", errors="replace")
        res = [ln for ln in txt.splitlines() if ln.strip().startswith("RESULT")]
        if not res:
            continue
        ln = res[-1]

        def g(k, d="?"):
            mm = re.search(k + r"=([^ ]+)", ln)
            return mm.group(1) if mm else d

        ws, verdict = g("winner_side"), g("verdict")
        hp = re.search(r"base_hp=(\d+),(\d+)", ln)
        hp0, hp1 = (int(hp.group(1)), int(hp.group(2))) if hp else (None, None)
        a_seat = side
        rows.append(dict(seed=seed, side=side, verdict=verdict, winner_side=ws,
                         a_won=(ws == f"p{a_seat}"),
                         a_hp=(hp0 if a_seat == 0 else hp1),
                         b_hp=(hp1 if a_seat == 0 else hp0),
                         dhp=(hp0 if a_seat == 0 else hp1) - (hp1 if a_seat == 0 else hp0),
                         rounds=int(g("rounds", "0"))))

    valid = [r for r in rows if r["verdict"] == "engine"]
    n = len(valid)
    wins = sum(1 for r in valid if r["a_won"])
    print(f"{out_dir.name}: {len(rows)} games with RESULT, valid(verdict=engine) {n}")
    print(f"[1] A win rate {wins}W-{n - wins}L = "
          f"{100.0 * wins / n if n else float('nan'):.1f}%")
    by_seed: dict[int, list[dict]] = {}
    for r in valid:
        by_seed.setdefault(r["seed"], []).append(r)
    paired = [st.mean([x["dhp"] for x in v]) for v in by_seed.values() if len(v) == 2]
    if paired:
        m = st.mean(paired)
        se = st.stdev(paired) / len(paired) ** 0.5 if len(paired) > 1 else float("nan")
        print(f"[2] paired dhp (A-B, n={len(paired)} seeds): mean={m:+.2f} se={se:.2f} "
              f"per-seed={[round(x, 1) for x in paired]}")
    print(f"\n{'token':<14}{'verdict':<12}{'winner':<8}{'A_hp':>5}{'B_hp':>5}{'dhp':>5}{'rounds':>7}")
    for r in valid:
        print(f"seed{r['seed']}_p{r['side']:<4}{r['verdict']:<12}{r['winner_side']:<8}"
              f"{r['a_hp']:>5}{r['b_hp']:>5}{r['dhp']:>+5}{r['rounds']:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
