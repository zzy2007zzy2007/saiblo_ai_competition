"""M20 轨迹诊断：从 `AZAI_PPO_TRACE=1` 的逐回合 trace 里读"我们 vs 对手"的**局面演化**（只读）。

动机：M20 主测量是 0W-16L，光有胜负说明不了"亚军强在哪"。逐回合 trace 免费给了
`hp=[hp_p0, hp_p1]`、`coins=[c_p0, c_p1]`、`towers=<双方合计>`（`ppo_v3_ai.py:501-503`），
按**我们自己的座位**换算成 `hp_us/hp_opp`、`coins_us/coins_opp` 就能看出：
  * 我们是从第几回合开始掉血、有没有反打（hp_us 的斜率）；
  * **钱**：我们花光了还是攒着？对手的钱是攒着还是花掉（亚军终局常留 400-800 金币）；
  * **塔**：全场塔数的走势（造塔竞赛谁领先）。
另外把每局收尾 summary 里的 `decode_fail / error_hold / illegal_self / hold` 汇总 ——
这几条是"桥接是不是在静默降级成 HOLD"的硬证据（必须全 0）。

用法：
    $P code/test_match/_m20_traj.py --stderr match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/stderr \
        --seeds "7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r" --stem ppo_bridge_ai \
        --json match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/traj.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TRACE_RE = re.compile(r"round=(\d+) hp=\[(\d+), (\d+)\] coins=\[(\d+), (\d+)\] towers=(\d+)")
SUM_RE = re.compile(r"\[summary\] (\{.*\})")
SAMPLE_ROUNDS = (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500)


def ours_side(tok: str) -> int:
    return 1 if tok.endswith("r") else 0


def med(xs: list[float]) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M20 逐回合轨迹诊断（只读）")
    ap.add_argument("--stderr", required=True)
    ap.add_argument("--stem", default="ppo_bridge_ai")
    ap.add_argument("--seeds", default="7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    st = Path(args.stderr)
    per_round: dict[int, dict[str, list[float]]] = {
        r: {"hp_us": [], "hp_opp": [], "c_us": [], "c_opp": [], "tw": []} for r in SAMPLE_ROUNDS}
    games: list[dict] = []
    checks = {"decode_fail": 0, "error_hold": 0, "illegal_self": 0, "mismatch": 0,
              "illegal_total": 0, "n_summary": 0, "hold": 0, "decisions": 0}
    for tok in args.seeds.split():
        seed = int(tok[:-1] if tok.endswith("r") else tok)
        side = ours_side(tok)
        f = st / f"ai{side}_{args.stem}_seed{seed}.stderr.log"
        if not f.exists():
            games.append({"token": tok, "missing": str(f)})
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        rows = []
        for m in TRACE_RE.finditer(txt):
            rd = int(m.group(1))
            hp = [int(m.group(2)), int(m.group(3))]
            c = [int(m.group(4)), int(m.group(5))]
            rows.append({"round": rd, "hp_us": hp[side], "hp_opp": hp[1 - side],
                         "c_us": c[side], "c_opp": c[1 - side], "tw": int(m.group(6))})
        for r in SAMPLE_ROUNDS:
            hit = [x for x in rows if x["round"] == r]
            if not hit:
                near = min(rows, key=lambda x: abs(x["round"] - r)) if rows else None
                hit = [near] if near else []
            for x in hit:
                per_round[r]["hp_us"].append(x["hp_us"])
                per_round[r]["hp_opp"].append(x["hp_opp"])
                per_round[r]["c_us"].append(x["c_us"])
                per_round[r]["c_opp"].append(x["c_opp"])
                per_round[r]["tw"].append(x["tw"])
        # 第一次"我们 HP 落后"的回合 + 最后一次"我们 HP 领先"的回合
        first_behind = next((x["round"] for x in rows if x["hp_us"] < x["hp_opp"]), None)
        last_ahead = max((x["round"] for x in rows if x["hp_us"] > x["hp_opp"]), default=None)
        games.append({"token": tok, "rounds": len(rows), "first_behind": first_behind,
                      "last_ahead": last_ahead,
                      "final": (rows[-1] if rows else None),
                      "min_hp_us": min((x["hp_us"] for x in rows), default=None),
                      "max_tw": max((x["tw"] for x in rows), default=None)})
        sm = None
        for m in SUM_RE.finditer(txt):
            sm = m
        if sm:
            try:
                s = json.loads(sm.group(1))
            except json.JSONDecodeError:
                s = None
            if s:
                checks["n_summary"] += 1
                for k in ("decode_fail", "error_hold", "illegal_self", "mismatch", "illegal_total",
                          "hold", "decisions"):
                    checks[k] += int(s.get(k) or 0)

    print("")
    print(f"=== 轨迹（中位数，n={len([g for g in games if 'missing' not in g])} 局）===")
    print(f"  {'round':>5}  {'hp_us':>6} {'hp_opp':>6}  {'coins_us':>8} {'coins_opp':>9}  {'towers':>6}")
    for r in SAMPLE_ROUNDS:
        d = per_round[r]
        if not d["hp_us"]:
            continue
        print(f"  {r:>5}  {med(d['hp_us']):>6.0f} {med(d['hp_opp']):>6.0f}  "
              f"{med(d['c_us']):>8.0f} {med(d['c_opp']):>9.0f}  {med(d['tw']):>6.0f}")
    fb = [g["first_behind"] for g in games if g.get("first_behind") is not None]
    la = [g["last_ahead"] for g in games if g.get("last_ahead") is not None]
    print(f"\n  第一次落后的回合（中位/最小）: {med(fb) if fb else None} / {min(fb) if fb else None}")
    print(f"  最后一次领先的回合（中位/最大）: {med(la) if la else None} / {max(la) if la else None}")
    print(f"  单局最低 hp_us 的中位: {med([g['min_hp_us'] for g in games if g.get('min_hp_us') is not None])}")
    print(f"  全场最大塔数（中位）: {med([g['max_tw'] for g in games if g.get('max_tw') is not None])}")
    print(f"\n=== 桥接健康度（收尾 summary 汇总，{checks['n_summary']}/{len(games)} 局有 summary）===")
    print(f"  decode_fail={checks['decode_fail']}  error_hold={checks['error_hold']}  "
          f"illegal_self={checks['illegal_self']}  illegal_total={checks['illegal_total']}  "
          f"mismatch={checks['mismatch']}")
    print(f"  HOLD {checks['hold']}/{checks['decisions']}"
          f"（{100.0 * checks['hold'] / max(1, checks['decisions']):.1f}%）")
    print("  逐局: " + "  ".join(f"{g['token']}:r{g.get('rounds')}/fb{g.get('first_behind')}"
                                for g in games))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"per_round_median": {
            r: {k: med(v) for k, v in d.items()} for r, d in per_round.items() if d["hp_us"]},
            "games": games, "checks": checks}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
