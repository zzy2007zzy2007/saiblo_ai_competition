"""M20 读数汇总：把 `_m20_ppo_vs_external.sh` 的产物变成一张表（2026-11-19）。

**只读**，不改任何对局产物。三个来源，各自负责一件事：

| 来源 | 给什么 | 为什么不能从别处拿 |
|---|---|---|
| `match_results/ladder_logs/<TAG>/<tok>.log` 的 `RESULT` 行 | 胜负 / 回合 / `base_hp` / 裁判侧 illegal / verdict | 裁判（`match_via_sdk.py`）打的，是唯一权威判词 |
| `match_results/ladder_logs/<TAG>/_run.log` 的 `[tok] rc=… N min` | **每局墙钟** | ladder 逐局记的；AI 侧不知道整局时长 |
| `…/dec/dec_seed*_p*.jsonl`（`AZAI_PPO_DEC_LOG`） | **每决策墙钟** p50/p95、24 类动作直方图、HOLD 率、非法计数 | AI 侧自己写的；周期日志会被 bridge 硬杀，逐决策文件不会 |

我方座位由 **token 约定**定（与 ladder/`match_via_sdk` 一致）：`7` ⇒ 我们执 P0；`7r` ⇒ 我们执 P1。
⚠️ 不能用标签定 —— A=B 自检时两个 AI 同名（`OPP=ppo`），只有 token/`winner_side` 能区分。

用法：
    $P code/test_match/_m20_summarize.py --tag M20_VS_RUNNERUP \
        --logdir match_results/ladder_logs/M20_VS_RUNNERUP \
        --dec match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/dec \
        --stderr match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/stderr \
        --json match_results/m20_ppo_vs_external/M20_VS_RUNNERUP/summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

CLASS_SHORT = {0: "BUILD", 1: "UP_HEAVY", 2: "UP_HEAVY+", 3: "UP_ICE", 4: "UP_BEWITCH",
               5: "UP_QUICK", 6: "UP_QUICK+", 7: "UP_DOUBLE", 8: "UP_SNIPER", 9: "UP_MORTAR",
               10: "UP_MORTAR+", 11: "UP_PULSE", 12: "UP_MISSILE", 13: "UP_PROD_FAST",
               14: "UP_PROD_SIEGE", 15: "UP_PROD_MEDIC", 16: "DOWNGRADE", 17: "LIGHTNING",
               18: "EMP", 19: "DEFLECTOR", 20: "EVASION", 21: "UP_BASE_SPEED", 22: "UP_BASE_ANT",
               23: "HOLD"}

RESULT_RE = re.compile(
    r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?"
    r"verdict=(\S+) engine_winner=(\S+) rounds=(\d+) terminal=(\S+) base_hp=(\d+),(\d+)")
WALL_RE = re.compile(r"^\[(\S+)\] rc=(-?\d+)\s+([0-9.]+) min", re.M)


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def our_side(tok: str) -> int:
    """`7` ⇒ 我们 P0；`7r` ⇒ 我们 P1（= ladder 的 `runnerup_first` 语义）。"""
    return 1 if tok.endswith("r") else 0


def read_result(logdir: Path, tok: str) -> dict | None:
    p = logdir / f"{tok}.log"
    if not p.exists():
        return None
    last = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RESULT_RE.search(ln)
        if m:
            last = m
    if last is None:
        return None
    g = last.groups()
    return {"token": tok, "seed": int(g[0]), "p0": g[1], "p1": g[2], "winner": g[3],
            "winner_side": g[4], "verdict": g[5], "rounds": int(g[7]),
            "terminal": bool(g[8]), "hp": [int(g[9]), int(g[10])]}


def read_dec(dec_dir: Path, tok: str, side: int) -> dict:
    """逐决策 JSONL（本方座位那个文件）。返回 `{ms, cls_hist, ops, hold, n}`。"""
    seed = int(tok[:-1] if tok.endswith("r") else tok)
    path = dec_dir / f"dec_seed{seed:05d}_p{side}.jsonl"
    out = {"path": str(path), "n": 0, "ms": [], "cls_hist": [0] * 24, "ops": 0, "hold": 0}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if rec.get("tag") != "dec":
            continue
        out["n"] += 1
        out["ms"].append(float(rec.get("ms") or 0.0))
        c = int(rec.get("cls", -1))
        if 0 <= c < 24:
            out["cls_hist"][c] += 1
        if rec.get("op"):
            out["ops"] += 1
        else:
            out["hold"] += 1
    return out


def last_int(text: str, key: str) -> int | None:
    vals = re.findall(rf"{re.escape(key)}=([0-9]+)", text)
    return int(vals[-1]) if vals else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M20 读数汇总（只读）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--opp", default="")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--dec", default="")
    ap.add_argument("--stderr", default="")
    ap.add_argument("--stderr-stem", default="ppo_bridge_ai")
    ap.add_argument("--seeds", default="7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    logdir = Path(args.logdir)
    dec_dir = Path(args.dec) if args.dec else None
    st_dir = Path(args.stderr) if args.stderr else None
    toks = args.seeds.split()

    walls = {m.group(1): (int(m.group(2)), float(m.group(3)))
             for m in WALL_RE.finditer((logdir / "_run.log").read_text(encoding="utf-8",
                                                                      errors="replace")
                                       if (logdir / "_run.log").exists() else "")}

    games: list[dict] = []
    for tok in toks:
        r = read_result(logdir, tok)
        if r is None:
            games.append({"token": tok, "missing": True})
            continue
        side = our_side(tok)
        hp_ours, hp_opp = r["hp"][side], r["hp"][1 - side]
        ws = r["winner_side"]
        won = (ws == ("p0" if side == 0 else "p1"))
        draw = (ws == "draw")
        rec = {**r, "our_side": side, "hp_ours": hp_ours, "hp_opp": hp_opp,
               "dhp": hp_ours - hp_opp, "won": bool(won), "draw": bool(draw),
               "wall_min": walls.get(tok, (None, None))[1]}
        if dec_dir is not None:
            d = read_dec(dec_dir, tok, side)
            rec["dec"] = {k: d[k] for k in ("n", "ops", "hold", "cls_hist")}
            rec["dec"]["p50_ms"] = pct(d["ms"], 0.50)
            rec["dec"]["p95_ms"] = pct(d["ms"], 0.95)
            rec["dec"]["max_ms"] = max(d["ms"]) if d["ms"] else float("nan")
            rec["dec"]["mean_ms"] = (sum(d["ms"]) / len(d["ms"])) if d["ms"] else float("nan")
            rec["_ms"] = d["ms"]
        if st_dir is not None:
            f = st_dir / f"ai{side}_{args.stderr_stem}_seed{r['seed']}.stderr.log"
            if f.exists():
                txt = f.read_text(encoding="utf-8", errors="replace")
                rec["our_illegal_total"] = last_int(txt, "illegal_total")
                rec["our_mismatch"] = last_int(txt, "mismatch")
                rec["our_checked"] = last_int(txt, "checked_ops")
        games.append(rec)

    valid = [g for g in games if not g.get("missing") and g.get("verdict") in ("engine", "hp_tiebreak")]
    invalid = [g for g in games if g.get("missing") or g.get("verdict") not in ("engine", "hp_tiebreak")]
    wins = sum(1 for g in valid if g["won"])
    losses = sum(1 for g in valid if not g["won"] and not g["draw"])
    draws = sum(1 for g in valid if g["draw"])
    n = len(valid)
    ci = wilson(wins, n) if n else (float("nan"), float("nan"))
    dhps = [g["dhp"] for g in valid]
    dhp_mean = sum(dhps) / len(dhps) if dhps else float("nan")
    dhp_se = (math.sqrt(sum((x - dhp_mean) ** 2 for x in dhps) / (len(dhps) - 1) / len(dhps))
              if len(dhps) > 1 else float("nan"))
    all_ms = [x for g in valid for x in g.get("_ms", [])]
    # ⚠️ "unknown" 与 "0" 必须分开：日志被 bridge 硬杀得太早时没有周期行 ⇒ 拿不到 illegal_total，
    #    这时报 0 就是**假读数**（`sum(None or 0)` 的坑）。
    n_unknown_ill = sum(1 for g in valid if g.get("our_illegal_total") is None)
    n_unknown_mis = sum(1 for g in valid if g.get("our_mismatch") is None)
    hist = [0] * 24
    for g in valid:
        for i, v in enumerate(g.get("dec", {}).get("cls_hist", [])):
            hist[i] += int(v)
    tot_dec = sum(g.get("dec", {}).get("n", 0) for g in valid)
    tot_hold = sum(g.get("dec", {}).get("hold", 0) for g in valid)
    by_seat = {s: {"w": sum(1 for g in valid if g["our_side"] == s and g["won"]),
                   "n": sum(1 for g in valid if g["our_side"] == s)} for s in (0, 1)}

    summary = {
        "tag": args.tag, "opp": args.opp, "n_valid": n, "n_invalid": len(invalid),
        "wins": wins, "losses": losses, "draws": draws,
        "winrate": (wins / n) if n else float("nan"),
        "winrate_ci95": list(ci),
        "dhp_mean": dhp_mean, "dhp_se": dhp_se,
        "by_seat": by_seat,
        "tot_min": sum(g["wall_min"] for g in valid if g.get("wall_min")),
        "wall_min": [g.get("wall_min") for g in valid],
        "decisions": tot_dec, "hold": tot_hold,
        "hold_pct": (100.0 * tot_hold / tot_dec) if tot_dec else float("nan"),
        "p50_ms": pct(all_ms, 0.50), "p95_ms": pct(all_ms, 0.95),
        "max_ms": max(all_ms) if all_ms else float("nan"),
        "class_hist": {CLASS_SHORT[i]: int(hist[i]) for i in range(24) if hist[i]},
        "class_hist_raw": hist,
        "our_illegal_total": sum(g.get("our_illegal_total") or 0 for g in valid),
        "our_mismatch": sum(g.get("our_mismatch") or 0 for g in valid),
        "our_illegal_unknown": n_unknown_ill, "our_mismatch_unknown": n_unknown_mis,
        "invalid": [{"token": g["token"], "verdict": g.get("verdict")} for g in invalid],
        "games": [{k: v for k, v in g.items() if not k.startswith("_")} for g in games],
    }

    print("")
    print(f"======== [{args.tag}] 汇总（对手={args.opp or '?'}）========")
    print(f"  有效局 {n} / 无效 {len(invalid)}   **{wins}W-{losses}L-{draws}D**  "
          f"胜率 {100.0 * wins / n if n else float('nan'):.1f}%  "
          f"Wilson95% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]%")
    print(f"  Δhp(我-敌) {dhp_mean:+.2f} ± {dhp_se:.2f} (se)   座位: "
          f"P0 {by_seat[0]['w']}/{by_seat[0]['n']}  P1 {by_seat[1]['w']}/{by_seat[1]['n']}")
    if valid:
        wl = [g["wall_min"] for g in valid if g.get("wall_min")]
        print(f"  墙钟: 合计 {sum(wl):.1f} min  每局 p50 {pct(wl, .5):.1f} / max {max(wl):.1f} min"
              if wl else "  墙钟: -")
    print(f"  决策 {tot_dec}  HOLD {tot_hold} ({100.0 * tot_hold / tot_dec if tot_dec else 0:.1f}%)  "
          f"每决策 p50 {pct(all_ms, .5):.1f} ms / p95 {pct(all_ms, .95):.1f} ms / "
          f"max {max(all_ms) if all_ms else float('nan'):.1f} ms")
    ill_txt = (f"{summary['our_illegal_total']}" if not n_unknown_ill
               else f"{summary['our_illegal_total']}（{n_unknown_ill}/{n} 局未知）")
    mis_txt = (f"{summary['our_mismatch']}" if not n_unknown_mis
               else f"{summary['our_mismatch']}（{n_unknown_mis}/{n} 局未知）")
    print(f"  我们侧 illegal_total={ill_txt}  mismatch={mis_txt}")
    tot = max(1, tot_dec)
    print("  动作分布: " + "  ".join(f"{CLASS_SHORT[i]}={hist[i]}({100 * hist[i] / tot:.1f}%)"
                                    for i in range(24) if hist[i]))
    print("  逐局:")
    for g in games:
        if g.get("missing"):
            print(f"    {g['token']:>4} 缺日志")
            continue
        print(f"    {g['token']:>4} P{g['our_side']} {g['verdict']:<10} "
              f"{'胜' if g['won'] else ('平' if g['draw'] else '负')} "
              f"hp={g['hp_ours']},{g['hp_opp']} Δ{g['dhp']:+d} r={g['rounds']} "
              f"{g.get('wall_min') or float('nan'):.1f}min dec={g.get('dec', {}).get('n', '?')} "
              f"hold={g.get('dec', {}).get('hold', '?')}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
