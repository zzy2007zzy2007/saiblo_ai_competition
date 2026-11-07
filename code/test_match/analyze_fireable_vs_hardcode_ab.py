"""fireable vs 硬编码 HOLD_ONLY 的配对分析（2026-11-07）。

读两样东西，**不重跑对局**：
  ① `--out-dir` 里的 `seed<seed>_p<side>.log`（`ab_search_modes.py` 写的驱动日志）⇒ 胜负 / 局数 / 终局 HP
     （解析一律走 `_tmp_ladder.read_game`，与 `ab_search_modes`/`analyze_paired` 同一套判据）
  ② `training_history/progress/<out_dir.name>_<stamp>/az_progress_seed<seed>_<tag>_p<side>.txt`
     （**驱动**逐回合写的 trace，见 `match_via_sdk.py` 的 `GameTrace`）⇒ 用 cpp 引擎**确定性重放**
     出每个决策时刻的 `coins / cd / 塔数 / 合法选项`，再对上这一回合**实际发出**的 op。

为什么必须重放而不是直接数 stderr 里的 op 次数：
  "cd==0 时该不该建塔"这个问题的分母是**决策时刻的 cd 与金币**，而 `[azai] round=` 那行
  只有 hp/coins/塔，没有 cd；`--trace-ops` 那行只有 op。两者都不够，且拼起来会错位。
  重放同时给出"当时能不能建（合法性）"和"实际建了没有"，才能区分
  **"值网让它不想建"** 和 **"它压根没得选"**。

口径约定：
  · `A 座位 = trace 文件名后缀 `_p<k>``（`ab_search_modes` 的 `DSH_PROGRESS_SUFFIX` 就是这个）；
    `B 座位 = 1-k`。A = 被测臂（fireable），B = 对照臂（硬编码 HOLD_ONLY / pin）。
  · 一个"决策"= 一个回合（回合内先手/后手各一次决策，trace 一行含双方 op）。
  · `act` 归类用 `pin_save34_probe.classify`（一回合多条 op 时按"最花钱的那类"记名）。
  · Δhp = A 终局 HP − B 终局 HP（`terminal` 行的 hp，正 = A 优势）；按 seed 先平均两座位再统计
    （配对抵消先手偏差，口径同 `analyze_qnet_prior_ab.py`）。

用法：
    python -u code/test_match/analyze_fireable_vs_hardcode_ab.py \
        --out-dir match_results/fireable_vs_hardcode_ab_20261107 \
        --stderr-tag fvh --seeds 100-107 \
        --label-a "A(fireable 66维,无HOLD_ONLY)" --label-b "B(HOLD_ONLY=1)" \
        --json match_results/fireable_vs_hardcode_ab_20261107/summary.json
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code", REPO / "code" / "test_match", REPO / "code" / "cpp_engine",
           REPO / "Ant-Game"):
    sys.path.insert(0, str(_p))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[attr-defined]
except (AttributeError, ValueError):
    pass
import os  # noqa: E402

try:                                    # cpp 引擎 DLL
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except (OSError, AttributeError):
    pass

from _tmp_ladder import read_game  # noqa: E402  noqa: F401  (复用判词口径)
from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from arm_salvage_gold import NAME_RE, _HEAD, split_sides  # noqa: E402
from pin_save34_probe import classify, legal_options  # noqa: E402

VALID_VERDICT = "engine"
OP_NAMES = {11: "建塔", 12: "升级", 13: "拆塔/降级", 21: "闪电", 22: "EMP",
            23: "偏转", 24: "急避", 31: "升产速", 32: "升产蚁"}
LIGHT = 21


# ─────────────────────────────────────────────────────────────── 统计小工具
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def t_ci(xs: list[float], z: float = 2.31) -> tuple[float, float, float, float]:
    """(mean, se, lo, hi)；z=2.31 ≈ t(0.975, df=7)，与 `analyze_qnet_prior_ab.py` 同口径。"""
    if not xs:
        return (float("nan"),) * 4
    m = st.mean(xs)
    se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return (m, se, m - z * se, m + z * se)


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "—"


def _parse_seeds(spec: str) -> list[int]:
    """`100-107` / `100,101` / `100 101` → list[int]。"""
    out: list[int] = []
    for chunk in re.split(r"[,\s]+", spec.strip()):
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(chunk))
    return out


# ─────────────────────────────────────────────────────────────── 重放
def find_trace(prog_dirs: list[Path], seed: int, a_seat: int, tag: str) -> Path | None:
    """在**多个**候选 progress 目录里找 `az_progress_seed<seed>_<tag>_p<a_seat>.txt`。

    为什么要多个：`progress._ensure_dir` 的目录名带**批次时间戳**，而 `--resume` 续跑会开一个新目录
    ⇒ 一批实验的 trace 可能分散在 `progress/<tag>_<stamp1>/` 和 `progress/<tag>_<stamp2>/` 两处
    （本批就踩到了：前 5 局在 161846 目录、重跑的 11 局在 190334 目录）。
    `prog_dirs` 按**新→旧**排，先命中先用。
    """
    mid = f"_{tag}" if tag else ""
    for d in prog_dirs:
        p = d / f"az_progress_seed{seed}{mid}_p{a_seat}.txt"
        if p.is_file():
            return p
    for d in prog_dirs:                  # 容错：tag 前后下划线写法不同
        cand = sorted(d.glob(f"az_progress_seed{seed}*_p{a_seat}.txt"))
        cand = [c for c in cand if tag in c.name] or cand
        if cand:
            return cand[0]
    return None


def replay_trace(path: Path) -> dict:
    """确定性重放一局 → 双方每个决策点的读数。不校验胜负（胜负来自驱动日志）。"""
    m = NAME_RE.match(path.name)
    if not m:
        raise ValueError(f"trace 文件名不认识: {path.name}")
    seed, a_seat = int(m.group(1)), int(m.group(2))
    state = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    rows: list[dict] = []
    diverge = 0
    bad = 0
    terminal = ""
    rounds = 0
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.rstrip()
        if not ln:
            continue
        if ln.startswith("terminal"):
            terminal = ln
            break
        hm = _HEAD.match(ln)
        if not hm:
            bad += 1
            continue
        rnd = int(hm.group(1))
        hp_trace = (int(hm.group(2)), int(hm.group(3)))
        g_trace = (int(hm.group(4)), int(hm.group(5)))
        ops0, ops1 = split_sides(hm.group(6))
        cur_hp = tuple(int(b.hp) for b in state.bases)
        cur_g = tuple(int(c) for c in state.coins)
        if rnd != int(state.round_index) or cur_hp != hp_trace or cur_g != g_trace:
            diverge += 1
        for sd, ops in ((0, ops0), (1, ops1)):
            lo = legal_options(state, sd)
            tw = list(state.towers_of(sd))
            rows.append(dict(
                seed=seed, a_seat=a_seat, side=sd, round=rnd,
                is_a=(sd == a_seat),
                coins=int(cur_g[sd]), hp=int(cur_hp[sd]), hp_opp=int(cur_hp[1 - sd]),
                n_towers=len(tw),
                cd=int(lo.get("cd", -1)),
                act=classify(ops), n_ops=len(ops),
                ops=[int(o.op_type) for o in ops],
                opt_build=bool(lo["build"]), opt_upg=bool(lo["upgrade"]),
                opt_down=bool(lo["downgrade"]), opt_light=bool(lo["lightning"]),
                n_opt=int(lo["n_opt"]),
                bld_cost=int(lo["costs"].get("build", -1)),
            ))
        state.apply_operation_list(0, ops0)
        state.apply_operation_list(1, ops1)
        state.advance_round()
        rounds += 1
    return dict(path=path, seed=seed, a_seat=a_seat, rows=rows, rounds=rounds,
                diverge=diverge, bad_lines=bad, terminal=terminal)


# ─────────────────────────────────────────────────────────────── 行为聚合
def new_acc() -> dict:
    return dict(dec=0, hold=0, ops=collections.Counter(), act=collections.Counter(),
                coins=[], n90=0,
                # cd==0 切片
                cd0=0, cd0_build=0, cd0_optbuild=0, cd0_hold=0, cd0_light=0,
                cd0_optlight=0, cd0_coins=[], cd0_ge90=0, cd0_ge90_light=0,
                cd0_ge90_build=0,
                # cd>0 切片（对照）
                cdpos=0, cdpos_build=0, cdpos_optbuild=0)


def feed(acc: dict, r: dict, min_round: int = 0) -> None:
    """把一局里的一个决策点喂进累加器。`min_round` > 0 时只看后期（§2.4 的"开局不算"口径）。"""
    if r["round"] < min_round:
        return
    acc["dec"] += 1
    acc["coins"].append(r["coins"])
    if r["coins"] >= 90:
        acc["n90"] += 1
    if not r["ops"]:
        acc["hold"] += 1
    for t in r["ops"]:
        acc["ops"][t] += 1
    acc["act"][r["act"]] += 1
    if r["cd"] == 0:
        acc["cd0"] += 1
        acc["cd0_coins"].append(r["coins"])
        if r["act"] == "build":
            acc["cd0_build"] += 1
        if r["opt_build"]:
            acc["cd0_optbuild"] += 1
        if not r["ops"]:
            acc["cd0_hold"] += 1
        if LIGHT in r["ops"]:
            acc["cd0_light"] += 1
        if r["opt_light"]:
            acc["cd0_optlight"] += 1
        if r["coins"] >= 90:
            acc["cd0_ge90"] += 1
            if LIGHT in r["ops"]:
                acc["cd0_ge90_light"] += 1
            if r["act"] == "build":
                acc["cd0_ge90_build"] += 1
    elif r["cd"] > 0:
        acc["cdpos"] += 1
        if r["act"] == "build":
            acc["cdpos_build"] += 1
        if r["opt_build"]:
            acc["cdpos_optbuild"] += 1


def print_acc(tag: str, acc: dict) -> None:
    dec = acc["dec"]

    def rate(n: int, d: int) -> str:
        return f"{pct(n, d)} (n={d})"

    print(f"  ── {tag}：{dec} 个决策")
    print(f"     HOLD 率 {rate(acc['hold'], dec)}")
    for t in (11, 12, 13, 21, 22, 23, 24, 31, 32):
        c = acc["ops"].get(t, 0)
        if c:
            print(f"       {OP_NAMES.get(t, t):10s}({t}) {c:6d} 次 = "
                  f"{100.0 * c / dec:5.1f} 次/100 决策")
    print(f"     金币中位 {st.median(acc['coins']) if acc['coins'] else '—'}  "
          f"金币≥90 的决策占比 {pct(acc['n90'], dec)}")
    print(f"     【cd==0 切片】{acc['cd0']} 个决策（{pct(acc['cd0'], dec)}）")
    print(f"       建塔（实际建了）      {rate(acc['cd0_build'], acc['cd0'])}")
    print(f"       建塔（当时**能**建）  {rate(acc['cd0_optbuild'], acc['cd0'])}")
    print(f"       ⇒ 能建但没建          "
          f"{pct(acc['cd0_optbuild'] - acc['cd0_build'], acc['cd0_optbuild'])} "
          f"(n={acc['cd0_optbuild']})")
    print(f"       HOLD                  {rate(acc['cd0_hold'], acc['cd0'])}")
    print(f"       闪电（实际放了）      {rate(acc['cd0_light'], acc['cd0'])}")
    print(f"       闪电（当时**能**放）  {rate(acc['cd0_optlight'], acc['cd0'])}")
    print(f"       金币中位 {st.median(acc['cd0_coins']) if acc['cd0_coins'] else '—'}；"
          f"cd==0 ∧ coins≥90（=fireable[17] 点亮）{acc['cd0_ge90']} 个"
          f"（{pct(acc['cd0_ge90'], acc['cd0'])} of cd==0；"
          f"{pct(acc['cd0_ge90'], dec)} of 全部）")
    print(f"         其中立刻放闪电 {rate(acc['cd0_ge90_light'], acc['cd0_ge90'])}，"
          f"建塔 {rate(acc['cd0_ge90_build'], acc['cd0_ge90'])}")
    if acc["cdpos"]:
        print(f"     【cd>0 切片】{acc['cdpos']} 个决策：建塔 {pct(acc['cdpos_build'], acc['cdpos'])}"
              f"；能建 {pct(acc['cdpos_optbuild'], acc['cdpos'])}"
              f" ⇒ 能建但没建 {pct(acc['cdpos_optbuild'] - acc['cdpos_build'], acc['cdpos_optbuild'])}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-107")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stderr-tag", default="fvh")
    ap.add_argument("--label-a", default="A(fireable, 无 HOLD_ONLY)")
    ap.add_argument("--label-b", default="B(HOLD_ONLY=1)")
    ap.add_argument("--prog-dir", default="")
    ap.add_argument("--min-round", type=int, default=0,
                    help="行为统计只看 round >= N 的决策（0 = 全部）。开局塔少、cd 默认好，"
                         "看【后期经济平衡】用 100。")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    seeds = _parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir

    # trace 目录：`training_history/progress/<out_dir.name>_<stamp>/`，**全部**候选（新→旧）。
    #   续跑会开一个新 stamp 目录 ⇒ 必须都能找到（见 find_trace 的注释）。
    if args.prog_dir:
        prog_dirs = [REPO / args.prog_dir]
    else:
        cands = [c for c in (REPO / "training_history" / "progress").glob(f"{out_dir.name}_*")
                 if c.is_dir()]
        _plain = REPO / "training_history" / "progress" / out_dir.name
        if _plain.is_dir():
            cands.append(_plain)
        if not cands:
            print(f"!! 找不到 trace 目录 training_history/progress/{out_dir.name}_*", file=sys.stderr)
            return 2
        prog_dirs = sorted(cands, reverse=True)          # 目录名含时间戳 ⇒ 逆序 = 新→旧
    print("trace 目录（新→旧）: " + ", ".join(d.name for d in prog_dirs))

    # ── ① 胜负 / Δhp（驱动日志是唯一权威）
    rows: list[dict] = []
    missing: list[str] = []
    invalid: list[tuple[str, str]] = []
    for seed in seeds:
        for side in (0, 1):
            label = f"seed{seed}_p{side}"
            log_path = out_dir / f"{label}.log"
            if not log_path.is_file():
                missing.append(label)
                continue
            g = read_game(log_path, str(seed))
            verdict = g.get("verdict")
            if verdict != VALID_VERDICT:
                invalid.append((label, str(verdict)))
                continue
            hp = tuple(g.get("hp") or (0, 0))
            ws = g.get("winner_side")
            a_seat = side
            a_won = (ws == ("p0" if a_seat == 0 else "p1"))
            rows.append(dict(seed=seed, side=side, label=label, winner_side=ws,
                             rounds=g.get("rounds"), a_won=a_won,
                             a_hp=int(hp[a_seat]), b_hp=int(hp[1 - a_seat]),
                             dhp=int(hp[a_seat]) - int(hp[1 - a_seat])))

    n = len(rows)
    wins = sum(1 for r in rows if r["a_won"])
    w_lo, w_hi = wilson(wins, n)
    by_seed: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    paired = [st.mean([g["dhp"] for g in by_seed[s]]) for s in seeds if len(by_seed.get(s, [])) == 2]
    dhp_m, dhp_se, dhp_lo, dhp_hi = t_ci(paired)

    print(f"\n=== {args.label_a} vs {args.label_b}：{n} 局配对 A/B"
          f"（seeds {seeds[0]}..{seeds[-1]} × 2 座位）===")
    print(f"有效 {n} / 缺 {len(missing)} / 无效 {len(invalid)}"
          + (f"  无效明细={invalid}" if invalid else ""))
    if missing:
        print(f"  ⚠️ 缺日志: {missing}")
    print(f"① 胜率 {wins}W-{n-wins}L = {100.0*wins/n if n else float('nan'):.1f}%  "
          f"Wilson 95% = [{100*w_lo:.1f}%, {100*w_hi:.1f}%]")
    print(f"② 配对 Δhp（{args.label_a} − {args.label_b}，按 seed 配对 n={len(paired)}）"
          f": mean={dhp_m:+.2f}  se={dhp_se:.2f}  t95=[{dhp_lo:+.2f}, {dhp_hi:+.2f}]")
    for seat in (0, 1):
        xs = [r["dhp"] for r in rows if r["side"] == seat]
        if xs:
            print(f"   A 坐 P{seat}（n={len(xs)}）：Δhp mean={st.mean(xs):+.2f}  "
                  f"{sum(1 for r in rows if r['side']==seat and r['a_won'])}W"
                  f"-{sum(1 for r in rows if r['side']==seat and not r['a_won'])}L")

    print("\n③ 逐局（A 座位 = 日志后缀）")
    print("   %-14s %-4s %-8s %-7s %-6s %-6s %-6s" %
          ("token", "A座位", "winner", "rounds", "A_hp", "B_hp", "Δhp"))
    for r in rows:
        print("   %-14s P%-3d %-8s %-7s %-6d %-6d %+6d" %
              (r["label"], r["side"], "A" if r["a_won"] else "B",
               str(r["rounds"]), r["a_hp"], r["b_hp"], r["dhp"]))

    # ── ② 重放 → 行为
    accA, accB = new_acc(), new_acc()
    rep_lines = []
    per_game = []
    for r in rows:
        trace = find_trace(prog_dirs, r["seed"], r["side"], args.stderr_tag)
        if trace is None:
            rep_lines.append(f"   ⚠️ 缺 trace: seed{r['seed']}_p{r['side']}")
            continue
        rep = replay_trace(trace)
        a_seat = rep["a_seat"]
        for row in rep["rows"]:
            feed(accA if row["is_a"] else accB, row, args.min_round)
        per_game.append(dict(token=f"seed{r['seed']}_p{r['side']}", seed=r["seed"],
                             a_seat=a_seat, rounds=rep["rounds"], diverge=rep["diverge"],
                             bad_lines=rep["bad_lines"],
                             a_light=sum(1 for x in rep["rows"] if x["is_a"] and LIGHT in x["ops"]),
                             b_light=sum(1 for x in rep["rows"] if (not x["is_a"]) and LIGHT in x["ops"]),
                             a_down=sum(1 for x in rep["rows"] if x["is_a"] and 13 in x["ops"]),
                             b_down=sum(1 for x in rep["rows"] if (not x["is_a"]) and 13 in x["ops"]),
                             a_build=sum(1 for x in rep["rows"] if x["is_a"] and 11 in x["ops"]),
                             b_build=sum(1 for x in rep["rows"] if (not x["is_a"]) and 11 in x["ops"])))
        rep_lines.append(f"   seed{r['seed']}_p{r['side']}: A座位={a_seat} "
                         f"重放回合={rep['rounds']} divergence={rep['diverge']} "
                         f"bad_lines={rep['bad_lines']}")

    print("\n④ 重放自校验（divergence 必须全 0，否则行为读数不可信）")
    for ln in rep_lines:
        print(ln)
    tot_div = sum(p["diverge"] for p in per_game)
    tot_bad = sum(p["bad_lines"] for p in per_game)
    print(f"   合计：{len(per_game)} 局，divergence={tot_div}，bad_lines={tot_bad}")
    if tot_div:
        print("   ⚠️ 有 divergence ⇒ 引擎重放与驱动不一致，下面的行为读数**降级为参考**")

    print(f"\n⑤ 行为（重放得到的逐决策读数；只看 round>={args.min_round} 的决策）")
    print_acc(args.label_a, accA)
    print()
    print_acc(args.label_b, accB)

    print("\n⑥ 逐局 op 次数（闪电 / 拆塔 / 建塔）")
    print("   %-14s %-6s %-8s %-8s %-8s %-8s %-8s %-8s" %
          ("token", "A座位", "A闪电", "B闪电", "A拆塔", "B拆塔", "A建塔", "B建塔"))
    for p in per_game:
        print("   %-14s P%-5d %-8d %-8d %-8d %-8d %-8d %-8d" %
              (p["token"], p["a_seat"], p["a_light"], p["b_light"],
               p["a_down"], p["b_down"], p["a_build"], p["b_build"]))

    if args.json:
        out = dict(label_a=args.label_a, label_b=args.label_b, seeds=seeds, out_dir=str(out_dir),
                   prog_dirs=[str(d) for d in prog_dirs], n_valid=n, wins=wins, losses=n - wins,
                   rate=(wins / n if n else None), wilson=[w_lo, w_hi],
                   paired_dhp=paired, dhp_mean=dhp_m, dhp_t95=[dhp_lo, dhp_hi],
                   missing=missing, invalid=invalid, redeem_divergence=tot_div,
                   rows=rows, per_game=per_game,
                   acc_a={k: (dict(v) if isinstance(v, collections.Counter) else v)
                          for k, v in accA.items()},
                   acc_b={k: (dict(v) if isinstance(v, collections.Counter) else v)
                          for k, v in accB.items()})
        jp = Path(args.json)
        if not jp.is_absolute():
            jp = REPO / jp
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\nJSON → {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
