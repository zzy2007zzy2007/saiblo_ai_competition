# -*- coding: utf-8 -*-
"""**M51 镜像 A/B 汇总**：胜负 / 配对方差 / 座位拆分 / Δhp ± se / 建塔落点 x 分布（**座位归一**）。

只读 `match_results/ladder_logs/<TAG>/*.log` 与 `<TAG>/stderr/*`，**不跑对局、不改任何东西**。

## 座位与"我方"的定义（别再搞反）

* A = **挑战臂**（`--ai0`），B = **对照臂**（`--ai1`）；token 带 `r` ⇒ AI0 坐 **P1**，不带 ⇒ 坐 P0。
  但这里**不信槽位**：座位一律由逐回合的 `p0(<label>)/p1(<label>)` 反查（label = 臂的文件名 stem）。
* 胜负只读 RESULT 的 `winner_side`（`p0`/`p1`）⇒ 与 label 无关。
* `Δhp = hp_A − hp_B`（同一局里 A 与 B 各自基地的终局血量）⇒ **正值 = 挑战臂更好**。

## 落点归一（**必须**）

本引擎是按行偏移的六边形坐标，P1 → P0 视角的点反射是

    R(x, y) = (17 − x + (y % 2), 18 − y)        # 绕中心 (9,9) 转 180°，不是 (18−x, 18−y)

（`code/test_match/_diag_build_heatmap.py:19-33` 有几何自检：`R(合法P1)==合法P0`、
`R(board)==board`、`hex_distance` 不变。本脚本开头也用引擎的 `HIGHLAND_CELLS` 复核一遍。）
⇒ 每个臂的建塔落点都按**它自己坐的座位**折到"自家视角"（x 小 = 贴自家基地），
两臂/两座位的 x 才可比。

## 用法

    python code/test_match/_m51_tiebreak_ab.py --tag=M51_TIEBREAK_RAND \
        --a=az_bridge_ai_m51_tierandom --b=az_bridge_ai_ppo_e3
"""
from __future__ import annotations

import argparse
import collections
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "match_results" / "ladder_logs"
BOARD = 19

OP_RE = re.compile(r"Operation\(op_type=<OperationType\.([A-Z_]+):\s*\d+>([^)]*)\)")
ARG_RE = re.compile(r"arg(\d)=(-?\d+)")
DEC_RE = re.compile(r"\] p([01])\(([^)]*)\)")
ROUND_RE = re.compile(r"\[round (\d+)\]")
RESULT_RE = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S*)\s+winner_side=(p[01]|draw|none)\s+"
    r"verdict=(\S+)\s+engine_winner=(-?\d+)\s+rounds=(\d+)\s+terminal=(\w+)\s+"
    r"base_hp=(-?\d+),(-?\d+)\s+coins=(-?\d+),(-?\d+)")
TIE_RE = re.compile(r"\[s1hptie\][^\n]*")
KV_RE = re.compile(r"(s1hp_tie_random_taken|random_taken|tie_groups|flips|calls|n_items)=(\d+)")


def reflect(x: int, y: int) -> tuple[int, int]:
    """P1 → P0 视角（绕 (9,9) 转 180°，按行偏移的六边形坐标）。"""
    return 17 - x + (y % 2), 18 - y


def check_geometry() -> bool:
    """用引擎自己的 `HIGHLAND_CELLS`（= 两方合法建塔区）复核 reflect()。"""
    sys.path.insert(0, str(ROOT / "Ant-Game"))
    try:
        from SDK.utils.constants import HIGHLAND_CELLS
    except Exception as exc:                                    # noqa: BLE001
        print(f"[geo] ⚠️ 拿不到 HIGHLAND_CELLS（{exc}）⇒ 跳过几何自检")
        return True
    p0, p1 = set(HIGHLAND_CELLS[0]), set(HIGHLAND_CELLS[1])
    ok = ({reflect(*c) for c in p1} == p0) and all(reflect(*reflect(*c)) == c for c in p0 | p1)
    print(f"[geo] R(合法P1)==合法P0 ? {ok}；归一后 P0 的 x∈{sorted({x for x, _ in p0})}、"
          f"P1 的 x∈{sorted({reflect(*c)[0] for c in p1})}")
    return ok


def pct(vals: list[float], q: float) -> float:
    """分位数（线性插值，与 numpy 默认 'linear' 同口径）。"""
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class ArmStat:
    def __init__(self, name: str):
        self.name = name
        self.games = 0
        self.wins = 0
        self.seat_games = collections.Counter()
        self.seat_wins = collections.Counter()
        self.dhp: list[float] = []                  # 每局 Δhp（A 视角才有意义；两侧都记原始 hp）
        self.hp: list[int] = []
        self.builds = 0
        self.norm_cells: collections.Counter = collections.Counter()   # 归一后 (x,y)
        self.raw_x_by_seat: dict[int, collections.Counter] = {0: collections.Counter(),
                                                             1: collections.Counter()}
        self.norm_x: collections.Counter = collections.Counter()
        self.by_round: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.seat_chosen_x_norm: dict[int, list[int]] = {0: [], 1: []}

    def add_build(self, seat: int, x: int, y: int, rnd: int) -> None:
        self.builds += 1
        self.raw_x_by_seat[seat][x] += 1
        nx, ny = (reflect(x, y) if seat == 1 else (x, y))
        self.norm_cells[(nx, ny)] += 1
        self.norm_x[nx] += 1
        self.seat_chosen_x_norm[seat].append(nx)
        ph = "early<100" if rnd < 100 else ("mid100-300" if rnd <= 300 else "late>300")
        self.by_round[ph][nx] += 1

    def mean_x(self) -> float:
        tot = sum(self.norm_x.values())
        return sum(x * v for x, v in self.norm_x.items()) / tot if tot else float("nan")

    def winrate(self) -> float:
        return 100.0 * self.wins / self.games if self.games else float("nan")


def scan(path: Path, arms: dict[str, str]) -> dict:
    """一个 ladder log → dict(seed, labels, seat_of_arm, winner_side, hp, verdict, builds)."""
    g = dict(seed=None, labels={}, arm_seat={}, winner_side=None, hp=None, rounds=None,
             verdict=None, builds=[], n_dec=collections.Counter(), winner=None)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "RESULT" in line:
                m = RESULT_RE.search(line)
                if m:
                    g["seed"] = int(m.group(1))
                    g["labels"] = {0: m.group(2), 1: m.group(3)}
                    g["winner"] = m.group(4)
                    g["winner_side"] = m.group(5)
                    g["verdict"] = m.group(6)
                    g["rounds"] = int(m.group(8))
                    g["hp"] = {0: int(m.group(10)), 1: int(m.group(11))}
                continue
            if " p0(" not in line and " p1(" not in line:
                continue
            m = DEC_RE.search(line)
            if not m:
                continue
            seat = int(m.group(1))
            g["labels"].setdefault(seat, m.group(2).strip())
            rm = ROUND_RE.search(line)
            rnd = int(rm.group(1)) if rm else -1
            g["n_dec"][seat] += 1
            for om in OP_RE.finditer(line):
                if om.group(1) != "BUILD_TOWER":
                    continue
                args = {int(a): int(b) for a, b in ARG_RE.findall(om.group(2))}
                x, y = args.get(0, -1), args.get(1, -1)
                if 0 <= x < BOARD and 0 <= y < BOARD:
                    g["builds"].append((seat, rnd, x, y))
    for seat, label in g["labels"].items():
        for arm_name, stem in arms.items():
            if label == stem:
                g["arm_seat"][arm_name] = seat
    return g


def tie_counters(stderr_dir: Path, stem: str) -> dict:
    """该臂各局 stderr 里的 `[s1hptie]` 累计行 → 求和。

    每个文件取 `calls` **最大**的那条（对局中每 25 决策打一次 `累计:` + 收尾 `[s1hptie]` + atexit
    各一份，取最大 = 最接近终局的那次；bridge 硬杀时只剩周期行也能拿到近似终值）。
    """
    out = dict(files=0, calls=0, random_taken=0, tie_groups=0, flips=0, per_file=[])
    if not stderr_dir.is_dir():
        return out
    for f in sorted(stderr_dir.glob(f"ai?_*{stem}_seed*.stderr.log")):
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        best = None
        for line in txt.splitlines():
            if "[s1hptie]" not in line:
                continue
            d = {k: int(v) for k, v in KV_RE.findall(line)}
            if "s1hp_tie_random_taken" in d:            # 收尾行的键名 → 归一
                d.setdefault("random_taken", d.pop("s1hp_tie_random_taken"))
            if "calls" not in d:
                continue
            if best is None or d["calls"] >= best["calls"]:
                best = d
        if best is None:
            continue
        out["files"] += 1
        for k in ("calls", "random_taken", "tie_groups", "flips"):
            out[k] += int(best.get(k, 0))
        out["per_file"].append((f.name, best))
    return out


def hist_text(counter: collections.Counter, total: int) -> str:
    if not total:
        return "（无）"
    keys = sorted(counter)
    return "  ".join(f"x={k}: {counter[k]}（{100.0 * counter[k] / total:.1f}%）" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M51_TIEBREAK_RAND")
    ap.add_argument("--a", default="az_bridge_ai_m51_tierandom", help="挑战臂 stem")
    ap.add_argument("--b", default="az_bridge_ai_ppo_e3", help="对照臂 stem")
    ap.add_argument("--counter-tags", default="",
                    help="额外去哪些 tag 的 stderr 里找 A 臂的 [s1hptie] 计数器（逗号分隔；"
                         "默认 = 只找 --tag 自己）")
    args = ap.parse_args()
    args.counter_tags = [args.tag] + [t.strip() for t in args.counter_tags.split(",") if t.strip()]

    d = LOG_ROOT / args.tag
    logs = sorted(p for p in d.glob("*.log") if p.name != "_run.log")
    if not logs:
        print(f"!! {d} 里没有日志")
        return 2

    ok_geo = check_geometry()
    arms = {"A": args.a, "B": args.b}
    stats = {k: ArmStat(v) for k, v in arms.items()}
    games = []
    for p in logs:
        g = scan(p, arms)
        g["token"] = p.stem
        games.append(g)

    print(f"\n=== 逐局（A={args.a}  vs  B={args.b}）  tag={args.tag} ===")
    print(f"{'token':6s} {'seed':4s} {'A座位':6s} {'胜方':4s} {'verdict':9s} "
          f"{'rounds':6s} {'hpA':4s} {'hpB':4s} {'Δhp':6s} {'A建塔':5s} {'B建塔':5s}")
    rows = []
    for g in sorted(games, key=lambda x: (x["seed"] if x["seed"] is not None else -1,
                                          x["token"])):
        a_seat = g["arm_seat"].get("A")
        b_seat = g["arm_seat"].get("B")
        ws = g["winner_side"]
        hp = g["hp"]
        if ws in ("p0", "p1") and a_seat is not None and hp:
            a_ws = (ws == f"p{a_seat}")
            dhp = hp[a_seat] - hp[b_seat]
        else:
            a_ws, dhp = None, None
        nb = {"A": 0, "B": 0}
        for seat, rnd, x, y in g["builds"]:
            if seat == a_seat:
                nb["A"] += 1
                stats["A"].add_build(seat, x, y, rnd)
            elif seat == b_seat:
                nb["B"] += 1
                stats["B"].add_build(seat, x, y, rnd)
        valid = (g["verdict"] == "engine" and a_ws is not None)
        if valid:
            for k, seat in (("A", a_seat), ("B", b_seat)):
                st = stats[k]
                st.games += 1
                st.seat_games[seat] += 1
                st.hp.append(g["hp"][seat])
                if (ws == f"p{seat}"):
                    st.wins += 1
                    st.seat_wins[seat] += 1
            stats["A"].dhp.append(float(dhp))
        rows.append(dict(token=g["token"], seed=g["seed"], a_seat=a_seat, ws=ws, valid=valid,
                         dhp=dhp, hp=hp, nb=nb, rounds=g["rounds"], verdict=g["verdict"]))
        print(f"{g['token']:6s} {str(g['seed']):4s} "
              f"{('P%d' % a_seat) if a_seat is not None else '?':6s} "
              f"{str(ws):4s} {str(g['verdict']):9s} {str(g['rounds']):6s} "
              f"{str(hp[a_seat]) if hp and a_seat is not None else '-':4s} "
              f"{str(hp[b_seat]) if hp and b_seat is not None else '-':4s} "
              f"{('%+.0f' % dhp) if dhp is not None else '-':6s} {nb['A']:5d} {nb['B']:5d}")

    # ── 胜负 / 座位 / Δhp ────────────────────────────────────────────────
    print("\n=== 汇总（A = 挑战臂视角）===")
    valid_rows = [r for r in rows if r["valid"]]
    nA, wA = stats["A"].games, stats["A"].wins
    nB, wB = stats["B"].games, stats["B"].wins
    print(f"有效局（verdict=engine）: {len(valid_rows)}/{len(rows)}")
    print(f"A（{args.a}）: {wA}W-{nA - wA}L  胜率 {stats['A'].winrate():.1f}%  (n={nA})")
    print(f"B（{args.b}）: {wB}W-{nB - wB}L  胜率 {stats['B'].winrate():.1f}%  (n={nB})")
    for seat in (0, 1):
        g_ = stats["A"].seat_games[seat]
        w_ = stats["A"].seat_wins[seat]
        print(f"  分座位 A 坐 P{seat}: {w_}W-{g_ - w_}L"
              f"  胜率 {(100.0 * w_ / g_) if g_ else float('nan'):.1f}%  (n={g_})")

    dhp = stats["A"].dhp
    if dhp:
        m = sum(dhp) / len(dhp)
        se = (math.sqrt(sum((v - m) ** 2 for v in dhp) / (len(dhp) - 1)) / math.sqrt(len(dhp))
              if len(dhp) > 1 else float("nan"))
        print(f"\nΔhp(A−B) 逐局: mean {m:+.2f} ± {se:.2f} (se, n={len(dhp)})  "
              f"median {pct(dhp, 0.5):+.1f}  min {min(dhp):+.0f}  max {max(dhp):+.0f}"
              f"  95%CI [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}]")
        # 按 seed 配对（同 seed 两局取均值 ⇒ 消掉座位效应）
        by_seed: dict[int, list[float]] = collections.defaultdict(list)
        for r in valid_rows:
            by_seed[r["seed"]].append(r["dhp"])
        paired = [sum(v) / len(v) for v in by_seed.values()]
        mp = sum(paired) / len(paired)
        sep = (math.sqrt(sum((v - mp) ** 2 for v in paired) / (len(paired) - 1))
               / math.sqrt(len(paired)) if len(paired) > 1 else float("nan"))
        print(f"Δhp(A−B) 按 seed 配对（每 seed 两座位取均值）: mean {mp:+.2f} ± {sep:.2f} "
              f"(se, n={len(paired)} seeds)")
        for seat in (0, 1):
            v = [r["dhp"] for r in valid_rows if r["a_seat"] == seat]
            if len(v) > 1:
                mv = sum(v) / len(v)
                sev = math.sqrt(sum((x - mv) ** 2 for x in v) / (len(v) - 1)) / math.sqrt(len(v))
                print(f"  分座位 Δhp（A 坐 P{seat}）: mean {mv:+.2f} ± {sev:.2f} (se, n={len(v)})")

    # ── 建塔落点（座位归一）──────────────────────────────────────────────
    print("\n=== 建塔落点（**座位归一**：P1 用 R(x,y)=(17−x+(y%2), 18−y) 折到自家视角）===")
    if not ok_geo:
        print("⚠️ 几何自检没过 ⇒ 下面的归一 x 不可信")
    for k in ("A", "B"):
        st = stats[k]
        cells = st.builds
        xs = [x for x, v in st.norm_x.items() for _ in range(v)]
        print(f"\n[{k}] {arms[k]}：建塔 {cells} 次（{st.games} 有效局，"
              f"{(cells / st.games) if st.games else float('nan'):.1f} 次/局）")
        if not cells:
            continue
        print(f"  归一 x: mean {st.mean_x():.2f}  "
              f"p10 {pct(xs, 0.10):.1f} / p25 {pct(xs, 0.25):.1f} / p50 {pct(xs, 0.5):.1f} / "
              f"p75 {pct(xs, 0.75):.1f} / p90 {pct(xs, 0.90):.1f}"
              f"   min {min(xs)}  max {max(xs)}")
        print("  归一 x 直方图: " + hist_text(st.norm_x, cells))
        for seat in (0, 1):
            raw = st.raw_x_by_seat[seat]
            if raw:
                tot = sum(raw.values())
                print(f"  座位 P{seat}（原始 x，n={tot}）: " + hist_text(raw, tot))
        for ph in ("early<100", "mid100-300", "late>300"):
            c = st.by_round[ph]
            if c:
                tot = sum(c.values())
                mx = sum(x * v for x, v in c.items()) / tot
                print(f"  {ph}: n={tot}  mean_x={mx:.2f}  "
                      + "  ".join(f"x={x}:{c[x]}" for x in sorted(c)))
        # 贴最左列的比例（"平局键系统性偏小 x"的直接指标）
        xmin = min(xs)
        print(f"  ≡ 落在归一最小 x={xmin} 的比例: "
              f"{100.0 * st.norm_x[xmin] / cells:.1f}%（{st.norm_x[xmin]}/{cells}）")

    # ── 随机破平计数器 ───────────────────────────────────────────────────
    print("\n=== s1hp 平局随机破平计数器（A 臂 stderr 的 `[s1hptie]` 行）===")
    print("  （bridge 收尾是 terminate()，`[s1hptie]` 收尾行有概率被硬杀 ⇒ 对局中每 25 决策还有"
          "一条 `累计:` 行；这里每文件取 calls 最大的那条）")
    for tg in args.counter_tags:
        ds = (LOG_ROOT / tg) / "stderr"
        tc = tie_counters(ds, args.a)
        if not tc["files"]:
            print(f"  [{tg}] ⚠️ 没找到 {args.a} 的 stderr 日志（{ds}）")
            continue
        print(f"  [{tg}] 覆盖 {tc['files']} 局；calls={tc['calls']}  "
              f"**s1hp_tie_random_taken={tc['random_taken']}**  "
              f"tie_groups={tc['tie_groups']}  flips={tc['flips']}")
        if tc["calls"]:
            print(f"     ⇒ 有平局的打分决策占比 = {100.0 * tc['random_taken'] / tc['calls']:.1f}%；"
                  f"抽签后**段内首位真的换了**的比例 = {100.0 * tc['flips'] / max(1, tc['tie_groups']):.1f}%"
                  f"（{tc['flips']}/{tc['tie_groups']} 个同分段）")
        tb = tie_counters(ds, args.b)
        if tb["files"]:
            print(f"     B 臂（不该有随机破平）：{tb['files']} 局有 [s1hptie] 行、"
                  f"random_taken={tb['random_taken']} ⇒ "
                  f"{'❌ 有（不该有）' if tb['random_taken'] else '✅ 0'}")

    # ── 判据 ─────────────────────────────────────────────────────────────
    print("\n=== 判据（任务书：A ≥ 58% 或 Δhp 显著为正 ⇒ 随机破平更好；≈50% ⇒ 不是问题）===")
    if valid_rows:
        wr = stats["A"].winrate()
        if dhp:
            m = sum(dhp) / len(dhp)
            se = (math.sqrt(sum((v - m) ** 2 for v in dhp) / (len(dhp) - 1)) / math.sqrt(len(dhp))
                  if len(dhp) > 1 else float("nan"))
            sig = (m - 1.96 * se) > 0 if se == se else False
            neg = (m + 1.96 * se) < 0 if se == se else False
            print(f"  ①A 胜率 {wr:.1f}%（n={nA}）≥ 58% ? {'✅ 是' if wr >= 58.0 else '❌ 否'}；"
                  f"±1.96se ≈ ±{1.96 * 100 * math.sqrt(0.25 / max(1, nA)):.1f}pp")
            print(f"  ②Δhp(A−B) {m:+.2f} ± {se:.2f}（se）显著为正 ? "
                  f"{'✅ 是' if sig else ('❌ 否（显著为**负**）' if neg else '❌ 否（不显著）')}")
            if wr >= 58.0 or sig:
                print("  ⇒ **随机破平更好**（通过判据）")
            elif neg or wr <= 42.0:
                print("  ⇒ **随机破平更差**（反向显著/明显低于 50%）")
            else:
                print(f"  ⇒ **未过判据**：点估计偏正（胜率 {wr:.1f}%、Δhp {m:+.2f}）但 95%CI 跨 0 "
                      f"⇒ 既不能判定更好、也不能判定更差（≈50% 那一档）")
        else:
            print("  无法判（没有 Δhp）")
        if nA and nA < 16:
            print(f"  ⚠️ n={nA} < 16 ⇒ 置信区间很宽（±{2 * math.sqrt(0.25 / max(1, nA)) * 100:.0f}pp 量级）")
        s0, s1 = stats["A"].seat_games[0], stats["A"].seat_games[1]
        if s0 and s1:
            print(f"  ⚠️ 座位拆分差异很大（A 坐 P0 {100.0 * stats['A'].seat_wins[0] / s0:.1f}% vs "
                  f"坐 P1 {100.0 * stats['A'].seat_wins[1] / s1:.1f}%，各 n={s0}/{s1}）"
                  f"⇒ 这个方向上 n 太小，别当结论")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
