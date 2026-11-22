"""诊断 C-1：建塔落点热力图（纯离线，只读 ladder 日志，不跑对局、不写仓库内文件）

问题：我们打亚军本体 exe 是 0/16（M38_E3_VS_RUNNERUP，Δhp −27.4）。
上一轮把"对手动作构成单一"否掉了（动作类 L1 只有 1.10×），只剩
"建塔落点风格距离 1.77×" 这一条还站着。本脚本把那条距离拆成可读的直方图：

  · x（深度）—— 谁把塔往前压？（各自合法区内归一）
  · y（横向）—— 谁更靠中路？
  · |y−9|    —— 和"基地—基地"这条中轴线（y=9）的距离分布

数据
----
match_results/ladder_logs/<TAG>/<TOKEN>.log
    [round 11] p1(runnerup) 原文='2\\n11 12 9\\n11 14 9' ->
        [Operation(op_type=<OperationType.BUILD_TOWER: 11>, arg0=12, arg1=9), ...]
    arg0 = x, arg1 = y（已用同回合 `towers=[(id, side, x, y, ...)]` 交叉验证）。
    空列表 `原文='0' -> []` = HOLD（合法，不是解析失败）。

座位归一（**本脚本修正了上一轮的错**）
------------------------------------
上一轮用 `(x,y) -> (18-x, 18-y)` 把 P1 折到 P0 视角。**这在本引擎的坐标里是错的**：
本引擎是「按行偏移」的六边形坐标（`Ant-Game/SDK/utils/geometry.py` 的 `OFFSET[y % 2]`
与 `hex_distance` 都按 **y 的奇偶** 取偏移），真正的点反射（绕中心 (9,9) 转 180°）是

    R(x, y) = (17 - x + (y % 2),  18 - y)

验证（脚本 `--check-geometry` 里跑）：
  * `R(board) == board`（board = 到 (9,9) 的 hex 距离 ≤ 9 的 271 格）
  * `R(legal_p0) == legal_p1` 且 `R(legal_p1) == legal_p0`（两方合法建塔区**精确**互为像）
  * `R` 是 involution，且在 2 万对随机格上 `hex_distance` 完全不变（0 处不符）
  * 归一后**两方合法建塔区的 x 都恰好落在 x∈[4,8]**（旧约定会给出 [4,9]，多一列虚影）
  * `(18-x, 18-y)` 在同样测试下 `R(board) != board`、`R(legal_p0) != legal_p1` ⇒ 旧约定错

⚠ 其它数据坑（沿用上一轮清单，见 docs/diag_coin_and_opponents_20261122.md §4）
* `[bridge] AI0=/AI1=` 是**脚本槽位**，不是座位：座位一律读逐回合的 `p0(<label>)/p1(<label>)`。
* 日志展示名 ≠ 文件名：亚军 exe 文件 `ai_cpp_lure_v4.exe` 在日志里叫 `runnerup`。
* 同一 tag 多次重跑会让 `ladder_logs/<TAG>/<TOKEN>.log` 被**覆盖**；同 tag 的多个
  progress timestamp 目录是不同次运行。
* 部分 log 没有 `RESULT` 行（被截断/中途 kill）：这些局的**落点仍然可用**，但不能计入胜负，
  脚本分开计数。
* `HOLD` 只能由空操作列表推断；一回合可以有多个 op。

用法
----
  python code/test_match/_diag_build_heatmap.py --check-geometry     # 只跑几何自检
  python code/test_match/_diag_build_heatmap.py                     # 全部 runnerup 批次
  python code/test_match/_diag_build_heatmap.py --groups m-series    # 只看 M 系列（部署口径）
  python code/test_match/_diag_build_heatmap.py --tags M38 VS_RU_champ
  python code/test_match/_diag_build_heatmap.py --top 12
"""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LADDER_DIR = ROOT / "match_results" / "ladder_logs"

OP_RE = re.compile(r"Operation\(op_type=<OperationType\.([A-Z_]+):\s*\d+>([^)]*)\)")
ARG_RE = re.compile(r"arg(\d)=(-?\d+)")
DEC_RE = re.compile(r"\] p([01])\(([^)]*)\)")
ROUND_RE = re.compile(r"\[round (\d+)\]")
RESULT_RE = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S*)\s+winner_side=(p[01]|none)\s+"
    r"verdict=(\S+)\s+engine_winner=(-?\d+)\s+rounds=(\d+)\s+terminal=(\w+)\s+"
    r"base_hp=(-?\d+),(-?\d+)\s+coins=(-?\d+),(-?\d+)"
)
AI_PATH_RE = re.compile(r"\[bridge\]\s+AI([01])=(.*)$")
VS_RE = re.compile(r"对战.*AI0=(\S+)\s+vs\s+AI1=(\S+)")

BOARD = 19
CENTER = 9
BASE = {0: (2, 9), 1: (16, 9)}          # README §2：红格 (2,9) = 玩家0基地，深蓝 (16,9) = 玩家1基地

# README §2 的合法建塔区（粉色 = 玩家0，浅绿 = 玩家1），各 33 格
LEGAL = {
    0: {(6, 1), (7, 1), (4, 2), (6, 2), (8, 2), (4, 3), (5, 3), (6, 4), (8, 4), (7, 5),
        (5, 6), (5, 7), (6, 7), (8, 7), (7, 8), (4, 9), (5, 9), (6, 9), (7, 10), (5, 11),
        (6, 11), (8, 11), (5, 12), (7, 13), (6, 14), (8, 14), (4, 15), (5, 15), (4, 16),
        (6, 16), (8, 16), (6, 17), (7, 17)},
    1: {(11, 1), (12, 1), (9, 2), (11, 2), (13, 2), (13, 3), (14, 3), (9, 4), (11, 4),
        (11, 5), (12, 6), (10, 7), (12, 7), (13, 7), (10, 8), (12, 9), (13, 9), (14, 9),
        (10, 10), (10, 11), (12, 11), (13, 11), (12, 12), (11, 13), (9, 14), (11, 14),
        (13, 15), (14, 15), (9, 16), (11, 16), (13, 16), (11, 17), (12, 17)},
}

OURS_PREFIX = ("az_bridge_ai", "ppo_bridge_ai", "_m", "trace_", "search")
EXE_LABEL = "runnerup"

GROUP_M_SERIES = ("M38_E3_VS_RUNNERUP", "M39_E3_FUPG30_VS_RUNNERUP",
                  "M20_VS_RUNNERUP", "M20_BAN17_VS_RUNNERUP")
# `--groups runnerup` 的目录名筛选（跑亚军 exe 的批次；SPEED_RUNNERUP 是 exe 自测，会被身份检查跳过）
GROUP_NAME_RE = re.compile(r"RUNNERUP|VS_RU", re.I)


# --------------------------------------------------------------------------- 几何
def hex_distance(x0: int, y0: int, x1: int, y1: int) -> int:
    """与 Ant-Game/SDK/utils/geometry.py:hex_distance 完全一致（按 y 奇偶取偏移）。"""
    dy = abs(y0 - y1)
    if dy % 2:
        if x0 > x1:
            dx = max(0, abs(x0 - x1) - dy // 2 - (y0 % 2))
        else:
            dx = max(0, abs(x0 - x1) - dy // 2 - (1 - (y0 % 2)))
    else:
        dx = max(0, abs(x0 - x1) - dy // 2)
    return dx + dy


def reflect_old(x: int, y: int) -> tuple[int, int]:
    """上一轮用的（错的）座位归一：就是坐标取反。"""
    return BOARD - 1 - x, BOARD - 1 - y


def reflect(x: int, y: int) -> tuple[int, int]:
    """**正确**的座位归一：绕中心 (9,9) 的点反射，在「按行偏移」坐标里是
    R(x,y) = (17 - x + (y % 2), 18 - y)。"""
    return 17 - x + (y % 2), 18 - y


def board_cells() -> set[tuple[int, int]]:
    return {(x, y) for x in range(BOARD) for y in range(BOARD)
            if hex_distance(x, y, CENTER, CENTER) <= 9}


def check_geometry(verbose: bool = True) -> bool:
    bl = board_cells()
    ok = True
    checks = []
    checks.append(("R(board)==board", {reflect(*c) for c in bl} == bl))
    checks.append(("R(legal_p0)==legal_p1", {reflect(*c) for c in LEGAL[0]} == LEGAL[1]))
    checks.append(("R(legal_p1)==legal_p0", {reflect(*c) for c in LEGAL[1]} == LEGAL[0]))
    checks.append(("R involution", all(reflect(*reflect(*c)) == c for c in bl)))
    rng = np.random.default_rng(20261122)
    idx = rng.integers(0, len(bl), size=(20000, 2))
    lst = sorted(bl)
    bad = sum(1 for i, j in idx
              if hex_distance(*lst[i], *lst[j]) != hex_distance(*reflect(*lst[i]), *reflect(*lst[j])))
    checks.append((f"R is hex isometry (mismatch={bad}/20000)", bad == 0))
    # 旧约定作为反例
    checks.append(("旧约定 R_old(board)==board", {reflect_old(*c) for c in bl} == bl))
    checks.append(("旧约定 R_old(legal_p0)==legal_p1", {reflect_old(*c) for c in LEGAL[0]} == LEGAL[1]))
    xr = sorted({x for x, _ in LEGAL[0]})
    xr_ref = sorted({reflect(*c)[0] for c in LEGAL[1]})
    xr_old = sorted({reflect_old(*c)[0] for c in LEGAL[1]})
    if verbose:
        print("=== 几何自检（座位归一的正确性）===")
        for name, good in checks:
            print(f"  {'✅' if good else '❌'}  {name}")
        print(f"  legal_p0 x 列 = {xr}")
        print(f"  归一后 legal_p1 x 列 = {xr_ref}   {'✅ 与 p0 完全一致' if xr_ref == xr else '❌'}")
        print(f"  旧约定归一后 legal_p1 x 列 = {xr_old}   (多出 x=9 的虚影 ⇒ 旧约定错)")
    ok = all(g for n, g in checks[:5])
    if verbose:
        print(f"  ⇒ 正确性: {'通过' if ok else '不通过'}")
    return ok


# --------------------------------------------------------------------------- 解析
class Side:
    """一方的累计量。cells 用**归一后的 P0 视角**坐标存。"""

    def __init__(self, label: str):
        self.label = label
        self.builds = 0
        self.raw_cells: Counter = Counter()     # (x,y) 原始座位坐标
        self.norm_cells: Counter = Counter()    # R 归一后
        self.old_cells: Counter = Counter()     # 旧约定归一后（只作对照）
        self.by_phase: dict[str, Counter] = defaultdict(Counter)
        self.out_of_legal = 0
        self.games_with_build = 0
        self.games = 0
        self.seat = Counter()
        self.dist_from_base = Counter()

    def add_build(self, seat: int, x: int, y: int, rnd: int):
        self.builds += 1
        self.raw_cells[(x, y)] += 1
        nx, ny = reflect(x, y) if seat == 1 else (x, y)
        self.norm_cells[(nx, ny)] += 1
        ox, oy = reflect_old(x, y) if seat == 1 else (x, y)
        self.old_cells[(ox, oy)] += 1
        self.dist_from_base[hex_distance(x, y, *BASE[seat])] += 1
        ph = "early<100" if rnd < 100 else ("mid100-300" if rnd <= 300 else "late>300")
        self.by_phase[ph][(nx, ny)] += 1
        if (x, y) not in LEGAL[seat]:
            self.out_of_legal += 1

    def x_hist(self, which: str = "norm") -> Counter:
        c = self.norm_cells if which == "norm" else (self.old_cells if which == "old" else self.raw_cells)
        out = Counter()
        for (x, y), v in c.items():
            out[x] += v
        return out

    def y_hist(self) -> Counter:
        out = Counter()
        for (x, y), v in self.norm_cells.items():
            out[y] += v
        return out

    def ydist_hist(self) -> Counter:
        out = Counter()
        for (x, y), v in self.norm_cells.items():
            out[abs(y - CENTER)] += v
        return out

    def mean_xy(self):
        tot = sum(self.norm_cells.values()) or 1
        mx = sum(x * v for (x, y), v in self.norm_cells.items()) / tot
        my = sum(y * v for (x, y), v in self.norm_cells.items()) / tot
        mid = sum(abs(y - CENTER) * v for (x, y), v in self.norm_cells.items()) / tot
        return mx, my, mid


def classify(label: str) -> str:
    """→ 'ours' / 'exe' / 'other'。只用日志里的展示名（路径映射见上一轮脚本）。"""
    low = label.strip().lower()
    if low == EXE_LABEL or "lure_v4" in low:
        return "exe"
    if any(low.startswith(p) for p in OURS_PREFIX):
        return "ours"
    return "other"


def scan_log(path: Path):
    """流式读一个 ladder log → dict(seats, res, cells per seat, rounds, decisions)。

    座位由逐回合的 `p0(<label>)` 决定（不信 `[bridge] AI0=` 槽位）。
    `trace` = 决策轨迹指纹（md5），用来识别**被复制到另一个 tag 下的同一局**
    （实测 `M39_E3_FUPG30_VS_RUNNERUP` 的 16 个 log 与 `M38_E3_VS_RUNNERUP` 逐局终局血量完全相同）。
    """
    seats: dict[int, str] = {}
    res = None
    builds: dict[int, list[tuple[int, int, int]]] = {0: [], 1: []}   # (round, x, y)
    n_dec = Counter()
    max_round = 0
    ai_paths: list[str] = []
    h = hashlib.md5()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not ai_paths:
                m = AI_PATH_RE.search(line)
                if m:
                    ai_paths.append(m.group(2).strip())
            if "RESULT" in line:
                m = RESULT_RE.search(line)
                if m:
                    res = dict(seed=int(m.group(1)), p0=m.group(2), p1=m.group(3),
                               winner_side=m.group(5), rounds=int(m.group(8)),
                               hp0=int(m.group(10)), hp1=int(m.group(11)))
                continue
            if " p0(" not in line and " p1(" not in line:
                continue
            m = DEC_RE.search(line)
            if not m:
                continue
            seat = int(m.group(1))
            seats[seat] = m.group(2).strip()
            rm = ROUND_RE.search(line)
            rnd = int(rm.group(1)) if rm else -1
            max_round = max(max_round, rnd)
            n_dec[seat] += 1
            h.update(f"{rnd}|{seat}|".encode())
            for om in OP_RE.finditer(line):
                h.update(f"{om.group(1)}{om.group(2)};".encode())
                if om.group(1) != "BUILD_TOWER":
                    continue
                args = {int(a): int(b) for a, b in ARG_RE.findall(om.group(2))}
                x, y = args.get(0, -1), args.get(1, -1)
                if 0 <= x < BOARD and 0 <= y < BOARD:
                    builds[seat].append((rnd, x, y))
    return dict(seats=seats, res=res, builds=builds, decisions=n_dec,
                max_round=max_round, ai_paths=ai_paths, trace=h.hexdigest())


# --------------------------------------------------------------------------- 收集
def discover(groups: str, tags: list[str] | None, per_batch: int):
    out = []
    for d in sorted(p for p in LADDER_DIR.iterdir() if p.is_dir()):
        if groups == "m-series" and d.name not in GROUP_M_SERIES:
            continue
        if groups == "runnerup" and not GROUP_NAME_RE.search(d.name):
            continue
        if tags and not any(t.lower() in d.name.lower() for t in tags):
            continue
        logs = sorted(f for f in d.glob("*.log") if not f.name.startswith("_"))
        if per_batch > 0:
            logs = logs[:per_batch]
        out.append((d.name, logs))
    return out


def collect(groups: str, tags: list[str] | None, per_batch: int):
    """→ per (batch, side) 累计；side ∈ {'ours','exe'}。

    去重：同一决策轨迹指纹（`trace`）在多个 tag 下出现 ⇒ 是**同一局被复制**，
    只算第一次，后续批次整局跳过并记入 `dups`（否则会把同一批 16 局数两遍）。
    """
    acc: dict[tuple[str, str], Side] = {}
    batch_games: dict[str, dict] = defaultdict(lambda: dict(n_log=0, n_used=0, n_res=0,
                                                            ours=Counter(), W=0, L=0, D=0,
                                                            n_dup=0))
    skipped, dups = [], []
    seen_trace: dict[str, tuple[str, str]] = {}
    games_all = []           # 每局一条记录（给下游 / 交叉核对用）
    for batch, logs in discover(groups, tags, per_batch):
        for f in logs:
            info = scan_log(f)
            batch_games[batch]["n_log"] += 1
            s = info["seats"]
            k0, k1 = classify(s.get(0, "")), classify(s.get(1, ""))
            if {k0, k1} != {"ours", "exe"}:
                skipped.append((batch, f.name, f"座位身份不是 ours-vs-exe（p0={s.get(0) or '?'}, "
                                               f"p1={s.get(1) or '?'}）"))
                continue
            ours_seat = 0 if k0 == "ours" else 1
            exe_seat = 1 - ours_seat
            prev = seen_trace.get(info["trace"])
            if prev is not None:
                dups.append((batch, f.name, prev[0], prev[1]))
                batch_games[batch]["n_dup"] += 1
                continue
            seen_trace[info["trace"]] = (batch, f.name)
            batch_games[batch]["n_used"] += 1
            for side_key, seat in (("ours", ours_seat), ("exe", exe_seat)):
                key = (batch, side_key)
                sd = acc.setdefault(key, Side((s.get(seat) or side_key).strip()))
                sd.games += 1
                sd.seat[f"p{seat}"] += 1
                got = info["builds"][seat]
                sd.games_with_build += 1 if got else 0
                for rnd, x, y in got:
                    sd.add_build(seat, x, y, rnd)
            res = info["res"]
            if res is not None:
                batch_games[batch]["n_res"] += 1
                hp_ours = res["hp0"] if ours_seat == 0 else res["hp1"]
                hp_exe = res["hp1"] if ours_seat == 0 else res["hp0"]
                if hp_ours > hp_exe:
                    batch_games[batch]["W"] += 1
                elif hp_ours < hp_exe:
                    batch_games[batch]["L"] += 1
                else:
                    batch_games[batch]["D"] += 1
            else:
                batch_games[batch]["no_res"] = batch_games[batch].get("no_res", 0) + 1
            games_all.append(dict(batch=batch, token=f.stem, trace=info["trace"],
                                  ours_seat=ours_seat, ours_label=s.get(ours_seat),
                                  exe_label=s.get(exe_seat),
                                  n_build_ours=len(info["builds"][ours_seat]),
                                  n_build_exe=len(info["builds"][exe_seat]),
                                  rounds=(info["res"] or {}).get("rounds"),
                                  hp_ours=((res["hp0"] if ours_seat == 0 else res["hp1"])
                                           if res is not None else None),
                                  hp_exe=((res["hp1"] if ours_seat == 0 else res["hp0"])
                                          if res is not None else None)))
    return acc, batch_games, skipped, dups, games_all


# --------------------------------------------------------------------------- 表
def pct_table(hists: dict[str, Counter], keys: list, label: str, title: str) -> pd.DataFrame:
    """把 {side: Counter} 变成占比表（各自按自己的总数归一）。"""
    tot = {k: (sum(h.values()) or 1) for k, h in hists.items()}
    rows = []
    for key in keys:
        r = {label: key}
        for k, h in hists.items():
            r[k] = h.get(key, 0)
            r[f"{k}_%"] = 100.0 * h.get(key, 0) / tot[k]
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = [label] + [c for c in df.columns if c != label]
    return df[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", choices=["runnerup", "m-series", "all"], default="runnerup",
                    help="runnerup=目录名含 RUNNERUP/VS_RU 的批次（默认）；all=全仓扫描（6.7 GB，慢）")
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--per-batch", type=int, default=0, help="每个批次最多读几个 log（0=全部）")
    ap.add_argument("--min-games", type=int, default=1)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--check-geometry", action="store_true")
    args = ap.parse_args()

    if not check_geometry():
        print("几何自检失败，停止（先修 reflect()）")
        return
    if args.check_geometry:
        return

    acc, bg, skipped, dups, games_all = collect(args.groups, args.tags, args.per_batch)
    if not acc:
        print("没扫到任何 ours-vs-runnerup 的建塔")
        return

    # 只保留有建的 (batch, side)
    sides = sorted({k[1] for k in acc})
    tot_builds = {s: sum(a.builds for (b, ss), a in acc.items() if ss == s) for s in sides}
    n_games = {s: sum(a.games for (b, ss), a in acc.items() if ss == s) for s in sides}

    print("\n" + "=" * 100)
    print("=== 表 A0  样本量（数字一律带 n）===")
    print("=" * 100)
    rows = []
    for batch in sorted(bg):
        b = bg[batch]
        r = dict(batch=batch, n_log=b["n_log"], n_used=b["n_used"], n_dup=b["n_dup"],
                 n_RESULT=b["n_res"], W=b["W"], L=b["L"], D=b["D"])
        for s in sides:
            a = acc.get((batch, s))
            r[f"{s}_builds"] = a.builds if a else 0
            r[f"{s}_games0build"] = (a.games - a.games_with_build) if a else 0
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n  合计（去重后）：ours {n_games.get('ours',0)} 局 / {tot_builds.get('ours',0)} 次 BUILD；"
          f"exe {n_games.get('exe',0)} 局 / {tot_builds.get('exe',0)} 次 BUILD"
          f"（每个 log 两侧各记一次 ⇒ 两侧「局数」应相等；n_used 已扣掉 n_dup）")
    if dups:
        print(f"\n  ⚠ 去重：{len(dups)} 个 log 的决策轨迹（逐回合 op 序列）与**别的 tag 下的某一局完全相同**"
              f" ⇒ 判定为同一局被复制到另一个 tag，只算第一次（否则会把同一批局数两遍）：")
        dc = Counter((b) for b, _, _, _ in dups)
        for b, n in sorted(dc.items()):
            src = sorted({f"{pb}/{pf}" for bb, _, pb, pf in dups if bb == b})
            print(f"        {b}: 整批 {n} 局重复，源自 {src[:3]}{' ...' if len(src) > 3 else ''}")
    if skipped:
        print(f"\n  跳过 {len(skipped)} 个 log（原因：座位身份不是 ours-vs-exe / 无决策行）：")
        for b, f, why in skipped[:10]:
            print(f"        {b}/{f}  <- {why}")
        if len(skipped) > 10:
            print(f"        ...（共 {len(skipped)} 个）")
    nores = [(b, bg[b].get('no_res', 0)) for b in sorted(bg) if bg[b].get('no_res', 0)]
    if nores:
        print(f"\n  注：以下批次有 log 没有 RESULT 行（截断/中途 kill）——落点仍计入，胜负不计：{nores}")
    lackb = [f"{g['batch']}/{g['token']}" for g in games_all
             if g["n_build_ours"] == 0 or g["n_build_exe"] == 0]
    if lackb:
        print(f"  注：{len(lackb)} 局的某一侧 0 次 BUILD（不影响直方图，但会拉低那一侧的均值）："
              f"{lackb[:8]}{' ...' if len(lackb) > 8 else ''}")

    pooled = {s: Side(s) for s in sides}
    for (b, ss), a in acc.items():
        p = pooled[ss]
        p.builds += a.builds
        p.games += a.games
        p.games_with_build += a.games_with_build
        p.raw_cells.update(a.raw_cells)
        p.norm_cells.update(a.norm_cells)
        p.old_cells.update(a.old_cells)
        p.dist_from_base.update(a.dist_from_base)
        p.out_of_legal += a.out_of_legal
        p.seat.update(a.seat)
        for ph, c in a.by_phase.items():
            p.by_phase[ph].update(c)

    # ---------------- 表 A1：x（深度）
    print("\n" + "=" * 100)
    print("=== 表 A1  x（深度）直方图 —— 座位归一到 P0 视角后，按各自总数归一 ===")
    print("=" * 100)
    print(f"  合法建塔区的 x 列：ours={sorted({x for x,_ in LEGAL[0]})}；"
          f"exe 归一后={sorted({reflect(*c)[0] for c in LEGAL[1]})}  ← 正确归一后两方**完全相同**")
    print(f"  （x 越小 = 越靠己方基地 x=2/16，越大 = 越压向中央 x=9）")
    xh = {s: pooled[s].x_hist("norm") for s in sides}
    xs = sorted({x for s in sides for x in xh[s]})
    df = pct_table(xh, xs, "x", "x")
    print(df.to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    for s in sides:
        h, tot = xh[s], sum(xh[s].values()) or 1
        mx = sum(k * v for k, v in h.items()) / tot
        print(f"  {s}: 平均 x = {mx:.2f}；最前排 x={max(h) if h else '-'} 占 {100*h.get(max(h),0)/tot:.1f}%")
    # 旧约定对照
    xo = {s: pooled[s].x_hist("old") for s in sides}
    xos = sorted({x for s in sides for x in xo[s]})
    print("\n  --- 对照：上一轮的旧归一 (18-x,18-y) 在同一数据上的 x 列范围"
          "（多出 x=9 的『虚影』：x=9 归一后对应 x=9，而 P0 根本无法建在 x=9）---")
    for s in sides:
        h, tot = xo[s], sum(xo[s].values()) or 1
        print(f"    {s}: x∈[{min(h)},{max(h)}]  " +
              "  ".join(f"{x}:{100*h.get(x,0)/tot:5.1f}%" for x in xos))

    # ---------------- 表 A2：y（横向）
    print("\n" + "=" * 100)
    print("=== 表 A2  y（横向）直方图 —— 同样座位归一（R 里含 y→18−y） ===")
    print("=" * 100)
    print("  合法建塔区的 y 行两方都是 [1,17]，且各自都关于 y=9 对称 ⇒ 单看 y 不需要归一，"
          "但这里仍按 R 折到同一视角。")
    yh = {s: pooled[s].y_hist() for s in sides}
    ys = list(range(1, 18))
    print(pct_table(yh, ys, "y", "y").to_string(index=False, float_format=lambda v: f"{v:6.2f}"))

    # ---------------- 表 A3：|y-9|
    print("\n" + "=" * 100)
    print("=== 表 A3  距中轴线 y=9 的距离 |y−9|（**对座位归一完全不敏感**：|18−y−9| == |y−9|）===")
    print("=" * 100)
    yd = {s: pooled[s].ydist_hist() for s in sides}
    ds = list(range(0, CENTER + 1))
    print(pct_table(yd, ds, "|y-9|", "|y-9|").to_string(index=False, float_format=lambda v: f"{v:6.2f}"))
    print()
    rows = []
    for s in sides:
        h, tot = yd[s], sum(yd[s].values()) or 1
        rows.append(dict(side=s, n_build=sum(h.values()),
                         mean_abs=sum(k * v for k, v in h.items()) / tot,
                         mid_le1=100 * sum(v for k, v in h.items() if k <= 1) / tot,
                         mid_le2=100 * sum(v for k, v in h.items() if k <= 2) / tot,
                         mid_le3=100 * sum(v for k, v in h.items() if k <= 3) / tot,
                         edge_ge5=100 * sum(v for k, v in h.items() if k >= 5) / tot))
    print(pd.DataFrame(rows).set_index("side").to_string(float_format=lambda v: f"{v:7.2f}"))

    # ---------------- 表 A4：从己方基地出发的 hex 距离（不需要任何归一）
    print("\n" + "=" * 100)
    print("=== 表 A4  建塔格到**己方基地**的 hex 距离（不经任何约定：两方合法区的距离多重集本就相同）===")
    print("=" * 100)
    dh = {s: pooled[s].dist_from_base for s in sides}
    dk = sorted({k for s in sides for k in dh[s]})
    print(pct_table(dh, dk, "hex_dist", "hex_dist").to_string(index=False, float_format=lambda v: f"{v:6.2f}"))
    for s in sides:
        h, tot = dh[s], sum(dh[s].values()) or 1
        print(f"  {s}: 平均 hex 距离 = {sum(k*v for k,v in h.items())/tot:.2f}")

    # ---------------- 表 A5：热格 / 分阶段
    print("\n" + "=" * 100)
    print(f"=== 表 A5  归一后最热的 {args.top} 个格子（P0 视角；含出现率）===")
    print("=" * 100)
    for s in sides:
        h, tot = pooled[s].norm_cells, sum(pooled[s].norm_cells.values()) or 1
        top = ", ".join(f"({x},{y}) {100*v/tot:.1f}%" for (x, y), v in h.most_common(args.top))
        print(f"  {s}: {top}")
    print("\n  --- 分阶段平均 x（谁在后期往前压？） ---")
    rows = []
    for s in sides:
        r = dict(side=s)
        for ph in ("early<100", "mid100-300", "late>300"):
            c = pooled[s].by_phase.get(ph, Counter())
            tot = sum(c.values()) or 1
            r[ph + "_n"] = sum(c.values())
            r[ph + "_meanx"] = sum(x * v for (x, y), v in c.items()) / tot
            r[ph + "_meanabsy"] = sum(abs(y - CENTER) * v for (x, y), v in c.items()) / tot
        rows.append(r)
    print(pd.DataFrame(rows).set_index("side").to_string(float_format=lambda v: f"{v:7.2f}"))

    # ---------------- 表 A6：每批次一致性（防止某批次把结论带偏）
    print("\n" + "=" * 100)
    print("=== 表 A6  每批次的平均 x / 平均 |y−9|（看结论是否被单批次带偏）===")
    print("=" * 100)
    rows = []
    for batch in sorted(bg):
        r = dict(batch=batch, n_used=bg[batch]["n_used"])
        for s in sides:
            a = acc.get((batch, s))
            if not a or not a.norm_cells:
                r[f"{s}_meanx"] = r[f"{s}_absy"] = np.nan
                r[f"{s}_n"] = 0
                continue
            mx, my, mid = a.mean_xy()
            r[f"{s}_n"] = a.builds
            r[f"{s}_meanx"] = mx
            r[f"{s}_absy"] = mid
        rows.append(r)
    t = pd.DataFrame(rows)
    t["d_meanx"] = t["exe_meanx"] - t["ours_meanx"]
    t["d_absy"] = t["exe_absy"] - t["ours_absy"]
    print(t.to_string(index=False, float_format=lambda v: f"{v:7.2f}"))

    # ---------------- 表 A7：和上一轮 1.77× 那条指纹距离接上（并看修约定改了它多少）
    print("\n" + "=" * 100)
    print("=== 表 A7  建塔落点分布的 L1（19×19=361 格上的分布距离，∈[0,2]）===")
    print("=" * 100)

    def cell_vec(side: Side, which: str) -> np.ndarray:
        c = getattr(side, "norm_cells" if which == "norm" else "old_cells")
        v = np.zeros(BOARD * BOARD, dtype=float)
        for (x, y), k in c.items():
            if 0 <= x < BOARD and 0 <= y < BOARD:
                v[x * BOARD + y] += k
        return v / v.sum() if v.sum() else v

    rows = []
    va, vb = cell_vec(pooled["ours"], "norm"), cell_vec(pooled["exe"], "norm")
    va_o, vb_o = cell_vec(pooled["ours"], "old"), cell_vec(pooled["exe"], "old")
    rows.append(dict(口径=f"POOLED（n={bg and sum(b['n_used'] for b in bg.values())} 局）",
                     L1_正确归一=float(np.abs(va - vb).sum()),
                     L1_旧约定=float(np.abs(va_o - vb_o).sum())))
    for batch in sorted(bg):
        a, b = acc.get((batch, "ours")), acc.get((batch, "exe"))
        if not a or not b or not a.norm_cells or not b.norm_cells:
            continue
        rows.append(dict(口径=f"同批次 {batch} (n={bg[batch]['n_used']})",
                         L1_正确归一=float(np.abs(cell_vec(a, "norm") - cell_vec(b, "norm")).sum()),
                         L1_旧约定=float(np.abs(cell_vec(a, "old") - cell_vec(b, "old")).sum())))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("  上一轮报告（子样本 + 旧约定）：M38 的 PPO×RU 落点 L1 = 0.881、M20_VS_RUNNERUP = 0.943、"
          "谱系内 0.26–0.62 ⇒ 1.77×。")
    print("  本表两列之差 = 座位归一口径的影响；用 `--per-batch 8` 可复现上一轮的子样本口径。")

    # ---------------- 结论
    ox = pooled["ours"].mean_xy() if "ours" in pooled else None
    ex = pooled["exe"].mean_xy() if "exe" in pooled else None
    print("\n" + "=" * 100)
    print("=== 一句话结论 ===")
    print("=" * 100)
    if ox and ex:
        d_x = ex[0] - ox[0]
        d_mid = ox[2] - ex[2]          # 正 = 我们更靠中
        print(f"  平均 x（越大越靠前/靠中央）：ours {ox[0]:.2f} vs exe {ex[0]:.2f} ⇒ "
              f"{'exe 更靠前' if d_x > 0.05 else ('我们更靠前' if d_x < -0.05 else '基本相同')} (Δ={d_x:+.2f} 列)")
        print(f"  平均 |y−9|（**越小越靠中路**）：ours {ox[2]:.2f} vs exe {ex[2]:.2f} ⇒ "
              f"{'exe 更靠中' if d_mid > 0.05 else ('我们更靠中' if d_mid < -0.05 else '基本相同')} "
              f"(Δ=ours−exe={d_mid:+.2f}；正 = 我们更远离中轴)")
        print(f"  非法建塔格：ours {pooled['ours'].out_of_legal} / exe {pooled['exe'].out_of_legal}"
              f"（README §2 合法区以外的 BUILD，>0 说明解析或坐标口径有问题）")


if __name__ == "__main__":
    main()
