"""诊断 B：对手分布有多单一？（纯离线，只读 ladder 日志，不跑对局）

问题：PPO 自对弈谱系的对手池，与外部对手（rv4_pkg / 亚军 exe）的行为差多远？
判据：若「谱系内距离 << 与外部对手的距离」⇒ 对手分布单一（根因 2 成立）⇒ 该做 league 训练。

做法
----
从 `match_results/ladder_logs/<TAG>/<TOKEN>.log` 逐回合抽动作类：
    [round 1] p0(<label>) 原文='1\\n11 5 3' -> [Operation(op_type=<OperationType.BUILD_TOWER: 11>, ...)]
    [round 1] p1(<label>) 原文='0' -> []                      # 空列表 = HOLD（本回合选择不做操作）

每方一条归一化分布 p = (BUILD_TOWER, DOWNGRADE_TOWER, UPGRADE_TOWER, USE_LIGHTNING_STORM,
                       OTHER, HOLD)，统计单位是「动作槽位」：每个 op 占一槽，每个空操作回合
记 HOLD 占一槽。这样 p 严格归一（含一回合多 op 的情形）。

然后给两个互补的距离读数：
  (I)  **全样本两两矩阵**（每个 agent 汇总它参与过的所有对局）→ L1 与 JSD。
       注意：不同 agent 的对局构成不同（对手混合不同），所以矩阵是「行为上的粗略远近」。
  (II) **同批次（同 matchup）配对距离**（更严格）：在一个批次内部，把两侧各自的分布算出来
       再算 L1。这样两侧面对的是**同一批对局、同一对手**，距离不受对手混合差异污染。
       批次按两侧身份分成 谱系内(ours↔ours，即镜像自对弈) / 谱系↔外部 / 外部↔外部。

⚠ 数据坑
* 日志里的**展示名**是启动时给的标签，不是文件名：亚军 exe 的文件名是
  `ai_cpp_lure_v4.exe` 但日志里叫 `runnerup`；`rv4_pkg` 的入口是 `main.py`，日志里叫 `main`。
  所以身份必须由 `[bridge] AI0=/AI1=<path>` 的**路径**＋`对战 ... AI0=<label> vs AI1=<label>`
  的**顺序**联合确定（label_i ↔ path_i）。反之只靠 basename 会把 `main` 认错。
* 头部的 `AI0=` 是**脚本槽位**，不是游戏座位（座位反转 token 以 r 结尾时 AI0 反而坐 P1）；
  座位一律读逐回合的 `p0(...)/p1(...)`。
* HOLD 只能由「空操作列表」推断（`原文='0' -> []`），这是引擎的合法选择，不是解析失败。
* 全部 ladder 日志约 6.7 GB / 7200 个文件 ⇒ 默认只扫 progress 里出现过的 tag，且每 tag 只抽前 N 局。
* ladder log 按 `<TAG>/<TOKEN>.log` 单份存档，同 tag 多次重跑会覆盖：同一 token 可能对应不同版本的对局。

用法
----
  python code/test_match/_diag_opponent_diversity.py
  python code/test_match/_diag_opponent_diversity.py --per-batch 6 --min-decisions 300
  python code/test_match/_diag_opponent_diversity.py --all            # 扫全部 ladder 目录（慢）
  python code/test_match/_diag_opponent_diversity.py --tags M38 M42  # 只看这些批次
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LADDER_DIR = ROOT / "match_results" / "ladder_logs"
PROG_DIR = ROOT / "training_history" / "progress"

OP_RE = re.compile(r"OperationType\.([A-Z_]+):")
OP_FULL_RE = re.compile(r"Operation\(op_type=<OperationType\.([A-Z_]+):\s*\d+>([^)]*)\)")
ARG_RE = re.compile(r"arg(\d)=(-?\d+)")
BOARD = 19
DEC_RE = re.compile(r"\] p([01])\(([^)]+)\)")
AI_PATH_RE = re.compile(r"\[bridge\]\s+AI([01])=(.*)$")
VS_RE = re.compile(r"AI0=(\S+)\s+vs\s+AI1=(\S+)")
ROUND_RE = re.compile(r"\[round (\d+)\]")

CLASSES = ("BUILD_TOWER", "DOWNGRADE_TOWER", "UPGRADE_TOWER", "USE_LIGHTNING_STORM", "OTHER", "HOLD")
SHORT = ("BUILD", "DOWNGRADE", "UPGRADE", "LIGHTNING", "OTHER", "HOLD")


# --------------------------------------------------------------------------- 身份
def canon(path: str, label: str) -> str:
    """路径 + 标签 → 不歧义的 agent id。"""
    p = path.strip().strip('"')
    low = p.lower().replace("/", "\\")
    if "rv4_pkg" in low:
        return "rv4_pkg"
    if "ai_cpp_lure_v4" in low:
        return "runnerup_lure_v4"
    if low.endswith(".exe"):
        return Path(low).stem
    stem = Path(low).stem
    return label if label and label != stem else stem


def origin_of(paths) -> str:
    """按一个 agent 出现过的所有路径判归属（同一 agent 在不同批次可能从不同路径启动）。"""
    if isinstance(paths, str):
        paths = [paths]
    ps = [p.strip().strip('"') for p in paths if p]
    lows = [p.lower().replace("/", "\\") for p in ps]
    if any("code\\test_match" in l and "rv4_pkg" not in l for l in lows):
        return "ours"
    if any("rv4_pkg" in l or "其他版本ai" in p for l, p in zip(lows, ps)):
        return "external"
    if any(not str(Path(p).resolve()).lower().startswith(str(ROOT).lower()) for p in ps):
        return "external"
    return "harness" if ps else "external"


class Acc:
    """一个 (批次, 身份) 的累计量。"""

    def __init__(self):
        self.ops = Counter()
        self.decisions = 0
        self.hold_rounds = 0
        self.seat = Counter()
        self.by_phase = defaultdict(Counter)
        self.ops_by_seat = defaultdict(Counter)
        self.dec_by_seat = Counter()
        self.hold_by_seat = Counter()
        self.files = set()
        self.build_cells = Counter()      # (x, y) → 建塔次数（位置指纹）
        self.light_cells = Counter()      # (x, y) → 闪电落点
        self.build_by_phase = defaultdict(Counter)

    def slots(self) -> int:
        return sum(self.ops.values()) + self.hold_rounds

    def add_decision(self, seat: str, rnd: int, ops: list[str], cells: list[tuple[str, int, int]]):
        self.decisions += 1
        self.seat[seat] += 1
        self.dec_by_seat[seat] += 1
        ph = "early(<100)" if rnd < 100 else ("mid(100-300)" if rnd <= 300 else "late(>300)")
        for cls, a0, a1 in cells:
            if a0 < 0 or a1 < 0 or a0 >= BOARD or a1 >= BOARD:
                continue
            if cls == "BUILD_TOWER":
                self.build_cells[(a0, a1, seat)] += 1
                self.build_by_phase[ph][(a0, a1)] += 1
            elif cls == "USE_LIGHTNING_STORM":
                self.light_cells[(a0, a1, seat)] += 1
        if not ops:
            self.hold_rounds += 1
            self.hold_by_seat[seat] += 1
            self.by_phase[ph]["HOLD"] += 1
            return
        for o in ops:
            cls = o if o in CLASSES else "OTHER"
            self.ops[cls] += 1
            self.ops_by_seat[seat][cls] += 1
            self.by_phase[ph][cls] += 1

    def dist(self) -> np.ndarray:
        c = [self.ops.get(cls, 0) for cls in CLASSES[:-1]] + [self.hold_rounds]
        tot = float(sum(c)) or 1.0
        return np.array(c, dtype=float) / tot

    def cell_dist(self, which: str = "build") -> np.ndarray:
        """建塔/闪电落点分布。**座位归一**：P1 的点反射 (x,y)→(18-x,18-y) 折到 P0 坐标系，
        否则「谁多坐 P0」会直接污染位置距离。"""
        cnt = self.build_cells if which == "build" else self.light_cells
        v = np.zeros(BOARD * BOARD, dtype=float)
        for (x, y, seat), c in cnt.items():
            if seat == "p1":
                x, y = BOARD - 1 - x, BOARD - 1 - y
            if 0 <= x < BOARD and 0 <= y < BOARD:
                v[x * BOARD + y] += c
        s = v.sum()
        return v / s if s > 0 else v


def scan_file(path: Path, acc: dict, idmap: dict) -> int:
    """流式读一个 log；acc 的 key 是 (batch, ident)。返回决策行数。"""
    label2ident: dict[str, str] = {}
    paths: list[str] = []
    n = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not label2ident and ("[bridge] AI" in line or " vs AI1=" in line):
                m = AI_PATH_RE.search(line.rstrip("\n"))
                if m:
                    paths.append(m.group(2))
                    if len(paths) == 2:
                        # 顺序映射：先在文件前面找 对战 行
                        pass
                    continue
                v = VS_RE.search(line)
                if v and len(paths) == 2:
                    for lbl, pth in zip((v.group(1), v.group(2)), paths):
                        ident = canon(pth, lbl)
                        label2ident[lbl] = ident
                        idmap.setdefault(ident, set()).add(pth.strip().strip('"'))
                continue
            if "p0(" not in line and "p1(" not in line:
                continue
            m = DEC_RE.search(line)
            if not m:
                continue
            label = m.group(2).strip()
            ident = label2ident.get(label) or canon(label, label)
            if label2ident:
                idmap.setdefault(ident, set()).add(label2ident.get(label, label))
            rm = ROUND_RE.search(line)
            rnd = int(rm.group(1)) if rm else -1
            ops, cells = [], []
            for om in OP_FULL_RE.finditer(line):
                cls = om.group(1)
                args = dict((int(a), int(b)) for a, b in ARG_RE.findall(om.group(2)))
                ops.append(cls)
                cells.append((cls, args.get(0, -1), args.get(1, -1)))
            if not ops:                      # 兜底：至少记录动作类
                ops = OP_RE.findall(line)
            key = (path.parent.name, ident)
            acc.setdefault(key, Acc()).add_decision("p" + m.group(1), rnd, ops, cells)
            n += 1
    # 没找到 对战 行时退化：用标签自身当身份
    if not label2ident:
        for pth in paths:
            idmap.setdefault(canon(pth, canon(pth, "")), set()).add(pth)
    return n


# --------------------------------------------------------------------------- 扫描
def collect(per_batch: int, scan_all: bool, tags: list[str] | None, verbose=True):
    if scan_all:
        dirs = [d for d in sorted(LADDER_DIR.iterdir()) if d.is_dir()]
    else:
        known = set()
        for d in PROG_DIR.iterdir():
            if d.is_dir():
                m = re.match(r"^(?P<tag>.+?)_\d{8}_\d{6}$", d.name)
                known.add(m.group("tag") if m else d.name)
        dirs = [d for d in sorted(LADDER_DIR.iterdir()) if d.is_dir() and d.name in known]
    if tags:
        dirs = [d for d in dirs if any(t.lower() in d.name.lower() for t in tags)]

    acc: dict[tuple[str, str], Acc] = {}
    idmap: dict[str, set] = {}
    nfiles = 0
    for d in dirs:
        logs = sorted(f for f in d.glob("*.log") if f.name != "_run.log")
        for f in logs[:per_batch]:
            nfiles += 1
            scan_file(f, acc, idmap)
    if verbose:
        print(f"[scan] 目录 {len(dirs)} / 日志 {nfiles} / (batch,agent) 组合 {len(acc)} / agent {len(set(k[1] for k in acc))}")
    return acc, idmap, dirs


# --------------------------------------------------------------------------- 距离
def l1(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.abs(p - q).sum())


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    m = (p + q) / 2
    kl = lambda x, y: float(np.sum(x * np.log((x + eps) / (y + eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def aggregate(acc, min_decisions: int):
    """把 (batch, agent) 汇总成 agent 级。"""
    out: dict[str, Acc] = {}
    for (b, ident), a in acc.items():
        t = out.setdefault(ident, Acc())
        t.ops.update(a.ops)
        t.decisions += a.decisions
        t.hold_rounds += a.hold_rounds
        t.seat.update(a.seat)
        t.build_cells.update(a.build_cells)
        t.light_cells.update(a.light_cells)
        for ph, c in a.by_phase.items():
            t.by_phase[ph].update(c)
        t.files.update(a.files)
    return {k: v for k, v in out.items() if v.decisions >= min_decisions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-batch", type=int, default=4)
    ap.add_argument("--min-decisions", type=int, default=400)
    ap.add_argument("--min-batch-decisions", type=int, default=150)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tags", nargs="*", default=None)
    args = ap.parse_args()

    raw, idmap, dirs = collect(args.per_batch, args.all, args.tags)
    if not raw:
        print("没扫到任何决策行")
        return
    per_agent = aggregate(raw, args.min_decisions)

    # ---------------- 表 B1 agent 级直方图
    rows = []
    for k, a in per_agent.items():
        d = a.dist()
        rows.append(dict(agent=k, origin=origin_of(sorted(idmap.get(k, set()))),
                         decisions=a.decisions,
                         batches=len(set(b for (b, i) in raw if i == k)),
                         ops_per_round=sum(a.ops.values()) / max(a.decisions, 1),
                         seat_p0=a.seat.get("p0", 0) / max(a.decisions, 1),
                         **{s: v for s, v in zip(SHORT, d)}))
    tab = pd.DataFrame(rows).sort_values("decisions", ascending=False).set_index("agent")
    print("\n=== 表 B1  agent 级动作类分布（占动作槽位：每个 op 一槽，空操作回合记 HOLD 一槽）===")
    print(tab.to_string(float_format=lambda v: f"{v:7.3f}"))
    print("\n  --- 身份来源（核对 origin；rv4_pkg 的入口是 main.py，runnerup 的 exe 叫 ai_cpp_lure_v4.exe）---")
    for k in tab.index:
        for pth in sorted(idmap.get(k, set())):
            print(f"    {k:22s} {tab.loc[k, 'origin']:9s} {pth}")

    ids = list(tab.index)
    P = {k: per_agent[k].dist() for k in ids}
    org = {k: tab.loc[k, "origin"] for k in ids}
    deg = {k: float(tab.loc[k, "ops_per_round"]) < 0.05 for k in ids}   # 近"不动"的控制臂

    # ---------------- 表 B2/B3 全样本两两距离
    M_l1 = pd.DataFrame(index=ids, columns=ids, dtype=float)
    M_js = pd.DataFrame(index=ids, columns=ids, dtype=float)
    for a in ids:
        for b in ids:
            M_l1.loc[a, b] = 0.0 if a == b else l1(P[a], P[b])
            M_js.loc[a, b] = 0.0 if a == b else jsd(P[a], P[b])
    print(f"\n=== 表 B2  两两 L1 距离（=2·总变差，∈[0,2]；越小越像）。n_agents={len(ids)} ===")
    with pd.option_context("display.width", 260, "display.max_columns", 60):
        print(M_l1.round(3).to_string())
    print("\n=== 表 B3  两两 Jensen-Shannon 散度（对称、∈[0,ln2]）===")
    with pd.option_context("display.width", 260, "display.max_columns", 60):
        print(M_js.round(4).to_string())

    # ---------------- 表 B4 同批次（同 matchup）配对距离 —— 主结果
    print("\n=== 表 B4  同批次配对距离（同一批对局内两侧分布之差；不受对手混合差异污染）===")
    brow = []
    for (batch, ident), a in raw.items():
        pass
    by_batch: dict[str, list[tuple[str, Acc]]] = defaultdict(list)
    for (batch, ident), a in raw.items():
        by_batch[batch].append((ident, a))
    for batch, lst in sorted(by_batch.items()):
        lst = [(i, a) for i, a in lst if a.decisions >= args.min_batch_decisions]
        if len(lst) < 2:
            continue
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                i1, a1 = lst[x]
                i2, a2 = lst[y]
                g1, g2 = org.get(i1, "external"), org.get(i2, "external")
                if g1 == "ours" and g2 == "ours":
                    kind = "ours↔ours"
                elif g1 == "external" and g2 == "external":
                    kind = "ext↔ext"
                else:
                    kind = "ours↔ext"
                d = l1(a1.dist(), a2.dist())
                brow.append(dict(batch=batch, a=i1, b=i2, kind=kind, l1=d,
                                 n1=a1.decisions, n2=a2.decisions, jsd=jsd(a1.dist(), a2.dist())))
    bt = pd.DataFrame(brow)
    if bt.empty:
        print("  （没有满足条件的批次）")
    else:
        print(bt.sort_values(["kind", "l1"]).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
        g = bt.groupby("kind").agg(pairs=("l1", "size"), mean=("l1", "mean"),
                                   median=("l1", "median"), min=("l1", "min"), max=("l1", "max"))
        print("\n  --- 按 matchup 类型汇总（L1）---")
        print(g.to_string(float_format=lambda v: f"{v:8.3f}"))
        if "ours↔ours" in g.index and "ours↔ext" in g.index:
            r = g.loc["ours↔ext", "mean"] / max(g.loc["ours↔ours", "mean"], 1e-9)
            print(f"\n  ⇒ 同批次：ours↔ext 平均 L1 / ours↔ours 平均 L1 = {r:.2f}×")

    # ---------------- 表 B5 分组汇总（全样本矩阵，剔除退化臂 + p3b 做敏感性）
    def group_means(exclude: set[str]):
        keep = [k for k in ids if k not in exclude]
        wo, we, cr = [], [], []
        for i, a in enumerate(keep):
            for b in keep[i + 1:]:
                d = M_l1.loc[a, b]
                if org[a] == "ours" and org[b] == "ours":
                    wo.append(d)
                elif org[a] == "external" and org[b] == "external":
                    we.append(d)
                else:
                    cr.append(d)
        f = lambda v: float(np.mean(v)) if v else float("nan")
        return dict(n_agents=len(keep), n_ours_pairs=len(wo), ours_ours=f(wo),
                    n_cross_pairs=len(cr), ours_ext=f(cr),
                    n_ext_pairs=len(we), ext_ext=f(we),
                    ratio=(f(cr) / f(wo)) if wo and cr else float("nan"))

    degenerate = {k for k in ids if deg[k]}
    outlier = {k for k in ids if float(tab.loc[k, "ops_per_round"]) > 1.0}
    variants = {
        "全部 agent": set(),
        "剔除退化臂(ops/round<0.05)": degenerate,
        "剔除退化臂 + p3b 类异常臂(ops/round>1)": degenerate | outlier,
    }
    print("\n=== 表 B5  分组平均 L1（全样本矩阵口径；括号里是敏感性）===")
    vout = []
    for name, ex in variants.items():
        r = group_means(ex)
        r["variant"] = name
        vout.append(r)
    print(pd.DataFrame(vout).set_index("variant").to_string(float_format=lambda v: f"{v:8.3f}"))
    if degenerate or outlier:
        print(f"  退化臂: {sorted(degenerate)}；异常臂: {sorted(outlier)}")

    # ---------------- 表 B6 每个 agent 到两组平均距离
    near = []
    for a in ids:
        ext = [b for b in ids if b != a and org[b] == "external"]
        ours = [b for b in ids if b != a and org[b] == "ours" and not deg[b]]
        near.append(dict(agent=a, origin=org[a],
                         d_to_external=float(np.mean([M_l1.loc[a, b] for b in ext])) if ext else np.nan,
                         d_to_ours=float(np.mean([M_l1.loc[a, b] for b in ours])) if ours else np.nan))
    nt = pd.DataFrame(near).set_index("agent")
    nt["gap(ext-ours)"] = nt["d_to_external"] - nt["d_to_ours"]
    print("\n=== 表 B6  每个 agent 到「外部群」与「谱系群」的平均 L1 ===")
    print(nt.sort_values("d_to_external", ascending=False).to_string(float_format=lambda v: f"{v:8.3f}"))

    # ---------------- 表 B8 位置指纹（建塔落点分布）
    print("\n=== 表 B8  建塔落点分布的两两 L1（19×19=361 格上的分布距离；比动作类直方图细得多）===")
    have = [k for k in ids if per_agent[k].build_cells]
    Mc = pd.DataFrame(index=have, columns=have, dtype=float)
    for a in have:
        pa = per_agent[a].cell_dist("build")
        for b in have:
            Mc.loc[a, b] = 0.0 if a == b else l1(pa, per_agent[b].cell_dist("build"))
    with pd.option_context("display.width", 260, "display.max_columns", 60):
        print(Mc.round(3).to_string())
    cb = []
    for a in have:
        ext = [b for b in have if b != a and org[b] == "external"]
        ours = [b for b in have if b != a and org[b] == "ours" and not deg.get(b, False)]
        cb.append(dict(agent=a, origin=org[a], builds=int(sum(per_agent[a].build_cells.values())),
                       d_pos_to_external=float(np.mean([Mc.loc[a, b] for b in ext])) if ext else np.nan,
                       d_pos_to_ours=float(np.mean([Mc.loc[a, b] for b in ours])) if ours else np.nan))
    print("\n  --- 每个 agent 的建塔落点：到外部群 / 谱系群的平均距离 ---")
    print(pd.DataFrame(cb).set_index("agent").to_string(float_format=lambda v: f"{v:8.3f}"))
    # 同批次位置距离
    pb = []
    for batch, lst in sorted(by_batch.items()):
        lst = [(i, a) for i, a in lst if a.decisions >= args.min_batch_decisions
               and sum(a.build_cells.values()) >= 30]
        if len(lst) < 2:
            continue
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                i1, a1 = lst[x]
                i2, a2 = lst[y]
                g1, g2 = org.get(i1, "external"), org.get(i2, "external")
                kind = ("ours↔ours" if (g1 == "ours" and g2 == "ours")
                        else "ext↔ext" if (g1 == "external" and g2 == "external") else "ours↔ext")
                pb.append(dict(batch=batch, a=i1, b=i2, kind=kind,
                               l1_pos=l1(a1.cell_dist("build"), a2.cell_dist("build"))))
    pt = pd.DataFrame(pb)
    if not pt.empty:
        print("\n  --- 同批次（同 matchup）建塔落点 L1 ---")
        print(pt.sort_values("l1_pos").to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
        print(pt.groupby("kind").agg(pairs=("l1_pos", "size"), mean=("l1_pos", "mean"),
                                     median=("l1_pos", "median")).to_string(float_format=lambda v: f"{v:8.3f}"))

    # ---------------- 表 B9 分阶段 HOLD 率
    print("\n=== 表 B7  分阶段 HOLD 率（空操作占该阶段动作槽位）===")
    ph = []
    for k in ids:
        row = dict(agent=k, origin=org[k])
        for name in ("early(<100)", "mid(100-300)", "late(>300)"):
            c = per_agent[k].by_phase.get(name, Counter())
            tot = sum(c.values())
            row[name] = (c.get("HOLD", 0) / tot) if tot else np.nan
        ph.append(row)
    print(pd.DataFrame(ph).set_index("agent").to_string(float_format=lambda v: f"{v:6.3f}"))


if __name__ == "__main__":
    main()
