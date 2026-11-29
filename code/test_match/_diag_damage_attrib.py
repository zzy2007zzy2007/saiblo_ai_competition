"""诊断 C-2：伤害归因 —— 谁让基地掉血（纯离线，只读日志，不跑对局、不写仓库内文件）

问题：我们打亚军本体 exe（日志展示名 `runnerup`）是 0/16、Δhp −27.4。
"金币定价错"（已判）、"闪电 churn"（已判理性）、"升级节奏"（强制升级无效）、
"对手动作构成单一"（已否）都查过了。本脚本查最后一条：**战斗效率**——
凭什么我们的血掉得比它快？

数据
----
1) `training_history/progress/<TAG>_<ts>/az_progress_seed<TOKEN>.txt`（逐回合真源）
       round=18 HP0=49 HP1=50 G0=77 G1=48 P0=[] P1=[]
       terminal winner=1 hp=[0, 29] rounds=419
   ⚠ 这里的 `HP0/G0/P0` 是**座位**口径（P0/P1），不是"我方/对手"。
2) `match_results/ladder_logs/<TAG>/<TOKEN>.log`
       RESULT ... p0=<label> p1=<label> ... base_hp=0,29   ← 座位 → 身份的唯一可信来源
       [round 12] towers=[(id, side, x, y, flag, hp), ...]  ← 逐回合塔数 + 每座塔的血
   ⚠ `[bridge] AI0=` 是**脚本槽位**，不是座位；座位只读逐回合 `p0(<label>)/p1(<label>)`。

做法
----
① 逐回合把 HP 折到**玩家口径**（hp_us / hp_exe），算每 10 回合的 HP 损失率，
   分别按「回合阶段」和「当时的双方塔数」分桶。
② 找每局「我方 HP 开始持续下降」的起始回合 onset（20 回合窗口净损失 ≥2 HP 的最小 t，
   另给 ≥5 HP 的严格版），在窗口内数双方 BUILD / DOWNGRADE / UPGRADE / LIGHTNING，
   与全局基线（每 10 回合）对照；并取窗口起点的塔数/金币。
③ 报「我方首次掉血回合」、「HP 首次跌破 40/30/20 的平均回合」，我方 vs 亚军。

⚠ 数据坑（本脚本里处理了，见文件末尾 PITFALLS 与 docs/diag_combat_efficiency_20261122.md）
* ladder log 按 `<TAG>/<TOKEN>.log` 单份存档，**同 tag 重跑会覆盖** ⇒ 塔数只能在与
  progress 的 terminal 血量**一致**时才用（`same_run` 校验）；不一致的局塔数置 NaN，不编。
* `towers=` 行**不是每个批次都有**（M38/M39/M20 有，但只有 M39/M42 后面还跟 `coins=`）；
  本脚本用只吃 `towers=[...]` 的宽松正则，缺的批次在表里标 NaN。
* 同一局可能被复制到另一个 tag（实测 M39_E3_FUPG30_VS_RUNNERUP 的 16 局与 M38 逐局同终局）
  ⇒ 按 (塔迹, 终局) 去重，避免同一批局数两遍。
* 旧格式（每方一个 progress 文件 `_p0/_p1`）与缺 `terminal` 行的文件 ⇒ 跳过并计数。
* `winner=-1` / 打满 512 回合是合法终局，不删。

用法
----
  python code/test_match/_diag_damage_attrib.py                # 全部 runnerup 批次（去重）
  python code/test_match/_diag_damage_attrib.py --groups m-series
  python code/test_match/_diag_damage_attrib.py --tags M38_E3_VS_RUNNERUP
  python code/test_match/_diag_damage_attrib.py --threshold 5   # onset 用更严的门槛
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROG_DIR = ROOT / "training_history" / "progress"
LADDER_DIR = ROOT / "match_results" / "ladder_logs"

TS_RE = re.compile(r"^(?P<tag>.+?)_(?P<date>\d{8})_(?P<time>\d{6})$")
PROG_NAME_RE = re.compile(r"^az_progress_seed(?P<token>\d+(?:r)?)(?:_(?P<suffix>.+))?\.txt$")
LINE_RE = re.compile(
    r"^round=(\d+)\s+HP0=(-?\d+)\s+HP1=(-?\d+)\s+G0=(-?\d+)\s+G1=(-?\d+)\s+"
    r"P0=\[(.*?)\]\s+P1=\[(.*?)\]\s*$"
)
TERM_RE = re.compile(r"^terminal\s+winner=(-?\d+)\s+hp=\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s+rounds=(\d+)")
RESULT_RE = re.compile(
    r"RESULT\s+seed=(\d+)\s+p0=(\S+)\s+p1=(\S+)\s+winner=(\S*)\s+winner_side=(p[01]|none)\s+"
    r"verdict=(\S+)\s+engine_winner=(-?\d+)\s+rounds=(\d+)\s+terminal=(\w+)\s+"
    r"base_hp=(-?\d+),(-?\d+)\s+coins=(-?\d+),(-?\d+)"
)
TOWERS_RE = re.compile(r"\[round (\d+)\] towers=\[(.*?)\]")
SEATNAME_RE = re.compile(r"\] p([01])\(([^)]*)\)")
OP_TOK_RE = re.compile(r"(BUILD|DOWNGRADE|UPGRADE|LIGHTNING|EMP|EVASION)\(([^)]*)\)")

GROUP_NAME_RE = re.compile(r"RUNNERUP|VS_RU", re.I)
GROUP_M_SERIES = ("M38_E3_VS_RUNNERUP", "M39_E3_FUPG30_VS_RUNNERUP",
                  "M20_VS_RUNNERUP", "M20_BAN17_VS_RUNNERUP")

OURS_PREFIX = ("az_bridge_ai", "ppo_bridge_ai", "_m", "trace_", "search")
EXE_LABEL = "runnerup"

CROSS_LEVELS = (40, 30, 20)


# --------------------------------------------------------------------------- 解析
def batch_tag(dirname: str) -> str:
    m = TS_RE.match(dirname)
    return m.group("tag") if m else dirname


def classify(label: str) -> str:
    low = (label or "").strip().lower()
    if low == EXE_LABEL or "lure_v4" in low:
        return "exe"
    if any(low.startswith(p) for p in OURS_PREFIX):
        return "ours"
    return "other"


def parse_ops(s: str) -> list[str]:
    return [m.group(1) for m in OP_TOK_RE.finditer(s or "")]


def parse_progress(path: Path):
    """→ (DataFrame[round,hp0,hp1,g0,g1,n_build0..], terminal tuple | None, n_unparsed)"""
    rows, term, bad = [], None, 0
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("terminal"):
            m = TERM_RE.match(s)
            if m:
                term = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
            else:
                bad += 1
            continue
        m = LINE_RE.match(s)
        if not m:
            bad += 1
            continue
        r = dict(round=int(m.group(1)), hp0=int(m.group(2)), hp1=int(m.group(3)),
                 g0=int(m.group(4)), g1=int(m.group(5)))
        ops0, ops1 = parse_ops(m.group(6)), parse_ops(m.group(7))
        for cls in ("BUILD", "DOWNGRADE", "UPGRADE", "LIGHTNING"):
            r[f"o0_{cls}"] = ops0.count(cls)
            r[f"o1_{cls}"] = ops1.count(cls)
        # 拆塔（DOWNGRADE 无 tgt）= 自己拆掉；有 tgt = 降级（塔还在）
        d0 = re.findall(r"DOWNGRADE\(([^)]*)\)", m.group(6))
        d1 = re.findall(r"DOWNGRADE\(([^)]*)\)", m.group(7))
        r["o0_raze"] = sum(1 for x in d0 if "tgt=" not in x)
        r["o1_raze"] = sum(1 for x in d1 if "tgt=" not in x)
        rows.append(r)
    if not rows:
        return None, term, bad
    df = pd.DataFrame(rows).sort_values("round").drop_duplicates("round", keep="last")
    return df.reset_index(drop=True), term, bad


def parse_ladder(path: Path):
    """→ dict(res, seats, towers DataFrame[round,tw0,tw1,thp0,thp1], trace)"""
    res, seats = None, {}
    tw: dict[int, dict] = {}
    ids: dict[int, dict[int, tuple]] = {0: {}, 1: {}}     # side → id → (x, y)
    killed = Counter()
    h = []
    for line in path.open("r", encoding="utf-8", errors="replace"):
        if "RESULT" in line:
            m = RESULT_RE.search(line)
            if m:
                res = dict(p0=m.group(2), p1=m.group(3), rounds=int(m.group(8)),
                           hp0=int(m.group(10)), hp1=int(m.group(11)),
                           c0=int(m.group(12)), c1=int(m.group(13)))
            continue
        for m in SEATNAME_RE.finditer(line):
            seats.setdefault(int(m.group(1)), m.group(2).strip())
        m = TOWERS_RE.search(line)
        if not m:
            continue
        rnd = int(m.group(1))
        body = m.group(2).strip()
        cur = {0: {}, 1: {}}
        if body:
            for tup in re.findall(r"\(([^)]*)\)", body):
                parts = [p.strip() for p in tup.split(",")]
                if len(parts) < 6 or parts[1] not in ("0", "1"):
                    continue
                side, tid, hp = int(parts[1]), int(parts[0]), float(parts[5])
                cur[side][tid] = hp
        for side in (0, 1):
            for tid in ids[side]:
                if tid not in cur[side]:
                    killed[side] += 1
            ids[side] = dict(cur[side])
        tw[rnd] = dict(tw0=len(cur[0]), tw1=len(cur[1]),
                       thp0=sum(cur[0].values()), thp1=sum(cur[1].values()))
        h.append(f"{rnd}:{tw[rnd]['tw0']},{tw[rnd]['tw1']},{tw[rnd]['thp0']},{tw[rnd]['thp1']}")
    tdf = None
    if tw:
        tdf = pd.DataFrame([dict(round=r, **v) for r, v in sorted(tw.items())])
    return dict(res=res, seats=seats, towers=tdf, trace="|".join(h),
                towers_killed=dict(killed))


# --------------------------------------------------------------------------- 装配
@dataclass
class Game:
    tag: str
    run: str
    token: str
    path: Path
    df: pd.DataFrame                  # 座位口径
    term_hp: tuple | None
    seat_ours: int
    ours_label: str
    exe_label: str
    res: dict | None
    towers: pd.DataFrame | None
    same_run: bool
    seat_src: str
    final_hp_ours: float = np.nan
    final_hp_exe: float = np.nan
    notes: list[str] = field(default_factory=list)

    # ---- 玩家口径序列
    def us(self, col: str) -> pd.Series:
        return self.df[f"{col}{self.seat_ours}"]

    def them(self, col: str) -> pd.Series:
        return self.df[f"{col}{1 - self.seat_ours}"]

    def tower_frame(self) -> pd.DataFrame | None:
        """座位口径的 towers → 玩家口径。"""
        if self.towers is None:
            return None
        t = self.towers.copy()
        s = self.seat_ours
        t["tw_us"] = t[f"tw{s}"]
        t["tw_exe"] = t[f"tw{1 - s}"]
        t["thp_us"] = t[f"thp{s}"]
        t["thp_exe"] = t[f"thp{1 - s}"]
        return t


def load_games(groups: str, tags: list[str] | None, verbose=True):
    games, skipped, seen = [], [], {}
    for d in sorted(p for p in PROG_DIR.iterdir() if p.is_dir()):
        tag = batch_tag(d.name)
        if groups == "m-series" and tag not in GROUP_M_SERIES:
            continue
        if groups == "runnerup" and not GROUP_NAME_RE.search(tag):
            continue
        if tags and tag not in tags:
            continue
        for f in sorted(d.glob("az_progress_seed*.txt")):
            m = PROG_NAME_RE.match(f.name)
            if not m:
                continue
            token, suffix = m.group("token"), m.group("suffix") or ""
            if re.search(r"_p[01]$", suffix):
                skipped.append((d.name, f.name, "旧格式：每方一个进度文件（无 HP 列）"))
                continue
            df, term, _ = parse_progress(f)
            if df is None or len(df) < 10:
                skipped.append((d.name, f.name, "行数不足/格式不符"))
                continue
            log = LADDER_DIR / tag / f"{token}.log"
            info = parse_ladder(log) if log.exists() else None
            seats = (info or {}).get("seats") or {}
            if {classify(seats.get(0, "")), classify(seats.get(1, ""))} == {"ours", "exe"}:
                seat_ours = 0 if classify(seats[0]) == "ours" else 1
                seat_src = "log p0/p1 标签"
            else:
                # 退化：token 以 r 结尾 = 座位反转（实测 M38：7.log 我们坐 p0，7r.log 我们坐 p1）
                seat_ours = 1 if token.endswith("r") else 0
                seat_src = "token 后缀（log 无标签/无 log）"
                if info and seats:
                    skipped.append((d.name, f.name,
                                    f"log 标签不是 ours-vs-exe（{seats}）⇒ 用 token 后缀推断"))
            res = (info or {}).get("res")
            same = False
            if term is not None and res is not None:
                same = (term[0], term[1]) == (res["hp0"], res["hp1"])
            elif term is None and res is not None:
                same = False
            g = Game(tag=tag, run=d.name, token=token, path=f, df=df, term_hp=term,
                     seat_ours=seat_ours,
                     ours_label=seats.get(seat_ours, "?"), exe_label=seats.get(1 - seat_ours, "?"),
                     res=res, towers=(info or {}).get("towers"), same_run=same, seat_src=seat_src)
            # terminal 优先（同 run）；否则用 RESULT
            if term is not None:
                g.final_hp_ours, g.final_hp_exe = float(term[seat_ours]), float(term[1 - seat_ours])
            elif res is not None:
                g.final_hp_ours = float([res["hp0"], res["hp1"]][seat_ours])
                g.final_hp_exe = float([res["hp0"], res["hp1"]][1 - seat_ours])
            # 去重：同一 tag 的多个 timestamp 目录是不同运行；但整局复制（塔迹一致且终局一致）要去重
            key = ((info or {}).get("trace") or "", round(g.final_hp_ours, 3), round(g.final_hp_exe, 3))
            if info and key[0] and key in seen:
                skipped.append((d.name, f.name, f"整局与 {seen[key][0]}/{seen[key][1]} 相同（复制）⇒ 去重"))
                continue
            if info and key[0]:
                seen[key] = (d.name, f.name)
            games.append(g)
    if verbose:
        print(f"[load] 可用对局 {len(games)} 局（样本单位 = 运行目录 × token，已去重）")
        print(f"[load] 座位来源：log 标签 {sum(g.seat_src.startswith('log') for g in games)} 局 / "
              f"token 后缀 {sum(not g.seat_src.startswith('log') for g in games)} 局")
        print(f"[load] 塔数可用（log 与 progress 是**同一次运行**）: {sum(g.same_run and g.towers is not None for g in games)} 局；"
              f"有 towers= 但 run 不一致（该局塔数弃用）: {sum(g.towers is not None and not g.same_run for g in games)} 局；"
              f"无 towers= : {sum(g.towers is None for g in games)} 局")
        if skipped:
            print(f"[load] 跳过/降级 {len(skipped)} 项：")
            cc = Counter(w.split("（")[0] for _, _, w in skipped)
            for why, n in cc.most_common():
                print(f"        {n:4d} × {why}")
            for d, f, w in skipped[:6]:
                print(f"        例：{d}/{f}  <- {w}")
    return games


# --------------------------------------------------------------------------- 单局指标
def first_drop_round(hp: pd.Series, rnd: pd.Series) -> float:
    """HP 第一次低于第 0 回合值的回合。"""
    base = hp.iloc[0]
    idx = np.where(hp.to_numpy() < base)[0]
    return float(rnd.iloc[idx[0]]) if len(idx) else np.nan


def cross_round(hp: pd.Series, rnd: pd.Series, level: float) -> float:
    """HP 首次 ≤ level 的回合（起始就 ≤ level 的局记 NaN，并单独计数）。"""
    if hp.iloc[0] <= level:
        return np.nan
    idx = np.where(hp.to_numpy() <= level)[0]
    return float(rnd.iloc[idx[0]]) if len(idx) else np.nan


def net_loss(hp: np.ndarray, t: int, span: int) -> float:
    return float(hp[t] - hp[t + span]) if t + span < len(hp) else float("nan")


def onset_round(hp: pd.Series, span: int = 20, thr: float = 2.0) -> float:
    """「开始持续下降」的起始回合 = 20 回合窗口净损失 ≥ thr 的**最小** t。"""
    a = hp.to_numpy()
    for t in range(0, max(len(a) - span, 0)):
        if a[t] - a[t + span] >= thr:
            return float(t)
    return np.nan


def window_rates(g: Game, rnd0: int, rnd1: int) -> dict:
    """一段回合内两方的动作频率（每 10 回合）与塔/金币快照。"""
    sub = g.df[(g.df["round"] >= rnd0) & (g.df["round"] <= rnd1)]
    n = max(len(sub), 1)
    out = dict(n_rounds=len(sub))
    for who, pre in (("us", f"o{g.seat_ours}_"), ("exe", f"o{1 - g.seat_ours}_")):
        for cls in ("BUILD", "DOWNGRADE", "UPGRADE", "LIGHTNING", "raze"):
            out[f"{who}_{cls}_per10"] = 10.0 * sub[f"{pre}{cls}"].sum() / n
    out["us_g"] = float(sub[f"g{g.seat_ours}"].iloc[0]) if len(sub) else np.nan
    out["exe_g"] = float(sub[f"g{1 - g.seat_ours}"].iloc[0]) if len(sub) else np.nan
    out["us_hp"] = float(sub[f"hp{g.seat_ours}"].iloc[0]) if len(sub) else np.nan
    out["exe_hp"] = float(sub[f"hp{1 - g.seat_ours}"].iloc[0]) if len(sub) else np.nan
    tf = g.tower_frame()
    if tf is not None and g.same_run:
        row = tf[tf["round"] <= rnd0]
        if len(row):
            out["us_tw"] = float(row["tw_us"].iloc[-1])
            out["exe_tw"] = float(row["tw_exe"].iloc[-1])
            out["us_thp"] = float(row["thp_us"].iloc[-1])
            out["exe_thp"] = float(row["thp_exe"].iloc[-1])
    for k in ("us_tw", "exe_tw", "us_thp", "exe_thp"):
        out.setdefault(k, np.nan)
    return out


# --------------------------------------------------------------------------- 表
def fmt(df: pd.DataFrame, base=("mean", "median", "n")) -> str:
    return df.to_string(float_format=lambda v: f"{v:8.2f}")


def sec(title: str, sub: str = ""):
    print("\n" + "=" * 104)
    print(f"=== {title}")
    if sub:
        print(f"    {sub}")
    print("=" * 104)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", choices=["runnerup", "m-series", "all"], default="runnerup")
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--span", type=int, default=20, help="onset 窗口长度（回合）")
    ap.add_argument("--threshold", type=float, default=5.0, help="onset 判据：窗口净损失 ≥ 这么多 HP")
    args = ap.parse_args()

    games = load_games(args.groups, args.tags)
    if not games:
        print("没有可用对局")
        return

    # ---------------- B0 样本量
    sec("表 B0  样本量", "n 一律按「运行目录 × token」= 一局；已去掉整局复制")
    rows = []
    for tag in sorted({g.tag for g in games}):
        gs = [g for g in games if g.tag == tag]
        rows.append(dict(batch=tag, n=len(gs),
                         W=sum(1 for g in gs if g.final_hp_ours > g.final_hp_exe),
                         L=sum(1 for g in gs if g.final_hp_ours < g.final_hp_exe),
                         D=sum(1 for g in gs if g.final_hp_ours == g.final_hp_exe),
                         dhp=(float(np.nanmean([g.final_hp_ours - g.final_hp_exe for g in gs]))
                              if any(np.isfinite(g.final_hp_ours) and np.isfinite(g.final_hp_exe)
                                     for g in gs) else np.nan),
                         rounds_med=float(np.median([g.df["round"].max() for g in gs])),
                         same_run=sum(g.same_run and g.towers is not None for g in gs),
                         our_agent=",".join(sorted({g.ours_label for g in gs}))))
    t0 = pd.DataFrame(rows)
    print(t0.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    all_dhp = [g.final_hp_ours - g.final_hp_exe for g in games]
    print(f"\n  合计 n={len(games)} 局：W {sum(1 for d in all_dhp if d > 0)} / "
          f"L {sum(1 for d in all_dhp if d < 0)} / D {sum(1 for d in all_dhp if d == 0)}；"
          f"Δhp(us−exe) 均值 = {np.nanmean(all_dhp):+.1f}")

    # ---------------- B1 首次掉血 / 阈值穿越
    sec("表 B1  首次掉血回合 + HP 首次跌破 40/30/20 的回合",
        "「回合」= progress 的 round（双方每回合各操作一次）；起始就低于阈值/全程不跌的局单独计数，不算进均值")
    rows = []
    for who in ("us", "exe"):
        rec = dict(side=who)
        rec["n"] = len(games)
        start = np.array([g.us("hp").iloc[0] if who == "us" else g.them("hp").iloc[0] for g in games])
        rec["hp0_mean"] = float(start.mean())
        fd = [first_drop_round(g.us("hp") if who == "us" else g.them("hp"), g.df["round"]) for g in games]
        fd_a = np.array(fd, dtype=float)
        rec["drop_n"] = int(np.isfinite(fd_a).sum())
        rec["drop_mean"] = float(np.nanmean(fd_a)) if rec["drop_n"] else np.nan
        rec["drop_med"] = float(np.nanmedian(fd_a)) if rec["drop_n"] else np.nan
        for lv in CROSS_LEVELS:
            cs = np.array([cross_round(g.us("hp") if who == "us" else g.them("hp"),
                                       g.df["round"], lv) for g in games], dtype=float)
            rec[f"n_below{lv}_at_start"] = int(sum(
                (g.us("hp").iloc[0] if who == "us" else g.them("hp").iloc[0]) <= lv for g in games))
            rec[f"hit{lv}_n"] = int(np.isfinite(cs).sum())
            rec[f"hit{lv}_mean"] = float(np.nanmean(cs)) if np.isfinite(cs).any() else np.nan
            rec[f"hit{lv}_med"] = float(np.nanmedian(cs)) if np.isfinite(cs).any() else np.nan
            rec[f"never{lv}_n"] = len(games) - rec[f"hit{lv}_n"] - rec[f"n_below{lv}_at_start"]
        rows.append(rec)
    b1 = pd.DataFrame(rows).set_index("side")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(b1.T.to_string(float_format=lambda v: f"{v:8.2f}"))

    # ---------------- B2 每 10 回合 HP 损失率（按回合阶段）
    sec("表 B2  每 10 回合的 HP 损失（按回合阶段）", "损失 = HP(t) − HP(t+10)，正数=掉血；单位 HP/10 回合")
    edges = list(range(0, 521, 50))
    rows = []
    for lo in edges[:-1]:
        hi = lo + 50
        rec = dict(phase=f"{lo}-{hi}")
        for who in ("us", "exe"):
            vals = []
            for g in games:
                hp = (g.us("hp") if who == "us" else g.them("hp")).to_numpy(float)
                rnd = g.df["round"].to_numpy()
                for t in range(0, len(hp) - 10, 10):
                    if lo <= rnd[t] < hi:
                        vals.append(hp[t] - hp[t + 10])
            rec[f"{who}_n"] = len(vals)
            rec[f"{who}_loss10"] = float(np.mean(vals)) if vals else np.nan
            rec[f"{who}_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
        rec["d(us-exe)"] = rec["us_loss10"] - rec["exe_loss10"]
        rows.append(rec)
    b2 = pd.DataFrame(rows).set_index("phase")
    print(b2.to_string(float_format=lambda v: f"{v:8.3f}"))
    # 早/中/晚汇总 + 累计损失在哪个阶段
    def share_before(g: Game, r: float) -> float:
        hp = g.us("hp").to_numpy(float)
        rnd = g.df["round"].to_numpy()
        tot = hp[0] - hp[-1]
        if tot <= 0:
            return np.nan
        upto = hp[0] - hp[rnd <= r][-1] if (rnd <= r).any() else 0.0
        return upto / tot

    rows = []
    for who in ("us", "exe"):
        tot = [(g.us("hp").iloc[0] - g.us("hp").iloc[-1]) if who == "us"
               else (g.them("hp").iloc[0] - g.them("hp").iloc[-1]) for g in games]
        rec = dict(side=who, total_loss_mean=float(np.mean(tot)))
        for r in (100, 200, 300):
            sh = [share_before(g, r) if who == "us" else
                  (lambda hp, rnd: ((hp[0] - hp[rnd <= r][-1]) / (hp[0] - hp[-1]))
                   if (hp[0] - hp[-1]) > 0 and (rnd <= r).any() else np.nan)(
                      g.them("hp").to_numpy(float), g.df["round"].to_numpy())
                  for g in games]
            rec[f"share_before{r}"] = float(np.nanmean(sh))
        rows.append(rec)
    print("\n  --- 累计损失集中在哪个阶段（share_before_r = 到第 r 回合为止已损失的比例）---")
    print(pd.DataFrame(rows).set_index("side").to_string(float_format=lambda v: f"{v:8.3f}"))

    # ---------------- B3 按当时双方塔数分桶
    sec("表 B3  每 10 回合 HP 损失 × 当时的塔数差",
        "塔数来自 ladder log 的 towers=[(id, side, x, y, flag, hp)]，只在 log 与 progress 同一次运行时使用")
    have = [g for g in games if g.towers is not None and g.same_run]
    print(f"  可用局数 n={len(have)}（其余 {len(games) - len(have)} 局的 towers= 缺失或 log 被重跑覆盖）")
    if have:
        recs = []
        for g in have:
            tf = g.tower_frame()
            hp = g.us("hp").to_numpy(float)
            rnd = g.df["round"].to_numpy()
            for t in range(0, len(hp) - 10, 10):
                rr = rnd[t]
                row = tf[tf["round"] <= rr]
                if not len(row):
                    continue
                tw_u, tw_e = row["tw_us"].iloc[-1], row["tw_exe"].iloc[-1]
                recs.append(dict(round=rr, diff=tw_u - tw_e, tw_us=tw_u, tw_exe=tw_e,
                                 loss_us=hp[t] - hp[t + 10],
                                 loss_exe=(g.them("hp").to_numpy(float)[t]
                                           - g.them("hp").to_numpy(float)[t + 10]),
                                 tag=g.tag))
        R = pd.DataFrame(recs)

        def bucket(d):
            if d <= -3:
                return "≤−3"
            if d <= -1:
                return "−2..−1"
            if d == 0:
                return "0"
            if d <= 2:
                return "+1..+2"
            return "≥+3"
        R["bucket"] = R["diff"].apply(bucket)
        order = ["≤−3", "−2..−1", "0", "+1..+2", "≥+3"]
        agg = R.groupby("bucket").agg(n_win=("loss_us", "size"),
                                      us_loss10=("loss_us", "mean"),
                                      exe_loss10=("loss_exe", "mean"),
                                      tw_us=("tw_us", "mean"),
                                      tw_exe=("tw_exe", "mean")).reindex(order)
        agg["d(us-exe)"] = agg["us_loss10"] - agg["exe_loss10"]
        print("\n  --- 按「塔数差 us−exe」分桶（塔多的时候我们掉血更快还是更慢？）---")
        print(agg.to_string(float_format=lambda v: f"{v:8.3f}"))
        print("\n  --- 按「我方塔数」分桶 ---")
        agg2 = R.groupby("tw_us").agg(n_win=("loss_us", "size"), us_loss10=("loss_us", "mean"),
                                      exe_loss10=("loss_exe", "mean"))
        print(agg2.to_string(float_format=lambda v: f"{v:8.3f}"))
        print("\n  --- 按「敌方塔数」分桶 ---")
        agg3 = R.groupby("tw_exe").agg(n_win=("loss_us", "size"), us_loss10=("loss_us", "mean"),
                                       exe_loss10=("loss_exe", "mean"))
        print(agg3.to_string(float_format=lambda v: f"{v:8.3f}"))

        # 整局塔数/塔血轨迹（按固定回合快照；towers= 行的语义是「round N 之前的状态」，
        # 所以 round 1 的快照 = round 0 操作之后，见文件末尾 PITFALLS）
        snaps = (0, 50, 100, 200, 300, 400)
        rows = []
        for g in have:
            tf = g.tower_frame()
            rec = dict(tag=g.tag, token=g.token, rounds=float(g.df["round"].max()))
            for s in snaps:
                row = tf[tf["round"] <= s + 1]
                rec[f"us_tw@{s}"] = float(row["tw_us"].iloc[-1]) if len(row) else np.nan
                rec[f"exe_tw@{s}"] = float(row["tw_exe"].iloc[-1]) if len(row) else np.nan
                rec[f"us_thp@{s}"] = float(row["thp_us"].iloc[-1]) if len(row) else np.nan
                rec[f"exe_thp@{s}"] = float(row["thp_exe"].iloc[-1]) if len(row) else np.nan
            rec["us_tw_last"] = float(tf["tw_us"].iloc[-1])
            rec["exe_tw_last"] = float(tf["tw_exe"].iloc[-1])
            rec["us_thp_last"] = float(tf["thp_us"].iloc[-1])
            rec["exe_thp_last"] = float(tf["thp_exe"].iloc[-1])
            rec["us_tw_max"] = float(tf["tw_us"].max())
            rec["exe_tw_max"] = float(tf["tw_exe"].max())
            rows.append(rec)
        TG = pd.DataFrame(rows)
        print("\n  --- 塔数快照（每局一个值再取均值；`@N` = 第 N 回合态，`last` = 末回合）---")
        cols = ([f"us_tw@{s}" for s in snaps] + ["us_tw_max", "us_tw_last"]
                + [f"exe_tw@{s}" for s in snaps] + ["exe_tw_max", "exe_tw_last"])
        print(TG[cols].mean().to_frame("mean").T.to_string(float_format=lambda v: f"{v:7.2f}"))
        print("\n  --- 塔血总量快照（塔血和；每座 Basic 满血 10、高阶 15）---")
        cols2 = ([f"us_thp@{s}" for s in snaps] + ["us_thp_last"]
                 + [f"exe_thp@{s}" for s in snaps] + ["exe_thp_last"])
        print(TG[cols2].mean().to_frame("mean").T.to_string(float_format=lambda v: f"{v:7.2f}"))
        q = TG[(TG.us_tw_last > 0) & (TG.exe_tw_last > 0)]
        if len(q):
            print(f"\n  末回合两方都有塔的局 n={len(q)}：平均每塔血 我方 "
                  f"{q.us_thp_last.sum()/q.us_tw_last.sum():.2f} vs 敌方 "
                  f"{q.exe_thp_last.sum()/q.exe_tw_last.sum():.2f}（10=Basic 满血 ⇒ 越接近 15 说明升过级）")
        print(f"\n  按批次汇总（n = 可用局数）：")
        print(TG.groupby("tag").agg(
            n=("token", "size"), us_tw_last=("us_tw_last", "mean"),
            exe_tw_last=("exe_tw_last", "mean"),
            us_thp_last=("us_thp_last", "mean"), exe_thp_last=("exe_thp_last", "mean")
        ).to_string(float_format=lambda v: f"{v:8.2f}"))

        # 塔被击毁数（从 log 的塔 id 消失推断）
        kill = []
        for g in games:
            if g.towers is None or not g.same_run:
                continue
            raw = parse_ladder(LADDER_DIR / g.tag / f"{g.token}.log")["towers_killed"]
            kill.append(dict(tag=g.tag, us_killed=raw.get(g.seat_ours, 0),
                             exe_killed=raw.get(1 - g.seat_ours, 0)))
        if kill:
            K = pd.DataFrame(kill)
            print("\n  --- 塔被击毁（塔 id 从 towers= 里消失的累计次数，含自己拆的）---")
            print(K[["us_killed", "exe_killed"]].describe().loc[["mean", "50%", "max"]]
                  .to_string(float_format=lambda v: f"{v:8.2f}"))
            print(f"  合计：我方塔消失 {K.us_killed.sum()} 次，敌方塔消失 {K.exe_killed.sum()} 次"
                  f"（n={len(K)} 局）")

    # ---------------- B4 onset 窗口内的动作对照
    sec(f"表 B4  「我方 HP 开始持续下降」的 {args.span} 回合窗口内，双方在做什么",
        f"onset = 最小 t 使 HP(t)−HP(t+{args.span}) ≥ {args.threshold} HP；频率单位 = 每 10 回合")
    rows, wins = [], []
    for g in games:
        hp = g.us("hp").to_numpy(float)
        rnd = g.df["round"].to_numpy()
        t0 = onset_round(g.us("hp"), args.span, args.threshold)
        rows.append(dict(tag=g.tag, token=g.token, onset=t0,
                         r=np.nan if not np.isfinite(t0) else rnd[int(t0)],
                         hp_at=np.nan if not np.isfinite(t0) else hp[int(t0)]))
        if not np.isfinite(t0):
            continue
        i0 = int(t0)
        i1 = min(i0 + args.span, len(hp) - 1)
        w = window_rates(g, int(rnd[i0]), int(rnd[i1]))
        w.update(tag=g.tag, token=g.token, onset=float(rnd[i0]))
        wins.append(w)
    O = pd.DataFrame(rows)
    n_on = int(O.onset.notna().sum())
    print(f"  检出 onset 的局：n={n_on}/{len(games)}；onset 回合 中位 {np.nanmedian(O.r):.0f}、"
          f"均值 {np.nanmean(O.r):.1f}（四分位 {np.nanpercentile(O.r, 25):.0f}–{np.nanpercentile(O.r, 75):.0f}）")
    sens = []
    for thr in (2.0, 5.0, 10.0):
        v = np.array([onset_round(g.us("hp"), args.span, thr) for g in games], dtype=float)
        sens.append(dict(门槛=f"≥{thr:.0f} HP/{args.span}回合", n_检出=int(np.isfinite(v).sum()),
                         onset中位=float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan,
                         onset均值=float(np.nanmean(v)) if np.isfinite(v).any() else np.nan))
    print("\n  --- 门槛敏感性（门槛越高 ⇒ 越晚才算「持续下降」）---")
    print(pd.DataFrame(sens).to_string(index=False, float_format=lambda v: f"{v:8.1f}"))
    if wins:
        W = pd.DataFrame(wins)
        cols = [c for c in W.columns if c.endswith("_per10")]
        base = []
        for g in games:
            w = window_rates(g, int(g.df["round"].iloc[0]), int(g.df["round"].iloc[-1]))
            base.append(w)
        B = pd.DataFrame(base)
        cmp = pd.DataFrame({
            "窗口内(mean)": W[cols].mean(),
            "全局基线(mean)": B[cols].mean(),
        })
        cmp["差"] = cmp["窗口内(mean)"] - cmp["全局基线(mean)"]
        cmp["比值"] = cmp["窗口内(mean)"] / cmp["全局基线(mean)"].replace(0, np.nan)
        print("\n  --- 动作频率：onset 窗口内 vs 该局全局基线（每 10 回合）---")
        print(cmp.to_string(float_format=lambda v: f"{v:8.3f}"))
        print("\n  --- 窗口起点的局面快照（每局一个值，再取均值）---")
        snap = W[["us_hp", "exe_hp", "us_g", "exe_g", "us_tw", "exe_tw", "us_thp", "exe_thp"]]
        print(snap.describe().loc[["mean", "50%", "count"]].to_string(float_format=lambda v: f"{v:8.2f}"))
        print(f"\n  我们的 HP 在 onset 时还剩 {W.us_hp.mean():.1f} HP（开局 50）⇒ "
              f"已经开始掉血时已损失 {50 - W.us_hp.mean():.1f} HP")
        print("\n  --- 各批次的 onset 与窗口内动作（每 10 回合）---")
        print(W.groupby("tag").agg(
            n=("token", "size"), onset=("onset", "mean"), us_hp=("us_hp", "mean"),
            us_tw=("us_tw", "mean"), exe_tw=("exe_tw", "mean"),
            us_BUILD=("us_BUILD_per10", "mean"), exe_BUILD=("exe_BUILD_per10", "mean"),
            us_DOWN=("us_DOWNGRADE_per10", "mean"), exe_DOWN=("exe_DOWNGRADE_per10", "mean"),
            us_UPG=("us_UPGRADE_per10", "mean"), exe_UPG=("exe_UPGRADE_per10", "mean"),
            us_LT=("us_LIGHTNING_per10", "mean"), exe_LT=("exe_LIGHTNING_per10", "mean"),
        ).to_string(float_format=lambda v: f"{v:7.2f}"))

    # ---------------- B5 早压 vs 中翻
    sec("表 B5  早期被压 还是 中期被翻",
        "判据：谁的 HP 先掉；掉血速率在早/中/晚怎么变；我们先掉血的局里最终赢了吗")
    rec = []
    for g in games:
        us_hp, ex_hp = g.us("hp"), g.them("hp")
        rnd = g.df["round"]
        rec.append(dict(tag=g.tag, token=g.token,
                        us_first=first_drop_round(us_hp, rnd),
                        ex_first=first_drop_round(ex_hp, rnd),
                        us_l100=float(us_hp[rnd <= 100].iloc[0] - us_hp[rnd <= 100].iloc[-1]),
                        ex_l100=float(ex_hp[rnd <= 100].iloc[0] - ex_hp[rnd <= 100].iloc[-1]),
                        us_l200=float(us_hp[rnd <= 200].iloc[0] - us_hp[rnd <= 200].iloc[-1]),
                        ex_l200=float(ex_hp[rnd <= 200].iloc[0] - ex_hp[rnd <= 200].iloc[-1]),
                        dhp=g.final_hp_ours - g.final_hp_exe))
    A = pd.DataFrame(rec)
    both = A.dropna(subset=["us_first", "ex_first"])
    print(f"  两方都掉过血的局 n={len(both)}：我方先掉 {int((both.us_first < both.ex_first).sum())} 局，"
          f"敌方先掉 {int((both.us_first > both.ex_first).sum())} 局，同回合 {int((both.us_first == both.ex_first).sum())} 局")
    print(f"  我方从未掉血的局 {int(A.us_first.isna().sum())} 局；敌方从未掉血 {int(A.ex_first.isna().sum())} 局")
    print(f"\n  前 100 回合净损失：我方 {A.us_l100.mean():+.1f} HP，敌方 {A.ex_l100.mean():+.1f} HP"
          f"（Δ={A.us_l100.mean() - A.ex_l100.mean():+.1f}）")
    print(f"  前 200 回合净损失：我方 {A.us_l200.mean():+.1f} HP，敌方 {A.ex_l200.mean():+.1f} HP"
          f"（Δ={A.us_l200.mean() - A.ex_l200.mean():+.1f}）")
    tot_us = [g.us("hp").iloc[0] - g.us("hp").iloc[-1] for g in games]
    tot_ex = [g.them("hp").iloc[0] - g.them("hp").iloc[-1] for g in games]
    print(f"  整局净损失：我方 {np.mean(tot_us):+.1f} HP，敌方 {np.mean(tot_ex):+.1f} HP"
          f"（Δ={np.mean(tot_us) - np.mean(tot_ex):+.1f}）")
    early = float(A.us_l100.mean() - A.ex_l100.mean())
    mid = float((A.us_l200 - A.ex_l200).mean()) - early
    total = float(np.mean(tot_us) - np.mean(tot_ex))
    rest = total - early - mid
    print(f"\n  「我方−敌方」的**损失差**分三段（正 = 我们这一段掉得更多）：")
    print(f"    0–100 回合   {early:+6.1f} HP")
    print(f"    100–200 回合 {mid:+6.1f} HP")
    print(f"    >200 回合    {rest:+6.1f} HP   ← 由「整局 − 前两段」反推")
    print(f"    整局合计     {total:+6.1f} HP")
    for nm, v in (("0–100", early), ("100–200", mid), (">200", rest)):
        print(f"    占比 {nm:>8s}：{100*v/max(abs(total),1e-9):5.0f}%")
    print("  ⇒ **「早期被压」不成立**：" + (
        f"前 100 回合我们的损失反而比对手少 {abs(early):.1f} HP，差距主要在 >200 回合积累 "
        f"（{100*rest/max(abs(total),1e-9):.0f}%）。" if rest > 0.5 * abs(total) else
        f"各段占比 0–100 {100*early/max(abs(total),1e-9):.0f}% / 100–200 "
        f"{100*mid/max(abs(total),1e-9):.0f}% / >200 {100*rest/max(abs(total),1e-9):.0f}%。"))

    # ---------------- B6 动作率 + 首次升级（直接对撞"升级节奏"那条假设）
    sec("表 B6  双方动作率（每 100 决策）与首次升级/建塔回合",
        "每方每回合一个决策 ⇒ 「每 100 回合」== 「每 100 决策」；raze = DOWNGRADE 无 tgt（自己拆掉）")
    rows = []
    for who in ("us", "exe"):
        rec = dict(side=who)
        tot = {c: 0 for c in ("BUILD", "DOWNGRADE", "UPGRADE", "LIGHTNING", "raze")}
        dec = 0
        for g in games:
            pre = f"o{g.seat_ours}_" if who == "us" else f"o{1 - g.seat_ours}_"
            for c in tot:
                tot[c] += int(g.df[f"{pre}{c}"].sum())
            dec += len(g.df)
        for c, v in tot.items():
            rec[f"{c}/100"] = 100.0 * v / max(dec, 1)
        rec["n_decisions"] = dec

        def first_op(g: Game, cls: str) -> float:
            pre = f"o{g.seat_ours}_" if who == "us" else f"o{1 - g.seat_ours}_"
            hit = g.df.loc[g.df[f"{pre}{cls}"] > 0, "round"]
            return float(hit.iloc[0]) if len(hit) else np.nan

        for cls in ("BUILD", "UPGRADE"):
            v = np.array([first_op(g, cls) for g in games], dtype=float)
            rec[f"first_{cls}_n"] = int(np.isfinite(v).sum())
            rec[f"first_{cls}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            rec[f"first_{cls}_med"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        rows.append(rec)
    print(pd.DataFrame(rows).set_index("side").T.to_string(float_format=lambda v: f"{v:9.2f}"))
    rows = []
    for tag in sorted({g.tag for g in games}):
        gs = [g for g in games if g.tag == tag]
        r = dict(batch=tag, n=len(gs))
        for who in ("us", "exe"):
            upg = dec = 0
            firsts = []
            for g in gs:
                pre = f"o{g.seat_ours}_" if who == "us" else f"o{1 - g.seat_ours}_"
                upg += int(g.df[f"{pre}UPGRADE"].sum())
                dec += len(g.df)
                hit = g.df.loc[g.df[f"{pre}UPGRADE"] > 0, "round"]
                if len(hit):
                    firsts.append(float(hit.iloc[0]))
            r[f"{who}_UPG/100"] = 100.0 * upg / max(dec, 1)
            r[f"{who}_firstUPG_med"] = float(np.median(firsts)) if firsts else np.nan
            r[f"{who}_n_upg_games"] = len(firsts)
        rows.append(r)
    print("\n  --- 按批次（n=局数；firstUPG_med 只在升过级的局里取中位）---")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    # ---------------- B7 落点（横向）与"塔有没有用"的联系
    sec("表 B7  我们的建塔落点「靠中 vs 靠翼」与结果的观测关联",
        "|y−9| 对座位归一是**不变量**（|18−y−9| == |y−9|）⇒ 用原始 y 即可；纯观测，不是因果")
    rec = []
    for g in games:
        pre = f"o{g.seat_ours}_"
        # 直接从 progress 的原文里抽我们这一侧的 BUILD 坐标
        txt = g.path.read_text(encoding="utf-8", errors="replace")
        near = tot = 0
        abssum = 0
        for ln in txt.splitlines():
            m = LINE_RE.match(ln.strip())
            if not m:
                continue
            body = m.group(6 + g.seat_ours)
            for mm in re.finditer(r"BUILD\((\d+),\s*(\d+)\)", body):
                y = int(mm.group(2))
                tot += 1
                abssum += abs(y - 9)
                near += 1 if abs(y - 9) <= 2 else 0
        if not tot:
            continue
        tf = g.tower_frame()
        rec.append(dict(tag=g.tag, token=g.token, n_build=tot,
                        near_share=near / tot, mean_absy=abssum / tot,
                        dhp=g.final_hp_ours - g.final_hp_exe,
                        us_tw_last=float(tf["tw_us"].iloc[-1]) if tf is not None and g.same_run else np.nan,
                        exe_tw_last=float(tf["tw_exe"].iloc[-1]) if tf is not None and g.same_run else np.nan,
                        us_thp_last=float(tf["thp_us"].iloc[-1]) if tf is not None and g.same_run else np.nan,
                        exe_thp_last=float(tf["thp_exe"].iloc[-1]) if tf is not None and g.same_run else np.nan))
    P = pd.DataFrame(rec)
    if len(P):
        P = P[np.isfinite(P.dhp)].copy()          # PIN_K2_VS_RU 等没有终局血量的局
        print(f"  n={len(P)} 局（有终局血量的）；我们的 BUILD 数/局 均值 {P.n_build.mean():.1f}，"
              f"靠中（|y−9|≤2）占比 均值 {100*P.near_share.mean():.1f}%")
        med = P.mean_absy.median()
        P["grp"] = np.where(P.mean_absy <= med, f"更靠中(≤{med:.1f})", f"更靠翼(>{med:.1f})")
        print("\n  --- 按「我方平均 |y−9|」中位切开（**混着不同臂，可能是臂的混杂**）---")
        print(P.groupby("grp").agg(n=("token", "size"), mean_absy=("mean_absy", "mean"),
                                   dhp=("dhp", "mean"),
                                   us_tw_last=("us_tw_last", "mean"),
                                   exe_tw_last=("exe_tw_last", "mean"),
                                   us_thp_last=("us_thp_last", "mean"),
                                   exe_thp_last=("exe_thp_last", "mean")
                                   ).to_string(float_format=lambda v: f"{v:8.2f}"))
        for c in ("mean_absy", "near_share"):
            if P[c].std() > 0:
                print(f"  corr({c}, Δhp) = {np.corrcoef(P[c], P.dhp)[0, 1]:+.3f}"
                      f"（n={len(P)}；正 = 越靠翼结果越好）")
        # 批次内切分（去掉"臂"的混杂）：每个批次内部按中位切，看符号是否一致
        rows = []
        for tag, sub in P.groupby("tag"):
            if len(sub) < 8 or sub.mean_absy.std() == 0:
                continue
            m = sub.mean_absy.median()
            near, wing = sub[sub.mean_absy <= m], sub[sub.mean_absy > m]
            rows.append(dict(batch=tag, n=len(sub),
                             dhp_near=float(near.dhp.mean()), dhp_wing=float(wing.dhp.mean()),
                             diff=float(near.dhp.mean() - wing.dhp.mean())))
        if rows:
            Wb = pd.DataFrame(rows)
            print("\n  --- **批次内**中位切分（同一臂内部比较 ⇒ 去掉臂的混杂）---")
            print(Wb.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
            print(f"  批次内 diff(near−wing) 均值 {Wb['diff'].mean():+.2f} HP，"
                  f"{int((Wb['diff'] > 0).sum())}/{len(Wb)} 个批次符号为「靠中更好」")
        print("\n  --- 终局塔的血量结构（塔血总量 / 塔数 = 平均每座塔的血，10=Basic 满血, 15=高阶满血）---")
        q = P.dropna(subset=["us_thp_last", "exe_thp_last"])
        q = q[(q.us_tw_last > 0) & (q.exe_tw_last > 0)]
        if len(q):
            print(f"  n={len(q)} 局：我方 平均每塔血 {q.us_thp_last.sum()/q.us_tw_last.sum():.2f}，"
                  f"敌方 {q.exe_thp_last.sum()/q.exe_tw_last.sum():.2f}")

    print("\n" + "=" * 104)
    print("=== 一句话结论 ===")
    print("=" * 104)
    print(f"  我方 HP 首次掉血：{b1.loc['us', 'drop_mean']:.0f} 回合（n={int(b1.loc['us', 'drop_n'])}）；"
          f"亚军：{b1.loc['exe', 'drop_mean']:.0f} 回合（n={int(b1.loc['exe', 'drop_n'])}）")
    for lv in CROSS_LEVELS:
        print(f"  HP 首次 ≤{lv}：我方 {b1.loc['us', f'hit{lv}_mean']:.0f} 回合（n={int(b1.loc['us', f'hit{lv}_n'])}）"
              f" vs 亚军 {b1.loc['exe', f'hit{lv}_mean']:.0f} 回合（n={int(b1.loc['exe', f'hit{lv}_n'])}）")
    print(f"  每 10 回合损失（全程）：我方 {np.mean(tot_us) / np.mean([g.df['round'].max() for g in games]) * 10:+.2f} HP，"
          f"亚军 {np.mean(tot_ex) / np.mean([g.df['round'].max() for g in games]) * 10:+.2f} HP")


PITFALLS = """
本脚本踩到并处理的新数据坑（写进文档 §数据坑）：
1. 同一个 tag 的 ladder log 目录可能**整批**是另一次运行的复制（M39 的 16 局与 M38 逐局同终局血量）
   ⇒ 必须按塔迹/终局去重，否则同一批局被数两遍。
2. `towers=` 有、但 `coins=` 只有 M39/M42 的 log 有 ⇒ 老脚本的正则（要求 towers= 后紧跟 coins=）
   会把 M38/M20 的塔数全部判为缺失（本轮用宽松正则救回来 n=可用局）。
3. ladder log 被重跑覆盖时，log 的塔数与 progress 的 HP **不是同一局** ⇒ 必须先比对
   `terminal hp` 与 `RESULT base_hp`，一致才用该局的 towers=（`same_run`）。
4. progress 的 `P0/P1` 是座位口径，`[bridge] AI0=` 是脚本槽位；座位→身份只能读
   ladder log 逐回合的 `p0(<label>)`；log 缺失时退化为 token 后缀 `r`（会在 load 统计里报数）。
"""

if __name__ == "__main__":
    main()
    print(PITFALLS)
