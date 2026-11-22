"""诊断 A：金币的"真实边际价值"（纯离线，只读日志，不跑对局）。

问题：中期多 100 金币，究竟能换来多少**终局血差**？
PPO 值网历史给出的答案是 0.78 HP / 100 币。若这里测出的系数远大于 0.78
⇒ 值网系统性低估金币 ⇒ 训练目标（值网回归目标）是根因之一。

数据
----
1) 逐回合进度（血量/金币的真源）：
   training_history/progress/<TAG>_<timestamp>/az_progress_seed<TOKEN>[_<TAG>].txt
       round=12 HP0=48 HP1=49 G0=3 G1=88 P0=[BUILD(4,5), DOWNGRADE(id=3)] P1=[...]
       terminal winner=0 hp=[15, 0] rounds=488
2) 对局结果 + 塔数（ladder log）：
   match_results/ladder_logs/<TAG>/<TOKEN>.log
       RESULT ... winner_side=p0 ... base_hp=15,0 coins=14,96 ...
       [round N] towers=[(id, side, x, y, flag, hp), ...] coins=[c0, c1]
       [round N] p0(<agent>) 原文='...' -> [Operation(op_type=<OperationType.X>, ...)]

回归设定
--------
 (a) dhp_T ~ dcoin_t                      ⇒ 金币领先的约化型预测力
 (b) dhp_T ~ dcoin_t + dhp_t + round_t    ⇒ 控制当期血差与回合后的边际系数
 (c) (b) + dtower_t                       ⇒ 再控制当期塔数差（塔数从 ladder log 逐回合数）
系数统一换成 **HP / 100 币**。

统计口径（重要）
----------------
* 主结果 = **每局随机抽 1 个检查点**（t ∈ {50,100,150,200,250,300} 中该局存在者），
  样本近似独立，用 HC1 稳健标准误。
* 稳健性 = 每局取全部检查点（同一局多个观测不独立），用**按局聚类**稳健标准误（CR1）。

⚠ 数据坑（都在脚本里处理了）
* progress 的 HP0/G0/P0 是**座位**（P0/P1）口径，不是"我方/对手"口径；变量一律在座位系里算。
* ladder log 头部的 `[bridge] AI0=` 是**脚本槽位**，不是游戏座位（座位反转时 AI0 反而坐 P1）。
  真正座位看逐回合的 `p0(<agent>)` 标记。
* 同一个 tag 可能有多个 timestamp 目录（重启/重跑），token 编号会复用，但它们是**不同对局**：
  样本单位取 (运行目录, token)，不跨目录去重。
* 终局血量优先取 ladder log 的 RESULT base_hp，缺失时退回 progress 的 terminal 行，
  两者不一致的局会被打印出来。

用法
----
  python code/test_match/_diag_coin_value.py --inventory        # 有哪些批次可用
  python code/test_match/_diag_coin_value.py                    # 主结果
  python code/test_match/_diag_coin_value.py --tags M38 M42     # 只看某些批次
  python code/test_match/_diag_coin_value.py --min-games 4
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROG_DIR = ROOT / "training_history" / "progress"
LADDER_DIR = ROOT / "match_results" / "ladder_logs"

# 检查点网格（回合）。PPO 的典型局长约 300-520 回合。
CHECKPOINT_GRID = (50, 100, 150, 200, 250, 300)
RNG_SEED = 20261122
MIN_GAMES_MAIN = 8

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
TOWERS_RE = re.compile(r"\[round (\d+)\] towers=\[(.*?)\] coins=\[(-?\d+), (-?\d+)\]")
ANTS_RE = re.compile(r"\[round (\d+)\] ants=\[(.*?)\]")
SEATNAME_RE = re.compile(r"\] p([01])\(([A-Za-z0-9_.\-]+)\)")


# --------------------------------------------------------------------------- 解析
@dataclass
class Game:
    tag: str                      # 去掉 _YYYYMMDD_HHMMSS 的臂名/批次名
    run: str                      # 完整运行目录名
    token: str                    # progress token（以 r 结尾 = 座位反转）
    path: Path
    rows: pd.DataFrame
    final_hp0: float
    final_hp1: float
    final_src: str
    term_hp: tuple | None = None
    p0_name: str | None = None
    p1_name: str | None = None
    towers: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


def batch_tag(dirname: str) -> str:
    m = TS_RE.match(dirname)
    return m.group("tag") if m else dirname


def parse_progress(path: Path):
    rows, term, unparsed = [], None, 0
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("terminal"):
            m = TERM_RE.match(s)
            if m:
                term = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
            else:
                unparsed += 1
            continue
        m = LINE_RE.match(s)
        if not m:
            unparsed += 1
            continue
        rows.append(dict(round=int(m.group(1)), hp0=int(m.group(2)), hp1=int(m.group(3)),
                         g0=int(m.group(4)), g1=int(m.group(5)),
                         ops0=m.group(6), ops1=m.group(7)))
    if not rows:
        return None, term, unparsed
    df = pd.DataFrame(rows).sort_values("round").drop_duplicates("round", keep="last")
    return df.reset_index(drop=True), term, unparsed


def parse_ladder_log(path: Path):
    """→ (RESULT dict | None, towers DataFrame | None, {seat: agent})"""
    txt = path.read_text(encoding="utf-8", errors="replace")
    res = None
    for m in RESULT_RE.finditer(txt):
        res = dict(seed=int(m.group(1)), p0=m.group(2), p1=m.group(3), winner=m.group(4),
                   winner_side=m.group(5), rounds=int(m.group(8)),
                   terminal=m.group(9).lower() == "true",
                   hp0=int(m.group(10)), hp1=int(m.group(11)),
                   c0=int(m.group(12)), c1=int(m.group(13)))
    trows = []
    per_round: dict[int, dict] = {}
    for ln in txt.splitlines():
        m = TOWERS_RE.search(ln)
        if m:
            body = m.group(2).strip()
            tw0 = tw1 = 0
            if body:
                for tup in re.findall(r"\(([^)]*)\)", body):
                    parts = [p.strip() for p in tup.split(",")]
                    if len(parts) >= 2 and parts[1] in ("0", "1"):
                        if parts[1] == "0":
                            tw0 += 1
                        else:
                            tw1 += 1
            per_round.setdefault(int(m.group(1)), {}).update(tw0=tw0, tw1=tw1)
            continue
        m = ANTS_RE.search(ln)
        if m:
            body = m.group(2).strip()
            an0 = an1 = 0
            if body:
                for tup in re.findall(r"\(([^)]*)\)", body):
                    parts = [p.strip() for p in tup.split(",")]
                    if len(parts) >= 2 and parts[1] in ("0", "1"):
                        if parts[1] == "0":
                            an0 += 1
                        else:
                            an1 += 1
            per_round.setdefault(int(m.group(1)), {}).update(an0=an0, an1=an1)
    for rnd, d in per_round.items():
        trows.append(dict(round=rnd, tw0=d.get("tw0", np.nan), tw1=d.get("tw1", np.nan),
                          ant0=d.get("an0", np.nan), ant1=d.get("an1", np.nan)))
    tdf = None
    if trows:
        tdf = pd.DataFrame(trows).sort_values("round").drop_duplicates("round", keep="last")
        tdf = tdf.reset_index(drop=True)
    seats = {}
    for m in SEATNAME_RE.finditer(txt):
        seats.setdefault("p" + m.group(1), m.group(2))
    return res, tdf, seats


def load_games(verbose: bool = True):
    games, unparsable, conflicts, no_log, legacy = [], [], [], 0, []
    for d in sorted(PROG_DIR.iterdir()):
        if not d.is_dir():
            continue
        tag = batch_tag(d.name)
        for f in sorted(d.glob("az_progress_seed*.txt")):
            m = PROG_NAME_RE.match(f.name)
            if not m:
                continue
            token = m.group("token")
            suffix = m.group("suffix") or ""
            if re.search(r"_p[01]$", suffix):
                legacy.append((d.name, f.name, "旧格式：每方一个进度文件（非座位合并流）"))
                continue
            df, term, _ = parse_progress(f)
            if df is None or len(df) < 2:
                unparsable.append((d.name, f.name, "行数不足/格式不符"))
                continue
            log = LADDER_DIR / tag / f"{token}.log"
            res = seats = tdf = None
            if log.exists():
                res, tdf, seats = parse_ladder_log(log)
            else:
                no_log += 1
            # 终局血量优先取**同一次运行**写的 progress terminal 行；ladder log 是按 tag
            # 存单份的，同 tag 多次重跑时会被最新一次覆盖 (mtime 可能晚于本 progress 文件)。
            if term is not None:
                fh0, fh1, src = float(term[0]), float(term[1]), "terminal"
            elif res is not None:
                fh0, fh1, src = float(res["hp0"]), float(res["hp1"]), "result"
            else:
                unparsable.append((d.name, f.name, "既无 terminal 行也无 RESULT"))
                continue
            g = Game(tag=tag, run=d.name, token=token, path=f, rows=df,
                     final_hp0=fh0, final_hp1=fh1, final_src=src,
                     term_hp=(term[0], term[1]) if term else None,
                     p0_name=(seats or {}).get("p0") or (res or {}).get("p0"),
                     p1_name=(seats or {}).get("p1") or (res or {}).get("p1"),
                     towers=tdf)
            if term is not None and res is not None and (term[0], term[1]) != (res["hp0"], res["hp1"]):
                conflicts.append(f"{d.name}/{token}: progress terminal hp={term[0]},{term[1]} "
                                 f"vs log base_hp={res['hp0']},{res['hp1']}")
            games.append(g)
    if verbose:
        print(f"[load] 可用对局 {len(games)} 局（样本单位 = 运行目录 × token）")
        print(f"[load] 终局血量来源：progress terminal（同 run）={sum(g.final_src == 'terminal' for g in games)}"
              f" / ladder log RESULT={sum(g.final_src == 'result' for g in games)}"
              f" / 无 ladder log 的进度文件={no_log}")
        if conflicts:
            print(f"[load] 注：progress terminal 行与 ladder log base_hp 不一致 {len(conflicts)} 局"
                  f"（同 tag 多次重跑时 ladder log 只留最后一次，已优先用同 run 的 terminal）:")
            for c in conflicts[:8]:
                print("        " + c)
        if legacy:
            print(f"[load] 跳过 {len(legacy)} 个旧格式进度文件（每方一个文件，非座位合并流），例：")
            for d, fn, why in legacy[:5]:
                print(f"        {d}/{fn}  <- {why}")
        if unparsable:
            print(f"[load] 跳过 {len(unparsable)} 个进度文件，原因：")
            for d, fn, why in unparsable[:15]:
                print(f"        {d}/{fn}  <- {why}")
            if len(unparsable) > 15:
                print(f"        ...（共 {len(unparsable)} 个）")
    return games


# --------------------------------------------------------------------------- 回归
def ols(y: np.ndarray, X: np.ndarray, cluster: np.ndarray | None = None):
    """OLS + HC1；给 cluster 时另算按簇稳健协方差（CR1）。"""
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    k = Xd.shape[1]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = XtX_inv @ (Xd.T @ y)
    resid = y - Xd @ beta
    V_hc = XtX_inv @ ((Xd * resid[:, None] ** 2).T @ Xd) @ XtX_inv * (n / max(n - k, 1))
    V_cl = None
    if cluster is not None:
        G = len(pd.unique(cluster))
        meat = np.zeros((k, k))
        for c in pd.unique(cluster):
            idx = np.where(cluster == c)[0]
            sc = (Xd[idx] * resid[idx, None]).sum(axis=0)
            meat += np.outer(sc, sc)
        V_cl = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    ss = float(((y - y.mean()) ** 2).sum())
    return dict(beta=beta, se_hc=np.sqrt(np.diag(V_hc)),
                se_cl=np.sqrt(np.diag(V_cl)) if V_cl is not None else None,
                n=n, k=k, r2=(1 - resid.dot(resid) / ss) if ss > 0 else float("nan"))


def spec_rows(df: pd.DataFrame, label: str, cluster: bool) -> list[dict]:
    """三种设定 → 统一成 HP/100 币 的系数行。"""
    d = df.dropna(subset=["dhp_T", "dcoin_t"]).copy()
    if len(d) < 8:
        return []
    y = d.dhp_T.to_numpy(float)
    cl = d.game_id.to_numpy() if cluster else None
    out = []

    def add(name, X):
        r = ols(y, X, cl)
        se = r["se_cl"] if cluster else r["se_hc"]
        out.append(dict(batch=label, spec=name, coef100=float(r["beta"][1] * 100),
                        se100=float(se[1] * 100), n=r["n"], r2=r["r2"]))

    add("(a) dcoin only", d[["dcoin_t"]].to_numpy(float))
    add("(b) +dhp_t +round", d[["dcoin_t", "dhp_t", "round_t"]].to_numpy(float))
    dc = d.dropna(subset=["dtower_t"])
    if len(dc) >= 8:
        r = ols(dc.dhp_T.to_numpy(float),
                dc[["dcoin_t", "dhp_t", "round_t", "dtower_t"]].to_numpy(float),
                dc.game_id.to_numpy() if cluster else None)
        se = r["se_cl"] if cluster else r["se_hc"]
        out.append(dict(batch=label, spec="(c) +dtower", coef100=float(r["beta"][1] * 100),
                        se100=float(se[1] * 100), n=r["n"], r2=r["r2"]))
    da = d.dropna(subset=["dant_t"])
    if len(da) >= 8:
        cols = ["dcoin_t", "dhp_t", "round_t", "dant_t"]
        if da.dtower_t.notna().all():
            cols.append("dtower_t")
        r = ols(da.dhp_T.to_numpy(float), da[cols].to_numpy(float),
                da.game_id.to_numpy() if cluster else None)
        se = r["se_cl"] if cluster else r["se_hc"]
        out.append(dict(batch=label, spec="(d) +dant(+dtower)", coef100=float(r["beta"][1] * 100),
                        se100=float(se[1] * 100), n=r["n"], r2=r["r2"]))
    return out


# --------------------------------------------------------------------------- 面板
def build_panel(games: list[Game]) -> pd.DataFrame:
    out = []
    for gi, g in enumerate(games):
        df = g.rows
        last = int(df["round"].max())
        tw = {}
        if g.towers is not None and len(g.towers):
            for r, a, b, c, e in zip(g.towers["round"], g.towers["tw0"], g.towers["tw1"],
                                     g.towers["ant0"], g.towers["ant1"]):
                tw[int(r)] = (a, b, c, e)
        for t in CHECKPOINT_GRID:
            if t > last or t < 1:
                continue
            row = df.loc[df["round"] == t]
            if row.empty:
                sub = df[df["round"] <= t]
                if sub.empty:
                    continue
                row = sub.iloc[[-1]]
            r = row.iloc[0]
            v = tw.get(t, (np.nan,) * 4)
            dtower = float(v[0] - v[1]) if not np.isnan(v[0]) else float("nan")
            dant = float(v[2] - v[3]) if not np.isnan(v[2]) else float("nan")
            out.append(dict(game_id=gi, tag=g.tag, run=g.run, token=g.token,
                            round_t=int(t), round_last=last,
                            dhp_t=float(r.hp0 - r.hp1), dcoin_t=float(r.g0 - r.g1),
                            dtower_t=dtower, dant_t=dant,
                            hp0_t=float(r.hp0), hp1_t=float(r.hp1),
                            g0_t=float(r.g0), g1_t=float(r.g1),
                            dhp_T=g.final_hp0 - g.final_hp1,
                            p0_name=g.p0_name, p1_name=g.p1_name,
                            final_src=g.final_src))
    return pd.DataFrame(out)


def one_per_game(panel: pd.DataFrame, seed: int = RNG_SEED) -> pd.DataFrame:
    """每局只随机抽一个检查点（主结果，样本近似独立）。与 game_id 绑定，可复现。"""
    rng = np.random.default_rng(seed)
    picks = []
    for _, grp in panel.groupby("game_id", sort=True):
        grp = grp.sort_values("round_t")
        picks.append(grp.iloc[int(rng.integers(0, len(grp)))])
    return pd.DataFrame(picks).reset_index(drop=True)


def _fmt_tbl(res: pd.DataFrame, order: list[str]):
    piv = res.pivot_table(index="batch", columns="spec", values="coef100", aggfunc="first")
    pis = res.pivot_table(index="batch", columns="spec", values="se100", aggfunc="first")
    pin = res.pivot_table(index="batch", columns="spec", values="n", aggfunc="first")
    order = [t for t in order if t in piv.index]
    order += [t for t in piv.index if t not in order]
    tbl = pd.DataFrame({
        "n": pin["(b) +dhp_t +round"].astype(int),
        "(a) HP/100 coin": piv["(a) dcoin only"],
        "(b) HP/100 coin": piv["(b) +dhp_t +round"],
        "(b) se": pis["(b) +dhp_t +round"],
        "(c) HP/100 coin": piv.get("(c) +dtower"),
        "(c) n": pin.get("(c) +dtower"),
        "(d) HP/100 coin": piv.get("(d) +dant(+dtower)"),
        "(d) n": pin.get("(d) +dant(+dtower)"),
    }).loc[order]
    tbl["t(b)"] = tbl["(b) HP/100 coin"] / tbl["(b) se"]
    return tbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--min-games", type=int, default=MIN_GAMES_MAIN)
    ap.add_argument("--tags", nargs="*", default=None, help="只看这些批次（substring 匹配）")
    ap.add_argument("--dump-xlsx", default=None)
    ap.add_argument("--only-pooled", action="store_true", help="不打印逐批次表，只留 POOLED 行")
    args = ap.parse_args()

    games = load_games()
    if not games:
        print("没有可用对局")
        return
    panel = build_panel(games)
    per_tag = panel.groupby("tag").game_id.nunique().sort_values(ascending=False)

    if args.inventory:
        rows = []
        for tag in per_tag.index:
            sub = panel[panel.tag == tag]
            rows.append(dict(tag=tag, games=int(per_tag[tag]), runs=sub.run.nunique(),
                             towers=bool(sub.dtower_t.notna().any()),
                             rounds_med=int(sub.groupby("game_id").round_last.first().median()),
                             cps=sub.round_t.nunique()))
        inv = pd.DataFrame(rows)
        print("\n=== 批次清单（按局数降序）===")
        print(inv.to_string(index=False))
        print(f"\n合计 {len(inv)} 个批次 / {panel.game_id.nunique()} 局")
        return

    sel = [t for t in per_tag.index if per_tag[t] >= args.min_games]
    if args.tags:
        sel = [t for t in sel if any(s.lower() in t.lower() for s in args.tags)]
    skipped = [f"{t}({n})" for t, n in per_tag.items() if t not in sel and per_tag[t] < args.min_games]
    print(f"\n[scope] 进主表 {len(sel)} 个批次；局数<{args.min_games} 被跳过: {skipped}")

    opg = one_per_game(panel)
    opg_sel = opg[opg.tag.isin(sel)].copy()
    opg_sel["game_id"] = opg_sel["tag"] + "|" + opg_sel["run"] + "|" + opg_sel["token"]

    print("\n" + "=" * 108)
    print("表 A1  主结果：中期金币差 -> 终局血差（每局随机抽 1 个检查点，样本近似独立，HC1 稳健 SE）")
    print("=" * 108)
    rows = []
    for tag in sel:
        rows += spec_rows(opg_sel[opg_sel.tag == tag], tag, cluster=False)
    rows += spec_rows(opg_sel, "POOLED(all)", cluster=False)
    fe = opg_sel.copy()
    for c in ("dcoin_t", "dhp_t", "round_t", "dhp_T", "dtower_t"):
        fe[c] = fe[c] - fe.groupby("tag")[c].transform("mean")
    rows += spec_rows(fe, "POOLED(batch FE)", cluster=False)
    res1 = pd.DataFrame(rows)
    if not res1.empty:
        if args.only_pooled:
            keep = [r for r in list(sel) + ["POOLED(all)", "POOLED(batch FE)"] if r.startswith("POOLED")]
        else:
            keep = list(sel)
        print(_fmt_tbl(res1, keep).to_string(float_format=lambda v: f"{v:9.3f}"))
        b = res1[res1.spec == "(b) +dhp_t +round"].set_index("batch")
        print("\n  => 设定(b) = 控制当期血差/回合后的 HP per 100 币；值网历史值 0.78。"
              f" POOLED(all) = {b.loc['POOLED(all)', 'coef100']:.2f}，"
              f" POOLED(batch FE) = {b.loc['POOLED(batch FE)', 'coef100']:.2f}")
        print("  显著性：|t|>=1.96 *；>=2.58 **；>=3.29 ***")

    print("\n" + "=" * 108)
    print("表 A2  稳健性：每局取全部检查点（观测不独立），按局聚类稳健 SE —— 只作参考")
    print("=" * 108)
    p2 = panel[panel.tag.isin(sel)].copy()
    p2["game_id"] = p2["tag"] + "|" + p2["run"] + "|" + p2["token"]
    rows2 = []
    for tag in sel:
        rows2 += spec_rows(p2[p2.tag == tag], tag, cluster=True)
    rows2 += spec_rows(p2, "POOLED(all)", cluster=True)
    fe2 = p2.copy()
    for c in ("dcoin_t", "dhp_t", "round_t", "dhp_T", "dtower_t"):
        fe2[c] = fe2[c] - fe2.groupby("tag")[c].transform("mean")
    rows2 += spec_rows(fe2, "POOLED(batch FE)", cluster=True)
    res2 = pd.DataFrame(rows2)
    if not res2.empty:
        print(_fmt_tbl(res2, list(sel)).to_string(float_format=lambda v: f"{v:9.3f}"))

    print("\n" + "=" * 108)
    print("表 A3  分位：主结果样本按 round_t 金币差分 5 组，看平均终局血差（POOLED all）")
    print("=" * 108)
    q = opg_sel.dropna(subset=["dcoin_t", "dhp_T"]).copy()
    if len(q) >= 20:
        try:
            q["bin"] = pd.qcut(q.dcoin_t, 5, duplicates="drop")
        except ValueError:
            q["bin"] = pd.cut(q.dcoin_t, 5)
        tab = q.groupby("bin", observed=True).agg(
            n=("dhp_T", "size"), dcoin_mean=("dcoin_t", "mean"),
            dhp_t_mean=("dhp_t", "mean"), dtower_mean=("dtower_t", "mean"),
            dhp_T_mean=("dhp_T", "mean"),
            win_rate=("dhp_T", lambda s: float((s > 0).mean())))
        print(tab.to_string(float_format=lambda v: f"{v:8.2f}"))

    print("\n" + "=" * 108)
    print("表 A4  玩家口径（我方 - 对手）而非座位口径：检验座位反转有没有搞反符号")
    print("=" * 108)
    pf = opg_sel.dropna(subset=["p0_name"]).copy()

    def is_ours(name) -> bool:
        n = str(name).lower()
        return n.startswith("az_bridge") or n.startswith("ppo_bridge") or n.startswith("_tmp_bandb")

    if len(pf) >= 8:
        pf["s"] = np.where(pf.p0_name.map(is_ours), 1.0, -1.0)
        pf["dhp_T_p"] = pf.dhp_T * pf.s
        pf["dcoin_p"] = pf.dcoin_t * pf.s
        pf["dhp_t_p"] = pf.dhp_t * pf.s
        print(f"  样本 {len(pf)} 局；我方坐 P0 {int((pf.s > 0).sum())} 局 / 坐 P1 {int((pf.s < 0).sum())} 局")
        for nm, cols in (("(a)", ["dcoin_p"]), ("(b)", ["dcoin_p", "dhp_t_p", "round_t"])):
            r = ols(pf.dhp_T_p.to_numpy(float), pf[cols].to_numpy(float))
            print(f"   {nm} 玩家口径 HP/100币 = {r['beta'][1] * 100:+.2f} "
                  f"(se {r['se_hc'][1] * 100:.2f}, t {r['beta'][1] / r['se_hc'][1]:+.2f})  n={r['n']}")

    print("\n" + "=" * 108)
    print("表 A5  描述性：终局金币水平与全程金币增量（看「攒钱不花」是否普遍）")
    print("=" * 108)
    desc = []
    for g in games:
        if g.tag not in sel:
            continue
        df = g.rows
        r1 = df[df["round"] == 1]
        c0 = float(r1.g0.iloc[0]) if len(r1) else float("nan")
        c1 = float(r1.g1.iloc[0]) if len(r1) else float("nan")
        mid = df[(df["round"] >= 100) & (df["round"] <= 200)]
        desc.append(dict(tag=g.tag, rounds=int(df["round"].max()),
                         g0_end=float(df.g0.iloc[-1]), g1_end=float(df.g1.iloc[-1]),
                         g0_gain=float(df.g0.iloc[-1]) - c0, g1_gain=float(df.g1.iloc[-1]) - c1,
                         g0_mid=float(mid.g0.mean()) if len(mid) else float("nan"),
                         g1_mid=float(mid.g1.mean()) if len(mid) else float("nan")))
    dd = pd.DataFrame(desc)
    if not dd.empty:
        print(dd.groupby("tag").agg(
            n=("rounds", "size"), rounds_med=("rounds", "median"),
            coin_end_P0=("g0_end", "mean"), coin_end_P1=("g1_end", "mean"),
            coin_gain_P0=("g0_gain", "mean"), coin_gain_P1=("g1_gain", "mean"),
            coin_r100_200_P0=("g0_mid", "mean"), coin_r100_200_P1=("g1_mid", "mean"),
        ).to_string(float_format=lambda v: f"{v:8.1f}"))

    if args.dump_xlsx:
        with pd.ExcelWriter(args.dump_xlsx) as xw:
            panel.to_excel(xw, "panel_all_cp", index=False)
            opg.to_excel(xw, "one_per_game", index=False)
            if not res1.empty:
                res1.to_excel(xw, "reg_HC1", index=False)
            if not res2.empty:
                res2.to_excel(xw, "reg_cluster", index=False)
        print(f"\n[dump] {args.dump_xlsx}")


if __name__ == "__main__":
    main()
