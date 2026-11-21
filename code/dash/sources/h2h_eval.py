"""H2H 评估来源：`match_results/*.json` 一行一个（镜像 A/B 与"打外部 AI"两种都在这里）。

两类文件的字段不一样，统一成一张表（`kind` 列区分）：

* `h2h`     —— `a_winrate / ckpt_a / ckpt_b / pair / wilson / dhp_mean / pos_a,pos_b / rng_mode`
* `vs_rule` —— `policy / tag / winrate / wilson / dhp_mean`（`match_via_sdk.py` 打外部 AI 的产物）

座位约定（项目里统一过的）：**A = 被测试/挑战臂，B = 现役/对照臂** ⇒ `a_winrate > 50%` 或
`dhp_mean > 0`（= A−B）表示挑战臂更好。
"""
from __future__ import annotations

from pathlib import Path

from . import _common as C
from .base import BaseSource, Card, Param, Series, Table, register


@register
class H2hEval(BaseSource):
    name = "h2h_eval"
    title = "H2H 评估"
    order = 40

    def params(self) -> list[Param]:
        recs = C.h2h_records()
        opts = [(r["file"], f'{r["file"]} · {C.fmt_ts(r["mtime"])}') for r in recs[:60]]
        return [Param("file", "选结果文件（看 per-seed）", [("", "（不选）")] + opts, default="")]

    # ---------------------------------------------------------------- cards
    def cards(self) -> list[Card]:
        recs = C.h2h_records()
        used = [r for r in recs if r["kind"] in ("h2h", "vs_rule")]
        newest = max(used, key=lambda r: r["mtime"]) if used else None
        sig_win = [r for r in used if (r.get("wilson_lo") or 0) > 0.5]
        sig_lose = [r for r in used if r.get("wilson_hi") is not None and r["wilson_hi"] < 0.5]
        out = [Card("评估结果文件", str(len(used)),
                    f"镜像 A/B {sum(1 for r in used if r['kind'] == 'h2h')} · "
                    f"打外部 AI {sum(1 for r in used if r['kind'] == 'vs_rule')} · "
                    f"（另有 {len(recs) - len(used)} 个非评估类 json）", state="done"),
               Card("显著赢（Wilson 下界 > 50%）", str(len(sig_win)),
                    "A（挑战臂）稳定更好", state="running" if sig_win else "done"),
               Card("显著输（Wilson 上界 < 50%）", str(len(sig_lose)),
                    "A（挑战臂）稳定更差", state="stale" if sig_lose else "done")]
        if newest:
            out.append(Card(
                f"最近一次 · {newest['file']}",
                f"{(newest.get('winrate') or 0) * 100:.1f}%"
                + (f"（{newest.get('a_wins')}W/{newest.get('b_wins')}L）" if newest.get("a_wins") is not None else ""),
                f"{C.short(newest.get('a'), 46)} vs {C.short(newest.get('b'), 46)} · "
                f"Wilson [{100 * (newest.get('wilson_lo') or 0):.1f}, {100 * (newest.get('wilson_hi') or 0):.1f}]% · "
                f"Δhp {(newest.get('dhp_mean') or 0):+.2f}±{(newest.get('dhp_se') or 0):.2f} · "
                f"{C.fmt_age(C.age_of(newest['path']))}",
                state="done"))
        return out

    # ---------------------------------------------------------------- tables
    def tables(self) -> list[Table]:
        recs = [r for r in C.h2h_records() if r["kind"] in ("h2h", "vs_rule")]
        cols = ["文件", "时间", "类型", "A（挑战臂）", "B（对照）", "局数", "A胜", "B胜", "平",
                "A 胜率%", "Wilson 区%", "Δhp(A−B)", "±se",
                "配对(a扫/平分/b扫/未决)", "分座位 pos_a,pos_b", "rng_mode", "pos_source", "耗时"]
        rows, raw = [], []
        for r in recs:
            wil = ""
            if r.get("wilson_lo") is not None:
                wil = f"{100 * r['wilson_lo']:.0f}~{100 * (r['wilson_hi'] or 0):.0f}"
            pair = ""
            if r.get("sweeps_a") is not None or r.get("splits") is not None:
                pair = f"{r.get('sweeps_a')}/{r.get('splits')}/{r.get('sweeps_b')}/{r.get('undecided')}"
            rows.append([
                r["file"], C.fmt_ts(r["mtime"]), r["kind"],
                C.short(r.get("a"), 44), C.short(r.get("b"), 44),
                r.get("games"), r.get("a_wins"), r.get("b_wins"), r.get("draws"),
                round(100 * r["winrate"], 1) if r.get("winrate") is not None else "",
                wil,
                round(r["dhp_mean"], 3) if r.get("dhp_mean") is not None else "",
                round(r["dhp_se"], 3) if r.get("dhp_se") is not None else "",
                pair,
                f"{r.get('pos_a')},{r.get('pos_b')}" if r.get("pos_a") or r.get("pos_b") else "",
                r.get("rng_mode") or "", r.get("pos_source") or "",
                C.fmt_dur(r.get("wall_s")),
            ])
            raw.append(r["path"])
        out = [Table(cols, rows, title=f"match_results/*.json（{len(rows)} 条）",
                     note="A = 被测试/挑战臂，B = 现役/对照臂 ⇒ 胜率 > 50% 或 Δhp(A−B) > 0 = 挑战臂更好。"
                          "Wilson 是 A 胜率的 95% 置信区间；配对列 = a 横扫/平分/b 横扫/未决（seed 数）。",
                     raw=raw)]

        want = (self.p or {}).get("file") or ""
        if want:
            out.append(self._per_seed_table(want))
        return out

    def _per_seed_table(self, name: str) -> Table:
        rec = next((r for r in C.h2h_records() if r["file"] == name), None)
        if rec is None:
            return Table(["错误"], [[f"没有这个文件：{name}"]], title="per-seed")
        ps = rec.get("per_seed") or []
        cols = ["seed", "座位", "P0 剩余 HP", "P1 剩余 HP", "赢家"]
        rows = [[p[0], ("p1" if p[1] else "p0"), p[2], p[3], {"a": "A", "b": "B"}.get(p[4], p[4])]
                for p in ps if isinstance(p, (list, tuple)) and len(p) >= 5]
        return Table(cols, rows, title=f"{name} · per-seed（{len(rows)} 局）",
                     note="座位列：该局 A 臂坐哪边（`r` 局互换座位）。HP 是 `(P0,P1)` 原始顺序。",
                     raw=[rec["path"]])

    # ---------------------------------------------------------------- series
    def series(self) -> list[Series]:
        """同一条 A/B 对照臂下、结果文件 ≥3 个的，画"胜率随时间"（例如 E3 iter50/100/150 vs E2）。"""
        recs = [r for r in C.h2h_records() if r["kind"] == "h2h" and r.get("winrate") is not None]
        groups: dict[tuple, list] = {}
        for r in recs:
            groups.setdefault((r.get("b"), r.get("pos_b")), []).append(r)
        groups = {k: v for k, v in groups.items() if len(v) >= 3}
        if not groups:
            return []
        key = max(groups, key=lambda k: len(groups[k]))
        pts = sorted(groups[key], key=lambda r: r["mtime"])
        return [Series(
            name="winrate", x=[C.fmt_ts(r["mtime"], "%m-%d %H:%M") for r in pts],
            y=[round(100 * r["winrate"], 2) for r in pts], unit="%",
            title=f"同一对照组（B={C.short(key[0], 30)}, pos_b={key[1]}）下的 A 胜率演变（{len(pts)} 次）",
            note="每次评估的 A 臂不同（通常是同一个 run 的不同 iter ckpt）。50% 线 = 五五开。")]

    # ---------------------------------------------------------------- paths
    def raw_paths(self) -> list[str]:
        recs = C.h2h_records()
        out = [str(C.MRES) + "/*.json"]
        out += [r["path"] for r in recs[:3]]
        out.append(str(Path(C.MRES) / "ladder_logs") + "/<TAG>/<token>.log（逐局细节）")
        return out

    def notes(self) -> list[str]:
        return [
            "座位约定：**A = 被测试/挑战臂，B = 现役/对照臂**。A 胜率 > 50% 或 Δhp(A−B) > 0 表示挑战臂更好，别把方向读反。",
            "`dhp_mean` 是 A−B 的剩余 HP 差均值，`±se` 是标准误（不是 95% 区间）；`wilson` 才是胜率区间的正解。",
            "pair（a_sweeps/splits/b_sweeps）= 配对胜负统计：横扫数/平分/被横扫/未决，比裸胜率抗运气。",
            "`pos_a/pos_b` 是**分座位**选位置来源（s1hp / catalog / posnet / vleaf ...）；`rng_mode` 是采样口径。",
        ]
