"""对局批次来源：`training_history/progress/<TAG>/status.txt` + `match_results/ladder_logs/<TAG>/<tok>.log`。

⚠️ 这个来源最容易读错，所以：

* `status.txt` 里的 `W=/L=` **只做对照**（列名 `status_W/L`），**不用它算胜率**
  —— 自对弈批次里它按座位名统计，对"我方 AI0"的胜负不成立（历史上把 62.5% 报成 25%）。
* 胜负一律由逐局 `RESULT` 行重算：`ai0_label = p1 if token.endswith("r") else p0`，
  `AI0 赢 ⇔ winner == ai0_label`。
* 只把 `verdict=engine` 算有效局；`hp_tiebreak / timeout / aborted / illegal_strict / draw` 单列。
* `base_hp` 是 `(P0, P1)` 顺序。
"""
from __future__ import annotations

from pathlib import Path

from .. import cache
from . import _common as C
from .base import BaseSource, Card, Param, Series, Table, register

TOP_TAGS = 40            # 表格里最多列多少个 TAG（430 个目录里其余折叠）
TOP_LOGS = 16            # 选中 TAG 的逐局日志最多读多少个（多的从新的开始）


def _status_index(limit: int = TOP_TAGS) -> list[dict]:
    """最近改动的 progress 目录 → 解析 status.txt（实现在 `_common.status_index`，和总览共用）。"""
    return C.status_index(limit)


@register
class Ladder(BaseSource):
    name = "ladder"
    title = "对局批次"
    order = 30

    # ---------------------------------------------------------------- params
    def params(self) -> list[Param]:
        opts, seen = [], set()
        for st in _status_index(TOP_TAGS):
            tag = st.get("tag") or st["dir"]
            if tag in seen:
                continue
            seen.add(tag)
            done = st.get("done")
            total = st.get("total")
            opts.append((tag, f"{tag} · {done}/{total} · {C.fmt_age(st.get('last_write_age_s'))}"))
        for tag, mt in C.ladder_tags()[:TOP_TAGS]:
            if tag not in seen:
                seen.add(tag)
                opts.append((tag, f"{tag} · 无 status.txt（{C.fmt_age(C.age_of(C.LADDER / tag))}）"))
        return [Param("tag", "选批次 TAG", opts, default=opts[0][0] if opts else "")]

    def _sel_tag(self) -> str:
        want = (self.p or {}).get("tag") or ""
        if want:
            return want
        opts = self.params()[0].options
        return opts[0][0] if opts else ""

    def _progress_dir_for(self, tag: str) -> Path | None:
        for st in _status_index(TOP_TAGS):
            if (st.get("tag") or st["dir"]) == tag:
                return C.PROGRESS / st["dir"]
        d = C.PROGRESS / tag
        return d if d.is_dir() else None

    # ---------------------------------------------------------------- cards
    def cards(self) -> list[Card]:
        idx = _status_index(TOP_TAGS)
        live = [st for st in idx if st.get("state") in ("running", "warn") and not st.get("finished")]
        running = [st for st in live if st.get("state") == "running"]
        out = [Card("批次 TAG", str(len(C.progress_tags())),
                    f"最近 {len(idx)} 个里：运行中 {len(running)} 个"
                    + (f" · 可能卡住 {len(live) - len(running)} 个" if len(live) > len(running) else "")
                    + f"（判定：2 分钟内有写入 = 运行中；2~10 分钟 = 可能卡住）",
                    state="running" if running else ("warn" if live else "done"))]
        for st in live[:6]:
            total = st.get("total") or 0
            done = st.get("done") or 0
            tail = (f"回合 {st.get('round_max')}/{st.get('round_target')} · "
                    if st.get("round_max") and st.get("round_target") else "")
            out.append(Card(
                f"批次中 · {st.get('tag')}" + ("（可能卡住）" if st.get("state") == "warn" else ""),
                (f"{done}/{total}（{100 * done / total:.0f}%）" if total else "进度未知"),
                (f"in-flight {st.get('inflight')} · " if st.get("inflight") is not None else "")
                + f"ETA {C.fmt_eta(st.get('eta_s'))} · {tail}"
                f"最后写入 {C.fmt_age(st.get('last_write_age_s'))}"
                + (f" · ⚠ {C.source_label(st)}" if st.get("inferred") or st.get("missing") else ""),
                state=st.get("state") or "running", href=f"#?s=ladder&p_tag={st.get('tag')}"))
        tag = self._sel_tag()
        if tag:
            games = C.ladder_games(tag, limit=TOP_LOGS * 4)
            agg = C.ladder_agg(games)
            dirp = self._progress_dir_for(tag)
            st = cache.cached("status", dirp / "status.txt", C.parse_status) if dirp else None
            sub = (f"逐局日志 {agg['games']} 个 · 有效 {agg['valid']} · AI0 {agg['wins']}W/{agg['losses']}L"
                   + (f" = {100 * agg['winrate']:.1f}%" if agg["winrate"] is not None else "")
                   + f" · 无效 {agg['invalid']}" + (f" {agg['invalid_breakdown']}" if agg["invalid_breakdown"] else "")
                   + (f" · 无RESULT {agg['nores']}（日志还在写）" if agg["nores"] else ""))
            out.append(Card(f"选中批次 · {tag}",
                            (f"{st.get('done')}/{st.get('total')}" if st and st.get("total")
                             else f"{agg['games']} 局"),
                            sub + (f" · Δhp(AI0−对手) {agg['dhp_mean']:+.2f}" if agg["dhp_mean"] is not None else ""),
                            state="running" if (st and st.get("running")) else "done"))
            if agg["invalid"]:
                out.append(Card("无效局（不计入胜率）", str(agg["invalid"]),
                                f"{agg['invalid_breakdown']} —— 只有 verdict=engine 才算有效局",
                                state="stale"))
        return out

    # ---------------------------------------------------------------- tables
    def tables(self) -> list[Table]:
        idx = _status_index(TOP_TAGS)
        cols = ["TAG", "目录", "done", "total", "in-flight", "状态", "数据源", "elapsed", "ETA",
                "status_W/L（不可信）", "无效", "最后写入", "逐局日志数"]
        rows = []
        for st in idx:
            tag = st.get("tag") or st["dir"]
            nlog = cache.count_files(C.LADDER / tag, ".log", ttl=5.0)
            rows.append([
                tag, st["dir"], st.get("done"), st.get("total"), st.get("inflight"),
                C.status_state(st), C.source_label(st),
                C.fmt_dur(st.get("elapsed_s")), C.fmt_dur(st.get("eta_s")) if st.get("eta_s") else "",
                (f"{st.get('status_w')}/{st.get('status_l')}"
                 if st.get("status_w") is not None and st.get("status_l") is not None else ""),
                st.get("invalid"), C.fmt_age(st.get("last_write_age_s")), nlog,
            ])
        tables = [Table(cols, rows,
                        title=f"批次 TAG（最近 {len(idx)} 个 / 共 {len(C.progress_tags())} 个目录）",
                        note="其余历史目录折叠不显示（431 个目录全读会拖慢页面）。"
                             "『逐局日志数』来自 match_results/ladder_logs/<TAG>/。"
                             "『数据源』= status.txt 是真读数；az_progress（推断）表示该批次没有 status.txt，"
                             "done/in-flight/ETA/回合 都是从 `az_progress_seed*.txt` 反推的"
                             "（total 优先取 `_run.log` 的 tokens，没有就按已启动的局数）。",
                        raw=[str(C.PROGRESS / st["dir"] / "status.txt") for st in idx],
                        detail="ladder")]   # 行可点 → 前端 openLadderDetail(tag) 看 status.txt + 逐局进度日志

        tag = self._sel_tag()
        if tag:
            tables.append(self._games_table(tag))
        return tables

    def _games_table(self, tag: str) -> Table:
        games = C.ladder_games(tag, limit=TOP_LOGS * 4)
        agg = C.ladder_agg(games)
        dirp = self._progress_dir_for(tag)
        prog: dict[str, Path] = {}          # token -> az_progress_seed<tok>_<tag>.txt
        if dirp and dirp.is_dir():
            for e in cache.list_files(dirp, ".txt", ttl=5.0):
                name = e["name"]
                if name.startswith("az_progress_seed") and name.endswith(".txt"):
                    # ⚠️ token 归一化：文件名是 `az_progress_seed<tok>_<tag>.txt`（镜像批还有 `_p0/_p1`），
                    # 直接取 `az_progress_seed` 与 `.txt` 之间那段会得到 `10_<tag>`，
                    # 和 `ladder_games()` 的 token（`10`）**对不上** ⇒ in-flight 局的回合/HP 读不到，
                    # 还会在表尾多出一堆 `az_progress（无 log）` 的假行。用 `C._az_token` 对齐。
                    prog[C._az_token(name, tag)] = Path(e["path"])
        cols = ["token", "座位", "AI0", "对手", "结果(AI0)", "verdict", "回合",
                "base_hp(P0,P1)", "AI0 HP", "对手 HP", "AI0-对手", "日志"]
        rows, raw = [], []
        seen: set[str] = set()
        for g in games:
            tok = g["token"]
            seen.add(tok)
            hp = g.get("hp") or [None, None]
            rounds = g.get("rounds")
            tail = None
            if (rounds is None or hp[0] is None) and tok in prog:      # 还没 RESULT ⇒ 看逐回合日志
                tail = cache.cached("aztail", prog[tok], C.az_progress_tail)
                if tail:
                    rounds = rounds if rounds is not None else tail.get("round")
                    if hp[0] is None and tail.get("hp0") is not None:
                        hp = [tail.get("hp0"), tail.get("hp1")]
            seat = g.get("seat")
            ai0_hp = hp[0] if seat == "p0" else hp[1]
            opp_hp = hp[1] if seat == "p0" else hp[0]
            dhp = (ai0_hp - opp_hp) if (ai0_hp is not None and opp_hp is not None) else None
            res = ("胜" if g["wrong"] else "负") if g.get("bucket") == "有效" else g["bucket"]
            if g.get("bucket") == "无RESULT" and tail:
                res = "进行中"
            rows.append([tok, seat, g.get("ai0"), g.get("p1") if seat == "p0" else g.get("p0"),
                         res, g.get("verdict"), rounds,
                         g.get("hp_raw") or (f"{hp[0]},{hp[1]}" if hp[0] is not None else None),
                         ai0_hp, opp_hp, dhp,
                         "ladder_logs/%s/%s.log" % (tag, tok)])
            raw.append(g["log"])
        # 只有 az_progress、连日志都还没有的局
        for tok in sorted(set(prog) - seen):
            tail = cache.cached("aztail", prog[tok], C.az_progress_tail) or {}
            rows.append([tok, "p1" if tok.endswith("r") else "p0", "", "", "进行中", "", tail.get("round"),
                         f"{tail.get('hp0')},{tail.get('hp1')}", "", "", "",
                         "az_progress（无 log）"])
            raw.append(str(prog[tok]))
        note = (f"口径：AI0 {'坐 p1' if tag else ''}——`ai0_label = p1 if token 以 r 结尾 else p0`，"
                f"`AI0 赢 ⇔ winner == ai0_label`；只有 verdict=engine 算有效。"
                f"汇总：有效 {agg['valid']}（{agg['wins']}W/{agg['losses']}L"
                + (f" = {100 * agg['winrate']:.1f}%" if agg["winrate"] is not None else "")
                + f"），无效 {agg['invalid']}，共 {agg['games']} 局。"
                + (f" 无RESULT {agg['nores']} 局（日志还没写完/正在打）。" if agg["nores"] else "")
                + (f" Δhp(AI0−对手) = {agg['dhp_mean']:+.2f}。" if agg["dhp_mean"] is not None else ""))
        return Table(cols, rows, title=f"{tag} · 逐局结果（{len(rows)} 行）", note=note, raw=raw)

    # ---------------------------------------------------------------- series
    def series(self) -> list[Series]:
        tag = self._sel_tag()
        if not tag:
            return []
        games = C.ladder_games(tag, limit=TOP_LOGS * 4)
        pts = []
        for g in games:
            hp = g.get("hp")
            if not hp:
                continue
            dhp = (hp[0] - hp[1]) if g.get("seat") == "p0" else (hp[1] - hp[0])
            pts.append((g["token"], dhp))
        out = []
        if pts:
            out.append(Series(name="dhp", x=[t for t, _ in pts], y=[v for _, v in pts], unit="HP",
                              title=f"{tag} · 每局 AI0−对手 剩余 HP 差（>0 = AI0 赢面）", kind="bar",
                              note="按日志写入顺序排列；柱子为 0 的局多半是无效局。"))
        rnd = [(g["token"], g["rounds"]) for g in games if g.get("rounds")]
        if rnd:
            out.append(Series(name="rounds", x=[t for t, _ in rnd], y=[v for _, v in rnd], unit="回合",
                              title=f"{tag} · 每局回合数", kind="bar",
                              note="512 = 打满上限（通常会被 hp_tiebreak 判，注意看 verdict）。"))
        return out

    # ---------------------------------------------------------------- paths
    def raw_paths(self) -> list[str]:
        tag = self._sel_tag()
        out = [str(C.PROGRESS) + "/<TAG>/status.txt", str(C.LADDER) + "/<TAG>/<token>.log"]
        dirp = self._progress_dir_for(tag) if tag else None
        if dirp:
            out.append(str(dirp / "status.txt"))
            out.append(str(dirp) + "/az_progress_seed<token>.txt")
        if tag:
            out.append(str(C.LADDER / tag))
            sample = sorted((C.LADDER / tag).glob("*.log"))[:1] if (C.LADDER / tag).is_dir() else []
            out += [str(p) for p in sample]
        return out

    def notes(self) -> list[str]:
        return [
            "胜负不用 `status.txt` 的 W/L：自对弈批次里它按座位名统计，对『我方 AI0』不成立（曾把 62.5% 报成 25%）。"
            "页面上的『status_W/L』列只做对照。",
            "正确规则：`ai0_label = p1_label if token.endswith('r') else p0_label`，`AI0 赢 ⇔ winner == ai0_label`。",
            "只有 `verdict=engine` 算有效局；`hp_tiebreak / timeout / aborted / illegal_strict / draw` 单列，不混进胜率。",
            "`base_hp` 是 **(P0, P1)** 顺序，不是『(我方, 敌方)』 —— 表里另给了『AI0 HP / 对手 HP』两列免得看反。",
            "in-flight 局的回合数从 `az_progress_seed<token>.txt` 的最后一行读（逐回合日志，只读尾巴）。",
        ]
