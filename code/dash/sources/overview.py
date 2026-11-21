"""总览来源：把"现在正在跑的一切"合到一屏。

三块：
1. 正在训练的 run（iter/总/ETA/速度/最近指标）
2. 正在跑的对局批次（done/total/in-flight/ETA）
3. 最近 10 条完成的实验（`match_results/*.json` + `ladder_logs/<TAG>`）

"正在跑"统一判据：**该任务的关键文件最近 10 分钟内有写入**（`_common.RUNNING_WINDOW_S`）。
"""
from __future__ import annotations

from . import _common as C
from .base import BaseSource, Card, Table, register

RECENT_N = 10


def _run_row(r: dict) -> list:
    return [r["name"], r["iters_done"], r["total"] or "",
            round(100 * (r["iters_done"] or 0) / r["total"], 1) if r["total"] else "",
            round(r["speed_last"] or 0), round(r["per_iter_avg_s"] or 0, 1),
            C.fmt_eta(r["eta_s"]), C.fmt_age(r["age_s"]),
            _f(r["hold_pct"], 1), _f(r["entropy"], 3), _f(r["loss_pi"], 4)]


RUN_COLS = ["run", "iter", "总", "进度%", "速度(决策/s)", "每iter(s)", "ETA", "最后写入",
            "hold%", "ent", "loss_pi"]


@register
class Overview(BaseSource):
    name = "overview"
    title = "总览"
    order = 10

    # ---------------------------------------------------------------- cards
    def cards(self) -> list[Card]:
        runs = C.ppo_runs()
        idx = C.status_index(40)
        run_live = [r for r in runs if r["state"] == "running"]
        run_warn = [r for r in runs if r["state"] == "warn"]
        tag_live = [st for st in idx if st.get("state") == "running" and not st.get("finished")]
        tag_warn = [st for st in idx if st.get("state") == "warn" and not st.get("finished")]
        recs = [r for r in C.h2h_records() if r["kind"] in ("h2h", "vs_rule")]
        warn_note = (f"（另有 {len(tag_warn)} 批次 2~10 分钟没写入，可能卡住）" if tag_warn else "")
        out = [Card("正在跑", f"{len(run_live)} 训练 + {len(tag_live)} 批次",
                    f"PPO run 共 {len(runs)} 个 · 批次 TAG 共 {len(C.progress_tags())} 个 · "
                    f"评估结果 {len(recs)} 份" + warn_note,
                    state="running" if (run_live or tag_live) else
                    ("warn" if (run_warn or tag_warn) else "done"))]
        for r in run_live[:6]:
            out.append(Card(f"训练 · {r['name']}",
                            f"{r['iters_done']}/{r['total'] or '?'} iter",
                            f"ETA {C.fmt_eta(r['eta_s'])} · {(r['speed_last'] or 0):,.0f} 决策/s · "
                            f"hold {_f(r['hold_pct'], 1)}% · 最后写入 {C.fmt_age(r['age_s'])}",
                            state="running", href=f"#?s=ppo_train&p_run={r['name']}"))
        for r in run_warn[:3]:
            out.append(Card(f"训练 · {r['name']}（可能卡住）",
                            f"{r['iters_done']}/{r['total'] or '?'} iter",
                            f"最后写入 {C.fmt_age(r['age_s'])}（2~10 分钟没更新）",
                            state="warn", href=f"#?s=ppo_train&p_run={r['name']}"))
        for st in tag_live[:6]:
            total = st.get("total")
            pct = (f"（{100 * (st.get('done') or 0) / total:.0f}%）" if total else "")
            out.append(Card(f"批次 · {st.get('tag')}",
                            (f"{st.get('done') or 0}/{total}{pct}" if total else "进度未知"),
                            (f"in-flight {st.get('inflight')} · " if st.get("inflight") is not None else "")
                            + f"ETA {C.fmt_eta(st.get('eta_s'))} · "
                            f"最后写入 {C.fmt_age(st.get('last_write_age_s'))} · "
                            + (f"回合 {st.get('round_max')}/{st.get('round_target')} · "
                               if st.get("round_max") and st.get("round_target") else "")
                            + (f"⚠ {C.source_label(st)}" if st.get("inferred") or st.get("missing")
                               else f"进度文件 {st.get('n_files')} 个"),
                            state=st.get("state") or "running",
                            href=f"#?s=ladder&p_tag={st.get('tag')}"))
        for st in tag_warn[:3]:
            out.append(Card(f"批次 · {st.get('tag')}（可能卡住）",
                            f"{st.get('done') or 0}/{st.get('total') or '?'}",
                            f"最后写入 {C.fmt_age(st.get('last_write_age_s'))}（2~10 分钟没更新）",
                            state="warn", href=f"#?s=ladder&p_tag={st.get('tag')}"))
        if not run_live and not tag_live and not run_warn and not tag_warn:
            newest = max(runs, key=lambda r: r["last_mtime"] or 0) if runs else None
            out.append(Card("现在没有任务在跑", "空闲",
                            (f"最近一次训练写入：{newest['name']}（{C.fmt_age(newest['age_s'])}）"
                             if newest else "还没找到 train.jsonl"), state="stale"))
        return out

    # ---------------------------------------------------------------- tables
    def tables(self) -> list[Table]:
        runs = C.ppo_runs()
        run_live = [r for r in runs if r["state"] == "running"]
        recent_runs = (run_live or runs)[:8]
        idx = C.status_index(40)
        tag_live = [st for st in idx if st.get("state") in ("running", "warn") and not st.get("finished")]

        tables = [Table(RUN_COLS, [_run_row(r) for r in recent_runs],
                        title=("正在训练的 run（%d 个）" % len(run_live)) if run_live
                        else "最近改动的 run（当前没有正在跑的）",
                        note="判据：`train.jsonl` 最近 **2 分钟**内有写入 = 运行中，2~10 分钟 = 可能卡住，"
                             ">10 分钟不算在跑。ETA = 最近 10 iter 平均耗时 × 剩余 iter。",
                        raw=[r["rel"] + "/train.jsonl" for r in recent_runs])]

        tag_cols = ["TAG", "done", "total", "in-flight", "状态", "数据源", "elapsed", "ETA", "最后写入",
                    "status_W/L（不可信）", "无效"]
        tag_rows = [[st.get("tag"), st.get("done"), st.get("total"), st.get("inflight"),
                     C.status_state(st),
                     "status.txt" if not (st.get("inferred") or st.get("missing")) else "az_progress（推断）",
                     C.fmt_dur(st.get("elapsed_s")), C.fmt_dur(st.get("eta_s")) if st.get("eta_s") else "",
                     C.fmt_age(st.get("last_write_age_s")),
                     (f"{st.get('status_w')}/{st.get('status_l')}"
                      if st.get("status_w") is not None and st.get("status_l") is not None else ""),
                     st.get("invalid")]
                    for st in (tag_live or idx[:8])]
        tables.append(Table(tag_cols, tag_rows,
                            title=("正在跑的对局批次（%d 个）" % len(tag_live)) if tag_live
                            else "最近的批次（当前没有在跑的）",
                            note="`status.txt` 里的 W/L 在自对弈批次里**不可信**（按座位名统计）；"
                                 "胜负请看『对局批次』页由逐局 RESULT 重算的结果。"
                                 "『数据源』= az_progress 表示该批次没有 status.txt，"
                                 "进度是从逐局进度文件推断的（done/in-flight/ETA 都不是真读数）。",
                            raw=[str(C.PROGRESS / st["dir"] / "status.txt") for st in (tag_live or idx[:8])]))

        tables.append(self._recent_table())
        return tables

    def _recent_table(self) -> Table:
        items = []
        for r in C.h2h_records():
            if r["kind"] not in ("h2h", "vs_rule"):
                continue
            wr = r.get("winrate")
            items.append({
                "mtime": r["mtime"], "src": "H2H 评估" if r["kind"] == "h2h" else "打外部 AI",
                "name": r["file"],
                "summary": (f"A 胜率 {100 * wr:.1f}%（{r.get('a_wins')}W/{r.get('b_wins')}L/{r.get('draws')}平）"
                            f" · Δhp {(r.get('dhp_mean') or 0):+.2f}±{(r.get('dhp_se') or 0):.2f}"
                            if wr is not None else "—"),
                "path": r["path"],
            })
        for tag, mt in C.ladder_tags()[:8]:
            agg = C.ladder_agg(C.ladder_games(tag, limit=24))
            if not agg["games"]:
                continue
            items.append({
                "mtime": mt, "src": "对局批次", "name": tag,
                "summary": (f"{agg['games']} 局日志 · 有效 {agg['valid']}（AI0 {agg['wins']}W/{agg['losses']}L"
                            + (f" = {100 * agg['winrate']:.1f}%" if agg["winrate"] is not None else "")
                            + f"）· 无效 {agg['invalid']}"
                            + (f" · 无RESULT {agg['nores']}" if agg["nores"] else "")
                            + (f" · Δhp {agg['dhp_mean']:+.2f}" if agg["dhp_mean"] is not None else "")),
                "path": str(C.LADDER / tag),
            })
        items.sort(key=lambda x: x["mtime"], reverse=True)
        items = items[:RECENT_N]
        cols = ["时间", "来源", "名字", "摘要", "路径"]
        rows = [[C.fmt_ts(it["mtime"]), it["src"], it["name"], it["summary"], it["path"]] for it in items]
        return Table(cols, rows, title=f"最近 {len(items)} 条完成的实验",
                     note="按文件 mtime 倒序。对局批次的胜负是按 `ai0_label` 规则从逐局 RESULT 重算的"
                          "（只取最近 24 局日志），不是 status.txt 的 W/L。",
                     raw=[it["path"] for it in items])

    # ---------------------------------------------------------------- paths
    def raw_paths(self) -> list[str]:
        return [str(C.HIST) + "/<run>/train.jsonl",
                str(C.PROGRESS) + "/<TAG>/status.txt",
                str(C.LADDER) + "/<TAG>/<token>.log",
                str(C.MRES) + "/*.json",
                str(C.EXP_LOG)]

    def notes(self) -> list[str]:
        return [
            "『正在跑』= 关键文件最近 **2 分钟**内有写入；2~10 分钟标黄『可能卡住』；超过 10 分钟只算空闲（灰）。"
            "『最后写入』取 status.txt / progress 目录里的 az_progress / ladder_logs 三处的最新 mtime。",
            "没有 `status.txt` 的批次（例：`M35_K2_PINK3`）会退化成从 `az_progress_seed*.txt` 推断："
            "done = 有 `terminal winner=` 的局数，in-flight = 有 `round=` 没 terminal 的局数，"
            "total 优先取 `_run.log` 的 `tokens=[...]`（没有就按已启动的文件数），"
            "ETA = 每回合墙钟 × 剩余回合。表格『数据源』列会标出来。",
            "对局批次的 win/loss 不用 status.txt：见『对局批次』页的口径说明。",
            "这一页只读最近改动的部分（431 个 progress 目录里只 stat 最近 40 个），历史不参与计算。",
        ]


def _f(v, nd: int = 1):
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return "" if f != f else round(f, nd)
