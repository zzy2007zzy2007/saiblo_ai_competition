"""实验日志 / 文档来源：`docs/experiment_log.md` 的条目表（可搜索）+ `docs/*.md` 列表 + 原文渲染。

markdown **不解析**，只把原文丢进 `<pre>`（页面上"纯文本渲染"）——离线环境里没必要为了渲染
引一个 JS 库；要看排版就直接看文件。

`experiment_log.md` 有 1.3 MB / 462 篇文档，所以：条目表只保留关键字段（result 截 160 字），
原文渲染默认只给尾部 60k 字符（最新的实验在最后）。
"""
from __future__ import annotations

from pathlib import Path

from . import _common as C
from .base import BaseSource, Card, Param, Table, Text, register

DOC_LIMIT = 60_000          # 单个文档最多渲染多少字符
SELECT_LIMIT = 200          # 下拉里最多列多少个文档（462 个全列也能用，但 payload 会大）


@register
class DocsLog(BaseSource):
    name = "docs_log"
    title = "实验日志/文档"
    order = 50

    def params(self) -> list[Param]:
        pages = C.doc_pages()
        opts = [("experiment_log.md", "experiment_log.md（实验记录，1.3 MB）")]
        seen = {"experiment_log.md"}
        for p in pages[:SELECT_LIMIT]:
            if p["name"] in seen:
                continue
            seen.add(p["name"])
            opts.append((p["name"], f'{p["name"]} · {C.fmt_ts(p["mtime"])} · {p["size_kb"]}KB'))
        return [Param("doc", "选文档", opts, default=opts[0][0])]

    def _sel_doc(self) -> Path:
        name = (self.p or {}).get("doc") or "experiment_log.md"
        p = C.DOCS / name
        if p.is_file() and p.suffix.lower() == ".md":
            return p
        return C.EXP_LOG

    # ---------------------------------------------------------------- cards
    def cards(self) -> list[Card]:
        pages = C.doc_pages()
        entries = C.experiment_entries()
        todo = [e for e in entries if (e.get("result") or "").strip() in ("", "_待填_", "待填")]
        newest = pages[0] if pages else None
        out = [
            Card("docs/*.md", str(len(pages)), f"最近一次改动 {C.fmt_age(C.age_of(newest['path'])) if newest else '—'}",
                 state="done"),
            Card("experiment_log 条目", str(len(entries)),
                 f"其中 result 待填 {len(todo)} 条", state="stale" if todo else "done"),
        ]
        if entries:
            e = entries[0]
            out.append(Card(f"最新实验 · {C.short(e.get('name'), 40)}", e.get("time") or "—",
                            f"commit {e.get('commit') or '—'} · exit {e.get('exit') or '—'} · "
                            f"result {C.short(e.get('result') or '（待填）', 60)}", state="done"))
        if newest:
            out.append(Card(f"最新文档 · {C.short(newest['name'], 36)}", f"{newest['size_kb']} KB",
                            f"{C.short(newest['title'] or '（无标题）', 60)} · {C.fmt_ts(newest['mtime'])}",
                            state="done"))
        return out

    # ---------------------------------------------------------------- tables
    def tables(self) -> list[Table]:
        entries = C.experiment_entries()
        cols = ["时间", "实验名", "commit", "exit", "result", "output"]
        rows = [[e.get("time") or "", e.get("name") or "", e.get("commit") or "",
                 C.short(e.get("exit"), 24), C.short(e.get("result"), 200), C.short(e.get("output"), 80)]
                for e in entries]
        tables = [Table(cols, rows,
                        title=f"experiment_log.md 条目（{len(rows)} 条，新的在前）",
                        note="在表格上方的筛选框里输入关键字（正则）可以搜名字/commit/result。"
                             "commit 列是 `run_logged.sh` 记录的版本；dirty 表示工作区不干净。",
                        raw=[str(C.EXP_LOG)] * len(rows))]

        pages = C.doc_pages()
        cols2 = ["文档", "最后修改", "大小(KB)", "首标题", "路径"]
        tables.append(Table(cols2, [[p["name"], C.fmt_ts(p["mtime"]), p["size_kb"],
                                     C.short(p["title"], 70), p["rel"]] for p in pages],
                            title=f"docs/*.md（{len(pages)} 篇，按 mtime 倒序）",
                            note="462 篇全列（前端分页 50 行/页）。点上面的下拉可以看原文。",
                            raw=[p["path"] for p in pages]))
        return tables

    # ---------------------------------------------------------------- texts
    def texts(self) -> list[Text]:
        p = self._sel_doc()
        full = C.doc_text(p, limit=10 ** 9)
        n = len(full)
        note = None
        if n > DOC_LIMIT:
            if p.name == "experiment_log.md":
                full = full[-DOC_LIMIT:]
                note = (f"原文 {n:,} 字符，这里只显示**最后** {DOC_LIMIT:,} 字符"
                        f"（最新实验在末尾）。全文见 {C.rel(p)}")
            else:
                full = full[:DOC_LIMIT]
                note = f"原文 {n:,} 字符，这里只显示**前** {DOC_LIMIT:,} 字符。全文见 {C.rel(p)}"
        return [Text(title=f"{p.name}（markdown 原文）", body=full, note=note)]

    # ---------------------------------------------------------------- paths
    def raw_paths(self) -> list[str]:
        p = self._sel_doc()
        return [C.rel(C.EXP_LOG), C.rel(p), str(C.DOCS) + "/*.md"]

    def notes(self) -> list[str]:
        return [
            "`docs/experiment_log.md` 由 `bash code/run_logged.sh <名字> <命令...>` 自动追加；"
            "`result` 需要跑完手动补，所以『待填』条目多不代表没跑。",
            "文档列表按 mtime 倒序 —— 仓库里有些『下一步计划』是历史遗留，注意看时间别当最新的用。",
            "markdown 这里不做渲染（纯文本），要排版直接开文件。",
        ]
