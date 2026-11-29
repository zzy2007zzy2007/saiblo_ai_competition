#!/usr/bin/env python
"""**统一进度看板**唯一入口 —— 网页 + CLI 都在这里。

    python code/dash.py                       # http://127.0.0.1:8770/ ，自动开浏览器
    python code/dash.py --port 8801 --no-browser
    python code/dash.py --list                # 纯文本总览（无浏览器 / SSH / 手机）
    python code/dash.py --list --source ladder --rows 20
    python code/dash.py --list --watch 5      # 原地重绘

来源列表由 `code/dash/sources/` 自动发现：**加一个文件就多一个来源**，本文件不用改。
只读、零第三方依赖（只用标准库 http.server）。
"""
from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))          # 让 `import dash` 找到 code/dash/ 包

DEFAULT_PORT = 8770


# --------------------------------------------------------------------------- 文本宽度
def _w(s: str) -> int:
    """终端显示宽度（CJK/全角算 2）——`str.ljust` 按字符数补空格，中文会错位。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def _pad(s, width: int, right: bool = False) -> str:
    s = "" if s is None else str(s)
    gap = max(0, width - _w(s))
    return (" " * gap + s) if right else (s + " " * gap)


def _clip(s, width: int) -> str:
    s = "" if s is None else str(s)
    if _w(s) <= width:
        return s
    out, w = "", 0
    for ch in s:
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if w + cw > width - 1:
            break
        out += ch
        w += cw
    return out + "…"


# --------------------------------------------------------------------------- --list
_STATE_MARK = {"running": "● 跑", "done": "○ 完", "stale": "◌ 停"}


def render_source(payload: dict, rows: int = 12, width: int = 118, *, header: bool = True) -> list[str]:
    """把一个来源的 payload 渲染成文本行（CLI 的 `--list` 用，也方便贴到报告里）。"""
    out: list[str] = []
    if not payload.get("ok"):
        return [f"!! {payload.get('error')}"]
    title = f"{payload['title']} [{payload['name']}]"
    if header:
        out.append("")
        out.append("─" * width)
        out.append(f"■ {title}")
        out.append("─" * width)

    for c in payload.get("cards") or []:
        mark = _STATE_MARK.get(c.get("state"), "·")
        out.append(f"  {mark} {_pad(c.get('title'), 34)} {c.get('value')}")
        if c.get("sub"):
            out.append(f"      {_clip(c['sub'], width - 8)}")

    for i, s in enumerate(payload.get("series") or []):
        ys = [v for v in (s.get("y") or []) if isinstance(v, (int, float))]
        if not ys:
            continue
        tail = ""
        if len(ys) > 1:
            tail = f"  首 {ys[0]:.4g} → 末 {ys[-1]:.4g}（min {min(ys):.4g} / max {max(ys):.4g}）"
        out.append(f"  〔曲线〕 {_pad(s.get('title') or s.get('name'), 46)} {len(ys)} 点{tail}")

    for ti, t in enumerate(payload.get("tables") or []):
        cols = t.get("columns") or []
        body = t.get("rows") or []
        out.append("")
        out.append(f"  〔表 {ti + 1}〕 {t.get('title') or ''}  共 {len(body)} 行")
        if t.get("note"):
            out.append(f"     注：{_clip(t['note'], width - 8)}")
        if not cols:
            continue
        show = body[: max(0, rows)]
        # 列宽：表头与格子（截断后）的显示宽度取大
        cellw = []
        for ci, c in enumerate(cols):
            w = _w(c)
            for r in show:
                if ci < len(r):
                    w = max(w, _w(_clip(r[ci], 34)))
            cellw.append(min(w, 34))
        out.append("     " + " ".join(_pad(c, cellw[i]) for i, c in enumerate(cols)).rstrip())
        out.append("     " + "-+-".join("-" * w for w in cellw))
        for r in show:
            cells = [_pad(_clip(r[i] if i < len(r) else "", cellw[i]), cellw[i]) for i in range(len(cols))]
            out.append("     " + " ".join(cells).rstrip())
        if len(body) > len(show):
            out.append(f"     …（共 {len(body)} 行，这里显示 {len(show)} 行；去掉 --rows 限制或调大）")

    for t in payload.get("texts") or []:
        body = (t.get("body") or "").splitlines()
        out.append("")
        out.append(f"  〔文本〕 {t.get('title')}  共 {len(body)} 行")
        if t.get("note"):
            out.append(f"     注：{_clip(t['note'], width - 8)}")
        for ln in body[: min(len(body), max(4, rows))]:
            out.append("     | " + _clip(ln, width - 8))
        if len(body) > rows:
            out.append(f"     | …（还有 {len(body) - rows} 行）")

    if payload.get("paths"):
        out.append("")
        out.append("  〔原始路径〕")
        for p in payload["paths"]:
            out.append("     - " + p)

    for n in payload.get("notes") or []:
        out.append("  〔口径〕 " + _clip(n, width - 10))

    for err in payload.get("errors") or []:
        out.append("  〔警告〕 " + _clip(err.replace("\n", " "), width - 10))
    return out


def cmd_list(args) -> int:
    from dash import registry
    from dash.server import DEFAULT_REFRESH

    sources = registry.all_sources()
    names = [s.name for s in sources]
    want = [args.source] if args.source else names
    bad = [n for n in want if n not in names]
    if bad:
        print(f"没有这个来源：{bad}（可选：{', '.join(names)}）")
        return 1

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    head = [f"=== 进度看板 · 纯文本总览 ===  {stamp}",
            f"仓库 {registry.REPO}",
            f"来源 {len(names)} 个：" + " · ".join(f"{s.title}[{s.name}]" for s in sources)]
    if registry.load_errors():
        head.append("!! 有来源 import 失败：" + registry.load_errors()[-1].splitlines()[0])

    def _once() -> list[str]:
        lines = list(head)
        for name in want:
            payload = registry.payload(name)
            lines += render_source(payload, rows=args.rows)
        lines.append("")
        lines.append(f"（网页版：python code/dash.py   →  http://127.0.0.1:{args.port}/   "
                     f"页面默认 {DEFAULT_REFRESH:g}s 自动刷新）")
        return lines

    if args.watch is None:
        print("\n".join(_once()))
        return 0

    try:
        while True:
            sys.stdout.write("\x1b[2J\x1b[H")
            print("\n".join(_once()))
            sys.stdout.flush()
            time.sleep(max(0.5, float(args.watch)))
    except KeyboardInterrupt:
        print("\n已停止刷新。")
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="统一进度看板（网页 + CLI）：PPO 训练 / 对局批次 / H2H 评估 / 实验日志 一个入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：python code/dash.py --list  |  python code/dash.py --port 8801 --no-browser")
    ap.add_argument("--list", action="store_true", help="纯文本总览（不起服务、不开浏览器）")
    ap.add_argument("--source", default="", help="配合 --list：只看某一个来源（overview/ppo_train/ladder/h2h_eval/docs_log）")
    ap.add_argument("--rows", type=int, default=12, help="配合 --list：每张表最多显示几行（默认 12）")
    ap.add_argument("--watch", nargs="?", type=float, const=5.0, default=None, metavar="SEC",
                    help="配合 --list：每 SEC 秒原地重绘（Ctrl+C 退出）")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，只给本机看）")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"端口（默认 {DEFAULT_PORT}）")
    ap.add_argument("--tries", type=int, default=20, help="端口被占时向后找几个")
    ap.add_argument("--no-browser", dest="browser", action="store_false", help="不自动开浏览器")
    ap.add_argument("--refresh", type=float, default=5.0, help="网页自动刷新秒数（默认 5，0=关）")
    ap.add_argument("--no-warm", dest="warm", action="store_false", help="关掉后台 5s 预热线程")
    ap.add_argument("--verbose", action="store_true", help="打印每个 HTTP 请求")
    ap.add_argument("--check", action="store_true", help="自检：来源注册表 + 每个来源跑一遍（不读浏览器）")
    args = ap.parse_args(argv)

    if args.check:
        from dash import registry
        ok = True
        for s in registry.all_sources():
            t0 = time.time()
            p = registry.payload(s.name)
            dt = (time.time() - t0) * 1000
            print(f"{s.order:>3} {s.name:<12} {s.title:<14} cards={len(p.get('cards') or []):<3} "
                  f"tables={len(p.get('tables') or []):<3} series={len(p.get('series') or []):<3} "
                  f"paths={len(p.get('paths') or []):<3} {dt:.0f}ms"
                  + ("" if p.get("ok") else f"  ERROR {p.get('error')}"))
            ok = ok and bool(p.get("ok"))
        for e in registry.load_errors():
            print("!! import 失败:\n" + e)
            ok = False
        return 0 if ok else 1

    if args.list or args.watch is not None:
        return cmd_list(args)

    from dash.server import serve
    return serve(host=args.host, port=args.port, tries=args.tries, open_browser=args.browser,
                 refresh=args.refresh, verbose=args.verbose, warm=args.warm)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
