#!/usr/bin/env python
"""查 PPO v3 训练进度（不依赖任何第三方库，直接 `python code/check_progress.py`）。

用法：
    python code/check_progress.py                 # 自动找**最近修改**的那个长跑
    python code/check_progress.py <run_dir>       # 指定（training_history/ppo_v3_xxx）
    python code/check_progress.py -n 12           # 多显示几行 iter
    python code/check_progress.py --watch 5       # 每 5s 原地重绘（Ctrl+C 退出）
    python code/check_progress.py --web           # 开浏览器可视化面板（左表 + 右图，自动刷新）

输出：进度条 + iter/总 iter + 决策数 + 速度 + **ETA** + 最近几 iter 的关键指标 + ckpt 数。
只读，不会干扰正在跑的训练。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HIST = REPO / "training_history"


def _runs() -> list[Path]:
    """所有带 train.jsonl 的 run 目录，按最后修改时间倒序。"""
    out = []
    for p in HIST.iterdir() if HIST.is_dir() else []:
        if p.is_dir() and (p / "train.jsonl").is_file():
            out.append(p)
    out.sort(key=lambda p: (p / "train.jsonl").stat().st_mtime, reverse=True)
    return out


def _load(run: Path) -> list[dict]:
    rows = []
    with (run / "train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass                      # 正在写的最后一行可能不完整
    return rows


_TOTAL_CACHE: dict[str, tuple[float, int]] = {}


def _iters_from_cmd(cmdf: Path) -> int | None:
    """cmd.txt 里的 `--iters N`。"""
    try:
        txt = cmdf.read_text(encoding="utf-8", errors="replace").split()
    except OSError:
        return None
    for i, tok in enumerate(txt[:-1]):
        if tok == "--iters":
            try:
                return int(txt[i + 1])
            except ValueError:
                return None
    return None


def _total_from_cmd(run_name: str) -> int | None:
    """跑完前 `summary.json` 还没有 ⇒ 从 `training_history/runs/*/cmd.txt` 里读 `--iters N`。

    两种认领方式：
    1. 目录名以 run 名结尾（`run_logged` 的命名习惯，最快）；
    2. cmd.txt 里的 `--out-dir` 的末段 == run 名（有些 run 目录名是 `..._m34_E3_long_150iter`，
       和 `training_history/ppo_v3_e3_long` 对不上，只能看命令行参数——这是大多数情况）。
    """
    hit = _TOTAL_CACHE.get(run_name)
    if hit and time.time() - hit[0] < 30:
        return hit[1]

    runs_dir = HIST / "runs"
    if not runs_dir.is_dir():
        return None

    def _remember(v: int) -> int:
        _TOTAL_CACHE[run_name] = (time.time(), v)
        return v

    dirs = sorted([p for p in runs_dir.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)

    for d in dirs:                                   # 1) 目录名后缀匹配
        if d.name.endswith(run_name):
            v = _iters_from_cmd(d / "cmd.txt")
            if v:
                return _remember(v)

    for d in dirs:                                   # 2) --out-dir 末段匹配
        cmdf = d / "cmd.txt"
        if not cmdf.is_file():
            continue
        try:
            toks = cmdf.read_text(encoding="utf-8", errors="replace").split()
        except OSError:
            continue
        out_dir = None
        for i, tok in enumerate(toks[:-1]):
            if tok == "--out-dir":
                out_dir = toks[i + 1]
                break
        if out_dir is None:
            continue
        if Path(out_dir.rstrip("/\\")).name == run_name:
            v = _iters_from_cmd(cmdf)
            if v:
                return _remember(v)
    return None


def _w(s: str) -> int:
    """字符串的**终端显示宽度**（CJK/全角算 2）——`str.rjust` 按字符数补空格，中文会错位。"""
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s: str, width: int, right: bool = True) -> str:
    """按显示宽度补齐（`right=True` 右对齐）。"""
    s = str(s)
    gap = max(0, width - _w(s))
    return (" " * gap + s) if right else (s + " " * gap)


def _fmt_eta(sec: float | None) -> str:
    if sec is None or sec != sec or sec <= 0 or sec > 10 * 86400:
        return "—"
    done = datetime.now() + timedelta(seconds=sec)
    return f"{timedelta(seconds=int(sec))}（约 {done:%H:%M}）"


def resolve_total(run: Path) -> int | None:
    """总 iter 数。`summary.json` 只在跑完时才写 ⇒ 跑的过程中从 `runs/*_<run>/cmd.txt` 读 `--iters`。"""
    sm = run / "summary.json"
    if sm.is_file():
        try:
            v = json.loads(sm.read_text(encoding="utf-8")).get("iters")
            if v:
                return int(v)
        except Exception:                                          # noqa: BLE001
            pass
    return _total_from_cmd(run.name)


def ckpt_list(run: Path) -> list[Path]:
    """该 run 的 iter*.pt，按文件名排序（= 按 iter 排序）。"""
    return sorted(run.glob("iter*.pt"))


def stats(run: Path, rows: list[dict], total: int | None) -> dict:
    """进度统计（CLI 和 web 版共用同一套口径，避免两边算法漂移）。"""
    f = run / "train.jsonl"
    age = time.time() - f.stat().st_mtime
    last = rows[-1]
    it = int(last.get("iter", len(rows) - 1)) + 1
    dec = sum(int(r.get("decisions", 0) or 0) for r in rows)
    sp = float(last.get("decisions_per_s", 0) or 0)
    sps = [float(r.get("decisions_per_s", 0) or 0) for r in rows]
    sps = [x for x in sps if x > 0]
    sp_avg = sum(sps) / len(sps) if sps else 0.0

    # ETA：用最近 10 iter 的平均 iter 耗时（比全程平均更能反映当前负载）
    tail = rows[-10:]
    per_iter = [float(r.get("wall_iter_s", 0) or 0) for r in tail]
    per_iter = [x for x in per_iter if x > 0]
    per_avg = sum(per_iter) / len(per_iter) if per_iter else 0.0
    eta = per_avg * max(0, int(total) - it) if (total and per_iter) else None

    return {
        "iters_done": it,
        "n_rows": len(rows),
        "decisions_total": dec,
        "speed_last": sp,
        "speed_avg": sp_avg,
        "per_iter_avg_s": per_avg,
        "eta_s": eta,
        "age_s": age,
        "last_write_ts": f.stat().st_mtime,
        # "开始于"：用最近 10 iter 的均速反推（比用第一行的 mtime 稳，不受中途接管/续跑影响）
        "started_ts": f.stat().st_mtime - it * per_avg,
    }


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # `--web` 后面可以跟 web 版自己的参数（--port/--no-open/...）⇒ 在 argparse 之前先截走
    if "--web" in argv:
        argv.remove("--web")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_progress_web import serve                          # noqa: PLC0415
        return serve(argv)

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="", help="training_history/ppo_v3_xxx")
    ap.add_argument("-n", type=int, default=6, help="显示最近几 iter")
    ap.add_argument("--watch", nargs="?", type=float, const=5.0, default=None,
                    metavar="SEC", help="每 SEC 秒原地重绘（默认 5），Ctrl+C 退出")
    ap.add_argument("--web", action="store_true", help="开浏览器可视化面板（= check_progress_web.py）")
    args = ap.parse_args(argv)

    if args.watch is not None:
        return _watch(args, max(0.5, float(args.watch)))

    return _report(args)


def _pick_run(arg: str) -> Path | None:
    if arg:
        p = Path(arg)
        if not p.is_absolute():
            cand = REPO / p
            p = cand if cand.exists() else p
        if (p / "train.jsonl").is_file():
            return p
        alt = HIST / arg                        # 也允许只给 run 名
        return alt if (alt / "train.jsonl").is_file() else None
    runs = _runs()
    return runs[0] if runs else None


def _watch(args, interval: float) -> int:
    """原地重绘：不用每次手敲命令，也不用在外层套 `while true; do ... done`。"""
    if _pick_run(args.run_dir) is None:      # run 完全不存在的场合，别清屏死循环
        print(f"找不到 {args.run_dir}（下面没有 train.jsonl）" if args.run_dir
              else "没找到任何 train.jsonl（training_history/*/train.jsonl）")
        return 1

    def _clr():
        # ANSI 清屏 + 光标归位；Windows Terminal / VSCode / conhost 都支持
        sys.stdout.write("\x1b[2J\x1b[H")

    try:
        while True:
            _clr()
            _report(args, header_note=f"自动刷新每 {interval:g}s（Ctrl+C 退出）"
                                      f"    {datetime.now():%H:%M:%S}")
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n已停止刷新。")
    return 0


def _report(args, header_note: str | None = None) -> int:
    run = _pick_run(args.run_dir)
    if run is None:
        if args.run_dir:
            print(f"找不到 {args.run_dir}（下面没有 train.jsonl）")
        else:
            print("没找到任何 train.jsonl（training_history/*/train.jsonl）")
        return 1

    rows = _load(run)
    if not rows:
        print(f"{run.name}: train.jsonl 还没有内容")
        return 1

    total = resolve_total(run)
    st = stats(run, rows, total)
    it = st["iters_done"]
    dec = st["decisions_total"]
    sp = st["speed_last"]
    sp_avg = st["speed_avg"]
    eta = st["eta_s"]
    age = st["age_s"]
    per_avg = st["per_iter_avg_s"]

    print(f"\n=== {run.name} ===" + (f"\n{header_note}" if header_note else ""))
    if total:
        frac = min(1.0, it / int(total))
        bar = "█" * int(frac * 30) + "░" * (30 - int(frac * 30))
        print(f"进度  [{bar}] {it}/{total} ({100*frac:.1f}%)")
    else:
        print(f"进度  已跑 {it} iter（未写 summary.json，总数未知）")
    print(f"决策  累计 {dec:,}  最近速度 {sp:,.0f}/s  全程均速 {sp_avg:,.0f}/s")
    if eta is not None:
        print(f"ETA   {_fmt_eta(eta)}")
    print(f"状态  最后一个 iter 写入于 {age/60:.1f} 分钟前"
          + ("  ⚠️ 超过 10 分钟没更新，可能休眠/卡住" if age > 600 else "")
          + f"   开始于 {datetime.fromtimestamp(st['started_ts']):%H:%M}")

    cks = ckpt_list(run)
    if cks:
        print(f"ckpt  {len(cks)} 个，最新 {cks[-1].name}"
              f"（{cks[-1].stat().st_size/1e6:.1f} MB，{datetime.fromtimestamp(cks[-1].stat().st_mtime):%H:%M:%S}）")

    print(f"\n最近 {min(args.n, len(rows))} 个 iter：")
    cols = [("iter", 5), ("rollout", 8), ("update", 7), ("决策", 8), ("决策/局", 8),
            ("ent", 6), ("HOLD%", 6), ("建%", 5), ("拆%", 5), ("升级%", 6), ("闪%", 5),
            ("闸门", 4)]
    hdr = " ".join(_pad(name, w) for name, w in cols)
    print(hdr)
    print("-" * _w(hdr))
    for r in rows[-args.n:]:
        ch = r.get("class_hist") or [0] * 24
        d = max(1, int(r.get("decisions", 1) or 1))
        g = int(r.get("games", 0) or 0)
        dpg = d / g if g else 0.0
        gp = r.get("gates_pass")
        cells = [int(r.get("iter", 0)),
                 f"{float(r.get('wall_rollout_s', 0) or 0):.1f}s",
                 f"{float(r.get('wall_train_s', 0) or 0):.1f}s",
                 f"{d:,}", f"{dpg:.0f}",
                 f"{float(r.get('entropy', 0) or 0):.3f}",
                 f"{float(r.get('hold_pct', 0) or 0):.1f}",
                 f"{100*ch[0]/d:.1f}", f"{100*ch[16]/d:.1f}",
                 # 升级% = 类 1-15（2 级 + 3 级塔的全部升级类）占决策的比例
                 f"{100*sum(ch[1:16])/d:.2f}",
                 # 闪% = 闪电类（17）占决策的比例（原来报"闪/局"，受局长影响、不同 run 不可比）
                 f"{100*ch[17]/d:.2f}",
                 str(gp) if gp is not None else "—"]
        print(" ".join(_pad(c, w) for c, (_, w) in zip(cells, cols)))
    # 局长度趋势：早期 vs 最近（强度/激进度的一个粗代理）
    if len(rows) >= 4:
        def _dpg(rr):
            gg = int(rr.get("games", 0) or 0)
            return (int(rr.get("decisions", 0) or 0) / gg) if gg else 0.0
        head = sum(_dpg(r) for r in rows[:3]) / 3
        tail3 = sum(_dpg(r) for r in rows[-3:]) / 3
        print(f"\n局长度  最早 3 iter 均 {head:.0f} 决策/局 → 最近 3 iter 均 {tail3:.0f}"
              f"（{tail3 - head:+.0f}；升 = 局变长/更磨，降 = 更快见分晓）")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
