#!/usr/bin/env python
"""查 PPO v3 训练进度（不依赖任何第三方库，直接 `python code/check_progress.py`）。

用法：
    python code/check_progress.py                 # 自动找**最近修改**的那个长跑
    python code/check_progress.py <run_dir>       # 指定（training_history/ppo_v3_xxx）
    python code/check_progress.py -n 12           # 多显示几行 iter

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


def _total_from_cmd(run_name: str) -> int | None:
    """从 `training_history/runs/*_<run_name>/cmd.txt` 里读 `--iters N`（跑完前 summary.json 还没有）。"""
    runs_dir = HIST / "runs"
    if not runs_dir.is_dir():
        return None
    cands = sorted([p for p in runs_dir.iterdir() if p.is_dir() and p.name.endswith(run_name)],
                   key=lambda p: p.name, reverse=True)
    for d in cands:
        cmdf = d / "cmd.txt"
        if not cmdf.is_file():
            continue
        txt = cmdf.read_text(encoding="utf-8", errors="replace").split()
        for i, tok in enumerate(txt[:-1]):
            if tok == "--iters":
                try:
                    return int(txt[i + 1])
                except ValueError:
                    pass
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="", help="training_history/ppo_v3_xxx")
    ap.add_argument("-n", type=int, default=6, help="显示最近几 iter")
    args = ap.parse_args(argv)

    if args.run_dir:
        run = Path(args.run_dir)
        if not run.is_absolute():
            run = REPO / run
    else:
        runs = _runs()
        if not runs:
            print("没找到任何 train.jsonl（training_history/*/train.jsonl）")
            return 1
        run = runs[0]

    rows = _load(run)
    if not rows:
        print(f"{run.name}: train.jsonl 还没有内容")
        return 1

    f = run / "train.jsonl"
    age = time.time() - f.stat().st_mtime
    # 总 iter：`summary.json` 只在跑完时写 ⇒ 先从对应的 run 目录的 cmd.txt 里读 `--iters`
    total = None
    sm = run / "summary.json"
    if sm.is_file():
        try:
            total = json.loads(sm.read_text(encoding="utf-8")).get("iters")
        except Exception:                                          # noqa: BLE001
            total = None
    if total is None:
        total = _total_from_cmd(run.name)

    last = rows[-1]
    it = int(last.get("iter", len(rows) - 1)) + 1
    dec = sum(int(r.get("decisions", 0)) for r in rows)
    sp = float(last.get("decisions_per_s", 0) or 0)
    sps = [float(r.get("decisions_per_s", 0) or 0) for r in rows]
    sps = [x for x in sps if x > 0]
    sp_avg = sum(sps) / len(sps) if sps else 0.0

    # ETA：用最近 10 iter 的平均 iter 耗时（比全程平均更能反映当前负载）
    tail = rows[-10:]
    per_iter = [float(r.get("wall_iter_s", 0) or 0) for r in tail]
    per_iter = [x for x in per_iter if x > 0]
    eta = None
    if total and per_iter:
        avg = sum(per_iter) / len(per_iter)
        eta = avg * max(0, int(total) - it)

    print(f"\n=== {run.name} ===")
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
          + f"   开始于 {datetime.fromtimestamp(f.stat().st_mtime - (it * (sum(per_iter)/len(per_iter) if per_iter else 0))):%H:%M}")

    cks = sorted(run.glob("iter*.pt"))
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
