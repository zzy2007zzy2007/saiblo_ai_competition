# -*- coding: utf-8 -*-
"""把 D 盘的大目录搬到 F 盘的**同相对路径**下（F 盘本来就是镜像工作区结构），本地留 README 记录。

2026-11-30 用户确认的清单：
  ① training_history 的 4 个旧数据集（collect_v3_full 已完成 / distill_top2 / value_retrain_v2 / qnet_action）
  ② match_results 中 2026-11-23 之前的目录（排除 us_vs_external 现役外部对战输出）
保留：match_results 近一周（>= 11-23）的目录 + us_vs_external

安全设计：
  · 目标已存在且非空 ⇒ **先把旧目录改名** `<名>_old_<最新mtime>`（绝不合并/覆盖），再搬
  · robocopy 退出码 >= 8 ⇒ 失败，源目录保留
  · 搬完核对目标文件数 >= 源 ⇒ 才在源位置建空目录 + README
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC_ROOT = Path(r"D:\2026智能体大赛_新2_distill")
DST_ROOT = Path(r"F:\2026智能体大赛_新2")          # 正式镜像路径（不加日期归档根）
LOG = SRC_ROOT / "_tmp_move_to_F_20261130.log"

DATA_DIRS = [
    "training_history/distill_top2",
    "training_history/value_retrain_v2",
    "training_history/qnet_action",
]
CUTOFF = dt.datetime(2026, 11, 23, 0, 0, 0)
KEEP_NAMES = {"us_vs_external"}


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def tree_stat(p: Path) -> tuple[int, int, str]:
    total = 0
    count = 0
    latest = 0.0
    for root, _dirs, files in os.walk(p):
        for name in files:
            fp = os.path.join(root, name)
            try:
                st = os.stat(fp)
                total += st.st_size
                count += 1
                latest = max(latest, st.st_mtime)
            except OSError:
                pass
    stamp = dt.datetime.fromtimestamp(latest).strftime("%Y%m%d") if latest else "unknown"
    return total, count, stamp


def clear_existing(dst: Path) -> None:
    """目标已存在且非空 ⇒ 改名为 <名>_old_<最新mtime>，绝不合并。"""
    if not dst.exists():
        return
    _total, count, stamp = tree_stat(dst)
    if count == 0:
        shutil.rmtree(dst, ignore_errors=True)
        return
    backup = dst.with_name(f"{dst.name}_old_{stamp}")
    if backup.exists():
        backup = dst.with_name(f"{dst.name}_old_{stamp}_{dt.datetime.now():%H%M%S}")
    dst.rename(backup)
    log(f"目标已存在且非空 ⇒ 旧目录改名为 {backup.name}（{count} 文件）")


def write_readme(src: Path, rel: str, dst: Path, total: int, count: int) -> None:
    txt = f"""# 已搬到 F 盘

- 原路径：`{rel}`
- 现位置：`{dst}`
- 大小：{total / 2**30:.2f} GB，{count} 个文件
- 时间：{dt.datetime.now():%Y-%m-%d %H:%M}
- 原因：D 盘空间紧张（2026-11-30 用户确认）

## 取回

```
robocopy "{dst}" "{src}" /E /MOVE
```

## 注意

目录里**不再有数据**。F 盘是工作区的镜像结构，相对路径相同，
所以若要在 F 盘那边直接用，把项目根换到 `F:\\2026智能体大赛_新2` 即可。
若有代码硬引用 D 盘的这个路径，需要先把数据取回。
"""
    (src / "README_MOVED_TO_F.md").write_text(txt, encoding="utf-8")


def move_one(rel: str) -> bool:
    src = SRC_ROOT / rel
    dst = DST_ROOT / rel
    if not src.exists():
        log(f"SKIP 不存在: {rel}")
        return False
    total, count, _stamp = tree_stat(src)
    if count == 0:
        log(f"SKIP 空目录: {rel}")
        return False
    log(f"开始 {rel}  ({total / 2**30:.2f} GB, {count} 文件) -> {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    clear_existing(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(
        ["robocopy", str(src), str(dst), "/E", "/MOVE", "/R:1", "/W:1",
         "/NFL", "/NDL", "/NJH", "/NP", "/MT:8"],
        capture_output=True, text=True, errors="ignore",
    ).returncode
    if rc >= 8:
        log(f"!! robocopy 退出码 {rc} 失败，原目录保留: {rel}")
        return False
    got, gotn, _ = tree_stat(dst)
    if gotn < count:
        log(f"!! 目标文件数不符（{gotn} < {count}），原目录保留: {rel}")
        return False
    src.mkdir(parents=True, exist_ok=True)
    for leftover in sorted(src.rglob("*"), reverse=True):
        try:
            leftover.unlink() if leftover.is_file() else leftover.rmdir()
        except OSError:
            pass
    write_readme(src, rel, dst, total, count)
    log(f"完成 {rel}  ->  F 盘 {got / 2**30:.2f} GB / {gotn} 文件")
    return True


def main() -> int:
    log("===== 继续（正式镜像路径）=====")
    moved_data = 0
    for rel in DATA_DIRS:
        if move_one(rel):
            moved_data += 1

    mr = SRC_ROOT / "match_results"
    moved_ab = 0
    if mr.exists():
        for d in sorted(mr.iterdir(), key=lambda p: p.stat().st_mtime):
            if not d.is_dir():
                continue
            mtime = dt.datetime.fromtimestamp(d.stat().st_mtime)
            if mtime >= CUTOFF:
                continue
            if d.name in KEEP_NAMES:
                log(f"保留（现役外部对战目录）: match_results/{d.name}")
                continue
            if move_one("match_results/" + d.name):
                moved_ab += 1

    log(f"===== 完成：数据集 {moved_data} 个、match_results {moved_ab} 个 =====")
    log(f"D 盘可用：{shutil.disk_usage('D:/').free / 2**30:.1f} GB")
    log(f"F 盘可用：{shutil.disk_usage('F:/').free / 2**30:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
