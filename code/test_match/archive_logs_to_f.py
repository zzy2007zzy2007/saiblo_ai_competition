#!/usr/bin/env python
"""把 match_results 根目录的旧 stderr 日志归档到 F 盘（搬移 + gzip）。

手动在 D 盘快满时运行即可：

    python code/test_match/archive_logs_to_f.py                # 默认：保留最近 7 天
    python code/test_match/archive_logs_to_f.py --days 3       # 只保留最近 3 天
    python code/test_match/archive_logs_to_f.py --days 7 --dry-run
        # 只算账不删不动：显示"如果保留最近 7 天，能清出多少空间"

流程（非 dry-run）：
  1. 选 `match_results` 下 mtime 早于 N 天的 `*.stderr.log`
  2. 跨盘移到 `F:\\2026智能体大赛_新2\\match_results\\` 同名文件
  3. 在 F 盘 gzip 压缩成 `.stderr.log.gz`（gzip level 1，很快，~8×）
  4. 在 `match_results` 写/更新 `README_ARCHIVE.md`（说明去向）
  5. 打印统计
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_SRC = Path(r"D:\2026智能体大赛_新2_distill\match_results")
DEFAULT_DST = Path(r"F:\2026智能体大赛_新2\match_results")
PATTERN = "*.stderr.log"


def human(n: float) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.1f} MB"


def move_one(p: Path, dst: Path) -> tuple[str, int]:
    tgt = dst / p.name
    if tgt.exists():
        # 已归档过（同名 .log 或 .gz 存在）——跳过，不覆盖
        return ("collision", 0)
    size = p.stat().st_size
    try:
        shutil.move(str(p), str(tgt))
        return ("moved", size)
    except Exception as exc:  # noqa: BLE001
        return (f"err:{exc}", 0)


def gzip_one(p: Path) -> tuple[str, int, int]:
    gz = p.with_name(p.name + ".gz")
    if gz.exists():
        return ("skip", 0, 0)
    try:
        sz = p.stat().st_size
        with open(p, "rb") as fi, gzip.open(gz, "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo, 4 << 20)
        p.unlink()
        return ("gz", sz, gz.stat().st_size)
    except Exception as exc:  # noqa: BLE001
        return (f"err:{exc}", 0, 0)


def write_readme(src: Path, moved: int, moved_sz: int, out_sz: int, days: int) -> None:
    txt = f"""# match_results 归档说明（更新于 {datetime.now():%Y-%m-%d %H:%M}）

`*.stderr.log` 是各 AI 的 stderr 逐决策日志（champion 单局可达 160 MB）。
旧日志已搬到 F 盘备份并 gzip：

- **规则**：last-write 早于 {days} 天以前的 `*.stderr.log`
- **去向**：`F:\\2026智能体大赛_新2\\match_results\\` 下同名 `.stderr.log.gz`
  （最近一次归档：{moved} 个，{human(moved_sz)} → 压缩后 {human(out_sz)}）
- **读取**：`gzip -dc xxx.stderr.log.gz | ...` 或 python `gzip.open`

重新运行归档：`python code/test_match/archive_logs_to_f.py --days {days}`
（`--dry-run` 只算账）
"""
    (src / "README_ARCHIVE.md").write_text(txt, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="归档 match_results 旧 stderr 日志到 F 盘")
    ap.add_argument("--days", type=int, default=7, help="最近多少天之内不动（默认 7）")
    ap.add_argument("--dry-run", action="store_true", help="只显示可清理空间，不移动/不删除")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    cut = datetime.now() - timedelta(days=args.days)

    files = [p for p in src.glob(PATTERN) if p.is_file() and
             datetime.fromtimestamp(p.stat().st_mtime) < cut]
    total = sum(p.stat().st_size for p in files)
    free_before = shutil.disk_usage(src).free
    print(f"  src={src}")
    print(f"  规则: 保留最近 {args.days} 天（cutoff {cut:%Y-%m-%d %H:%M}），更老的 {PATTERN} 归档")
    print(f"  命中: {len(files)} 个文件, {human(total)}")
    print(f"  D 盘剩余: {human(free_before)}")

    if args.dry_run:
        print(f"  [dry-run] 什么也没动。若清理，可回收 D 盘约 {human(total)}"
              f"（F 盘 gzip 后预计剩余约 {human(total / 8)}——经验值 8×）")
        return 0

    if not files:
        print("  没有需要归档的文件")
        return 0

    if not dst.exists():
        dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"  [1/2] 移动到 F 盘 …")
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda p: move_one(p, dst), files))
    moved = [r for r in res if r[0] == "moved"]
    moved_sz = sum(r[1] for r in moved)
    other = [r[0] for r in res if r[0] != "moved"]
    print(f"  移动 {len(moved)} 个 {human(moved_sz)}；异常/冲突 {len(other)}")

    print(f"  [2/2] 在 F 盘 gzip …")
    gz_files = [p for p in dst.glob(PATTERN) if p.is_file()]
    with ThreadPoolExecutor(max_workers=8) as ex:
        gres = list(ex.map(gzip_one, gz_files))
    ok = [r for r in gres if r[0] == "gz"]
    out_sz = sum(r[2] for r in ok)
    if ok:
        print(f"  压缩 {len(ok)} 个：{human(sum(r[1] for r in ok))} → {human(out_sz)}")
    else:
        print(f"  没有新压缩的（{len(gres)} 个待处理）")

    write_readme(src, len(moved), moved_sz, out_sz, args.days)
    free_after = shutil.disk_usage(src).free
    print(f"  完成，耗时 {time.time()-t0:.0f}s。D 盘剩余 {human(free_before)} → {human(free_after)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
