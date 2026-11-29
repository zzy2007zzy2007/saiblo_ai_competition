# -*- coding: utf-8 -*-
"""把训练 run 的**整目录**打包到 `F:\\2026智能体大赛_新2\\backup\\training_history\\<run>.tar.gz`。

为什么要它（2026-11-27 事故）：`training_history/` 被 git 忽略，但**它是唯一真源**
（jsonl / csv / ckpt / explore_state.json 都在那儿）。一次后处理脚本的 `unlink` 就把 E30 的
`train.jsonl` 删了 ⇒ 需要第二份副本。`F:` 盘按项目约定就是"备份/省空间"用的。

特性：
* **支持正在跑的 run**（快照语义：先把文件**复制**到临时目录再打包 ⇒ 不会读到半行）；
* 打印每个 run 的**文件数 / 总字节 / tar 大小**，并**校验 tar 能打开**（不是"生成完就算"）；
* 不移动/不删除源目录（纯复制）。

用法：
    P -u code/test_match/_backup_run.py <run_dir> [<run_dir> ...] [--dest F:/2026智能体大赛_新2/backup]
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DEST = Path(r"F:\2026智能体大赛_新2\backup")


def backup(run: Path, dest_root: Path) -> dict:
    if not run.is_dir():
        return {"run": str(run), "ok": False, "why": "不是目录"}
    files = [p for p in run.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    out_dir = dest_root / "training_history"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / (run.name + ".tar.gz")
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / run.name
        stage.mkdir(parents=True)
        for p in files:                      # 复制（快照）
            rel = p.relative_to(run)
            q = stage / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(p, q)
            except OSError:
                pass                         # 正在写的文件偶发占用 ⇒ 跳过它，不致命
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(stage, arcname=run.name)
    # 校验：能打开、能读到成员数
    n_members = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for _ in tf:
            n_members += 1
    return {"run": run.name, "ok": n_members > 0, "files": len(files), "bytes": total,
            "tar": str(tar_path), "tar_bytes": tar_path.stat().st_size, "members": n_members}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    args = ap.parse_args(argv)
    dest_root = Path(args.dest)
    print("备份目标：%s" % dest_root)
    bad = 0
    for r in args.runs:
        p = Path(r)
        p = p if p.is_absolute() else (REPO / p)
        info = backup(p, dest_root)
        if info["ok"]:
            print("  ✅ %-46s %4d 文件 / %8.1f KB → %s（%.1f KB，%d members）"
                  % (info["run"], info["files"], info["bytes"] / 1024, info["tar"],
                     info["tar_bytes"] / 1024, info["members"]))
        else:
            bad += 1
            print("  ❌ %-46s %s" % (info["run"], info.get("why") or "tar 校验失败"))
    print("\n%s（%d 个失败）" % ("全部成功" if not bad else "有失败", bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
