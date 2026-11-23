"""在指定的 ckpt 落盘后**按 PID 停掉**正在跑的那一臂（用户 2026-11-23 要求：E6 两臂从 120 砍到 80）。

为什么需要它：`--iters 120` 是 E6a 启动时写进进程参数的，**没法中途改**；而用户在
18:19 决定"两臂都只跑到 80 iter 就够（β 半衰期 30 iter ⇒ 34 个半衰期后奖励已掉到峰值 16%）"。
E6a 的 `--ckpt-every 10` 会在跑完第 80 个 iter 时落盘 `iter0080.pt` ⇒ 本脚本等这个文件
**写完**（大小连续两次采样不变）再杀 python ⇒ 数据正好 80 个 iter（`train.jsonl` 的 iter 0..79）。

纪律（都是踩过的坑）：
* **只按 PID 杀**（从进程表里挑 `python.exe` 且命令行同时含 `ppo_v3_train.py` 与目标 out-dir），
  **绝不**按镜像名/通配符批量杀 —— 本机常有别人的对局/训练；
* 等**文件大小稳定**再杀（torch.save 期间文件已存在但没写完；杀了也没事，但会留下坏 ckpt）；
* 杀之前再确认一次"这个 python 的 out-dir 就是目标"，避免杀错臂（E6a/E6b 的 out-dir 不同）。

用法：
    python code/_e6_stop_at.py --out-dir training_history/ppo_v3_e6a_scratch_noexplore \
        --ckpt iter0080.pt [--dry-run] [--deadline-hours 8]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = REPO / "training_history" / "e6_serial_driver.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [stop-at] {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=120)
        return (out.stdout or "").strip()
    except Exception as exc:                                 # noqa: BLE001
        log(f"⚠️ 命令失败 {cmd[0]}: {type(exc).__name__}: {exc}")
        return ""


def procs_for(out_dir: str) -> list[tuple[int, str]]:
    """命令行同时含 `ppo_v3_train.py` 与该 out-dir 的 python 进程（精确到臂）。"""
    raw = _run(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"])
    out: list[tuple[int, str]] = []
    if not raw:
        return out
    try:
        obj = json.loads(raw)
    except Exception:                                        # noqa: BLE001
        return out
    for p in (obj if isinstance(obj, list) else [obj]):
        cl = str(p.get("CommandLine") or "")
        if "ppo_v3_train.py" in cl and out_dir in cl:
            out.append((int(p.get("ProcessId") or 0), cl))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="等某个 ckpt 落盘后按 PID 停掉那一臂")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", required=True, help="例如 iter0080.pt")
    ap.add_argument("--dry-run", action="store_true", help="只报告会杀谁，不真杀")
    ap.add_argument("--deadline-hours", type=float, default=8.0)
    ap.add_argument("--poll-s", type=float, default=15.0)
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                    # noqa: BLE001
            pass

    target = (REPO / args.out_dir / args.ckpt).resolve()
    _rel = args.out_dir.replace("\\", "/").strip("/")
    if not _rel.startswith("training_history/"):
        _rel = f"training_history/{_rel}"
    log(f"armed：等 {target} 写完，然后停掉 out-dir 含 `{_rel}` 的 ppo_v3_train 进程"
        f"（dry_run={args.dry_run}）")
    deadline = time.time() + float(args.deadline_hours) * 3600.0
    last_size = -1
    stable_at = 0.0
    while True:
        if target.is_file():
            size = target.stat().st_size
            if size > 0 and size == last_size:
                # 连续两次采样大小一致 ⇒ 写完了（torch.save 一次性写，间隔 15 s 足够）
                stable_at = time.time()
                break
            last_size = size
        if time.time() >= deadline:
            log(f"❌ 等满 {args.deadline_hours} h 仍未看到 {target.name} ⇒ 放弃（不杀任何进程）")
            return 1
        time.sleep(float(args.poll_s))

    log(f"✓ {target.name} 已稳定（{last_size / 1024:.0f} KB，{time.strftime('%H:%M:%S', time.localtime(stable_at))}）"
        f"⇒ 开始按 PID 停臂")
    victims = procs_for(_rel)
    if not victims:
        log("⚠️ 没找到匹配的 python 进程（可能已经自己退出）⇒ 什么都不做")
        return 0
    for pid, cl in victims:
        log(f"  目标 PID {pid}: {cl[:150]}")
        if args.dry_run:
            log("  （dry-run ⇒ 不杀）")
            continue
        r = _run(["powershell", "-NoProfile", "-Command",
                  f"Stop-Process -Id {pid} -Force; if ($?) {{ 'killed' }}"])
        log(f"  停 PID {pid} ⇒ {r or '（无输出）'}")
    time.sleep(3.0)
    left = procs_for(_rel)
    if left:
        log(f"⚠️ 仍有 {len(left)} 个匹配进程存活: {[p for p, _ in left]}")
        return 2
    log("✓ 该臂已停（0 个匹配进程存活）；run_logged 会记一条非零 rc 的 experiment_log，"
        "按「主动停在 iter80」读")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
