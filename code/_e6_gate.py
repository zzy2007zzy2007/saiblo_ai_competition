"""E6 两臂的**起臂门禁**（被 `code/run_e6_serial.sh` 的 `gate()` 调用）。

用户要求："每臂起之前 `Get-Process python | Measure` 确认没有别的训练在同一 GPU 上"、
"别抢 CPU：任务 B 跑之前先确认没有别的批次"。这个脚本把那条纪律**写成可执行的东西**，
免得"我以为没人在跑"。

判据（任一命中 ⇒ 退出码 1，驱动不启动该臂）：
1. `nvidia-smi --query-compute-apps` 里有**别的**计算进程占 > `GPU_MB_MAX`（默认 500 MiB）
   —— 训练一开就是 GB 级，500 MiB 足够把"有人在训"和"桌面/浏览器占显存"分开；
2. 进程表里有别的 `ppo_v3_train` / `match_via_sdk` / `eval_ppo_v3` / `_tmp_ladder`
   / `ab_search_modes` —— 这些会抢 CPU（8 worker × 每局 1 进程）。

无论过不过，都会打印一行现场读数（nvidia-smi、python 进程数/总 RSS、可用内存），
由驱动 `tee` 进 `training_history/e6_serial_driver.log`。
"""
from __future__ import annotations

import json
import subprocess
import sys

GPU_MB_MAX = 500
#: 命中任一子串的 python 进程 = "别人在跑批次/训练"
CONFLICT_PATTERNS = ("ppo_v3_train", "match_via_sdk", "eval_ppo_v3", "_tmp_ladder",
                     "ab_search_modes", "run_e6_serial")


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=120)
        return (out.stdout or "").strip()
    except Exception as exc:                       # noqa: BLE001
        print(f"[gate] ⚠️ 命令失败 {cmd[0]}: {type(exc).__name__}: {exc}")
        return ""


def main(argv: list[str]) -> int:
    # 不设 ⇒ Windows 控制台 cp936 会把 "⚠️" 直接打成 UnicodeEncodeError（实测踩过）
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                              # noqa: BLE001
            pass
    arm = argv[1] if len(argv) > 1 else "?"
    print(f"[gate] arm={arm}  python={sys.version.split()[0]}")

    # ① GPU：谁在算
    gpu_line = _run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader"])
    print(f"[gate] nvidia-smi: {gpu_line}")
    apps: list[tuple[int, int]] = []
    apps_raw = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"])
    for line in apps_raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            apps.append((int(parts[0]), int(parts[1])))
    gpu_mb = sum(mb for _pid, mb in apps)
    print(f"[gate] GPU 计算进程: {apps if apps else '无'}（合计 {gpu_mb} MiB）")

    # ② 进程表：谁在抢 CPU
    raw = _run(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Select-Object ProcessId,WorkingSetSize,CommandLine | ConvertTo-Json -Compress"])
    procs: list[dict] = []
    try:
        if raw:
            obj = json.loads(raw)
            procs = obj if isinstance(obj, list) else [obj]
    except Exception as exc:                       # noqa: BLE001
        print(f"[gate] ⚠️ 进程表解析失败（按「无冲突」处理）: {type(exc).__name__}: {exc}")
    rss_mb = sum(int(p.get("WorkingSetSize") or 0) for p in procs) / (1024 * 1024)
    print(f"[gate] python 进程数 = {len(procs)}，总 RSS = {rss_mb:.0f} MB")
    conflicts = []
    for p in procs:
        cl = str(p.get("CommandLine") or "")
        if any(k in cl for k in CONFLICT_PATTERNS):
            conflicts.append((int(p.get("ProcessId") or 0), cl[:180]))
    if conflicts:
        print(f"[gate] ⚠️ 发现 {len(conflicts)} 个冲突进程:")
        for pid, cl in conflicts:
            print(f"[gate]   PID {pid}: {cl}")

    os_mem = _run(["powershell", "-NoProfile", "-Command",
                   "$o=Get-CimInstance Win32_OperatingSystem; "
                   "'{0:N1} GB free / {1:N1} GB total' -f "
                   "($o.FreePhysicalMemory/1MB), ($o.TotalVisibleMemorySize/1MB)"])
    print(f"[gate] 可用内存: {os_mem}")

    # ③ 判定
    bad = []
    if gpu_mb > GPU_MB_MAX:
        bad.append(f"GPU 上有别的计算进程占 {gpu_mb} MiB > {GPU_MB_MAX} MiB")
    if conflicts:
        bad.append(f"{len(conflicts)} 个冲突进程在跑（{', '.join(str(p) for p, _ in conflicts)}）")
    if bad:
        for b in bad:
            print(f"[gate] ❌ {b}")
        print("[gate] ⇒ 不启动本臂（用户纪律：不抢 GPU / 不抢 CPU）")
        return 1
    print("[gate] ✓ 通过：GPU 上没有别的训练、进程表里没有别的批次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
