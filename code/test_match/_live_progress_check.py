"""`live.json` 端到端冒烟：
1) 手写一个 live.json 到某个已有 run 里 → `/api/progress` 返回 `live`（phase/done/total）；
2) 过期（ts 很旧）⇒ 返回 null（不显示旧数字）；
3) 语法/字段损坏 ⇒ 返回 null（不 500）；
4) 真跑一个 1 iter × 2 局的最小训练，**在跑的过程中**轮询 live.json，确认 done 会从 0 递增；
5) 清掉临时文件与临时 run。
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "code")
import check_progress as cp  # noqa: E402
import check_progress_web as cw  # noqa: E402

BASE = "http://127.0.0.1:8770"
TARGET = cp.HIST / "ppo_v3_e3_long"          # 只借它的目录来放 live.json（不被训练改动）
FAKE = cp.HIST / "_tmp_live_smoke"
PY = sys.executable


def http(path):
    with urllib.request.urlopen(BASE + path, timeout=20) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def write_live(run: Path, **kw):
    (run / "live.json").write_text(json.dumps(kw), encoding="utf-8")


def main():
    ok = True
    live = TARGET / "live.json"
    try:
        # 1) 正常
        write_live(TARGET, phase="rollout", iter=7, done=12, total=32, elapsed_s=68.2,
                   eta_s=40.5, decisions=9000, ts=time.time())
        code, d = http("/api/progress?run=ppo_v3_e3_long")
        L = d.get("live") or {}
        good = code == 200 and L.get("phase") == "rollout" and L.get("done") == 12 and L.get("total") == 32
        print(("  PASS  " if good else "  FAIL  ") + f"live 正常返回：{L}")
        ok &= good

        # 2) 过期：把**文件 mtime 往回拨** 600 s（真实场景就是训练停了很久，文件不再更新）
        write_live(TARGET, phase="rollout", iter=7, done=12, total=32, ts=time.time() - 600)
        old = time.time() - 600
        os.utime(TARGET / "live.json", (old, old))
        code, d = http("/api/progress?run=ppo_v3_e3_long")
        good = code == 200 and d.get("live") is None
        print(("  PASS  " if good else "  FAIL  ") + f"mtime 600s 前 ⇒ live=None：{d.get('live')}")
        ok &= good

        # 2b) **100 s 没更新 ⇒ 仍然显示**（阈值 180 s；以前 90 s 会把卡片闪没，正是用户报的现象）
        write_live(TARGET, phase="rollout", iter=7, done=12, total=32, ts=time.time() - 100)
        old = time.time() - 100
        os.utime(TARGET / "live.json", (old, old))
        code, d = http("/api/progress?run=ppo_v3_e3_long")
        L = d.get("live") or {}
        good = code == 200 and L.get("done") == 12
        print(("  PASS  " if good else "  FAIL  ") +
              f"100 s 没更新仍显示（阈值 180 s）：age={L.get('age_s')}")
        ok &= good

        # 2c) `phase=idle` ⇒ 不显示（训练自己说"这轮结束了"）
        write_live(TARGET, phase="idle", iter=7, done=32, total=32, ts=time.time())
        code, d = http("/api/progress?run=ppo_v3_e3_long")
        good = code == 200 and d.get("live") is None
        print(("  PASS  " if good else "  FAIL  ") + f"phase=idle ⇒ live=None：{d.get('live')}")
        ok &= good

        # 3) 坏文件
        (TARGET / "live.json").write_text("{not json", encoding="utf-8")
        code, d = http("/api/progress?run=ppo_v3_e3_long")
        good = code == 200 and d.get("live") is None
        print(("  PASS  " if good else "  FAIL  ") + f"坏 json ⇒ 200 且 live=None（实际 {code}）")
        ok &= good

        # 3b) **心跳**：Tracker 活着但一直不 advance，文件也必须保持新鲜（否则卡片会"闪没"）
        from my_ai.az_intent import live_progress as LP  # noqa: E402
        hb = TARGET / "live.json"
        tr = LP.Tracker(hb, iter=9, total=64, beat_s=0.4)
        time.sleep(0.2)
        m0 = hb.stat().st_mtime
        time.sleep(1.6)
        m1 = hb.stat().st_mtime
        age = time.time() - m1
        good = m1 > m0 and age < 1.0
        print(("  PASS  " if good else "  FAIL  ") +
              f"心跳：1.6 s 内 mtime 前进了 {round(m1 - m0, 2)}s，文件 age={round(age, 2)}s（<1）")
        ok &= good
        tr.finish("assemble")
        good = json.loads(hb.read_text(encoding="utf-8")).get("phase") == "assemble"
        print(("  PASS  " if good else "  FAIL  ") + "finish() 写入 phase=assemble 并停心跳")
        ok &= good
    finally:
        live.unlink(missing_ok=True)

    # 4) 真跑最小训练，过程中轮询 live.json
    if FAKE.exists():
        shutil.rmtree(FAKE)
    cmd = [PY, "-u", "code/my_ai/az_intent/ppo_v3_train.py", "--arch", "small",
           "--pos-source", "s1hp", "--head-mlp", "64", "--critic", "vsep", "--aux-lambda", "0",
           "--iters", "1", "--games-per-iter", "4", "--workers", "4", "--gamma", "0.98",
           "--minibatch", "512", "--ckpt-every", "1", "--seed", "0",
           "--out-dir", str(FAKE)]
    env = {"AZAI_PPO_V3_POS_MAX_MS": "3000", "PYTHONIOENCODING": "utf-8"}
    e = dict(os.environ)
    e.update(env)
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=e)
    seen = []
    t0 = time.time()
    try:
        while p.poll() is None and time.time() - t0 < 180:
            f = FAKE / "live.json"
            if f.is_file():
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                    seen.append((d.get("phase"), d.get("done"), d.get("total")))
                except ValueError:
                    pass
            time.sleep(0.5)
    finally:
        if p.poll() is None:
            p.kill()
    phases = {s[0] for s in seen}
    all_done = [s[1] for s in seen if isinstance(s[1], int)]
    distinct = sorted({d for d in all_done if d > 0})
    good = (bool(seen) and "rollout" in phases and all_done == sorted(all_done)
            and len(distinct) >= 2)
    print(("  PASS  " if good else "  FAIL  ") +
          f"真跑过程中 live.json 递增：{len(seen)} 个状态，phase={sorted(phases)}，"
          f"done 出现过的值={sorted(set(all_done))}（要求 ≥2 个正的中间值）")
    if seen:
        print("        样例：", seen[:3], "…", seen[-2:])
    ok &= good
    if FAKE.exists():
        shutil.rmtree(FAKE)
    print("\n结论:", "全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
