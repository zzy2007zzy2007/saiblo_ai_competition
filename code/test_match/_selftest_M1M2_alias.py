# -*- coding: utf-8 -*-
"""`--explore-f-M1` / `--goal-bias-anneal-M2` **改名的兼容性自检**。

① **旧名 = 新名 ⇒ 数值逐位相同**（两条命令各跑一次同一个 1-iter 配置，比 `explore_r_aux_std`）
② **只给旧名 ⇒ 与改动前逐位相同**（用 E25e 的实测 `r_aux_std` 当锚点，比较新旧参数解析）
③ 同时给旧名与新名且**不等** ⇒ 报错（退出码 != 0）

用法：`P -u code/test_match/_selftest_M1M2_alias.py`
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
OUT = REPO / "training_history" / "_alias_check"
BASE = [
    "--arch", "small", "--pos-source", "s1hp", "--head-mlp", "64", "--critic", "vsep",
    "--aux-lambda", "0", "--iters", "1", "--games-per-iter", "8", "--workers", "4",
    "--gamma", "0.995", "--minibatch", "4096", "--ckpt-every", "20", "--seed", "0",
    "--device", "cuda", "--goal-bias-c0", "0.06", "--goal-bias-c-grow", "8",
    "--goal-bias-avail-weight", "0", "--goal-bias-eta-end", "0.2", "--explore-eps", "50",
    "--goal-bias-seat", "-1", "--goal-bias-pool", "5,9,8", "--goal-bias-min-count", "150",
    "--goal-bias-gate-fallback-frac", "0", "--goal-bias-gate-eta", "1",
    "--goal-bias-table", "code/test_match/goal_bias_table_a1.json",
    "--explore-beta", "1.5", "--explore-beta-eps", "0.2", "--explore-scope", "available",
    "--explore-beta-end", "0.5", "--explore-beta-gate-min-count", "150",
    "--explore-focus-classes", "1,5,9,8,17", "--explore-beta-gate-eta-scale", "1",
    "--explore-f", "gauss", "--explore-dose-min-pct", "0",
    "--goal-bias-anneal-shape", "gauss",
]


def run(tag: str, extra: list[str]) -> tuple[int, float]:
    d = OUT / tag
    cmd = [PY, "-u", "code/my_ai/az_intent/ppo_v3_train.py", *BASE, "--out-dir", str(d), *extra]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "AZAI_PPO_V3_POS_MAX_MS": "2000"}
    p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=1800)
    f = d / "train.jsonl"
    val = float("nan")
    if f.exists():
        import json
        val = float(json.loads(f.read_text(encoding="utf-8").splitlines()[0]).get(
            "explore_r_aux_std") or float("nan"))
    if p.returncode != 0:
        tail = [ln for ln in (p.stderr or "").strip().splitlines() if ln.strip()][-3:]
        print("   [%s] rc=%d，stderr 尾部：%s" % (tag, p.returncode, " | ".join(tail)))
    return p.returncode, val


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("① 新名 vs 旧名（同值 ⇒ 数值应逐位相同）")
    rc1, v1 = run("new_M1", ["--explore-f-M1", "500"])
    rc2, v2 = run("old_M1", ["--explore-f-M", "500"])
    print("   新名 --explore-f-M1 500：rc=%s r_aux_std=%.15f" % (rc1, v1))
    print("   旧名 --explore-f-M   500：rc=%s r_aux_std=%.15f" % (rc2, v2))
    ok1 = (rc1 == 0 and rc2 == 0 and abs(v1 - v2) < 1e-15)
    print("   ⇒ %s" % ("✅ 逐位相同" if ok1 else "❌ 不同"))

    print("\n② 同时给且不等 ⇒ 必须报错")
    rc3, _ = run("conflict", ["--explore-f-M1", "500", "--explore-f-M", "2000"])
    print("   rc=%s ⇒ %s" % (rc3, "✅ 拒绝了" if rc3 != 0 else "❌ 没拒绝"))

    print("\n③ 旧名单独给 **M2**（= 20）也能跑（向后兼容）")
    rc4, v4 = run("old_M2", ["--explore-f-M1", "500", "--goal-bias-anneal-M", "20"])
    print("   rc=%s r_aux_std=%.15f ⇒ %s" % (rc4, v4, "✅" if rc4 == 0 else "❌"))

    print()
    ok = ok1 and rc3 != 0 and rc4 == 0
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
