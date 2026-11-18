"""PPO v3 · **策略探针 CLI**：在固定 128 dp 探针集上看策略分布（HOLD / 闪电 有没有真的升高）。

核心实现在 `code/my_ai/az_intent/ppo_v3_probe.py`（训练主循环每个 iter 也会调它）；
本文件只做"建探针集 / 测某个 ckpt / 对比两个"的 CLI。

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_ppo_v3_policy.py --make-probe            # 生成 probe128.npz（重放 192 局）
$P code/test_match/probe_ppo_v3_policy.py --warm-head             # 热启动后的初始头（确定性重建）
$P code/test_match/probe_ppo_v3_policy.py --probe training_history/ppo_v3_m2a_v2/iter0005.pt
$P code/test_match/probe_ppo_v3_policy.py --diff warm training_history/ppo_v3_m2a_v2/iter0005.pt
```

⚠️ **别把探针与 `class_hist` 混为一谈**：`class_hist` 是**实际采样**（受合法集/探索/局面漂移影响），
探针是**固定局面下的策略分布** ⇒ 两个都要报，互相校验。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import NUM_CLASSES, Policy                       # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                    # noqa: E402
    DOWNGRADE_CLS, HOLD_CLS, BUILD_CLS, class_semantics)
from my_ai.az_intent.ppo_v3_probe import (                                  # noqa: E402
    DUMP_DIR, PROBE_NPZ, load_probe, make_probe, probe_policy)
from my_ai.az_intent.ppo_v3_warm import warm_start_class_head               # noqa: E402


def warm_head_policy(ckpt: str, *, mode: str = "op", tau: float = 2.0, floor: float = 0.01,
                     device: str = "cpu") -> Policy:
    """**确定性重建**训练里的"热启动初始头"（与 `ppo_v3_train.py` 调的是同一个函数）。"""
    pol = Policy(ckpt_path=ckpt, warm_start=True, head_stats=True, seed=0, device=device)
    blob = json.loads((DUMP_DIR / f"class_counts_{mode}.json").read_text(encoding="utf-8"))
    warm_start_class_head(pol, counts=np.asarray(blob["counts"]), tau=tau, floor=floor)
    pol.eval()
    return pol


def policy_from_path(path: str, *, device: str = "cpu") -> tuple[Policy, dict]:
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    return load_ckpt(path, device=device)


def print_table(tag: str, res: dict[str, Any]) -> None:
    m = res["metrics"]
    print(f"\n[probe] {tag}（{res['n_probe']} dp；可用类均值 {res['summary']['avail_mean']:.2f}）",
          flush=True)
    print(f"[probe] {'类':>3} {'名字':<18} {'n_legal':>7} {'mean_logit':>10} "
          f"{'P|legal':>8} {'P(all)':>8}", flush=True)
    for c in range(NUM_CLASSES):
        d = m[c]
        mark = " ★" if c in (HOLD_CLS, 17, DOWNGRADE_CLS, BUILD_CLS) else ""
        print(f"[probe] {c:>3} {d['name']:<18} {d['n_legal']:>7} {d['mean_logit']:>10.3f} "
              f"{d['mean_prob_given_legal']:>8.4f} {d['mean_prob_all']:>8.4f}{mark}", flush=True)


def print_diff(tag_a: str, tag_b: str, a: dict[str, Any], b: dict[str, Any], *,
               top: int = 8) -> dict[int, float]:
    """`Δmean_prob_given_legal = b − a`，按 |Δ| 排序；**重点标注 HOLD(23) 与 闪电(17)**。"""
    deltas = {c: b["metrics"][c]["mean_prob_given_legal"] - a["metrics"][c]["mean_prob_given_legal"]
              for c in range(NUM_CLASSES)}
    order = sorted(deltas, key=lambda c: -abs(deltas[c]))
    print(f"\n[probe] Δmean_prob_given_legal（{Path(tag_b).name} − {tag_a}），按 |Δ| 前 {top}：",
          flush=True)
    print(f"[probe] {'类':>3} {'名字':<18} {'ΔP|legal':>9} {'Δlogit':>9} "
          f"{'P|legal(前)':>12} {'P|legal(后)':>12}", flush=True)
    for c in order[:top]:
        da = b["metrics"][c]["mean_logit"] - a["metrics"][c]["mean_logit"]
        print(f"[probe] {c:>3} {class_semantics(c):<18} {deltas[c]:>+9.4f} {da:>+9.3f} "
              f"{a['metrics'][c]['mean_prob_given_legal']:>12.4f} "
              f"{b['metrics'][c]['mean_prob_given_legal']:>12.4f}", flush=True)
    for c, mark in ((HOLD_CLS, "HOLD"), (17, "闪电"), (DOWNGRADE_CLS, "降级"), (BUILD_CLS, "建塔")):
        print(f"[probe] ★ {mark:<6} ΔP|legal = {deltas[c]:+.4f}"
              f"（{a['metrics'][c]['mean_prob_given_legal']:.4f} → "
              f"{b['metrics'][c]['mean_prob_given_legal']:.4f}）", flush=True)
    return deltas


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 · 策略探针（固定 128 dp 上的策略分布）")
    ap.add_argument("--make-probe", action="store_true", help="重新生成探针集（重放 192 局）")
    ap.add_argument("--probe", nargs="*", default=[], help="要测的 ckpt（可多个）")
    ap.add_argument("--warm-head", action="store_true", help="测「热启动后的初始头」（确定性重建）")
    ap.add_argument("--diff", nargs=2, default=[], metavar=("A", "B"),
                    help="对比两个（'warm' 或 ckpt 路径）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"))
    ap.add_argument("--npz", default=str(PROBE_NPZ))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--json", default="", help="把结果写成 JSON")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    if args.make_probe or not Path(args.npz).exists():
        make_probe(args.npz)
    probe = load_probe(args.npz)
    results: dict[str, Any] = {}

    def _load(tag: str) -> dict[str, Any]:
        if tag == "warm":
            pol = warm_head_policy(args.ckpt, device=args.device)
            name = "warm-head（热启动后的初始头）"
        else:
            pol, _meta = policy_from_path(tag, device=args.device)
            name = Path(tag).name
        res = probe_policy(pol, probe, device=args.device)
        results[tag] = res
        print_table(name, res)
        return res

    if args.diff:
        a, b = _load(args.diff[0]), _load(args.diff[1])
        print_diff(args.diff[0], args.diff[1], a, b, top=int(args.top))
    else:
        if args.warm_head:
            _load("warm")
        for tag in args.probe:
            _load(tag)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"[probe] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
