"""PPO v3 · **类头热启动**（D-M2-5）—— 用**现役搜索实际选类的分布**初始化类头 bias。

## 为什么

M1 实测：随机初始化的类头近似**均匀 over 合法类** ⇒ 20 多方差小的状态下它只会"建塔 ↔ 降级"空转
（建塔 24.5% ≈ 降级 23.2%），闪电只采到 **0.05%**、EMP 0 ⇒ **前几百个 iter 的 rollout 质量极差**
（而 PPO 只在"已采到的动作"上学，冷启动期的数据几乎白扔）。

## 数据源（唯一）

`training_history/collect_v3_full/*.replay.json`（**192 局**、`engine=cpp_native`、unified search）。
每局的 `steps[i]` 是 `{"round", "op0", "op1"}`，`op*` = 该座**实际执行**的 op 列表（空 = HOLD）
⇒ 用 `ppo_v3_pos._op_class`（BUILD→0、UPGRADE→目标子类型类号、DOWNGRADE→16、超武→17-20、
基地→21/22、空→23）映射到 24 类，**与 v3 的动作类同口径**。

## 两种计数口径（都报，主口径 = `op`）

| 口径 | 含义 | 用途 |
|---|---|---|
| `op`（**主**） | 每个 op 记一票；空 bundle 记 HOLD | 用尽全部信息（多 op bundle 里的每个动作都算"搜索想做的事"） |
| `first` | 每决策只取**第一个** op；空 = HOLD | 敏感性对照（多 op bundle 里"谁是主动作"是任意的） |

⚠️ **读这份分布时要知道**：现役搜索的 `BUILD 25.2% / DOWNGRADE 21.9%（per-decision）` 与 M1 随机
策略的 `24.5% / 23.2%` **几乎一样** ⇒ **"建拆空转"不是初始化造成的，部署的搜索也这样**（它的多 op
bundle 里 `[BUILD, DOWNGRADE]` 占 5330/13965 = 38%，即"拆塔凑钱再建"是一个**刻意的两步战术**）。
⇒ 热启动**不会**消灭空转，它做的是：把质量从"24 类平分"集中到"搜索真的会选的 5-6 类"。

## 软化

`p ∝ counts^{1/τ}`（τ=2 ⇒ 平方根软化，抑制 47% 的 HOLD 吃掉整个先验）、`floor = 1%`（任何类都留
1% 的探索质量，含 EMP/基地升级），归一再取 `bias = log p − mean(log p)`（中心化：`softmax` 不变，
但让 bias 量级与"近零初始权重"匹配，不和 class_head 的小随机权重打架）。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import (      # noqa: E402
    CLASS_SHORT, HOLD_CLS, NUM_CLASSES, _op_class)

DEFAULT_DUMP_DIR = _REPO_ROOT / "training_history" / "collect_v3_full"
TAU, FLOOR = 2.0, 0.01


def _ops_to_classes(ops: Sequence[Sequence[int]]) -> list[int]:
    """`[[op_type, arg0, arg1], ...]` ⇒ 类号列表（与 `available_classes`/`decode_action` 同口径）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    out: list[int] = []
    for t, a0, a1 in ops:
        op = Operation(OperationType(int(t)), int(a0), int(a1))
        c = _op_class(op)
        if c is None:
            raise ValueError(f"op {(t, a0, a1)} 映射不到 24 类（口径漂了？）")
        out.append(int(c))
    return out


def class_counts_from_replays(dump_dir: str | Path = DEFAULT_DUMP_DIR, *, mode: str = "op",
                              verbose: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """扫 192 个 `*.replay.json` ⇒ `(counts(24) int64, 读数 dict)`。

    `mode="op"`：每个 op 一票、空 bundle 记 HOLD；`mode="first"`：每决策只取第一个 op。
    """
    if mode not in ("op", "first"):
        raise ValueError(f"mode 只能是 op/first，收到 {mode!r}")
    files = sorted(glob.glob(str(Path(dump_dir) / "*.replay.json")))
    if not files:
        raise FileNotFoundError(f"{dump_dir} 里没有 *.replay.json")
    cnt = np.zeros(NUM_CLASSES, dtype=np.int64)
    n_dec = n_hold = n_multi = n_rounds = 0
    engines: set[str] = set()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        engines.add(str(d.get("engine")))
        for step in d.get("steps", []):
            n_rounds += 1
            for key in ("op0", "op1"):
                ops = step.get(key) or []
                n_dec += 1
                if not ops:
                    cnt[HOLD_CLS] += 1
                    n_hold += 1
                    continue
                if len(ops) > 1:
                    n_multi += 1
                cls = _ops_to_classes(ops)
                if mode == "first":
                    cnt[cls[0]] += 1
                else:
                    for c in cls:
                        cnt[c] += 1
    read: dict[str, Any] = {
        "mode": mode, "files": len(files), "decisions": n_dec, "rounds": n_rounds,
        "multi_op_decisions": n_multi, "engines": sorted(engines),
        "hold_pct": 100.0 * n_hold / max(n_dec, 1),
        "per_decision_pct": (100.0 * cnt / max(n_dec, 1)).round(3).tolist(),
        "counts": cnt.tolist(),
    }
    if verbose:
        print(f"[warm] {len(files)} 局 / {n_dec} 决策（{n_rounds} 回合）/ multi-op {n_multi}"
              f"（{100 * n_multi / max(n_dec, 1):.1f}%）/ engine {sorted(engines)}；"
              f"HOLD {read['hold_pct']:.2f}%", flush=True)
        for i, v in enumerate(cnt):
            if v:
                print(f"[warm]   {i:2d} {CLASS_SHORT[i]:<18} {int(v):7d}"
                      f"  {100 * v / max(n_dec, 1):5.2f}%", flush=True)
    return cnt, read


def prior_from_counts(counts: Sequence[float], *, tau: float = TAU, floor: float = FLOOR,
                      ) -> np.ndarray:
    """`p ∝ counts^{1/τ}` → 归一 → `floor` 托底 → 再归一（float64）。"""
    c = np.asarray(counts, dtype=np.float64)
    if c.shape != (NUM_CLASSES,):
        raise ValueError(f"counts 形状 {c.shape} ≠ ({NUM_CLASSES},)")
    p = np.power(np.maximum(c, 0.0), 1.0 / float(tau))
    if p.sum() <= 0:
        raise ValueError("counts 全零")
    p = p / p.sum()
    p = np.maximum(p, float(floor))
    return p / p.sum()


def bias_from_prior(prior: Sequence[float]) -> np.ndarray:
    """`bias = log p − mean(log p)`（中心化：不改变 softmax，但量级与"近零初始权重"匹配）。"""
    logp = np.log(np.asarray(prior, dtype=np.float64))
    return logp - logp.mean()


def warm_start_class_head(policy: Any, prior: Sequence[float] | None = None, *,
                          counts: Sequence[float] | None = None, **kw) -> dict[str, Any]:
    """把 `policy.class_head.bias` 设成 `bias_from_prior(prior)`（**权重保持小随机**）。"""
    if prior is None:
        if counts is None:
            raise ValueError("prior 与 counts 至少给一个")
        prior = prior_from_counts(counts, **kw)
    bias = bias_from_prior(prior)
    head = policy.class_head
    if int(head.bias.numel()) != NUM_CLASSES:
        raise ValueError(f"class_head.bias 长度 {head.bias.numel()} ≠ {NUM_CLASSES}")
    with torch.no_grad():
        head.bias.copy_(torch.as_tensor(bias, dtype=head.bias.dtype))
    return {"prior": np.asarray(prior, dtype=np.float64).tolist(),
            "bias": bias.tolist(),
            "top": sorted(((float(p), CLASS_SHORT[i]) for i, p in enumerate(prior)),
                          reverse=True)[:8]}


def load_or_compute(dump_dir: str | Path = DEFAULT_DUMP_DIR, *, mode: str = "op",
                    cache: str | Path | None = None, verbose: bool = True,
                    ) -> tuple[np.ndarray, dict[str, Any]]:
    """带 JSON 缓存（192 局 ~30 MB 的解析约 10 s；缓存后 0 s）。"""
    cache_p = Path(cache) if cache else (Path(dump_dir) / f"class_counts_{mode}.json")
    if cache_p.exists():
        with open(cache_p, encoding="utf-8") as fh:
            blob = json.load(fh)
        cnt = np.asarray(blob["counts"], dtype=np.int64)
        if verbose:
            print(f"[warm] 读缓存 {cache_p}（{blob.get('files')} 局 / mode={mode}）", flush=True)
        return cnt, blob
    cnt, read = class_counts_from_replays(dump_dir, mode=mode, verbose=verbose)
    try:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_p, "w", encoding="utf-8") as fh:
            json.dump(read, fh, ensure_ascii=False, indent=1)
        if verbose:
            print(f"[warm] 计数已缓存 → {cache_p}", flush=True)
    except Exception as exc:                        # noqa: BLE001 —— 缓存失败不影响训练
        print(f"[warm] ⚠️ 缓存写失败（{exc}），不影响训练", file=sys.stderr, flush=True)
    return cnt, read


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 · 类头热启动统计（D-M2-5）")
    ap.add_argument("--dump-dir", default=str(DEFAULT_DUMP_DIR))
    ap.add_argument("--mode", default="op", choices=("op", "first"))
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--json", default="", help="把 counts/prior/bias 写成 JSON")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                           # noqa: BLE001
            pass
    cnt, read = load_or_compute(args.dump_dir, mode=args.mode)
    prior = prior_from_counts(cnt, tau=args.tau, floor=args.floor)
    bias = bias_from_prior(prior)
    print(f"\n[warm] τ={args.tau} floor={args.floor} ⇒ 先验 / bias（softmax 后即初始策略）：", flush=True)
    for i in np.argsort(-prior):
        print(f"[warm]   {i:2d} {CLASS_SHORT[int(i)]:<18} p={prior[i]:.4f}"
              f"  bias={bias[i]:+.4f}  (counts={int(cnt[i])})", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({**read, "tau": args.tau, "floor": args.floor,
                       "prior": prior.tolist(), "bias": bias.tolist()}, fh,
                      ensure_ascii=False, indent=1)
        print(f"[warm] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
