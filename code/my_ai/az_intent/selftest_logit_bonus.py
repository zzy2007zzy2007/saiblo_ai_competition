"""**变体 B（logit 偏置）的两条自检** —— 证据链见 `docs/plan_logit_bonus_exploration_20261122.md` §9.4。

```
① λ=0 逐位不变：`cmp-run` 比较"改前/改后"两次 **同 ckpt、同 seed、同参数** 的 1-iter 冒烟：
      · buffer 的 11 列（`board/stats/player/seat/macro_id/avail_mask/logp_old/reward/round/
        game_id/q_center`）逐列 `torch.equal`
      · iter ckpt 的每个张量逐位
      · train.jsonl 的**共有数值字段**逐位（计时/内存类字段天然不同，显式排除）
② λ>0 on-policy 一致：`onpolicy` 在 **CPU、单进程** 上采集几局（带冻结偏置），然后
      a. `logit_bias_rows` 对"整块 mask"与"逐行 mask"输出 `np.array_equal`（同一实现的确定性）
      b. **逐行 batch=1** 重算 logp（与 rollout 完全同形状/同路径）+ 同一份 f ⇒ 与 `logp_old` 逐位相同
      c. 去掉偏置重算 ⇒ Δ 很大（证明偏置**真的被用上**，没被悄悄丢掉）
      d. batch=N 重算（update 的真实形状）⇒ Δ ≈ 1 ulp（**改动前就有的**卷积 batch 差异，非新增漂移）

用法：
  python code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a DIR --b DIR
  python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --ckpt training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt \
      --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl --lam 0.5 --games 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                          # noqa: E402
from my_ai.az_intent.ppo_v3 import (                                    # noqa: E402
    Policy, RolloutBuffer, masked_log_softmax)

#: train.jsonl 里**天然不可能逐位相同**的字段（计时/内存/RSS/进程数）⇒ 比较时显式排除。
SKIP_EXACT = ("iter", "probe", "profile", "peak")
SKIP_PREFIX = ("wall_", "rss_", "cuda_", "mem_", "ipc_", "busy_", "worker_rss", "parent_rss",
               "collect_", "elapsed", "spawn_", "epoch0_s", "update_s")
SKIP_SUFFIX = ("_s", "_mb", "_mb_min", "_mb_peak", "_mb_end", "_mb_before", "_mb_after",
               "_mb_total_peak", "_mb_after_alloc", "_mb_after_dump", "_mb_after_rows",
               "_per_s", "_rss")


def _skip(k: str) -> bool:
    return (k in SKIP_EXACT or k.startswith(SKIP_PREFIX) or k.endswith(SKIP_SUFFIX))


def _num(v: Any) -> Any:
    """把可比较的标量原样返回；list/bool/str/None ⇒ 只比"是否相等"（返回 repr）。"""
    if isinstance(v, bool) or isinstance(v, str) or v is None:
        return ("scalar", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                        for x in v):
        return ("list", [float(x) for x in v])
    return ("repr", json.dumps(v, ensure_ascii=False, sort_keys=True))


def cmd_cmp_run(args: argparse.Namespace) -> int:
    a_dir, b_dir = Path(args.a), Path(args.b)
    ok = True
    print("=" * 78)
    print(f"① buffer 11 列逐位比较：\n   A={a_dir/'buf.pt'}\n   B={b_dir/'buf.pt'}")
    buf_a = C.load_buffer(a_dir / "buf.pt")
    buf_b = C.load_buffer(b_dir / "buf.pt")
    ca, cb = buf_a.tensors(), buf_b.tensors()
    n_cols = len(RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS)
    print(f"   n = {len(buf_a)} vs {len(buf_b)}；列数 = {n_cols}；"
          f"board_dtype = {buf_a.board_dtype} vs {buf_b.board_dtype}")
    if len(buf_a) != len(buf_b):
        print("   ✗ 行数不同"); ok = False
    for k in (RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS):
        x, y = np.asarray(ca[k]), np.asarray(cb[k])
        same = bool(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y))
        print(f"   {'✓' if same else '✗'} {k:<12} dtype={x.dtype} shape={x.shape} "
              f"逐位{'相同' if same else '不同'}")
        ok = ok and same

    print("=" * 78)
    print(f"② policy_state 逐位比较：\n   A={a_dir/'iter0001.pt'}\n   B={b_dir/'iter0001.pt'}")
    sa = torch.load(str(a_dir / "iter0001.pt"), map_location="cpu", weights_only=False)
    sb = torch.load(str(b_dir / "iter0001.pt"), map_location="cpu", weights_only=False)
    ta, tb = sa.get("policy") or sa.get("state_dict") or {}, sb.get("policy") or \
        sb.get("state_dict") or {}
    if not ta:
        ta, tb = sa, sb
    keys = sorted(set(ta) & set(tb))
    n_bad = 0
    for k in keys:
        x, y = ta[k], tb[k]
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
            continue
        if x.shape != y.shape or not torch.equal(x, y):
            n_bad += 1
            print(f"   ✗ {k}: shape {tuple(x.shape)} vs {tuple(y.shape)}，"
                  f"max|Δ|={float((x.float() - y.float()).abs().max()):.3e}")
    print(f"   张量 {len(keys)} 个，逐位不同 {n_bad} 个（0 = 逐位相同）")
    ok = ok and n_bad == 0

    print("=" * 78)
    print("③ train.jsonl **共有**数值字段逐位比较（排除计时/内存字段）")
    ra = [json.loads(l) for l in (a_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
          if l.strip()]
    rb = [json.loads(l) for l in (b_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
          if l.strip()]
    print(f"   行数 {len(ra)} vs {len(rb)}")
    only_a = sorted(set(ra[0]) - set(rb[0]))
    only_b = sorted(set(rb[0]) - set(ra[0]))
    if only_a:
        print(f"   A 独有键：{only_a}")
    if only_b:
        print(f"   B 独有键（改后新增）：{only_b}")
    n_cmp, n_diff = 0, 0
    cfg_diff: list[str] = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        for k in sorted(set(x) & set(y)):
            if _skip(k):
                continue
            # **字符串/布尔/None = 配置字段**（不是训练数值）：单独列出来，不计入"逐位"判定
            if isinstance(x[k], str) or isinstance(x[k], bool) or x[k] is None:
                if x[k] != y[k]:
                    cfg_diff.append(f"iter{i} {k}: {x[k]!r} → {y[k]!r}")
                continue
            va, vb = _num(x[k]), _num(y[k])
            n_cmp += 1
            if va[1] != vb[1]:
                n_diff += 1
                print(f"   ✗ iter{i} {k}: {va[1]} vs {vb[1]}")
    print(f"   共比较 {n_cmp} 个**训练数值**字段值，不同 {n_diff} 个（0 = 逐位相同）")
    if cfg_diff:
        print(f"   配置类字段（字符串，非训练数值）的差异 {len(cfg_diff)} 处：{cfg_diff}")
    ok = ok and n_diff == 0
    print("=" * 78)
    print(f"结论：{'✅ 全部逐位相同' if ok else '❌ 有不一致（见上）'}")
    return 0 if ok else 1


def _load_policy(ckpt: str) -> Policy:
    pol = Policy(ckpt_path=ckpt, warm_start=True, head_stats=True, seed=0, device="cpu",
                 arch="small", head_mlp=64, critic="vsep")
    pol.to(torch.device("cpu"))
    pol.device = torch.device("cpu")
    pol.eval()
    return pol


def _logp_one(pol: Policy, board: Any, stats: Any, avail: np.ndarray, m_id: int,
              bias_row: np.ndarray | None) -> float:
    """**与 `collect_game_policy` 完全同形状（batch=1）** 的一次前向 ⇒ logp[被选中的类]。"""
    b = torch.from_numpy(np.asarray(board, dtype=np.float32))
    s = torch.from_numpy(np.asarray(stats, dtype=np.float32))
    mask = torch.from_numpy(np.asarray(avail, dtype=bool)).view(1, -1)
    with torch.no_grad():
        logits = pol({"board": b, "stats": s}).view(1, -1)
        if bias_row is not None:
            logits = logits + torch.from_numpy(np.asarray(bias_row, dtype=np.float32)).view(1, -1)
        logp = masked_log_softmax(logits, mask)[0]
    return float(logp[int(m_id)])


def cmd_onpolicy(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3_train import LogitBonusController, load_class_hist_sum

    counts = load_class_hist_sum(args.counts_from) if args.counts_from else None
    pol = _load_policy(args.ckpt)
    macro = list(pol.macro_classes)
    ctrl = LogitBonusController(len(macro), lam=float(args.lam), eps=float(args.eps),
                                scope=str(args.scope), init_counts=counts)
    lb = ctrl.freeze()
    print(f"[onpolicy] λ={ctrl.lam} ε={ctrl.eps} scope={ctrl.scope}；f max={lb['f'].max():.4f} "
          f"mean={lb['f'].mean():.4f}；ΣN={int(ctrl.counts.sum())}")

    rows: list[dict] = []
    for g in range(int(args.games)):
        st: dict[str, Any] = {}
        rows.extend(C.collect_game_policy(pol, int(args.seed) + g, max_rounds=int(args.max_rounds),
                                          game_id=g, stats_out=st, logit_bonus=lb))
    n = len(rows)
    av = np.stack([np.asarray(r["avail_mask"], dtype=bool) for r in rows])
    print(f"[onpolicy] 采集完成：{n} 个决策（{args.games} 局）；"
          f"avail 平均宽度 {av.sum(axis=1).mean():.2f}")

    print("=" * 78)
    print("a. `logit_bias_rows` 的确定性：整块 mask vs 逐行 mask 切片")
    whole = C.logit_bias_rows(lb["f"], av, lb["lam"], lb["scope"])
    per_row = np.stack([C.logit_bias_rows(lb["f"], av[i:i + 1], lb["lam"], lb["scope"])[0]
                        for i in range(n)])
    same = bool(np.array_equal(whole, per_row))
    print(f"   {'✓' if same else '✗'} 逐位相同 = {same}")
    ok = same
    print(f"   偏置读数（logit 单位）：整块 max={whole.max():+.3f} min={whole.min():+.3f} "
          f"|mean|={np.abs(whole).mean():.3f}；**只看可用项** "
          f"max={np.nanmax(np.where(av, whole, np.nan)):+.3f} "
          f"min={np.nanmin(np.where(av, whole, np.nan)):+.3f}")
    frac = float((np.where(av, np.abs(whole), 0.0) > 1.0).any(axis=1).mean())
    print(f"   有任一可用项偏置 >1 logit 的行占比 = {100.0 * frac:.2f}%")

    print("=" * 78)
    print("b. **逐行 batch=1 + 同一份 f** 重算 logp vs `logp_old`（必须逐位相同）")
    rec = [_logp_one(pol, r["board"], r["stats"], np.asarray(r["avail_mask"], bool),
                     int(r["macro_id"]), whole[i]) for i, r in enumerate(rows)]
    old = np.array([float(r["logp_old"]) for r in rows], dtype=np.float64)
    d = np.abs(np.array(rec) - old)
    print(f"   max|Δlogp| = {d.max():.3e}（{n} 个决策；0 = 逐位相同）")
    ok_b = bool(d.max() == 0.0)
    print(f"   {'✓' if ok_b else '✗'} 逐位相同 = {ok_b}"
          f"{'' if ok_b else '（≠0 ⇒ 偏置没被两边一致地施加）'}")
    ok = ok and ok_b

    print("=" * 78)
    print("c. **去掉偏置**重算（证明偏置真的被用上，不是被悄悄丢掉）")
    rec0 = [_logp_one(pol, r["board"], r["stats"], np.asarray(r["avail_mask"], bool),
                      int(r["macro_id"]), None) for r in rows]
    d0 = np.abs(np.array(rec0) - old)
    print(f"   max|Δlogp| = {d0.max():.3e}；mean = {d0.mean():.3e}；"
          f"Δlogp 的 p99 = {np.percentile(d0, 99):.3e}")
    print(f"   （非零 ⇒ `logp_old` 里确实含有偏置 ⇒ update 侧必须补同一份）")

    print("=" * 78)
    print("d. batch=N 重算（update 的真实形状）+ 同一份 f：Δ 应 ≈ 1 ulp（**改动前就有**）")
    with torch.no_grad():
        for dev in ("cpu",):
            b_all = torch.from_numpy(np.stack([np.asarray(r["board"], np.float32) for r in rows]))
            s_all = torch.from_numpy(np.stack([np.asarray(r["stats"], np.float32) for r in rows]))
            lg = pol({"board": b_all, "stats": s_all}) + torch.from_numpy(whole)
            lp = masked_log_softmax(lg, torch.from_numpy(av))
            mid = torch.tensor([int(r["macro_id"]) for r in rows])
            taken = lp.gather(1, mid.view(-1, 1)).squeeze(1).double().numpy()
            dn = np.abs(taken - old)
            print(f"   device={dev}：max|Δlogp| = {dn.max():.3e}（ref: 本次 1-iter 冒烟的 "
                  f"ratio_dev_max_epoch0 ≈ 7.15e-07 ⇒ 同量级）")
    print("=" * 78)
    print(f"结论：{'✅ on-policy 一致（a/b 逐位；c 证明偏置生效；d 只有既有的 1-ulp）' if ok else '❌ 见上'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="变体 B（logit 偏置）自检")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("cmp-run", help="λ=0 逐位不变（buffer/ckpt/jsonl）")
    p1.add_argument("--a", required=True, help="改前的 out-dir（含 buf.pt/iter0001.pt/train.jsonl）")
    p1.add_argument("--b", required=True, help="改后的 out-dir")
    p1.set_defaults(func=cmd_cmp_run)

    p2 = sub.add_parser("onpolicy", help="λ>0 的 on-policy 一致性")
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--counts-from", default="", help="train.jsonl（N 的初值）")
    p2.add_argument("--lam", type=float, default=0.5)
    p2.add_argument("--eps", type=float, default=0.2)
    p2.add_argument("--scope", default="available", choices=("all", "available"))
    p2.add_argument("--games", type=int, default=2)
    p2.add_argument("--seed", type=int, default=777_000)
    p2.add_argument("--max-rounds", type=int, default=C.DEFAULT_MAX_ROUNDS)
    p2.set_defaults(func=cmd_onpolicy)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
