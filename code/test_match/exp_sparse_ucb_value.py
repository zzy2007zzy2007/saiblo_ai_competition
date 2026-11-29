"""**稀疏 PUCT 分 vs 现役随机 churn 分**：动作价值判据冒烟（`docs/sparse_ucb_impl_20261107.md` §3）。

判据（方案 §6 的"辅"）：
  **阶段 2 对"闪电 vs 建塔"的动作价值差，稀疏 UCB 应比随机 churn 更显著**
  （一次性效果不被 16 回合 churn 稀释）。

做法：
  1. 从真实对局日志重放，扫出"我方**此刻能放闪电**"的决策点（coins≥90 ∧ cd==0，且有塔、有空格）；
  2. 同一局面上构造 4 个**单 op** 候选：`闪电` / `建塔` / `降级` / `HOLD`，
     用 `only_extra` 让搜索器**只评这 4 个候选**（候选集完全相同 ⇒ 两个臂只差评估器）；
  3. 两个臂：现役（`AZAI_FLAT_ROLLOUT_MODE=random`, `PROB_MODE=decay(1,3)`, `SHARE_PREFIX=1`）
     vs 稀疏 PUCT（`AZAI_FLAT_SPARSE_UCB=1`, rounds={1,4,8}）；
  4. **迭代数扫描** `N ∈ {16,32,64}`（用户 2026-11-07 论点：PUCT 自适应分配 ⇒ 砍 N 时冷门动作
     的样本先被砍，伤害远小于 flat rollout 的均摊削减）：
     * 每个 N 下两个臂都跑 ⇒ 看"判据变没变"和"wall 秒"；
     * 找"判据不掉、时间可接受"的最小 N。
  5. 另外单列**树内**读数（只有稀疏臂有）：`HOLD` 候选那棵树的**根节点每类 Q**
     （Q(闪电) vs Q(建塔) vs Q(降级) vs Q(HOLD)）—— 这是 PUCT 自己的动作价值排序。

读数（每个 (局面, 臂, N) 一行）：
  `s_light / s_build / s_down / s_hold`、`Δ = s_light − max(其余三个)`、闪电是否 top-1。

用法：
    python code/test_match/exp_sparse_ucb_value.py --tag BASELINE_REP --want-pos 16 \
        --iters 16 32 64 --out training_history/logs/exp_sparse_ucb_value.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402

import _sparse_ucb_util as U  # noqa: E402

NAMES = ("lightning", "build", "downgrade", "hold")


def _run_arm(searcher, state, player, named, n_iter):
    """跑一个臂 + 一个 N，返回读数（含 wall）。`n_iter=0` ⇒ 用部署默认 N（64）。"""
    searcher.rollouts_per_candidate = int(n_iter) if n_iter else 64
    t0 = time.perf_counter()
    r = U.score_candidates(searcher, state, player, named)
    wall = time.perf_counter() - t0
    n_cand = max(1, len(r["by_key"]))
    if r["sparse"] is not None:
        per_cand = [float(x) for x in (searcher.last_sparse_times or [])]
    else:
        per_cand = [float(r["timing"].get("rollout_s", wall)) / n_cand] * n_cand
    return {"by_name": r["by_name"], "wall_s": wall,
            "per_cand_s": float(np.mean(per_cand)) if per_cand else float("nan"),
            "n_roll": int(r["n_roll"]), "rounds": int(r["rounds"]),
            "sparse": r["sparse"], "timing": r["timing"]}


def _verdict(scores: dict) -> dict:
    """由 4 个候选分算判据读数（None 安全）。"""
    s = {k: scores.get(k) for k in NAMES}
    have = {k: v for k, v in s.items() if v is not None and np.isfinite(v)}
    out = dict(s)
    if "lightning" in have and len(have) >= 2:
        others = [v for k, v in have.items() if k != "lightning"]
        out["delta"] = float(have["lightning"] - max(others))
        out["light_top1"] = bool(have["lightning"] >= max(others) - 1e-12)
        order = sorted(have, key=lambda k: -have[k])
        out["rank_light"] = int(order.index("lightning") + 1)
    else:
        out["delta"] = None
        out["light_top1"] = None
        out["rank_light"] = None
    if "lightning" in have and "build" in have:
        out["delta_vs_build"] = float(have["lightning"] - have["build"])
    else:
        out["delta_vs_build"] = None
    if "lightning" in have and "downgrade" in have:
        out["delta_vs_down"] = float(have["lightning"] - have["downgrade"])
    else:
        out["delta_vs_down"] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="BASELINE_REP")
    ap.add_argument("--want-pos", type=int, default=16)
    ap.add_argument("--max-logs", type=int, default=60)
    ap.add_argument("--max-rounds", type=int, default=260)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--iters", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--sparse-rounds", default="1,4,8")
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--c-puct", type=float, default=1.0)
    ap.add_argument("--prior-mode", default="prob", choices=("prob", "uniform"))
    ap.add_argument("--leaf-ckpt", default="", help="''=调用方(现役) / 'auto' / 显式路径")
    ap.add_argument("--ckpt", default="", help="策略/值网 ckpt（默认部署 BASE = posnet_A_k5_m32.pt）")
    ap.add_argument("--leaf-fireable", type=int, default=0,
                    help="1 ⇒ AZAI_FEAT_FIREABLE=1 + ckpt 换 fireable_m1（66 维）；只跑稀疏臂时用")
    ap.add_argument("--arms", nargs="+", default=["incumbent", "sparse"],
                    choices=("incumbent", "sparse"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1, help="每个 (局面,臂,N) 重复次数（交替）")
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--out", default="training_history/logs/exp_sparse_ucb_value.json")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, a.threads))

    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = str(a.sparse_rounds)
    os.environ["AZAI_SPARSE_UCB_TOPK"] = str(a.topk)
    os.environ["AZAI_SPARSE_UCB_C_PUCT"] = str(a.c_puct)
    os.environ["AZAI_SPARSE_UCB_PRIOR_MODE"] = str(a.prior_mode)
    os.environ["AZAI_SPARSE_UCB_LEAF_CKPT"] = str(a.leaf_ckpt)
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    ckpt = str(a.ckpt or "")
    if a.leaf_fireable:
        # 66 维 fireable 臂：整条链（策略网 + 叶子值网）都换成 fireable ckpt
        os.environ["AZAI_FEAT_FIREABLE"] = "1"
        ckpt = ckpt or str((REPO / "checkpoints/posnet_A_k5_m32_fireable_m1.pt"))
        if not a.leaf_ckpt:
            a.leaf_ckpt = "auto"
            os.environ["AZAI_SPARSE_UCB_LEAF_CKPT"] = "auto"

    print(f"[env] 部署配置 k=48 N={{{','.join(map(str, a.iters))}}} h=16 "
          f"arms={a.arms} ckpt={Path(ckpt or U.CKPT).name} | "
          f"incumbent=random+decay(1.0,3.0)+share_prefix | "
          f"sparse: rounds={a.sparse_rounds} c_puct={a.c_puct} prior={a.prior_mode} "
          f"topk={a.topk} leaf={a.leaf_ckpt or 'caller'} "
          f"FEAT_FIREABLE={os.environ.get('AZAI_FEAT_FIREABLE', '0')}", flush=True)

    t0 = time.perf_counter()
    pos = U.scan_lightning_positions(a.tag, max_rounds=a.max_rounds, stride=a.stride,
                                     max_logs=a.max_logs, want=a.want_pos)
    print(f"[scan] {len(pos)} 个「闪电可放」决策点（{time.perf_counter()-t0:.1f}s）", flush=True)
    for p in pos:
        print(f"   {p['log']} r{p['round']} p{p['player']} 塔{p['n_towers']} 币{p['coins']}", flush=True)
    if a.scan_only or not pos:
        return 0 if pos else 2

    # 候选（每局面固定 4 个；位置用固定 rng ⇒ 可复现）
    cases = []
    rng = np.random.default_rng(20261107)
    for p in pos:
        named = U.candidate_bundles(p["state"], p["player"], rng)
        missing = [k for k in NAMES if k not in named]
        if missing:
            print(f"   ⚠️ 跳过 {p['log']} r{p['round']} p{p['player']}：缺候选 {missing}", flush=True)
            continue
        cases.append({**p, "named": named})
    print(f"[cases] {len(cases)} 个局面 × 4 候选", flush=True)

    # 两个臂（各一个搜索器；env 每次 search 现读 ⇒ 交替切换是安全的）
    inc = U.build_searcher(ckpt=ckpt or None)
    spa = U.build_searcher(ckpt=ckpt or None)

    rows = []
    for i, c in enumerate(cases):
        label = f"{c['log']}_r{c['round']}_p{c['player']}"
        for n_iter in a.iters:
            for rep in range(max(1, a.reps)):
                order = [x for x in (["incumbent", "sparse"] if (i + rep) % 2 == 0
                                     else ["sparse", "incumbent"]) if x in a.arms]
                for arm in order:
                    searcher = inc if arm == "incumbent" else spa
                    os.environ["AZAI_FLAT_SPARSE_UCB"] = "0" if arm == "incumbent" else "1"
                    out = _run_arm(searcher, c["state"], c["player"], c["named"], n_iter)
                    v = _verdict(out["by_name"])
                    row = {"pos": label, "arm": arm, "N": int(n_iter), "rep": int(rep),
                           "wall_s": out["wall_s"], "per_cand_s": out["per_cand_s"],
                           "n_roll": out["n_roll"], **{k: v[k] for k in
                                                       ("delta", "delta_vs_build", "delta_vs_down",
                                                        "light_top1", "rank_light")}}
                    row["scores"] = {k: (None if v[k] is None else float(v[k])) for k in NAMES}
                    if out["sparse"] is not None:
                        # 树内动作价值：4 个候选各自的根节点每类 Q
                        rc = {}
                        for cand_name, tree_out in zip(("lightning", "build", "downgrade", "hold"),
                                                       out["sparse"]):
                            rc[cand_name] = {
                                "value": float(tree_out["value"]),
                                "n_nodes": int(tree_out["n_nodes"]),
                                "n_illegal": int(tree_out["n_illegal"]),
                                "children": [{"cls": d["cls"], "n": d["n"], "q": round(d["q"], 5),
                                              "p": round(d["prior"], 4)} for d in tree_out["root_children"]],
                                "t": tree_out.get("t"),
                            }
                        row["trees"] = rc
                        row["per_cand_s"] = float(np.mean(searcher.last_sparse_times))
                    rows.append(row)
                    sc = row["scores"]
                    print(f"  {label:<22} {arm:<9} N={n_iter:<3} rep{rep} "
                          f"闪{sc['lightning']:+.4f} 建{sc['build']:+.4f} 降{sc['downgrade']:+.4f} "
                          f"持{sc['hold']:+.4f} Δ={row['delta']:+.4f} "
                          f"top1={int(bool(row['light_top1']))} "
                          f"| 每候选 {row['per_cand_s']*1000:7.1f} ms 整决策 {row['wall_s']*1000:7.0f} ms",
                          flush=True)
        os.environ["AZAI_FLAT_SPARSE_UCB"] = "0"

    # ── 汇总 ────────────────────────────────────────────────────────────────
    def agg(arm, n_iter, key):
        vals = [r[key] for r in rows if r["arm"] == arm and r["N"] == n_iter
                and r[key] is not None]
        return (float(np.mean(vals)), float(st.median(vals)), len(vals)) if vals else (None, None, 0)

    print("\n===== 汇总：Δ = s(闪电) − max(s(建塔), s(降级), s(HOLD)) =====", flush=True)
    print(f"{'臂':<10} {'N':>4} {'Δ均值':>9} {'Δ中位':>9} {'闪电top1':>9} "
          f"{'闪电名次(均)':>12} {'每候选ms':>9} {'闪电>建塔':>9}", flush=True)
    summary = []
    for arm in a.arms:
        for n_iter in a.iters:
            dm, dmed, n = agg(arm, n_iter, "delta")
            top1 = [r["light_top1"] for r in rows if r["arm"] == arm and r["N"] == n_iter
                    and r["light_top1"] is not None]
            rank = [r["rank_light"] for r in rows if r["arm"] == arm and r["N"] == n_iter
                    and r["rank_light"] is not None]
            pc = [r["per_cand_s"] for r in rows if r["arm"] == arm and r["N"] == n_iter]
            db = [r["delta_vs_build"] for r in rows if r["arm"] == arm and r["N"] == n_iter
                  and r["delta_vs_build"] is not None]
            row = dict(arm=arm, N=int(n_iter), n=n, delta_mean=dm, delta_med=dmed,
                       top1_frac=(float(np.mean(top1)) if top1 else None),
                       rank_mean=(float(np.mean(rank)) if rank else None),
                       per_cand_ms=(float(np.median(pc)) * 1000 if pc else None),
                       light_gt_build=(float(np.mean([x > 0 for x in db])) if db else None),
                       light_gt_build_mean=(float(np.mean(db)) if db else None))
            summary.append(row)
            if n:
                print(f"{arm:<10} {n_iter:>4} {dm:>+9.4f} {dmed:>+9.4f} {row['top1_frac']:>9.2f} "
                      f"{row['rank_mean']:>12.2f} {row['per_cand_ms']:>9.0f} {row['light_gt_build']:>9.2f}",
                      flush=True)

    # 树内动作价值（稀疏臂、HOLD 候选那棵树的根 Q）—— PUCT 自己的排序
    print("\n===== 树内动作价值（稀疏臂；HOLD 候选的根节点 Q，同一条树里直接可比）=====",
          flush=True)
    q_rows = []
    for r in rows:
        if r["arm"] != "sparse" or "trees" not in r:
            continue
        ch = {d["cls"]: d for d in r["trees"]["hold"]["children"]}
        q17 = ch.get(17, {}).get("q")
        q0 = ch.get(0, {}).get("q")
        q16 = ch.get(16, {}).get("q")
        q23 = ch.get(23, {}).get("q")
        q_rows.append({"pos": r["pos"], "N": r["N"], "q17": q17, "q0": q0, "q16": q16, "q23": q23,
                       "n": {k: ch.get(k, {}).get("n") for k in (17, 0, 16, 23)}})
    for N in a.iters:
        sel = [x for x in q_rows if x["N"] == N and x["q17"] is not None]
        if not sel:
            continue
        d_build = [x["q17"] - x["q0"] for x in sel if x["q0"] is not None]
        d_hold = [x["q17"] - x["q23"] for x in sel if x["q23"] is not None]
        d_down = [x["q17"] - x["q16"] for x in sel if x["q16"] is not None]
        print(f"  N={N}: 根 Q(闪电) 均值 {np.mean([x['q17'] for x in sel]):+.4f} "
              f"| Q(闪电)−Q(建塔) 均值 {np.mean(d_build) if d_build else float('nan'):+.4f} "
              f"({sum(1 for x in d_build if x > 0)}/{len(d_build)} 为正) "
              f"| Q(闪电)−Q(降级) {np.mean(d_down) if d_down else float('nan'):+.4f} "
              f"| Q(闪电)−Q(HOLD) {np.mean(d_hold) if d_hold else float('nan'):+.4f}", flush=True)

    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(a), "rows": rows, "summary": summary,
                               "tree_q": q_rows, "positions": [
                                   {k: c[k] for k in ("log", "round", "player", "n_towers", "coins")}
                                   for c in cases]},
                              ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"\n[out] -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
