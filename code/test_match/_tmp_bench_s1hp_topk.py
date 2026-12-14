#!/usr/bin/env python3
"""s1hp 预筛 top-K 的**成本**与**召回**体检（2026-12-04）。

要回答两件事（**只做离线打分，不训练、不改任何部署默认**）：

* **Q1 成本**：同一批真实闪电决策点上，`score_cells_s1hp_with_meta` 在
  `K=8` / `K=24` / **全部合法格**（`prescreen=False`）三档各要多少 ms/决策；
  相对 K=8 的浪费比；再换算整局会慢多少倍。
* **Q2 质量**：以"全部合法格"算出的 best 当**真值**，问预筛 top-K
  - **命中率**：全量 best 在不在 K 个候选里；
  - **regret**：若不在，全量 best 的 Δhp 比 K 候选里最好的高多少（HP）；
  - **相关性**：预筛排序（半径内敌蚁数）与 Δhp 排序的 Spearman（全量格上）。

## 为什么这样取数（口径）

* **决策点来源**：单进程跑 1–2 局 `E3 类网 + s1hp 位置层` 对 `rule_v4`（in-process C++ facade），
  在**我们**的决策点上按部署同一条前向（masked argmax）取类；**只有类==17（闪电）被选中的
  决策点**才记录（记录的是"还没落子"的决策前状态 `state.clone()`）。
* **三档打分**都作用在**同一个** `state.clone()` 上；`prescreen=False` 那一档既是真值、也是成本上限。
* **比分只在同一档内部比较**：K 档的 Δhp 我**不用**它自己返回的值，而是从"全量档"的分数表里取
  （同一 state 上重算的分数若不逐位相同，脚本会打印 `deterministic=False` 提醒；见 `--reps`）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/_tmp_bench_s1hp_topk.py                       # 默认：1 局、目标 ≥20 个决策点
$P code/test_match/_tmp_bench_s1hp_topk.py --max-games 2 --target-points 20
$P code/test_match/_tmp_bench_s1hp_topk.py --seed0 8300100 --json /tmp/out.json
```

⚠️ 单进程；不并行、不起 worker。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine", _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import masked_log_softmax                     # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade, policy_stats_dim  # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                  # noqa: E402
    assert_cpp_engine, available_classes, set_pos_source_override, step_decision)
from my_ai.az_intent.light_s1hp import (                                  # noqa: E402
    enemy_count_grid, score_cells_s1hp_with_meta)

LIGHTNING_CLS = 17
H_DEFAULT = 32


# ─── 统计小工具 ───────────────────────────────────────────────────────────
def pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[i])


def median(xs: Sequence[float]) -> float:
    return float(st.median(xs)) if xs else float("nan")


def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（ties → 平均），与 scipy.stats.rankdata 默认口径一致。"""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rankdata(np.asarray(a, float)), _rankdata(np.asarray(b, float))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


# ─── 一局：只负责"生产真实闪电决策点" ────────────────────────────────────
def play_and_capture(policy, feat, macro, spec_stats: int, seed: int, our_seat: int,
                     max_rounds: int) -> dict:
    """跑一局（我们 vs rule_v4），返回 {points:[{state, player, round}], wall_s, n_lightning}."""
    from rv4_pkg.ai import AI as Rv4AI

    Rv4AI.log = staticmethod(lambda *a, **k: None)
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"bench seed={seed}")
    assert_cpp_engine(state, what="bench")
    rv4.on_match_start(1 - int(our_seat), int(seed))
    # 部署同口径：位置层 = s1hp（本脚本只关心"类==17 被选中"的决策点，位置层用现役口径）
    set_pos_source_override("s1hp", None, None, None, None, None, None, None)
    points: list[dict] = []
    n_light = 0
    t0 = time.perf_counter()
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if player != int(our_seat):
                ops = list(rv4.choose_operations(state, player))
                state.apply_operation_list(int(player), ops)
                continue
            av = available_classes(state, player, macro=macro)
            obs = feat.encode_observation(state, player, np.zeros(96))
            board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
            stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
            if stats.shape[1] != int(spec_stats):
                raise RuntimeError(f"stats 维度 {stats.shape[1]} != 策略期望 {spec_stats}")
            mask = np.zeros(len(macro), dtype=bool)
            for m_id, _c in av:
                mask[int(m_id)] = True
            with torch.no_grad():
                logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                          torch.as_tensor(mask).view(1, -1))
            cls = int(macro[int(torch.argmax(logp[0]).item())])      # 部署同口径：top-1
            if cls == LIGHTNING_CLS and len(av) > 1:
                n_light += 1
                # 记录"决策前"状态（与部署下一步作用的是同一个局面）
                points.append({"state": state.clone(), "player": int(player),
                               "round": int(state.round_index)})
            op, _snap = step_decision(state, player, cls, av=av, macro=macro)
            state.apply_operation_list(int(player), [] if op is None else [op])
        if not state.terminal:
            state.advance_round()
    return {"seed": int(seed), "our_seat": int(our_seat), "points": points,
            "n_lightning": n_light, "wall_s": time.perf_counter() - t0,
            "rounds": int(state.round_index), "terminal": bool(state.terminal)}


# ─── 三档打分 + Q2 指标 ───────────────────────────────────────────────────
def measure_point(pt: dict, horizon: int, reps: int, ks: Sequence[int]) -> dict:
    from my_ai.decoder import make_position_masks

    state, player = pt["state"], int(pt["player"])
    cells = np.asarray(make_position_masks(state, player)[LIGHTNING_CLS], dtype=bool)
    xs, ys = np.nonzero(cells)
    grid = enemy_count_grid(state, player)          # 预筛排序键（只读）

    times: dict[str, list[float]] = {f"k{k}": [] for k in ks}
    times["all"] = []
    meta_seen: dict[str, dict] = {}
    full_scores: dict | None = None
    repeat_equal = None
    for rep in range(int(reps)):
        for k in ks:
            t0 = time.perf_counter()
            sc, mt = score_cells_s1hp_with_meta(state, player, cells, horizon=horizon,
                                                topk=int(k), prescreen=True)
            times[f"k{k}"].append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                meta_seen[f"k{k}"] = mt
        t0 = time.perf_counter()
        sc_all, mt_all = score_cells_s1hp_with_meta(state, player, cells, horizon=horizon,
                                                    prescreen=False)
        times["all"].append((time.perf_counter() - t0) * 1000.0)
        if rep == 0:
            meta_seen["all"] = mt_all
            full_scores = dict(sc_all)
        elif repeat_equal is None:
            repeat_equal = (dict(sc_all) == dict(full_scores))

    assert full_scores is not None
    # 真值：全量里 Δhp 最大的格（并列取 (x,y) 字典序 —— 与 pick_best_cell/argmax 同口径）
    best_full = max(full_scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    out = {"round": int(pt["round"]), "player": player, "n_legal": int(xs.size),
           "n_scored_all": len(full_scores),
           "best_full": list(best_full[0]), "best_full_dhp": float(best_full[1]),
           "hold_hp": int(meta_seen["all"]["hold_hp"]),
           "t_pre_ms": float(meta_seen["all"]["t_pre_ms"]),
           "t_roll_ms": float(meta_seen["all"]["t_roll_ms"]),
           "times_ms": {k: float(min(v)) for k, v in times.items()},
           "times_median_ms": {k: median(v) for k, v in times.items()},
           "repeat_scores_equal": repeat_equal,
           "spearman_env_vs_dhp": float("nan"), "per_cell": {}}
    # 预筛排序 vs Δhp 的 Spearman（全量格上；只算两列都有的格）
    cells_all = [(int(xs[i]), int(ys[i])) for i in range(xs.size)]
    env_v = np.asarray([float(grid[c]) for c in cells_all])
    dhp_v = np.asarray([float(full_scores.get(c, float("nan"))) for c in cells_all])
    ok = np.isfinite(dhp_v)
    out["spearman_env_vs_dhp"] = spearman(env_v[ok], dhp_v[ok])
    # K 档：候选是否含全量 best、以及 regret（用全量分数表取值）
    for k in ks:
        cand = [tuple(c) for c in meta_seen[f"k{k}"]["prescreen"]]
        cand_scored = [c for c in cand if c in full_scores]
        hit = tuple(best_full[0]) in cand_scored
        best_in_k = max((full_scores[c] for c in cand_scored), default=float("nan"))
        out[f"k{k}"] = {"n_cand": len(cand), "n_cand_scored": len(cand_scored),
                        "hit_full_best": bool(hit),
                        "best_dhp_in_k": float(best_in_k),
                        "regret_hp": float(best_full[1] - best_in_k) if hit is False
                        else 0.0,
                        "pick": list(max(cand_scored,
                                         key=lambda c: (full_scores[c], -c[0], -c[1]))
                                     if cand_scored else (None, None))}
        out["per_cell"][f"k{k}"] = [list(c) for c in cand]
    out["per_cell"]["all_top10"] = [[list(c), float(v)] for c, v in
                                    sorted(full_scores.items(), key=lambda kv: -kv[1])[:10]]
    return out


# ─── main ─────────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="s1hp 预筛 top-K 的成本/召回体检（离线打分，不训练）")
    ap.add_argument("--ckpt", default="checkpoints/ppo_e3_s1hp_mlp_iter0150.pt")
    ap.add_argument("--base-ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--seed0", type=int, default=8300000)
    ap.add_argument("--max-games", type=int, default=2, help="最多跑几局来收集决策点")
    ap.add_argument("--target-points", type=int, default=20, help="凑够多少个闪电决策点就停")
    ap.add_argument("--seats", default="0,1", help="每局我们执哪个座位（逗号分隔，轮转）")
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=H_DEFAULT, help="s1hp 的 H（部署默认 32）")
    ap.add_argument("--reps", type=int, default=2, help="每个决策点每档重复几次（取 min 做成本）")
    ap.add_argument("--ks", default="8,24", help="要对照的 top-K 档位（逗号分隔）")
    ap.add_argument("--json", default="match_results/s1hp_topk_bench_20261204.json")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                    # noqa: BLE001
            pass
    ks = [int(x) for x in str(args.ks).replace(";", ",").split(",") if x.strip()]
    torch.set_num_threads(1)

    from my_ai.az_intent.ppo_v3_collect import build_policy, policy_spec
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, meta = load_ckpt(args.ckpt, device="cpu")
    pol.eval()
    spec = policy_spec(pol, ckpt_path=args.base_ckpt)
    n_stats = policy_stats_dim(pol)
    feat = default_feat()
    macro = tuple(int(c) for c in spec["macro"])
    print(f"[bench] ckpt={args.ckpt}（iter={meta.get('iter')}, scope={meta.get('train_scope')}）"
          f" macro={len(macro)}类 H={args.horizon} K={ks} reps={args.reps}", flush=True)
    print(f"[bench] 目标是收集 ≥{args.target_points} 个「闪电类被选中」的决策点；"
          f"最多 {args.max_games} 局（单进程，无并行）", flush=True)

    seats = [int(x) for x in str(args.seats).split(",") if x.strip()]
    all_pts: list[dict] = []
    games: list[dict] = []
    gi = 0
    while len(all_pts) < int(args.target_points) and gi < int(args.max_games):
        seed = int(args.seed0) + gi
        seat = seats[gi % len(seats)]
        g = play_and_capture(pol, feat, macro, n_stats, seed, seat, int(args.max_rounds))
        g.pop("points", None) if False else None
        games.append({k: v for k, v in g.items() if k != "points"})
        all_pts.extend(g["points"])
        print(f"[bench] 局 seed={seed} 座位={seat}: 闪电决策 {g['n_lightning']} 个，"
              f"局内 {g['rounds']} 回合，wall {g['wall_s']:.1f}s；累计决策点 {len(all_pts)}",
              flush=True)
        gi += 1
    all_pts = all_pts[: int(args.target_points)]
    if not all_pts:
        print("[bench] !! 一个闪电决策点都没收到（换个 seed 段或座位）", flush=True)
        return 2

    rows: list[dict] = []
    for i, pt in enumerate(all_pts):
        r = measure_point(pt, int(args.horizon), int(args.reps), ks)
        rows.append(r)
        k0 = ks[0]
        print(f"  [{i:02d}] seed/pt r={r['round']:>3} p{r['player']} legal={r['n_legal']:>3} "
              f"t_ms: " + " ".join(f"K{k}={r['times_ms'][f'k{k}']:.0f}" for k in ks)
              + f" all={r['times_ms']['all']:.0f} | best_full=({r['best_full'][0]},"
                f"{r['best_full'][1]}) dhp={r['best_full_dhp']:+.2f} "
                f"hit{k0}={r['k' + str(k0)]['hit_full_best']} "
                f"regret{k0}={r['k' + str(k0)]['regret_hp']:+.2f} "
                f"rho={r['spearman_env_vs_dhp']:+.2f}", flush=True)

    # ── 汇总 ──
    def agg(key: str) -> dict:
        v = [r["times_ms"][key] for r in rows]
        vm = [r["times_median_ms"][key] for r in rows]
        return {"median_ms": median(v), "p90_ms": pct(v, 0.9), "mean_ms": float(np.mean(v)),
                "min_ms": min(v), "max_ms": max(v), "median_of_reps_median": median(vm)}

    summary: dict[str, Any] = {"h": int(args.horizon), "reps": int(args.reps),
                               "n_points": len(rows), "ks": ks,
                               "games": games, "cost": {}}
    for key in [f"k{k}" for k in ks] + ["all"]:
        summary["cost"][key] = agg(key)
    t8 = summary["cost"][f"k{ks[0]}"]["median_ms"]
    for key in summary["cost"]:
        summary["cost"][key]["waste_vs_k8"] = summary["cost"][key]["median_ms"] / t8
    # 每局：闪电决策数 × 每决策耗时（三档），与该局实测 wall 对照
    per_game = []
    for g in games:
        base = g["wall_s"] * 1000.0
        per_game.append({"seed": g["seed"], "seat": g["our_seat"], "n_lightning": g["n_lightning"],
                         "wall_s": g["wall_s"],
                         **{f"{k}_ms_total": summary["cost"][k]["median_ms"] * g["n_lightning"]
                            for k in summary["cost"]},
                         **{f"{k}_extra_ms_vs_k8":
                            (summary["cost"][k]["median_ms"] - t8) * g["n_lightning"]
                            for k in summary["cost"]}})
    summary["per_game"] = per_game
    summary["recall"] = {}
    for k in ks:
        hits = [r[f"k{k}"]["hit_full_best"] for r in rows]
        reg = [r[f"k{k}"]["regret_hp"] for r in rows]
        summary["recall"][f"k{k}"] = {
            "hit_rate": float(np.mean(hits)), "n_hit": int(sum(hits)),
            "n": len(hits),
            "regret_median_hp": median(reg),
            "regret_mean_hp": float(np.mean(reg)),
            "regret_p90_hp": pct(reg, 0.9),
            "regret_max_hp": float(max(reg)),
            "n_miss": int(sum(1 for x in hits if not x)),
        }
    rhos = [r["spearman_env_vs_dhp"] for r in rows if math.isfinite(r["spearman_env_vs_dhp"])]
    summary["spearman_env_vs_dhp"] = {"median": median(rhos), "mean": float(np.mean(rhos)),
                                      "p10": pct(rhos, 0.1), "p90": pct(rhos, 0.9),
                                      "n": len(rhos)}
    summary["repeat_scores_equal"] = [r["repeat_scores_equal"] for r in rows]
    summary["rows"] = rows

    print("\n========== Q1 成本（每决策 ms）==========", flush=True)
    for key in [f"k{k}" for k in ks] + ["all"]:
        c = summary["cost"][key]
        print(f"  {key:>4}: median {c['median_ms']:7.1f}  p90 {c['p90_ms']:7.1f}  "
              f"mean {c['mean_ms']:7.1f}  ×K{ks[0]} = {c['waste_vs_k8']:.2f}", flush=True)
    print("\n========== Q2 召回（真值 = 全量格 best）==========", flush=True)
    for k in ks:
        q = summary["recall"][f"k{k}"]
        print(f"  K={k}: 命中 {q['n_hit']}/{q['n']} = {100*q['hit_rate']:.1f}%；"
              f"regret 中位 {q['regret_median_hp']:+.2f} 均值 {q['regret_mean_hp']:+.2f} "
              f"p90 {q['regret_p90_hp']:+.2f} max {q['regret_max_hp']:+.2f} HP", flush=True)
    sp = summary["spearman_env_vs_dhp"]
    print(f"  Spearman(敌蚁数, Δhp) = 中位 {sp['median']:+.3f}（p10 {sp['p10']:+.3f} / "
          f"p90 {sp['p90']:+.3f}, n={sp['n']}）", flush=True)
    print(f"  重复打分是否逐位相同: {set(str(x) for x in summary['repeat_scores_equal'])}",
          flush=True)
    print("\n========== 整局换算 ==========", flush=True)
    for g in per_game:
        print(f"  seed={g['seed']} 座位={g['seat']} 闪电 {g['n_lightning']} 次、实测 wall "
              f"{g['wall_s']:.1f}s；三档 s1hp 合计 "
              + " ".join(f"{k}={g[f'{k}_ms_total']/1000:.1f}s" for k in summary["cost"])
              + "；相对 K8 的额外 "
              + " ".join(f"{k}={g[f'{k}_extra_ms_vs_k8']/1000:+.1f}s" for k in summary["cost"]),
              flush=True)

    out = Path(args.json)
    if not out.is_absolute():
        out = _REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[bench] → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
