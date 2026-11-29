"""**建塔/拆塔决策的主动性与驱动因素分析**（只读；M8）

三层：
1. **条件比例**：`P(建塔|建塔合法)` / `P(拆塔|拆塔合法)` 的均值 + 分位（p10/p50/p90）
   —— **p10-p90 窄 = 近乎常数（不择时）**；另验证"只有 HOLD 合法 ⇒ P(HOLD)=1"、报 `P(闪电|可放)`；
2. **择时分桶**：按 `coins` / `已建塔数` / `己方基地 hp` 分桶，看条件概率与实际发生率是否随局面变化；
3. **驱动因素（精确，不是黑箱）**：`arch=small` 的头是线性的
   `logit_c = w_c·[emb(32) ⊕ stats(42)] + b_c` ⇒
   `d(建) = (w_0 − w_23)·x + (b_0 − b_23)`、`d(拆) = (w_16 − w_23)·x + (b_16 − b_23)`：
   * 报 stats 42 维上的**系数**（带特征名）按 |系数| top10；
   * emb 32 维只报 |w| 的 p50/p90/max；
   * **方差分解**：`(w·stats)` 与 `(w·emb)` 各占多少 ⇒ 决策靠可解释标量还是靠棋盘 embedding；
   * 2-3 个真局面例子：`d(建)` 的特征贡献 top3，人工核对符号。

用法（≤4 workers，别跟训练抢）：
```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/analyze_build_decision.py --ckpt training_history/ppo_v3_m5_long/iter0200.pt \
   --games 6 --workers 4 --pos-source s1hp --json match_results/m8_build_decision.json
```
（`--games 6` = 6 seed × 2 座位 = 12 局）
"""
from __future__ import annotations

import argparse
import json
import math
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

from my_ai.az_intent.ppo_v3 import masked_log_softmax                       # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade        # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, POS_SOURCE_ENV, assert_cpp_engine,
    available_classes, class_semantics, engine_tag, step_decision)

STAT_NAMES = [
    "round_ratio", "hp_delta", "coin_ratio", "safe_coin", "frontline_advantage",
    "enemy_front_distance", "my_front_distance", "enemy_progress", "my_progress",
    "tower_count", "enemy_tower_count", "tower_level_sum", "enemy_tower_level_sum",
    "kill_delta", "old_delta", "tower_spread", "slot_fill_ratio", "generation_level",
    "ant_level", "hostile_distance", "base_arc_coverage", "tower_spacing",
    "coins_us/300", "coins_enemy/300", "hp_us/50", "hp_enemy/50",
    "cd_us_LIGHT", "cd_us_EMP", "cd_us_DEFL", "cd_us_EVAS",
    "cd_en_LIGHT", "cd_en_EMP", "cd_en_DEFL", "cd_en_EVAS",
    "sw_usage_us/16", "sw_usage_en/16", "is_p0", "is_p1", "to_play_0", "to_play_1",
    "settles_after", "opp_already_acted"]
assert len(STAT_NAMES) == 42

_W: dict[str, Any] = {}


def _one(job: tuple[int, int, int]) -> dict[str, Any]:
    seed, seat, max_rounds = job
    from rv4_pkg.ai import AI as Rv4AI

    pol, feat, macro = _W["policy"], _W["feat"], _W["macro"]
    slot_of = _W["slot_of"]
    Rv4AI.log = staticmethod(lambda *a, **k: None)
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"m8 seed={seed}")
    assert_cpp_engine(state, what="m8")
    rv4.on_match_start(1 - int(seat), int(seed))
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(seat))
    rec: dict[str, list] = {k: [] for k in (
        "p_build", "p_down", "p_light", "p_hold", "cls", "coins", "n_towers", "hp_us",
        "hp_en", "round", "n_avail", "only_hold", "emb", "stats", "legal_build",
        "legal_down", "legal_light")}
    n_dec = 0
    t0 = time.perf_counter()
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if player != int(seat):
                state.apply_operation_list(int(player), list(rv4.choose_operations(state, player)))
                continue
            av = available_classes(state, player, macro=macro)
            obs = feat.encode_observation(state, player, np.zeros(96))
            board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
            stats_v = np.asarray(obs["stats"], dtype=np.float32)
            stats = torch.as_tensor(stats_v).unsqueeze(0)
            mask = np.zeros(len(macro), dtype=bool)
            for m_id, _c in av:
                mask[int(m_id)] = True
            with torch.no_grad():
                logp = masked_log_softmax(pol({"board": board, "stats": stats}),
                                          torch.as_tensor(mask).view(1, -1))
            # emb：forward 里就是 `cat([emb, stats])` ⇒ 直接问策略拿 body 输出
            emb = _W["emb_of"](pol, board)
            prob = logp[0].exp().numpy()
            m_id = int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())
            cls = int(macro[m_id])
            legal = {int(c) for _m, c in av}
            rec["p_build"].append(float(prob[slot_of[BUILD_CLS]]) if BUILD_CLS in legal else float("nan"))
            rec["p_down"].append(float(prob[slot_of[DOWNGRADE_CLS]])
                                 if DOWNGRADE_CLS in legal else float("nan"))
            rec["p_light"].append(float(prob[slot_of[17]]) if 17 in legal else float("nan"))
            rec["p_hold"].append(float(prob[slot_of[HOLD_CLS]]))
            rec["cls"].append(cls)
            rec["legal_build"].append(int(BUILD_CLS in legal))
            rec["legal_down"].append(int(DOWNGRADE_CLS in legal))
            rec["legal_light"].append(int(17 in legal))
            rec["coins"].append(int(state.coins[int(player)]))
            rec["n_towers"].append(len(list(state.towers_of(int(player)))))
            rec["hp_us"].append(int(state.bases[int(player)].hp))
            rec["hp_en"].append(int(state.bases[1 - int(player)].hp))
            rec["round"].append(int(state.round_index))
            rec["n_avail"].append(len(av))
            rec["only_hold"].append(int(len(av) == 1 and HOLD_CLS in legal))
            rec["emb"].append(emb.astype(np.float32))
            rec["stats"].append(stats_v)
            op, _snap = step_decision(state, player, cls, av=av, macro=macro)
            if op is not None:
                state.apply_operation_list(int(player), [op])
            n_dec += 1
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    out = {k: (np.asarray(v) if k in ("emb", "stats") else v) for k, v in rec.items()}
    out.update({"seed": int(seed), "seat": int(seat), "decisions": n_dec,
                "winner": (None if state.winner is None else int(state.winner)),
                "hp_ppo": hp[int(seat)], "hp_rv4": hp[1 - int(seat)],
                "rounds": int(state.round_index), "wall_s": time.perf_counter() - t0,
                "engine": engine_tag(state)})
    return out


def _worker_init(spec: dict, state_dict: dict, pos_source: str) -> None:
    import os

    os.environ[POS_SOURCE_ENV] = str(pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy

    pol = build_policy(spec, state_dict, seed=0)
    pol.eval()
    pol.device = torch.device("cpu")
    macro = tuple(int(c) for c in spec["macro"])

    def emb_of(p, board):
        with torch.no_grad():
            enc, _st = p.encode_parts(board, torch.zeros(board.shape[0], 42))
        return enc[0].numpy()

    _W.update({"policy": pol, "feat": default_feat(), "macro": macro,
               "slot_of": {c: i for i, c in enumerate(macro)}, "emb_of": emb_of})
    assert os.environ[POS_SOURCE_ENV] == str(pos_source)


def _seg(name: str, arr: np.ndarray, legal: np.ndarray | None = None) -> dict[str, Any]:
    """条件概率的分位统计（`legal` 为 1 的样本才计入）。"""
    a = np.asarray(arr, dtype=float)
    if legal is not None:
        a = a[np.asarray(legal, dtype=bool)]
    a = a[~np.isnan(a)]
    if not a.size:
        return {"n": 0}
    q = np.percentile(a, [10, 50, 90])
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std()),
            "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2]),
            "min": float(a.min()), "max": float(a.max())}


def _bucket(name, values, mask, prob, cls, target_cls, edges) -> list[dict]:
    """按 `values` 分桶（`edges` 为桶上界；最后一桶含更大值），返回每桶的条件概率/实际发生率。"""
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    prob = np.asarray(prob, dtype=float)
    cls = np.asarray(cls)
    out = []
    lo = -np.inf
    for hi in list(edges) + [np.inf]:
        sel = mask & (values > lo) & (values <= hi)
        n = int(sel.sum())
        if n == 0:
            out.append({"range": f"({lo:g},{hi:g}]", "n": 0})
        else:
            out.append({"range": f"({lo:g},{hi:g}]", "n": n,
                        "p_mean": float(np.nanmean(prob[sel])),
                        "p_p50": float(np.nanmedian(prob[sel])),
                        "actual_rate": float((cls[sel] == target_cls).mean())})
        lo = hi
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="建塔/拆塔决策的主动性与驱动因素（只读）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=6, help="seed 数（×2 座位）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--pos-source", default="s1hp", choices=("catalog", "s1hp"))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import policy_spec
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, meta = load_ckpt(args.ckpt, device="cpu")
    spec = policy_spec(pol)
    spec["device"] = "cpu"
    sd = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
    macro = tuple(int(c) for c in spec["macro"])
    slot_of = {c: i for i, c in enumerate(macro)}
    print(f"[m8] ckpt={args.ckpt}（iter {meta.get('iter')}, arch {meta.get('arch')}）；"
          f"POS_SOURCE={args.pos_source}；{args.games} seed × 2 座位 = {2 * args.games} 局；"
          f"workers={args.workers}", flush=True)
    jobs = [(int(args.seed0) + i, seat, int(args.max_rounds))
            for i in range(int(args.games)) for seat in (0, 1)]
    t0 = time.perf_counter()
    import multiprocessing as mp
    if int(args.workers) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(args.workers), initializer=_worker_init,
                      initargs=(spec, sd, str(args.pos_source))) as pool:
            res = pool.map(_one, jobs)
    else:
        _worker_init(spec, sd, str(args.pos_source))
        res = [_one(j) for j in jobs]
    wall = time.perf_counter() - t0

    # ── 汇总所有决策 ──
    cat = lambda k: np.concatenate([r[k] for r in res])          # noqa: E731
    p_build, p_down, p_light, p_hold = cat("p_build"), cat("p_down"), cat("p_light"), cat("p_hold")
    cls = cat("cls")
    lb, ld, ll = cat("legal_build"), cat("legal_down"), cat("legal_light")
    coins, n_towers, hp_us, rounds = cat("coins"), cat("n_towers"), cat("hp_us"), cat("round")
    only_hold = cat("only_hold")
    emb, stats = cat("emb"), cat("stats")
    n_dec = len(cls)
    n_games = len(res)
    wins = sum(1 for r in res if r["winner"] == r["seat"])
    print(f"\n[m8] {n_games} 局 / {n_dec} 个决策 / {wall:.0f}s；PPO 胜 {wins}/{n_games}；"
          f"engine {sorted({r['engine'] for r in res})}；"
          f"每局 wall {np.percentile([r['wall_s'] for r in res], 50):.0f}s(p50)", flush=True)

    # ── 层次 1 ──
    seg_build = _seg("build", p_build, lb)
    seg_down = _seg("down", p_down, ld)
    seg_light = _seg("light", p_light, ll)
    oh = np.asarray(only_hold, dtype=bool)
    print(f"\n[m8] === 层次 1：条件比例 ===", flush=True)
    for nm, s in (("P(建塔|建塔合法)", seg_build), ("P(拆塔|拆塔合法)", seg_down),
                  ("P(闪电|可放)", seg_light)):
        print(f"[m8] {nm}: 均值 {s['mean']:.3f} ± {s['std']:.3f}；"
              f"**p10/p50/p90 = {s['p10']:.3f} / {s['p50']:.3f} / {s['p90']:.3f}**"
              f"（[min,max] = {s['min']:.3f}/{s['max']:.3f}；n={s['n']}）", flush=True)
    print(f"[m8] 合法集只有 HOLD 的决策 {int(oh.sum())} 个 ⇒ P(HOLD) 均值 "
          f"{float(p_hold[oh].mean()) if oh.any() else float('nan'):.4f}（应 = 1.0）", flush=True)
    print(f"[m8] 建塔合法占比 {lb.mean() * 100:.1f}% / 拆塔合法 {ld.mean() * 100:.1f}% / "
          f"闪电可放 {ll.mean() * 100:.1f}%；实际建塔率 {float((cls == BUILD_CLS).mean()) * 100:.1f}%、"
          f"实际拆塔率 {float((cls == DOWNGRADE_CLS).mean()) * 100:.1f}%", flush=True)

    # ── 层次 2 ──
    print(f"\n[m8] === 层次 2：择时分桶（coins / 塔数 / 己方 hp）===", flush=True)
    layers: dict[str, Any] = {"layer1": {"build": seg_build, "down": seg_down,
                                         "light": seg_light,
                                         "only_hold_n": int(oh.sum()),
                                         "only_hold_p": float(p_hold[oh].mean()) if oh.any() else None,
                                         "legal_build_pct": float(lb.mean() * 100),
                                         "legal_down_pct": float(ld.mean() * 100),
                                         "legal_light_pct": float(ll.mean() * 100),
                                         "actual_build_pct": float((cls == BUILD_CLS).mean() * 100),
                                         "actual_down_pct": float((cls == DOWNGRADE_CLS).mean() * 100)},
                                "layer2": {}}
    for nm, vals, edges in (
            ("coins", coins, (30, 60, 90, 150)),
            ("n_towers", n_towers, (0, 1, 2, 3)),
            ("hp_us", hp_us, (20, 35, 45, 50))):
        b = _bucket(nm, vals, lb, p_build, cls, BUILD_CLS, edges)
        d = _bucket(nm, vals, ld, p_down, cls, DOWNGRADE_CLS, edges)
        layers["layer2"][f"build_by_{nm}"] = b
        layers["layer2"][f"down_by_{nm}"] = d
        for tag, rows in ((f"建塔 by {nm}", b), (f"拆塔 by {nm}", d)):
            txt = " | ".join(
                f"{r['range']}: n={r['n']}, P̄={r['p_mean']:.3f}, 实际={r['actual_rate']:.3f}"
                if r["n"] else f"{r['range']}: n=0" for r in rows)
            print(f"[m8]   {tag}: {txt}", flush=True)

    # ── 层次 3：线性头的系数 ──
    W = pol.class_head.weight.detach().cpu().numpy().astype(np.float64)   # (24, 74)
    b = pol.class_head.bias.detach().cpu().numpy().astype(np.float64)
    s_hold = slot_of[HOLD_CLS]
    layers["layer3"] = {}
    print(f"\n[m8] === 层次 3：线性头系数（class_head：24×74，x = [emb32 ⊕ stats42]）===",
          flush=True)
    for tag, target in (("建塔", BUILD_CLS), ("拆塔", DOWNGRADE_CLS)):
        s = slot_of[target]
        wd = W[s] - W[s_hold]                 # (74,)
        bd = float(b[s] - b[s_hold])
        w_stats, w_emb = wd[32:], wd[:32]
        order = np.argsort(-np.abs(w_stats))
        print(f"[m8] d({tag}) = logit_{class_semantics(target)} − logit_HOLD："
              f"bias 差 {bd:+.4f}", flush=True)
        top = [{"name": STAT_NAMES[i], "w": float(w_stats[i])} for i in order[:10]]
        print("[m8]   stats 系数 top10（按 |w|）：" +
              ", ".join(f"{t['name']}={t['w']:+.4f}" for t in top), flush=True)
        absw = np.abs(w_emb)
        print(f"[m8]   emb 32 维 |w|：p50 {np.percentile(absw, 50):.4f} / "
              f"p90 {np.percentile(absw, 90):.4f} / max {absw.max():.4f}", flush=True)
        # 方差分解（真实局面上）
        c_stats = stats @ w_stats + 0.0
        c_emb = emb @ w_emb
        v_s, v_e = float(np.var(c_stats)), float(np.var(c_emb))
        cov = float(np.cov(c_stats, c_emb)[0, 1])
        tot = v_s + v_e + 2 * cov
        print(f"[m8]   方差分解：Var(w·stats) {v_s:.4f}（{100 * v_s / tot:.1f}%）+ "
              f"Var(w·emb) {v_e:.4f}（{100 * v_e / tot:.1f}%）+ 2Cov {2 * cov:+.4f}"
              f"（{100 * 2 * cov / tot:+.1f}%）= Var(d) {tot:.4f}", flush=True)
        layers["layer3"][tag] = {"bias_diff": bd, "top_stats": top,
                                 "emb_abs_p50": float(np.percentile(absw, 50)),
                                 "emb_abs_p90": float(np.percentile(absw, 90)),
                                 "emb_abs_max": float(absw.max()),
                                 "var_stats": v_s, "var_emb": v_e, "cov2": 2 * cov,
                                 "var_total": tot}
        # 例子：取 3 个"该塔类合法且 d 较大"的真局面
        if target == BUILD_CLS:
            d_all = stats @ w_stats + emb @ w_emb + bd
            idx = np.argsort(-d_all)[:3]
            for rank, i in enumerate(idx):
                contrib = w_stats * stats[i]
                o = np.argsort(-np.abs(contrib))[:3]
                print(f"[m8]   例{rank + 1}（seed/round {int(rounds[i])}, coins {int(coins[i])}, "
                      f"塔 {int(n_towers[i])}, hp {int(hp_us[i])}）：d={d_all[i]:+.3f}；"
                      f"top3 特征贡献 " +
                      ", ".join(f"{STAT_NAMES[j]}={contrib[j]:+.3f}"
                                f"(x={stats[i][j]:.3f}, w={w_stats[j]:+.3f})" for j in o),
                      flush=True)
    layers["meta"] = {"ckpt": args.ckpt, "iter": meta.get("iter"), "arch": meta.get("arch"),
                      "pos_source": args.pos_source, "decisions": int(n_dec),
                      "games": int(n_games), "wins": int(wins), "wall_s": wall,
                      "mean_p_build": seg_build["mean"], "mean_p_down": seg_down["mean"]}

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(layers, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"[m8] → {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
