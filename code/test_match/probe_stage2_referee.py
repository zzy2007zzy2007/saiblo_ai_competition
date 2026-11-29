"""**M22 · 二阶段裁判测试**：`stage2=policy` 与 `stage2=idle` 谁选的格子**真的更值 HP**？

## 为什么需要它

M21 的 T27(c) 显示 `idle` 口径下"建塔白赚 +4 HP"、`policy` 口径下是 0.0 ⇒ 尺子确实有偏置。
但"尺子有偏"不等于"换了尺子会赢"。直接跑对局矩阵又太贵（8 局的分辨率 ±33pp，
而效应可能只有几 HP）。⇒ 用**离线裁判**：

```
对同一个真实决策点：
  ① op_idle = argmax_c(Δhp_idle(c))      （HOLD 也参与，分数恒 0）
  ② op_pol  = argmax_c(Δhp_policy(c))    （N=32，双方都用策略续下）
  ③ **裁判**：把 op_idle / op_pol 分别落下去，然后**双方都用策略下到终局**（上限 200 回合），
     读终局 Δhp = 我方 hp − 对方 hp
  ④ Δ(referee) = Δhp_pol − Δhp_idle ⇒ 谁选的**真的更值**
```

**CRN**：两个候选的裁判 rollout 用**同一个 seed**（每次调用都新建 generator）⇒ 噪声同源，
差值只反映动作。

## 判据（预注册，**看分歧子集**）

| 结果 | 结论 |
|---|---|
| `policy 更好 ≥ 60%` **且** `mean Δ(referee) ≥ +3 HP` | **换二阶段真的白赚** ⇒ 再做 32 局对局确认 |
| `50–60%`、`Δ ∈ [0, +3]` | 小幅收益 ⇒ 视成本决定 |
| `Δ` 跨 0 或为负 | **s1hp 的短视没害处** ⇒ 不做对局矩阵 |

⚠️ 必须报**分歧率**：若两档 95% 的决定相同，这个结论无论如何都没意义。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_stage2_referee.py --games 3 --every 5 --max-points 120 \
    --json training_history/ppo_v3_m22/stage2_referee.json
```
⚠️ **单进程串行**（机器上可能有训练在跑）；预算 ≈ 10–15 min / 120 个决策点。
"""
from __future__ import annotations

import argparse
import json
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
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade       # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                   # noqa: E402
    HOLD_CLS, POS_SOURCE_ENV, assert_cpp_engine, available_classes, decode_action,
    engine_tag, step_decision)
from my_ai.az_intent.stage2_score import (                                 # noqa: E402
    _catalog_pos, score_ops)

H_DEFAULT = 32


def _pick(scores: list[float], cls_list: list[int], ops: list[Any]):
    """`argmax` **含 HOLD**（HOLD 分数 = 0）⇒ `(op or None, cls or None, best_score)`。"""
    if not scores:
        return None, HOLD_CLS, 0.0
    i = int(np.argmax(np.asarray(scores)))
    if float(scores[i]) < 0.0:              # 全部候选 < 0 ⇒ HOLD（与 stage2_score.choose_action 同阈值）
        return None, HOLD_CLS, float(scores[i])
    return ops[i], int(cls_list[i]), float(scores[i])


def _referee(state, me: int, op, *, policy, feat, macro, seed: int,
             max_rounds: int) -> int:
    """**裁判**：落 `op`（None = HOLD）后双方都用策略下到终局（或 `max_rounds`）⇒ 终局 Δhp。

    每次调用都 `clone()` + 新建 `Generator(seed)` ⇒ **两候选 CRN**（同噪声），原 state 不动。
    """
    s = state.clone()
    if op is not None:
        s.apply_operation_list(int(me), [op])
    gen = torch.Generator().manual_seed(int(seed))
    n_macro = len(macro)
    for _r in range(int(max_rounds)):
        if s.terminal:
            break
        for pl in (0, 1):
            if s.terminal:
                break
            av = available_classes(s, int(pl), macro=macro)
            obs = feat.encode_observation(s, int(pl), np.zeros(96))
            board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
            stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
            mask = np.zeros(n_macro, dtype=bool)
            for m_id, _c in av:
                mask[int(m_id)] = True
            with torch.no_grad():
                logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                          torch.as_tensor(mask).view(1, -1))
            cls = int(macro[int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())])
            o = decode_action(s, int(pl), cls, pos_fn=_catalog_pos)
            s.apply_operation_list(int(pl), [] if o is None else [o])
        if not s.terminal:
            s.advance_round()
    return int(s.bases[int(me)].hp) - int(s.bases[1 - int(me)].hp)


def probe_point(state, me: int, *, policy, feat, macro, rounds: int, horizon: int,
                seed: int, ref_seed: int, max_ref_rounds: int) -> dict[str, Any] | None:
    av = available_classes(state, int(me), macro=macro)
    cls_list: list[int] = []
    ops: list[Any] = []
    for _m, c in av:
        c = int(c)
        if c == HOLD_CLS:
            continue
        o = decode_action(state, int(me), c, pos_fn=_catalog_pos)
        if o is None:
            continue
        cls_list.append(c)
        ops.append(o)
    if not ops:
        return None
    t0 = time.perf_counter()
    sc_idle, base_idle = score_ops(state, int(me), ops, mode="idle", horizon=int(horizon))
    t_idle = time.perf_counter() - t0
    t0 = time.perf_counter()
    sc_pol, base_pol = score_ops(state, int(me), ops, mode="policy", policy=policy, feat=feat,
                                 macro=macro, rounds=int(rounds), policy_mode="sample",
                                 seed=int(seed), pos_fn=_catalog_pos)
    t_pol = time.perf_counter() - t0
    op_i, cls_i, best_i = _pick(sc_idle, cls_list, ops)
    op_p, cls_p, best_p = _pick(sc_pol, cls_list, ops)
    # ── 裁判（CRN：同一 ref_seed）────────────────────────────────────────────
    t0 = time.perf_counter()
    dh_idle = _referee(state, me, op_i, policy=policy, feat=feat, macro=macro,
                       seed=int(ref_seed), max_rounds=int(max_ref_rounds))
    dh_pol = _referee(state, me, op_p, policy=policy, feat=feat, macro=macro,
                      seed=int(ref_seed), max_rounds=int(max_ref_rounds))
    t_ref = time.perf_counter() - t0
    # ── 机制读数：HOLD vs 最优建塔 ────────────────────────────────────────────
    build_idx = [k for k, c in enumerate(cls_list) if c == 0]
    def _best_build(sc):
        return float(max(sc[k] for k in build_idx)) if build_idx else None
    return {"round": int(state.round_index), "n_avail": int(len(ops)),
            "cls_list": cls_list,
            "scores_idle": {int(c): float(v) for c, v in zip(cls_list, sc_idle)},
            "scores_policy": {int(c): float(v) for c, v in zip(cls_list, sc_pol)},
            "base_idle": int(base_idle), "base_policy": int(base_pol),
            "op_idle_cls": int(cls_i), "op_pol_cls": int(cls_p),
            "same_pick": bool(cls_i == cls_p),
            "dh_ref_idle": int(dh_idle), "dh_ref_pol": int(dh_pol),
            "delta_referee": int(dh_pol - dh_idle),
            "idle_best_build": _best_build(sc_idle),
            "policy_best_build": _best_build(sc_pol),
            "t_idle_s": t_idle, "t_policy_s": t_pol, "t_referee_s": t_ref}


def summarize(pts: list[dict[str, Any]], games: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(pts)
    div = [p for p in pts if not p["same_pick"]]
    d = np.asarray([p["delta_referee"] for p in div], dtype=np.float64) if div else np.zeros(0)
    better = sum(1 for x in d if x > 0)
    worse = sum(1 for x in d if x < 0)
    tie = int(d.size - better - worse)
    out = {
        "games": len(games), "points": n,
        "divergence_pct": 100.0 * len(div) / max(n, 1),
        "n_div": len(div),
        "on_div_policy_better": int(better), "on_div_tie": int(tie),
        "on_div_idle_better": int(worse),
        "on_div_policy_better_pct": 100.0 * better / max(len(div), 1),
        "delta_referee_mean": float(d.mean()) if d.size else float("nan"),
        "delta_referee_se": (float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")),
        "delta_referee_p50": float(np.percentile(d, 50)) if d.size else float("nan"),
        "delta_referee_p90": float(np.percentile(d, 90)) if d.size else float("nan"),
        "delta_referee_min": float(d.min()) if d.size else float("nan"),
        "delta_referee_max": float(d.max()) if d.size else float("nan"),
        # 全样本（含无分歧；无分歧时 Δ 恒 0，会稀释均值，只作参照）
        "delta_referee_mean_all": float(np.mean([p["delta_referee"] for p in pts])) if pts else float("nan"),
        # 机制读数
        "hold_pct_idle": 100.0 * sum(1 for p in pts if p["op_idle_cls"] == HOLD_CLS) / max(n, 1),
        "hold_pct_policy": 100.0 * sum(1 for p in pts if p["op_pol_cls"] == HOLD_CLS) / max(n, 1),
        "hold_minus_best_build_idle": float(np.mean(
            [-(p["idle_best_build"] or 0.0) for p in pts if p["idle_best_build"] is not None]))
        if any(p["idle_best_build"] is not None for p in pts) else float("nan"),
        "hold_minus_best_build_policy": float(np.mean(
            [-(p["policy_best_build"] or 0.0) for p in pts if p["policy_best_build"] is not None]))
        if any(p["policy_best_build"] is not None for p in pts) else float("nan"),
        "referee_dhp_idle_mean": float(np.mean([p["dh_ref_idle"] for p in pts])) if pts else float("nan"),
        "referee_dhp_policy_mean": float(np.mean([p["dh_ref_pol"] for p in pts])) if pts else float("nan"),
        "cost_s_per_point": float(np.mean([p["t_idle_s"] + p["t_policy_s"] + p["t_referee_s"]
                                           for p in pts])) if pts else float("nan"),
        "cost_s_idle": float(np.sum([p["t_idle_s"] for p in pts])),
        "cost_s_policy": float(np.sum([p["t_policy_s"] for p in pts])),
        "cost_s_referee": float(np.sum([p["t_referee_s"] for p in pts])),
        "winrate": float(np.mean([1.0 if g["winner"] == g["ppo_seat"] else 0.0 for g in games]))
        if games else float("nan"),
        "wall_s": float(sum(g["wall_s"] for g in games)),
    }
    # 分歧 top（按 Δ 排序，看极端案例）
    out["div_extremes"] = sorted(
        [{"round": p["round"], "idle_cls": p["op_idle_cls"], "pol_cls": p["op_pol_cls"],
          "dh_idle": p["dh_ref_idle"], "dh_pol": p["dh_ref_pol"],
          "delta": p["delta_referee"]} for p in div],
        key=lambda q: -q["delta"])[:6] + sorted(
        [{"round": p["round"], "idle_cls": p["op_idle_cls"], "pol_cls": p["op_pol_cls"],
          "dh_idle": p["dh_ref_idle"], "dh_pol": p["dh_ref_pol"],
          "delta": p["delta_referee"]} for p in div],
        key=lambda q: q["delta"])[:3]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                              # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M22 二阶段裁判测试（只读，单进程）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--games", type=int, default=3, help="seed 数（每 seed 两座位）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--every", type=int, default=5, help="每 N 个决策取一个决策点")
    ap.add_argument("--max-points", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=32, help="policy 档的推进回合数")
    ap.add_argument("--horizon", type=int, default=H_DEFAULT, help="idle 档的视界")
    ap.add_argument("--max-ref-rounds", type=int, default=200, help="裁判 rollout 的回合上限")
    ap.add_argument("--ref-seed", type=int, default=12345)
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"),
                    help="**对局**的位置层（裁判与 policy 档内部固定用 catalog）")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    print(f"[m22] ckpt={args.ckpt}（arch={meta.get('arch')}、iter={meta.get('iter')}）；"
          f"stage2: idle H={args.horizon} / policy N={args.rounds}；"
          f"裁判 ≤{args.max_ref_rounds} 回合、ref_seed={args.ref_seed}；"
          f"对局 POS_SOURCE={args.pos_source}", flush=True)

    pts: list[dict[str, Any]] = []
    games: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for gi in range(int(args.games)):
        seed = int(args.seed0) + gi
        for seat in (0, 1):
            from rv4_pkg.ai import AI as Rv4AI

            Rv4AI.log = staticmethod(lambda *a, **k: None)
            rv4 = Rv4AI(seed=int(seed))
            state = make_facade(int(seed), what=f"m22 seed={seed}")
            assert_cpp_engine(state, what="m22")
            rv4.on_match_start(1 - int(seat), int(seed))
            me, opp = int(seat), 1 - int(seat)
            gen = torch.Generator().manual_seed(int(seed) * 1000 + int(seat))
            n_dec, n_pt = 0, 0
            t0 = time.perf_counter()
            for _r in range(512):
                if state.terminal:
                    break
                for pl in (0, 1):
                    if state.terminal:
                        break
                    if pl == me:
                        if n_dec % max(1, int(args.every)) == 0 and len(pts) < int(args.max_points):
                            p = probe_point(state, me, policy=policy, feat=feat, macro=macro,
                                            rounds=int(args.rounds), horizon=int(args.horizon),
                                            seed=int(seed) * 100 + n_pt,
                                            ref_seed=int(args.ref_seed) + n_pt,
                                            max_ref_rounds=int(args.max_ref_rounds))
                            if p is not None:
                                p["seed"] = int(seed)
                                p["seat"] = me
                                pts.append(p)
                                n_pt += 1
                        av = available_classes(state, me, macro=macro)
                        obs = feat.encode_observation(state, me, np.zeros(96))
                        b = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                        st_ = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                        mask = np.zeros(len(macro), dtype=bool)
                        for m_id, _c in av:
                            mask[int(m_id)] = True
                        with torch.no_grad():
                            logp = masked_log_softmax(policy({"board": b, "stats": st_}),
                                                      torch.as_tensor(mask).view(1, -1))
                        cls = int(macro[int(torch.multinomial(logp[0].exp(), 1,
                                                             generator=gen).item())])
                        op, _s = step_decision(state, me, cls, av=av, macro=macro)
                        state.apply_operation_list(me, [] if op is None else [op])
                        n_dec += 1
                    else:
                        state.apply_operation_list(opp, list(rv4.choose_operations(state, opp)))
                if not state.terminal:
                    state.advance_round()
            hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
            games.append({"seed": int(seed), "ppo_seat": me, "hp": hp,
                          "winner": (None if state.winner is None else int(state.winner)),
                          "rounds": int(state.round_index), "points": n_pt,
                          "wall_s": time.perf_counter() - t0})
            print(f"[m22] game {len(games)}/{2 * int(args.games)} seed={seed} seat={seat} "
                  f"hp={hp} rounds={state.round_index} points={n_pt} "
                  f"（累计 {len(pts)} 点）", flush=True)
            if len(pts) >= int(args.max_points):
                break
        if len(pts) >= int(args.max_points):
            break

    res = summarize(pts, games)
    res.update({"ckpt": str(args.ckpt), "pos_source": str(args.pos_source),
                "horizon": int(args.horizon), "rounds": int(args.rounds),
                "max_ref_rounds": int(args.max_ref_rounds), "every": int(args.every),
                "wall_s_all": time.perf_counter() - t_all,
                "checkpoint_meta": {k: meta.get(k) for k in ("arch", "iter", "gamma")}})
    print("\n[m22] ===== 汇总 =====")
    for k in ("points", "games", "divergence_pct", "n_div",
              "on_div_policy_better", "on_div_tie", "on_div_idle_better",
              "on_div_policy_better_pct", "delta_referee_mean", "delta_referee_se",
              "delta_referee_p50", "delta_referee_p90", "delta_referee_min",
              "delta_referee_max", "delta_referee_mean_all",
              "hold_pct_idle", "hold_pct_policy", "hold_minus_best_build_idle",
              "hold_minus_best_build_policy", "referee_dhp_idle_mean",
              "referee_dhp_policy_mean", "cost_s_per_point", "cost_s_idle",
              "cost_s_policy", "cost_s_referee", "winrate", "wall_s_all"):
        v = res.get(k)
        print(f"[m22]   {k:30s} {v if not isinstance(v, float) else round(v, 3)}")
    print(f"[m22]   分歧极端 {res['div_extremes'][:4]}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**res, "pts": pts}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"[m22] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
