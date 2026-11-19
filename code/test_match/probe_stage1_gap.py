"""M19 · **"PPO 一阶段" vs "MC-rollout 一阶段"**：一致率与 Δhp 后悔（只读，不训练）。

## 结构映射（用户澄清）

那个很强的 `pin` 搜索是**两阶段**：阶段 1 = **MC rollout** 造候选（"类 + 位置网 top-1" 打出去，
静默推进若干回合看血量差）；阶段 2 = s1hp 式评估选一个。
我们的管线：**阶段 1 = PPO 网络**（一次前向 3 ms，替代 MC rollout），**阶段 2 = s1hp**（同构）。

⇒ 本探针回答：**PPO 的一阶段与 MC 一阶段有多一致、值多少 HP？**

## 口径（与部署 / `light_s1hp` 同一份实现）

在 **vs rule_v4** 的对局里取真实局面（`m5_long/iter0200`、`sample`、`s1hp` 位置层）。每个局面：

1. **PPO 的选择**：mask 后 `argmax` 类 与 `sample` 类；
2. **每个合法类 c 的 MC 分数**：`op = decode_action(state, player, c)`（该类自己的位置层：
   BUILD/LIGHTNING 走 s1hp、其余走 catalog）⇒ `Δhp(c) = rollout_hp_us_after(state, p, H, [op]) − hold_hp`。
   ⚠️ 这与 `light_s1hp.score_cells_s1hp` 的**打分是同一个函数**（`rollout_hp_us_after`），
   只是"每个类只取它的**最优位置**（位置层给的那个）"⇒ 成本 ~|avail| 次 rollout，而不是"所有格"；
3. **MC 一阶段选择** = `argmax_c Δhp(c)`。

## 读数

* 一致率 `P(PPO_argmax == MC)`（总 / HOLD 子集 / 非 HOLD 子集）；
* **Δhp 后悔** `= Δhp(MC_best) − Δhp(PPO_argmax)`：mean / p50 / p90；
* 分歧时的方向（PPO 平均差多少 HP）；
* 双方都选 HOLD 的比例；成本（每局面耗时、|合法类| 分布）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_stage1_gap.py --ckpt training_history/ppo_v3_m5_long/iter0200.pt \
    --games 6 --every 3 --json training_history/ppo_v3_m19/stage1_gap.json
```
⚠️ 单进程串行（进程纪律 ≤6）。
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

from my_ai.az_intent.light_s1hp import H_DEFAULT, rollout_hp_us_after            # noqa: E402
from my_ai.az_intent.ppo_v3 import masked_log_softmax                          # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade            # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                       # noqa: E402
    POS_SOURCE_ENV, assert_cpp_engine, available_classes, class_semantics,
    decode_action, engine_tag, step_decision)

HOLD_CLS = 23


def _ppo_choice(policy, feat, state, player: int, macro, *, gen=None):
    """PPO 侧：`(argmax_cls, sample_cls, av, logp_row)`。"""
    av = available_classes(state, int(player), macro=macro)
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    am = int(macro[int(torch.argmax(logp[0]).item())])
    if gen is None:
        sm = am
    else:
        sm = int(macro[int(torch.multinomial(logp[0].exp(), 1, generator=gen).item())])
    return am, sm, av, logp[0]


def mc_stage1(state, player: int, av, *, horizon: int) -> dict[str, Any]:
    """**MC 一阶段**：每个合法类用它的位置层解出 op，`Δhp = rollout_hp_us_after − hold_hp`。"""
    hold_hp = rollout_hp_us_after(state, int(player), int(horizon), ())
    scores: dict[int, float] = {}
    fails: list[int] = []
    for _m, c in av:
        c = int(c)
        t0 = time.perf_counter()
        op = decode_action(state, int(player), c)
        if op is None:
            fails.append(c)
            continue
        hp = rollout_hp_us_after(state, int(player), int(horizon), [op])
        scores[c] = float(hp - hold_hp)
        del t0
    best_c = max(scores, key=lambda k: scores[k]) if scores else None
    return {"hold_hp": int(hold_hp), "scores": scores, "best_cls": best_c,
            "fails": fails}


def play_and_probe(policy, feat, macro, *, seed: int, ppo_seat: int, max_rounds: int,
                   every: int, horizon: int, max_positions: int,
                   collect: list[dict[str, Any]]) -> dict[str, Any]:
    from rv4_pkg.ai import AI as Rv4AI

    Rv4AI.log = staticmethod(lambda *a, **k: None)
    rv4 = Rv4AI(seed=int(seed))
    state = make_facade(int(seed), what=f"m19 seed={seed}")
    assert_cpp_engine(state, what="m19")
    rv4.on_match_start(1 - int(ppo_seat), int(seed))
    me, opp = int(ppo_seat), 1 - int(ppo_seat)
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(ppo_seat))
    t0 = time.perf_counter()
    n_dec = n_probe = 0
    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        for player in (0, 1):
            if state.terminal:
                break
            if int(player) == me:
                if (n_dec % max(1, int(every)) == 0) and len(collect) < int(max_positions):
                    am, sm, av, _lp = _ppo_choice(policy, feat, state, me, macro, gen=gen)
                    t1 = time.perf_counter()
                    mc = mc_stage1(state, me, av, horizon=horizon)
                    dt = time.perf_counter() - t1
                    if mc["best_cls"] is not None:
                        collect.append({
                            "seed": int(seed), "seat": me, "round": int(state.round_index),
                            "n_avail": int(len(av)), "ppo_argmax": int(am), "ppo_sample": int(sm),
                            "mc_best": int(mc["best_cls"]),
                            "mc_scores": {str(k): v for k, v in mc["scores"].items()},
                            "ppo_dhp": mc["scores"].get(int(am)),
                            "mc_dhp": mc["scores"][int(mc["best_cls"])],
                            "hold_hp": int(mc["hold_hp"]), "mc_s": float(dt),
                            "n_fail": int(len(mc["fails"])),
                        })
                        n_probe += 1
                    # 用 sample 的动作继续打（与评测口径一致）
                    op, _s = step_decision(state, me, sm, av=av, macro=macro)
                    ops = [] if op is None else [op]
                else:
                    am, sm, av, _lp = _ppo_choice(policy, feat, state, me, macro, gen=gen)
                    op, _s = step_decision(state, me, sm, av=av, macro=macro)
                    ops = [] if op is None else [op]
                n_dec += 1
            else:
                ops = list(rv4.choose_operations(state, int(player)))
            state.apply_operation_list(int(player), ops)
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    return {"seed": int(seed), "ppo_seat": me, "hp": hp,
            "winner": (None if state.winner is None else int(state.winner)),
            "rounds": int(state.round_index), "decisions": n_dec, "probed": n_probe,
            "wall_s": time.perf_counter() - t0, "engine": engine_tag(state)}


def summarize(rows: list[dict[str, Any]], games: list[dict[str, Any]]) -> dict[str, Any]:
    def _agree(sub: list[dict[str, Any]], key: str = "ppo_argmax") -> float:
        return 100.0 * sum(1 for r in sub if r[key] == r["mc_best"]) / max(len(sub), 1)

    both_hold = [r for r in rows if r["ppo_argmax"] == HOLD_CLS and r["mc_best"] == HOLD_CLS]
    ppo_hold = [r for r in rows if r["ppo_argmax"] == HOLD_CLS]
    mc_hold = [r for r in rows if r["mc_best"] == HOLD_CLS]
    nonhold = [r for r in rows if r["ppo_argmax"] != HOLD_CLS or r["mc_best"] != HOLD_CLS]
    reg = [r["mc_dhp"] - (r["ppo_dhp"] if r["ppo_dhp"] is not None else 0.0) for r in rows]
    reg_s = np.asarray(reg, dtype=np.float64) if reg else np.zeros(0)
    diverge = [r for r in rows if r["ppo_argmax"] != r["mc_best"]]
    cost = [r["mc_s"] for r in rows]
    nav = [r["n_avail"] for r in rows]
    agree = [r for r in rows if r["ppo_argmax"] == r["mc_best"]]
    return {
        "games": len(games), "positions": len(rows),
        "n_avail_mean": float(np.mean(nav)) if nav else float("nan"),
        "n_avail_p90": float(np.percentile(nav, 90)) if nav else float("nan"),
        "agree_pct": _agree(rows),
        "agree_pct_sample": _agree(rows, "ppo_sample"),
        "agree_pct_nonhold": _agree(nonhold),
        "both_hold_pct": 100.0 * len(both_hold) / max(len(rows), 1),
        "ppo_hold_pct": 100.0 * len(ppo_hold) / max(len(rows), 1),
        "mc_hold_pct": 100.0 * len(mc_hold) / max(len(rows), 1),
        "regret_mean": float(reg_s.mean()) if reg_s.size else float("nan"),
        "regret_p50": float(np.percentile(reg_s, 50)) if reg_s.size else float("nan"),
        "regret_p90": float(np.percentile(reg_s, 90)) if reg_s.size else float("nan"),
        "regret_gt_1hp_pct": 100.0 * float((reg_s > 1.0).mean()) if reg_s.size else float("nan"),
        "regret_gt_5hp_pct": 100.0 * float((reg_s > 5.0).mean()) if reg_s.size else float("nan"),
        "regret_diverge_mean": (float(np.mean([r["mc_dhp"] - (r["ppo_dhp"] or 0.0)
                                               for r in diverge])) if diverge else float("nan")),
        "n_diverge": len(diverge),
        "mc_win_pct_on_diverge": (100.0 * sum(1 for r in diverge
                                             if r["mc_dhp"] > (r["ppo_dhp"] or 0.0))
                                  / max(len(diverge), 1)),
        "cost_s_per_position": float(np.mean(cost)) if cost else float("nan"),
        "cost_s_total": float(np.sum(cost)),
        "winrate": float(np.mean([1.0 if g["winner"] == g["ppo_seat"] else 0.0 for g in games])),
        "wall_s": float(sum(g["wall_s"] for g in games)),
        "top_diverge": sorted(
            [{"seed": r["seed"], "seat": r["seat"], "round": r["round"],
              "ppo": r["ppo_argmax"], "mc": r["mc_best"],
              "ppo_dhp": r["ppo_dhp"], "mc_dhp": r["mc_dhp"]}
             for r in diverge], key=lambda d: -(d["mc_dhp"] - (d["ppo_dhp"] or 0.0)))[:10],
        "agree_dhp_hist": {str(k): int(v) for k, v in
                           zip(*np.unique([round(r["mc_dhp"] - (r["ppo_dhp"] or 0.0))
                                           for r in agree], return_counts=True))} if agree else {},
    }


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                              # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M19 一阶段 gap 探针（只读）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--games", type=int, default=6, help="seed 数（每 seed 两座位 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--every", type=int, default=3, help="每 N 个决策探一次")
    ap.add_argument("--max-positions", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=H_DEFAULT)
    ap.add_argument("--pos-source", default="s1hp", choices=("catalog", "s1hp"))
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
    print(f"[m19] ckpt={args.ckpt}（arch={meta.get('arch')}、iter={meta.get('iter')}）；"
          f"H={args.horizon}；every={args.every}；POS_SOURCE={args.pos_source}", flush=True)
    rows: list[dict[str, Any]] = []
    games: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(int(args.games)):
        seed = int(args.seed0) + i
        for seat in (0, 1):
            g = play_and_probe(policy, feat, macro, seed=seed, ppo_seat=seat,
                               max_rounds=int(args.max_rounds), every=int(args.every),
                               horizon=int(args.horizon),
                               max_positions=int(args.max_positions), collect=rows)
            games.append(g)
            print(f"[m19] game {len(games)}/{2 * int(args.games)} seed={seed} seat={seat} "
                  f"hp={g['hp']} rounds={g['rounds']} dec={g['decisions']} "
                  f"probed={g['probed']} {g['wall_s']:.1f}s（累计局面 {len(rows)}）", flush=True)
            if len(rows) >= int(args.max_positions):
                break
        if len(rows) >= int(args.max_positions):
            break
    res = summarize(rows, games)
    res.update({"ckpt": str(args.ckpt), "pos_source": str(args.pos_source),
                "horizon": int(args.horizon), "every": int(args.every),
                "wall_s_all": time.perf_counter() - t0,
                "checkpoint_meta": {k: meta.get(k) for k in ("arch", "iter", "gamma")}})
    print("\n[m19] ===== 汇总 =====")
    for k in ("positions", "games", "n_avail_mean", "n_avail_p90",
              "agree_pct", "agree_pct_sample", "agree_pct_nonhold",
              "both_hold_pct", "ppo_hold_pct", "mc_hold_pct",
              "regret_mean", "regret_p50", "regret_p90", "regret_gt_1hp_pct",
              "regret_gt_5hp_pct", "n_diverge", "regret_diverge_mean",
              "mc_win_pct_on_diverge", "cost_s_per_position", "cost_s_total",
              "winrate", "wall_s_all"):
        v = res.get(k)
        print(f"[m19]   {k:24s} {v if not isinstance(v, float) else round(v, 3)}")
    print(f"[m19]   分歧 top10 {res['top_diverge'][:5]}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**res, "rows": rows}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"[m19] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
