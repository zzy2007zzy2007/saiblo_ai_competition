"""M17 · **脚本化造状态探针**：把"能不能到达" 与 "到了会不会做" **彻底分开**（只读，不训练）。

## 为什么需要它（父 agent 提出的机制反驳）

`--ban-classes` 那种"mask 掉动作"的实验有个致命混淆：策略学到的是"**为闪电服务**"的整套计划
（`cd==0 → 攒钱/拆塔 → 放闪电`）。禁掉闪电后这套计划**还在**，只是最后一步永远失败 ⇒ 它可能继续
拆塔攒钱、堆一笔花不出去的死钱。⇒ 那种臂回答的是"禁闪电后策略怎么崩"，不是"有钱会不会投资"。

本探针**绕开动机问题**：状态由**规则**造出来，只把**最后一步**交回原策略：

```
① 回合 0：规则建一座 BASIC（catalog 取第一个可执行位）
② 规则把它升到 QUICK（类 5，60 金币）—— 之前先问一次策略："有 BASIC 塔 + 60 金币，你选什么"（S1）
③ 之后**双方都强制 HOLD**，直到 coins ≥ 275（或 400 回合 / 终局）
④ 一旦 coins ≥ 275 且 SNIPER（类 8）合法 ⇒ **把控制权交回原策略**（S2）：记录它的**完整分布**
```

核心读数：**`P(策略选 SNIPER | SNIPER 合法 & coins≥275 & 有 QUICK)`**。
⇒ 若它不选 ⇒ **偏好/信用分配问题**（与钱无关）；若它选 ⇒ **投资意愿存在、只是路径缺失**
（该做"攒钱课程"，不是稀有度 bonus）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_reach_vs_prefer.py \
    --ckpt training_history/ppo_v3_m5_long/iter0200.pt --seeds 8 \
    --json training_history/ppo_v3_m17/reach_vs_prefer.json
```
⚠️ 机器上可能还有训练在跑 ⇒ **单进程串行**（默认就是这么跑的）。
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
    CLASS_SHORT, POS_SOURCE_ENV, assert_cpp_engine, available_classes,
    decode_action, engine_tag, step_decision)

L2_CLASSES = (1, 5, 9, 13)
L3_CLASSES = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS = 0, 16, 23
SNIPER, QUICK, BASIC_UP = 8, 5, 0
LIGHTNING = 17


def _dist(policy, feat, state, player: int, macro) -> dict[str, Any]:
    """在**当前状态**上问策略：24 类的（mask 后）概率分布 ⇒ 摘要。"""
    av = available_classes(state, int(player), macro=macro)
    av_cls = [int(c) for _m, c in av]
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    board = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
    stats = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _c in av:
        mask[int(m_id)] = True
    with torch.no_grad():
        logp = masked_log_softmax(policy({"board": board, "stats": stats}),
                                  torch.as_tensor(mask).view(1, -1))
    p = logp[0].exp()
    by_cls = {int(c): float(p[i]) for i, c in enumerate(macro)}
    argmax_cls = int(macro[int(torch.argmax(logp[0]).item())])
    return {"avail": av_cls, "n_avail": len(av_cls),
            "p_sniper": by_cls.get(SNIPER, 0.0),
            "p_l3_mass": float(sum(by_cls.get(c, 0.0) for c in L3_CLASSES)),
            "p_l2_mass": float(sum(by_cls.get(c, 0.0) for c in L2_CLASSES)),
            "p_hold": by_cls.get(HOLD_CLS, 0.0), "p_build": by_cls.get(BUILD_CLS, 0.0),
            "p_down": by_cls.get(DOWNGRADE_CLS, 0.0),
            "p_lightning": by_cls.get(LIGHTNING, 0.0),
            "argmax_cls": argmax_cls, "by_cls": by_cls}


def one_trial(policy, feat, macro, *, seed: int, ppo_seat: int, max_rounds: int,
              l2_cost: int = 60, l3_cost: int = 275, reserve: int = 15) -> dict[str, Any]:
    """一局试验：**先攒钱、再造塔**（这样塔不用在攒钱阶段活下来）。

    `coins ≥ reserve + l2_cost + l3_cost` ⇒ 建 BASIC（花 `reserve`）→ 规则升 QUICK（花 `l2_cost`）
    ⇒ 此刻硬币仍 ≥ `l3_cost`，问策略（S1 = 有 BASIC 塔那一刻，S2 = 有 QUICK 塔那一刻）。
    """
    state = make_facade(int(seed), what=f"m17 reach seed={seed}")
    assert_cpp_engine(state, what="m17-reach")
    me, opp = int(ppo_seat), 1 - int(ppo_seat)
    out: dict[str, Any] = {"seed": int(seed), "ppo_seat": me, "engine": engine_tag(state)}

    def hold_both_until(cond, limit: int) -> int:
        """双方强制 HOLD 直到 `cond()` 为真 / 终局 / limit 回合 ⇒ 返回实际回合数。"""
        n = 0
        while not state.terminal and n < int(limit) and not cond():
            state.apply_operation_list(0, [])
            state.apply_operation_list(1, [])
            state.advance_round()
            n += 1
        return n

    # ① 先攒钱（此时**场上没有己方塔** ⇒ 不用担心塔在攒钱阶段被打掉）
    need = int(reserve) + int(l2_cost) + int(l3_cost)
    n0 = hold_both_until(lambda: int(state.coins[me]) >= need, int(max_rounds))
    out["rounds_to_need"] = int(n0)
    out["coins_at_need"] = int(state.coins[me])
    out["hp_at_need"] = [int(state.bases[0].hp), int(state.bases[1].hp)]
    out["terminal_before_need"] = bool(state.terminal)

    # ② 规则建一座 BASIC ⇒ **S1**（2 级升级合法）
    op = decode_action(state, me, BUILD_CLS, pos_fn=None) if not state.terminal else None
    if op is None:
        return {**out, "ok": False, "why": "建不了塔（catalog 找不到合法位 / 已终局）"}
    state.apply_operation_list(me, [op])
    state.apply_operation_list(opp, [])
    state.advance_round()
    s1 = _dist(policy, feat, state, me, macro)
    out["s1"] = s1
    out["s1_coins"] = int(state.coins[me])
    out["s1_hp"] = [int(state.bases[0].hp), int(state.bases[1].hp)]

    # ③ 规则升到 QUICK ⇒ **S2**（SNIPER 合法吗？）
    op5 = decode_action(state, me, QUICK, pos_fn=None)
    up_ok = op5 is not None
    if up_ok:
        state.apply_operation_list(me, [op5])
        state.apply_operation_list(opp, [])
        state.advance_round()
    out["rule_upgrade_to_quick_ok"] = bool(up_ok)
    out["s2_coins"] = int(state.coins[me])
    out["s2_rounds_total"] = int(state.round_index)
    out["s2_hp"] = [int(state.bases[0].hp), int(state.bases[1].hp)]
    from my_ai.az_intent.ppo_v3_pos import tower_type_to_class

    _m = tower_type_to_class()
    out["s2_tower_classes"] = [_m.get(int(t.tower_type)) for t in state.towers_of(me)]
    out["s2"] = _dist(policy, feat, state, me, macro) if up_ok else None
    out["ok"] = True
    return out


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [t for t in trials if t.get("ok")]
    s1 = [t for t in ok if t.get("s1")]
    s2 = [t for t in ok if t.get("s2")]
    with_sniper = [t for t in s2 if SNIPER in t["s2"]["avail"]]
    n = max(len(ok), 1)

    def mean_of(rs, f):
        v = [f(r) for r in rs]
        return float(np.mean(v)) if v else float("nan")

    reached = [t for t in ok if int(t["s2_coins"]) >= 275 and not t["terminal_before_need"]]
    return {
        "trials": len(trials), "ok": len(ok),
        "fail_why": [t.get("why") for t in trials if not t.get("ok")],
        "quick_upgrade_ok_pct": 100.0 * sum(1 for t in ok if t["rule_upgrade_to_quick_ok"]) / n,
        "reached_275_pct": 100.0 * len(reached) / n,
        "coins_at_s2": {"mean": mean_of(ok, lambda t: t["s2_coins"]),
                        "p50": float(np.percentile([t["s2_coins"] for t in ok], 50)) if ok else None,
                        "p90": float(np.percentile([t["s2_coins"] for t in ok], 90)) if ok else None,
                        "max": float(max(t["s2_coins"] for t in ok)) if ok else None},
        "rounds_to_need": (
            float(np.mean([t["rounds_to_need"] for t in reached])) if reached else None),
        "sniper_legal_pct_of_ok": 100.0 * len(with_sniper) / n,
        # ★ 核心读数
        "P_SNIPER_given_legal": mean_of(with_sniper, lambda t: t["s2"]["p_sniper"]),
        "P_l3_mass_given_legal": mean_of(with_sniper, lambda t: t["s2"]["p_l3_mass"]),
        "P_lightning_given_legal": mean_of(with_sniper, lambda t: t["s2"]["p_lightning"]),
        "argmax_is_sniper_pct": (100.0 * sum(1 for t in with_sniper
                                             if t["s2"]["argmax_cls"] == SNIPER) / max(len(with_sniper), 1)),
        "argmax_hist": _hist([t["s2"]["argmax_cls"] for t in with_sniper]),
        "mean_dist_at_state": _mean_dist(with_sniper),
        # S1（BASIC + 60 金币 ⇒ 2 级升级合法）
        "P_l2_mass_at_s1": mean_of(s1, lambda t: t["s1"]["p_l2_mass"]),
        "p_l2_given_avail_at_s1": (100.0 * sum(1 for t in s1 if t["s1"]["p_l2_mass"] > 0)
                                   / max(len(s1), 1)),
        "argmax_hist_s1": _hist([t["s1"]["argmax_cls"] for t in s1]),
        "coins_at_s1": {"mean": mean_of(s1, lambda t: t["s1_coins"])},
        "rounds_to_need": mean_of(s1, lambda t: t["rounds_to_need"]),
        "hp_at_s1": {str(i): mean_of(s1, lambda t, i=i: t["s1_hp"][i]) for i in (0, 1)},
        "hp_at_s2": {str(i): mean_of(s2, lambda t, i=i: t["s2_hp"][i]) for i in (0, 1)},
    }


def _hist(cls: list[int]) -> dict[str, int]:
    h: dict[str, int] = {}
    for c in cls:
        h[str(int(c))] = h.get(str(int(c)), 0) + 1
    return h


def _mean_dist(rs: list[dict[str, Any]]) -> dict[str, float]:
    if not rs:
        return {}
    keys = set()
    for r in rs:
        keys |= {str(k) for k in r["s2"]["by_cls"]}
    out = {}
    for k in sorted(keys, key=lambda x: int(x)):
        v = [r["s2"]["by_cls"].get(int(k), 0.0) for r in rs]
        m = float(np.mean(v))
        if m > 1e-4:
            out[f"{k}:{CLASS_SHORT[int(k)]}"] = round(m, 4)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                                 # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M17 脚本化造状态探针（只读）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--seeds", type=int, default=8, help="seed 数（每 seed 两个座位 ⇒ 2×seeds 次试验）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp"))
    ap.add_argument("--l3-cost", type=int, default=275)
    ap.add_argument("--ban-classes", default="",
                    help="**M17**：透传给 AZAI_PPO_V3_BAN_CLASSES（探针 X 臂时必须与训练一致）")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    import os

    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    if str(getattr(args, "ban_classes", "")).strip():
        from my_ai.az_intent.ppo_v3_pos import BAN_ENV

        os.environ[BAN_ENV] = str(args.ban_classes).strip()
        print(f"[m17r] ban_classes = {os.environ[BAN_ENV]}", flush=True)
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    print(f"[m17r] ckpt={args.ckpt}（arch={meta.get('arch')}、iter={meta.get('iter')}）；"
          f"M={len(macro)}；POS_SOURCE={args.pos_source}；l3_cost={args.l3_cost}", flush=True)

    trials: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(int(args.seeds)):
        seed = int(args.seed0) + i
        for seat in (0, 1):
            t = one_trial(policy, feat, macro, seed=seed, ppo_seat=seat,
                          max_rounds=int(args.max_rounds), l3_cost=int(args.l3_cost))
            trials.append(t)
            if t.get("ok"):
                s1, s2 = t.get("s1"), t.get("s2")
                print(f"[m17r] seed={seed} seat={seat} rounds={t['s2_rounds_total']} "
                      f"coins@S1={t['s1_coins']} coins@S2={t['s2_coins']} "
                      f"quick_ok={t['rule_upgrade_to_quick_ok']} terminal={t['terminal_before_need']} "
                      f"| S1 p(2级)={s1['p_l2_mass']:.3f} argmax="
                      f"{CLASS_SHORT.get(s1['argmax_cls'], s1['argmax_cls'])}"
                      + (f" | S2 SNIPER可用={SNIPER in s2['avail']} p(SNIPER)={s2['p_sniper']:.4f} "
                         f"p(3级)={s2['p_l3_mass']:.4f} argmax="
                         f"{CLASS_SHORT.get(s2['argmax_cls'], s2['argmax_cls'])}" if s2 else ""),
                      flush=True)
            else:
                print(f"[m17r] seed={seed} seat={seat} ✗ {t.get('why')}", flush=True)

    res = summarize(trials)
    res.update({"ckpt": str(args.ckpt), "pos_source": str(args.pos_source),
                "l3_cost": int(args.l3_cost), "wall_s": time.perf_counter() - t0,
                "checkpoint_meta": {k: meta.get(k) for k in ("arch", "iter", "gamma")}})
    print("\n[m17r] ===== 汇总 =====")
    for k in ("trials", "ok", "quick_upgrade_ok_pct", "reached_275_pct", "coins_at_s2",
              "rounds_to_need", "sniper_legal_pct_of_ok",
              "**P_SNIPER_given_legal**", "P_l3_mass_given_legal", "P_lightning_given_legal", "argmax_is_sniper_pct",
              "argmax_hist", "mean_dist_at_state", "P_l2_mass_at_s1", "argmax_hist_s1",
              "coins_at_s1", "rounds_to_need", "hp_at_s1", "hp_at_s2", "wall_s"):
        kk = k.replace("**", "")
        print(f"[m17r]   {kk:28s} {res.get(kk)}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m17r] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
