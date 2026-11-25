"""**只读**探针：从已有 train.jsonl 里核对审计问题 A（剂量/值网）与 B（两套门控 `N_j` 的同源同刻）。

不训练、不改任何东西、不写任何 out-dir：纯读 `training_history/*/train.jsonl` + 算术。
配套文档：`docs/ppo_pipeline_audit_20261123.md`。

用法（仓库根目录）::

    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P code/_audit_ppo/probe_jsonl.py all
    $P code/_audit_ppo/probe_jsonl.py e20      # 剂量是否随 iter 塌（值网/优势的量级）
    $P code/_audit_ppo/probe_jsonl.py e21      # E21（可能在跑）的快照
    $P code/_audit_ppo/probe_jsonl.py nj       # goal 门控的 N_j(hit) 口径核对
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

ROOT = _REPO / "training_history"


def load(name: str):
    p = ROOT / name / "train.jsonl"
    if not p.exists():
        return None
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def g(rec: dict, k: str, default=float("nan")):
    v = rec.get(k)
    return default if v is None else v


def e20():
    """A：剂量（r_aux_std/adv_std）随 iter 的变化 + 值网尺度的变化。"""
    recs = load("ppo_v3_e20_lowfreq_reward")
    print(f"[E20] iters={len(recs)}")
    print("iter  r_aux_std  adv_std  ratio%   V_std   V_mean  G_std  expl_var  sigma  ret_norm  critic")
    for r in recs[:6] + recs[-3:]:
        ra = g(r, "explore_r_aux_std", float("nan"))
        ad = g(r, "adv_std", float("nan"))
        r_ = (100.0 * ra / ad) if ad == ad and ad else float("nan")
        print(f"{r['iter']:>4}  {ra:9.4f} {ad:8.4f} {r_:7.3f} "
              f"{g(r,'V_std',float('nan')):8.4f} {g(r,'V_mean',float('nan')):8.4f} "
              f"{g(r,'G_std',float('nan')):7.4f} {g(r,'explained_var',float('nan')):8.4f} "
              f"{g(r,'sigma',float('nan'))!s:>7} {r.get('ret_norm')} {r.get('critic')}")
    ra0, ra1 = g(recs[0], "explore_r_aux_std"), g(recs[-1], "explore_r_aux_std")
    ad0, ad1 = g(recs[0], "adv_std"), g(recs[-1], "adv_std")
    print(f"[E20] r_aux_std {ra0:.4f} -> {ra1:.4f} (x{ra1/ra0:.3f}) ; "
          f"adv_std {ad0:.4f} -> {ad1:.4f} (x{ad1/ad0:.3f})  "
          f"⇒ 剂量塌是 r_aux 自己塌，不是 adv 变大")
    print(f"[E20] V_std {g(recs[0],'V_std'):.4f} -> {g(recs[-1],'V_std'):.4f}")


def e21_live():
    """E21 正在跑 ⇒ 读的是某个时刻的快照（只读，不加锁、不写）。"""
    recs = load("ppo_v3_e21_both_long")
    if not recs:
        print("[E21] 还没有 train.jsonl")
        return
    print(f"\n[E21] iters={len(recs)}（在读的快照里）")
    print("iter beta  raux_std adv_std ratio%  absmean over_r  V_std  t_open_gb t_open_ex minhit upg_l2")
    for r in recs:
        ra = r.get("explore_r_aux_std") or float("nan")
        ad = r.get("adv_std") or float("nan")
        print(f"{r['iter']:>4} {r.get('explore_beta'):>5} {ra:9.4f} {ad:8.3f} "
              f"{100*ra/ad if ad else float('nan'):6.2f} "
              f"{r.get('explore_r_aux_abs_mean') or float('nan'):8.4f} "
              f"{r.get('explore_over_r') or float('nan'):7.4f} "
              f"{r.get('V_std') or float('nan'):7.4f} "
              f"{str(r.get('goal_bias_gate_t_open')):>9} "
              f"{str(r.get('explore_beta_gate_t_open')):>9} "
              f"{r.get('explore_beta_gate_min')!s:>6} {r.get('upg_l2')!s:>6}")
    rs = [r.get("explore_r_aux_std") for r in recs[1:]]
    ad = [r.get("adv_std") for r in recs[1:]]
    rat = sorted(100 * a / b for a, b in zip(rs, ad) if a and b)
    if rat:
        mid = rat[len(rat) // 2]
        print(f"[E21] iter>=1 的 ratio: mean={sum(rat)/len(rat):.2f}%  median={mid:.2f}%  "
              f"min={rat[0]:.2f}%  max={rat[-1]:.2f}%   ← 标定目标是 10-25%")
    print("[E21] ⚠️ β 恒 4.0 但剂量塌 ⇒ `--explore-beta-gate-*` 只锁 β，锁不住 β·Δf")


def nj_same_source(name: str = "ppo_v3_e16_hitgate_k50", pool=(5, 9, 8)):
    """B：goal-bias 的 `N_j`(hit) 是否 == 累积 class_hist（= 奖励版口径），且都"不含本 iter"。"""
    recs = load(name)
    if not recs:
        print(f"[{name}] 缺")
        return
    print(f"\n[{name}] N_j 口径核对（macro 槽位 == 类号，本仓库恒等）")
    cum = None
    bad = 0
    for r in recs:
        h = r.get("class_hist")
        if h is None:
            continue
        n_hit = r.get("goal_bias_n_hit") or {}
        if cum is not None and n_hit:
            for c in pool:
                got = int(n_hit.get(str(c), 0))
                exp_prev = int(cum[c])
                if got != exp_prev:
                    bad += 1
                    if bad <= 6:
                        print(f"   iter {r['iter']} cls {c}: n_hit={got} vs 累加到上一 iter 的 "
                              f"class_hist={exp_prev} 差 {got-exp_prev}")
        if cum is None:
            cum = [0] * len(h)
        for i, v in enumerate(h):
            cum[i] += int(v)
    print(f"   `goal_bias_n_hit` vs 累积 class_hist：不一致 = {bad} / {len(recs)*len(pool)}")
    cum = None
    bad2 = 0
    rows = []
    for r in recs:
        h = r.get("class_hist")
        if h is None:
            continue
        if cum is None:
            cum = [0] * len(h)
        mh = r.get("goal_bias_gate_min_hit")
        if mh is not None:
            pure = min(int(cum[c]) for c in pool)
            rows.append((r["iter"], int(mh), pure))
            if pure != int(mh):
                bad2 += 1
        for i, v in enumerate(h):
            cum[i] += int(v)
    print(f"   门控 `min_hit` vs min(累积 class_hist)：不一致 = {bad2} / {len(rows)}")
    print(f"   前 5 行 (iter, gate_min_hit, 独立复算) = {rows[:5]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "e20"):
        e20()
    if which in ("all", "e21"):
        e21_live()
    if which in ("all", "nj"):
        nj_same_source()
