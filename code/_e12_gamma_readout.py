"""E12（γ=0.99 单变量）的读数：四条判据 + 与 E8b（γ=0.98）同窗口 Δ。

只读 `train.jsonl`（不载 ckpt、不跑对局）⇒ 可以在训练结束后立刻跑，零成本。

判据口径（`docs/e12_gamma099_20261123.md`）：
  ① **升级（二阶跳转）**：`upg_l1` / `upg_l2` / `upg_trans_hist`
     —— `upg_trans_hist` 的键 = `父塔型:子塔型`（TowerType 数值，0=BASIC、23=SNIPER）
     —— `upg_l2` 的定义见 `ppo_v3_collect.py:936`：**子塔型 ≥ 10** 的那一跳
     ⇒ 二阶跳转 = 直方图里出现 `p:23`（或任何子塔型 ≥ 10 的键）
  ② **行为**：HOLD% / 建 / 拆 / 闪电每局 / coins_p50,p90 / 塔存活（`tower_life_mean`，若该 arm 的
     代码版本有落盘）、类份额八项恒等式
  ③ **critic**：`explained_var`（末 10 iter 均值；同时给全窗口、头 5）—— γ 变大 ⇒ 回报方差变大，
     最容易在这里退化
  ④ **稳定性**：`ratio_p99` / `clip_frac` / `entropy` / `approx_kl`（阈值 3.0 / 0.2 / >0.3 / 0.02）

用法：
  python code/_e12_gamma_readout.py --dir training_history/ppo_v3_e12_gamma099 \
      --vs training_history/ppo_v3_e8b_scratch_control [--tail 10]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                       # noqa: E402

#: 类分组（与 `_explore_arm_readout.py` 逐字一致 ⇒ 与 E8b/E9/E10/E11 的份额口径可对）
G_BUILD, G_L1 = (0,), (1, 5, 9)
G_L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
G_AMB, G_LIGHT, G_OTH = (13,), (17,), (18, 19, 20, 21, 22)
G_DOWN, G_HOLD = (16,), (23,)

BEHAVIOR = ("hold_pct", "build_per_game", "demolish_per_game", "lightning_per_game",
            "coins_p50", "coins_p90", "coins_p10")
CRITIC = ("explained_var", "V_mean", "V_std", "v_target_std", "v_pred_std", "adv_std")
STAB = ("ratio_p99", "clip_frac", "entropy", "approx_kl")
STAB_THR = {"ratio_p99": 3.0, "clip_frac": 0.2, "entropy": 0.3, "approx_kl": 0.02}
LIFE = ("tower_life_mean", "tower_life_n_per_game", "tower_born_per_game", "rounds_per_game")
UPG_MECH = ("upg_l1", "upg_l2", "upg_producer_root", "upg_cls_hits", "upg_hist_mismatch",
            "n_upg_avail", "upg_argmax_pct", "upg_sampled_pct")


def load_rows(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    if not p.exists():
        print(f"[readout] {d} 没有 train.jsonl ⇒ 还没跑到")
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def mean_of(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows
         if r.get(key) is not None and np.isfinite(float(r[key]))]
    return float(np.mean(v)) if v else float("nan")


def max_of(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows
         if r.get(key) is not None and np.isfinite(float(r[key]))]
    return float(np.max(v)) if v else float("nan")


def shares(rows: list[dict]) -> dict[str, float]:
    h = np.zeros(24, dtype=np.float64)
    for r in rows:
        h += np.asarray(r.get("class_hist") or np.zeros(24), dtype=np.float64)
    tot = float(h.sum()) or 1.0
    p = 100.0 * h / tot

    def s(idxs) -> float:
        return float(sum(p[i] for i in idxs))

    return {"HOLD": s(G_HOLD), "建": s(G_BUILD), "拆": s(G_DOWN), "升L1": s(G_L1),
            "升L2": s(G_L2), "类13": s(G_AMB), "闪": s(G_LIGHT), "其他": s(G_OTH)}


def trans_hist(rows: list[dict]) -> collections.Counter:
    agg: collections.Counter = collections.Counter()
    for r in rows:
        for k, v in (r.get("upg_trans_hist") or {}).items():
            agg[str(k)] += int(v)
    return agg


def split_trans(hist: collections.Counter) -> tuple[dict, dict]:
    """按子塔型分桶：< 10 = 一阶（L1）、>= 10 = 二阶（L2）。"""
    l1 = {k: v for k, v in hist.items() if int(k.split(":")[1]) < 10}
    l2 = {k: v for k, v in hist.items() if int(k.split(":")[1]) >= 10}
    return l1, l2


def _top(hist: dict, n: int = 12) -> str:
    if not hist:
        return "（无）"
    items = sorted(hist.items(), key=lambda kv: -kv[1])[:n]
    return "、".join(f"`{k}`={v:,}" for k, v in items)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="被测臂 out-dir（E12）")
    ap.add_argument("--vs", default="", help="对照臂 out-dir（E8b，γ=0.98）")
    ap.add_argument("--tail", type=int, default=10)
    ap.add_argument("--head", type=int, default=5)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                    # noqa: BLE001
        pass

    d = Path(args.dir)
    rows = load_rows(d)
    if not rows:
        return 1
    tail, head = rows[-args.tail:], rows[:args.head]
    print(f"\n## `{d.name}` — {len(rows)} 条 train.jsonl（iter {int(rows[0]['iter'])}..{int(rows[-1]['iter'])}）")
    print(f"- γ = **{rows[0].get('gamma')}**、gae_lam = {rows[0].get('gae_lam')}、"
          f"decisions/iter ≈ {mean_of(tail, 'decisions'):.0f}、墙钟 {mean_of(tail, 'wall_iter_s'):.1f} s")
    # `gates_pass` 是"通过的门数"（int），`gates` 是逐门 dict ⇒ 全过 = 没有 False 的门
    bad_gate_iters = [int(r["iter"]) for r in rows
                      if any(v is False for v in (r.get("gates") or {}).values())]
    print(f"- 闸门：失败 iter = {bad_gate_iters if bad_gate_iters else '无'}"
          f"（逐门 `{list((rows[-1].get('gates') or {}).keys())}`）")

    # ── ① 升级（二阶跳转是本实验的主读数）──────────────────────────────
    print("\n### ① 升级：一阶 / 二阶跳转")
    print("| 窗口 | upg_l1/iter | **upg_l2/iter** | upg_l2 合计 | 二阶直方图 |")
    print("|---|---|---|---|---|")
    for nm, rr in (("前 %d" % args.head, head), ("尾 %d" % args.tail, tail), ("全部 %d" % len(rows), rows)):
        _, l2h = split_trans(trans_hist(rr))
        print(f"| {nm} | {mean_of(rr, 'upg_l1'):.1f} | **{mean_of(rr, 'upg_l2'):.2f}** | "
              f"{sum(l2h.values()):,} | {_top(l2h, 6)} |")
    print(f"- `upg_l2` 逐 iter：{', '.join(str(int(r['upg_l2'])) for r in rows)}")
    h_all = trans_hist(rows)
    l1h, l2h = split_trans(h_all)
    print(f"- 一阶直方图（40 iter 合计）：{_top(l1h)}")
    print(f"- **二阶直方图（40 iter 合计）**：{_top(l2h)}")
    print(f"- 自检：`upg_hist_mismatch` 全部为 0 = "
          f"{all(int(r.get('upg_hist_mismatch', 0)) == 0 for r in rows)}"
          f"（Σl1+prod_root+l2 应 = 升级类命中）")

    # ── ② 行为 ────────────────────────────────────────────────────────
    print(f"\n### ② 行为（尾 {args.tail} iter 均值 / 类份额合并）")
    print("| " + " | ".join(BEHAVIOR + UPG_MECH) + " |")
    print("|" + "---|" * (len(BEHAVIOR) + len(UPG_MECH)))
    print("| " + " | ".join(f"{mean_of(tail, k):.3f}" for k in BEHAVIOR + UPG_MECH) + " |")
    sh = shares(tail)
    print("\n| HOLD | 建 | 拆 | 升L1 | 升L2 | 类13 | 闪 | 其他 | **合计** |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("| " + " | ".join(f"{v:.2f}" for v in sh.values()) + f" | **{sum(sh.values()):.2f}** |")
    has_life = any("tower_life_mean" in r for r in rows)
    if has_life:
        print("\n| " + " | ".join(LIFE) + " |")
        print("|" + "---|" * len(LIFE))
        print("| " + " | ".join(f"{mean_of(tail, k):.3f}" for k in LIFE) + " |")
    else:
        print("\n- ⚠️ 本臂 jsonl **没有** `tower_life_mean`（该字段是 E11 期才加进 train.jsonl 的）")

    # ── ③ critic ─────────────────────────────────────────────────────
    print("\n### ③ critic 质量（`explained_var` 等）")
    print("| 窗口 | explained_var | V_mean | V_std | v_target_std | adv_std |")
    print("|---|---|---|---|---|---|")
    for nm, rr in (("前 %d" % args.head, head), ("尾 %d" % args.tail, tail), ("全部 %d" % len(rows), rows)):
        print(f"| {nm} | **{mean_of(rr, 'explained_var'):.4f}** | " +
              " | ".join(f"{mean_of(rr, k):.4f}" for k in CRITIC[1:5]) + " |")
    print("- `explained_var` 逐 iter（前 10 / 后 10）：" +
          ", ".join(f"{r['explained_var']:.3f}" for r in rows[:10]) + " … " +
          ", ".join(f"{r['explained_var']:.3f}" for r in rows[-10:]))

    # ── ④ 稳定性 ─────────────────────────────────────────────────────
    print("\n### ④ 稳定性（尾均值 / 全窗口 max / 阈值）")
    print("| 量 | 尾均值 | max | 阈值 | 通过 |")
    print("|---|---|---|---|---|")
    for k in STAB:
        m, mx = mean_of(tail, k), max_of(rows, k)
        ok = (mx < STAB_THR[k]) if k != "entropy" else (np.nanmin([r[k] for r in rows]) > STAB_THR[k])
        print(f"| {k} | {m:.4f} | {mx:.4f} | {STAB_THR[k]} | {'✅' if ok else '❌'} |")

    # ── 与对照臂（E8b）同窗口 Δ ─────────────────────────────────────
    if args.vs:
        vb = Path(args.vs)
        rb = load_rows(vb)
        if not rb:
            print(f"\n[vs] `{vb.name}` 没有 train.jsonl ⇒ 不算 Δ")
            return 0
        bt = rb[-args.tail:]
        print(f"\n### Σ 与 `{vb.name}`（γ={rb[0].get('gamma')}）同窗口 Δ（尾 {args.tail}）")
        print("| 量 | E12 | E8b | Δ |")
        print("|---|---|---|---|")
        keys = list(UPG_MECH) + list(BEHAVIOR) + list(STAB) + ["explained_var"]
        if has_life and any("tower_life_mean" in r for r in rb):
            keys += ["tower_life_mean"]
        for k in keys:
            a, b = mean_of(tail, k), mean_of(bt, k)
            print(f"| {k} | {a:.4f} | {b:.4f} | {a - b:+.4f} |")
        print("\n| 类份额 | E12 | E8b | Δpp |")
        print("|---|---|---|---|")
        shb = shares(bt)
        for k in sh:
            print(f"| {k} | {sh[k]:.2f} | {shb[k]:.2f} | {sh[k] - shb[k]:+.2f} |")
        print("\n| 跳转直方图（尾 10） | E12 | E8b |")
        print("|---|---|---|")
        a1, a2 = split_trans(trans_hist(tail))
        b1, b2 = split_trans(trans_hist(bt))
        for tag, da, db in (("一阶", a1, b1), ("二阶", a2, b2)):
            ks = sorted(set(da) | set(db), key=lambda k: -(da.get(k, 0) + db.get(k, 0)))
            print(f"| {tag} | {_top({k: da.get(k, 0) for k in ks}, 8)} | "
                  f"{_top({k: db.get(k, 0) for k in ks}, 8)} |")

    # ── iter0 指纹：证明"只有 γ 不同"（同 seed ⇒ rollout 应逐位相同）──
    if args.vs and rows and rb:
        r0, b0 = rows[0], rb[0]
        same_dec = int(r0["decisions"]) == int(b0["decisions"])
        same_hist = [int(x) for x in r0["class_hist"]] == [int(x) for x in b0["class_hist"]]
        print("\n### iter0 指纹（同 seed ⇒ γ 不进 rollout，两者应逐位相同）")
        print(f"- decisions: E12 {int(r0['decisions'])} vs E8b {int(b0['decisions'])} ⇒ "
              f"{'✅ 相同' if same_dec else '❌ 不同'}")
        print(f"- class_hist: {'✅ 逐位相同' if same_hist else '❌ 不同'}")
        print(f"- hold_pct: E12 {float(r0['hold_pct']):.4f} vs E8b {float(b0['hold_pct']):.4f}；"
              f"explained_var: E12 {float(r0['explained_var']):.4f} vs E8b {float(b0['explained_var']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
