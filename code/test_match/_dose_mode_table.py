# -*- coding: utf-8 -*-
"""**用 E21 的真实计数**模拟不同 `f` 口径的**剂量表**（不训练、只读 jsonl、CPU、秒级）。

口径与标定协议一致（`docs/e20_lowfreq_reward_20261123.md` §2）：

```
ratio_pct(t) = 100 · Σ|r_aux| / Σ|r_true|        ← 已有键 `explore_over_r` 的百分数
std_pct(t)   = 100 · r_aux_std / adv_std         ← 标定用的那一个（目标 10-25%）
```
**分母用 E21 的真实读数**（`explore_r_true_abs_sum` / `adv_std`，逐 iter），**分子**用**真实的
`class_hist` + 真实的逐类可用率**（`explore_avail_counts / 累计决策数`）跑**真的
`ExploreCounter.apply()`** 算出来 ⇒ 每个 iter 的决策多重集、β、ε、scope 全部来自真跑。

⚠️ 唯一的近似：同一 iter 内**逐行**的可用集用"按类独立抽样（真实可用率）"生成，而不是引擎的
真实 `avail_mask`（那个没落盘）。验证方式见输出的 **cum 自检列**：模拟的 cum 口径必须复现真跑的
`explore_r_aux_std` / `Σ|r_aux|` 量级，否则这张表不可信。

用法（仓库根目录）::

    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P code/test_match/_dose_mode_table.py                       # 默认 E21（已停）的 out-dir
    $P code/test_match/_dose_mode_table.py --dir <out-dir> --k 50,100,200,500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                                          # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:                        # noqa: BLE001
        pass

from my_ai.az_intent.ppo_v3_train import ExploreCounter, explore_beta_eps_used  # noqa: E402

DEFAULT_DIR = "training_history/ppo_v3_e21_both_long_stopped"
M = 24


def load_iters(d: Path) -> list[dict]:
    rows = [json.loads(l) for l in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    return rows


def build_seq(rows: list[dict], seed: int = 20261126) -> list[tuple[np.ndarray, np.ndarray]]:
    """逐 iter 造 `(macro_id, avail_mask)`：决策**多重集来自真实 `class_hist`**，
    可用集按**真实的逐 iter、逐类可用率**独立抽样。

    可用率直接从 jsonl 的**累计** `explore_avail_counts` 差分得到（iter t 的逐类可用决策数 /
    iter t 的决策数）⇒ 这是真跑里该类在那一 iter "可被选中"的频率，不是猜的。
    """
    out = []
    prev = np.zeros(M, dtype=np.int64)
    for t, r in enumerate(rows):
        h = np.asarray(r["class_hist"], dtype=np.int64)
        n = int(h.sum())
        cum = np.asarray(r["explore_avail_counts"], dtype=np.int64)
        p = np.clip((cum - prev).astype(np.float64) / max(n, 1), 0.0, 1.0)
        prev = cum
        rng = np.random.default_rng([seed, t])
        m = np.repeat(np.arange(M), h)
        rng.shuffle(m)
        av = rng.random((n, M)) < p
        av[np.arange(n), m] = True                 # 选中的动作必然当时可用（apply 的硬守卫）
        av[:, 23] = True                           # HOLD 恒在
        out.append((m, av))
    return out


def run(rows: list[dict], seq, *, mode: str = "cum", window: int = 10, f_shift: int = 0) -> dict:
    """跑一种口径 ⇒ 逐 iter 的 `(ratio_pct, std_pct, abs_sum, std, mean_abs)`（分母用真实值）。"""
    r0 = rows[0]
    eps = explore_beta_eps_used(float(r0.get("explore_eps") or 0.2),
                                r0.get("explore_beta_eps"))
    scope = str(r0.get("explore_scope") or "available")
    c = ExploreCounter(M, fname=str(r0.get("explore_f") or "inv"), eps=eps, scope=scope,
                       mode=mode, window=window, f_shift=f_shift)
    out = {k: [] for k in ("ratio_pct", "std_pct", "abs_sum", "std", "mean_abs", "beta")}
    for t, (r, (m, av)) in enumerate(zip(rows, seq)):
        beta = float(r.get("explore_beta") or 0.0)
        if mode == "adapt":
            from my_ai.az_intent.ppo_v3_train import explore_beta_adapt
            beta, _ = explore_beta_adapt(beta, c.counts, c.n_bar0)
        res = c.apply(m, av, beta)
        ra = res["r_aux"]
        a_true = float(r.get("explore_r_true_abs_sum") or 0.0)
        adv_std = float(r.get("adv_std") or 0.0)
        out["abs_sum"].append(float(np.abs(ra).sum()))
        out["std"].append(float(ra.std()))
        out["mean_abs"].append(float(np.abs(ra).mean()))
        out["ratio_pct"].append(100.0 * float(np.abs(ra).sum()) / max(a_true, 1e-9))
        out["std_pct"].append(100.0 * float(ra.std()) / max(adv_std, 1e-9))
        out["beta"].append(beta)
        if t == 0 and mode == "adapt":
            c.set_n_bar0()
    return out


def _med(x: list[float], skip0: bool = False) -> float:
    v = np.asarray(x[1:] if skip0 else x, dtype=np.float64)
    return float(np.median(v)) if v.size else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="用真实计数模拟不同 f 口径的剂量表")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="out-dir（要含 train.jsonl）")
    ap.add_argument("--k", default="50,100,200,500", help="要模拟的 `--explore-f-shift` 列表")
    ap.add_argument("--windows", default="10,40", help="要模拟的 `--explore-window` 列表")
    ap.add_argument("--ts", default="0,10,20,30", help="表里要展示的 iter")
    a = ap.parse_args(argv)
    d = REPO / a.dir
    rows = load_iters(d)
    seq = build_seq(rows)
    eps = explore_beta_eps_used(float(rows[0].get("explore_eps") or 0.2),
                                rows[0].get("explore_beta_eps"))
    print(f"# 数据源 `{a.dir}`：{len(rows)} 个 iter、Σ决策 {sum(int(np.sum(r['class_hist'])) for r in rows)}"
          f"；β={rows[0].get('explore_beta')}、奖励 ε={eps:g}、scope={rows[0].get('explore_scope')}、"
          f"f={rows[0].get('explore_f')}（全部取自 jsonl 真实值）")
    ts = [int(x) for x in a.ts.split(",")]

    print("\n## 0 模拟器的自检（cum 口径必须复现真跑的量级）")
    sim = run(rows, seq, mode="cum")
    print("| iter | 真实 Σ\\|r_aux\\| | 模拟 Σ\\|r_aux\\| | 真实 r_aux_std | 模拟 r_aux_std | 真实 ratio | 模拟 ratio |")
    print("|---|---|---|---|---|---|---|")
    for t in ts + [len(rows) - 1]:
        if t >= len(rows):
            continue
        r = rows[t]
        print(f"| {t} | {float(r['explore_aux_abs_sum']):.1f} | {sim['abs_sum'][t]:.1f} | "
              f"{float(r['explore_r_aux_std']):.4f} | {sim['std'][t]:.4f} | "
              f"{100 * float(r['explore_over_r']):.2f}% | {sim['ratio_pct'][t]:.2f}% |")
    for nm, key, tref in (("Σ|r_aux|", "abs_sum", "explore_aux_abs_sum"),
                          ("r_aux_std", "std", "explore_r_aux_std")):
        real = np.asarray([float(r[tref]) for r in rows], dtype=np.float64)
        mine = np.asarray(sim[key], dtype=np.float64)
        ratio = mine / np.maximum(real, 1e-12)
        print(f"   {nm}: 模拟/真实 = 中位 {np.median(ratio):.2f}×、"
              f"[{ratio.min():.2f}, {ratio.max():.2f}]（1× 附近 = 模拟可信；"
              f"相关系数 {np.corrcoef(np.log(mine + 1e-12), np.log(real + 1e-12))[0, 1]:.3f}）")

    want = [("cum（现行）", dict(mode="cum"))]
    for w in [int(x) for x in a.windows.split(",") if x.strip()]:
        want.append((f"window W={w}", dict(mode="window", window=w)))
    want.append(("adapt", dict(mode="adapt")))
    for k in [int(x) for x in a.k.split(",") if x.strip()]:
        want.append((f"f-shift K={k}", dict(mode="cum", f_shift=k)))
    res = {nm: (sim if kw == dict(mode="cum") else run(rows, seq, **kw)) for nm, kw in want}

    print("\n## 1 剂量表（`ratio_pct` = Σ|r_aux|/Σ|r_true|，`std_pct` = r_aux_std/adv_std）")
    head = "| 口径 | " + " | ".join(f"t={t} ratio / std" for t in ts) + " | **中位 ratio（t≥1）** | 中位 std（t≥1） | 中位 std（全 iter） |"
    print(head)
    print("|---" * (len(ts) + 4) + "|")
    for nm, v in res.items():
        cells = " | ".join(f"{v['ratio_pct'][t]:.2f}% / {v['std_pct'][t]:.2f}%" for t in ts)
        print(f"| {nm} | {cells} | **{_med(v['ratio_pct'], True):.2f}%** | "
              f"{_med(v['std_pct'], True):.2f}% | {_med(v['std_pct']):.2f}% |")

    print("\n## 2 判定（标定口径：**中位数**落在 10-25% 才算够剂量）")
    print("| 口径 | 中位 std（t≥1） | 判定 | 需要 β 乘子才能把中位 std 打到 15% |")
    print("|---|---|---|---|")
    for nm, v in res.items():
        s = _med(v["std_pct"], True)
        if not np.isfinite(s) or s <= 0:
            verdict, need = "—", "—"
        elif 0.10 <= s / 100.0 <= 0.25:
            verdict = "✅ **命中**"
            need = "1.0×（不用改）"
        elif s / 100.0 < 0.10:
            verdict = f"⬇ 欠剂量"
            need = f"×{15.0 / s:.1f}"
        else:
            verdict = "⬆ 过剂量"
            need = f"×{15.0 / s:.2f}"
        print(f"| {nm} | {s:.2f}% | {verdict} | {need} |")
    print("\n（β 乘子 = 15% / 中位 std；β 与剂量线性 ⇒ 可直接乘到 `--explore-beta` 上。"
          "⚠️ `ratio_pct` 是**绝对量级**：它远大于 std_pct 说明 r_aux 相对环境奖励很重（审计 Y1），"
          "调 β 时两个数要一起看）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
