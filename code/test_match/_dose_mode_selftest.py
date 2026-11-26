# -*- coding: utf-8 -*-
"""**R1/R2 的单测 + A/B**（不训练、不碰引擎、秒级、CPU）。

覆盖审计报告（`docs/ppo_pipeline_audit_20261123.md`）§5 的 ① 与 ②：

```
①-a  `--explore-f-shift K=0` ⇒ `ExploreCounter` 与 **旧 commit 的模块**逐位相同（r_aux / counts）
①-b  剂量口径：cum 会塌、window 不塌、adapt 只兜前 ~10 iter、f-shift 在类没到 K 前不塌
①-c  `explore_dose_keys()` 在默认参数下返回 `{}`（⇒ train.jsonl 键集合不变）
①-d  剂量闸门 `explore_dose_check()` 真的会 raise（正/反两向）
②-a  `f(cls=8, N=4, ε=0.2) = 0.238095`（断言到 6 位小数）
②-b  `explore_counts.csv` 的 `eps` / `f_cum` 两列用**奖励真正用的 ε**；不传 `explore_beta_eps` 时旧行为不变
```

用法（仓库根目录）::

    P=D:/anaconda3/envs/pytorch-gpu/python.exe
    $P code/test_match/_dose_mode_selftest.py                 # 默认拿 0606316（审计基线）当"旧代码"
    $P code/test_match/_dose_mode_selftest.py --old-commit <hash>
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                                          # noqa: E402

for _s in (sys.stdout, sys.stderr):          # Windows 控制台是 GBK ⇒ ⇒/✓ 会炸
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:                        # noqa: BLE001
        pass

import my_ai.az_intent.ppo_v3_train as NEW                                   # noqa: E402
from my_ai.az_intent.ppo_v3_train import (                                   # noqa: E402
    ExploreCounter, append_explore_csvs, explore_beta_adapt, explore_beta_eps_used,
    explore_dose_check, explore_dose_keys, explore_f)

TRAIN_REL = "code/my_ai/az_intent/ppo_v3_train.py"
#: 审计基线 commit（`docs/ppo_pipeline_audit_20261123.md` 的代码基线）
OLD_COMMIT_DEFAULT = "0606316"
M = 24
SEED = 20261126


def _load_module_at(commit: str) -> object:
    """把 `commit:code/.../ppo_v3_train.py` 落到临时文件并 import（**不改工作区**）。"""
    src = subprocess.run(["git", "show", f"{commit}:{TRAIN_REL}"], cwd=str(REPO),
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=False)
    if src.returncode != 0:
        raise SystemExit(f"✗ `git show {commit}:{TRAIN_REL}` 失败：{src.stderr.strip()[:300]}")
    tmp = Path(tempfile.mkdtemp(prefix="dose_selftest_"))
    p = tmp / "old_ppo_v3_train.py"
    p.write_text(src.stdout, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("old_ppo_v3_train", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["old_ppo_v3_train"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


#: **E21 的真实指纹**（`training_history/ppo_v3_e21_both_long_stopped/train.jsonl`，
#: 36 iter / 832712 决策）：逐类决策占比 + 逐类"当时可用"的频率。合成序列按这个分布走，
#: 否则"剂量塌不塌"这个结论会被一个不真实的分布带偏（第一版用均匀可用率，结果 cum 根本不塌）。
E21_SHARE = np.array([0.13197, 0.00235, 0.0, 0.0, 0.0, 0.00971, 4e-05, 5e-05, 3e-05, 0.00609,
                      3e-05, 2e-05, 2e-05, 0.00761, 0.0, 0.0, 0.13371, 0.01629, 0.00013,
                      0.00284, 0.00242, 0.00024, 0.00037, 0.68609])
E21_AVAIL = np.array([0.8039, 0.0998, 0.0, 0.0, 0.0, 0.0998, 0.0002, 0.0002, 0.0002, 0.0998,
                      0.0002, 0.0002, 0.0002, 0.0998, 0.0, 0.0, 0.537, 0.0732, 0.0394,
                      0.5413, 0.544, 0.0063, 0.0063, 1.0])


def _synth_iters(n_iter: int = 40, n_dec: int = 8000, seed: int = SEED):
    """合成 `n_iter` 个 iter 的 `(macro_id, avail_mask)` 序列（分布 = E21 的真实指纹）。

    ⚠️ 每 iter 决策数取 8000（E21 真实 23131 的 1/3）纯粹是为了让自检跑得快：
    **绝对量级不可比**（计数涨得慢 ⇒ 阈值类更久不过 K），这里只比"塌 / 不塌"的**形状**；
    真实量级的剂量表见 `code/test_match/_dose_mode_table.py`。
    """
    h = np.maximum(np.round(E21_SHARE * n_dec).astype(np.int64), 0)
    h[E21_SHARE > 0] = np.maximum(h[E21_SHARE > 0], 1)   # 罕见类在 40 iter 里也要看得见
    out = []
    for t in range(n_iter):
        rng = np.random.default_rng([seed, t])
        mid = np.repeat(np.arange(M), h)
        rng.shuffle(mid)
        av = rng.random((mid.size, M)) < E21_AVAIL
        av[np.arange(mid.size), mid] = True               # 选中的动作必须当时可用
        av[:, 23] = True                                  # HOLD 恒在
        out.append((mid, av))
    return out


def _run_counter(cls, **kw) -> list[np.ndarray]:
    """跑完 40 个 iter，返回逐 iter 的 `r_aux`（ndarray 列表）。

    `adapt` 口径要像 `main()` 那样逐 iter 先把 β 乘上补偿系数（否则表里 adapt == cum）。
    """
    seq = _synth_iters()
    c = cls(M, fname="inv", eps=0.2, scope="available", **kw)
    outs = []
    for t, (mid, av) in enumerate(seq):
        beta = 4.0
        if kw.get("mode") == "adapt" and hasattr(NEW, "explore_beta_adapt"):
            beta, _scale = NEW.explore_beta_adapt(beta, c.counts, c.n_bar0)
        r = c.apply(mid, av, beta)
        outs.append(r["r_aux"])
        if t == 0 and hasattr(c, "set_n_bar0"):
            c.set_n_bar0()                           # adapt 的基准（与 main() 同一时机）
    return outs


def _dose(outs: list[np.ndarray]) -> list[float]:
    """剂量的**绝对**代理：每 iter 的 `mean|r_aux|`（HP/步）。"""
    return [float(np.abs(x).mean()) for x in outs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R1/R2 单测 + 与旧 commit 的逐位 A/B")
    ap.add_argument("--old-commit", default=OLD_COMMIT_DEFAULT,
                    help=f"「旧代码」的 commit（默认 {OLD_COMMIT_DEFAULT} = 审计基线）")
    a = ap.parse_args(argv)
    ok = True

    print("=" * 78)
    print(f"①-a **K=0 逐位不变**：新 `ExploreCounter` vs `{a.old_commit}` 的模块（同一合成序列）")
    OLD = _load_module_at(a.old_commit)
    new_outs = _run_counter(ExploreCounter)                       # 默认参数（K=0 / mode=cum）
    old_outs = _run_counter(OLD.ExploreCounter)                   # 旧模块（无 mode 参数）
    n_iter = len(new_outs)
    n_val = sum(int(x.size) for x in new_outs)
    bad = [i for i in range(n_iter) if not np.array_equal(new_outs[i], old_outs[i])]
    print(f"   比较了 {n_iter} 个 iter × {new_outs[0].size} 步 = **{n_val} 个 r_aux 值**；"
          f"逐位不同的 iter = {len(bad)}（{bad[:5]}）；dtype={new_outs[0].dtype}")
    ok = ok and (not bad) and n_val > 0
    # counts 也要逐位（它的消费者是门控/CSV/adapt）
    c_new = ExploreCounter(M, fname="inv", eps=0.2, scope="available")
    c_old = OLD.ExploreCounter(M, fname="inv", eps=0.2, scope="available")
    for (mid, av) in _synth_iters():
        rn, ro = c_new.apply(mid, av, 4.0), c_old.apply(mid, av, 4.0)
    same_cnt = bool(np.array_equal(rn["counts"], ro["counts"]))
    same_av = bool(np.array_equal(rn["avail_counts"], ro["avail_counts"]))
    print(f"   末 iter 的 `counts` 逐位相同 = {same_cnt}（ΣN={int(rn['counts'].sum())}）、"
          f"`avail_counts` 逐位相同 = {same_av}")
    ok = ok and same_cnt and same_av
    # 反向控制：K≠0 必须**不同**（否则说明这次 A/B 根本没在比东西）
    diff_shift = _run_counter(ExploreCounter, f_shift=200)
    n_diff = sum(1 for i in range(n_iter) if not np.array_equal(new_outs[i], diff_shift[i]))
    print(f"   （反向控制）K=200 与 K=0 有 {n_diff}/{n_iter} 个 iter 的 r_aux 不同 ⇒ A/B 真的在比："
          f"{n_diff > 0}")
    ok = ok and n_diff > 0

    print("=" * 78)
    print("①-b **剂量不塌**：逐 iter `mean|r_aux|`（HP/步，β=4.0、ε=0.2、scope=available）")
    modes = {
        "cum（现行）": dict(),
        "window(W=10)": dict(mode="window", window=10),
        "adapt": dict(mode="adapt"),
        "K=50（shift 主方案）": dict(f_shift=50),
        "K=200": dict(f_shift=200),
    }
    tbl = {k: _dose(_run_counter(ExploreCounter, **kw)) for k, kw in modes.items()}
    idx = [0, 10, 20, 30, 39]
    print("   | 口径 | " + " | ".join(f"t={t}" for t in idx)
          + " | t=39 / t=0 | t=39 / t=10 |")
    print("   |---|---|---|---|---|---|")
    for k, v in tbl.items():
        print(f"   | {k} | " + " | ".join(f"{v[t]:.5f}" for t in idx)
              + f" | {v[39] / max(v[0], 1e-12):.3f} | {v[39] / max(v[10], 1e-12):.3f} |")
    cum, win, ad = tbl["cum（现行）"], tbl["window(W=10)"], tbl["adapt"]
    k50, k200 = tbl["K=50（shift 主方案）"], tbl["K=200"]
    cum_r = cum[39] / cum[0]
    win_vs_cum = win[39] / max(cum[39], 1e-12)
    win_drift = win[39] / max(win[19], 1e-12)
    ad_hold = ad[9] / max(ad[1], 1e-12)
    ad_beta = ad[10] / max(cum[10], 1e-12)          # adapt 的 β 乘子在 t=10 应该被钳到 10×
    ad_late = ad[39] / max(ad[9], 1e-12)
    k50_vs_cum = k50[39] / max(cum[39], 1e-12)
    k200_vs_cum = k200[39] / max(cum[39], 1e-12)
    print(f"   ⇒ **cum 塌到 {100 * cum_r:.2f}%**（t=39 / t=0）；"
          f"window 在 t=19→39 只变 {100 * (win_drift - 1):+.1f}%（≈0 = **不塌**）、"
          f"t=39 是 cum 的 **{win_vs_cum:.1f}×**")
    print(f"   ⇒ adapt：t=1→9 保持 {100 * ad_hold:.1f}%、t=10 时 β 乘子实测 **{ad_beta:.1f}×**"
          f"（公式给 10× ⇒ 补偿真的生效）、t=9→39 掉到 {100 * ad_late:.1f}%"
          f"（**钳位 10× 之后仍会塌** ⇒ 这是它不如 f-shift 的地方）")
    print(f"   ⇒ K=50：t=39 是 cum 的 **{k50_vs_cum:.0f}×**（不塌）；K=200：**{k200_vs_cum:.0f}×**")
    ok = ok and cum_r < 0.30 and win_vs_cum > 2.0 and abs(win_drift - 1.0) < 0.25
    ok = ok and ad_hold > 0.7 and 8.0 < ad_beta < 12.0 and ad_late < 0.5
    ok = ok and k50_vs_cum > 10.0 and k200_vs_cum > 10.0

    print("=" * 78)
    print("①-e `N_i` / `f_i` 是**按类独立**的（不是共享一个计数器）—— 8 类里只有 A 没到 K")
    n_cls, KK, eps0, beta0 = 8, 100, 0.2, 1.0
    counts = np.array([3, 5000, 9000, 20000, 50000, 100000, 200000, 400000], dtype=np.int64)
    c = ExploreCounter(n_cls, fname="inv", eps=eps0, scope="available", f_shift=KK)
    c.counts = counts.copy()
    av1 = np.ones((1, n_cls), dtype=bool)
    res = c.apply(np.array([0]), av1, beta0)          # 只选 1 次 A（类 0）
    fA = explore_f(int(counts[0]), "inv", eps0, KK)   # A 的 N=3 ≤ K=100 ⇒ 应恰为 1/ε
    f_others = [explore_f(int(x), "inv", eps0, KK) for x in counts[1:]]
    want_others = [1.0 / (float(x) - KK + eps0) for x in counts[1:]]
    print(f"   `f_A` = {fA!r}（要求**精确等于** 1/ε = {1.0 / eps0}）= {fA == 1.0 / eps0}")
    print(f"   其余 7 类的 `f_i` = {[round(v, 8) for v in f_others]}")
    print(f"   公式 `1/(N_i−K+ε)` = {[round(v, 8) for v in want_others]} ⇒ 逐位相同 = "
          f"{f_others == want_others}")
    ra = float(res["r_aux"][0])
    mean_f = float((fA + sum(f_others)) / n_cls)
    print(f"   选到 A 的 `r_aux` = β·(f_A − mean f) = {ra:.6f} > 0（A 只被选过 3 次 ⇒ 拿正奖）")
    ok = ok and fA == 1.0 / eps0 and f_others == want_others and ra > 4.0
    ok = ok and abs(ra - beta0 * (fA - mean_f)) < 1e-12
    # 计数也必须是**逐类**累加：只有类 0 +1
    per_class = (c.counts == counts + np.eye(1, n_cls, 0, dtype=np.int64)[0]).all()
    print(f"   事后 `counts` = 原值 + 只在类 0 上 +1：{bool(per_class)}"
          f"（每类各自的 `N_i`，不是共享）")
    ok = ok and bool(per_class)
    # **反向控制**：如果实现成"共享一个计数器"（比如用 `counts.mean()` 当 N），f_A 会变成
    # `1/(N̄−K+ε)` ≈ 1e-4 ≪ 5 ⇒ 这条断言会失败 ⇒ 能抓住"实现成共享"。
    n_bar = float(counts.mean())
    f_shared = explore_f(n_bar, "inv", eps0, KK)
    print(f"   （反向控制）若误用共享计数 `N̄ = mean(N) = {n_bar:.0f}` ⇒ `f_A` 会算成 "
          f"{f_shared:.3e}（≪ {1.0 / eps0}）⇒ 与上面断言相差 {abs(f_shared - fA):.4f} 倍"
          f" ⇒ 这条测试能抓住「共享」实现")
    ok = ok and abs(f_shared - fA) > 4.0

    print("=" * 78)
    print("①-c 默认参数的 jsonl 键集合：`explore_dose_keys()` 必须返回 `{}`")
    d0 = explore_dose_keys("cum", 10, 0.0, 0)
    print(f"   cum + min_pct=0 + K=0 ⇒ {d0!r}（空 = 一个键都不加 ⇒ 键集合与改前一致）")
    ok = ok and d0 == {}
    for kw in (("cum", 10, 0.0, 100), ("window", 10, 0.0, 0), ("adapt", 10, 0.0, 0),
               ("cum", 10, 1.0, 0)):
        dd = explore_dose_keys(*kw)
        need = {"explore_dose_ratio_pct", "explore_dose_std_pct"} <= set(dd)
        print(f"   mode={kw[0]:<6} min_pct={kw[2]:<4} K={kw[3]:<4} ⇒ 键 {sorted(dd)}；"
              f"含两个剂量读数键 = {need}")
        ok = ok and need and bool(dd)

    print("=" * 78)
    print("①-d 剂量闸门 `explore_dose_check()`（`--explore-dose-min-pct`）")
    fired = None
    try:
        explore_dose_check(0.0039, 1.0, it=7, beta=4.0, mode="cum", f_shift=0, eps=0.2)
    except RuntimeError as exc:
        fired = str(exc)
    print(f"   剂量 0.39% < 1% ⇒ raise：{bool(fired)}")
    if fired:
        print(f"   报错信息：{fired[:160]}…")
    ok = ok and bool(fired)
    no_raise = True
    try:
        explore_dose_check(0.0468, 1.0, it=1)        # 4.68% ≥ 1% ⇒ 不 raise
        explore_dose_check(0.0, 0.0, it=1)           # min_pct=0 ⇒ 永不 raise
    except RuntimeError:
        no_raise = False
    print(f"   剂量 4.68% > 1% 且 min_pct=0 时**不** raise：{no_raise}（反向控制）")
    ok = ok and no_raise

    print("=" * 78)
    print("②-a `f` 的值（奖励真正用的 ε）：")
    f8 = explore_f(4, "inv", 0.2)
    print(f"   f(cls=8, N=4, ε=0.2) = {f8!r} ⇒ round(·,6) = {round(f8, 6)}（要求 0.238095）")
    ok = ok and round(f8, 6) == 0.238095
    print(f"   f(N=0, ε=0.2) = {explore_f(0, 'inv', 0.2)}（= 1/ε = 5.0）")
    print(f"   K=50：f(4)={explore_f(4, 'inv', 0.2, 50)}、f(50)={explore_f(50, 'inv', 0.2, 50)}"
          f"（都 = 5.0 ⇒ 阈值前**恒定最大**）、f(51)={explore_f(51, 'inv', 0.2, 50):.6f}"
          f"（= 1/(1+0.2)）")
    ok = ok and explore_f(4, "inv", 0.2, 50) == 5.0 and explore_f(50, "inv", 0.2, 50) == 5.0
    ok = ok and round(explore_f(51, "inv", 0.2, 50), 6) == round(1 / 1.2, 6)
    print(f"   `explore_beta_eps_used(50, None)` = {explore_beta_eps_used(50, None)}"
          f"（= 沿用 `--explore-eps`）、`(50, 0.2)` = {explore_beta_eps_used(50, 0.2)}")
    ok = ok and explore_beta_eps_used(50, None) == 50.0
    ok = ok and explore_beta_eps_used(50, 0.2) == 0.2

    print("=" * 78)
    print("②-b `explore_counts.csv` 的 `eps` / `f_cum`（E21 配置：`--explore-eps 50` + "
          "`--explore-beta-eps 0.2`）")
    counts = np.zeros(M, dtype=np.int64)
    counts[8] = 4                                   # 类 8 被执行 4 次
    counts[[0, 16, 23]] = 1000
    hist = np.zeros(M, dtype=np.int64)
    hist[8] = 4
    zero = np.zeros(M, dtype=np.int64)
    rec_split = {"iter": 0, "explore_beta": 4.0, "explore_eps": 0.2,      # ← 已是奖励的 ε（修好之后）
                 "explore_beta_eps": 0.2, "explore_scope": "available", "explore_f": "inv",
                 "explore_aux_abs_sum": 1.0, "explore_r_true_abs_sum": 2.0, "explore_over_r": 0.5,
                 "explore_r_aux_mean": 0.1, "explore_r_aux_abs_mean": 0.1,
                 "explore_r_aux_std": 0.1, "explore_r_aux_max": 0.2, "explore_r_aux_min": 0.0,
                 "explore_top": None}
    tmp = Path(tempfile.mkdtemp(prefix="dose_selftest_csv_"))
    append_explore_csvs(tmp, rec_split, macro=list(range(M)), counts=counts,
                        avail_iter=zero, avail_cum=zero, hist_iter=hist)
    lines = (tmp / "explore_counts.csv").read_text(encoding="utf-8").splitlines()
    hdr = lines[0].split(",")
    i_cls, i_n, i_f, i_eps = (hdr.index("cls"), hdr.index("n_cum"),
                              hdr.index("f_cum"), hdr.index("eps"))
    got = None
    for ln in lines[1:]:
        f = ln.split(",")
        if int(f[i_cls]) == 8:
            got = (int(f[i_n]), float(f[i_eps]), float(f[i_f]))
    n8, eps_col, f_col = got
    print(f"   cls=8 N={n8} ⇒ **eps 列 = {eps_col:g}**（要求 0.2，不是 50）、"
          f"**f_cum 列 = {f_col:.6f}**（要求 0.238095）")
    ok = ok and eps_col == 0.2 and round(f_col, 6) == 0.238095
    # 反向控制：旧行为（分家前，`explore_eps` 就是唯一那个 ε）必须**一字不变**
    rec_old = dict(rec_split)
    rec_old.pop("explore_beta_eps")
    rec_old["explore_eps"] = 0.2
    tmp2 = Path(tempfile.mkdtemp(prefix="dose_selftest_csv2_"))
    append_explore_csvs(tmp2, rec_old, macro=list(range(M)), counts=counts,
                        avail_iter=zero, avail_cum=zero, hist_iter=hist)
    l2 = (tmp2 / "explore_counts.csv").read_text(encoding="utf-8").splitlines()
    same_file = (l2 == lines)
    print(f"   不分家（`explore_eps=0.2`、没有 `explore_beta_eps`）⇒ CSV **逐字相同** = {same_file}"
          f"（= 旧行为不受影响）")
    ok = ok and same_file

    print("=" * 78)
    print(f"结论：{'✅ 全过' if ok else '❌ 见上'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
