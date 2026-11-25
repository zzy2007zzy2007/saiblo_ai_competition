"""**极小离线验证**（不训练、不碰引擎）：ε 分家的三处错用 + aux 有没有被重复加。

配套文档：`docs/ppo_pipeline_audit_20261123.md` 的 R2 与 §7。
用法（仓库根目录）::

    $P code/_audit_ppo/probe_eps_and_aux.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                                        # noqa: E402

from my_ai.az_intent.ppo_v3_train import (                                # noqa: E402
    ExploreCounter, LogitBonusController, append_explore_csvs, explore_f,
)

print("=== ① ExploreCounter(eps=50) —— `--explore-eps 50` 且不给 --explore-beta-eps ===")
try:
    ExploreCounter(24, "inv", 50.0, "available")
    print("   没有 raise（意外）")
except Exception as exc:                                                  # noqa: BLE001
    print(f"   raise {type(exc).__name__}: {exc}")

print("=== ② LogitBonusController(eps=50) —— `--explore-eps 50 --logit-bonus-lambda 5` ===")
try:
    LogitBonusController(24, lam=5.0, eps=50.0, scope="available", fname="inv_cum")
    print("   没有 raise（意外）")
except Exception as exc:                                                  # noqa: BLE001
    print(f"   raise {type(exc).__name__}: {exc}")

print("\n=== ③ append_explore_csvs 的 eps / f_cum 列用哪个 ε ===")
out = Path(tempfile.mkdtemp(prefix="audit_ppo_csv_"))
counts = np.zeros(24, dtype=np.int64)
counts[8] = 4                      # 类 8 被执行 4 次
counts[[0, 16, 23]] = 1000
hist = np.zeros(24, dtype=np.int64)
hist[8] = 4
# 模拟 E21 的 rec：奖励真正的 ε = 0.2（在 explore_beta_eps 里），`--explore-eps` = 50
rec = {"iter": 0, "explore_beta": 4.0, "explore_eps": 50.0, "explore_beta_eps": 0.2,
       "explore_scope": "available", "explore_f": "inv",
       "explore_aux_abs_sum": 1.0, "explore_r_true_abs_sum": 2.0, "explore_over_r": 0.5,
       "explore_r_aux_mean": 0.1, "explore_r_aux_abs_mean": 0.1, "explore_r_aux_std": 0.1,
       "explore_r_aux_max": 0.2, "explore_r_aux_min": 0.0, "explore_top": None}
append_explore_csvs(out, rec, macro=list(range(24)), counts=counts,
                    avail_iter=np.zeros(24, dtype=np.int64),
                    avail_cum=np.zeros(24, dtype=np.int64), hist_iter=hist)
lines = (out / "explore_counts.csv").read_text(encoding="utf-8").splitlines()
hdr = lines[0].split(",")
i_cls, i_n, i_f, i_eps = (hdr.index("cls"), hdr.index("n_cum"),
                          hdr.index("f_cum"), hdr.index("eps"))
print("   表头:", ",".join(hdr))
for ln in lines[1:]:
    f = ln.split(",")
    if int(f[i_cls]) in (8, 23):
        n = int(f[i_n])
        print(f"   cls={f[i_cls]:>2}  N={n:>5}  eps列={f[i_eps]:>5}  f_cum列={f[i_f]}   "
              f"正确(ε=0.2)={explore_f(n, 'inv', 0.2):.6f}   按ε=50={explore_f(n, 'inv', 50.0):.6f}")
bonus = (out / "explore_bonus.csv").read_text(encoding="utf-8").splitlines()
print("   explore_bonus.csv 的 eps 列 =", bonus[1].split(",")[2], "（= eps_eff，是对的）")
print("   ⇒ 同一目录两个 CSV 对同一个 iter 的 ε 不一致；explore_counts.csv 的 f_cum 偏小")
print(f"   （临时目录 {out}，可删）")

print("\n=== ④ adv_by_third / g_abs_mean 的 aux 叠加次数（手算对照）===")
import torch                                                              # noqa: E402

from my_ai.az_intent.ppo_v3 import RolloutBuffer, compute_returns         # noqa: E402

n, M = 4, 3
cols = {"board": torch.zeros(n, 2, 2, 2), "stats": torch.zeros(n, 42),
        "player": torch.zeros(n, dtype=torch.int64), "seat": torch.tensor([0, 1, 0, 1]),
        "macro_id": torch.tensor([0, 0, 1, 1]), "avail_mask": torch.ones(n, M, dtype=torch.bool),
        "logp_old": torch.zeros(n), "reward": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64),
        "round": torch.tensor([1, 1, 2, 2]), "game_id": torch.tensor([0, 0, 0, 0]),
        "q_center": torch.tensor([0.5, 0.5, -0.5, -0.5], dtype=torch.float64)}
buf = RolloutBuffer.from_tensors(cols)
ct = buf.tensors()
print("   reward 列和 =", float(ct["reward"].sum()))
print(f"   期望 r_eff 总和（aux 加一次） = {float((cols['reward'] + 0.1 * cols['q_center']).sum())}")
print(f"   update 口径 r_eff 总和 = {float((ct['reward'] + 0.1 * ct['q_center']).sum())}"
      "   ← 相等 ⇒ aux 只加一次")
print("   注意：`buf.tensors()` 返回的是同一个 `_cache` dict ⇒ `_cte['reward'] = ...` 就地改**真的生效**"
      f"（当前 reward 列和 = {float(buf.tensors()['reward'].sum())}）")
print(f"   g_abs_mean 走 compute_returns 默认 gamma=1.0 ⇒ Σ|G| = "
      f"{float(compute_returns({**ct, 'reward': ct['reward'] + 0.1 * ct['q_center']}).abs().sum())}")
