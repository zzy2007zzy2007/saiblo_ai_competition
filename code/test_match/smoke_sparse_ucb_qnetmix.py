"""`AZAI_QNET_S2_MIX` 在**稀疏 UCB 臂**上到底生不生效（2026-11-07，阶梯实验的前置验证）。

## 要回答的问题（`docs/plan_sparse_ucb_full_optim_20261107.md` §2 要求确认语义）

现役 flat 的 S2_MIX 语义（`flat_rollout_greedy.search()` 末尾）**不是** `(1−w)·s2 + w·Q`，而是：

    s2' = zscore_{候选集内}(s2) + w · zscore_{候选集内}(Q(s,bundle))

其中 `s2` = 该候选的 stage-2 分（flat = 64 条叶子 V 均值；稀疏 = 树根 `W/N`），
`Q(s,bundle)` = 动作多重集向量直接前向（`QNetScorer`，**只喂 stats[:42]**）。

关键点：这段混分代码在 `search()` 里位于"候选打分循环**之后**"，只吃 `scores`（评分结果向量）
⇒ **它天然对两个臂都生效、且用的是同一套 z-score 口径**。本脚本把这件事**实测**出来：
同局面、同候选，稀疏臂开 `AZAI_QNET_S2_MIX=0.3` 后 `last_qnet_mix` 必须非 None，
且混分后的选择与纯根 Q 的选择**可能**不同（至少 `mixed != s2z`）。

对照：flat 臂同样条件下 `last_qnet_mix` 也非 None（基线已知）。

用法：
    python code/test_match/smoke_sparse_ucb_qnetmix.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "test_match"))
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import _sparse_ucb_util as U  # noqa: E402
from my_ai.az_intent.unified_cand import make_unified_searcher_class  # noqa: E402
from my_ai.az_intent.qnet_action import load_qnet_scorer  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

QNET = REPO / "checkpoints/qnet_terminal.pt"


def main() -> int:
    os.environ.pop("AZAI_FEAT_FIREABLE", None)
    os.environ["AZAI_SPARSE_UCB_ROUNDS"] = "1,4,8"
    os.environ["AZAI_QNET_S2_MIX"] = "0.3"
    os.environ["AZAI_CAND_MODE"] = "unified_single"

    feat = FeatureExtractor(max_actions=96)
    scorer = load_qnet_scorer(str(QNET), feat, device="cpu")
    Cls = make_unified_searcher_class()

    pos = U.scan_lightning_positions("BASELINE_REP", max_rounds=260, stride=5, max_logs=40, want=6)
    cases = [(p, p["state"], p["player"]) for p in pos[:3]]
    ok = True
    for (p, st, pl) in cases:
        label = f"{p['log']}_r{p['round']}_p{pl}"
        for arm, en in (("flat", "0"), ("sparse", "1")):
            os.environ["AZAI_FLAT_SPARSE_UCB"] = en
            s = U.build_searcher(cls=Cls, cand_mode="unified_single", qnet_scorer=scorer)
            res = s.search(st.clone(), pl, temperature=0.0)
            mix = s.last_qnet_mix
            n_cand = len(s.last_scores)
            if mix is None:
                # n_cand == 1 时混分整段被跳过（两个臂都一样）⇒ 不算失败
                note = f"n_cand={n_cand} ⇒ 混分未触发（两臂同时跳过，符合现役语义）"
                if n_cand > 1:
                    ok = False
            else:
                s2z = np.asarray(mix["s2z"])
                qz = np.asarray(mix["qz"])
                mixed = np.asarray(mix["mixed"])
                moved = bool(np.max(np.abs(mixed - s2z)) > 1e-9)
                note = (f"n_cand={n_cand} Q={np.round(mix['q'], 4).tolist()[:6]} "
                        f"s2z={np.round(s2z, 3).tolist()[:6]} "
                        f"mixed={np.round(mixed, 3).tolist()[:6]} moved={moved} "
                        f"w={s.qnet_s2_mix}")
                ok &= moved
            print(f"{label:<22} {arm:<7} 选中 {res.chosen_bundle} "
                  f"scores={np.round(s.last_scores, 4).tolist()[:6]} | {note}")
    print("\n" + ("✅ S2_MIX 对稀疏臂同样生效（同一段代码、同一 z-score 口径）"
                  if ok else "❌ 稀疏臂的 S2_MIX 没生效"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
