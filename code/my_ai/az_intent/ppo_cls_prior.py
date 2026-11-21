"""PPO 类先验（给搜索的阶段 1 用）：`topk_classes(state, player, k) -> list[int]`。

为什么单独一个模块：`bundle_mcts`（`my_ai` 包）不该 import `code/test_match/*` 里的脚本；
这里只放"加载 PPO 策略 + 前向 + masked softmax + top-k"这一件事，M32 的 `pos_menu_ppo`
和 M35 的 `mc_quiet_ppo` 都可以用。

口径（与训练/采集一致）：
* `default_feat().encode_observation(state, player, np.zeros(96))`；
* `available_classes(state, player, macro=...)` 做掩码；
* `masked_log_softmax(logits)` ⇒ 概率 ⇒ top-k 类号。

默认 ckpt：`training_history/ppo_v3_m5_long/iter0200.pt`（可配 `AZAI_POSPIN_PPO_CKPT`）。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CKPT = "training_history/ppo_v3_m5_long/iter0200.pt"
_CACHE: dict = {"pol": None, "feat": None, "macro": None, "stats_dim": None, "torch": None,
                "ckpt": None}


def _ckpt_path() -> str:
    raw = (os.environ.get("AZAI_POSPIN_PPO_CKPT", "") or "").strip() or _DEFAULT_CKPT
    p = Path(raw)
    return str(p if p.is_absolute() else (_REPO_ROOT / p))


def _load() -> dict:
    """懒加载（按 ckpt 路径缓存；换 ckpt 会重载）。"""
    ck = _ckpt_path()
    if _CACHE["pol"] is not None and _CACHE["ckpt"] == ck:
        return _CACHE
    import torch

    from my_ai.az_intent.ppo_v3_collect import default_feat, policy_spec, policy_stats_dim
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, _meta = load_ckpt(ck, device="cpu")
    pol.eval()
    _CACHE.update({"pol": pol, "feat": default_feat(), "torch": torch, "ckpt": ck,
                   "macro": tuple(int(c) for c in policy_spec(pol, ckpt_path=None)["macro"]),
                   "stats_dim": int(policy_stats_dim(pol))})
    return _CACHE


def class_probs(state: Any, player: int) -> dict[int, float]:
    """`{cls: prob}`（只在可用类上归一化）。"""
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_pos import available_classes

    c = _load()
    pol, feat, macro, torch = c["pol"], c["feat"], c["macro"], c["torch"]
    av = available_classes(state, int(player), macro=macro)
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _cls in av:
        mask[int(m_id)] = True
    if not mask.any():
        return {}
    obs = feat.encode_observation(state, int(player), np.zeros(96))
    b = np.asarray(obs["board"], dtype=np.float32)
    s = np.asarray(obs["stats"], dtype=np.float32)
    if s.shape[0] != c["stats_dim"]:
        raise RuntimeError(f"obs stats {s.shape[0]} ≠ 策略期望 {c['stats_dim']}")
    with torch.no_grad():
        lg = pol({"board": torch.from_numpy(b).unsqueeze(0),
                  "stats": torch.from_numpy(s).unsqueeze(0)})
        lp = masked_log_softmax(lg.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
    pr = lp.exp().cpu().numpy()
    return {int(cl): float(pr[i]) for i, cl in enumerate(macro) if mask[i]}


def topk_classes(state: Any, player: int, k: int = 3,
                 exclude: Any = None) -> list[int]:
    """PPO 类分布的前 `k` 个类号（按概率降序）；`exclude` 里的类号被跳过。

    `exclude` 的用途（M35 P3b）：HOLD（类 23）解出来是**空束** ⇒ 进候选等于占位
    ⇒ `AZAI_POSPIN_PPO_EXCLUDE=23` 时只在**非 HOLD 类**里取 top-k，菜单才有真候选。
    """
    ex = set()
    for x in (exclude or ()):
        try:
            ex.add(int(x))
        except (TypeError, ValueError):
            continue
    pr = class_probs(state, player)
    out = []
    for cl, _p in sorted(pr.items(), key=lambda kv: -kv[1]):
        if cl in ex:
            continue
        out.append(cl)
        if len(out) >= max(1, int(k)):
            break
    return out


def excluded_would_rank(state: Any, player: int, k: int, exclude: Any) -> int:
    """诊断：**不加排除时**落在 top-k 里、但被排除掉的类有几个（证明排除真的生效）。"""
    ex = set(int(x) for x in (exclude or ()))
    plain = topk_classes(state, player, k)
    return sum(1 for cl in plain if cl in ex)
