"""`AZAI_FEAT_FIREABLE` 开关**不该**改变 Q 网的输入语义 —— 断言 Q(s,a) 逐位相同（2026-11-07）。

背景（`docs/fireable_vs_hardcode_ab_20261107.md` §1.2）：
第一次 66 维端到端部署时，`qnet_terminal.pt` 的冻结 encoder（42 维的 `posnet_A_k5_m32.pt`）
在 `AZAI_FEAT_FIREABLE=1` 的进程里被 `stats_dim_from_env()` 连带建成 66 维 ⇒
`load_state_dict` size mismatch，A 臂第 0 回合前就退出。

修法是"Q 网的 encoder 按 **ckpt 自己**的宽度建、`QNetScorer` 只喂 `stats[:STATS_DIM]`"。
fireable 24 维是 **append 在 42 维之后**的 ⇒ 前 42 维与训练时逐位相同 ⇒ 这个断言应该严格成立。

本脚本就是那条断言的机器版本（**同一局面、同一批动作向量**，开/关开关各算一遍）：

    python -u code/test_match/verify_qnet_fireable_slice.py
    # 期望：max |Q_on - Q_off| = 0.0  ⇒ 退出码 0

退出码：0 = 逐位相同；1 = 有差异（回归）；2 = 环境/加载问题。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "code", REPO / "code" / "test_match"):
    sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
try:                                    # cpp 引擎 DLL
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except (OSError, AttributeError):
    pass

import numpy as np  # noqa: E402

from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
from my_ai.az_intent.qnet_action import load_qnet_scorer  # noqa: E402
from my_ai.fireable_features import FeatureExtractor  # noqa: E402

QNET = "checkpoints/qnet_terminal.pt"
SEED = 100
WARM_ROUNDS = 40                        # 开局 0 塔太空白，走 40 回合让局面有内容


def main() -> int:
    if not (REPO / QNET).is_file():
        print(f"!! 找不到 {QNET}", file=sys.stderr)
        return 2
    feat = FeatureExtractor(max_actions=96)
    state = GameStateFacade.initial(seed=SEED, cold_handle_rule_illegal=False)
    for _ in range(WARM_ROUNDS):
        state.advance_round()
    # 24 个"只出一个类"的候选动作向量（Q 网吃的是 24 维多重集）
    vecs = np.zeros((24, 24), dtype=np.float32)
    for i in range(24):
        vecs[i, i] = 1.0

    out: dict[str, tuple[int, np.ndarray]] = {}
    for mode in ("0", "1"):
        os.environ["AZAI_FEAT_FIREABLE"] = mode
        n_stats = int(np.asarray(feat.encode_observation(state, 0, np.zeros(96))["stats"]).shape[0])
        scorer = load_qnet_scorer(str(REPO / QNET), feat, device="cpu")
        out[mode] = (n_stats, scorer.score_actions(state, 0, vecs))
        print(f"[fireable={mode}] encode stats dim={n_stats}  qnet.stats_dim={scorer.stats_dim}  "
              f"Q[0..3]={np.round(out[mode][1][:4], 8)}")

    d = float(np.max(np.abs(out["0"][1] - out["1"][1])))
    print(f"max |Q_on - Q_off| = {d}")
    if d != 0.0:
        print("⚠️ 有差异 ⇒ Q 网被 fireable 开关影响了（回归）", file=sys.stderr)
        return 1
    print("✅ 逐位相同：Q 网只吃 stats 前 42 维，fireable 24 维不参与")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
