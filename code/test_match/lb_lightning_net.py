# -*- coding: utf-8 -*-
"""**A 臂（挑战/net）**：闪电落点 = incumbent 位置网在 `action_map[17]` 上的 argmax（限合法格）。

本脚本**不 import 搜索**、不建塔、不放其它技能、不升级、不拆塔 —— 每回合只做一件事：
`cd_light==0 ∧ coins≥90` ⇒ 一次前向 ⇒ 在合法闪电格里取位置网 `action_map[17]` 最大的那一格
放闪电 `[21, x, y]`；否则 HOLD（不占用任何算力）。

与 B 臂（`lb_lightning_rule.py`）的关系：**除了 `scores()` 用什么当分数，逐字相同**。
合法性 / 取格 / 落子 / 日志 / 对局循环全部来自 `lb_lightning_common.py`（共享内核），
两个臂都只实现 `choose_cell()` 并调同一个 `pick_best_cell()`。

网络：`checkpoints/posnet_A_k5_m32.pt` 的 `pos_state`（= 部署搜索阶段 1 实际用的那个位置网），
输入编码 `my_ai/fireable_features.FeatureExtractor.encode_observation`（42 维 stats，
即**不开** `AZAI_FEAT_FIREABLE` 的部署口径）。CPU 前向，`torch.set_num_threads(1)`，不占 GPU。

用法：
    python code/test_match/lb_lightning_net.py --seed 41001 --round 200
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # 让 `import lb_lightning_common` 生效
import lb_lightning_common as C                                # noqa: E402

NAME = "net"
DESC = "incumbent 位置网 action_map[17] 在合法闪电格上的 argmax（并列按 (x,y) 字典序）"
CKPT = C.INCUMBENT_CKPT

_CACHE: dict = {}


def _net():
    """懒加载位置网（每个进程只加载一次）。"""
    if not _CACHE:
        import torch
        torch.set_num_threads(1)
        from my_ai.az_intent.az_selfplay import load_three_models
        from my_ai.fireable_features import FeatureExtractor
        _cls, pos, _val = load_three_models(CKPT)
        pos.eval()
        _CACHE.update(torch=torch, pos=pos, feat=FeatureExtractor(max_actions=96),
                      zeros=np.zeros(96, dtype=np.float64), ckpt=CKPT)
    return _CACHE


def scores(state, player: int) -> np.ndarray:
    """(19,19) float：位置网在 `action_map[17]`（闪电通道）上的原始 logit。

    编码口径与部署搜索/采集/训练**同一调用**（`FeatureExtractor.encode_observation`），
    这正是 `docs/e3_landing_probe_20261117.md` 里 `inc` 臂读到的那个量。
    """
    s = _net()
    obs = s["feat"].encode_observation(state, int(player), s["zeros"])
    board = np.asarray(obs["board"], dtype=np.float32)
    stats = np.asarray(obs["stats"], dtype=np.float32)
    if stats.reshape(-1).shape[0] != 42:
        raise RuntimeError(f"stats 宽度 {stats.shape} ≠ 42（是不是误开了 AZAI_FEAT_FIREABLE？）")
    with s["torch"].no_grad():
        out = s["pos"](s["torch"].from_numpy(board)[None],
                       s["torch"].from_numpy(stats)[None])
    am = out["action_map"][0].detach().cpu().numpy()
    return np.asarray(am[C.LIGHTNING_CH], dtype=np.float64)


def choose_cell(state, player: int, cells: np.ndarray) -> tuple[int, int] | None:
    """网络臂的**唯一**决策：合法格内 `action_map[17]` 最大（并列按 (x,y) 字典序）。"""
    sc = scores(state, player)
    # 取不到（全 NaN / 合法格为空）⇒ None ⇒ 上层按 HOLD 处理
    if sc is None or not np.isfinite(np.nan_to_num(sc, nan=np.nan, posinf=np.nan,
                                                   neginf=np.nan)).any():
        return None
    return C.pick_best_cell(sc, cells)


# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    seed, rnd = 41001, 200
    for a in sys.argv[1:]:
        if a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--round="):
            rnd = int(a.split("=", 1)[1])
    import lb_lightning_rule as rule_arm
    state = C.new_state(seed)
    for r in range(1, rnd + 1):
        if state.terminal:
            break
        for pl in (0, 1):
            if state.terminal:
                break
            ops, _info = C.decide(state, pl, rule_arm.choose_cell)   # 用规则臂推进到该回合
            C.apply_ops(state, pl, ops)
        if state.terminal:
            break
        if r == rnd:
            break
        state.advance_round()
    print(f"ckpt={CKPT}  seed={seed} round≈{rnd} hp={[int(b.hp) for b in state.bases]} "
          f"coins={[int(c) for c in state.coins]} "
          f"cd={[int(state.weapon_cooldowns[p][1]) for p in (0, 1)]}")
    for pl in (0, 1):
        cells = C.legal_cells(state, pl)
        sc = scores(state, pl)
        rc = rule_arm.choose_cell(state, pl, cells)
        nc = choose_cell(state, pl, cells)
        print(f"p{pl} fireable={C.lightning_fireable(state, pl)} "
              f"n_legal={int(np.count_nonzero(cells))} "
              f"rule={rc}(hit={C.enemy_ants_in_range(state, pl, *rc) if rc else 0}) "
              f"net={nc}(hit={C.enemy_ants_in_range(state, pl, *nc) if nc else 0}) "
              f"net_val={float(sc[nc]) if nc else float('nan'):.4f} "
              f"rule_val={float(sc[rc]) if rc else float('nan'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
