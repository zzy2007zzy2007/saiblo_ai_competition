"""PPO v3 · **策略探针核心**：固定探针局面集 + 策略分布指标（训练主循环与 CLI 共用）。

## 为什么需要它

* **logit 是状态相关的**：head 权重变号/变大 ≠ 在任何局面上概率都变高 ⇒ 不能看权重；
* `class_hist` 是**实际采样**：混了合法集大小 / 探索噪声 / 局面漂移 ⇒ 不能单独当"策略变了"的证据。

⇒ 唯一干净的做法：**固定一批局面**（分布不变），只让策略变 ⇒ 跨 iter 的差值才有意义。

## 探针集

`make_probe()`：从 `training_history/collect_v3_full/*.replay.json`（192 局、`engine=cpp_native`）
**重放**取 **128 个 dp**：`round ∈ [100,400)`、两座位各 64、固定 seed 抽样
⇒ `training_history/ppo_v3_probe/probe128.npz`（**一次生成、之后所有比较都用它**）。
每 dp：`board fp32(28,19,19)`、`stats fp32(42)`、`avail_mask bool(24)`、`round`、`seat`、`game`。

* `avail_mask` **只由局面决定**（`available_classes`，与策略无关）⇒ 探针集里它不会变；
* 重放只用 replay 里记录的**实际 op**（不跑位置层/策略）⇒ 192 局约 10 s。

## 三个指标（每个类 c）

| 指标 | 定义 | 用途 |
|---|---|---|
| `mean_logit[c]` | 在 **c 合法**的 dp 上，mask **之前**的 logit 均值 | "裸偏好"（受 logit 尺度影响） |
| `mean_prob_given_legal[c]` | 在 **c 合法**的 dp 上，mask 后 softmax 该位的均值 | **最有用的一个**（条件概率） |
| `mean_prob_all[c]` | 在**全部** dp 上该位概率的均值（非法记 0） | 无条件版本，可与 `class_hist` 对照 |
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import NUM_CLASSES, Policy, masked_log_softmax   # noqa: E402
from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade        # noqa: E402
from my_ai.az_intent.ppo_v3_pos import (                                    # noqa: E402
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, available_classes, class_semantics)
from SDK.backend.model import Operation                                     # noqa: E402
from SDK.utils.constants import OperationType                               # noqa: E402

DUMP_DIR = _REPO_ROOT / "training_history" / "collect_v3_full"
PROBE_NPZ = _REPO_ROOT / "training_history" / "ppo_v3_probe" / "probe128.npz"
PROBE_PER_SEAT = 64
ROUND_LO, ROUND_HI = 100, 400


# ─── 1. 生成探针集（重放 192 局） ───────────────────────────────────────────
def make_probe(path: str | Path = PROBE_NPZ, *, dump_dir: str | Path = DUMP_DIR,
               per_seat: int = PROBE_PER_SEAT, seed: int = 20261118,
               round_lo: int = ROUND_LO, round_hi: int = ROUND_HI,
               verbose: bool = True) -> str:
    """从 replay 重放取固定 dp 集 ⇒ `.npz`（`board/stats/avail_mask/round/seat/game`）。"""
    files = sorted(glob.glob(str(Path(dump_dir) / "*.replay.json")))
    if not files:
        raise FileNotFoundError(f"{dump_dir} 里没有 *.replay.json")
    rng = np.random.default_rng(int(seed))
    picks: list[tuple[int, int, int]] = []
    for seat in (0, 1):                     # 两座位各抽 per_seat 个（固定 seed ⇒ 可复现）
        pool: list[tuple[int, int]] = []
        for fi, f in enumerate(files):
            with open(f, encoding="utf-8") as fh:
                steps = json.load(fh).get("steps", [])
            pool.extend((fi, int(st.get("round", -1))) for st in steps
                        if round_lo <= int(st.get("round", -1)) < round_hi)
        if len(pool) < per_seat:
            raise RuntimeError(f"座位 {seat} 的候选只有 {len(pool)} 个 < {per_seat}")
        idx = np.sort(rng.choice(len(pool), size=per_seat, replace=False))
        picks.extend((pool[i][0], pool[i][1], seat) for i in idx)
    by_file: dict[int, set[tuple[int, int]]] = {}
    for fi, rd, seat in picks:
        by_file.setdefault(fi, set()).add((rd, seat))

    feat = default_feat()
    boards, stats_l, masks, rounds, seats, games = [], [], [], [], [], []
    for fi in sorted(by_file):
        with open(files[fi], encoding="utf-8") as fh:
            rep = json.load(fh)
        state = make_facade(int(rep.get("seed", fi)), what=f"探针重放 {files[fi]}")
        want = by_file[fi]
        for step in rep.get("steps", []):
            rd = int(step.get("round", -1))
            for seat in (0, 1):
                if (rd, seat) in want:      # 记录**该座位动手之前**的局面
                    obs = feat.encode_observation(state, seat, np.zeros(96))
                    av = available_classes(state, seat)
                    mask = np.zeros(NUM_CLASSES, dtype=bool)
                    for _m, c in av:
                        mask[int(c)] = True
                    boards.append(np.asarray(obs["board"], dtype=np.float32))
                    stats_l.append(np.asarray(obs["stats"], dtype=np.float32))
                    masks.append(mask)
                    rounds.append(rd)
                    seats.append(seat)
                    games.append(fi)
                    want.discard((rd, seat))
                ops = step.get("op0" if seat == 0 else "op1") or []
                state.apply_operation_list(
                    seat, [Operation(OperationType(int(t)), int(a), int(b)) for (t, a, b) in ops])
            if not state.terminal:
                state.advance_round()
            if not want:
                break

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), board=np.stack(boards), stats=np.stack(stats_l),
                        avail_mask=np.stack(masks), round=np.asarray(rounds, dtype=np.int32),
                        seat=np.asarray(seats, dtype=np.int8),
                        game=np.asarray(games, dtype=np.int32))
    if verbose:
        print(f"[probe] 生成 {path}：{len(boards)} 个 dp"
              f"（seat0 {seats.count(0)} / seat1 {seats.count(1)}；"
              f"round {min(rounds)}-{max(rounds)}；{len(by_file)} 局）", flush=True)
    return str(path)


def load_probe(path: str | Path = PROBE_NPZ) -> dict[str, np.ndarray]:
    z = np.load(str(path), allow_pickle=True)
    return {k: z[k] for k in z.files}


# ─── 2. 在探针集上测策略分布（只前向；128 dp 亚秒级） ───────────────────────
@torch.no_grad()
def probe_policy(policy: Policy, probe: dict[str, np.ndarray], *,
                 device: str | torch.device = "cpu") -> dict[str, Any]:
    """`{metrics: {cls: {...}}, summary: {...}, n_probe}`（见模块 docstring 的三指标）。"""
    dev = torch.device(device)
    was = bool(policy.training)
    policy.eval()
    policy.to(dev)
    board = torch.as_tensor(probe["board"]).to(dev)
    stats = torch.as_tensor(probe["stats"]).to(dev)
    avail = torch.as_tensor(probe["avail_mask"]).to(dev)
    logits = policy({"board": board, "stats": stats})            # (n, 24) mask **之前**
    probs = masked_log_softmax(logits, avail).exp()              # (n, 24) mask **之后**
    af = avail.float()
    n_legal = af.sum(dim=0).clamp(min=1.0)
    mean_logit = (logits * af).sum(dim=0) / n_legal
    mean_p_gl = (probs * af).sum(dim=0) / n_legal
    mean_p_all = probs.mean(dim=0)
    out: dict[str, Any] = {"n_probe": int(board.shape[0]), "metrics": {}}
    for c in range(NUM_CLASSES):
        out["metrics"][int(c)] = {
            "name": class_semantics(c), "n_legal": int(af[:, c].sum().item()),
            "mean_logit": float(mean_logit[c]),
            "mean_prob_given_legal": float(mean_p_gl[c]),
            "mean_prob_all": float(mean_p_all[c])}
    out["summary"] = {
        "n_probe": int(board.shape[0]), "avail_mean": float(af.sum(dim=1).mean()),
        "legal_frac_hold": float(af[:, HOLD_CLS].mean()),
        "legal_frac_down": float(af[:, DOWNGRADE_CLS].mean()),
        "legal_frac_light": float(af[:, 17].mean()),
        "p_hold_given_legal": out["metrics"][HOLD_CLS]["mean_prob_given_legal"],
        "p_down_given_legal": out["metrics"][DOWNGRADE_CLS]["mean_prob_given_legal"],
        "p_build_given_legal": out["metrics"][BUILD_CLS]["mean_prob_given_legal"],
        "p_light_given_legal": out["metrics"][17]["mean_prob_given_legal"],
        "sum_prob_all": float(mean_p_all.sum()),
    }
    policy.train(was)
    return out


def probe_arrays(policy: Policy, probe: dict[str, np.ndarray], *,
                 device: str | torch.device = "cpu") -> dict[str, Any]:
    """紧凑版（塞进每 iter 的 JSONL）：`summary` + `p_legal(24)` + `mean_logit(24)`。"""
    res = probe_policy(policy, probe, device=device)
    return {"summary": res["summary"],
            "p_legal": [res["metrics"][c]["mean_prob_given_legal"] for c in range(NUM_CLASSES)],
            "mean_logit": [res["metrics"][c]["mean_logit"] for c in range(NUM_CLASSES)]}
