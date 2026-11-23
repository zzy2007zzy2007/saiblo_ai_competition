#!/usr/bin/env python3
"""**E3 策略自对弈采集器**（replay + 实体帧 + board 帧）：冒烟 8 局用，也可放大到 1024 局。

## 为什么新写一个（先读代码再决定，别假设）

| 候选 | 读代码的结论 |
|---|---|
| `code/test_match/_tmp_ladder.py` | **不存在**（全仓 `*ladder*` 只有 `dash/sources/ladder.py`、`_ladder_watchdog.ps1`） |
| `code/test_match/eval_ppo_v3_vs_ppo.py` | 决策口径正确（`available_classes → encode_observation → masked_log_softmax → 采样 → step_decision`），但 `play_one()` 只返回**一局汇总**（`hp/winner/rounds/dec_ms/hist_*`）⇒ **不落 replay、不落帧**。该文件是既有文件，本任务纪律"不改既有文件"⇒ 不往里加 dump |
| `code/my_ai/az_intent/az_selfplay.py` | 能落 `.replay.json` + `.ents.jsonl`，但它是 **AZ 搜索**采集器（SparseUcb/flat rollout），**不是 PPO 策略自对弈** ⇒ 口径不对（正是任务里点名不要的"非 E3 策略"） |
| `code/my_ai/az_intent/ppo_v3_collect.collect_game_policy` | 是"训练侧的自对弈一局"，但只返回**逐决策行**（board/stats/op/reward），**没有**塔/蚁实体、也没有 replay |

⇒ 本脚本**复用训练同一条前向的原语**，自己写一局的循环，并在每个决策点取实体快照：
`build_policy` / `available_classes` / `default_feat().encode_observation` / `masked_log_softmax` /
`step_decision` / `make_facade` / `assert_cpp_engine` / `set_random_game_seed` / `reset_tower_ages`。

## 落盘（每局）

* `<out>/replays/e3_sp_seed00007_seat0.replay.json`
  = `antwar2-replay/1` 语义（照 `az_selfplay`）：`seed` + 每回合双方**实际执行的 op** + 终局 `hp/winner`；
* 帧：`<out>/frames/ent_smoke.npz`（键集合照 `distill_top2/entity_ds_128.npz`，另加校验列）
  + `<out>/frames/board_smoke.npy`（`(N,28,19,19) float16`，= `lowq_f64/board.npy` 同精度）；
* `<out>/frames/meta_smoke.json`：每局摘要（rounds/decisions/hp/winner/耗时/非法数/类直方图）。

## 口径（硬要求，启动即断言）

* 策略 = 给定 ckpt（本任务 = E3 `training_history/ppo_v3_e3_long/iter0150.pt`），**两侧同一份权重**；
* 动作 = mask 后 softmax **采样**（= 训练分布）；位置层 = env `AZAI_PPO_V3_POS_SOURCE`（默认 `s1hp`）；
* **`AZAI_S1HP_TIEBREAK=random` 必须开**（M51 的采集口径）—— 不设就 raise，防"M39 式的 env 没生效"；
* 引擎 = C++ facade；建局/每回合/每侧首决策前各 `assert_cpp_engine` 一次。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
AZAI_S1HP_TIEBREAK=random AZAI_S1HP_TIEBREAK_SEED=53 AZAI_PPO_V3_POS_MAX_MS=1500 \
PYTHONIOENCODING=utf-8 $P code/test_match/collect_ent_frames_selfplay.py \
  --ckpt training_history/ppo_v3_e3_long/iter0150.pt \
  --seeds 7,8,9,10 --both-seats --frames-per-game 64 --workers 8 \
  --out training_history/collect_ent_1024
```
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game", _REPO / "code" / "cpp_engine",
           _REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch                                                                    # noqa: E402

from my_ai.az_intent.ppo_v3 import masked_log_softmax                            # noqa: E402
from my_ai.az_intent.ppo_v3_collect import (                                    # noqa: E402
    default_feat, make_facade, policy_spec, policy_stats_dim)
from my_ai.az_intent.ppo_v3_pos import (                                        # noqa: E402
    HOLD_CLS, assert_cpp_engine, available_classes, engine_tag, macro_classes,
    reset_tower_ages, set_random_game_seed, step_decision)

#: 实体槽位数 —— 取 `distill_top2/entity_ds_128.npz` 的 32/48（该批实测 max 6 塔 / 25 蚁）
MAX_TW = 32
MAX_ANT = 48
#: pad 值（与 `entity_transformer/build_dataset.py` 一致：type id 16 = pad、pos 361 = pad）
PAD_TYPE = 16
PAD_POS = 361
PAD_LEVEL = 18
#: terminal 标签的归一化尺度（照 `lowq_full/value_win.npy`：终局血量差 / 20，clip ±1）
HP_SCALE = 20.0
TIEBREAK_ENV = "AZAI_S1HP_TIEBREAK"

_W: dict[str, Any] = {}


# ─── 0. ckpt → spec（父进程解析一次，worker 只重建） ─────────────────────────
def load_spec(ckpt: str) -> dict[str, Any]:
    from my_ai.az_intent.ppo_v3_train import load_ckpt
    pol, meta = load_ckpt(str(ckpt), device="cpu")
    spec = {**policy_spec(pol, ckpt_path=None), "device": "cpu"}
    return {"spec": spec, "state": {k: v.detach().cpu() for k, v in pol.state_dict().items()},
            "meta": {k: meta.get(k) for k in ("iter", "gamma", "gae_lam", "arch", "head_mlp",
                                              "critic", "board_dtype", "train_scope")},
            "stats_dim": int(policy_stats_dim(pol)),
            "n_params": int(sum(p.numel() for p in pol.parameters()))}


# ─── 1. 实体快照（**唯一**的帧提取实现；校验脚本 import 同一份，保证口径一致） ──
def extract_entities(state: Any, player: int) -> dict[str, np.ndarray]:
    """决策点的实体帧：塔/蚁 token + 决策点标量。

    * `tower_cont[k] = [is_own, hp/max_hp, 0.0]`（`max_hp` 用**引擎真值** `t.max_hp`，
      不是 `build_lowq_entity_dataset.py` 里 `10.0 if type==0 else 15.0` 的近似）；
    * `tower_type[k]` = **映射 id**（`TOWER_TYPE_TO_ID`，照 `entity_ds_128` 的列语义，pad=16）；
      `tower_type_raw[k]` = **原始 TowerType**（11/23/43…），给审计用 —— 映射表里 raw 43 → id 16
      与 pad 撞了，所以不靠映射列做统计；
    * `tower_level[k]` = 引擎 `t.level` ∈ {0,1,2}（**E 的关键列**：2 = "升级≥2次" = L2+）；
    * `ant_cont[k] = [is_own, hp/max_hp, level/2, age/64]`（照 `model.py` 文档语义；
      `build_lowq_entity_dataset.py` 因为上游 jsonl 没存 level 而填 0 —— 这里填真值）。
    """
    from my_ai.entity_transformer.model import TOWER_TYPE_TO_ID

    player = int(player)
    towers = list(state.towers)
    ants = list(state.ants)
    n_tw, n_ant = len(towers), len(ants)
    out = {
        "tower_cont": np.zeros((MAX_TW, 3), np.float32),
        "tower_type": np.full(MAX_TW, PAD_TYPE, np.int16),
        "tower_type_raw": np.full(MAX_TW, -1, np.int16),
        "tower_level": np.full(MAX_TW, PAD_LEVEL, np.int8),
        "tower_pos": np.full(MAX_TW, PAD_POS, np.int16),
        "tower_mask": np.zeros(MAX_TW, bool),
        "tower_hp": np.zeros(MAX_TW, np.int16),          # 校验列：引擎 hp 原值
        "ant_cont": np.zeros((MAX_ANT, 4), np.float32),
        "ant_kind": np.full(MAX_ANT, 2, np.int8),
        "ant_behavior": np.full(MAX_ANT, 5, np.int8),
        "ant_pos": np.full(MAX_ANT, PAD_POS, np.int16),
        "ant_mask": np.zeros(MAX_ANT, bool),
        "ant_hp": np.zeros(MAX_ANT, np.int16),           # 校验列：引擎 hp 原值
        "ant_max_hp": np.zeros(MAX_ANT, np.int16),       # 校验列
        "ant_age": np.zeros(MAX_ANT, np.int16),          # 校验列
        "ant_level": np.zeros(MAX_ANT, np.int8),         # 校验列
    }
    for k, t in enumerate(towers[:MAX_TW]):
        ttype = int(t.tower_type.value if hasattr(t.tower_type, "value") else t.tower_type)
        out["tower_cont"][k] = (1.0 if int(t.player) == player else 0.0,
                                float(t.hp) / max(float(t.max_hp), 1.0), 0.0)
        out["tower_type"][k] = TOWER_TYPE_TO_ID.get(ttype, PAD_TYPE)
        out["tower_type_raw"][k] = ttype
        out["tower_level"][k] = int(t.level)
        out["tower_pos"][k] = int(t.x) * 19 + int(t.y)
        out["tower_hp"][k] = int(t.hp)
        out["tower_mask"][k] = True
    for k, a in enumerate(ants[:MAX_ANT]):
        kind = int(a.kind.value if hasattr(a.kind, "value") else a.kind)
        beh = int(a.behavior.value if hasattr(a.behavior, "value") else a.behavior)
        out["ant_cont"][k] = (1.0 if int(a.player) == player else 0.0,
                              float(a.hp) / max(float(a.max_hp), 1.0),
                              float(a.level) / 2.0,
                              min(float(a.age), 64.0) / 64.0)
        out["ant_kind"][k] = min(max(kind, 0), 1)
        out["ant_behavior"][k] = min(max(beh, 0), 4)
        out["ant_pos"][k] = int(a.x) * 19 + int(a.y)
        out["ant_hp"][k] = int(a.hp)
        out["ant_max_hp"][k] = int(a.max_hp)
        out["ant_age"][k] = int(a.age)
        out["ant_level"][k] = int(a.level)
        out["ant_mask"][k] = True
    coins = state.coins
    out["coins_us"] = np.int32(int(coins[player]))
    out["coins_opp"] = np.int32(int(coins[1 - player]))
    out["hp_us"] = np.int32(int(state.bases[player].hp))
    out["hp_opp"] = np.int32(int(state.bases[1 - player].hp))
    out["_n_towers"] = np.int32(n_tw)
    out["_n_ants"] = np.int32(n_ant)
    return out


# ─── 2. worker：建策略（每进程一份） ─────────────────────────────────────────
def _worker_init(payload: dict[str, Any]) -> None:
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy
    pol = build_policy({**payload["spec"], "device": "cpu"}, payload["state"], seed=0)
    pol.eval()
    pol.device = torch.device("cpu")
    _W.update({
        "pol": pol,
        "macro": tuple(int(c) for c in (payload["spec"]["macro"] or macro_classes())),
        "stats_dim": int(payload["stats_dim"]),
        "feat": default_feat(),
    })


def _sample_class(logits: torch.Tensor, mask: np.ndarray, gen: torch.Generator) -> tuple[int, float]:
    """mask 后 softmax 采样 ⇒ `(macro_id, logp_old)`（与训练同一个分布）。"""
    logp = masked_log_softmax(logits.view(1, -1), torch.from_numpy(mask).view(1, -1))[0]
    m_id = int(torch.multinomial(logp.exp(), 1, generator=gen).item())
    return m_id, float(logp[m_id])


# ─── 3. 一局：E3 自对弈 + 逐决策帧 + replay ─────────────────────────────────
def play_one(job: dict[str, Any]) -> dict[str, Any]:
    seed = int(job["seed"])
    seat_a = int(job["seat_a"])
    max_rounds = int(job["max_rounds"])
    frames_per_game = int(job["frames_per_game"])
    replay_path = Path(job["replay_path"])
    board_dtype = str(job.get("board_dtype", "fp16")).lower()

    pol, macro, feat = _W["pol"], _W["macro"], _W["feat"]
    want_stats = int(_W["stats_dim"])
    m_dim = len(macro)
    rng_mode = str(os.environ.get("AZAI_RNG_MODE", "seat"))
    if rng_mode == "actor":                     # 精确镜像：随机流按座位播种（不含 seat_a）
        gen = {p: torch.Generator().manual_seed(seed * 1000 + p) for p in (0, 1)}
    else:                                       # 现状（= eval_ppo_v3_vs_ppo 的默认）：含 seat_a
        gen = {p: torch.Generator().manual_seed(seed * 1000 + seat_a * 10 + p) for p in (0, 1)}
    set_random_game_seed(seed)
    reset_tower_ages()

    t0 = time.perf_counter()
    state = make_facade(seed, what=f"collect_ent seed={seed} seat_a={seat_a}")   # ① 建局即红线
    steps: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []          # 全部决策点（最后再抽 64 帧）
    first_decided = {0: False, 1: False}
    n_illegal = 0
    hist = {0: {}, 1: {}}
    n_hold = {0: 0, 1: 0}
    dec_ms: list[float] = []

    for _r in range(max_rounds):
        if state.terminal:
            break
        assert_cpp_engine(state, what=f"seed={seed} round {state.round_index} 前")   # ② 每回合前
        rnd = int(state.round_index)
        round_ops: dict[int, list[list[int]]] = {0: [], 1: []}
        for player in (0, 1):
            if state.terminal:
                break
            if not first_decided[player]:                    # ③ 每侧首决策前各确认一次
                assert_cpp_engine(state, what=f"seed={seed} 座位 {player} 首决策前")
                first_decided[player] = True
            t_dec = time.perf_counter()
            av = available_classes(state, player, macro=macro)
            obs = feat.encode_observation(state, player, np.zeros(96))
            board = np.asarray(obs["board"], dtype=np.float32)
            stats = np.asarray(obs["stats"], dtype=np.float32)
            if stats.shape[0] != want_stats:
                raise RuntimeError(f"obs stats 维度 {stats.shape[0]} ≠ 策略期望 {want_stats}"
                                   f"（`AZAI_FEAT_FIREABLE` 开着？默认 0 ⇒ 42 维）")
            mask = np.zeros(m_dim, dtype=bool)
            for m_id, _cls in av:
                mask[int(m_id)] = True
            if not mask.any():
                raise AssertionError(f"可用集为空（HOLD 恒在，不该发生）：player={player}")
            with torch.no_grad():
                logits = pol({"board": torch.from_numpy(board).unsqueeze(0),
                              "stats": torch.from_numpy(stats).unsqueeze(0)})
                m_id, _logp = _sample_class(logits, mask, gen[player])
            cls = int(macro[m_id])
            op, snap = step_decision(state, player, cls, av=av, macro=macro)
            dec_ms.append((time.perf_counter() - t_dec) * 1000.0)
            # ── 帧：**决策时**（= apply 之前）的状态，与 board/stats 同一时刻 ──
            ent = extract_entities(state, player)
            ent["board"] = (board.astype(np.float16) if board_dtype == "fp16"
                            else board.astype(np.float32))
            ent["stats"] = stats
            ent["round"] = np.int16(rnd)
            ent["player"] = np.int8(player)
            ent["cls"] = np.int16(cls)
            ent["frame_idx"] = np.int32(len(frames))
            frames.append(ent)
            # ── 执行（非法 ⇒ 硬 raise：宁可炸，也不要把不可执行的动作算进数据） ──
            if op is not None and not state.can_apply_operation(int(player), op):
                n_illegal += 1
                raise RuntimeError(f"类 {cls} 的 op 不可执行（复核失败）；dp 快照 = {snap}")
            state.apply_operation_list(int(player), [] if op is None else [op])
            if op is not None:
                round_ops[player].append([int(op.op_type), int(op.arg0), int(op.arg1)])
            hist[player][cls] = hist[player].get(cls, 0) + 1
            n_hold[player] += int(cls == HOLD_CLS)
        steps.append({"round": rnd, "op0": round_ops[0], "op1": round_ops[1]})
        if not state.terminal:
            state.advance_round()
    wall_s = time.perf_counter() - t0

    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    winner = None if state.winner is None else int(state.winner)
    terminal = bool(state.terminal)
    v_p0 = float(np.clip((hp[0] - hp[1]) / HP_SCALE, -1.0, 1.0))
    if (hp[0] - hp[1]) == 0 and winner is not None:      # 平局分胜负给 ±0.1（同 lowq 口径）
        v_p0 = 0.1 if winner == 0 else -0.1

    # ── replay 落盘（seed + 每回合双方 op + 终局） ──
    replay = {
        "format": "antwar2-replay/1",
        "engine": engine_tag(state),
        "collector": "collect_ent_frames_selfplay",
        "seed": seed,
        "seat_a": seat_a,
        "seats": {"a_seat": seat_a, "b_seat": 1 - seat_a},
        "config": {
            "policy": "ppo_v3_e3_selfplay", "policy_mode": "sample",
            "pos_source": os.environ.get("AZAI_PPO_V3_POS_SOURCE", "s1hp"),
            "s1hp_tiebreak": os.environ.get(TIEBREAK_ENV, ""),
            "s1hp_tiebreak_seed": os.environ.get("AZAI_S1HP_TIEBREAK_SEED", ""),
            "feat_fireable": os.environ.get("AZAI_FEAT_FIREABLE", "0"),
            "rng_mode": rng_mode, "max_rounds": max_rounds,
        },
        "steps": steps,
        "result": {"winner": winner, "hp": hp, "rounds": int(state.round_index),
                   "terminal": terminal, "value_target_p0": v_p0},
    }
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(json.dumps(replay, ensure_ascii=False), encoding="utf-8")

    # ── 每局抽 64 帧（`default_rng(12345)`，与 `subsample_frames.py` 同风格） ──
    n_dec = len(frames)
    k = min(frames_per_game, n_dec)
    rng = np.random.default_rng(12345)
    keep = np.sort(rng.choice(n_dec, size=k, replace=False)) if k < n_dec else np.arange(n_dec)

    def _stack(key: str, dtype: Any) -> np.ndarray:
        if key == "board":
            return np.stack([frames[i]["board"] for i in keep]).astype(
                np.float16 if board_dtype == "fp16" else np.float32)
        return np.asarray([frames[i][key] for i in keep], dtype=dtype)

    out = {
        "game_uid": int(job["game_uid"]), "seed": seed, "seat_a": seat_a,
        "n_decisions": n_dec, "n_frames_kept": int(k), "rounds": int(state.round_index),
        "hp": hp, "winner": winner, "terminal": terminal, "wall_s": wall_s,
        "illegal": n_illegal, "engine": engine_tag(state),
        "dec_ms_p50": float(np.percentile(dec_ms, 50)) if dec_ms else float("nan"),
        "dec_ms_p95": float(np.percentile(dec_ms, 95)) if dec_ms else float("nan"),
        "hold_pct": {int(p): (100.0 * n_hold[p] / max(sum(hist[p].values()), 1)) for p in (0, 1)},
        "class_hist": {int(p): {int(c): int(n) for c, n in hist[p].items()} for p in (0, 1)},
        # ── 帧（已抽样） ──
        "seed_col": np.full(k, seed, np.int32),
        "game_uid_col": np.full(k, int(job["game_uid"]), np.int32),
        "round": _stack("round", np.int16),
        "player": _stack("player", np.int8),
        "frame_idx": _stack("frame_idx", np.int32),
        "cls": _stack("cls", np.int16),
        "stats": np.stack([frames[i]["stats"] for i in keep]).astype(np.float32),
        "board": _stack("board", np.float16),
        "tower_cont": _stack("tower_cont", np.float32),
        "tower_type": _stack("tower_type", np.int16),
        "tower_type_raw": _stack("tower_type_raw", np.int16),
        "tower_level": _stack("tower_level", np.int8),
        "tower_pos": _stack("tower_pos", np.int16),
        "tower_mask": _stack("tower_mask", bool),
        "tower_hp": _stack("tower_hp", np.int16),
        "ant_cont": _stack("ant_cont", np.float32),
        "ant_kind": _stack("ant_kind", np.int8),
        "ant_behavior": _stack("ant_behavior", np.int8),
        "ant_pos": _stack("ant_pos", np.int16),
        "ant_mask": _stack("ant_mask", bool),
        "ant_hp": _stack("ant_hp", np.int16),
        "ant_max_hp": _stack("ant_max_hp", np.int16),
        "ant_age": _stack("ant_age", np.int16),
        "ant_level": _stack("ant_level", np.int8),
        "coins_us": _stack("coins_us", np.int32),
        "coins_opp": _stack("coins_opp", np.int32),
        "hp_us": _stack("hp_us", np.int32),
        "hp_opp": _stack("hp_opp", np.int32),
        "n_towers_raw": _stack("_n_towers", np.int32),
        "n_ants_raw": _stack("_n_ants", np.int32),
    }
    # ── terminal 标签（该帧 player 视角的**终局**血量差） ──
    diff_p = np.where(out["player"].astype(np.int32) == 0, hp[0] - hp[1], hp[1] - hp[0])
    out["terminal_hp_diff"] = diff_p.astype(np.int16)
    v = np.clip(diff_p.astype(np.float32) / HP_SCALE, -1.0, 1.0)
    if (hp[0] - hp[1]) == 0 and winner is not None:
        v = np.where(out["player"].astype(np.int32) == 0,
                     (0.1 if winner == 0 else -0.1), (-0.1 if winner == 0 else 0.1)).astype(np.float32)
    out["value"] = v.astype(np.float32)
    return out


# ─── 4. 主流程 ──────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E3 策略自对弈采集（replay + 实体帧 + board 帧）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", default="7,8,9,10", help="逗号分隔的局 seed")
    ap.add_argument("--both-seats", type=int, default=1,
                    help="1（默认）= 每 seed 打两局（seat_a=0/1 ⇒ 7 与 7r）；0 = 只打 seat_a=0")
    ap.add_argument("--frames-per-game", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--board-dtype", default="fp16", choices=("fp16", "fp32"))
    ap.add_argument("--out", default="training_history/collect_ent_1024")
    ap.add_argument("--tag", default="smoke")
    a = ap.parse_args(argv)

    # ── 护栏：口径必须在启动时就正确（不静默回退） ──
    if os.environ.get(TIEBREAK_ENV, "").strip().lower() != "random":
        raise SystemExit(f"❌ 必须设 {TIEBREAK_ENV}=random（M51 的采集口径）；"
                         f"当前 = {os.environ.get(TIEBREAK_ENV)!r}")
    ck = Path(a.ckpt)
    if not (ck.is_absolute() or ck.exists()):
        raise SystemExit(f"❌ ckpt 不存在: {ck}")
    if int(a.workers) > 8:
        raise SystemExit(f"❌ workers={a.workers} > 8（仓库铁律：总进程 ≤ 16）")

    torch.set_num_threads(1)
    payload = load_spec(str(ck))
    out = Path(a.out)
    (out / "replays").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    print(f"[collect-ent] ckpt={ck.name} arch={payload['spec']['arch']} "
          f"head_mlp={payload['spec'].get('head_mlp')} params={payload['n_params']} "
          f"stats_dim={payload['stats_dim']} iter={payload['meta'].get('iter')}", flush=True)
    print(f"[collect-ent] POS_SOURCE={os.environ.get('AZAI_PPO_V3_POS_SOURCE', 's1hp')} "
          f"{TIEBREAK_ENV}={os.environ.get(TIEBREAK_ENV)} "
          f"TIEBREAK_SEED={os.environ.get('AZAI_S1HP_TIEBREAK_SEED')} "
          f"FEAT_FIREABLE={os.environ.get('AZAI_FEAT_FIREABLE', '0')} "
          f"POS_MAX_MS={os.environ.get('AZAI_PPO_V3_POS_MAX_MS', '')}", flush=True)

    seeds = [int(s) for s in str(a.seeds).split(",") if str(s).strip()]
    jobs: list[dict[str, Any]] = []
    uid = 0
    for seed in seeds:
        for seat_a in ((0, 1) if int(a.both_seats) else (0,)):
            jobs.append({"seed": seed, "seat_a": seat_a, "game_uid": uid,
                         "max_rounds": int(a.max_rounds),
                         "frames_per_game": int(a.frames_per_game),
                         "board_dtype": str(a.board_dtype),
                         "replay_path": str(out / "replays"
                                            / f"e3_sp_seed{seed:05d}_seat{seat_a}.replay.json")})
            uid += 1
    print(f"[collect-ent] {len(jobs)} 局 = {len(seeds)} seed × "
          f"{2 if int(a.both_seats) else 1} 座位；workers={a.workers}；"
          f"{a.frames_per_game} 帧/局；out={out}", flush=True)

    t0 = time.perf_counter()
    if int(a.workers) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(a.workers), initializer=_worker_init, initargs=(payload,)) as pool:
            res = pool.map(play_one, jobs)
    else:
        _worker_init(payload)
        res = [play_one(j) for j in jobs]
    wall = time.perf_counter() - t0

    # ── 汇总：帧拼成一个 npz + 一个 board.npy ──
    keys = ("seed_col", "game_uid_col", "round", "player", "frame_idx", "cls", "stats",
            "tower_cont", "tower_type", "tower_type_raw", "tower_level", "tower_pos", "tower_mask",
            "tower_hp", "ant_cont", "ant_kind", "ant_behavior", "ant_pos", "ant_mask",
            "ant_hp", "ant_max_hp", "ant_age", "ant_level",
            "coins_us", "coins_opp", "hp_us", "hp_opp", "n_towers_raw", "n_ants_raw",
            "terminal_hp_diff", "value")
    cat = {k: np.concatenate([r[k] for r in res], axis=0) for k in keys}
    boards = np.concatenate([r["board"] for r in res], axis=0)
    ent_path = out / "frames" / f"ent_{a.tag}.npz"
    board_path = out / "frames" / f"board_{a.tag}.npy"
    np.savez_compressed(
        ent_path,
        **{("seed" if k == "seed_col" else k): v for k, v in cat.items() if k != "game_uid_col"},
        game_id=cat["game_uid_col"])
    np.save(board_path, boards)
    (out / "frames" / f"board_{a.tag}.meta.json").write_text(json.dumps({
        "shape": list(boards.shape), "dtype": str(boards.dtype),
        "source": "encode_observation()['board'] 在决策点量化到 fp16 后存",
        "pad_note": "28 通道 × 19×19；与 lowq_f64/board.npy 同精度",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    games = [{k: r[k] for k in ("game_uid", "seed", "seat_a", "n_decisions", "n_frames_kept",
                                "rounds", "hp", "winner", "terminal", "wall_s", "illegal",
                                "dec_ms_p50", "dec_ms_p95", "hold_pct", "class_hist", "engine")}
             for r in res]
    (out / "frames" / f"meta_{a.tag}.json").write_text(
        json.dumps({"ckpt": str(ck), "games": games}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "ckpt": str(ck), "n_games": len(res), "workers": int(a.workers),
        "wall_s_total": wall, "wall_s_per_game": wall / max(len(res), 1),
        "frames_per_game": int(a.frames_per_game), "n_frames_total": int(boards.shape[0]),
        "ent_npz_bytes": ent_path.stat().st_size, "board_npy_bytes": board_path.stat().st_size,
        "replay_bytes_total": sum(Path(j["replay_path"]).stat().st_size for j in jobs),
        "games": games,
    }
    (out / f"summary_{a.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"\n[collect-ent] {len(res)} 局 / {wall:.1f}s（{wall / max(len(res), 1):.1f}s/局；"
          f"workers={a.workers}）", flush=True)
    for g in games:
        print(f"  seed={g['seed']:>3} seat_a={g['seat_a']} rounds={g['rounds']:>3} "
              f"dec={g['n_decisions']:>4} frames={g['n_frames_kept']:>3} hp={g['hp']} "
              f"winner={g['winner']} terminal={g['terminal']} illegal={g['illegal']} "
              f"{g['wall_s']:.1f}s p50={g['dec_ms_p50']:.1f}ms", flush=True)
    print(f"[collect-ent] 帧 {boards.shape} -> {board_path}（{board_path.stat().st_size/1e6:.2f} MB）", flush=True)
    print(f"[collect-ent] 实体 -> {ent_path}（{ent_path.stat().st_size/1e6:.2f} MB）", flush=True)
    print(f"[collect-ent] replay {len(jobs)} 个，共 "
          f"{summary['replay_bytes_total']/1e3:.1f} KB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
