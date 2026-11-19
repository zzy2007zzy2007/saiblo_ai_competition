"""PPO v3 · **M1 —— rollout 采集器**（纯网络前向 + 规则位置；不走 MCTS）。

设计：`docs/ppo_design_20261117.md` §6（采集/引擎红线）、§5.1（奖励）、§5.4（aux）、§7（更新）、§9（对手池）；
M0 交付：`docs/ppo_v3_m0_20261118.md`；本文的读数/问题：`docs/ppo_v3_m1_20261118.md`。

## 三个硬约束（采集器存在的理由）

1. **只能用 C++ facade（`GameStateFacade`）**：`assert_cpp_engine`（`ppo_v3_pos.py:179`）在**每局建局**
   和**每个 round 前**都调一次（另有 `step_decision` 每决策一次 + s1hp 内部一次）。**不依赖**
   `az_selfplay.native_engine` 的默认值（那是 4 处 `False` 的地雷）——本模块**直接构造 facade**。
2. **`logp_old` 必须由 rollout 时的那一次前向产出并存成列**（B1 的正解）：本模块把 `logp` 的**标量**
   直接写进 row 的 `logp_old` 字段 ⇒ `RolloutBuffer` 的 `logp_old` 列。训练时**绝不重算**。
3. **只有真正执行的动作进 buffer**（B3）：每个决策都过 `ppo_v3_pos.step_decision`（内含 B3 守卫：
   类必须在可用集里、且 `decode_action` 给出的 op 必须 `can_apply`）；HOLD 是"执行了空 op 列表"的
   真实决策，也进 buffer。本模块另外再补一道 `can_apply` 复核（`illegal` 计数，必须 0）。

## 奖励口径（设计 §5.1，玩家视角）

```
diff_p(t) = hp_us(t) − hp_opp(t)            # 玩家 p 视角（正 = p 领先）
r_env(t)  = diff_p(t+1) − diff_p(t)         # t+1 = **同一个座位的下一个决策**
r_eff(t)  = r_env(t) + aux(t)               # aux = λ·(Q(s,a) − mean_{合法类} Q)，决策内中心化
```
* **两个座位各自独立记账**（`pending[seat]`）；最后一个决策的 `r` 用**终局** diff 结算（`done=True`）；
* ⇒ 逐座位求和的望远镜恒等式：`Σ_t r_env(t) = diff_final − diff_initial`（初始 0）⇒ 有界 ±50。
* ⚠️ 设计文档 §5.1 **写的是 `diff = hp_opp − hp_us`**，与 §7.2.2 的 `D_p0 = hp1−hp0` 同号，
  但与**值网标签**（`az_selfplay.py:731` `diff = bases[0].hp − bases[1].hp`）**反号**。
  本模块按任务书 + 值网标签口径取 `hp_us − hp_opp`（否则"赢"的局回报为负、PPO 会学反）。
* **两列都记**：`r_env`（不含 aux，座位诊断 `g_env` 用）与 `r_eff`（含 aux）。`RolloutBuffer.reward`
  存的是 **`r_env`**——aux 由 `PPOTrainer.update()` 里的 `aux_for_buffer`（M0 唯一实现）再加一次，
  避免重复。`r_eff` 作为 roll-out 时的独立读数用于核对（冒烟里逐列比对）。

## 与 `az_selfplay.collect_game` 的关系

**不调用它**（它的 `native_engine` 默认 False、且动作由 MCTS 选）。本模块只复用它的**观测口径**
（`FeatureExtractor(max_actions=96).encode_observation(state, player, np.zeros(96))`）与字段名习惯。

## 并行

`collect_games_parallel`：`workers ≤ 8`（仓库铁律：总进程 ≤ 16，开工前用 `psutil` 数进程）。
每个 worker：`torch.set_num_threads(1)` + **自己 `assert_cpp_engine`**（建一局试一下，失败即 raise）。
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import (          # noqa: E402 —— 训练器/aux/logπ（M0）
    AuxReward, Policy, RolloutBuffer, aux_lambda, masked_log_softmax)
from my_ai.az_intent.ppo_v3_pos import (     # noqa: E402 —— 位置层/可用集/引擎红线（M0）
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, NUM_CLASSES, assert_cpp_engine, available_classes,
    class_semantics, engine_tag, macro_classes, step_decision)

# ─── 常量 ───────────────────────────────────────────────────────────────────
MAX_WORKERS = 8               # 仓库铁律：总进程 ≤ 16 ⇒ workers ≤ 8（训练/评估不叠加）
PROC_LIMIT = 16
ACC_ENV = "AZAI_PPO_V3_COLLECT_ACC"      # 0 = 不记 per-decision 计时列（省 ~1% 内存）
DEFAULT_MAX_ROUNDS = 512
PAYLOAD_FORMAT = "ppo_v3_policy/1"
ROW_FIELDS = (
    "board", "stats", "player", "seat", "macro_id", "cls", "avail_mask", "logp_old",
    "reward", "r_env", "r_eff", "q_center", "lam", "round", "game_id", "done", "truncated",
    "n_avail", "hp_us", "hp_opp", "diff", "op", "engine",
    "t_avail", "t_encode", "t_forward", "t_aux", "t_pos", "t_engine")

_AUTO = object()          # aux=_AUTO ⇒ 按 AZAI_PPO_V3_AUX_LAMBDA 自动决定
_FEAT: Any = None
_AUX: Any = None
_ACC = os.environ.get(ACC_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


# ─── 0. 小工具：特征编码器 / facade / 策略规格 ──────────────────────────────
def default_feat():
    """与现役同口径的观测编码器（`my_ai.fireable_features` 是 SDK 的 drop-in 子类）。

    `AZAI_FEAT_FIREABLE=0`（默认）⇒ stats 42 维（= `posnet_A_k5_m32.pt` 的 stats_dim）；
    若开了 fireable（90 维）而策略的 `stats_mlp` 是 42 维 ⇒ 本模块**直接 raise**（别静默跑错维度）。
    """
    global _FEAT
    if _FEAT is None:
        from my_ai.fireable_features import FeatureExtractor

        _FEAT = FeatureExtractor(max_actions=96)
    return _FEAT


def make_facade(seed: int, *, what: str = "rollout"):
    """**建局（唯一合法入口）**：C++ facade + 立刻过 `assert_cpp_engine`（无逃生口）。"""
    from my_ai.az_intent.game_state_facade import GameStateFacade

    state = GameStateFacade.initial(seed=int(seed), cold_handle_rule_illegal=True)
    assert_cpp_engine(state, what=f"{what} 建局（seed={seed}）")
    return state


def diff_view(state: Any, player: int) -> int:
    """玩家视角血量差 `hp_us − hp_opp`（正 = 该玩家领先）。"""
    player = int(player)
    return int(state.bases[player].hp) - int(state.bases[1 - player].hp)


def policy_stats_dim(policy: Policy) -> int:
    """策略期望的 stats 维度。

    * `arch="bb"/tiny`：`enc.stats_mlp[0].in_features`；
    * `arch="small"`：没有 stats_mlp（stats **原样**拼进头）⇒ 用 `enc.STATS_DIM`。
    """
    enc = getattr(policy, "enc", None)
    if str(getattr(policy, "arch", "bb")) == "small":
        if enc is None or not hasattr(enc, "STATS_DIM"):
            raise TypeError("arch=small 的 Policy 缺 enc.STATS_DIM")
        return int(enc.STATS_DIM)
    mlp = getattr(enc, "stats_mlp", None)
    if mlp is None or not len(mlp):
        raise TypeError(f"{type(policy).__name__} 没有 enc.stats_mlp ⇒ 不是 PPO v3 的 Policy")
    return int(mlp[0].in_features)


def _policy_device(policy: Policy) -> torch.device:
    return torch.device(getattr(policy, "device", "cpu"))


def resolve_aux(aux: Any = _AUTO, lam: float | None = None):
    """`_AUTO` ⇒ λ>0 时用**进程内缓存**的 `AuxReward`（M0 实现），否则 `None`（不加 aux）。"""
    global _AUX
    if aux is not _AUTO:
        return aux
    lam_ = aux_lambda() if lam is None else float(lam)
    if lam_ == 0.0:
        return None
    if _AUX is None:
        _AUX = AuxReward(lam=lam_)
    return _AUX


def q_center_values(aux: Any, stats: torch.Tensor, avail_mask: torch.Tensor) -> torch.Tensor:
    """**决策内中心化**且 **λ-free** 的 `q_center = Q(s,·) − mean_{合法类}Q`（逐类，float64）。

    复刻 `aux_for_buffer` 的中心化公式（`ppo_v3.py:125-129`），但这里是**单决策**版本，供采集时
    把 `q_center` 存进 buffer（**D-M2-2**：aux 只在 rollout 算一次，λ 在 update 时乘 ⇒ λ 扫描免重采）。
    """
    if aux is None or getattr(aux, "net", None) is None:
        return torch.zeros(int(avail_mask.shape[-1]), dtype=torch.float64)
    q = aux.q_classes(stats.view(1, -1)).double()[0]            # (M,)
    m = avail_mask.double()
    mean_q = float((q * m).sum() / m.sum().clamp(min=1.0))
    return q - mean_q


#: 兼容 M1 的旧名字（返回的是 λ·q_center）
def aux_values(aux: Any, stats: torch.Tensor, avail_mask: torch.Tensor,
               lam: float | None = None) -> torch.Tensor:
    lam_ = float(getattr(aux, "lam", 0.0) if lam is None else lam)
    return lam_ * q_center_values(aux, stats, avail_mask)


# ─── 1. 单局采集（核心） ────────────────────────────────────────────────────
def collect_game_policy(policy: Policy, seed: int, *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                        game_id: int = 0, feat: Any = None, aux: Any = _AUTO,
                        stats_out: dict | None = None,
                        gen: torch.Generator | None = None) -> list[dict]:
    """自对弈一局（**两个座位用同一个 policy**），返回**逐决策的行**（只有被执行的动作）。

    每行的 10 个 buffer 列（`RolloutBuffer.COLUMNS`）+ 诊断列（见 `ROW_FIELDS`）。
    `stats_out`（可选）被填进**本局汇总**：决策数、`class_hist(24)`、HOLD%、非法计数、耗时分解、
    `Σr_env`（分座位）、终局/截断标志。返回行里的 `reward` = `r_env`（aux 由 update 再加）。

    ⚠️ `board`/`stats` **必须原样 float32 存**：若像 AZ 管线那样存 float16，update 时重算的 logits
    会漂 ⇒ `ratio@epoch0` 不再是 1（§7.3 的第一道闸门直接挂）。M1 冒烟里实测了这一点（见交付文档）。
    """
    t_game0 = time.perf_counter()
    torch.set_num_threads(1)                       # 纪律：单线程（本模块不开多线程）
    feat = feat if feat is not None else default_feat()
    macro = tuple(int(c) for c in getattr(policy, "macro_classes", macro_classes()))
    m_dim = len(macro)
    want_stats = policy_stats_dim(policy)
    device = _policy_device(policy)
    aux_obj = resolve_aux(aux)
    # 诊断用 λ：**只影响 row 的 `r_eff` 读数**；buffer 里存的是 λ-free 的 `q_center`，λ 在 update 时乘
    lam_diag = float(aux_lambda()) if aux_obj is not None else 0.0
    gen = torch.Generator().manual_seed(int(seed)) if gen is None else gen

    # ⚠️ **必须在 eval 模式采集**：骨干是 BatchNorm（`posnet_A_k5_m32.pt` 是 `no_bn=False, gn=False`）。
    # train 模式下 BN 用**本 batch 的统计量** ⇒ 单样本前向（rollout）与 2048 样本前向（update）
    # 走的是两套归一化 ⇒ `logp_old` 与重算的 logp 差 **2e-2**（M1 实测），`ratio@epoch0` 直接挂，
    # 整个 PPO 的 ratio 从此被污染（B6 类"rollout/update 分布不一致"）。M0 单测没抓到这条，
    # 因为 T1/T2 用的是无 BN 的 tiny backend。
    _was_training = bool(policy.training)
    policy.eval()

    state = make_facade(int(seed), what="rollout")          # ① 建局即红线
    assert_cpp_engine(state, what=f"rollout 开始前（seed={seed}）")   # ② rollout 前再确认一次

    rows: list[dict] = []
    pending: dict[int, tuple[int, int] | None] = {0: None, 1: None}   # seat → (row_idx, diff)
    hist = np.zeros(NUM_CLASSES, dtype=np.int64)
    n_illegal, n_hold, n_rounds = 0, 0, 0
    t_sum = {k: 0.0 for k in ("avail", "encode", "forward", "aux", "pos", "engine", "advance")}
    # ── 机制诊断（**只读，不改行为**；聚合在 `stats_out` 里，每 iter 汇总报）─────────────
    #  ① 用户假设：建完塔→钱不够→合法集只剩 {HOLD, 拆塔}→无差异→一半概率拆
    dia = {"n_hold_down_avail": 0, "n_chose_down_there": 0, "n_hold_build_avail": 0,
           "n_chose_build_there": 0,
           # ③ 闪电：条件概率才是"学没学会放闪电"的正确读数
           "n_light_avail": 0, "n_light_chosen": 0,
           # ④ 金币轨迹
           "n_coins_ge90": 0, "coins": [],
           # ② 动作的金币效应（退款比例）：只量 op 本身，不含回合收入
           "build_dcoin": 0.0, "n_build": 0, "down_dcoin": 0.0, "n_down": 0}
    slot_of = {int(c): i for i, c in enumerate(macro)}
    slot_hold, slot_down, slot_light = slot_of.get(HOLD_CLS), slot_of.get(DOWNGRADE_CLS), slot_of.get(17)
    slot_build = slot_of.get(BUILD_CLS)

    def settle(seat: int, d_now: int, done: bool) -> None:
        """结算该座位**上一个决策**的奖励：`r = diff(此刻) − diff(决策时)`（§5.1）。"""
        pk = pending[seat]
        if pk is None:
            return
        idx, d0 = pk
        r_env = float(int(d_now) - int(d0))
        rows[idx]["r_env"] = r_env
        rows[idx]["reward"] = r_env
        rows[idx]["r_eff"] = r_env + float(rows[idx]["lam"]) * float(rows[idx]["q_center"])
        rows[idx]["done"] = bool(done)
        pending[seat] = None

    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        assert_cpp_engine(state, what=f"round {state.round_index} 前")   # ③ 每回合前再确认
        for player in (0, 1):
            if state.terminal:
                break
            d_now = diff_view(state, player)
            settle(player, d_now, False)              # 上一个决策 → 此刻 的奖励

            t0 = time.perf_counter()
            av = available_classes(state, player, macro=macro)
            t1 = time.perf_counter()
            obs = feat.encode_observation(state, player, np.zeros(96))
            t2 = time.perf_counter()
            board = np.asarray(obs["board"], dtype=np.float32)     # **float32 原样**（见 docstring）
            stats = np.asarray(obs["stats"], dtype=np.float32)
            if stats.shape[0] != want_stats:
                raise RuntimeError(
                    f"obs stats 维度 {stats.shape[0]} ≠ 策略期望 {want_stats}"
                    f"（`AZAI_FEAT_FIREABLE` 开着？默认 0 ⇒ 42 维）")
            avail_mask = np.zeros(m_dim, dtype=bool)
            for m_id, _cls in av:
                avail_mask[int(m_id)] = True
            if not avail_mask.any():
                raise AssertionError(f"可用集为空（HOLD 恒在，不该发生）：player={player}")

            board_t = torch.from_numpy(board).to(device)
            stats_t = torch.from_numpy(stats).to(device)
            mask_t = torch.from_numpy(avail_mask).to(device).view(1, -1)
            with torch.no_grad():
                logits = policy({"board": board_t, "stats": stats_t})         # (M,)
                logp = masked_log_softmax(logits.view(1, -1), mask_t)[0]      # mask 在 softmax 之前
                m_id = int(torch.multinomial(logp.exp(), 1, generator=gen).item())
                logp_old = float(logp[m_id])
            t3 = time.perf_counter()

            q_val = 0.0
            if aux_obj is not None:              # D-M2-2：只算 q_center（λ-free），λ 在 update 时乘
                q_val = float(q_center_values(aux_obj, stats_t, mask_t[0])[m_id])
            t4 = time.perf_counter()

            cls = int(macro[m_id])
            # 位置层（只给被采到的类算一次）+ B3 守卫（不合法 ⇒ 直接抛，带 dp 快照）
            op, snap = step_decision(state, player, cls, av=av, macro=macro)
            t5 = time.perf_counter()
            if op is not None and not state.can_apply_operation(int(player), op):
                n_illegal += 1
                raise RuntimeError(f"类 {cls}（{class_semantics(cls)}）的 op 不可执行（复核失败）；"
                                   f"dp 快照 = {snap}")
            coins_before = int(state.coins[int(player)])
            state.apply_operation_list(int(player), [] if op is None else [op])
            coins_after = int(state.coins[int(player)])
            t6 = time.perf_counter()

            # ── 机制诊断（只读计数）───────────────────────────────────────────────
            avail_set = {int(c) for _m, c in av}
            if slot_hold is not None and slot_down is not None and avail_set == {HOLD_CLS, DOWNGRADE_CLS}:
                dia["n_hold_down_avail"] += 1
                if cls == DOWNGRADE_CLS:
                    dia["n_chose_down_there"] += 1
            if slot_hold is not None and slot_build is not None and avail_set == {HOLD_CLS, BUILD_CLS}:
                dia["n_hold_build_avail"] += 1
                if cls == BUILD_CLS:
                    dia["n_chose_build_there"] += 1
            if 17 in avail_set:
                dia["n_light_avail"] += 1
                if cls == 17:
                    dia["n_light_chosen"] += 1
            dia["coins"].append(coins_before)
            if coins_before >= 90:
                dia["n_coins_ge90"] += 1
            if cls == BUILD_CLS:
                dia["build_dcoin"] += coins_after - coins_before
                dia["n_build"] += 1
            elif cls == DOWNGRADE_CLS:
                dia["down_dcoin"] += coins_after - coins_before
                dia["n_down"] += 1

            rows.append({
                # ── buffer 的 10 列 ──
                "board": board, "stats": stats, "player": int(player), "seat": int(player),
                "macro_id": int(m_id), "avail_mask": avail_mask, "logp_old": logp_old,
                "reward": 0.0, "round": int(state.round_index), "game_id": int(game_id),
                # ── 诊断列 ──
                "cls": cls, "r_env": 0.0, "r_eff": 0.0, "q_center": q_val, "lam": lam_diag,
                "done": False, "truncated": False, "n_avail": len(av),
                "hp_us": int(state.bases[player].hp), "hp_opp": int(state.bases[1 - player].hp),
                "diff": int(d_now), "op": None if op is None else (int(op.op_type),
                                                                  int(op.arg0), int(op.arg1)),
                "engine": engine_tag(state),
                "t_avail": t1 - t0, "t_encode": t2 - t1, "t_forward": t3 - t2,
                "t_aux": t4 - t3, "t_pos": t5 - t4, "t_engine": t6 - t5,
            })
            pending[player] = (len(rows) - 1, d_now)
            hist[cls] += 1
            if cls == HOLD_CLS:
                n_hold += 1
            t_sum["avail"] += t1 - t0
            t_sum["encode"] += t2 - t1
            t_sum["forward"] += t3 - t2
            t_sum["aux"] += t4 - t3
            t_sum["pos"] += t5 - t4
            t_sum["engine"] += t6 - t5
        if not state.terminal:
            t0 = time.perf_counter()
            state.advance_round()
            t_sum["advance"] += time.perf_counter() - t0
            n_rounds += 1

    # 尾账：两个座位最后一个决策用**终局** diff 结算（done = 是否真的终局；max_rounds 截断 ⇒ False）
    terminal = bool(state.terminal)
    for p in (0, 1):
        settle(p, diff_view(state, p), terminal)
    if not terminal:                       # 被 max_rounds 截断 ⇒ 该座位最后一行标 truncated
        last = {0: None, 1: None}
        for i, row in enumerate(rows):
            last[int(row["seat"])] = i
        for i in last.values():
            if i is not None:
                rows[i]["truncated"] = True

    if not _ACC:                            # 不记计时列（省内存；报告时自动退化成"未知"）
        for row in rows:
            for k in ("t_avail", "t_encode", "t_forward", "t_aux", "t_pos", "t_engine"):
                row[k] = 0.0

    if stats_out is not None:
        hp_final = [int(state.bases[0].hp), int(state.bases[1].hp)]
        stats_out.update({
            "seed": int(seed), "game_id": int(game_id), "engine": engine_tag(state),
            "decisions": len(rows), "rounds": int(state.round_index), "advance_rounds": n_rounds,
            "terminal": terminal, "truncated": (not terminal),
            "hp_final": hp_final, "winner": (None if state.winner is None else int(state.winner)),
            "class_hist": hist.tolist(), "hold": int(n_hold),
            "hold_pct": (100.0 * n_hold / len(rows)) if rows else float("nan"),
            "illegal": int(n_illegal),
            "r_env_sum_seat0": float(sum(r["r_env"] for r in rows if r["seat"] == 0)),
            "r_env_sum_seat1": float(sum(r["r_env"] for r in rows if r["seat"] == 1)),
            "r_eff_sum": float(sum(r["r_eff"] for r in rows)),
            "aux_abs_sum": float(sum(abs(r["lam"] * r["q_center"]) for r in rows)),
            "q_center_abs_sum": float(sum(abs(r["q_center"]) for r in rows)),
            "r_env_abs_sum": float(sum(abs(r["r_env"]) for r in rows)),
            "wall_s": time.perf_counter() - t_game0,
            "t_sum": dict(t_sum),
            "class_hist_by_seat": [np.bincount([r["cls"] for r in rows if r["seat"] == s],
                                               minlength=NUM_CLASSES).tolist() for s in (0, 1)],
            # ── 机制诊断（4 项，见 `dia` 的注释）──
            "n_hold_down_avail": int(dia["n_hold_down_avail"]),
            "n_chose_down_there": int(dia["n_chose_down_there"]),
            "n_hold_build_avail": int(dia["n_hold_build_avail"]),
            "n_chose_build_there": int(dia["n_chose_build_there"]),
            "n_light_avail": int(dia["n_light_avail"]),
            "n_light_chosen": int(dia["n_light_chosen"]),
            "n_coins_ge90": int(dia["n_coins_ge90"]),
            "coins_p10": float(np.percentile(dia["coins"], 10)) if dia["coins"] else float("nan"),
            "coins_p50": float(np.percentile(dia["coins"], 50)) if dia["coins"] else float("nan"),
            "coins_p90": float(np.percentile(dia["coins"], 90)) if dia["coins"] else float("nan"),
            "build_dcoin_sum": float(dia["build_dcoin"]), "n_build": int(dia["n_build"]),
            "down_dcoin_sum": float(dia["down_dcoin"]), "n_down": int(dia["n_down"]),
        })
    policy.train(_was_training)        # 还原调用方设定的模式（异常路径不还原：那时已经该停了）
    return rows


# ─── 2. 行 → buffer（列式；可直接 torch.save） ──────────────────────────────
def rows_to_buffer(rows: Sequence[dict], *, n_macro: int | None = None,
                   reward_key: str = "reward", check_fields: bool = True) -> RolloutBuffer:
    """把逐决策行变成 `RolloutBuffer`：**`reward = r_env`（环境奖励，不含 aux）+ `q_center` 一列**。

    ⚠️ **D-M2-2**：aux 只在 rollout 算一次（存成 λ-free 的 `q_center`），λ 在 `update()` 里乘
    （`r_eff = r_env + λ·q_center`）⇒ **λ 扫描不用重采**；这里若存 `r_eff` 会与 update 重复计数。
    """
    rows = list(rows)
    if not rows:
        raise ValueError("空 rows")
    missing = [k for k in ROW_FIELDS if k not in rows[0]] if check_fields else []
    if missing:
        raise KeyError(f"rows 缺字段 {missing}（不是 `collect_game_policy` 产的？）")
    n_macro = int(n_macro if n_macro is not None else len(rows[0]["avail_mask"]))
    # 每列**一次性** stack（`np.stack` 一次拷贝）⇒ 比 `from_arrays` 的逐行 clone 省一半峰值内存、快数倍
    cols: dict[str, Any] = {
        "board": torch.as_tensor(np.stack([r["board"] for r in rows], axis=0)),
        "stats": torch.as_tensor(np.stack([r["stats"] for r in rows], axis=0)),
        "player": torch.as_tensor([r["player"] for r in rows], dtype=torch.int64),
        "seat": torch.as_tensor([r["seat"] for r in rows], dtype=torch.int64),
        "macro_id": torch.as_tensor([r["macro_id"] for r in rows], dtype=torch.int64),
        "avail_mask": torch.as_tensor(np.stack([r["avail_mask"] for r in rows], axis=0)),
        "logp_old": torch.as_tensor([r["logp_old"] for r in rows], dtype=torch.float32),
        "reward": torch.as_tensor([r.get(reward_key, r["r_env"]) for r in rows],
                                  dtype=torch.float64),
        "round": torch.as_tensor([r["round"] for r in rows], dtype=torch.int64),
        "game_id": torch.as_tensor([r["game_id"] for r in rows], dtype=torch.int64),
        "q_center": torch.as_tensor([r.get("q_center", 0.0) for r in rows], dtype=torch.float64),
    }
    if int(cols["avail_mask"].shape[-1]) != n_macro:
        raise ValueError(f"avail_mask 宽 {cols['avail_mask'].shape[-1]} ≠ n_macro {n_macro}")
    return RolloutBuffer.from_tensors(cols)


def buffer_fingerprint(rows: Sequence[dict]) -> dict[str, Any]:
    """轻量指纹（**不进 buffer**）：并行/串行一致性校验用（`logp` 允许 1 ulp 级差异）。"""
    import hashlib

    rows = list(rows)
    h = hashlib.sha256()
    for r in rows:
        h.update(np.asarray(r["board"], dtype=np.float32).tobytes())
        h.update(np.asarray(r["stats"], dtype=np.float32).tobytes())
        h.update(int(r["macro_id"]).to_bytes(4, "little", signed=True))
        h.update(int(r["round"]).to_bytes(4, "little", signed=True))
    return {"n": len(rows), "board_stats_hash": h.hexdigest(),
            "cls": [int(r["cls"]) for r in rows],
            "round": [int(r["round"]) for r in rows],
            "logp": [float(r["logp_old"]) for r in rows],
            "r_env": [float(r["r_env"]) for r in rows],
            "game_ids": [int(r["game_id"]) for r in rows],
            "seats": [int(r["seat"]) for r in rows]}


def save_buffer(buf: RolloutBuffer, path: str | os.PathLike) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "ppo_v3_buffer/1", "n_macro": buf.n_macro,
                "cols": buf.tensors()},          # `tensors()` 而非 `_cols`（快速构造的 buffer 只有缓存）
               str(path))
    return str(path)


def load_buffer(path: str | os.PathLike) -> RolloutBuffer:
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    return RolloutBuffer.from_tensors(blob["cols"])


# ─── 3. 并行骨架（每个 worker 自己 assert_cpp_engine） ──────────────────────
def count_python_processes() -> int:
    """数一下当前 python 进程数（仓库铁律：总进程 ≤ 16；历史 24 并发出过 DPC_WATCHDOG 蓝屏）。"""
    try:
        import psutil

        n = 0
        for p in psutil.process_iter(["name"]):
            nm = (p.info.get("name") or "").lower()
            if nm.startswith("python"):
                n += 1
        return max(1, n)
    except Exception:                                   # noqa: BLE001 —— 数不到就保守当 1
        return 1


def policy_spec(policy: Policy, *, ckpt_path: str | os.PathLike | None = None) -> dict[str, Any]:
    """从 Policy 实例反推重建它所需的规格（给 worker / ckpt 用）。

    `ckpt_path`：热启用的三网 ckpt（`Policy` 自己不存这个字段 ⇒ 显式传；不给也行，因为
    `backbone` 里已经带全了架构，worker 会用 `AntWarNetwork(**backbone)` 重建后 `strict=True`
    加载 state_dict）。

    **M2c**：多了 `arch`（`bb` | `small`）与 `n_params`。老 spec/ckpt 没有 `arch` ⇒ 默认 `bb`
    （**不会读错架构**：`small` 的 state_dict 键名完全不同，`strict=True` 会立刻报错）。

    **M9**：多了 `head_mlp`（0 = 线性头；64 = 零初始化残差 MLP 头）。老 spec 没有它 ⇒ 默认 0
    （**向后兼容**：老 ckpt 的 `policy_state` 里没有 `class_head_mlp.*` 键 ⇒ 0 才对得上）。
    """
    enc = policy.enc
    arch = str(getattr(policy, "arch", "bb"))
    head_mlp = int(getattr(policy, "head_mlp", 0) or 0)
    backbone = None
    if arch == "bb" and str(getattr(policy, "backend", "full")) == "full":
        backbone = {"num_resblocks": int(getattr(enc, "num_resblocks", 6)),
                    "num_heads": int(getattr(enc, "num_heads", 1)),
                    "latent_dim": int(getattr(enc, "LATENT_DIM", 64)),
                    "no_bn": bool(getattr(enc, "no_bn", False)),
                    "gn": bool(getattr(enc, "gn", False)),
                    "gn_groups": int(getattr(enc, "gn_groups", 8)),
                    "stats_dim": int(getattr(enc, "STATS_DIM", 42))}
    return {"arch": arch,
            "n_params": int(sum(p.numel() for p in policy.parameters())),
            "small": (dict(getattr(policy, "small_kw", None) or {}) if arch == "small" else None),
            "backend": str(getattr(policy, "backend", "full")),
            "ckpt_path": (None if ckpt_path is None else str(ckpt_path)),
            "backbone": backbone,
            "macro": [int(c) for c in policy.macro_classes],
            "head_stats": bool(getattr(policy, "head_stats", True)),
            "head_mlp": head_mlp,
            "stats_dim": policy_stats_dim(policy),
            "device": str(getattr(policy, "device", "cpu"))}


def policy_to_payload(policy: Policy, *, ckpt_path: str | os.PathLike | None = None
                      ) -> dict[str, Any]:
    """可直接 `torch.save` / 传进 `collect_games_parallel` 的载荷。"""
    return {"format": PAYLOAD_FORMAT, "spec": policy_spec(policy, ckpt_path=ckpt_path),
            "state": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}}


def build_policy(spec: dict[str, Any], state: dict[str, torch.Tensor] | None = None,
                 *, seed: int = 0) -> Policy:
    """按 spec（+ 可选 state_dict）重建策略：worker 里的策略必须与主进程**逐位相同**。"""
    import torch.nn as nn

    device = str(spec.get("device", "cpu"))
    arch = str(spec.get("arch") or "bb")          # 老 spec 没有 arch ⇒ bb（不会读错）
    small = spec.get("small") or {}
    head_mlp = int(spec.get("head_mlp", 0) or 0)  # 老 spec 没有 head_mlp ⇒ 0（向后兼容）
    pol = Policy(spec.get("macro"),
                 # `small` 从零训 ⇒ 不吃任何 ckpt 权重（类头 bias 的热启动走 ppo_v3_warm）
                 ckpt_path=(None if arch == "small" else spec.get("ckpt_path")),
                 warm_start=(False if arch == "small" else bool(spec.get("ckpt_path"))),
                 head_stats=bool(spec.get("head_stats", True)),
                 backend=str(spec.get("backend", "full")),
                 stats_dim=int(spec.get("stats_dim", 42)), device=device, seed=seed,
                 arch=arch, small_ch=small.get("ch"), small_conv=small.get("n_conv"),
                 small_dropout=small.get("dropout"), head_mlp=head_mlp)
    backbone = spec.get("backbone")
    if backbone is not None and arch == "bb" and pol.backend == "full" and spec.get("ckpt_path") is None:
        from my_ai.network import AntWarNetwork

        enc = AntWarNetwork(num_resblocks=int(backbone["num_resblocks"]),
                            num_heads=int(backbone["num_heads"]),
                            latent_dim=int(backbone["latent_dim"]),
                            no_bn=bool(backbone["no_bn"]), gn=bool(backbone["gn"]),
                            gn_groups=int(backbone["gn_groups"]),
                            stats_dim=int(backbone["stats_dim"]))
        for p in enc.parameters():
            p.requires_grad_(False)
        pol.enc, pol.hidden = enc, int(enc.LATENT_DIM)
        pol.class_head = nn.Linear(pol.hidden * (2 if pol.head_stats else 1), pol.n_macro)
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            pol.class_head.weight.normal_(0.0, 0.01, generator=g)
            pol.class_head.bias.zero_()
        if head_mlp > 0:                  # **M9**：头的残差支路也得跟着重建（键名要能对上 state）
            from my_ai.az_intent.ppo_v3_arch import make_residual_head

            pol.class_head_mlp = make_residual_head(pol.class_head.in_features,
                                                    pol.n_macro, head_mlp)
        pol.to(torch.device(device))
    if state is not None:
        pol.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
    pol.to(torch.device(device))
    pol.device = torch.device(device)      # 属性必须跟着参数走（否则 `_policy_device` 会把输入送错设备）
    pol.eval()
    return pol


def load_payload(policy_state_dict_or_path: Any, *, spec: dict | None = None,
                 seed: int = 0) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    """接受：`Policy` / 载荷 dict / 载荷路径 / 三网 ckpt 路径 / 裸 state_dict（需给 `spec`）。"""
    if isinstance(policy_state_dict_or_path, Policy):
        return policy_spec(policy_state_dict_or_path), policy_state_dict_or_path.state_dict()
    if isinstance(policy_state_dict_or_path, dict):
        if policy_state_dict_or_path.get("format") == PAYLOAD_FORMAT:
            return policy_state_dict_or_path["spec"], policy_state_dict_or_path["state"]
        if spec is not None:                      # 裸 state_dict
            return dict(spec), policy_state_dict_or_path
        raise TypeError("传裸 state_dict 时必须同时给 spec=（用 policy_spec(policy) 生成），"
                        "或直接传 policy_to_payload(policy)")
    path = Path(str(policy_state_dict_or_path))
    if not path.exists():
        raise FileNotFoundError(f"找不到策略载荷/ckpt：{path}")
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and blob.get("format") == PAYLOAD_FORMAT:
        return blob["spec"], blob["state"]
    if isinstance(blob, dict) and "class_state" in blob:       # 三网部署 ckpt ⇒ 热启 + 新头
        pol = Policy(ckpt_path=path, warm_start=True, seed=seed)
        return policy_spec(pol, ckpt_path=path), pol.state_dict()
    raise TypeError(f"{path} 既不是 ppo_v3 载荷，也不是带 class_state 的三网 ckpt")


# ─── 4. 并行采集 ───────────────────────────────────────────────────────────
_W: dict[str, Any] = {}


def _worker_init(spec: dict, state: dict, aux_lam: float | None, device: str,
                 out_dir: str | None, acc: bool) -> None:
    """worker 初始化：**单线程** + **自己 assert_cpp_engine**（用真实建局验证，失败即 raise）。"""
    global _ACC
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    _ACC = bool(acc)
    pol = build_policy(spec, state, seed=0)
    pol.to(torch.device(device) if device else torch.device("cpu"))
    pol.device = torch.device(device) if device else torch.device("cpu")
    pol.eval()                                    # rollout 永远 eval（BN，P1）
    state_try = make_facade(0, what="worker 引擎自检")      # ← 每个 worker 自己过红线
    del state_try
    _W.update({"policy": pol, "aux_lam": aux_lam, "out_dir": out_dir})
    if os.environ.get("AZAI_PPO_V3_COLLECT_VERBOSE", "1").strip() not in ("0", "off", "false"):
        print(f"[collect][worker {os.getpid()}] init {time.perf_counter() - t0:.1f}s"
              f"（torch import + 策略 + facade 自检）", file=sys.stderr, flush=True)


def _collect_chunk(job: tuple[dict | None, list[int], list[int], int]) -> dict[str, Any]:
    """worker 的一**批**局：`(state_dict|None, seeds, game_ids, max_rounds)`。

    先把 `state_dict` 装进本 worker 的策略（每次 iteration 换权重就靠这一步），再连打几局
    ⇒ **常驻池**（D-M2-3）里 spawn/import 只付一次，每 iter 只付一次 state_dict 的 pickle（~2 MB）。
    """
    state, seeds, game_ids, max_rounds = job
    pol = _W["policy"]
    if state is not None:
        pol.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
        pol.eval()                                # BN：必须 eval（P1）
    aux = resolve_aux(_AUTO, lam=_W["aux_lam"])
    feat = default_feat()
    rows: list[dict] = []
    stats: list[dict] = []
    for seed, gid in zip(seeds, game_ids):
        st: dict[str, Any] = {}
        rows.extend(collect_game_policy(pol, int(seed), max_rounds=int(max_rounds),
                                       game_id=int(gid), feat=feat, aux=aux, stats_out=st))
        stats.append(st)
    out: dict[str, Any] = {"seeds": list(seeds), "stats": stats}
    out_dir = _W.get("out_dir")
    if out_dir:                                   # 大 batch：落到磁盘，只回传路径（省 IPC 内存）
        path = Path(out_dir) / f"rows_chunk{os.getpid()}_{int(seeds[0]):06d}.pt"
        torch.save(rows, str(path))
        out["path"] = str(path)
    else:
        out["rows"] = rows
    return out


def _collect_one(job: tuple[int, int, int]) -> dict[str, Any]:
    """worker 的一局（M1 的旧接口，保留给 `collect_games_parallel` 的单局模式）。"""
    seed, game_id, max_rounds = job
    res = _collect_chunk((None, [int(seed)], [int(game_id)], int(max_rounds)))
    return {"seed": int(seed), "game_id": int(game_id), "stats": res["stats"][0],
            **({"path": res["path"]} if "path" in res else {"rows": res["rows"]})}


class ResidentPool:
    """**常驻 worker 池**（D-M2-3）：spawn/import 冷启动（实测 ~18 s）只付一次。

    ```python
    pool = ResidentPool(spec, state0, workers=8)          # 只建一次
    rows, stats = pool.collect(policy.state_dict(), seeds) # 每次 iteration：只送权重
    pool.close()                                          # with 语法也行
    ```

    为什么值得：M1 实测 8 局 + 8 workers **比串行还慢**（0.6×），32 局才 2.5× —— 全部亏损来自冷启动。
    """

    def __init__(self, spec: dict, state: dict, *, workers: int = MAX_WORKERS,
                 aux_lam: float | None = None, device: str = "cpu", out_dir: str | None = None,
                 n_processes_budget: int | None = None, verbose: bool = True):
        existing = count_python_processes()
        budget = (max(0, PROC_LIMIT - max(1, existing))
                  if n_processes_budget is None else int(n_processes_budget))
        self.workers = max(1, min(int(workers), MAX_WORKERS, budget))
        self.spec, self.aux_lam, self.device, self.out_dir = spec, aux_lam, device, out_dir
        self.verbose = bool(verbose)
        self._pool = None
        self._ctx = mp.get_context("spawn")       # Windows 默认 spawn；显式写出来更清楚
        t0 = time.perf_counter()
        if self.workers > 1:
            self._pool = self._ctx.Pool(
                self.workers, initializer=_worker_init,
                initargs=(spec, state, aux_lam, device, out_dir, _ACC))
        else:
            _worker_init(spec, state, aux_lam, device, out_dir, _ACC)
        self.spawn_s = time.perf_counter() - t0
        if self.verbose:
            print(f"[collect] ResidentPool: workers={self.workers}（python 进程 {existing} 个，"
                  f"预算 {budget}）建池 {self.spawn_s:.1f}s", flush=True)

    def collect(self, state: dict, seeds: Iterable[int], *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                game_id0: int = 0, rows_out: list | None = None,
                ) -> tuple[list[dict], list[dict], dict[str, float]]:
        """`policy.state_dict()` + seeds ⇒ `(rows, 每局汇总, 耗时分解)`。"""
        seeds = [int(s) for s in seeds]
        if not seeds:
            raise ValueError("seeds 为空")
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        n_chunk = max(1, min(self.workers, len(seeds)))
        pairs = [(int(s), int(game_id0) + i) for i, s in enumerate(seeds)]
        chunks = [pairs[i::n_chunk] for i in range(n_chunk)]      # 交错切分（局长差异小，够均衡）
        jobs = [(state, [p[0] for p in ch], [p[1] for p in ch], int(max_rounds)) for ch in chunks]
        t0 = time.perf_counter()
        if self._pool is not None:
            results = self._pool.map(_collect_chunk, jobs)
        else:
            results = [_collect_chunk(j) for j in jobs]
        t_pool = time.perf_counter() - t0
        rows: list[dict] = []
        stats: list[dict] = []
        for res in results:
            if res.get("path"):
                rows.extend(torch.load(res["path"], map_location="cpu", weights_only=False))
            else:
                rows.extend(res["rows"])
            stats.extend(res["stats"])
            res.pop("rows", None)
        stats.sort(key=lambda s: int(s["game_id"]))               # 交错了 ⇒ 按 game_id 复位
        t_assemble = time.perf_counter() - t0 - t_pool
        if rows_out is not None:
            rows_out.extend(rows)
        # `busy_s` = 各 worker 里**真正跑游戏**的墙钟之和（÷workers 就是"理想并行时间"）
        # ⇒ 与 `pool_s` 的差 = spawn/IPC/调度开销，用来判断"慢在算还是在搬数据"
        busy = float(sum(float(s.get("wall_s", 0.0)) for s in stats))
        timing = {"pool_s": t_pool, "assemble_s": t_assemble,
                  "total_s": t_pool + t_assemble, "workers": self.workers,
                  "busy_s": busy, "busy_per_worker_s": busy / max(self.workers, 1),
                  "ipc_overhead_s": max(0.0, t_pool - busy / max(self.workers, 1))}
        if self.verbose:
            print(f"[collect] {len(seeds)} 局 / {len(rows)} 决策 / wall "
                  f"{timing['total_s']:.1f}s（{len(rows) / max(timing['total_s'], 1e-9):.0f} 决策/秒，"
                  f"{self.workers} workers；pool {t_pool:.1f}s + 组装 {t_assemble:.1f}s）", flush=True)
        return rows, stats, timing

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> "ResidentPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def collect_games_parallel(policy_state_dict_or_path: Any, seeds: Iterable[int],
                           workers: int = MAX_WORKERS, *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                           spec: dict | None = None, aux_lam: float | None = None,
                           device: str = "cpu", out_dir: str | None = None,
                           rows_out: list | None = None,
                           verbose: bool = True) -> tuple[RolloutBuffer, list[dict]]:
    """**一次性**并行自对弈 ⇒ `(buffer, 每局汇总)`（内部就是 `ResidentPool` 建一个池再拆）。

    训练主循环（`ppo_v3_train.py`）请直接用 `ResidentPool`，别每 iter 重建（D-M2-3）。
    * 每个 worker：`torch.set_num_threads(1)` + `assert_cpp_engine`（真建局自检）；
    * `workers` 自动夹到 `≤ min(MAX_WORKERS, 16−已用进程)`；
    * 返回的 `buffer.reward` 是 **`r_env`**，aux 走 `q_center` 列留给 `update()` 乘 λ。
    """
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("seeds 为空")
    spec_d, state_d = load_payload(policy_state_dict_or_path, spec=spec, seed=0)
    pool = ResidentPool(spec_d, state_d, workers=workers, aux_lam=aux_lam, device=device,
                        out_dir=out_dir, verbose=verbose)
    try:
        rows, stats, _timing = pool.collect(state_d, seeds, max_rounds=max_rounds,
                                           rows_out=rows_out)
    finally:
        pool.close()
    return rows_to_buffer(rows, n_macro=len(spec_d["macro"]), check_fields=False), stats


# ─── 5. CLI（最小自检：采 1 局并打印读数） ─────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="PPO v3 · M1 rollout 采集器（C++ facade + 规则位置）")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "checkpoints" / "posnet_A_k5_m32.pt"))
    ap.add_argument("--pos", default="", help="AZAI_PPO_V3_POS_SOURCE（s1hp|catalog）")
    ap.add_argument("--save", default="", help="把 buffer torch.save 到这里")
    ap.add_argument("--out-dir", default="")
    args, _rest = ap.parse_known_args(argv)
    torch.set_num_threads(1)
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                            # noqa: BLE001
            pass
    if args.pos:
        os.environ["AZAI_PPO_V3_POS_SOURCE"] = str(args.pos)
    pol = Policy(ckpt_path=args.ckpt, warm_start=True, seed=0)
    buf, stats = collect_games_parallel(pol, [args.seed + i for i in range(int(args.games))],
                                        int(args.workers), max_rounds=int(args.max_rounds),
                                        out_dir=(args.out_dir or None))
    print(f"[collect] buffer n = {len(buf)}；字段 = {list(RolloutBuffer.COLUMNS)}", flush=True)
    for st in stats:
        hist = {i: int(v) for i, v in enumerate(st["class_hist"]) if v}
        print(f"[collect] seed={st['seed']} 决策 {st['decisions']} / 回合 {st['rounds']} / "
              f"arena {'terminal' if st['terminal'] else 'TRUNCATED'} / hp {st['hp_final']} / "
              f"HOLD {st['hold_pct']:.1f}% / 非法 {st['illegal']} / engine {st['engine']} / "
              f"{st['wall_s']:.1f}s", flush=True)
        print(f"[collect]   class_hist = {hist}", flush=True)
    if args.save:
        print(f"[collect] buffer → {save_buffer(buf, args.save)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
