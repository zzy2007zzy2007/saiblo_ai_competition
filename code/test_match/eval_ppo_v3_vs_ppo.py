"""PPO v3 · **M10 —— 零和 PPO-vs-PPO 评测器**（进程内、C++ facade、每 seed 两座位对称）。

## 为什么需要它（M9 遗留的判据缺口）

M4/M5/M6 的臂间比较一直是"**各打 rule_v4 再配对**"：两条臂打**同一个对手**、用**同一批
`(seed, seat)`** ⇒ 只能比"谁更会打 rv4"，**不是零和**，胜负也不是互为镜像。两个后果：

1. **分辨率低**：`a 赢 rv4 而 b 输 rv4` 与 `a 输 rv4 而 b 赢 rv4` 的局，在"共打 rv4"口径下
   只体现为两条独立的胜率，配对差里混着"rv4 的随机性"和"两局不同的局面轨迹"；
2. **方向可能反**：若一条臂专门学会了"打 rv4 的弱点"，另一条学会了"更强的通用下法"，
   共打 rv4 会给前者高分 —— 这与"谁更强"不是同一个问题。

**零和 head-to-head 是唯一无混杂的口径**：A 与 B 直接对打、每 seed 交换座位 ⇒
`a_wins + b_wins + draws = 总局数`，胜率差与 Δhp 都有直接含义（`dhp = hp(A) − hp(B)`，正 = A 强）。

## 口径（与训练严格同口径）

| 项 | 口径 |
|---|---|
| 引擎 | `GameStateFacade`（C++）；**建局即过 `assert_cpp_engine`**，每回合前再确认，且**两侧各自首次决策前各确认一次** |
| 双方 | **纯策略，不许搜索**：`available_classes` → `encode_observation` → 前向 → **mask 后采样** → `step_decision`（= 训练时的分布，规则位置 + B3 守卫） |
| 座位 | **paired**：每个 seed 打两局，A 分别坐座位 0 / 1（B 坐对面）⇒ 消座位/先手偏差 |
| 策略形状 | **两侧各自从自己的 ckpt spec 读** `arch / small / head_mlp / macro / stats_dim / gamma`（不假设相同；M9 之后 A、B 可以是 `head_mlp=0` 与 `64`） |
| 判据 | `a_winrate` + Wilson 95%CI、`Δhp(A−B)` 的配对均值 ± se、**配对胜场分布**（A 两局全胜 / 一胜一负 / B 两局全胜） |
| 非法 | 每个 op 复核 `can_apply`（**必须 0**；非 0 ⇒ 退出码 3，读数不可用） |

⚠️ `--policy-mode argmax` 会塌成恒 HOLD（实测 iter5 的 ckpt 170/170 全 HOLD）⇒ **默认 `sample`**。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 对称性自检：A = B = 同一 ckpt ⇒ a_winrate 必须 ≈ 50%（偏离 ⇒ 座位/先手有 bug，别往下用）
$P code/test_match/eval_ppo_v3_vs_ppo.py \
   --ckpt-a training_history/ppo_v3_m5_long/iter0200.pt \
   --ckpt-b training_history/ppo_v3_m5_long/iter0200.pt \
   --games 8 --workers 4 --json match_results/m10_symmetry.json
# ② 分辨强弱：A=iter0050 vs B=iter0200（已知对 rv4 是 54.7% vs 84.4%）⇒ A 应明显更差
$P code/test_match/eval_ppo_v3_vs_ppo.py \
   --ckpt-a training_history/ppo_v3_m5_long/iter0050.pt \
   --ckpt-b training_history/ppo_v3_m5_long/iter0200.pt \
   --games 8 --workers 4 --pos-source s1hp --json match_results/m10_50_vs_200.json
```

⚠️ **成本**：`--pos-source catalog` 时每决策 ~1-2 ms；`s1hp` 时建塔 ~107 ms / 闪电 ~67 ms
⇒ 一局 40-90 s。`--workers` 建议 ≤4（机器上可能还有训练在跑；每局一个进程）。

⚠️ s1hp 有引擎护栏 `AZAI_PPO_V3_POS_MAX_MS`（默认 500 ms）：机器满载时会被拖到 >500 ms 而 raise
⇒ 用 `AZAI_PPO_V3_POS_MAX_MS=1500` 放行（M6 文档已记过同一现象）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine", _REPO_ROOT / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import masked_log_softmax                        # noqa: E402
from my_ai.az_intent.ppo_v3_collect import (                                # noqa: E402
    default_feat, make_facade, policy_stats_dim)
from my_ai.az_intent.ppo_v3_pos import (                                    # noqa: E402
    HOLD_CLS, POS_SOURCE_ENV, assert_cpp_engine, available_classes, class_semantics,
    engine_tag, reset_tower_ages, set_pos_source_override, set_random_game_seed,
    step_decision)

SIDES = ("a", "b")
#: 每进程的全局（worker 里由 `_worker_init` 填）——spawn 语义下**每个 worker 一份**
_W: dict[str, Any] = {}

# ─── **op 流水（opt-in，默认关）**：`--trace-ops <dir>` ⇒ 逐决策一行 op tuple ─────
# 动机（2026-11-23，`docs/e11_goal_bias_20261123.md` §X）：E11 训练侧有 `QUICK→SNIPER` 85 次，
# 但**部署侧从来没落过 op 流水** ⇒「对局里到底有没有升 SNIPER」无法回答（类号直方图不够：
# `UPGRADE_TOWER` 的目标是 **TowerType 数值**（23=SNIPER），不是类号）。
# 为什么加在这里而不是改用 `match_via_sdk.py --trace-ops`：本文件与已有镜像 json（actor/s1hp/
# paired）**逐位同口径**；SDK 桥那条路的采样 RNG 是 `sha256(seed|player|dec_n)`，复现不了同一批局。
# 默认空 ⇒ `play_one` 不 open 任何文件 ⇒ 逐位/零额外 IO 不变。
TRACE_OPS_ENV = "M10_TRACE_OPS_DIR"
TRACE_CKPT_A_ENV = "M10_TRACE_CKPT_A"
TRACE_CKPT_B_ENV = "M10_TRACE_CKPT_B"


def _trace_ops_open(seed: int, seat_a: int) -> Any:
    """按 `TRACE_OPS_ENV` 开一局的 op 流水文件；未设置 ⇒ `None`（什么都不做）。"""
    tdir = os.environ.get(TRACE_OPS_ENV, "").strip()
    if not tdir:
        return None
    out = Path(tdir)
    if not out.is_absolute():
        out = _REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / f"seed{int(seed):07d}_seata{int(seat_a)}.log", "w", encoding="utf-8")
    # 头行只用 ASCII ⇒ 不踩 `match_results/ladder_logs/M48_*` 那种「中文双重编码」坑
    fh.write(f"[trace] ckpt_a={os.environ.get(TRACE_CKPT_A_ENV, '')} "
             f"ckpt_b={os.environ.get(TRACE_CKPT_B_ENV, '')} "
             f"seed={int(seed)} seat_a={int(seat_a)} "
             f"rng_mode={os.environ.get('AZAI_RNG_MODE', 'seat')} "
             f"pos_a={(_W.get('pos') or {}).get('a', '')} "
             f"pos_b={(_W.get('pos') or {}).get('b', '')} "
             f"policy_mode_a={(os.environ.get('M10_POLICY_MODE_A') or '')} "
             f"policy_mode_b={(os.environ.get('M10_POLICY_MODE_B') or '')}\n")
    fh.flush()
    return fh


# ─── 1. 一方的**一个决策**（纯策略，无搜索） ────────────────────────────────
def actor_decision(side: str, state: Any, player: int, *, gen: torch.Generator,
                   ) -> tuple[list, int]:
    """`side` 在 `player` 座位的一个决策 ⇒ `(ops, cls)`；`ops=[]` 即 HOLD。

    **与训练同一条前向**：`available_classes` → `encode_observation` → 策略 → `masked_log_softmax`
    → 采样 → `step_decision`（规则位置 + B3 守卫）。**没有** MCTS / 没有候选重排。

    **M26**：A、B 可以在同一进程里用**不同**的位置层（`--pos-a` / `--pos-b`）⇒ 每次决策前
    把本侧的位置来源装进 `ppo_v3_pos` 的**进程内覆盖**（`set_pos_source_override`）。
    两臂默认都等于 `--pos-source` ⇒ 与 M26 之前逐位相同。
    """
    pol = _W["pol"][side]
    macro = _W["macro"][side]
    feat = _W["feat"]
    t_av = time.perf_counter()
    av = available_classes(state, player, macro=macro)
    t_enc = time.perf_counter()
    obs = feat.encode_observation(state, player, np.zeros(96))
    board = np.asarray(obs["board"], dtype=np.float32)
    stats = np.asarray(obs["stats"], dtype=np.float32)
    policy_obs = {"board": torch.from_numpy(board).unsqueeze(0),
                  "stats": torch.from_numpy(stats).unsqueeze(0)}
    if str(getattr(pol, "arch", "bb")) == "hybrid":
        from my_ai.az_intent.ppo_hybrid_observation import encode_entities

        entities = np.asarray(encode_entities(state, player), dtype=np.float32)
        policy_obs["entities"] = torch.from_numpy(entities).unsqueeze(0)
    want = _W["stats_dim"][side]
    if stats.shape[0] != want:
        raise RuntimeError(f"side {side}: obs stats 维度 {stats.shape[0]} ≠ 策略期望 {want}"
                           f"（`AZAI_FEAT_FIREABLE` 开着？默认 0 ⇒ 42 维）")
    mask = np.zeros(len(macro), dtype=bool)
    for m_id, _cls in av:
        mask[int(m_id)] = True
    if not mask.any():
        raise AssertionError(f"side {side}: 可用集为空（HOLD 恒在，不该发生）player={player}")
    with torch.no_grad():
        logits = pol(policy_obs)
        # **M36 hold-bias**：softmax 前给 HOLD(类 23) 的 logit 加常数 `--hold-bias-*`（默认 0.0）
        #   ⇒ 逐位不变；>0 让网络更倾向"少动"（对应 BASE 78% HOLD 的行为形态）
        _hbmap = _W.get("hold_bias") or {}
        _hb = float((_hbmap.get(side, 0.0) if isinstance(_hbmap, dict) else 0.0) or 0.0)
        if _hb != 0.0:
            _hm = [i for i, cl in enumerate(macro) if int(cl) == int(HOLD_CLS)]
            if _hm:
                logits = logits.clone()
                logits.view(-1)[_hm[0]] += _hb
        logp = masked_log_softmax(logits.view(1, -1),
                                  torch.from_numpy(mask).view(1, -1))[0]
    mode = _W["mode"][side]
    if mode == "sample":                                  # 与训练同分布（推荐）
        m_id = int(torch.multinomial(logp.exp(), 1, generator=gen).item())
    elif mode == "argmax-no-hold":                         # 对照臂：HOLD 只在它唯一合法时才选
        lp = logp.clone()
        if len(av) > 1:
            for i, c in enumerate(macro):
                if int(c) == HOLD_CLS:
                    lp[i] = float("-inf")
        m_id = int(torch.argmax(lp).item())
    else:                                                  # argmax（会塌成恒 HOLD，只留作对照）
        m_id = int(torch.argmax(logp).item())
    cls = int(macro[m_id])
    # M26/M27：按臂装位置层（五路：整体 / 建塔 / 闪电 / 拆塔 / 升级）
    cfg = _W["pos_cfg"][side]
    set_pos_source_override(cfg["pos"], cfg["light"], cfg["build"],
                            cfg["downgrade"], cfg["upgrade"], cfg["cat_tie"],
                            cfg["ban_down_build"], cfg["posnet_ckpt"] or None)
    eval_batch = _W.get("adaptive_eval_batch")
    if eval_batch is not None:
        os.environ["AZAI_PPO_V3_ADAPTIVE_EVAL_BATCH"] = str(eval_batch[side])
    op, _snap = step_decision(state, player, cls, av=av, macro=macro)
    _W["t"][side]["avail"] += t_enc - t_av
    _W["t"][side]["encode"] += time.perf_counter() - t_enc
    _W["t"][side]["n"] += 1
    return ([] if op is None else [op]), cls


# ─── 2. 一局：A vs B（`seat_a` 指定 A 坐哪一侧；另一侧给 B） ────────────────
def play_one(job: tuple[int, int, int]) -> dict[str, Any]:
    """`(seed, seat_a, max_rounds)` ⇒ 一局结果（在 worker 里跑）。"""
    seed, seat_a, max_rounds = int(job[0]), int(job[1]), int(job[2])
    _actor_rng = str(_W.get("rng_mode", "seat")) == "actor"
    if _actor_rng:
        # **精确镜像**：随机流按 **座位(player)** 播种、与"哪个臂坐哪"无关
        #   ⇒ 交换座位后，p0 永远是同一条流、p1 永远是另一条流
        #   ⇒ 两局互为镜像（A=B 时应当逐个 seed 的 Δhp 互为相反数、总账 16-16）。
        #   ⚠️ 第一版按**臂**（A/B）播种是错的轴：那样"同一个臂"两局用同一条流 ⇒ 角色没换。
        gen = {0: torch.Generator().manual_seed(seed * 1000 + 0),
               1: torch.Generator().manual_seed(seed * 1000 + 1)}
    else:                                      # 默认 = 现状（逐位不变）：种子含 seat_a
        gen = {s: torch.Generator().manual_seed(seed * 1000 + seat_a * 10 + i)
               for i, s in enumerate(SIDES)}   # 每一局每个 side 一条独立可复现的随机流
    set_random_game_seed(seed)                     # M26：`random` 位置层按键 = (种子基, 本局 seed, …)
    reset_tower_ages()                             # M29：塔龄表按局清零（R=0 时无副作用）
    _W["t"] = {s: {"avail": 0.0, "encode": 0.0, "n": 0} for s in SIDES}
    _tr_fh = _trace_ops_open(seed, seat_a)         # op 流水（未设 `M10_TRACE_OPS_DIR` ⇒ None）
    state = make_facade(seed, what=f"m10 seed={seed} seat_a={seat_a}")   # ① 建局即红线
    hist = {s: {} for s in SIDES}
    decided = {s: False for s in SIDES}
    dec_ms: list[float] = []
    dec_ms_by_side = {s: 0.0 for s in SIDES}
    n_illegal = 0
    t0 = time.perf_counter()
    for _r in range(max_rounds):
        if state.terminal:
            break
        assert_cpp_engine(state, what=f"m10 round {state.round_index} 前")   # ② 每回合前
        for player in (0, 1):
            if state.terminal:
                break
            side = "a" if player == seat_a else "b"
            if not decided[side]:              # ③ **两侧各自首次决策前**各确认一次引擎
                assert_cpp_engine(state, what=f"m10 side={side} 首次决策前")
                decided[side] = True
            t_d = time.perf_counter()
            ops, cls = actor_decision(
                side, state, player, gen=(gen[int(player)] if _actor_rng else gen[side]))
            elapsed_ms = (time.perf_counter() - t_d) * 1000.0
            dec_ms.append(elapsed_ms)
            dec_ms_by_side[side] += elapsed_ms
            hist[side][cls] = hist[side].get(cls, 0) + 1
            if _tr_fh is not None:
                # `ops=[]` = HOLD（保留：分母要用）。t/a0/a1 = (OperationType, arg0, arg1)；
                # **UPGRADE_TOWER(12) 的 a1 = 目标 TowerType 数值**（23=SNIPER），不是类号。
                _tr_fh.write(
                    f"[round {int(state.round_index)}] p{int(player)} side={side} "
                    f"cls={int(cls)} ops=["
                    + ", ".join(f"({int(o.op_type)},{int(o.arg0)},{int(o.arg1)})" for o in ops)
                    + "]\n")
            good = []
            for op in ops:                     # 复核：非法 op 不喂给引擎，只记账（必须 0）
                if state.can_apply_operation(int(player), op):
                    good.append(op)
                else:
                    n_illegal += 1
            state.apply_operation_list(int(player), good)
        if not state.terminal:
            state.advance_round()
    hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
    b_seat = 1 - seat_a
    w = state.winner
    winner = None if w is None else ("a" if int(w) == seat_a else "b")
    if _tr_fh is not None:
        # 终局行：hp 按**座位**给（`hp=`）+ 按**臂**给（`a_hp=`/`b_hp=`）⇒ 统计脚本两种口径都能读
        _tr_fh.write(f"RESULT seed={int(seed)} seat_a={int(seat_a)} seat_b={int(b_seat)} "
                     f"winner={winner} a_hp={hp[seat_a]} b_hp={hp[b_seat]} "
                     f"hp={hp[0]},{hp[1]} rounds={int(state.round_index)} "
                     f"terminal={bool(state.terminal)} decisions={len(dec_ms)} "
                     f"illegal={int(n_illegal)}\n")
        _tr_fh.close()
        _tr_fh = None
    return {"seed": seed, "seat_a": seat_a, "seat_b": b_seat,
            "hp": hp, "a_hp": hp[seat_a], "b_hp": hp[b_seat], "winner": winner,
            "terminal": bool(state.terminal), "rounds": int(state.round_index),
            "decisions": len(dec_ms), "dec_ms": dec_ms, "illegal": n_illegal,
            "dec_ms_by_side": dec_ms_by_side,
            "engine": engine_tag(state), "wall_s": time.perf_counter() - t0,
            "hist_a": {str(k): int(v) for k, v in hist["a"].items()},
            "hist_b": {str(k): int(v) for k, v in hist["b"].items()},
            "t_avail_s": _W["t"]["a"]["avail"] + _W["t"]["b"]["avail"],
            "t_encode_s": _W["t"]["a"]["encode"] + _W["t"]["b"]["encode"]}


# ─── 3. worker 初始化：**两侧各建各自的策略**（arch/head_mlp/macro 都可能不同） ──
def _worker_init(spec_a: dict, state_a: dict, spec_b: dict, state_b: dict,
                 modes: tuple[str, str], poss: tuple[str, str],
                 pos_lights: tuple[str, str], pos_builds: tuple[str, str],
                 pos_downs: tuple[str, str] = ("catalog", "catalog"),
                 pos_ups: tuple[str, str] = ("catalog", "catalog"),
                 pos_ties: tuple[str, str] = ("first", "first"),
                 pos_bans: tuple[int, int] = (0, 0),
                 pos_nets: tuple[str, str] = ("", ""),
                 hbs: tuple[float, float] = (0.0, 0.0)) -> None:
    """`poss`/`pos_lights`/`pos_builds`/`pos_downs`/`pos_ups` = (A 侧, B 侧) 的五路位置来源。"""
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3_collect import build_policy

    pol, macro, sd, mode = {}, {}, {}, {}
    for side, spec, state in (("a", spec_a, state_a), ("b", spec_b, state_b)):
        p = build_policy({**spec, "device": "cpu"}, state, seed=0)
        p.eval()
        p.device = torch.device("cpu")
        pol[side], macro[side], sd[side], mode[side] = (
            p, tuple(int(c) for c in spec["macro"]), int(policy_stats_dim(p)),
            str(modes[0] if side == "a" else modes[1]))
    _W.update({"rng_mode": str(os.environ.get("AZAI_RNG_MODE", "seat")),
               "adaptive_eval_batch": (
                   {"a": int(os.environ["M10_ADAPTIVE_EVAL_BATCH_A"]),
                    "b": int(os.environ["M10_ADAPTIVE_EVAL_BATCH_B"])}
                   if os.environ.get("M10_ADAPTIVE_EVAL_BATCH_A") else None),
               "hold_bias": {"a": float(hbs[0]) if hbs else 0.0,
                             "b": float(hbs[1]) if hbs else 0.0},
               "pol": pol, "macro": macro, "stats_dim": sd, "mode": mode,
               "pos": {"a": str(poss[0]), "b": str(poss[1])},
               "pos_light": {"a": str(pos_lights[0]), "b": str(pos_lights[1])},
               "pos_cfg": {
                   s: {"pos": str(poss[i]), "light": str(pos_lights[i]),
                       "hold_bias": float(hbs[i]),
                       "hold_bias_all": (float(hbs[0]), float(hbs[1])),
                       "posnet_ckpt": (str(pos_nets[i]) if pos_nets else ""),
                       "build": str(pos_builds[i]), "downgrade": str(pos_downs[i]),
                       "upgrade": str(pos_ups[i]),
                       "cat_tie": str(pos_ties[i] if pos_ties else "first"),
                       "ban_down_build": str(pos_bans[i] if pos_bans else 0)}
                   for i, s in enumerate(SIDES)},
               "feat": default_feat(), "t": {s: {"avail": 0.0, "encode": 0.0, "n": 0}
                                             for s in SIDES}})


# ─── 4. 统计 ────────────────────────────────────────────────────────────────
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95%CI（小样本/极端比例下仍正常；见 `eval_ppo_v3_vs_rv4.wilson`）。"""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def pair_summary(res: list[dict]) -> dict[str, Any]:
    """按 seed 的**配对胜场分布**：A 两局全胜 / 一胜一负 / B 两局全胜（含"未决"= 有截断局）。

    零和口径下这才是"谁更强"的直接读数（比逐局胜率多一层配对信息：A 若只在先手赢，
    逐局 50% 但配对全是 1-1 ⇒ 交互效应；A 若两边都赢 ⇒ 配对全 2-0 ⇒ 真强）。
    ⚠️ 截断局（`winner=None`）不算任何一方赢 ⇒ 该 seed 记 `undecided`，**不要**当成 B 全胜。
    """
    by_seed: dict[int, list[str | None]] = {}
    for r in res:
        by_seed.setdefault(int(r["seed"]), []).append(r["winner"])
    sw = sp = bw = und = 0
    for _seed, ws in by_seed.items():
        n_a = sum(1 for w in ws if w == "a")
        n_b = sum(1 for w in ws if w == "b")
        if n_a == len(ws):
            sw += 1
        elif n_b == len(ws):
            bw += 1
        elif n_a == 1 and n_b == 1:
            sp += 1
        else:                                   # 含截断局 ⇒ 未决
            und += 1
    return {"a_sweeps": sw, "splits": sp, "b_sweeps": bw, "undecided": und,
            "n_seeds": len(by_seed)}


def _hist_line(hist: dict[str, int], n: int) -> str:
    tot = max(sum(hist.values()), 1)
    top = sorted(((int(k), int(v)) for k, v in hist.items()), key=lambda kv: -kv[1])[:6]
    return (f"n={n}；" + " ".join(f"{k}:{class_semantics(k)}={100.0 * v / tot:.1f}%"
                                  for k, v in top)) if n else "n=0"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PPO v3 **零和 head-to-head**（进程内、C++ facade、每 seed 两座位对称）")
    ap.add_argument("--ckpt-a", required=True, help="A 臂（被测试/挑战臂）的 ppo_v3_ckpt")
    ap.add_argument("--ckpt-b", required=True, help="B 臂（现役/对照臂）的 ppo_v3_ckpt")
    ap.add_argument("--games", type=int, default=8,
                    help="**seed 个数**（每 seed 打两局、A 换座位 ⇒ 2×games 局）")
    ap.add_argument("--seed0", type=int, default=7000000)
    ap.add_argument("--workers", type=int, default=4, help="并行局数（每局 1 进程；机器满载时 ≤4）")
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--pos-source", default="catalog", choices=("catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="位置来源：catalog = 官方启发式（快，与训练同口径）；"
                         "s1hp = 决策时现算 Δhp（建塔 ~107 ms / 闪电 ~67 ms，**正式配对建议用它**）；"
                         "random = 合法候选里均匀采样（M26 真零假设臂）")
    ap.add_argument("--pos-a", default="", choices=("", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**A 臂**的位置来源（空 = 跟随 `--pos-source` ⇒ 与 M26 之前逐位相同）")
    ap.add_argument("--pos-b", default="", choices=("", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**B 臂**的位置来源（空 = 跟随 `--pos-source`）")
    ap.add_argument("--pos-light-a", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**A 臂**的闪电（类 17）位置来源；空/follow = 跟随 `--pos-a`")
    ap.add_argument("--pos-light-b", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**B 臂**的闪电（类 17）位置来源；空/follow = 跟随 `--pos-b`")
    ap.add_argument("--pos-build-a", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**A 臂**的建塔（类 0）位置来源；空/follow = 跟随 `--pos-a`"
                         "（归因用：整臂 random 会把'建塔格'与'拆/升哪座塔'混在一起）")
    ap.add_argument("--pos-build-b", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**B 臂**的建塔（类 0）位置来源；空/follow = 跟随 `--pos-b`")
    ap.add_argument("--pos-downgrade-a", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**A 臂**拆塔（类 16）的候选塔来源；**空 = catalog**（M27 默认，"
                         "= 现役/训练口径；`follow` 才跟随 `--pos-a`）")
    ap.add_argument("--pos-downgrade-b", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**B 臂**拆塔（类 16）的候选塔来源；空 = catalog")
    ap.add_argument("--pos-upgrade-a", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**A 臂**升级（类 1-15）的候选塔来源；空 = catalog")
    ap.add_argument("--pos-upgrade-b", default="",
                    choices=("", "follow", "catalog", "s1hp", "random", "rollout", "posnet", "vleaf", "flatroll", "adaptive_flat", "uniform_flat", "uniform_budget"),
                    help="**B 臂**升级（类 1-15）的候选塔来源；空 = catalog")
    ap.add_argument("--catalog-tiebreak-a", default="",
                    choices=("", "first", "random"),
                    help="**A 臂** `_pos_catalog` 的平局键；空 = first（现状）")
    ap.add_argument("--catalog-tiebreak-b", default="",
                    choices=("", "first", "random"),
                    help="**B 臂** `_pos_catalog` 的平局键；空 = first（现状）")
    ap.add_argument("--hold-bias-a", type=float, default=0.0,
                    help="**A 臂** softmax 前给 HOLD(类 23) 的 logit 加这个常数（默认 0 = 逐位不变）")
    ap.add_argument("--hold-bias-b", type=float, default=0.0,
                    help="**B 臂** 同上")
    ap.add_argument("--posnet-a", default="",
                    help="**A 臂** posnet 位置网的 ckpt（空 = env/默认 0.23MB 小网）")
    ap.add_argument("--posnet-b", default="",
                    help="**B 臂** posnet 位置网的 ckpt")
    ap.add_argument("--ban-downgrade-building-a", type=int, default=0,
                    help="**A 臂**：建塔后 N 回合内不许拆（0 = off，默认）；M29 的塔租赁干预")
    ap.add_argument("--ban-downgrade-building-b", type=int, default=0,
                    help="**B 臂**：同上；0 = off（默认 = 现状）")
    ap.add_argument("--rng-mode", default="actor", choices=("seat", "actor"),
                    help="随机流播种：**actor**（默认，种子按**座位**播种 ⇒ 两局精确镜像、方差减半）"
                         "| **seat**（旧行为 = 两次独立抽样，种子含 seat_a）"
                         "| **actor**（种子只含 seed+角色下标 ⇒ 换座位后每方的随机流不变 ⇒ **精确镜像**，"
                         "A=B 时应当恰好 16-16 / 0 sweeps）")
    ap.add_argument("--policy-mode-a", default="sample",
                    choices=("sample", "argmax-no-hold", "argmax"), help="A 侧的出招规则")
    ap.add_argument("--policy-mode-b", default="sample",
                    choices=("sample", "argmax-no-hold", "argmax"), help="B 侧的出招规则")
    ap.add_argument("--json", default="", help="把**一行 JSON** 结果写进这个文件（同时打到 stdout）")
    ap.add_argument("--trace-ops", default="",
                    help="**op 流水（默认关）**：目录；每局一个 `seed<N>_seata<S>.log`，逐决策一行 "
                         "`[round R] pX side=… cls=… ops=[(t,arg0,arg1),…]`+ 末行 `RESULT`。"
                         "`UPGRADE_TOWER`(12) 的 `arg1` = **目标 TowerType**（23=SNIPER）"
                         "⇒ 用它回答「部署侧到底有没有升 SNIPER」（`code/_e11_trace_count.py`）")
    ap.add_argument("--tag", default="", help="只用于日志前缀")
    args = ap.parse_args(argv)
    batch_a = os.environ.get("M10_ADAPTIVE_EVAL_BATCH_A", "").strip()
    batch_b = os.environ.get("M10_ADAPTIVE_EVAL_BATCH_B", "").strip()
    if bool(batch_a) != bool(batch_b):
        raise ValueError("M10_ADAPTIVE_EVAL_BATCH_A/B must be set together")
    if batch_a and any(not 1 <= int(x) <= 64 for x in (batch_a, batch_b)):
        raise ValueError("M10 adaptive eval batches must be in [1, 64]")
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                # noqa: BLE001
            pass
    os.environ[POS_SOURCE_ENV] = str(args.pos_source)
    # 每臂的位置来源（M26）：空 = 跟随 `--pos-source` ⇒ 两臂同源，行为与 M26 之前逐位相同
    pos_a = str(args.pos_a or args.pos_source)
    pos_b = str(args.pos_b or args.pos_source)
    light_a = str(args.pos_light_a or pos_a)
    light_b = str(args.pos_light_b or pos_b)
    if light_a == "follow":
        light_a = pos_a
    if light_b == "follow":
        light_b = pos_b
    build_a = str(args.pos_build_a or pos_a)
    build_b = str(args.pos_build_b or pos_b)
    if build_a == "follow":
        build_a = pos_a
    if build_b == "follow":
        build_b = pos_b
    # M27：拆塔/升级**空 = catalog**（沿用 M26 之前的口径 ⇒ 现役逐位不变）
    down_a = str(args.pos_downgrade_a or "catalog")
    down_b = str(args.pos_downgrade_b or "catalog")
    up_a = str(args.pos_upgrade_a or "catalog")
    up_b = str(args.pos_upgrade_b or "catalog")
    if down_a == "follow":
        down_a = pos_a
    if down_b == "follow":
        down_b = pos_b
    if up_a == "follow":
        up_a = pos_a
    if up_b == "follow":
        up_b = pos_b
    # The full-legal modes intentionally override the historical catalog
    # defaults for all position-bearing classes.  Show the effective sources
    # in both the console summary and result JSON.
    if pos_a in ("adaptive_flat", "uniform_flat", "uniform_budget"):
        build_a = light_a = down_a = up_a = pos_a
    if pos_b in ("adaptive_flat", "uniform_flat", "uniform_budget"):
        build_b = light_b = down_b = up_b = pos_b
    tie_a = str(args.catalog_tiebreak_a or "first")     # M28：默认 first = 现状逐位不变
    tie_b = str(args.catalog_tiebreak_b or "first")
    ban_a = int(args.ban_downgrade_building_a or 0)      # M29：0 = off（现状逐位不变）
    ban_b = int(args.ban_downgrade_building_b or 0)
    pn_a = str(args.posnet_a or "")
    pn_b = str(args.posnet_b or "")
    hb_a = float(args.hold_bias_a or 0.0)
    hb_b = float(args.hold_bias_b or 0.0)
    os.environ["AZAI_RNG_MODE"] = str(args.rng_mode)   # spawn 的 worker 继承；默认 seat = 现状
    # **op 流水（默认关）**：只在这里写环境变量，worker（spawn）继承 ⇒ `play_one` 里非空才开文件。
    #   policy_mode 也放进来，只为了让流水头行能自证「这批局用的是哪个出招规则」。
    os.environ["M10_POLICY_MODE_A"] = str(args.policy_mode_a)
    os.environ["M10_POLICY_MODE_B"] = str(args.policy_mode_b)
    if str(args.trace_ops).strip():
        _td = Path(str(args.trace_ops).strip())
        os.environ[TRACE_OPS_ENV] = str(_td)
        os.environ[TRACE_CKPT_A_ENV] = str(args.ckpt_a)
        os.environ[TRACE_CKPT_B_ENV] = str(args.ckpt_b)
    else:
        os.environ.pop(TRACE_OPS_ENV, None)            # 显式清掉（外部环境里有人设了也不生效）
    torch.set_num_threads(1)
    tag = f"[m10 {args.tag}]" if args.tag else "[m10]"
    if str(args.trace_ops).strip():
        print(f"{tag} op 流水：每局一个文件 ⇒ {_td}（{2 * int(args.games)} 局 ⇒ "
              f"{2 * int(args.games)} 个 .log）", flush=True)
    print(f"{tag} rng_mode={args.rng_mode}"
          f"（actor = 精确镜像：A=B 时必须 16-16 / 0 sweeps；seat = 旧行为）", flush=True)
    if pos_a != "catalog" or pos_b != "catalog":
        print(f"{tag} POS_SOURCE A={pos_a}(build {build_a}, light {light_a}, "
              f"down {down_a}, up {up_a}) / B={pos_b}(build {build_b}, light {light_b}, "
              f"down {down_b}, up {up_b})"
              f"（非训练同口径；位置层可能明显变慢）", flush=True)
    if batch_a:
        print(f"{tag} adaptive eval batch A={batch_a} B={batch_b}", flush=True)
    if int(args.workers) > 8:
        print(f"{tag} ⚠️ workers={args.workers} > 8（仓库铁律：总进程 ≤16）", file=sys.stderr,
              flush=True)

    # ① 两侧各自从**自己的 ckpt spec** 建（arch / small / head_mlp / macro / stats_dim 都可能不同）
    from my_ai.az_intent.ppo_v3_collect import policy_spec
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    loaded: dict[str, dict[str, Any]] = {}
    for side, path in (("a", args.ckpt_a), ("b", args.ckpt_b)):
        pol, meta = load_ckpt(path, device="cpu")
        spec = {**policy_spec(pol, ckpt_path=None), "device": "cpu"}
        loaded[side] = {"spec": spec, "state": {k: v.detach().cpu() for k, v in
                                                 pol.state_dict().items()},
                        "meta": meta, "path": str(path),
                        "stats_dim": int(policy_stats_dim(pol)),
                        "n_params": int(sum(p.numel() for p in pol.parameters()))}
        print(f"{tag} {side.upper()} = {Path(path).name}（arch={spec['arch']}，"
              f"head_mlp={spec.get('head_mlp')}，M={len(spec['macro'])}，"
              f"stats_dim={loaded[side]['stats_dim']}，params={loaded[side]['n_params']}，"
              f"iter={meta.get('iter')}，γ={meta.get('gamma')}，"
              f"mode={args.policy_mode_a if side == 'a' else args.policy_mode_b}）", flush=True)
    if loaded["a"]["stats_dim"] != loaded["b"]["stats_dim"]:
        print(f"{tag} ❌ 两侧 stats_dim 不同（{loaded['a']['stats_dim']} vs "
              f"{loaded['b']['stats_dim']}）⇒ 共用一个 obs 编码器无法同时喂两边", file=sys.stderr,
              flush=True)
        return 2

    games = 2 * int(args.games)
    jobs = [(int(args.seed0) + i, seat, int(args.max_rounds))
            for i in range(int(args.games)) for seat in (0, 1)]     # paired：A 各坐一次两边
    print(f"{tag} 零和配对：{args.games} seed × 2 座位 = **{games} 局**；"
          f"workers={args.workers}；POS_SOURCE A={pos_a}(build {build_a}, light {light_a}, "
          f"down {down_a}, up {up_a}) / B={pos_b}(build {build_b}, light {light_b}, "
          f"down {down_b}, up {up_b})；λ={os.environ.get('AZAI_PPO_V3_S1HP_REFUND_LAMBDA', '0')}",
          flush=True)
    t0 = time.perf_counter()
    import multiprocessing as mp
    modes = (str(args.policy_mode_a), str(args.policy_mode_b))
    if int(args.workers) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(int(args.workers), initializer=_worker_init,
                      initargs=(loaded["a"]["spec"], loaded["a"]["state"],
                                loaded["b"]["spec"], loaded["b"]["state"], modes,
                                (pos_a, pos_b), (light_a, light_b),
                                (build_a, build_b), (down_a, down_b),
                                (up_a, up_b), (tie_a, tie_b), (ban_a, ban_b),
                                (pn_a, pn_b), (hb_a, hb_b))) as pool:
            res = pool.map(play_one, jobs)
    else:
        _worker_init(loaded["a"]["spec"], loaded["a"]["state"],
                     loaded["b"]["spec"], loaded["b"]["state"], modes,
                     (pos_a, pos_b), (light_a, light_b), (build_a, build_b),
                     (down_a, down_b), (up_a, up_b), (tie_a, tie_b), (ban_a, ban_b),
                     (pn_a, pn_b), (hb_a, hb_b))
        res = [play_one(j) for j in jobs]
    wall = time.perf_counter() - t0

    # ② 汇总
    n = len(res)
    a_wins = sum(1 for r in res if r["winner"] == "a")
    b_wins = sum(1 for r in res if r["winner"] == "b")
    draws = n - a_wins - b_wins
    lo, hi = wilson(a_wins, n)
    dhp = np.asarray([r["a_hp"] - r["b_hp"] for r in res], dtype=np.float64)
    dhp_se = float(dhp.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    all_ms = np.asarray([ms for r in res for ms in r["dec_ms"]], dtype=np.float64)
    p50, p95 = (float(np.percentile(all_ms, 50)), float(np.percentile(all_ms, 95))) \
        if all_ms.size else (float("nan"), float("nan"))
    illegal = int(sum(r["illegal"] for r in res))
    pr = pair_summary(res)
    per_seed = [[int(r["seed"]), int(r["seat_a"]), int(r["a_hp"]), int(r["b_hp"]), r["winner"]]
                for r in sorted(res, key=lambda r: (r["seed"], r["seat_a"]))]
    per_game = [{"seed": int(r["seed"]), "seat_a": int(r["seat_a"]),
                 "a_hp": int(r["a_hp"]), "b_hp": int(r["b_hp"]),
                 "winner": r["winner"], "rounds": int(r["rounds"]),
                 "terminal": bool(r["terminal"])}
                for r in sorted(res, key=lambda r: (r["seed"], r["seat_a"]))]

    print(f"\n{tag} {n} 局 / {wall:.1f}s（{wall / max(n, 1):.1f}s/局；"
          f"engine {sorted({r['engine'] for r in res})}；"
          f"terminated {sum(1 for r in res if r['terminal'])}/{n}；非法 **{illegal}**）", flush=True)
    print(f"{tag} **A 胜 {a_wins}/{n} = {100.0 * a_wins / max(n, 1):.1f}%**"
          f"（Wilson 95%CI {100 * lo:.1f}%–{100 * hi:.1f}%）；B 胜 {b_wins}、平/截断 {draws}",
          flush=True)
    print(f"{tag} Δhp(A−B) = {dhp.mean():+.2f} ± {dhp_se:.2f}(se)；"
          f"hp_A 均值 {np.mean([r['a_hp'] for r in res]):.1f} / "
          f"hp_B 均值 {np.mean([r['b_hp'] for r in res]):.1f}", flush=True)
    same_cfg = (str(args.ckpt_a) == str(args.ckpt_b)
                and batch_a == batch_b
                and pos_a == pos_b and light_a == light_b and build_a == build_b
                and down_a == down_b and up_a == up_b and tie_a == tie_b
                and int(ban_a) == int(ban_b) and str(pn_a) == str(pn_b) and float(hb_a) == float(hb_b)
                and str(args.policy_mode_a) == str(args.policy_mode_b))
    mirror_ok = True
    if same_cfg and str(args.rng_mode) == "actor" and (pr["a_sweeps"] or pr["b_sweeps"]):
        mirror_ok = False
        print(f"{tag} ❌ **镜像自检失败**：A=B 同配置 + rng_mode=actor 时不该有任何 sweep"
              f"（a_sweeps={pr['a_sweeps']}, b_sweeps={pr['b_sweeps']}）⇒ 镜像播种被破坏",
              file=sys.stderr, flush=True)
    elif same_cfg and str(args.rng_mode) == "actor":
        print(f"{tag} ✓ 镜像自检通过：A=B 同配置 + actor ⇒ 0 sweeps（每 seed 都 1-1）", flush=True)
    print(f"{tag} **配对胜场**：A 两局全胜 {pr['a_sweeps']} / 一胜一负 {pr['splits']} / "
          f"B 两局全胜 {pr['b_sweeps']} / 未决(含截断) {pr['undecided']}（共 {pr['n_seeds']} seed）",
          flush=True)
    for seat in (0, 1):
        sub = [r for r in res if r["seat_a"] == seat]
        w = sum(1 for r in sub if r["winner"] == "a")
        d = np.asarray([r["a_hp"] - r["b_hp"] for r in sub], dtype=np.float64)
        print(f"{tag}   A 坐座位 {seat}：{w}/{len(sub)} = {100.0 * w / max(len(sub), 1):.1f}%，"
              f"Δhp {d.mean():+.2f}", flush=True)
    seat0 = sum(1 for r in res if r["winner"] is not None
                and r["winner"] == ("a" if r["seat_a"] == 0 else "b"))
    print(f"{tag}   座位 0（先手）胜 {seat0}/{n} = {100.0 * seat0 / max(n, 1):.1f}%"
          f"（A=B 时这条与 A 胜率一起看，才能分清'座位偏差'与'强弱'）", flush=True)
    print(f"{tag} 每局：rounds {min(r['rounds'] for r in res)}-{max(r['rounds'] for r in res)}；"
          f"决策 {min(r['decisions'] for r in res)}-{max(r['decisions'] for r in res)}；"
          f"{min(r['wall_s'] for r in res):.1f}-{max(r['wall_s'] for r in res):.1f}s/局；"
          f"每决策 p50 {p50:.2f} ms / p95 {p95:.2f} ms", flush=True)
    if batch_a:
        for side in SIDES:
            total_ms = sum(r["dec_ms_by_side"][side] for r in res)
            count = sum(sum(r["hist_" + side].values()) for r in res)
            print(f"{tag} {side.upper()} 侧决策耗时 {total_ms / 1000:.2f}s / "
                  f"{count} 次 = {total_ms / max(count, 1):.2f}ms/次", flush=True)
    for side in SIDES:
        agg: dict[str, int] = {}
        for r in res:
            for k, v in r[f"hist_{side}"].items():
                agg[k] = agg.get(k, 0) + int(v)
        tot = sum(agg.values())
        print(f"{tag} {side.upper()} 侧实际出招 {tot} 次（{args.policy_mode_a if side == 'a' else args.policy_mode_b}）："
              + _hist_line(agg, tot), flush=True)

    out = {"ckpt_a": loaded["a"]["path"], "ckpt_b": loaded["b"]["path"],
           "games": n, "seeds": int(args.games), "seed0": int(args.seed0),
           "a_wins": a_wins, "b_wins": b_wins, "draws": draws,
           "a_winrate": a_wins / n if n else float("nan"), "wilson": [lo, hi],
           "dhp_mean": float(dhp.mean()), "dhp_se": dhp_se,
           "pair": pr, "per_seed": per_seed, "per_game": per_game,
           "engine": (sorted({r["engine"] for r in res})[0]
                      if len({r["engine"] for r in res}) == 1 else
                      sorted({r["engine"] for r in res})),
           "decisions": int(sum(r["decisions"] for r in res)),
           "p50_ms": p50, "p95_ms": p95, "illegal": illegal,
           "decision_s_a": float(sum(r["dec_ms_by_side"]["a"] for r in res) / 1000.0),
           "decision_s_b": float(sum(r["dec_ms_by_side"]["b"] for r in res) / 1000.0),
           "policy_mode_a": str(args.policy_mode_a), "policy_mode_b": str(args.policy_mode_b),
           "adaptive_eval_batch_a": batch_a, "adaptive_eval_batch_b": batch_b,
           "pos_source": str(args.pos_source), "max_rounds": int(args.max_rounds),
           "pos_a": pos_a, "pos_b": pos_b, "pos_light_a": light_a, "pos_light_b": light_b,
           "pos_build_a": build_a, "pos_build_b": build_b,
           "pos_downgrade_a": down_a, "pos_downgrade_b": down_b,
           "pos_upgrade_a": up_a, "pos_upgrade_b": up_b,
           "catalog_tiebreak_a": tie_a, "catalog_tiebreak_b": tie_b,
           "ban_downgrade_building_a": ban_a, "ban_downgrade_building_b": ban_b,
           "posnet_a": pn_a, "posnet_b": pn_b,
           "hold_bias_a": hb_a, "hold_bias_b": hb_b,
           "rng_mode": str(args.rng_mode),
           "trace_ops": str(args.trace_ops or ""),
           "s1hp_refund_lambda": os.environ.get("AZAI_PPO_V3_S1HP_REFUND_LAMBDA", "0"),
           "pos_random_seed": os.environ.get("AZAI_PPO_V3_POS_RANDOM_SEED", "20261120"),
           "arch_a": loaded["a"]["spec"]["arch"], "arch_b": loaded["b"]["spec"]["arch"],
           "head_mlp_a": int(loaded["a"]["spec"].get("head_mlp") or 0),
           "head_mlp_b": int(loaded["b"]["spec"].get("head_mlp") or 0),
           "n_params_a": loaded["a"]["n_params"], "n_params_b": loaded["b"]["n_params"],
           "wall_s": wall}
    line = json.dumps(out, ensure_ascii=False)
    print(f"\n{tag} JSON: {line}", flush=True)
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(line + "\n", encoding="utf-8")
        print(f"{tag} → {p}", flush=True)
    if illegal:                    # 非法 op = 读数不可用（**不**当成功）
        print(f"{tag} ❌ illegal={illegal} > 0 ⇒ 这批读数不可用", file=sys.stderr, flush=True)
        return 3
    if not mirror_ok:              # 镜像播种坏了 ⇒ 读数不可信（**不**当成功）
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
