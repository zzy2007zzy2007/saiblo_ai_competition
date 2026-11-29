#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_action_variance_decomp.py —— 「换动作能改变多少结果」占"结果方差"的比例（PPO 可行性闸门）。

回答 `docs/ppo_design_20261117.md` §5.1.1 预注册的那个问题：PPO 的梯度是
`E[∇log π(a|s)·A]`，如果"换动作"对最终结果的影响只占方差的千分之一，PPO 天生几乎学不动。
（旧判据 `Var(G^(K))/Var(G)` 被判为混淆了**信号 / 未来动作 / 外生噪声**三样东西，本探针改成
`动作 × 随机流` 两因素分解。）

━━━ 口径（两因素分解）━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
对每个决策点 s、动作 a ∈ 动作集 M、随机流 k ∈ 1..K：

    G(s,a,k) = 终局血量差(玩家视角) − 当前血量差(玩家视角)      # γ=1 的 MC 回报

    Var_a[ E_k G ]        ← 信号：换动作能改变多少
    E_a[ Var_k G ]        ← 噪声：同动作、换一条流差多少
    Var_{a,k}(G)          ← 总方差（**在决策点内部**，见下）

⚠️ **必须按决策点去掉 dp 主效应**（这一点错了整个读数就废）：
   `Var_a(m_a) + E_a[Var_k] ≡ Var_{a,k}(G | s)` 是**平衡两因素的恒等式**（总平方和 = 组间 + 组内）。
   如果不减 dp 主效应，`Var(G)` 里 70%+ 是「这局谁在碾压」（`docs/ppo_critic_r2_probe_20261117.md`
   §7.1：局间方差占 77.3%），信号占比会被机械压到 0，而这个 0 毫无信息量。
   减掉它不是作弊：**V(s) / baseline 的本职就是提供这一项**，PPO 的 advantage 本来就在同一状态内比较。

⚠️ **朴素估计有 +1/(1+K) 的上偏**（同样必须写清楚，否则会读出假的"12% 信号"）：
   `m_a = μ + α_a + ε̄_a`，`Var(ε̄_a) = σ²/K` ⇒ `E[Var_a(m_a)] = σ_α² + σ²/K`。
   K=8 时**纯噪声也会读出 1/(1+K) = 11.1% 的信号占比**。所以本脚本同时报：
     · `naive`   = 任务书字面的 `Var_a(m_a) / Var_{a,k}(G)`（有上偏，**只作对照**）
     · `unbiased`= 矩估计去偏：`σ̂_α² = Var_a(m_a;ddof=1) − σ̂²/K`，`σ̂² = E_a[Var_k(ddof=1)]`
                   ⇒ `share = σ̂_α² / (σ̂_α² + σ̂²)`（负值截到 0，并报截断了几次）
   **主读数一律用 `unbiased`**；两因素平衡 + 每条流独立 ⇒ 这个修正的独立性假设是精确成立的。
   （随机流按 `blake2b(dp_id|a|k)` 派生 ⇒ 动作之间**不共用**流 ⇒ 独立性成立；
     代价是不能靠 CRN 降噪，所以去偏这一步是必须的，不是可选的。）

━━━ 数据与决策点 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`training_history/collect_v3_full/*.replay.json`（192 局真实自对弈）**重放**取决策点，
复用 `code/test_match/probe_rng_reseed.py` 的 `Replayer / _op / bootstrap_rng / legal_cells`
（RNG 接口一行不新建）。选取规则写死在 `plan_dps()` 里并在文档里抄了一遍。

━━━ 三个阶段（--mode scan|collect|analyze|all）━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
scan    : 扫 dp（含 #合法类 survey + 重放校验 + 用现役 `posnet_A` 定动作集）→ `dps.json`
collect : 每个 dp × M 动作 × K 流各一条 rollout（clone → set_rng_state → 落子 → 双方 idle 到终局）
analyze : 两因素分解 + 分层 + bootstrap → `decomp.json` / `report.md`

━━━ 用法 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    $py -u code/test_match/probe_action_variance_decomp.py --mode all
    $py -u code/test_match/probe_action_variance_decomp.py --mode analyze      # 秒级重出表
    $py -u code/test_match/probe_action_variance_decomp.py --mode verify       # 串并行对拍
    $py -u code/test_match/probe_action_variance_decomp.py --mode all --n-dp 6 # 冒烟

━━━ 纪律 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
只读探针：不改 `Ant-Game/`、不改引擎/pyd、不改 `code/my_ai/`；进程数 ≤2（`--workers` 上限 2），
`torch.set_num_threads(1)`。`set_rng_state` **只作用在 `clone()` 上**（主 replay 状态零污染）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[1]
assert (REPO / "Ant-Game").is_dir(), f"REPO 推断错了: {REPO}"
for _p in (REPO / "code", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ── 口径常量 ────────────────────────────────────────────────────────────────
DATA_DIR = REPO / "training_history" / "collect_v3_full"
DEFAULT_CKPT = REPO / "checkpoints" / "posnet_A_k5_m32.pt"
DEFAULT_OUT = REPO / "_tmp" / "action_var_decomp"

K_STREAMS = 8                  # 每个 (dp, 动作) 的随机流条数
HORIZONS = (8, 16, 32, 64)     # 视界扫描：G^H = diff@H − diff_now（几乎零成本，同一批 rollout 内记）
HORIZON_KEYS = tuple(str(h) for h in HORIZONS) + ("T",)
MAX_ROUNDS = 512               # 与 collect / az_selfplay 一致；推进满仍非 terminal = 撞上限
M_TARGET = 6                   # 目标动作集大小
MIN_LEGAL = 6                  # 主样本要求：#合法类 ≥ 6（否则动作集凑不满，见文档 §survey）
CLASS_HOLD, CLASS_BUILD, CLASS_LIGHT = 23, 0, 17
ROUND_BUCKETS = ((100, 200), (200, 300), (300, 400))
N_PER_BUCKET = (17, 17, 16)    # Σ = 50
SCAN_PERM_SEED = 20261117      # 局遍历顺序的固定置换种子（主样本）
SUPP_PERM_SEED = 20261118      # 补充臂（闪电可放）的固定置换种子
SCAN_WINDOW = 16               # 目标 round 之后最多再试这么多回合去找合格 dp
GAME_MARGIN = 25               # 挑局时要求 `局总回合 >= target_round + MARGIN`（留出未来可打）
N_SUPP_LIGHT = 12              # 补充臂 dp 数（要求闪电可放）
MAX_WORKERS = 2                # 任务书：进程 ≤2
MASK48 = (1 << 48) - 1

OP_KIND = {11: "BUILD", 12: "UPGRADE", 13: "DOWNGRADE", 21: "LIGHT",
           22: "EMP", 23: "DEFLECT", 24: "EVASION", 31: "BASE_GEN", 32: "BASE_ANT", None: "HOLD"}


def _log(msg: str) -> None:
    print(f"[avd] {msg}", flush=True)


def _setup_paths() -> None:
    for p in (REPO / "code", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK", _HERE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _seed_of(text: str) -> int:
    """字符串 → uint32（`default_rng` 只吃 int；dp_id 是字符串，必须固定映射）。"""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "big")


def derive_state(dp_id: str, action_label: str, k: int) -> int:
    """`(dp_id, 动作标签, k)` → 48-bit rng_state（blake2b，确定性可复跑）。

    与 `probe_rng_reseed.derive_rng_state` 同一手法，键改成任务书要求的 `dp_id|a|k`。
    ⚠️ 动作之间**不共用**流（不是 CRN）⇒ 独立性假设成立 ⇒ §口径 的 K=8 去偏修正精确。
    """
    key = f"{dp_id}|{action_label}|{int(k)}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & MASK48


# ══════════════════════════════════════════════════════════════════════════
# 1. 引擎引导（必须在**第一次建局之前**）
# ══════════════════════════════════════════════════════════════════════════
def bootstrap_engine(verbose: bool = True) -> dict:
    """切 rng 变体 + 断言。父进程/worker 各自都要先调它，再碰任何 `GameStateFacade`。"""
    _setup_paths()
    from my_ai.az_intent import rng_engine
    ok = rng_engine.enable(verbose=verbose)
    if not ok:
        raise SystemExit("[avd] ❌ rng_engine.enable() 失败（需要 code/cpp_engine/rng_build/"
                         "native_game.pyd，先跑 code/cpp_engine/build_rng_variant.py）")
    import native_game                     # ⚠️ `available()` 需要模块已加载，所以先 import 再断言
    info = {"describe": rng_engine.describe(), "loaded": str(native_game.__file__),
            "set_rng_state": hasattr(native_game.NativeGame, "set_rng_state"),
            "consume_rng": hasattr(native_game.NativeGame, "consume_rng")}
    if not (info["set_rng_state"] and info["consume_rng"] and rng_engine.available()):
        raise SystemExit(f"[avd] ❌ 加载到的 native_game 不是 rng 变体: {info}")
    if verbose:
        _log(f"引擎 = rng 变体 ✓  ({info['loaded']})")
    return info


# ══════════════════════════════════════════════════════════════════════════
# 2. 决策点选取（固定规则，见 docs/ppo_action_variance_decomp_20261117.md §2）
# ══════════════════════════════════════════════════════════════════════════
def plan_targets(n_per_bucket=N_PER_BUCKET, supp_light: int = N_SUPP_LIGHT) -> dict:
    """把 50 个 dp 拆成 (桶, 座位, 目标 round) 三层固定规则；补充臂单独一份。

    主样本：3 个 round 桶各取 `n_per_bucket[b]` 个；桶内第 j 个 dp 的 target round =
    `lo + int((j+0.5)*(hi-lo)/n_b)`（桶内均匀铺开），座位按 j 奇偶交替（桶内 9/8 或 8/8）。
    补充臂：12 个 dp，round 100–400 任意（先到先得），**硬要求闪电可放**。
    """
    main = []
    for b, (lo, hi) in enumerate(ROUND_BUCKETS):
        n_b = int(n_per_bucket[b])
        for j in range(n_b):
            rnd = lo + int((j + 0.5) * (hi - lo) / n_b)
            main.append({"arm": "main", "bucket": f"{lo}_{hi}", "bucket_i": b,
                         "slot": len(main), "target_round": int(rnd), "player": int(j % 2)})
    supp = [{"arm": "supp_light", "bucket": f"{ROUND_BUCKETS[0][0]}_{ROUND_BUCKETS[-1][1]}",
             "bucket_i": -1, "slot": len(main) + i, "target_round": 100, "player": int(i % 2)}
            for i in range(int(supp_light))]
    return {"main": main, "supp_light": supp}


def _game_index(arm: str) -> list:
    """192 局的固定遍历顺序（`default_rng(perm_seed).permutation`）。"""
    seeds = sorted(int(p.name.split("seed")[1].split(".")[0])
                   for p in DATA_DIR.glob("*.replay.json"))
    rng = np.random.default_rng(SCAN_PERM_SEED if arm == "main" else SUPP_PERM_SEED)
    return [int(seeds[i]) for i in rng.permutation(len(seeds))]


def _ents_index(seed: int) -> dict:
    """`(round, player) → ents 行`（重放校验用）。"""
    p = DATA_DIR / f"az_selfplay_seed{seed}.ents.jsonl"
    out = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                e = json.loads(line)
                out[(int(e["round"]), int(e["player"]))] = e
    return out


# ══════════════════════════════════════════════════════════════════════════
# 3. 动作集（M=6）：类 → op 的映射逐字复用 `my_ai/decoder.py` 的语义
# ══════════════════════════════════════════════════════════════════════════
def _models(ckpt: Path) -> dict:
    import torch
    torch.set_num_threads(1)
    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import load_three_models
    class_model, pos_model, _value_model = load_three_models(str(ckpt))
    return {"feat": FeatureExtractor(max_actions=96),
            "class_model": class_model, "pos_model": pos_model}


def _heads_out(models: dict, st, player: int) -> tuple:
    """一次编码两网前向 ⇒ (class_logits(23,), action_map(23,19,19))。

    `class_logits` = **跨 head 的均值**（现役解码器是 3 个 head 各自 `argmax(head_logits)`；
    取均值 = "这个策略整体最想选哪一类"的确定性聚合）。
    """
    import torch
    obs = models["feat"].encode_observation(st, player, np.zeros(96))
    b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
    s = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
    with torch.no_grad():
        o_cls = models["class_model"](b, s)
        o_pos = models["pos_model"](b, s)
    heads = [k for k in o_cls if k.endswith("_logits")]
    lg = np.mean([o_cls[k][0].numpy() for k in heads], axis=0).astype(np.float64)
    return lg, o_pos["action_map"][0].numpy().astype(np.float64)


def _decode_tower_op(st, player: int, cls: int, x: int, y: int):
    """**逐字复用** `my_ai/decoder.py::_decode_tower_action` 的语义（类 0–15）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.decoder import CHANNEL_TO_TOWER_TYPE, upgrade_step
    tower = st.tower_at(x, y)
    if tower is None:
        return Operation(OperationType.BUILD_TOWER, x, y)
    if tower.player != player:
        return None
    step = upgrade_step(tower.tower_type, CHANNEL_TO_TOWER_TYPE[cls])
    if step is None:
        return None
    return Operation(OperationType.UPGRADE_TOWER, tower.tower_id, int(step))


def class_to_op(st, player: int, cls: int, cell, action_map=None):
    """类号 + 落点 → Operation（类 23 = HOLD 返回 None）。**不手写 op 号**，全走枚举。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.decoder import CHANNEL_TO_SUPER_WEAPON, SUPER_WEAPON_TO_OP_TYPE
    if cls == CLASS_HOLD:
        return None
    if cls == 21:
        return Operation(OperationType.UPGRADE_GENERATION_SPEED)
    if cls == 22:
        return Operation(OperationType.UPGRADE_GENERATED_ANT)
    if 17 <= cls <= 20:
        if cell is None:
            return None
        return Operation(SUPER_WEAPON_TO_OP_TYPE[CHANNEL_TO_SUPER_WEAPON[cls]], int(cell[0]), int(cell[1]))
    if 0 <= cls <= 15:
        if cell is None:
            return None
        return _decode_tower_op(st, player, cls, int(cell[0]), int(cell[1]))
    if cls == 16:
        if cell is None:
            return None
        tower = st.tower_at(int(cell[0]), int(cell[1]))
        if tower is None or tower.player != player:
            return None
        return Operation(OperationType.DOWNGRADE_TOWER, tower.tower_id)
    return None


def _pos_argmax(pm_row: np.ndarray, ch_map: np.ndarray) -> tuple | None:
    """该通道 `action_map[cls]` 在合法格上的 argmax（= 部署解码器 `_sample_position` 的 argmax 路径）。

    ⚠️ `ch_map` 必须是**该类的 19×19 通道**（`action_map[cls]`），不是整个 (23,19,19)：
       传整张表会变成 `am[x_arr, y_arr]`（前两维索引）⇒ 形状 (n,19) ⇒ argmax 越界。
    """
    idx = np.argwhere(pm_row)
    if idx.size == 0:
        return None
    vals = ch_map[idx[:, 0], idx[:, 1]]
    i = int(np.argmax(vals))            # np.argmax 取第一个最大值 ⇒ 平局按行主序
    return (int(idx[i, 0]), int(idx[i, 1]))


def _pos_first(pm_row: np.ndarray) -> tuple | None:
    idx = np.argwhere(pm_row)
    return None if idx.size == 0 else (int(idx[0, 0]), int(idx[0, 1]))


def _pos_random(pm_row: np.ndarray, rng) -> tuple | None:
    """该类的**均匀随机合法格**（走 `default_rng(dp_id)` 同一支流 ⇒ 确定性可复跑）。

    ⚠️ 随机补位**不能**用「第一个合法位置」：16 个塔类的第一个合法格常常是**同一格**
       ⇒ 它们全 decode 成同一个 `BUILD_TOWER` op ⇒ op 级去重后动作集塌到 M=3–4
       （逐 dp 记在 `collapse.probe_firstlegal`，主样本上确实只有 2–3 个不同 op）。
       用随机格后 "换动作" 才真的换到**不同的 op**，M=6 也才凑得满。
    """
    idx = np.argwhere(pm_row)
    if idx.size == 0:
        return None
    i = int(rng.integers(0, idx.shape[0]))
    return (int(idx[i, 0]), int(idx[i, 1]))


def _light_cell(st, player: int, pm_row: np.ndarray) -> tuple | None:
    """闪电落点 = 半径 3 内**敌方蚂蚁最多**的合法格（引擎口径 `hex_distance<=3`；平局按 (x,y) 升序）。"""
    from SDK.utils.geometry import hex_distance
    idx = np.argwhere(pm_row)
    if idx.size == 0:
        return None
    ants = [(int(a.x), int(a.y)) for a in st.ants_of(1 - player)]
    best = None
    for (x, y) in idx:
        x, y = int(x), int(y)
        cover = sum(1 for (ax, ay) in ants if hex_distance(x, y, ax, ay) <= 3)
        key = (-cover, x, y)
        if best is None or key < best[0]:
            best = (key, (x, y), cover)
    return best[1]


def build_action_set(st, player: int, dp_id: str, models: dict | None = None,
                     logits=None, action_map=None, m_target: int = M_TARGET) -> dict:
    """给一个决策点定 M=6 的动作集（固定槽 → 随机补齐，**边加边做 op 级去重**）。

    固定槽：`HOLD` / `POL1` `POL2`（现役策略 top-2 合法类，位置 = 该通道 `action_map` argmax）/
            `BUILD`（类 0，位置 = `STRATEGIC_BUILD_ORDER` 首个空高地合法格）/
            `LIGHT`（类 17，位置 = 半径 3 内敌蚁最多的格）；
    不足 `m_target` 个则用 `default_rng(dp_id)` 抽**随机合法类 + 该类里的随机合法格**补。
    **按 op 签名去重**（同一个 op 不能当两个动作算）。返回 `actions` 里每个元素就是一条可 rollout 的动作。
    """
    from my_ai.decoder import make_class_mask, make_position_masks
    from SDK.utils.constants import STRATEGIC_BUILD_ORDER

    pm = make_position_masks(st, player, intent_decoding=False)
    cm = make_class_mask(st, player, position_mask=pm)
    legal = [int(c) for c in range(24) if cm[c] and c != CLASS_HOLD]
    if logits is None or action_map is None:
        logits, action_map = _heads_out(models, st, player)

    masked = np.where(cm[:23], logits[:23], -1e18)
    order = [int(c) for c in np.argsort(-masked, kind="stable")]
    rng = np.random.default_rng(_seed_of(dp_id))

    acts: list = []
    seen: dict = {}
    used_cls: set = set()
    n_dup = n_illegal = 0

    def _try_add(slot: str, cls: int, cell, rule: str) -> bool:
        nonlocal n_dup, n_illegal
        cls = int(cls)
        if cls in used_cls:
            n_dup += 1
            return False
        if cls == CLASS_HOLD:
            sig, op = ("HOLD",), None
        else:
            op = class_to_op(st, player, cls, cell, action_map)
            if op is None or not st.can_apply_operation(player, op):
                n_illegal += 1
                return False
            sig = (int(op.op_type), int(op.arg0), int(op.arg1))
        if sig in seen:
            n_dup += 1
            return False
        seen[sig] = True
        used_cls.add(cls)
        acts.append({
            "label": f"{slot}:c{cls:02d}", "slot": slot, "cls": cls,
            "op_type": int(op.op_type) if op is not None else None,
            "kind": OP_KIND.get(int(op.op_type) if op is not None else None, "OTHER"),
            "op_args": [int(op.arg0), int(op.arg1)] if op is not None else None,
            "cell": list(cell) if cell else None, "cell_rule": rule,
        })
        return True

    # ① HOLD
    _try_add("HOLD", CLASS_HOLD, None, "none")
    # ②③ 现役策略 top-2（只看合法类；平局由 stable argsort 定序）
    n_pol = 0
    for cls in order:
        if n_pol >= 2 or not cm[cls]:
            continue
        if cls == 17:
            cell, rule = _light_cell(st, player, pm[cls]), "max_cover_r3"
        elif 0 <= cls <= 16 or 18 <= cls <= 20:
            cell, rule = _pos_argmax(pm[cls], action_map[cls]), "posnet_argmax"
        else:
            cell, rule = None, "none"
        if _try_add(f"POL{n_pol + 1}", cls, cell, rule):
            n_pol += 1
    # ④ 建塔（类 0；位置 = STRATEGIC_BUILD_ORDER 首个"空高地且合法"的格）
    if cm[CLASS_BUILD]:
        cell, rule = None, "strategic_build"
        for c in STRATEGIC_BUILD_ORDER[player]:
            x, y = int(c[0]), int(c[1])
            if not pm[CLASS_BUILD, x, y] or st.tower_at(x, y) is not None:
                continue
            op = class_to_op(st, player, CLASS_BUILD, (x, y))
            if op is not None and st.can_apply_operation(player, op):
                cell = (x, y)
                break
        if cell is None:      # 没有空高地可建 ⇒ 退回 argmax（此时类 0 只能是升级）
            cell, rule = _pos_argmax(pm[CLASS_BUILD], action_map[CLASS_BUILD]), "posnet_argmax"
        _try_add("BUILD", CLASS_BUILD, cell, rule)
    # ⑤ 闪电（类 17；只能 cd==0 ∧ coins≥90 时合法）
    if cm[CLASS_LIGHT]:
        _try_add("LIGHT", CLASS_LIGHT, _light_cell(st, player, pm[CLASS_LIGHT]), "max_cover_r3")
    # ⑥ 随机补足：随机合法类 + 该类里的随机合法格
    tries = 0
    while len(acts) < m_target and tries < 128:
        tries += 1
        cand = [c for c in legal if c not in used_cls]
        if not cand:
            break
        cls = int(cand[int(rng.integers(0, len(cand)))])
        need_pos = 0 <= cls <= 20
        cell = _pos_random(pm[cls], rng) if need_pos else None
        n_rand = sum(1 for a in acts if a["slot"].startswith("RAND")) + 1
        _try_add(f"RAND{n_rand}", cls, cell, "random_legal" if need_pos else "none")
    return {
        "actions": acts,
        "n_legal_classes": int(cm[:23].sum()),
        "legal_classes": legal,
        "light_legal": bool(cm[CLASS_LIGHT]),
        "build_legal": bool(cm[CLASS_BUILD]),
        "n_tries_random": tries, "n_dropped_unlegal": n_illegal, "n_dropped_dup": n_dup,
        "class_logit_top5": [[int(c), float(masked[c])] for c in order[:5] if cm[c]],
        "logit_top1_minus_top2": float(masked[order[0]] - masked[order[1]])
        if len(legal) >= 2 else None,
        "logit_max_minus_min": float(np.max(masked[legal]) - np.min(masked[legal]))
        if len(legal) >= 2 else None,
    }


def collapse_probe(st, player: int, acts: list, action_map) -> dict:
    """测「位置用**第一个合法格**」会把动作集塌成几个 op（用来给文档里的规则偏离做定量依据）。"""
    from my_ai.decoder import make_position_masks
    pm = make_position_masks(st, player, intent_decoding=False)
    sigs = set()
    for a in acts:
        cls, cell = a["cls"], a["cell"]
        if cls == CLASS_HOLD:
            sigs.add(("HOLD",))
            continue
        if 0 <= cls <= 16 or 18 <= cls <= 20:
            cell = _pos_first(pm[cls])
        op = class_to_op(st, player, cls, cell, action_map)
        sigs.add(("HOLD",) if op is None else (int(op.op_type), int(op.arg0), int(op.arg1)))
    return {"n_actions": len(acts), "n_distinct_ops_firstlegal": len(sigs)}


# ══════════════════════════════════════════════════════════════════════════
# 4. scan：扫 dp + 重放校验 + 定动作集
# ══════════════════════════════════════════════════════════════════════════
def _advance_replay(rp, cur, r: int):
    """把 replay 推进一回合（落双方 op + advance）。"""
    from probe_rng_reseed import _rec_ops
    rec = rp.by_round.get(r)
    if rec is not None:
        for pl in (0, 1):
            ops = _rec_ops(rec, pl)
            if ops:
                cur.apply_operation_list(pl, ops)
    if not cur.terminal:
        cur.advance_round()


def _verify_against_ents(st, player: int, ents: dict, rnd: int) -> dict:
    """重放校验：重放出的 (hp_us, hp_opp, coins) 必须与 dump 的 ents 行逐字段相同。"""
    e = ents.get((int(rnd), int(player)))
    if e is None:
        return {"checked": False, "why": "ents 缺该行"}
    got = {"hp_us": int(st.bases[player].hp), "hp_opp": int(st.bases[1 - player].hp),
           "coins": int(st.coins[player])}
    ok = (got["hp_us"] == int(e["hp_us"]) and got["hp_opp"] == int(e["hp_opp"])
          and got["coins"] == int(e["coins"][int(player)]))
    return {"checked": True, "ok": bool(ok),
            "got": got,
            "want": {"hp_us": int(e["hp_us"]), "hp_opp": int(e["hp_opp"]),
                     "coins": int(e["coins"][int(player)])}}


def scan_one(seed: int, target_round: int, player: int, models: dict | None,
             min_legal: int = MIN_LEGAL, window: int = SCAN_WINDOW,
             require_light: bool = False, arm: str = "main", slot: int = 0,
             bucket: str = "", scan_all: bool = False) -> dict | None:
    """在一局里找合格 dp：`round ∈ [target, target+window)`（或 `scan_all` 时整段 100–400），
    条件 `#合法类 ≥ min_legal` ∧（可选）`闪电可放`。返回 dp spec 或 None。"""
    from probe_rng_reseed import Replayer
    from my_ai.decoder import make_class_mask, make_position_masks

    rp = Replayer(seed)
    cur = rp.st
    ents = _ents_index(seed)
    rounds = int(rp.rounds)
    lo, hi = (100, 400) if scan_all else (int(target_round), int(target_round) + int(window))
    for r in range(0, min(rounds, hi) + 1):
        if cur.terminal:
            break
        if r >= lo and r < hi:
            # p0 的决策点 = 本回合开盘前；p1 的决策点 = 落 p0 的 op 之后
            for pl, need_p0 in ((0, False), (1, True)):
                if pl != int(player):
                    continue
                st = cur
                if need_p0:
                    from probe_rng_reseed import _rec_ops
                    rec = rp.by_round.get(r)
                    if rec is None:
                        continue
                    st = cur.clone()
                    ops0 = _rec_ops(rec, 0)
                    if ops0:
                        st.apply_operation_list(0, ops0)
                pm = make_position_masks(st, pl, intent_decoding=False)
                cm = make_class_mask(st, pl, position_mask=pm)
                n_legal = int(cm[:23].sum())
                if n_legal < int(min_legal):
                    continue
                if require_light and not cm[CLASS_LIGHT]:
                    continue
                logits, amap = (_heads_out(models, st, pl) if models is not None else (None, None))
                aset = build_action_set(st, pl, f"s{seed}_r{r}_p{pl}", logits=logits,
                                        action_map=amap)
                if len(aset["actions"]) < 2:
                    continue
                ver = _verify_against_ents(st, pl, ents, r)
                dp = {
                    "arm": arm, "slot": int(slot), "bucket": bucket, "bucket_i":
                        next((i for i, (a, b) in enumerate(ROUND_BUCKETS) if f"{a}_{b}" == bucket), -1),
                    "dp_id": f"s{seed}_r{r}_p{pl}", "seed": int(seed), "round": int(r),
                    "player": int(pl), "rounds_total": rounds, "remain": rounds - int(r),
                    "coins": int(st.coins[pl]), "hp_us": int(st.bases[pl].hp),
                    "hp_opp": int(st.bases[1 - pl].hp),
                    "diff_now": int(st.bases[pl].hp - st.bases[1 - pl].hp),
                    "n_towers": int(len(st.towers_of(pl))),
                    "cd_light": int(st.weapon_cooldowns[pl, 1]),
                    "verify": ver, **aset,
                }
                dp["collapse"] = collapse_probe(st, pl, aset["actions"], amap)
                return dp
        _advance_replay(rp, cur, r)
    return None


def cmd_scan(args) -> int:
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_engine(verbose=True)
    import torch
    torch.set_num_threads(1)
    models = _models(Path(args.ckpt))
    _log(f"scan: dump={DATA_DIR} ckpt={args.ckpt}")

    plan = plan_targets()
    if args.n_dp:
        plan["main"] = plan["main"][: int(args.n_dp)]
        plan["supp_light"] = plan["supp_light"][: max(0, int(args.n_dp) // 4)]
    if args.no_supp:
        plan["supp_light"] = []

    dps: list = []
    misses: list = []
    rounds_of: dict = {}
    for p in DATA_DIR.glob("*.replay.json"):
        s = int(p.name.split("seed")[1].split(".")[0])
        j = json.loads(p.read_text(encoding="utf-8"))
        rounds_of[s] = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
    for arm in ("main", "supp_light"):
        if not plan[arm]:
            continue
        used: set = set()
        order = _game_index(arm)
        # **从高 round 目标往下分配局**：长局先给后面（round 大）的目标用，否则 396 那个目标会没局可用；
        # 同一目标内按固定置换序取第一个够长的局（**不挑最短**，避免系统性把 remain 压到 MARGIN）。
        targets = sorted(plan[arm], key=lambda t: -t["target_round"]) if arm == "main" else plan[arm]
        for tgt in targets:
            hit = None
            if arm == "main":
                cand = [s for s in order if s not in used
                        and rounds_of[s] >= tgt["target_round"] + GAME_MARGIN]
            else:
                cand = [s for s in order if s not in used]
            for seed in cand:
                hit = scan_one(seed, tgt["target_round"], tgt["player"], models,
                               min_legal=args.min_legal, window=SCAN_WINDOW,
                               require_light=(arm == "supp_light"), arm=arm,
                               slot=tgt["slot"], bucket=tgt["bucket"],
                               scan_all=(arm == "supp_light"))
                if hit is not None:
                    used.add(seed)
                    hit["target_round"] = tgt["target_round"]
                    dps.append(hit)
                    _log(f"  ✓ [{arm}] dp#{tgt['slot']:02d} {hit['dp_id']} "
                         f"leg={hit['n_legal_classes']} M={len(hit['actions'])} "
                         f"light={hit['light_legal']} build={hit['build_legal']} "
                         f"remain={hit['remain']} "
                         f"verify={'ok' if hit['verify'].get('ok') else hit['verify']}")
                    break
            if hit is None:
                misses.append(tgt)
                _log(f"  ✗ [{arm}] 找不到合格 dp：{tgt}")
    payload = {
        "meta": {"dump": str(DATA_DIR), "ckpt": str(args.ckpt), "k": K_STREAMS,
                 "m_target": M_TARGET, "min_legal": int(args.min_legal),
                 "n_per_bucket": list(N_PER_BUCKET), "scan_perm_seed": SCAN_PERM_SEED,
                 "supp_perm_seed": SUPP_PERM_SEED, "n_supp_light": len(plan["supp_light"]),
                 "plan": plan, "misses": misses,
                 "elapsed_s": round(time.time() - t0, 1)},
        "dps": dps,
    }
    p = out_dir / "dps.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"scan 完成：{len(dps)} 个 dp（miss {len(misses)}）→ {p} ({time.time() - t0:.1f}s)")
    for arm in ("main", "supp_light"):
        sub = [d for d in dps if d["arm"] == arm]
        if sub:
            _log(f"  [{arm}] n_dp={len(sub)} M均值={np.mean([len(d['actions']) for d in sub]):.2f} "
                 f"闪电可放={sum(d['light_legal'] for d in sub)} "
                 f"建塔可={sum(d['build_legal'] for d in sub)} "
                 f"重放校验 ok={sum(bool(d['verify'].get('ok')) for d in sub)}/"
                 f"{sum(bool(d['verify'].get('checked')) for d in sub)}")
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 5. rollout（**唯一**碰 set_rng_state 的地方）
# ══════════════════════════════════════════════════════════════════════════
def _rollout(st0, player: int, op, rng_state: int) -> dict:
    """`clone → set_rng_state → 落子 → 双方 idle 到终局（或 MAX_ROUNDS）`，记 G / dhp1 / 各视界 G^H。

    `op=None` ⇒ HOLD（不落子）。`diff_now` 一律在**落子之前**读，所有动作共用同一个基准。
    `gh[H]` = `diff_after_H - diff_now`（H ∈ HORIZONS；提前终局就按终局值读并标 `trunc`）：
    这是"信号是否集中在短视界"的唯一直接读数（决定 γ / 截断）。
    """
    diff0 = int(st0.bases[player].hp - st0.bases[1 - player].hp)
    s = st0.clone()
    s._g.set_rng_state(int(rng_state))          # ⚠️ 只在 clone 上
    s._cache.clear()
    applied = None
    if op is not None:
        before = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        s.apply_operation_list(player, [op])
        after = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        applied = bool(before != after)
    n = 0
    dhp1 = None
    capped = False
    gh: dict = {}
    marks = [str(h) for h in HORIZONS]
    while True:
        if s.terminal:
            break
        if n >= MAX_ROUNDS:
            capped = True
            break
        s.advance_round()
        n += 1
        if n == 1:
            dhp1 = int(s.bases[player].hp - s.bases[1 - player].hp) - diff0
        if str(n) in marks:
            gh[str(n)] = int(s.bases[player].hp - s.bases[1 - player].hp) - diff0
            marks.remove(str(n))
    G = int(s.bases[player].hp - s.bases[1 - player].hp) - diff0
    for h in marks:                     # 还没到该视界就终局了 ⇒ 按终局读（标 trunc）
        gh[h] = G
    gh["T"] = G
    return {"G": G, "dhp1": dhp1, "gh": gh, "term": bool(s.terminal), "capped": bool(capped),
            "n_adv": n, "applied": applied}


def _run_dp(dp: dict) -> dict:
    """一个 dp 的全部 rollout（M 动作 × K 流）。worker 里跑，也在串行路径里跑（同一条代码）。"""
    from probe_rng_reseed import Replayer
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    rp = Replayer(int(dp["seed"]))
    st0 = rp.state_at_decision(int(dp["round"]), int(dp["player"]))
    if int(st0.round_index) != int(dp["round"]):
        raise RuntimeError(f"replay 位置不对 {st0.round_index} != {dp['round']}")

    # 重放确定性复核（与 scan 阶段同一个状态）
    diff0 = int(st0.bases[dp["player"]].hp - st0.bases[1 - dp["player"]].hp)
    rep = {"diff_now_ok": diff0 == int(dp["diff_now"]), "diff_now": diff0}
    rows: list = []
    for a in dp["actions"]:
        op = None
        if a["op_type"] is not None:
            op = Operation(OperationType(int(a["op_type"])), int(a["op_args"][0]), int(a["op_args"][1]))
            if not st0.can_apply_operation(int(dp["player"]), op):
                rep.setdefault("illegal", []).append(a["label"])
        cell_now = None
        rec = {"label": a["label"], "cls": a["cls"], "kind": a["kind"],
               "op_type": a["op_type"], "G": [], "dhp1": [], "term": [], "capped": [],
               "n_adv": [], "applied": [], "gh": {h: [] for h in HORIZON_KEYS}}
        for k in range(int(dp.get("k", K_STREAMS))):
            r = _rollout(st0, int(dp["player"]), op, derive_state(dp["dp_id"], a["label"], k))
            for key in ("G", "dhp1", "term", "capped", "n_adv"):
                rec[key].append(r[key])
            for h in HORIZON_KEYS:
                rec["gh"][h].append(r["gh"][h])
            rec["applied"].append(r["applied"])
        rows.append(rec)
    out = dict(dp)
    out.pop("legal_classes", None)
    out.pop("class_logit_top5", None)
    out["replay_check"] = rep
    out["rows"] = rows
    return out


def _init_worker() -> None:
    """worker：`rng_engine.enable()` **必须早于第一次建局**（父进程的 sys.path 不被继承）。"""
    os.environ.setdefault("AZAI_TORCH_THREADS", "1")
    bootstrap_engine(verbose=False)
    import torch
    torch.set_num_threads(1)


def run_dps(dps: list, workers: int) -> list:
    workers = max(1, min(int(workers), MAX_WORKERS))
    if workers == 1:
        _init_worker()
        out = []
        for i, dp in enumerate(dps):
            t = time.time()
            out.append(_run_dp(dp))
            _log(f"  collect {i + 1}/{len(dps)} {dp['dp_id']} "
                 f"M={len(dp['actions'])} ({time.time() - t:.2f}s)")
        return out
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_worker) as pool:
        out = []
        t0 = time.time()
        for i, r in enumerate(pool.imap(_run_dp, dps)):
            out.append(r)
            _log(f"  collect {i + 1}/{len(dps)} {r['dp_id']} "
                 f"M={len(r['rows'])} ({time.time() - t0:.1f}s)")
        return out


def cmd_collect(args) -> int:
    t0 = time.time()
    out_dir = Path(args.out)
    dps_payload = json.loads((out_dir / "dps.json").read_text(encoding="utf-8"))
    dps = dps_payload["dps"]
    if args.n_dp:
        dps = dps[: int(args.n_dp)]
    for dp in dps:
        dp["k"] = int(args.k)
    _log(f"collect: {len(dps)} 个 dp × M × K={args.k} ⇒ "
         f"≈{sum(len(d['actions']) for d in dps) * int(args.k)} 条 rollout；workers={args.workers}")
    res = run_dps(dps, int(args.workers))
    payload = {"meta": {**dps_payload["meta"],
                        "k": int(args.k), "workers": int(args.workers),
                        "collect_elapsed_s": round(time.time() - t0, 1)},
               "dps": res}
    p = out_dir / "rollouts.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    n_roll = sum(len(r["rows"]) * len(r["rows"][0]["G"]) for r in res if r["rows"])
    _log(f"collect 完成：{len(res)} dp / {n_roll} 条 rollout → {p} ({time.time() - t0:.1f}s)")
    return 0


def cmd_verify(args) -> int:
    """串并行对拍：同一批 dp 在 `workers=1` 与 `workers=2` 上跑，`G/dhp1/term` 必须逐位相同。"""
    out_dir = Path(args.out)
    dps_payload = json.loads((out_dir / "dps.json").read_text(encoding="utf-8"))
    n = int(args.verify_dps)
    dps = dps_payload["dps"][:n]
    for dp in dps:
        dp["k"] = int(args.k)
    _log(f"verify: {len(dps)} 个 dp，串行 vs {MAX_WORKERS} workers，K={args.k}")
    a = run_dps([dict(d) for d in dps], 1)
    b = run_dps([dict(d) for d in dps], MAX_WORKERS)
    bad = []
    for x, y in zip(a, b):
        if x["dp_id"] != y["dp_id"] or len(x["rows"]) != len(y["rows"]):
            bad.append((x["dp_id"], "rows 长度/顺序不同"))
            continue
        for rx, ry in zip(x["rows"], y["rows"]):
            for key in ("G", "dhp1", "term", "capped", "n_adv"):
                if rx[key] != ry[key]:
                    bad.append((x["dp_id"], f"{rx['label']}.{key} 不同"))
            for h in HORIZON_KEYS:
                if rx["gh"][h] != ry["gh"][h]:
                    bad.append((x["dp_id"], f"{rx['label']}.gh[{h}] 不同"))
    if bad:
        _log(f"❌ 对拍失败：{bad[:6]}")
        return 1
    _log(f"✓ 对拍通过：{len(a)} 个 dp × {sum(len(r['rows']) for r in a)} 动作 × "
         f"{args.k} 流，G/dhp1/G^H/term 逐位相同（串行 == {MAX_WORKERS} workers）")
    # ── clone 隔离：**直接断言**（不是间接推断）──
    from probe_rng_reseed import Replayer
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    dp0 = dps[0]
    rp = Replayer(int(dp0["seed"]))
    st = rp.state_at_decision(int(dp0["round"]), int(dp0["player"]))
    rng0 = int(st._g.get_rng_state())
    n_roll = 0
    for a0 in dp0["actions"]:
        op = (None if a0["op_type"] is None else
              Operation(OperationType(int(a0["op_type"])), int(a0["op_args"][0]),
                        int(a0["op_args"][1])))
        for k in range(int(args.k)):
            _rollout(st, int(dp0["player"]), op, derive_state(dp0["dp_id"], a0["label"], k))
            n_roll += 1
    rng1 = int(st._g.get_rng_state())
    if rng0 != rng1:
        _log(f"❌ clone 隔离失败：父状态 rng {rng0} → {rng1}（{n_roll} 条 rollout 之后）")
        return 1
    _log(f"✓ clone 隔离（直接断言）：{dp0['dp_id']} 上 {n_roll} 条 rollout 之后，"
         f"父状态 rng_state 仍是 {rng0}（set_rng_state 只作用在 clone 上）")
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 6. 分解：两因素（动作 × 随机流），按 dp 去主效应
# ══════════════════════════════════════════════════════════════════════════
def _two_way(G: np.ndarray) -> dict:
    """一个 dp 的两因素分解（G: (M,K)）。返回朴素三项 + 去偏的矩估计。"""
    M, K = G.shape
    m_a = G.mean(axis=1)
    S = float(np.var(m_a, ddof=0))               # 组间（朴素，含 σ²/K 上偏）
    N = float(np.mean(G.var(axis=1, ddof=0)))    # 组内
    V = float(G.var())                           # 总（恒等于 S+N）
    if M < 2:
        return {"M": M, "K": K, "S": 0.0, "N": N, "V": N, "ident": N - (S + N),
                "S_ub": 0.0, "sigma2": N * K / max(K - 1, 1), "share_naive": 0.0,
                "share_unbiased": 0.0, "m_a": m_a.tolist(), "var_ok": False}
    S1 = float(np.var(m_a, ddof=1))              # E[S1] = σ_α² + σ²/K
    sigma2 = N * K / max(K - 1, 1)               # E[N] = σ²(K-1)/K ⇒ 无偏 σ̂²
    S_ub = max(S1 - sigma2 / K, 0.0)             # 无偏 σ̂_α²（矩估计，负值截 0）
    raw_S_ub = S1 - sigma2 / K
    return {"M": M, "K": K, "S": S, "N": N, "V": V, "ident": float(V - (S + N)),
            "S1": S1, "sigma2": sigma2, "S_ub": S_ub, "S_ub_raw": raw_S_ub,
            "share_naive": float(S / V) if V > 0 else float("nan"),
            "share_unbiased": float(S_ub / (S_ub + sigma2)) if (S_ub + sigma2) > 0 else float("nan"),
            "m_a": m_a.tolist(), "var_ok": True}


def _grouped(m_a: np.ndarray, groups: np.ndarray) -> tuple:
    """动作集划成 2 组时的 nested 分解：`组间 + 组内 == Var_a(m_a)`（恒等）。"""
    M = len(m_a)
    mbar = float(m_a.mean())
    between = within = 0.0
    for g in np.unique(groups):
        idx = groups == g
        w = idx.sum() / M
        m_g = float(m_a[idx].mean())
        between += w * (m_g - mbar) ** 2
        within += w * float(np.var(m_a[idx], ddof=0))
    return float(between), float(within)


def _anova_f(G: np.ndarray) -> dict:
    """单 dp 的单因素 ANOVA：动作之间有没有超出流噪声的差异（F 检验）。"""
    M, K = G.shape
    if M < 2 or K < 2:
        return {"F": float("nan"), "df1": 0, "df2": 0, "p": float("nan"),
                "SSb": 0.0, "SSw": 0.0}
    m_a = G.mean(axis=1)
    SSb = float(K * ((m_a - m_a.mean()) ** 2).sum())
    SSw = float(((G - m_a[:, None]) ** 2).sum())
    df1, df2 = M - 1, M * (K - 1)
    if SSw <= 0:
        # 组内方差恰好为 0：SSb 也 0 ⇒ 全部相同，**不能**判显著（F 不可定义）
        Fi = float("inf") if SSb > 0 else float("nan")
        return {"F": Fi, "df1": df1, "df2": df2,
                "p": (0.0 if SSb > 0 else float("nan")), "SSb": SSb, "SSw": SSw}
    F = (SSb / df1) / (SSw / df2)
    p = float("nan")
    try:
        from scipy import stats
        p = float(stats.f.sf(F, df1, df2))
    except Exception:
        pass
    return {"F": float(F), "df1": df1, "df2": df2, "p": p, "SSb": SSb, "SSw": SSw}


def _qnet_analog(per: list) -> dict:
    """**不做 dp 去均值**时动作能解释多少（= `qnet_delta_hp` 的 `R²(A)` 同口径）。

    `qnet_delta_hp` 的 `R²(A)=+0.0001` 是"**把动作类 one-hot 回归到 Δhp，不加任何局面控制**"。
    那个 R² 的分母里含**跨局面方差**（不同局面的 Δhp 差得远），所以动作类天然解释不了多少。
    这里两个数并排给，才能把"我们的 20% 信号"和"他们的 1e-4"对上：

      · `R2_kind_global`   : 按 op 类型 one-hot，**不去 dp 均值**（≈ qnet 口径）
      · `R2_kind_within`   : 同上，但先在**每个 dp 内部**去均值（每 dp 内 kind 均值 vs dp 均值）
      · `R2_action_within` : 每个 (dp, 动作) 一格，去 dp 均值（含位置差异，本探针主口径）
    """
    vals, kinds, dpof = [], [], []
    for i, d in enumerate(per):
        G = np.asarray(d["G"], dtype=np.float64)
        for a, kd in enumerate(d["kinds"]):
            vals.extend(G[a].tolist())
            kinds.extend([kd] * G.shape[1])
            dpof.extend([i] * G.shape[1])
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return {}
    kinds = np.asarray(kinds)
    dpof = np.asarray(dpof)
    grand = float(v.mean())
    sst = float(((v - grand) ** 2).sum())

    def _between(y: np.ndarray, g: np.ndarray) -> float:
        ss = 0.0
        for u in np.unique(g):
            m = g == u
            ss += float(m.sum()) * (float(y[m].mean()) - grand) ** 2
        return ss

    out = {"Var_all_HP2": float(v.var()), "n_values": int(v.size),
           "R2_kind_global": _between(v, kinds) / sst if sst > 0 else float("nan")}
    # 逐 dp 去均值后再算 kind（between 只吃 dp 内的 kind 差异）
    ydm = np.empty_like(v)
    sst_in = 0.0
    for i in range(len(per)):
        m = dpof == i
        ydm[m] = v[m] - v[m].mean()
        sst_in += float((ydm[m] ** 2).sum())
    ss_kind_in = 0.0
    for u in np.unique(kinds):
        for i in range(len(per)):
            m = (kinds == u) & (dpof == i)
            if m.sum():
                ss_kind_in += float(m.sum()) * float(ydm[m].mean()) ** 2
    out["R2_kind_within"] = ss_kind_in / sst_in if sst_in > 0 else float("nan")
    # 主口径：每个 (dp, 动作) 一格，去 dp 均值
    ss_action_in = 0.0
    for i, d in enumerate(per):
        G = np.asarray(d["G"], dtype=np.float64)
        k = G.shape[1]
        m_a = G.mean(axis=1)
        ss_action_in += float(k) * float(((m_a - m_a.mean()) ** 2).sum())
    out["R2_action_within"] = ss_action_in / sst_in if sst_in > 0 else float("nan")
    out["frac_var_within_dp"] = sst_in / sst if sst > 0 else float("nan")
    return out


def analyze_dps(dps: list, key: str = "G", horizon: str | None = None) -> dict:
    """对一批 dp 做分解 + 分层。

    `key` ∈ {"G", "dhp1"}；`key="G"` 且给 `horizon`（"8"/"16"/"32"/"64"/"T"）时改用截断视界的
    `G^H`（同一个 rollout 里记的），用来回答"信号是否集中在短视界"。
    """
    def _vals(r):
        if key == "G" and horizon is not None:
            return r.get("gh", {}).get(str(horizon)) or []
        return r.get(key) or []

    per: list = []
    for dp in dps:
        rows = [r for r in dp["rows"] if len(_vals(r)) > 0]
        if not rows:
            continue
        G = np.asarray([_vals(r) for r in rows], dtype=np.float64)
        tw = _two_way(G)
        kinds = [r["kind"] for r in rows]
        op_types = [r["op_type"] for r in rows]
        m_a = np.asarray(tw["m_a"], dtype=np.float64)
        gb_build = np.asarray([1 if t == 11 else 0 for t in op_types])
        gb_light = np.asarray([1 if t == 21 else 0 for t in op_types])
        gb_hold = np.asarray([1 if t is None else 0 for t in op_types])
        grp = {}
        for tag, gv in (("build", gb_build), ("light", gb_light), ("hold", gb_hold)):
            if len(np.unique(gv)) == 2:
                between, within = _grouped(m_a, gv)
                grp[tag] = {"between": between, "within": within,
                            "n_group1": int((gv == 1).sum())}
        per.append({
            "dp_id": dp["dp_id"], "arm": dp["arm"], "seed": dp["seed"], "round": dp["round"],
            "player": dp["player"], "bucket": dp["bucket"], "kinds": kinds,
            "op_types": op_types, "labels": [r["label"] for r in rows],
            "G": G.tolist(), "diff_now": int(dp["diff_now"]),
            "capped_share": float(np.mean([x for r in rows for x in r["capped"]])),
            "term_share": float(np.mean([x for r in rows for x in r["term"]])),
            "n_adv_mean": float(np.mean([x for r in rows for x in r["n_adv"]])),
            "applied_share": float(np.mean([bool(x) for r in rows for x in r["applied"]
                                            if x is not None])) if any(
                x is not None for r in rows for x in r["applied"]) else float("nan"),
            "two_way": {k: tw[k] for k in ("M", "K", "S", "N", "V", "ident", "S1", "sigma2",
                                           "S_ub", "S_ub_raw", "share_naive", "share_unbiased",
                                           "var_ok", "m_a")},
            "grouped": grp, "anova": _anova_f(G),
        })
    out = _aggregate(per, key)
    out["horizon"] = str(horizon) if horizon is not None else (None if key == "dhp1" else "T")
    return out


def _nanmean(x) -> float:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(a.mean()) if a.size else float("nan")


def _share_of(subset: list, tag: str) -> dict:
    S = np.asarray([d["two_way"]["S"] for d in subset], dtype=np.float64)
    N = np.asarray([d["two_way"]["N"] for d in subset], dtype=np.float64)
    V = np.asarray([d["two_way"]["V"] for d in subset], dtype=np.float64)
    Sub = np.asarray([d["two_way"]["S_ub"] for d in subset], dtype=np.float64)
    Sraw = np.asarray([d["two_way"]["S_ub_raw"] for d in subset], dtype=np.float64)
    sig2 = np.asarray([d["two_way"]["sigma2"] for d in subset], dtype=np.float64)
    ok = V > 0
    out = {
        "tag": tag, "n_dp": len(subset), "n_dp_Vgt0": int(ok.sum()),
        "mean_M": float(np.mean([d["two_way"]["M"] for d in subset])) if subset else float("nan"),
        "mean_S": float(S.mean()) if len(S) else float("nan"),
        "mean_N": float(N.mean()) if len(N) else float("nan"),
        "mean_V": float(V.mean()) if len(V) else float("nan"),
        "mean_S_ub": float(Sub.mean()) if len(Sub) else float("nan"),
        "mean_sigma2": float(sig2.mean()) if len(sig2) else float("nan"),
        "n_S_ub_clipped": int((Sraw < 0).sum()),
        # ① 主读数：去偏后的"信号 / (信号+噪声)"，按 dp 先算再平均（每 dp 等权）
        "share_unbiased_mean": _nanmean([d["two_way"]["share_unbiased"] for d in subset])
        if subset else float("nan"),
        "share_unbiased_pooled": float(Sub.sum() / (Sub.sum() + sig2.sum()))
        if len(Sub) and (Sub.sum() + sig2.sum()) > 0 else float("nan"),
        # ② 对照：任务书字面的朴素口径
        "share_naive": float(S.sum() / V.sum()) if len(V) and V.sum() > 0 else float("nan"),
        "share_naive_mean": _nanmean([d["two_way"]["share_naive"] for d in subset])
        if subset else float("nan"),
        # ③ 噪声地板：纯噪声下朴素口径会读出 1/(1+K)
        "naive_noise_floor": float(1.0 / (1.0 + float(np.mean([d["two_way"]["K"] for d in subset]))))
        if subset else float("nan"),
        "ident_max_abs": float(max(abs(d["two_way"]["ident"]) for d in subset)) if subset else float("nan"),
        "mean_abs_capped": float(np.mean([d["capped_share"] for d in subset])) if subset else float("nan"),
        "mean_adv_rounds": float(np.mean([d["n_adv_mean"] for d in subset])) if subset else float("nan"),
        "mean_term_share": float(np.mean([d["term_share"] for d in subset])) if subset else float("nan"),
        "mean_applied_share": _nanmean([d["applied_share"] for d in subset]) if subset else float("nan"),
        "sd_signal_HP": float(np.sqrt(max(Sub.mean(), 0.0))) if len(Sub) else float("nan"),
        "sd_noise_HP": float(np.sqrt(max(sig2.mean(), 0.0))) if len(sig2) else float("nan"),
    }
    # 逐 dp 的分位（信号占比的异质性）
    sh = np.asarray([d["two_way"]["share_unbiased"] for d in subset
                     if np.isfinite(d["two_way"]["share_unbiased"])])
    if sh.size:
        out["share_unbiased_q"] = [float(np.percentile(sh, q)) for q in (10, 25, 50, 75, 90)]
        out["frac_dp_signal_pos"] = float(np.mean(
            [d["two_way"]["S_ub_raw"] > 0 for d in subset]))
    # ANOVA
    F = np.asarray([d["anova"]["F"] for d in subset if np.isfinite(d["anova"]["F"])])
    P = np.asarray([d["anova"]["p"] for d in subset if np.isfinite(d["anova"]["p"])])
    SSb = float(sum(d["anova"]["SSb"] for d in subset))
    SSw = float(sum(d["anova"]["SSw"] for d in subset))
    df1 = int(sum(d["anova"]["df1"] for d in subset))
    df2 = int(sum(d["anova"]["df2"] for d in subset))
    if df1 > 0 and df2 > 0 and SSw > 0:
        Fp = (SSb / df1) / (SSw / df2)
        pp = float("nan")
        try:
            from scipy import stats
            pp = float(stats.f.sf(Fp, df1, df2))
        except Exception:
            pass
        out["anova_pooled"] = {"F": float(Fp), "df1": df1, "df2": df2, "p": pp,
                               "eta2": float(SSb / (SSb + SSw))}
    if P.size:
        out["anova_frac_p05"] = float(np.mean(P < 0.05))
        out["anova_median_F"] = float(np.median(F)) if F.size else float("nan")
    # 分组（建塔 vs 其它 / 闪电 vs 其它 / HOLD vs 非 HOLD）
    for tag in ("build", "light", "hold"):
        sub = [d for d in subset if tag in d["grouped"]]
        if not sub:
            out[f"group_{tag}"] = {"n_dp": 0}
            continue
        b = np.asarray([d["grouped"][tag]["between"] for d in sub])
        w = np.asarray([d["grouped"][tag]["within"] for d in sub])
        v = np.asarray([d["two_way"]["V"] for d in sub])
        s = np.asarray([d["two_way"]["S"] for d in sub])
        out[f"group_{tag}"] = {
            "n_dp": len(sub), "mean_between": float(b.mean()), "mean_within": float(w.mean()),
            "mean_V": float(v.mean()), "mean_S": float(s.mean()),
            "between_over_V": float(b.mean() / v.mean()) if v.mean() > 0 else float("nan"),
            "within_over_V": float(w.mean() / v.mean()) if v.mean() > 0 else float("nan"),
            "between_share_of_signal": float(b.sum() / s.sum()) if s.sum() > 0 else float("nan"),
            "n_group1_mean": float(np.mean([d["grouped"][tag]["n_group1"] for d in sub])),
        }
    # 逐类（按 op 类型）对比：c_a = m_a − m̄
    by_kind: dict = {}
    for d in subset:
        m_a = np.asarray(d["two_way"]["m_a"], dtype=np.float64)
        if m_a.size < 2:
            continue
        mbar = m_a.mean()
        noise_sd = float(np.sqrt(max(d["two_way"]["sigma2"], 1e-12)))
        for i, kd in enumerate(d["kinds"]):
            e = by_kind.setdefault(kd, {"n": 0, "c": [], "z": [], "G": []})
            e["n"] += 1
            e["c"].append(float(m_a[i] - mbar))
            e["z"].append(float((m_a[i] - mbar) / noise_sd))
            e["G"].append(float(m_a[i]))
    out["by_kind"] = {
        kd: {"n": v["n"], "mean_c_HP": float(np.mean(v["c"])),
             "mean_abs_c_HP": float(np.mean(np.abs(v["c"]))),
             "median_abs_c_HP": float(np.median(np.abs(v["c"]))),
             "mean_z": float(np.mean(v["z"])),
             "mean_abs_z": float(np.mean(np.abs(v["z"]))),
             "mean_m_a_HP": float(np.mean(v["G"]))}
        for kd, v in sorted(by_kind.items())
    }
    return out


def _aggregate(per: list, key: str) -> dict:
    out: dict = {"key": key, "n_dp": len(per), "per_dp": per}
    out["qnet_analog"] = _qnet_analog(per)
    out["ALL"] = _share_of(per, "ALL")
    arms = sorted({d["arm"] for d in per})
    for arm in arms:
        out[f"arm_{arm}"] = _share_of([d for d in per if d["arm"] == arm], f"arm={arm}")
    if len(arms) > 1:
        # 主样本单独再按分层跑（补充臂是"按闪电筛过"的，不与主样本混合出分层）
        per_main = [d for d in per if d["arm"] == "main"]
    else:
        per_main = per
    out["buckets"] = {b: _share_of([d for d in per_main if d["bucket"] == b], b)
                      for b in sorted({d["bucket"] for d in per_main})}
    out["seats"] = {f"p{p}": _share_of([d for d in per_main if d["player"] == p], f"p{p}")
                    for p in sorted({d["player"] for d in per_main})}
    out["buckets_x_seat"] = {}
    for b in sorted({d["bucket"] for d in per_main}):
        for p in (0, 1):
            sub = [d for d in per_main if d["bucket"] == b and d["player"] == p]
            if sub:
                out["buckets_x_seat"][f"{b}|p{p}"] = _share_of(sub, f"{b}|p{p}")
    # 按座位聚合（主 + 补充都算）
    out["seats_all"] = {f"p{p}": _share_of([d for d in per if d["player"] == p], f"p{p}")
                        for p in sorted({d["player"] for d in per})}
    # "去掉闪电"的对照：信号是不是全靠闪电那一刀？
    out["no_light"] = _share_of([d for d in per if "LIGHT" not in d["kinds"]], "no_light")
    out["with_light"] = _share_of([d for d in per if "LIGHT" in d["kinds"]], "with_light")
    out["main_no_light"] = _share_of(
        [d for d in per_main if "LIGHT" not in d["kinds"]], "main_no_light")
    return out


def _bootstrap(per: list, n_boot: int, seed: int) -> dict:
    """按 dp 重抽样的 bootstrap（2000 次）：主读数（去偏信号占比）的 95%CI。"""
    if len(per) < 3:
        return {}
    rng = np.random.default_rng(int(seed))
    n = len(per)
    S = np.asarray([d["two_way"]["S_ub_raw"] for d in per], dtype=np.float64)
    sig2 = np.asarray([d["two_way"]["sigma2"] for d in per], dtype=np.float64)
    S_n = np.asarray([d["two_way"]["S"] for d in per], dtype=np.float64)
    V = np.asarray([d["two_way"]["V"] for d in per], dtype=np.float64)
    ratio = np.asarray([d["two_way"]["share_unbiased"] for d in per], dtype=np.float64)
    bt = np.full((n_boot, 3), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            s = np.clip(S[idx].sum(), 0.0, None)
            g = sig2[idx].sum()
            bt[b, 0] = s / (s + g) if (s + g) > 0 else np.nan
            rr = ratio[idx]
            rr = rr[np.isfinite(rr)]
            if rr.size:
                bt[b, 1] = float(rr.mean())
            bt[b, 2] = S_n[idx].sum() / V[idx].sum() if V[idx].sum() > 0 else np.nan
    ci = {}
    for j, nm in enumerate(("share_unbiased_pooled", "share_unbiased_mean", "share_naive")):
        col = bt[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            ci[nm] = [float("nan"), float("nan")]
            continue
        ci[nm] = [float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5))]
    return {"n_boot": int(n_boot), "ci": ci}


# ══════════════════════════════════════════════════════════════════════════
# 7. analyze / report
# ══════════════════════════════════════════════════════════════════════════
def _analyze_finish(args, out_dir: Path, payload: dict, dps: list, meta: dict) -> int:
    res_g = analyze_dps(dps, "G")
    res_d = analyze_dps(dps, "dhp1")
    for res in (res_g, res_d):
        res["bootstrap"] = _bootstrap(res["per_dp"], int(args.boot), int(args.split_seed))
        res["bootstrap_by_arm"] = {}
        res["bootstrap_by_bucket"] = {}
        res["bootstrap_by_seat"] = {}
        for arm in sorted({d["arm"] for d in res["per_dp"]}):
            sub = [d for d in res["per_dp"] if d["arm"] == arm]
            res["bootstrap_by_arm"][arm] = _bootstrap(sub, int(args.boot), int(args.split_seed))
            for p in (0, 1):
                s2 = [d for d in sub if d["player"] == p]
                if len(s2) >= 3:
                    res["bootstrap_by_seat"][f"arm={arm}|p{p}"] = _bootstrap(
                        s2, int(args.boot), int(args.split_seed))
        for b in sorted({d["bucket"] for d in res["per_dp"]}):
            s3 = [d for d in res["per_dp"] if d["bucket"] == b and d["arm"] == "main"]
            if len(s3) >= 3:
                res["bootstrap_by_bucket"][b] = _bootstrap(s3, int(args.boot), int(args.split_seed))
        res["bootstrap_no_light"] = _bootstrap(
            [d for d in res["per_dp"] if "LIGHT" not in d["kinds"]], int(args.boot),
            int(args.split_seed))
    out = {"meta": meta, "G": res_g, "dhp1": res_d}
    # 视界扫描：同一个 rollout 里按 H 截断，看"信号是否集中在短视界"
    out["horizon_scan"] = {}
    for h in HORIZON_KEYS:
        rh = analyze_dps(dps, "G", horizon=h)
        out["horizon_scan"][h] = {"ALL": rh["ALL"], "arm_main": rh["arm_main"],
                                  "no_light": rh["no_light"],
                                  # 该视界上"游戏在 H 回合内就结束了"的 dp 占比（G^H 被终端值截断）
                                  "frac_trunc": float(np.mean(
                                      [d["n_adv_mean"] < float(h) for d in rh["per_dp"]]))
                                  if h != "T" else 0.0}
    sp = out_dir / "survey.json"
    if sp.exists():
        out["survey"] = json.loads(sp.read_text(encoding="utf-8"))
    (out_dir / "decomp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    md = render_report(out)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    _log(f"analyze 完成 → {out_dir / 'decomp.json'} / report.md")
    return 0


def _f(x, nd=4) -> str:
    if x is None:
        return "—"
    try:
        if not np.isfinite(x):
            return "—"
    except TypeError:
        return "—"
    return f"{x:.{nd}f}"


def _pct(x, nd=3) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{100 * x:.{nd}f}%"


def _signal_row(name: str, r: dict) -> str:
    return (f"| {name} | {r['n_dp']} | {_f(r['mean_M'], 2)} | {_pct(r['share_unbiased_pooled'])} "
            f"| **{_pct(r['share_unbiased_mean'])}** | {_pct(r['share_naive'])} "
            f"| {_f(r['mean_S_ub'], 3)} | {_f(r['mean_sigma2'], 3)} "
            f"| {_f(r['sd_signal_HP'], 2)} | {_f(r['sd_noise_HP'], 2)} |")


def render_report(out: dict) -> str:
    m = out["meta"]
    L: list = []
    L.append("## 动作 × 随机流 两因素分解（机器生成，直接可贴）\n")
    L.append(f"dp 数 = **{out['G']['n_dp']}**；K = {m['k']}；M 目标 = {m['m_target']}；"
             f"MIN_LEGAL = {m['min_legal']}；撞上限 = 推进满 {MAX_ROUNDS} 回合仍非终局。\n")
    sv = out.get("survey")
    if sv:
        L.append("### 前置 survey：#合法类（round 100–400，两座位，"
                 f"{sv['n_games']} 局 / {sv['n_dp']} 个 dp）\n")
        L.append("| 判据 | 值 |")
        L.append("|---|---|")
        L.append(f"| #合法类（不含 HOLD）分位 1/5/10/25/50/75/90/99 | "
                 f"{[round(x, 1) for x in sv['legal_quantiles']]} |")
        for t, v in sv["P_geom"].items():
            L.append(f"| P(#合法类 ≥ {t}) | {_pct(v)} |")
        L.append(f"| 闪电可放（cd==0 ∧ coins≥90） | {_pct(sv['P_light'])} "
                 f"（≥6 合法类的 dp 里 {_pct(sv['P_light_given_ge6'])}） |")
        L.append(f"| 建塔类（类 0）可放 | {_pct(sv['P_build'])} "
                 f"（≥6 合法类的 dp 里 {_pct(sv['P_build_given_ge6'])}） |")
        L.append(f"| coins 分位 5/25/50/75/95 | {[round(x, 1) for x in sv['coins_quantiles']]} |")
        L.append("")
    for key, title in (("G", "γ=1 的 MC 回报 G（到终局）"), ("dhp1", "单步 Δhp（1 回合奖励）")):
        r = out[key]
        L.append(f"### {title}\n")
        L.append("| 分层 | n_dp | 平均 M | 信号占比(pooled) | **信号占比(逐dp均值)** | 朴素占比(有偏) "
                 "| 信号 Var(HP²) | 噪声 Var(HP²) | 信号 sd(HP) | 噪声 sd(HP) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        rows = [("ALL", r["ALL"])]
        for arm in sorted(k for k in r if k.startswith("arm_")):
            rows.append((arm[4:], r[arm]))
        for b in r["buckets"]:
            rows.append((f"round {b}", r["buckets"][b]))
        for s in r["seats"]:
            rows.append((f"座位 {s}", r["seats"][s]))
        for kk, vv in r.get("buckets_x_seat", {}).items():
            rows.append((f"round {kk}", vv))
        for nm in ("no_light", "with_light", "main_no_light"):
            if nm in r:
                rows.append((f"[对照] {nm}", r[nm]))
        for name, rr in rows:
            L.append(_signal_row(name, rr))
        L.append("")
        if r.get("bootstrap_by_bucket"):
            L.append("- 分桶 bootstrap 95%CI（`pooled`）：" + "；".join(
                f"`{b}` {[round(x, 4) for x in (v.get('ci') or {}).get('share_unbiased_pooled', [])]}"
                for b, v in r["bootstrap_by_bucket"].items()))
        if key == "G" and sv:
            # 全体决策点口径：不可选的 dp 上"换动作"什么都没换 ⇒ 动作方差恒 0
            p_ge6 = float(sv["P_geom"].get("6", 0.0))
            sh = r["ALL"]["share_unbiased_pooled"]
            L.append(f"- **全体决策点口径（近似）**：survey 里 `P(#合法类≥6) = {_pct(p_ge6)}`；"
                     f"剩下 {_pct(1 - p_ge6)} 的 dp 只有 HOLD（或 HOLD+降级）可放 ⇒ 动作方差恒 0。"
                     f"于是「随便抽一个决策点」的信号占比 ≈ {_pct(p_ge6)} × {_pct(sh)} = "
                     f"**{_pct(p_ge6 * sh) if np.isfinite(sh) else '—'}**"
                     f"（近似：不可选 dp 上 M 不足、不进本探针样本）。")
            L.append("")
        if r.get("bootstrap"):
            ci = r["bootstrap"]["ci"]
            L.append(f"- bootstrap（按 dp，{r['bootstrap']['n_boot']} 次）："
                     f"`pooled` 95%CI {[round(x, 4) for x in ci['share_unbiased_pooled']]}；"
                     f"`逐dp均值` 95%CI {[round(x, 4) for x in ci['share_unbiased_mean']]}；"
                     f"`朴素` 95%CI {[round(x, 4) for x in ci['share_naive']]}")
        a = r["ALL"]
        L.append(f"- 逐 dp 信号占比分位（10/25/50/75/90）：{a.get('share_unbiased_q')}；"
                 f"信号 >0 的 dp 占比 = {_pct(a.get('frac_dp_signal_pos', float('nan')), 1)}"
                 f"（去偏前 `S_ub_raw<0` 被截断 {a['n_S_ub_clipped']}/{a['n_dp']} 个）")
        L.append(f"- 噪声地板（纯噪声下朴素口径会读出）= {_pct(a['naive_noise_floor'])}；"
                 f"恒等式 `V−(S+N)` 最大绝对残差 = {a['ident_max_abs']:.3e}")
        an = a.get("anova_pooled")
        if an:
            L.append(f"- pooled ANOVA：F={an['F']:.3f} (df {an['df1']},{an['df2']}) "
                     f"p={an['p']:.3g} η²={an['eta2']:.5f}；逐 dp F>p0.05 的占比 = "
                     f"{_pct(a.get('anova_frac_p05', float('nan')), 1)}")
        L.append(f"- 撞上限比例（rollout 平均）= {_pct(a['mean_abs_capped'], 2)}；"
                 f"自然终局比例 = {_pct(a['mean_term_share'], 2)}；"
                 f"平均推进回合数 = {_f(a.get('mean_adv_rounds'), 1)}")
        L.append(f"- 落子生效比例（`applied`，非 HOLD 动作）= {_pct(a['mean_applied_share'], 2)}")
        L.append("")
        # 按类分组
        L.append(f"#### 按类：nested 分解（{title}）\n")
        L.append("| 切法 | n_dp | 组间/总 | 组内/总 | 组间占信号 | 各 dp 组1 平均个数 |")
        L.append("|---|---|---|---|---|---|")
        for tag, nm in (("build", "建塔(op=11) vs 其它"), ("light", "闪电(op=21) vs 其它"),
                        ("hold", "HOLD vs 非 HOLD")):
            g = a.get(f"group_{tag}") or {}
            if not g or not g.get("n_dp"):
                L.append(f"| {nm} | 0 | — | — | — | — |")
                continue
            L.append(f"| {nm} | {g['n_dp']} | {_pct(g['between_over_V'])} | "
                     f"{_pct(g['within_over_V'])} | {_pct(g['between_share_of_signal'], 1)} | "
                     f"{_f(g['n_group1_mean'], 2)} |")
        L.append("")
        L.append(f"#### 逐 op 类型对比（{title}）：`c_a = m_a − m̄`（m̄ = 该 dp 的动作均值）\n")
        L.append("| op 类型 | n | mean c (HP) | mean abs c (HP) | median abs c | mean abs z (c/噪声sd) |")
        L.append("|---|---|---|---|---|---|")
        for kd, v in a.get("by_kind", {}).items():
            L.append(f"| {kd} | {v['n']} | {v['mean_c_HP']:+.3f} | {v['mean_abs_c_HP']:.3f} | "
                     f"{v['median_abs_c_HP']:.3f} | {v['mean_abs_z']:.3f} |")
        L.append("")
    # 视界扫描
    hs = out.get("horizon_scan") or {}
    if hs:
        L.append("### 视界扫描：信号是否集中在短视界（同一批 rollout 里按 H 截断）\n")
        L.append("`G^H = diff@H − diff_now`。若出现「1~5%」那种情形，这一栏决定 γ / 截断；"
                 "**信号随 H 单调长起来 ⇒ 反对截断、支持 γ=1**。\n")
        L.append("| 视界 H | 信号占比 ALL | 信号占比 main | 信号占比 main(去闪电) "
                 "| 信号 sd ALL (HP) | 噪声 sd ALL (HP) | Var(G^H) ALL (HP²) | 提前终局占比 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for h in HORIZON_KEYS:
            v = hs.get(h) or {}
            a, mn, nl = v.get("ALL") or {}, v.get("arm_main") or {}, v.get("no_light") or {}
            L.append(f"| {'终局 T' if h == 'T' else 'H=' + h} | {_pct(a.get('share_unbiased_pooled'))} "
                     f"| {_pct(mn.get('share_unbiased_pooled'))} | {_pct(nl.get('share_unbiased_pooled'))} "
                     f"| {_f(a.get('sd_signal_HP'), 2)} | {_f(a.get('sd_noise_HP'), 2)} "
                     f"| {_f(a.get('mean_V'), 3)} | {_pct(v.get('frac_trunc'), 1)} |")
        L.append("")
    # 与 qnet 同口径对照
    L.append("### 与 `qnet_delta_hp` 的 `R²(A)=+0.0001` 同口径对照\n")
    L.append("同一个量换三种分母/口径。`qnet` 的 `R²(A)` 是**不去局面主效应**的 one-hot 回归，"
             "分母含跨局面方差 ⇒ 天然很小；本探针主口径先按 dp 去均值。\n")
    L.append("| 口径 | G（到终局） | 单步 Δhp |")
    L.append("|---|---|---|")
    qg, qd = out["G"].get("qnet_analog") or {}, out["dhp1"].get("qnet_analog") or {}
    for kk, nm in (("R2_kind_global", "`R²_kind_global`（按 op 类型，**不去 dp 均值** ≈ qnet 口径）"),
                   ("R2_kind_within", "`R²_kind_within`（按 op 类型，去 dp 均值）"),
                   ("R2_action_within", "`R²_action_within`（每 (dp,动作) 一格，含位置；= 本探针主口径的朴素版）"),
                   ("frac_var_within_dp", "对照：局内方差占全部方差的比例")):
        L.append(f"| {nm} | {_pct(qg.get(kk), 4)} | {_pct(qd.get(kk), 4)} |")
    L.append(f"| 全部格子 Var | {_f(qg.get('Var_all_HP2'), 4)} HP² | "
             f"{_f(qd.get('Var_all_HP2'), 4)} HP² |")
    L.append("")
    # 上限 / 规模
    L.append("### 规模与卫生\n")
    L.append("| 量 | 值 |")
    L.append("|---|---|")
    n_roll = sum(len(d["G"]) * len(d["G"][0]) for d in out["G"]["per_dp"] if d["G"])
    L.append(f"| rollout 总数 | {n_roll} |")
    L.append(f"| dp 数（主/补充） | {sum(1 for d in out['G']['per_dp'] if d['arm'] == 'main')} / "
             f"{sum(1 for d in out['G']['per_dp'] if d['arm'] != 'main')} |")
    L.append(f"| scan 耗时 | {m.get('elapsed_s')} s |")
    L.append(f"| collect 耗时 | {m.get('collect_elapsed_s')} s |")
    L.append("")
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
# 8. CLI
# ══════════════════════════════════════════════════════════════════════════
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="动作×随机流 两因素分解（PPO 可行性闸门）")
    ap.add_argument("--mode", default="all",
                    choices=["scan", "collect", "analyze", "all", "survey", "verify"])
    ap.add_argument("--dump", default=str(DATA_DIR))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=1, help=f"1..{MAX_WORKERS}（任务书：进程 ≤2）")
    ap.add_argument("--k", type=int, default=K_STREAMS, help="每个 (dp, 动作) 的随机流条数")
    ap.add_argument("--min-legal", type=int, default=MIN_LEGAL, help="#合法类下限（凑不满动作集的 dp 直接跳过）")
    ap.add_argument("--n-dp", type=int, default=0, help="只跑前 N 个 dp（冒烟用；0 = 全部）")
    ap.add_argument("--no-supp", action="store_true", help="不跑补充臂（闪电可放）")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap 次数（按 dp）")
    ap.add_argument("--split-seed", type=int, default=20261117)
    ap.add_argument("--verify-dps", type=int, default=3, help="--mode verify 用几个 dp")
    ap.add_argument("--survey-games", type=int, default=40,
                    help="--mode survey 扫多少局（每局 round 100–400 × 两座位）")
    return ap


def main() -> int:
    _setup_paths()
    args = build_parser().parse_args()
    if args.workers > MAX_WORKERS:
        _log(f"⚠️ --workers {args.workers} > {MAX_WORKERS} ⇒ 夹到 {MAX_WORKERS}（任务书：进程 ≤2）")
        args.workers = MAX_WORKERS
    torch_threads = os.environ.setdefault("AZAI_TORCH_THREADS", "1")
    _log(f"mode={args.mode} out={args.out} workers={args.workers} k={args.k} "
         f"min_legal={args.min_legal} torch_threads={torch_threads}")
    if args.mode in ("survey", "all"):
        rc = cmd_survey(args)
        if rc or args.mode == "survey":
            return rc
    if args.mode in ("scan", "all"):
        rc = cmd_scan(args)
        if rc or args.mode == "scan":
            return rc
    if args.mode in ("collect", "all"):
        rc = cmd_collect(args)
        if rc or args.mode == "collect":
            return rc
    if args.mode in ("analyze", "all"):
        return _cmd_analyze(args)
    if args.mode == "verify":
        return cmd_verify(args)
    return 0


def _cmd_analyze(args) -> int:
    out_dir = Path(args.out)
    payload = json.loads((out_dir / "rollouts.json").read_text(encoding="utf-8"))
    dps = payload["dps"]
    meta = payload["meta"]
    _log(f"analyze: {len(dps)} 个 dp；K={meta['k']}")
    return _analyze_finish(args, out_dir, payload, dps, meta)


def cmd_survey(args) -> int:
    """#合法类 的分布 —— 决定「**多少决策点真的有得选**」，这是本探针最便宜的一条结论。

    在固定置换的前 `--survey-games` 局上，逐回合看 round 100–400 的**两个座位**：
    数 `make_class_mask` 里合法类有几个（HOLD 不算），同时记 coins / 建塔 / 闪电是否可放。
    结果落 `survey.json`（scan 不重复做这件事）。
    """
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_engine(verbose=True)
    from probe_rng_reseed import Replayer
    from my_ai.decoder import make_class_mask, make_position_masks

    order = _game_index("main")[: int(args.survey_games)]
    rows: list = []
    for gi, seed in enumerate(order):
        rp = Replayer(seed)
        cur = rp.st
        total = int(rp.rounds)
        for r in range(0, min(total, 401)):
            if cur.terminal:
                break
            if r >= 100:
                for pl in (0, 1):
                    st = cur
                    if pl == 1:                       # p1 的决策点在 p0 落子之后
                        from probe_rng_reseed import _rec_ops
                        rec = rp.by_round.get(r)
                        if rec is None:
                            continue
                        st = cur.clone()
                        ops0 = _rec_ops(rec, 0)
                        if ops0:
                            st.apply_operation_list(0, ops0)
                    pm = make_position_masks(st, pl, intent_decoding=False)
                    cm = make_class_mask(st, pl, position_mask=pm)
                    rows.append({"seed": int(seed), "round": int(r), "player": int(pl),
                                 "n_legal": int(cm[:23].sum()),
                                 "light": bool(cm[CLASS_LIGHT]), "build": bool(cm[CLASS_BUILD]),
                                 "coins": int(st.coins[pl]),
                                 "n_tower": int(len(st.towers_of(pl)))})
            _advance_replay(rp, cur, r)
        if (gi + 1) % 10 == 0:
            print(f"[avd]   … {gi + 1}/{len(order)} 局，{len(rows)} 个 dp，"
                  f"{time.time() - t0:.0f}s", flush=True)
    L = np.asarray([x["n_legal"] for x in rows], dtype=np.int64)
    coins = np.asarray([x["coins"] for x in rows], dtype=np.int64)
    rd = np.asarray([x["round"] for x in rows], dtype=np.int64)
    if L.size == 0:
        raise SystemExit("[avd] survey 没扫到任何 dp")
    out = {
        "n_games": len(order), "n_dp": int(L.size),
        "legal_quantiles": [float(x) for x in np.percentile(L, [1, 5, 10, 25, 50, 75, 90, 99])],
        "P_geom": {str(t): float((L >= t).mean()) for t in (2, 3, 4, 5, 6, 8, 16)},
        "n_ge6": int((L >= 6).sum()), "n_ge2": int((L >= 2).sum()),
        "P_light": float(np.mean([x["light"] for x in rows])),
        "P_build": float(np.mean([x["build"] for x in rows])),
        "P_light_given_ge6": float(np.mean([x["light"] for x in rows if x["n_legal"] >= 6])),
        "P_build_given_ge6": float(np.mean([x["build"] for x in rows if x["n_legal"] >= 6])),
        "coins_quantiles": [float(x) for x in np.percentile(coins, [5, 25, 50, 75, 95])],
        "coins_median_ge6": float(np.median(coins[L >= 6])) if (L >= 6).any() else float("nan"),
        "round_median_ge6": float(np.median(rd[L >= 6])) if (L >= 6).any() else float("nan"),
        "n_legal_hist": {str(k): int(v) for k, v in
                         zip(*np.unique(np.minimum(L, 20), return_counts=True))},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "survey.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    _log(f"survey: {out['n_dp']} 个 dp（{out['n_games']} 局）→ {out_dir / 'survey.json'}")
    _log(f"  #合法类 分位 {out['legal_quantiles']}")
    for t, v in out["P_geom"].items():
        _log(f"  P(#合法类 >= {t:>2s}) = {v:.4f}")
    _log(f"  闪电可放 {out['P_light']:.4f}（≥6 合法类的 dp 里 {out['P_light_given_ge6']:.4f}）；"
         f"建塔类可 {out['P_build']:.4f}（≥6 里 {out['P_build_given_ge6']:.4f}）")
    return 0



if __name__ == "__main__":
    sys.exit(main())
