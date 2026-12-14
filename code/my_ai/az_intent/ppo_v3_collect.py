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

## **M13**：预分配 buffer（`--buffer-mode prealloc`）+ 可选 board fp16

* **为什么**：`rows_to_buffer` 的 `np.stack` 在组装时**又拷一份整表**（board 占 99%）⇒
  128 局/iter（68k 决策、buffer 4.3 GB）时 RSS 峰值 8.7–13 GB ⇒ 换页、iter 85 s → >8 min。
* **怎么做**（`ResidentPool.collect_prealloc`，两阶段）：
  1. `_collect_play`：worker 打局，rows **留在 worker 进程**里，只回传 `(每局 n_rows, stats)`；
  2. 主进程按 `Σn_rows` **一次性**分配（`column_plan` 布局；默认 `SharedMemory` 页文件后备，
     **不占物理页**），这一块内存**就是**最终 buffer，不再有"组装"这一步；
  3. `_collect_dump`：worker attach 同一段，把**自己那几局的行逐行 memcpy 进去**，
     每写完一局立刻 `pop` 掉该局 rows ⇒ 任何时候 board 只有 **1 份**（+ 一局在飞）。
  `ipc="stream"` 回退：worker 分块回传 rows，主进程 `imap_unordered` **回来一块立刻写进预分配
  数组并释放临时对象**（峰值 2×，仍比 `np.stack` 路径省一半）。
* **board fp16**（`--board-dtype fp16`，默认 fp32）：**必须在编码时量化**（P2 的教训）——
  `quantize_board()` 给出 `(存储用 fp16, 前向用 fp16→fp32)`，rollout 前向与 update 前向吃**同一份
  量化后的值**；buffer 存 fp16，update 侧 `Policy.forward` 里 `as_tensor(dtype=float32)` 抬回
  fp32 ⇒ 计算全程 fp32（不用 autocast / GradScaler）。
* **等价性**：`rows_to_buffer`（copy，`np.stack`）与 `rows_to_buffer_prealloc` 对同一批 rows
  产出**逐位相同**的列（T21）；运行期还有 `--prealloc-verify` 的**指纹核对**（写进去的切片
  与 worker 的行逐字节比对），抓的是"偏移写错"这类真风险。
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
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
    AuxReward, BOARD_SHAPE, Policy, RolloutBuffer, aux_lambda, board_np_dtype,
    masked_log_softmax)
from my_ai.az_intent.ppo_v3_pos import (     # noqa: E402 —— 位置层/可用集/引擎红线（M0）
    BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS, NUM_CLASSES, assert_cpp_engine, available_classes,
    class_semantics, engine_tag, macro_classes, step_decision)
from my_ai.az_intent import live_progress  # noqa: E402,F401 —— 采样实时进度（<run>/live.json）
from my_ai.az_intent.quiet_future_obs import HORIZON, encode_quiet_future_fp16

# ─── 常量 ───────────────────────────────────────────────────────────────────
MAX_WORKERS = 8               # 仓库铁律：总进程 ≤ 16 ⇒ workers ≤ 8（训练/评估不叠加）
PROC_LIMIT = 16
ACC_ENV = "AZAI_PPO_V3_COLLECT_ACC"      # 0 = 不记 per-decision 计时列（省 ~1% 内存）
#: **B（2026-11-21）**：升级跳转直方图开关。`--no-upg-hist` ⇒ 设成 "0"，train.jsonl 的键集合不变。
#: 为什么需要它：24 类空间里**没有** `BASIC→PRODUCER` 的独立通道（15 个升级槽 vs 16 个升级跳转），
#: 它被 `ppo_v3_pos.tower_type_to_class()` 并进类 13 ⇒ 只看 `class_hist` 的 13 分不清
#: "造生产塔（一级，60 金）"和"生产塔升级（二级，200 金）"。这里直接记 `(父塔型, 子塔型)`，
#: 从下个 run 起训练侧也能精确拆开。**只统计，不改任何行为。**
UPG_HIST_ENV = "AZAI_UPG_HIST"
_UPG_OFF = ("", "0", "off", "false", "no")


def upg_hist_enabled() -> bool:
    """读一次 env（worker 由 spawn 从主进程继承 ⇒ `--no-upg-hist` 对所有 worker 生效）。"""
    return str(os.environ.get(UPG_HIST_ENV, "1")).strip().lower() not in _UPG_OFF


# ─── **coin shaping**（2026-11-27：奖励"攒钱"而不是"花钱的动作"）────────────────────────
#   `r_shape(t) = β_c · min(1, coins_t / target) · 1[场上至少一座 L1+ 塔]`，**逐决策点稠密**。
#   为什么：`n_avail(SNIPER)` 的瓶颈是"有 QUICK 塔 ∧ 200 币"的交集（E30c：`n_avail(5)`=5201
#   但 `n_avail(8)`=11），而动作稀有度奖励奖励的是**花钱**动作（L2/EMP/偏转）⇒ 越奖越穷。
COIN_SHAPE_ENV = "AZAI_PPO_V3_COIN_SHAPE_BETA"
COIN_SHAPE_TARGET_ENV = "AZAI_PPO_V3_COIN_SHAPE_TARGET"
COIN_SHAPE_MINLVL_ENV = "AZAI_PPO_V3_COIN_SHAPE_MIN_LEVEL"


def coin_shape_params() -> tuple[float, float, int]:
    """`(β_c, target, min_level)`；`β_c <= 0` ⇒**整块不执行**（逐位不变）。"""
    try:
        beta = float(os.environ.get(COIN_SHAPE_ENV, "0") or 0.0)
    except ValueError:
        beta = 0.0
    try:
        target = float(os.environ.get(COIN_SHAPE_TARGET_ENV, "200") or 200.0)
    except ValueError:
        target = 200.0
    try:
        min_lvl = int(os.environ.get(COIN_SHAPE_MINLVL_ENV, "1") or 1)
    except ValueError:
        min_lvl = 1
    if target <= 0.0:
        target = 200.0
    return (beta, target, min_lvl)


def coin_shape_reward(coins: float, n_towers_l1: int, *, beta: float, target: float) -> float:
    """**纯函数**（便于单测）：`β · min(1, coins/target) · 1[至少一座 L1+ 塔]`。

    边界：`coins ≤ 0 ⇒ 0`；`coins ≥ target ⇒ β`；**无塔 ⇒ 0**（哪怕钱很多）。
    """
    b = float(beta)
    if b <= 0.0 or int(n_towers_l1) <= 0:
        return 0.0
    c = float(coins)
    if c <= 0.0:
        return 0.0
    return float(b * min(1.0, c / float(target)))

DEFAULT_MAX_ROUNDS = 512
PAYLOAD_FORMAT = "ppo_v3_policy/1"
#: **M13**：buffer 组装模式（`prealloc` = 两阶段预分配；`copy` = M12 的 np.stack 旧路径）
BUFFER_MODES = ("copy", "prealloc")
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
    arch = str(getattr(policy, "arch", "bb"))
    if arch == "hybrid":
        return 42
    if arch == "small":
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


# ─── 0.5 **M13**：列布局 / 预分配 / 量化 / 指纹 ─────────────────────────────
#: 非 board 列的 numpy dtype（board 由 `--board-dtype` 决定）
COLUMN_NP_DTYPES = {"stats": "float32", "player": "int64", "seat": "int64",
                    "macro_id": "int64", "avail_mask": "bool", "logp_old": "float32",
                    "reward": "float64", "round": "int64", "game_id": "int64",
                    "q_center": "float64", "future_board": "float16",
                    "future_stats": "float16", "future_valid": "bool"}
COLUMN_ALIGN = 64          # 每列起点按 64 B 对齐（SIMD/cache 友好；也让偏移好读）


def quantize_board(board: Any, board_dtype: str = "fp32") -> tuple[np.ndarray, np.ndarray]:
    """**P2 的正解**：编码完立刻量化，返回 `(存储用数组, 前向要吃的数组)`。

    * `board_dtype="fp32"` ⇒ 原样返回（零拷贝，与 M12 行为逐位相同）；
    * `board_dtype="fp16"` ⇒ 存 `float16`、前向吃 `float16.astype(float32)` —— 后者与 update 侧
      `Policy.forward` 里 `as_tensor(fp16_col, dtype=float32)` 的值**逐位相同**（fp16→fp32 是精确转换）
      ⇒ rollout 的 `logp_old` 与 update 重算的 logp 同源 ⇒ `ratio@epoch0` 仍然 = 1。

    ⚠️ **禁止**"存 fp16、rollout 用 fp32 前向"：那样 `logp_old` 是 fp32 算的、update 是 fp16 抬回来
    的值算的 ⇒ 差 ~1e-3，`ratio@epoch0` 直接过不了 1e-5 闸门（P2 踩过）。
    """
    b32 = np.asarray(board, dtype=np.float32)
    key = str(board_dtype).lower()
    if key == "fp32":
        return b32, b32
    if key == "fp16":
        b16 = b32.astype(np.float16)
        return b16, b16.astype(np.float32)
    raise ValueError(f"board_dtype 只能是 ('fp32','fp16')，收到 {board_dtype!r}")


def column_shapes(n_rows: int, n_macro: int, *, stats_dim: int,
                  board_shape: Sequence[int] = BOARD_SHAPE,
                  entity_shape: Sequence[int] | None = None,
                  quiet_future: bool = False) -> dict[str, tuple[int, ...]]:
    """每个列的形状（**第一维恒为行数**）。"""
    n = int(n_rows)
    shapes = {"board": (n,) + tuple(int(x) for x in board_shape),
            "stats": (n, int(stats_dim)),
            "player": (n,), "seat": (n,), "macro_id": (n,),
            "avail_mask": (n, int(n_macro)), "logp_old": (n,),
            "reward": (n,), "round": (n,), "game_id": (n,), "q_center": (n,)}
    if entity_shape is not None:
        shapes["entities"] = (n,) + tuple(int(x) for x in entity_shape)
    if quiet_future:
        shapes["future_board"] = (n, HORIZON, *BOARD_SHAPE)
        shapes["future_stats"] = (n, HORIZON, 42)
        shapes["future_valid"] = (n, HORIZON)
    return shapes


def column_plan(n_rows: int, n_macro: int, *, stats_dim: int, board_dtype: str = "fp32",
                board_shape: Sequence[int] = BOARD_SHAPE,
                entity_shape: Sequence[int] | None = None,
                quiet_future: bool = False) -> dict[str, Any]:
    """**列布局**（主进程与 worker 共用同一份 ⇒ 双方切出来的列逐位对齐）。

    `{"n", "n_macro", "stats_dim", "board_dtype", "nbytes", "specs": {col: {dtype, shape,
    offset, nbytes}}}`；列按 `RolloutBuffer.COLUMNS + EXTRA_COLUMNS` 的顺序、64 B 对齐地排在一段
    连续内存里（board 最大，排第一）。
    """
    shapes = column_shapes(n_rows, n_macro, stats_dim=stats_dim, board_shape=board_shape,
                           entity_shape=entity_shape, quiet_future=quiet_future)
    specs: dict[str, dict[str, Any]] = {}
    off = 0
    columns = list(RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS)
    if entity_shape is not None:
        columns.append("entities")
    if quiet_future:
        columns.extend(RolloutBuffer.FUTURE_COLUMNS)
    for k in columns:
        dt = (board_np_dtype(board_dtype) if k == "board" else
              np.dtype("float32") if k == "entities" else np.dtype(COLUMN_NP_DTYPES[k]))
        shape = shapes[k]
        off = ((off + COLUMN_ALIGN - 1) // COLUMN_ALIGN) * COLUMN_ALIGN
        nbytes = int(np.prod(shape, dtype=np.int64)) * int(dt.itemsize)
        specs[k] = {"dtype": dt.name, "shape": [int(x) for x in shape],
                    "offset": int(off), "nbytes": int(nbytes)}
        off += nbytes
    return {"n": int(n_rows), "n_macro": int(n_macro), "stats_dim": int(stats_dim),
            "board_dtype": str(board_dtype).lower(), "nbytes": int(off), "specs": specs}


def _proc_rss_mb() -> float:
    """本进程 RSS（MB）；拿不到 ⇒ NaN（不阻塞任何逻辑）。"""
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / 1e6
    except Exception:                                    # noqa: BLE001
        return float("nan")


def _children_rss_mb() -> float:
    """所有子进程（rollout worker）RSS 之和（MB）。

    ⚠️ **M13 注意**：共享内存的页在**主进程与 worker 的 RSS 里各算一次**（物理上只有一份）
    ⇒ `shm` 路径下"主 + worker 合计"会**高估**；看 `psutil.virtual_memory().available` 更准。
    """
    try:
        import psutil

        me = psutil.Process()
        return float(sum(c.memory_info().rss for c in me.children(recursive=True))) / 1e6
    except Exception:                                    # noqa: BLE001
        return float("nan")


def columns_from_buffer(raw: Any, plan: dict[str, Any]) -> dict[str, np.ndarray]:
    """把一段连续内存（`SharedMemory.buf` / `np.uint8` 数组）按 plan 切成**列视图**（零拷贝）。"""
    out: dict[str, np.ndarray] = {}
    for k, sp in plan["specs"].items():
        lo, hi = int(sp["offset"]), int(sp["offset"]) + int(sp["nbytes"])
        out[k] = np.ndarray(tuple(sp["shape"]), dtype=np.dtype(sp["dtype"]), buffer=raw[lo:hi])
    return out


class MemSampler:
    """后台**轮询**内存（默认 0.25 s）：给一个 iter 内的 **RSS 峰值**与**最小可用内存**。

    为什么需要：`rss_mb_after_rows` 只在**固定点**采一次，抓不到"组装/写入瞬间"的峰值 ——
    而 M13 要判的正是"峰值会不会把机器吃到换页"。线程只读 psutil，不改任何状态。

    ```python
    with MemSampler() as m:            # 或 m.start() / m.stop()
        ...一个 iter...
    m.summary()   # {"rss_main_peak_mb", "rss_children_peak_mb", "rss_total_peak_mb",
                  #  "mem_avail_min_mb", "samples"}
    ```
    """

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = float(interval_s)
        self._stop = None
        self._thr = None
        self.main_peak = float("nan")
        self.children_peak = float("nan")
        self.total_peak = float("nan")
        self.avail_min = float("nan")
        self.samples = 0

    def _loop(self) -> None:
        import psutil

        me = psutil.Process()
        while not self._stop.wait(self.interval_s):
            try:
                main = float(me.memory_info().rss) / 1e6
                ch = float(sum(c.memory_info().rss for c in me.children(recursive=True))) / 1e6
                avail = float(psutil.virtual_memory().available) / 1e6
            except Exception:                            # noqa: BLE001 —— 进程没了就跳过
                continue
            self.main_peak = _maxnan(self.main_peak, main)
            self.children_peak = _maxnan(self.children_peak, ch)
            self.total_peak = _maxnan(self.total_peak, main + ch)
            self.avail_min = _minnan(self.avail_min, avail)
            self.samples += 1

    def start(self) -> "MemSampler":
        import threading

        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, name="mem-sampler", daemon=True)
        self._thr.start()
        return self

    def stop(self) -> "MemSampler":
        if self._stop is not None:
            self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None
        return self

    def __enter__(self) -> "MemSampler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def summary(self) -> dict[str, Any]:
        return {"rss_main_peak_mb": self.main_peak,
                "rss_children_peak_mb": self.children_peak,
                "rss_total_peak_mb": self.total_peak,
                "mem_avail_min_mb": self.avail_min, "samples": int(self.samples)}


def _maxnan(a: float, b: float) -> float:
    return b if a != a else max(a, b)


def _minnan(a: float, b: float) -> float:
    return b if a != a else min(a, b)


def allocate_columns(n_rows: int, n_macro: int, *, stats_dim: int, board_dtype: str = "fp32",
                     board_shape: Sequence[int] = BOARD_SHAPE,
                     entity_shape: Sequence[int] | None = None,
                     quiet_future: bool = False,
                     ) -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray]:
    """**一次 `np.empty`** 分配所有列（普通内存版；共享内存版见 `ResidentPool.collect_prealloc`）。"""
    plan = column_plan(n_rows, n_macro, stats_dim=stats_dim, board_dtype=board_dtype,
                       board_shape=board_shape, entity_shape=entity_shape, quiet_future=quiet_future)
    raw = np.empty(max(int(plan["nbytes"]), 1), dtype=np.uint8)     # 页未 touch ⇒ 不占物理内存
    return columns_from_buffer(raw, plan), plan, raw


def write_rows_into(cols: dict[str, np.ndarray], off: int, rows: Sequence[dict], *,
                    reward_key: str = "reward") -> int:
    """把 `rows` **逐行**写进预分配列 `cols[off : off+len(rows)]`（**唯一**的写入实现）。

    逐行 = 每行 **1 次 memcpy**（board 40 KB）**直接落进目标内存**；不建临时整表、不 `np.stack`
    ⇒ 峰值不随行数翻倍。`worker 写共享内存` 与 `主进程写普通内存`（单测/stream 回退）走的是
    同一个函数 ⇒ T21 的"两种模式逐位相同"才有意义。
    """
    cols_board, cols_stats = cols["board"], cols["stats"]
    has_entities = ["entities" in r for r in rows]
    if any(has_entities) != ("entities" in cols) or (any(has_entities) and not all(has_entities)):
        raise ValueError("rows 与 buffer 的 entities 列不一致")
    m_dim = int(cols["avail_mask"].shape[1])
    s_dim = int(cols_stats.shape[1])
    future_keys = RolloutBuffer.FUTURE_COLUMNS if "future_board" in cols else ()
    for i, r in enumerate(rows):
        j = int(off) + i
        b = r["board"]
        cols_board[j] = b
        s = r["stats"]
        if int(np.shape(s)[-1]) != s_dim:
            raise ValueError(f"stats 宽 {np.shape(s)[-1]} ≠ 预分配的 {s_dim}（board_dtype/维度错？）")
        cols_stats[j] = s
        if bool(future_keys) != any(k in r for k in RolloutBuffer.FUTURE_COLUMNS):
            raise ValueError("rows 与 buffer 的静默未来列不一致")
        for key in future_keys:
            if key not in r or np.shape(r[key]) != cols[key].shape[1:]:
                raise ValueError(f"静默未来列 {key} 缺失或形状不匹配")
            cols[key][j] = r[key]
        if "entities" in cols:
            e = np.asarray(r["entities"], dtype=np.float32)
            if tuple(e.shape) != tuple(cols["entities"].shape[1:]):
                raise ValueError(f"entities 形状 {e.shape} ≠ 预分配的 {cols['entities'].shape[1:]}")
            cols["entities"][j] = e
        av = r["avail_mask"]
        if int(np.shape(av)[-1]) != m_dim:
            raise ValueError(f"avail_mask 宽 {np.shape(av)[-1]} ≠ 预分配的 {m_dim}（n_macro 错？）")
        cols["avail_mask"][j] = av
        cols["player"][j] = int(r["player"])
        cols["seat"][j] = int(r["seat"])
        cols["macro_id"][j] = int(r["macro_id"])
        cols["logp_old"][j] = float(r["logp_old"])
        cols["reward"][j] = float(r.get(reward_key, r.get("r_env", 0.0)))
        cols["round"][j] = int(r["round"])
        cols["game_id"][j] = int(r["game_id"])
        cols["q_center"][j] = float(r.get("q_center", 0.0))
    return len(rows)


def rows_to_buffer_prealloc(rows: Sequence[dict], *, n_macro: int | None = None,
                            board_dtype: str | None = None, reward_key: str = "reward",
                            check_fields: bool = True) -> RolloutBuffer:
    """`rows ⇒ buffer` 的**预分配**路径（普通内存；与 `rows_to_buffer` 逐位等价，T21）。

    与 `rows_to_buffer`（`np.stack` 逐列）的唯一差别是**内存怎么来**：这里先 `np.empty` 一整块，
    再逐行写进去 ⇒ 峰值 = buffer 1×，没有"stack 的临时整表"那一份。
    """
    rows = list(rows)
    if not rows:
        raise ValueError("空 rows")
    missing = [k for k in ROW_FIELDS if k not in rows[0]] if check_fields else []
    if missing:
        raise KeyError(f"rows 缺字段 {missing}（不是 `collect_game_policy` 产的？）")
    has_entities = ["entities" in r for r in rows]
    if any(has_entities) and not all(has_entities):
        raise ValueError("hybrid entities 列必须在每行都存在或都不存在")
    n_macro = int(n_macro if n_macro is not None else len(rows[0]["avail_mask"]))
    bd = str(board_dtype or ("fp16" if np.asarray(rows[0]["board"]).dtype == np.float16
                             else "fp32")).lower()
    stats_dim = int(np.shape(rows[0]["stats"])[-1])
    entity_shape = tuple(np.shape(rows[0]["entities"])) if "entities" in rows[0] else None
    cols, _plan, _raw = allocate_columns(len(rows), n_macro, stats_dim=stats_dim,
                                         board_dtype=bd,
                                         board_shape=np.shape(rows[0]["board"]),
                                         entity_shape=entity_shape,
                                         quiet_future="future_board" in rows[0])
    write_rows_into(cols, 0, rows, reward_key=reward_key)
    if int(cols["avail_mask"].shape[-1]) != n_macro:
        raise ValueError(f"avail_mask 宽 {cols['avail_mask'].shape[-1]} ≠ n_macro {n_macro}")
    return RolloutBuffer.from_tensors(cols, board_dtype=bd)


#: 指纹覆盖的列（顺序固定；两边必须一致 —— 抓"偏移写错"用的）
FP_COLUMNS = ("board", "stats", "player", "seat", "macro_id", "logp_old", "reward",
              "round", "game_id", "q_center")


def _fp_of(arrays: dict[str, np.ndarray], columns: Sequence[str] = FP_COLUMNS,
           *, future_rows: Sequence[dict] | None = None) -> dict[str, Any]:
    h = hashlib.sha256()
    for k in columns:
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(a)
    # Hash each future frame sequence directly without stacking a game's large boards.
    if future_rows:
        for key in RolloutBuffer.FUTURE_COLUMNS:
            h.update(key.encode())
            h.update(COLUMN_NP_DTYPES[key].encode())
            for row in future_rows:
                h.update(np.ascontiguousarray(row[key], dtype=COLUMN_NP_DTYPES[key]))
    return {"sha256": h.hexdigest(), "n": int(np.shape(arrays["player"])[0])}


def rows_fingerprint(rows: Sequence[dict], *, reward_key: str = "reward",
                     board_dtype: str | None = None) -> dict[str, Any]:
    """一局（或一段）rows 的指纹（**源**侧；与 `columns_fingerprint` 必须逐字节对上）。

    ⚠️ 字段顺序/dtype 必须与 `FP_COLUMNS` + buffer 的列 dtype 完全一致（fp32 的 `logp_old`、
    float64 的 `reward`/`q_center`、int64 的 id）—— 否则"指纹不等"既不说明写错、也不说明写对。
    """
    has_entities = ["entities" in r for r in rows]
    if any(has_entities) and not all(has_entities):
        raise ValueError("hybrid entities 列必须在每行都存在或都不存在")
    cols: dict[str, list[Any]] = {k: [] for k in FP_COLUMNS}
    for r in rows:
        arr_b = np.asarray(r["board"])
        if board_dtype is not None and str(board_dtype).lower() == "fp16" \
                and arr_b.dtype != np.float16:
            arr_b = arr_b.astype(np.float16)
        cols["board"].append(arr_b)
        cols["stats"].append(np.asarray(r["stats"], dtype=np.float32))
        cols["player"].append(np.int64(r["player"]))
        cols["seat"].append(np.int64(r["seat"]))
        cols["macro_id"].append(np.int64(r["macro_id"]))
        cols["logp_old"].append(np.float32(r["logp_old"]))
        cols["reward"].append(np.float64(r.get(reward_key, r.get("r_env", 0.0))))
        cols["round"].append(np.int64(r["round"]))
        cols["game_id"].append(np.int64(r["game_id"]))
        cols["q_center"].append(np.float64(r.get("q_center", 0.0)))
        if "entities" in r:
            cols.setdefault("entities", []).append(np.asarray(r["entities"], dtype=np.float32))
    fp_columns = FP_COLUMNS + (("entities",) if "entities" in cols else ())
    return _fp_of({k: np.asarray(v) for k, v in cols.items()}, fp_columns,
                  future_rows=rows if rows and "future_board" in rows[0] else None)


def columns_fingerprint(cols: dict[str, np.ndarray], off: int, n: int) -> dict[str, Any]:
    """预分配列里 `[off, off+n)` 那一段的指纹（**目标**侧，零拷贝切片）。"""
    lo, hi = int(off), int(off) + int(n)
    fp_columns = FP_COLUMNS + (("entities",) if "entities" in cols else ())
    if "future_board" in cols:
        fp_columns += RolloutBuffer.FUTURE_COLUMNS
    return _fp_of({k: cols[k][lo:hi] for k in fp_columns}, fp_columns)


# ─── 1b. **logit 偏置**（变体 B：把 f(N) 从 reward 搬到 class_logits；默认关） ────
#: `--explore-scope` 的两个口径（与 M53 奖励版同名同义）：
#: `all` = 中心化基线在**全部 M 类**上取平均（逐 row 常数）；`available` = 只在本步可用的类上取平均。
LOGIT_BONUS_SCOPES = ("all", "available")


def logit_bias_rows(f_frozen: Any, avail_mask: Any, lam: float,
                    scope: str = "available", one_sided: bool = False) -> np.ndarray:
    """**逐 row 的 logit 偏置**：`λ·[ f_j − mean_{j∈SCOPE} f_j ]` ⇒ `(n, M)` float32。

    这是 rollout（worker）与 update（主进程）**共用的唯一实现**（`docs/plan_logit_bonus_exploration_20261122.md` §9.1）：
    两边都喂"同一份冻结 `f`"和"同一份 `avail_mask`"，函数体一模一样 ⇒ 输出**逐位相同** ⇒
    `logp_old`（带偏置）与 update 里重算的 logp（带偏置）是同一个数，而不是"两处各写一遍、靠人保证一致"。

    * `f_frozen`：`(M,)` float64，**该 iter 冻结**的 `f`（口径见 `ppo_v3_train.share_f` /
      `explore_f`）；`N` = 上一 iter 结束时的全局累计计数；
    * `avail_mask`：`(n, M)` bool（buffer 的那一列）；
    * `scope="all"`：`mean` 在**全部 M 类**上取 ⇒ 偏置逐 row 相同（不可用的类也在分母里）；
    * `scope="available"`：`mean` 只在**本 row 可用的类**上取（"只比可比的类"）⇒ 逐 row 不同；
    * `one_sided=True`（**默认 False**）：中心化之后**裁掉负的一半** `max(0, ·)` ⇒
      "只抬冷门、**不压热门**"。为什么需要：`share` 口径下 `HOLD` 会拿到 `−0.54·λ`
      （λ=25 ⇒ **−9 logits**）⇒ "抬冷门"和"猛压 HOLD"两件事被混在一起，结果无法归因。
      单边之后冷门类的正偏置**数值不变**（λ 不用改），热门类恰好是 0。

    ⚠️ 全程 float64 算、最后转 float32：偏置量级 O(1) 而 float32 的分辨率 ~6e-8 ⇒ float64 里
    1e-16 级别的求和顺序差异**不可能**改变 float32 的结果（同进程/同 numpy 下更是逐位相同）。
    """
    f = np.asarray(f_frozen, dtype=np.float64).reshape(1, -1)
    a = np.asarray(avail_mask, dtype=bool)
    if a.ndim != 2 or a.shape[1] != f.shape[1]:
        raise ValueError(f"avail_mask 形状 {a.shape} 与 f 的 M={f.shape[1]} 不匹配")
    lam = float(lam)
    if str(scope) not in LOGIT_BONUS_SCOPES:
        raise ValueError(f"logit 偏置的 scope 只能是 {LOGIT_BONUS_SCOPES}，收到 {scope!r}")
    if str(scope) == "all":
        mean = np.float64(f.mean())                  # 标量 ⇒ 逐 row 相同
    else:
        cnt = a.sum(axis=1, keepdims=True).astype(np.float64)
        if np.any(cnt < 1.0):                        # HOLD 恒在 ⇒ 不该发生
            raise AssertionError("有一行 avail_mask 全 False（HOLD 恒在，不该发生）")
        mean = (f * a).sum(axis=1, keepdims=True) / cnt
    bias = lam * (f - mean)
    if bool(one_sided):                              # **只抬不压**：负的一半裁成 0
        bias = np.maximum(bias, 0.0)
    return bias.astype(np.float32)


def subset_bias_rows(table: Any, game_ids: Any, seats: Any, *, game_id0: int,
                     seat: int = -1) -> np.ndarray:
    """**变体 C（子集偏置）的逐 row 偏置**：`bias[row] = table[game_id − game_id0]`，`(n, M)` float32。

    与 `logit_bias_rows` 同样是**rollout 与 update 共用的唯一实现**：偏置是**逐局常量**
    （每局开局抽一次"要不要偏置 + 抽哪个子集"，见 `ppo_v3_train.SubsetBiasController`），
    所以 update 侧只要 `game_id` 就能精确重建同一份偏置，**不需要**把偏置存进 buffer
    （buffer 仍 11 列），也不需要 avail_mask（不可用的类被 mask 掉，加不加都一样）。

    `seat >= 0`（只给某一座位加）：用 `seat` 列把另一座位的行清零 —— 这样**同一局里就是一个
    天然的 A/B**（偏置座位 vs 不偏置座位，对手完全相同）⇒ 终局 HP 差就是偏置的因果效应。
    `seat = -1`（默认）⇒ 两个座位都加（对称干预；`docs/plan_logit_bonus_exploration_20261122.md` §9.1 的口径）。
    """
    tab = np.asarray(table, dtype=np.float32)
    if tab.ndim != 2:
        raise ValueError(f"subset 偏置表形状 {tab.shape} 不是 (n_games, M)")
    gid = np.asarray(game_ids, dtype=np.int64).reshape(-1)
    idx = gid - int(game_id0)
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= tab.shape[0]):
        raise ValueError(f"game_id 越界：idx ∈ [{int(idx.min())}, {int(idx.max())}]，"
                         f"表只有 {tab.shape[0]} 行（game_id0={game_id0}）")
    out = tab[idx].astype(np.float32, copy=True)
    if int(seat) >= 0:
        s = np.asarray(seats, dtype=np.int64).reshape(-1)
        if s.shape != gid.shape:
            raise ValueError(f"seats 形状 {s.shape} 与 game_ids {gid.shape} 不匹配")
        out[s != int(seat)] = 0.0
    return out


def goal_bias_rows(table: Any, game_ids: Any, seats: Any, *, game_id0: int,
                   seat: int = -1) -> np.ndarray:
    """**A1（目标条件探索）的逐 row 偏置**：`bias[row] = table[game_id − game_id0]`，`(n, M)` float32。

    A1 与变体 C 在**机制层是同一个东西**（逐局常量向量 + 可选只给某一座位），差别只在
    "那张表怎么造"：C 是"随机抽 k 个类各 +b"，A1 是"每局抽一个目标 j，加 `η_j·v_j/‖v_j‖`"
    （`v_j` = 手工 B 矩阵的第 j 列，**含负权重**；见 `docs/plan_goal_conditioned_exploration_20261123.md` §2）。
    所以这里**直接复用** `subset_bias_rows()` 的实现 —— rollout（worker）与 update（主进程）
    字面上调同一个函数、喂同一张表与同一份 `game_id`/`seat` ⇒ 偏置逐位相同
    （这就是 `logit_bias_rows` 那条"唯一真源"纪律，A1 沿用同一套）。

    ⚠️ **不做中心化**：`logit_bias_rows` 里那步 `f_j − mean_{j∈SCOPE} f_j` 是变体 B 的口径
    （它要把"计数偏少"变成偏置），A1 的偏置是**人写的固定有符号向量**（目标 +1.0 / 父类 +1.0 /
    HOLD +0.6 / DOWN −0.7 / 闪 −0.7），中心化会把它平移掉 ⇒ 这里不走那条分支。
    """
    return subset_bias_rows(table, game_ids, seats, game_id0=game_id0, seat=seat)


def assert_buffers_equal(a: RolloutBuffer, b: RolloutBuffer, *, tag: str = "",
                         verbose: bool = False) -> dict[str, Any]:
    """**逐位**比较两个 buffer 的所有列（T21 与冒烟的判据）；不一致 ⇒ raise。"""
    ca, cb = a.tensors(), b.tensors()
    report: dict[str, Any] = {"n_a": len(a), "n_b": len(b), "cols": {}}
    bad: list[str] = []
    if len(a) != len(b):
        raise AssertionError(f"{tag} buffer 行数不同：{len(a)} vs {len(b)}")
    if ca.keys() != cb.keys():
        raise AssertionError(f"{tag} buffer 列不同：{ca.keys() ^ cb.keys()}")
    for k in ca:
        x, y = np.asarray(ca[k]), np.asarray(cb[k])
        same = x.dtype == y.dtype and x.shape == y.shape
        if same and k == "future_board":
            # Bound the comparison scratch space even for a multi-GiB rollout.
            same = all(np.array_equal(x[i:i + 32], y[i:i + 32]) for i in range(0, len(x), 32))
        elif same:
            same = np.array_equal(x, y)
        report["cols"][k] = same
        if not same:
            bad.append(f"{k}（dtype {x.dtype} vs {y.dtype}）")
    report["board_dtype_a"], report["board_dtype_b"] = a.board_dtype, b.board_dtype
    if verbose and not bad:
        print(f"[buffers-eq{' ' + tag if tag else ''}] {len(a)} 行、"
              f"{len(report['cols'])} 列**逐位相同**（board dtype {a.board_dtype}）", flush=True)
    if bad:
        raise AssertionError(f"{tag} buffer 列不一致：{bad}")
    return report



def collect_game_policy(policy: Policy, seed: int, *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                        game_id: int = 0, feat: Any = None, aux: Any = _AUTO,
                        stats_out: dict | None = None,
                        gen: torch.Generator | None = None,
                        board_dtype: str = "fp32",
                        logit_bonus: dict | None = None,
                        position_decider: Any = None,
                        record_replay: bool = False,
                        external_opponent: Any = None,
                        train_seat: int | None = None) -> list[dict]:
    """自对弈一局（**两个座位用同一个 policy**），返回**逐决策的行**（只有被执行的动作）。

    每行的 10 个 buffer 列（`RolloutBuffer.COLUMNS`）+ 诊断列（见 `ROW_FIELDS`）。
    `stats_out`（可选）被填进**本局汇总**：决策数、`class_hist(24)`、HOLD%、非法计数、耗时分解、
    `Σr_env`（分座位）、终局/截断标志。返回行里的 `reward` = `r_env`（aux 由 update 再加）。

    `logit_bonus`（**默认 None ⇒ 一行都不多跑、逐位不变**）：
    `{"f": (M,) float64 冻结的 f(N), "lam": float, "scope": "all"|"available"}` ——
    每步 `class_logits += logit_bias_rows(f, avail_mask, lam, scope)`（施加点在 `masked_log_softmax`
    **之前**）⇒ `logp_old` 是**带偏置**的 logp。update 侧必须用**同一份 f**重算（否则 ratio@epoch0 必崩），
    见 `ppo_v3.PPOTrainer.update(logit_bonus=...)` 与计划 §9.1/§9.3。

    ⚠️ `board`/`stats` 的**存储精度必须等于前向精度**：M1 的教训是"存 float16、用 float32 前向"
    ⇒ update 时重算的 logits 会漂 ⇒ `ratio@epoch0` 不再是 1（§7.3 的第一道闸门直接挂）。
    **M13** 的 `board_dtype` 因此在**编码时**就量化、前向吃**同一份**量化值（见 `quantize_board`）：
    `fp16` 时 `row["board"]` 是 `float16`、前向吃 `astype(float32)` 后的同值数组；`fp32` 时零拷贝原样。
    """
    t_game0 = time.perf_counter()
    record_replay = bool(record_replay)
    if record_replay and stats_out is None:
        raise ValueError("record_replay=True 需要 stats_out 接收回放 history")
    torch.set_num_threads(1)                       # 纪律：单线程（本模块不开多线程）
    feat = feat if feat is not None else default_feat()
    macro = tuple(int(c) for c in getattr(policy, "macro_classes", macro_classes()))
    m_dim = len(macro)
    want_stats = policy_stats_dim(policy)
    device = _policy_device(policy)
    aux_obj = resolve_aux(aux)
    board_dtype = str(board_dtype).lower()
    # 诊断用 λ：**只影响 row 的 `r_eff` 读数**；buffer 里存的是 λ-free 的 `q_center`，λ 在 update 时乘
    lam_diag = float(aux_lambda()) if aux_obj is not None else 0.0
    gen = torch.Generator().manual_seed(int(seed)) if gen is None else gen
    # Counterfactual sampling is opt-in and keyed independently from `gen`.
    # The trainer sets this before spawning collectors; off remains the legacy path.
    cf_mode = str(os.environ.get("AZAI_PPO_CF_ADV_MODE", "off")).strip().lower()
    if train_seat not in (None, 0, 1):
        raise ValueError(f"invalid training seat {train_seat}")
    if external_opponent is not None and train_seat != 1 - external_opponent.player:
        raise ValueError("training seat must oppose the external player")
    if train_seat is not None and (cf_mode != "off" or logit_bonus is not None or position_decider is not None):
        raise ValueError("single-seat rollout currently supports ordinary on-policy PPO rows only")
    if cf_mode not in ("off", "gae", "h16"):
        raise ValueError(f"AZAI_PPO_CF_ADV_MODE must be off|gae|h16, got {cf_mode!r}")
    if cf_mode == "h16" and position_decider is not None:
        raise ValueError("AZAI_PPO_CF_ADV_MODE=h16 supports the configured ppo_v3_pos route; "
                         "custom position_decider callbacks are not isolated")
    if cf_mode != "off" and stats_out is None:
        raise ValueError("AZAI_PPO_CF_ADV_MODE requires stats_out to preserve sampled decision records")
    if cf_mode == "h16" and not callable(getattr(policy, "forward_value", None)):
        raise ValueError("AZAI_PPO_CF_ADV_MODE=h16 requires a frozen value critic")
    cf_samples: list[tuple[int, int, float | None]] = []
    cf_seconds = 0.0
    cf_branches = 0
    # ── 变体 B/C（logit 偏置）：**默认 None ⇒ 下面三处 if 全不执行**（逐位不变）──────────
    lb = logit_bonus
    lb_mode: str | None = None
    _bias_vec: np.ndarray | None = None
    if lb is not None:                       # 早失败：形状/口径不对就别开局
        lb_mode = str(lb.get("mode", "f"))
        if lb_mode == "f":                   # 变体 B：λ·[f_j − mean_scope f_j]
            _f = np.asarray(lb["f"], dtype=np.float64).reshape(-1)
            if _f.shape[0] != m_dim:
                raise ValueError(f"logit_bonus['f'] 长度 {_f.shape[0]} ≠ M={m_dim}")
            if str(lb.get("scope", "")) not in LOGIT_BONUS_SCOPES:
                raise ValueError(f"logit_bonus['scope'] 非法：{lb.get('scope')!r}")
            lb = {"mode": "f", "f": _f, "lam": float(lb["lam"]), "scope": str(lb["scope"]),
                  "one_sided": bool(lb.get("one_sided", False))}
        elif lb_mode in ("subset", "goal"):
            # 变体 C：逐局常量（子集 +b）；A1：逐局常量（目标 j 的 η̂_j 向量）——**同一个取行函数**
            _tab = np.asarray(lb["table"], dtype=np.float32)
            if _tab.ndim != 2 or _tab.shape[1] != m_dim:
                raise ValueError(f"logit_bonus['table'] 形状 {_tab.shape} 不是 (n_games, {m_dim})")
            lb = {"mode": lb_mode, "table": _tab, "game_id0": int(lb["game_id0"]),
                  "seat": int(lb.get("seat", -1))}
            _row_fn = goal_bias_rows if lb_mode == "goal" else subset_bias_rows
            _bias_vec = _row_fn(_tab, [int(game_id)], [int(0)],
                                game_id0=lb["game_id0"], seat=-1)[0]
        else:
            raise ValueError(f"logit_bonus['mode'] 只能是 ('f','subset','goal')，收到 {lb_mode!r}")
    if cf_mode == "h16" and lb is not None:
        raise ValueError("AZAI_PPO_CF_ADV_MODE=h16 requires the unmodified frozen PPO class policy")
    #: 升级类 = 类 1..15（`ppo_v3_pos.TUPGRADE_CLASSES` 的同一口径；判据①的分子）
    _UPG = frozenset(range(1, 16))

    # ⚠️ **必须在 eval 模式采集**：骨干是 BatchNorm（`posnet_A_k5_m32.pt` 是 `no_bn=False, gn=False`）。
    # train 模式下 BN 用**本 batch 的统计量** ⇒ 单样本前向（rollout）与 2048 样本前向（update）
    # 走的是两套归一化 ⇒ `logp_old` 与重算的 logp 差 **2e-2**（M1 实测），`ratio@epoch0` 直接挂，
    # 整个 PPO 的 ratio 从此被污染（B6 类"rollout/update 分布不一致"）。M0 单测没抓到这条，
    # 因为 T1/T2 用的是无 BN 的 tiny backend。
    _was_training = bool(policy.training)
    policy.eval()

    # Adaptive flat rollouts derive an independent RNG stream from the game
    # seed.  This leaves the class-sampling torch generator untouched.
    from my_ai.az_intent.ppo_v3_pos import pos_source, set_random_game_seed
    if pos_source() in ("adaptive_flat", "uniform_flat", "uniform_budget"):
        set_random_game_seed(int(seed))

    state = make_facade(int(seed), what="rollout")          # ① 建局即红线
    assert_cpp_engine(state, what=f"rollout 开始前（seed={seed}）")   # ② rollout 前再确认一次

    rows: list[dict] = []
    replay_history: list[list[list[int] | None]] = []
    pending: dict[int, tuple[int, int] | None] = {0: None, 1: None}   # seat → (row_idx, diff)
    hist = np.zeros(NUM_CLASSES, dtype=np.int64)
    # ── B：升级跳转直方图 `{(父塔型, 子塔型): n}`（只读统计；见 UPG_HIST_ENV 的注释）──
    want_upg = upg_hist_enabled()
    #: **coin shaping**（`β_c = 0` ⇒ 整块不执行 ⇒ 逐位不变）
    _COIN_BETA, _COIN_TARGET, _COIN_MINLVL = coin_shape_params()
    upg_hist: dict[tuple[int, int], int] = {}
    _UPGRADE_OP = 12                                  # = int(OperationType.UPGRADE_TOWER)
    if want_upg:
        from SDK.utils.constants import OperationType as _OT     # 每局 import 一次，不在热路径
        _UPGRADE_OP = int(_OT.UPGRADE_TOWER)
    n_illegal, n_hold, n_rounds = 0, 0, 0
    # ── 塔存活时间（只读；`AZAI_PPO_V3_TOWER_LIFE=0` 可关）────────────────────────────
    want_life = str(os.environ.get("AZAI_PPO_V3_TOWER_LIFE", "1")).strip() not in ("0", "false", "")
    life_born: dict[int, tuple[int, int]] = {}      # tower_id → (出生回合, 最近一次看到的塔型)
    life_all: list[float] = []                      # 已消失塔的存活回合数
    life_by_type: dict[int, list[float]] = {}
    n_born = 0
    t_sum = {k: 0.0 for k in ("avail", "encode", "forward", "aux", "pos", "engine", "advance")}
    # ── 机制诊断（**只读，不改行为**；聚合在 `stats_out` 里，每 iter 汇总报）─────────────
    #  ① 用户假设：建完塔→钱不够→合法集只剩 {HOLD, 拆塔}→无差异→一半概率拆
    dia = {"n_hold_down_avail": 0, "n_chose_down_there": 0, "n_hold_build_avail": 0,
           "n_chose_build_there": 0,
           # ③ 闪电：条件概率才是"学没学会放闪电"的正确读数
           "n_light_avail": 0, "n_light_chosen": 0,
           # ④ 金币轨迹（`ge260` = 一次连升两级的门票，直方图最右桶靠它拆成两段）
           "n_coins_ge90": 0, "n_coins_ge260": 0, "coins": [],
           # ② 动作的金币效应（退款比例）：只量 op 本身，不含回合收入
           "build_dcoin": 0.0, "n_build": 0, "down_dcoin": 0.0, "n_down": 0,
           # ⑤ **判据①（升级类采纳率）的两个口径** —— 分母 = `av` 里含 ≥1 个升级类(1..15)：
           #    `n_upg_argmax` = masked argmax 落在升级类（与基线 3.9% 同口径）
           #    `n_upg_chosen` = **被采样的**类落在升级类（rollout 真的干了什么）
           "n_upg_avail": 0, "n_upg_argmax": 0, "n_upg_chosen": 0,
           # ⑥ **coin shaping 的剂量读数**（`β_c>0` 才有值）：Σ|r_shape| 与 Σ|r_env|
           "sum_r_shape": 0.0, "sum_abs_r_env": 0.0, "n_coin_shape_hit": 0}
    slot_of = {int(c): i for i, c in enumerate(macro)}
    slot_hold, slot_down, slot_light = slot_of.get(HOLD_CLS), slot_of.get(DOWNGRADE_CLS), slot_of.get(17)
    slot_build = slot_of.get(BUILD_CLS)

    def settle(seat: int, d_now: int, done: bool) -> None:
        """结算该座位**上一个决策**的奖励：`r = diff(此刻) − diff(决策时)`（§5.1）。

        ⭐ 2026-11-27：**coin shaping**（`--coin-shape-beta > 0` 时）在这里**加进 reward 列**
        （与 `r_aux` 同一注入点语义：进 return 而不是 V-shaping）。默认 `β_c=0` ⇒ **一个字节都不多算**。
        """
        pk = pending[seat]
        if pk is None:
            return
        idx, d0 = pk
        r_env = float(int(d_now) - int(d0))
        rows[idx]["r_env"] = r_env
        rows[idx]["reward"] = r_env
        rows[idx]["r_eff"] = r_env + float(rows[idx]["lam"]) * float(rows[idx]["q_center"])
        dia["sum_abs_r_env"] += abs(r_env)          # 无条件累加（供 `coin_shape_ratio_pct` 的分母）
        if _COIN_BETA > 0.0:
            _rs = coin_shape_reward(rows[idx].get("coins_at", 0.0),
                                    int(rows[idx].get("towers_l1", 0)),
                                    beta=_COIN_BETA, target=_COIN_TARGET)
            rows[idx]["r_shape"] = _rs
            rows[idx]["reward"] = r_env + _rs
            rows[idx]["r_eff"] = float(rows[idx]["r_eff"]) + _rs
            dia["sum_r_shape"] += float(_rs)
            dia["sum_abs_r_env"] += abs(r_env)
            if _rs > 0.0:
                dia["n_coin_shape_hit"] += 1
        rows[idx]["done"] = bool(done)
        pending[seat] = None

    for _r in range(int(max_rounds)):
        if state.terminal:
            break
        assert_cpp_engine(state, what=f"round {state.round_index} 前")   # ③ 每回合前再确认
        replay_ops: tuple[list[list[int]], list[list[int]]] | None = ([], []) if record_replay else None
        # The protocol P1 receives the pre-P0 board and the P0 operations as separate frames.
        external_state = state.clone() if external_opponent is not None and external_opponent.player == 1 else state
        for player in (0, 1):
            if state.terminal:
                break
            if external_opponent is not None and player == external_opponent.player:
                ops = external_opponent.ask(external_state)
                pending_ops = []
                pending_raw = []
                for op in ops:
                    raw = [int(op.op_type), int(op.arg0), int(op.arg1)]
                    if (not state.can_apply_operation(player, op, pending_ops)
                            or not state._g.can_apply_cold(player, raw, pending_raw)):
                        raise RuntimeError(f"external invalid op seed={seed} round={state.round_index} p{player}: {raw}")
                    pending_ops.append(op)
                    pending_raw.append(raw)
                state.apply_operation_list(player, ops)
                if replay_ops is not None:
                    replay_ops[player].extend([int(x) for x in op.to_protocol_tokens()] for op in ops)
                continue
            d_now = diff_view(state, player)
            settle(player, d_now, False)              # 上一个决策 → 此刻 的奖励

            t0 = time.perf_counter()
            av = available_classes(state, player, macro=macro)
            t1 = time.perf_counter()
            obs = feat.encode_observation(state, player, np.zeros(96))
            # **M13**：fp16 时必须在这里量化 —— 前向吃 `board_in`（= 量化值抬回 fp32），
            # buffer 存 `board_q`（fp16）；两者由 `quantize_board` 保证同值 ⇒ update 侧逐位同源。
            board_q, board_in = quantize_board(obs["board"], board_dtype)
            stats = np.asarray(obs["stats"], dtype=np.float32)
            entities = None
            if str(getattr(policy, "arch", "bb")) == "hybrid":
                from my_ai.az_intent.ppo_hybrid_observation import encode_entities

                entities = np.asarray(encode_entities(state, player), dtype=np.float32)
            future = None
            if getattr(policy, "quiet_future", False):
                future = encode_quiet_future_fp16(state, player, feat)
            t2 = time.perf_counter()
            if stats.shape[0] != want_stats:
                raise RuntimeError(
                    f"obs stats 维度 {stats.shape[0]} ≠ 策略期望 {want_stats}"
                    f"（`AZAI_FEAT_FIREABLE` 开着？默认 0 ⇒ 42 维）")
            avail_mask = np.zeros(m_dim, dtype=bool)
            for m_id, _cls in av:
                avail_mask[int(m_id)] = True
            if not avail_mask.any():
                raise AssertionError(f"可用集为空（HOLD 恒在，不该发生）：player={player}")

            board_t = torch.from_numpy(board_in).to(device)
            stats_t = torch.from_numpy(stats).to(device)
            mask_t = torch.from_numpy(avail_mask).to(device).view(1, -1)
            with torch.no_grad():
                policy_obs = {"board": board_t, "stats": stats_t}
                if entities is not None:
                    policy_obs["entities"] = torch.from_numpy(entities).to(device)
                if future is not None:
                    for key, array in future.items():
                        policy_obs[key] = torch.from_numpy(array).to(device)
                logits = policy(policy_obs)                                    # (M,)
                if lb is not None:
                    # **变体 B**：`class_logits += λ·[f_j − mean_{j∈scope} f_j]`（mask 之前）
                    # **变体 C**：`class_logits += table[game_id]`（逐局常量）
                    # **A1（goal）**：`class_logits += η_j·v_j/‖v_j‖`（同样逐局常量、同一个取行函数）
                    # 三者都由"与 update 共用的那个函数"生成 ⇒ logp_old 是带偏置的，update 用同一份重算
                    if lb_mode == "f":
                        _bias = logit_bias_rows(lb["f"], avail_mask[None, :], lb["lam"],
                                                lb["scope"], one_sided=lb["one_sided"])[0]
                    else:
                        _bias = _bias_vec
                    _seat_ok = (lb.get("seat", -1) < 0) or (int(player) == int(lb["seat"]))
                    if _bias is not None and _seat_ok:
                        logits = logits + torch.from_numpy(_bias).to(logits.device)
                logp = masked_log_softmax(logits.view(1, -1), mask_t)[0]      # mask 在 softmax 之前
                m_id = int(torch.multinomial(logp.exp(), 1, generator=gen).item())
                logp_old = float(logp[m_id])
                # **判据①的 argmax 口径**（只读）：masked argmax 落在哪个类（-inf 项不可能赢）
                m_argmax = int(torch.argmax(logp).item())
            t3 = time.perf_counter()

            q_val = 0.0
            if aux_obj is not None:              # D-M2-2：只算 q_center（λ-free），λ 在 update 时乘
                q_val = float(q_center_values(aux_obj, stats_t, mask_t[0])[m_id])
            t4 = time.perf_counter()

            cls = int(macro[m_id])
            cls_argmax = int(macro[m_argmax])
            # 位置层（只给被采到的类算一次）+ B3 守卫（不合法 ⇒ 直接抛，带 dp 快照）
            if position_decider is None:
                op, snap = step_decision(state, player, cls, av=av, macro=macro)
                pos_extra = {}
            else:
                op, snap, pos_extra = position_decider(
                    state, player, cls, av, macro, board_in, gen)
                if not isinstance(pos_extra, dict):
                    raise TypeError("position_decider 必须返回 (op, snap, dict)")
            t5 = time.perf_counter()
            if op is not None and not state.can_apply_operation(int(player), op):
                n_illegal += 1
                raise RuntimeError(f"类 {cls}（{class_semantics(cls)}）的 op 不可执行（复核失败）；"
                                   f"dp 快照 = {snap}")
            if cf_mode != "off":
                from my_ai.az_intent.ppo_v3_counterfactual import sampled as cf_sampled
                round_no = int(state.round_index)
                if cf_sampled(int(seed), int(player), round_no):
                    cf_raw: float | None = None
                    if cf_mode == "h16":
                        from my_ai.az_intent.ppo_v3_counterfactual import estimate as cf_estimate
                        # Guard the live root around clone-based branches. This catches
                        # accidental live-state mutation before the real op is applied.
                        before = (int(state.round_index), tuple(int(b.hp) for b in state.bases),
                                  tuple(int(x) for x in state.coins))
                        cf_raw, n_branch, cf_dt = cf_estimate(
                            policy, state, int(player), op, int(seed), int(game_id), round_no,
                            feat, board_dtype, macro, position_decider, int(max_rounds))
                        after = (int(state.round_index), tuple(int(b.hp) for b in state.bases),
                                 tuple(int(x) for x in state.coins))
                        if before != after:
                            raise RuntimeError("counterfactual branch mutated the live rollout state")
                        cf_branches += int(n_branch)
                        cf_seconds += float(cf_dt)
                    cf_samples.append((int(player), round_no, cf_raw))
            coins_before = int(state.coins[int(player)])
            # B：**必须在 apply 之前**记父塔型（apply 之后 tower_type 已经被改掉了）
            upg_pair = None
            if want_upg and op is not None and int(op.op_type) == _UPGRADE_OP:
                _tw = state.tower_by_id(int(op.arg0))
                if _tw is not None:
                    upg_pair = (int(_tw.tower_type), int(op.arg1))
            state.apply_operation_list(int(player), [] if op is None else [op])
            if external_opponent is not None:
                external_opponent.set_opponent_ops(int(state.round_index), [] if op is None else [op])
            if replay_ops is not None and op is not None:
                try:
                    replay_ops[player].append([int(x) for x in op.to_protocol_tokens()])
                except Exception as exc:
                    raise ValueError(
                        f"cannot encode submitted replay op: seed={seed} game_id={game_id} "
                        f"round={state.round_index} player={player} op={op!r}") from exc
            if train_seat is not None and player != train_seat:
                continue
            if upg_pair is not None:
                upg_hist[upg_pair] = upg_hist.get(upg_pair, 0) + 1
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
            # ⑤ 判据①：**升级类可用时**选它的比例（argmax 口径 = 基线 3.9% 的口径；采样口径 = 真行为）
            if avail_set & _UPG:
                dia["n_upg_avail"] += 1
                if cls_argmax in _UPG:
                    dia["n_upg_argmax"] += 1
                if cls in _UPG:
                    dia["n_upg_chosen"] += 1
            dia["coins"].append(coins_before)
            if coins_before >= 90:
                dia["n_coins_ge90"] += 1
            # ⭐ 260 = "一次连升两级"的门票（2026-12-13 应看板需求加）：单独计数，
            # 这样直方图最右桶能拆成 200-260 / 260+ 两段，看板就能画第三根门槛线。
            if coins_before >= 260:
                dia["n_coins_ge260"] += 1
            if cls == BUILD_CLS:
                dia["build_dcoin"] += coins_after - coins_before
                dia["n_build"] += 1
            elif cls == DOWNGRADE_CLS:
                dia["down_dcoin"] += coins_after - coins_before
                dia["n_down"] += 1

            rows.append({
                # ── buffer 的 10 列 ──
                "board": board_q, "stats": stats, "player": int(player), "seat": int(player),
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
                # ⭐ 2026-11-27：**coin shaping 的两个状态**（只在 `β_c>0` 时有意义；不进 buffer 列）
                "coins_at": int(coins_before),
                "towers_l1": (int(sum(1 for _t in state.towers
                                      if int(_t.player) == int(player)
                                      and int(_t.tower_type) != 0))
                              if _COIN_BETA > 0.0 else 0),
                **pos_extra,
            })
            if entities is not None:
                rows[-1]["entities"] = entities
            if future is not None:
                rows[-1].update(future)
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
        if state.terminal:
            if replay_ops is not None:
                raise RuntimeError(
                    f"cannot encode partial terminal round: seed={seed} game_id={game_id} "
                    f"round={state.round_index}")
        else:
            t0 = time.perf_counter()
            state.advance_round()
            t_sum["advance"] += time.perf_counter() - t0
            n_rounds += 1
            if replay_ops is not None:
                replay_history.append(replay_ops[0] + [None] + replay_ops[1])
        # ── 塔存活时间（**只读统计**，2026-11-24 加；**不影响任何决策/数值**）────────────
        #   逐回合快照 tower_id 集合：新出现的记出生回合，消失的那一刻结算存活回合数。
        #   为什么要它：判据③「塔存活时间是否变长」。注意**局面长度不是代理**——
        #   `--max-rounds`（默认 257）会把大多数局截断 ⇒ rounds/局 恒 ≈ 上限（实测 256~257）。
        if want_life:
            _alive = {}
            for _t in state.towers:
                _alive[int(_t.tower_id)] = (int(_t.player), int(_t.tower_type), float(_t.hp))
            _r = int(state.round_index)
            for _tid, _info in _alive.items():
                if _tid not in life_born:
                    life_born[_tid] = (_r, _info[1])          # (出生回合, 当前塔型)
                    n_born += 1
                else:
                    life_born[_tid] = (life_born[_tid][0], _info[1])   # 塔型会随升级变
            for _tid in [x for x in life_born if x not in _alive]:
                _b, _tt = life_born.pop(_tid)
                _lf = float(_r - _b)
                life_all.append(_lf)
                life_by_type.setdefault(int(_tt), []).append(_lf)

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
        upg_rec: dict[str, Any] = {}
        if want_upg:
            # ── B：三桶（按**子塔型**的等级，互斥）+ 自检 ────────────────────────────
            #   l1            : 目标是二级以下（child < 10）且不是"生产根"那一跳
            #   producer_root : BASIC(0) -> PRODUCER(4) —— 24 类空间里被类 13 兼任的那一跳
            #   l2            : 目标是二级（child >= 10）
            #   自检：三者之和 == 升级类（1..15）的命中数
            l1 = sum(n for (p, c), n in upg_hist.items()
                     if int(c) < 10 and not (int(p) == 0 and int(c) == 4))
            prod_root = int(upg_hist.get((0, 4), 0))
            l2 = sum(n for (p, c), n in upg_hist.items() if int(c) >= 10)
            n_upg_cls = int(sum(int(hist[c]) for c in range(1, 16)))
            upg_rec = {
                # 键 = "父塔型:子塔型"（TowerType 的数值；0=BASIC .. 43=MEDIC），只记出现过的
                "upg_trans_hist": {f"{int(p)}:{int(c)}": int(n)
                                   for (p, c), n in sorted(upg_hist.items())},
                "upg_l1": int(l1), "upg_l2": int(l2), "upg_producer_root": prod_root,
                "upg_cls_hits": n_upg_cls,
                "upg_hist_mismatch": int(n_upg_cls - (l1 + prod_root + l2)),
            }
        stats_out.update(upg_rec, **{
            "seed": int(seed), "game_id": int(game_id), "engine": engine_tag(state),
            "decisions": len(rows), "rounds": int(state.round_index), "advance_rounds": n_rounds,
            "terminal": terminal, "truncated": (not terminal),
            "hp_final": hp_final, "winner": (None if state.winner is None else int(state.winner)),
            # ── 塔存活时间（只读统计；判据③"塔存活时间是否变长"的**直接**读数）─────────────
            #   `tower_life_mean` = 本局**已消失**的塔的平均存活回合（不含终局仍在的塔 ⇒ 有截尾偏小）
            "tower_life_mean": (float(np.mean(life_all)) if life_all else float("nan")),
            "tower_life_p50": (float(np.median(life_all)) if life_all else float("nan")),
            "tower_life_n": int(len(life_all)),
            "tower_life_alive_end": int(len(life_born)),
            "n_tower_born": int(n_born),
            "tower_life_by_type": {int(t): [int(len(v)), float(np.mean(v))]
                                   for t, v in sorted(life_by_type.items())},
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
            "board_dtype": board_dtype,          # **M13**：本局的 board 存储精度（fp32/fp16）
            "class_hist_by_seat": [np.bincount([r["cls"] for r in rows if r["seat"] == s],
                                               minlength=NUM_CLASSES).tolist() for s in (0, 1)],
            # ── 机制诊断（4 项，见 `dia` 的注释）──
            "n_hold_down_avail": int(dia["n_hold_down_avail"]),
            "n_chose_down_there": int(dia["n_chose_down_there"]),
            "n_hold_build_avail": int(dia["n_hold_build_avail"]),
            "n_chose_build_there": int(dia["n_chose_build_there"]),
            "n_light_avail": int(dia["n_light_avail"]),
            "n_light_chosen": int(dia["n_light_chosen"]),
            # ⑤ 判据①（升级类采纳率）的两个口径；分母 = 升级类"可用"的决策数
            "n_upg_avail": int(dia["n_upg_avail"]),
            "n_upg_argmax": int(dia["n_upg_argmax"]),
            "n_upg_chosen": int(dia["n_upg_chosen"]),
            "n_coins_ge90": int(dia["n_coins_ge90"]),
            "n_coins_ge260": int(dia["n_coins_ge260"]),
            "coins_p10": float(np.percentile(dia["coins"], 10)) if dia["coins"] else float("nan"),
            "coins_p50": float(np.percentile(dia["coins"], 50)) if dia["coins"] else float("nan"),
            "coins_p90": float(np.percentile(dia["coins"], 90)) if dia["coins"] else float("nan"),
            # 逐决策金币直方图（**只统计**）：桶 = [0,50) [50,100) [100,150) [150,200) [200,260) [260,∞)
            # 给看板的"iter 详情窗"画金币分布用；三条门槛：闪电 90 / 二级塔 200 / 连升两级 260。
            # ⚠️ 2026-12-13 从 5 桶扩到 6 桶（把原来的 200+ 拆成 200-260 / 260+）：
            #    老 run 的 jsonl 里还是 5 个数，看板按长度自适应（见 `app.js` 的 `coinBins()`）。
            "coins_hist": ([int(x) for x in np.histogram(
                np.clip(np.asarray(dia["coins"], dtype=np.float64), 0, None),
                bins=[0.0, 50.0, 100.0, 150.0, 200.0, 260.0, np.inf])[0]]
                if dia["coins"] else [0, 0, 0, 0, 0, 0]),
            "build_dcoin_sum": float(dia["build_dcoin"]), "n_build": int(dia["n_build"]),
            "down_dcoin_sum": float(dia["down_dcoin"]), "n_down": int(dia["n_down"]),
            # ⭐ coin shaping 的剂量读数（`β_c=0` ⇒ 恒 0 ⇒ 与改动前同值）
            # ⚠️ 这里**不要**再写 `r_env_abs_sum`（它上面 1037 行已经无条件算过了）——
            #    2026-11-27 我曾在这里覆盖成 `dia["sum_abs_r_env"]`（只在 β_c>0 时累加）
            #    ⇒ `β_c=0` 时把 `r_abs_sum_per_game` 静默变成 0（E32 前 6 iter 就是这样）。
            "coin_shape_sum": float(dia["sum_r_shape"]),
            "n_coin_shape_hit": int(dia["n_coin_shape_hit"]),
        })
        if cf_mode != "off":
            stats_out["cf_advantage_samples"] = cf_samples
            stats_out["cf_advantage_seconds"] = float(cf_seconds)
            stats_out["cf_advantage_branches"] = int(cf_branches)
        if external_opponent is not None:
            stats_out["external_wait_s"] = float(external_opponent.stats["total_ms"]) / 1000.0
            stats_out["external_decisions"] = int(external_opponent.stats["asks"])
        if record_replay:
            stats_out["replay"] = {"seed": int(seed), "game_id": int(game_id),
                                   "history": replay_history,
                                   "n_rounds": len(replay_history),
                                   "terminal": terminal, "truncated": not terminal}
    policy.train(_was_training)        # 还原调用方设定的模式（异常路径不还原：那时已经该停了）
    return rows


# ─── 2. 行 → buffer（列式；可直接 torch.save） ──────────────────────────────
def rows_to_buffer(rows: Sequence[dict], *, n_macro: int | None = None,
                   reward_key: str = "reward", check_fields: bool = True,
                   board_dtype: str | None = None) -> RolloutBuffer:
    """把逐决策行变成 `RolloutBuffer`：**`reward = r_env`（环境奖励，不含 aux）+ `q_center` 一列**。

    ⚠️ **D-M2-2**：aux 只在 rollout 算一次（存成 λ-free 的 `q_center`），λ 在 `update()` 里乘
    （`r_eff = r_env + λ·q_center`）⇒ **λ 扫描不用重采**；这里若存 `r_eff` 会与 update 重复计数。

    **M13**：这是 `--buffer-mode copy` 的**旧路径**（`np.stack` 逐列 ⇒ 组装时多一份整表）；
    `board_dtype=None` ⇒ 跟着 rows 里 board 的真实 dtype（fp16 的行不会被升成 fp32）。
    预分配路径见 `rows_to_buffer_prealloc()` / `ResidentPool.collect_prealloc()`。
    """
    rows = list(rows)
    if not rows:
        raise ValueError("空 rows")
    if any(k in row for row in rows for k in RolloutBuffer.FUTURE_COLUMNS):
        return rows_to_buffer_prealloc(rows, n_macro=n_macro, board_dtype=board_dtype,
                                       reward_key=reward_key, check_fields=check_fields)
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
    has_entities = ["entities" in r for r in rows]
    if any(has_entities) and not all(has_entities):
        raise ValueError("hybrid entities 列必须在每行都存在或都不存在")
    if all(has_entities):
        cols["entities"] = torch.as_tensor(
            np.stack([r["entities"] for r in rows], axis=0), dtype=torch.float32)
    if int(cols["avail_mask"].shape[-1]) != n_macro:
        raise ValueError(f"avail_mask 宽 {cols['avail_mask'].shape[-1]} ≠ n_macro {n_macro}")
    return RolloutBuffer.from_tensors(cols, board_dtype=board_dtype)


def buffer_fingerprint(rows: Sequence[dict]) -> dict[str, Any]:
    """轻量指纹（**不进 buffer**）：并行/串行一致性校验用（`logp` 允许 1 ulp 级差异）。"""
    import hashlib

    rows = list(rows)
    h = hashlib.sha256()
    for r in rows:
        h.update(np.asarray(r["board"], dtype=np.float32).tobytes())
        h.update(np.asarray(r["stats"], dtype=np.float32).tobytes())
        if "entities" in r:
            h.update(np.asarray(r["entities"], dtype=np.float32).tobytes())
        if "future_board" in r:
            for key in RolloutBuffer.FUTURE_COLUMNS:
                h.update(np.ascontiguousarray(r[key]))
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
                "board_dtype": str(getattr(buf, "board_dtype", "fp32")),   # **M13**
                "cols": buf.tensors()},          # `tensors()` 而非 `_cols`（快速构造的 buffer 只有缓存）
               str(path))
    return str(path)


def load_buffer(path: str | os.PathLike) -> RolloutBuffer:
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    # **M13**：老 buffer 没有 `board_dtype` ⇒ 从列 dtype 推断（fp16 的列不升回 fp32）
    return RolloutBuffer.from_tensors(blob["cols"], board_dtype=blob.get("board_dtype"))


def write_replay_shard(game_stats: Sequence[dict], out_dir: str | os.PathLike, *,
                       iter_index: int, run_name: str = "", config_id: str = "",
                       notes: str = "") -> str | None:
    """Write one iteration's optional replay histories atomically via replay_min ShardWriter.

    Per-game encoding errors include seed/game_id context. The target is replaced only after
    the writer has closed a complete shard; a failed attempt removes its unique temporary file.
    """
    from test_match.replay_min import CODE_ZLIB, ShardWriter, encode_game

    games = []
    for st in sorted(game_stats, key=lambda x: int(x.get("game_id", -1))):
        rec = st.get("replay")
        if rec is None:
            raise ValueError(f"--save-replays requested but game_id={st.get('game_id')} has no history")
        gid, seed = int(rec["game_id"]), int(rec["seed"])
        history = rec.get("history") or []
        if not history:
            raise ValueError(f"empty replay history: seed={seed} game_id={gid}")
        try:
            blob = encode_game(seed, history)
        except Exception as exc:
            raise ValueError(f"replay_min encode failed: seed={seed} game_id={gid}") from exc
        games.append((gid, seed, blob, bool(rec.get("truncated", False))))
    if not games:
        return None

    replay_dir = Path(out_dir) / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    target = replay_dir / f"iter{int(iter_index):04d}.rpls"
    tmp = replay_dir / f".{target.stem}.{os.getpid()}.{time.time_ns()}.tmp.rpls"
    trunc_n = sum(1 for _, _, _, truncated in games if truncated)
    prov_notes = "; ".join(x for x in (notes, f"truncated={trunc_n}/{len(games)}") if x)
    try:
        with ShardWriter(tmp, frame_games=256, codec=CODE_ZLIB,
                         provenance={"run_name": run_name or Path(out_dir).name,
                                     "config_id": config_id, "iter": int(iter_index),
                                     "created_at": int(time.time()), "seed0": games[0][1],
                                     "notes": prov_notes}) as writer:
            for gid, _seed, blob, _truncated in games:
                writer.add_game(gid, blob)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(target)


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


def _vsep_kw(policy: Policy) -> dict[str, int]:
    """`critic=vsep` 的独立 value CNN 的构造参数（`spec["value_cnn"]`）。"""
    from my_ai.az_intent.ppo_v3_value import vsep_kwargs

    return vsep_kwargs(getattr(policy, "value_head", None))


def policy_spec(policy: Policy, *, ckpt_path: str | os.PathLike | None = None,
                board_dtype: str | None = None) -> dict[str, Any]:
    """从 Policy 实例反推重建它所需的规格（给 worker / ckpt 用）。

    `ckpt_path`：热启用的三网 ckpt（`Policy` 自己不存这个字段 ⇒ 显式传；不给也行，因为
    `backbone` 里已经带全了架构，worker 会用 `AntWarNetwork(**backbone)` 重建后 `strict=True`
    加载 state_dict）。

    **M2c**：多了 `arch`（`bb` | `small`）与 `n_params`。老 spec/ckpt 没有 `arch` ⇒ 默认 `bb`
    （**不会读错架构**：`small` 的 state_dict 键名完全不同，`strict=True` 会立刻报错）。

    **M9**：多了 `head_mlp`（0 = 线性头；64 = 零初始化残差 MLP 头）。老 spec 没有它 ⇒ 默认 0
    （**向后兼容**：老 ckpt 的 `policy_state` 里没有 `class_head_mlp.*` 键 ⇒ 0 才对得上）。

    **M13**：`board_dtype`（**只记录**，`None` ⇒ 不写）。它不影响任何权重/架构 ⇒ `build_policy`
    直接忽略；写进 ckpt 的 spec 是为了事后能看出"这批数据是 fp16 存的"。

    **M14**：多了 `critic`（`none` | `vsmall`）。老 spec 没有它 ⇒ 默认 `none`
    （向后兼容：老 ckpt 的 `policy_state` 里没有 `value_head.*` 键 ⇒ none 才对得上）。
    ⚠️ 这个字段**必须**透传：`critic=vsmall` 的 ckpt 里 `policy_state` 带 `value_head.fc1.weight` 等键，
    worker / 评测端若按 `critic=none` 重建 ⇒ `load_state_dict(strict=True)` 立刻报 unexpected keys。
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
    spec = {"arch": arch,
            "quiet_future": bool(getattr(policy, "quiet_future", False)),
            **({"quiet_future_variant": policy.quiet_future_branch.variant}
               if getattr(policy, "quiet_future", False) else {}),
            **({"hybrid_m": int(getattr(policy, "hybrid_m", 0)),
                "hybrid_rope": bool(getattr(policy, "hybrid_rope", False))}
               if arch == "hybrid" else {}),
            "n_params": int(sum(p.numel() for p in policy.parameters())),
            "small": (dict(getattr(policy, "small_kw", None) or {}) if arch == "small" else None),
            "backend": str(getattr(policy, "backend", "full")),
            "ckpt_path": (None if ckpt_path is None else str(ckpt_path)),
            "backbone": backbone,
            "macro": [int(c) for c in policy.macro_classes],
            "head_stats": bool(getattr(policy, "head_stats", True)),
            "head_mlp": head_mlp,
            "critic": str(getattr(policy, "critic", "none")),     # **M14**：none | vsmall | vsep
            # **M14d**：`critic=vsep` 的独立 value CNN 形状（worker/评测端重建用；其他情况不写）
            **({"value_cnn": _vsep_kw(policy)} if str(getattr(policy, "critic", "none")) == "vsep"
               else {}),
            "stats_dim": policy_stats_dim(policy),
            "device": str(getattr(policy, "device", "cpu"))}
    if board_dtype is not None:
        spec["board_dtype"] = str(board_dtype).lower()
    return spec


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
    critic = str(spec.get("critic") or "none")    # **M14**：老 spec 没有 critic ⇒ none（向后兼容）
    vcnn = spec.get("value_cnn") or {}            # **M14d**：vsep 的独立 value CNN 形状
    pol = Policy(spec.get("macro"),
                 # `small` 从零训 ⇒ 不吃任何 ckpt 权重（类头 bias 的热启动走 ppo_v3_warm）
                 ckpt_path=(None if arch == "small" else spec.get("ckpt_path")),
                 warm_start=(False if arch == "small" else bool(spec.get("ckpt_path"))),
                 head_stats=bool(spec.get("head_stats", True)),
                 backend=str(spec.get("backend", "full")),
                 stats_dim=int(spec.get("stats_dim", 42)), device=device, seed=seed,
                 arch=arch, small_ch=small.get("ch"), small_conv=small.get("n_conv"),
                 small_dropout=small.get("dropout"), head_mlp=head_mlp, critic=critic,
                 value_ch=vcnn.get("ch"), value_conv=vcnn.get("n_conv"),
                 hybrid_m=spec.get("hybrid_m", 0), hybrid_rope=spec.get("hybrid_rope", False),
                 quiet_future=bool(spec.get("quiet_future", False)),
                 quiet_future_variant=spec.get("quiet_future_variant", "plain"))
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
    _W.update({"policy": pol, "aux_lam": aux_lam, "out_dir": out_dir, "games": {}})
    if os.environ.get("AZAI_PPO_V3_COLLECT_VERBOSE", "1").strip() not in ("0", "off", "false"):
        print(f"[collect][worker {os.getpid()}] init {time.perf_counter() - t0:.1f}s"
              f"（torch import + 策略 + facade 自检）", file=sys.stderr, flush=True)


def _unpack_job(job: tuple) -> tuple[Any, list[int], list[int], int, str, dict | None, bool]:
    """`(state, seeds, gids, max_rounds[, board_dtype[, logit_bonus[, record_replay]]])`。

    第 5 项是 M12 的老格式（⇒ fp32）；第 6 项是**变体 B 的冻结偏置**（`None`/缺省 ⇒ 一行都不多跑）。
    尾部可选 ⇒ **老 job 元组的语义一字不变**（不是"传了一个 None 占位"）。
    """
    bonus = job[5] if len(job) >= 6 else None
    record_replay = bool(job[6]) if len(job) >= 7 else False
    if len(job) >= 5:
        return job[0], job[1], job[2], int(job[3]), str(job[4]), bonus, record_replay
    return job[0], job[1], job[2], int(job[3]), "fp32", bonus, record_replay


def _play_games(pol: Policy, seeds: Sequence[int], game_ids: Sequence[int], max_rounds: int,
                feat: Any, aux: Any, board_dtype: str = "fp32",
                logit_bonus: dict | None = None,
                record_replays: bool = False) -> tuple[list[dict], list[dict]]:
    """连打几局：返回 `(rows, 每局 stats)`；`stats[i]["n_rows"]` = 该局的决策数（**M13** 的清单）。"""
    rows: list[dict] = []
    stats: list[dict] = []
    one_seat = os.environ.get("AZAI_PPO_V3_ONE_TRAIN_SEAT", "0") == "1"
    external_every = int(os.environ.get("AZAI_PPO_V3_RUNNERUP_EVERY", "0"))
    if external_every < 0 or (external_every and not one_seat):
        raise ValueError("runner-up mixture requires one training seat and a nonnegative interval")
    _rec_dir = os.environ.get("AZAI_S1HP_TIE_REC_DIR", "").strip()
    _distill_dir = os.environ.get("AZAI_PPO_V3_ADAPTIVE_DISTILL_DIR", "").strip()
    if _distill_dir:
        from my_ai.az_intent.ppo_v3_adaptive_distill import position_decider, save_game
        if os.environ.get("AZAI_PPO_V3_POS_SOURCE", "").strip() != "adaptive_flat":
            raise ValueError("adaptive distill sidecars require adaptive_flat position source")
    else:
        position_decider = None
        save_game = None
    if _rec_dir:
        Path(_rec_dir).mkdir(parents=True, exist_ok=True)
    for seed, gid in zip(seeds, game_ids):
        st: dict[str, Any] = {}
        n0 = len(rows)
        options = dict(max_rounds=int(max_rounds), game_id=int(gid), feat=feat, aux=aux, stats_out=st,
                       board_dtype=board_dtype, logit_bonus=logit_bonus,
                       position_decider=position_decider, record_replay=record_replays)
        ordinal = int(gid) % 10000
        train_seat = ordinal % 2
        options["train_seat"] = train_seat if one_seat else None
        use_runnerup = external_every > 0 and (ordinal // 2) % external_every == 0
        if use_runnerup:
            from test_match.runnerup_oracle import RunnerUpOracle

            with RunnerUpOracle(int(seed), player=1 - train_seat, timeout=60, keep_history=False) as opponent:
                game_rows = collect_game_policy(pol, int(seed), external_opponent=opponent, **options)
        else:
            game_rows = collect_game_policy(pol, int(seed), **options)
        if one_seat:
            st.update(train_seat=train_seat, training_decisions=len(game_rows),
                      opponent_policy="runnerup" if use_runnerup else "selfplay")
        if save_game is not None:
            n_trace, n_bytes = save_game(game_rows, seed=int(seed), game_id=int(gid),
                                         out_dir=_distill_dir)
            st["adaptive_distill_samples"] = int(n_trace)
            st["adaptive_distill_bytes"] = int(n_bytes)
            print(f"[distill] iter={int(gid)//10000} game_id={gid} seed={seed} "
                  f"samples={n_trace} bytes={n_bytes}", flush=True)
        rows.extend(game_rows)
        st["n_rows"] = len(rows) - n0                     # **M13**：预分配要靠这个数
        _dump_tie_rec(st, int(seed), int(gid), _rec_dir)   # **E26**：平局明细（默认关 ⇒ 空转）
        stats.append(st)
    return rows, stats


def _dump_tie_rec(st: dict[str, Any], seed: int, gid: int, rec_dir: str) -> None:
    """**E26**：把本局的"平局明细"（`light_s1hp.TIE_REC`）写到 `<dir>/tie_rec_pid<pid>.jsonl`。

    只读诊断：`AZAI_S1HP_TIE_REC` 没开 ⇒ 记录表恒空 ⇒ 这里立刻返回（默认零开销/零文件）。
    文件名按 pid 分开 ⇒ 8 个 worker 并发追加互不干扰（局内一次性 `write`）。
    """
    if not rec_dir:
        return
    from my_ai.az_intent.light_s1hp import drain_tie_rec
    rec = drain_tie_rec()
    st["tie_rec_n"] = int(len(rec))
    if not rec:
        return
    path = Path(rec_dir) / f"tie_rec_pid{os.getpid()}.jsonl"
    with open(path, "a", encoding="utf-8") as fh:
        for r in rec:
            r = dict(r)
            r["seed"] = int(seed)
            r["game_id"] = int(gid)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _idx_fn(fn: Any):
    """把 `fn(job)` 包成 `fn((idx, job)) -> (idx, fn(job))`（顶层函数 ⇒ 可 pickle，供 imap 用）。"""
    return _IdxCall(fn)


class _IdxCall:
    """可 pickle 的小包装：`__call__((idx, job))` ⇒ `(idx, fn(job))`。"""

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __call__(self, pair: tuple) -> tuple:
        idx, job = pair
        return int(idx), self.fn(job)


def _collect_chunk(job: tuple) -> dict[str, Any]:
    """worker 的一**批**局：`(state_dict|None, seeds, game_ids, max_rounds[, board_dtype])`。

    先把 `state_dict` 装进本 worker 的策略（每次 iteration 换权重就靠这一步），再连打几局
    ⇒ **常驻池**（D-M2-3）里 spawn/import 只付一次，每 iter 只付一次 state_dict 的 pickle（~2 MB）。

    ⚠️ 这是 `--buffer-mode copy` 的路径：`rows` 要**整份 pickle 回主进程**（本身就占一份内存）。
    预分配路径走 `_collect_play` / `_collect_dump`（两阶段 + 共享内存），见 `collect_prealloc`。
    """
    state, seeds, game_ids, max_rounds, board_dtype, logit_bonus, record_replay = _unpack_job(job)
    pol = _W["policy"]
    if state is not None:
        pol.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
        pol.eval()                                # BN：必须 eval（P1）
    aux = resolve_aux(_AUTO, lam=_W["aux_lam"])
    feat = default_feat()
    rows, stats = _play_games(pol, seeds, game_ids, max_rounds, feat, aux, board_dtype,
                              logit_bonus=logit_bonus, record_replays=record_replay)
    out: dict[str, Any] = {"seeds": list(seeds), "stats": stats}
    out_dir = _W.get("out_dir")
    if out_dir:                                   # 大 batch：落到磁盘，只回传路径（省 IPC 内存）
        path = Path(out_dir) / f"rows_chunk{os.getpid()}_{int(seeds[0]):06d}.pt"
        torch.save(rows, str(path))
        out["path"] = str(path)
    else:
        out["rows"] = rows
    return out


def _collect_play(job: tuple) -> dict[str, Any]:
    """**M13 阶段 1**：打局，但 rows **留在本 worker 里**（`_W["games"]`），只回传清单。

    回传的是 `{每局 n_rows, stats}`（几十 KB）⇒ 主进程拿到总数就能**一次性分配**，
    没有任何一份整表要跨进程搬。rows 在阶段 3 被 `_collect_dump` 写进共享内存后才 `pop` 掉。
    """
    state, seeds, game_ids, max_rounds, board_dtype, logit_bonus, record_replay = _unpack_job(job)
    pol = _W["policy"]
    if state is not None:
        pol.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
        pol.eval()
    aux = resolve_aux(_AUTO, lam=_W["aux_lam"])
    feat = default_feat()
    rows, stats = _play_games(pol, seeds, game_ids, max_rounds, feat, aux, board_dtype,
                              logit_bonus=logit_bonus, record_replays=record_replay)
    games = _W.setdefault("games", {})
    off = 0
    for st in stats:                              # rows 是连续的 ⇒ 切片（**只切引用，不拷数据**）
        n, gid = int(st["n_rows"]), int(st["game_id"])
        games[gid] = rows[off:off + n]
        off += n
    return {"stats": stats,
            "n_rows": {int(s["game_id"]): int(s["n_rows"]) for s in stats},
            "board_dtype": str(board_dtype)}


def _play_to_file(job: tuple) -> dict[str, Any]:
    """One game per job, so worker RAM does not scale with games per iteration."""
    play_job, directory, layout, verify, reward_key = job
    result = _collect_play(play_job)
    (gid,) = result["n_rows"]
    rows = _W["games"].pop(gid)
    plan = column_plan(len(rows), **layout)
    raw = np.memmap(Path(directory) / f"{gid}.bin", mode="w+", dtype=np.uint8,
                    shape=(max(plan["nbytes"], 1),))
    cols = columns_from_buffer(raw, plan)
    if write_rows_into(cols, 0, rows, reward_key=reward_key) != len(rows):
        raise RuntimeError(f"incomplete spool for game {gid}")
    if verify:
        result["fp"] = rows_fingerprint(rows, reward_key=reward_key,
                                        board_dtype=plan["board_dtype"])
    return result


def _copy_game(path, plan, dest, offset):
    raw = np.memmap(path, mode="r", dtype=np.uint8)
    for key, src in columns_from_buffer(raw, plan).items():
        dest[key][offset:offset + len(src)] = src


def _collect_dump(job: tuple) -> dict[str, Any]:
    """**M13 阶段 3（shm）**：把自己那几局的行**逐行 memcpy 进共享内存的预分配列**。

    `(offsets, plan, shm_name, verify, reward_key)`；`offsets = {game_id: 行偏移}`（全体局）。
    每写完一局就 `pop` 掉该局 rows ⇒ worker 侧内存随写随还，**同一时刻只有 1 份 board**。
    `verify` 时再算一次**源**指纹（主进程在目标切片上重算并核对 ⇒ 抓"偏移写错"）。

    ⚠️ **M14 修复**：原签名是 `(targets, ...)`（job i 只处理 chunk i 的 game_id），但
    `multiprocessing.Pool.map` **不保证**任务落到"上一次打了这批局的同一个 worker"上
    （实测 64 局 / 8 workers 必现 `KeyError: 4`，8 局 / 2 workers 只是运气好）。
    现在每个 job 的含义是"**把你自己手上的局写进去**"，偏移从全局 `offsets` 查 ⇒
    与"任务 ↔ worker"的对应关系**完全无关**。
    """
    from multiprocessing import shared_memory

    offsets, plan, shm_name, verify, reward_key = job
    t0 = time.perf_counter()
    games = _W.setdefault("games", {})
    shm = shared_memory.SharedMemory(name=str(shm_name))     # ← attach 主进程建的那一段
    written, fps, t_write = 0, [], 0.0
    try:
        cols = columns_from_buffer(shm.buf, plan)
        for gid in list(games.keys()):
            if int(gid) not in offsets:
                raise KeyError(f"worker 手上有一局 game_id={gid} 不在本 iter 的 offsets 里"
                               f"（跨 iter 串了？）")
            off = int(offsets[int(gid)])
            rows = games.pop(int(gid))                        # 先摘下来（本局独占）
            t1 = time.perf_counter()
            written += write_rows_into(cols, off, rows, reward_key=reward_key)
            t_write += time.perf_counter() - t1
            if verify:
                fps.append({"game_id": int(gid), "offset": off,
                            "fp": rows_fingerprint(rows, reward_key=reward_key,
                                                   board_dtype=plan["board_dtype"])})
            del rows                                          # 本局内存立刻还回去
    finally:
        shm.close()                                           # 关闭视图（段本身由主进程持有）
    return {"written": int(written), "fps": fps, "write_s": t_write,
            "wall_s": time.perf_counter() - t0}


def _collect_dump_stream(job: tuple) -> list[dict]:
    """**M13 阶段 3（stream 回退）**：把这批局的行整份回传，主进程**收到一块立刻写进预分配列**。

    代价：这一块的行在"主进程收到 → 写进预分配"之间**多存在一份**（一局 ≈ 20 MB），
    但不再有 `np.stack` 的整表临时拷贝 ⇒ 峰值 ≈ 2×（vs 老路径的 2–3×）。
    **M14**：与 `_collect_dump` 同样的修复 —— job 的含义是"把你自己手上的局回传"，
    偏移由全局 `offsets` 查（`Pool.map` 没有 task↔worker 亲和性）。
    """
    offsets, verify, reward_key, board_dtype = job
    games = _W.setdefault("games", {})
    out: list[dict] = []
    for gid in list(games.keys()):
        if int(gid) not in offsets:
            raise KeyError(f"worker 手上有一局 game_id={gid} 不在本 iter 的 offsets 里")
        off = int(offsets[int(gid)])
        rows = games.pop(int(gid))
        out.append({"game_id": int(gid), "offset": off, "rows": rows,
                    "fp": (rows_fingerprint(rows, reward_key=reward_key,
                                            board_dtype=board_dtype) if verify else None)})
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

    def _map(self, fn: Any, jobs: list) -> list:
        return self._pool.map(fn, jobs) if self._pool is not None else [fn(j) for j in jobs]

    def _map_tracked(self, fn: Any, jobs: list, live_path: Any = None, *,
                     iter_no: int | None = None, total: int | None = None) -> list:
        """和 `_map` 语义**逐位相同**，只是顺便把"完成了几块/几局"写进 `live.json`。

        用 `imap_unordered` 拿到"完成一块就回调"的能力，再**按 job 下标复位**顺序
        ⇒ 返回的 `results` 与 `pool.map` 完全一致（顺序也一样），训练语义零变化。
        只有 `live_path` 给定时才走这条路，否则直接 `_map`。
        """
        if not live_path:
            return self._map(fn, jobs)
        tr = live_progress.Tracker(live_path, iter=iter_no, total=total)
        out: list = [None] * len(jobs)
        for k, res in enumerate(self._imap(_idx_fn(fn), list(enumerate(jobs)))):
            idx, payload = res
            out[idx] = payload
            stats = (payload.get("stats") or []) if isinstance(payload, dict) else []
            n_games = len(stats) if stats else 1
            # 行数：`_collect_chunk` 直接给 rows；`_collect_play` 只给每局的 n_rows
            n_rows = len(payload.get("rows") or []) if isinstance(payload, dict) else 0
            if not n_rows and stats:
                n_rows = sum(int(s.get("n_rows") or 0) for s in stats)
            tr.advance(n_games, n_rows)
        tr.finish("assemble")
        return out

    def _imap(self, fn: Any, jobs: list) -> Any:
        """**边算边取**（`imap_unordered`）：主进程收到一块就能处理一块并立刻释放。

        ⚠️ 单进程兜底（`self._pool is None`）**必须是惰性生成器**：写成 `iter([fn(j) for j in jobs])`
        会先把所有 job 全跑完再返回 ⇒ 实时进度会"卡 0 到最后一下跳到满"。
        """
        if self._pool is not None:
            return self._pool.imap_unordered(fn, jobs)
        return (fn(j) for j in jobs)

    def collect(self, state: dict, seeds: Iterable[int], *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                game_id0: int = 0, rows_out: list | None = None, board_dtype: str = "fp32",
                sort_by_game: bool = False, logit_bonus: dict | None = None,
                record_replays: bool = False,
                live_path: Any = None, iter_no: int | None = None,
                ) -> tuple[list[dict], list[dict], dict[str, float]]:
        """`policy.state_dict()` + seeds ⇒ `(rows, 每局汇总, 耗时分解)`（**copy 路径**，M12 行为不变）。

        `sort_by_game=True` ⇒ 行按 `game_id` **稳定排序**（同局内顺序不变）：这样 copy 与
        prealloc 两条路径的**行序一致**，`assert_buffers_equal` 才能逐位比对（冒烟用）。
        `logit_bonus`（**变体 B**，默认 None ⇒ job 元组长度与语义都不变）：见 `collect_game_policy`。
        """
        seeds = [int(s) for s in seeds]
        if not seeds:
            raise ValueError("seeds 为空")
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        # 开了实时进度（`live_path`）⇒ **一局一个 job**：按 workers 切块时所有块几乎同时结束，
        # 进度会"0 卡 90% 的时间、然后一下跳到 100%"（用户实测：64 局/8 workers、每局 40 s ⇒
        # 一块 4 局 = 160 s 才动一次）。一局一个 job 后大约每 40 s 动一次；
        # 代价是多 pickle 几份 state_dict（每份 ~2 MB，64 局 ≈ 128 MB/iter，相对分钟级的打局可忽略）。
        # **不传 live_path 时切法一字不改**（老行为逐位不变）。
        n_chunk = (len(seeds) if live_path
                   else max(1, min(self.workers, len(seeds))))
        pairs = [(int(s), int(game_id0) + i) for i, s in enumerate(seeds)]
        chunks = [pairs[i::n_chunk] for i in range(n_chunk)]      # 交错切分（局长差异小，够均衡）
        jobs = [self._job(state, ch, int(max_rounds), str(board_dtype), logit_bonus,
                          record_replays=record_replays)
                for ch in chunks]
        t0 = time.perf_counter()
        results = self._map_tracked(_collect_chunk, jobs, live_path, iter_no=iter_no,
                                    total=len(seeds))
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
        if sort_by_game:                    # 稳定排序 ⇒ 同局内的顺序不变；只为与 prealloc 对齐
            rows.sort(key=lambda r: int(r["game_id"]))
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

    @staticmethod
    def _job(state: dict | None, ch: list[tuple[int, int]], max_rounds: int,
             board_dtype: str, logit_bonus: dict | None,
             *, record_replays: bool = False) -> tuple:
        """组一个 worker job。`logit_bonus is None` ⇒ **仍是 5 元组**（老格式，逐位/语义都不变）。"""
        base = (state, [p[0] for p in ch], [p[1] for p in ch], int(max_rounds), str(board_dtype))
        if not record_replays:
            return base if logit_bonus is None else base + (logit_bonus,)
        return base + (logit_bonus, True)

    def collect_prealloc(self, state, seeds, *, ipc="shm", spool_dir=None, **kwargs):
        """File IPC stages individual games separately from the final mapped buffer."""
        if ipc == "file":
            with tempfile.TemporaryDirectory(dir=spool_dir, prefix="ppo-games-") as tmp:
                return self._collect_prealloc(state, seeds, ipc=ipc, staging=Path(tmp), **kwargs)
        return self._collect_prealloc(state, seeds, ipc=ipc, **kwargs)

    def _collect_prealloc(self, state: dict | None, seeds: Iterable[int], *, n_macro: int,
                         staging: Path | None = None,
                         max_rounds: int = DEFAULT_MAX_ROUNDS, game_id0: int = 0,
                         board_dtype: str = "fp32", ipc: str = "shm",
                         stats_dim: int | None = None, verify: bool = True,
                         reward_key: str = "reward",
                         board_shape: Sequence[int] = BOARD_SHAPE,
                         logit_bonus: dict | None = None,
                         record_replays: bool = False,
                         live_path: Any = None, iter_no: int | None = None,
                         ) -> tuple[RolloutBuffer, list[dict], dict[str, Any]]:
        """**M13 预分配路径**：两阶段 + (共享内存 | 分块流式) ⇒ `(buffer, 每局汇总, 耗时/内存)`。

        1. `_collect_play`：打局，rows 留在 worker；只回传 `(每局 n_rows, stats)`；
        2. 主进程按 `Σn_rows` **一次性**分配所有列（`column_plan` 布局）：`ipc="shm"` ⇒
           `SharedMemory`（页文件后备，**不占物理页**）；`ipc="stream"` ⇒ 普通 `np.empty`；
        3. `ipc="shm"`：`_collect_dump` 让 worker **直接把行 memcpy 进共享内存**（不走 pickle）；
           `ipc="stream"`：`_collect_dump_stream` 分块回传，主进程**收到一块立刻写进预分配列**。

        ⇒ board 的常驻份数：shm ≈ **1×**（worker rows 与共享内存此消彼长，全程只有一份）；
        stream ≈ **1× + 在飞 chunk**（1/8 表；worker 交出一块、主进程写进去，worker 侧随即释放）。
        两条都不再有 `np.stack` 的**整表**临时拷贝（那才是 2–3× 的元凶）。
        `verify=True` 时逐局核对指纹（worker 算源、主进程算目标切片）。

        行序：**按 `game_id` 升序、局内保持采集顺序**（与 `pool.collect(sort_by_game=True)` 一致）。
        """
        seeds = [int(s) for s in seeds]
        if not seeds:
            raise ValueError("seeds 为空")
        if ipc not in ("shm", "stream", "file"):
            raise ValueError(f"unknown prealloc ipc {ipc!r}")
        bd = str(board_dtype).lower()
        # 同 `collect()`：开实时进度就一局一个 job（太粗的话进度会"卡在 0 然后跳满"）
        n_chunk = (len(seeds) if live_path or ipc == "file"
                   else max(1, min(self.workers, len(seeds))))
        pairs = [(int(s), int(game_id0) + i) for i, s in enumerate(seeds)]
        chunks = [pairs[i::n_chunk] for i in range(n_chunk)]
        n_chunks = len(chunks)
        t_all0 = time.perf_counter()

        # ── 阶段 1：打局（rows 留在 worker，只回传清单）────────────────────────────
        jobs = [self._job(state, ch, int(max_rounds), bd, logit_bonus,
                          record_replays=record_replays) for ch in chunks]
        t0 = time.perf_counter()
        # 粒度 = **每个 worker 块**（`n_chunk = min(workers, 局数)`，8 workers ⇒ 32 局 8 次更新）
        entity_shape = None
        if self.spec.get("arch", "bb") == "hybrid":
            from my_ai.az_intent.ppo_hybrid_observation import ENTITY_SHAPE
            entity_shape = ENTITY_SHAPE
        layout = dict(n_macro=n_macro, board_shape=board_shape, board_dtype=bd,
                      stats_dim=int(stats_dim if stats_dim is not None else self.spec.get("stats_dim", 42)),
                      entity_shape=entity_shape, quiet_future=bool(self.spec.get("quiet_future", False)))
        play = _collect_play
        if ipc == "file":
            play = _play_to_file
            jobs = [(job, staging, layout, verify, reward_key) for job in jobs]
        results = self._map_tracked(play, jobs, live_path, iter_no=iter_no,
                                    total=len(seeds))
        file_fps = {next(iter(r["n_rows"])): r["fp"] for r in results if "fp" in r}
        t_play = time.perf_counter() - t0
        n_of: dict[int, int] = {}
        stats: list[dict] = []
        for res in results:
            stats.extend(res["stats"])
            for gid, n in res["n_rows"].items():
                n_of[int(gid)] = int(n)
        del results
        stats.sort(key=lambda s: int(s["game_id"]))
        rss_play, ch_play = _proc_rss_mb(), _children_rss_mb()

        # ── 阶段 2：一次性分配（**这一块内存就是最终 buffer**）──────────────────────
        gids = sorted(n_of)
        offsets: dict[int, int] = {}
        off = 0
        for g in gids:
            offsets[g] = off
            off += int(n_of[g])
        n_total = off
        plan = column_plan(n_total, **layout)
        t0 = time.perf_counter()
        shm = None
        if str(ipc) == "shm":
            from multiprocessing import shared_memory

            shm = shared_memory.SharedMemory(create=True, size=max(int(plan["nbytes"]), 1))
            cols = columns_from_buffer(shm.buf, plan)
            resources: list[Any] = [shm]
            shm_name: str | None = shm.name
        elif ipc == "file":
            # The mapping stays alive through ndarray views held by external tensors.
            with tempfile.TemporaryFile(dir=staging.parent) as backing:
                backing.truncate(max(plan["nbytes"], 1))
                raw = np.memmap(backing, mode="r+", dtype=np.uint8)
            cols, resources, shm_name = columns_from_buffer(raw, plan), [], None
        else:
            raw = np.empty(max(int(plan["nbytes"]), 1), dtype=np.uint8)
            cols, resources, shm_name = columns_from_buffer(raw, plan), [raw], None
        t_alloc = time.perf_counter() - t0
        rss_alloc = _proc_rss_mb()

        # ── 阶段 3：写进预分配列（shm：worker 直写；stream：分块回传后主进程写）──────
        written, fps = 0, []
        t0 = time.perf_counter()
        try:
            if str(ipc) == "shm":
                # ⚠️ **M14 修复**：每个 job = "把**你自己**手上的局写进去"（偏移查全局 `offsets`）。
                # 原来按 chunk 切 targets 依赖 `Pool.map` 的 task↔worker 亲和性（**不存在**），
                # 64 局 / 8 workers 实测必现 `KeyError`。
                dump_jobs = [(offsets, plan, shm_name, bool(verify), reward_key)
                             for _ in range(max(1, int(self.workers)))]
                for res in self._map(_collect_dump, dump_jobs):
                    written += int(res["written"])
                    fps.extend(res["fps"])
            elif ipc == "file":
                for gid in gids:
                    path = staging / f"{gid}.bin"
                    _copy_game(path, column_plan(n_of[gid], **layout), cols, offsets[gid])
                    path.unlink()
                    written += n_of[gid]
                    if verify:
                        fps.append(dict(game_id=gid, offset=offsets[gid], fp=file_fps[gid]))
            else:
                stream_jobs = [(offsets, bool(verify), reward_key, bd)
                               for _ in range(max(1, int(self.workers)))]
                for chunk_res in self._imap(_collect_dump_stream, stream_jobs):
                    for gi in chunk_res:                    # ← 收到一块**立刻**写进预分配
                        written += write_rows_into(cols, int(gi["offset"]), gi["rows"],
                                                   reward_key=reward_key)
                        if gi["fp"] is not None:
                            fps.append({"game_id": int(gi["game_id"]),
                                        "offset": int(gi["offset"]), "fp": gi["fp"]})
                        gi["rows"] = None                   # 立刻释放这一局
                    del chunk_res
            t_dump = time.perf_counter() - t0
            if int(written) != int(n_total):
                raise AssertionError(f"写入行数 {written} ≠ 清单总数 {n_total}")
            if verify:                                     # 指纹核对（抓"偏移写错"）
                bad = []
                for f in fps:
                    got = columns_fingerprint(cols, int(f["offset"]), int(f["fp"]["n"]))
                    if got["sha256"] != f["fp"]["sha256"]:
                        bad.append(int(f["game_id"]))
                if bad:
                    raise AssertionError(f"预分配写入校验失败：{len(bad)}/{len(fps)} 局的指纹不符"
                                         f"（game_id {bad[:5]}…）⇒ 偏移/布局写错了")
        except BaseException:
            if shm is not None:
                shm.close()                                # 失败也要把段还回去（Windows：最后一个
            raise                                          #             句柄关掉就销毁）
        rss_dump, ch_dump = _proc_rss_mb(), _children_rss_mb()

        buf = RolloutBuffer.from_tensors(cols, board_dtype=bd, resources=resources)
        t_total = time.perf_counter() - t_all0
        busy = float(sum(float(s.get("wall_s", 0.0)) for s in stats))
        timing: dict[str, Any] = {
            "buffer_mode": "prealloc", "ipc": str(ipc), "workers": self.workers,
            "pool_s": t_play + t_dump, "play_s": t_play, "alloc_s": t_alloc, "dump_s": t_dump,
            "assemble_s": t_alloc, "total_s": t_total, "busy_s": busy,
            "busy_per_worker_s": busy / max(self.workers, 1),
            "ipc_overhead_s": max(0.0, (t_play + t_dump) - busy / max(self.workers, 1)),
            "n_rows": int(n_total), "n_games": len(stats), "n_chunks": n_chunks,
            "plan_bytes": int(plan["nbytes"]), "written": int(written),
            "verified_games": len(fps),
            "rss_mb_after_play": rss_play, "children_rss_mb_after_play": ch_play,
            "rss_mb_after_alloc": rss_alloc,
            "rss_mb_after_dump": rss_dump, "children_rss_mb_after_dump": ch_dump,
        }
        if self.verbose:
            print(f"[collect][prealloc/{ipc}] {len(stats)} 局 / {n_total} 决策 / wall {t_total:.1f}s"
                  f"（打局 {t_play:.1f}s + 分配 {t_alloc:.2f}s + 写入 {t_dump:.1f}s；"
                  f"workers={self.workers}）；buffer {plan['nbytes'] / 1e6:.0f} MB "
                  f"（board {plan['specs']['board']['nbytes'] / 1e6:.0f} MB, {bd}）；"
                  f"RSS 主 {rss_play:.0f}→{rss_alloc:.0f}→{rss_dump:.0f} MB / "
                  f"worker 合计 {ch_play:.0f}→{ch_dump:.0f} MB"
                  + (f"；指纹核对 {len(fps)} 局 ✓" if verify else ""), flush=True)
        return buf, stats, timing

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
