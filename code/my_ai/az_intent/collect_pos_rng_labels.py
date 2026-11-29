# -*- coding: utf-8 -*-
"""**位置标签采集器 v5**：RNG 重掷 × K + HOLD 基线（CRN）+ 并行 —— 建塔（类 0）/ **闪电（类 17）**。

规格 / 口径（**唯一来源，本脚本不重新讨论**）
--------------------------------------------
* `docs/plan_posnet_retrain_20261115.md` §3.1/§3.2/§3.3/§4：
  **标签 = `HP@H`**；**建塔 H=16**、闪电 H=32；**K≥32**；类内 per-decision z-score；**不换 V、不混合**；
* `docs/value_vs_hp_agreement_20261115.md` §0/§5：为什么不用 `V(叶子)`（压缩 2~4× + 闪电有位置相关偏差）；
* `docs/plan_pos_rng_collect_pilot_20261115.md`：本采集器的**计划 + 抽样规则 + 判据**（预注册）。

一句话
------
对每个「该类合法（且能真的执行）」的决策点，取 **12 格**（4 = posnet top + 8 = 均匀随机），
每格跑 **K=32 条重掷流**，**HOLD 基线共用同一批流**（CRN 配对）⇒ `Δ(cell,k) = HP@H(cell,k) − HP@H(HOLD,k)`；
落盘 `training_history/pos_rng/<tag>.npz`（字段与 `train_pos_rollout.py` 的 loader 对齐）。

v5（2026-11-17）：**`--cls` 类参数（建塔 0 / 闪电 17）** —— 让闪电通道可采、可训
------------------------------------------------------------------------------
v2~v4 把类硬编码成建塔（`cls=0`），但规格一直是「建塔 H=16、**闪电 H=32**」
（`docs/plan_posnet_retrain_20261115.md` §3.2）⇒ 重训出来的位置网 **闪电通道从没训过**
（`chan60_k128.npz` 的 `cls` 全是 0）。本版加：

* `--cls {0,17}`（默认 **0**，且默认路径**逐位不变**：同参数下 npz 全数组与旧版相同，
  见 `docs/pos_label_class17_support_20261117.md`）；
* 合法格 / 任务构造 / HOLD 基线 / npz 的 `cls` 字段一律用该值：
  - 建塔：`legal_cells(st, pl, 0)` = 33 个高地格里的可建格（挡塔/钱不够会少）；
  - **闪电**：`legal_cells(st, pl, 17)` = 271 个「非 VOID」格；任务用
    `OperationType.USE_LIGHTNING_STORM(21)`（`cls_op()`），落点就是闪电的落点；
* **dp 过滤按类分开**：建塔 = 合法格非空；**闪电额外要求「此刻放得出来」**
  （`--require-castable`，闪电自动开、建塔忽略）—— 口径与部署搜索**同一个门控**
  `sparse_ucb.class_legal_mask(..., "fireable")[17]` ≡ `weapon_cooldowns[·,1]==0 ∧ coins>=90`
  （由 `my_ai.fireable_features` 算，**不在这里硬编码 90/冷却值**）。
  为什么必须卡：闪电的位置层合法格是 271 个非 VOID 格，但**放不出来时**引擎会静默丢弃该 op
  ⇒ 整批标签恒等于 0、`applied` 全 False，纯粹浪费 rollout（v2 的建塔路径没这个问题：建塔的
  `legal_cells` 本身就按钱过滤过）；
* `--mode verify/analyze/sweep` 全部跟着 `--cls` 走（`analyze` 头部的类名、方向自检口径按类切换）。

⚠️ 闪电标签的注意点（别照抄建塔的结论）
----------------------------------------
1. **闪电的 H 必须重扫**：闪电是**瞬时效果**（一次性 20 点蚁伤 + 半径 3），不是建塔那种
   「持续挡路、越久越值钱」的机制 ⇒ 建塔的 `H=16`（主标签）/`H=32`（评估）不一定对闪电最优。
   **直觉上 H=8 该更好**（短视界少掺蚂蚁后续重生的噪声），但**本批实测相反**：H=8 最差
   （`docs/pos_label_class17_support_20261117.md`：V4=Δus@8 的 ρ50 +0.500 / gain +0.53 HP，
   而 V2=Δus@16 +0.777/+1.38、V3=Δus@32 +0.770/+2.36）⇒ **别猜、别照抄，用 `--mode sweep`
   在同一份 npz 上实测**。一次 rollout 就落了 `H=8/16/32/64/T` 五个视界 ⇒ 重扫零额外成本。
2. **落点语义完全不同**：闪电的「位置」是**半径 3 的 AoE 中心**，价值来自「那一圈里有几只敌蚁」，
   是**强位置相关**的（不是建塔那种「离我家越近越好」的单调先验）⇒ `pos` 通道（`am[17]`）
   在闪电上的先验质量要重测（现役 posnet 的 17 通道同样没训过）；
3. **一局能放的次数很少**（`cost=90` 金币 + 冷却）⇒ 闪电的 dp 天然稀疏，`--games` 要给够；
4. **HOLD 基线 = 不放闪电**（与建塔同构：`act=None`），CRN 配对口径不变 ⇒ `Δ` 就是
   「在这个格放一发闪电」的因果效应。

v3（2026-11-16）：**分字段落盘 `hp_us` / `hp_opp`**（通道扫描）
-------------------------------------------------------------
上一轮 pilot 只存了 `hp_us − hp_opp`（`docs/pos_label_collect_pilot_20261115.md`），闸门未过。
引擎里**基地血只由「到达」改变**（`game.cpp` 的 `ant_arrive` 段无条件 `set_hp(-1)`）⇒
`hp_us` 单独就隔离了「**敌方到达**」= 塔的真实机制（挡路/推迟），而 `hp_us − hp_opp` 把
「我方到达」的独立噪声混了进来。所以要**在同一批 rollout 上**横比 6 个标签通道变体：
`V1=Δ(us−op)@16 / V2=Δus@16 / V3=Δus@32 / V4=Δus@8 / V5=Δ(us−0.5op)@16 / V6=Δ(us−op)@32`
（`--mode sweep`）。为了**不重跑多份 rollout**，`rollout_hp()` 在同一条 rollout 里同时记 5 个视界的
绝对 `hp_us/hp_opp` + 分母 `n_rounds` + `applied`（零额外成本）。
规格见 `docs/plan_pos_label_channel_sweep_20261115.md`。

复用（**一行逻辑都不复制**）
--------------------------
`code/test_match/probe_rng_reseed.py` 的
`Replayer / bootstrap_rng(rng_engine.enable) / legal_cells / rollout / derive_rng_state / load_models / spearman`。
并行骨架照抄 `probe_value_vs_hp.py`：粒度 `(dp_id, cls, cell_idx, k)` + `imap_unordered`，
worker 内先 `rng_engine.enable()`、`available()` 断言两次、值网（可选）只加载一次、`torch.set_num_threads(1)`。
⚠️ 唯一「复制」的是 `rollout` 的推进控制流（`probe_tower_placement.py:225` 已有同样先例）：
`probe_rng_reseed.rollout` 只回 `hp_us − hp_opp`，而本轮必须分字段 + 多记 H=8 视界；
`rollout_hp()` 的控制流与它**逐行相同**，并靠 ①串并行逐位对拍、②与 probe 4 个重叠 dp 逐位对拍、
③与上一轮 `pilot10.npz` 的 `d16/d32/dT` 逐位对拍 三道闸门守住「同一个 rollout」。

🔴 四条写死的边界
----------------
1. **重掷只用于采集标签，绝不进搜索 rollout**（`docs/engine_rng_survey.md:441`）；
2. **不改搜索代码 / 引擎 / pyd**（全程只读引擎，复用 `code/cpp_engine/rng_build/native_game.pyd`）；
3. **总进程数 ≤16** ⇒ `--workers` 默认 8（1 父 + 8 worker = 9）；
4. **`cell` 存 `(x, y)`**：`action_map` 的空间轴是 `[x][y]`（`decoder.py:204`、`mc_quiet.py:156`、
   `features.py:179`）⇒ `am[cls, cell[0], cell[1]]` 才命中该格。
   `train_pos_rollout.py` 头部注释的 "(row,col)=(y,x)" 与它自己的 loader 自相矛盾，存 (y,x) 会把目标转置；
   本脚本另存 `cell_yx` 仅供对拍，并做方向自检（`pos_legal_mean` vs `pos_trans_mean`）。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"

# ① 串并行逐位对拍（同 1 dp × 4 格 × 4 流，含 HOLD；必须 0 处差异）≈ 30 s
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode verify --workers 8

# ② pilot（10 局 × ≤24 dp，12 格 × K=32，8 workers）≈ 5~10 min
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --workers 8 `
    --out training_history/pos_rng/pilot10

# ③ 只重跑分析（复用 npz，秒级）→ 四个质量读数
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode analyze `
    --out training_history/pos_rng/pilot10

# ③b 通道扫描（6 个标签变体横比；复用同一份 npz，秒级）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode sweep `
    --out training_history/pos_rng/pilot10

# 冒烟（1 局、2 dp、K=4、串行）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --games 1 `
    --max-dp-per-game 2 --k 4 --workers 1 --out training_history/pos_rng/smoke

# ④ 闪电（类 17）：`--cls 17` 自动开 `--require-castable`（dp 必须「此刻放得出来」）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode all --cls 17 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/light3

# ④b 闪电的 H 重扫（同一份 npz，秒级）：看 V4(Δhp_us@8) 是否比 V3(@32)/V2(@16) 更好
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode sweep `
    --out training_history/pos_rng/light3

# ⑤ 建塔路径回归（默认 --cls 0 必须与旧版逐位相同）
& $py -u code/my_ai/az_intent/collect_pos_rng_labels.py --mode run --cls 0 --games 3 `
    --k 16 --cells 6 --workers 2 --out training_history/pos_rng/cls0_regress
```

产物
----
| 文件 | 内容 |
|---|---|
| `<out>.npz` | 训练行（`board/stats/player/head/cls/cell/adv/cnt`）+ 分通道字段 `us{H}/op{H}/hold_us{H}/hold_op{H}/nr` + `d{H}/hold{H}/pos/is_top/...` |
| `<out>.summary.json` | 规模、成本、方向自检、逐 dp 元信息 |
| `<out>.report.txt` | `--mode analyze` 的四个质量读数（人读） |
| `<out>.sweep.txt` | `--mode sweep` 的 6 个标签变体对照表（人读） |
| `<out>.sweep.json` | 同上，机器读（含逐 dp 明细） |
| `<out>.mem.csv` | 每 2 s 的父子进程 RSS 采样 |
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_TEST = _REPO / "code" / "test_match"
for _p in (str(_TEST), str(_REPO / "code"), str(_REPO / "Ant-Game"), str(_REPO / "Ant-Game" / "SDK")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from probe_rng_reseed import (  # noqa: E402
    CLASS_BUILD,
    CLASS_LIGHT,
    DEFAULT_CKPT,
    HKEYS,
    HORIZ_LABEL,
    OP_BUILD,
    OP_LIGHT,
    REPO,
    Replayer,
    bootstrap_rng,
    derive_rng_state,
    legal_cells,
    load_models,
    rollout,
    spearman,
)

DATA_DIR = REPO / "training_history" / "collect_v3_full"
DEFAULT_OUT = REPO / "training_history" / "pos_rng" / "pilot10"
PREV_VS_HP = REPO / "match_results" / "value_vs_hp_20261115" / "rows.json"   # 重叠对拍用

# `probe_*` 的 4 个决策点（同一批 replay、同一个 dp_id）—— pilot 里**强制包含**，用于逐位对拍
PROBE_DPS = ((9000543, 155, 0), (9000592, 202, 1), (9000426, 244, 0), (9000508, 280, 1))
VKEYS = ("16", "32")            # 只有 --record-value 时才取值网（默认关）
MAIN_H = "16"                   # 建塔主标签视界（§3.2）
EVAL_H = "32"                   # 评估视界（§3.2）
# ── v3：分字段通道扫描 ──────────────────────────────────────────────────────
HZ = ("8", "16", "32", "64", "T")   # 落盘的全部视界（同一条 rollout 的副产品，零额外成本）
HNUM = (8, 16, 32, 64)              # 对应的回合数（"T" = 终局，不在这里）
MAXR = 512                          # 与 probe_rng_reseed.MAX_ROUNDS 一致（stage 上限）
# 6 个标签变体：`(名字, 说明, 通道, 视界, hp_opp 权重)`
#   通道 "diff" ⇒ us − op；"us" ⇒ 只看 us（= "half" 取 w=0）；"half" ⇒ us − w·op
VARIANTS = (
    ("V1", "Δ(hp_us−hp_opp)@16（现基线）", "diff", "16", 1.0),
    ("V2", "Δhp_us@16（敌方到达）",         "us",   "16", 0.0),
    ("V3", "Δhp_us@32",                     "us",   "32", 0.0),
    ("V4", "Δhp_us@8",                      "us",   "8",  0.0),
    ("V5", "Δ(hp_us−0.5·hp_opp)@16",        "half", "16", 0.5),
    ("V6", "Δ(hp_us−hp_opp)@32",            "diff", "32", 1.0),
)


# ══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ══════════════════════════════════════════════════════════════════════════
def _seed_of(dp_id: str) -> int:
    """格抽样用的**确定性**种子（与流种子分开：抽样不许扰动 RNG 流）。"""
    return int.from_bytes(hashlib.blake2b(dp_id.encode(), digest_size=8).digest(), "big")


def _rec_ops(rec, pl):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in rec[f"op{pl}"]]


def _make_op(op_type: int, x: int, y: int):
    """`Operation(op_type, x, y)`（惰性 import：建局之后才可用）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(op_type)), int(x), int(y))


# ── v5：类支持（`--cls 0` 建塔 / `--cls 17` 闪电）────────────────────────────
def cls_op(cls: int) -> int:
    """类号 → 落子用的 `OperationType`（与 `probe_rng_reseed.OP_BUILD/OP_LIGHT` 同口径）。

    建塔 = `BUILD_TOWER(11)`；闪电 = `USE_LIGHTNING_STORM(21)`。**落格子就是该类的落点**
    （闪电 = 半径 3 的 AoE 中心，`SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`）。
    """
    return OP_BUILD if int(cls) == CLASS_BUILD else OP_LIGHT


def castable(st, player: int, cls: int) -> bool:
    """此刻能否**真的执行**类 `cls` —— 与部署搜索**同一个门控**，不另立口径。

    `sparse_ucb.class_legal_mask(state, player, "fireable")[cls]`：
    * 闪电(17)：`weapon_cooldowns[·, LIGHTNING_STORM] == 0 ∧ coins >= 90`，这两件事由
      `my_ai.fireable_features` 从引擎状态算（**本脚本不硬编码 90 / 冷却值**）；
    * 建塔(0)：合法格非空即为真（建塔路径另有 `legal_cells` 的引擎 dry-run 口径，不用这个）。

    为什么闪电必须卡这道：闪电的位置层合法格 = 271 个非 VOID 格，但**放不出来时**引擎对
    非法 op 是**静默丢弃** ⇒ 每条 rollout 都等价于 HOLD、`Δ` 恒 0、`applied` 全 False。
    在 dp 层先筛掉 ⇒ 不浪费 rollout，也不会产出一批「全 0 的假标签」。
    """
    from my_ai.az_intent.sparse_ucb import class_legal_mask
    return bool(class_legal_mask(st, int(player), "fireable")[int(cls)])


def _need_castable(args) -> bool:
    """`--require-castable` 的生效规则：**闪电自动开，建塔忽略**（默认路径零变化）。"""
    cls = int(getattr(args, "cls", CLASS_BUILD) or CLASS_BUILD)
    return bool(getattr(args, "require_castable", False) or cls != CLASS_BUILD)


def _warn_if_class_banned(cls: int) -> None:
    """`AZAI_BAN_CLASSES` 含 `cls` 时**吼一声**：`castable()` 走的是部署门控（会应用禁类），
    被禁 ⇒ 每个 dp 都被判成「放不出来」⇒ 一个 dp 都采不到（别误以为是数据/引擎问题）。"""
    raw = (os.environ.get("AZAI_BAN_CLASSES") or "").strip()
    if not raw:
        return
    banned = set()
    for tok in raw.split(","):
        try:
            banned.add(int(tok))
        except ValueError:
            continue
    if int(cls) in banned:
        print(f"[cfg] ⚠️ AZAI_BAN_CLASSES={raw!r} 含类 {cls} ⇒ `castable()` 会判它不可用、"
              f"本批一个 dp 都采不到；采标签前请清掉这个环境变量", flush=True)


def _fi(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    if not np.isfinite(x) or abs(x) >= 9999:
        return "inf"
    return f"{x:.{nd}f}"


def _med(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.median(v)) if v else float("nan")


def _mean(x) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.mean(v)) if v else float("nan")


def _q(x, p) -> float:
    v = [float(t) for t in x if t == t]
    return float(np.percentile(v, p)) if v else float("nan")


class MemSampler(threading.Thread):
    """每 2 s 采一次「本进程 + 全部子进程」的 RSS（`--workers` 并行时看内存）。"""

    def __init__(self, path: Path, interval: float = 2.0):
        super().__init__(daemon=True)
        self.path, self.interval = Path(path), float(interval)
        self.stop_evt = threading.Event()
        self.peak = 0.0
        self.n_peak = 0
        self.rows: list = []

    def run(self) -> None:
        try:
            import psutil
        except Exception:
            return
        me = psutil.Process()
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("t_s,n_proc,rss_mb\n")
            t0 = time.time()
            while not self.stop_evt.is_set():
                tot, n = 0, 0
                try:
                    for q in [me] + me.children(recursive=True):
                        try:
                            tot += int(q.memory_info().rss)
                            n += 1
                        except Exception:
                            pass
                except Exception:
                    pass
                mb = tot / 1e6
                self.rows.append((time.time() - t0, n, mb))
                if mb > self.peak:
                    self.peak, self.n_peak = mb, n
                f.write(f"{time.time() - t0:.1f},{n},{mb:.1f}\n")
                f.flush()
                self.stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self.stop_evt.set()
        self.join(timeout=5.0)
        return dict(peak_rss_mb=round(self.peak, 1), peak_nproc=int(self.n_peak),
                    samples=len(self.rows))


# ══════════════════════════════════════════════════════════════════════════
# 1. 决策点扫描 / 选择 / 格抽样（**父进程**，需要 posnet 前向）
# ══════════════════════════════════════════════════════════════════════════
def game_meta(seed: int) -> dict | None:
    p = DATA_DIR / f"az_selfplay_seed{int(seed)}.replay.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    rounds = int((j.get("result") or {}).get("rounds") or len(j["steps"]))
    return dict(seed=int(seed), rounds=rounds, path=str(p))


def scan_candidates(seed: int, rounds: int, from_round: int, to_round: int,
                    min_remain: int, cls: int = CLASS_BUILD,
                    require_castable: bool = False) -> list:
    """扫一个 replay：返回 `[(round, player, n_legal, coins, remain[, castable])]`（**只读**）。

    `cls=0`（建塔）⇒ 只要 `legal_cells(st, pl, 0)` 非空（**与旧版逐位相同的调用顺序**）；
    `cls=17`（闪电）⇒ 先过「放得出来」门控（`castable()`，`--require-castable` 自动开），
    再数 271 个非 VOID 落点。闪电的 op 放不出来时引擎**静默丢弃** ⇒ 不过这道就会采到全 0 标签。
    """
    rp = Replayer(seed, verbose=False)
    out: list = []
    st = rp.st
    for r in range(0, int(to_round) + 1):
        rec = rp.by_round.get(r)
        if rec is None or st.terminal:
            break
        ops0, ops1 = _rec_ops(rec, 0), _rec_ops(rec, 1)
        for pl, ops_before in ((0, None), (1, (0, ops0))):
            if not (int(from_round) <= r <= int(to_round)):
                continue
            remain = int(rounds - r)
            if remain < int(min_remain):
                continue
            if ops_before is not None and ops_before[1]:
                st.apply_operation_list(ops_before[0], ops_before[1])
                ops0 = []                            # 已落地，别重复 apply
            if int(cls) != CLASS_BUILD and require_castable and not castable(st, pl, cls):
                continue
            n_legal = len(legal_cells(st, pl, cls))
            if n_legal <= 0:
                continue
            out.append(dict(round=int(r), player=int(pl), n_legal=int(n_legal),
                            coins=int(st.coins[pl]), remain=remain,
                            castable=(True if int(cls) != CLASS_BUILD else None)))

        if ops0:
            st.apply_operation_list(0, ops0)
        if ops1:
            st.apply_operation_list(1, ops1)
        if st.terminal:
            break
        st.advance_round()
    return out


def select_dps(cands: list, stride: int, max_n: int) -> list:
    """「每 `stride` 个候选取 1 个」→ 超过 `max_n` 则**均匀截断**（保留首尾）。"""
    sel = list(cands[::max(1, int(stride))])
    if max_n > 0 and len(sel) > int(max_n):
        idx = np.unique(np.round(np.linspace(0, len(sel) - 1, int(max_n))).astype(int))
        sel = [sel[int(i)] for i in idx]
    return sel


def sample_cells(st, player: int, am: np.ndarray, n_cells: int, n_top: int,
                 rng: np.random.Generator, cls: int = CLASS_BUILD) -> tuple:
    """**抽样规则**（写进 `docs/plan_pos_rng_collect_pilot_20261115.md` §3）：

    1. `legal = legal_cells(st, player, cls)`（`make_position_masks` + 引擎 dry-run）；
    2. 按 posnet **该类通道**分 `(-score, x, y)` 排序取前 `n_top`；
    3. 余下格均匀**无放回**抽 `n_cells - n_top`；
    4. `n_legal <= n_cells` ⇒ 全取（`is_top` 仍标前 `n_top`）。

    `cls` 只改「哪些格合法」+「用哪条 `action_map` 通道打分」，抽样骨架与建塔完全一致。
    """
    legal = legal_cells(st, player, int(cls))
    n_legal = len(legal)
    if n_legal == 0:
        return [], dict(n_legal=0)
    sc = {c: float(am[int(cls), int(c[0]), int(c[1])]) for c in legal}
    order = sorted(legal, key=lambda c: (-sc[c], c[0], c[1]))
    want = min(int(n_cells), n_legal)
    top = order[:min(int(n_top), want)]
    tset = set(top)
    rest = [c for c in order if c not in tset]
    n_rand = max(0, want - len(top))
    rand = ([rest[int(i)] for i in rng.permutation(len(rest))[:n_rand]] if n_rand and rest else [])
    cells = [dict(x=int(c[0]), y=int(c[1]), pos=float(sc[c]), is_top=bool(c in tset))
             for c in (top + rand)]
    return cells, dict(n_legal=int(n_legal), n_top=len(top), n_rand=len(rand),
                       all=bool(want == n_legal))


def _pos_forward(models, st, player: int, zeros: np.ndarray) -> np.ndarray:
    import torch
    feat, pos_model = models["feat"], models["pos_model"]
    obs = feat.encode_observation(st, player, zeros)
    with torch.no_grad():
        out = pos_model(torch.from_numpy(obs["board"]).unsqueeze(0).float(),
                        torch.from_numpy(obs["stats"]).unsqueeze(0).float())
    return out["action_map"][0].numpy()


def build_plans(seeds: list, args, models) -> list:
    """两遍：① 扫候选 → 选 dp；② 单次 replay 到每个选中 dp 即抽格（**顺序推进，不重复 replay**）。

    返回的 plan 里有 `board/stats`（父进程用来落 npz）与 `cells`（worker 只需要 `cells_xy`）。

    v5：`args.cls`（0 建塔 / 17 闪电）决定 ①合法格口径 ②posnet 打分通道 ③落子 op 类型
    ④方向自检的判据（建塔查高地通道 + 塔真的落在 (x,y)；闪电查 op 真的生效）。
    **默认 `--cls 0` 时调用顺序与旧版逐字相同**（不额外调 `castable()`）。
    """
    zeros = np.zeros(96)
    cls = int(getattr(args, "cls", CLASS_BUILD) or CLASS_BUILD)
    require_castable = bool(int(cls) != CLASS_BUILD and _need_castable(args))
    plans: list = []
    for seed in seeds:
        gm = game_meta(seed)
        if gm is None:
            print(f"[scan] ⚠️ 缺 replay: seed={seed}", flush=True)
            continue
        cands = scan_candidates(seed, gm["rounds"], args.from_round, args.to_round,
                                args.min_remain, cls=cls, require_castable=require_castable)
        sel = select_dps(cands, args.dp_stride, args.max_dp_per_game)
        force = [d for d in PROBE_DPS if int(d[0]) == int(seed)]
        for (rnd, pl) in [(d[1], d[2]) for d in force]:
            if not any((c["round"], c["player"]) == (rnd, pl) for c in cands):
                print(f"[scan] ⚠️ 强制 dp {(seed, rnd, pl)} 不在候选里（不采）", flush=True)
                continue
            if not any((c["round"], c["player"]) == (rnd, pl) for c in sel):
                sel.append(next(c for c in cands
                                if (c["round"], c["player"]) == (rnd, pl)))
        sel.sort(key=lambda c: (c["round"], c["player"]))
        wanted = {(c["round"], c["player"]) for c in sel}
        cls_name = "建塔" if cls == CLASS_BUILD else f"闪电(cls={cls})"
        print(f"[scan] seed={seed} 回合={gm['rounds']} 候选={len(cands)} "
              f"（回合 {args.from_round}–{args.to_round}、剩余≥{args.min_remain}、{cls_name}合法"
              f"{'且此刻放得出来' if require_castable else ''}）"
              f" → 选 {len(sel)} 个 dp", flush=True)
        if not wanted:
            continue

        # ── 第二遍：一次 replay 走到每个选中 dp，就地抽格 ──
        rp = Replayer(seed, verbose=False)
        st = rp.st
        got = 0
        for r in range(0, int(args.to_round) + 1):
            rec = rp.by_round.get(r)
            if rec is None or st.terminal:
                break
            ops0, ops1 = _rec_ops(rec, 0), _rec_ops(rec, 1)
            for pl in (0, 1):
                if (r, pl) not in wanted:
                    continue
                if pl == 1 and ops0:
                    st.apply_operation_list(0, ops0)
                    ops0 = []
                dp_id = f"s{seed}r{r}p{pl}"
                am = _pos_forward(models, st, pl, zeros)
                cells, cmeta = sample_cells(st, pl, am, args.cells, args.top,
                                            np.random.default_rng(_seed_of(dp_id)), cls=cls)
                if not cells:
                    print(f"[dp] ⚠️ {dp_id} {cls_name}合法格=0（跳过）", flush=True)
                    continue
                obs = models["feat"].encode_observation(st, pl, zeros)
                legal = legal_cells(st, pl, cls)
                # ── 方向自检（§4.1 坐标坑）：**不依赖位置网质量**的硬检查 ──
                # 建塔(0)：① `board[1+player]` 是己方高地通道（features.py:168-172）⇒ 合法格在该通道
                #   上必须=1，而**转置**位置应为 0（若两边都=1，说明高地对转置不变，这条检查无鉴别力）；
                #   ② 在 clone 上真的落一次 BUILD，塔必须出现在 **(x, y)**（引擎侧闭环）。
                # 闪电(17)：合法格 = 271 个非 VOID 格 ⇒ 高地通道检查**无意义**（记 nan）；
                #   ②换成「clone 上真的放一次闪电 ⇒ (coins, super_weapon_usage) 必须变化」= 落子生效。
                if cls == CLASS_BUILD:
                    hi = 1 + int(pl)
                    B = obs["board"]
                    high_xy = float(np.mean([float(B[hi, int(x), int(y)]) >= 0.99 for (x, y) in legal]))
                    high_yx = float(np.mean([float(B[hi, int(y), int(x)]) >= 0.99 for (x, y) in legal]))
                    landed = 0
                    for c in cells:
                        s2 = st.clone()
                        s2.apply_operation_list(pl, [_make_op(cls_op(cls), c["x"], c["y"])])
                        tw = s2.tower_at(int(c["x"]), int(c["y"]))
                        landed += int(tw is not None and int(tw.player) == int(pl))
                else:
                    high_xy = high_yx = float("nan")
                    landed = 0
                    for c in cells:
                        s2 = st.clone()
                        b4 = (int(s2.coins[pl]), int(s2.super_weapon_usage[pl]))
                        s2.apply_operation_list(pl, [_make_op(cls_op(cls), c["x"], c["y"])])
                        after4 = (int(s2.coins[pl]), int(s2.super_weapon_usage[pl]))
                        landed += int(after4 != b4)
                # 位置网分数（信息性：现役建塔先验几乎是平的，别拿它当方向判据）
                p_legal = float(np.mean([float(am[cls, x, y]) for (x, y) in legal]))
                p_trans = float(np.mean([float(am[cls, y, x]) for (x, y) in legal]))
                gx, gy = np.unravel_index(int(np.argmax(am[cls])), am[cls].shape)
                plans.append(dict(
                    dp_id=dp_id, seed=int(seed), round=int(r), player=int(pl),
                    rounds=int(gm["rounds"]), remain=int(gm["rounds"] - r),
                    cls=int(cls),
                    castable=(bool(castable(st, pl, cls)) if cls != CLASS_BUILD else None),
                    n_legal=int(cmeta["n_legal"]), coins=int(st.coins[pl]),
                    n_towers=int(len(st.towers)), n_ants=int(len(st.ants)),
                    hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                    base_rng=int(st._g.get_rng_state()),
                    board=np.asarray(obs["board"], dtype=np.float16),
                    stats=np.asarray(obs["stats"], dtype=np.float16),
                    cells=[dict(c) for c in cells],
                    highland_xy=high_xy, highland_yx=high_yx,
                    landed_xy=float(landed / max(1, len(cells))),
                    pos_legal_mean=p_legal, pos_trans_mean=p_trans,
                    pos_argmax_xy=[int(gx), int(gy)],
                    pos_argmax_is_legal=bool((int(gx), int(gy)) in set(legal)),
                    pos_argmax_trans_is_legal=bool((int(gy), int(gx)) in set(legal)),
                    hold={"hp": {h: [] for h in HZ}, "us": {h: [] for h in HZ},
                          "op": {h: [] for h in HZ}, "term": {h: [] for h in HZ},
                          "nr": [], "V": {h: [] for h in VKEYS}},
                    meta_cells=cmeta,
                ))
                got += 1
            if ops0:
                st.apply_operation_list(0, ops0)
            if ops1:
                st.apply_operation_list(1, ops1)
            if st.terminal:
                break
            st.advance_round()
        print(f"[plan] seed={seed} 抽出 {got} 个 dp（累计 {len(plans)}）", flush=True)
    return plans


def light_plans(plans: list) -> list:
    """只把 worker 需要的字段跨进程传（**不含 board/stats**，否则每个 worker 多收几十 MB）。"""
    return [dict(dp_id=p["dp_id"], player=int(p["player"]),
                 cells=[[int(c["x"]), int(c["y"])] for c in p["cells"]]) for p in plans]


# ══════════════════════════════════════════════════════════════════════════
# 1.5 `rollout_hp()`：分字段版 rollout（v3）——**唯一**碰 set_rng_state 的地方
# ══════════════════════════════════════════════════════════════════════════
def rollout_hp(st, player: int, act, rng_state: int, value_hooks: dict | None = None) -> dict:
    """`probe_rng_reseed.rollout` 的**逐行同构**副本，只把记录量换成绝对 HP。

    为什么复制这一个函数（见模块头「复用」一段）：probe 版只回 `hp_us − hp_opp`，
    而通道扫描必须**分字段** + 多记一个 **H=8** 视界。控制流（clone → set_rng_state →
    `_cache.clear()` → 落子 → 逐回合 `advance_round()`、在 `n == h` 处记录、提前终局回填）
    与 probe 版**逐字相同**；差异只有记录哪些量：

    * `us[h] / op[h]`：`bases[player].hp` / `bases[1-player].hp`（**绝对值**）；
    * `nr`：实际推进的回合数（= probe 的 `n_rounds`，**分母**；提前终局会 < H）；
    * `term[h]`：该视界是否被提前终局截断；
    * `hp[h] = us[h] − op[h]`：与 probe 的 `hp` **逐位相同**（三道对拍闸门都用它）。

    「同一个 rollout」由三道闸门保证：①`--mode verify` 串并行逐位、②与 probe 4 个重叠 dp
    逐位、③与上一轮 `pilot10.npz` 的 `d16/d32/dT` 逐位（`--mode sweep` 会报）。
    """
    t0 = time.perf_counter()
    s = st.clone()
    g = s._g
    g.set_rng_state(int(rng_state))
    s._cache.clear()
    applied = None
    if act is not None:
        before = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        s.apply_operation_list(player, [_make_op(act[0], act[1], act[2])])
        after = (len(s.towers), int(s.super_weapon_usage[player]), int(s.coins[player]))
        applied = before != after
    us, op, rd, term = {}, {}, {}, {}
    V: dict = {}
    marks = [h for h in HNUM]
    n = 0

    def _rec(h: int) -> None:
        hz = str(h)
        us[hz] = int(s.bases[player].hp)
        op[hz] = int(s.bases[1 - player].hp)
        rd[hz] = int(s.round_index)
        term[hz] = bool(s.terminal)
        if value_hooks and hz in value_hooks:
            V[hz] = value_hooks[hz](s)

    while True:
        if n > 0:
            for h in list(marks):
                if n == h:
                    _rec(h)
                    marks.remove(h)
        if s.terminal or n >= MAXR:
            break
        s.advance_round()
        n += 1
    for h in marks:                      # 提前终局 ⇒ 该视界按终局读（term=True 标注截断）
        _rec(h)
    us["T"] = int(s.bases[player].hp)
    op["T"] = int(s.bases[1 - player].hp)
    rd["T"] = int(s.round_index)
    term["T"] = bool(s.terminal)
    if value_hooks and "T" in value_hooks:
        V["T"] = value_hooks["T"](s)
    msT = round((time.perf_counter() - t0) * 1000.0, 4)
    return dict(us=us, op=op, rd=rd, term=term, nr=int(n), msT=msT, applied=applied, V=V,
                hp={h: int(us[h]) - int(op[h]) for h in HZ})


# ══════════════════════════════════════════════════════════════════════════
# 2. worker（**唯一**碰 set_rng_state 的地方在 rollout_hp 里）
# ══════════════════════════════════════════════════════════════════════════
# v4（2026-11-17）：**worker 的 dp 状态缓存必须有上限**。
#   旧版 `_W["st"]` 是「只进不出」的 dict：每个 worker 会把自己处理过的**每个** dp 的完整
#   replay 状态都留着（实测 ~2.7 MB/dp）⇒ 内存 ∝ 总 dp 数。60 局（≈1300 dp）跑到第 25 局
#   就 13.4 GB、线性增长，逼近 31 GB 上限 ⇒ 在 ~45 局附近会 OOM，而 npz 那时还没写盘（全丢）。
#   现在改成 OrderedDict + LRU（默认 40 个 dp）：同一个 dp 的全部任务是一次 dispatch 派下去的，
#   所以 40 个远够用；实测 RSS 从「线性增长」变成「平台」。
_ST_CAP = 40


def _value_hook(models, player: int, t_acc: dict):
    """`V(s_H) = tanh(value_state)`（默认不启用；`--record-value` 才挂）。"""
    import torch
    feat, vmodel = models["feat"], models["value_model"]
    zeros = np.zeros(96)

    def _v(s) -> float:
        t0 = time.perf_counter()
        obs = feat.encode_observation(s, player, zeros)
        b = torch.from_numpy(obs["board"]).unsqueeze(0).float()
        st_ = torch.from_numpy(obs["stats"]).unsqueeze(0).float()
        with torch.no_grad():
            out = vmodel(b, st_)
        t_acc["ms"] = t_acc.get("ms", 0.0) + (time.perf_counter() - t0) * 1000.0
        t_acc["n"] = t_acc.get("n", 0) + 1
        return float(torch.tanh(out["value"]).reshape(-1)[0].item())
    return _v


_W: dict = {"plans": {}, "st": OrderedDict(), "models": None, "record_value": False,
            "st_cap": _ST_CAP, "st_evict": 0, "st_miss": 0}


def _w_init(plans_light: list, ckpt: str, record_value: bool,
            st_cache: int = _ST_CAP) -> None:
    """子进程初始化（Windows spawn ⇒ 每个 worker 各做一遍）。

    ① `rng_engine.enable()` **必须早于第一次建局**（父进程的 `sys.path` 不被继承）；
    ② `rng_engine.available()` 断言两次（模块级 + **一局真局面上**）；
    ③ 值网只在 `--record-value` 时加载一次（默认关 ⇒ worker 完全不碰 torch 前向）；
    ④ `torch.set_num_threads(1)`（8 workers 各吃 1 核，别互相抢）；
    ⑤ `st_cache` = dp 状态缓存上限（LRU，>0；0/负 = 不限，**会线性吃内存**）。
    """
    bootstrap_rng(verbose=False)
    from my_ai.az_intent import rng_engine
    if not rng_engine.available():
        raise RuntimeError("[worker] ❌ rng_engine 不可用（native_game 不是 rng_build 变体）")
    _W["record_value"] = bool(record_value)
    _W["st"] = OrderedDict()
    _W["st_cap"] = int(st_cache)
    _W["st_evict"] = 0
    _W["st_miss"] = 0
    if record_value:
        import os
        if os.environ.get("AZAI_TORCH_THREADS") is None:
            os.environ["AZAI_TORCH_THREADS"] = "1"
        import torch
        torch.set_num_threads(1)
        _W["models"] = load_models(Path(ckpt))
    _W["plans"] = {p["dp_id"]: p for p in plans_light}
    if plans_light:                                  # 在真局面上再断言一次 + 预热
        st0 = _w_state(plans_light[0]["dp_id"])
        if not rng_engine.available(st0):
            raise RuntimeError("[worker] ❌ 局面上拿不到 consume_rng ⇒ 会算成现役 pyd")


def _w_state(dp_id: str):
    """worker 内 dp 状态缓存（**LRU 上限 `_W["st_cap"]`**；状态只被 `rollout` clone 走）。

    命中 ⇒ `move_to_end`；未命中 ⇒ replay 一次并淘汰最旧的一条。
    `st_miss / st_evict` 两个计数会随任务回传给父进程（用来证明缓存真的封顶了）。
    """
    got = _W["st"].get(dp_id)
    if got is not None:
        _W["st"].move_to_end(dp_id)
        return got
    seed, rest = dp_id[1:].split("r")
    rnd, pl = rest.split("p")
    got = Replayer(int(seed), verbose=False).state_at_decision(int(rnd), int(pl))
    _W["st_miss"] = int(_W.get("st_miss", 0)) + 1
    _W["st"][dp_id] = got
    cap = int(_W.get("st_cap", _ST_CAP))
    if cap > 0:
        while len(_W["st"]) > cap:
            _W["st"].popitem(last=False)
            _W["st_evict"] = int(_W.get("st_evict", 0)) + 1
    return got


def _w_task(task: tuple) -> dict:
    """一个任务 = `(dp_id, cls, cell_idx, k)`；`cell_idx < 0` ⇒ HOLD 基线（`act=None`，不落子）。

    `cls`（0 建塔 / 17 闪电）只用来选 `OperationType`（`cls_op()`）；HOLD 两类同构
    （= 不放该动作）⇒ 闪电的 HOLD 就是「这一回合不放闪电」，与建塔 CRN 口径一致。

    返回**分字段**结果（`us/op` 绝对 HP × 5 视界 + `nr` 分母 + `applied` + `hp` 差值），
    6 个标签变体全部由这些绝对量在父进程离线重算 ⇒ **不重跑多份 rollout**。
    `applied` 的判据是 `(len(towers), super_weapon_usage, coins)` 是否变化 ⇒
    建塔/闪电**同一个口径**（闪电生效 ⇒ `super_weapon_usage+1` 且 `coins−90`）。
    """
    dp_id, cls, ci, k = task
    cls, ci, k = int(cls), int(ci), int(k)
    p = _W["plans"][dp_id]
    st = _w_state(dp_id)
    player = int(p["player"])
    # `cls` 决定落子 op 类型（0=BASIC 塔 / 17=闪电），落点仍取 `cells[ci]`
    act = None if ci < 0 else (cls_op(cls), int(p["cells"][ci][0]), int(p["cells"][ci][1]))
    hooks, t_acc = None, {}
    if _W["record_value"]:
        hook = _value_hook(_W["models"], player, t_acc)
        hooks = {h: hook for h in VKEYS}
    r = rollout_hp(st, player, act, derive_rng_state(dp_id, k), value_hooks=hooks)
    out = dict(dp_id=dp_id, cls=cls, ci=ci, k=k, applied=r["applied"], nr=int(r["nr"]),
               us={h: int(r["us"][h]) for h in HZ},
               op={h: int(r["op"][h]) for h in HZ},
               term={h: bool(r["term"][h]) for h in HZ},
               hp={h: int(r["hp"][h]) for h in HZ}, msT=float(r["msT"]),
               st_n=len(_W["st"]), st_miss=int(_W.get("st_miss", 0)),
               st_evict=int(_W.get("st_evict", 0)))
    if hooks:
        out["V"] = {h: float(r["V"][h]) for h in VKEYS}
        out["v_ms"] = float(t_acc.get("ms", 0.0))
        out["v_n"] = int(t_acc.get("n", 0))
    return out


def _tasks_for(plan: dict, K: int) -> list:
    """一个 dp 的全部任务：HOLD 基线（`act=None`，两类同构）+ 每格 × K 条流（顺序无关）。

    `cls` 随任务走（worker 用它选 op 类型）；默认 `--cls 0` 时 = 旧版的 `CLASS_BUILD`。
    """
    cls = int(plan.get("cls", CLASS_BUILD) or CLASS_BUILD)
    out = [(plan["dp_id"], cls, -1, k) for k in range(K)]
    for ci in range(len(plan["cells"])):
        out += [(plan["dp_id"], cls, ci, k) for k in range(K)]
    return out


def _dispatch(tasks: list, pool, workers: int) -> dict:
    """串行（`pool=None`）或并行；按 key 收集（**顺序无关**）。"""
    res: dict = {}

    def _put(r):
        res[(r["dp_id"], r["cls"], r["ci"], r["k"])] = r

    if pool is None:
        for t in tasks:
            _put(_w_task(t))
        return res
    chunk = max(1, len(tasks) // (workers * 8))
    for r in pool.imap_unordered(_w_task, tasks, chunksize=chunk):
        _put(r)
    return res


def _assemble(plan: dict, res: dict, K: int, record_value: bool) -> dict:
    """按 k 顺序填回 plan（⇒ 与派发顺序无关、与串行逐位一致）。"""
    dp_id = plan["dp_id"]
    cls = int(plan.get("cls", CLASS_BUILD) or CLASS_BUILD)
    for k in range(K):
        h = res[(dp_id, cls, -1, k)]
        for hz in HZ:
            plan["hold"]["hp"][hz].append(int(h["hp"][hz]))
            plan["hold"]["us"][hz].append(int(h["us"][hz]))
            plan["hold"]["op"][hz].append(int(h["op"][hz]))
            plan["hold"]["term"][hz].append(bool(h["term"][hz]))
        plan["hold"]["nr"].append(int(h["nr"]))
        if record_value:
            for hz in VKEYS:
                plan["hold"]["V"][hz].append(float(h["V"][hz]))
    for ci, c in enumerate(plan["cells"]):
        c["hp"] = {h: [] for h in HZ}
        c["us"] = {h: [] for h in HZ}
        c["op"] = {h: [] for h in HZ}
        c["term"] = {h: [] for h in HZ}
        c["nr"] = []
        c["applied"] = []
        if record_value:
            c["V"] = {h: [] for h in VKEYS}
        for k in range(K):
            r = res[(dp_id, cls, ci, k)]
            for hz in HZ:
                c["hp"][hz].append(int(r["hp"][hz]))
                c["us"][hz].append(int(r["us"][hz]))
                c["op"][hz].append(int(r["op"][hz]))
                c["term"][hz].append(bool(r["term"][hz]))
            c["nr"].append(int(r["nr"]))
            c["applied"].append(r["applied"])
            if record_value:
                for hz in VKEYS:
                    c["V"][hz].append(float(r["V"][hz]))
    plan["apply_fail"] = int(sum(1 for c in plan["cells"] for a in c["applied"] if a is False))
    return plan


# ══════════════════════════════════════════════════════════════════════════
# 3. 落盘
# ══════════════════════════════════════════════════════════════════════════
def _pad2(rows, dtype=np.int16, fill=-1):
    C = max((len(r) for r in rows), default=1)
    arr = np.full((len(rows), C, 2), fill, dtype=dtype)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    return arr


def plans_to_npz(plans: list, K: int, path: Path, meta: dict) -> dict:
    """写 npz（训练字段 + 分析字段 + **v3 分通道字段**）。`cell` = **(x, y)**；`cell_yx` 仅供对拍。

    v3 新增（6 个变体的原料，全部 int16；HOLD 为 `(N, K)`、格为 `(N, C, K)`）：
    `us{H}/op{H}`（绝对 `hp_us`/`hp_opp`）、`hold_us{H}/hold_op{H}`、`nr/hold_nr`（分母：
    实际推进回合数）；另存 `term{H}`（截断标志）与 `app_cell`（`applied`，`(N, C)`）。
    `d{H}/hold{H}` 保留 = `us−op` 的差（与上一轮 pilot npz 逐位对拍用）。
    """
    N = len(plans)
    C = max((len(p["cells"]) for p in plans), default=1)
    board = np.asarray([p["board"] for p in plans], dtype=np.float16)
    stats = np.asarray([p["stats"] for p in plans], dtype=np.float16)
    cell = np.full((N, C, 2), -1, np.int16)
    pos = np.full((N, C), np.nan, np.float32)
    is_top = np.zeros((N, C), bool)
    d = {h: np.zeros((N, C, K), np.int16) for h in HZ}
    adv = {h: np.zeros((N, C), np.float32) for h in HZ}
    hold = {h: np.zeros((N, K), np.int16) for h in HZ}
    us = {h: np.zeros((N, C, K), np.int16) for h in HZ}
    op = {h: np.zeros((N, C, K), np.int16) for h in HZ}
    hold_us = {h: np.zeros((N, K), np.int16) for h in HZ}
    hold_op = {h: np.zeros((N, K), np.int16) for h in HZ}
    term = {h: np.zeros((N, C, K), bool) for h in HZ}
    nr = np.zeros((N, C, K), np.int16)
    hold_nr = np.zeros((N, K), np.int16)
    app_cell = np.zeros((N, C), bool)
    cnt = np.zeros(N, np.int16)
    for i, p in enumerate(plans):
        n = len(p["cells"])
        cnt[i] = n
        for j, c in enumerate(p["cells"]):
            cell[i, j] = (int(c["x"]), int(c["y"]))
            pos[i, j] = float(c["pos"])
            is_top[i, j] = bool(c["is_top"])
            app_cell[i, j] = bool(all(bool(a) for a in c["applied"]))
            nr[i, j] = np.asarray(c["nr"], np.int16)
            for h in HZ:
                u = np.asarray(c["us"][h], np.int32)
                o = np.asarray(c["op"][h], np.int32)
                us[h][i, j] = u
                op[h][i, j] = o
                term[h][i, j] = np.asarray(c["term"][h], bool)
        hold_nr[i] = np.asarray(p["hold"]["nr"], np.int16)
        for h in HZ:
            hold[h][i] = np.asarray(p["hold"]["hp"][h], np.int16)
            hold_us[h][i] = np.asarray(p["hold"]["us"][h], np.int16)
            hold_op[h][i] = np.asarray(p["hold"]["op"][h], np.int16)
        for h in HZ:                            # `d` = **配对差**：格子差 − 同一条 k 的 HOLD 差
            d[h][i, :n] = ((us[h][i, :n].astype(np.int32) - op[h][i, :n].astype(np.int32))
                           - (hold_us[h][i].astype(np.int32) - hold_op[h][i].astype(np.int32)))
            adv[h][i, :n] = d[h][i, :n].mean(axis=1)
    # 主标签 per-decision z-score + clip ±3σ（计划 §4 L1；loader 也会做一遍 z，幂等）
    a16 = adv[MAIN_H]
    mu = np.nanmean(a16, axis=1, keepdims=True)
    sd = np.nanstd(a16, axis=1, keepdims=True)
    z = (a16 - mu) / np.where(sd > 1e-12, sd, 1.0)
    adv_z = np.clip(np.nan_to_num(z, nan=0.0), -3.0, 3.0).astype(np.float32)
    out = dict(
        # ── 训练字段（与 train_pos_rollout.py 的 loader 对齐）──
        board=board, stats=stats,
        player=np.asarray([p["player"] for p in plans], np.int8),
        head=np.zeros(N, np.int8),
        # `cls` = 本批采的类（0 建塔 / 17 闪电）；默认 0 ⇒ 与旧版 `np.full(N, 0)` **逐位相同**
        cls=np.asarray([int(p.get("cls", CLASS_BUILD) or CLASS_BUILD) for p in plans], np.int16),
        cell=cell, adv=adv[MAIN_H].astype(np.float32), cnt=cnt,
        # ── 分析字段 ──
        adv32=adv[EVAL_H].astype(np.float32), advT=adv["T"].astype(np.float32),
        adv_z=adv_z, pos=pos, is_top=is_top,
        cell_yx=cell[..., ::-1].copy(),
        n_legal=np.asarray([p["n_legal"] for p in plans], np.int16),
        coins=np.asarray([[int(p["coins"])] for p in plans], np.int16),
        hp_start=np.asarray([[int(p["hp0"]), int(p["hp1"])] for p in plans], np.int16),
        seed=np.asarray([p["seed"] for p in plans], np.int64),
        round=np.asarray([p["round"] for p in plans], np.int16),
        dp_id=np.asarray([p["dp_id"] for p in plans], dtype="<U28"),
        **{f"d{h}": d[h] for h in HZ},
        **{f"hold{h}": hold[h] for h in HZ},
        # ── v3 分通道字段（6 个变体的原料）──
        **{f"us{h}": us[h] for h in HZ},
        **{f"op{h}": op[h] for h in HZ},
        **{f"hold_us{h}": hold_us[h] for h in HZ},
        **{f"hold_op{h}": hold_op[h] for h in HZ},
        **{f"term{h}": term[h] for h in HZ},
        nr=nr, hold_nr=hold_nr, app_cell=app_cell,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    meta["npz"] = dict(path=str(path), mb=round(path.stat().st_size / 1e6, 2),
                       N=int(N), C=int(C), K=int(K),
                       keys=sorted(out.keys()))
    return out


def _summary(plans: list, meta: dict) -> dict:
    s = dict(meta)
    s["n_dp"] = len(plans)
    s["n_rows"] = len(plans)
    s["n_cells_total"] = int(sum(len(p["cells"]) for p in plans))
    s["n_rollouts"] = int(sum((1 + len(p["cells"])) for p in plans) * int(meta["k"]))
    s["apply_fail"] = int(sum(p.get("apply_fail", 0) for p in plans))
    s["cells_per_dp"] = dict(mean=float(np.mean([len(p["cells"]) for p in plans])),
                             min=int(min(len(p["cells"]) for p in plans)),
                             max=int(max(len(p["cells"]) for p in plans)))
    s["n_legal"] = dict(mean=float(np.mean([p["n_legal"] for p in plans])),
                        min=int(min(p["n_legal"] for p in plans)),
                        max=int(max(p["n_legal"] for p in plans)))
    s["coins"] = dict(mean=float(np.mean([p["coins"] for p in plans])),
                      min=int(min(p["coins"] for p in plans)),
                      max=int(max(p["coins"] for p in plans)))
    s["rounds"] = dict(mean=float(np.mean([p["round"] for p in plans])),
                       min=int(min(p["round"] for p in plans)),
                       max=int(max(p["round"] for p in plans)))
    # 方向自检（V2）：**不依赖位置网质量**的硬检查（口径随类切换，见 `build_plans`）
    cls = int(plans[0].get("cls", CLASS_BUILD) or CLASS_BUILD) if plans else CLASS_BUILD
    s["cls"] = int(cls)
    s["cls_name"] = "建塔" if cls == CLASS_BUILD else f"闪电(cls={cls})"
    s["orient"] = dict(
        cls=int(cls),
        highland_xy=float(np.mean([p["highland_xy"] for p in plans])),
        highland_yx=float(np.mean([p["highland_yx"] for p in plans])),
        landed_xy=float(np.mean([p["landed_xy"] for p in plans])),
        pos_legal_mean=float(np.mean([p["pos_legal_mean"] for p in plans])),
        pos_trans_mean=float(np.mean([p["pos_trans_mean"] for p in plans])),
        argmax_is_legal=float(np.mean([p["pos_argmax_is_legal"] for p in plans])),
        argmax_trans_is_legal=float(np.mean([p["pos_argmax_trans_is_legal"] for p in plans])),
    )
    if cls != CLASS_BUILD:
        cands = [bool(p["castable"]) for p in plans if p.get("castable") is not None]
        s["castable"] = dict(n=len(cands), frac=float(np.mean(cands)) if cands else float("nan"))
    s["dp_meta"] = [dict(dp_id=p["dp_id"], seed=p["seed"], round=p["round"],
                         player=p["player"], cls=int(p.get("cls", cls) or cls),
                         castable=p.get("castable"),
                         n_legal=p["n_legal"], coins=p["coins"],
                         remain=p["remain"], n_cells=len(p["cells"]),
                         n_top=sum(1 for c in p["cells"] if c["is_top"]),
                         apply_fail=p.get("apply_fail", 0),
                         secs=round(float(p.get("secs", 0.0)), 2),
                         ms_median=round(float(np.median(p.get("ms") or [0.0])), 3))
                    for p in plans]
    return s


# ══════════════════════════════════════════════════════════════════════════
# 4. 主流程（run / verify）
# ══════════════════════════════════════════════════════════════════════════
def choose_seeds(args) -> list:
    """pilot 的局：`probe_*` 用过的 4 局（**强制包含**，用于逐位对拍）+ 其余均匀铺开。"""
    all_seeds = sorted(int(p.name.split("seed")[1].split(".")[0])
                       for p in DATA_DIR.glob("*.replay.json"))
    if args.seeds:
        return [int(s) for s in str(args.seeds).split(",") if s.strip()]
    probe_seeds = [d[0] for d in PROBE_DPS]
    rest = [s for s in all_seeds if s not in probe_seeds]
    n_extra = max(0, int(args.games) - len(probe_seeds))
    if n_extra and rest:
        idx = np.unique(np.round(np.linspace(0, len(rest) - 1, n_extra)).astype(int))
        extra = [rest[int(i)] for i in idx]
    else:
        extra = []
    return sorted(set(probe_seeds + extra))


def run_pipeline(plans: list, args, K: int, record_value: bool) -> tuple:
    """分发 → 装配。`--workers 1` 走**同一条代码路径**（`pool=None`）。

    v4：① 每 `--partial-every` 个 dp **增量落盘** `<out>.partial.npz`（崩溃保险）；
        ② 打印 worker 的 dp 状态缓存统计（`缓存≤N / 淘汰 / 未命中`）⇒ 证明 LRU 封顶生效。
    """
    workers = max(1, int(args.workers))
    pool = None
    lp = light_plans(plans)
    partial_every = int(getattr(args, "partial_every", 100) or 0)
    st_cache = int(getattr(args, "st_cache", _ST_CAP))
    if workers > 1:
        pool = mp.get_context("spawn").Pool(workers, initializer=_w_init,
                                            initargs=(lp, str(args.ckpt), bool(record_value),
                                                      st_cache))
        print(f"[par] spawn Pool × {workers}（每个 worker 自己 enable rng_engine / 断言 / "
              f"（可选）载值网 / 每个 dp 自己 replay 一次；dp 状态缓存上限 = "
              f"{st_cache}）", flush=True)
    else:
        _w_init(lp, str(args.ckpt), bool(record_value), st_cache)
        print("[par] 串行 workers=1（**同一条代码路径**，用于对拍）", flush=True)
    t0 = time.time()
    try:
        for i, plan in enumerate(plans):
            td = time.time()
            tasks = _tasks_for(plan, K)
            res = _dispatch(tasks, pool, workers)
            _assemble(plan, res, K, bool(record_value))
            plan["ms"] = [float(r["msT"]) for r in res.values()]
            plan["secs"] = time.time() - td
            st_n = max((int(r.get("st_n", 0)) for r in res.values()), default=0)
            st_ev = max((int(r.get("st_evict", 0)) for r in res.values()), default=0)
            st_mi = max((int(r.get("st_miss", 0)) for r in res.values()), default=0)
            print(f"  [dp {i + 1}/{len(plans)}] {plan['dp_id']} 格={len(plan['cells'])} "
                  f"任务={len(tasks)} 未生效={plan['apply_fail']} "
                  f"rollout 中位={np.median(plan['ms']):.2f} ms  {plan['secs']:.1f}s "
                  f"累计 {time.time() - t0:.1f}s  | worker 状态缓存≤{st_n}/{int(getattr(args, 'st_cache', _ST_CAP))}"
                  f" 淘汰={st_ev} 未命中={st_mi}", flush=True)
            # ── 崩溃保险：增量落盘（崩了也能拿 partial 跑 analyze / 训练） ──
            if partial_every > 0 and ((i + 1) % partial_every == 0) and (i + 1) < len(plans):
                try:
                    t1 = time.time()
                    pmeta = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), mode="pos_rng_collect_partial",
                                 k=K, n_dp=i + 1, total_dp=len(plans), partial=True,
                                 ckpt=str(args.ckpt), workers=workers)
                    plans_to_npz(plans[:i + 1], K, Path(str(args.out) + ".partial.npz"), pmeta)
                    print(f"  [partial] 已写 {str(args.out)}.partial.npz（{i + 1} dp，"
                          f"{pmeta['npz']['mb']} MB，{time.time() - t1:.1f}s）", flush=True)
                except Exception as e:                            # noqa: BLE001
                    print(f"  [partial] ⚠️ 写盘失败（继续跑）：{type(e).__name__}: {e}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return plans, time.time() - t0


def run_all(args) -> dict:
    t_all = time.time()
    K = int(args.k)
    record_value = bool(args.record_value)
    cls = int(getattr(args, "cls", CLASS_BUILD) or CLASS_BUILD)
    require_castable = _need_castable(args)
    _warn_if_class_banned(cls)
    rng_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}  record_value={record_value}", flush=True)

    seeds = choose_seeds(args)
    print(f"[cfg] 局数={len(seeds)} 种子={seeds}\n"
          f"      cls={cls}（{'建塔' if cls == CLASS_BUILD else '闪电'}）  "
          f"主标签 H={MAIN_H}、评估 H={EVAL_H}\n"
          f"      K={K}  格/决策={args.cells}（top={args.top}+随机）  "
          f"workers={args.workers}  记录V={record_value}  "
          f"require_castable={require_castable}"
          f"{'（闪电自动开）' if cls != CLASS_BUILD else '（建塔忽略）'}", flush=True)
    mp_ = MemSampler(Path(str(args.out) + ".mem.csv"))
    mp_.start()
    t_plan = time.time()
    plans = build_plans(seeds, args, models)
    t_plan = time.time() - t_plan
    if not plans:
        raise SystemExit("[run] ❌ 没抽到任何 dp")
    meta = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), mode="pos_rng_collect",
                ckpt=str(args.ckpt), k=K, cells=int(args.cells), top=int(args.top),
                cls=int(cls), require_castable=bool(require_castable),
                main_h=MAIN_H, eval_h=EVAL_H, record_value=record_value,
                workers=int(args.workers), seeds=seeds,
                cfg=dict(from_round=int(args.from_round), to_round=int(args.to_round),
                         min_remain=int(args.min_remain), dp_stride=int(args.dp_stride),
                         max_dp_per_game=int(args.max_dp_per_game),
                         probe_dps=[list(d) for d in PROBE_DPS]),
                engine={k: v for k, v in rng_info.items() if k != "replay"},
                plan_secs=round(t_plan, 1), cpu_count=__import__("os").cpu_count())
    plans, t_disp = run_pipeline(plans, args, K, record_value)
    t_stop = time.time()
    mem = mp_.stop()
    meta.update(dispatch_secs=round(t_disp, 1), secs=round(time.time() - t_all, 1),
                mem=mem)
    meta["rollout_ms"] = dict(
        median=round(float(np.median([m for p in plans for m in p["ms"]])), 3),
        mean=round(float(np.mean([m for p in plans for m in p["ms"]])), 3),
        n=int(sum(len(p["ms"]) for p in plans)))
    meta["per_dp_secs"] = dict(
        mean=round(float(np.mean([p["secs"] for p in plans])), 2),
        median=round(float(np.median([p["secs"] for p in plans])), 2),
        last10_mean=round(float(np.mean([p["secs"] for p in plans[-10:]])), 2))
    out = Path(args.out)
    plans_to_npz(plans, K, Path(str(out) + ".npz"), meta)
    summ = _summary(plans, meta)
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"\n[out] npz={meta['npz']['path']} ({meta['npz']['mb']} MB)  行={summ['n_rows']} "
          f"dp={summ['n_dp']}  rollout={summ['n_rollouts']}  未生效={summ['apply_fail']}\n"
          f"      cls={cls}（{summ['cls_name']}）  合法格 n_legal 均值={summ['n_legal']['mean']:.1f}  "
          f"rollout 中位={meta['rollout_ms']['median']} ms\n"
          f"      plan={meta['plan_secs']}s  dispatch={meta['dispatch_secs']}s  "
          f"总={meta['secs']}s  峰值RSS={mem['peak_rss_mb']} MB / {mem['peak_nproc']} 进程", flush=True)
    if cls == CLASS_BUILD:
        print(f"      方向自检: 合法格在高地通道=1 的比率={summ['orient']['highland_xy']:.2%} "
              f"(转置位置 {summ['orient']['highland_yx']:.2%})；落 BUILD 命中 (x,y) 比率="
              f"{summ['orient']['landed_xy']:.2%}", flush=True)
    else:
        print(f"      落子自检: 「此刻可放」的 dp 占比={summ.get('castable', {}).get('frac', float('nan')):.2%}；"
              f"落点真的生效（coins/super_weapon_usage 变化）的格占比={summ['orient']['landed_xy']:.2%}；"
              f"n_legal={summ['n_legal']['mean']:.1f}（闪电=非 VOID 格，~271）", flush=True)
    return summ


# ══════════════════════════════════════════════════════════════════════════
# 5. 串并行逐位对拍（`--mode verify`）
# ══════════════════════════════════════════════════════════════════════════
def run_verify(args) -> int:
    """同 1 dp × N 格 × K 流（含 HOLD），串行 vs 并行逐个 `(dp,cls,cell,k,视界)` 比较。

    v5：也跟 `--cls` 走（闪电用同一个 dp，合法格是 271 个非 VOID 格）。注意 `--verify-dp`
    对闪电必须是一个**此刻放得出来**的 dp，否则会抽不到格（打印「没抽到 dp」）。
    """
    K = int(args.verify_k)
    seed, rnd, pl = (int(x) for x in str(args.verify_dp).split(","))
    cls = int(getattr(args, "cls", CLASS_BUILD) or CLASS_BUILD)
    _warn_if_class_banned(cls)
    bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    args.cells = int(args.verify_cells)
    args.top = max(1, int(args.verify_cells) // 2)
    dp_id = f"s{seed}r{rnd}p{pl}"
    print(f"[verify] dp={dp_id}  格={args.cells}（top={args.top}）  K={K}  cls={cls}  "
          f"workers={args.workers}", flush=True)
    plans = build_plans([seed], _Namespace(from_round=rnd, to_round=rnd, min_remain=0,
                                          dp_stride=1, max_dp_per_game=1, cells=args.cells,
                                          top=args.top, cls=cls,
                                          require_castable=_need_castable(args)), models)
    plans = [p for p in plans if p["dp_id"] == dp_id] or plans
    if not plans:
        print("[verify] ❌ 没抽到 dp", flush=True)
        return 2
    tasks = _tasks_for(plans[0], K)

    lp = light_plans(plans)
    st_cache = int(getattr(args, "st_cache", _ST_CAP))
    _w_init(lp, str(args.ckpt), bool(args.record_value), st_cache)
    t0 = time.time()
    res_s = _dispatch(tasks, None, 1)
    t_ser = time.time() - t0
    pool = mp.get_context("spawn").Pool(max(1, int(args.workers)), initializer=_w_init,
                                        initargs=(lp, str(args.ckpt), bool(args.record_value),
                                                  st_cache))
    try:
        t0 = time.time()
        res_p = _dispatch(tasks, pool, max(1, int(args.workers)))
        t_par = time.time() - t0
    finally:
        pool.close()
        pool.join()

    n_cmp = n_eq = 0
    diffs: list = []
    for key, a in res_s.items():
        b = res_p[key]
        for hz in HZ:
            for fld in ("hp", "us", "op"):
                n_cmp += 1
                if int(a[fld][hz]) == int(b[fld][hz]):
                    n_eq += 1
                elif len(diffs) < 8:
                    diffs.append(dict(key=list(key), hz=hz, fld=fld,
                                      serial=a[fld][hz], parallel=b[fld][hz]))
            n_cmp += 1
            n_eq += int(bool(a["term"][hz]) == bool(b["term"][hz]))
            if bool(a["term"][hz]) != bool(b["term"][hz]) and len(diffs) < 8:
                diffs.append(dict(key=list(key), hz=hz, fld="term",
                                  serial=a["term"][hz], parallel=b["term"][hz]))
        n_cmp += 2
        n_eq += int(a["applied"] == b["applied"]) + int(int(a["nr"]) == int(b["nr"]))
        if a["applied"] != b["applied"] and len(diffs) < 8:
            diffs.append(dict(key=list(key), applied=[a["applied"], b["applied"]]))
    ok = bool(n_cmp and n_cmp == n_eq)
    print(f"\n[verify] 任务={len(tasks)}  (dp,cls,cell,k)={len(res_s)}\n"
          f"         串行 {t_ser:.2f}s / 并行({args.workers}) {t_par:.2f}s = "
          f"{t_ser / max(t_par, 1e-9):.2f}×\n"
          f"         逐位比较：{n_cmp} 项（hp/us/op × {len(HZ)} 视界 + term + applied + nr）⇒ "
          f"{n_eq}/{n_cmp} 相同  {'✅ 完全一致' if ok else '❌ 有差异'}", flush=True)
    if diffs:
        print(f"         前几处差异: {json.dumps(diffs, ensure_ascii=False)}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".verify.json").write_text(json.dumps(dict(
        dp_id=plans[0]["dp_id"], k=K, cells=len(plans[0]["cells"]), n_tasks=len(tasks),
        serial_secs=round(t_ser, 3), parallel_secs=round(t_par, 3),
        speedup=round(t_ser / max(t_par, 1e-9), 3), workers=int(args.workers),
        n_cmp=int(n_cmp), n_eq=int(n_eq), ok=ok, diffs=diffs,
    ), indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if ok else 1


class _Namespace(dict):
    """给 `build_plans` 传只读配置的小工具（支持 `args.x` 访问）。"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.__dict__.update(kw)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


# ══════════════════════════════════════════════════════════════════════════
# 6. 质量读数（`--mode analyze`）—— pilot 的核心产出
# ══════════════════════════════════════════════════════════════════════════
def _load_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _split_metrics(d: np.ndarray, d_eval: np.ndarray, cnt: int, is_top: np.ndarray,
                   pos: np.ndarray, n_rand: int = 50, seed: int = 0) -> dict:
    """一个 dp 的 split-half 读数（d = 选格用的 ΔHP@H；d_eval = 评估用的 ΔHP@H'）。

    约定：A 半 = 前 K/2 条流（固定）/ 随机 16/16（重复 `n_rand` 次）；B 半 = 另一半。
    """
    C, K = d.shape
    h = K // 2
    A = d[:, :h]
    B = d[:, h:]
    Be = d_eval[:, h:]
    a, b = A.mean(axis=1), B.mean(axis=1)
    be = Be.mean(axis=1)
    rho = spearman(a, b)
    i = int(np.argmax(a))
    gain_out = float(be[i] - be.mean())                       # vs 全部抽样格
    rand_idx = np.where(~is_top)[0]
    gain_out_rand = float(be[i] - be[rand_idx].mean()) if len(rand_idx) else float("nan")
    gain_in = float(a[i] - a.mean())
    j = int(np.argmax(pos))
    gain_pos = float(be[j] - be.mean())
    pos_gain_rand = float(be[j] - be[rand_idx].mean()) if len(rand_idx) else float("nan")

    rng = np.random.default_rng(seed)
    rhos, gs, gsr, gps = [], [], [], []
    for _ in range(int(n_rand)):
        p = rng.permutation(K)
        ia, ib = p[:h], p[h:]
        aa = d[:, ia].mean(axis=1)
        bb = d[:, ib].mean(axis=1)
        be2 = d_eval[:, ib].mean(axis=1)
        rhos.append(spearman(aa, bb))
        k = int(np.argmax(aa))
        gs.append(float(be2[k] - be2.mean()))
        gsr.append(float(be2[k] - be2[rand_idx].mean()) if len(rand_idx) else float("nan"))
        gps.append(float(be2[j] - be2.mean()))
    return dict(rho_fixed=rho, rho_mean=_mean(rhos), rho_p10=_q(rhos, 10), rho_p90=_q(rhos, 90),
                gain_fixed=gain_out, gain_rand_fixed=gain_out_rand, gain_in=gain_in,
                gain_mean=_mean(gs), gain_se=float(np.std(gs, ddof=1) / math.sqrt(len(gs)))
                if len(gs) > 1 else float("nan"),
                gain_rand_mean=_mean(gsr), gain_pos_mean=_mean(gps),
                gain_pos_fixed=gain_pos, gain_pos_rand_fixed=pos_gain_rand,
                n_cells=int(C), n_top=int(is_top.sum()), n_rand=int(C - is_top.sum()))


def analyze(args) -> int:
    out = Path(args.out)
    npz_path = Path(args.npz) if args.npz else Path(str(out) + ".npz")
    Z = _load_npz(npz_path)
    d16, d32, dT = Z["d16"], Z["d32"], Z["dT"]
    N, C, K = d16.shape
    cnt = Z["cnt"].astype(int)
    is_top = Z["is_top"]
    pos = Z["pos"]
    dp_ids = [str(s) for s in Z["dp_id"]]
    L: list = []
    W = L.append

    def hr(t, ch="="):
        W(""); W(ch * 120); W(f"=== {t} ==="); W(ch * 120)

    # ── 类（v5）：0 建塔 / 17 闪电 —— 头部文案与「方向/落子自检」口径都按类切换 ──
    npz_cls = int(Z["cls"][0]) if "cls" in Z else CLASS_BUILD
    cls_name = "建塔 类0" if npz_cls == CLASS_BUILD else f"闪电 类{npz_cls}"

    W("#" * 120)
    W(f"# 位置标签采集器 pilot（{cls_name}，RNG 重掷 × K + HOLD CRN）—— 四个质量读数")
    W("# 自动生成，勿手改；建塔结论见 docs/pos_label_collect_pilot_20261115.md，"
      "闪电见 docs/pos_label_class17_support_20261117.md")
    W("#" * 120)
    W(f"# npz={npz_path}  行(dp)={N}  格/行={C}  K={K}  主标签=HP@{MAIN_H}  评估=HP@{EVAL_H}  "
      f"cls={npz_cls}")

    # ── 0. 规模与元信息 ──
    hr("0 规模 / 成本 / 方向自检")
    seeds = sorted(set(int(s) for s in Z["seed"]))
    W(f"  局数={len(seeds)}  决策点={N}  格×流={N * C * K}  rollout={N * (C + 1) * K}  "
      f"种子={seeds}")
    W(f"  每 dp 格数: {np.bincount(cnt)[cnt.min():].tolist() if cnt.min() < cnt.max() else C}；"
      f"合法格数 mean={Z['n_legal'].mean():.1f} (min {Z['n_legal'].min()}, max {Z['n_legal'].max()})")
    W(f"  posnet-top 格占 {(is_top.sum(axis=1).mean() / C) * 100:.0f}%（设计 4/{C}）")
    s_path = Path(str(out) + ".summary.json")
    if s_path.exists():
        s = json.loads(s_path.read_text(encoding="utf-8"))
        W(f"  墙钟: 总 {s.get('secs')}s（plan {s.get('plan_secs')}s + dispatch "
          f"{s.get('dispatch_secs')}s，{s.get('workers')} workers）  "
          f"rollout 中位 {s.get('rollout_ms', {}).get('median')} ms  "
          f"每 dp {s.get('per_dp_secs', {}).get('mean')} s  "
          f"峰值 RSS {s.get('mem', {}).get('peak_rss_mb')} MB / "
          f"{s.get('mem', {}).get('peak_nproc')} 进程  未生效 {s.get('apply_fail')}")
        o = s.get("orient") or {}
        if npz_cls == CLASS_BUILD:
            W(f"  方向自检（§4.1 坐标坑）：合法格在 `board[己方高地]` 通道上=1 的比例 "
              f"{o.get('highland_xy', 0) * 100:.1f}%（**转置**位置 {o.get('highland_yx', 0) * 100:.1f}%）；"
              f"clone 上落 BUILD 后塔真的在 (x,y) 的比例 {o.get('landed_xy', 0) * 100:.1f}%")
            ok_orient = (o.get("highland_xy", 0) >= 0.999 and o.get("landed_xy", 0) >= 0.999)
            W(f"    ⇒ {'✅ `cell` 存 (x,y) 与 `board/action_map` 的 `[x][y]` 轴序一致' if ok_orient else '⚠️ 方向可疑，先查轴序'}")
        else:
            c_ = s.get("castable") or {}
            W(f"  落子自检（闪电）：合法格 = 非 VOID 格（n_legal 均值 "
              f"{Z['n_legal'].mean():.1f}，≈271）；「此刻可放」的 dp 占比 "
              f"{c_.get('frac', float('nan')) * 100:.1f}%（n={c_.get('n')}）；"
              f"clone 上落闪电后 (coins, super_weapon_usage) 真的变化的格占比 "
              f"{o.get('landed_xy', 0) * 100:.1f}%")
            ok_orient = o.get("landed_xy", 0) >= 0.999
            W(f"    ⇒ {'✅ 落点真的生效（不是全 0 假标签）' if ok_orient else '⚠️ 落子没生效 ⇒ 先查合法格/门控口径'}"
              f"；闪电是**AoE 中心** ⇒ 高地通道/转置那套建塔自检对闪电**无意义**（不报）")
        W(f"    （信息性）现役 posnet 在合法格上的均分 {o.get('pos_legal_mean'):+.3f} vs 转置 "
          f"{o.get('pos_trans_mean'):+.3f}；全盘 argmax 落在合法格 {o.get('argmax_is_legal', 0) * 100:.1f}%"
          f" —— {'建塔' if npz_cls == CLASS_BUILD else '闪电'}先验"
          f"{'几乎是平的，**别拿它当方向判据**' if npz_cls == CLASS_BUILD else '同样**没训过**，质量要重测'}")

    # ── 1. split-half ρ ──
    hr(f"1【读数1】每决策 split-half ρ：A 半（k<{K // 2}）格均值排序 vs B 半排序，Spearman")
    W("  格均值 = mean_k ΔHP@16（主标签视界）；ρ 越接近 1 ⇒ 12 格的标签排序越可复现")
    W(f"{'dp_id':<24}{'n格':>4}{'ρ(固定)':>9}{'ρ(均值)':>9}{'p10':>7}{'p90':>7}"
      f"{'σ_w':>6}{'σ_b':>6}{'σb_corr':>9}{'SE/格':>7}")
    rows: list = []
    for i in range(N):
        c = int(cnt[i])
        m = _split_metrics(d16[i, :c], d32[i, :c], c, is_top[i, :c], pos[i, :c])
        D = d16[i, :c].astype(np.float64)
        mean_k = D.mean(axis=1)
        within = D.std(axis=1, ddof=1)
        s_w = float(within.mean())
        s_b = float(mean_k.std(ddof=1)) if c > 1 else float("nan")
        s_bc = math.sqrt(max(0.0, s_b * s_b - s_w * s_w / K)) if c > 1 else float("nan")
        m.update(dp_id=dp_ids[i], s_w=s_w, s_b=s_b, s_b_corr=s_bc,
                 se=float(s_w / math.sqrt(K)), spread=float(mean_k.max() - mean_k.min()),
                 mean_cell=float(mean_k.mean()),
                 hstd=float(np.std(Z["hold16"][i].astype(np.float64), ddof=1)),
                 hstdT=float(np.std(Z["holdT"][i].astype(np.float64), ddof=1)),
                 flat=bool(float(mean_k.max() - mean_k.min()) <= 0.0),
                 pos_rho=spearman(pos[i, :c], mean_k))
        rows.append(m)
        W(f"{dp_ids[i]:<24}{c:>4}{m['rho_fixed']:>+9.3f}{m['rho_mean']:>+9.3f}"
          f"{m['rho_p10']:>+7.3f}{m['rho_p90']:>+7.3f}"
          f"{s_w:>6.2f}{s_b:>6.2f}{s_bc:>9.2f}{m['se']:>7.2f}")
    rhos_f = [r["rho_fixed"] for r in rows if r["rho_fixed"] == r["rho_fixed"]]
    rhos_m = [r["rho_mean"] for r in rows if r["rho_mean"] == r["rho_mean"]]
    W("")
    W(f"  {'汇总 (N dp)':<24}{N:>4}{_med(rhos_f):>+9.3f}{_med(rhos_m):>+9.3f}"
      f"{_med([r['rho_mean'] for r in rows]):>+7.3f}"
      f"{_mean([r['rho_mean'] for r in rows]):>+7.3f}")
    W(f"  固定划分：ρ 中位 {_med(rhos_f):+.3f} / 均值 {_mean(rhos_f):+.3f} / "
      f"ρ>0 占 {np.mean([x > 0 for x in rhos_f]) * 100:.0f}% / "
      f"ρ≥0.4 占 {np.mean([x >= 0.4 for x in rhos_f]) * 100:.0f}% / "
      f"ρ≥0.7 占 {np.mean([x >= 0.7 for x in rhos_f]) * 100:.0f}%")
    W(f"  50 次随机划分：ρ 均值的中位 {_med([r['rho_mean'] for r in rows]):+.3f} / "
      f"均值 {_mean([r['rho_mean'] for r in rows]):+.3f} / "
      f"p10 {_q([r['rho_mean'] for r in rows], 10):+.3f} / "
      f"p90 {_q([r['rho_mean'] for r in rows], 90):+.3f}")
    W(f"  ⇒ **判据 ρ≥0.4**：{'✅ 通过' if _med(rhos_m) >= 0.4 else '❌ 不通过'} "
      f"（用 50 次随机划分的中位，比固定划分稳；固定划分也给出便于与 probe 对拍）")

    # ── 2. 外样本 top-1 增益 ──
    hr(f"2【读数2】外样本 top-1 增益：A 半按 ΔHP@{MAIN_H} 选 argmax 格，B 半 HP@{EVAL_H} 评估")
    W("  gain = mean_B Δ(选中格) − mean_B Δ(参照)；参照两种：**8 个随机格**（≈全格无偏均值，主口径）")
    W("  与 全部 12 格（抽样设计均值，次口径）。随机选格的期望增益 = 0 ⇒ 正数才是真收益。")
    W(f"{'dp_id':<24}{'gain(固定)':>11}{'vs8随机':>9}{'随机划分均值':>13}{'SE':>6}"
      f"{'posnet选':>9}{'posnet vs8':>11}{'in-sample':>10}")
    for r in rows:
        W(f"{r['dp_id']:<24}{r['gain_fixed']:>+11.2f}{r['gain_rand_fixed']:>+9.2f}"
          f"{r['gain_mean']:>+13.2f}{r['gain_se']:>6.2f}"
          f"{r['gain_pos_fixed']:>+9.2f}{r['gain_pos_rand_fixed']:>+11.2f}"
          f"{r['gain_in']:>+10.2f}")
    gs = [r["gain_rand_mean"] for r in rows]
    g_all = [r["gain_mean"] for r in rows]
    g_pos = [r["gain_pos_rand_fixed"] for r in rows]
    W("")
    W(f"  {'汇总 (N dp 均值)':<24}{_mean([r['gain_fixed'] for r in rows]):>+11.2f}"
      f"{_mean(gs):>+9.2f}{_mean(g_all):>+13.2f}{_mean([r['gain_se'] for r in rows]):>6.2f}"
      f"{_mean(g_pos):>+9.2f}{_med(g_pos):>+11.2f}{_mean([r['gain_in'] for r in rows]):>+10.2f}")
    W(f"  分布：vs8随机 中位 {_med(gs):+.2f} / 均值 {_mean(gs):+.2f} / "
      f"p10 {_q(gs, 10):+.2f} / p90 {_q(gs, 90):+.2f} / "
      f">0 的 dp 占 {np.mean([x > 0 for x in gs]) * 100:.0f}%")
    W(f"  ⇒ **判据 增益≥0.5 HP**（vs 8 随机格）："
      f"{'✅ 通过' if _mean(gs) >= 0.5 else '❌ 不通过'}（In-sample 增益 {_mean([r['gain_in'] for r in rows]):+.2f} "
      f"是 winner's curse，别拿它当收益）")
    W(f"  附：posnet 自己挑的格（不用任何流）在同口径上的增益 {_mean(g_pos):+.2f} HP "
      f"⇒ 现役位置网{'还有 headroom' if _mean(gs) > _mean(g_pos) else '已经吃满（HP 口径打平）'}")

    # ── 3. σ 分解 ──
    hr(f"3【读数3】标签噪声：σ_within / σ_between / σ_between_corr（H={MAIN_H}，K={K}）")
    W("  σ_within = mean_cell std_k(Δ)；σ_between = std_cell(mean_k Δ)；")
    W("  σ_between_corr = sqrt(max(0, σ_b² − σ_w²/K))（扣掉残余流噪声 ⇒ **真信号**）；SE/格 = σ_w/√K")
    W(f"{'量':<28}{'mean':>9}{'median':>9}{'p10':>8}{'p90':>8}")
    for name, key in (("σ_within", "s_w"), ("σ_between", "s_b"), ("σ_between_corr", "s_b_corr"),
                      ("SE/格 (=σ_w/√K)", "se"), ("spread (12 格 in-sample)", "spread"),
                      ("mean_cell E[Δ]（建 vs 不建）", "mean_cell")):
        v = [r[key] for r in rows]
        W(f"{name:<28}{_mean(v):>9.3f}{_med(v):>9.3f}{_q(v, 10):>8.3f}{_q(v, 90):>8.3f}")
    sw, sb, sbc = _mean([r["s_w"] for r in rows]), _mean([r["s_b"] for r in rows]), \
        _mean([r["s_b_corr"] for r in rows])
    W("")
    W(f"  within/between_corr = {_fi(sw / sbc if sbc > 0 else float('inf'))}  "
      f"SNR = {_fi(sbc / (sw / math.sqrt(K)) if sw > 0 else float('inf'))}  "
      f"（SNR>1 ⇒ 每格均值的噪声小于格间真差异）")
    W(f"  ⚠️ spread 是 **12 格抽样**的 in-sample 极差，**向上有偏**（全格 33 格的 spread 会更大，"
      f"见 rng_reseed_allcells Ⓐ/Ⓗ）；要拿它估真信号得用全格口径。")
    W(f"  ⚠️ SE 必须按流算（CRN 配对）：本表已经这么算；按格算会把 SE 低估 3~4.6×（旧坑）。")

    # ── 4. 与 probe 的重叠对拍 ──
    hr("4【读数4】与已有探针的重叠对拍（同一 dp / 同一条流 ⇒ 必须**逐位相同**）")
    if npz_cls != CLASS_BUILD:
        W(f"  （本 npz 是类 {npz_cls} ⇒ 探针的落点是**建塔**格，格集合不相交；只有 HOLD 基线可比，"
          f"而 HOLD = 不放该动作、两类同构 ⇒ 若 HOLD 逐位相同也说明状态/流口径没漂）")
    if not PREV_VS_HP.exists():
        W(f"  ⚠️ 找不到 {PREV_VS_HP}，跳过")
    else:
        prev = json.loads(PREV_VS_HP.read_text(encoding="utf-8"))
        pmap = {d["dp_id"]: d for d in prev["dps"]}
        W(f"{'dp_id':<24}{'重叠格':>7}{'重叠(格×流)':>12}{'HP@16 逐位':>12}"
          f"{'HP@32 逐位':>12}{'终局 逐位':>11}{'HOLD 逐位':>10}")
        tot = {h: [0, 0] for h in ("16", "32", "T", "HOLD")}
        n_ov = 0
        for i in range(N):
            dp = dp_ids[i]
            p = pmap.get(dp)
            if not p:
                continue
            n_ov += 1
            pcell = {}
            for cc in p["cells"].get(str(CLASS_BUILD)) or []:
                pcell[(int(cc["x"]), int(cc["y"]))] = cc
            n_cell = n_eq16 = n_eq32 = n_eqT = 0
            n16 = n32 = nT = 0
            for j in range(int(cnt[i])):
                kk = (int(Z["cell"][i, j, 0]), int(Z["cell"][i, j, 1]))
                cc = pcell.get(kk)
                if cc is None:
                    continue
                n_cell += 1
                for hz, store in (("16", "d16"), ("32", "d32"), ("T", "dT")):
                    ours = Z[store][i, j].astype(np.int64) + Z[f"hold{hz}"][i].astype(np.int64)
                    theirs = np.asarray(cc["hp"][hz], np.int64)
                    m = min(len(ours), len(theirs))
                    if hz == "16":
                        n16 += m
                        n_eq16 += int(np.sum(ours[:m] == theirs[:m]))
                    elif hz == "32":
                        n32 += m
                        n_eq32 += int(np.sum(ours[:m] == theirs[:m]))
                    else:
                        nT += m
                        n_eqT += int(np.sum(ours[:m] == theirs[:m]))
            hn = he = 0
            for hz in HKEYS:
                ours = Z["hold" + hz][i].astype(np.int64)
                theirs = np.asarray((p.get("hold") or {}).get("hp", {}).get(hz) or [], np.int64)
                m = min(len(ours), len(theirs))
                hn += m
                he += int(np.sum(ours[:m] == theirs[:m]))
            W(f"{dp:<24}{n_cell:>7}{n16:>12}{n_eq16:>7}/{n16:<4}{n_eq32:>7}/{n32:<4}"
              f"{n_eqT:>6}/{nT:<5}{he:>5}/{hn:<4}")
            for key, a, b in (("16", n_eq16, n16), ("32", n_eq32, n32), ("T", n_eqT, nT),
                              ("HOLD", he, hn)):
                tot[key][0] += a
                tot[key][1] += b
        if n_ov:
            W("")
            W(f"  重叠 dp = {n_ov}（probe_value_vs_hp 的 4 个 dp）")
            for key, (a, b) in tot.items():
                W(f"    {key:>5}: {a}/{b} 逐位相同 "
                  f"{'✅' if b and a == b else ('（无重叠）' if not b else '❌ 有差异，先查口径')}")
        else:
            W("  本批 dp 与 probe 的 4 个 dp **没有重叠**（可以用 `--dp-extra` 强制包含）")
        W("  注：本采集器只抽 12/33 格 ⇒ 重叠只在**被抽到的格**上比较；HOLD 是全 K 比较。")

    # ── 5. 诊断：K 够不够 / 格数够不够 / 信号在哪些 dp / 有没有廉价筛选 ──
    hr("5【诊断】K 曲线 / 候选格数曲线 / dp 分层 / 廉价筛选（**同一份 npz 的事后分析**，不额外跑 rollout）")
    rng5 = np.random.default_rng(0x5EED)

    # 5a) ρ 随 K 的变化
    W("  a) split-half ρ 随 K 的变化（每个 K：20 次随机流子集 × 对半划分；逐 dp 平均后再取中位）")
    W(f"{'K':>5}{'ρ 中位':>9}{'ρ 均值':>9}{'n dp':>6}{'ρ/ρ(K=max)':>12}")
    kcurve = []
    for Ks in [k for k in (4, 8, 16, 32) if k <= K]:
        h = Ks // 2
        per = []
        for i in range(N):
            D = d16[i, :int(cnt[i])].astype(np.float64)
            vals = [spearman(D[:, p[:h]].mean(axis=1), D[:, p[h:]].mean(axis=1))
                    for p in (rng5.permutation(K)[:Ks] for _ in range(20))]
            per.append(_mean(vals))
        per = [x for x in per if x == x]
        kcurve.append((Ks, _med(per), _mean(per), len(per)))
    kmax = kcurve[-1][1] if kcurve else float("nan")
    for Ks, md, mn, n in kcurve:
        W(f"{Ks:>5}{md:>+9.3f}{mn:>+9.3f}{n:>6}{_fi(md / kmax if kmax else float('nan')):>12}")
    W("     读法：ρ 到 K=32 还在**明显**上升 ⇒ K 不够；已平台 ⇒ 加 K 没用，问题在『格集合 / dp 选择』。")

    # 5b) 外样本 top-1 增益随候选格数 n
    W("")
    W("  b) 外样本 top-1 增益 随**候选格数 n** 的变化（从这 C 格里随机取 n 个当候选；"
      "30 子集 × 6 次流划分）")
    W(f"{'n':>5}{'gain(H16选/H32评)':>20}{'同视界 gain(16选16评)':>23}{'in-sample':>11}")
    for n in [x for x in (3, 4, 6, 8, 10, 12) if x <= C]:
        g32s, g16s, gins = [], [], []
        for i in range(N):
            c = int(cnt[i])
            if c < n:
                continue
            D = d16[i, :c].astype(np.float64)
            E = d32[i, :c].astype(np.float64)
            reps = []
            for _ in range(30):
                idx = rng5.choice(c, size=n, replace=False)
                Di, Ei = D[idx], E[idx]
                for _ in range(6):
                    p = rng5.permutation(K)
                    h = K // 2
                    a = Di[:, p[:h]].mean(axis=1)
                    b = Di[:, p[h:]].mean(axis=1)
                    be = Ei[:, p[h:]].mean(axis=1)
                    j = int(np.argmax(a))
                    reps.append((float(be[j] - be.mean()), float(b[j] - b.mean()),
                                 float(a[j] - a.mean())))
            if reps:
                arr = np.asarray(reps)
                g32s.append(float(arr[:, 0].mean()))
                g16s.append(float(arr[:, 1].mean()))
                gins.append(float(arr[:, 2].mean()))
        if g32s:
            W(f"{n:>5}{_mean(g32s):>+20.3f}{_mean(g16s):>+23.3f}{_mean(gins):>+11.3f}")
    W("     读法：增益随 n **上升** ⇒ 『格集合太小』是主因（建塔只有 32~33 个合法格 ⇒ **直接全格**最省事）；")
    W("           不随 n 上升 ⇒ 是标签噪声/信号本身的问题，加格没用。")

    # 5c) dp 分层（按 σ_between 四分位，另按 σ_within）
    W("")
    W("  c) dp 分层：信号是不是只集中在少数 dp 上？（按 σ_between 四分位分组）")
    W(f"{'σ_b 分位组':<14}{'n dp':>6}{'σ_w':>7}{'σ_b':>7}{'ρ 中位':>9}{'ρ>0.4 占比':>11}"
      f"{'gain 均值':>10}{'gain 中位':>10}{'flat 占比':>9}")
    sbs = np.asarray([r["s_b"] for r in rows], np.float64)
    edges = np.percentile(sbs, [0, 25, 50, 75, 100])
    for q in range(4):
        lo, hi = edges[q], edges[q + 1]
        sel = [r for r in rows if (lo <= r["s_b"] <= hi) if q == 0 or r["s_b"] > lo]
        sel = [r for r in sel if r["s_b"] <= hi]
        if not sel:
            continue
        W(f"Q{q + 1} [{lo:.2f},{hi:.2f}]".ljust(14)
          + f"{len(sel):>6}{_mean([r['s_w'] for r in sel]):>7.2f}"
          f"{_mean([r['s_b'] for r in sel]):>7.2f}"
          f"{_med([r['rho_mean'] for r in sel]):>+9.3f}"
          f"{np.mean([r['rho_mean'] >= 0.4 for r in sel]) * 100:>10.0f}%"
          f"{_mean([r['gain_rand_mean'] for r in sel]):>+10.2f}"
          f"{_med([r['gain_rand_mean'] for r in sel]):>+10.2f}"
          f"{np.mean([r['flat'] for r in sel]) * 100:>8.0f}%")
    W(f"     全批 flat（12 格 E[Δ] 全相等）占比 **{np.mean([r['flat'] for r in rows]) * 100:.0f}%**；"
      f"σ_b<0.10 的 dp 占 {np.mean([r['s_b'] < 0.10 for r in rows]) * 100:.0f}%")
    W("     ⇒ 若 ρ/gain 随 σ_b 单调上升 ⇒ **标签本身没问题，是很多 dp 根本没有位置信号**"
      "（把无信号 dp 混进中位数会低估质量）。")

    # 5d) 廉价筛选：HOLD 的跨流 std 能否预测 ρ / σ_b
    W("")
    W("  d) **廉价筛选**：`std_k(HOLD@16)`（只跑 K 条 HOLD 流，成本 1/(C+1)）能否预测 ρ 与 σ_b？")
    for tag, key in (("std_k(HOLD@16)", "hstd"), ("std_k(HOLD@终局)", "hstdT")):
        xs = [r[key] for r in rows]
        W(f"    {tag:<20} Spearman(ρ_50次)={spearman(xs, [r['rho_mean'] for r in rows]):+.3f}"
          f"  Spearman(σ_b)={spearman(xs, [r['s_b'] for r in rows]):+.3f}"
          f"  Spearman(gain)={spearman(xs, [r['gain_rand_mean'] for r in rows]):+.3f}")
    sel = [r for r in rows if r["hstd"] >= _med([r["hstd"] for r in rows])]
    rest = [r for r in rows if r["hstd"] < _med([r["hstd"] for r in rows])]
    W(f"    按 median 切成两半：高 `hstd` 半 ρ 中位 {_med([r['rho_mean'] for r in sel]):+.3f} / "
      f"gain {_mean([r['gain_rand_mean'] for r in sel]):+.2f} HP（n={len(sel)}） vs "
      f"低半 ρ {_med([r['rho_mean'] for r in rest]):+.3f} / gain "
      f"{_mean([r['gain_rand_mean'] for r in rest]):+.2f} HP（n={len(rest)}）")
    W("     ⇒ 若高半显著更好 ⇒ 下一轮可以用『先跑 K 条 HOLD 估 RNG 敏感度，再决定是否采格』做**两段筛选**，")
    W("        把预算集中在有信号的 dp 上（HOLD-only 的成本是整格的 1/(C+1)）。")

    # ── 6. 自动判据小结 ──
    hr("6 判据小结（预注册：ρ≥0.4 且 外样本 top-1 增益≥0.5 HP ⇒ 扩规模 + 开始训）")
    rho_ok = _med([r["rho_mean"] for r in rows]) >= 0.4
    gain_ok = _mean([r["gain_rand_mean"] for r in rows]) >= 0.5
    W(f"  ρ（50 次随机划分的中位，全 dp）      = {_med([r['rho_mean'] for r in rows]):+.3f}  "
      f"{'≥0.4 ✅' if rho_ok else '<0.4 ❌'}")
    W(f"  外样本 top-1 增益（vs 8 随机格）      = {_mean([r['gain_rand_mean'] for r in rows]):+.3f} HP  "
      f"{'≥0.5 ✅' if gain_ok else '<0.5 ❌'}")
    W(f"  → **{'通过：建议扩到 30 局并开始训位置网' if (rho_ok and gain_ok) else '不通过：先报数字，别硬上训练'}**")
    if not (rho_ok and gain_ok):
        sb_hi = [r for r in rows if r["s_b"] >= _q([r["s_b"] for r in rows], 75)]
        W(f"  但要看分层：σ_b 最高四分位的 {len(sb_hi)} 个 dp 上 ρ 中位 "
          f"{_med([r['rho_mean'] for r in sb_hi]):+.3f}、gain {_mean([r['gain_rand_mean'] for r in sb_hi]):+.2f} HP")
        W("  ⇒ 结论要区分「标签不可靠」与「很多 dp 本来没有位置信号 / 候选格太少」，见 `docs/pos_label_collect_pilot_20261115.md`。")

    rep = "\n".join(L)
    Path(str(out) + ".report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 6.5 通道扫描（`--mode sweep`）—— 6 个标签变体的横比（v3 的核心产出）
# ══════════════════════════════════════════════════════════════════════════
def _channel_d(Z: dict, hz: str, w: float) -> np.ndarray:
    """`Δ(hp_us − w·hp_opp)@hz`，形状 `(N, C, K)`，**逐 (dp,格,k) 减掉同一条 k 的 HOLD**（CRN）。

    `w=0` ⇒ 只看 `hp_us`（敌方到达）；`w=1` ⇒ 现基线 `hp_us − hp_opp`；`w=0.5` ⇒ 折中。
    注意 **HOLD 项也带同样的 w**：`Δ` 是「建塔 vs 不建」在**同一条流**上的配对差，
    所以 `w` 只改变"哪一路到达计数参与配对"，不会引入基线偏移。
    """
    us = Z[f"us{hz}"].astype(np.float64)
    op = Z[f"op{hz}"].astype(np.float64)
    hus = Z[f"hold_us{hz}"].astype(np.float64)[:, None, :]
    hop = Z[f"hold_op{hz}"].astype(np.float64)[:, None, :]
    return (us - w * op) - (hus - w * hop)


def _crosscheck_npz(path: Path, Z: dict, out: list) -> dict:
    """与**上一轮 pilot 的 npz** 逐位对拍（证明「同一批 rollout」：`d16/d32/dT` 必须全等）。"""
    r: dict = {}
    if not path.exists():
        out.append(f"  ⚠️ 找不到旧 npz {path}，跳过「同一批 rollout」逐位对拍")
        return r
    try:
        O = _load_npz(path)
    except Exception as e:                                     # noqa: BLE001
        out.append(f"  ⚠️ 旧 npz 读不了（{type(e).__name__}: {e}），跳过对拍")
        return r
    if "dp_id" not in O:
        out.append(f"  ⚠️ 旧 npz 没有 dp_id 字段，跳过对拍")
        return r
    od = {str(s): i for i, s in enumerate(O["dp_id"])}
    nd = {str(s): i for i, s in enumerate(Z["dp_id"])}
    common = [d for d in nd if d in od]
    r["n_common_dp"] = len(common)
    out.append(f"  与 `{path.name}` 的对拍：共同 dp **{len(common)}/{len(Z['dp_id'])}** 个")
    for hz in ("16", "32", "T"):
        if f"d{hz}" not in O:
            continue
        n = eq = 0
        ncell_eq = ncell = 0
        for d in common:
            i, j = nd[d], od[d]
            c = int(Z["cnt"][i])
            co = int(O["cnt"][j])
            if c != co:
                out.append(f"    ⚠️ {d} 格数不同（新 {c} / 旧 {co}）")
                continue
            a = Z[f"d{hz}"][i, :c].astype(np.int64)
            b = O[f"d{hz}"][j, :c].astype(np.int64)
            m = min(a.shape[1], b.shape[1])           # K 不同（冒烟 K=4 vs 正式 K=32）也能对拍
            a, b = a[:, :m], b[:, :m]
            ncell += 1
            ncell_eq += int(np.array_equal(a, b))
            n += a.size
            eq += int((a == b).sum())
        r[f"d{hz}"] = [int(eq), int(n)]
        r[f"d{hz}_cells_ok"] = [int(ncell_eq), int(ncell)]
        out.append(f"    HP@{hz:<2} 逐位：**{eq}/{n}** 相同；逐 dp 整块相同 {ncell_eq}/{ncell}")
    # HOLD 也查（HOLD 的绝对量在旧 npz 里没有，只能查差值）
    n = eq = 0
    for hz in ("16", "32", "T"):
        if f"hold{hz}" not in O:
            continue
        for d in common:
            a = Z[f"hold{hz}"][nd[d]].astype(np.int64)
            b = O[f"hold{hz}"][od[d]].astype(np.int64)
            m = min(len(a), len(b))
            n += m
            eq += int((a[:m] == b[:m]).sum())
    r["hold"] = [int(eq), int(n)]
    out.append(f"    HOLD 逐位：**{eq}/{n}** 相同")
    ok = all(v[0] == v[1] for k, v in r.items() if isinstance(v, list) and k != "n_common_dp")
    r["ok"] = bool(ok and common)
    return r


def sweep(args) -> int:
    """6 个标签变体 × 同一套质量读数（口径与 pilot 逐字一致）。"""
    out = Path(args.out)
    npz_path = Path(args.npz) if args.npz else Path(str(out) + ".npz")
    Z = _load_npz(npz_path)
    N, C, K = Z["us16"].shape
    cnt = Z["cnt"].astype(int)
    is_top, pos = Z["is_top"], Z["pos"]
    dp_ids = [str(s) for s in Z["dp_id"]]
    n_split = int(args.n_split)
    L: list = []
    W = L.append

    def hr(t, ch="="):
        W("")
        W(ch * 120)
        W(f"=== {t} ===")
        W(ch * 120)

    W("#" * 120)
    W("# 位置标签「通道」扫描：6 个变体（同一批 rollout，只重算标签）")
    W("# 自动生成，勿手改；建塔结论见 docs/pos_label_channel_sweep_20261115.md，"
      "闪电见 docs/pos_label_class17_support_20261117.md")
    W("#" * 120)
    npz_cls = int(Z["cls"][0]) if "cls" in Z else CLASS_BUILD
    W(f"# npz={npz_path}  行(dp)={N}  格/行={C}  K={K}  随机划分={n_split} 次  cls={npz_cls}")
    W("# 机制：基地血只由「到达」改变（game.cpp: ant_arrive ⇒ set_hp(-1)）⇒ hp_us = **敌方到达**，")
    W("#       hp_opp = **我方到达**；Δ 一律是对同一条 k 的 HOLD 做 CRN 配对。")
    if npz_cls != CLASS_BUILD:
        W(f"# ⚠️ 类 {npz_cls}（闪电）：`V1/V6(diff)` 仍可看，但闪电的因果路径是「瞬时 AoE 杀蚁」"
          f"⇒ 主看 **`V2=Δhp_us@16` / `V3=Δhp_us@32` / `V4=Δhp_us@8`** 三个 us 通道、"
          f"用这张表的 K 曲线 + σ 分解判「闪电的 H 该取几」")

    # ── 0. 规模 / 对拍 ──
    hr("0 规模 / 数据完整性 / 与上一轮 pilot 的「同一批 rollout」对拍")
    W(f"  局数={len(set(int(s) for s in Z['seed']))}  决策点={N}  格×流={N * C * K}  "
      f"rollout={N * (C + 1) * K}")
    W(f"  格数: min {cnt.min()} / max {cnt.max()}；合法格数 mean {Z['n_legal'].mean():.1f}；"
      f"posnet-top 格 {is_top.sum(axis=1).mean():.1f}/{C}")
    valid = np.arange(C)[None, :] < cnt[:, None]
    if "app_cell" in Z:
        W(f"  落子生效（`applied` 全 True）的格占比 "
          f"**{Z['app_cell'][valid].mean() * 100:.2f}%**"
          f"（{int((~Z['app_cell'][valid]).sum())}/{int(valid.sum())} 个格没生效）")
    trunc = {}
    for hz in ("8", "16", "32"):
        t = Z[f"term{hz}"][valid[:, :, None].repeat(K, axis=2)]
        trunc[hz] = float(t.mean()) if t.size else float("nan")
    if trunc:
        W("  提前终局截断率（该视界被终局截断的 (格,k) 占比）："
          + " / ".join(f"H={h} {v * 100:.1f}%" for h, v in trunc.items()))
    if npz_cls != CLASS_BUILD:
        W(f"  （类 {npz_cls} ⇒ 跳过与建塔 pilot 的「同一批 rollout」逐位对拍：动作不同，d 必然不同）")
        cc = {}
    else:
        cc = _crosscheck_npz(Path(str(args.pilot_npz)) if args.pilot_npz else
                             npz_path.with_name("pilot10.npz"), Z, L)
    if cc.get("ok"):
        W("  ⇒ ✅ **与上一轮 pilot 是同一批 rollout**（HP 差值逐位相同）⇒ 6 个变体在"
          "**同一条 rollout** 上算出，零额外 rollout 成本")
    elif cc:
        W("  ⇒ ❌ 与旧 npz 有差异（若旧 npz 是不同局/不同 dp，请用 `--pilot-npz` 显式指定）")

    # ── 1. 6 变体主表 ──
    hr("1 六变体主表（同一套口径：ρ 固定划分 & 50 次随机划分 / 外样本 top-1 增益 / σ 分解 / E[Δ]）")
    W("  ρ = A 半（k<16）格均值排序 vs B 半排序的 Spearman（**同一变体**）；")
    W("  gain = A 半选 argmax 格，B 半用**同一变体**评估：gain_vs8 = mean_B Δ[选中] − mean_B Δ[8 随机格]"
      "（主判据，随机选格期望 0）；gain_all = 减 12 格均值（次口径）；")
    W("  σ_within = mean_cell std_k(Δ)；σ_between = std_cell(mean_k Δ)；"
      "σ_between_corr = sqrt(max(0,σ_b²−σ_w²/K))；SE/格 = σ_w/√K；E[Δ] = mean_cell mean_k Δ")
    W(f"{'变体':<5}{'通道@H':<26}{'ρ固定':>8}{'ρ50中位':>9}{'ρ50均值':>9}{'ρ≥0.4':>7}"
      f"{'gain_vs8':>10}{'gain中位':>9}{'gain_all':>9}{'σ_w':>7}{'σ_b':>7}{'σ_bc':>7}"
      f"{'SE/格':>7}{'E[Δ]':>7}{'SNR':>6}{'posnet':>8}")

    table: list = []
    per_dp_all: dict = {}
    for (name, desc, chan, hz, w) in VARIANTS:
        D = _channel_d(Z, hz, w)
        hz_s = f"Δ{'us' if w == 0 else ('us−op' if w == 1 else f'us−{w}op')}@{hz}"
        rows: list = []
        for i in range(N):
            c = int(cnt[i])
            d_i = D[i, :c].copy()
            m = _split_metrics(d_i, d_i, c, is_top[i, :c], pos[i, :c],
                               n_rand=n_split, seed=0)
            mean_k = d_i.mean(axis=1)
            within = d_i.std(axis=1, ddof=1)
            s_w = float(within.mean())
            s_b = float(mean_k.std(ddof=1)) if c > 1 else float("nan")
            s_bc = math.sqrt(max(0.0, s_b * s_b - s_w * s_w / K)) if c > 1 else float("nan")
            m.update(dp_id=dp_ids[i], s_w=s_w, s_b=s_b, s_b_corr=s_bc,
                     se=float(s_w / math.sqrt(K)), mean_cell=float(mean_k.mean()),
                     spread=float(mean_k.max() - mean_k.min()),
                     flat=bool(float(mean_k.max() - mean_k.min()) <= 0.0))
            rows.append(m)
        per_dp_all[name] = rows
        rhos_f = [r["rho_fixed"] for r in rows if r["rho_fixed"] == r["rho_fixed"]]
        rhos_m = [r["rho_mean"] for r in rows if r["rho_mean"] == r["rho_mean"]]
        gs = [r["gain_rand_mean"] for r in rows if r["gain_rand_mean"] == r["gain_rand_mean"]]
        ga = [r["gain_mean"] for r in rows if r["gain_mean"] == r["gain_mean"]]
        sbc = _mean([r["s_b_corr"] for r in rows])
        se = _mean([r["se"] for r in rows])
        row = dict(
            variant=name, desc=desc, channel=hz_s, chan=chan, h=hz, w=w,
            rho_fixed_med=_med(rhos_f), rho50_med=_med(rhos_m), rho50_mean=_mean(rhos_m),
            rho_ge04=float(np.mean([x >= 0.4 for x in rhos_m])),
            gain_vs8_mean=_mean(gs), gain_vs8_med=_med(gs),
            gain_vs8_p10=_q(gs, 10), gain_vs8_p90=_q(gs, 90),
            gain_vs8_pos_frac=float(np.mean([x > 0 for x in gs])),
            gain_all_mean=_mean(ga),
            s_w=_mean([r["s_w"] for r in rows]), s_b=_mean([r["s_b"] for r in rows]),
            s_b_corr=sbc, se=se, mean_cell=_mean([r["mean_cell"] for r in rows]),
            snr=float(sbc / se) if se > 0 else float("nan"),
            gain_pos=_mean([r["gain_pos_rand_fixed"] for r in rows]),
            flat_frac=float(np.mean([r["flat"] for r in rows])),
            n=int(len(rows)),
        )
        row["rho_ok"] = bool(row["rho50_med"] >= 0.4)
        row["gain_ok"] = bool(row["gain_vs8_mean"] >= 0.5)
        row["pass"] = bool(row["rho_ok"] and row["gain_ok"])
        table.append(row)
        W(f"{name:<5}{row['channel']:<26}{row['rho_fixed_med']:>+8.3f}{row['rho50_med']:>+9.3f}"
          f"{row['rho50_mean']:>+9.3f}{row['rho_ge04'] * 100:>6.0f}%"
          f"{row['gain_vs8_mean']:>+10.3f}{row['gain_vs8_med']:>+9.3f}{row['gain_all_mean']:>+9.3f}"
          f"{row['s_w']:>7.2f}{row['s_b']:>7.2f}{row['s_b_corr']:>7.2f}{row['se']:>7.2f}"
          f"{row['mean_cell']:>+7.2f}{row['snr']:>6.2f}{row['gain_pos']:>+8.2f}")
    W("")
    W("  判据（预注册，与 pilot 相同）：**ρ≥0.4 且 gain_vs8≥0.5 HP** ⇒ 通道过关、扩规模 + 开始训")
    W(f"  {'变体':<5}{'ρ50中位':>9}{'gain_vs8':>10}{'σ_bc vs SE/格':>18}{'判据':>8}")
    for row in table:
        W(f"  {row['variant']:<5}{row['rho50_med']:>+9.3f}{row['gain_vs8_mean']:>+10.3f}"
          f"{row['s_b_corr']:>10.2f} vs {row['se']:.2f}{'✅ 通过' if row['pass'] else '❌':>8}")

    # ── 2. 排序 ──
    hr("2 排序（按 ρ / 按外样本增益）")
    by_rho = sorted(table, key=lambda r: -r["rho50_med"])
    by_gain = sorted(table, key=lambda r: -r["gain_vs8_mean"])
    W("  按 ρ50 中位：" + "  >  ".join(f"{r['variant']}({r['rho50_med']:+.3f})" for r in by_rho))
    W("  按 gain_vs8：" + "  >  ".join(f"{r['variant']}({r['gain_vs8_mean']:+.3f})" for r in by_gain))
    best = by_rho[0]
    W(f"  ⇒ ρ 最优 **{best['variant']} = {best['desc']}**（ρ50 中位 {best['rho50_med']:+.3f}、"
      f"gain {best['gain_vs8_mean']:+.3f} HP、σ_bc {best['s_b_corr']:.2f} vs SE {best['se']:.2f}）")
    # 通道族对比（把 3 个视界的 us 通道合起来看）
    fam: dict = {}
    for row in table:
        fam.setdefault(row["chan"], []).append(row)
    W("")
    W("  按**通道族**平均（us = 只看敌方到达；diff = 现基线；half = 折中）：")
    for chan, rs in fam.items():
        W(f"    {chan:<5} n={len(rs)}  ρ50 中位均值 {_mean([r['rho50_med'] for r in rs]):+.3f}  "
          f"gain {_mean([r['gain_vs8_mean'] for r in rs]):+.3f}  "
          f"σ_bc {_mean([r['s_b_corr'] for r in rs]):.2f}")

    # ── 2b. 配对 Δρ（同一个 dp / 同一批流 ⇒ 变体之间是配对的，比"比中位数"灵敏得多）──
    W("")
    W("  2b) **配对 Δρ**：同一 dp 上 `ρ(该变体) − ρ(V1)`（同一批格、同一批流 ⇒ 只差标签通道）")
    W(f"  {'对比':<12}{'Δρ 均值':>9}{'Δρ 中位':>9}{'95% CI(中位的 bootstrap)':>26}"
      f"{'改善 dp 占比':>14}{'判读':>6}")
    brng = np.random.default_rng(0x9E37)
    base_rho = [r["rho_mean"] for r in per_dp_all["V1"]]
    pair: dict = {}
    for row in table:
        name = row["variant"]
        cur = [r["rho_mean"] for r in per_dp_all[name]]
        dd = np.asarray([c - b for c, b in zip(cur, base_rho)
                         if c == c and b == b], np.float64)
        if dd.size < 5:
            continue
        idx = brng.integers(0, dd.size, size=(2000, dd.size))
        meds = np.median(dd[idx], axis=1)
        lo, hi = float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))
        win = float(np.mean(dd > 0))
        pair[name] = dict(d_mean=float(dd.mean()), d_med=float(np.median(dd)),
                          ci=[lo, hi], win=win, n=int(dd.size))
        W(f"{name + ' − V1':<12}{dd.mean():>+9.3f}{np.median(dd):>+9.3f}"
          f"{f'[{lo:+.3f}, {hi:+.3f}]':>26}{win * 100:>13.0f}%"
          f"{'✅' if lo > 0 else ('❌' if hi < 0 else '~'):>6}")
    W("  读法：CI 不含 0 ⇒ 通道差异**真的存在**（配对设计排除了格/流/局的差异）；")
    W("        '~' = 分不出（这条对比的效应小于样本量能分辨的幅度）。")

    # ── 2c. 为什么 diff 通道更差：σ_within 的加性分解 ──
    W("")
    W("  2c) **噪声分解**（H=16，逐 dp 在 (12 格 × 32 流) 上算，再对 dp 取均值）："
      "`diff = us − op` 的流噪声")
    W("      σ_w(diff) = sqrt(σu² + σo² − 2ρ·σu·σo)；ρ 是两路到达在同一 (格,k) 上的相关")
    dec = []
    U16 = _channel_d(Z, "16", 0.0)                       # Δhp_us
    O16 = (Z["op16"].astype(np.float64)
           - Z["hold_op16"].astype(np.float64)[:, None, :])   # Δhp_opp
    for i in range(N):
        c = int(cnt[i])
        u = U16[i, :c]
        o = O16[i, :c]
        su = float(u.std(axis=1, ddof=1).mean())        # 与主表同口径：mean_cell std_k
        so = float(o.std(axis=1, ddof=1).mean())
        rho_uo = (float(np.corrcoef(u.ravel(), o.ravel())[0, 1])
                  if u.std() > 0 and o.std() > 0 else float("nan"))
        dec.append((su, so, rho_uo, float((u - o).std(axis=1, ddof=1).mean())))
    su, so = _mean([d[0] for d in dec]), _mean([d[1] for d in dec])
    rho_uo = _mean([d[2] for d in dec])
    sdiff = _mean([d[3] for d in dec])
    W(f"      σ_w(Δhp_us) = **{su:.3f}**（敌方到达）｜σ_w(Δhp_opp) = **{so:.3f}**（我方到达）｜"
      f"corr(us, op) = **{rho_uo:+.3f}**")
    W(f"      ⇒ 实测 σ_w(diff) = {sdiff:.3f}；把三个量代进公式 = "
      f"{math.sqrt(max(0.0, su * su + so * so - 2 * rho_uo * su * so)):.3f}（一致 ⇒ 分解成立）")
    W(f"      ⇒ 结论：`Δhp_opp` 带进 **{so:.2f} HP** 的近乎独立的流噪声（相关 {rho_uo:+.2f}），"
      f"把 σ_w 从 {su:.2f} 抬到 {sdiff:.2f}（+{(sdiff / su - 1) * 100:.0f}%）")
    W("        ⇒ 同样 K 下 SE 更大 ⇒ ρ 更低。**这就是「换通道」能涨 ρ 的机制**，"
      "到此假设闭环（不是调参凑出来的）。")

    # ── 3. 顺带：到达计数 ──
    hr("3 顺带读数：Δarr_en = −Δhp_us（敌方到达的变化）、Δhp_opp 的符号、绝对到达数")
    W("  `Δarr_en = −Δhp_us` = 建塔**之后敌方到达次数的变化**：**负 = 到达变少 = 塔挡住了敌人**")
    W("  （基地血只由到达 −1 ⇒ 到达次数 = 起点 base hp − 该视界 hp；`建塔臂到达数` vs `HOLD臂到达数` 给原始次数）")
    W("  `Δhp_opp` = 建塔之后**我方**到达次数的变化：负 = 我方到达变多、正 = 我方到达也变少。")
    W(f"{'视界':<6}{'Δarr_en 均值':>12}{'中位':>8}{'p10':>8}{'p90':>8}{'建塔臂到达数':>13}"
      f"{'HOLD臂到达数':>13}{'Δhp_opp 均值':>13}{'Δhp_opp>0 占比':>15}")
    for hz in ("8", "16", "32", "T"):
        if f"us{hz}" not in Z:
            continue
        D_us = _channel_d(Z, hz, 0.0)                        # Δhp_us
        # Δhp_opp：单独的配对差（w=+1 只作用在 op 上）
        op = Z[f"op{hz}"].astype(np.float64)
        hop = Z[f"hold_op{hz}"].astype(np.float64)[:, None, :]
        D_op = op - hop
        vmask = valid[:, :, None].repeat(K, axis=2)
        darr = -D_us[vmask]
        dop = D_op[vmask]
        # 绝对到达数：起点 base hp − 该视界 hp（= 累计到达次数）
        if "hp_start" in Z:
            pl = Z["player"].astype(int)
            start = np.where(pl[:, None] == 0, Z["hp_start"][:, 0:1], Z["hp_start"][:, 1:2])
            arr_cell = start[:, :, None] - Z[f"us{hz}"].astype(np.float64)
            arr_hold = start[:, :, None] - Z[f"hold_us{hz}"].astype(np.float64)[:, None, :]
            a_c = float(arr_cell[valid].mean())
            a_h = float(np.broadcast_to(arr_hold, (N, C, K))[valid].mean())
        else:
            a_c = a_h = float("nan")
        W(f"{hz:<6}{darr.mean():>+12.3f}{np.median(darr):>+8.2f}{_q(darr, 10):>+8.2f}"
          f"{_q(darr, 90):>+8.2f}{a_c:>13.2f}{a_h:>13.2f}{dop.mean():>+13.3f}"
          f"{np.mean(dop > 0) * 100:>14.0f}%")
    W("  读法：`Δarr_en>0` 且 `Δhp_opp` 接近 0（或 >0）⇒ 塔只挡敌人；")
    W("        若 `Δhp_opp` 显著 <0 ⇒ 建塔反而让我方到达变多（可能是金币/塔数的机会成本，或路径也被改）")

    # ── 4. 跨视界增益 ──
    hr("4 跨视界增益：A 半用**变体的标签**选格，B 半用**目标口径**评估")
    T32 = _channel_d(Z, "32", 0.0)          # Δhp_us@32：最接近「塔的机制」的目标
    D32 = _channel_d(Z, "32", 1.0)          # Δ(hp_us−hp_opp)@32：pilot 的评估口径
    W("  为什么还要看这张表：训练用的是**某个变体的排序**，但真正想优化的是更长视界的结果。")
    W("  参照：目标口径**自己**选格时的外样本增益 = 在 K 的选格噪声下 top-1 能拿到的**上限**")
    W("        （选格本身有噪声 ⇒ 这个数 < 真上限；各变体最多只能吃到这么多）")
    ceil: dict = {}
    for tag, T in (("T32", T32), ("D32", D32)):
        rs = [_split_metrics(T[i, :int(cnt[i])], T[i, :int(cnt[i])], int(cnt[i]),
                             is_top[i, :int(cnt[i])], pos[i, :int(cnt[i])],
                             n_rand=n_split, seed=0) for i in range(N)]
        ceil[tag] = _mean([r["gain_rand_mean"] for r in rs])
    W(f"  目标口径自身：T32 = {ceil['T32']:+.3f} HP ｜ D32 = {ceil['D32']:+.3f} HP")
    W("")
    W(f"{'变体':<5}{'标签':<22}{'→T32 均值':>11}{'中位':>8}{'占上限':>8}"
      f"{'→D32 均值':>11}{'中位':>8}{'占上限':>8}")
    cross: dict = {}
    for row in table:
        name = row["variant"]
        D = _channel_d(Z, row["h"], row["w"])
        g = {}
        for tag, T in (("T32", T32), ("D32", D32)):
            rs = [_split_metrics(D[i, :int(cnt[i])], T[i, :int(cnt[i])], int(cnt[i]),
                                 is_top[i, :int(cnt[i])], pos[i, :int(cnt[i])],
                                 n_rand=n_split, seed=0) for i in range(N)]
            g[tag] = (_mean([r["gain_rand_mean"] for r in rs]),
                      _med([r["gain_rand_mean"] for r in rs]))
        cross[name] = g
        W(f"{name:<5}{row['channel']:<22}{g['T32'][0]:>+11.3f}{g['T32'][1]:>+8.3f}"
          f"{g['T32'][0] / ceil['T32'] * 100:>7.0f}%"
          f"{g['D32'][0]:>+11.3f}{g['D32'][1]:>+8.3f}{g['D32'][0] / ceil['D32'] * 100:>7.0f}%")
    W("  读法：`占上限` ≥ ~80% ⇒ 这个标签的**排序**几乎和目标口径一样好（训它就够了）；")
    W("        远低于 100% ⇒ 标签在训一个和目标不一致的排序（H=8 这种短视界最可能）。")
    # 4b) 增益的**物理上限**：σ_between_corr 决定了「最好的格比平均格好多少」
    W("")
    W("  4b) 增益的物理上限：`E_dp[max_cell(格均值) − mean_cell(格均值)]`（用全 K 的格均值当『真值』")
    W("      估计，**in-sample ⇒ 向上有偏**；给的是『就算选格零噪声，top-1 最多能拿多少』的量级）")
    orc_all: dict = {}
    for tag, T in (("T32", T32), ("D32", D32)):
        orc, sbs, sbcs = [], [], []
        for i in range(N):
            c = int(cnt[i])
            mk = T[i, :c].mean(axis=1)
            orc.append(float(mk.max() - mk.mean()))
            s_b = float(mk.std(ddof=1)) if c > 1 else float("nan")
            s_w = float(T[i, :c].std(axis=1, ddof=1).mean())
            sbs.append(s_b)
            sbcs.append(math.sqrt(max(0.0, s_b * s_b - s_w * s_w / K)) if c > 1 else float("nan"))
        orc_all[tag] = orc
        W(f"    {tag}: 上限（in-sample，**向上有偏**）{_mean(orc):+.3f} HP（中位 {_med(orc):+.3f}）；"
          f"σ_between {_mean(sbs):.3f}（含流噪声）→ σ_between_corr **{_mean(sbcs):.3f}**（真信号）")
        W(f"        ⇒ 无偏一点的物理上限 ≈ `E[max{{12}}]·σ_bc ≈ 2.2 × {_mean(sbcs):.3f}` = "
          f"**{2.2 * _mean(sbcs):.3f} HP**")
    W("    ⇒ 判据 `gain≥0.5 HP` 与这个上限的比较就是结论：**超过上限 ⇒ 剂量 1 塔给不出 0.5 HP，")
    W("      不是标签的错**（2 塔的 +1.74 是剂量 2 + top-2 的结果，见 docs/tower_placement_signal_20261115.md）。")

    # ── 5. K 曲线 ──
    hr("5 K 曲线：ρ 随 K 的变化（每个 K：20 次随机流子集 × 对半划分，逐 dp 平均后取中位）")
    W("  读法：到 K 还在明显上升 ⇒ **加 K 有用**（问题只是预算）；已平台 ⇒ 加 K 没用，")
    W("        瓶颈是『格集合 / dp 本身没有位置信号』。")
    W("  外推：若 `σ_between_corr` 与 `SE=σ_w/√K` 的模型成立 ⇒ `ρ(K') = σ_bc²/(σ_bc² + SE(K')²)`")
    W("        （最后一列是 **4×K** 的预测，用于决定要不要花 4× 预算）")
    krng = np.random.default_rng(0x5EED)
    kl = [k for k in (4, 8, 16, 32, 64, 128) if k <= K]
    W(f"{'变体':<5}" + "".join(f"{'K=' + str(k):>9}" for k in kl)
      + f"{'实测K':>9}{'模型→4K':>10}")
    kcur: dict = {}
    for row in table:
        D = _channel_d(Z, row["h"], row["w"])
        per = []
        for Ks in kl:
            h = Ks // 2
            vals = []
            for i in range(N):
                c = int(cnt[i])
                Di = D[i, :c]
                v = [spearman(Di[:, p[:h]].mean(axis=1), Di[:, p[h:]].mean(axis=1))
                     for p in (krng.permutation(K)[:Ks] for _ in range(20))]
                vals.append(_mean(v))
            per.append(_med([x for x in vals if x == x]))
        kcur[row["variant"]] = per
        sbc, se = row["s_b_corr"], row["se"]
        pred4k = sbc * sbc / (sbc * sbc + (se / 2.0) ** 2) if sbc > 0 else 0.0
        row["rho_pred_4k"] = pred4k
        W(f"{row['variant']:<5}" + "".join(f"{x:>+9.3f}" for x in per)
          + f"{row['rho50_med']:>+9.3f}{pred4k:>+10.3f}")

    # ── 6. 与 pilot 的口径复现 ──
    hr("6 口径复现校验：V1 用 **pilot 口径**（H=16 选格 / H=32 评估）必须复现 0.304 / +0.12 / 0.132")
    D16, D32 = _channel_d(Z, "16", 1.0), _channel_d(Z, "32", 1.0)
    rows16: list = []
    for i in range(N):
        c = int(cnt[i])
        rows16.append(_split_metrics(D16[i, :c], D32[i, :c], c, is_top[i, :c], pos[i, :c],
                                      n_rand=n_split, seed=0))
    W(f"  ρ50 中位 {_med([r['rho_mean'] for r in rows16]):+.3f}"
      f"（pilot 0.304）｜ρ 固定划分中位 {_med([r['rho_fixed'] for r in rows16]):+.3f}"
      f"（pilot 0.352）")
    W(f"  gain_vs8 均值 {_mean([r['gain_rand_mean'] for r in rows16]):+.3f} HP"
      f"（pilot +0.24）｜中位 {_med([r['gain_rand_mean'] for r in rows16]):+.3f}（pilot +0.12）")
    W(f"  参考：V1（同视界 16选16评）ρ50 中位 "
      f"{[r for r in table if r['variant'] == 'V1'][0]['rho50_med']:+.3f}、"
      f"gain {[r for r in table if r['variant'] == 'V1'][0]['gain_vs8_mean']:+.3f} HP")
    W("  ⇒ 若前两行与 pilot 对得上 ⇒ 分析代码与 pilot 逐字同口径，下面的 6 变体可直接横比。")

    # ── 7. 结论 ──
    hr("7 自动结论")
    pass_rows = [r for r in table if r["pass"]]
    if pass_rows:
        W(f"  ✅ **有变体过闸门**：{', '.join(r['variant'] for r in pass_rows)}"
          f" ⇒ 建议对该变体扩到 20 局确认（`--games 20 --seeds <10局旧+10局新>`）")
    else:
        best_g = max(table, key=lambda r: r["gain_vs8_mean"])
        W(f"  ❌ **没有变体同时过 ρ≥0.4 与 gain≥0.5**（ρ 最高 {by_rho[0]['variant']} "
          f"{by_rho[0]['rho50_med']:+.3f}；gain 最高 {best_g['variant']} "
          f"{best_g['gain_vs8_mean']:+.3f} HP）")
    all_low = all(r["rho50_med"] <= 0.35 for r in table)
    all_rho = ", ".join(f"{r['variant']}={r['rho50_med']:+.3f}" for r in table)
    W(f"  所有变体 ρ ≤ 0.35 ？ **{'是' if all_low else '否'}**（{all_rho}）")

    rep = "\n".join(L)
    Path(str(out) + ".sweep.txt").write_text(rep + "\n", encoding="utf-8")
    Path(str(out) + ".sweep.json").write_text(json.dumps(dict(
        npz=str(npz_path), n_dp=int(N), C=int(C), K=int(K), n_split=n_split,
        variants=[{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                   for k, v in r.items()} for r in table],
        crosscheck=cc, trunc=trunc, paired=pair,
        cross_horizon={n: {t: list(v) for t, v in g.items()} for n, g in cross.items()},
        ceiling=ceil, oracle_gain_T32=[float(x) for x in orc_all.get("T32", [])],
        k_curve=dict(Ks=kl, **kcur),
        per_dp={name: [dict(dp_id=r["dp_id"], rho_fixed=r["rho_fixed"], rho50=r["rho_mean"],
                            gain_vs8=r["gain_rand_mean"], gain_all=r["gain_mean"],
                            s_w=r["s_w"], s_b=r["s_b"], s_b_corr=r["s_b_corr"],
                            se=r["se"], mean_cell=r["mean_cell"], flat=r["flat"])
                        for r in rows] for name, rows in per_dp_all.items()},
    ), indent=2, ensure_ascii=False), encoding="utf-8")
    print(rep, flush=True)
    return 0


# ══════════════════════════════════════════════════════════════════════════
# 7. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(
        description="位置标签采集器 v5（RNG 重掷 × K + HOLD CRN + 并行 + 通道扫描；--cls 0 建塔 / 17 闪电）")
    ap.add_argument("--mode", choices=["all", "run", "analyze", "verify", "sweep"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--npz", default=None, help="analyze/sweep 时显式指定 npz（默认 <out>.npz）")
    ap.add_argument("--pilot-npz", default=None,
                    help="sweep 对拍用的旧 npz（默认 <out 目录>/pilot10.npz）")
    ap.add_argument("--n-split", type=int, default=50, help="随机 16/16 划分次数")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="posnet（取 top 格 + 方向自检）")
    # ── 类（v5）：0 = 建塔（默认，逐位不变）/ 17 = 闪电 ──
    ap.add_argument("--cls", type=int, default=CLASS_BUILD, choices=[CLASS_BUILD, CLASS_LIGHT],
                    help="采哪一类的落点标签：0=建塔（默认，合法格=高地格；H=16 主标签）、"
                         "17=闪电（合法格=271 个非 VOID 格；瞬时效果 ⇒ H 必须重扫，"
                         "本批实测 H=8 反而最差、16/32 更好）")
    ap.add_argument("--require-castable", action="store_true",
                    help="dp 必须「此刻真的放得出来」（口径 = sparse_ucb.class_legal_mask(..., "
                         "'fireable')[cls]）；**闪电自动开，建塔忽略**")
    # 规模
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seeds", default="", help="逗号分隔的局种子（覆盖 --games 的选择）")
    ap.add_argument("--k", type=int, default=32, help="每格流数（K≥32，§3.2）")
    ap.add_argument("--cells", type=int, default=12, help="每 dp 记录的格数")
    ap.add_argument("--top", type=int, default=4, help="其中 posnet top 的格数")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--st-cache", type=int, default=_ST_CAP,
                    help="每个 worker 的 dp 状态缓存上限（LRU；0/负=不限 ⇒ 会线性吃内存，别用）")
    ap.add_argument("--partial-every", type=int, default=100,
                    help="每处理 N 个 dp 增量写 <out>.partial.npz（0=关）")
    ap.add_argument("--from-round", type=int, default=150)
    ap.add_argument("--to-round", type=int, default=300)
    ap.add_argument("--min-remain", type=int, default=40)
    ap.add_argument("--dp-stride", type=int, default=2, help="「每 2 个决策取 1 个」")
    ap.add_argument("--max-dp-per-game", type=int, default=24)
    ap.add_argument("--record-value", action="store_true",
                    help="顺带记 V(s_H)×20（默认关；§3.3 已裁决标签不用 V）")
    # verify
    ap.add_argument("--verify-dp", default="9000543,155,0", help="verify 用的 (seed,round,player)")
    ap.add_argument("--verify-cells", type=int, default=4)
    ap.add_argument("--verify-k", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "analyze":
        return analyze(args)
    if args.mode == "verify":
        return run_verify(args)
    if args.mode == "sweep":
        return sweep(args)
    run_all(args)
    sweep(args)
    return analyze(args)


if __name__ == "__main__":
    sys.exit(main())
