# -*- coding: utf-8 -*-
"""闪电落点「决策时现算的 Δhp_us@H」（`s1hp`）—— **单一实现**，harness 与部署搜索共用。

来源与证据：`docs/lightning_s1hp_vs_rule_20261117.md`（commit `7870ade`/`e1cb6e7`）
—— 只闪电不建塔的真对局（n=256/组，paired sides）里 `s1hp32` vs 规则 = **75.0%**
[69.4, 79.9]、Δhp **+7.00 ± 0.78**；`s1hp8` vs 规则 = 29.3%（H=8 < 风暴寿命 15 ⇒ 崩）。
接线读数：`docs/light_s1hp_wiring_20261117.md`。

## 一拍打分（`score_cells_s1hp`）

1. **HOLD 基线**：`clone(state)` → 双方 idle 推进 `H` 回合 → 读 `hp_us = bases[player].hp`；
2. **预筛**：先算「半径内敌蚁数」网格（= 规则臂的分数表），取 **top-K**（默认 24），
   排序 `(count 降序, (x,y) 升序)` —— 与 `lb_lightning_common.pick_best_cell` **同序**
   ⇒ **规则 argmax 必在候选里**；
3. **逐候选**：`clone` → `apply_operation_list([op(21,x,y)])` → 双方 idle 推进 `H` 回合 →
   读 `hp_us(cell)`；`Δ = hp_us(cell) − hp_us(HOLD)`；
4. 返回 `{(x,y): Δ}`（**只含**预筛 top-K 里 `can_apply` 通过的格；顺序 = 预筛顺序）。

为什么这么打分是**允许的**（`docs/engine_rng_survey.md:441-443`）：全程只有
`clone / apply_operation_list / advance_round`，**不调用 `set_rng_state` / `consume_rng`**；
HOLD 基线与每个候选都从**同一个 clone 起点**出发 ⇒ **天然 CRN 配对**（同一条 RNG 流），
候选之间的差别只来自"落哪一格"。这是"决策时的打分"，等价于搜索内部打分。
（"clone rollout 不污染主状态 RNG"在 `docs/lightning_s1hp_vs_rule_20261117.md` §2.1 已实测。）

⚠️ 这个分数是**短视且有偏**的估计：只数「H 回合内我方基地少掉的血」，完全忽略 H 回合之后
才到账的收益（比如在敌方半场杀掉、本来也不会在 H 内走到我方基地的蚂蚁）。它不是"真实标签"。

## 谁在用

* `code/test_match/lb_lightning_s1hp.py`（A/B 臂）—— 它的 `choose_cell` 就是本模块的
  `score_cells_s1hp_with_meta` + `pick_best_cell`；**逐位不变**由 `_tmp` 下的
  before/after 对拍保证（见文档 §3）。
* `code/my_ai/az_intent/unified_cand.py`（部署搜索的阶段 1 候选生成，env
  `AZAI_CAND_LIGHT_S1HP=<H>`）—— 只换类 17 的 `_ClassCells.vals`，候选格集合不动。
* `code/my_ai/az_intent/unified_cand.py`（**同一处**，env `AZAI_CAND_BUILD_S1HP=<H>`）——
  建塔（**通道 0** / op **11**）的 `cells[0].vals`。走的是**同一份** `score_cells_s1hp_with_meta`，
  只是传 `make_op=make_build_op` + `prescreen=False`（建塔只有 ~31.5 个合法格，不需要预筛）。
  证据：`docs/build_s1hp_vs_rule_20261117.md`（`bs1hp32` vs 规则 83.6%、Δhp +4.45）；
  接线读数：`docs/build_s1hp_wiring_20261117.md`。
* `code/test_match/lb_build_s1hp.py`（建塔 A/B 臂）—— 只用 `rollout_hp_us(_after)` +
  `candidate_cells`，落子 op 与"要不要多偏移平均"是它自己的两件事。
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np

# 默认 H / top-K（harness 与搜索共用同一口径；env 只是默认值来源）
H_DEFAULT = int(os.environ.get("AZAI_S1HP_H", "32"))
TOPK_DEFAULT = int(os.environ.get("AZAI_S1HP_TOPK", "24"))
_S1HP_CRITIC = {}


def _critic_leaf():
    raw = os.environ.get("AZAI_S1HP_CRITIC_CKPT",
                         "checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt")
    if raw not in _S1HP_CRITIC:
        from my_ai.az_intent.critic_leaf import load_critic_leaf
        from my_ai.az_intent.ppo_v3_collect import default_feat

        _S1HP_CRITIC[raw] = load_critic_leaf(ckpt=raw,
                                             feature_extractor=default_feat(),
                                             batch_size=64)
    return _S1HP_CRITIC[raw]


# ══════════════════════════════════════════════════════════════════════════
# **M51**：s1hp 的**平局键**（`AZAI_S1HP_TIEBREAK`，默认 `x` = 现状逐位不变）
# ══════════════════════════════════════════════════════════════════════════
# 为什么需要它（`docs/verdicts_20261122.md` §7.8、README §5.4）：
#   建塔决策里 **78.3%** 的最高分被 ≥2 个格共享（34.3% 是全部候选格都 0），
#   而现役的破平键是 `(score, −x, −y)` ⇒ **平局时恒取 x 最小**（= 贴着自家基地那一列）。
#   实测 P0 有 39.5% 的建塔落在 x=4、P1 有 65.7% 落在 x=9 ⇒ **位置大半由平局键决定**，
#   不是由 Δhp 决定。两个后果：(a) 位置层退化成"x 最小"；(b) 采出来的落点分布系统性偏后。
#
# 语义（**默认路径一个字节都不变**）：
#   * `x`（默认）⇒ 完全走原来的 `(score, −x, −y)` 破平，连比较表达式都没动
#     （调用点保留原行，只在前面 `if s1hp_tiebreak() == "random"` 分叉）；
#   * `random` ⇒ **分数完全相等**（浮点 `==`，与原来"同分"判等口径一致，不引入 eps 容差）
#     的那一段里**均匀随机**排列（用同一 seed 的 `random.Random` ⇒ 同 seed 对局逐位可复现）。
#     ⚠️ 只打乱**同分内部**，分数降序不变 ⇒ `order[:k]` 仍是"最高分的 k 个格"，
#     只是并列时的**顺序/入选者**随机 —— 单取 argmax 时等价于"从并列者中随机取一个"。
TIEBREAK_ENV = "AZAI_S1HP_TIEBREAK"
TIEBREAKS = ("x", "random")
#: `random` 模式的种子（不设 ⇒ 依次回落到 `AZAI_FLAT_SEED`、53；两者都设时以本变量为准）。
TIEBREAK_SEED_ENV = "AZAI_S1HP_TIEBREAK_SEED"
FLAT_SEED_ENV = "AZAI_FLAT_SEED"
TIE_SEED_DEFAULT = 53

#: **计数（证明随机分支真被走到）**。
#:   `calls`        = `order_cells_s1hp` 的调用次数（= 有几次"要不要排序选格"）；
#:   `random_taken` = 其中**真的在平局里抽过签**的决策数（存在 ≥1 个 `==` 同分段）；
#:   `tie_groups`   = 一共抽了几段（≥ `random_taken`）；
#:   `flips`        = 抽签后**首位真的换了**的决策数（≈ 随机键改掉了多少选点）。
TIE_STATS: dict[str, int] = {"calls": 0, "random_taken": 0, "tie_groups": 0,
                             "flips": 0, "n_items": 0}


def reset_tie_stats() -> None:
    """清零（对局开始/单测用；不改变任何决策）。"""
    for k in TIE_STATS:
        TIE_STATS[k] = 0


def tie_stats() -> dict:
    """TIE_STATS 的**副本**（收尾报告用，防止调用方改到内部状态）。"""
    return dict(TIE_STATS)


def tie_stats_text() -> str:
    return " ".join(f"{k}={v}" for k, v in TIE_STATS.items())


def s1hp_tiebreak() -> str:
    """`AZAI_S1HP_TIEBREAK`：`x`（默认 = 现状，同分取 x 最小）| `random`（同分随机）。"""
    raw = os.environ.get(TIEBREAK_ENV, "x").strip().lower() or "x"
    if raw not in TIEBREAKS:
        raise ValueError(f"{TIEBREAK_ENV} 只能是 {'/'.join(TIEBREAKS)}，收到 {raw!r}")
    return raw


def tie_seed_base() -> int:
    """`random` 模式的种子基：`AZAI_S1HP_TIEBREAK_SEED` ⇒ `AZAI_FLAT_SEED` ⇒ 53。"""
    for env in (TIEBREAK_SEED_ENV, FLAT_SEED_ENV):
        raw = os.environ.get(env, "").strip()
        if raw:
            try:
                return int(raw, 0)
            except ValueError as exc:
                raise ValueError(f"{env}: 无法解析整数 {raw!r}") from exc
    return TIE_SEED_DEFAULT


def tie_rng(state=None, player: int = -1, cls: int = -1) -> random.Random:
    """**可复现**的随机源（纯函数）：`random.Random(H(种子基, 玩家, 类, 回合, 局面指纹))`。

    为什么不是全局流/计数器：那会让随机结果依赖**调用次数与顺序** ⇒ 同 seed 对局不可复现
    （`pos_menu_ppo` 的菜单是**按局面指纹缓存**的，调用次数本来就不固定）。
    这里每一决策独立派生 ⇒ 同 seed 的一局只要轨迹一致就给出同一条随机流。
    `state is None`（单测/纯函数用法）⇒ 只用 `(种子基, player, cls)`。
    """
    player, cls = int(player), int(cls)
    parts = [f"seed={tie_seed_base()}", f"player={player}", f"cls={cls}"]
    if state is not None:
        try:
            hp = (int(state.bases[0].hp), int(state.bases[1].hp))
        except Exception:                                        # noqa: BLE001
            hp = (-1, -1)
        try:
            towers = tuple(sorted((int(t.x), int(t.y)) for t in state.towers_of(player)))
        except Exception:                                        # noqa: BLE001
            towers = ()
        parts += [f"round={int(getattr(state, 'round_index', -1))}",
                  f"coins={[int(c) for c in np.asarray(state.coins)]}",
                  f"hp={hp}", f"towers={towers}"]
    h = int.from_bytes(hashlib.sha256("|".join(parts).encode("utf-8")).digest()[:8], "big")
    return random.Random(h)


def order_cells_s1hp(scores, state=None, player: int = -1, cls: int = -1):
    """`{(x, y): Δhp}` → **有序** `[((x, y), Δhp), ...]`（分数降序），平局由 `s1hp_tiebreak()` 决定。

    * `x`（默认）⇒ 与改前的 `sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))`
      **逐位相同**（这里是同一个表达式；调用点也保留了原来那一行）；
    * `random` ⇒ 上述序列里**分数完全相等**的连续段用 `tie_rng()` 均匀打乱（`==` 判等，
      不引入 eps）；分数降序不变。

    ⚠️ 这一段是**唯一**打乱逻辑（`pos_menu_ppo.positions` 与 `ppo_v3_pos._pos_build/_pos_lightning`
    都调它），避免三处各写一套随机。
    """
    items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    TIE_STATS["calls"] += 1
    TIE_STATS["n_items"] += len(items)
    if len(items) < 2 or s1hp_tiebreak() != "random":
        return items
    rng = tie_rng(state, player, cls)
    out: list = []
    i, n = 0, len(items)
    touched = False
    while i < n:
        j = i + 1
        while j < n and items[j][1] == items[i][1]:      # 同一分数段（== 判等，无容差）
            j += 1
        run = items[i:j]
        if len(run) > 1:
            TIE_STATS["tie_groups"] += 1
            touched = True
            rng.shuffle(run)
            if run[0][0] != items[i][0]:                 # 首位换了（= 平局键真的改了选点）
                TIE_STATS["flips"] += 1
        out.extend(run)
        i = j
    if touched:
        TIE_STATS["random_taken"] += 1
    return out


# ══════════════════════════════════════════════════════════════════════════
# **E26**：逐决策"平局明细"记录（`AZAI_S1HP_TIE_REC=1`；默认关 ⇒ 一个字节都不变）
# ══════════════════════════════════════════════════════════════════════════
# 为什么需要（`docs/pos_tiebreak_random_20261126.md`）：要证明"随机破平真的改变了**采集**分布"，
# 光看落点 x 的直方图不够 —— 还得知道"这一步的最高分到底被几格共享、随机后选中的是并列里的第几格"。
# 这两件事只有打分函数**当下**才知道（`_pos_build`/`_pos_lightning` 拿得到 `scores`），
# 所以记录点放在那里；这里只提供**极其便宜**的累加器，不参与任何决策。
REC_ENV = "AZAI_S1HP_TIE_REC"
REC_DIR_ENV = "AZAI_S1HP_TIE_REC_DIR"       # 非空 ⇒ 采集 worker 每局往该目录追加 jsonl
TIE_REC: list[dict] = []


def tie_rec_enabled() -> bool:
    """`AZAI_S1HP_TIE_REC=1` 才记录（默认关 ⇒ `record_choice` 立刻返回，零开销）。"""
    return os.environ.get(REC_ENV, "").strip().lower() not in ("", "0", "off", "false", "no")


def reset_tie_rec() -> None:
    del TIE_REC[:]


def drain_tie_rec() -> list[dict]:
    """取走并清空（worker 每局调用一次 ⇒ 不随局数涨内存）。"""
    out = list(TIE_REC)
    del TIE_REC[:]
    return out


def record_choice(scores, chosen, player: int, cls: int) -> None:
    """记一次"从 s1hp 分数表里选了一格"：并列规模 + 选中者在并列里的**名次**。

    `rank` = 在"分数完全相同"的格集合（按 `(x, y)` 升序 = 旧平局键 `−x,−y` 的**优先序**）里的下标。
    ⇒ `x` 臂恒为 0（永远取并列里 x 最小的那个），`random` 臂应当均匀铺开在 `0..n_tied−1`。
    """
    if not tie_rec_enabled() or not scores:
        return
    try:
        x, y = int(chosen[0]), int(chosen[1])
        mx = max(scores.values())
        tied = sorted(cell for cell, v in scores.items() if v == mx)
        rank = tied.index((x, y)) if (x, y) in tied else -1
        TIE_REC.append({"cls": int(cls), "player": int(player), "x": x, "y": y,
                        "n_cand": len(scores), "n_tied": len(tied), "rank": int(rank),
                        "top": float(mx), "s1hp_tiebreak": s1hp_tiebreak()})
    except Exception:                                            # noqa: BLE001 —— 记录绝不影响决策
        return


# ══════════════════════════════════════════════════════════════════════════
# 引擎口径（查表，不硬编码）
# ══════════════════════════════════════════════════════════════════════════
def lightning_radius() -> int:
    """闪电半径 = 引擎的 `SUPER_WEAPON_STATS[LIGHTNING_STORM].attack_range`（不硬编码 3）。"""
    from SDK.utils.constants import SUPER_WEAPON_STATS, SuperWeaponType
    return int(SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].attack_range)


def make_lightning_op(x: int, y: int):
    """`Operation(USE_LIGHTNING_STORM=21, x, y)`（与 `lb_lightning_common.make_lightning_op` 同）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType.USE_LIGHTNING_STORM, int(x), int(y))


def make_build_op(x: int, y: int):
    """`Operation(BUILD_TOWER=11, x, y)`（建塔版打分用的落子 op，**不是**闪电的 21）。

    ⚠️ `BUILD_TOWER` 是 **op 类型号 11**；位置网里的**建塔类是通道 0**（`CLASS_BUILD`）——
    两者别混（这是已经出过一次事故的坑，见 `docs/build_s1hp_vs_rule_20261117.md` §1.1）。
    与 `lb_build_common.make_build_op` 同一个表达式（那边是 harness 的共享内核）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType.BUILD_TOWER, int(x), int(y))


# ══════════════════════════════════════════════════════════════════════════
# ① 半径内敌蚁数网格（规则臂的分数表；向量化，逐格 ≡ 引擎判据）
# ══════════════════════════════════════════════════════════════════════════
def enemy_count_grid(state, player: int) -> np.ndarray:
    """(MAP_SIZE, MAP_SIZE) float64：每格半径内的**敌方**蚂蚁数。

    与标量口径（`hex_distance(cell, ant) <= attack_range`，`lb_lightning_common.enemy_ants_in_range`
    / 规则臂的 `scores`）**逐格相同**：整数运算、无浮点误差。
    `lb_lightning_s1hp.verify_enemy_grid()` 在真对局的每个决策点上正面断言。

    为什么不用循环：271 格 × 每方 30-100 只蚂蚁的 Python 双重循环是 ~10-20 ms，
    和整个 rollout 一个量级；向量化后 < 1 ms，让"耗时读数"能被 rollout 主导。
    """
    from SDK.utils.constants import MAP_SIZE

    R = lightning_radius()
    enemy = [(int(a.x), int(a.y)) for a in state.ants
             if a.player != int(player) and a.is_alive()]
    grid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float64)
    if not enemy:
        return grid
    ax = np.asarray([p[0] for p in enemy], dtype=np.int64)
    ay = np.asarray([p[1] for p in enemy], dtype=np.int64)
    X = np.arange(MAP_SIZE, dtype=np.int64)[:, None, None]       # (19,1,1)
    Y = np.arange(MAP_SIZE, dtype=np.int64)[None, :, None]       # (1,19,1)
    DX = np.abs(X - ax[None, None, :])
    DY = np.abs(Y - ay[None, None, :])
    half = DY // 2
    # 官方 `hex_distance`：dy 为奇数时按 x0 在左/右分别减 (y0%2) / (1-y0%2)，
    # dy 为偶数时统一减 dy//2。这里逐字照搬（x0,y0 = 格子；x1,y1 = 蚂蚁）。
    base_dx = np.maximum(0, DX - half)
    dx_east = np.maximum(0, DX - half - (Y % 2))          # x0 > x1 分支
    dx_west = np.maximum(0, DX - half - (1 - (Y % 2)))    # x0 <= x1 分支
    dx = np.where((DY % 2) == 1,
                  np.where(X > ax[None, None, :], dx_east, dx_west),
                  base_dx)
    dist = dx + DY
    return (dist <= R).sum(axis=2).astype(np.float64)


# ══════════════════════════════════════════════════════════════════════════
# ② 单流 rollout：clone → 双方 idle 推进 H 回合 → 读我方基地 hp
# ══════════════════════════════════════════════════════════════════════════
def rollout_hp_us_after(st, player: int, horizon: int, ops=()) -> int:
    """`clone → 落 `ops` → 双方 HOLD 推进 `horizon` 回合 → 读我方基地 hp`。

    **与 `rollout_hp_us` 是同一份实现**：后者 = 本函数取 `ops=()`（`docs/plan_build_s1hp_20261117.md` §4）。
    建塔落点实验（`code/test_match/lb_build_s1hp.py`）要"落一个 op 再 rollout"，就直接复用这一份，
    不再写第二份 clone/advance 循环。`rollout_hp_us` 的逐位不变由 `lb_build_s1hp.py --verify` 断言。

    推进 `horizon` 次 `advance_round()` = 结算 `horizon` 个完整回合（落子在第一次结算**之前**，
    即"本回合这步生效"）。中途终局就停（`hp` 已经定住）。**只 clone，绝不改 `st`**。
    """
    s = st.clone()
    if ops:
        s.apply_operation_list(int(player), list(ops))
    for _ in range(int(horizon)):
        if s.terminal:
            break
        s.advance_round()
    return int(s.bases[int(player)].hp)


def rollout_hp_us(st, player: int, horizon: int) -> int:
    """从 `st`（本回合**还没结算**的决策点）起，双方都 HOLD，推进 `horizon` 回合，
    返回我方基地 hp。

    = `rollout_hp_us_after(st, player, horizon, ())`（同一份 clone/advance 循环，不重复实现）。
    """
    return rollout_hp_us_after(st, player, horizon, ())


# ══════════════════════════════════════════════════════════════════════════
# ③ 打分本体（预筛 + 逐候选 CRN 配对 rollout）
# ══════════════════════════════════════════════════════════════════════════
def score_cells_s1hp_with_meta(state, player: int, cells, horizon: int = H_DEFAULT,
                               topk: int = TOPK_DEFAULT, make_op=None,
                               prescreen: bool = True):
    """逐格 Δhp 打分（带体检读数）。

    * `cells`：(MAP_SIZE, MAP_SIZE) bool 的**合法格掩码**（闪电位置掩码 / 建塔位置掩码）；
    * `horizon`：H 回合（双方 idle）；
    * `topk`：预筛候选数（`<=0` ⇒ 不预筛，全部合法格都算）；
    * `make_op`：**落子 op 的构造函数** `(x, y) -> Operation`。默认 `None` = `make_lightning_op`
      （闪电 = op 21，**默认行为逐位不变**）；建塔传 `make_build_op`（op 11）。
      别把「op 类型号」和「位置网类通道号」混了（建塔：op **11** / 通道 **0**）。
    * `prescreen`：要不要先按「半径内敌蚁数」预筛 top-K。默认 `True`（闪电口径，**行为不变**）；
      建塔只有 ~31.5 个合法格 + 规则臂是战略序（与敌蚁数无关）⇒ 传 `False` 直接
      **全部合法格都算、候选顺序 = `(x,y)` 字典序**（还省掉一次 `enemy_count_grid`）。
      ⚠️ `prescreen=False` 时 `meta["prescreen"]` = 全部合法格，
      `meta["prescreen"][0] == pick_best_cell(...)` 那条恒等式**不再成立**（只对预筛口径成立）。

    返回 `(scores, meta)`：

    * `scores`：`{(x, y): float(Δhp_us)}`，**只含**候选里在 clone 上 `can_apply`
      通过的格，**插入顺序 = 候选顺序**；空 dict ⇒ 一格都没打上分；
    * `meta`：`dict(h=, topk=, n_legal=, n_prescreen=, n_scored=, apply_fail=,
      hold_hp=, deltas=[...], prescreen=[(x,y),...], cells_empty=, t_pre_ms=, t_roll_ms=)`
      —— 给 harness 的每局统计与探针用（`t_pre_ms` = 预筛 `grid+lexsort` 的墙钟，
      `t_roll_ms` = HOLD 基线 + 逐候选 clone/rollout 的墙钟；两者都**不参与**选格）。

    `meta["prescreen"][0]` == `lb_lightning_common.pick_best_cell(grid, cells)`
    （= 规则臂的 choose_cell）：两者是**同一个表达式** `np.lexsort((ys, xs, -vals))[0]`
    —— 主键 `-count`、次 `x`、再 `y` ⇒ 规则 argmax 恒在候选里、且就是预筛第 0 名。
    （仅 `prescreen=True` 的口径；建塔用 `prescreen=False`。）

    ⚠️ 主状态一个字节都不动：只有 `state.clone()` 的副本被 `apply/advance`。
    """
    import time as _time

    player = int(player)
    horizon = int(horizon)
    topk = int(topk)
    _make_op = make_lightning_op if make_op is None else make_op
    mask = np.asarray(cells, dtype=bool)
    xs, ys = np.nonzero(mask)
    meta = dict(h=horizon, topk=topk, n_legal=int(xs.size), n_prescreen=0, n_scored=0,
                apply_fail=0, hold_hp=0, deltas=[], prescreen=[],
                cells_empty=bool(xs.size == 0), t_pre_ms=0.0, t_roll_ms=0.0,
                prescreen_on=bool(prescreen))
    if xs.size == 0:
        return {}, meta

    t_pre0 = _time.perf_counter()

    if not prescreen:
        # ── 不预筛（建塔口径）：候选 = **全部合法格**，顺序 = `np.nonzero` 的 (x,y) 字典序
        idx = np.arange(xs.size, dtype=np.int64)
        meta["n_prescreen"] = int(idx.size)
        meta["prescreen"] = [(int(xs[i]), int(ys[i])) for i in idx]
    else:
        # ── 预筛：规则分数（半径内敌蚁数）top-K，排序与 `pick_best_cell` 同序
        #   （主键 -count，次 x，再 y ⇒ `np.lexsort` 的最后一个 key 是主键）
        grid = enemy_count_grid(state, player)
        vals = grid[xs, ys]
        order = np.lexsort((ys, xs, -vals))
        k = order.size if topk <= 0 else min(topk, order.size)
        idx = order[:k]
        meta["n_prescreen"] = int(idx.size)
        meta["prescreen"] = [(int(xs[i]), int(ys[i])) for i in idx]
    meta["t_pre_ms"] = (_time.perf_counter() - t_pre0) * 1000.0

    leaf_source = os.environ.get("AZAI_S1HP_LEAF_SOURCE", "hp").strip().lower()
    if leaf_source not in ("hp", "critic"):
        raise ValueError(f"AZAI_S1HP_LEAF_SOURCE must be hp or critic: {leaf_source}")
    if leaf_source == "critic":
        from my_ai.az_intent.critic_leaf import hp_diff

        t_roll0 = _time.perf_counter()

        def advance(leaf):
            for _ in range(horizon):
                if leaf.terminal:
                    break
                leaf.advance_round()
            return leaf

        hold_leaf = advance(state.clone())
        meta["hold_hp"] = int(hold_leaf.bases[player].hp)
        leaves = [hold_leaf]
        coords = []
        for i in idx:
            x, y = int(xs[i]), int(ys[i])
            base = state.clone()
            op = _make_op(x, y)
            if not base.can_apply_operation(player, op, []):
                meta["apply_fail"] += 1
                continue
            base.apply_operation_list(player, [op])
            leaves.append(advance(base.clone()))
            coords.append((x, y))
        if coords:
            values = _critic_leaf().values(leaves, player,
                                            root_round=int(state.round_index),
                                            hp_now=hp_diff(state, player))
            scores = {xy: float(v - values[0]) for xy, v in zip(coords, values[1:])}
            meta["deltas"] = list(scores.values())
            meta["n_scored"] = len(scores)
        else:
            scores = {}
        meta["t_roll_ms"] = (_time.perf_counter() - t_roll0) * 1000.0
        return scores, meta

    # ── HOLD 基线（CRN 起点；从**同一个** state clone ⇒ 与每个候选同一条 RNG 流）
    t_roll0 = _time.perf_counter()
    hold = rollout_hp_us(state, player, horizon)
    meta["hold_hp"] = int(hold)

    scores: dict = {}
    for i in idx:
        x, y = int(xs[i]), int(ys[i])
        s2 = state.clone()
        op = _make_op(x, y)
        if not s2.can_apply_operation(player, op, []):
            meta["apply_fail"] = int(meta["apply_fail"]) + 1
            continue
        s2.apply_operation_list(player, [op])
        scores[(x, y)] = float(rollout_hp_us(s2, player, horizon) - hold)
        meta["deltas"].append(scores[(x, y)])
    meta["n_scored"] = int(len(scores))
    meta["t_roll_ms"] = (_time.perf_counter() - t_roll0) * 1000.0
    return scores, meta


def score_cells_s1hp(state, player: int, cells, horizon: int = H_DEFAULT,
                     topk: int = TOPK_DEFAULT, make_op=None,
                     prescreen: bool = True) -> dict:
    """纯函数版：`{(x, y): Δhp_us}`（只含候选里 `can_apply` 通过的格）。

    单一实现 = `score_cells_s1hp_with_meta`（这里只是丢掉 meta）；部署搜索用这个，
    harness 用带 meta 的那个（它要每局的 Δ 分布/tie/apply_fail 统计）。
    `make_op` / `prescreen` 原样透传（建塔：`make_op=make_build_op, prescreen=False`）。
    """
    return score_cells_s1hp_with_meta(state, player, cells, horizon=horizon, topk=topk,
                                      make_op=make_op, prescreen=prescreen)[0]


def argmax_cell(xs, ys, vals):
    """在 `(xs, ys, vals)` 里取最大值格；**并列按 (x,y) 字典序**（`xs/ys` 本来就是该序）。

    口径 ≡ `lb_lightning_common.pick_best_cell`：`np.nonzero` 出的是 (x,y) 字典序，
    `np.argmax` 取第一个极大 ⇒ 并列时取 (x,y) 最小的那个。
    """
    i = int(np.argmax(np.asarray(vals, dtype=np.float64)))
    return (int(xs[i]), int(ys[i]))
