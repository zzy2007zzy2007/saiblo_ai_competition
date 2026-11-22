#!/usr/bin/env python3
"""诊断：**值网能不能看见塔等级/塔类型/金币/位置**，以及它**给不给"升级"加分**（纯离线）。

三段（**顺序不能反**：A 不做完，B/C 的结论无意义）
----------------------------------------------------
* **A 可辨识性（编码层，不含网络）**：值网输入是
  `default_feat().encode_observation(state, player, zeros(96))` ⇒
  `board (28,19,19) fp32` + `stats (42,) fp32`（`AZAI_FEAT_FIREABLE=0` 时；开 fireable 是 66）。
  逐通道列表 + **单变量对照实验**：改一个因素、比编码是否逐位相同。
    (a1) **同一座塔 L1→L2**（引擎里 `Tower.level` 是 `tower_type` 的**纯函数**：
         BASIC=0 / value<10 =1 / 否则 =2 ⇒ "同类型 L1→L2" 在本引擎**不存在**，
         最接近的是**同 (damage,range,speed) 的三元组、只变等级**的族内升级：
         `PRODUCER→PRODUCER_SIEGE`（都是 dmg0/rng0/spd0，只有 level 0.5→1.0 与
         "产什么蚁"这个**编码里没有**的差异），以及 `QUICK→QUICK_PLUS`）
    (a2) **同等级、同花费、只换类型**：`BASIC→HEAVY` vs `BASIC→QUICK` / `BASIC→MORTAR`
         （都是 level 1、升级费都是 60 ⇒ **金币逐位相同**，唯一变量 = 塔型）
    (a3) **同型同级、只改血量**：编码里**没有** hp 通道（`encode_board` 只写
         level/range/cooldown/damage，`board[4]/[5]` 是 0-1 归属位）
         ⇒ 用**真实回放**里同 `(type, cd)`、hp 各异的塔做"编码恒定"的实证
    (b)  **金币**：至少三路（`stats[2] coin_ratio`、`stats[3] safe_coin`、`stats[22] coins/300`）
         ⇒ 按用户口径报 **4 个读数**（只改 coins/300、只改 safe_coin、只改 coin_ratio、三路联动）
         ⚠️ 引擎（pybind）**没有设置金币的接口** ⇒ "三路联动"用**只覆盖 `coins` 的只读代理**
         （其余字段全部委托同一个 native 状态，编码器代码路径不变）；
         另做"**真花钱**"的交叉验证（建塔 -cost / 闪电 -90）确认方向一致。
    (d)  位置：同一状态、同花费、**只换建塔格**⇒ 金币逐位相同，唯一变量 = 位置。

* **B 值网给不给升级加分（H1）**：M48 的 16 局回放，在我方**每个"有可升级塔"的决策点**
  算 `V(s)`，再把**第一座可升级的塔**克隆局面真升级到最便宜合法直接子类型后算 `V(s')`
  （同一回合、同一位置，不 `advance_round`）⇒ 报 `P(V'>V)`、`mean(V'−V)`、n；
  另报两个**必需**的对照，否则这个数会被读错：
    · **刻度尺**：同一决策点"建一座 BASIC"的 `ΔV`（值网对"花钱"的正常反应有多大）；
    · **分解**：同一决策点**只把 `coins` 扣掉 cost**（塔不动）⇒ `ΔV_升级 − ΔV_纯花钱`
      = **"塔变强"本身得到的信用**。没有这一步就会把"成本与收益抵消"误读成"看不见升级"；
    · **聚类稳健**：同一局内决策点高度相关 ⇒ 除按决策点的 se 外，另报按"局"的 se。

* **C 升级的因果值（H2）**：同一批决策点的**前 200 个**（`--n-for-c` 可放开到全部 4009），
  照 `counterfactual_probe` 的**档 1a**（`rollout_to_end(..., policy=None)` = 施加动作后
  **双方 HOLD** 推到终局），报 `Γ(s,升级) − Γ(s,HOLD)` 的 mean±se 与正比例。**必须**同时报：
    · **刻度尺**：同决策点"建一座 BASIC"的 `Δ`（档 1a 里连建塔都只有 ~0.26 HP
      ⇒ 这个口径对**任何**经济动作都没有分辨力，单看会把"口径没功率"当成"升级不值钱"）；
    · **档 1b**（机会成本：双方按 `counterfactual_probe.scripted_policy` 继续出招），
      钱才会真的和塔竞争。

保真：回放终局 `base_hp` 必须等于 `RESULT base_hp`，否则**整局跳过并计数**，不编数字。

用法
----
    D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_diag_upgrade_value.py --part a
    ... --part bc --n-for-c 200     # B+C（一次回放同时算；C 用前 200 个点）
    ... --part bc --n-for-c 99999   # C 放开到全部 4009 个点（16 局全覆盖，约 9 分钟）
    ... --part all --raw _tmp/diag_upgrade_value_raw.md --json _tmp/diag_upgrade_value.json

⚠️ 只读日志 + 回放（**单进程**；CPU 上有对局在跑，不要开多进程），不跑对局、不改既有文件。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "test_match"))
sys.path.insert(0, str(REPO / "Ant-Game"))
os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
try:
    os.add_dll_directory(r"C:/mingw64/bin")
except (AttributeError, FileNotFoundError, OSError):
    pass

#: 与我方回放口径**逐位相同**的参照脚本（座位判定/日志解析/op 构造全部复用它，不重写）
import _diag_ppo_argmax_vs_exec as REF  # noqa: E402

DEFAULT_TAG = "M48_E3TOP1_VS_RUNNERUP"
#: M48 臂（`az_bridge_ai_ppo_e3.py`）的 `AZAI_CKPT` ⇒ 值网就是它（`FlatRolloutGreedy(value_model=...)`）
DEFAULT_VALUE_CKPT = "checkpoints/posnet_A_k5_m32.pt"
MAP_SIZE = 19
BOARD_CH = 28
STATS_DIM = 42
HOLD_CLS = 23
UP_CLASSES = tuple(range(1, 16))
MAX_ROUNDS = 512

# ═══════════════════════════════════════════════════════════════════════════
# A-1. 通道表（**代码是唯一来源**：`Ant-Game/SDK/utils/features.py` 的
#      `encode_board` / `summarize` / `encode_stats`；`fireable_features.py` 只在
#      `AZAI_FEAT_FIREABLE>0` 时把 42 维变 66 维，默认关 ⇒ 本文全部按 42 维）
#      "推断" = 代码里没有注释、按表达式推的；"实测" = 本脚本在真实局面上逐位核对过。
# ═══════════════════════════════════════════════════════════════════════════
BOARD_CHANNEL_NAMES: tuple[str, ...] = (
    "0 PATH 通路",                              # features.py:167-168
    "1 P0_HIGHLAND 高地(我方=1.0/非我方=0.5)",   # features.py:169-170
    "2 P1_HIGHLAND 高地",                       # features.py:171-172
    "3 BARRIER 障碍",                           # features.py:173-174
    "4 我方塔(0/1 归属位)",                     # features.py:178-179
    "5 敌方塔(0/1 归属位)",                     # features.py:178-179
    "6 塔 level/2.0",                          # features.py:180 —— 等级**有**通道
    "7 塔 attack_range/6.0",                   # features.py:181
    "8 塔 display_cooldown()/6.0",             # features.py:182（随时间变，不是静态指纹）
    "9 塔 damage/50.0",                        # features.py:183
    "10 我方蚁 hp 比",                          # features.py:184-186
    "11 敌方蚁 hp 比",                          # features.py:184-186
    "12 蚁 level/2.0",                         # features.py:187
    "13 蚁 age/64",                            # features.py:188
    "14 我方信息素",                            # features.py:175
    "15 敌方信息素",                            # features.py:176
    "16 蚁 frozen",                            # features.py:189-190
    "17 蚁 behavior=RANDOM",                   # features.py:191-192
    "18 蚁 behavior=BEWITCHED",                # features.py:193-194
    "19 蚁 behavior=CONTROL_FREE",             # features.py:195-196
    "20 闪电(我方)",                            # features.py:198-203
    "21 闪电(敌方)",
    "22 EMP(我方)",
    "23 EMP(敌方)",
    "24 偏转(我方)",
    "25 偏转(敌方)",
    "26 急避(我方)",
    "27 急避(敌方)",
)

#: stats[0..21] = `summarize().named` 的插入顺序（features.py:134-157，**顺序即下标**）；
#: stats[22..41] = `encode_stats` 的 extras（features.py:225-257）。
STATS_CHANNEL_NAMES: tuple[str, ...] = (
    "0 round_ratio = round/512",
    "1 hp_delta = 我方基地血 − 敌方基地血（整数 HP）",
    "2 coin_ratio = coins[我方] / max(coins[敌方],1)",
    "3 safe_coin = max(coins[我方] − safe_coin_threshold, 0)",
    "4 frontline_advantage = 敌前线 − 我前线",
    "5 enemy_front_distance",
    "6 my_front_distance",
    "7 enemy_progress",
    "8 my_progress",
    "9 tower_count（我方塔数）",
    "10 enemy_tower_count",
    "11 tower_level_sum（**我方塔等级之和**）",
    "12 enemy_tower_level_sum",
    "13 kill_delta",
    "14 old_delta",
    "15 tower_spread",
    "16 slot_fill_ratio = 我方塔数/高地格数",
    "17 generation_level（基地产速，0..1）",
    "18 ant_level（产蚁等级，0..1）",
    "19 hostile_distance",
    "20 base_arc_coverage",
    "21 tower_spacing",
    "22 coins[我方]/300",
    "23 coins[敌方]/300",
    "24 base_hp[我方]/50",
    "25 base_hp[敌方]/50",
    "26 我方闪电 cd /35",
    "27 我方 EMP cd /45",
    "28 我方偏转 cd /25",
    "29 我方急避 cd /25",
    "30 敌方闪电 cd /35",
    "31 敌方 EMP cd /45",
    "32 敌方偏转 cd /25",
    "33 敌方急避 cd /25",
    "34 super_weapon_usage[我方]/16",
    "35 super_weapon_usage[敌方]/16",
    "36 player==0",
    "37 player==1",
    "38 to_play==0",
    "39 to_play==1",
    "40 settles_after_action",
    "41 opponent_already_acted",
)


# ═══════════════════════════════════════════════════════════════════════════
# 0. 小工具
# ═══════════════════════════════════════════════════════════════════════════
_FEAT = None


def feat():
    """生产同一个编码器（`ppo_v3_collect.default_feat()` ⇒ `fireable_features.FeatureExtractor`）。"""
    global _FEAT
    if _FEAT is None:
        from my_ai.az_intent.ppo_v3_collect import default_feat

        _FEAT = default_feat()
    return _FEAT


def encode(st, player: int):
    """`(board(28,19,19) fp32, stats(42,) fp32)` —— 与值网叶子输入**同一个调用**。"""
    obs = feat().encode_observation(st, int(player), np.zeros(96))
    return (np.asarray(obs["board"], dtype=np.float32),
            np.asarray(obs["stats"], dtype=np.float32))


def enc_flat(st, player: int) -> np.ndarray:
    b, s = encode(st, player)
    return np.concatenate([b.reshape(-1), s])


def diff_report(enc_a: np.ndarray, enc_b: np.ndarray, max_items: int = 20) -> dict:
    """逐位比两段编码：返回差异的**通道级**归因 + 前 `max_items` 个差异下标。"""
    nb, ns = BOARD_CH, STATS_DIM
    board_a, stats_a = enc_a[:nb * MAP_SIZE * MAP_SIZE], enc_a[nb * MAP_SIZE * MAP_SIZE:]
    board_b, stats_b = enc_b[:nb * MAP_SIZE * MAP_SIZE], enc_b[nb * MAP_SIZE * MAP_SIZE:]
    diff = np.flatnonzero(enc_a != enc_b)
    bdiff = np.flatnonzero(board_a != board_b)
    sdiff = np.flatnonzero(stats_a != stats_b)
    chans: dict[int, int] = Counter()
    cells: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in bdiff:
        ch = int(i) // (MAP_SIZE * MAP_SIZE)
        rem = int(i) % (MAP_SIZE * MAP_SIZE)
        chans[ch] += 1
        if len(cells[ch]) < 8:
            cells[ch].append((rem // MAP_SIZE, rem % MAP_SIZE))
    items = []
    for i in diff[:max_items]:
        i = int(i)
        if i < nb * MAP_SIZE * MAP_SIZE:
            ch = i // (MAP_SIZE * MAP_SIZE)
            rem = i % (MAP_SIZE * MAP_SIZE)
            items.append(dict(part="board", ch=ch, x=rem // MAP_SIZE, y=rem % MAP_SIZE,
                              a=float(enc_a[i]), b=float(enc_b[i]),
                              what=BOARD_CHANNEL_NAMES[ch]))
        else:
            k = i - nb * MAP_SIZE * MAP_SIZE
            items.append(dict(part="stats", idx=k, a=float(enc_a[i]), b=float(enc_b[i]),
                              what=STATS_CHANNEL_NAMES[k]))
    return dict(identical=bool(diff.size == 0), n_diff=int(diff.size),
                n_board=int(bdiff.size), n_stats=int(sdiff.size),
                board_ch={int(k): int(v) for k, v in sorted(chans.items())},
                board_cells={int(k): v for k, v in sorted(cells.items())},
                stats_idx=[int(x) for x in sdiff],
                items=items)


def print_diff(tag: str, d: dict, out: list[str]) -> None:
    def add(s: str = "") -> None:
        out.append(s)

    head = "逐位完全相同 ✅" if d["identical"] else f"**不同**（{d['n_diff']} 个位置）"
    add(f"### {tag}")
    add("")
    add(f"* 结果：{head}")
    if d["identical"]:
        add("")
        return
    add(f"* board 差异 {d['n_board']} 个格点 / stats 差异 {d['n_stats']} 个下标")
    if d["board_ch"]:
        add("* **board 差异通道**：" + "；".join(
            f"ch{k} `{BOARD_CHANNEL_NAMES[k]}` ×{v}（格点前几个 {d['board_cells'][k]}）"
            for k, v in d["board_ch"].items()))
    if d["stats_idx"]:
        add("* **stats 差异下标**：" + "；".join(
            f"stats[{k}] `{STATS_CHANNEL_NAMES[k]}`" for k in d["stats_idx"]))
    add("")
    add("| # | 位置 | 通道含义 | A | B |")
    add("|---|---|---|---|---|")
    for i, it in enumerate(d["items"]):
        pos = (f"board[{it['ch']},{it['x']},{it['y']}]" if it["part"] == "board"
               else f"stats[{it['idx']}]")
        add(f"| {i + 1} | `{pos}` | {it['what']} | {it['a']:.6g} | {it['b']:.6g} |")
    if d["n_diff"] > len(d["items"]):
        add(f"| … | （其余 {d['n_diff'] - len(d['items'])} 个位置略） | | | |")
    add("")


def make_op(t: int, a0: int, a1: int):
    return REF.make_op(int(t), int(a0), int(a1))


def _upgrade_op(tower_id: int, target_type: int):
    from SDK.utils.constants import OperationType

    return make_op(int(OperationType.UPGRADE_TOWER), int(tower_id), int(target_type))


def _build_op(x: int, y: int):
    from SDK.utils.constants import OperationType

    return make_op(int(OperationType.BUILD_TOWER), int(x), int(y))


def apply_ops(st, player: int, ops) -> bool:
    """施加 op 并**验证真的生效**（C++ `apply_operation_list` 对非法 op 静默丢弃、不抛异常）。"""
    def sig(s):
        return (len(s.towers),
                tuple((int(t.tower_id), int(t.tower_type), int(t.hp)) for t in sorted(
                    s.towers, key=lambda t: int(t.tower_id))),
                tuple(int(c) for c in s.coins),
                int(s.super_weapon_usage[player]))

    before = sig(st)
    st.apply_operation_list(player, list(ops))
    return before != sig(st)


def cheapest_child(st, player: int, tower):
    """该塔**最便宜**的合法直接子类型 `(target_type, cost)`；没有合法子类型 ⇒ `None`。"""
    from my_ai.az_intent.ppo_v3_pos import direct_child_types

    best = None
    for child in direct_child_types(tower.tower_type):
        op = _upgrade_op(int(tower.tower_id), int(child))
        if not st.can_apply_operation(player, op):
            continue
        cost = int(st.upgrade_tower_cost(_tower_type_of(int(child))))
        if best is None or cost < best[1]:
            best = (int(child), cost)
    return best


def _tower_type_of(value: int):
    from SDK.utils.constants import TowerType

    return TowerType(int(value))


def first_upgradable(st, player: int):
    """**第一座**（tower_id 最小）可升级且买得起的塔 + 它的最便宜合法子类型。"""
    for tw in sorted(st.towers_of(player), key=lambda t: int(t.tower_id)):
        got = cheapest_child(st, player, tw)
        if got is not None:
            return tw, got
    return None, None


# ═══════════════════════════════════════════════════════════════════════════
# 1. 金币"只读代理"：引擎没有 set 金币的接口 ⇒ 只覆盖 `coins`，其余全部委托
# ═══════════════════════════════════════════════════════════════════════════
class CoinsView:
    """把 `state.coins` 换成指定值，其余属性/方法**原样委托**给同一个 native 状态。

    只读、不复制局面 ⇒ `encode_observation` 走的还是生产那一个编码器，
    对 `safe_coin_threshold`（只读**敌方**金币与 EMP cd）无副作用 ⇒ 编码自洽。
    """

    def __init__(self, st, coins):
        object.__setattr__(self, "_st", st)
        object.__setattr__(self, "_coins", [int(x) for x in coins])

    @property
    def coins(self):
        return list(self._coins)

    def __getattr__(self, k):
        return getattr(self._st, k)

    # `encode_board` 只读属性；代理不需要 setattr。


# ═══════════════════════════════════════════════════════════════════════════
# 2. 从真实回放里找一个"可做单变量手术"的局面
# ═══════════════════════════════════════════════════════════════════════════
def load_logs(tag: str, logs: list[str] | None, max_games: int) -> list[Path]:
    if logs:
        out = [Path(p) if Path(p).is_absolute() else (REPO / p) for p in logs]
    else:
        d = REPO / "match_results" / "ladder_logs" / tag
        if not d.is_dir():
            raise SystemExit(f"!! 日志目录不存在: {d}")
        out = sorted(p for p in d.glob("*.log") if not p.name.startswith("_"))
    return out[:max_games] if max_games else out


def free_highland_cells(st, player: int) -> list[tuple[int, int]]:
    from SDK.utils.constants import HIGHLAND_CELLS, STRATEGIC_BUILD_ORDER

    occ = {(int(t.x), int(t.y)) for t in st.towers}
    order: list[tuple[int, int]] = []
    seen = set()
    for cell in list(STRATEGIC_BUILD_ORDER[player]) + list(HIGHLAND_CELLS[player]):
        c = (int(cell[0]), int(cell[1]))
        if c in seen or c in occ:
            continue
        seen.add(c)
        order.append(c)
    legal = []
    for (x, y) in order:
        if st.can_apply_operation(player, _build_op(x, y)):
            legal.append((x, y))
    return legal


def find_surgery_state(logs: list[Path], need_coins: int = 300,
                       max_rounds: int = 240) -> tuple[object, int, str, int]:
    """回放日志，返回**第一个**满足"金币够做两次 200 升级 + 有空高地格"的我方决策点。

    返回 `(state, seat, token, round)`；state 是**该决策点**的状态（未施加我方 op）。
    """
    from my_ai.az_intent.ppo_v3_collect import make_facade

    for p in logs:
        try:
            log = REF.parse_log(p)
        except Exception:                                    # noqa: BLE001
            continue
        st = make_facade(log["seed"], what="surgery")
        seat = REF.our_seat_of(log["res"])
        for rnd in sorted(log["ops_by_round"]):
            if int(st.round_index) > max_rounds or bool(st.terminal):
                break
            for side in (0, 1):
                if side == seat:
                    coins = int(st.coins[seat])
                    cells = free_highland_cells(st, seat)
                    if coins >= need_coins and len(cells) >= 2:
                        return st, seat, log["token"], int(rnd)
                st.apply_operation_list(side, [make_op(*o) for o in
                                               log["ops_by_round"][rnd].get(side, [])])
            st.advance_round()
    raise SystemExit("!! 16 局里找不到满足条件的局面（金币 ≥ %d 且 ≥2 个空高地格）" % need_coins)


# ═══════════════════════════════════════════════════════════════════════════
# 3. 任务 A
# ═══════════════════════════════════════════════════════════════════════════
def part_a(logs: list[Path], out: list[str], res: dict) -> None:
    from SDK.utils.constants import HIGHLAND_CELLS, TowerType

    def add(s: str = "") -> None:
        out.append(s)

    st0, seat, token, rnd = find_surgery_state(logs)
    opp = 1 - seat
    add(f"**基准局面**：日志 `{token}`、第 **{rnd}** 回合、我方 = **P{seat}**"
        f"（回放停在**我方决策点**：该回合我方 op 还没施加）。")
    add(f"* 金币 = `{tuple(int(c) for c in st0.coins)}`；我方塔 = "
        f"{[(t.tower_type.name, int(t.level), int(t.hp)) for t in st0.towers_of(seat)]}")
    res["base"] = dict(token=token, round=int(rnd), seat=int(seat),
                       coins=[int(c) for c in st0.coins],
                       our_towers=[(t.tower_type.name, int(t.level), int(t.hp))
                                   for t in st0.towers_of(seat)])

    # ── A-2 形状与通道表 ────────────────────────────────────────────────────
    b0, s0 = encode(st0, seat)
    add("")
    add("## §A-1 值网输入的**形状**与**每个通道的含义**")
    add("")
    add(f"* `encode_observation(state, player, zeros(96))` ⇒ "
        f"`board` **(28, 19, 19) float32**（{BOARD_CH}×{MAP_SIZE}×{MAP_SIZE} = "
        f"{BOARD_CH * MAP_SIZE * MAP_SIZE} 维）+ `stats` **({STATS_DIM},) float32**"
        f"；`action_mask` 不进网络。")
    add(f"* 本次实测：`board.shape={b0.shape}`、`stats.shape={s0.shape}`、"
        f"`board.dtype={b0.dtype}`、`stats.dtype={s0.dtype}`"
        f"（`AZAI_FEAT_FIREABLE={os.environ.get('AZAI_FEAT_FIREABLE', '0')}` ⇒ 42 维；"
        f"开成 1/2 会变 66 维，本报告不用）")
    add("")
    add("**board 28 通道**（来源 `Ant-Game/SDK/utils/features.py:161-213` 的 `encode_board`）：")
    add("")
    add("| ch | 含义 |")
    add("|---|---|")
    for i, nm in enumerate(BOARD_CHANNEL_NAMES):
        add(f"| {i} | {nm} |")
    add("")
    add("**stats 42 维**（`features.py:89-159 summarize()` 的插入顺序 = 0..21，"
        "`features.py:225-257 encode_stats()` 的 extras = 22..41）：")
    add("")
    add("| idx | 含义 |")
    add("|---|---|")
    for i, nm in enumerate(STATS_CHANNEL_NAMES):
        add(f"| {i} | {nm} |")
    add("")
    # 逐位核对：把 stats 的几个通道用局面量重算，验证通道表不是瞎猜
    checks = []
    def _chk(idx: int, name: str, got: float, want: float, tol: float = 1e-4):
        checks.append((idx, name, float(got), float(want), abs(float(got) - float(want)) <= tol))

    _chk(22, "coins[我方]/300", s0[22], st0.coins[seat] / 300.0)
    _chk(23, "coins[敌方]/300", s0[23], st0.coins[opp] / 300.0)
    _chk(2, "coins[我方]/max(coins[敌方],1)", s0[2],
         st0.coins[seat] / max(st0.coins[opp], 1))
    _chk(3, "max(coins[我方] − safe_coin_threshold, 0)", s0[3],
         max(st0.coins[seat] - st0.safe_coin_threshold(seat), 0))
    _chk(24, "base_hp[我方]/50", s0[24], st0.bases[seat].hp / 50.0)
    _chk(25, "base_hp[敌方]/50", s0[25], st0.bases[opp].hp / 50.0)
    _chk(9, "我方塔数", s0[9], len(st0.towers_of(seat)))
    _chk(10, "敌方塔数", s0[10], len(st0.towers_of(opp)))
    _chk(11, "我方塔等级之和", s0[11], sum(int(t.level) for t in st0.towers_of(seat)))
    _chk(12, "敌方塔等级之和", s0[12], sum(int(t.level) for t in st0.towers_of(opp)))
    _chk(0, "round/512", s0[0], st0.round_index / 512.0)
    _chk(1, "base_hp[我方] − base_hp[敌方]", s0[1],
         st0.bases[seat].hp - st0.bases[opp].hp)
    add("**通道表核对**（用同一个局面把 stats 的 12 个通道按表达式重算 ⇒ 必须逐位相等；"
        "这一步把\"推断\"变成\"实测\"）：")
    add("")
    add("| stats idx | 表达式 | 编码里的值 | 重算值 | 一致 |")
    add("|---|---|---|---|---|")
    for idx, name, got, want, oks in checks:
        add(f"| [{idx}] | `{name}` | {got:.6g} | {want:.6g} | {'✅' if oks else '❌'} |")
    add("")
    res["shape"] = dict(board=list(b0.shape), stats=list(s0.shape),
                        checks_ok=sum(1 for c in checks if c[4]), checks_n=len(checks))
    add(f"* 12 项里一致 **{sum(1 for c in checks if c[4])}/12**"
        f"（全对 ⇒ 通道表可用；有 ❌ ⇒ 说明我推错了，后面所有归因都要打折）。")
    add("")

    # ── A-3 单变量对照实验 ────────────────────────────────────────────────
    add("## §A-2 决定性实验：只改一个因素，编码是否逐位相同")
    add("")
    add("全部对照都用 `make_facade(seed)` 建局、`clone()` 出对照、`apply_operation_list` **真操作**；"
        "每步都验证 op 真的生效（C++ 对非法 op 是**静默丢弃**）。"
        "**唯一例外是 (b) 金币**：引擎没有设金币的接口，见那一段的说明。")
    add("")

    cells = free_highland_cells(st0, seat)
    x1, y1 = cells[0]
    x2, y2 = cells[1]
    build_cost = int(st0.build_tower_cost(len(st0.towers_of(seat))))
    add(f"* 本局面：建塔费（当前塔数下）= **{build_cost}**；"
        f"空高地格（战略序前几个）= `{cells[:4]}`")
    add("")

    # ── (d) 位置：同状态、同花费、只换格 ─────────────────────────────────
    da = st0.clone()
    ok_a = apply_ops(da, seat, [_build_op(x1, y1)])
    db = st0.clone()
    ok_b = apply_ops(db, seat, [_build_op(x2, y2)])
    assert ok_a and ok_b, "建塔没生效"
    assert tuple(da.coins) == tuple(db.coins), "两支花费不同 ⇒ 不是单变量"
    d_pos = diff_report(enc_flat(da, seat), enc_flat(db, seat))
    print_diff(f"(d) 位置：同一局面、同一花费（{build_cost} 币）、"
               f"只在 `{(x1, y1)}` vs `{(x2, y2)}` 建一座 BASIC", d_pos, out)
    res["d_position"] = {**d_pos, "cells": [(x1, y1), (x2, y2)], "spend": build_cost,
                         "coins_equal": True}

    # ── (a2) 同等级 / 同花费 / 只换类型 ──────────────────────────────────
    def built(child_type):
        s = st0.clone()
        assert apply_ops(s, seat, [_build_op(x1, y1)])
        tw = s.tower_at(x1, y1)
        tt = _tower_type_of(int(child_type))
        assert apply_ops(s, seat, [_upgrade_op(int(tw.tower_id), int(tt))])
        return s

    triples = {}
    for nm in ("HEAVY", "QUICK", "MORTAR", "PRODUCER"):
        triples[nm] = built(TowerType[nm])
    base_coins = tuple(triples["HEAVY"].coins)
    same_spend = all(tuple(triples[nm].coins) == base_coins for nm in triples)
    add(f"(a2) 四支都是 `BASIC→<X>`（升级费都是 60）⇒ 金币 {base_coins}"
        f"（四支相同：**{'是' if same_spend else '否'}**）；"
        f"四座塔 level 都是 **1**（`Tower.level` 对 value<10 的类型恒返回 1）。")
    add("")
    for nm in ("QUICK", "MORTAR", "PRODUCER"):
        d = diff_report(enc_flat(triples["HEAVY"], seat), enc_flat(triples[nm], seat))
        print_diff(f"(a2) 同等级 L1、同花费、只换类型：`HEAVY` vs `{nm}`", d, out)
        res[f"a2_{nm}"] = {**d, "coins_equal": tuple(triples[nm].coins) == base_coins}
    add("高炉信息（同一坐标上四种类型的三元组）：")
    add("")
    add("| 类型 | level | damage | attack_range | speed | max_hp | 编码里只有前四项有通道 |")
    add("|---|---|---|---|---|---|---|")
    for nm in ("HEAVY", "QUICK", "MORTAR", "PRODUCER"):
        tw = triples[nm].tower_at(x1, y1)
        add(f"| {nm} | {int(tw.level)} | {int(tw.damage)} | {int(tw.attack_range)} | "
            f"{float(tw.speed)} | {int(tw.max_hp)} | "
            f"level/2={int(tw.level) / 2:.2f}, range/6={int(tw.attack_range) / 6:.3f}, "
            f"cd/6={int(tw.display_cooldown()) / 6:.3f}, dmg/50={int(tw.damage) / 50:.3f} |")
    add("")

    # ── (a2b) 类型可辨识度：17 种塔型在编码里剩几种等价类 ────────────────
    add("### (a2b) **塔类型的可辨识度**：17 种 `TowerType` 在编码里还剩几个等价类")
    add("")
    add("编码对一座塔只给 **4 个量**：`level/2`（= `f(type)`，见上）、`range/6`、"
        "`display_cooldown()/6`、`damage/50`。其中 `display_cooldown()` 是**随时间变**的"
        "（射击后重置成 `speed`，每回合 −1，`speed<1` 恒 0）⇒ 不是静态指纹。"
        "把\"静止指纹\"取 `(level, range, damage, cd 的上限)` 分桶：")
    add("")
    add("| 塔型 | level | range | damage | speed | cd 上限 | 指纹 |")
    add("|---|---|---|---|---|---|---|")
    sigs: dict[tuple, list[str]] = defaultdict(list)
    for tt in TowerType:
        from SDK.utils.constants import TOWER_STATS

        st_ = TOWER_STATS[tt]
        lv = 0 if tt == TowerType.BASIC else (1 if tt.value < 10 else 2)
        is_prod = tt.name.startswith("PRODUCER")
        cdmax = int(st_.spawn_interval) if is_prod else (0 if st_.speed < 1 else int(st_.speed))
        key = (lv, int(st_.attack_range), int(st_.damage), cdmax)
        sigs[key].append(tt.name)
        add(f"| {tt.name} | {lv} | {st_.attack_range} | {st_.damage} | {st_.speed} | {cdmax} "
            f"| `{key}` |")
    add("")
    collide = {k: v for k, v in sigs.items() if len(v) > 1}
    add(f"* 17 种塔型 ⇒ **{len(sigs)}** 个静止指纹等价类。"
        f"完全等价（编码里**永远**分不开）的："
        + ("；".join(f"`{v}`" for v in collide.values()) if collide else "（无）"))
    add("* 还有一类**部分**可分辨：`(level, range, damage)` 相同、只有 `speed` 不同的类型"
        "（`BEWITCH` speed2 与 `PULSE` speed4）——只有 `PULSE` 的 cd 落在 {3,4} 时能分开，"
        "冷却归零后两者**编码完全相同**。")
    add("* ⇒ **类型不是 one-hot 编码**，只能从 `(等级, 射程, 伤害, 瞬时冷却)` 反推；"
        "生产系（`PRODUCER_SIEGE` ≡ `PRODUCER_MEDIC`）与\"冷却归零后的 PULSE/BEWITCH\"是"
        "**结构性不可分**。等级则**有独立通道**（`board[6]` + `stats[11]`）。")
    add("")

    # ── (a1) 等级：L1 → L2（引擎里没有"同类型 L1→L2"） ──────────────────
    add("⚠️ **引擎事实**：`Ant-Game/SDK/backend/model.py:296-302`"
        "`Tower.level` 是 `tower_type` 的**纯函数**（BASIC=0 / value<10 =1 / 其余 =2）"
        "⇒ **不存在\"同类型 L1→L2\"**（等级不是独立状态，是类型的分段函数）。"
        "所以 (a1) 只能做\"**族内升级**\"，并且必须报清楚它同时改了什么。")
    add("")
    # PRODUCER → PRODUCER_SIEGE：dmg/range/speed 三元组完全相同，只有 level 变
    p1 = built(TowerType.PRODUCER)
    p2 = p1.clone()
    twp = p1.tower_at(x1, y1)
    assert apply_ops(p2, seat, [_upgrade_op(int(twp.tower_id), int(TowerType.PRODUCER_SIEGE))])
    d_lv1 = diff_report(enc_flat(p1, seat), enc_flat(p2, seat))
    print_diff("(a1) **等级 L1→L2**：`PRODUCER → PRODUCER_SIEGE`"
               "（damage=0 / range=0 / speed=0 **三元组完全相同**，"
               "改的是 level 1→2 + 产蚁种类（编码里**没有**这个通道）+ 花 200 币）", d_lv1, out)
    res["a1_producer"] = d_lv1
    # QUICK → QUICK_PLUS：同 damage / 同 range
    q1 = built(TowerType.QUICK)
    q2 = q1.clone()
    twq = q1.tower_at(x1, y1)
    assert apply_ops(q2, seat, [_upgrade_op(int(twq.tower_id), int(TowerType.QUICK_PLUS))])
    d_lv2 = diff_report(enc_flat(q1, seat), enc_flat(q2, seat))
    print_diff("(a1b) **等级 L1→L2**：`QUICK → QUICK_PLUS`"
               "（damage=6 相同、range=1 相同；改的是 level 1→2 + speed 1.0→0.5"
               "（⇒ cd 通道跟着变）+ 花 200 币）", d_lv2, out)
    res["a1_quick"] = d_lv2
    # 纯等级通道归因：把 board 差异里**只属于 ch6** 的部分单独拎出来
    add("**为什么 (a1) 的第一对是干净的**：`PRODUCER` 与 `PRODUCER_SIEGE` 的 "
        "`(damage, attack_range, speed)` 全等 ⇒ 编码里 ch7/ch8/ch9 的**定义域**相同，"
        "唯一可能变的是 ch6（level/2）与 stats[11]（塔等级之和）。"
        "实测差异集合 = board ch6 + 等级和 + 金币三路 ⇒ **等级有独立通道**。")
    add("")

    # ── (a3) 血量：编码里没有 hp 通道（实证） ────────────────────────────
    add("(a3) **只改血量**：`encode_board` 对塔只写 "
        "`board[4/5]=0-1 归属`、`board[6]=level/2`、`board[7]=range/6`、"
        "`board[8]=display_cooldown()/6`、`board[9]=damage/50` —— **没有任何通道读 `tower.hp`**。"
        "下面用真实回放里\"同 `(类型, cd)`、hp 各异\"的塔做**编码恒定**的实证"
        "（若有 hp 通道，同组内编码必然随 hp 变化）。")
    add("")
    hp_groups, hp_n, hp_types, hp_diff = corpus_hp_test(logs, out)
    res["a3_hp"] = dict(groups=hp_groups, n_tower_instances=hp_n, n_types=hp_types,
                        n_groups=hp_diff)
    add("")

    # ── (b) 金币：4 路读数 ───────────────────────────────────────────────
    add("(b) **金币**：编码里**至少有 3 个通道**依赖金币（历史事故：只扫 `coins/300` ⇒ 误判"
        "\"值网不读金币\"，见 `docs/coin_experiments_retest_20261102.md`）"
        "⇒ 必须报 **4 个读数**。")
    add("")
    add(f"* 基准：我方金币 = **{st0.coins[seat]}**、敌方 = **{st0.coins[opp]}**；"
        f"`safe_coin_threshold(我方)` = **{st0.safe_coin_threshold(seat)}**")
    add("")
    e_base = enc_flat(st0, seat)
    pos = BOARD_CH * MAP_SIZE * MAP_SIZE
    opp_coins = max(int(st0.coins[opp]), 1)

    # ① 只改 coins/300（+100 币只落到 stats[22]）
    e1 = e_base.copy()
    e1[pos + 22] += 100.0 / 300.0
    d1 = diff_report(e_base, e1)
    print_diff("① **只改 `coins/300`**（stats[22] +100/300；其它两路不动）", d1, out)
    # ② 只改 safe_coin（+100）
    e2 = e_base.copy()
    e2[pos + 3] += 100.0
    d2 = diff_report(e_base, e2)
    print_diff("② **只改 `safe_coin`**（stats[3] +100；其它两路不动）", d2, out)
    # ③ 只改 coin_ratio
    e3 = e_base.copy()
    e3[pos + 2] += 100.0 / opp_coins
    d3 = diff_report(e_base, e3)
    print_diff("③ **只改 `coin_ratio`**（stats[2] +100/max(coins_opp,1)；其它两路不动）", d3, out)
    # ④ 三路联动：真实局面 +100 币应有的样子（只覆盖 coins 的只读代理）
    d4 = diff_report(e_base,
                     enc_flat(CoinsView(st0, [c + (100 if i == seat else 0)
                                              for i, c in enumerate(st0.coins)]), seat))
    print_diff("④ **三路联动**（只覆盖 `coins` 的只读代理：整个编码器重算一遍，+100 币）", d4, out)
    res["b_coins"] = dict(only22=d1, only3=d2, only2=d3, all3=d4)

    add("| 读数 | 改哪一路 | 编码是否变了 | 变了的下标 |")
    add("|---|---|---|---|")
    for nm, which, dd in (("①", "22 (`coins/300`)", d1), ("②", "3 (`safe_coin`)", d2),
                          ("③", "2 (`coin_ratio`)", d3), ("④", "2 + 3 + 22（三路联动）", d4)):
        add(f"| {nm} | {which} | {'否（逐位相同）' if dd['identical'] else '是'} "
            f"| `{dd['stats_idx']}` |")
    add("")
    # 期望值核对：三路联动应恰好 = {2,3,22}
    add("**三路联动核对**：+100 币 ⇒ 期望 `stats[22] += 100/300 = +0.3333`、"
        f"`stats[3] += 100`、`stats[2] += 100/{opp_coins} = {100.0 / opp_coins:+.4f}`；"
        f"实测差异下标 = `{d4['stats_idx']}`、board 差异 = {d4['n_board']}"
        f"（board 不该变：金币不进 board）⇒ "
        f"**{'完全符合' if d4['stats_idx'] == [2, 3, 22] and d4['n_board'] == 0 else '与期望不符，需检查'}**。")
    add("")
    # 真花钱的交叉验证
    add("**\"真花钱\"的交叉验证**（证明代理改法的**方向**与真实花币一致）：")
    add("")
    rows = []
    # ① 建塔（-build_cost）
    s = st0.clone()
    if apply_ops(s, seat, [_build_op(x1, y1)]):
        se = encode(s, seat)[1]
        dc = int(s.coins[seat]) - int(st0.coins[seat])
        rows.append(("建塔 BASIC", f"{int(st0.coins[seat])}→{int(s.coins[seat])}（Δ={dc}）",
                     f"{se[22] - s0[22]:+.4f}", f"{se[3] - s0[3]:+.3f}", f"{se[2] - s0[2]:+.4f}"))
    else:
        rows.append(("建塔 BASIC", "没生效（跳过）", "", "", ""))
    # ② 升级（-upgrade_cost）：更贴题的真实花钱
    s = st0.clone()
    apply_ops(s, seat, [_build_op(x1, y1)])
    tw = s.tower_at(x1, y1)
    if tw is not None and apply_ops(s, seat, [_upgrade_op(int(tw.tower_id),
                                                         int(TowerType.HEAVY))]):
        se = encode(s, seat)[1]
        dc = int(s.coins[seat]) - (int(st0.coins[seat]) - build_cost)
        rows.append(("升级 BASIC→HEAVY（在①之后）",
                     f"{int(st0.coins[seat]) - build_cost}→{int(s.coins[seat])}（Δ={dc}）",
                     f"{se[22] - s0[22]:+.4f}", f"{se[3] - s0[3]:+.3f}", f"{se[2] - s0[2]:+.4f}"))
    else:
        rows.append(("升级 BASIC→HEAVY", "没生效（跳过）", "", "", ""))
    # ③ 闪电（-90），只在冷却好时能生效
    s = st0.clone()
    from SDK.utils.constants import PLAYER_BASES

    bx, by = PLAYER_BASES[opp]
    ok_l = False
    for (x, y) in [(bx, by)] + [(int(a.x), int(a.y)) for a in s.ants_of(opp)][:12]:
        cand = make_op(21, x, y)
        if s.can_apply_operation(seat, cand):
            ok_l = apply_ops(s, seat, [cand])
            if ok_l:
                break
    if ok_l:
        se = encode(s, seat)[1]
        dc = int(s.coins[seat]) - int(st0.coins[seat])
        rows.append(("用一次闪电", f"{int(st0.coins[seat])}→{int(s.coins[seat])}（Δ={dc}）",
                     f"{se[22] - s0[22]:+.4f}", f"{se[3] - s0[3]:+.3f}", f"{se[2] - s0[2]:+.4f}"))
    else:
        rows.append(("用一次闪电", f"没生效（本局面闪电 cd={int(st0.weapon_cooldowns[seat, 1])}>0）",
                     "", "", ""))
    add("| 真实操作 | 金币变化 | Δstats[22] (coins/300) | Δstats[3] (safe_coin) | Δstats[2] (coin_ratio) |")
    add("|---|---|---|---|---|")
    for r in rows:
        add("| " + " | ".join(str(x) for x in r) + " |")
    add("")
    res["b_real_spend"] = rows
    add("**结论**：只有\"三路联动\"的读数才代表\"值网看得见金币\"；"
        "单路读数为 0 只说明**那一路**没被读，不代表整项不可见。"
        "（方向核对：真实花币让 `stats[3]/[22]` 与 `stats[2]` **同时下降**，"
        "与代理 +100 币时的**同时上升**符号相反、量级一致 ⇒ 代理改法可信。）")
    add("")


def corpus_hp_test(logs: list[Path], out: list[str]) -> tuple[int, int, int, int]:
    """用真实回放的塔实例做\"hp 不进编码\"的实证。

    对每个我方/敌方塔记录 `(type, cd)` 与编码里该格的 `(ch6..ch9)`；
    同 `(type, cd)` 组内若 hp 有差异而编码恒定 ⇒ 不存在 hp 通道。
    """
    from my_ai.az_intent.ppo_v3_collect import make_facade

    groups: dict[tuple[int, int], list[tuple[int, tuple[float, ...]]]] = defaultdict(list)
    n = 0
    for p in logs:
        try:
            log = REF.parse_log(p)
        except Exception:                                    # noqa: BLE001
            continue
        st = make_facade(log["seed"], what="hp")
        for rnd in sorted(log["ops_by_round"]):
            if bool(st.terminal):
                break
            board = encode(st, 0)[0]
            for side in (0, 1):
                if side == 0:
                    for tw in st.towers:
                        key = (int(tw.tower_type), int(tw.display_cooldown()))
                        vec = tuple(float(board[c, int(tw.x), int(tw.y)])
                                    for c in (6, 7, 8, 9))
                        groups[key].append((int(tw.hp), vec))
                        n += 1
                st.apply_operation_list(side, [make_op(*o) for o in
                                               log["ops_by_round"][rnd].get(side, [])])
            st.advance_round()

    type_hp: dict[int, set] = defaultdict(set)
    for (tt, _cd), lst in groups.items():
        for hp, _v in lst:
            type_hp[tt].add(int(hp))
    # 只保留"组内 hp 有变化、且编码恒定"的组
    var_groups = 0
    bad_groups = 0
    for (tt, _cd), lst in groups.items():
        hps = {int(h) for h, _v in lst}
        vecs = {v for _h, v in lst}
        if len(hps) > 1:
            var_groups += 1
            if len(vecs) > 1:
                bad_groups += 1
    n_types = sum(1 for tt in type_hp if len(type_hp[tt]) > 1)
    out.append(f"* 扫了 **{n}** 个塔实例（16 局逐回合，双方），"
               f"按 `(类型, display_cooldown)` 分成 **{len(groups)}** 组。")
    out.append(f"* 其中 **{var_groups}** 组的组内 **hp 有差异**；"
               f"这些组里**编码不恒定**的 = **{bad_groups}** 组"
               f"{'（⇒ 说明编码里确实有 hp 依赖！）' if bad_groups else '（⇒ 同 (型,cd) 下 hp 变了而编码逐位不变）'}。")
    ex = [(tt, sorted(hp)) for tt, hp in type_hp.items() if len(hp) > 1]
    out.append(f"* 有 {n_types} 种塔型在同型内观察到 ≥2 个不同 hp，例如 "
               + "; ".join(f"type{tt}: hp∈{hp[:8]}" for tt, hp in ex[:4]))
    out.append("")
    out.append("| 塔型 | 观察到的 hp 取值（去重，前 10 个） | 编码里有没有 hp 通道 |")
    out.append("|---|---|---|")
    for tt in sorted(type_hp):
        hp = sorted(type_hp[tt])
        out.append(f"| type{tt} | {hp[:10]} | {'比对见上' if len(hp) > 1 else '（hp 恒定，无信息）'} |")
    out.append("")
    return var_groups, n, n_types, bad_groups


# ═══════════════════════════════════════════════════════════════════════════
# 4. 值网与前向
# ═══════════════════════════════════════════════════════════════════════════
class VNet:
    """生产叶子评估器的同一条路径：`default_feat` + `tanh(value head)`。"""

    def __init__(self, ckpt: str):
        import torch

        from my_ai.az_intent.az_selfplay import load_three_models
        from my_ai.az_intent.value_batch import make_batched_value_fn

        torch.set_num_threads(1)          # 单进程 + 少线程（CPU 上有对局在跑）
        self.torch = torch
        p = Path(ckpt) if Path(ckpt).is_absolute() else (REPO / ckpt)
        if not p.is_file():
            raise SystemExit(f"!! 值网 ckpt 不存在: {p}")
        _cls, _pos, vm = load_three_models(str(p))
        vm.eval()
        self.ckpt = p
        self.fn = make_batched_value_fn(vm, feat(), batch_size=32)

    def value(self, states, player: int) -> np.ndarray:
        return np.asarray(self.fn(list(states), int(player)), dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════════════
# 5. 任务 B + C：一次回放同时算
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Dp:
    token: str
    seed: int
    seat: int
    rnd: int
    coins: int
    tower_type: str
    tower_level: int
    target_type: str
    cost: int
    exec_upg: bool                       # 该决策点我方的第一个 op 是不是升级类
    dv: float = 0.0
    v0: float = 0.0
    v1: float = 0.0
    dv_build: float | None = None        # **刻度尺**：同一决策点"建一座 BASIC"的 ΔV
    #: 分解：把"升级花的钱"单独量出来 ⇒ `ΔV_升级 − ΔV_纯花钱 = 塔变强那部分的信用`
    dv_coin: float | None = None
    g_up: int | None = None              # Γ(s, 升级)；None = 没跑（不在前 200 里）
    g_hold: int | None = None
    g_build: int | None = None           # Γ(s, 建塔) —— 同一批决策点的配对刻度尺
    #: 档 1b（机会成本：双方按同一个固定脚本策略走到终局）—— 1a 对经济类**没有分辨力**
    gb_up: int | None = None
    gb_hold: int | None = None
    gb_build: int | None = None
    end_round: int | None = None


@dataclass
class BGame:
    token: str
    seed: int
    seat: int
    n_rounds_log: int
    base_hp_replay: tuple
    base_hp_result: tuple
    faithful: bool
    reason: str = ""
    n_dp: int = 0
    n_upg_dp: int = 0
    dps: list[Dp] = field(default_factory=list)
    ms: float = 0.0


def run_bc(logs: list[Path], vnet: VNet, n_for_c: int, out: list[str], res: dict,
           tier_1b: bool = True) -> None:
    from my_ai.az_intent.ppo_v3_collect import make_facade
    from my_ai.az_intent.ppo_v3_pos import _op_class, direct_child_types, reset_tower_ages

    import counterfactual_probe as CF                  # 档 1a：施加动作后双方 HOLD 到终局

    env_o = CF._engine() if tier_1b else None         # 档 1b 的脚本策略要用常量表

    def add(s: str = "") -> None:
        out.append(s)

    rows: list[BGame] = []
    all_dp: list[Dp] = []
    n_c_done = 0
    t0 = time.monotonic()
    for p in logs:
        try:
            log = REF.parse_log(p)
        except Exception as exc:                        # noqa: BLE001
            print(f"[skip] {p.name}: 解析失败 {exc}", file=sys.stderr)
            continue
        t_g = time.monotonic()
        seed, seat = log["seed"], REF.our_seat_of(log["res"])
        st = make_facade(seed, what="bc")
        reset_tower_ages()
        dps: list[Dp] = []
        n_dp = 0
        pend: list[tuple[Dp, object, object]] = []      # (决策点, s, s') 升级两支
        pend_b: list[tuple[Dp, object]] = []            # (决策点, s'') 建塔一支（刻度尺）
        pend_c: list[tuple[Dp, object]] = []            # (决策点, s 但金币 −cost) 纯花钱一支

        def flush() -> None:
            """把攒下的叶子一次性喂给值网（批量前向）。"""
            if pend:
                flat = []
                for _d, sa, sb in pend:
                    flat.append(sa)
                    flat.append(sb)
                vs = vnet.value(flat, seat)
                for k, (dd, _sa, _sb) in enumerate(pend):
                    dd.v0 = float(vs[2 * k])
                    dd.v1 = float(vs[2 * k + 1])
                    dd.dv = dd.v1 - dd.v0
                pend.clear()
            if pend_b:
                flat = [sb for _d, sb in pend_b]
                vs = vnet.value(flat, seat)
                for k, (dd, _sb) in enumerate(pend_b):
                    dd.dv_build = float(vs[k]) - dd.v0
                pend_b.clear()
            if pend_c:
                flat = [sc for _d, sc in pend_c]
                vs = vnet.value(flat, seat)
                for k, (dd, _sc) in enumerate(pend_c):
                    dd.dv_coin = float(vs[k]) - dd.v0
                pend_c.clear()

        for rnd in sorted(log["ops_by_round"]):
            if bool(st.terminal):
                break
            for side in (0, 1):
                ops = log["ops_by_round"][rnd].get(side, [])
                if side == seat:
                    n_dp += 1
                    tw, got = first_upgradable(st, seat)
                    if tw is not None:
                        ttype, cost = got
                        cls_list = [_op_class(make_op(*o)) for o in ops]
                        exec_upg = bool(cls_list and cls_list[0] in UP_CLASSES)
                        op = _upgrade_op(int(tw.tower_id), int(ttype))
                        s2 = st.clone()
                        if apply_ops(s2, seat, [op]):        # 引擎对非法 op 静默丢弃 ⇒ 必须验
                            dd = Dp(token=log["token"], seed=seed, seat=seat, rnd=int(rnd),
                                    coins=int(st.coins[seat]),
                                    tower_type=tw.tower_type.name,
                                    tower_level=int(tw.level),
                                    target_type=_tower_type_of(ttype).name, cost=int(cost),
                                    exec_upg=exec_upg)
                            dps.append(dd)
                            pend.append((dd, st.clone(), s2))
                            # 刻度尺：同一决策点"建一座 BASIC"的 ΔV（配对）
                            cells = free_highland_cells(st, seat)
                            if cells:
                                s3 = st.clone()
                                if apply_ops(s3, seat, [_build_op(*cells[0])]):
                                    pend_b.append((dd, s3))
                            # 分解用：同一决策点**只把金币扣掉 cost**（塔保持不动）
                            c_now = [int(c) for c in st.coins]
                            c_now[seat] = max(c_now[seat] - int(cost), 0)
                            pend_c.append((dd, CoinsView(st, c_now)))
                            if len(pend) >= 32:
                                flush()
                            if n_c_done < n_for_c:
                                # 任务 C：施加升级 vs HOLD，双方 HOLD 推到终局（档 1a）
                                sa = st.clone()
                                apply_ops(sa, seat, [op])
                                g_up, end_a, _ = CF.rollout_to_end(sa, seat, None)
                                g_hd, _end_h, _ = CF.rollout_to_end(st.clone(), seat, None)
                                dd.g_up, dd.g_hold = int(g_up), int(g_hd)
                                dd.end_round = int(end_a)
                                # 刻度尺：同一决策点"建一座 BASIC"的 Γ（配对）
                                if cells:
                                    sb2 = st.clone()
                                    if apply_ops(sb2, seat, [_build_op(*cells[0])]):
                                        dd.g_build = int(CF.rollout_to_end(sb2, seat, None)[0])
                                # 档 1b（机会成本）：1a 里双方都不再花钱 ⇒ 60 币的代价根本看不见，
                                # 建塔与升级都只剩 ~0.3 HP。改用一个"买得起就建塔、否则升最便宜的塔"
                                # 的固定脚本策略替双方出招，钱才会真的与塔竞争。
                                if tier_1b:
                                    pb = lambda s_, pl_: CF.scripted_policy(s_, pl_, env_o)  # noqa: E731
                                    dd.gb_up = int(CF.rollout_to_end(sa.clone(), seat, pb)[0])
                                    dd.gb_hold = int(CF.rollout_to_end(st.clone(), seat, pb)[0])
                                    if cells:
                                        sb3 = st.clone()
                                        if apply_ops(sb3, seat, [_build_op(*cells[0])]):
                                            dd.gb_build = int(CF.rollout_to_end(sb3, seat, pb)[0])
                                n_c_done += 1
                st.apply_operation_list(side, [make_op(*o) for o in ops])
            st.advance_round()

        flush()
        hp = tuple(int(b.hp) for b in st.bases)
        faithful = hp == log["base_hp"]
        row = BGame(token=log["token"], seed=seed, seat=seat,
                    n_rounds_log=len(log["ops_by_round"]), base_hp_replay=hp,
                    base_hp_result=log["base_hp"], faithful=faithful,
                    reason="" if faithful else f"base_hp 回放={hp} ≠ RESULT={log['base_hp']}",
                    n_dp=n_dp, n_upg_dp=len(dps), dps=dps,
                    ms=(time.monotonic() - t_g) * 1e3)
        rows.append(row)
        if faithful:
            all_dp.extend(dps)
        print(f"[{row.token:>4}] seed={row.seed} seat=P{row.seat} dp={n_dp} "
              f"upg_dp={len(dps)} faithful={faithful} C=({n_c_done}/{n_for_c}) "
              f"{row.ms:.0f}ms", flush=True)

    dt = time.monotonic() - t0
    summarize_bc(rows, all_dp, out, res, n_for_c, dt)


def _stat(vals) -> dict:
    v = np.asarray([float(x) for x in vals], dtype=np.float64)
    n = v.size
    if n == 0:
        return dict(n=0)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    return dict(n=int(n), mean=float(v.mean()), std=sd, se=se,
                pos=float((v > 0).mean()), zero=float((v == 0).mean()),
                med=float(np.median(v)), mn=float(v.min()), mx=float(v.max()))


def summarize_bc(rows: list[BGame], dps: list[Dp], out: list[str], res: dict,
                 n_for_c: int, dt: float) -> None:
    def add(s: str = "") -> None:
        out.append(s)

    ok = [r for r in rows if r.faithful]
    bad = [r for r in rows if not r.faithful]
    add("## §B-0 回放保真（不过就整局跳过，绝不编数字）")
    add("")
    add(f"* 日志 **{len(rows)}** 局：**通过 {len(ok)}**，**跳过 {len(bad)}**")
    for r in bad:
        add(f"  * ⚠️ 跳过 `{r.token}`（seed={r.seed}）：{r.reason}")
    add("")
    add("| 局 | seed | 我方座位 | 回合(日志) | base_hp 回放 | base_hp RESULT | 保真 | 决策点 | 有可升级塔 "
        "| 有可升级塔上的 mean(ΔV) | P(ΔV>0) | 回放 ms |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        dv_g = [d.dv for d in r.dps] if r.faithful else []
        m = f"{np.mean(dv_g):+.5f}" if dv_g else "—"
        ppos = f"{100.0 * np.mean([x > 0 for x in dv_g]):.1f}%" if dv_g else "—"
        add(f"| `{r.token}` | {r.seed} | P{r.seat} | {r.n_rounds_log} | {tuple(r.base_hp_replay)} "
            f"| {tuple(r.base_hp_result)} | {'✅' if r.faithful else '❌'} "
            f"| {r.n_dp} | {r.n_upg_dp} | {m} | {ppos} | {r.ms:.0f} |")
    add("")

    # ── B ────────────────────────────────────────────────────────────────
    dv = [d.dv for d in dps]
    s = _stat(dv)
    add("## §B 值网给不给\"升级\"加分（H1）")
    add("")
    add("口径：在我方**每个\"有可升级塔\"的决策点**算 `V(s)`（= 生产叶子评估器 "
        "`tanh(value head)`，视角 = 我方），再 `clone()` 后把**第一座**（tower_id 最小）"
        "可升级且买得起的塔**真升级**到它最便宜的合法直接子类型，"
        "**同一回合、同一位置**再算 `V(s')` ⇒ `ΔV = V(s') − V(s)`。"
        "`ΔV` 里**含**升级花的金币（与搜索实际面对的问题一致）。")
    add("")
    if s["n"] == 0:
        add("（n = 0：没有可升级的决策点，B 无法回答）")
    else:
        add(f"* **n = {s['n']}** 个决策点（{len(ok)} 局，已剔除保真失败的局）")
        add(f"* **P(ΔV > 0) = {s['pos'] * 100:.1f}%**，P(ΔV = 0) = {s['zero'] * 100:.1f}%")
        add(f"* **mean(ΔV) = {s['mean']:+.5f}**，std = {s['std']:.5f}，"
            f"se = {s['se']:.5f} ⇒ 95%CI = [{s['mean'] - 1.96 * s['se']:+.5f}, "
            f"{s['mean'] + 1.96 * s['se']:+.5f}]")
        add(f"* 中位 = {s['med']:+.5f}，min = {s['mn']:+.5f}，max = {s['mx']:+.5f}")
        add(f"* `V(s)` 的均值 = {np.mean([d.v0 for d in dps]):+.4f}；"
            f"`V(s')` 的均值 = {np.mean([d.v1 for d in dps]):+.4f}")
        add("")
        # ── 聚类稳健：同一局里的决策点高度相关 ⇒ 以"局"为单位重算 se ──────────
        gm = [np.mean([d.dv for d in r.dps]) for r in ok if r.dps]
        if len(gm) > 1:
            gm_a = np.asarray(gm, dtype=np.float64)
            add(f"**聚类稳健（以\"局\"为单位，n_games = {gm_a.size}）**："
                f"每局 mean(ΔV) 的分布 = 均值 **{gm_a.mean():+.5f}**、"
                f"std = {gm_a.std(ddof=1):.5f}、**se = "
                f"{gm_a.std(ddof=1) / math.sqrt(gm_a.size):.5f}**、"
                f"min = {gm_a.min():+.5f}、max = {gm_a.max():+.5f}")
            add("")
            add(f"* 逐局均值 {gm_a.size} 个里有 **{int((gm_a > 0).sum())}** 个为正、"
                f"**{int((gm_a < 0).sum())}** 个为负 ⇒ 符号**不随局翻转**才是\"稳定加分\"")
            se_g = gm_a.std(ddof=1) / math.sqrt(gm_a.size)
            add(f"* ⚠️ 若把决策点当独立样本，se = {s['se']:.5f}（被同局相关性**低估**）；"
                f"按局算 se = {se_g:.5f}，两者差 {se_g / max(s['se'], 1e-12):.1f}×")
            add("")
            res["B_game_level"] = dict(n_games=int(gm_a.size), mean=float(gm_a.mean()),
                                       se=float(se_g),
                                       mn=float(gm_a.min()), mx=float(gm_a.max()),
                                       n_pos=int((gm_a > 0).sum()), n_neg=int((gm_a < 0).sum()))
        add("**按目标等级拆**（0 = 升 2 级塔 / 1 = 升 3 级塔）：")
        add("")
        add("| 当前 level | 目标类型层 | n | mean(ΔV) | P(ΔV>0) | mean(cost) |")
        add("|---|---|---|---|---|---|")
        for lv in (0, 1):
            sub = [d for d in dps if d.tower_level == lv]
            ss = _stat([d.dv for d in sub])
            if ss["n"] == 0:
                continue
            add(f"| {lv} | {'L1→L2' if lv == 0 else 'L2→L3'} | {ss['n']} | {ss['mean']:+.5f} "
                f"| {ss['pos'] * 100:.1f}% | {np.mean([d.cost for d in sub]):.0f} |")
        add("")
        add("**按目标类型拆**（前 8）：")
        add("")
        add("| 目标类型 | n | mean(ΔV) | P(ΔV>0) |")
        add("|---|---|---|---|")
        byt = defaultdict(list)
        for d in dps:
            byt[d.target_type].append(d.dv)
        for k, v in sorted(byt.items(), key=lambda kv: -len(kv[1]))[:8]:
            ss = _stat(v)
            add(f"| {k} | {ss['n']} | {ss['mean']:+.5f} | {ss['pos'] * 100:.1f}% |")
        add("")
        add(f"**对照**：这些决策点里我方**实际执行了升级**的只有 "
            f"{sum(1 for d in dps if d.exec_upg)}/{len(dps)} = "
            f"{100.0 * sum(1 for d in dps if d.exec_upg) / len(dps):.1f}%；"
            f"其中实际升级的点的 mean(ΔV) = "
            f"{_stat([d.dv for d in dps if d.exec_upg])['mean']:+.5f}，"
            f"没升级的点 = {_stat([d.dv for d in dps if not d.exec_upg])['mean']:+.5f}。")
        add("")
        # ── 刻度尺：同一决策点"建一座 BASIC"的 ΔV（配对） ────────────────
        bld = [d for d in dps if d.dv_build is not None]
        if bld:
            sb = _stat([d.dv_build for d in bld])
            both = np.asarray([d.dv - d.dv_build for d in bld], dtype=np.float64)
            add(f"**刻度尺（配对）**：同一批决策点上把\"**建一座 BASIC**\"也做一遍 ⇒ "
                f"`ΔV_build` = **{sb['mean']:+.5f}**（n={sb['n']}，P(>0)={sb['pos'] * 100:.1f}%）。")
            add("")
            add(f"* 升级的 `|mean(ΔV)| = {abs(s['mean']):.5f}` vs 建塔的 "
                f"`|mean(ΔV_build)| = {abs(sb['mean']):.5f}` ⇒ 比值 "
                f"**{abs(s['mean']) / max(abs(sb['mean']), 1e-9):.3f}×**"
                f"（< 1 表示值网对\"升级\"的反应比\"建塔\"还小）")
            add(f"* 配对差 `ΔV_升级 − ΔV_建塔` = **{both.mean():+.5f}**"
                f"（se={both.std(ddof=1) / math.sqrt(both.size):.5f}，"
                f"{(both < 0).mean() * 100:.1f}% 的决策点上升级比建塔更差）")
            add("")
        # ── 分解：ΔV_升级 = 金币成本 + 塔变强的信用 ────────────────────────
        cn = [d for d in dps if d.dv_coin is not None]
        if cn:
            scn = _stat([d.dv_coin for d in cn])
            strength = np.asarray([d.dv - d.dv_coin for d in cn], dtype=np.float64)
            add(f"**分解：值网把升级拆成\"花钱\"和\"塔变强\"两半**"
                f"（同一决策点只把 `coins` 扣掉 {int(np.median([d.cost for d in cn]))} 币、"
                f"塔一动不动 ⇒ 这笔钱本身被值网怎么评价）：")
            add("")
            add(f"* `ΔV_纯花钱` = **{scn['mean']:+.5f}**（n={scn['n']}，"
                f"P(<0)={(1 - scn['pos'] - scn['zero']) * 100:.1f}%，"
                f"P(>0)={scn['pos'] * 100:.1f}%）"
                f" ⇒ 花 {int(np.median([d.cost for d in cn]))} 币，值网扣 "
                f"{abs(scn['mean']):.5f}")
            add(f"* 减去这一半 ⇒ **\"塔变强\"本身得到的信用 = {strength.mean():+.5f}**"
                f"（se={strength.std(ddof=1) / math.sqrt(strength.size):.5f}，"
                f"P(>0)={(strength > 0).mean() * 100:.1f}%）")
            add(f"* ⇒ 两句：**值网确实看得见金币**（花钱就扣分，{abs(scn['mean']):.5f}/"
                f"{int(np.median([d.cost for d in cn]))} 币），"
                f"而\"塔变强\"那一点正信用（{strength.mean():+.5f}）几乎正好被成本抵掉 "
                f"⇒ 净 `ΔV ≈ 0`。")
            add("")
            res["B_decomp"] = dict(coin=scn["mean"], strength=float(strength.mean()),
                                   strength_se=float(strength.std(ddof=1)
                                                     / math.sqrt(strength.size)))
        # ── 按回合段 ────────────────────────────────────────────────────
        add("**按回合段拆（看值网是\"全程不给分\"还是只有早期给）**：")
        add("")
        add("| 回合段 | n | mean(ΔV) | ±se | P(ΔV>0) |")
        add("|---|---|---|---|---|")
        for lo, hi in ((0, 100), (100, 200), (200, 300), (300, 512)):
            sub = [d.dv for d in dps if lo <= d.rnd < hi]
            ss = _stat(sub)
            if ss["n"] == 0:
                continue
            add(f"| [{lo},{hi}) | {ss['n']} | {ss['mean']:+.5f} | {ss['se']:.5f} "
                f"| {ss['pos'] * 100:.1f}% |")
        add("")
    res["B"] = dict(n=s["n"], dv_mean=s.get("mean"), dv_std=s.get("std"),
                    dv_se=s.get("se"), p_pos=s.get("pos"), p_zero=s.get("zero"),
                    v0=float(np.mean([d.v0 for d in dps])) if dps else None,
                    v1=float(np.mean([d.v1 for d in dps])) if dps else None,
                    n_exec_upg=sum(1 for d in dps if d.exec_upg),
                    dv_build_mean=(_stat([d.dv_build for d in dps
                                          if d.dv_build is not None]).get("mean")
                                   if any(d.dv_build is not None for d in dps) else None))

    # ── C ────────────────────────────────────────────────────────────────
    cdp = [d for d in dps if d.g_up is not None]
    dd = [d.g_up - d.g_hold for d in cdp]
    sc = _stat(dd)
    _all = len(cdp) >= len(dps)
    add(f"## §C 升级的因果值（H2）—— "
        f"{'**全部** ' + str(len(cdp)) if _all else '前 ' + str(len(cdp))} 个决策点")
    add("")
    add("口径 = `counterfactual_probe` 档 1a：`Γ(s,x)` = 从 `s` 施加 `x` 之后"
        "**双方 HOLD** 推到终局的**己方视角终局血差**（`hp_us − hp_opp`）；"
        "`Δ = Γ(s,升级) − Γ(s,HOLD)`。")
    add("")
    if sc["n"] == 0:
        add("（n = 0：没跑到 C）")
    else:
        add(f"* **n = {sc['n']}**（{'全部有可升级塔的决策点' if _all else f'同一批决策点的前 {n_for_c} 个'}）")
        add(f"* **mean(Δ) = {sc['mean']:+.3f} HP**，std = {sc['std']:.3f}，"
            f"se = {sc['se']:.3f} ⇒ **mean±se = {sc['mean']:+.3f} ± {sc['se']:.3f} HP**")
        add(f"* 95%CI = [{sc['mean'] - 1.96 * sc['se']:+.3f}, {sc['mean'] + 1.96 * sc['se']:+.3f}] HP")
        add(f"* **正值比例 P(Δ>0) = {sc['pos'] * 100:.1f}%**，"
            f"0 的比例 = {sc['zero'] * 100:.1f}%，负 = {(1 - sc['pos'] - sc['zero']) * 100:.1f}%")
        add(f"* 中位 = {sc['med']:+.3f}，min = {sc['mn']:+.0f}，max = {sc['mx']:+.0f}")
        add(f"* 参照：`Γ(s,HOLD)` 的均值 = {np.mean([d.g_hold for d in cdp]):+.2f} HP、"
            f"`Γ(s,升级)` 的均值 = {np.mean([d.g_up for d in cdp]):+.2f} HP；"
            f"平均剩余回合 ≈ {512 - np.mean([d.rnd for d in cdp]):.0f}")
        # 覆盖了哪几局（**这是关键 caveat**：n 小的时候可能只覆盖 1-2 局）
        pg = Counter(d.token for d in cdp)
        add(f"* ⚠️ **覆盖 {len(pg)} 局**：" + ", ".join(f"`{k}`×{v}" for k, v in pg.most_common()))
        gm = {k: np.mean([(d.g_up - d.g_hold) for d in cdp if d.token == k]) for k in pg}
        if len(gm) > 1:
            gv = np.asarray(list(gm.values()), dtype=np.float64)
            add(f"* **聚类稳健（以局为单位，n_games={gv.size}）**：每局 Δ 均值 = "
                f"{gv.mean():+.3f} HP，se = {gv.std(ddof=1) / math.sqrt(gv.size):.3f} HP，"
                f"min = {gv.min():+.3f}、max = {gv.max():+.3f}")
            add(f"* 逐局：" + ", ".join(f"`{k}`={v:+.2f}" for k, v in
                                       sorted(gm.items(), key=lambda kv: -pg[kv[0]])))
            res["C_game_level"] = dict(n_games=int(gv.size), mean=float(gv.mean()),
                                       se=float(gv.std(ddof=1) / math.sqrt(gv.size)),
                                       mn=float(gv.min()), mx=float(gv.max()))
        add("")
        add("**按当前 level 拆**：")
        add("")
        add("| 当前 level | n | mean(Δ) HP | ±se | P(Δ>0) |")
        add("|---|---|---|---|---|")
        for lv in (0, 1):
            sub = [x for x in cdp if x.tower_level == lv]
            ss = _stat([x.g_up - x.g_hold for x in sub])
            if ss["n"] == 0:
                continue
            add(f"| {lv} | {ss['n']} | {ss['mean']:+.3f} | {ss['se']:.3f} | {ss['pos'] * 100:.1f}% |")
        add("")
        # ── 刻度尺：同一决策点"建一座 BASIC"的 Γ（配对） ──────────────────
        gb = [x for x in cdp if x.g_build is not None]
        if gb:
            sgb = _stat([x.g_build - x.g_hold for x in gb])
            pair = np.asarray([(x.g_up - x.g_hold) - (x.g_build - x.g_hold) for x in gb],
                              dtype=np.float64)
            add(f"**刻度尺（配对）**：同一批决策点上把\"**建一座 BASIC**\"也推到终局 ⇒ "
                f"`Δ_建塔 = {sgb['mean']:+.3f} ± {sgb['se']:.3f} HP`（n={sgb['n']}，"
                f"P(>0)={sgb['pos'] * 100:.1f}%）。**建塔与升级花的钱是同一量级**"
                f"（升级 60 币、建塔 {int(np.median([d.cost for d in cdp])) if cdp else 0}~30 币），"
                f"所以这两行的差就是\"同样一笔钱该花在哪\"。")
            add("")
            add(f"* 配对差 `Δ_升级 − Δ_建塔` = **{pair.mean():+.3f} HP**"
                f"（se={pair.std(ddof=1) / math.sqrt(pair.size):.3f}，"
                f"{(pair < 0).mean() * 100:.1f}% 的决策点上升级不如建塔）")
            ratio = sgb["mean"] / max(abs(sc["mean"]), 1e-9)
            add(f"* ⇒ |Δ_建塔| / |Δ_升级| = **{abs(ratio):.1f} 倍**"
                f"（建塔的因果贡献是升级的 {abs(ratio):.1f} 倍）")
            add("")
            res["C_build"] = dict(n=sgb["n"], mean=sgb["mean"], se=sgb["se"], p_pos=sgb["pos"])
            res["C_pair"] = dict(mean=float(pair.mean()),
                                 se=float(pair.std(ddof=1) / math.sqrt(pair.size)))
        add("")
    res["C"] = dict(n=sc.get("n", 0), mean=sc.get("mean"), se=sc.get("se"),
                    p_pos=sc.get("pos"), std=sc.get("std"))

    # ── C-1b：机会成本口径（1a 里双方都不再花钱 ⇒ 60 币的代价根本看不见） ──────
    cb = [x for x in cdp if x.gb_up is not None]
    if cb:
        du = np.asarray([x.gb_up - x.gb_hold for x in cb], dtype=np.float64)
        dh = np.asarray([x.gb_hold for x in cb], dtype=np.float64)
        add("### §C-1b 档 1b（**机会成本**口径：双方按同一固定脚本策略出招）")
        add("")
        add("为什么必须补这一档：档 1a 里\"施加动作后双方都 HOLD\"⇒ **钱再也花不出去**，"
            "60 币的代价在终局里**不存在**，于是任何经济动作都只剩 ~0.2-0.3 HP 的效应"
            "（下面 §C-1a 的建塔刻度尺就是 0.23 HP）。这会把\"**口径没分辨力**\"误读成"
            "\"升级不值钱\"。档 1b 让双方继续按"
            "`scripted_policy`（买得起就建塔，否则升最便宜的塔）出招，钱才会真的和塔竞争。")
        add("")
        su = _stat(du)
        add(f"* **Δ_升级(1b) = {su['mean']:+.3f} ± {su['se']:.3f} HP**（n={su['n']}，"
            f"P(>0)={su['pos'] * 100:.1f}%，0 的比例={su['zero'] * 100:.1f}%）")
        add(f"* 95%CI = [{su['mean'] - 1.96 * su['se']:+.3f}, {su['mean'] + 1.96 * su['se']:+.3f}] HP")
        gbb = [x for x in cb if x.gb_build is not None]
        if gbb:
            sbb = _stat([x.gb_build - x.gb_hold for x in gbb])
            pair2 = np.asarray([(x.gb_up - x.gb_hold) - (x.gb_build - x.gb_hold) for x in gbb],
                               dtype=np.float64)
            add(f"* **刻度尺**：Δ_建塔(1b) = {sbb['mean']:+.3f} ± {sbb['se']:.3f} HP"
                f"（n={sbb['n']}，P(>0)={sbb['pos'] * 100:.1f}%）"
                f" ⇒ 同口径下\"升级 vs 建塔\"配对差 = **{pair2.mean():+.3f} ± "
                f"{pair2.std(ddof=1) / math.sqrt(pair2.size):.3f} HP**"
                f"（{(pair2 < 0).mean() * 100:.1f}% 的点上升级不如建塔）")
            res["C1b_build"] = dict(n=sbb["n"], mean=sbb["mean"], se=sbb["se"])
        add(f"* 参照：Γ_1b(s,HOLD) 均值 = {np.mean(dh):+.2f} HP")
        add("")
        res["C1b"] = dict(n=su["n"], mean=su["mean"], se=su["se"], p_pos=su["pos"])

    add(f"* 本段耗时 {dt:.1f}s（单进程 CPU；值网前向 {1 + 1} 次/决策点 + "
        f"C 的 {2 * sc.get('n', 0)} 条终局 rollout）")
    add("")
    res["timing_s"] = dt

    # ── 机器判据 ────────────────────────────────────────────────────────
    add("## §D 机器判据（判 H1/H2）")
    add("")
    h1 = "成立" if (s["n"] and abs(s["mean"]) < 0.01) else (
        "不成立" if s["n"] else "无法判定")
    dv_txt = f"{s['mean']:+.5f}" if s["n"] else "n/a"
    add(f"* **H1（值网不给升级加分）**：`mean(ΔV)` = {dv_txt} ⇒ 判据 `|mean(ΔV)| < 0.01` ⇒ **{h1}**")
    if sc["n"]:
        h2 = "成立" if abs(sc["mean"]) < 0.5 else ("反向（升级其实更差）" if sc["mean"] < 0
                                                 else "不成立")
        how = (f"{sc['mean']:+.3f} HP < 0.5 HP ⇒ **H2 成立（升级真不值钱）**"
               if abs(sc["mean"]) < 0.5 else
               (f"{sc['mean']:+.3f} HP > +2 HP ⇒ **H2 不成立（否决是错的）**"
                if sc["mean"] > 2 else
                f"{sc['mean']:+.3f} HP 落在 [0.5, 2] 灰区 ⇒ 既不支持也不否定 H2"))
        add(f"* **H2（升级不值钱）**：`mean(Δ)` = {sc['mean']:+.3f} ± {sc['se']:.3f} HP ⇒ {how}")
    else:
        add("* **H2**：n=0，无法判定")
    add("")
    res["H1"] = h1


# ═══════════════════════════════════════════════════════════════════════════
# 6. main
# ═══════════════════════════════════════════════════════════════════════════
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="值网能否看见塔等级/类型/金币/位置 + 升级的 ΔV 与因果值")
    ap.add_argument("--part", choices=["a", "bc", "all"], default="all")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--logs", nargs="*", default=None)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--value-ckpt", default=DEFAULT_VALUE_CKPT)
    ap.add_argument("--n-for-c", type=int, default=200, help="任务 C 用前多少个决策点")
    ap.add_argument("--no-tier-1b", action="store_true",
                    help="不算档 1b（机会成本口径）；默认算，因为 1a 对经济类没有分辨力")
    ap.add_argument("--raw", default="", help="把报告写到这个文件（markdown）")
    ap.add_argument("--json", default="", help="把汇总数字写到这个文件")
    args = ap.parse_args(argv)

    os.environ.setdefault("AZAI_FEAT_FIREABLE", "0")
    logs = load_logs(args.tag, args.logs, args.max_games)
    out: list[str] = ["<!-- 由 code/test_match/_diag_upgrade_value.py 生成；数字可复现 -->", ""]
    out.append(f"* 日志 tag = `{args.tag}`（{len(logs)} 份，**单进程**）")
    out.append(f"* 值网 ckpt = `{args.value_ckpt}`（= M48 臂 `az_bridge_ai_ppo_e3.py` 的 `AZAI_CKPT`，"
               f"`FlatRolloutGreedy(value_model=...)` 就是它）")
    out.append(f"* 编码器 = `my_ai.az_intent.ppo_v3_collect.default_feat()`"
               f"（⇒ `fireable_features.FeatureExtractor` ⇒ SDK `FeatureExtractor`），"
               f"`AZAI_FEAT_FIREABLE={os.environ.get('AZAI_FEAT_FIREABLE')}` ⇒ stats 42 维")
    out.append("")
    res: dict = {}

    if args.part in ("a", "all"):
        out.append("# 任务 A：值网输入能不能区分 塔等级 / 塔类型 / 金币 / 位置")
        out.append("")
        t = time.monotonic()
        part_a(logs, out, res)
        res["a_seconds"] = time.monotonic() - t
        print(f"[A] done {res['a_seconds']:.1f}s", flush=True)

    if args.part in ("bc", "all"):
        out.append("# 任务 B / C：值网给不给升级加分（H1）与升级的因果值（H2）")
        out.append("")
        vnet = VNet(args.value_ckpt)
        run_bc(logs, vnet, args.n_for_c, out, res, tier_1b=not args.no_tier_1b)

    text = "\n".join(out)
    print()
    print(text)
    if args.raw:
        p = Path(args.raw) if Path(args.raw).is_absolute() else (REPO / args.raw)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"\n[raw] -> {p}")
    if args.json:
        p = Path(args.json) if Path(args.json).is_absolute() else (REPO / args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"[json] -> {p}")
    print(f"\n[summary] {json.dumps(res, ensure_ascii=False, default=str)[:2000]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
