"""冒烟：fireable（"现在能不能执行"）特征脚手架 —— docs/fireable_features_20261107.md

实现方式：**不碰 Ant-Game 子模块**，`my_ai.fireable_features` 在 SDK 原版
`FeatureExtractor` 之上包一层（子类 + 显式包装函数），追加 24 维 fireable。

验证 6 件事（任何一条失败 ⇒ 非零退出）：

0. **子模块干净**：`Ant-Game` 子模块 `git status` 无改动，且
   `SDK.utils.features` 里**没有** fireable 相关名字（证明我们没改它）。
1. **关开关逐位不变**：`AZAI_FEAT_FIREABLE` 关时，我们的包装 `encode_stats`
   与 SDK 原版 `FeatureExtractor.encode_stats` **逐位相同**，且仍是 42 维。
2. **开=1/2 语义正确**：42→66 维；24 维 fireable 在定向局面（金币 89/90、冷却
   0/45、1 级塔升 3 级目标、EMP 区域）上取到预期值；显式包装函数与子类结果一致；
   `append_fireable` 幂等（重复包装不会变 90 维）。
3. **口径核对**：模式 1（0/1）与 ``decoder.make_class_mask(intent_decoding=False)``
   的差异**只允许"我们更严"**（引擎真实费用 / EMP），不允许我们比掩码更宽。
4. **表不漂移**：`FIREABLE_CHANNEL_TO_TOWER` 与 `decoder.CHANNEL_TO_TOWER_TYPE` 相等。
5. **网络 forward/backward 不崩**：42 维旧模型照常；66 维新模型 forward 有限、
   反向梯度有限（fireable 那 24 列有梯度通路）。

用法：
    python code/test_match/smoke_fireable_features.py
    python code/test_match/smoke_fireable_features.py --verbose
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in [_REPO / "code", _REPO / "Ant-Game", _REPO / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from SDK.backend import GameState  # noqa: E402
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import (  # noqa: E402
    HIGHLAND_CELLS,
    LEVEL2_TOWER_UPGRADE_COST,
    LEVEL3_TOWER_UPGRADE_COST,
    PLAYER_BASES,
    SUPER_WEAPON_STATS,
    TOWER_UPGRADE_TREE,
    OperationType,
    SuperWeaponType,
    TowerType,
)
from SDK.utils import features as sdk_features  # noqa: E402
from SDK.utils.features import FeatureExtractor as BaseFeatureExtractor  # noqa: E402

import torch  # noqa: E402

from my_ai import decoder  # noqa: E402
from my_ai import fireable_features as ff  # noqa: E402
from my_ai.fireable_features import (  # noqa: E402
    FeatureExtractor,
    append_fireable,
    encode_observation_with_fireable,
    encode_stats_with_fireable,
    fireable_features,
)
from my_ai.network import AntWarNetwork  # noqa: E402

MAX_ACTIONS = 96
COINS = (0, 15, 30, 45, 59, 60, 89, 90, 135, 200, 260)
VERBOSE = False


def _env(mode: str | None) -> None:
    """Set/clear the encoder switch (per-call env read, no module reload needed)."""
    if mode is None:
        os.environ.pop("AZAI_FEAT_FIREABLE", None)
    else:
        os.environ["AZAI_FEAT_FIREABLE"] = mode


def check_submodule_clean() -> None:
    """[0] 子模块必须完全干净，且 SDK 里不能出现 fireable 的实现。"""
    print("\n[0] 子模块干净性：Ant-Game 无改动，SDK 不含 fireable 实现")
    proc = subprocess.run(
        ["git", "-C", str(_REPO / "Ant-Game"), "status", "--porcelain"],
        capture_output=True, text=True, encoding="utf-8",
    )
    if proc.returncode != 0:
        raise SystemExit(f"[smoke] 读不到 Ant-Game 子模块状态：{proc.stderr}")
    dirty = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert not dirty, f"Ant-Game 子模块有未提交改动：{dirty[:5]}"
    head = subprocess.run(
        ["git", "-C", str(_REPO / "Ant-Game"), "rev-parse", "HEAD"],
        capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()
    link = subprocess.run(
        ["git", "-C", str(_REPO), "ls-files", "-s", "Ant-Game"],
        capture_output=True, text=True, encoding="utf-8",
    ).stdout.split()
    link_sha = link[1] if len(link) >= 2 else "?"
    assert head == link_sha, f"子模块 HEAD {head} != 主仓库 index 里的 gitlink {link_sha}（先 git add Ant-Game）"
    for name in ("fireable_features", "fireable_mode", "FIREABLE_DIM"):
        assert not hasattr(sdk_features, name), f"子模块 SDK 里出现了 {name}（不该改子模块）"
    print(f"    Ant-Game 干净（HEAD={head[:8]}），SDK.utils.features 无 fireable 名字")


# ─── 局面生成 ────────────────────────────────────────────────────────────────

def _scripted_ops(state, player: int, rng: np.random.Generator) -> list[Operation]:
    """Deterministic-ish heuristic driver: lightning / build / upgrade / base."""
    ops: list[Operation] = []
    coins = int(state.coins[player])

    if (state.weapon_cooldowns[player, SuperWeaponType.LIGHTNING_STORM] == 0
            and coins >= SUPER_WEAPON_STATS[SuperWeaponType.LIGHTNING_STORM].cost):
        bx, by = PLAYER_BASES[1 - player]
        op = Operation(OperationType.USE_LIGHTNING_STORM, int(bx), int(by))
        if state.can_apply_operation(player, op):
            ops.append(op)

    if (state.tower_count(player) < 3
            and coins >= state.build_tower_cost(state.tower_count(player))):
        for (x, y) in HIGHLAND_CELLS[player]:
            op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
            if state.can_apply_operation(player, op):
                ops.append(op)
                break

    for tower in state.towers_of(player):
        children = TOWER_UPGRADE_TREE.get(tower.tower_type, ())
        if not children:
            continue
        target = children[int(rng.integers(len(children)))]
        op = Operation(OperationType.UPGRADE_TOWER, tower.tower_id, int(target))
        if state.can_apply_operation(player, op):
            ops.append(op)
            break

    if coins >= 200 and int(state.bases[player].generation_level) < 2:
        op = Operation(OperationType.UPGRADE_GENERATION_SPEED)
        if state.can_apply_operation(player, op):
            ops.append(op)

    return ops[:3]


def _coin_mutants(state, player: int, tag: str) -> list[tuple]:
    """Same board, many (coins, cooldown) combos — this is where fireable lives."""
    out = []
    for coins in COINS:
        for cd in (0, 45):
            st = state.clone()
            st.coins[player] = coins
            for weapon in (SuperWeaponType.LIGHTNING_STORM, SuperWeaponType.EMP_BLASTER,
                           SuperWeaponType.DEFLECTOR, SuperWeaponType.EMERGENCY_EVASION):
                st.weapon_cooldowns[player, weapon] = cd
            out.append((st, player, f"{tag}|c{coins}|cd{cd}"))
    return out


def build_states() -> list[tuple]:
    states: list[tuple] = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        st = GameState.initial(seed)
        for player in (0, 1):
            states.append((st.clone(), player, f"seed{seed}/init"))
            states.extend(_coin_mutants(st, player, f"seed{seed}/init"))
        for r in range(70):
            for player in (0, 1):
                if st.terminal:
                    break
                st.apply_operation_list(player, _scripted_ops(st, player, rng))
            if st.terminal:
                break
            st.advance_round()
            if r % 10 == 0:
                for player in (0, 1):
                    states.append((st.clone(), player, f"seed{seed}/r{r}"))
                    states.extend(_coin_mutants(st, player, f"seed{seed}/r{r}"))
    # 终局/近终局局面也过一遍（terminal 时 weapon cd 等字段仍在）；另外补 3 个
    # **定向**状态，让口径核对的差异分类一定各出现一次：
    #   ① 只有 1 级塔 + 60 币 ⇒ 掩码按当前塔取费(60)说能升 3 级目标，引擎要 200；
    #   ② 敌方 EMP 盖住唯一塔 ⇒ 掩码不看 EMP，我们看。
    st = _fresh_state(60, 0, seed=101)
    tower = _build(st, 0)
    st.coins[0] = 60
    assert st.can_apply_operation(0, Operation(OperationType.UPGRADE_TOWER,
                                               tower.tower_id, int(TowerType.HEAVY)))
    st.apply_operation_list(0, [Operation(OperationType.UPGRADE_TOWER,
                                         tower.tower_id, int(TowerType.HEAVY))])
    st.coins[0] = 60
    states.append((st.clone(), 0, "directed/heavy60"))

    st = _fresh_state(60, 0, seed=102)
    tower = _build(st, 0)
    st.coins[1] = 135
    st.weapon_cooldowns[1, SuperWeaponType.EMP_BLASTER] = 0
    emp = Operation(OperationType.USE_EMP_BLASTER, tower.x, tower.y)
    assert st.can_apply_operation(1, emp)
    st.apply_operation_list(1, [emp])
    st.coins[0] = 60
    states.append((st.clone(), 0, "directed/emp"))
    return states


def _fresh_state(coins: int, player: int = 0, seed: int = 11):
    st = GameState.initial(seed)
    st.coins[player] = coins
    for weapon in (SuperWeaponType.LIGHTNING_STORM, SuperWeaponType.EMP_BLASTER,
                   SuperWeaponType.DEFLECTOR, SuperWeaponType.EMERGENCY_EVASION):
        st.weapon_cooldowns[player, weapon] = 0
    return st


def _build(state, player: int, index: int = 0):
    x, y = HIGHLAND_CELLS[player][index]
    op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
    assert state.can_apply_operation(player, op), "probe build failed"
    state.apply_operation_list(player, [op])
    return state.towers_of(player)[-1]


def probe_basic(states: list[tuple], checks: list[str]) -> None:
    """Directed probes for the 24-dim semantics (mode 1 and mode 2)."""

    def ok(cond: bool, msg: str) -> None:
        if not cond:
            checks.append("FAIL: " + msg)
            print(f"[probe] FAIL {msg}")
        elif VERBOSE:
            print(f"[probe] ok   {msg}")

    # ── 闪电 17：coins 89/90、cd 0/45 ───────────────────────────────────────
    st = _fresh_state(89)
    ok(fireable_features(st, 0, 1)[17] == 0.0, "coins=89 cd=0 → 闪电 fireable=0")
    ok(0.0 < fireable_features(st, 0, 2)[17] < 1.0,
       "coins=89 cd=0 → 闪电 margin 在 (0,1)（1-c 缺口）")
    st = _fresh_state(90)
    ok(fireable_features(st, 0, 1)[17] == 1.0, "coins=90 cd=0 → 闪电 fireable=1")
    ok(fireable_features(st, 0, 2)[17] == 1.0, "coins=90 cd=0 → 闪电 margin=1.0（刚好够）")
    st = _fresh_state(200)
    ok(fireable_features(st, 0, 2)[17] == 2.0, "coins=200 cd=0 → 闪电 margin=2.0（封顶）")
    st = _fresh_state(90)
    for weapon in (SuperWeaponType.LIGHTNING_STORM, SuperWeaponType.EMP_BLASTER,
                   SuperWeaponType.DEFLECTOR, SuperWeaponType.EMERGENCY_EVASION):
        st.weapon_cooldowns[0, weapon] = 45
    ok(fireable_features(st, 0, 1)[17] == 0.0, "coins=90 cd=45 → 闪电 fireable=0")
    ok(fireable_features(st, 0, 2)[17] == 0.0, "coins=90 cd=45 → 闪电 margin=0（结构不可用）")
    ok(fireable_features(st, 0, 2)[18] == 0.0, "cd=45 → EMP margin=0")

    # ── HOLD 23 恒 1；降级 16 只看有没有塔 ─────────────────────────────────
    st = _fresh_state(0)
    ok(fireable_features(st, 0, 1)[23] == 1.0, "HOLD 恒 fireable=1")
    ok(fireable_features(st, 0, 2)[23] == 1.0, "HOLD 恒 margin=1")
    ok(fireable_features(st, 0, 1)[16] == 0.0, "无塔 → 降级=0")
    st.coins[0] = 15
    _build(st, 0)
    ok(fireable_features(st, 0, 1)[16] == 1.0, "有塔 → 降级=1")

    # ── 建塔(类 0)：费用随塔数涨；类 1-15 不会因为"能建 BASIC"而亮 ────────
    st = _fresh_state(14)
    ok(fireable_features(st, 0, 1)[0] == 0.0, "coins=14 → 建塔(15)=0")
    st.coins[0] = 15
    ok(fireable_features(st, 0, 1)[0] == 1.0, "coins=15 → 建塔(15)=1")
    ok(fireable_features(st, 0, 1)[1] == 0.0, "空场：升级类 1 无塔可升 → 0（掩码会因建塔路径亮）")
    st.coins[0] = 100
    for _ in range(3):
        _build(st, 0, st.tower_count(0))
    # 建造价 15,30,45,90,135...（引擎 15·3^(n//2)·2^(n%2)，README 的 15·2^i 已过时）
    st.coins[0] = 89
    ok(fireable_features(st, 0, 1)[0] == 0.0, "3 塔时建塔费=90：coins=89 → 0")
    st.coins[0] = 90
    ok(fireable_features(st, 0, 1)[0] == 1.0, "3 塔时建塔费=90：coins=90 → 1")

    # ── 升级：BASIC→HEAVY 60；HEAVY→HEAVY_PLUS 200（口径关键点） ──────────
    st = _fresh_state(60)
    tower = _build(st, 0)
    st.coins[0] = 59
    ok(fireable_features(st, 0, 1)[1] == 0.0, "BASIC→HEAVY 需 60：coins=59 → 0")
    ok(fireable_features(st, 0, 2)[1] < 1.0, "BASIC→HEAVY 需 60：coins=59 → margin<1")
    st.coins[0] = 60
    ok(fireable_features(st, 0, 1)[1] == 1.0, "BASIC→HEAVY 需 60：coins=60 → 1")
    st.coins[0] = 200
    ok(fireable_features(st, 0, 1)[2] == 0.0,
       "只有 BASIC 在场：升 HEAVY_PLUS=0（缺 HEAVY 父级，直接父级口径）")
    st.coins[0] = 60
    op = Operation(OperationType.UPGRADE_TOWER, tower.tower_id, int(TowerType.HEAVY))
    assert st.can_apply_operation(0, op), "probe upgrade failed"
    st.apply_operation_list(0, [op])
    tower = st.towers_of(0)[0]
    ok(int(tower.tower_type) == int(TowerType.HEAVY), "probe：塔已升到 HEAVY")
    ok(fireable_features(st, 0, 1)[2] == 0.0,
       "HEAVY→HEAVY_PLUS 引擎要 200：coins=60 → fireable=0（掩码按当前塔取 60 会说 1）")
    st.coins[0] = 200
    ok(fireable_features(st, 0, 1)[2] == 1.0, "HEAVY→HEAVY_PLUS 需 200：coins=200 → 1")

    # ── EMP 区域：禁升/禁降（建塔只影响类 0；decoder 掩码仍会亮） ─────────
    st = _fresh_state(15)
    tower = _build(st, 0)
    st.coins[0] = 60
    ok(fireable_features(st, 0, 1)[1] == 1.0, "EMP 前：BASIC→HEAVY 可升")
    st.coins[1] = 135
    st.weapon_cooldowns[1, SuperWeaponType.EMP_BLASTER] = 0
    emp = Operation(OperationType.USE_EMP_BLASTER, tower.x, tower.y)
    assert st.can_apply_operation(1, emp), "probe EMP failed"
    st.apply_operation_list(1, [emp])
    for ch in range(1, 16):
        ok(fireable_features(st, 0, 1)[ch] == 0.0,
           f"EMP 覆盖唯一塔：升级类 {ch} fireable=0")
    ok(fireable_features(st, 0, 1)[16] == 0.0, "EMP 覆盖唯一塔：降级=0")
    ok(fireable_features(st, 0, 1)[0] == 1.0, "EMP 只盖住塔，别处还能建塔 → 类 0=1")
    ok(decoder.make_class_mask(st, 0, intent_decoding=False)[1],
       "EMP 覆盖时 decoder 掩码仍认为类 1 合法（走建塔路径；我们更严，差异①③）")

    # ── 基地升级 21/22：两条线都是 200（1→2）、250（2→3） ─────────────────
    st = _fresh_state(200)
    f1, f2 = fireable_features(st, 0, 1), fireable_features(st, 0, 2)
    ok(f1[21] == 1.0 and f1[22] == 1.0, "coins=200：基地两条升级线都=1（1→2 都是 200）")
    ok(f2[21] == 1.0 and f2[22] == 1.0, "coins=200：margin 都=1.0（刚好够）")
    st.coins[0] = 199
    ok(fireable_features(st, 0, 1)[21] == 0.0, "coins=199：基地升产速=0")
    st = _fresh_state(200)
    st.bases[0].generation_level = 1
    ok(fireable_features(st, 0, 1)[21] == 0.0, "产速 2→3 要 250：coins=200 → 0")
    ok(fireable_features(st, 0, 2)[21] < 1.0, "产速 2→3 要 250：coins=200 → margin<1")
    st.bases[0].generation_level = 2
    ok(fireable_features(st, 0, 1)[21] == 0.0, "基地产速满级 → 21=0")


# ─── 对照与统计 ──────────────────────────────────────────────────────────────

def _decoder_upgrade_cost(tower_type: TowerType) -> int:
    if tower_type in (TowerType.BASIC, TowerType.HEAVY, TowerType.QUICK,
                      TowerType.MORTAR, TowerType.PRODUCER):
        return LEVEL2_TOWER_UPGRADE_COST
    return LEVEL3_TOWER_UPGRADE_COST


def _emp_active(state, player: int) -> bool:
    return any(
        effect.weapon_type == SuperWeaponType.EMP_BLASTER and effect.player != player
        for effect in state.active_effects
    )


def _decoder_build_path(state, player: int) -> bool:
    """The build action make_position_masks records on **every** class 0-15."""
    my_cells = {(t.x, t.y) for t in state.towers_of(player)}
    if all(cell in my_cells for cell in HIGHLAND_CELLS[player]):
        return False
    return int(state.coins[player]) >= state.build_tower_cost(state.tower_count(player))


def compare_with_decoder_mask(states: list[tuple]) -> None:
    print("\n[3] 口径核对：fireable(模式1) vs decoder.make_class_mask(intent_decoding=False)")
    n_mask = n_fire = n_diff = 0
    n_we_vs_mask_wider = 0
    reasons = {"emp": 0, "upgrade_cost": 0, "mask_wide": 0, "other": 0}
    examples: list[str] = []
    for st, player, tag in states:
        mask = decoder.make_class_mask(st, player, intent_decoding=False)
        fire = fireable_features(st, player, 1)
        n_mask += int(mask.sum())
        n_fire += int(fire.sum())
        emp = _emp_active(st, player)
        coins = int(st.coins[player])
        build_path = _decoder_build_path(st, player)
        for ch in range(24):
            m, f = bool(mask[ch]), bool(fire[ch] >= 1.0)
            if m == f:
                continue
            n_diff += 1
            if f and not m:  # 我们不该比掩码更宽
                n_we_vs_mask_wider += 1
                if len(examples) < 8:
                    examples.append(f"{tag} ch{ch}: fire=1 mask=0（不应出现）")
                continue
            # mask=1 & fire=0：必须是 EMP / 升级真实费用 / 掩码更宽
            # （建塔路径记在 1-15 类，或允许"朝目标走中间步"）
            possible: list[str] = []
            if emp:
                possible.append("emp")
            if 1 <= ch <= 15:
                target = decoder.CHANNEL_TO_TOWER_TYPE[ch]
                for tower in st.towers_of(player):
                    step = decoder.upgrade_step(tower.tower_type, target)
                    if (step is not None
                            and coins < st.upgrade_tower_cost(step)
                            and coins >= _decoder_upgrade_cost(tower.tower_type)):
                        possible.append("upgrade_cost")
                        break
                if build_path:
                    possible.append("mask_wide")
                else:
                    for tower in st.towers_of(player):
                        step = decoder.upgrade_step(tower.tower_type, target)
                        if step is not None and coins >= st.upgrade_tower_cost(step):
                            possible.append("mask_wide")
                            break
            reason = possible[0] if possible else "other"
            if reason == "other" and len(examples) < 8:
                examples.append(f"{tag} ch{ch}: mask=1 fire=0 coins={coins}")
            reasons[reason] += 1
    print(f"    状态 {len(states)} 个；mask 平均亮 {n_mask / len(states):.2f} 类，"
          f"fire 平均亮 {n_fire / len(states):.2f} 类；不一致 {n_diff} 处")
    print(f"    差异分类（都是「我们更严」）：EMP={reasons['emp']}，"
          f"升级真实费用={reasons['upgrade_cost']}，"
          f"掩码更宽(建塔记在1-15/中间步)={reasons['mask_wide']}，其他={reasons['other']}")
    for line in examples:
        print("      ·", line)
    assert n_we_vs_mask_wider == 0, f"fireable 比 decoder 掩码更宽 {n_we_vs_mask_wider} 次"
    assert reasons["other"] == 0, f"有 {reasons['other']} 处差异无法解释（不该发生）"


def consistency_and_stats(states: list[tuple]) -> None:
    print("\n[2] 语义一致性 & 逐类点亮频率（模式1 vs 模式2）")
    assert ff.FIREABLE_DIM == 24
    worst = 0.0
    for st, player, _tag in states:
        f1 = fireable_features(st, player, 1)
        f2 = fireable_features(st, player, 2)
        assert np.all(f2 >= 0.0) and np.all(f2 <= 2.0), "margin 越界"
        assert np.all(f1 == (f2 >= 1.0).astype(np.float32)), "模式2 的 (v>=1) 应等于模式1"
        worst = max(worst, float(np.max(np.abs(f1 - (f2 >= 1.0)))))
    print(f"    mode2∈[0,2] 且 (mode2>=1)==mode1：全部 {len(states)} 个状态通过"
          f"（最大偏差 {worst:.1e}）")
    counts = np.zeros(24)
    for st, player, _tag in states:
        counts += fireable_features(st, player, 1)
    names = {17: "闪电", 18: "EMP", 19: "偏转", 20: "急避", 16: "降级",
             21: "升产速", 22: "升产蚁", 23: "HOLD"}
    for ch in range(16):
        names[ch] = ("建塔→" if ch == 0 else "升级→") + ff.FIREABLE_CHANNEL_TO_TOWER[ch].name
    print("    class: 点亮率")
    for ch in range(24):
        print(f"      {ch:>2} {names[ch]:<18} {counts[ch] / len(states):6.1%}")


def check_tables() -> None:
    print("\n[4] 表不漂移")
    assert ff.FIREABLE_CHANNEL_TO_TOWER == decoder.CHANNEL_TO_TOWER_TYPE, \
        "FIREABLE_CHANNEL_TO_TOWER 与 decoder.CHANNEL_TO_TOWER_TYPE 不一致"
    reachable = {child for children in TOWER_UPGRADE_TREE.values() for child in children}
    for ch in range(1, 16):
        target = ff.FIREABLE_CHANNEL_TO_TOWER[ch]
        assert target in reachable, f"类 {ch} 的目标 {target} 不是任何塔的直接子节点"
    print("    24 类映射表与 decoder 相等；类 1-15 的目标都在 TOWER_UPGRADE_TREE 里")


def check_bit_identical(states: list[tuple], base: BaseFeatureExtractor) -> None:
    print("\n[1] 关开关：包装后的 encode_stats 与 SDK 原版逐位相同")
    _env(None)
    feat = FeatureExtractor(max_actions=MAX_ACTIONS)
    n_bad = 0
    for st, player, tag in states:
        new = feat.encode_stats(st, player)
        old = base.encode_stats(st, player)
        assert new.dtype == np.float32 and old.dtype == np.float32
        if new.shape != (42,) or old.shape != (42,):
            raise AssertionError(f"{tag}: shape {new.shape} / {old.shape} != (42,)")
        if not np.array_equal(new, old):
            n_bad += 1
            if n_bad <= 3:
                diff = np.nonzero(new != old)[0]
                print(f"    ✗ {tag}: {len(diff)} 维不同 idx={diff[:8]}")
    print(f"    {len(states)} 个状态 × 42 维，逐位不同 {n_bad} 个")
    assert n_bad == 0, "关开关时 encode_stats 变了（必须逐位不变）"


def check_encoder_on(states: list[tuple]) -> None:
    print("\n[2b] 开开关：42 → 66（24 维追加在末尾）+ 显式包装/幂等")
    feat = FeatureExtractor(max_actions=MAX_ACTIONS)
    base = BaseFeatureExtractor(max_actions=MAX_ACTIONS)
    _env("1")
    for st, player, tag in states[:60]:
        stats = feat.encode_stats(st, player)
        assert stats.shape == (66,), f"{tag}: {stats.shape}"
        fire = fireable_features(st, player, 1)
        assert np.array_equal(stats[42:], fire), f"{tag}: 追加段 != fireable_features"
        obs = feat.encode_observation(st, player, np.zeros(MAX_ACTIONS))
        assert obs["board"].shape == (28, 19, 19)
        assert obs["stats"].shape == (66,)
        assert np.array_equal(obs["stats"][42:], fire)
        # 显式包装（给"手里是 SDK 原版 extractor"的调用点）必须与子类结果一致
        assert np.array_equal(encode_stats_with_fireable(base, st, player), stats), tag
        obs2 = encode_observation_with_fireable(base, st, player, np.zeros(MAX_ACTIONS))
        assert np.array_equal(obs2["stats"], obs["stats"]), tag
        # 幂等：对已经 66 维的结果再包一次不应该变 90 维
        assert np.array_equal(append_fireable(stats, st, player), stats), tag
    _env("2")
    for st, player, tag in states[:60]:
        stats = feat.encode_stats(st, player)
        assert stats.shape == (66,)
        assert np.all(stats[42:] >= 0.0) and np.all(stats[42:] <= 2.0), tag
    _env(None)
    print(f"    模式 1/2：{min(60, len(states))} 个状态 × (子类 + 显式包装 + 幂等) 通过")


def check_network(states: list[tuple]) -> None:
    print("\n[5] 网络：42 维旧模型照常；66 维新模型 forward/backward")
    st, player, _tag = states[0]
    feat = FeatureExtractor(max_actions=MAX_ACTIONS)

    _env(None)
    m42 = AntWarNetwork(num_resblocks=1, num_heads=3, latent_dim=16)
    assert m42.STATS_DIM == 42 and m42.stats_mlp[0].in_features == 42
    obs42 = feat.encode_observation(st, player, np.zeros(MAX_ACTIONS))
    with torch.no_grad():
        out42 = m42(torch.from_numpy(obs42["board"]).unsqueeze(0),
                    torch.from_numpy(obs42["stats"]).unsqueeze(0))
    assert out42["value"].shape == (1, 1) and torch.isfinite(out42["value"]).all()
    print("    42 维：stats_mlp.in_features=42，forward value 有限")

    _env("1")
    m66 = AntWarNetwork(num_resblocks=1, num_heads=3, latent_dim=16)
    assert m66.STATS_DIM == 66 and m66.stats_mlp[0].in_features == 66
    obs66 = feat.encode_observation(st, player, np.zeros(MAX_ACTIONS))
    assert obs66["stats"].shape == (66,)
    board = torch.from_numpy(obs66["board"]).unsqueeze(0)
    stats = torch.from_numpy(obs66["stats"]).unsqueeze(0)
    m66.train()
    out66 = m66(board, stats)
    loss = out66["value"].sum() + out66["head1_logits"].sum() + out66["action_map"].sum()
    loss.backward()
    grad = m66.stats_mlp[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all(), "stats_mlp 梯度非有限"
    assert torch.isfinite(out66["value"]).all()
    print(f"    66 维：forward value={out66['value'].item():+.4f}，"
          f"stats_mlp 梯度有限，fireable 列梯度范数="
          f"{float(grad[:, 42:].abs().sum()):.3e}")

    # encode_stats 宽度必须与网络声明宽度一致（重训时会依赖这条）
    assert feat.encode_stats(st, player).shape[0] == m66.STATS_DIM
    _env(None)


def main() -> None:
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    VERBOSE = args.verbose

    print("=" * 72)
    print("fireable 特征冒烟（docs/fireable_features_20261107.md）")
    print("=" * 72)

    states = build_states()
    print(f"[smoke] 生成 {len(states)} 个局面（3 seeds × 70 回合 × 金币/冷却变异）")

    checks: list[str] = []
    base = BaseFeatureExtractor(max_actions=MAX_ACTIONS)
    check_submodule_clean()
    check_tables()
    check_bit_identical(states, base)
    check_encoder_on(states)
    consistency_and_stats(states)
    probe_basic(states, checks)
    compare_with_decoder_mask(states)
    check_network(states)

    print("\n" + "=" * 72)
    if checks:
        print(f"失败 {len(checks)} 项：")
        for line in checks:
            print("  " + line)
        raise SystemExit(1)
    print("ALL CHECKS PASSED ✔  (关=逐位不变 / 开=forward 正常 / 语义+口径核对)")
    print("=" * 72)


if __name__ == "__main__":
    main()
