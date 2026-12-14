#!/usr/bin/env python3
"""`replay_min_ai.py` —— 毫秒级规则 AI，**只用来造回放语料**（不参与任何正式评测）。

## 为什么需要它
冠军 magica / 亚军 cpp_lure_v4 每步 0.3-3 s，一局 5-20 min；`rv4_pkg` 也不快（~0.35 s/步，一局 ~2 min）。
造几百局语料（shard 的 256 局/帧 要 256 局**不同**对局才测得出真实压缩率）必须更快。

这个 AI 每步 < 1 ms：它在自己进程里维护一份**同一个 C++ 引擎**（`GameStateFacade`），用引擎的
clone-free 合法性检查 `can_apply_operation`（内部 `can_apply_dry`）逐条筛候选 ⇒
① 绝不发非法操作（严格模式下非法 = 判负、对局作废），② 覆盖 build / upgrade / downgrade /
4 种超武 / 2 种基地升级。一局 ~250-320 回合约 7-10 s。

⚠️ 它是"我方 vs 我方"的一种：双方都走**官方协议**、由 `match_via_sdk.py` 的**真 C++ 引擎**裁判，
产出的是真对局（真 `ops_history`、真终局），只是棋力没有意义。

## 金币的支出顺序（踩过的坑，别再改回去）
建塔 15/30/45/90/135/270/405…（`tower_build_cost_for_count`）指数增长，升级 60/200，基地 200/250，
超武 90/135/60/60。**超武优先**会把金币每回合抽干 ⇒ 金币永远到不了 200 ⇒ 一局只剩 ~30 个超武 op、
没有建塔/升级（实测）。所以顺序是：超武（每 4 回合才考虑一次）→ 基地升级 → 建塔 → 升级 → 降级。

## 协议（`docs/protocol_ai_spec.md`）
- stdin/stdout 都是 **4 字节大端长度前缀 + utf-8 文本**；先手方"先写后读"，后手方"先读后写"。
- 收到 `"<player> <seed>\\n"` 开始；每回合收对手操作块、发自己的操作块；回合推进后收局面文本。

## 本地引擎同步（关键）
裁判的应用顺序是 **p0 的列表 → p1 的列表 → advance_round**（`match_via_sdk.py:815-837`），
本地按同样顺序 apply 就能与裁判逐位一致。每回合还拿收到的局面文本对一次
`round / 塔数 / 金币`，不一致就打 `SYNC-MISMATCH`（正常应恒为 0；本次语料实测 0）。
"""
from __future__ import annotations

import os
import random
import struct
import sys
from pathlib import Path

# ── 引导：拿 C++ 引擎 + 地图常量（裁判进程不会替子进程设这些）────────────────────
REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "Ant-Game", REPO / "code", REPO / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
try:
    os.add_dll_directory(str(REPO / "code" / "cpp_engine"))
except (AttributeError, OSError):
    pass

# stdout 是二进制协议通道：先留出 raw buffer，再把 print 全部拐到 stderr。
_PROTO_OUT = sys.stdout.buffer
sys.stdout = sys.stderr


def log(msg: str) -> None:
    sys.stderr.write(f"[replay_min_ai] {msg}\n")
    sys.stderr.flush()


try:
    from SDK.utils.constants import HIGHLAND_CELLS, PLAYER_BASES  # noqa: E402
    from my_ai.az_intent.game_state_facade import GameStateFacade  # noqa: E402
except Exception as exc:  # noqa: BLE001
    log(f"FATAL 引导失败: {type(exc).__name__}: {exc}")
    raise

#: 一级塔（BASIC=0）可选的升级目标；1 级塔（族 t）升成 10*t+{1,2,3}；2 级塔不能再升。
FIRST_UPGRADE_TARGETS = (1, 2, 3, 4)

#: 语料覆盖用：`REPLAY_MIN_AI_FOCUS=base|emp` ⇒ 专门去打那两种冷门 op（平时它们很稀有）。
FOCUS = os.environ.get("REPLAY_MIN_AI_FOCUS", "").strip().lower()


class Op:
    """`GameStateFacade.apply_operation_list` 只需要 `.op_type/.arg0/.arg1` 三个属性。"""

    __slots__ = ("op_type", "arg0", "arg1")

    def __init__(self, op_type: int, arg0: int = -1, arg1: int = -1):
        self.op_type = int(op_type)
        self.arg0 = int(arg0)
        self.arg1 = int(arg1)


def op_tokens(op: Op) -> list[int]:
    """与 `Operation.to_protocol_tokens()` **逐条相同**（2 token 只有 downgrade，1 token 只有基地升级）。"""
    t = int(op.op_type)
    if t in (11, 12, 21, 22, 23, 24):
        return [t, int(op.arg0), int(op.arg1)]
    if t == 13:
        return [t, int(op.arg0)]
    return [t]


# ── 协议 I/O ──────────────────────────────────────────────────────────────────
def send_ops(ops: list[Op]) -> None:
    lines = [str(len(ops))]
    lines.extend(" ".join(str(v) for v in op_tokens(o)) for o in ops)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    _PROTO_OUT.write(struct.pack(">I", len(data)) + data)
    _PROTO_OUT.flush()


def recv_line() -> str | None:
    raw = sys.stdin.buffer.readline()
    if not raw:
        return None
    return raw.decode("utf-8", errors="replace").rstrip("\r\n")


def read_ops() -> list[list[int]] | None:
    head = recv_line()
    if head is None:
        return None
    n = int(head.strip())
    out: list[list[int]] = []
    for _ in range(n):
        ln = recv_line()
        if ln is None:
            return None
        parts = [int(x) for x in ln.split()]
        if parts:
            out.append(parts)
    return out


def read_state() -> dict | None:
    """只解析够做同步校验的字段（局面本身以本地引擎为准）。"""
    line = recv_line()
    if line is None:
        return None
    st = {"round": int(line.strip())}
    st["towers"] = int(recv_line().strip())
    for _ in range(st["towers"]):
        recv_line()
    ants = int(recv_line().strip())
    for _ in range(ants):
        recv_line()
    st["coins"] = [int(x) for x in recv_line().split()[:2]]
    recv_line()                                   # 基地 6 个数
    for _ in range(int(recv_line().strip())):      # 超武冷却行数（恒 2）
        recv_line()
    for _ in range(int(recv_line().strip())):      # 存活效果数
        recv_line()
    return st


# ── 决策 ─────────────────────────────────────────────────────────────────────
def _best_ant_cell(st, player: int) -> tuple[tuple[int, int] | None, int]:
    """敌人最密集的格子（3x3 窗口近似；位置合法性由引擎再验）。"""
    enemy = [a for a in st.ants if int(a.player) != player]
    best, best_n = None, 0
    for a in enemy:
        n = sum(1 for b in enemy
                if abs(int(b.x) - int(a.x)) <= 3 and abs(int(b.y) - int(a.y)) <= 3)
        if n > best_n:
            best, best_n = (int(a.x), int(a.y)), n
    return best, best_n


def decide(st, player: int, rnd: int, rng: random.Random) -> list[Op]:
    ops: list[Op] = []
    pending: list[Op] = []

    def ok(t: int, a0: int = -1, a1: int = -1) -> bool:
        if len(ops) >= 4:
            return False
        op = Op(t, a0, a1)
        try:
            good = bool(st.can_apply_operation(player, op, pending=pending))
        except Exception as exc:  # noqa: BLE001  检查器坏了就放弃这条（绝不猜）
            log(f"can_apply 异常 {type(exc).__name__}: {exc}")
            return False
        if good:
            pending.append(op)
            ops.append(op)
        return good

    my_towers = st.towers_of(player)
    coins = int(st.coins[player])
    cd = st.weapon_cooldowns[player]
    cell, crowd = _best_ant_cell(st, player)

    # ── 覆盖模式（只用于造语料，保证 22/31/32 这些冷门 op 在 verification 集里出现）──
    if FOCUS == "base":
        b = st.bases[player]
        if int(b.generation_level) < 2:
            ok(31)
        elif int(b.ant_level) < 2:
            ok(32)
        return ops
    if FOCUS == "emp":
        if cell is not None and int(cd[2]) == 0 and coins >= 135:
            ok(22, cell[0], cell[1])
        if cell is not None and int(cd[1]) == 0 and coins >= 90:
            ok(21, cell[0], cell[1])
        if len(my_towers) < 10 and rng.random() < 0.5:
            cost = int(st.build_tower_cost(len(my_towers)))
            if coins >= cost + 140:
                occupied = {(int(t.x), int(t.y)) for t in st.towers}
                bx, by = PLAYER_BASES[player]
                for c in sorted((c for c in HIGHLAND_CELLS[player] if c not in occupied),
                                key=lambda c: (abs(c[0] - bx) + abs(c[1] - by), c))[:8]:
                    if ok(11, c[0], c[1]):
                        break
        return ops

    # ② 超武：每 4 回合考虑一次（**不能每回合**，否则金币永远攒不到基地升级的 200）
    if rnd % 4 == 0 and cell is not None:
        if int(cd[1]) == 0 and coins >= 90:
            ok(21, cell[0], cell[1])                  # LIGHTNING_STORM
        if int(cd[2]) == 0 and coins >= 135 and crowd >= 3:
            ok(22, cell[0], cell[1])                  # EMP_BLASTER
    if rnd % 11 == 0 and cell is not None:
        if int(cd[3]) == 0 and coins >= 60:
            ok(23, cell[0], cell[1])                  # DEFLECTOR
        if int(cd[4]) == 0 and coins >= 60:
            ok(24, cell[0], cell[1])                  # EMERGENCY_EVASION

    # ① 基地升级：200 / 250（一回合最多一次，引擎里 camp_upgraded_flag）
    b = st.bases[player]
    if int(b.generation_level) < 2:
        ok(31)
    elif int(b.ant_level) < 2:
        ok(32)

    # ③ 建塔：自己的高地空格，优先离基地近的
    if len(my_towers) < 10 and rng.random() < 0.8:
        cost = int(st.build_tower_cost(len(my_towers)))
        if coins >= cost:
            occupied = {(int(t.x), int(t.y)) for t in st.towers}
            bx, by = PLAYER_BASES[player]
            cells = sorted((c for c in HIGHLAND_CELLS[player] if c not in occupied),
                           key=lambda c: (abs(c[0] - bx) + abs(c[1] - by), c))
            for c in cells[:8]:
                if ok(11, c[0], c[1]):
                    break

    # ④ 升级：0 级 → 1..4 之一；1 级 → 10*t+{1,2,3}；2 级不能再升
    if my_towers and rng.random() < 0.6:
        cands = [t for t in my_towers if int(t.level) < 2]
        rng.shuffle(cands)
        for t in cands[:3]:
            tt, lvl = int(t.tower_type), int(t.level)
            if lvl == 0:
                targets = FIRST_UPGRADE_TARGETS
            elif lvl == 1:
                fam = tt // 10 if tt >= 10 else tt
                targets = tuple(10 * fam + v for v in (1, 2, 3))
            else:
                continue
            hit = False
            for tgt in targets:
                if ok(12, int(t.tower_id), tgt):
                    hit = True
                    break
            if hit:
                break

    # ⑤ 降级：覆盖 op 类型（顺带制造一点操作量波动）
    if rnd % 17 == 0 and my_towers:
        hi = [t for t in my_towers if int(t.level) >= 1]
        if hi:
            rng.shuffle(hi)
            ok(13, int(hi[0].tower_id))

    return ops


def main() -> int:
    init = recv_line()
    if init is None:
        log("没收到 init 行")
        return 1
    player, seed = (int(x) for x in init.split())
    rng = random.Random((seed * 2 + player) * 7919 + 13)
    log(f"player={player} seed={seed}")

    g = GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=False)
    rounds = 0
    sync_bad = 0
    try:
        while True:
            if player == 0:
                ops = decide(g, player, rounds, rng)
                send_ops(ops)
                opp = read_ops()
                if opp is None:
                    break
                g.apply_operation_list(0, ops)
                g.apply_operation_list(1, [_op_from_tokens(t) for t in opp])
                g.advance_round()
            else:
                opp = read_ops()
                if opp is None:
                    break
                ops = decide(g, player, rounds, rng)
                send_ops(ops)
                g.apply_operation_list(0, [_op_from_tokens(t) for t in opp])
                g.apply_operation_list(1, ops)
                g.advance_round()
            st = read_state()
            if st is None:
                break
            rounds += 1
            # 同步校验：本地引擎 vs 裁判局面文本
            if (st["round"] != int(g.round_index) or st["towers"] != len(g.towers)
                    or st["coins"][player] != int(g.coins[player])):
                sync_bad += 1
                if sync_bad <= 5:
                    log(f"SYNC-MISMATCH round={rounds} text=(r{st['round']},t{st['towers']},"
                        f"c{st['coins']}) local=(r{int(g.round_index)},t{len(g.towers)},"
                        f"c{int(g.coins[player])})")
            if rounds % 100 == 0:
                log(f"round={rounds} coins={int(g.coins[player])} towers={len(g.towers)} "
                    f"hp={int(g.bases[player].hp)}")
    except BrokenPipeError:
        pass
    log(f"结束 rounds={rounds} sync_bad={sync_bad}")
    return 0


def _op_from_tokens(t: list[int]) -> Op:
    if len(t) >= 3:
        return Op(t[0], t[1], t[2])
    if len(t) == 2:
        return Op(t[0], t[1], -1)
    return Op(t[0], -1, -1)


if __name__ == "__main__":
    raise SystemExit(main())
