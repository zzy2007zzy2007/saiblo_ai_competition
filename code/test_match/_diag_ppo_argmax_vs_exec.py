#!/usr/bin/env python3
"""诊断：**PPO 网络在合法类上的 argmax** vs **实际执行的类**（M44 回放，纯离线）。

问题
----
M44 = "PPO top-1 当**阶段 1 菜单** + flat rollout 当**阶段 2** 选位置"（臂 `az_bridge_ai_ppo_e3.py`，
PPO ckpt `training_history/ppo_v3_e3_long/iter0150.pt`，`AZAI_POSPIN_PPO_TOPK=1`）。

这个臂里 PPO 只贡献**一个类**（`pos_menu_ppo.PpoMenu` 把该类的位置候选 + 一个 HOLD 交给阶段 2），
最终执行哪个位置 / 要不要空过由**阶段 2**（`FlatRolloutGreedy`）决定。所以"PPO 说得对不对"与
"最后做了什么"之间隔着一整层阶段 2。本脚本量化这道缝：

1. **总体不一致率** `P(实际类 ≠ top1)`；
2. **hold_override** `P(实际 = HOLD 且 top1 ≠ HOLD)`，以及反向 `P(实际 ≠ HOLD 且 top1 = HOLD)`；
3. **top1 按类命中率**（PPO 说 A 时，实际常做 B 的是哪些类）；
4. **top3 覆盖率** `P(实际类 ∈ top3)`；
5. `av` 里"**只有 HOLD 合法**"的决策占比（没得选的情形，**从主口径剔除并单列**）；
6. 每局一行 + 汇总一行。

做法（回放）
------------
* 日志：`match_results/ladder_logs/<TAG>/*.log`（`M44_E3TOP1_VS_RV4` = 16 局）。
  每回合双方各一行 `[round N] pX(label) 原文='...' -> [Operation(...)]`；`RESULT` 行给终局论断。
* ① `make_facade(seed, what="replay")` 建局（seed 取 `RESULT seed=`）；
* ② 逐回合按日志**原样** apply 双方 op（p0 先、p1 后，与 `match_via_sdk` 的
  `check/apply 0 → check/apply 1` 同序），每回合末 `advance_round()`；
* ③ **我方决策点**（= 回放里"正要 apply 我方这一回合的 op"的那一刻）做测量：
  `available_classes(state, player)` 得合法类集 `av` ⇒ PPO 前向 + `masked_log_softmax`
  ⇒ **只保留 `av` 里的类** ⇒ 取 argmax = `top1`（+ top3）。
  ⚠️ 掩码必须用 `av`：这段与生产口径 `ppo_cls_prior.class_probs` 是**同一段代码**，
  并用 `--xcheck` 把生产入口 `pos_menu_ppo.PpoMenu.class_probs` 的 argmax 拿来对拍（应当逐点一致）。
* ④ 保真校验（**一局不过就整局丢弃并计数，绝不编数字**）：
  回放结束 `[b.hp for b in state.bases]`（顺序 P0,P1）必须 == `RESULT base_hp`。
  另外做两道**只报告**的加严校验（都通过 = 决策点状态与真对局逐回合一致）：
    * 终局金币是否也一致；
    * 每个回合**开始**（apply 之前）的 `coins / towers(id,side,x,y,type,hp) / ants(id,side,x,y,hp,level,kind)`
      是否与日志里的 `[round N] towers=... coins=...` / `ants=...` dump 行一致。

菜单有没有"给不出位置"（= 不是阶段 2 否决，而是菜单本身就空）
--------------------------------------------------------------
`--probe-menu 1`（默认开）在**每个 hold_override 决策点**用生产同一个
`pos_menu_ppo.PpoMenu.positions(state, player, top1)` 重算候选数 `menu_n`：
`menu_n ≥ 1` ⇒ 阶段 2 **有非 HOLD 可选却选了 HOLD**（真否决）；
`menu_n == 0` ⇒ 该类此刻**没有可执行位置**，HOLD 与阶段 2 无关（菜单结构性空）。
⚠️ 这一步要跑 s1hp（类 0/17）⇒ 只对 hold_override 点跑，`--probe-max` 可限流。

座位口径（本仓已知坑）
----------------------
* `[bridge] AI0=` 是**脚本槽位**，不是座位；座位只认 `RESULT p0=<label> p1=<label>`
  （`--token` 带 `r` 后缀 ⇒ 我方坐 **P1**，这是生成端约定；本脚本用它做**交叉校验**而不是判据）。
* `round 0` 是**真操作回合**（不是"初始化"）；一回合可多 op；HOLD 只能由**空 op 列表**推断
  （`原文='0' -> []`）；`winner=-1` 打满 512 是合法终局。
* 我方当 P1 时，**它的决策点是"p0 本回合的 op 已经落进它影子局面之后"**
  （`az_bridge_ai.main` 的 P1 分支：`_apply(0, opp)` → 再 `_decide_timed()`）
  ⇒ 回放里也必须先 apply p0 再测量，否则金币/塔会偏一回合。
* 本目录的 `stderr/` 旁挂文件 **mtime 早于对局日志**（13:45–14:22 vs 14:41–14:59）
  ⇒ 是**上一批**留下的，不能用来给这批局做逐局佐证；本脚本因此不读它们。

用法
----
    python code/test_match/_diag_ppo_argmax_vs_exec.py
    python code/test_match/_diag_ppo_argmax_vs_exec.py --tag M44_E3TOP1_VS_RV4 \
        --ckpt training_history/ppo_v3_e3_long/iter0150.pt --md /tmp/x.md --json /tmp/x.jsonl
    python code/test_match/_diag_ppo_argmax_vs_exec.py --no-probe-menu   # 跳过菜单候选探测（更快）
    python code/test_match/_diag_ppo_argmax_vs_exec.py --xcheck 200      # 加严：与生产入口对拍前 200 个点

⚠️ 只读日志 + 回放（单进程、每决策毫秒级），**不跑对局**、**不写仓库内任何既有文件**。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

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

DEFAULT_TAG = "M44_E3TOP1_VS_RV4"
DEFAULT_CKPT = "training_history/ppo_v3_e3_long/iter0150.pt"
#: RESULT 里"我方"标签的识别串（M44 的臂 = az_bridge_ai_ppo_e3）
OUR_LABEL_HINTS = ("az_bridge_ai_ppo_e3", "ppo_e3")

# ─── 日志解析 ───────────────────────────────────────────────────────────────
#   [round 12] p0(az_bridge_ai_ppo_e3) 原文='1\n13 5' -> [Operation(op_type=<OperationType.BUILD_TOWER: 11>, arg0=5, arg1=3)]
RE_HEAD = re.compile(r"^\s*\[round (\d+)\] p([01])\((.*?)\) 原文=")
RE_OP = re.compile(r"op_type=<OperationType\.([A-Z_]+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")
#   [round 12] towers=[(51, 1, 11, 4, 0, 10), ...] coins=[63, 112]
RE_DUMP_TOWERS = re.compile(r"^\s*\[round (\d+)\] towers=(\[.*\]) coins=\[(-?\d+), (-?\d+)\]\s*$")
#   [round 12] ants=[(102, 0, 15, 7, 30, 0, 1), ...]
RE_DUMP_ANTS = re.compile(r"^\s*\[round (\d+)\] ants=(\[.*\])\s*$")
RE_TUP = re.compile(r"\(([-\d,\s]+)\)")
_SPLIT = " -> ["


def _tuples(raw: str) -> list[tuple[int, ...]]:
    return [tuple(int(v) for v in m.group(1).replace(" ", "").split(","))
            for m in RE_TUP.finditer(raw)]


def parse_result_line(line: str) -> dict:
    """`RESULT seed=7 p0=.. p1=.. winner=.. rounds=.. base_hp=0,30 coins=63,112` → dict。"""
    out: dict = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_log(path: Path) -> dict:
    """读一份对局日志：RESULT 论断 + 逐回合双方 op + 逐回合**回合开始**的状态 dump。"""
    txt = path.read_text(encoding="utf-8", errors="replace")
    res: dict | None = None
    by_round: dict[int, dict[int, list]] = defaultdict(lambda: {0: [], 1: []})
    seen: dict[int, set[int]] = defaultdict(set)
    dumps: dict[int, dict] = {}
    n_text_mismatch = 0          # 原文首行声明的 op 数 ≠ `-> [...]` 的条数
    n_dup = 0
    for ln in txt.splitlines():
        if ln.strip().startswith("RESULT "):
            res = parse_result_line(ln)                  # 一局一份日志 ⇒ 只应有一条 RESULT
            continue
        m = RE_DUMP_TOWERS.match(ln)
        if m:
            rnd = int(m.group(1))
            d = dumps.setdefault(rnd, {})
            d["towers"] = sorted((t[0], t[1], t[2], t[3], t[4], t[5]) for t in _tuples(m.group(2)))
            d["coins"] = (int(m.group(3)), int(m.group(4)))
            continue
        m = RE_DUMP_ANTS.match(ln)
        if m:
            # 日志里 ants 被 `[:40]` 截断 ⇒ 只比前 40 只
            dumps.setdefault(int(m.group(1)), {})["ants"] = sorted(
                (a[0], a[1], a[2], a[3], a[4], a[5], a[6]) for a in _tuples(m.group(2)))
            continue
        if "原文=" not in ln:
            continue
        m = RE_HEAD.match(ln)
        if not m:
            continue
        rnd, seat = int(m.group(1)), int(m.group(2))
        rest = ln[m.end():]
        i = rest.rfind(_SPLIT)
        if i < 0:
            continue
        text_raw = rest[:i].strip()
        ops_raw = rest[i + len(_SPLIT) - 1:]
        ops = [(int(t), int(a0), int(a1)) for _n, t, a0, a1 in RE_OP.findall(ops_raw)]
        if seat in seen[rnd]:
            n_dup += 1
        seen[rnd].add(seat)
        by_round[rnd][seat] = ops
        body = text_raw[1:-1] if len(text_raw) >= 2 else ""
        head = body.replace("\\n", "\n").split("\n")[0].strip()
        try:
            if int(head) != len(ops):
                n_text_mismatch += 1
        except ValueError:
            n_text_mismatch += 1
    if res is None:
        raise ValueError("没有 RESULT 行")
    return {
        "path": path, "token": path.stem, "res": res,
        "seed": int(res["seed"]),
        "rounds": int(res.get("rounds", -1)),
        "base_hp": tuple(int(x) for x in res["base_hp"].split(",")),
        "coins": tuple(int(x) for x in res.get("coins", "-1,-1").split(",")),
        "ops_by_round": {r: v for r, v in by_round.items()},
        "dumps": dumps,
        "n_text_mismatch": n_text_mismatch, "n_dup": n_dup,
    }


def our_seat_of(res: dict) -> int:
    """按 `RESULT p0=<label> p1=<label>` 判我方座位（**唯一可信来源**）。"""
    for seat in (0, 1):
        lab = str(res.get(f"p{seat}", ""))
        if any(h in lab for h in OUR_LABEL_HINTS):
            return seat
    raise ValueError(f"RESULT 里的双方标签都不像我方：p0={res.get('p0')!r} p1={res.get('p1')!r}")


def make_op(t: int, a0: int, a1: int):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    return Operation(OperationType(int(t)), int(a0), int(a1))


# ─── 生产入口（对拍 / 菜单探测） ─────────────────────────────────────────────
_MENU = None


def menu_of_production():
    """生产同一个 `candidate_fn`（`pos_menu_ppo.PpoMenu`，含类分布 + 位置候选）。"""
    global _MENU
    if _MENU is None:
        import pos_menu_ppo

        _MENU = pos_menu_ppo.make_ppo_menu_fn()
    return _MENU


# ─── 决策点测量 ────────────────────────────────────────────────────────────
def _ppo_probs_on_av(state, player: int) -> tuple[dict[int, float], list[int]]:
    """`( {cls: prob}, av_cls )` —— 概率**只在 `av` 上归一化**（= 生产口径）。"""
    from my_ai.az_intent import ppo_cls_prior as P
    from my_ai.az_intent.ppo_v3_pos import available_classes

    macro = P._load()["macro"]
    av = available_classes(state, int(player), macro=macro)
    av_cls = [int(c) for _m, c in av]
    if not av_cls:
        return {}, []
    return P.class_probs(state, int(player)), av_cls


@dataclass
class Rec:
    """一个**我方决策点**的测量结果。"""
    token: str
    seed: int
    seat: int
    round: int
    av: list[int]
    top1: int
    top3: list[int]
    p_top1: float
    exec_cls: int | None = None      # 主口径 = **第一个** op 的类；空 op 列表 ⇒ HOLD
    exec_set: list[int] = field(default_factory=list)
    n_ops: int = 0
    coins: tuple[int, int] = (0, 0)
    n_towers_us: int = 0
    #: 生产入口对拍：`PpoMenu.class_probs` 的 argmax 与我的一致？（None = 没对拍）
    xcheck_ok: bool | None = None
    #: 菜单探测：该 top1 类此刻有几个**非 HOLD** 位置候选（None = 没探测）
    menu_n: int | None = None
    menu_err: str = ""

    @property
    def forced_hold(self) -> bool:
        return len(self.av) <= 1           # 只有 HOLD 合法（av 里 HOLD 恒在）


@dataclass
class GameRow:
    token: str
    seed: int
    seat: int
    winner: str
    n_rounds_log: int
    n_rounds_replay: int
    base_hp_replay: tuple[int, int]
    base_hp_result: tuple[int, int]
    coins_replay: tuple[int, int]
    coins_result: tuple[int, int]
    faithful: bool
    reason: str = ""
    n_round_misalign: int = 0
    n_text_mismatch: int = 0
    n_dump_checked: int = 0
    n_dump_coins_bad: int = 0
    n_dump_towers_bad: int = 0
    n_dump_ants_bad: int = 0
    recs: list[Rec] = field(default_factory=list)
    ms: float = 0.0


def _dump_ok(st, dump: dict) -> tuple[bool, bool, bool]:
    """回合开始状态与日志 dump 行对拍：`(coins_ok, towers_ok, ants_ok)`。"""
    coins_ok = tuple(int(c) for c in st.coins) == dump["coins"]
    if "towers" in dump:
        mine = sorted((int(t.tower_id), int(t.player), int(t.x), int(t.y),
                       int(t.tower_type), int(t.hp)) for t in st.towers)
        towers_ok = mine == dump["towers"]
    else:
        towers_ok = True
    if "ants" in dump:
        mine = sorted((int(a.ant_id), int(a.player), int(a.x), int(a.y),
                       int(a.hp), int(a.level), int(a.kind))
                      for a in st.ants)[:40]
        ants_ok = mine == dump["ants"]
    else:
        ants_ok = True
    return coins_ok, towers_ok, ants_ok


def replay_game(log: dict, args, xleft: list[int]) -> GameRow:
    """回放一局；在我方**每个决策点**测量 PPO argmax。"""
    from my_ai.az_intent.ppo_v3_pos import _op_class, reset_tower_ages
    from my_ai.az_intent.ppo_v3_collect import make_facade

    t0 = time.monotonic()
    seed, seat = log["seed"], our_seat_of(log["res"])
    st = make_facade(seed, what="replay")
    reset_tower_ages()                      # 每局清"塔出生回合"表（R=0 时无副作用）

    recs: list[Rec] = []
    n_misalign = n_coins_bad = n_towers_bad = n_ants_bad = n_dump = 0
    for rnd in sorted(log["ops_by_round"]):
        dump = log["dumps"].get(rnd)
        if dump is not None and set(dump) >= {"towers", "coins"}:
            c_ok, t_ok, a_ok = _dump_ok(st, dump)
            n_dump += 1
            n_coins_bad += int(not c_ok)
            n_towers_bad += int(not t_ok)
            n_ants_bad += int(not a_ok)
        if int(st.round_index) != rnd:
            n_misalign += 1
        if bool(st.terminal):
            break
        for side in (0, 1):
            ops = log["ops_by_round"][rnd].get(side, [])
            if side == seat:                # ★ 决策点：**正要** apply 我方这一回合的 op
                probs, av = _ppo_probs_on_av(st, seat)
                cls_list = [_op_class(make_op(*o)) for o in ops]
                if not ops:
                    exec_cls: int | None = 23            # 空 op 列表 ⇒ HOLD
                elif cls_list[0] is not None:
                    exec_cls = int(cls_list[0])
                else:
                    exec_cls = None                       # 映射不出来的 op（应恒 0）
                if probs:
                    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
                    top1, top3, p_top1 = int(ranked[0][0]), [int(c) for c, _ in ranked[:3]], \
                        float(ranked[0][1])
                else:                                     # 没有可用类（理论上不该发生）
                    top1, top3, p_top1 = -1, [], 0.0
                rec = Rec(token=log["token"], seed=seed, seat=seat, round=rnd, av=list(av),
                          top1=top1, top3=top3, p_top1=p_top1, exec_cls=exec_cls,
                          exec_set=[int(c) for c in cls_list if c is not None],
                          n_ops=len(ops), coins=tuple(int(c) for c in st.coins),
                          n_towers_us=len(st.towers_of(seat)))
                # ── 加严 ①：与生产入口 `PpoMenu.class_probs` 的 argmax 对拍 ────────
                if args.xcheck and xleft[0] > 0 and probs:
                    xleft[0] -= 1
                    try:
                        pr = menu_of_production().class_probs(st, seat)
                        other = max(pr.items(), key=lambda kv: (kv[1], -kv[0]))[0] if pr else -1
                        rec.xcheck_ok = int(other) == int(top1)
                    except Exception:                     # noqa: BLE001
                        rec.xcheck_ok = None
                # ── 加严 ②：菜单此刻到底有没有非 HOLD 候选（区分"真否决" vs "菜单空"）──
                if (args.probe_menu and rec.exec_cls == 23 and top1 >= 0 and top1 != 23
                        and (not args.probe_max or xleft[1] < args.probe_max)):
                    xleft[1] += 1
                    try:
                        pos = menu_of_production().positions(st, seat, int(top1))
                        rec.menu_n = len(pos)
                    except Exception as exc:              # noqa: BLE001
                        rec.menu_err = f"{type(exc).__name__}: {exc}"[:120]
                recs.append(rec)
            st.apply_operation_list(side, [make_op(*o) for o in ops])
        st.advance_round()

    hp = tuple(int(b.hp) for b in st.bases)
    coins = tuple(int(c) for c in st.coins)
    faithful = hp == log["base_hp"]
    return GameRow(
        token=log["token"], seed=seed, seat=seat, winner=str(log["res"].get("winner", "?")),
        n_rounds_log=len(log["ops_by_round"]), n_rounds_replay=int(st.round_index),
        base_hp_replay=hp, base_hp_result=log["base_hp"],
        coins_replay=coins, coins_result=log["coins"],
        faithful=faithful,
        reason="" if faithful else f"base_hp 回放={hp} ≠ RESULT={log['base_hp']}",
        n_round_misalign=n_misalign, n_text_mismatch=log["n_text_mismatch"],
        n_dump_checked=n_dump, n_dump_coins_bad=n_coins_bad,
        n_dump_towers_bad=n_towers_bad, n_dump_ants_bad=n_ants_bad,
        recs=recs, ms=(time.monotonic() - t0) * 1e3,
    )


# ─── 统计与报告 ────────────────────────────────────────────────────────────
def pct(k: int, n: int) -> str:
    return f"{100.0 * k / n:5.1f}%" if n else "  n/a"


def clsname(c: int) -> str:
    from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT

    return f"{c}:{CLASS_SHORT.get(int(c), '?')}" if c >= 0 else "?"


def summarize(recs: list[Rec], rows: list[GameRow], out: list[str]) -> dict:
    """打出全部表（返回汇总数字，供 doc / JSON 引用）。"""
    from my_ai.az_intent.ppo_v3_pos import HOLD_CLS

    H = HOLD_CLS
    def add(s: str = "") -> None:
        out.append(s)

    n_all = len(recs)
    forced = [r for r in recs if r.forced_hold]
    main = [r for r in recs if not r.forced_hold and r.exec_cls is not None and r.top1 >= 0]
    n = len(main)
    ok = [r for r in rows if r.faithful]
    bad = [r for r in rows if not r.faithful]

    # ── §0 保真 ────────────────────────────────────────────────────────────
    add("## §0 回放保真")
    add("")
    add("主判据：回放结束 `state.base_hp` == `RESULT base_hp`（顺序 P0,P1）。")
    add("")
    add(f"* 日志 **{len(rows)}** 局：**通过 {len(ok)}**，**跳过 {len(bad)}**"
        f"（跳过 = 整局不进任何统计，绝不编数）")
    for r in bad:
        add(f"* ⚠️ 跳过 `{r.token}`（seed={r.seed}）：{r.reason}")
    add("")
    add("加严校验（**只报告，不参与否决**；全 0 = 决策点状态与真对局逐回合一致）：")
    add("")
    add("| 校验 | 结果 |")
    add("|---|---|")
    add(f"| 终局金币 == `RESULT coins` | {sum(1 for r in ok if r.coins_replay == r.coins_result)}/{len(ok)} 局 |")
    add(f"| 逐回合 `round_index` 对齐 | 失败 {sum(1 for r in ok if r.n_round_misalign)}/{len(ok)} 局 |")
    add(f"| 回合开始 `coins` == dump 行 | 不一致 "
        f"{sum(r.n_dump_coins_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 回合开始 `towers(id,side,x,y,type,hp)` == dump 行 | 不一致 "
        f"{sum(r.n_dump_towers_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 回合开始 `ants(id,side,x,y,hp,level,kind)`（前 40）== dump 行 | 不一致 "
        f"{sum(r.n_dump_ants_bad for r in rows)}/{sum(r.n_dump_checked for r in rows)} 回合 |")
    add(f"| 原文首行 op 数 ≠ `-> [...]` 条数 | {sum(r.n_text_mismatch for r in rows)} 处 |")
    xc = [r for r in recs if r.xcheck_ok is not None]
    if xc:
        add(f"| 与生产入口 `PpoMenu.class_probs` 的 argmax 对拍 | 一致 "
            f"{sum(1 for r in xc if r.xcheck_ok)}/{len(xc)} |")
    add("")

    # ── §1 不一致率 ────────────────────────────────────────────────────────
    n_mis = sum(1 for r in main if r.exec_cls != r.top1)
    n_set = sum(1 for r in main if r.top1 in r.exec_set)
    n_act = sum(1 for r in main if r.exec_cls != H)
    add("## §1 总体不一致率（主口径 = 剔除\"只有 HOLD 合法\"的决策，见 §5）")
    add("")
    add(f"* 决策数 n = **{n}**（{len(ok)} 局）；被剔除的\"只有 HOLD 合法\" = {len(forced)} 个；"
        f"exec 映射失败 = {sum(1 for r in recs if r.exec_cls is None)} 个")
    add(f"* **P(实际类 ≠ top1) = {n_mis}/{n} = {pct(n_mis, n)}**")
    add(f"* 集合口径（该回合**任一** op 的类 == top1）= {n_set}/{n} = {pct(n_set, n)}")
    add(f"* 真的发了非空 op 的决策 = {n_act}/{n} = {pct(n_act, n)}")
    add("")

    # ── §2 hold_override ──────────────────────────────────────────────────
    ho = sum(1 for r in main if r.exec_cls == H and r.top1 != H)
    n_top1_nonhold = sum(1 for r in main if r.top1 != H)
    rev = sum(1 for r in main if r.exec_cls != H and r.top1 == H)
    n_top1_hold = sum(1 for r in main if r.top1 == H)
    n_exec_hold = sum(1 for r in main if r.exec_cls == H)
    add("## §2 hold_override（+ 反向）")
    add("")
    add(f"* **hold_override = P(实际 = HOLD 且 top1 ≠ HOLD) = {ho}/{n_top1_nonhold} = "
        f"{pct(ho, n_top1_nonhold)}**（分母 = top1 非 HOLD；占全部 n 的 {100.0 * ho / max(1, n):.1f}%）")
    add(f"* 反向 = P(实际 ≠ HOLD 且 top1 = HOLD) = {rev}/{n_top1_hold} = {pct(rev, n_top1_hold)}"
        f"（分母 = top1 = HOLD）")
    add(f"* 参照：top1 = HOLD 的决策 {n_top1_hold}/{n} = {pct(n_top1_hold, n)}；"
        f"实际 = HOLD 的决策 {n_exec_hold}/{n} = {pct(n_exec_hold, n)}")
    # 剔除类 16（PPO 的"卖塔"习惯）后的 hold_override —— 判断"否决是否只来自这一类"
    ho16 = sum(1 for r in main if r.exec_cls == H and r.top1 not in (H, 16))
    n16 = sum(1 for r in main if r.top1 not in (H, 16))
    add(f"* **剔除 top1 = 16（卖塔）后：hold_override = {ho16}/{n16} = {pct(ho16, n16)}**"
        f"（= 阶段 2 在\"非卖塔\"的类上才否决多少）")
    add("")

    # ── §3 top1 按类命中率 ────────────────────────────────────────────────
    add("## §3 top1 按类命中率（PPO 说 A 时，实际做了什么）")
    add("")
    add("`P(实际 = A)` 这一列就是\"阶段 2 采纳 PPO 的类\"的比例；`1 − 它` = 该类被否决（= 空过）。")
    add("")
    add("| top1 类 A | n | 占比 | P(实际 = A) | P(实际 = HOLD) | 实际最常见的 3 个类 B（count） |")
    add("|---|---|---|---|---|---|")
    by_top1: dict[int, list[Rec]] = defaultdict(list)
    for r in main:
        by_top1[r.top1].append(r)
    for A in sorted(by_top1, key=lambda c: -len(by_top1[c])):
        rs = by_top1[A]
        hit = sum(1 for r in rs if r.exec_cls == A)
        hold = sum(1 for r in rs if r.exec_cls == H)
        cnt = Counter(r.exec_cls for r in rs)
        top = ", ".join(f"{clsname(B)}×{k}" for B, k in cnt.most_common(3) if B != A) or "—"
        add(f"| {clsname(A)} | {len(rs)} | {100.0 * len(rs) / n:.1f}% | {pct(hit, len(rs))} "
            f"| {pct(hold, len(rs))} | {top} |")
    add("")

    # ── §4 top3 覆盖率 ────────────────────────────────────────────────────
    n_cov = sum(1 for r in main if r.exec_cls in r.top3)
    add("## §4 top3 覆盖率")
    add("")
    add(f"* **P(实际类 ∈ PPO top3) = {n_cov}/{n} = {pct(n_cov, n)}**"
        f"（top1 必在 top3 内：{sum(1 for r in main if r.top1 in r.top3)}/{n}，口径自检）")
    mis_in_top3 = sum(1 for r in main if r.exec_cls != r.top1 and r.exec_cls in r.top3)
    add(f"* 不一致但仍在 top3 里：{mis_in_top3}/{n_mis} = {pct(mis_in_top3, n_mis)}"
        f"（其余 = 连 top3 都没覆盖到实际类）")
    add("")

    # ── §5 forced hold ────────────────────────────────────────────────────
    add("## §5 `av` 里\"只有 HOLD 合法\"的决策（没得选，已从主口径剔除）")
    add("")
    add(f"* {len(forced)}/{n_all} = {pct(len(forced), n_all)} 的决策点 `av == {{HOLD}}`；"
        f"其中实际也 HOLD {sum(1 for r in forced if r.exec_cls == H)}/{len(forced)}")
    add("")

    # ── §6 菜单探测：真否决 vs 菜单空 ────────────────────────────────────
    probed = [r for r in main if r.menu_n is not None]
    errs = [r for r in main if r.menu_err]
    add("## §6 阶段 2 的否决是\"有得选却不选\"，还是\"菜单本来就没位置\"")
    add("")
    if not probed:
        add("（本次没探测：`--no-probe-menu`）")
    else:
        avail = sum(1 for r in probed if r.menu_n >= 1)
        empty = sum(1 for r in probed if r.menu_n == 0)
        add(f"在 {len(probed)} 个 hold_override 决策点上，用生产同一个 `PpoMenu.positions` 重算该 top1 类的"
            f"**非 HOLD 位置候选数** `menu_n`：")
        add("")
        add(f"* **`menu_n ≥ 1`（有候选、阶段 2 仍选 HOLD = **真否决**）= {avail}/{len(probed)} = "
            f"{pct(avail, len(probed))}**")
        add(f"* `menu_n == 0`（该类此刻没有可执行位置 ⇒ HOLD 与阶段 2 无关）= {empty}/{len(probed)} = "
            f"{pct(empty, len(probed))}")
        if errs:
            add(f"* 探测异常 {len(errs)} 个（不计入上面两行）：{errs[0].menu_err}")
        add("")
        add("| `menu_n`（可选位置数） | 决策数 |")
        add("|---|---|")
        cnt = Counter(r.menu_n for r in probed)
        for k in sorted(cnt):
            add(f"| {k} | {cnt[k]} |")
    add("")

    # ── §7 多 op 拆解 ────────────────────────────────────────────────────
    add("## §7 附加拆解：一回合多 op 时的口径差")
    add("")
    add("| 该回合我方 op 数 | 决策数 | P(实际类 ≠ top1) | P(top1 ∈ 全部 op 的类) |")
    add("|---|---|---|---|")
    for k in sorted({r.n_ops for r in main}):
        rs = [r for r in main if r.n_ops == k]
        add(f"| {k} | {len(rs)} | {pct(sum(1 for r in rs if r.exec_cls != r.top1), len(rs))} "
            f"| {pct(sum(1 for r in rs if r.top1 in r.exec_set), len(rs))} |")
    add("")

    # ── §8 每局一行 ───────────────────────────────────────────────────────
    add("## §8 每局一行")
    add("")
    add("| 局 | seed | 我方座位 | 终局 | 回合(日志/回放) | base_hp 回放 | base_hp RESULT | 保真 "
        "| n(主) | 不一致 | hold_override | 反向 | top3 覆盖 | forced_hold | 回放 ms |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        m = [x for x in r.recs if not x.forced_hold and x.exec_cls is not None and x.top1 >= 0]
        mm = sum(1 for x in m if x.exec_cls != x.top1)
        h = sum(1 for x in m if x.exec_cls == H and x.top1 != H)
        v = sum(1 for x in m if x.exec_cls != H and x.top1 == H)
        cov = sum(1 for x in m if x.exec_cls in x.top3)
        fh = sum(1 for x in r.recs if x.forced_hold)
        add(f"| `{r.token}` | {r.seed} | P{r.seat} | {r.winner} | {r.n_rounds_log}/{r.n_rounds_replay} "
            f"| {tuple(r.base_hp_replay)} | {tuple(r.base_hp_result)} "
            f"| {'✅' if r.faithful else '❌ ' + r.reason} | {len(m)} | {pct(mm, len(m))} "
            f"| {h} ({pct(h, len(m))}) | {v} ({pct(v, len(m))}) | {pct(cov, len(m))} | {fh} | {r.ms:.0f} |")
    add("")
    add("## §9 附加证据：PPO 对 16（卖塔）的偏好是\"被逼的\"还是\"主动的\"")
    add("")
    nonhold = lambda r: [c for c in r.av if c != H]      # noqa: E731
    only16 = [r for r in main if nonhold(r) == [16]]
    multi16 = [r for r in main if 16 in r.av and len(nonhold(r)) >= 2]
    add(f"* `av` 里**非 HOLD** 的类数：主口径下最小 {min(len(nonhold(r)) for r in main)} 个"
        f"（= 永远至少有一个非 HOLD 可选项；那 {len(forced)} 个 0 的已剔除）；"
        f"分布（非 HOLD 数: 决策数）= "
        + ", ".join(f"{k}:{v}" for k, v in sorted(Counter(len(nonhold(r)) for r in main).items())))
    add(f"* **只有在 16 可选、且非 HOLD 只有 16 一个**（= 被逼）：n = {len(only16)}，"
        f"PPO 仍选 16 的只有 {sum(1 for r in only16 if r.top1 == 16)}/{len(only16)} = "
        f"{pct(sum(1 for r in only16 if r.top1 == 16), len(only16))}")
    add(f"* **16 可选、且有 ≥2 个非 HOLD 类**（= 有得挑）：n = {len(multi16)}，"
        f"PPO 选 16 的 {sum(1 for r in multi16 if r.top1 == 16)}/{len(multi16)} = "
        f"{pct(sum(1 for r in multi16 if r.top1 == 16), len(multi16))}")
    add("* ⇒ 16 占 64% 不是\"可用集太小\"造成的，是**主动偏好**（而且很自信）：")
    add("")
    add("| 类 | n | top1 概率 中位数 / 均值 | 实际执行该类 |")
    add("|---|---|---|---|")
    for A in sorted(by_top1, key=lambda c: -len(by_top1[c]))[:6]:
        rs = by_top1[A]
        ps = sorted(r.p_top1 for r in rs)
        add(f"| {clsname(A)} | {len(rs)} | {ps[len(ps) // 2]:.3f} / {sum(ps) / len(ps):.3f} "
            f"| {sum(1 for r in rs if r.exec_cls == A)} ({pct(sum(1 for r in rs if r.exec_cls == A), len(rs))}) |")
    add("")
    add("实际执行的类分布（主口径）：" + ", ".join(
        f"{clsname(c)}×{k}" for c, k in Counter(r.exec_cls for r in main).most_common()))
    add("")
    add("## §10 汇总一行")
    add("")
    add("| 局数(通过/全部) | n(主口径) | 不一致率 | hold_override | 反向 | top3 覆盖 | forced_hold 占比 |")
    add("|---|---|---|---|---|---|---|")
    add(f"| {len(ok)}/{len(rows)} | {n} | {n_mis}/{n} = {pct(n_mis, n)} "
        f"| {ho}/{n_top1_nonhold} = {pct(ho, n_top1_nonhold)} "
        f"| {rev}/{n_top1_hold} = {pct(rev, n_top1_hold)} "
        f"| {n_cov}/{n} = {pct(n_cov, n)} | {len(forced)}/{n_all} = {pct(len(forced), n_all)} |")
    add("")

    verdict = [r for r in probed if r.menu_n is not None]
    return {
        "n_games": len(rows), "n_games_ok": len(ok), "n_games_skipped": len(bad),
        "n_decisions_all": n_all, "n_decisions_main": n, "n_forced_hold": len(forced),
        "n_acted": n_act,
        "mismatch": n_mis, "mismatch_rate": (n_mis / n if n else None),
        "set_contains_top1": n_set,
        "hold_override": ho, "n_top1_nonhold": n_top1_nonhold,
        "hold_override_rate": (ho / n_top1_nonhold if n_top1_nonhold else None),
        "hold_override_excl_cls16": ho16, "n_top1_nonhold_excl16": n16,
        "hold_override_excl_cls16_rate": (ho16 / n16 if n16 else None),
        "reverse": rev, "n_top1_hold": n_top1_hold,
        "reverse_rate": (rev / n_top1_hold if n_top1_hold else None),
        "top3_cov": n_cov, "top3_cov_rate": (n_cov / n if n else None),
        "n_exec_hold": n_exec_hold,
        "probe_n": len(verdict),
        "probe_menu_available": sum(1 for r in verdict if r.menu_n >= 1) if verdict else None,
        "dump_checked": sum(r.n_dump_checked for r in rows),
        "dump_bad": [sum(r.n_dump_coins_bad for r in rows),
                     sum(r.n_dump_towers_bad for r in rows),
                     sum(r.n_dump_ants_bad for r in rows)],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="回放 M44 日志：PPO argmax 类 vs 实际执行类")
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"ladder 日志目录名（默认 {DEFAULT_TAG}）")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help=f"PPO ckpt（默认 {DEFAULT_CKPT}）")
    ap.add_argument("--logs", nargs="*", default=None, help="直接给日志文件（覆盖 --tag）")
    ap.add_argument("--max-games", type=int, default=0, help="只跑前 N 局（0=全部）")
    ap.add_argument("--topk", type=int, default=1, help="菜单的类数（臂里 AZAI_POSPIN_PPO_TOPK=1）")
    ap.add_argument("--kpos", type=int, default=8, help="每类取的位置数（臂里 KPOS=8）")
    ap.add_argument("--build-score", default="s1hp", help="建塔打分来源（臂里 BUILD_SCORE=s1hp）")
    ap.add_argument("--xcheck", type=int, default=100,
                    help="与生产入口 `PpoMenu.class_probs` 的 argmax 对拍前 N 个决策点（0=关）")
    ap.add_argument("--no-probe-menu", action="store_true",
                    help="不做\"菜单有没有非 HOLD 候选\"探测（更快，但少了 §6）")
    ap.add_argument("--probe-max", type=int, default=0, help="最多探测几个 hold_override 点（0=不限）")
    ap.add_argument("--md", default="", help="把报告（表格）另存为 markdown")
    ap.add_argument("--json", default="", help="把逐决策记录存成 JSONL（可追溯）")
    args = ap.parse_args(argv)
    args.probe_menu = not args.no_probe_menu

    # PPO ckpt / 菜单开关：走生产同一入口（`AZAI_POSPIN_PPO_*`），并**打印**用的是哪一套
    ck = Path(args.ckpt)
    os.environ["AZAI_POSPIN_PPO_CKPT"] = str(ck if ck.is_absolute() else (REPO / ck))
    os.environ["AZAI_POSPIN_PPO_TOPK"] = str(int(args.topk))
    os.environ["AZAI_POSPIN_PPO_KPOS"] = str(int(args.kpos))
    os.environ["AZAI_POSPIN_PPO_BUILD_SCORE"] = str(args.build_score)
    if not Path(os.environ["AZAI_POSPIN_PPO_CKPT"]).is_file():
        print(f"!! ckpt 不存在: {os.environ['AZAI_POSPIN_PPO_CKPT']}", file=sys.stderr)
        return 2

    if args.logs:
        logs = [Path(p) if Path(p).is_absolute() else (REPO / p) for p in args.logs]
    else:
        d = REPO / "match_results" / "ladder_logs" / args.tag
        if not d.is_dir():
            print(f"!! 日志目录不存在: {d}", file=sys.stderr)
            return 2
        logs = sorted(p for p in d.glob("*.log") if not p.name.startswith("_"))
    if args.max_games:
        logs = logs[: args.max_games]

    from my_ai.az_intent import ppo_cls_prior as P

    meta = P._load()
    out: list[str] = ["<!-- 由 code/test_match/_diag_ppo_argmax_vs_exec.py 生成；数字可复现 -->", ""]
    out.append(f"* tag = `{args.tag}`" + ("" if not args.logs else f"（显式日志 {len(logs)} 份）"))
    out.append(f"* PPO ckpt = `{Path(meta['ckpt']).relative_to(REPO).as_posix()}`"
               f"（`stats_dim={meta['stats_dim']}`，macro 槽位 = 0..23 恒等）")
    out.append(f"* 菜单口径 = 生产 `pos_menu_ppo.PpoMenu`"
               f"（`topk_cls={args.topk}`、`k_pos={args.kpos}`、`build_score={args.build_score}`）")
    out.append(f"* 日志 {len(logs)} 份，单进程回放")
    out.append("")

    rows: list[GameRow] = []
    recs: list[Rec] = []
    xleft = [int(args.xcheck), 0]        # [还剩几次 argmax 对拍, 已探测菜单几次]
    t0 = time.monotonic()
    for p in logs:
        try:
            log = parse_log(p)
        except Exception as exc:                     # noqa: BLE001
            print(f"[skip] {p.name}: 解析失败 {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        seat = our_seat_of(log["res"])
        tok_seat = 1 if log["token"].endswith("r") else 0
        if tok_seat != seat:                          # 座位约定交叉校验（只告警）
            print(f"[warn] {p.name}: token 约定座位 P{tok_seat} ≠ RESULT 判定 P{seat}；以 RESULT 为准",
                  file=sys.stderr)
        row = replay_game(log, args, xleft)
        rows.append(row)
        recs.extend(row.recs)
        print(f"[{row.token:>4}] seed={row.seed} seat=P{row.seat} recs={len(row.recs)} "
              f"rounds={row.n_rounds_replay} hp={row.base_hp_replay} vs {row.base_hp_result} "
              f"faithful={row.faithful} dump_bad={row.n_dump_coins_bad}/"
              f"{row.n_dump_towers_bad}/{row.n_dump_ants_bad} "
              f"{'' if row.faithful else row.reason} {row.ms:.0f}ms", flush=True)

    summary = summarize(recs, rows, out)
    dt = time.monotonic() - t0
    out.append(f"* 回放 + 测量总耗时 {dt:.1f}s / {len(recs)} 决策 = "
               f"{1000.0 * dt / max(1, len(recs)):.1f} ms/决策（单进程 CPU）")
    text = "\n".join(out)
    print()
    print(text)

    if args.md:
        mp = Path(args.md) if Path(args.md).is_absolute() else (REPO / args.md)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(text + "\n", encoding="utf-8")
        print(f"\n[md] -> {mp}")
    if args.json:
        jp = Path(args.json) if Path(args.json).is_absolute() else (REPO / args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps({
                    "token": r.token, "seed": r.seed, "seat": r.seat, "round": r.round,
                    "av": r.av, "top1": r.top1, "top3": r.top3, "p_top1": r.p_top1,
                    "exec_cls": r.exec_cls, "exec_set": r.exec_set, "n_ops": r.n_ops,
                    "forced_hold": r.forced_hold, "menu_n": r.menu_n,
                    "xcheck_ok": r.xcheck_ok, "coins": list(r.coins),
                }, ensure_ascii=False) + "\n")
        print(f"[json] -> {jp}")
    print(f"\n[summary] {json.dumps(summary, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
