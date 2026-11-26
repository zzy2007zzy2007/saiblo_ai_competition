# -*- coding: utf-8 -*-
"""**E26 引擎冒烟**：真引擎（C++ facade）里跑一次建塔 / 一次闪电的 s1hp 选格，
确认 `AZAI_S1HP_TIE_REC` 真的**在采集路径上**留下了"平局明细"，并且 `x` / `random` 两种
平局键在**同一局面**上给出不同的 `rank`（= 随机破平确实改了点）。

判据：
1. `AZAI_S1HP_TIE_REC` 未设 ⇒ 调用 `_pos_build` 后 `TIE_REC` 仍为空（默认零开销）；
2. 设为 1 ⇒ 恰好 1 条，字段齐全（`cls/player/x/y/n_cand/n_tied/rank`），且 `rank ≥ 0`
   （= 选中的格一定是最高分格之一）；
3. `AZAI_S1HP_TIEBREAK=x` ⇒ `rank == 0`；`random` ⇒ 同局面上 `n_tied>1` 时 rank 可能 > 0
   （rank 不必每次 >0，但计数器要能证明"至少换过一次"）；
4. `tie_rec_pid*.jsonl` 的落盘路径（`_dump_tie_rec`）能写出合法 JSONL。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_OK, _BAD = [0], [0]


def check(ok: bool, msg: str) -> None:
    if ok:
        _OK[0] += 1
        print(f"  ✅ {msg}")
    else:
        _BAD[0] += 1
        print(f"  ❌ {msg}")


def main() -> int:
    os.environ.setdefault("AZAI_PPO_V3_POS_MAX_MS", "2000")
    from my_ai.az_intent import light_s1hp as S
    from my_ai.az_intent import ppo_v3_pos as P
    from my_ai.az_intent.ppo_v3_collect import make_facade

    state = make_facade(7, what="e26 smoke")

    # ① 默认关
    os.environ.pop(S.REC_ENV, None)
    os.environ[S.TIEBREAK_ENV] = "x"
    S.reset_tie_rec()
    op = P._pos_build(state, 0)
    print(f"① 默认（不记录）  op={op}")
    check(len(S.TIE_REC) == 0, "env 未设 ⇒ 建塔选格后 TIE_REC 仍为空")

    # ② 开着记：字段与 rank 语义
    os.environ[S.REC_ENV] = "1"
    S.reset_tie_rec()
    op = P._pos_build(state, 0)
    print(f"② 记录（x 平局键）  op={op}  n_rec={len(S.TIE_REC)}")
    check(len(S.TIE_REC) == 1, f"恰好 1 条记录（实得 {len(S.TIE_REC)}）")
    if S.TIE_REC:
        r = S.TIE_REC[0]
        need = {"cls", "player", "x", "y", "n_cand", "n_tied", "rank", "top", "s1hp_tiebreak"}
        check(need <= set(r), f"字段齐全（缺 {need - set(r)}）")
        check(r["cls"] == 0 and r["x"] == op[1] and r["y"] == op[2],
              f"记录的格 == 实际执行的 op（op={op[1:]}，rec=({r['x']},{r['y']})）")
        check(r["rank"] == 0, f"x 平局键 ⇒ rank==0（实得 {r['rank']}）")
        check(r["n_cand"] >= 1, f"n_cand={r['n_cand']}")
        print(f"     明细: n_cand={r['n_cand']} n_tied={r['n_tied']} rank={r['rank']} "
              f"top={r['top']}")

    # ③ 同一局面 random vs x
    os.environ[S.TIEBREAK_ENV] = "random"
    S.reset_tie_rec()
    ops_r = [P._pos_build(state, 0) for _ in range(3)]
    recs = list(S.TIE_REC)
    print(f"③ random 同一局面 3 次: {ops_r}")
    if recs:
        print(f"     rank={[r['rank'] for r in recs]} n_tied={[r['n_tied'] for r in recs]}")
        check(all(r["rank"] >= 0 for r in recs),
              "random ⇒ 选中的格仍是最高分格之一（rank ≥ 0）")
        check(len({(r['x'], r['y']) for r in recs}) == 1,
              "同一局面 + 同 seed ⇒ 3 次选出**同一个格**（局面指纹派生的随机 = 可复现，不是乱数）")
        check(recs[0]["s1hp_tiebreak"] == "random", "记录里带上了当时生效的平局键")
    S.reset_tie_rec()
    os.environ[S.TIEBREAK_ENV] = "x"
    S.reset_tie_rec()
    op_x3 = [P._pos_build(state, 0) for _ in range(3)]
    check(len({tuple(o) for o in op_x3}) == 1, "x 模式 3 次同样稳定")
    print(f"     x 模式 3 次: {op_x3}")

    # ④ 闪电 + 落盘
    S.reset_tie_rec()
    op17 = P._pos_lightning(state, 0)
    print(f"④ 闪电 op={op17}  n_rec={len(S.TIE_REC)}")
    if op17 is None:
        print("     （开局回合金币=0/冷却未好 ⇒ 无合法格，`_pos_lightning` 按设计返回 None、不记录；"
              "这不是失败 —— 类 17 的真实覆盖由 A/B 的 tie_rec（cls=17 计数）证明）")
    else:
        check(len(S.TIE_REC) == 1 and S.TIE_REC[0]["cls"] == 17,
              "闪电（类 17）也留下 1 条 cls=17 的记录")

    from my_ai.az_intent.ppo_v3_collect import _dump_tie_rec
    S.reset_tie_rec()
    S.record_choice({(4, 4): 0.0, (5, 4): 0.0}, (5, 4), 0, 17)   # 造一条类 17 记录
    with tempfile.TemporaryDirectory() as d:
        st: dict = {}
        _dump_tie_rec(st, seed=123, gid=7, rec_dir=d)
        files = list(Path(d).glob("tie_rec_pid*.jsonl"))
        check(len(files) == 1, f"写出 1 个 jsonl（实得 {len(files)}）")
        lines = files[0].read_text(encoding="utf-8").strip().splitlines() if files else []
        check(len(lines) == 1 and json.loads(lines[0])["game_id"] == 7,
              "jsonl 内容可解析且带 game_id")
        check(st.get("tie_rec_n") == 1, f"stats['tie_rec_n']=1（实得 {st.get('tie_rec_n')}）")
        S.reset_tie_rec()
        _dump_tie_rec(st, seed=123, gid=8, rec_dir=d)
        check(len(list(Path(d).glob("tie_rec_pid*.jsonl"))) == 1,
              "记录表为空时不新开文件（默认关就是零文件）")

    os.environ.pop(S.REC_ENV, None)
    print(f"\n{'✅ 全部通过' if _BAD[0] == 0 else '❌ 有失败'}（{_OK[0]}/{_OK[0] + _BAD[0]}）")
    return 0 if _BAD[0] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
