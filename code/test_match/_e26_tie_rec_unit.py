# -*- coding: utf-8 -*-
"""**E26 单元自检**：`AZAI_S1HP_TIE_REC`（逐决策平局明细）与 `rank` 语义。

四个判据（都不碰引擎，秒级）：
1. env 关（默认）⇒ `record_choice` 不写任何东西（"默认零开销"）；
2. env 开 ⇒ `n_tied` = **最高分**被几格共享、`rank` = 选中格在并列集合（`(x,y)` 升序）里的下标；
3. `drain_tie_rec()` 取走并清空（worker 每局一次 ⇒ 内存不涨）；
4. `rank` 与两种平局键的关系：`x` 模式**恒 rank 0**（= 现状，同分取 x 最小）；
   `random` 模式 rank 会铺开（证明"随机真的换了选中的那格"）。

另外打印 `HIGHLAND_CELLS` 的 x 范围（`dx = x − min_x(player)` 这个"离自家那一列多远"的
座位归一量要用它，见 `_e26_tiebreak_ab.py`）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import light_s1hp as S  # noqa: E402

_OK = 0
_BAD = 0


def check(ok: bool, msg: str) -> None:
    global _OK, _BAD
    if ok:
        _OK += 1
        print(f"  ✅ {msg}")
    else:
        _BAD += 1
        print(f"  ❌ {msg}")


def main() -> int:
    print(f"TIE_REC_ENV={S.REC_ENV} TIE_REC_DIR_ENV={S.REC_DIR_ENV}")

    # ── ① 默认关 ⇒ 零记录 ────────────────────────────────────────────────
    os.environ.pop(S.REC_ENV, None)
    S.reset_tie_rec()
    scores = {(4, 4): 0.0, (5, 4): 0.0, (6, 4): 1.0}
    S.record_choice(scores, (5, 4), 0, 0)
    print("① 默认（env 未设）")
    check(len(S.TIE_REC) == 0, "env 未设 ⇒ TIE_REC 仍为空（零开销）")
    check(not S.tie_rec_enabled(), "tie_rec_enabled() == False")

    # ── ② n_tied / rank 语义 ────────────────────────────────────────────
    os.environ[S.REC_ENV] = "1"
    S.reset_tie_rec()
    S.record_choice(scores, (5, 4), 0, 0)
    print("② n_tied / rank")
    check(S.tie_rec_enabled(), "env=1 ⇒ tie_rec_enabled() == True")
    check(len(S.TIE_REC) == 1, "记了 1 条")
    r = S.TIE_REC[0]
    check(r["n_tied"] == 1 and r["rank"] == -1,
          f"选中格**不是**最高分格 ⇒ n_tied=1 且 rank=-1（实得 {r['n_tied']}/{r['rank']}）")
    S.reset_tie_rec()
    S.record_choice(scores, (6, 4), 0, 0)
    r = S.TIE_REC[0]
    check(r["n_tied"] == 1 and r["rank"] == 0,
          f"选中格是唯一最高分 ⇒ n_tied=1 rank=0（实得 {r['n_tied']}/{r['rank']}）")
    S.reset_tie_rec()
    flat = {(4, 4): 0.0, (5, 4): 0.0, (6, 4): 0.0}          # 三格全平
    S.record_choice(flat, (4, 4), 0, 0)
    S.record_choice(flat, (5, 4), 0, 0)
    S.record_choice(flat, (6, 4), 0, 0)
    ranks = [x["rank"] for x in S.TIE_REC]
    nts = {x["n_tied"] for x in S.TIE_REC}
    check(nts == {3}, f"三格全平 ⇒ n_tied=3（实得 {nts}）")
    check(ranks == [0, 1, 2], f"rank = 在 (x,y) 升序里的下标 = [0,1,2]（实得 {ranks}）")
    check(all(x["n_cand"] == 3 for x in S.TIE_REC), "n_cand = 被打分的格数 = 3")

    # ── ③ drain 取走并清空 ──────────────────────────────────────────────
    print("③ drain")
    got = S.drain_tie_rec()
    check(len(got) == 3, f"drain 取到 3 条（实得 {len(got)}）")
    check(len(S.TIE_REC) == 0, "drain 之后 TIE_REC 为空")

    # ── ④ rank 与两种平局键 ─────────────────────────────────────────────
    print("④ x vs random 的 rank 分布")
    flat = {(x, y): 0.0 for x in range(4, 9) for y in (4, 7)}
    os.environ[S.TIEBREAK_ENV] = "x"
    ranks_x = []
    for player in (0, 1):
        for cls in (0, 17):
            chosen = S.order_cells_s1hp(flat, state=None, player=player, cls=cls)[0][0]
            S.record_choice(flat, chosen, player, cls)
            ranks_x.append(S.TIE_REC[-1]["rank"])
    check(set(ranks_x) == {0}, f"x 模式：rank 恒 0（实得 {ranks_x}）")
    os.environ[S.TIEBREAK_ENV] = "random"
    ranks_r = []
    for player in (0, 1):
        for cls in (0, 17, 16, 18):
            chosen = S.order_cells_s1hp(flat, state=None, player=player, cls=cls)[0][0]
            S.record_choice(flat, chosen, player, cls)
            ranks_r.append(S.TIE_REC[-1]["rank"])
    print(f"     random 模式的 rank = {ranks_r}（n_tied 恒 {S.TIE_REC[-1]['n_tied']}）")
    check(any(r > 0 for r in ranks_r),
          "random 模式至少有一次选到并列里的非首位（= 平局键真的改了选点）")
    # 可复现：同 (seed, player, cls) 两次 ⇒ 同一格
    a = S.order_cells_s1hp(flat, state=None, player=0, cls=0)
    b = S.order_cells_s1hp(flat, state=None, player=0, cls=0)
    check(a == b, "同 seed/player/cls 两次排序逐位相同（可复现）")
    os.environ[S.TIEBREAK_ENV] = "x"
    os.environ.pop(S.REC_ENV, None)
    S.reset_tie_rec()

    # ── ⑤ 建塔合法格的 x 范围（座位归一用）──────────────────────────────
    from SDK.utils.constants import HIGHLAND_CELLS
    print("⑤ HIGHLAND_CELLS 的 x / y 范围（dx = x − min_x 的基准）")
    for p in (0, 1):
        xs = [int(c[0]) for c in HIGHLAND_CELLS[p]]
        ys = [int(c[1]) for c in HIGHLAND_CELLS[p]]
        print(f"     P{p}: x ∈ [{min(xs)}, {max(xs)}]  y ∈ [{min(ys)}, {max(ys)}]  n={len(xs)}")

    print(f"\n{'✅ 全部通过' if _BAD == 0 else '❌ 有失败'}（{_OK}/{_OK + _BAD}）")
    return 0 if _BAD == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
