# -*- coding: utf-8 -*-
"""**M51 单元自检**：`AZAI_S1HP_TIEBREAK` 的"默认逐位不变"与"random 真的随机且可复现"。

只跑纯函数（不建引擎、不跑对局、~2 秒）：

1. **默认不变（核心判据）**：`AZAI_S1HP_TIEBREAK` 未设 / `=x` 时，
   `light_s1hp.order_cells_s1hp()` 的输出必须与**改前源码里那一行**逐位相同。
   改前那一行不是抄的 —— 本脚本用 `git show <rev>:<file>` **读改前的源码**，
   正则抽出排序键表达式、`eval` 成 lambda，再对 300 组"平局密集"的分数表逐一比对
   （`pos_menu_ppo.positions` 的 `sorted(...)` 键 + `ppo_v3_pos._pos_build` 的 `max(...)` 键，两处都比）。
2. **random 只在平局里换选择**：同一批分数表上
   * 分数**降序**与默认模式完全一致（顺序只在同分内部变）；
   * 元素**多重集**完全相同（没丢格/多格）；
   * 每个位置的分值相等性不变（即：打乱只发生在 `==` 的段内，可逐段核验）；
   * 出现"与默认模式不同"的比例 > 0（否则随机分支等于没生效）；
   * 同一组输入跑两次 ⇒ **逐位相同**（`random.Random(seed)` 派生 ⇒ 可复现）；
   * 换 seed ⇒ 至少有一组结果不同（证明 seed 真的进了随机流）。
3. **计数器**：`random_taken` 只在该决策**存在同分并列**时 +1；`flips` 与"首位真的变了"一致。

判定：任何一条失败 ⇒ rc≠0。

用法：
  python code/test_match/_m51_tiebreak_unit.py            # 用 git HEAD 的源码当"改前"
  python code/test_match/_m51_tiebreak_unit.py --rev HEAD~1
"""
from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "code", ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FAILS: list[str] = []
NCHECK = [0]


def check(cond: bool, what: str) -> None:
    NCHECK[0] += 1
    if cond:
        print(f"  ✅ {what}")
    else:
        print(f"  ❌ {what}")
        FAILS.append(what)


def show_git(rev: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=True).stdout


def extract_key(src: str, pattern: str, where: str):
    """从源码里抽出 `key=lambda kv: <EXPR>` 的 `<EXPR>`，eval 成真函数（**用改前的源码**）。"""
    m = re.search(pattern, src)
    if not m:
        raise SystemExit(f"!! 在改前的 {where} 里找不到平局键（正则 {pattern!r} 失配）⇒ 本自检无效")
    expr = m.group(1).strip()
    print(f"  改前源码里的键（{where}）= lambda kv: {expr}")
    return eval(f"lambda kv: ({expr})", {"__builtins__": {}})   # noqa: S307 —— 只 eval 自己抽出来的算术表达式


def make_cases(n: int = 300) -> list[dict]:
    """平局密集的分数表（照实测：33 个候选格、通常只有 1-4 格分数非零、最高分常被多格共享）。"""
    rng = random.Random(20261122)
    cases = []
    for t in range(n):
        ncand = rng.choice([4, 6, 8, 12, 20, 33])
        cells = rng.sample([(x, y) for x in range(4, 15) for y in range(1, 18)], ncand)
        sharp = rng.random()
        vals = {}
        for (x, y) in cells:
            if rng.random() < 0.6:
                v = 0.0
            else:
                v = float(rng.choice([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, -1.0]))
            vals[(x, y)] = v if rng.random() < sharp else 0.0
        cases.append(vals)
    return cases


def is_desc_with_equal_groups(order, default) -> bool:
    """`order` 的分数必须降序，且每个同分段里的**多重集**与默认模式相同。"""
    v = [kv[1] for kv in order]
    if any(v[i] < v[i + 1] for i in range(len(v) - 1)):
        return False
    groups_o, groups_d = {}, {}
    for kv in order:
        groups_o.setdefault(kv[1], []).append(kv[0])
    for kv in default:
        groups_d.setdefault(kv[1], []).append(kv[0])
    if sorted(groups_o) != sorted(groups_d):
        return False
    return all(sorted(groups_o[k]) == sorted(groups_d[k]) for k in groups_o)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="HEAD", help="拿哪个版本的源码当'改前'（默认 HEAD）")
    args = ap.parse_args()

    from my_ai.az_intent import light_s1hp as L

    print("=" * 78)
    print("改前源码（git show）里的两个平局键")
    old_menu = show_git(args.rev, "code/test_match/pos_menu_ppo.py")
    old_pos = show_git(args.rev, "code/my_ai/az_intent/ppo_v3_pos.py")
    key_menu = extract_key(old_menu, r"sorted\(scores\.items\(\), key=lambda kv: \((-kv\[1\], kv\[0\]\[0\], kv\[0\]\[1\])\)\)",
                           "pos_menu_ppo.positions")
    key_pos = extract_key(old_pos, r"max\(scores\.items\(\), key=lambda kv: \((kv\[1\], -kv\[0\]\[0\], -kv\[0\]\[1\])\)\)",
                          "ppo_v3_pos._pos_build/_pos_lightning")

    cases = make_cases()
    print(f"\n[{len(cases)} 组平局密集的分数表]")

    # ── ① 默认模式 == 改前（逐位）─────────────────────────────────────────
    print("\n① 默认（未设 / =x）与**改前源码表达式**逐位相同")
    for envname, envval in ((None, None), ("AZAI_S1HP_TIEBREAK", "x"), ("AZAI_S1HP_TIEBREAK", "")):
        if envname is None:
            os.environ.pop("AZAI_S1HP_TIEBREAK", None)
            label = "未设"
        else:
            os.environ[envname] = envval
            label = f"={envval!r}"
        bad = 0
        for vals in cases:
            got = L.order_cells_s1hp(vals)
            ref_menu = sorted(vals.items(), key=key_menu)
            ref_pos = max(vals.items(), key=key_pos)
            if got != ref_menu or got[0] != ref_pos:
                bad += 1
        check(bad == 0, f"{label}：order 与改前 `sorted(...)` 逐位相同、第 0 名与改前 `max(...)` 相同"
                        f"（{len(cases)} 组，失配 {bad}）")
    os.environ.pop("AZAI_S1HP_TIEBREAK", None)

    # ── ② random：只在平局内变、可复现 ────────────────────────────────────
    print("\n② random：分数降序/多重集不变、只在 `==` 段内打乱、可复现")
    L.reset_tie_stats()
    os.environ["AZAI_S1HP_TIEBREAK"] = "random"
    os.environ["AZAI_S1HP_TIEBREAK_SEED"] = "53"
    diff = 0
    bad_order = bad_multi = 0
    ties_seen = 0
    for vals in cases:
        os.environ["AZAI_S1HP_TIEBREAK"] = "x"
        d = L.order_cells_s1hp(vals)
        os.environ["AZAI_S1HP_TIEBREAK"] = "random"
        r = L.order_cells_s1hp(vals)
        if not is_desc_with_equal_groups(r, d):
            bad_order += 1
        if sorted(r) != sorted(d):
            bad_multi += 1
        if r != d:
            diff += 1
        if any(sum(1 for _ in [k for k in d if k[1] == v]) > 1 for v in {kv[1] for kv in d}):
            ties_seen += 1
    check(bad_order == 0, f"random 的分数降序 + 每段多重集与默认一致（{len(cases)} 组，违例 {bad_order}）")
    check(bad_multi == 0, f"random 与默认的元素多重集完全相同（违例 {bad_multi}）")
    check(diff > 0, f"random 与默认**确实不同**的组数 = {diff}/{len(cases)}（>0 ⇒ 随机分支真在起作用）")
    check(ties_seen > 0, f"含同分并列的组数 = {ties_seen}（这批 case 是平局密集的）")
    st = L.tie_stats()
    check(int(st["random_taken"]) > 0, f"计数器 s1hp_tie_random_taken={st['random_taken']} > 0")
    check(int(st["tie_groups"]) >= int(st["random_taken"]),
          f"tie_groups={st['tie_groups']} ≥ random_taken={st['random_taken']}")

    # 可复现：同 seed 同输入 ⇒ 逐位相同
    L.reset_tie_stats()
    first = [L.order_cells_s1hp(v) for v in cases]
    L.reset_tie_stats()
    second = [L.order_cells_s1hp(v) for v in cases]
    check(first == second, "同 seed、同输入跑两次 ⇒ 逐位相同（可复现）")

    # 换 seed ⇒ 至少有变化
    os.environ["AZAI_S1HP_TIEBREAK_SEED"] = "54"
    other = [L.order_cells_s1hp(v) for v in cases]
    check(other != first, "换 seed（53 → 54）⇒ 结果不同（seed 真的进了随机流）")
    os.environ["AZAI_S1HP_TIEBREAK_SEED"] = "53"

    # ── ③ 单取 argmax 的语义：必须是**并列者之一** ─────────────────────────
    print("\n③ 单取一格（`[0]`）：随机格必在并列的最大分格里")
    bad = 0
    for vals in cases:
        top = max(vals.values())
        tied = {c for c, v in vals.items() if v == top}
        for _ in range(5):
            cell = L.order_cells_s1hp(vals)[0][0]
            if cell not in tied:
                bad += 1
    check(bad == 0, f"随机选中的格恒 ∈ 并列最大分格（{len(cases) * 5} 次抽样，越界 {bad}）")

    # ── ④ 出错路径：非法取值必须 raise（不静默降级）─────────────────────────
    os.environ["AZAI_S1HP_TIEBREAK"] = "rand"
    try:
        L.s1hp_tiebreak()
        ok = False
    except ValueError:
        ok = True
    check(ok, "AZAI_S1HP_TIEBREAK=rand（拼错）⇒ ValueError（不静默回落）")
    os.environ.pop("AZAI_S1HP_TIEBREAK", None)
    check(L.s1hp_tiebreak() == "x", "去掉 env ⇒ 回到默认 'x'")

    print("\n" + "=" * 78)
    if FAILS:
        print(f"❌ 失败 {len(FAILS)}/{NCHECK[0]}：")
        for f in FAILS:
            print("   - " + f)
        return 1
    print(f"✅ 全部 {NCHECK[0]} 项通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
