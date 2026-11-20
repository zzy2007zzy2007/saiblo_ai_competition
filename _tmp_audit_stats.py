"""进度文件/status 的胜负统计**审计器**（2026-11-20，只读 + 合成日志）。

三个用途：

1. `--tag <TAG>`：对一批 ladder 日志按**四种口径**重算胜负，把差异并排打出来
   - `old`   = 已修的旧启发式 `"az_bridge_ai" in p0_label`（= "P0 是否赢"，自对弈恒真）
   - `label` = 提交 a1c5e4e 的修法（按 token 的 `r` 后缀取 AI0 标签，再比 winner 标签）
   - `side`  = **严格口径**（`ai0_side` + `winner_side`，与标签无关）
   - `p0`    = "P0 是否赢"（对照）
2. `--golden`：用 `match_results/m31_rng_actor2.json`（A=B 同 ckpt、`--rng-mode actor`、
   32 局 = 16 seeds×2，**金标准 = AI0 16 胜 16 负 / 0 双杀 / 每 seed 血量互换**）
   合成一批 ladder 日志到 `match_results/ladder_logs/AUDIT_AB_ACTOR32/`，再喂给
   真实的三处统计（status 写入器 / `_tmp_ladder` 汇总 / `analyze_paired.py`）。
3. `--status <TAG>`：把 status 的**每个字段**按代码复算一遍，用于解释 `无效` 到底在数什么。

用法:
    $P _tmp_audit_stats.py --tag M31_UCB_VS_FLAT --tokens "7 7r 8 8r ..."
    $P _tmp_audit_stats.py --golden
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
LOG_ROOT = REPO / "match_results" / "ladder_logs"
sys.path.insert(0, str(REPO))
for _s in (sys.stdout, sys.stderr):      # 与 _tmp_ladder 同样的保护：cp936 下不许崩
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

# 与 `_tmp_ladder.RESULT_RE` 完全一致（逐字符对齐，任何差异都是审计对象）
RESULT_RE = re.compile(
    r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?verdict=(\S+) "
    r"engine_winner=(\S+) rounds=(\S+) terminal=(\S+) base_hp=(\d+),(\d+) coins=(\d+),(\d+)")

A = "az_bridge_ai_ppo"      # 金标准批次里 A/B 同名（同一个 ckpt）⇒ 标签**相同**
GOLDEN_TAG = "AUDIT_AB_ACTOR32"
GOLDEN_JSON = REPO / "match_results" / "m31_rng_actor2.json"


def parse_result(p: Path) -> dict | None:
    """只取**最后一条** RESULT（重试会覆盖同一文件，只有最新一条算数）。"""
    last = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RESULT_RE.search(ln)
        if m:
            last = m
    if last is None:
        return None
    g = last.groups()
    hp = (int(g[9]), int(g[10]))
    ws = g[4]
    if ws is None and g[5] != "aborted":          # 旧日志兜底（与 read_game:698-700 同）
        ws = "p0" if hp[0] > hp[1] else ("p1" if hp[1] > hp[0] else None)
    return {"p0": g[1], "p1": g[2], "winner": g[3], "winner_side": ws,
            "verdict": g[5], "engine_winner": g[6], "rounds": int(g[7]),
            "hp": hp, "coins": (int(g[11]), int(g[12]))}


def ai0_side(tok: str) -> str:
    """token 约定：`7` ⇒ AI0 坐 P0；`7r` ⇒ AI0 坐 P1。**与标签无关，唯一可信的座位信息。**"""
    return "p1" if str(tok).endswith("r") else "p0"


def judge(g: dict, tok: str, mode: str) -> bool | None:
    """`mode` 口径下 AI0 是否赢；None = 判不了。"""
    ws = g.get("winner_side")
    p0l, p1l = g["p0"], g["p1"]
    if mode == "side":
        return None if ws not in ("p0", "p1") else (ws == ai0_side(tok))
    if mode == "p0":
        return None if ws not in ("p0", "p1") else (ws == "p0")
    if mode == "old":                     # 旧启发式：AI0 恒当 P0
        return None if ws not in ("p0", "p1") else (ws == "p0")
    if mode == "label":                   # a1c5e4e：按 r 后缀取 AI0 标签再比 winner 标签
        ws = g.get("winner_side")
        if ws not in ("p0", "p1"):
            return None
        a0 = p1l if str(tok).endswith("r") else p0l
        return (p0l if ws == "p0" else p1l) == a0
    raise SystemExit(f"bad mode {mode}")


def tally(dirp: Path, tokens: list[str]) -> dict:
    recs = {}
    for t in tokens:
        p = dirp / f"{t}.log"
        recs[t] = parse_result(p) if p.is_file() else None
    out = {"recs": recs}
    for mode in ("old", "label", "side", "p0"):
        w = l = inv = 0
        for t, g in recs.items():
            if g is None or g["winner"] == "INVALID":
                inv += 1
                continue
            j = judge(g, t, mode)
            if j is None:
                inv += 1
            elif j:
                w += 1
            else:
                l += 1
        out[mode] = (w, l, inv)
    return out


def cmd_tag(args) -> int:
    dirp = (Path(args.logs_root) if args.logs_root else LOG_ROOT) / args.tag
    toks = args.tokens.split()
    r = tally(dirp, toks)
    print(f"=== {args.tag}: {len(toks)} token（{dirp}）===")
    print(f"{'token':8s} {'p0':22s} {'p1':22s} {'winner':22s} {'side':5s} {'hp':10s} "
          f"{'AI0座位':6s} {'old':4s} {'label':6s} {'side':5s}")
    for t in toks:
        g = r["recs"][t]
        if g is None:
            print(f"{t:8s} (无 RESULT / 未结束)")
            continue
        o, lb, sd = judge(g, t, "old"), judge(g, t, "label"), judge(g, t, "side")
        f = lambda v: "-" if v is None else ("胜" if v else "负")  # noqa: E731
        print(f"{t:8s} {g['p0']:22s} {g['p1']:22s} {g['winner']:22s} "
              f"{str(g['winner_side']):5s} {str(g['hp']):10s} {ai0_side(t):6s} "
              f"{f(o):4s} {f(lb):6s} {f(sd):5s}")
    print()
    for mode, name in (("old", "旧启发式(=P0 是否赢)"), ("label", "a1c5e4e 修法(比标签，A=B 时恒胜)"),
                       ("side", "**严格口径(AI0 座位)**"), ("p0", "P0 是否赢")):
        w, l, i = r[mode]
        print(f"  {name:32s} W={w:3d} L={l:3d} 无效/未结束={i:3d}")
    # 座位分布 & Δhp(A−B)
    seat = {"p0": 0, "p1": 0}
    dh = []
    for t, g in r["recs"].items():
        if g is None or g["winner"] == "INVALID" or g["winner_side"] not in ("p0", "p1"):
            continue
        seat[g["winner_side"]] += 1
        s = 1 if ai0_side(t) == "p0" else -1
        dh.append(s * (g["hp"][0] - g["hp"][1]))
    if dh:
        print(f"  座位 0 胜 {seat['p0']}/{len(dh)} = {100 * seat['p0'] / len(dh):.1f}%"
              f"  座位 1 胜 {seat['p1']}/{len(dh)}")
        print(f"  dhp(AI0 - 对手) = {sum(dh) / len(dh):+.2f}（= +1/-1 × (base_hp[0] - base_hp[1]) 逐局符号化）")
    return 0


def status_count(dirp: Path, tokens: list[str], mode: str) -> dict:
    """复刻 `_tmp_ladder.run_one` 里 status 的计数（三种口径），并给出**正确的**无效定义。

    `无效` 的旧定义（a1c5e4e 之前之后都一样）= 「日志存在但没有可用的 winner_side」
    ⇒ **把还在飞的局也算成无效**。正确应拆成三段：
      已结束(done, 含无效) / 在跑(running) / 未开始(pending)，且三段之和 = total。
    """
    w = l = 0
    done = 0            # 有 RESULT 且不是 INVALID
    invalid = 0         # 有 RESULT 但 verdict != engine 或 winner=INVALID（真·无效）
    running = 0         # 有日志、无 RESULT
    pending = 0         # 连日志都还没有
    old_inv = 0         # 旧 `_inv` 的计数
    for t in tokens:
        p = dirp / f"{t}.log"
        if not p.is_file():
            pending += 1
            old_inv += 0
            continue
        g = parse_result(p)
        if g is None:
            running += 1
            old_inv += 1
            continue
        if g["winner"] == "INVALID" or g["verdict"] != "engine":
            invalid += 1
            old_inv += 1
            continue
        j = judge(g, t, mode)
        if j is None:
            old_inv += 1
            invalid += 1
            continue
        done += 1
        if j:
            w += 1
        else:
            l += 1
    return {"W": w, "L": l, "done_finished": done, "invalid": invalid,
            "running": running, "pending": pending, "old_inv": old_inv}


def synth_golden() -> tuple[Path, list[str]]:
    """把 `m31_rng_actor2.json` 的 32 局合成为 ladder 日志（A=B 同名，标签相同）。"""
    if not GOLDEN_JSON.is_file():
        raise SystemExit(f"!! 找不到金标准文件 {GOLDEN_JSON}（`match_results/` 在 .gitignore 里，"
                         f"换机器/新 clone 时没有它）⇒ 见 docs/progress_stats_audit_20261120.md §3.1 "
                         f"（a_wins/b_wins=16/16、pair splits=16、dhp_mean=0.0）")
    j = json.loads(GOLDEN_JSON.read_text(encoding="utf-8"))
    assert j["rng_mode"] == "actor" and j["ckpt_a"] == j["ckpt_b"], "金标准批次口径不对"
    assert (j["a_wins"], j["b_wins"]) == (16, 16), (j["a_wins"], j["b_wins"])
    d = LOG_ROOT / GOLDEN_TAG
    d.mkdir(parents=True, exist_ok=True)
    toks = []
    for seed, seat_a, a_hp, b_hp, winner in j["per_seed"]:
        tok = str(seed) + ("r" if int(seat_a) == 1 else "")
        toks.append(tok)
        a_s, b_s = ("p0", "p1") if int(seat_a) == 0 else ("p1", "p0")
        winner_side = a_s if winner == "a" else b_s
        hp = (a_hp, b_hp) if a_s == "p0" else (b_hp, a_hp)
        rounds = 400                      # 每对相同（精确镜像要求）
        coins = (100 + hp[0], 100 + hp[1])
        eng = 0 if winner_side == "p0" else 1
        lines = [
            "[bridge] 合成日志（_tmp_audit_stats.py --golden）：A=B 同 ckpt、rng-mode=actor",
            f"  [round 5] p0({A}) 原文='BUILD (4,16)' -> (Operation(OperationType.BUILD_TOWER, 4, 16),)",
            f"  [round 5] p1({A}) 原文='BUILD (5,11)' -> (Operation(OperationType.BUILD_TOWER, 5, 11),)",
            f"  RESULT seed={seed} p0={A} p1={A} winner={A} winner_side={winner_side} "
            f"verdict=engine engine_winner={eng} rounds={rounds} terminal=True "
            f"base_hp={hp[0]},{hp[1]} coins={coins[0]},{coins[1]} illegal=0",
        ]
        (d / f"{tok}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[golden] 合成 {len(toks)} 局 -> {d}")
    return d, toks


def cmd_golden(args) -> int:
    d, toks = synth_golden()
    r = tally(d, toks)
    print("\n=== 金标准批次（A=B 同 ckpt，actor 播种，期望 AI0 16-16 / 0 双杀）===")
    for mode in ("old", "label", "side", "p0"):
        w, l, i = r[mode]
        print(f"  {mode:6s}: W={w:2d} L={l:2d} 无效={i:2d}"
              f"{'   ← 与金标准一致' if (w, l) == (16, 16) else ''}")
    # 每个 seed 是否精确镜像：**按座位的读数字段应逐字段相同**（同一盘棋、两臂交换座位），
    # 而**按臂的 hp**（a_hp/b_hp）互为相反数。两者是同一件事的两种写法。
    bad = []
    for k in range(0, len(toks), 2):
        t0, t1 = toks[k], toks[k + 1]
        g0, g1 = r["recs"][t0], r["recs"][t1]
        if g0["hp"] != g1["hp"] or g0["rounds"] != g1["rounds"]:
            bad.append((t0, g0["hp"], g1["hp"]))
    print(f"  每 seed 按座位读数相同（精确镜像）检查: {'全部通过' if not bad else '失败 ' + str(bad)}")
    # 真实 status 写入器（refactor 后可调用）
    sys.path.insert(0, str(REPO))
    import _tmp_ladder as L                                     # noqa: E402
    st = status_count(d, toks, "side")
    print(f"\n=== 同一批喂给 status 的三套口径 ===")
    print(f"  old   : W={r['old'][0]} L={r['old'][1]} 无效(old _inv)={st['old_inv']}")
    print(f"  label : W={r['label'][0]} L={r['label'][1]}")
    print(f"  side  : W={r['side'][0]} L={r['side'][1]}")
    if hasattr(L, "update_status"):
        import os
        os.environ["DSH_PROGRESS_DIR_STAMP"] = "audit_" + GOLDEN_TAG
        L._TAG = GOLDEN_TAG
        L.update_status(GOLDEN_TAG, toks, started=None)
        import progress as _pg
        txt = (_pg.progress_dir(GOLDEN_TAG) / "status.txt").read_text(encoding="utf-8")
        print("\n--- 真实 status.txt ---\n" + txt)
    else:
        print("\n!! _tmp_ladder 里还没有 update_status（未重构）")
    return 0


def cmd_status(args) -> int:
    dirp = (Path(args.logs_root) if args.logs_root else LOG_ROOT) / args.tag
    toks = args.tokens.split()
    for mode in ("old", "label", "side"):
        s = status_count(dirp, toks, mode)
        print(f"  mode={mode:6s} done(W+L)={s['W'] + s['L']:2d} W={s['W']:2d} L={s['L']:2d} "
              f"真无效={s['invalid']:2d} 在跑={s['running']:2d} 未开始={s['pending']:2d} "
              f"| 旧 `无效` 值={s['old_inv']:2d}  (total={len(toks)})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--tokens", default="")
    ap.add_argument("--logs-root", default=None)
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.golden:
        return cmd_golden(args)
    if args.status:
        return cmd_status(args)
    return cmd_tag(args)


if __name__ == "__main__":
    raise SystemExit(main())
