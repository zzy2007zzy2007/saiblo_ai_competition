"""M30 分析：镜像 A/B（A=阶段1 PPO 菜单 / B=阶段1 mc_quiet）+ 行为读数（塔数/等级/升级率/HOLD%）。

数据来源：
* `match_results/ladder_logs/<TAG>/*.log` 的 `RESULT` 行（胜者 / base_hp）；
* `match_results/m20_ppo_vs_external/<TAG>/stderr/ai{0,1}_*_seed<N>.stderr.log` 的逐回合 trace
  （`round= hp= coins= towers= lv= lv_opp= ...`）与退出报告（`hold=`/`dec_n=`）。
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent
TAG = "M30_PPO_VS_QUIET"
LADDER = REPO / "match_results" / "ladder_logs" / TAG
ERR = REPO / "match_results" / "m20_ppo_vs_external" / TAG / "stderr"

RE_RESULT = re.compile(
    r"RESULT seed=(\S+) p0=(\S+) p1=(\S+) winner=(\S+) winner_side=(\S+) verdict=(\S+) "
    r"engine_winner=(\S+) rounds=(\d+) terminal=(\S+) base_hp=(\d+),(\d+)")
RE_TRACE = re.compile(r"round=(\d+) hp=\[(\d+), (\d+)\] coins=\[(\d+), (\d+)\] towers=(\d+) "
                      r"lv=\[(.*?)\] lv_opp=\[(.*?)\]")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def parse_results() -> list[dict]:
    """⚠️ 2026-11-20 审计修两处口径错（`docs/progress_stats_audit_20261120.md` §2-E）：

    1. `token` 原来是 `RE_RESULT` 的 group(1) = **seed 数字**，`r` 后缀被丢掉 ⇒ 同一 seed 的
       两局（`7` / `7r`）无法区分，AI0 坐哪一侧的信息**在最入口就丢了**。现改成取**文件名**。
    2. 胜负原来按 `winner.endswith("ppo")`（label 启发式）判 ⇒ 两臂同标签的自镜像批次恒真；
       现改成 **token 定 AI0 座位 + `winner_side` 定胜负**（与 `_tmp_ladder._ai0_won` 同口径）。
    """
    out = []
    for f in sorted(LADDER.glob("*.log")):
        tok = f.stem                                  # ← token（含 r 后缀）以**文件名**为准
        txt = f.read_text(encoding="utf-8", errors="replace")
        m = RE_RESULT.search(txt)
        if not m:
            continue
        hp = (int(m.group(10)), int(m.group(11)))     # hp = (P0 血, P1 血)
        ai0_side = 1 if tok.endswith("r") else 0      # `7` ⇒ AI0 坐 P0；`7r` ⇒ AI0 坐 P1
        ws = (m.group(5) or "").lower()
        if ws not in ("p0", "p1"):                    # 旧日志兜底：HP 不等时按 HP 判侧
            ws = "p0" if hp[0] > hp[1] else ("p1" if hp[1] > hp[0] else "")
        out.append({"tok": tok, "seed": int(tok.rstrip("r")), "seat_a": 0,
                    "p0": m.group(2), "p1": m.group(3), "winner": m.group(4),
                    "side": m.group(5), "verdict": m.group(6),
                    "rounds": int(m.group(8)), "terminal": m.group(9), "hp": hp,
                    "ai0_side": ai0_side,
                    "ai0_won": ws == ("p0" if ai0_side == 0 else "p1"),
                    # Δhp 必须是**我方 - 对手**：token 带 r 时 P0/P1 的差要取反
                    "dhp": (hp[0] - hp[1]) * (1 if ai0_side == 0 else -1)})
    return out


def behaviour() -> dict:
    """按 arm 汇总行为读数（从 stderr trace 推）。"""
    stats: dict[str, dict] = {}
    for f in sorted(ERR.glob("ai*_seed*.stderr.log")):
        arm = "A(ppo)" if "ppo" in f.name else ("B(quiet)" if "quiet" in f.name else f.name)
        s = stats.setdefault(arm, {"rounds": 0, "towers": 0, "lv": Counter(),
                                   "upg_events": 0, "hold": 0, "dec": 0, "n_games": 0})
        s["n_games"] += 1
        prev_lv: dict[tuple[int, int], int] = {}
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RE_TRACE.search(ln)
            if m:
                s["rounds"] += 1
                s["towers"] += int(m.group(6))
                our = m.group(7).strip()
                lv_now: dict[tuple[int, int], int] = {}
                for tup in re.findall(r"\((\d+), (\d+), (-?\d+)(?:, \d+)?\)", our):
                    x, y, lv = int(tup[0]), int(tup[1]), int(tup[2])
                    s["lv"][lv] += 1
                    lv_now[(x, y)] = lv
                    if (x, y) in prev_lv and lv > prev_lv[(x, y)]:
                        s["upg_events"] += 1
                prev_lv = lv_now
        m = re.search(r"退出报告: .*?dec_n=(\d+)", f.read_text(encoding="utf-8", errors="replace"))
        if m:
            s["dec"] += int(m.group(1))
        m2 = re.search(r"结束: .*?hold=(\d+)", f.read_text(encoding="utf-8", errors="replace"))
        if m2:
            s["hold"] += int(m2.group(1))
    return stats


def main() -> int:
    res = parse_results()
    print(f"=== {TAG}: {len(res)} 局 ===")
    if not res:
        print("（还没有 RESULT 行）")
    for r in res:
        print(f"  seed={r['tok']:4s} hp={r['hp']} winner={r['winner']} side={r['side']} "
              f"rounds={r['rounds']} verdict={r['verdict']}")
    n = len(res)
    if n:
        aw = sum(1 for r in res if r["ai0_won"])
        lo, hi = wilson(aw, n)
        # ⚠️ 2026-11-20 审计：原来是 `hp[0]-hp[1]`（= "P0 血 − P1 血"），却标成 **Δhp(A−B)**。
        #   镜像批次里两局的 P0−P1 恰好互为相反数 ⇒ 那个读数的均值**恒为 0**（M30 16D：−0.06），
        #   与真值 +8.69 差了整整一个量级方向。现在逐局按 AI0 的座位取符号。
        dhp = [r["dhp"] for r in res]
        mean = sum(dhp) / n
        se = (sum((d - mean) ** 2 for d in dhp) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
        print(f"\nAI0 胜 {aw}/{n} = {100.0 * aw / n:.1f}%（Wilson 95%CI "
              f"{100 * lo:.1f}–{100 * hi:.1f}%）；Δhp(AI0−对手) = {mean:+.2f} ± {se:.2f}")
    print("\n=== 行为读数（我方侧，逐回合 trace）===")
    for arm, s in behaviour().items():
        tot_lv = sum(s["lv"].values()) or 1
        r = max(s["rounds"], 1)
        dec = max(s["dec"], 1)
        print(f"  {arm}: 局数 {s['n_games']}；回合样本 {s['rounds']}；"
              f"平均塔数/回合(双方) {s['towers'] / r:.2f}；"
              f"L0/L1/L2 = {100.0 * s['lv'][0] / tot_lv:.1f}%/{100.0 * s['lv'][1] / tot_lv:.1f}%/"
              f"{100.0 * s['lv'][2] / tot_lv:.1f}%；"
              f"升级事件 {s['upg_events']}（{100.0 * s['upg_events'] / dec:.2f}/100 决策）；"
              f"HOLD {s['hold']}/{s['dec']} = {100.0 * s['hold'] / dec:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
