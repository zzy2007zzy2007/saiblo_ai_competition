"""把 E6 两臂的 `train.jsonl` 画成**类分布曲线**（用户 2026-11-23 要求：判断 β 够不够大要看它）。

为什么不是只看 `explore_over_r`：
    `Σ|r_aux|/Σ|r_true|` 只说明"扰动相对**原始奖励**有多大"，而决定策略会不会改的是**优势**，
    且真正想看到的是**行为变了没有**。所以这里直接报逐 iter 的类份额曲线：
      * `HOLD%` / `BUILD%` / `DOWN%` / `LIGHT%` / `UP%`（升级 = 类 1..15）；
      * **稀有类份额** = 类 {2,3,4,6,7,8,10,11,12,14,15,21,22} 的份额和（这 13 个是
        "结构性几乎不可用"的那批：二阶升级要 200 币之类，见 `docs/e5a_critic_noq_20261122.md` §3）；
      * 另外单列 **19:DEFLECTOR / 20:EVASION**（E6a 从零的 iter0 里它们各出现过几百次，
        是"低概率但真的可选"的类，探索奖励最该把它们抬起来）；
      * 每 iter 的 `explore_over_r` / `explore_beta`（有效 β）/ `explained_var`。

用法：
    python code/test_match/analyze_e6_class_curve.py \
        --arm e6a=training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl \
        --arm e6b=training_history/ppo_v3_e6b_scratch_explore/train.jsonl \
        --every 5
    # 只有一个臂也行；`--every 1` 打全部 iter
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:                                                     # 类名（没有就退回类号）
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from my_ai.az_intent.ppo_v3_pos import class_semantics  # noqa: E402
except Exception:                                        # noqa: BLE001
    def class_semantics(k: int) -> str:                  # type: ignore[misc]
        return f"cls{k}"

HOLD, DOWN, LIGHT = 23, 16, 17
UPGRADES = tuple(range(1, 16))
#: 结构性几乎不可用的 13 个类（E5a 的 buffer 里 24 个槽只出现过 11 个）
RARE = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 21, 22)
SEMI = (19, 20)                                          # 低概率但真可选


def load(path: str) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        print(f"[curve] ⚠️ 没有 {p}（跳过）", file=sys.stderr)
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def shares(row: dict) -> dict[str, float]:
    h = [float(x) for x in row["class_hist"]]
    tot = sum(h) or 1.0
    pct = [100.0 * x / tot for x in h]
    out = {"n": float(row["n"]), "HOLD": pct[HOLD], "BUILD": pct[0], "DOWN": pct[DOWN],
           "LIGHT": pct[LIGHT], "UP": sum(pct[k] for k in UPGRADES),
           "RARE13": sum(pct[k] for k in RARE), "SEMI(19+20)": sum(pct[k] for k in SEMI)}
    for k in SEMI:
        out[f"c{k}"] = pct[k]                       # 定长键（名字只在表头打印，避免 KeyError）
    out["ev"] = row.get("explained_var")
    out["over_r"] = row.get("explore_over_r")
    out["beta"] = row.get("explore_beta")
    out["hold_pct"] = row.get("hold_pct")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E6 两臂的类分布曲线（逐 iter 份额 + 稀有类份额）")
    ap.add_argument("--arm", action="append", required=True,
                    help="`名字=path/train.jsonl`，可给多次（例 e6a=... e6b=...）")
    ap.add_argument("--every", type=int, default=5, help="每隔几个 iter 打一行（默认 5）")
    ap.add_argument("--json", default="", help="把读到的逐 iter 表写进这个 json（可选）")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                # noqa: BLE001
            pass

    dump: dict[str, list[dict]] = {}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        rows = load(path)
        if not rows:
            continue
        tbl = [{"iter": r["iter"], **shares(r)} for r in rows]
        dump[name] = tbl
        print(f"\n=== {name}（{len(tbl)} iter，{path}）===")
        head = (f"{'iter':>4} {'n':>7} {'HOLD%':>6} {'BUILD%':>6} {'DOWN%':>6} {'LIGHT%':>7} "
                f"{'UP%':>6} {'RARE13%':>8} "
                f"{('c19:' + class_semantics(19))[:9]:>9} {('c20:' + class_semantics(20))[:9]:>9} "
                f"{'ev':>7} {'over_r':>7} {'beta':>7}")
        print(head)
        print("-" * len(head))
        for t in tbl:
            if t["iter"] % max(int(args.every), 1) and t["iter"] != tbl[-1]["iter"]:
                continue
            ev = "  None " if t["ev"] is None else f"{t['ev']:7.4f}"
            orr = "   —   " if t["over_r"] is None else f"{100 * t['over_r']:6.2f}%"
            bt = "   —   " if t["beta"] is None else f"{t['beta']:7.5f}"
            print(f"{t['iter']:>4} {t['n']:>7.0f} {t['HOLD']:>6.2f} {t['BUILD']:>6.2f} "
                  f"{t['DOWN']:>6.2f} {t['LIGHT']:>7.2f} {t['UP']:>6.2f} {t['RARE13']:>8.3f} "
                  f"{t['c19']:>9.2f} {t['c20']:>9.2f} {ev} {orr} {bt}")

    if len(dump) >= 2:
        (na, ta), (nb, tb) = list(dump.items())[:2]
        ia = {t["iter"]: t for t in ta}
        ib = {t["iter"]: t for t in tb}
        common = sorted(set(ia) & set(ib))
        if common:
            print(f"\n=== 同 iter 对照（{na} − {nb}，共 {len(common)} 个共同 iter）===")
            head = (f"{'iter':>4} {'HOLD':>15} {'BUILD':>15} {'DOWN':>15} {'LIGHT':>15} "
                    f"{'UP':>15} {'19+20':>15}")
            print(head)
            print("-" * len(head))
            for it in common:
                a, b = ia[it], ib[it]
                cells = []
                for key in ("HOLD", "BUILD", "DOWN", "LIGHT", "UP", None):
                    if key is None:
                        va = a["SEMI(19+20)"]
                        vb = b["SEMI(19+20)"]
                    else:
                        va, vb = a[key], b[key]
                    cells.append(f"{va:6.2f}/{vb:6.2f}{va - vb:+5.2f}")
                print(f"{it:>4} " + " ".join(f"{c:>15}" for c in cells))
            d = [ia[i]["HOLD"] - ib[i]["HOLD"] for i in common]
            print(f"  HOLD 差（{na}−{nb}）均值 {sum(d) / len(d):+.2f} pp；"
                  f"LIGHT 差均值 {sum(ia[i]['LIGHT'] - ib[i]['LIGHT'] for i in common) / len(common):+.2f} pp")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[curve] → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
