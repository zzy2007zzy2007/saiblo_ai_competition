#!/usr/bin/env python
"""**镜像 A/B：部署侧"类 logit 偏置"对战**（2026-11-27；SNIPER vs QUICK_PLUS）。

## 这是什么

用 `match_via_sdk.py` 起**两局同一份部署桥**（`code/test_match/ppo_bridge_ai.py`，
即 `ppo_v3_ai.py` 的壳），**两侧只差 `AZAI_LOGIT_BIAS`**：

| 臂 | `AZAI_LOGIT_BIAS` | 含义 |
|---|---|---|
| **A**（被测试臂） | `8:+15,6:-15,2:-15,...` | 把 **SNIPER**（类 8）的 logit 抬 +15、把其它 L2 类压低 |
| **B**（对照臂） | `6:+15,8:-15,2:-15,...` | 把 **QUICK_PLUS**（类 6）的 logit 抬 +15、把其它 L2 类压低 |

**成对座位**：每个 seed 打两局 —— `cfg=0` 时 A 坐 `p0`（AI0 先手），`cfg=1` 时
`token="<seed>r"` ⇒ **AI1 先手** ⇒ A（=AI1）坐 `p0`、B 坐 `p1`。两局合起来 = A/B 各坐一次先手。

读数方向（仓库统一约定，别读反）：**A 胜率 >50% 或 Δhp(A−B) > 0 ⇒ A 更好**。

## 为什么走桥（而不是 in-process 的 `eval_ppo_v3_vs_ppo.py`）

任务书要求"开关加在**部署侧 AI** 上，并且真在对局里生效"。⇒ 本脚本调**真的**协议桥
（`match_via_sdk.py` 起子进程、影子局面逐回合对拍），所以这里量到的就是**部署形态**的行为。
代价：每局 3 个进程（1 裁判 + 2 AI）⇒ `--jobs` 要小（机器上还有训练在跑，纪律 ≤8 进程）。

## 读数（都从产物里算，不靠日志文本猜）

* `run.log` 的 `RESULT ...` 行 ⇒ 胜负 / `base_hp` / `coins` / `rounds` / `illegal`；
* 每侧 `AZAI_PPO_DEC_LOG` 的逐决策 JSONL ⇒ **类分布** / L2 类分布 / 真的发出去了哪些 upgrade op
  （`op_type=12`，`arg1` = **目标 TowerType**：`23`=SNIPER、`21`=QUICK_PLUS）/ 金币分布
  （靠 `AZAI_PPO_DEC_LOG_EXTRA=1` 记的 `coins`）/ 每类可用性（`cls_avail`）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# 冒烟（8 局 = 4 seed × 2 座位）
$P code/test_match/run_logit_bias_ab.py --ckpt <ckpt> --seeds 9500001-9500004 --jobs 2 \
   --rounds 512 --tag smoke --out-dir match_results/logit_bias/smoke
# 正式（64 局 = 32 seed × 2 座位）
$P code/test_match/run_logit_bias_ab.py --ckpt <ckpt> --seeds 9500001-9500032 --jobs 2 \
   --rounds 512 --tag formal --out-dir match_results/logit_bias/formal
```
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BRIDGE = "code/test_match/ppo_bridge_ai.py"
MVS = "code/test_match/match_via_sdk.py"

#: **L2（二级）升级类**（任务书的类号映射）：2/3/4 HEAVY 线、6/7/8 QUICK 线、10/11/12 MORTAR 线、
#: 13 PRODUCER→FAST（兼 BASIC→PRODUCER）。其中 6 = QUICK→QUICK_PLUS、8 = QUICK→SNIPER。
L2_CLASSES = (2, 3, 4, 6, 7, 8, 10, 11, 12, 13)
#: 目标 TowerType（`UPGRADE_TOWER` 的 `arg1`）：23 = SNIPER、21 = QUICK_PLUS（**不是类号**！）
TT_SNIPER, TT_QUICK_PLUS = 23, 21

RESULT_RE = {
    "winner_side": r"winner_side=(\S+)",
    "verdict": r"verdict=(\S+)",
    "rounds": r"rounds=(\d+)",
    "terminal": r"terminal=(\w+)",
    "base_hp": r"base_hp=(-?\d+),(-?\d+)",
    "coins": r"coins=(-?\d+),(-?\d+)",
    "illegal": r"illegal=(\d+)",
}


def _seeds(spec: str) -> list[int]:
    """`"9500001-9500004"` / `"1,2,3"` / `"7"` → list[int]。"""
    out: list[int] = []
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _envstr(d: dict[str, str]) -> str:
    """`{k: v}` → `match_via_sdk` 的 `--ai0-env` 语法（`K=V;K2=V2`）。"""
    for k, v in d.items():
        assert ";" not in str(v), f"env {k} 的值里不能有 ';'（会被当分隔符）：{v!r}"
        assert "=" not in str(k), f"env 名非法：{k!r}"
    return ";".join(f"{k}={v}" for k, v in d.items())


def _side_env(ckpt: str, bias: str, dec_dir: Path, game: str, side: int,
              mode: str, pos_source: str, log_every: int) -> dict[str, str]:
    dec_dir.mkdir(parents=True, exist_ok=True)
    return {
        "AZAI_PPO_CKPT": str(ckpt),
        "AZAI_PPO_MODE": str(mode),
        "AZAI_PPO_POS_SOURCE": str(pos_source),
        "AZAI_PPO_DEVICE": "cpu",
        "AZAI_PPO_DEC_LOG": str(dec_dir),
        # **必须**：金币分布 / 每类可用性要从逐决策流水里算（默认 0 ⇒ 流水不含这些字段）
        "AZAI_PPO_DEC_LOG_EXTRA": "1",
        "AZAI_PPO_LOG_EVERY": str(int(log_every)),
        "AZAI_LOGIT_BIAS": str(bias),
        "AZAI_PPO_SUMMARY": str(dec_dir.parent / f"summary_{side}.json"),
        "AZAI_EXPECT_MECH": "",
    }


def _run_game(job: dict) -> dict:
    """跑一局（`match_via_sdk` 子进程）；返回"这局发生了什么"的原始记录。"""
    out: Path = job["dir"]
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["MVS_TIMEOUT_SECONDS"] = str(int(job["timeout"]))
    # 两个并发局写同一个 `ai?_<label>_seed<N>.stderr.log` 会互相覆盖 ⇒ 用现成的后缀机制
    env["MVS_STDERR_SUFFIX"] = "1"
    env["DSH_PROGRESS_SUFFIX"] = f"_{job['tag']}_{job['seed']}_c{job['cfg']}"
    env.pop("AZAI_LOGIT_BIAS", None)
    env.pop("AZAI_MASK_CLASSES", None)
    cmd = [sys.executable, "-u", str(REPO / MVS), str(job["token"]),
           f"--ai0={BRIDGE}", f"--ai1={BRIDGE}",
           f"--ai0-env={_envstr(job['env0'])}", f"--ai1-env={_envstr(job['env1'])}",
           f"--rounds={int(job['rounds'])}"]
    log = out / "run.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write("[cmd] " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT)
    text = log.read_text(encoding="utf-8", errors="replace")
    res = {"seed": job["seed"], "cfg": job["cfg"], "rc": int(rc), "dir": str(out),
           "arm_at_p0": ("A" if job["cfg"] == 0 else "B"),
           "parsed": _parse_result(text)}
    return res


def _parse_result(text: str) -> dict | None:
    """取**最后一行** `RESULT seed=...`（无效局也有 RESULT，带 `verdict=aborted|timeout`）。"""
    last = None
    for ln in text.splitlines():
        if "RESULT seed=" in ln:
            last = ln
    if last is None:
        return None
    out: dict = {}
    for k, rx in RESULT_RE.items():
        m = re.search(rx, last)
        if m is None:
            out[k] = None
        elif k in ("base_hp", "coins"):
            out[k] = [int(m.group(1)), int(m.group(2))]
        elif k in ("rounds", "illegal"):
            out[k] = int(m.group(1))
        elif k == "terminal":
            out[k] = bool(m.group(1) == "True")
        else:
            out[k] = m.group(1)
    return out


def _dec_rows(dec_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for f in sorted(dec_dir.glob("dec_seed*.jsonl")):
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("tag") == "dec":
                rows.append(r)
    return rows


def _arm_readout(games: list[dict], arm: str) -> dict:
    """一侧（A 或 B）的类分布 / L2 / 升级建成数 / 金币读数（**只统计有效局**）。"""
    cls_hist: dict[int, int] = {}
    cls_avail_hist: dict[int, int] = {}
    l2_hist: dict[int, int] = {}
    sel_sniper = sel_qp = 0
    n_dec = 0
    coins: list[int] = []
    coins_ge200 = 0
    coins_ge200_l2 = 0
    l2_avail_dec = 0
    n_games = 0
    bias_applied = 0
    for g in games:
        rows = g["dec"][arm]
        if not rows:
            continue
        n_games += 1
        for r in rows:
            n_dec += 1
            c = int(r.get("cls", -1))
            cls_hist[c] = cls_hist.get(c, 0) + 1
            for ac in (r.get("cls_avail") or []):
                cls_avail_hist[int(ac)] = cls_avail_hist.get(int(ac), 0) + 1
            if c in L2_CLASSES:
                l2_hist[c] = l2_hist.get(c, 0) + 1
            op = r.get("op")
            if op and int(op[0]) == 12:                     # UPGRADE_TOWER
                if int(op[2]) == TT_SNIPER:
                    sel_sniper += 1
                elif int(op[2]) == TT_QUICK_PLUS:
                    sel_qp += 1
            cv = r.get("coins", -1)
            if isinstance(cv, int) and cv >= 0:
                coins.append(cv)
                if cv >= 200:
                    coins_ge200 += 1
                    if any(int(x) in L2_CLASSES for x in (r.get("cls_avail") or [])):
                        coins_ge200_l2 += 1
            if any(int(x) in L2_CLASSES for x in (r.get("cls_avail") or [])):
                l2_avail_dec += 1
            if r.get("bias_on"):
                bias_applied += 1
    coins_sorted = sorted(coins)

    def _q(q: float) -> float:
        if not coins_sorted:
            return float("nan")
        i = min(len(coins_sorted) - 1, max(0, int(round(q * (len(coins_sorted) - 1)))))
        return float(coins_sorted[i])

    return {
        "games_with_dec": n_games, "decisions": n_dec,
        "class_hist": {str(k): int(v) for k, v in sorted(cls_hist.items(), key=lambda kv: -kv[1])},
        "class_avail_hist": {str(k): int(v) for k, v in sorted(cls_avail_hist.items())},
        "l2_hist": {str(k): int(v) for k, v in sorted(l2_hist.items())},
        "l2_total": int(sum(l2_hist.values())),
        "l2_share": {str(k): (v / max(1, sum(l2_hist.values())))
                     for k, v in sorted(l2_hist.items())},
        "sniper_upgrades": int(sel_sniper), "quick_plus_upgrades": int(sel_qp),
        "sniper_per_game": sel_sniper / max(1, n_games),
        "quick_plus_per_game": sel_qp / max(1, n_games),
        "coins_p50": _q(0.50), "coins_p90": _q(0.90), "coins_mean": (
            sum(coins) / len(coins) if coins else float("nan")),
        "coins_ge200_pct": 100.0 * coins_ge200 / max(1, n_dec),
        "coins_ge200_and_l2avail_pct": 100.0 * coins_ge200_l2 / max(1, n_dec),
        "l2_avail_pct": 100.0 * l2_avail_dec / max(1, n_dec),
        "bias_applied_decisions": int(bias_applied),
        "l2_avail_count": {str(k): int(cls_avail_hist.get(str(k), 0)) for k in L2_CLASSES},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="部署侧类 logit 偏置的镜像 A/B（SNIPER vs QUICK_PLUS）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", required=True, help="`9500001-9500004` 或 `1,2,3`")
    ap.add_argument("--bias-a", default="8:+15,6:-15,2:-15,3:-15,4:-15,10:-15,11:-15,12:-15,13:-15")
    ap.add_argument("--bias-b", default="6:+15,8:-15,2:-15,3:-15,4:-15,10:-15,11:-15,12:-15,13:-15")
    ap.add_argument("--jobs", type=int, default=2, help="并发局数（每局 3 个进程 ⇒ 纪律 ≤8 进程）")
    ap.add_argument("--rounds", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=1800.0, help="MVS_TIMEOUT_SECONDS（单次读包超时）")
    ap.add_argument("--mode", default="sample", choices=("sample", "argmax"))
    ap.add_argument("--pos-source", default="s1hp", choices=("s1hp", "catalog"))
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--tag", default="logit_bias")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", action="store_true", help="已有的局（run.log 里有 RESULT）不重跑")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                       # noqa: BLE001
            pass

    ckpt = args.ckpt if Path(args.ckpt).is_absolute() else str((REPO / args.ckpt).resolve())
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = REPO / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(args.seeds)
    print(f"[ab] ckpt={ckpt}  seeds={len(seeds)} ⇒ **{2 * len(seeds)} 局**（成对座位）  "
          f"jobs={args.jobs}  rounds={args.rounds}  pos_source={args.pos_source} mode={args.mode}",
          flush=True)
    print(f"[ab] A(被测试) bias={args.bias_a}", flush=True)
    print(f"[ab] B(对照)   bias={args.bias_b}", flush=True)

    jobs = []
    for seed in seeds:
        for cfg in (0, 1):
            gdir = out_root / f"seed{seed}_c{cfg}"
            # ⚠️ **只换座位、不换 env**：AI0 **恒**持有 A 的偏置、AI1 **恒**持有 B 的
            #   ⇒ `cfg=0`（token=`<seed>`）A 坐 p0；`cfg=1`（token=`<seed>r`，**AI1 先手**）
            #   A 就坐到 p1。**不要**同时交换 env 和 token —— 那会让 A 两局都坐 p0
            #   （第一版就是这么写错的：`--ai0-env` 跟着 AI 身份走、不跟着"谁先手"走）。
            bias0, bias1 = args.bias_a, args.bias_b
            jobs.append({
                "seed": seed, "cfg": cfg, "token": (str(seed) if cfg == 0 else f"{seed}r"),
                "dir": gdir, "rounds": args.rounds, "timeout": args.timeout, "tag": args.tag,
                "env0": _side_env(ckpt, bias0, gdir / "dec0", f"{seed}_c{cfg}", 0,
                                  args.mode, args.pos_source, args.log_every),
                "env1": _side_env(ckpt, bias1, gdir / "dec1", f"{seed}_c{cfg}", 1,
                                  args.mode, args.pos_source, args.log_every),
            })

    if args.resume:
        todo = [j for j in jobs
                if not (j["dir"] / "run.log").exists()
                or "RESULT seed=" not in (j["dir"] / "run.log").read_text(
                    encoding="utf-8", errors="replace")]
        print(f"[ab] resume：{len(jobs) - len(todo)} 局已有结果，重跑 {len(todo)} 局", flush=True)
    else:
        todo = jobs

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        results = list(ex.map(_run_game, todo))
    done = {f"{r['seed']}_c{r['cfg']}": r for r in results}

    # ── 汇总 ────────────────────────────────────────────────────────────────
    games = []
    for j in jobs:
        key = f"{j['seed']}_c{j['cfg']}"
        r = done.get(key)
        if r is None:                            # resume 时这局没重跑 ⇒ 从盘上重读
            log = j["dir"] / "run.log"
            r = {"seed": j["seed"], "cfg": j["cfg"], "rc": 0,
                 "arm_at_p0": ("A" if j["cfg"] == 0 else "B"),
                 "parsed": _parse_result(log.read_text(encoding="utf-8", errors="replace"))
                 if log.exists() else None}
        r["dec"] = {"A": _dec_rows(j["dir"] / ("dec0" if j["cfg"] == 0 else "dec1")),
                    "B": _dec_rows(j["dir"] / ("dec1" if j["cfg"] == 0 else "dec0"))}
        games.append(r)

    valid: list[dict] = []
    for g in games:
        p = g.get("parsed")
        if not p or p.get("winner_side") in (None, "None", "draw"):
            continue
        if p.get("verdict") not in ("engine", "hp_tiebreak"):
            continue
        hp = p.get("base_hp") or [0, 0]
        seat_a = 0 if g["cfg"] == 0 else 1      # cfg=0 ⇒ A 是 p0；cfg=1 ⇒ AI1 先手 ⇒ A 是 p1
        g["a_hp"], g["b_hp"] = int(hp[seat_a]), int(hp[1 - seat_a])
        g["winner_arm"] = "A" if p["winner_side"] == (f"p{seat_a}") else "B"
        valid.append(g)

    n = len(valid)
    a_wins = sum(1 for g in valid if g["winner_arm"] == "A")
    b_wins = n - a_wins
    dhp = [g["a_hp"] - g["b_hp"] for g in valid]
    mean = sum(dhp) / n if n else float("nan")
    se = 0.0
    if n > 1:
        var = sum((x - mean) ** 2 for x in dhp) / (n - 1)
        se = (var / n) ** 0.5
    illegal = sum(int((g.get("parsed") or {}).get("illegal") or 0) for g in games)
    rounds = [int((g.get("parsed") or {}).get("rounds") or 0) for g in valid]

    read_a = _arm_readout(valid, "A")
    read_b = _arm_readout(valid, "B")
    summary = {
        "ckpt": ckpt, "tag": args.tag, "seeds": seeds, "n_games_total": len(games),
        "n_games_valid": n, "invalid": len(games) - n,
        "bias_a": args.bias_a, "bias_b": args.bias_b,
        "pos_source": args.pos_source, "policy_mode": args.mode, "rounds_cap": args.rounds,
        "a_wins": a_wins, "b_wins": b_wins, "a_winrate": (a_wins / n if n else float("nan")),
        "dhp_mean": mean, "dhp_se": se,
        "illegal_total": illegal,
        "rounds_min": min(rounds) if rounds else None,
        "rounds_max": max(rounds) if rounds else None,
        "A": read_a, "B": read_b,
        "per_game": [{"seed": g["seed"], "cfg": g["cfg"], "arm_at_p0": g["arm_at_p0"],
                      "a_hp": g.get("a_hp"), "b_hp": g.get("b_hp"),
                      "winner": g.get("winner_arm"),
                      "verdict": (g.get("parsed") or {}).get("verdict"),
                      "rounds": (g.get("parsed") or {}).get("rounds")} for g in games],
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    print(f"\n[ab] **{n}/{len(games)} 局有效**（无效 {len(games) - n}；非法 op 合计 {illegal}）", flush=True)
    print(f"[ab] **A 胜 {a_wins}/{n} = {100.0 * a_wins / max(n, 1):.1f}%**；B 胜 {b_wins}", flush=True)
    print(f"[ab] **Δhp(A−B) = {mean:+.2f} ± {se:.2f}（se）**；"
          f"回合 {summary['rounds_min']}–{summary['rounds_max']}", flush=True)
    for arm, rd in (("A", read_a), ("B", read_b)):
        print(f"[ab] {arm}: 决策 {rd['decisions']}  L2 合计 {rd['l2_total']}  "
              f"L2 分布 {{{', '.join(f'{k}:{v}' for k, v in rd['l2_hist'].items()) or '空'}}}  "
              f"SNIPER {rd['sniper_upgrades']}({rd['sniper_per_game']:.2f}/局)  "
              f"QUICK+ {rd['quick_plus_upgrades']}({rd['quick_plus_per_game']:.2f}/局)  "
              f"coins p50/p90 {rd['coins_p50']:.0f}/{rd['coins_p90']:.0f}  "
              f"coins≥200 {rd['coins_ge200_pct']:.1f}%  L2可用 {rd['l2_avail_pct']:.1f}%  "
              f"bias生效决策 {rd['bias_applied_decisions']}", flush=True)
        print(f"[ab] {arm} 类分布: " + ", ".join(f"{k}:{v}" for k, v in
                                                list(rd["class_hist"].items())[:14]), flush=True)
    print(f"\n[ab] → {out_root / 'summary.json'}", flush=True)
    return 0 if n == len(games) else 1


if __name__ == "__main__":
    raise SystemExit(main())
