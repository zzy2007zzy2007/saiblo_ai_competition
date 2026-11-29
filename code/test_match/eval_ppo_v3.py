"""PPO v3 · **评测器**（M2b 长跑的主判据入口）：一行 JSON + Wilson 95% CI。

## 它做什么

对一批 **paired sides** 的对局（每 seed 打两局：我方执 P0 / 执 P1）驱动
`code/test_match/match_via_sdk.py`（外部 AI 走 SDK 协议；判官 = in-process `GameStateFacade`），
对手默认 `rule_v4`（`code/test_match/rv4_pkg/main.py`），然后汇总成**一行 JSON**：

```
{"iter":5,"ckpt":"…/iter0005.pt","opponent":"rule_v4","games":64,
 "wins":…,"losses":…,"draws":…,"winrate":…,
 "winrate_ci_low":…,"winrate_ci_high":…,"dhp_mean":…,
 "decisions":…,"illegal":0,"p50_ms":…,"p95_ms":…,"engine":"cpp_native", …}
```

⇒ M2b 每 10 iter 用 `--jsonl eval.jsonl` 追加一行即可。

## 为什么是 Wilson 95% CI（而不是 `p ± 1.96·√(p(1-p)/n)`）

小样本 + 接近 0/1 的胜率时正态近似会给出**负数下界 / >1 上界**甚至零宽度。
Wilson 区间在端点也表现正常。**分辨率**：64 局时半宽最坏 ≈ **±11 pp**（p=0.5）——
这就是"**8 局冒烟不能当质量结论**"的定量理由（8 局半宽 ≈ ±35 pp，且 0-2 胜连方向都定不了）。

## 同一把尺子（重要）

`--ai` / `--ai-env` 可以换被测臂 ⇒ **现役部署 AI**（`code/test_match/az_bridge_ai.py` +
`_us_vs_external.sh` 的 BASE 配置）和 **PPO**（`code/test_match/ppo_v3_ai.py`）用**同一脚本、
同一对手、同一批 seed、同一座位镜像、同一判据**测 ⇒ M2b 的胜率才有可比基准（目标线 75%）。

## 口径

* **有效局**：`verdict ∈ {engine, hp_tiebreak}` 且有 `winner_side`；
  `aborted / timeout / illegal_strict / no_result` 一律计 `n_invalid` 并**排除**在胜率之外
  （与 `_tmp_ladder.py` 的有效性门槛同源，只是把 `hp_tiebreak` 也算进来并在 JSON 里分开报）。
* `winrate = wins / (wins+losses+draws)`；`dhp = hp(我方) − hp(对手)`（正 = 我方领先）。
* `illegal` = **裁判侧** `illegal=` 之和（严格模式下任何一条都意味着判负）；AI 侧自检的
  `illegal_total` 另报在 `illegal_self`。
* `decisions / p50_ms / p95_ms / hold_pct` 来自**我方 AI 的逐决策读数**
  （PPO 走 `AZAI_PPO_DEC_LOG` 的 JSONL，精确；现役 AI 走它自己周期打印的
  `决策耗时 p50=…s p95=…s n=…` 行）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# PPO：8 局冒烟（4 seed × 2 座位）
$P code/test_match/eval_ppo_v3.py --ckpt training_history/ppo_v3_m2a_v2/iter0005.pt \
    --games 8 --jobs 4
# PPO：64 局（长跑判据）
$P code/test_match/eval_ppo_v3.py --ckpt <ckpt> --games 64 --jobs 4 --jsonl <出>.jsonl
# 基线：现役部署 AI，同一对手/同一批 seed
$P code/test_match/eval_ppo_v3.py --ai code/test_match/az_bridge_ai.py \
    --ai-env "AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;…(见 _us_vs_external.sh BASE)" \
    --games 64 --jobs 4 --tag baseline_rv4
```
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_PY = sys.executable
_MVS = _REPO / "code" / "test_match" / "match_via_sdk.py"
_PPO_AI = _REPO / "code" / "test_match" / "ppo_v3_ai.py"

#: 对手注册表（路径都相对**仓库根**；按历史脚本口径：rule_v4 = `rv4_pkg/main.py`）
OPPONENTS: dict[str, str] = {
    "rule_v4": "code/test_match/rv4_pkg/main.py",
    "runnerup": "其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/build/ai_cpp_lure_v4.exe",
    "champion": "其他版本ai/ant-war2-magica-v3/magica_v3_O0.exe",
}

RESULT_RE = re.compile(
    r"RESULT seed=(\d+) p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?verdict=(\S+) "
    r"engine_winner=(\S+) rounds=(\S+) terminal=(\S+) base_hp=(\d+),(\d+) coins=(\d+),(\d+)")
#: 我方 AI 的周期/收尾读数（PPO 与 `az_bridge_ai` **同一个格式**，一份正则读两边）
DEC_RE = re.compile(r"决策耗时.*?p50=([0-9.]+)s p95=([0-9.]+)s max=([0-9.]+)s n=(\d+)")
ILLEGAL_SELF_RE = re.compile(r"illegal_total=(\d+)")
HOLD_RE = re.compile(r"hold=(\d+)")
VALID_VERDICT = ("engine", "hp_tiebreak")


def _log(msg: str) -> None:
    sys.stderr.write(f"[eval] {msg}\n")
    sys.stderr.flush()


# ─── 1. Wilson 95% CI ─────────────────────────────────────────────────────────
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的 Wilson score 区间（在 0/1 端点也正常；正态近似会越界）。"""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ─── 2. 一局 ─────────────────────────────────────────────────────────────────
def _parse_env(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (spec or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--ai-env 要用 K=V;K2=V2 形式，收到 {part!r}")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _base_env(extra: dict[str, str], tag: str, timeout_s: float) -> dict[str, str]:
    """子进程环境：**先清掉继承来的 `AZAI_*`**（否则臂之间互相继承开关 ⇒ 两臂变成同一臂）。"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("AZAI_")}
    env["PYTHONIOENCODING"] = "utf-8"
    env["MVS_TIMEOUT_SECONDS"] = str(float(timeout_s))
    # stderr 文件名带上 tag 后缀（`ai{side}_{label}_seed{N}{suffix}.stderr.log`）：
    # ① 不覆盖别的实验的日志；② 本脚本能精确读回**这一局**的读数。
    env["MVS_STDERR_SUFFIX"] = "1"
    env["DSH_PROGRESS_SUFFIX"] = f"_{tag}"
    env.update(extra)
    return env


def run_game(token: str, *, ai0: Path, ai1: Path, log_dir: Path, env: dict[str, str],
             rounds: int | None) -> dict[str, Any]:
    """起一局（`match_via_sdk.py <token>`），返回原始读数（不判定，判定在汇总里做）。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{token}.log"
    cmd = [_PY, "-u", str(_MVS), f"--ai0={ai0}", f"--ai1={ai1}"]
    if rounds:
        cmd.append(f"--rounds={int(rounds)}")
    cmd.append(token)
    t0 = time.perf_counter()
    with open(log_path, "wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(_REPO))
    wall = time.perf_counter() - t0
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    rec: dict[str, Any] = {"token": token, "rc": int(proc.returncode), "wall_s": wall,
                           "log": str(log_path), "verdict": None, "winner": None,
                           "winner_side": None, "seed": None, "p0": None, "p1": None,
                           "hp": None, "rounds": None, "illegal_judge": 0}
    m = None
    for m in RESULT_RE.finditer(txt):
        pass                                   # 取**最后一个** RESULT（重跑/续跑时可能有多行）
    if m is not None:
        rec.update({"seed": int(m.group(1)), "p0": m.group(2), "p1": m.group(3),
                    "winner": m.group(4), "winner_side": m.group(5), "verdict": m.group(6),
                    "rounds": int(m.group(8)) if m.group(8).isdigit() else None,
                    "hp": [int(m.group(10)), int(m.group(11))]})
    mi = re.search(r"illegal=(\d+)", txt.rsplit("RESULT", 1)[-1] if "RESULT" in txt else "")
    if mi:
        rec["illegal_judge"] = int(mi.group(1))
    rec["judge_cpp"] = "judge=cpp_engine" in txt
    return rec


# ─── 3. 我方 AI 的读数（决策数 / 耗时 / 非法 / HOLD 率 / 引擎标签） ──────────
def _ai_readings(rec: dict[str, Any], *, our_label: str, suffix: str,
                 dec_dir: Path | None) -> dict[str, Any]:
    """从**我方 AI 的 stderr**（+ PPO 的逐决策 JSONL）里读回读数。"""
    out: dict[str, Any] = {"decisions": 0, "p50_ms": float("nan"), "p95_ms": float("nan"),
                           "max_ms": float("nan"), "illegal_self": 0, "hold": 0,
                           "hold_pct": float("nan"), "engine": "", "src": ""}
    seed, side = rec.get("seed"), None
    # 我方是 P0 还是 P1：用 **RESULT 里的标签**定（比按 token 后缀猜更稳）
    if rec.get("p0") == our_label:
        side = 0
    elif rec.get("p1") == our_label:
        side = 1
    if seed is not None and side is not None:
        f = _REPO / "match_results" / f"ai{side}_{our_label}_seed{seed}{suffix}.stderr.log"
        if f.is_file():
            txt = f.read_text(encoding="utf-8", errors="replace")
            decs = DEC_RE.findall(txt)
            if decs:
                p50, p95, mx, n = decs[-1]
                out.update({"p50_ms": float(p50) * 1000.0, "p95_ms": float(p95) * 1000.0,
                            "max_ms": float(mx) * 1000.0, "decisions": int(n),
                            "src": "stderr(周期/收尾)"})
            ill = ILLEGAL_SELF_RE.findall(txt)
            if ill:
                out["illegal_self"] = int(ill[-1])
            hd = HOLD_RE.findall(txt)
            if hd:
                out["hold"] = int(hd[-1])
    # PPO：逐决策 JSONL 更精确（每决策一条；不受"周期打印被 bridge 硬杀"影响）
    if dec_dir is not None and seed is not None and side is not None:
        df = dec_dir / f"dec_seed{seed:05d}_p{side}.jsonl"
        if df.is_file():
            rows, eng = [], set()
            for line in df.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    r = json.loads(line)
                except Exception:                      # noqa: BLE001
                    continue
                if r.get("tag") != "dec":
                    continue
                rows.append(r)
                if r.get("engine"):
                    eng.add(str(r["engine"]))
            if rows:
                ms = sorted(float(r["ms"]) for r in rows)
                out.update({"decisions": len(ms), "p50_ms": _pct(ms, 0.50),
                            "p95_ms": _pct(ms, 0.95), "max_ms": ms[-1],
                            "hold": sum(1 for r in rows if not r.get("op")),
                            "src": "dec_jsonl(逐决策)"})
                if eng:
                    out["engine"] = "/".join(sorted(eng))
    if not out["engine"]:
        out["engine"] = "cpp_native" if rec.get("judge_cpp") else "unknown"
    if out["decisions"]:
        out["hold_pct"] = 100.0 * out["hold"] / out["decisions"]
    return out


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return float(xs[i])


# ─── 4. 主流程 ───────────────────────────────────────────────────────────────
def ckpt_iter(path: str) -> Any:
    """从 ckpt 里读 `iter`（评测 JSON 要带；读不出来就 None，**不让它把评测搞崩**）。"""
    try:
        import torch

        blob = torch.load(path, map_location="cpu", weights_only=False)
        return blob.get("iter") if isinstance(blob, dict) else None
    except Exception as exc:                       # noqa: BLE001
        _log(f"⚠️ 读 ckpt iter 失败（忽略）：{type(exc).__name__}: {exc}")
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 评测器（SDK 协议对战框架 + Wilson 95%CI）")
    ap.add_argument("--ckpt", default="", help="PPO ckpt（ppo_v3_ckpt/1）；给了就评 PPO")
    ap.add_argument("--games", type=int, default=64, help="总局数（= seed 数 × 2 座位，偶数）")
    ap.add_argument("--opponent", default="rule_v4", choices=sorted(OPPONENTS),
                    help="对手（默认 rule_v4 = code/test_match/rv4_pkg/main.py）")
    ap.add_argument("--jobs", type=int, default=4, help="并行局数（每局 3 个进程 ⇒ ≤4 才不超 16）")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=0, help="回合上限（0 = 用引擎上限 512）")
    ap.add_argument("--temp", type=float, default=None, help="PPO 采样温度（默认 0 = argmax）")
    ap.add_argument("--pos-source", default="", help="PPO 位置层（默认 catalog）")
    ap.add_argument("--device", default="", help="PPO 设备（默认 cpu：别抢训练用的 GPU）")
    ap.add_argument("--ai", default="", help="覆盖被测 AI0（默认 PPO 适配器 / 给了 --ai-env 时可换现役）")
    ap.add_argument("--ai-env", default="", help="被测 AI 的环境（K=V;K2=V2）")
    ap.add_argument("--tag", default="", help="本次评测标签（日志目录名 + stderr 后缀）")
    ap.add_argument("--jsonl", default="", help="把这一行 JSON **追加**到这个文件（M2b 用）")
    ap.add_argument("--timeout-s", type=float, default=900.0, help="单次读包超时（卡死检测）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    is_ppo = bool(args.ckpt)
    if is_ppo:
        ckpt_abs = str(Path(args.ckpt) if Path(args.ckpt).is_absolute()
                       else (_REPO / args.ckpt))
        ai0 = Path(args.ai) if args.ai else _PPO_AI
    else:
        ckpt_abs = ""
        if not args.ai or not args.ai_env:
            _log("!! 没给 --ckpt ⇒ 必须同时给 --ai 与 --ai-env（评测现役等非 PPO 臂）")
            return 2
        ai0 = Path(args.ai)
    if not Path(ai0).is_absolute():
        ai0 = _REPO / ai0
    if not ai0.is_file():
        _log(f"!! 被测 AI 不存在：{ai0}")
        return 2
    ai1 = _REPO / OPPONENTS[args.opponent]
    if not ai1.is_file():
        _log(f"!! 对手不存在：{ai1}")
        return 2

    games = int(args.games)
    if games <= 0:
        return 2
    n_seed = (games + 1) // 2
    seeds = list(range(int(args.seed_base), int(args.seed_base) + n_seed))
    tokens = [t for s in seeds for t in (str(s), f"{s}r")][:games]   # paired sides

    tag = args.tag or (f"ppo_{Path(ckpt_abs).stem}" if is_ppo else f"ai_{ai0.stem}") + f"_{args.opponent}"
    tag = re.sub(r"[^0-9A-Za-z_.-]+", "_", tag)
    log_dir = _REPO / "match_results" / "ppo_eval" / tag
    dec_dir = (log_dir / "dec") if is_ppo else None
    if dec_dir is not None:
        dec_dir.mkdir(parents=True, exist_ok=True)

    extra: dict[str, str] = _parse_env(args.ai_env)
    if is_ppo:                                   # PPO 臂的默认环境（bringe 只认 env，不传 argv）
        extra.setdefault("AZAI_PPO_CKPT", ckpt_abs)
        extra.setdefault("AZAI_PPO_TEMP", "0" if args.temp is None else str(args.temp))
        extra.setdefault("AZAI_PPO_POS_SOURCE", str(args.pos_source or "catalog"))
        extra.setdefault("AZAI_PPO_DEVICE", str(args.device or "cpu"))
        extra.setdefault("AZAI_PPO_DEC_LOG", str(dec_dir))
        extra.setdefault("AZAI_PPO_LOG_EVERY", "50")
    env = _base_env(extra, tag, float(args.timeout_s))

    _log(f"tag={tag} 被测={ai0.name} 对手={args.opponent}（{ai1.name}） "
         f"局数={len(tokens)} seeds={seeds[0]}..{seeds[-1]} jobs={args.jobs} "
         f"rounds={args.rounds or '引擎上限'}")
    _log(f"被测 AI 环境: " + json.dumps({k: v for k, v in extra.items()}, ensure_ascii=False))
    it = ckpt_iter(ckpt_abs) if is_ppo else None

    t0 = time.perf_counter()
    out_list: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as pool:
        futs = [pool.submit(run_game, tok, ai0=ai0, ai1=ai1, log_dir=log_dir,
                            env=env, rounds=(args.rounds or None)) for tok in tokens]
        for i, fu in enumerate(futs, 1):
            rec = fu.result()
            out_list.append(rec)
            if not args.quiet:
                _log(f"[{i}/{len(futs)}] token={rec['token']} verdict={rec['verdict']} "
                     f"winner_side={rec['winner_side']} hp={rec['hp']} "
                     f"{rec['wall_s']:.0f}s")
    wall = time.perf_counter() - t0

    # ── 汇总（我方视角；侧别用 RESULT 的标签定，不按 token 猜） ──
    our_label = ai0.stem
    wins = losses = draws = 0
    n_invalid = 0
    dhps: list[float] = []
    verdicts: dict[str, int] = {}
    per_game: list[dict[str, Any]] = []
    dec_src = set()
    tot_dec = tot_ill_judge = tot_ill_self = 0
    p50s, p95s, holds = [], [], []
    engines: set[str] = set()
    for rec in out_list:
        v = str(rec.get("verdict") or "none")
        verdicts[v] = verdicts.get(v, 0) + 1
        ws = rec.get("winner_side")
        if v not in VALID_VERDICT or ws not in ("p0", "p1") or not rec.get("hp"):
            n_invalid += 1
            continue
        side = 0 if rec.get("p0") == our_label else (1 if rec.get("p1") == our_label else None)
        if side is None:
            n_invalid += 1
            continue
        hp = rec["hp"]
        dhp = int(hp[side]) - int(hp[1 - side])
        dhps.append(float(dhp))
        won = (ws == ("p0" if side == 0 else "p1"))
        if rec.get("winner") == "draw":
            draws += 1
        elif won:
            wins += 1
        else:
            losses += 1
        rd = _ai_readings(rec, our_label=our_label, suffix=f"_{tag}", dec_dir=dec_dir)
        tot_ill_judge += int(rec.get("illegal_judge") or 0)
        tot_ill_self += int(rd["illegal_self"])
        tot_dec += int(rd["decisions"])
        if math.isfinite(rd["p50_ms"]):
            p50s.append(rd["p50_ms"])
        if math.isfinite(rd["p95_ms"]):
            p95s.append(rd["p95_ms"])
        if math.isfinite(rd["hold_pct"]):
            holds.append(rd["hold_pct"])
        if rd["src"]:
            dec_src.add(rd["src"])
        if rd["engine"]:
            engines.add(str(rd["engine"]))
        per_game.append({"token": rec["token"], "seed": rec["seed"], "seat": side,
                         "won": bool(won and rec.get("winner") != "draw"),
                         "draw": rec.get("winner") == "draw", "dhp": dhp,
                         "rounds": rec.get("rounds"), "verdict": v,
                         "decisions": rd["decisions"], "hold_pct": rd["hold_pct"]})

    n = wins + losses + draws
    winrate = (wins / n) if n else float("nan")
    lo, hi = wilson_ci(wins, n)
    line = {
        # ── 任务书要求字段（顺序保持） ──
        "iter": it, "ckpt": ckpt_abs or str(ai0), "opponent": args.opponent,
        "games": len(tokens), "wins": wins, "losses": losses, "draws": draws,
        "winrate": round(winrate, 6) if n else None,
        "winrate_ci_low": round(lo, 6) if n else None,
        "winrate_ci_high": round(hi, 6) if n else None,
        "dhp_mean": round(sum(dhps) / len(dhps), 4) if dhps else None,
        "decisions": int(tot_dec),
        "illegal": int(tot_ill_judge),
        "p50_ms": round(float(_pct(sorted(p50s), 0.50)), 3) if p50s else None,
        "p95_ms": round(float(_pct(sorted(p95s), 0.95)), 3) if p95s else None,
        "engine": ("/".join(sorted(engines)) if engines else "unknown"),
        # ── 附加读数（不破坏上面的契约） ──
        "policy": "ppo_v3" if is_ppo else "external_ai",
        "tag": tag, "jobs": int(args.jobs), "rounds_cap": int(args.rounds or 0),
        "n_valid": n, "n_invalid": n_invalid, "verdicts": verdicts,
        "illegal_self": int(tot_ill_self),
        "hold_pct_mean": round(sum(holds) / len(holds), 2) if holds else None,
        "ci_halfwidth_pp": round(100.0 * (hi - lo) / 2.0, 2) if n else None,
        "dec_src": sorted(dec_src),
        "seeds": [seeds[0], seeds[-1]], "wall_s": round(wall, 1),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print(json.dumps(line, ensure_ascii=False), flush=True)
    if args.jsonl:
        p = Path(args.jsonl)
        if not p.is_absolute():
            p = _REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        _log(f"已追加 1 行 -> {p}")
    det = log_dir / "per_game.json"
    det.write_text(json.dumps(per_game, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"逐局读数 -> {det}；对局日志 -> {log_dir}")
    if n:
        _log(f"胜率 {wins}/{n} = {100.0 * winrate:.1f}%（Wilson 95%CI "
             f"{100.0 * lo:.1f}~{100.0 * hi:.1f}%，半宽 ±{line['ci_halfwidth_pp']}pp）"
             f"；Δhp 均值 {line['dhp_mean']:+}；非法(裁判)={tot_ill_judge} 非法(AI)={tot_ill_self}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
