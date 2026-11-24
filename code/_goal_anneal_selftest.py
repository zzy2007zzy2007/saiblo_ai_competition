"""**A1 的两个退火**的自检 + 示例曲线（`docs/goal_bias_annealing_20261123.md` 的数字都由它产出）。

四个子命令，一一对应任务书要求的四条自检：

```
① 默认关 ⇒ 逐位不变（**不训练**也能查的三件事）
   python code/_goal_anneal_selftest.py head-vs-new     # HEAD 的 GoalBiasController vs 新代码：逐位比
   python code/_goal_anneal_selftest.py defaults        # 参数默认值 + "默认关 ⇒ 不建控制器"（真跑 main，0 iter）
   python code/_goal_anneal_selftest.py columns         # buffer 11 列 / policy_state 张量 / jsonl 键集合的口径
④ 纯函数单测
   python code/_goal_anneal_selftest.py pure            # p_eff 单调不增；eta_end=1.0 ⇒ η_eff ≡ η_table
③ 示例曲线（用 E11 的**真实计数**模拟）
   python code/_goal_anneal_selftest.py sim --c0 15 --grow 8 --eta-end 0.2 --pool 5,9,8
② on-policy 一致（要真 ckpt + 2 局 CPU，不训练）
   python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
       --ckpt <ckpt> --p 0.5 --pool 5,9,8 --seat 0 --games 2 --c0 15 --eta-end 0.2
```

⚠️ 本脚本**不起训练**：`defaults` 用 `--iters 0`（一局都不采）、`head-vs-new` / `pure` / `sim` 纯算术。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _s in (sys.stdout, sys.stderr):        # Windows 控制台是 GBK ⇒ ✓/⇒ 会炸
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:                      # noqa: BLE001
        pass

TRAIN_REL = "code/my_ai/az_intent/ppo_v3_train.py"
TABLE = "code/test_match/goal_bias_table_a1.json"
E11 = "training_history/ppo_v3_e11_goal_bias_p50"


# ────────────────────────────────────────────────────────────────────────────
# ① HEAD 的 GoalBiasController vs 新代码：**逐位**比（默认关时两者必须完全同构）
# ────────────────────────────────────────────────────────────────────────────
def _load_head_module(tmp_dir: Path):
    """把 `HEAD:code/my_ai/az_intent/ppo_v3_train.py` 落到临时文件并 import（不改工作区）。"""
    import importlib.util

    src = subprocess.run(["git", "show", f"HEAD:{TRAIN_REL}"], cwd=str(_REPO),
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=True).stdout
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p = tmp_dir / "head_ppo_v3_train.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("head_ppo_v3_train", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["head_ppo_v3_train"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def cmd_head_vs_new(args: argparse.Namespace) -> int:
    import my_ai.az_intent.ppo_v3_train as NEW

    tmp = _REPO / "_tmp" / "anneal_selftest"
    HEAD = _load_head_module(tmp)
    macro = list(range(NEW.NUM_CLASSES))
    table = NEW.load_goal_bias_table(_REPO / TABLE, n_macro=len(macro))
    pool = NEW.parse_goal_bias_pool("5,9,8")
    ok = True
    print("=" * 78)
    print("① HEAD 的 `GoalBiasController` vs 新代码：**同一输入**下的 draw()/summary() 逐位比较")
    for p in (0.0, 0.5, 1.0):
        kw = dict(p=p, pool=list(pool), table=table, macro=macro, seed=0, seat=0, ctrl_eta=10.8)
        a = HEAD.GoalBiasController(NEW.NUM_CLASSES, **kw)
        b = NEW.GoalBiasController(NEW.NUM_CLASSES, **kw)
        gids = [i for i in range(32)]
        la, pa, pe_a = a.draw(0, 40, gids)
        lb, pb, pe_b = b.draw(0, 40, gids)
        same = (np.array_equal(np.asarray(la["table"]), np.asarray(lb["table"]))
                and la["sig"] == lb["sig"] and la["seat"] == lb["seat"]
                and la["game_id0"] == lb["game_id0"] and pa == pb and pe_a == pe_b)
        sa = json.dumps(a.summary(), sort_keys=True, ensure_ascii=False)
        sb = json.dumps(b.summary(), sort_keys=True, ensure_ascii=False)
        same = same and (sa == sb)
        lost = sorted(set(pb) - set(pa))
        print(f"   p={p:<4} 目标局 {sum(1 for v in pb.values() if v is not None):>2}/32 | "
              f"p_eff {pe_a} vs {pe_b} | 表逐位{'相同' if same else '**不同**'} | "
              f"summary {'相同' if sa == sb else '**不同**'} | pick 新增键 {lost}")
        ok = ok and same and not lost and set(pb) == set(pa)
    print("=" * 78)
    print(f"   ⇒ {'✅ 默认关（c0=0/eta_end=1.0）时新代码与 HEAD **完全同构**' if ok else '❌ 有差异'}")
    return 0 if ok else 1


# ────────────────────────────────────────────────────────────────────────────
# ① 参数默认值 + "默认关 ⇒ main() 不建控制器"（**真跑 main，但 0 iter**）
# ────────────────────────────────────────────────────────────────────────────
def cmd_defaults(args: argparse.Namespace) -> int:
    import inspect

    import my_ai.az_intent.ppo_v3_train as NEW

    ok = True
    print("=" * 78)
    print("①-a 三个新参数的**默认值**（AST 取自真源码，不是手抄）")
    src = Path(_REPO / TRAIN_REL).read_text(encoding="utf-8")
    import ast

    want = {"--goal-bias-c0": 0.0, "--goal-bias-c-grow": 8.0,
            "--goal-bias-eta-end": 1.0, "--goal-bias-avail-weight": 0.0}
    got: dict[str, Any] = {}
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in want):
            kw = {k.arg: k.value for k in node.keywords}
            dflt = kw.get("default")
            # 两种写法：字面量 or 模块常量（`GOAL_BIAS_*_DEFAULT`）
            if isinstance(dflt, ast.Constant):
                got[node.args[0].value] = dflt.value
            elif isinstance(dflt, ast.Name):
                got[node.args[0].value] = getattr(NEW, dflt.id)
            else:
                got[node.args[0].value] = f"<{ast.dump(dflt)[:40]}>"
    for k, v in want.items():
        g = got.get(k, "<缺失>")
        same = (g == v)
        print(f"   {'✓' if same else '✗'} {k:<26} 默认 {g!r}（要求 {v!r}）")
        ok = ok and same

    print("=" * 78)
    print("①-b `main()` 在默认参数下**根本不构造** `GoalBiasController`（真跑，`--iters 0` ⇒ 0 局）")
    made: list[str] = []
    _orig = NEW.GoalBiasController

    class _Spy(_orig):                       # noqa: N801
        def __init__(self, *a, **kw):
            made.append("built")
            super().__init__(*a, **kw)

    NEW.GoalBiasController = _Spy
    base = ["--arch", "small", "--pos-source", "s1hp", "--head-mlp", "64", "--critic", "vsep",
            "--aux-lambda", "0", "--iters", "0", "--games-per-iter", "1", "--workers", "1",
            "--gamma", "0.98", "--minibatch", "4096", "--seed", "0", "--device", "cpu",
            "--buffer-mode", "copy", "--collect-only"]
    try:
        out = _REPO / "_tmp" / "anneal_selftest" / "run_default"
        rc = NEW.main(base + ["--out-dir", str(out)])
        n_default = len(made)
        print(f"   默认参数：rc={rc}，GoalBiasController 构造次数 = **{n_default}**（必须 0）")
        ok = ok and n_default == 0
        made.clear()
        out2 = _REPO / "_tmp" / "anneal_selftest" / "run_anneal"
        rc2 = NEW.main(base + ["--out-dir", str(out2), "--goal-bias-c0", "15",
                               "--goal-bias-seat", "0", "--goal-bias-pool", "5,9,8",
                               "--goal-bias-table", TABLE])
        n_on = len(made)
        print(f"   正对照 `--goal-bias-c0 15`：rc={rc2}，构造次数 = **{n_on}**（必须 1 ⇒ "
              f"证明上面的 0 不是『探针失灵』）")
        ok = ok and n_on == 1
    finally:
        NEW.GoalBiasController = _orig
    print("=" * 78)
    print(f"   ⇒ {'✅ 默认关 ⇒ 整块不执行（与改动前同一条路）' if ok else '❌ 见上'}")
    return 0 if ok else 1


# ────────────────────────────────────────────────────────────────────────────
# ① 口径：buffer 11 列 / policy_state / train.jsonl 键集合
# ────────────────────────────────────────────────────────────────────────────
def cmd_columns(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3 import RolloutBuffer

    print("=" * 78)
    cols = RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS
    print(f"buffer 列 = {len(cols)}（{', '.join(cols)}）⇒ 本改动**没有**新列")
    d = _REPO / E11
    jl = [json.loads(l) for l in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
          if l.strip()]
    keys = sorted(jl[0])
    kb = [k for k in keys if k.startswith(("goal_bias_", "logit_bonus"))]
    print(f"E11（改前 `--goal-bias-p 0.5`、退火全关）的 train.jsonl：{len(keys)} 键，"
          f"其中 goal_bias_* {len(kb)} 个")
    ann = [k for k in keys if "anneal" in k or k in (
        "goal_bias_c", "goal_bias_w", "goal_bias_w_sum", "goal_bias_n_draw",
        "goal_bias_avail_rate", "goal_bias_eta_scale", "goal_bias_eta_eff",
        "goal_bias_none_pct", "goal_bias_c0", "goal_bias_c_grow", "goal_bias_avail_weight",
        "goal_bias_eps", "goal_bias_avail_drawn", "goal_bias_avail_hit")]
    print(f"退火键在 E11 里出现 {len(ann)} 个（{ann}）⇒ **0 = 新键只在开退火时出现**")
    import torch

    ck = torch.load(str(d / "iter0040.pt"), map_location="cpu", weights_only=False)
    st = ck.get("policy_state") or ck.get("policy") or {}
    print(f"E11 的 iter0040.pt：`policy_state` 张量 = {len(st)}（本改动**没有**新参数 ⇒ "
          f"张量个数/形状/dtype 全不变）；`format`={ck.get('format')} critic={ck.get('critic')}")
    print("=" * 78)
    return 0 if len(cols) == 11 and not ann else 1


# ────────────────────────────────────────────────────────────────────────────
# ④ 纯函数单测
# ────────────────────────────────────────────────────────────────────────────
def cmd_pure(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3_train import (
        goal_bias_c_at, goal_bias_eta_scale, goal_bias_p_eff, goal_bias_progress)

    ok = True
    T = 40
    print("=" * 78)
    print("④-a `p_eff` 对 **N（计数）** 单调不增（C0/grow 固定）")
    prev = None
    for k in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        nd = {5: k, 9: k, 8: k}
        p, info = goal_bias_p_eff((5, 9, 8), nd, c0=15.0, c_grow=8.0, t=0, iters=T, eps=0.2)
        flag = "✓" if (prev is None or p <= prev + 0.0) else "✗"
        print(f"   {flag} N_j={k:<5} Σw={info['w_sum']:.6g} C={info['c']:.4g} ⇒ p_eff={p:.6g}"
              + ("" if prev is None else f"（Δ={p - prev:+.3e}）"))
        ok = ok and (prev is None or p <= prev)
        prev = p
    print("=" * 78)
    print("④-b `p_eff` 对 **t（时间）** 单调不增（N 固定）")
    prev = None
    for t in (0, 5, 10, 20, 30, 39):
        p, info = goal_bias_p_eff((5, 9, 8), {5: 30, 9: 30, 8: 30},
                                  c0=15.0, c_grow=8.0, t=t, iters=T, eps=0.2)
        flag = "✓" if (prev is None or p <= prev + 0.0) else "✗"
        print(f"   {flag} t={t:<3} C={info['c']:.6g} ⇒ p_eff={p:.6g}"
              + ("" if prev is None else f"（Δ={p - prev:+.3e}）"))
        ok = ok and (prev is None or p <= prev)
        prev = p
    print("=" * 78)
    print("④-c `eta_end == 1.0` ⇒ `η_eff ≡ η_table`（**逐位**：乘子恰 1.0，且代码里根本不乘）")
    bad = [t for t in range(T) if goal_bias_eta_scale(t, T, 1.0) != 1.0]
    print(f"   T={T} 全 {T} 个 t：乘子 ≠1.0 的个数 = {len(bad)}（必须 0）")
    ok = ok and not bad
    print("④-d `eta_end = r` 的端点/单调：t=0 ⇒ 1.0；t=T−1 ⇒ r；对 t 单调不增")
    for r in (0.2, 0.5):
        a = goal_bias_eta_scale(0, T, r)
        b = goal_bias_eta_scale(T - 1, T, r)
        seq = [goal_bias_eta_scale(t, T, r) for t in range(T)]
        mono = all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
        print(f"   r={r}: f(0)={a!r}（=1.0 ✓）f({T - 1})={b!r}（=r ✓）单调不增={mono} | "
              f"r=0.2: t=0/10/20/30/39 = " + "/".join(
                  f"{goal_bias_eta_scale(t, T, 0.2):.4f}" for t in (0, 10, 20, 30, 39)))
        ok = ok and a == 1.0 and abs(b - r) < 1e-15 and mono
    print("④-e 边界：T=1 ⇒ 进度 0 ⇒ η 乘子 = 1.0、C = C0；C=0 ⇒ p_eff = 1.0")
    print(f"   T=1 f(0)={goal_bias_eta_scale(0, 1, 0.2)!r} C(0)={goal_bias_c_at(15, 8, 0, 1)!r}")
    ok = ok and goal_bias_eta_scale(0, 1, 0.2) == 1.0 and goal_bias_c_at(15, 8, 0, 1) == 15.0
    p1, _ = goal_bias_p_eff((5,), {}, c0=0.0, c_grow=8.0, t=0, iters=T, eps=0.2)
    print(f"   c0=0（关）⇒ p_eff={p1!r}（=1.0；**此时 main 根本不用它**，`--goal-bias-p` 生效）")
    print("=" * 78)
    print(f"结论：{'✅ 纯函数全过' if ok else '❌ 见上'}")
    return 0 if ok else 1


# ────────────────────────────────────────────────────────────────────────────
# ③ 示例曲线：用 **E11 的真实计数** 模拟 p_eff(t) / η_eff(t)
# ────────────────────────────────────────────────────────────────────────────
def _e11_counts() -> list[dict[str, Any]]:
    jl = [json.loads(l) for l in (_REPO / E11 / "train.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in jl:
        cnt = r["goal_bias_goal_cnt"]
        nav = r["goal_bias_n_avail"]
        out.append({"iter": int(r["iter"]), "games": int(r["goal_bias_n_games"]),
                    "biased": int(r["goal_bias_n_biased"]),
                    "decisions": int(r["decisions"]),
                    "cnt": {"5": int(cnt[5]), "9": int(cnt[9]), "8": int(cnt[8])},
                    "nav": {"5": int(nav[5]), "9": int(nav[9]), "8": int(nav[8])}})
    return out


def cmd_sim(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3_train import (
        goal_bias_eta_scale, goal_bias_p_eff, parse_goal_bias_pool)

    rows = _e11_counts()
    pool = parse_goal_bias_pool(args.pool)
    keys = tuple(pool)
    T = len(rows)
    cls = [k for k in keys if not isinstance(k, str)]
    eta_table = {"5": 10.8, "9": 10.8, "8": 13.2}
    print("=" * 78)
    print(f"③ 用 **E11 的真实计数**（{E11}/train.jsonl，T={T}；当时 p=0.5 固定）模拟退火：")
    print(f"   c0={args.c0:g} grow={args.grow:g} eps={args.eps:g} γ(avail)={args.avail_weight:g} "
          f"eta_end={args.eta_end:g} pool={list(keys)}")
    print("   N_j(t) = Σ_{s<t} 抽到 j 的局数（E11 实测，**不是**重采）；"
          "可用率用 E11 实测的 n_avail_j/n_decisions（上一 iter 的值）")
    n = {k: 0 for k in keys}
    avail = {k: 1.0 for k in keys}
    tab: list[dict[str, Any]] = []
    for t, r in enumerate(rows):
        p, info = goal_bias_p_eff(keys, n, c0=args.c0, c_grow=args.grow, t=t, iters=T,
                                  eps=args.eps, avail_rate=avail,
                                  avail_gamma=args.avail_weight)
        es = goal_bias_eta_scale(t, T, args.eta_end)
        tab.append({"t": t, "p": p, "c": info["c"], "w": dict(info["w"]),
                    "w_sum": info["w_sum"], "eta_scale": es, "n": dict(n)})
        for k in cls:                        # 抽到 j 的局数（E11 实测）
            n[k] = int(n[k]) + r["cnt"][str(k)]
            avail[k] = (r["nav"][str(k)] / max(r["decisions"], 1)) or float(
                avail.get(k, 1.0))
        if "CTRL" in keys:                   # E11 没跑过 CTRL ⇒ 记为 0 局
            n["CTRL"] = int(n["CTRL"]) + 0

    def _line(x: dict[str, Any]) -> str:
        return (f"| {x['t']:>2} | {x['w_sum']:.4g} | {x['c']:.4g} | **{x['p']:.4f}** | "
                + " ".join(f"{x['w'][k]:.4g}" for k in keys)
                + f" | {x['eta_scale']:.4f} | "
                + "/".join(f"{eta_table[str(k)] * x['eta_scale']:.2f}" for k in cls) + " |")

    hdr = (f"| t | Σw | C(t) | **p_eff(t)** | " + " ".join(f"w_{k}" for k in keys)
           + " | η_eff/η_table | η_eff(5/9/8) |")
    print()
    print(hdr)
    print("|---|---|---|---|" + "---|" * len(keys) + "---|---|")
    for x in tab:
        print(_line(x))
    print()
    print("  关键点（t=0/10/20/30/39）：")
    for t in (0, 10, 20, 30, 39):
        if t < T:
            print("   " + _line(tab[t]))
    print(f"\n   被偏置局数合计 = {sum(sum(r['cnt'].values()) for r in rows)}（E11 实测 40 iter）")
    print("\n   对照：**自洽模拟**（N 由 p_eff 自己产生，每 iter "
          f"{rows[0]['games']} 局 ⇒ 每目标期望抽到 {rows[0]['games']}/"
          f"{len(keys)}·p_eff 局）：")
    n2 = {k: 0.0 for k in keys}
    for t in range(T):
        p, info = goal_bias_p_eff(keys, n2, c0=args.c0, c_grow=args.grow, t=t, iters=T,
                                  eps=args.eps, avail_rate=avail,
                                  avail_gamma=args.avail_weight)
        if t in (0, 10, 20, 30, 39):
            print(f"   t={t:>2} N_j={sum(n2.values()) / max(len(keys), 1):6.2f} "
                  f"Σw={info['w_sum']:.4g} ⇒ **p_eff={p:.4f}**  η/η_table="
                  f"{goal_bias_eta_scale(t, T, args.eta_end):.4f}")
        for k in keys:
            n2[k] = n2[k] + rows[t]["games"] * p / len(keys)
    print(f"   自洽总抽到局数 = {sum(n2.values()):.1f}（E11 实测 40 iter 共 "
          f"{sum(sum(r['cnt'].values()) for r in rows)} 局）")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"args": {k: v for k, v in vars(args).items() if k != "func"},
             "rows": tab}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"   → {args.json}")
    print("=" * 78)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A1 两个退火的自检 + 示例曲线（不训练）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, h in (("head-vs-new", cmd_head_vs_new, "HEAD vs 新代码：逐位同构"),
                        ("defaults", cmd_defaults, "默认值 + 默认关不建控制器（main，0 iter）"),
                        ("columns", cmd_columns, "buffer 列 / policy_state / jsonl 键集合口径"),
                        ("pure", cmd_pure, "纯函数单测（单调性 / eta_end=1.0）")):
        p = sub.add_parser(name, help=h)
        p.set_defaults(func=fn)
    ps = sub.add_parser("sim", help="用 E11 真实计数模拟 p_eff(t)/η_eff(t)")
    ps.add_argument("--c0", type=float, default=0.06,
                    help="默认 = §5 的 E13 建议值（配 eps=50 ⇒ p_eff(0)=0.5）")
    ps.add_argument("--grow", type=float, default=8.0)
    ps.add_argument("--eta-end", type=float, default=0.2)
    ps.add_argument("--eps", type=float, default=50.0,
                    help="默认 50（= §5 的建议）。⚠️ 训练侧的默认是 0.2 ⇒ 那个值下 p 会在第 1 个 iter 塌到 3.6%%")
    ps.add_argument("--avail-weight", type=float, default=0.0)
    ps.add_argument("--pool", default="5,9,8")
    ps.add_argument("--json", default="")
    ps.set_defaults(func=cmd_sim)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
