"""**A1 的退火（p 曲线 / η 时间排程 / 覆盖驱动门控）**的自检 + 示例曲线。

`docs/goal_bias_annealing_20261123.md` 的数字都由它产出。

```
① 默认关 ⇒ 逐位不变（**不训练**也能查的三件事）
   python code/_goal_anneal_selftest.py head-vs-new     # HEAD 的 GoalBiasController vs 新代码：逐位比
   python code/_goal_anneal_selftest.py defaults        # 参数默认值 + "默认关 ⇒ 不建控制器"（真跑 main，0 iter）
   python code/_goal_anneal_selftest.py columns         # buffer 11 列 / policy_state 张量 / jsonl 键集合的口径
④ 纯函数单测
   python code/_goal_anneal_selftest.py pure            # p_eff 单调不增；eta_end=1.0 ⇒ η_eff ≡ η_table
   python code/_goal_anneal_selftest.py gate            # 门控：未达标 ⇒ p 恒 == p_high；达标/fallback 后开始降
③ 示例曲线（用 E11 / E14 的**真实计数**模拟）
   python code/_goal_anneal_selftest.py sim --source e11 --min-count 50,100,200
   python code/_goal_anneal_selftest.py replay --dir training_history/ppo_v3_e14_g099_goal_anneal
② on-policy 一致（要真 ckpt + 2 局 CPU，不训练）
   python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --mode goal \
       --ckpt <ckpt> --p 0.5 --pool 5,9,8 --seat 0 --games 2 --c0 0.01 --eta-end 0.2 --min-count 50
```

⚠️ 本脚本**不起训练**：`defaults` 用 `--iters 0`（一局都不采）、`head-vs-new`/`pure`/`gate`/`sim`/
`replay` 全是纯算术或只读 jsonl。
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
E14 = "training_history/ppo_v3_e14_g099_goal_anneal"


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
            "--goal-bias-eta-end": 1.0, "--goal-bias-avail-weight": 0.0,
            # **覆盖驱动门控**（2026-11-25）
            "--goal-bias-min-count": 0, "--goal-bias-gate-fallback-frac": 0.75}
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


def _load_counts(src: str, pool: tuple) -> tuple[list[dict[str, Any]], str]:
    """读某个 out-dir 的 `train.jsonl` ⇒ 逐 iter 的**真实计数**（`cnt` / `nav` / `decisions`）。

    `src` 可以是短名（`e11` / `e14`）或一个目录。**只读**，不改任何产物。
    """
    d = {"e11": E11, "e14": E14}.get(str(src), str(src))
    p = Path(d)
    if not p.is_absolute():
        p = _REPO / p
    jl = p / "train.jsonl"
    if not jl.exists():
        raise SystemExit(f"--source/--dir {src!r}：{jl} 不存在")
    raw = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()]
    out: list[dict[str, Any]] = []
    for r in raw:
        cnt, nav = r["goal_bias_goal_cnt"], r["goal_bias_n_avail"]
        out.append({
            "iter": int(r["iter"]), "games": int(r["goal_bias_n_games"]),
            "biased": int(r["goal_bias_n_biased"]), "decisions": int(r["decisions"]),
            "cnt": {str(k): (int(cnt[int(k)]) if not isinstance(k, str) else 0) for k in pool},
            "nav": {str(k): (int(nav[int(k)]) if not isinstance(k, str) else 0) for k in pool},
            "n_draw": r.get("goal_bias_n_draw"), "avail_rate": r.get("goal_bias_avail_rate"),
            "avail_weight": r.get("goal_bias_avail_weight"),
            "c0": r.get("goal_bias_c0"), "grow": r.get("goal_bias_c_grow"),
            "eps": r.get("goal_bias_eps"), "c": r.get("goal_bias_c"),
            "p_eff": r.get("goal_bias_p_eff"), "eta_scale": r.get("goal_bias_eta_scale")})
    try:
        name = str(p.relative_to(_REPO))
    except ValueError:
        name = str(p)
    return out, name


def _traj(rows: list[dict[str, Any]], keys: tuple, *, c0: float, c_grow: float, eps: float,
          eta_end: float, k_min: int, frac: float, avail_weight: float, T: int
          ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """在**真实计数**上算整条 `p_eff(t)` 轨迹（含覆盖驱动门控）。

    `N_j(t)` = Σ_{s<t} 真实抽到的局数（不含本 iter，与训练里的 `goal_bias_n_draw` 同口径）。
    `T` = **这个臂的 `--iters`**（不是行数：还在跑的臂只有前 k 行，但 C(t) 是按 T 算的）。
    """
    from my_ai.az_intent.ppo_v3_train import (
        goal_bias_eta_scale, goal_bias_gate_decision, goal_bias_gate_fallback_t,
        goal_bias_p_eff, goal_bias_p_high, goal_bias_weights)

    n = {k: 0 for k in keys}
    avail = {k: 1.0 for k in keys}
    p_high = goal_bias_p_high(keys, c0=c0, eps=eps, avail_gamma=avail_weight)
    w_sum0 = float(sum(goal_bias_weights(keys, None, eps=eps,
                                         avail_gamma=avail_weight).values()))
    t_open: int | None = None
    anchor, fb = 1.0, False
    tab: list[dict[str, Any]] = []
    for t, r in enumerate(rows):
        min_n = int(min(n.values())) if n else 0
        dec: dict[str, Any] = {}
        if k_min > 0:
            dec = goal_bias_gate_decision(t, T, min_n, k_min=k_min, fallback_frac=frac)
            if t_open is None and dec["open"]:
                t_open, fb = int(t), bool(dec["fallback"])
                _w = goal_bias_weights(keys, n, eps=eps, avail_rate=avail,
                                       avail_gamma=avail_weight)
                anchor = (float(sum(_w.values())) / w_sum0) if w_sum0 > 0 else 1.0
        if k_min > 0 and t_open is None:
            p, info = float(p_high), {"w": {}, "w_sum": float("nan"), "c": float(c0)}
        else:
            p, info = goal_bias_p_eff(keys, n, c0=c0, c_grow=c_grow, t=t, iters=T, eps=eps,
                                      avail_rate=avail, avail_gamma=avail_weight,
                                      t_open=(t_open if k_min > 0 else None), anchor=anchor)
        tab.append({"t": t, "p": p, "c": info["c"], "w": dict(info["w"]),
                    "w_sum": info["w_sum"], "n": dict(n), "min_n": min_n,
                    "t_open": t_open, "fallback": fb, "gated": (k_min > 0 and t_open is None),
                    "eta_scale": goal_bias_eta_scale(t, T, eta_end)})
        for k in keys:                       # 累加**真实**计数（下一 iter 的 N_j）
            n[k] = int(n[k]) + int(r["cnt"][str(k)])
            if not isinstance(k, str):
                _d, _a = int(r["decisions"]), int(r["nav"][str(k)])
                if _d > 0 and _a > 0:
                    avail[k] = float(_a) / float(_d)
    meta = {"p_high": p_high, "t_open": t_open, "anchor": anchor, "fallback": fb,
            "w_sum0": w_sum0, "T": T, "n_rows": len(rows),
            "t_fb": goal_bias_gate_fallback_t(T, frac)}
    return tab, meta


def _self_consistent(keys: tuple, *, c0: float, c_grow: float, eps: float, eta_end: float,
                     k_min: int, frac: float, avail_weight: float, T: int, games: int,
                     avail: dict) -> dict[str, Any]:
    """**自洽**模拟（N 由 `p_eff` 自己产生）：门控打开的 iter 与末期 p 都更接近真跑。"""
    from my_ai.az_intent.ppo_v3_train import (
        goal_bias_gate_decision, goal_bias_p_eff, goal_bias_p_high, goal_bias_weights)

    n = {k: 0.0 for k in keys}
    p_high = goal_bias_p_high(keys, c0=c0, eps=eps, avail_gamma=avail_weight)
    w_sum0 = float(sum(goal_bias_weights(keys, None, eps=eps,
                                         avail_gamma=avail_weight).values()))
    t_open: int | None = None
    anchor, fb = 1.0, False
    marks: dict[int, float] = {}
    for t in range(T):
        min_n = int(min(n.values())) if n else 0
        if k_min > 0:
            dec = goal_bias_gate_decision(t, T, min_n, k_min=k_min, fallback_frac=frac)
            if t_open is None and dec["open"]:
                t_open, fb = t, bool(dec["fallback"])
                _w = goal_bias_weights(keys, n, eps=eps, avail_rate=avail,
                                       avail_gamma=avail_weight)
                anchor = (float(sum(_w.values())) / w_sum0) if w_sum0 > 0 else 1.0
        if k_min > 0 and t_open is None:
            p = float(p_high)
        else:
            p, _ = goal_bias_p_eff(keys, n, c0=c0, c_grow=c_grow, t=t, iters=T, eps=eps,
                                   avail_rate=avail, avail_gamma=avail_weight,
                                   t_open=(t_open if k_min > 0 else None), anchor=anchor)
        marks[t] = p
        for k in keys:
            n[k] = n[k] + float(games) * p / len(keys)
    return {"t_open": t_open, "fallback": fb, "total": float(sum(n.values())), "p": marks}


def cmd_sim(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3_train import goal_bias_eta_scale, parse_goal_bias_pool

    pool = parse_goal_bias_pool(args.pool)
    keys = tuple(pool)
    rows, src = _load_counts(args.source, keys)
    T = len(rows)                                   # 只有前 T 行有真实计数（可能还在跑）
    T_eff = int(args.iters) if int(args.iters) > 0 else _infer_T(rows)   # 该臂的 `--iters`
    ks = [int(x) for x in str(args.min_count).replace(";", ",").split(",") if x.strip()]
    print("=" * 78)
    print(f"③ **真实计数**（{src}/train.jsonl，前 {T} 行；该臂 T={T_eff}，共被偏置 "
          f"{sum(r['biased'] for r in rows)} 局）上模拟退火 + 覆盖驱动门控：")
    print(f"   c0={args.c0:g} grow={args.grow:g} eps={args.eps:g} γ(avail)={args.avail_weight:g} "
          f"eta_end={args.eta_end:g} pool={list(keys)} fallback_frac={args.gate_fallback_frac:g}")
    print("   N_j(t) = Σ_{s<t} **真实**抽到 j 的局数（不含本 iter，与 `goal_bias_n_draw` 同口径）")
    res: dict[Any, dict[str, Any]] = {}
    for k in ks:
        res[k] = dict(zip(("tab", "meta"), _traj(
            rows, keys, c0=args.c0, c_grow=args.grow, eps=args.eps, eta_end=args.eta_end,
            k_min=k, frac=args.gate_fallback_frac, avail_weight=args.avail_weight, T=T_eff)))
    ref = res[ks[0]]["meta"]
    if 0 not in res:
        res[0] = dict(zip(("tab", "meta"), _traj(
            rows, keys, c0=args.c0, c_grow=args.grow, eps=args.eps, eta_end=args.eta_end,
            k_min=0, frac=args.gate_fallback_frac, avail_weight=args.avail_weight, T=T_eff)))
    print(f"   p_high（曲线起点兼门控期的冻结值）= Σw(0)/(Σw(0)+C0) = "
          f"{ref['p_high']:.4f}\n")
    hdr = ("| t | min_j N_j | 门控 | " + " | ".join(f"**p_eff(K={k})**" for k in ks)
           + " | p_eff(K=0) | η_eff/η_table |")
    print(hdr)
    print("|---|---|---|" + "---|" * len(ks) + "---|---|")
    for i in range(T):
        gates = []
        for k in ks:
            x = res[k]["tab"][i]
            if x["t_open"] is None:
                gates.append("关" if k > 0 else "—")
            elif x["t"] == x["t_open"]:
                gates.append("**开**" + ("(fb)" if x["fallback"] else ""))
            else:
                gates.append("开" + ("(fb)" if x["fallback"] else ""))
        print(f"| {i:>2} | {res[ks[0]]['tab'][i]['min_n']:>4} | " + " ".join(gates) + " | "
              + " | ".join(f"{res[k]['tab'][i]['p']:.4f}" for k in ks)
              + f" | {res[0]['tab'][i]['p']:.4f} | {res[ks[0]]['tab'][i]['eta_scale']:.4f} |")
    print()
    for k in ks:
        m = res[k]["meta"]
        if m["t_open"] is None:
            _mn = max(x["min_n"] for x in res[k]["tab"])
            print(f"   K={k:<4} ⇒ **在已有数据的 {m['n_rows']} 个 iter 里没打开**"
                  f"（min_j N_j 最大 {_mn} < K={k}）⇒ p 冻结在 {m['p_high']:.4f}；"
                  f"安全阀 t={m['t_fb']} 在数据范围之外（继续跑到那里会**强制放行**）")
        else:
            _why = "**fallback 强制**" if m["fallback"] else "覆盖达标"
            print(f"   K={k:<4} ⇒ **门控在 t={m['t_open']} 打开**（{_why}），"
                  f"anchor=S(t_open)/S(0)={m['anchor']:.4f}、剩余窗口 "
                  f"{max(T_eff - 1 - m['t_open'], 1)} iter")
    print(f"   K=0  ⇒ 无门控（= 现在的行为）：p {res[0]['tab'][0]['p']:.4f} → "
          f"{res[0]['tab'][-1]['p']:.4f}")
    # ── 自洽模拟（N 由 p 自己产生）─────────────────────────────────────────────
    print(f"\n   对照：**自洽模拟**（每 iter {rows[0]['games']} 局，N 由 p_eff 自己产生）：")
    avail = {k: 1.0 for k in keys}
    for r in rows:
        for k in keys:
            if not isinstance(k, str) and int(r["decisions"]) > 0 and int(r["nav"][str(k)]) > 0:
                avail[k] = int(r["nav"][str(k)]) / int(r["decisions"])
    for k in [0] + ks:
        sc = _self_consistent(keys, c0=args.c0, c_grow=args.grow, eps=args.eps,
                              eta_end=args.eta_end, k_min=k, frac=args.gate_fallback_frac,
                              avail_weight=args.avail_weight, T=T_eff, games=rows[0]["games"],
                              avail=avail)
        _to = sc["t_open"]
        print(f"   K={k:<4} t_open={_to}"
              + ("(fb)" if sc["fallback"] else "")
              + " | p(t=0/10/20/30/39) = "
              + " / ".join(f"{sc['p'].get(t, float('nan')):.4f}"
                           for t in (0, 10, 20, 30, 39) if t < T_eff)
              + f" | 总被偏置局 ≈ {sc['total']:.0f}")
    if ks and args.json:
        Path(args.json).write_text(json.dumps(
            {"args": {k: v for k, v in vars(args).items() if k != "func"},
             "meta": {str(k): res[k]["meta"] for k in ks},
             "rows": {str(k): res[k]["tab"] for k in ks}}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"   → {args.json}")
    print("=" * 78)
    return 0


def _infer_T(rows: list[dict[str, Any]]) -> int:
    """从 jsonl 反解这个 run 的 **T（总 iter 数）**。

    `C(t) = C0·grow^(t/(T−1))` ⇒ 取最后一个有 `c` 的 iter：
    `T = 1 + t·ln(grow)/ln(c/C0)`。**必须用 T 而不是行数**——一个还在跑的臂只有前 k 行，
    但它的 `p_eff` 是按 `--iters 40` 算的（第一版 `replay` 就是在这里错的：用行数当 T ⇒ 全部 ✗）。
    """
    import math

    last = None
    for r in rows:
        if r.get("c0") and r.get("grow") and r.get("c") and float(r["c"]) > 0.0:
            last = r
    if last is None or float(last["grow"]) <= 1.0:
        return len(rows)
    t = float(last["iter"])
    if t <= 0.0:
        return len(rows)
    ratio = float(last["c"]) / float(last["c0"])
    if ratio <= 0.0:
        return len(rows)
    return int(round(1.0 + t * math.log(float(last["grow"])) / math.log(ratio)))


def cmd_replay(args: argparse.Namespace) -> int:
    """**用某个真跑自己的 `n_draw`/`avail_rate` 重放它的 `p_eff`** ⇒ 必须**逐位相同**。

    这是"模拟器忠于训练"的直接证据：同代码、同输入 ⇒ 同输出（不是"量级差不多"）。
    用 E14（`c0=0.06/eps=50/grow=8`，正在跑的退火臂）的前若干 iter 做这件事。
    """
    from my_ai.az_intent.ppo_v3_train import goal_bias_p_eff, parse_goal_bias_pool

    pool = parse_goal_bias_pool(args.pool)
    rows, src = _load_counts(args.dir, tuple(pool))
    T = int(args.iters) if int(args.iters) > 0 else _infer_T(rows)
    ok, n_cmp, worst = True, 0, 0.0
    print("=" * 78)
    print(f"④ **重放**（{src}）：用该 run 自己 jsonl 里的 `goal_bias_n_draw` + "
          f"`goal_bias_avail_rate` + c0/grow/eps 重算 p_eff，与它记录的 p_eff 比")
    print(f"   T = {T}（{'命令行给' if int(args.iters) > 0 else '从 C(t) 反解'}；"
          f"注意**不是行数 {len(rows)}** —— 这个臂可能还在跑）")
    for r in rows:
        if r["p_eff"] is None or r["n_draw"] is None:
            print(f"   ⚠️ iter {r['iter']} 没有退火键（不是退火臂？）⇒ 跳过")
            continue
        n = {k: int(r["n_draw"].get(str(k), 0)) for k in pool}
        avail = {k: float((r["avail_rate"] or {}).get(str(k), 1.0)) for k in pool}
        p, _ = goal_bias_p_eff(pool, n, c0=float(r["c0"]), c_grow=float(r["grow"]),
                               t=int(r["iter"]), iters=T, eps=float(r["eps"]),
                               avail_rate=avail, avail_gamma=float(r["avail_weight"] or 0.0))
        d = abs(float(p) - float(r["p_eff"]))
        worst = max(worst, d)
        n_cmp += 1
        print(f"   iter {r['iter']:>2}: 记录 {float(r['p_eff']):.17g} vs 重算 {p:.17g} "
              f"|Δ|={d:.3e} {'' if d == 0.0 else '✗'}")
    ok = (worst == 0.0)
    print(f"   max|Δ| = {worst:.3e}（{n_cmp} 个 iter）⇒ {'✅ 逐位相同' if ok else '❌ 不一致'}")
    print("=" * 78)
    return 0 if ok else 1


def cmd_gate(args: argparse.Namespace) -> int:
    """**覆盖驱动门控的纯函数单测**（任务书 ③）。"""
    from my_ai.az_intent.ppo_v3_train import (
        goal_bias_gate_decision, goal_bias_gate_fallback_t, goal_bias_p_eff,
        goal_bias_p_high, goal_bias_weights)

    ok = True
    T, keys = 40, (5, 9, 8)
    c0, grow, eps, k = 0.06, 8.0, 50.0, 50
    frac = 0.75
    p_high = goal_bias_p_high(keys, c0=c0, eps=eps)
    w0 = float(sum(goal_bias_weights(keys, None, eps=eps).values()))
    print("=" * 78)
    print(f"③-a 安全阀时刻（T={T}, frac={frac}）⇒ t_fb = {goal_bias_gate_fallback_t(T, frac)}"
          f"（= round({frac}·(T−1))）；frac=0 ⇒ {goal_bias_gate_fallback_t(T, 0.0)}（无阀）")
    ok = ok and goal_bias_gate_fallback_t(T, frac) == 29 and goal_bias_gate_fallback_t(T, 0.0) is None

    def _run(n_traj, k_min, frac_):
        """给定逐 iter 的 (N_5,N_9,N_8) 轨迹 ⇒ 整条 p_eff。"""
        n = {c: 0 for c in keys}
        t_open, anchor, out = None, 1.0, []
        for t in range(T):
            if k_min > 0:
                dec = goal_bias_gate_decision(t, T, min(n.values()), k_min=k_min,
                                              fallback_frac=frac_)
                if t_open is None and dec["open"]:
                    t_open = t
                    anchor = float(sum(goal_bias_weights(keys, n, eps=eps).values())) / w0
            if k_min > 0 and t_open is None:
                out.append((t, p_high, None))
            else:
                p, _ = goal_bias_p_eff(keys, n, c0=c0, c_grow=grow, t=t, iters=T, eps=eps,
                                       t_open=(t_open if k_min > 0 else None), anchor=anchor)
                out.append((t, p, t_open))
            for c in keys:
                n[c] += n_traj(t)
        return out, p_high

    # ① 覆盖率**永远不够**（每 iter 只 +1 局）⇒ 在安全阀之前必须**恒等于 p_high**
    traj1, _ = _run(lambda t: 1, k, frac)
    flat = [x for x in traj1 if x[2] is None]
    all_high = all(x[1] == p_high for x in flat)
    print(f"③-b 覆盖永不达标（每 iter +1 局，K={k}）⇒ 前 {len(flat)} 个 iter（t<29）"
          f"p_eff **恒等于 p_high={p_high:.6f}** = {all_high}；"
          f"t=29 起 {traj1[29][1]:.4f} → t=39 {traj1[39][1]:.4f}（**fallback 在 0.75T 开始降**）")
    ok = ok and all_high and traj1[29][2] == 29 and traj1[29][1] == p_high and traj1[39][1] < p_high
    fd = goal_bias_gate_decision(29, T, 1, k_min=k, fallback_frac=frac)
    print(f"   fallback 判定：{fd} ⇒ open={fd['open']}、fallback={fd['fallback']}")
    ok = ok and fd["open"] and fd["fallback"]

    # ② 覆盖达标（每 iter +5 局 ⇒ t=10 时 min=50）⇒ 门控在 t=10 打开、之后单调不增
    traj2, _ = _run(lambda t: 5, k, frac)
    t_open = next((x[2] for x in traj2 if x[2] is not None), None)
    seq = [x[1] for x in traj2]
    mono = all(seq[i] >= seq[i + 1] - 0.0 for i in range(len(seq) - 1))
    print(f"③-c 覆盖达标（每 iter +5 局）⇒ **门控在 t={t_open} 打开**（t_open 那一 iter "
          f"p={traj2[t_open][1]:.6f} 仍 = p_high）")
    print(f"   p(t=0/10/20/30/39) = " + " / ".join(f"{seq[t]:.4f}" for t in (0, 10, 20, 30, 39))
          + f"；**单调不增 = {mono}**；末期 p_end = {seq[-1]:.6f}")
    ok = ok and t_open == 10 and mono and traj2[t_open][1] == p_high and seq[-1] < seq[t_open]

    # ③ K=0 ⇒ 与"没有门控"逐位相同
    same = all(goal_bias_p_eff(keys, {c: 7 * t for c in keys}, c0=c0, c_grow=grow, t=t, iters=T,
                               eps=eps)[0]
               == goal_bias_p_eff(keys, {c: 7 * t for c in keys}, c0=c0, c_grow=grow, t=t,
                                  iters=T, eps=eps, t_open=None, anchor=1.0)[0]
               for t in range(T))
    print(f"③-d K=0（t_open=None）⇒ 与加门控之前的公式**逐位相同** = {same}")
    ok = ok and same
    print("=" * 78)
    print(f"结论：{'✅ 门控的纯函数全过' if ok else '❌ 见上'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A1 两个退火的自检 + 示例曲线（不训练）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, h in (("head-vs-new", cmd_head_vs_new, "HEAD vs 新代码：逐位同构"),
                        ("defaults", cmd_defaults, "默认值 + 默认关不建控制器（main，0 iter）"),
                        ("columns", cmd_columns, "buffer 列 / policy_state / jsonl 键集合口径"),
                        ("pure", cmd_pure, "纯函数单测（单调性 / eta_end=1.0）"),
                        ("gate", cmd_gate, "覆盖驱动门控的纯函数单测")):
        p = sub.add_parser(name, help=h)
        p.set_defaults(func=fn)
    ps = sub.add_parser("sim", help="用真实计数（E11/E14）模拟 p_eff(t)/η_eff(t) + 门控")
    ps.add_argument("--source", default="e11", help="e11 / e14 / 某个 out-dir（只读它的 train.jsonl）")
    ps.add_argument("--min-count", default="50,100,200",
                    help="要模拟的 K 列表（逗号分隔；默认 50,100,200；0 = 无门控会额外自动带上）")
    ps.add_argument("--iters", type=int, default=0,
                    help="该臂的 `--iters`（T）。默认 0 = 从 C(t) 反解；"
                         "⚠️ 还在跑的臂只有前 k 行，T 仍应按 `--iters`（否则 fallback 时刻会被算小）")
    ps.add_argument("--gate-fallback-frac", type=float, default=0.75)
    ps.add_argument("--c0", type=float, default=0.06,
                    help="默认 = §5 的 E13/E14 实际值（配 eps=50 ⇒ p_eff(0)=0.5）")
    ps.add_argument("--grow", type=float, default=8.0)
    ps.add_argument("--eta-end", type=float, default=0.2)
    ps.add_argument("--eps", type=float, default=50.0,
                    help="默认 50（= §5 的建议）。⚠️ 训练侧默认 0.2 ⇒ 那个值下 p 第 1 个 iter 就塌到 3.6%%")
    ps.add_argument("--avail-weight", type=float, default=0.0)
    ps.add_argument("--pool", default="5,9,8")
    ps.add_argument("--json", default="")
    ps.set_defaults(func=cmd_sim)
    pr = sub.add_parser("replay", help="用真跑自己的 n_draw/avail_rate 重放它的 p_eff（逐位比）")
    pr.add_argument("--dir", default=E14)
    pr.add_argument("--pool", default="5,9,8")
    pr.add_argument("--iters", type=int, default=0,
                    help="该 run 的 `--iters`（T）；默认 0 = 从 C(t) 反解")
    pr.set_defaults(func=cmd_replay)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
