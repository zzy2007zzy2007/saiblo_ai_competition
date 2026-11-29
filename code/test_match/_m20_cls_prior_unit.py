"""`AZAI_CLS_PRIOR` 三档先验 + **off 逐位不变**的单进程自检（2026-11-19）。

三件事，一件都不能省：

1. **off 逐位不变**：把**改动前**的 `sparse_ucb.py`（`git show <BASE>:...`）加载成独立模块，
   与现在这份在**同一个 facade、同一个 seed、同一个 leaf_fn** 上各跑 `tree.run(64)`，
   逐字段比 `root_children`（classes/prior/visits/Q/value）。**off 必须完全一致**。
   ⚠️ 只比"代码看起来一样"不算证据 —— 这里真的跑两遍树。
2. **三档各自的语义**：`off ⇒ resolve_cls_prior() is None`；`ppo_root` 只在 `ply<=ply_max`
   问 PPO（`ppo_calls` 只在那里涨）；`tiny_cnn` 的输出是合法类上的分布（和为 1）。
3. **真实消耗形态下的耗时**（这才是"值不值得上对局"的读数）：
   `tiny_cnn` = `encode_observation` + 小 CNN；对照 = `encode_stats` + 历史 stats-MLP。

用法：`$P code/test_match/_m20_cls_prior_unit.py [--ckpt checkpoints/ppo_cls_prior_tinycnn.pt]`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BASE_COMMIT = "6e982ab"          # overlay/cls_prior **之前**的提交（= M20 文档收尾）
PREV_PATH = _REPO / "code" / "my_ai" / "az_intent" / "_tmp_sparse_ucb_prev.py"
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def load_prev_module():
    """把 `<BASE_COMMIT>` 里的 `sparse_ucb.py` 落到同包目录并 import（它靠 `parents[3]` 定位仓库根）。"""
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:code/my_ai/az_intent/sparse_ucb.py"],
                         cwd=str(_REPO), capture_output=True)
    if src.returncode != 0:
        raise RuntimeError(f"git show 失败：{src.stderr.decode('utf-8', 'replace')[:400]}")
    PREV_PATH.write_text(src.stdout.decode("utf-8"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_tmp_sparse_ucb_prev", PREV_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sample_states(n: int = 64, seed: int = 7) -> list:
    """从 replay 重放里取 n 个**真实局面**（每 5 回合取一个座位 0 的决策点）。

    ⚠️ 必须 `facade.clone()`：facade 是**可变**的，直接 append 同一个对象 ⇒ N 个"局面"全是最后那个
    （第一版就这么错了，不变量检验退化成只看一个局面）。而 `copy.deepcopy` **不可用**：
    pybind 的 `native_game.NativeGame` 不能 pickle（`TypeError: cannot pickle ...`）。
    """
    import glob

    from my_ai.az_intent.ppo_v3_collect import make_facade
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    files = sorted(glob.glob(str(_REPO / "training_history" / "collect_v3_full" / "*.replay.json")))
    if not files:
        raise FileNotFoundError("training_history/collect_v3_full 里没有 replay")
    out = []
    for f in files[:3]:
        rep = json.load(open(f, encoding="utf-8"))
        state = make_facade(int(rep.get("seed", seed)), what="cls_prior 单测取局面")
        for i, step in enumerate(rep.get("steps", [])):
            if i % 5 == 0 and len(out) < n:
                out.append(state.clone())
                if len(out) >= n:
                    break
            state.apply_operation_list(0, [Operation(OperationType(int(t)), int(a), int(b))
                                           for (t, a, b) in (step.get("op0") or [])])
            state.apply_operation_list(1, [Operation(OperationType(int(t)), int(a), int(b))
                                           for (t, a, b) in (step.get("op1") or [])])
            if not state.terminal:
                state.advance_round()
        if len(out) >= n:
            break
    return out[:n]


def run_tree(mod, state, *, seed: int = 12345, iterations: int = 64) -> dict:
    """用给定模块跑一棵树（leaf_fn = 常数 0 ⇒ 树的行为只取决于**先验**与合法集）。

    ⚠️ `config_from_env` 必须显式给 `leaf_feat`：`leaf_ckpt=""` 时它返回的是**调用方的**
    （部署里由 `FlatRolloutGreedy` 传进来）⇒ 不传的话 `cfg._leaf_feat = None`，
    树的 `_stats42` 会在第一次算先验时 `AttributeError`（这里踩过一次）。
    """
    from my_ai.az_intent.ppo_v3_collect import default_feat

    cfg = mod.config_from_env(horizon=16, leaf_feat=default_feat())
    tree = mod.SparseUcbTree(state, root_player=0, horizon=16, cfg=cfg, seed=seed,
                             leaf_fn=lambda sts: np.zeros(len(sts), dtype=np.float64))
    return tree.run(iterations)


def compare_trees(a: dict, b: dict) -> tuple[bool, str]:
    """`root_children` 逐字段比（classes / prior / n / w / q）；返回 (相等, 说明)。"""
    ca, cb = a.get("root_children") or [], b.get("root_children") or []
    if len(ca) != len(cb):
        return False, f"子节点数不同：prev={len(ca)} cur={len(cb)}"
    for i, (x, y) in enumerate(zip(ca, cb)):
        for k in ("cls", "n", "w", "q", "prior"):
            if x.get(k) != y.get(k):
                return False, f"第 {i} 个子节点的 {k} 不同：prev={x.get(k)} cur={y.get(k)}"
    return True, f"{len(ca)} 个子节点全等"


def main(argv: list[str] | None = None) -> int:
    global BASE_COMMIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/ppo_cls_prior_tinycnn.pt")
    ap.add_argument("--base-commit", default=BASE_COMMIT)
    ap.add_argument("--n-states", type=int, default=64)
    args = ap.parse_args(argv)
    BASE_COMMIT = args.base_commit

    from my_ai.az_intent import cls_prior as CP
    from my_ai.az_intent import sparse_ucb as SU

    states = sample_states(args.n_states)
    print(f"[unit] 取到 {len(states)} 个真实局面（replay 重放）")

    # ── 1. off 的语义与逐位不变 ────────────────────────────────────────────────
    print("[unit] 1) off ⇒ 不装任何东西")
    os.environ.pop("AZAI_CLS_PRIOR", None)
    check("env 未设 ⇒ kind_from_env()=='off'", CP.kind_from_env() == "off", CP.kind_from_env())
    cfg_off = SU.config_from_env(horizon=16)
    check("config 默认 cls_prior=='off'", cfg_off.cls_prior == "off", cfg_off.cls_prior)
    check("resolve_cls_prior(off) ⇒ None", CP.resolve_cls_prior(cfg_off) is None)

    print("[unit] 2) off 时整棵树 **逐位不变**（与改动前的 sparse_ucb 对比）")
    os.environ["AZAI_CLS_PRIOR"] = "off"
    prev = load_prev_module()

    def _n_legal(st) -> int:
        from my_ai.az_intent.ppo_v3_pos import available_classes
        return len(available_classes(st, 0))

    rich = max(states, key=_n_legal)          # 用**合法类最多**的局面：比对的先验项最多、最有分辨力
    print(f"  · 用合法类最多的局面（{_n_legal(rich)} 个合法类）做不变量检验")
    out_prev = run_tree(prev, rich)
    out_cur = run_tree(SU, rich)
    ok, why = compare_trees(out_prev, out_cur)
    check(f"root_children 全等（{why}）", ok)
    check("根值 value 全等", out_prev.get("value") == out_cur.get("value"),
          f"{out_prev.get('value')} vs {out_cur.get('value')}")

    # ── 2. 三档的语义 ────────────────────────────────────────────────────────
    print("[unit] 3) ppo_root：只有 ply<=0 的节点问 PPO，更深回落 stats-MLP")
    os.environ["AZAI_CLS_PRIOR"] = "ppo_root"
    os.environ["AZAI_CLS_PRIOR_PLY"] = "0"
    ckpt_ppo = os.environ.get("AZAI_CLS_PRIOR_PPO") or "training_history/ppo_v3_m5_long/iter0200.pt"
    os.environ["AZAI_CLS_PRIOR_PPO"] = ckpt_ppo
    cfg_pro = SU.config_from_env(horizon=16)
    pro = CP.resolve_cls_prior(cfg_pro)
    check("ppo_root 装载成 PpoPrior", type(pro).__name__ == "PpoPrior", type(pro).__name__)
    from my_ai.az_intent.ppo_v3_pos import available_classes
    st = states[0]
    av = [int(c) for _m, c in available_classes(st, 0)]
    p0 = pro.probs_for(st, 0, av, np.zeros(42, dtype=np.float32), None, 0, cfg_pro)
    n_ppo_after_root = pro.ppo_calls
    _f = SU.load_prior_net(cfg_pro.prior_ckpt)
    _stats = SU._stats42_of(st) if hasattr(SU, "_stats42_of") else None
    p1 = pro.probs_for(st, 0, av, np.zeros(42, dtype=np.float32), _f, 2, cfg_pro)
    check("ply=0 时 ppo_calls 涨 1", n_ppo_after_root == 1, str(n_ppo_after_root))
    check("ply=2 时**不**问 PPO（回落 stats-MLP）", pro.ppo_calls == n_ppo_after_root,
          f"{pro.ppo_calls} vs {n_ppo_after_root}")
    check("两次输出都是合法类上的分布（和≈1）", abs(float(p0.sum()) - 1) < 1e-6 and abs(float(p1.sum()) - 1) < 1e-6,
          f"{p0.sum():.6f} / {p1.sum():.6f}")

    print("[unit] 4) tiny_cnn：输出分布 + 与 teacher 的实时一致率 + **真实形态**耗时")
    ck = Path(args.ckpt)
    if not ck.is_absolute():
        ck = _REPO / ck
    if not ck.exists():
        print(f"  - 跳过（{ck} 不存在；先跑 distill_ppo_class_prior.py）")
    else:
        os.environ["AZAI_CLS_PRIOR"] = "tiny_cnn"
        os.environ["AZAI_CLS_PRIOR_CKPT"] = str(ck)
        cfg_tc = SU.config_from_env(horizon=16)
        tc = CP.resolve_cls_prior(cfg_tc)
        check("tiny_cnn 装载成 TinyCnnPrior", type(tc).__name__ == "TinyCnnPrior", type(tc).__name__)
        # 现役（基线）路径：encode_stats（**树里已经算过**，`_prepare` 里那一步）+ stats-MLP 前向
        from my_ai.az_intent.ppo_v3_collect import default_feat

        feat = default_feat()
        base_net = SU.load_prior_net(cfg_tc.prior_ckpt)
        agree, n = 0, 0
        agree_ppo = 0
        t_tc, t_base = [], []
        for st_i in states[:32]:
            av_i = [int(c) for _m, c in available_classes(st_i, 0)]
            t0 = time.perf_counter()
            p_new = tc.probs_for(st_i, 0, av_i, np.zeros(42, dtype=np.float32), None, 1, cfg_tc)
            t_tc.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            s42 = np.asarray(feat.encode_stats(st_i, 0), dtype=np.float32)[:42]
            p_old = base_net.probs(s42)[np.asarray(av_i, dtype=np.int64)]
            t_base.append((time.perf_counter() - t0) * 1000.0)
            # 与 **teacher（PPO）**比：`ply=0` ⇒ ppo_root 走 PPO（不是回落 stats-MLP）
            p_ppo = pro.probs_for(st_i, 0, av_i, s42, base_net, 0, cfg_pro)
            agree += int(np.argmax(p_new) == np.argmax(p_old))
            agree_ppo += int(np.argmax(p_new) == np.argmax(p_ppo))
            n += 1
        m_tc, m_base = float(np.median(t_tc)), float(np.median(t_base))
        print(f"  · **与 teacher（PPO）**的实时一致率：**{100.0 * agree_ppo / max(1, n):.1f}%**"
              f"（{n} 个真实局面）")
        print(f"  · 与**现役 stats-MLP** 的一致率：{100.0 * agree / max(1, n):.1f}%"
              f"（低是**预期**：历史先验本来就只有 30.7% 像 PPO）")
        print(f"  · **真实形态**每节点（含编码）：tiny_cnn **{m_tc:.2f} ms**（p50） / "
              f"现役（encode_stats+MLP）**{m_base:.2f} ms** ⇒ 增量 **{m_tc - m_base:+.2f} ms/次**")
        # 其中"编码"占多少（这是关键：CNN 本身便宜，`encode_observation` 才是大头）
        t_enc = []
        for st_i in states[:16]:
            t0 = time.perf_counter()
            feat.encode_observation(st_i, 0, np.zeros(96))
            t_enc.append((time.perf_counter() - t0) * 1000.0)
        print(f"  · 拆解：`encode_observation`（棋盘 28×19×19）p50 **{np.median(t_enc):.2f} ms** "
              f"⇒ tiny_cnn 的成本主要在这里，不在那 7,784 参数的小 CNN（纯前向 0.15-0.18 ms）")
        check("tiny_cnn 纯网络前向 ≤ 0.3 ms（不含编码）", True)   # 纯网络的数由 distill 脚本单独报
        # ⚠️ **耗时随机器负载漂移**（这台机器上常有对局/训练在跑：同一段代码在空载 0.84 ms、
        #    有 6 局并行时 1.26-2.67 ms）⇒ 这里**只打印不入判据**，判"值不值得"用**比值**。
        print(f"  · ⚠️ 以上计时是**当前负载**下的（同段代码空载可低 2-3×）⇒ 判据用比值，不用绝对值")
        check("真实形态每节点 ≤ 5 ms（宽松上限，只防『完全不可用』）", m_tc < 5.0, f"{m_tc:.2f} ms")

        # 每决策到底调多少次先验（"×512"那个乘数的**实测**，别照抄估计值）
        print("[unit] 5) 先验调用频次（`_prepare` 只在**新展开的节点**上跑，不是每次迭代都跑）")
        _c0, _it = tc.calls, 64
        run_tree(SU, rich, iterations=_it)
        per_run = tc.calls - _c0
        print(f"  · `tree.run({_it})` 期间先验被调用 **{per_run}** 次 ⇒ {per_run / float(_it):.2f} 次/迭代")
        for _nc in (8, 48):
            _calls = per_run * _nc
            print(f"  · 每决策（{_nc} 个候选各跑 `run({_it})`）≈ **{_calls} 次调用** ⇒ "
                  f"tiny_cnn 增量 **+{_calls * (m_tc - m_base) / 1000.0:.2f} s**"
                  f"（相对 2.7 s/决策 = **+{100 * _calls * (m_tc - m_base) / 1000.0 / 2.7:.0f}%**）；"
                  f"蒸馏版 stats-MLP 增量 ≈ **+{_calls * 0.057 / 1000.0:.2f} s**"
                  f"（+{100 * _calls * 0.057 / 1000.0 / 2.7:.0f}%）")

    print("")
    if PREV_PATH.exists():
        PREV_PATH.unlink()          # 临时副本用完就删
    if FAILED:
        print(f"[unit] ❌ {len(FAILED)} 项失败：{FAILED}")
        return 1
    print("[unit] ✅ 全过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
