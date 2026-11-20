"""**M25-prep · 增益分解探针**：`s1hp` 相对 `catalog` 的增益，到底来自**建塔位置**还是**闪电落点**？

## 为什么需要它

已知：位置层 `s1hp` vs `catalog` 对 rv4 = **100% vs 12.5%**（8 局，Δhp +12.12 vs −11.50，差 ~+23.6）。
但这里混着**两类**位置：建塔落点（类 0）与闪电落点（类 17）。而 M24/M25 的读数说
**建塔位置在终局视界下几乎没有可学信号**（11-15 文档 `:166` `σ_b_corr=0.05`）、**78.3% 的建塔位置由平局键决定**。
⇒ 假设：**+23.6 HP 主要来自闪电落点，不是建塔位置**。若成立，所有"优化建塔位置"的工作
（平局键 / 值网 / 搜索）上限都很低。

## 四臂（同一决策点、同一个 class、只有位置层不同）

| 臂 | 建塔位置 | 闪电落点 | 裁判续下时双方用的位置层 |
|---|---|---|---|
| **A** | catalog | catalog | (catalog, catalog) |
| **B** | **s1hp** | catalog | (s1hp, catalog) |
| **C** | catalog | **s1hp** | (catalog, s1hp) |
| **D** | **s1hp** | **s1hp** = 现役 | (s1hp, s1hp) |

* 决策点**按类分开采样**：`kind=build`（策略此刻采到建塔类）比 A/B/D；`kind=light`（采到闪电类）比 A/C/D；
  ⇒ **建塔贡献 = B−A**、**闪电贡献 = C−A**、**总增益 = D−A**。
* 裁判 = **vs rv4 + 冻结被探测塔**（M25 已验证有效的口径），CRN 同 `ref_seed`，512 回合上限。
* ⚠️ **D−A 同时就是阳性对照**（"s1hp 全开 vs catalog 全开"）：它必须显著为正，否则裁判无效。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P code/test_match/probe_pos_decomp.py --max-build 60 --max-light 60 --games 8 \
   --json training_history/ppo_v3_m25/pos_decomp.json
```
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from probe_pos_scorer_referee import (BUILD_CLS, LIGHT_CLS, _catalog_fn,  # noqa: E402
                                     _s1hp_build_fn, _s1hp_light_fn, run_referees,
                                     _stats, _minx_argmax)

ARMS = ("A", "B", "C", "D")


def dispatcher(build_src: str, light_src: str):
    """续下用的位置层：**按类分派**（0 = 建塔、17 = 闪电，其它类 = catalog）。"""
    fns = {BUILD_CLS: (_s1hp_build_fn if build_src == "s1hp" else _catalog_fn),
           LIGHT_CLS: (_s1hp_light_fn if light_src == "s1hp" else _catalog_fn)}
    from my_ai.az_intent.stage2_score import _catalog_pos

    def _d(state, player, cls):
        f = fns.get(int(cls))
        return f(state, player, cls) if f is not None else _catalog_pos(state, player, int(cls))
    return _d


POS_FNS = {"A": dispatcher("catalog", "catalog"),
           "B": dispatcher("s1hp", "catalog"),
           "C": dispatcher("catalog", "s1hp"),
           "D": dispatcher("s1hp", "s1hp")}


def arms_for(kind: str) -> tuple[list[str], dict]:
    """该 kind 下要比的臂 + 各自的**决策动作**（同一个 class，只有位置层不同）。"""
    if kind == "build":
        return ["A", "B", "D"], {BUILD_CLS: {"A": _catalog_fn, "B": _s1hp_build_fn,
                                             "D": _s1hp_build_fn}}
    return ["A", "C", "D"], {LIGHT_CLS: {"A": _catalog_fn, "C": _s1hp_light_fn,
                                         "D": _s1hp_light_fn}}


def summarize(pts: list[dict], pairs: Sequence[tuple[str, str]], ref="rv4") -> dict:
    out: dict[str, Any] = {"points": len(pts), "by_kind": {}, "all": {}}
    for kind in ("build", "light"):
        ks = [p for p in pts if p["kind"] == kind]
        d: dict[str, Any] = {"n_points": len(ks)}
        for a, b in pairs:
            sel = [p for p in ks if a in p["arms"] and b in p["arms"]]
            div = [p for p in sel if p["arms"][a]["xy"] != p["arms"][b]["xy"]]
            series = [p["ref"][a][ref] - p["ref"][b][ref] for p in div]
            st = _stats(series)
            st["n_points_with_arm"] = len(sel)
            st["divergence_pct"] = 100.0 * len(div) / max(len(sel), 1)
            d[f"{a}-{b}"] = st
        out["by_kind"][kind] = d
    # 全部点（D−A 跨两类，= 阳性对照）
    for a, b in pairs:
        sel = [p for p in pts if a in p["arms"] and b in p["arms"]]
        div = [p for p in sel if p["arms"][a]["xy"] != p["arms"][b]["xy"]]
        st = _stats([p["ref"][a][ref] - p["ref"][b][ref] for p in div])
        st["divergence_pct"] = 100.0 * len(div) / max(len(sel), 1)
        out["all"][f"{a}-{b}"] = st
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                          # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M25-prep 增益分解（建塔位置 vs 闪电落点）")
    ap.add_argument("--ckpt", default=str(_REPO_ROOT / "training_history" / "ppo_v3_m5_long"
                                          / "iter0200.pt"))
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=8000000)
    ap.add_argument("--every", type=int, default=2, help="同类里每 N 个决策取一个")
    ap.add_argument("--max-build", type=int, default=60)
    ap.add_argument("--max-light", type=int, default=60)
    ap.add_argument("--max-ref-rounds", type=int, default=512)
    ap.add_argument("--ref-seed", type=int, default=424242)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    import os

    os.environ["AZAI_PPO_V3_POS_SOURCE"] = "s1hp"     # 对局内位置层 = 现状（不影响裁判里的臂）
    torch.set_num_threads(1)
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade
    from my_ai.az_intent.ppo_v3_pos import assert_cpp_engine, available_classes, step_decision
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    policy, meta = load_ckpt(args.ckpt, device="cpu")
    policy.eval()
    macro = tuple(policy.macro_classes)
    feat = default_feat()
    print(f"[m25d] ckpt={args.ckpt}（iter={meta.get('iter')}）；build<={args.max_build} "
          f"light<={args.max_light}；checkpoint={args.ckpt}", flush=True)

    pts: list[dict] = []
    games: list[dict] = []
    t_all = time.perf_counter()
    n_b = n_l = 0
    for gi in range(int(args.games)):
        seed = int(args.seed0) + gi
        for seat in (0, 1):
            from rv4_pkg.ai import AI as Rv4AI

            Rv4AI.log = staticmethod(lambda *a, **k: None)
            rv4 = Rv4AI(seed=int(seed))
            state = make_facade(int(seed), what=f"m25d seed={seed}")
            assert_cpp_engine(state, what="m25d")
            rv4.on_match_start(1 - int(seat), int(seed))
            me, opp = int(seat), 1 - int(seat)
            gen = torch.Generator().manual_seed(int(seed) * 1000 + int(seat))
            nb = nl = npt = 0
            t0 = time.perf_counter()
            for _r in range(int(args.max_ref_rounds)):
                if state.terminal:
                    break
                for pl in (0, 1):
                    if state.terminal:
                        break
                    if pl == me:
                        av = available_classes(state, me, macro=macro)
                        cls_set = {int(c) for _m, c in av}
                        # ① **先**按策略采类（与对局同序；探针不消耗这个 generator）
                        obs = feat.encode_observation(state, me, np.zeros(96))
                        b = torch.as_tensor(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                        st_ = torch.as_tensor(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                        mask = np.zeros(len(macro), dtype=bool)
                        for m_id, _c in av:
                            mask[int(m_id)] = True
                        with torch.no_grad():
                            logp = masked_log_softmax(policy({"board": b, "stats": st_}),
                                                      torch.as_tensor(mask).view(1, -1))
                        cls = int(macro[int(torch.multinomial(logp[0].exp(), 1,
                                                             generator=gen).item())])
                        # ② 该不该在这个点上做探针（按类分开）
                        kind = None
                        if int(cls) == BUILD_CLS and BUILD_CLS in cls_set:
                            kind = "build"
                            take = (nb % max(1, int(args.every)) == 0
                                    and len([p for p in pts if p["kind"] == "build"]) < int(args.max_build))
                            nb += 1
                        elif int(cls) == LIGHT_CLS and LIGHT_CLS in cls_set:
                            kind = "light"
                            take = (nl % max(1, int(args.every)) == 0
                                    and len([p for p in pts if p["kind"] == "light"]) < int(args.max_light))
                            nl += 1
                        else:
                            take = False
                        if take and kind is not None:
                            names, opf = arms_for(kind)
                            ops: dict[str, Any] = {}
                            arms: dict[str, dict] = {}
                            for nm in names:
                                fn = opf[BUILD_CLS if kind == "build" else LIGHT_CLS][nm]
                                t_p = time.perf_counter()
                                pos = fn(state, me, BUILD_CLS if kind == "build" else LIGHT_CLS)
                                ms = (time.perf_counter() - t_p) * 1000.0
                                xy = None
                                if pos is not None and 0 <= int(pos[1]) < 19 and 0 <= int(pos[2]) < 19:
                                    xy = (int(pos[1]), int(pos[2]))
                                arms[nm] = {"xy": xy, "ms": ms}
                                if xy is not None:
                                    from my_ai.az_intent.light_s1hp import make_build_op
                                    if kind == "build":
                                        ops[nm] = make_build_op(*xy)
                                    else:
                                        from SDK.backend.model import Operation
                                        from SDK.utils.constants import OperationType
                                        ops[nm] = Operation(OperationType.USE_LIGHTNING_STORM,
                                                            int(xy[0]), int(xy[1]))
                            ref_seed = int(args.ref_seed) + npt
                            t_r = time.perf_counter()
                            ref, life, tc = run_referees(
                                state, me, ops, policy=policy, feat=feat, macro=macro,
                                ref_seed=ref_seed, max_rounds=int(args.max_ref_rounds),
                                which=["rv4"], rv4_seed=int(seed) * 7 + npt,
                                protect=True, pos_fns=POS_FNS)
                            wall = time.perf_counter() - t_r
                            ok = all(k in ops for k in names) and all(
                                "rv4" in (ref.get(k) or {}) for k in ops)
                            if ok:
                                pts.append({"seed": int(seed), "seat": me,
                                            "round": int(state.round_index), "kind": kind,
                                            "cls": int(cls), "arms": arms, "ref": ref,
                                            "life": life, "t_ref_s": wall})
                                npt += 1
                        # ③ 正常落子（对局用现役 s1hp）
                        op, _s = step_decision(state, me, cls, av=av, macro=macro)
                        state.apply_operation_list(me, [] if op is None else [op])
                    else:
                        state.apply_operation_list(opp, list(rv4.choose_operations(state, opp)))
                if not state.terminal:
                    state.advance_round()
            hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
            games.append({"seed": int(seed), "seat": me, "hp": hp, "rounds": int(state.round_index),
                          "points": npt, "wall_s": time.perf_counter() - t0})
            n_b = len([p for p in pts if p["kind"] == "build"])
            n_l = len([p for p in pts if p["kind"] == "light"])
            print(f"[m25d] game seed={seed} seat={me} hp={hp} rounds={state.round_index} "
                  f"points={npt}（累计 build={n_b} light={n_l}）", flush=True)
            if n_b >= int(args.max_build) and n_l >= int(args.max_light):
                break
        if (len([p for p in pts if p["kind"] == "build"]) >= int(args.max_build)
                and len([p for p in pts if p["kind"] == "light"]) >= int(args.max_light)):
            break

    res = summarize(pts, [("B", "A"), ("C", "A"), ("D", "A")])
    res.update({"ckpt": str(args.ckpt), "every": int(args.every),
                "max_ref_rounds": int(args.max_ref_rounds),
                "games": games, "wall_s_all": time.perf_counter() - t_all})
    print("\n[m25d] ===== 增益分解（裁判 = vs rv4 + 冻结被探测塔）=====")
    for kind in ("build", "light"):
        d = res["by_kind"][kind]
        print(f"[m25d] -- kind={kind}（n={d['n_points']}）")
        for k in ("B-A", "C-A", "D-A"):
            s = d.get(k)
            if not s or not s.get("n"):
                continue
            print(f"[m25d]    {k}: 分歧 {s['divergence_pct']:.1f}%  n={s['n']}  "
                  f"meanΔ={s['mean']:+.2f} ± {s['se']:.2f}  更好/平/更差="
                  f"{s['better']}/{s['tie']}/{s['worse']}（更好 {s['better_pct']:.1f}%）")
    print("[m25d] -- 全部点（D-A = 阳性对照：s1hp 全开 vs catalog 全开）")
    for k in ("B-A", "C-A", "D-A"):
        s = res["all"].get(k)
        if not s or not s.get("n"):
            continue
        print(f"[m25d]    {k}: 分歧 {s['divergence_pct']:.1f}%  n={s['n']}  "
              f"meanΔ={s['mean']:+.2f} ± {s['se']:.2f}  更好 {s['better_pct']:.1f}%")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**res, "pts": pts}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[m25d] → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
