# -*- coding: utf-8 -*-
"""**零影响对拍**：加了 `AZAI_POS_SMALL_CKPT` 接线之后，不设 env 时逐位不变。

计划：`docs/plan_e3_landing_probe_20261117.md` §5

做法
----
在**同一批 dp** 上，通过**部署路径**（`az_bridge_ai.build_engine` —— 就是 A/B/实战用的那个
装配函数，含 `pos_prior_fn=ppf` 的接线）跑一遍搜索，把下面这些**逐位** dump 出来：

  · `net_fn` 的 `action_map` / `head_logits`（sha256 + 统计量）
  · `mcts.pos_prior_fn is None`（默认必须 True）
  · 直接调一次 `pos_prior_fn(...)`：有没有、返回什么（sha256）—— 这是**接线是否活的**唯一证据
  · 搜索结果的 `bundles`（候选清单）/ `visits_raw` / `chosen_index` / `root_value`
    （浮点用 `float.hex()` 存 ⇒ 字符串逐位可比）

用法（两次跑、然后 diff）
------------------------
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
& $py -u code/test_match/probe_e3_zero_impact.py --out _tmp/zi_before.json
#   ← 这里换代码（应用接线改动）
& $py -u code/test_match/probe_e3_zero_impact.py --out _tmp/zi_after.json
& $py -u code/test_match/probe_e3_zero_impact.py --diff _tmp/zi_before.json _tmp/zi_after.json
# 再验证接线**真的**会改东西（不设 vs 设 env）：
$env:AZAI_POS_SMALL_CKPT="checkpoints/posnet_rng_smallgeo_20261117.pt"
& $py -u code/test_match/probe_e3_zero_impact.py --out _tmp/zi_e3.json
& $py -u code/test_match/probe_e3_zero_impact.py --diff _tmp/zi_after.json _tmp/zi_e3.json --expect-diff
```
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 固定配置：全在**默认值**附近，只把 iters 调小（够覆盖 root 展开 + 若干次 rollout），
# 并把 K / sample_mult 调大一点 —— 单候选的搜索对"pos 先验变了"不敏感（dump 会退化成平凡相同）
os.environ.setdefault("AZAI_CKPT", str(ROOT / "checkpoints" / "posnet_A_k5_m32.pt"))
os.environ.setdefault("AZAI_ITERS", "64")
os.environ.setdefault("AZAI_K", "4")
os.environ.setdefault("AZAI_SAMPLE_MULT", "8")
os.environ.setdefault("AZAI_TORCH_THREADS", "1")
os.environ.setdefault("AZAI_DEVICE", "cpu")
# ⚠️ 本脚本的 `--pos-small` 决定这一跑是「现役路径」还是「E3 路径」（默认 = 不设 env = 现役）
os.environ.pop("AZAI_POS_SMALL_CKPT", None)

# 固定的 dp：(seed, round, player) —— 取自 `counterfactual_probe` 用的那套 replay
# （`training_history/collect_v2_s1`，seed 9000000..9000255；回合数都在 300+ ⇒ 这几个 dp 都合法）
DPS = ((9000000, 155, 0), (9000000, 200, 1), (9000001, 100, 0))


def _digest(a) -> str:
    import numpy as np
    arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:32]


def _stats(a) -> dict:
    import numpy as np
    arr = np.asarray(a, dtype=np.float64)
    return dict(shape=list(arr.shape), sum_bits=float(arr.sum()).hex(),
                min_bits=float(arr.min()).hex(), max_bits=float(arr.max()).hex(),
                sha=_digest(a))


def one_dp(br, mcts, net_fn, feat, cp, seed: int, rnd: int, player: int) -> dict:
    import numpy as np
    from my_ai.decoder import make_class_mask, make_position_masks

    rp = cp.Replayer(seed, cp._engine())
    st = None
    for r, s, who in rp.states():
        pl = 0 if who == "p0" else 1
        if int(r) == int(rnd) and pl == int(player):
            st = s
            break
    if st is None:
        raise RuntimeError(f"replay 里找不到 dp seed={seed} round={rnd} player={player}")

    out = dict(seed=int(seed), round=int(rnd), player=int(player))
    net_out = net_fn(st.clone(), player)
    out["am"] = _stats(net_out["action_map"])
    out["hl0"] = _stats(net_out["head_logits"][0])
    out["value"] = float(net_out["value"]).hex()

    # ── 接线是否活着：直接调一次现役注入点（pos_prior_fn）──
    pm = make_position_masks(st, player, intent_decoding=True)
    cm = make_class_mask(st, player, position_mask=pm, intent_decoding=True)
    legal_classes = [int(c) for c in range(len(cm)) if cm[c]]
    fn = getattr(mcts, "pos_prior_fn", None)
    out["prior_fn_is_none"] = fn is None
    out["prior_fn_name"] = "" if fn is None else type(fn).__name__
    out["n_legal_classes"] = len(legal_classes)
    if fn is not None:
        am2 = fn(st.clone(), player, net_out, legal_classes, True)
        out["prior_am"] = _stats(am2) if am2 is not None else None
        out["prior_am_n_changed"] = (int(np.sum(np.any(
            np.asarray(am2) != np.asarray(net_out["action_map"], dtype=np.float32), axis=(1, 2))))
            if am2 is not None else 0)

    # ── 搜索（候选清单 / 叶子值 / 访问数）──
    res = mcts.search(st.clone(), player)
    out["bundles"] = [[list(map(int, op)) for op in b] for b in res.bundles]   # 每束是 op 元组
    out["visits_raw"] = [float(v).hex() for v in res.visits_raw]
    out["visit_policy"] = [float(v).hex() for v in np.asarray(res.visit_policy).ravel()]
    out["chosen_index"] = int(res.chosen_index)
    out["chosen_bundle"] = [list(map(int, op)) for op in res.chosen_bundle]
    out["root_value"] = float(res.root_value).hex()
    return out


def run(out_path: str) -> int:
    import az_bridge_ai as br          # 部署路径的装配函数（含 ppf 接线）
    import counterfactual_probe as cp
    import torch
    torch.set_num_threads(1)
    cp._O = cp._engine()

    print(f"[zi] env AZAI_POS_SMALL_CKPT={os.environ.get('AZAI_POS_SMALL_CKPT', '')!r} "
          f"AZAI_ITERS={os.environ.get('AZAI_ITERS')} ckpt={os.environ.get('AZAI_CKPT')}", flush=True)
    rows = []
    for (seed, rnd, pl) in DPS:
        mcts, model, feat = br.build_engine(seed=seed, player=pl)   # 返回 (mcts, model, feat)
        net_fn = mcts.net_fn                                      # 部署路径就是这颗 net_fn
        fn = getattr(mcts, "pos_prior_fn", None)
        print(f"  dp seed={seed} r={rnd} p={pl}: pos_prior_fn={fn!r}", flush=True)
        rows.append(one_dp(br, mcts, net_fn, feat, cp, seed, rnd, pl))
        print(f"    → am.sha={rows[-1]['am']['sha']} bundles={len(rows[-1]['bundles'])} "
              f"chosen={rows[-1]['chosen_bundle']} root_value={rows[-1]['root_value']}", flush=True)

    payload = dict(dps=[list(d) for d in DPS], iters=os.environ.get("AZAI_ITERS"),
                   pos_small_env=os.environ.get("AZAI_POS_SMALL_CKPT", ""), rows=rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[zi] -> {out_path}", flush=True)
    return 0


def diff(a_path: str, b_path: str, expect_diff: bool = False) -> int:
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  (pos_small_env={A.get('pos_small_env')!r})")
    print(f"B = {b_path}  (pos_small_env={B.get('pos_small_env')!r})")
    if len(A["rows"]) != len(B["rows"]):
        print(f"❌ 行数不同 {len(A['rows'])} vs {len(B['rows'])}")
        return 1
    n_diff = 0
    for ra, rb in zip(A["rows"], B["rows"]):
        keys = sorted(set(ra) | set(rb))
        d = [k for k in keys if ra.get(k) != rb.get(k)]
        tag = "同" if not d else "**不同**"
        print(f"  seed={ra['seed']} r={ra['round']} p={ra['player']}: {tag} "
              f"（{len(keys)} 个字段，差异 {len(d)}：{d[:6]}）")
        n_diff += len(d)
        if d:
            for k in d[:6]:
                va, vb = ra.get(k), rb.get(k)
                sa = str(va)[:110]
                sb = str(vb)[:110]
                print(f"      {k}:\n        A={sa}\n        B={sb}")
    same = (n_diff == 0)
    print()
    if expect_diff:
        print("✅ 期望**不同**：确实存在差异 ⇒ 接线是活的" if not same
              else "❌ 期望不同但逐位相同 ⇒ 接线没生效（或该 dp 上 E3 与 incumbent 恰好选出同一落点）")
        return 0 if not same else 1
    print("✅ 逐位相同（零影响）" if same else f"❌ 有 {n_diff} 个字段不同 ⇒ 破坏了默认路径")
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--pos-small", default="",
                    help="设了就走 E3 路径（等价于设 AZAI_POS_SMALL_CKPT）；默认空 = 现役路径")
    args = ap.parse_args()
    if args.diff:
        return diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B")
    if args.pos_small:
        os.environ["AZAI_POS_SMALL_CKPT"] = args.pos_small
    return run(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
