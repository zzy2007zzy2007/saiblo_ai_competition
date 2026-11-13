"""阶段 1 闪电奖励 `AZAI_CAND_LIGHTNING_S1_REWARD` 的**离线冒烟**（2026-11-13）。

被测：`UnifiedCandidateGen._apply_light_reward`（两处调用点）
  * `_emit`（unified 主路径，进池排序分）；
  * `_shape_pin_topk`（shape_pin 路径，返回的 scores / locked_score）。

三关（对应 `docs/plan_leaf_s1_lightning_20261113.md` §3）：
  A. **不设 env  vs  显式 =0**：候选清单（bundles / keys / scores / 池集合 / bandit 读数）**逐字一致**；
  B. **reward=λ**（默认 3.0；`--reward` 可改）：含 op21 的候选 score **精确 +λ**，其余候选一位不动；
  C. reward **只改 score/top-k 排序**：候选**池集合**、bandit 的 `Q[c]/N[c]`、`n_pool/n_dup/steps/shapes`
     全部不变；变的只有排序与"谁进 top-k"。

做法：**三个子进程**分别以 `env 不存在` / `=0` / `=3.0` 启动 ⇒ 走的是与部署同一条
`az_bridge_ai.build_engine → UnifiedCandidateGen(...)` 构造路径（env 只在构造时读一次），
子进程各自把逐决策读数写 JSON，父进程只做比对（不加载模型）。
第二个调用点（`_shape_pin_topk`）用**同一条 locked 序列**在进程内对照 0 vs 3.0（cache 已热 ⇒ 只比分数）。

局面来源与 `smoke_unified_cand.py` 相同：`match_results/ladder_logs/<tag>/<seed>.log` 的
`--trace-ops` 行重放（`repro_search_crash.read_ops`）⇒ 真的有塔/蚁/金币的中后局。

用法（git-bash，单进程 + 3 个子进程，CPU 占用很低；`AZAI_TORCH_THREADS=1`）：
```bash
PYTHONIOENCODING=utf-8 D:/anaconda3/envs/pytorch-gpu/python.exe \
    code/test_match/smoke_s1_light_reward.py --rounds 20 40 60 80 100 120
```
退出码 0 = 三关全过；非 0 = 有 FAIL（见输出）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code", REPO / "code" / "cpp_engine", REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BASE_SCRIPT = REPO / "code" / "test_match" / "_us_vs_external.sh"
LIGHTNING = 21
REWARD = 3.0


# ─── worker：在真实局面上跑阶段 1 候选生成，落 JSON ────────────────────────────
def _base_env() -> dict[str, str]:
    m = re.search(r'^BASE="(.*)"$', BASE_SCRIPT.read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit(f"读不到 {BASE_SCRIPT} 里的 BASE")
    out: dict[str, str] = {}
    for kv in m.group(1).split(";"):
        if not kv:
            continue
        k, v = kv.split("=", 1)
        out[k] = v
    return out


def worker(args) -> int:
    import importlib.util

    import numpy as np

    env = _base_env()
    for k, v in env.items():
        os.environ[k] = v
    os.environ["AZAI_TORCH_THREADS"] = "1"
    os.environ["AZAI_CAND_MODE"] = "unified"
    os.environ["AZAI_K"] = "48"

    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    rsc = _load("_repro_search_crash_slr", REPO / "code" / "test_match" / "repro_search_crash.py")
    rounds_ops = rsc.read_ops(args.tag, f"{args.seed}.log")
    if not rounds_ops:
        print(f"!! {args.tag}/{args.seed}.log 里没有 --trace-ops 行", file=sys.stderr)
        return 2
    want = set(int(x) for x in args.rounds)
    snaps: list = []
    st = GameStateFacade.initial(seed=args.seed, cold_handle_rule_illegal=True)
    for r in range(0, max(want) + 1):
        if r in want:
            snaps.append((r, 0, st.clone()))
        for pl in (0, 1):
            ops = rounds_ops.get(r, {}).get(pl, [])
            if ops:
                st.apply_operation_list(pl, [Operation(OperationType(t), a0, a1)
                                             for (t, a0, a1) in ops])
            if pl == 0 and r in want:
                snaps.append((r, 1, st.clone()))
        st.advance_round()

    bridge = _load("az_bridge_ai_slr", REPO / "code" / "test_match" / "az_bridge_ai.py")
    searcher, _model, _feat = bridge.build_engine(args.seed, 0)
    gen = searcher.cand_gen
    k = int(searcher.k)

    # dump header 的可复现字段（`SparseUcbConfig.cand_light_reward` 从不消费，只抄进 header）
    from my_ai.az_intent import sparse_ucb as _su
    cfg = _su.config_from_env(horizon=int(searcher.horizon))

    decs: list = []
    best_lit = None                      # shape_pin 对照要挑一个"确实能放闪电"的局面
    for (rnd, player, snap) in snaps:
        net_out = searcher.net_fn(snap, int(player))
        res = gen.generate(snap, int(player), net_out, k=k)
        stt = dict(getattr(gen, "last_stats", {}) or {})
        # 池 = 本决策 rollout 过的所有 bundle（cache 键）⇒ "候选集合不变"的严格口径。
        # `pool_raw` = 每个池成员的**原始**阶段 1 分（= cache 里 vals 的均值，与奖励无关）
        #   ⇒ 关 B 的"+λ 精确性"可以**按 bundle 键**核对，不受 top-k 排序变化干扰。
        pool, pool_raw = [], []
        for ck in sorted(gen.cache.keys()):
            pool.append([list(x) for x in ck])
            pool_raw.append(float(np.mean(gen.cache[ck])) if gen.cache[ck] else 0.0)
        n_lit_pool = sum(1 for ck in gen.cache.keys()
                         if any(int(o[0]) == LIGHTNING for o in ck))
        decs.append({
            "round": int(rnd), "player": int(player),
            "reward_seen": float(gen.s1_light_reward),
            "keys": [list(x) for x in stt.get("keys", [])],
            "scores": [float(x) for x in stt.get("scores", [])],
            "bundles": [[[int(t), int(a0), int(a1)] for (t, a0, a1) in (b or ())]
                        for b in stt.get("bundles", [])],
            "pool": pool, "pool_raw": pool_raw,
            "stats": {kk: stt.get(kk) for kk in
                      ("n_pool", "n_cand", "n_dup", "attempts", "steps", "shapes",
                       "q_entries", "has_hold", "n_upg", "s1_light_reward")},
            "Q": {str(int(c)): float(v) for c, v in (stt.get("Q") or {}).items()},
            "Nmap": {str(int(c)): int(v) for c, v in (stt.get("Nmap") or {}).items()},
            "N_total": int(stt.get("N_total", 0)),
            "n_lit_pool": n_lit_pool,
        })
        if n_lit_pool and (best_lit is None or n_lit_pool > best_lit[0]):
            best_lit = (n_lit_pool, int(rnd), int(player), snap)

    # ── 第二个调用点：`_shape_pin_topk`（同一条 locked 序列，进程内对照 0 vs REWARD）──
    shapepin = {}
    if args.shapepin and best_lit is not None:
        _n, rnd, player, snap = best_lit
        net_out = searcher.net_fn(snap, player)
        gen.generate(snap, player, net_out, k=k)      # 先把 cells/legal/cache 建好
        # 通道 17 = LIGHTNING_STORM（`decoder.CHANNEL_TO_SUPER_WEAPON`）⇒ 单类序列必出闪电候选
        seq = (17,)
        gen.s1_light_reward = 0.0
        b0, k0, s0, _c0, n0, d0 = gen._shape_pin_topk(seq, k)
        gen.s1_light_reward = float(args.reward)
        b1, k1, s1, _c1, n1, d1 = gen._shape_pin_topk(seq, k)
        gen.s1_light_reward = float(os.environ.get("AZAI_CAND_LIGHTNING_S1_REWARD", "0") or 0)
        shapepin = {
            "round": int(rnd), "player": int(player), "seq": list(seq),
            "bundles_equal": [list(x) for x in b0] == [list(x) for x in b1],
            "n_enum": [int(n0), int(n1)], "n_dup": [int(d0), int(d1)],
            "rows": [[list(b), float(a), float(b_)] for b, a, b_ in zip(b0, s0, s1)],
        }

    payload = {
        "env_reward": os.environ.get("AZAI_CAND_LIGHTNING_S1_REWARD", "<unset>"),
        "gen_reward": float(gen.s1_light_reward),
        "cfg_header_reward": float(cfg.cand_light_reward),
        "decisions": decs,
        "shapepin": shapepin,
    }
    out = Path(args.json)
    out = out if out.is_absolute() else REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[slr] worker env_reward={payload['env_reward']} gen_reward={payload['gen_reward']} "
          f"决策={len(decs)} -> {out}", flush=True)
    return 0


# ─── parent：三关比对 ────────────────────────────────────────────────────────
def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _key(bundle) -> tuple:
    """bundle → **规范化**键（与 `unified_cand.canon_ops` 同义：排序后的三元组元组）。

    池（cache 键）是规范化过的，而 top-k 的 bundle 保持生成顺序 ⇒ 比对必须规范化。
    """
    return tuple(sorted((int(o[0]), int(o[1]), int(o[2])) for o in (bundle or ())))


def _is_lit(bundle) -> bool:
    return any(int(o[0]) == LIGHTNING for o in (bundle or ()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="INJECT_VS_RU_B")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--rounds", type=int, nargs="+", default=[20, 40, 60, 80, 100, 120])
    ap.add_argument("--shapepin", type=int, default=1)
    ap.add_argument("--reward", type=float, default=REWARD, help="B 臂的 λ（默认 3.0）")
    ap.add_argument("--json", default="", help="（worker 模式）落盘路径")
    ap.add_argument("--out-dir", default="_tmp_slr_smoke")
    args = ap.parse_args()
    if args.json:                       # worker 模式
        return worker(args)

    outdir = REPO / args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    base = [py, str(Path(__file__).resolve()), "--tag", args.tag, "--seed", str(args.seed),
            "--rounds"] + [str(x) for x in args.rounds] + ["--shapepin", str(args.shapepin),
                                                          "--reward", str(args.reward)]
    cases = [("A_unset", None), ("A0_zero", "0"), ("B_r3", str(args.reward))]
    outs: dict[str, Path] = {}
    for name, val in cases:
        js = outdir / f"{name}.json"
        env = dict(os.environ)
        env.pop("AZAI_CAND_LIGHTNING_S1_REWARD", None)
        if val is not None:
            env["AZAI_CAND_LIGHTNING_S1_REWARD"] = val
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = base + ["--json", str(js.relative_to(REPO).as_posix())]
        print(f"[slr] 起子进程 {name}（env={name if val is None else val}）...", flush=True)
        rc = subprocess.call(cmd, cwd=str(REPO), env=env)
        if rc != 0:
            print(f"[slr] !! 子进程 {name} 退出码 {rc}", flush=True)
            return rc
        outs[name] = js

    A, A0, B = (_load_json(outs[n]) for n in ("A_unset", "A0_zero", "B_r3"))
    fails: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("[slr]    " + ("PASS " if ok else "FAIL ") + msg), flush=True)
        if not ok:
            fails.append(msg)

    print("\n[slr] ── 关 0：env 接线（构造器 / dump header）──", flush=True)
    print(f"[slr]    A: env={A['env_reward']} gen={A['gen_reward']} cfg={A['cfg_header_reward']}", flush=True)
    print(f"[slr]    A0: env={A0['env_reward']} gen={A0['gen_reward']} cfg={A0['cfg_header_reward']}", flush=True)
    print(f"[slr]    B: env={B['env_reward']} gen={B['gen_reward']} cfg={B['cfg_header_reward']}", flush=True)
    check(A["gen_reward"] == 0.0 and A["cfg_header_reward"] == 0.0, "不设 env ⇒ 生成器 λ=0、header λ=0")
    check(A0["gen_reward"] == 0.0 and A0["cfg_header_reward"] == 0.0, "显式 =0 ⇒ 生成器 λ=0、header λ=0")
    check(B["gen_reward"] == float(args.reward) and B["cfg_header_reward"] == float(args.reward),
          f"={args.reward:g} ⇒ 生成器 λ={args.reward:g}、header λ={args.reward:g}（env → 构造 → dump 一路通）")
    # shape_pin 分支对照时用固定 seq，worker 内部会改回 env 值 ⇒ 这里确认没被污染
    for nm, d in (("A", A), ("B", B)):
        bad_seen = [x for x in d["decisions"] if x["reward_seen"] != d["gen_reward"]]
        check(not bad_seen, f"{nm} 决策内 λ 恒为 {d['gen_reward']}（违例 {len(bad_seen)}）")

    print("\n[slr] ── 关 A：不设 env vs 显式 =0 ⇒ 逐字一致 ──", flush=True)
    check(len(A["decisions"]) == len(A0["decisions"]),
          f"决策数一致（{len(A['decisions'])}）")
    for da, d0 in zip(A["decisions"], A0["decisions"]):
        tag = f"r{da['round']}p{da['player']}"
        same = (da["bundles"] == d0["bundles"] and da["keys"] == d0["keys"]
                and da["scores"] == d0["scores"] and da["pool"] == d0["pool"])
        check(same, f"{tag} bundles/keys/scores/pool 逐字一致（{len(da['bundles'])} 条，"
                    f"池 {len(da['pool'])}）")

    print(f"\n[slr] ── 关 B：reward={args.reward:g} ⇒ 含 op21 精确 +{args.reward:g}，其余不动 ──", flush=True)
    # ⚠️ 必须**按 bundle 键**比对，不能按下标：top-k 的排序本身就变了（这正是本改动的目的）。
    n_lit = n_unlit = 0
    bad_lit = bad_unlit = 0
    gained = 0
    rescued = 0        # 关 A 被 top-k 砍掉、关 B 因奖励进 top-k 的**含闪电**候选
    for da, db in zip(A["decisions"], B["decisions"]):
        tag = f"r{da['round']}p{da['player']}"
        raw = {_key(b): v for b, v in zip(da["pool"], da["pool_raw"])}
        ok_rows = True
        for b, sc in zip(da["bundles"], da["scores"]):          # A 臂：分数 = 原始分
            if raw.get(_key(b)) != sc:
                ok_rows = False
        lit_a_set = {_key(b) for b in da["bundles"] if _is_lit(b)}
        lit_b_set = {_key(b) for b in db["bundles"] if _is_lit(b)}
        lit_a, lit_b = len(lit_a_set), len(lit_b_set)
        gained += max(0, lit_b - lit_a)
        nonlit_a = {_key(b) for b in da["bundles"] if not _is_lit(b)}
        nonlit_b = {_key(b) for b in db["bundles"] if not _is_lit(b)}
        for kk in (lit_b_set - lit_a_set):          # 新进 top-k 的闪电候选
            if kk not in lit_a_set and any(_key(p) == kk for p in da["pool"]):
                rescued += 1
        if nonlit_a != nonlit_b:
            print(f"[slr]    {tag} 非闪电候选的入选也变了 "
                  f"{len(nonlit_a ^ nonlit_b)} 条（被闪电挤掉）", flush=True)
        for b, sc in zip(db["bundles"], db["scores"]):           # B 臂：分数 = 原始分 + λ×含闪电
            exp = raw.get(_key(b))
            if exp is None:
                ok_rows = False
                continue
            if _is_lit(b):
                n_lit += 1
                if sc != exp + float(args.reward):
                    bad_lit += 1
                    ok_rows = False
            else:
                n_unlit += 1
                if sc != exp:
                    bad_unlit += 1
                    ok_rows = False
        check(ok_rows, f"{tag} 逐条分数关系（A=原始分；B=原始分+λ×[含闪电]），"
                       f"top-k 闪电数 {lit_a}->{lit_b}")
    print(f"[slr]    B 臂 top-k 里的含闪电候选 {n_lit} 条、其余 {n_unlit} 条；"
          f"因奖励新进 top-k 的闪电候选 {gained} 条（其中从池里被砍的救回 {rescued} 条）", flush=True)
    check(n_lit > 0, "覆盖面：至少有一条含闪电的候选（否则本关无意义）")
    check(bad_lit == 0, f"含 op21 的候选**全部**精确 +{args.reward:g}（违例 {bad_lit}）")
    check(bad_unlit == 0, f"不含 op21 的候选**全部**一位不动（违例 {bad_unlit}）")

    print("\n[slr] ── 关 C：只改排序，不改候选池 / bandit ──", flush=True)
    for da, db in zip(A["decisions"], B["decisions"]):
        tag = f"r{da['round']}p{da['player']}"
        check(da["pool"] == db["pool"],
              f"{tag} 候选**池集合**不变（{len(da['pool'])} 条，含闪电 {da['n_lit_pool']} 条）")
        check(da["Q"] == db["Q"] and da["Nmap"] == db["Nmap"] and da["N_total"] == db["N_total"],
              f"{tag} bandit 读数 Q/N/N_total 不变")
        sa, sb = dict(da["stats"]), dict(db["stats"])
        sa.pop("s1_light_reward", None)
        sb.pop("s1_light_reward", None)
        check(sa == sb, f"{tag} n_pool/n_dup/attempts/steps/shapes/q_entries 不变 {sa}")
        # 只有排序/入选可以变 —— 报告差异条数（不是失败条件）
        set_a = {_key(b) for b in da["bundles"]}
        set_b = {_key(b) for b in db["bundles"]}
        diff = len(set_a ^ set_b)
        if diff:
            print(f"[slr]    {tag} top-k 入选变化 {diff} 条（预期内：排序变了）", flush=True)
    # top-k 必须是池的子集（结构性自检）
    sub_bad = 0
    for d in B["decisions"]:
        pool = {_key(b) for b in d["pool"]}
        for b in d["bundles"]:
            if _key(b) not in pool:
                sub_bad += 1
    check(sub_bad == 0, "top-k 全部取自池（无凭空新增候选）")

    print("\n[slr] ── 关 D（附加读数）：把「被 top-k 砍掉的闪电候选」救回来需要多大的 λ ──", flush=True)
    # 从 A 臂的池重建 unified 排序：cut = 第 k 名的原始分 ⇒ 被砍的闪电候选"所需 λ ≈ cut − 其原始分"。
    need_all: list[float] = []
    for da in A["decisions"]:
        kk_ = len(da["bundles"])
        if kk_ <= 0 or not da["pool"]:
            continue
        pairs = sorted(zip([_key(b) for b in da["pool"]], da["pool_raw"]),
                       key=lambda x: (-x[1], x[0]))
        if len(pairs) <= kk_:
            continue                                   # 池 ≤ k ⇒ 没砍掉任何候选
        cut = pairs[kk_ - 1][1]
        for key_, raw_ in pairs[kk_:]:
            if _is_lit(list(key_)):
                need_all.append(cut - raw_)
    if need_all:
        need_all.sort()
        print(f"[slr]    被砍的含闪电候选 {len(need_all)} 条；救回所需 λ："
              f"最小 {need_all[0]:.3f} / 中位 {need_all[len(need_all) // 2]:.3f} / "
              f"最大 {need_all[-1]:.3f}（HP）", flush=True)
    else:
        print("[slr]    没有被 top-k 砍掉的含闪电候选（本批快照里闪电不缺座位）", flush=True)

    print(f"\n[slr] ── 第二调用点：_shape_pin_topk（固定 locked 序列 (17,)，0 vs {args.reward:g}）──",
          flush=True)
    sp = B.get("shapepin") or {}
    if not sp:
        print("[slr]    （未跑：--shapepin 0）", flush=True)
    else:
        check(bool(sp.get("bundles_equal")), f"locked seq={sp.get('seq')} 的 bundle 序列不变")
        lit = unlit = bad = 0
        for b, s0, s1 in sp.get("rows", []):
            is_lit = any(int(o[0]) == LIGHTNING for o in b)
            if is_lit:
                lit += 1
                bad += 0 if s1 == s0 + float(args.reward) else 1
            else:
                unlit += 1
                bad += 0 if s1 == s0 else 1
        print(f"[slr]    shape_pin 行：含闪电 {lit}、其余 {unlit}、n_enum={sp.get('n_enum')} "
              f"n_dup={sp.get('n_dup')}", flush=True)
        check(lit > 0, "shape_pin 路径覆盖面：有含闪电候选")
        check(bad == 0, f"shape_pin 路径同样精确 +{args.reward:g}（违例 {bad}）")

    print("", flush=True)
    if fails:
        print(f"[slr] ❌ 三关未全过：{len(fails)} 项 FAIL", flush=True)
        for f in fails:
            print(f"[slr]    - {f}", flush=True)
        return 4
    print("[slr] ✅ 三关全过（A 逐字一致 / B 精确 +λ / C 只改排序）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
