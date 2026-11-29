# -*- coding: utf-8 -*-
"""`AZAI_CAND_RESAMPLE`（decode 随机 shuffle + 不完整类组作废重采样）的**离线冒烟**（2026-11-14）。

被测（`code/my_ai/az_intent/unified_cand.py`）：
  * `_decode_group` —— 用**决策内随机流**（`self._rng`，状态指纹种子化）shuffle `(类, 位置)` 配对；
  * bandit 主循环（`generate` 内嵌的 `_advance_shape`）—— 不完整类组**作废**：不推进位置游标、
    不产出候选、**不记 `N[c]`**，回到 `_pick_group` 重采样；连续作废 8 次 ⇒ 单类束兜底/停。
设计：`docs/unified_cand_design_20261029.md` **§7**；证据：`docs/lightning_cand_missing_probe_20261114.md`。

四关（对应 `docs/plan_cand_resample_20261114.md` §3）：
  A. **不设 env vs 显式 =0**：候选 `bundles/keys/scores` + 池 + bandit 读数 **逐字一致**；
     并且（`--fidelity 1`）与**采集时 dump 里记的候选清单**逐条一致 ⇒ 「现役逐位不变」是对
     *生产记录* 说的，不只是"自己和自己一致"。
  B. **=1**：在「能放闪电 + coins 刚过 90」的局面上，候选清单里**出现含 op21 的候选**
     （改动前该决策是 0 条），且它来自**完整类组**（`kept == n_slots`，没有被静默丢弃的槽）。
  C. 作废类组**没记账**：`N[17] == (含 17 的采样次数) − (含 17 且首槽就作废的采样次数)`，
     且 `N_total == Σ N[c]`；同时报 `resample_n / resample_hit / resample_stop`。
  D. 同局面同 seed 跑**两遍**（两个子进程）：候选 `bundles/keys/scores` 逐字一致 ⇒ shuffle 可复现。

做法：照 `smoke_s1_light_reward.py` 的"子进程隔离 env"模式 —— 4 个子进程分别以
`env 不存在` / `=0` / `=1` / `=1`（重跑一遍）启动，各自走**部署同一条**
`az_bridge_ai.build_engine → UnifiedCandidateGen(...)` 构造路径（env 只在构造时读一次），
把逐决策读数写 JSON；父进程只做比对（不加载模型）。

局面来源：`training_history/collect_v3_full/az_selfplay_seed<N>.replay.json` 重放到
`(round, player)` 的克隆状态（与 `probe_lightning_cand_missing.py --stage probe` 同一套重建）。
默认 4 个点 = 探针 §3.1 表格里那 4 个「能放闪电 + coins 刚过 90」的代表样本。

用法（git-bash；单进程×4，CPU 占用很低）：
```bash
PYTHONIOENCODING=utf-8 D:/anaconda3/envs/pytorch-gpu/python.exe \
    code/test_match/smoke_cand_resample.py
```
退出码 0 = 四关全过；非 0 = 有 FAIL（见输出）。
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
DATA = REPO / "training_history" / "collect_v3_full"
PROBE_ROWS = REPO / "match_results" / "lightning_cand_missing_20261114" / "probe_rows.jsonl"

LIGHTNING = 21          # OperationType.USE_LIGHTNING_STORM（**op 21**）
LIGHTNING_CLS = 17      # 24 类空间里的**闪电通道**（`decoder.CHANNEL_TO_SUPER_WEAPON`）
HOLD = 23
# 探针 §3.1 的 4 个代表样本（`can_light=true` 且 dump 候选里**没有** op21 的决策点）
DEFAULT_POINTS = "9000412:59:0;9000400:159:0;9000400:166:1;9000413:38:1"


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


def _parse_points(spec: str) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for part in str(spec).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        s, r, p = part.split(":")
        out.append((int(s), int(r), int(p)))
    return out


def _replay_states(seed: int, want: set[tuple[int, int]]) -> dict:
    """把 `az_selfplay_seed<seed>.replay.json` 重放到终局，clone 出 `want` 里的 `(round, player)`。

    **与 `probe_lightning_cand_missing._replay_seed` 同一套重建**（探针用它对 dump 做过
    「重跑的 top-k == 采集时的候选，逐条含顺序」的保真校验 100%）。
    """
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from my_ai.az_intent.game_state_facade import GameStateFacade

    p = DATA / f"az_selfplay_seed{int(seed)}.replay.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    by_round = {int(s["round"]): s for s in j["steps"]}
    mx = max(by_round) if by_round else 0
    st = GameStateFacade.initial(seed=int(seed), cold_handle_rule_illegal=True)
    states: dict = {}

    def _ops(lst):
        return [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in lst]

    for r in range(0, mx + 1):
        rec = by_round.get(r)
        if rec is None or st.terminal:
            break
        if (r, 0) in want:
            states[(r, 0)] = st.clone()
        if rec.get("op0"):
            st.apply_operation_list(0, _ops(rec["op0"]))
        if st.terminal:
            break
        if (r, 1) in want:
            states[(r, 1)] = st.clone()
        if rec.get("op1"):
            st.apply_operation_list(1, _ops(rec["op1"]))
        if not st.terminal:
            st.advance_round()
    return states


def _canon(bundle) -> tuple:
    return tuple(sorted((int(o[0]), int(o[1]), int(o[2])) for o in (bundle or ())))


def worker(args) -> int:
    import importlib.util

    import numpy as np
    import torch

    for k, v in _base_env().items():
        os.environ[k] = v
    os.environ["AZAI_TORCH_THREADS"] = "1"
    os.environ["AZAI_CAND_MODE"] = "unified"
    os.environ["AZAI_K"] = "48"
    torch.set_num_threads(1)

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    bridge = _load("az_bridge_ai_crs", REPO / "code" / "test_match" / "az_bridge_ai.py")
    searcher, _model, _feat = bridge.build_engine(0, 0)
    gen = searcher.cand_gen
    k = int(searcher.k)

    # dump header 的可复现字段（`SparseUcbConfig.cand_resample` 从不消费，只抄进 header）
    from my_ai.az_intent import sparse_ucb as _su
    from my_ai.az_intent import unified_cand as _UC
    cfg = _su.config_from_env(horizon=int(searcher.horizon))

    pts = _parse_points(args.points)
    by_seed: dict[int, set] = {}
    for (s, r, p) in pts:
        by_seed.setdefault(int(s), set()).add((int(r), int(p)))
    states: dict = {}
    for s, want in by_seed.items():
        states.update({(s, r, p): st for (r, p), st in _replay_states(s, want).items()})

    # ── 只读埋点：把 `_pick_group` / `_decode_group` / `_account` 包一层（不改语义，只记账）──
    _orig_pick = _UC.UnifiedCandidateGen._pick_group
    _orig_dec = _UC.UnifiedCandidateGen._decode_group
    _orig_acct = _UC.UnifiedCandidateGen._account
    tr: dict = {"n_picks": 0, "picks_with17": 0, "slots17_picked": 0,
                "aborts": 0, "aborts_with17": 0,
                "abort_picks": 0, "abort_picks_with17": 0, "slots17_aborted": 0,
                "acct": 0, "acct_with17": 0, "slots17_acct": 0,
                "fallback": 0, "fallback_with17": 0, "slots17_fallback": 0,
                "abort_shapes": {}, "key_classes": {}}
    cur = {"gid": 0, "picked": [], "from_pick": False}

    def _n17(lst) -> int:
        """`lst` 里**闪电类槽位**的个数（不是"条数"：`(17,17)` 记 2 —— `N[c]` 是按槽位记账的）。"""
        return sum(1 for c in lst if int(c) == LIGHTNING_CLS)

    def _pick(self, rng, account=True):
        shape, picked = _orig_pick(self, rng, account=account)
        tr["n_picks"] += 1
        cur["gid"] = tr["n_picks"]
        cur["picked"] = [int(c) for c in picked]
        cur["from_pick"] = True
        _s17 = _n17(cur["picked"])
        tr["slots17_picked"] += _s17
        if _s17:
            tr["picks_with17"] += 1
        return shape, picked

    def _dec(self, group, positions):
        ops, classes = _orig_dec(self, group, positions)
        d = dict(getattr(self, "_last_drop", None) or {})
        key = _canon(ops)
        tr["key_classes"].setdefault(str(key), []).append({
            "group": [int(c) for c in group], "classes": [int(c) for c in classes],
            "n_slots": int(d.get("n_slots", 0)), "kept": int(d.get("kept", 0)),
            "none": int(d.get("none", 0)), "dup": int(d.get("dup", 0)),
            "illegal": int(d.get("illegal", 0)),
            "incomplete": bool(d.get("incomplete")),
        })
        if d.get("incomplete"):
            # ⚠️ 作废只发生在**一次尝试的第一次 decode**（作废后立刻 return）⇒ 用
            #    `from_pick` 就能把"作废的尝试"和它的 `picked` 对上账。
            tr["aborts"] += 1
            if LIGHTNING_CLS in [int(c) for c in group]:
                tr["aborts_with17"] += 1
            sh = tuple(int(c) for c in group)
            tr["abort_shapes"][str(list(sh))] = tr["abort_shapes"].get(str(list(sh)), 0) + 1
            if cur["from_pick"]:
                tr["abort_picks"] += 1
                _s17 = _n17(cur["picked"])
                tr["slots17_aborted"] += _s17
                if _s17:
                    tr["abort_picks_with17"] += 1
                cur["from_pick"] = False
        return ops, classes

    def _acct(self, picked):
        """`_account` 包装：**每次调用 = 一次被接受的尝试**（主路径与单类兜底都走它）。"""
        tr["acct"] += 1
        _s17 = _n17(picked)
        tr["acct_with17"] += 1 if _s17 else 0
        tr["slots17_acct"] += _s17
        if not cur["from_pick"]:                 # 没有对应 `_pick_group` ⇒ = 单类兜底
            tr["fallback"] += 1
            tr["slots17_fallback"] += _s17
            tr["fallback_with17"] += 1 if _s17 else 0
        cur["from_pick"] = False
        return _orig_acct(self, picked)

    decs: list = []
    for (s, r, p) in pts:
        st = states.get((s, r, p))
        if st is None:
            print(f"!! 重建不到状态 seed={s} round={r} player={p}", file=sys.stderr)
            return 2
        tr.update({"n_picks": 0, "picks_with17": 0, "slots17_picked": 0,
                   "aborts": 0, "aborts_with17": 0,
                   "abort_picks": 0, "abort_picks_with17": 0, "slots17_aborted": 0,
                   "acct": 0, "acct_with17": 0, "slots17_acct": 0,
                   "fallback": 0, "fallback_with17": 0, "slots17_fallback": 0,
                   "abort_shapes": {}, "key_classes": {}})
        cur.update({"gid": 0, "picked": [], "from_pick": False})
        _UC.UnifiedCandidateGen._pick_group = _pick
        _UC.UnifiedCandidateGen._decode_group = _dec
        _UC.UnifiedCandidateGen._account = _acct
        try:
            net_out = searcher.net_fn(st, int(p))
            res = gen.generate(st, int(p), net_out, k=k)
        finally:
            _UC.UnifiedCandidateGen._pick_group = _orig_pick
            _UC.UnifiedCandidateGen._decode_group = _orig_dec
            _UC.UnifiedCandidateGen._account = _orig_acct
        stt = dict(getattr(gen, "last_stats", {}) or {})
        bundles = [[[int(t), int(a0), int(a1)] for (t, a0, a1) in (b or ())]
                   for b in stt.get("bundles", [])]
        keys = [[list(x) for x in kk] for kk in stt.get("keys", [])]
        scores = [float(x) for x in stt.get("scores", [])]
        pool = sorted([[list(x) for x in ck], [float(v) for v in vals]]
                      for ck, vals in gen.cache.items())
        # 含 op21 的候选 → 它是从哪个类组解出来的？那份记录**完整**吗？
        lit_info = []
        for b in bundles:
            if not any(int(o[0]) == LIGHTNING for o in b):
                continue
            recs = tr["key_classes"].get(str(_canon(b)), [])
            lit_info.append({
                "bundle": b,
                "op_types": [int(o[0]) for o in b],
                "records": recs,
                # 完整性判据 = **生成器自己的判据**（`_last_drop["incomplete"]`）：
                # 只要有一次 decode 是"没有真丢槽"的，这条候选就是靠那次 decode 进池的。
                # ⚠️ 不能写成 `kept == n_slots`：`(17,17,17)` 这种"重复类"束靠**有意去重**只剩 1 个 op
                #   （`dup=2`），它是完整的（这是 `_last_drop["dup"]` 与 `incomplete` 分开的理由）。
                "has_complete_record": any(not x["incomplete"] for x in recs),
            })
        nmap = {str(int(c)): int(v) for c, v in (stt.get("Nmap") or {}).items()}
        decs.append({
            "seed": int(s), "round": int(r), "player": int(p),
            "coins": int(st.coins[int(p)]),
            "cd_light": int(st.weapon_cooldowns[int(p)][1]),
            "n_towers": int(len(st.towers_of(int(p)))),
            "legal_has_17": bool(LIGHTNING_CLS in gen.legal),
            "keys": keys, "scores": scores, "bundles": bundles,
            "pool": pool,
            "Q": {str(int(c)): float(v) for c, v in (stt.get("Q") or {}).items()},
            "Nmap": nmap, "N_total": int(stt.get("N_total", 0)),
            "stats": {kk: stt.get(kk) for kk in
                      ("n_pool", "n_cand", "n_dup", "attempts", "steps", "shapes",
                       "dead_shapes", "q_entries", "has_hold", "n_upg", "p1_ms",
                       "resample", "resample_limit", "resample_n", "resample_hit",
                       "resample_stop", "resample_dup_slots")},
            "lit": {"n_cand_with21": len(lit_info), "rows": lit_info},
            "trace": {"n_picks": int(tr["n_picks"]),
                      "picks_with17": int(tr["picks_with17"]),
                      "slots17_picked": int(tr["slots17_picked"]),
                      "aborts": int(tr["aborts"]),
                      "aborts_with17": int(tr["aborts_with17"]),
                      "abort_picks": int(tr["abort_picks"]),
                      "abort_picks_with17": int(tr["abort_picks_with17"]),
                      "slots17_aborted": int(tr["slots17_aborted"]),
                      "acct": int(tr["acct"]), "acct_with17": int(tr["acct_with17"]),
                      "slots17_acct": int(tr["slots17_acct"]),
                      "fallback": int(tr["fallback"]),
                      "fallback_with17": int(tr["fallback_with17"]),
                      "slots17_fallback": int(tr["slots17_fallback"]),
                      "N17": int(nmap.get(str(LIGHTNING_CLS), 0)),
                      "sum_N": int(sum(nmap.values())),
                      "abort_shapes": tr["abort_shapes"]},
        })

    payload = {
        "env_resample": os.environ.get("AZAI_CAND_RESAMPLE", "<unset>"),
        "gen_resample": int(bool(gen.resample)),
        "gen_resample_limit": int(gen.resample_limit),
        "cfg_header_resample": int(cfg.cand_resample),
        "points": [list(x) for x in pts],
        "decisions": decs,
    }
    out = Path(args.json)
    out = out if out.is_absolute() else REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[crs] worker env_resample={payload['env_resample']} gen={payload['gen_resample']} "
          f"header={payload['cfg_header_resample']} 决策={len(decs)} -> {out}", flush=True)
    return 0


# ─── parent：四关比对 ────────────────────────────────────────────────────────
def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _is_lit(bundle) -> bool:
    return any(int(o[0]) == LIGHTNING for o in (bundle or ()))


def _load_probe_dump_bundles() -> dict:
    """`probe_rows.jsonl` 里记的**采集当时**的候选清单（`b`），按 (seed, round, player) 索引。

    这是"现役逐位不变"最强的对照对象：不是"自己和自己一致"，而是**生产记录**。
    """
    out: dict = {}
    if not PROBE_ROWS.is_file():
        return out
    with open(PROBE_ROWS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:                                   # noqa: BLE001
                continue
            if "seed" in r and r.get("b") is not None and r.get("seed") is not None:
                out[(int(r["seed"]), int(r["round"]), int(r["player"]))] = \
                    [[[int(x) for x in op] for op in (b or ())] for b in r["b"]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=DEFAULT_POINTS,
                    help="分号分隔的 seed:round:player 列表")
    ap.add_argument("--json", default="", help="（worker 模式）落盘路径")
    ap.add_argument("--out-dir", default="_tmp_cand_resample_smoke")
    ap.add_argument("--fidelity", type=int, default=1,
                    help="关 A 附加：与 dump 里采集当时的候选清单逐条比对")
    args = ap.parse_args()
    if args.json:                       # worker 模式
        return worker(args)

    outdir = REPO / args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    base = [py, str(Path(__file__).resolve()), "--points", args.points]
    cases = [("A_unset", None), ("A0_zero", "0"), ("B1_on", "1"), ("B2_on", "1")]
    outs: dict[str, Path] = {}
    for name, val in cases:
        js = outdir / f"{name}.json"
        env = dict(os.environ)
        env.pop("AZAI_CAND_RESAMPLE", None)
        env.pop("AZAI_CAND_RESAMPLE_LIMIT", None)
        if val is not None:
            env["AZAI_CAND_RESAMPLE"] = val
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = base + ["--json", str(js.relative_to(REPO).as_posix())]
        print(f"[crs] 起子进程 {name}（AZAI_CAND_RESAMPLE={val if val is not None else '<unset>'}）...",
              flush=True)
        rc = subprocess.call(cmd, cwd=str(REPO), env=env)
        if rc != 0:
            print(f"[crs] !! 子进程 {name} 退出码 {rc}", flush=True)
            return rc
        outs[name] = js

    A, A0, B1, B2 = (_load_json(outs[n]) for n in ("A_unset", "A0_zero", "B1_on", "B2_on"))
    fails: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("[crs]    " + ("PASS " if ok else "FAIL ") + msg), flush=True)
        if not ok:
            fails.append(msg)

    def tag(d) -> str:
        return f"s{d['seed']}r{d['round']}p{d['player']}(coins={d['coins']},cd={d['cd_light']})"

    print("\n[crs] ── 关 0：env 接线（生成器 / dump header）──", flush=True)
    for nm, d in (("A_unset", A), ("A0_zero", A0), ("B1_on", B1), ("B2_on", B2)):
        print(f"[crs]    {nm}: env={d['env_resample']} gen={d['gen_resample']} "
              f"limit={d['gen_resample_limit']} header={d['cfg_header_resample']}", flush=True)
    check(A["gen_resample"] == 0 and A["cfg_header_resample"] == 0,
          "不设 env ⇒ 生成器 resample=0、header=0")
    check(A0["gen_resample"] == 0 and A0["cfg_header_resample"] == 0,
          "显式 =0 ⇒ 生成器 resample=0、header=0")
    check(B1["gen_resample"] == 1 and B1["cfg_header_resample"] == 1,
          "=1 ⇒ 生成器 resample=1、header=1（env → 构造 → dump header 一路通）")
    check(B1["gen_resample_limit"] == 8, f"resample_limit 默认 = {B1['gen_resample_limit']}（期望 8）")

    print("\n[crs] ── 关 A：不设 env vs 显式 =0 ⇒ 逐字一致（现役逐位不变）──", flush=True)
    check(len(A["decisions"]) == len(A0["decisions"]), f"决策数一致（{len(A['decisions'])}）")
    for da, d0 in zip(A["decisions"], A0["decisions"]):
        check(da["bundles"] == d0["bundles"] and da["keys"] == d0["keys"]
              and da["scores"] == d0["scores"] and da["pool"] == d0["pool"],
              f"{tag(da)} bundles/keys/scores/pool 逐字一致（候选 {len(da['bundles'])} 条，"
              f"池 {len(da['pool'])}）")
        check(da["Q"] == d0["Q"] and da["Nmap"] == d0["Nmap"] and da["N_total"] == d0["N_total"],
              f"{tag(da)} bandit 读数 Q/N/N_total 逐字一致")
        sa = {kk: v for kk, v in da["stats"].items() if not kk.startswith("p1_ms")}
        s0 = {kk: v for kk, v in d0["stats"].items() if not kk.startswith("p1_ms")}
        check(sa == s0, f"{tag(da)} stats 逐字一致 {sa}")
    # 基线：这些决策点改动前**候选里没有 op21**（探针 §3.1 的目标样本）
    for d in A["decisions"]:
        check(d["lit"]["n_cand_with21"] == 0,
              f"{tag(d)} 基线（resample 关）候选里 op21 = {d['lit']['n_cand_with21']} 条（期望 0）")

    if args.fidelity:
        dump = _load_probe_dump_bundles()
        n_cmp = 0
        for d in A["decisions"]:
            key = (d["seed"], d["round"], d["player"])
            want = dump.get(key)
            if want is None:
                print(f"[crs]    {tag(d)} 探针记录里没有这个点 ⇒ 跳过对照", flush=True)
                continue
            n_cmp += 1
            check(d["bundles"] == want,
                  f"{tag(d)} 候选清单与**采集时 dump 记录**逐条（含顺序）一致"
                  f"（{len(d['bundles'])} 条）")
        check(n_cmp > 0, f"保真对照至少比了 1 个点（实际 {n_cmp} 个）")

    print("\n[crs] ── 关 B：=1 ⇒ 候选里出现含 op21 的候选，且来自完整类组 ──", flush=True)
    n_lit_total = 0
    for d0, db in zip(A["decisions"], B1["decisions"]):
        n_lit = db["lit"]["n_cand_with21"]
        n_lit_total += n_lit
        print(f"[crs]    {tag(db)} 候选 {len(db['bundles'])} 条（关 {len(d0['bundles'])}），"
              f"含 op21 {n_lit} 条（关 {d0['lit']['n_cand_with21']} 条）；"
              f"作废 {db['stats']['resample_n']}/命中 {db['stats']['resample_hit']}"
              f"/停 {db['stats']['resample_stop']}，池 {db['stats']['n_pool']}"
              f"（关 {d0['stats']['n_pool']}）", flush=True)
        for row in db["lit"]["rows"]:
            tc = {int(x) for x in row["op_types"]}
            kind = ("单闪电" if tc == {LIGHTNING}
                    else ("拆塔→闪电" if tc == {16, LIGHTNING} else "其它含闪电组合"))
            print(f"[crs]      · op_types={row['op_types']}（{kind}）bundle={row['bundle']} "
                  f"完整类组={row['has_complete_record']} 记录={row['records'][:2]}", flush=True)
        check(n_lit > 0, f"{tag(db)} 候选里**出现**含 op21 的候选（{n_lit} 条 > 0）")
        check(all(r["has_complete_record"] for r in db["lit"]["rows"]),
              f"{tag(db)} 每条含 op21 的候选都来自**完整**类组（decode 没有真丢槽）")
    check(n_lit_total > 0, f"覆盖面：4 个决策点合计含 op21 候选 {n_lit_total} 条（>0）")

    print("\n[crs] ── 关 C：作废类组没记 N[c]（N[17] 只统计「完整接受」的采样）──", flush=True)
    cov = 0
    for db in B1["decisions"]:
        t = db["trace"]
        cov += t["aborts"]
        # 记账事件 = `_account(picked)`（主路径与单类兜底都走它）⇒ 按**槽位**对账（`(17,17)` 记 2 次）：
        #   期望 slots17_acct = 主路径含 17 的槽位 − 其中首槽就作废的 + 兜底里选中 17 的槽位
        expect = t["slots17_picked"] - t["slots17_aborted"] + t["slots17_fallback"]
        print(f"[crs]    {tag(db)} 采样 {t['n_picks']} 次（含 17 的 {t['picks_with17']} 次 / "
              f"{t['slots17_picked']} 槽），作废 decode {t['aborts']} 次（含 17 的 "
              f"{t['aborts_with17']} 次 ⇒ 作废的采样 {t['abort_picks']} 个、含 17 的 "
              f"{t['abort_picks_with17']} 个 / {t['slots17_aborted']} 槽）；"
              f"兜底 {t['fallback']} 次（含 17 的 {t['fallback_with17']} 次 / "
              f"{t['slots17_fallback']} 槽）", flush=True)
        print(f"[crs]      记账 {t['acct']} 次（含 17 的槽位 {t['slots17_acct']}）；"
              f"N[17]={t['N17']} 期望 {t['slots17_picked']}-{t['slots17_aborted']}"
              f"+{t['slots17_fallback']}={expect}；N_total={db['N_total']} ΣN={t['sum_N']}；"
              f"作废/命中/停={db['stats']['resample_n']}/{db['stats']['resample_hit']}"
              f"/{db['stats']['resample_stop']}", flush=True)
        check(t["slots17_acct"] == expect,
              f"{tag(db)} 记账槽位 == 非作废采样 + 兜底（作废的采样**没有**记账）")
        check(t["N17"] == t["slots17_acct"],
              f"{tag(db)} N[17] == 记账槽位（N 只统计「完整接受」的采样）")
        check(db["N_total"] == t["sum_N"],
              f"{tag(db)} N_total == Σ_c N[c]（{db['N_total']}）")
        check(t["aborts"] == db["stats"]["resample_n"],
              f"{tag(db)} 埋点作废次数 == stats.resample_n（{t['aborts']}）")
        check(t["abort_picks_with17"] == 0 or t["N17"] < t["picks_with17"],
              f"{tag(db)} 有作废的含 17 采样 ⇒ N[17]({t['N17']}) 严格小于原始采样数"
              f"({t['picks_with17']})")
    check(cov > 0, f"覆盖面：至少发生 1 次作废（合计 {cov} 次）⇒ 关 C 有牙齿")
    for db in B1["decisions"]:
        print(f"[crs]    {tag(db)} 作废最多的形状 {sorted(db['trace']['abort_shapes'].items(), key=lambda kv: -kv[1])[:5]}",
              flush=True)

    print("\n[crs] ── 关 D：同局面同 seed 跑两遍 ⇒ 候选逐字一致（shuffle 可复现）──", flush=True)
    check(len(B1["decisions"]) == len(B2["decisions"]), "两次 =1 的决策数一致")
    for d1, d2 in zip(B1["decisions"], B2["decisions"]):
        check(d1["bundles"] == d2["bundles"] and d1["keys"] == d2["keys"]
              and d1["scores"] == d2["scores"] and d1["pool"] == d2["pool"]
              and d1["Nmap"] == d2["Nmap"],
              f"{tag(d1)} 两遍的候选/池/bandit 逐字一致（{len(d1['bundles'])} 条）")

    print("", flush=True)
    if fails:
        print(f"[crs] ❌ 未全过：{len(fails)} 项 FAIL", flush=True)
        for f in fails:
            print(f"[crs]    - {f}", flush=True)
        return 4
    print("[crs] ✅ 四关全过（A 现役逐位不变 / B 出现完整闪电候选 / C 作废不记账 / D shuffle 可复现）",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
