# -*- coding: utf-8 -*-
"""**离线探针**：阶段 1 给闪电（类 17）高先验，能不能把「闪电被选中」顶上去（2026-11-14）。

计划 / 口径：`docs/plan_light_prior_probe_20261114.md`
结论：`docs/light_prior_probe_20261114.md`

## 问的问题
A/B（`match_results/cand_resample_vs_incumbent_ab_20261114`）里 decode 修复
（`AZAI_CAND_RESAMPLE=1`）只把「③ 能放闪电的决策点里候选清单含 op21」从 74.4% 提到 86.8%，
「④ 选中」和「⑤ 进 top-k 后选中」≈65% 基本没动 ⇒ 阶段 2 是瓶颈。
本探针打开一个新旋钮 `AZAI_CAND_LIGHT_PRIOR`（`UnifiedCandidateGen.light_prior`，默认 0 = 关），
在**同一批「能放闪电」的真实决策点**上重跑完整两阶段搜索，量 ③/④/⑤ 随
`light_prior ∈ {0, 0.5, 1.0, 2.0}`（HP 量纲，闪电 idle rollout 分约 +0.3）怎么变。

## 四个 stage
1. `--stage scan`：流式扫 `res/dump_a` + `res/dump_b`（~800 MB，只读、单进程），
   每个 `kind=decision` 行记 `(decision, round, player, root_state 指纹, can_light)`；
   `can_light=true` 的行额外 `json.loads` 整行拿 `cands[].bundle` 与 `chosen_index`
   （= 采集当时的 ③/④，作对照）。→ `scan.json`
2. `--stage index`：从 `res/seed*_p*.log` 的 `--trace-ops` 行（`原文=... -> [Operation(...)]`）
   重放整局 ⇒ 逐决策指纹；把每个 dump 文件的决策序列**整段匹配**到唯一的 `(seed, side)`
   ⇒ `index.json`。同时抄出该局 AI0/AI1 的 env dict（部署口径的**唯一真源**）。
3. `--stage probe`：对每个目标决策点，用 `az_bridge_ai.build_engine()`（= 同一条构造路径）
   在两阶段搜索上跑四档先验，记 `cands` / `chosen` / `N[17]` / 池里含 op21 条数 / 耗时。
   → `probe_rows.jsonl`
4. `--stage report`：四档 ③/④/⑤ 表 + 配对 McNemar + 一句结论 → 打印（写 md 由人来做）。

## 为什么口径是"部署同款"
* 搜索器 = `az_bridge_ai.build_engine(seed, player)`，**先把日志里 `[bridge] AIx spec: ... env={...}`
  的 dict 原样写进 `os.environ`** ⇒ `AZAI_CAND_MODE=unified / K=48 / FLAT_SPARSE_UCB=1 /
  SPARSE_UCB_PERDECISION=1 / FLAT_SEED=53 / CAND_RESAMPLE=1 ...` 全部与采集时逐项相同；
* 阶段 2 的树种子 = `f(rollout_seed, _decision_idx)` ⇒ 每次搜索前把
  `searcher._decision_idx = int(dump.decision) - 1`（`search()` 内部 +1）⇒ 同一条随机流；
* 阶段 1 的类采样随机流由**状态指纹**种子化（`_seed_of`）⇒ 同局面同结果，不依赖调用顺序；
* 基线档（prior=0）对 **dump_a** 的点做**保真校验**：`cands` 与 dump 记录的候选逐条（含顺序）一致。

## 用法
```
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
$PY -u code/test_match/probe_light_prior.py --stage scan
$PY -u code/test_match/probe_light_prior.py --stage index
$PY -u code/test_match/probe_light_prior.py --stage probe --limit 5   # 先小样本验证 + 估时
$PY -u code/test_match/probe_light_prior.py --stage probe
$PY -u code/test_match/probe_light_prior.py --stage report
```
⚠️ **单进程**（采集还在跑，别抢 CPU）：本脚本不 fork 任何子进程，torch 线程固定 1。
"""
from __future__ import annotations

# ⚠️ 线程数必须在 import numpy/torch 之前定好
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [REPO / "code", REPO / "code" / "test_match", REPO / "code" / "cpp_engine",
           REPO / "Ant-Game", REPO / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

AB = REPO / "match_results" / "cand_resample_vs_incumbent_ab_20261114" / "res"
OUT = REPO / "match_results" / "light_prior_probe_20261114"
SCAN_PATH = OUT / "scan.json"
INDEX_PATH = OUT / "index.json"
ROWS_PATH = OUT / "probe_rows.jsonl"

PRIORS = (0.0, 0.5, 1.0, 2.0)
LIGHT_OP = 21          # OperationType.USE_LIGHTNING_STORM
LIGHT_CLS = 17         # 24 类空间里的闪电通道
CAND_K = 48            # 部署 AZAI_K

# decision 行的头（够拿 decision/round/player；整行可能上 MB、含树）
_DEC_RE = re.compile(rb'^\{"kind": "decision", "v": (\d+), "decision": (\d+), '
                     rb'"round": (-?\d+), "player": (-?\d+)')
_RS_RE = re.compile(rb'"root_state": (\{.*?\}), "cands":')
# `--trace-ops` 的操作行（`match_via_sdk.py:776` 的格式）
_OPLINE = re.compile(r"\[round (\d+)\] p([01])\(([^)]*)\) 原文='(.*?)' -> \[(.*?)\]", re.S)
_OP = re.compile(r"OperationType\.(\w+): (\d+)>, arg0=(-?\d+), arg1=(-?\d+)")
_LOGENV = re.compile(r"^\[bridge\] AI([01]) spec: .*?env=(\{.*\})\s*$", re.M)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# ───────────────────────────────────────────────────────────────────────────
# stage 1: 扫 dump ⇒ 目标决策点（can_light=true）
# ───────────────────────────────────────────────────────────────────────────
def _fp_from_rs(rs: dict) -> tuple:
    """`root_state` → 与 replay 侧同构的指纹（顺序必须严格一致）。"""
    return (int(rs.get("round_index", -1)),
            int(rs["coins"][0]), int(rs["coins"][1]),
            int(rs["cd_light"][0]), int(rs["cd_light"][1]),
            int(rs["n_towers"][0]), int(rs["n_towers"][1]),
            int(rs["n_ants"][0]), int(rs["n_ants"][1]),
            int(rs["base_hp"][0]), int(rs["base_hp"][1]))


def _is_light(bundle) -> bool:
    return bool(bundle) and any(int(o[0]) == LIGHT_OP for o in bundle)


def stage_scan() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    t0 = time.time()
    dirs = [("a", AB / "dump_a"), ("b", AB / "dump_b")]
    for arm, d in dirs:
        for f in sorted(d.glob("*.jsonl")):
            decs: list = []
            targets: list = []
            bad = 0
            with open(f, "rb") as fh:
                for line in fh:
                    if not line.startswith(b'{"kind": "decision"'):
                        continue
                    md = _DEC_RE.match(line[:4000])
                    mr = _RS_RE.search(line[:4000])
                    if md is None or mr is None:
                        bad += 1
                        continue
                    try:
                        rs = json.loads(mr.group(1).decode("utf-8"))
                    except Exception:                                  # noqa: BLE001
                        bad += 1
                        continue
                    d_ = int(md.group(2))
                    r_ = int(md.group(3))
                    p_ = int(md.group(4))
                    cl = bool(rs.get("can_light"))
                    decs.append([d_, r_, p_, list(_fp_from_rs(rs)), int(cl)])
                    if not cl:
                        continue
                    # 只有 can_light 的行才付整行 json 的代价（~81 行）
                    try:
                        obj = json.loads(line.decode("utf-8", "replace"))
                    except Exception:                                  # noqa: BLE001
                        bad += 1
                        continue
                    cands = obj.get("cands") or []
                    ci = obj.get("chosen_index")
                    bs = [[[int(x) for x in (op or ())] for op in (c.get("bundle") or ())]
                          for c in cands]
                    targets.append({
                        "f": f.name, "arm": arm, "decision": d_, "round": r_, "player": p_,
                        "rs": list(_fp_from_rs(rs)),
                        "ncand": len(bs),
                        "dump_has_light": bool(any(_is_light(b) for b in bs)),
                        "dump_n_light": int(sum(1 for b in bs if _is_light(b))),
                        "dump_chosen_index": (int(ci) if ci is not None else None),
                        "dump_chosen_light": bool(
                            ci is not None and 0 <= int(ci) < len(bs) and _is_light(bs[int(ci)])),
                        "dump_bundles": bs,
                    })
            files[f"{arm}/{f.name}"] = {"arm": arm, "n_dec": len(decs), "bad": bad,
                                        "decs": decs, "targets": targets}
            print(f"[scan] {arm}/{f.name}: 决策 {len(decs)}  can_light {len(targets)}  "
                  f"坏行 {bad}", flush=True)
    payload = {"files": files, "n_files": len(files),
               "priors": list(PRIORS), "k": CAND_K,
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    SCAN_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    n_t = sum(len(v["targets"]) for v in files.values())
    print(f"[scan] 完成：{len(files)} 个 dump 文件，can_light 目标 {n_t} 个，"
          f"{time.time() - t0:.0f}s → {SCAN_PATH}", flush=True)


def _load_scan() -> dict:
    return json.loads(SCAN_PATH.read_text(encoding="utf-8"))


# ───────────────────────────────────────────────────────────────────────────
# stage 2: 对局日志 → replay 指纹 → dump 文件配 (seed, side)
# ───────────────────────────────────────────────────────────────────────────
def _op(t, a0, a1):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(t)), int(a0), int(a1))


def _initial(seed: int):
    from my_ai.az_intent.game_state_facade import GameStateFacade
    # ⚠️ `cold_handle_rule_illegal=True` = **AI 影子环境**的构造口径（`az_bridge_ai.py:1534`）
    #    ⇒ dump 的 `root_state` 就是从这份状态抄出来的，必须一致才能对上指纹。
    return GameStateFacade.initial(seed=int(seed), cold_handle_rule_illegal=True)


def _fp(st, player: int) -> tuple:
    return (int(getattr(st, "round_index", -1)),
            int(st.coins[0]), int(st.coins[1]),
            int(st.weapon_cooldowns[0][1]), int(st.weapon_cooldowns[1][1]),
            int(len(st.towers_of(0))), int(len(st.towers_of(1))),
            int(len(st.ants_of(0))), int(len(st.ants_of(1))),
            int(st.bases[0].hp), int(st.bases[1].hp))


def _parse_log(p: Path) -> dict:
    """`--trace-ops` 日志 → {round: {player: ops}} + 两方 env dict。"""
    txt = p.read_text(encoding="utf-8", errors="replace")
    envs: dict = {}
    for m in _LOGENV.finditer(txt):
        try:
            envs[int(m.group(1))] = ast.literal_eval(m.group(2))
        except Exception as exc:                                       # noqa: BLE001
            print(f"[index] ⚠️ {p.name} AI{m.group(1)} env 解析失败: {exc}", flush=True)
    ops: dict = {}
    for m in _OPLINE.finditer(txt):
        rnd, pl = int(m.group(1)), int(m.group(2))
        ops.setdefault(rnd, {})[pl] = [(int(o.group(2)), int(o.group(3)), int(o.group(4)))
                                       for o in _OP.finditer(m.group(5))]
    return {"ops": ops, "envs": envs, "n_trace": sum(len(v) for v in ops.values())}


def _replay(seed: int, ops: dict, want: set | None = None) -> dict:
    """重放到终局，返回 `{(round, player): 指纹}`；`want` 非空时只 clone 这些点。"""
    mx = max(ops) if ops else -1
    st = _initial(seed)
    fps: dict = {}
    states: dict = {}
    for r in range(0, mx + 1):
        if st.terminal:
            break
        rec = ops.get(r, {})
        fps[(r, 0)] = _fp(st, 0)
        if want is not None and (r, 0) in want:
            states[(r, 0)] = st.clone()
        o0 = rec.get(0) or []
        if o0:
            st.apply_operation_list(0, [_op(*x) for x in o0])
        if st.terminal:
            break
        fps[(r, 1)] = _fp(st, 1)
        if want is not None and (r, 1) in want:
            states[(r, 1)] = st.clone()
        o1 = rec.get(1) or []
        if o1:
            st.apply_operation_list(1, [_op(*x) for x in o1])
        if not st.terminal:
            st.advance_round()
    return {"fps": fps, "states": states}


def _replay_targets(seed: int, ops: dict, want: set) -> dict:
    """给 probe 用：只留 `want` 里的 `(round, player)` 状态（省内存）。"""
    return _replay(seed, ops, want=want)["states"]


def _game_logs() -> list[dict]:
    """所有**非空**的 `seed*_p*.log`（每局一份）。"""
    out = []
    for p in sorted(AB.glob("seed*_p*.log")):
        m = re.match(r"seed(\d+)_p(\d+)\.log$", p.name)
        if not m:
            continue
        if p.stat().st_size <= 0:
            print(f"[index] 跳过空日志 {p.name}", flush=True)
            continue
        seed, side0 = int(m.group(1)), int(m.group(2))
        out.append({"path": p, "seed": seed, "side0": side0})
    return out


def stage_index() -> None:
    logs = _game_logs()
    print(f"[index] 对局日志 {len(logs)} 份（非空）", flush=True)
    scan = _load_scan()
    games: dict = {}
    t0 = time.time()
    for g in logs:
        pr = _parse_log(g["path"])
        envs = pr["envs"]
        if 0 not in envs or 1 not in envs:
            print(f"[index] ⚠️ {g['path'].name} 缺 env ⇒ 跳过", flush=True)
            continue
        # 哪一方是 A 臂（`AZAI_CAND_RESAMPLE=1`）？dump_a / dump_b 就是按它分的。
        arm_player: dict = {}
        for pl in (0, 1):
            arm = "a" if str(envs[pl].get("AZAI_CAND_RESAMPLE", "0")).strip() == "1" else "b"
            arm_player[arm] = pl
        rep = _replay(g["seed"], pr["ops"])
        key = f"{g['seed']}_p{g['side0']}"
        games[key] = {"seed": g["seed"], "side0": g["side0"], "log": g["path"].name,
                      "n_rounds": (max(pr["ops"]) + 1) if pr["ops"] else 0,
                      "n_trace": pr["n_trace"],
                      "arm_player": {k: int(v) for k, v in arm_player.items()},
                      "fps": {f"{r},{p}": list(fp) for (r, p), fp in rep["fps"].items()},
                      "env_a": envs[arm_player["a"]],
                      "env_b": envs[arm_player["b"]]}
        print(f"[index] replay {key}: 回合 {games[key]['n_rounds']} 决策点 {len(rep['fps'])} "
              f"A=p{arm_player['a']} trace {pr['n_trace']}", flush=True)
    print(f"[index] replay 完成 {len(games)} 局，{time.time() - t0:.0f}s", flush=True)

    # 把每个 dump 文件整段匹配到 (seed, side)
    file_map: dict = {}
    for fname, fv in scan["files"].items():
        arm = fv["arm"]
        recs = fv["decs"]
        if not recs:
            file_map[fname] = {"err": "no_decision"}
            continue
        best = []
        for key, gv in games.items():
            pl = gv["arm_player"].get(arm)
            if pl is None:
                continue
            n_ok = 0
            for (_d, r, p, fp, _cl) in recs:
                if int(p) != int(pl):
                    break
                got = gv["fps"].get(f"{r},{p}")
                if got != list(fp):
                    break
                n_ok += 1
            if n_ok == len(recs):
                best.append((key, pl, n_ok))
        if len(best) == 1:
            key, pl, n_ok = best[0]
            file_map[fname] = {"game": key, "seed": games[key]["seed"], "player": int(pl),
                               "arm": arm, "n_match": int(n_ok), "n_rec": len(recs)}
            print(f"[index] {fname} → {key} player={pl}（{n_ok} 条决策全中）", flush=True)
        else:
            file_map[fname] = {"err": ("ambiguous" if best else "unmatched"),
                               "cands": [[k, int(p), int(n)] for (k, p, n) in best[:4]],
                               "arm": arm, "n_rec": len(recs)}
            print(f"[index] ⚠️ {fname} ({arm}) 匹配 {len(best)} 个: "
                  f"{file_map[fname].get('cands')}", flush=True)

    n_ok = sum(1 for v in file_map.values() if "seed" in v)
    print(f"[index] 文件映射唯一成功 {n_ok}/{len(file_map)}", flush=True)
    INDEX_PATH.write_text(json.dumps(
        {"games": games, "files": file_map,
         "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False), encoding="utf-8")
    print(f"[index] → {INDEX_PATH}", flush=True)


def _load_index() -> dict:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


# ───────────────────────────────────────────────────────────────────────────
# stage 3: 四档先验 × 完整两阶段搜索
# ───────────────────────────────────────────────────────────────────────────
_SEARCHER: dict = {}


def _searcher() -> dict:
    """按 A 臂（resample=1）的**日志 env** 建部署同款搜索器（一次，四档共用）。"""
    if _SEARCHER.get("m") is not None:
        return _SEARCHER
    import importlib.util

    import torch

    idx = _load_index()
    # 取第一份 A 臂 env 当基座（同一批 A/B 里 A 臂 env 逐局相同，只差 dump 路径）
    envs = [g["env_a"] for g in idx["games"].values() if g.get("env_a")]
    if not envs:
        raise SystemExit("[probe] index.json 里没有 A 臂 env")
    base = dict(envs[0])
    # 逐局比对，确认真的相同（不同的话必须逐局建搜索器，代价/口径都变了）
    for g in idx["games"].values():
        e = g.get("env_a") or {}
        for k in sorted(set(base) | set(e)):
            if k in ("AZAI_SPARSE_UCB_DUMP_PATH", "AZAI_CAND_VERBOSE"):
                continue
            if str(base.get(k)) != str(e.get(k)):
                print(f"[probe] ⚠️ A 臂 env 不一致: {k} {base.get(k)!r} vs {e.get(k)!r}",
                      flush=True)
    for k, v in base.items():
        os.environ[k] = str(v)
    # 探针口径：只关掉「写 dump」与「逐决策刷屏」（两者都**不影响决策**）
    os.environ["AZAI_SPARSE_UCB_DUMP"] = "0"
    os.environ.pop("AZAI_SPARSE_UCB_DUMP_PATH", None)
    os.environ["AZAI_CAND_VERBOSE"] = "0"
    os.environ["AZAI_TRACE"] = "0"
    os.environ["AZAI_TORCH_THREADS"] = "1"
    os.environ["AZAI_CAND_LIGHT_PRIOR"] = "0.0"
    torch.set_num_threads(1)

    spec = importlib.util.spec_from_file_location(
        "az_bridge_ai_lp", REPO / "code" / "test_match" / "az_bridge_ai.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["az_bridge_ai_lp"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    searcher, model, feat = mod.build_engine(0, 0)
    _SEARCHER.update({"m": searcher, "model": model, "feat": feat, "mod": mod})
    g = searcher.cand_gen
    print(f"[probe] searcher: cand_mode={searcher.cand_mode} k={searcher.k} "
          f"horizon={searcher.horizon} rollouts={searcher.rollouts_per_candidate} "
          f"rollout_mode={searcher.rollout_mode} flat_seed={searcher.rollout_seed} "
          f"rounds={searcher.max_total_rounds} | gen: beta={g.beta} ucb_c={g.ucb_c} "
          f"pool_mult={g.pool_mult} tau={g.tau} resample={int(g.resample)}"
          f"(limit={g.resample_limit}) decode={g.decode_mode} "
          f"force_hold={int(g.force_hold)} cand_seed={g.cand_seed} "
          f"s1_light_reward={g.s1_light_reward} light_prior={g.light_prior}", flush=True)
    from my_ai.az_intent import sparse_ucb as _su
    cfg = _su.config_from_env(horizon=int(searcher.horizon),
                              leaf_model=searcher.value_model,
                              leaf_feat=searcher.feature_extractor)
    print(f"[probe] sparse: {cfg.describe()} perdecision={int(cfg.perdecision)}", flush=True)
    _SEARCHER["cfg"] = cfg
    return _SEARCHER


def _targets(limit: int = 0) -> list[dict]:
    """scan 里的 can_light 目标 × index 的 (seed, player) ⇒ 可 probe 的行。"""
    scan = _load_scan()
    idx = _load_index()
    rows = []
    for fname, fv in scan["files"].items():
        fm = idx["files"].get(fname) or {}
        if "seed" not in fm:
            for t in fv["targets"]:
                rows.append({**t, "game": None,
                             "err": fm.get("err", "no_seed")})
            continue
        for t in fv["targets"]:
            rows.append({**t, "game": fm["game"], "seed": fm["seed"],
                         "game_player": fm["player"]})
    # 只要配上局的（配不上的单列，不参与统计）
    ok = [r for r in rows if r.get("seed") is not None]
    bad = [r for r in rows if r.get("seed") is None]
    if bad:
        print(f"[probe] ⚠️ {len(bad)} 个 can_light 点配不到局（"
              f"{dict(Counter(r.get('err') for r in bad))}）⇒ 不参与统计", flush=True)
    # 按 (seed, round, player) 去重：同一局同一决策点只跑一次
    seen = set()
    uniq = []
    for r in ok:
        k = (int(r["seed"]), int(r["round"]), int(r["player"]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    if limit:
        uniq = uniq[:int(limit)]
    return uniq


def _probe_one(searcher: dict, st, player: int, prior: float, decision: int) -> dict:
    m = searcher["m"]
    gen = m.cand_gen
    gen.light_prior = float(prior)
    m._decision_idx = int(decision) - 1        # `search()` 内部 +1 ⇒ 与采集同一条随机流
    t0 = time.perf_counter()
    res = m.search(st, int(player), temperature=1e-6)
    ms = (time.perf_counter() - t0) * 1000.0
    bundles = [tuple(tuple(int(x) for x in op) for op in (b or ())) for b in res.bundles]
    chosen = tuple(tuple(int(x) for x in op) for op in (res.chosen_bundle or ()))
    n_light = int(sum(1 for b in bundles if _is_light(b)))
    # 阶段 2 的分（解释「闪电进了 top-k 却还是没被选中」）：未访问候选是 NaN ⇒ 只用有限值
    import numpy as np
    sc = np.asarray(getattr(m, "last_scores", []), dtype=np.float64)
    sc = sc[:len(bundles)] if sc.size else np.zeros(0)
    fin = np.isfinite(sc)
    s_chosen = float(sc[res.chosen_index]) if sc.size > res.chosen_index else float("nan")
    li = [i for i, b in enumerate(bundles) if _is_light(b) and i < sc.size and fin[i]]
    s_best_light = float(max((sc[i] for i in li), default=float("nan")))
    rank_light = (int(sum(1 for i in np.nonzero(fin)[0] if sc[i] > s_best_light))
                  if li else None)
    return {
        "n_cand": len(bundles),
        "has_light": bool(n_light > 0),
        "n_light_cand": n_light,
        "n_light_finite": len(li),
        "chosen": [list(x) for x in chosen],
        "chosen_light": bool(_is_light(chosen)),
        "s_chosen": s_chosen,
        "s_best_light": s_best_light,
        "rank_best_light": rank_light,
        "s_max": float(np.nanmax(sc)) if fin.any() else float("nan"),
        "n_finite": int(fin.sum()),
        "bundles": [[list(x) for x in b] for b in bundles],
        "N17": int(gen.N.get(LIGHT_CLS, 0)),
        "N_total": int(gen.N_total),
        "Q17": float(gen._q_util(LIGHT_CLS)) if LIGHT_CLS in gen.Q else None,
        "n_pool": int(gen.last_stats.get("n_pool", 0)),
        "n_pool_light": int(sum(1 for kk in gen.cache if _is_light(kk))),
        "p1_ms": float(gen.last_stats.get("p1_ms", 0.0)),
        "resample_n": int(gen.last_stats.get("resample_n", 0)),
        "ms": ms,
    }


def stage_probe(limit: int = 0, out_path: Path | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = _targets(limit)
    print(f"[probe] 目标决策点 {len(rows)} 个 × 先验 {list(PRIORS)}", flush=True)
    sc = _searcher()
    m = sc["m"]
    out_path = out_path or ROWS_PATH
    # 按 (game, player) 分组：一局的一次 replay 覆盖多个决策点
    #   ⚠️ 一局 = `seed*_p<side0>.log`（**同一 seed 的 p0 / p1 是两局**，座位互换 ⇒ 必须分开）
    log_of = {f"{g['seed']}_p{g['side0']}": g["path"] for g in _game_logs()}
    by_game: dict = defaultdict(list)
    for i, r in enumerate(rows):
        by_game[(str(r["game"]), int(r["player"]))].append(i)
    results: dict = {}
    t_all = time.time()
    done = 0
    for (game, player), idxs in sorted(by_game.items()):
        want = {(int(rows[i]["round"]), int(player)) for i in idxs}
        seed = int(rows[idxs[0]]["seed"])
        lp = log_of.get(game)
        if lp is None:
            for i in idxs:
                results[i] = {"err": "log_missing"}
            print(f"[probe] ⚠️ 找不到 {game} 的日志", flush=True)
            continue
        states = _replay_targets(seed, _parse_log(lp)["ops"], want)
        for i in idxs:
            r = rows[i]
            st = states.get((int(r["round"]), int(player)))
            if st is None:
                results[i] = {"err": "state_missing"}
                print(f"[probe] ⚠️ 重建不到状态 {r['seed']}/{r['round']}/{player}", flush=True)
                continue
            rec = {}
            for prior in PRIORS:
                try:
                    rec[str(prior)] = _probe_one(sc, st, player, prior, int(r["decision"]))
                except Exception as exc:                              # noqa: BLE001
                    rec[str(prior)] = {"err": f"{type(exc).__name__}: {exc}"}
                    print(f"[probe] ⚠️ {r['seed']}/{r['round']}/{player} prior={prior} 失败: "
                          f"{type(exc).__name__}: {exc}", flush=True)
            results[i] = rec
            done += 1
            if done % 5 == 0 or done == len(rows):
                el = time.time() - t_all
                print(f"[probe] {done}/{len(rows)}  {el:.0f}s（均 {el / done:.2f}s/点）",
                      flush=True)
    with open(out_path, "w", encoding="utf-8") as w:
        for i, r in enumerate(rows):
            w.write(json.dumps({"target": r, "priors": results.get(i, {})},
                               ensure_ascii=False) + "\n")
    print(f"[probe] 完成 {len(rows)} 点，{time.time() - t_all:.0f}s → {out_path}", flush=True)


# ───────────────────────────────────────────────────────────────────────────
# stage 4: 汇总
# ───────────────────────────────────────────────────────────────────────────
def _load_rows(path: Path | None = None) -> list[dict]:
    p = path or ROWS_PATH
    out = []
    with open(p, encoding="utf-8") as f:
        for x in f:
            out.append(json.loads(x))
    return out


def _dump_chosen_bundles() -> dict:
    """(arm, round, player) → dump 里 `cands[chosen_index].bundle`（端到端保真校验用）。

    只解析 `can_light=true` 的行（80 条左右），代价几秒。
    """
    out: dict = {}
    for arm, d in (("a", AB / "dump_a"), ("b", AB / "dump_b")):
        for f in sorted(d.glob("*.jsonl")):
            with open(f, "rb") as fh:
                for line in fh:
                    if not line.startswith(b'{"kind": "decision"'):
                        continue
                    if b'"can_light": true' not in line[:4000]:
                        continue
                    md = _DEC_RE.match(line[:4000])
                    if md is None:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8", "replace"))
                    except Exception:                              # noqa: BLE001
                        continue
                    cands = obj.get("cands") or []
                    ci = obj.get("chosen_index")
                    if ci is None or not (0 <= int(ci) < len(cands)):
                        continue
                    out[(arm, int(md.group(3)), int(md.group(4)))] = [
                        [int(x) for x in (op or ())]
                        for op in ((cands[int(ci)].get("bundle")) or ())]
    return out


def stage_report(md_out: str = "") -> None:
    rows = _load_rows()
    ok = [r for r in rows if isinstance(r["priors"].get("0.0"), dict)
          and "has_light" in r["priors"]["0.0"]]
    print(f"# 阶段 1 闪电高先验离线探针（{time.strftime('%Y-%m-%d %H:%M:%S')}）")
    print(f"\n目标决策点 {len(rows)}，完整跑通 {len(ok)}")
    if not ok:
        return
    lines: list = []

    def P(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    P("")
    P("| light_prior | n | ③候选里有闪电 | ④闪电被选中 | ⑤进top-k后选中 | 池里含op21(均值) "
      "| N[17](均值) |")
    P("|---|---|---|---|---|---|---|")
    stats = {}
    for prior in PRIORS:
        key = str(prior)
        rr = [r["priors"][key] for r in ok]
        n = len(rr)
        n3 = sum(1 for x in rr if x["has_light"])
        n4 = sum(1 for x in rr if x["chosen_light"])
        pool = sum(x["n_pool_light"] for x in rr) / n
        n17 = sum(x["N17"] for x in rr) / n
        stats[key] = {"n": n, "n3": n3, "n4": n4}
        P(f"| {prior:g} | {n} | {n3}/{n} = {100.0 * n3 / n:.1f}% "
          f"| {n4}/{n} = {100.0 * n4 / n:.1f}% "
          f"| {n4}/{n3} = {(100.0 * n4 / n3) if n3 else float('nan'):.1f}% "
          f"| {pool:.2f} | {n17:.1f} |")
    # 配对 McNemar：④（和 ③）逐点变化
    P("")
    P("## 配对比较（vs 基线 prior=0；只统计两档都跑通的点）")
    P("")
    P("| 对比 | ③ 0→1 | ③ 1→0 | ③ p | ④ 0→1 | ④ 1→0 | ④ p（精确二项） |")
    P("|---|---|---|---|---|---|---|")
    import math

    def _binom_p(b: int, c: int) -> float:
        n = b + c
        if n == 0:
            return 1.0
        k = min(b, c)
        # 双侧精确二项（p=0.5）
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        return min(1.0, 2.0 * tail)

    for prior in PRIORS[1:]:
        key = str(prior)
        b3 = c3 = b4 = c4 = 0
        for r in ok:
            a, bb = r["priors"]["0.0"], r["priors"][key]
            if "has_light" not in bb:
                continue
            if not a["has_light"] and bb["has_light"]:
                b3 += 1
            if a["has_light"] and not bb["has_light"]:
                c3 += 1
            if not a["chosen_light"] and bb["chosen_light"]:
                b4 += 1
            if a["chosen_light"] and not bb["chosen_light"]:
                c4 += 1
        P(f"| 0 vs {prior:g} | {b3} | {c3} | {_binom_p(b3, c3):.3f} "
          f"| {b4} | {c4} | {_binom_p(b4, c4):.3f} |")
    # 分来源臂看基线（dump_a 的点在 prior=0 下应与 dump 记录一致 ⇒ 保真）
    P("")
    P("## 保真校验（prior=0 的候选清单 vs 采集时 dump 记录，逐条含顺序）")
    P("")
    for arm in ("a", "b"):
        rr = [r for r in ok if r["target"]["arm"] == arm]
        if not rr:
            continue
        same = sum(1 for r in rr
                   if r["priors"]["0.0"]["bundles"] == r["target"]["dump_bundles"])
        P(f"* arm {arm.upper()}（{len(rr)} 点）：候选清单与 dump 记录一致 **{same}/{len(rr)}**"
          f"（dump_b 的点是 resample=0 采的，与本探针 resample=1 不同 ⇒ 不期望一致）")
    # 端到端：prior=0 选中的 bundle 与 dump 的 `cands[chosen_index]` 是否逐条相同
    try:
        dc = _dump_chosen_bundles()
    except Exception as exc:                                          # noqa: BLE001
        dc = {}
        P(f"* （dump 选中项重读失败：{type(exc).__name__}: {exc}）")
    if dc:
        for arm in ("a", "b"):
            rr = [r for r in ok if r["target"]["arm"] == arm]
            if not rr:
                continue
            n = have = 0
            for r in rr:
                key = (arm, int(r["target"]["round"]), int(r["target"]["player"]))
                if key not in dc:
                    continue
                n += 1
                have += int(r["priors"]["0.0"]["chosen"] == dc[key])
            P(f"* arm {arm.upper()}：prior=0 的**选中 bundle** 与 dump `chosen_index` 一致 "
              f"**{have}/{n}**（端到端复现；arm B 不期望一致）")
    # 采集当时的 ③/④（对照）
    P("")
    P("## 采集当时的读数（dump 记录，A/B 各自配置；与上表不同批口径，仅参考）")
    P("")
    for arm in ("a", "b"):
        rr = [r["target"] for r in ok if r["target"]["arm"] == arm]
        if not rr:
            continue
        n = len(rr)
        n3 = sum(1 for x in rr if x["dump_has_light"])
        n4 = sum(1 for x in rr if x["dump_chosen_light"])
        P(f"* arm {arm.upper()}：n={n} ③ {n3}/{n}={100.0 * n3 / n:.1f}% "
          f"④ {n4}/{n}={100.0 * n4 / n:.1f}% ⑤ {n4}/{max(1, n3)}="
          f"{100.0 * n4 / max(1, n3):.1f}%")
    # 采样分配有没有真的被改到
    P("")
    P("## 先验有没有真的改到阶段 1 的采样分配")
    P("")
    P("| light_prior | N[17] 均值 | N_total 均值 | N[17]/N_total | 池里含op21 均值 | 候选里含op21 均值 |")
    P("|---|---|---|---|---|---|")
    for prior in PRIORS:
        key = str(prior)
        rr = [r["priors"][key] for r in ok if "has_light" in r["priors"].get(key, {})]
        if not rr:
            continue
        n = len(rr)
        n17 = sum(x["N17"] for x in rr) / n
        ntot = sum(x["N_total"] for x in rr) / n
        pool = sum(x["n_pool_light"] for x in rr) / n
        cand = sum(x["n_light_cand"] for x in rr) / n
        P(f"| {prior:g} | {n17:.1f} | {ntot:.1f} | {100.0 * n17 / max(1e-9, ntot):.1f}% "
          f"| {pool:.2f} | {cand:.2f} |")
    print("\n[report] 完成（把上面这块搬进 docs/light_prior_probe_20261114.md）", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report",
                    choices=["scan", "index", "probe", "report", "all"])
    ap.add_argument("--limit", type=int, default=0, help="probe: 只跑前 N 个点（估时/冒烟）")
    ap.add_argument("--out", default="", help="probe: 落盘路径（默认 probe_rows.jsonl）")
    a = ap.parse_args()
    if a.stage in ("scan", "all"):
        stage_scan()
    if a.stage in ("index", "all"):
        stage_index()
    if a.stage in ("probe", "all"):
        stage_probe(a.limit, Path(a.out) if a.out else None)
    if a.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
