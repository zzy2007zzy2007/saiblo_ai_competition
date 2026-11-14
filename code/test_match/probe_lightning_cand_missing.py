# -*- coding: utf-8 -*-
"""**离线探针**：「能放闪电（`can_light=true`）但候选清单里没有闪电候选」卡在哪一层。

计划/结论：`docs/lightning_cand_missing_probe_20261114.md`

## 问题
`training_history/collect_v3_full` 的 dump 里，`root_state.can_light == true` 的决策点有
~23.5% 的 `cands` 里**没有任何含 `op_type==21`（USE_LIGHTNING_STORM）的候选**。
dump 只记了阶段 2（稀疏 UCB 树）的候选分，**没记阶段 1（类 UCB bandit + 位置游标）**的
采样 ⇒ 必须离线重跑阶段 1 才能把原因拆开。

## 口径（三种原因，优先级从上到下）
* **A 买不起/不合法**：`17 not in cand_gen.legal`
  —— `can_light` 的口径（`sparse_ucb.class_legal_mask(mode="fireable")`）与统一候选的
  legal 口径（`decoder.make_position_masks/make_class_mask(intent_decoding=False)`）不一致。
* **B 没采样到**：`17 in legal` 但 `N[17] == 0`（bandit 一次都没选到闪电类）。
* **C 采样到但没产出**：`N[17] > 0` 但阶段 1 生成的池（`picked_out`，用 `cand_gen.cache`
  的键复原）里没有任何含 op21 的 bundle。
* **D 生成了但被砍**：池里有含 op21 的 bundle，但最终候选（top-k）里没有。

## 三个阶段的实现
1. `--stage scan`：单遍流式扫 `dump/*.jsonl`（~30 GB，**只读、单进程**），
   逐决策捞 `decision/round/player/root_state`，`can_light=true` 的行额外解析全部
   `"bundle"`（判有没有 op21）。
2. `--stage index`：用 `.replay.json` 把每局重放到终局，产出"逐决策指纹"序列
   `(round, player, coins×2, cd_light×2, 塔数×2, 蚁数×2, 基地血×2)`；
   dump 文件的每条 `decision` 按"一局一段"切开后**整段指纹序列匹配**到 seed（唯一化）。
3. `--stage probe`：对每个目标决策点，从 replay 重建引擎状态，用**部署同款**
   `UnifiedCandidateGen`（`k=48 / β=3 / c=1 / pool=1.5 / τ=1 / steps=12 / decode=legacy /
   seed=0 / λ=0`，`rollout_fn = UnifiedCandFlatSearch.idle_rollout_values`，`net_out` 由
   部署 ckpt 的 `posnet` 前向得到）重跑阶段 1，拦截 `legal` / `N[17]` / 池 / top-k。

## 非确定性
类采样随机流 = `blake2b(action_map bytes + player) ⊕ (AZAI_CAND_SEED × 1000003)`
（`UnifiedCandidateGen._seed_of`）⇒ **只由状态指纹决定**，与决策序号/时间/调用顺序无关，
所以离线重跑与采集时逐位同分布。探针额外做一次**保真校验**：重跑得到的 top-k 候选清单
与 dump 里记录的 `cands[].bundle` 逐条比对。

## 用法
  PY=D:/anaconda3/envs/pytorch-gpu/python.exe
  $PY -u code/test_match/probe_lightning_cand_missing.py --stage scan
  $PY -u code/test_match/probe_lightning_cand_missing.py --stage index
  $PY -u code/test_match/probe_lightning_cand_missing.py --stage probe --limit 20
  $PY -u code/test_match/probe_lightning_cand_missing.py --stage probe
  $PY -u code/test_match/probe_lightning_cand_missing.py --stage report
"""
from __future__ import annotations

# ⚠️ 线程数必须在 import numpy/torch 之前定好（部署 BASE 也是 1）
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
# 部署口径（`code/test_match/_collect_v3_full_192.sh` 的 BASE，只保留与本探针有关的项）
os.environ["AZAI_CKPT"] = "checkpoints/posnet_A_k5_m32.pt"
os.environ["AZAI_CAND_MODE"] = "unified"
os.environ["AZAI_CAND_LIGHTNING_S1_REWARD"] = "0.0"
os.environ["AZAI_CAND_VERBOSE"] = "0"
os.environ["AZAI_BAN_CLASSES"] = ""

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

DATA = ROOT / "training_history" / "collect_v3_full"
DUMP = DATA / "dump"
OUT = ROOT / "match_results" / "lightning_cand_missing_20261114"
SCAN_PATH = OUT / "scan_decisions.jsonl"
INDEX_PATH = OUT / "index_segments.json"
PROBE_PATH = OUT / "probe_rows.jsonl"
PROBE_CTRL_PATH = OUT / "probe_control_rows.jsonl"
REPORT_PATH = OUT / "report.txt"

LIGHTNING_OP = 21          # OperationType.USE_LIGHTNING_STORM
LIGHTNING_CLS = 17         # 24 类空间里的闪电通道
HOLD = 23
CAND_K = 48                # 部署 AZAI_K=48

_DEC_RE = re.compile(rb'^\{"kind": "decision", "v": (\d+), "decision": (\d+), '
                     rb'"round": (-?\d+), "player": (-?\d+)')
_RS_RE = re.compile(rb'"root_state": (\{.*?\}), "cands":')
_BUNDLE_RE = re.compile(rb'"bundle": (\[\]|\[(?:\[-?\d+, -?\d+, -?\d+\](?:, )?)+\])')


# ── 引擎/操作 ───────────────────────────────────────────────────────────────
def _op(t, a0, a1):
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    return Operation(OperationType(int(t)), int(a0), int(a1))


def _initial(seed: int):
    from my_ai.az_intent.game_state_facade import GameStateFacade
    return GameStateFacade.initial(seed=int(seed), cold_handle_rule_illegal=True)


def _fp(st, player: int) -> tuple:
    """决策点指纹（与 dump 的 `root_state` 同口径；用于把 dump 的段落配上 seed）。"""
    return (int(getattr(st, "round_index", -1)), int(player),
            int(st.coins[0]), int(st.coins[1]),
            int(st.weapon_cooldowns[0][1]), int(st.weapon_cooldowns[1][1]),
            int(len(st.towers_of(0))), int(len(st.towers_of(1))),
            int(len(st.ants_of(0))), int(len(st.ants_of(1))),
            int(st.bases[0].hp), int(st.bases[1].hp))


def _fp_from_root(rec: dict) -> tuple:
    """scan 记录 → 与 `_fp` 同构的指纹（顺序必须严格一致）。"""
    rs = rec["rs"]
    return (int(rec["r"]), int(rec["p"]), int(rs[0]), int(rs[1]), int(rs[2]), int(rs[3]),
            int(rs[4]), int(rs[5]), int(rs[6]), int(rs[7]), int(rs[8]), int(rs[9]))


def _replay_seed(seed: int, want: set | None = None) -> dict:
    """把一局重放到终局。

    返回 `{"fp": [指纹, ...], "states": {(round, player): state_clone}}`；
    `want` 非空时只 clone 这些 `(round, player)` 的状态（省内存）。
    """
    p = DATA / f"az_selfplay_seed{int(seed)}.replay.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    by_round = {int(s["round"]): s for s in j["steps"]}
    mx = max(by_round) if by_round else 0
    st = _initial(seed)
    fps: list = []
    states: dict = {}
    for r in range(0, mx + 1):
        rec = by_round.get(r)
        if rec is None or st.terminal:
            break
        fps.append(_fp(st, 0))
        if want is not None and (r, 0) in want:
            states[(r, 0)] = st.clone()
        if rec["op0"]:
            st.apply_operation_list(0, [_op(*x) for x in rec["op0"]])
        if st.terminal:
            break
        fps.append(_fp(st, 1))
        if want is not None and (r, 1) in want:
            states[(r, 1)] = st.clone()
        if rec["op1"]:
            st.apply_operation_list(1, [_op(*x) for x in rec["op1"]])
        if not st.terminal:
            st.advance_round()
    return {"fp": fps, "states": states, "result": j.get("result") or {}}


# ── stage 1: 扫 dump ────────────────────────────────────────────────────────
def stage_scan(limit_files: int = 0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DUMP.glob("*.jsonl"))
    if limit_files:
        files = files[:limit_files]
    print(f"[scan] {len(files)} 个 dump 文件，输出 {SCAN_PATH}", flush=True)
    t_all = time.time()
    n_tot = n_canlight = n_target = 0
    with open(SCAN_PATH, "w", encoding="utf-8") as w:
        for fi, f in enumerate(files):
            t0 = time.time()
            n_line = n_dec = n_cl = n_tg = 0
            sz = 0
            bad = 0
            with open(f, "rb") as fr:
                for line in fr:
                    n_line += 1
                    if not line.startswith(b'{"kind": "decision"'):
                        continue
                    n_dec += 1
                    head = line[:2000]
                    md = _DEC_RE.match(head)
                    mr = _RS_RE.search(head)
                    if md is None or mr is None:
                        bad += 1
                        continue
                    try:
                        rs = json.loads(mr.group(1).decode("utf-8"))
                    except Exception:                                   # noqa: BLE001
                        bad += 1
                        continue
                    rec = {
                        "f": fi, "fn": f.name,
                        "d": int(md.group(2)), "r": int(md.group(3)), "p": int(md.group(4)),
                        "cl": bool(rs.get("can_light")),
                        # 顺序：coins0,coins1,cd0,cd1,ntow0,ntow1,nants0,nants1,hp0,hp1
                        "rs": [int(rs["coins"][0]), int(rs["coins"][1]),
                               int(rs["cd_light"][0]), int(rs["cd_light"][1]),
                               int(rs["n_towers"][0]), int(rs["n_towers"][1]),
                               int(rs["n_ants"][0]), int(rs["n_ants"][1]),
                               int(rs["base_hp"][0]), int(rs["base_hp"][1])],
                        "term": bool(rs.get("terminal")),
                    }
                    if rec["cl"]:
                        n_cl += 1
                        # 只用正则从整行捞 `"bundle": [...]`（整行 200KB~2MB，json.loads 太贵）
                        bs = []
                        for mb in _BUNDLE_RE.finditer(line):
                            raw = mb.group(1)
                            if raw == b"[]":
                                bs.append([])
                            else:
                                bs.append([int(x) for x in re.findall(rb'-?\d+', raw)])
                        # 校验：bundle 条数必须 == `"cand_index"` 出现次数（否则退回全量 json）
                        n_ci = line.count(b'"cand_index": ')
                        if n_ci != len(bs):
                            try:
                                d = json.loads(line.decode("utf-8", "replace"))
                                bs = [[[int(x) for x in (op or ())] for op in (c.get("bundle") or ())]
                                      for c in (d.get("cands") or ())]
                                bad += 1
                            except Exception:                           # noqa: BLE001
                                pass
                        graded = []
                        for b in bs:
                            graded.append([[b[i], b[i + 1], b[i + 2]]
                                           for i in range(0, len(b), 3)])
                        rec["nc"] = len(graded)
                        rec["b"] = graded
                        rec["has_light"] = any(op[0] == LIGHTNING_OP
                                               for b in graded for op in b)
                        if not rec["has_light"]:
                            n_tg += 1
                            n_target += 1
                        n_canlight += 1
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sz += 1
            n_tot += n_dec
            dt = time.time() - t0
            print(f"[scan] {fi + 1}/{len(files)} {f.name}  {f.stat().st_size / 1e9:.2f} GB  "
                  f"决策 {n_dec}  can_light {n_cl}  无闪电 {n_tg}  "
                  f"解析失败 {bad}  {dt:.0f}s", flush=True)
    print(f"[scan] 完成：决策 {n_tot}  can_light {n_canlight}  **目标（无闪电候选）{n_target}**  "
          f"总耗时 {time.time() - t_all:.0f}s\n[scan] → {SCAN_PATH}", flush=True)


def _load_scan() -> list[dict]:
    with open(SCAN_PATH, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


# ── stage 2: dump 段落 → seed ───────────────────────────────────────────────
def stage_index() -> None:
    recs = _load_scan()
    print(f"[index] scan 记录 {len(recs)} 条", flush=True)
    # ① 按文件切"一局一段"：decision 从 1 重新开始（= 新 searcher 实例 = 新一局）
    segs: list[dict] = []
    cur: list[dict] = []
    for rec in recs:
        if cur and (rec["d"] <= cur[-1]["d"] or rec["fn"] != cur[-1]["fn"]):
            segs.append({"fn": cur[-1]["fn"], "decs": cur})
            cur = []
        cur.append(rec)
    if cur:
        segs.append({"fn": cur[-1]["fn"], "decs": cur})
    print(f"[index] {len(segs)} 段（每段 = 一局）", flush=True)

    # ② 每局 replay 一次，得逐决策指纹序列
    seeds = sorted(int(p.name[len("az_selfplay_seed"):-len(".replay.json")])
                   for p in DATA.glob("az_selfplay_seed*.replay.json"))
    t0 = time.time()
    sigs: dict[int, tuple] = {}
    for s in seeds:
        try:
            sigs[s] = tuple(_replay_seed(s)["fp"])
        except Exception as exc:                                        # noqa: BLE001
            print(f"[index] ⚠️ seed {s} replay 失败: {type(exc).__name__}: {exc}", flush=True)
    print(f"[index] replay {len(sigs)} 局完成，{time.time() - t0:.1f}s", flush=True)

    # ③ 整段指纹前缀匹配（尾段可能因采集中途被截断 ⇒ 用前缀匹配）
    out = []
    used = Counter()
    for si, seg in enumerate(segs):
        sig = tuple(_fp_from_root(r) for r in seg["decs"])
        hits = [s for s, ss in sigs.items() if len(ss) >= len(sig) and ss[:len(sig)] == sig]
        rec = {"seg": si, "fn": seg["fn"], "n_dec": len(sig),
               "first": list(seg["decs"][0]["rs"]),
               "r0": seg["decs"][0]["r"], "r_last": seg["decs"][-1]["r"],
               "hits": hits}
        if len(hits) == 1:
            rec["seed"] = int(hits[0])
            used[int(hits[0])] += 1
        out.append(rec)
    n_ok = sum(1 for r in out if "seed" in r)
    n_amb = sum(1 for r in out if len(r["hits"]) != 1)
    print(f"[index] 唯一匹配 {n_ok}/{len(out)}  不唯一/未匹配 {n_amb}", flush=True)
    dup = {s: c for s, c in used.items() if c > 1}
    if dup:
        print(f"[index] ⚠️ 同一 seed 被多段认领: {dup}", flush=True)
    INDEX_PATH.write_text(json.dumps(
        {"segs": out, "n_seeds": len(sigs),
         "seeds": seeds}, ensure_ascii=False), encoding="utf-8")
    print(f"[index] → {INDEX_PATH}", flush=True)


def _load_index() -> dict:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


# ── stage 3: 重跑阶段 1 ─────────────────────────────────────────────────────
_SEARCHER = {}


def _searcher():
    """构造**部署同款** searcher（只为了拿 `cand_gen` + `idle_rollout_values`）。"""
    if _SEARCHER.get("m") is not None:
        return _SEARCHER["m"]
    import torch
    torch.set_num_threads(1)
    from my_ai.fireable_features import FeatureExtractor
    from my_ai.az_intent.az_selfplay import make_net_fn_from_ckpt, load_three_models
    from my_ai.az_intent.unified_cand import make_unified_searcher_class

    ckpt = os.environ["AZAI_CKPT"]
    feat = FeatureExtractor(max_actions=96)
    model, net_fn = make_net_fn_from_ckpt(ckpt, feat)
    _cm, _pm, _vm = load_three_models(ckpt)
    _vm.eval()
    cls = make_unified_searcher_class()
    # ⚠️ 与 `az_selfplay.run_selfplay` 的 `_kw` 逐项对齐（unified 分支）
    _kw = dict(iterations=256, max_depth_rounds=4, sample_mult=15, t_class=0.5, t_pos=1.0,
               c_puct=1.25, seed=0, search_mode="pos-only", pos_pin="mc_quiet",
               class_pin_random_prob=0.0, reserve_coins=180,
               mc_horizon=16, mc_every=1, mc_root_only=1, mc_bidir=0,
               skip_single_candidate=True,
               value_model=_vm, feature_extractor=feat, eval_mode="net")
    m = cls(net_fn, k=CAND_K, rollouts_per_candidate=64, horizon=16, value_batch=32,
            max_total_rounds=49152, verbose=False,
            rollout_mode="random", rollout_act_prob=0.5, rollout_build_ratio=0.7,
            rollout_seed=53, rollout_random_side="opponent", rollout_prob_mode="decay",
            rollout_decay_c=1.0, rollout_decay_k=3.0, rollout_share_prefix=True,
            rollout_dedupe_weight=False, **_kw)
    _SEARCHER["m"] = m
    _SEARCHER["net_fn"] = net_fn
    print(f"[probe] searcher=cand_mode={m.cand_mode} k={m.k} horizon={m.horizon} "
          f"gen: beta={m.cand_gen.beta} ucb_c={m.cand_gen.ucb_c} "
          f"pool_mult={m.cand_gen.pool_mult} tau={m.cand_gen.tau} "
          f"steps_per_shape={m.cand_gen.steps_per_shape} "
          f"steps_total={m.cand_gen.steps_total} "
          f"decode={m.cand_gen.decode_mode} seed={m.cand_gen.cand_seed} "
          f"force_hold={m.cand_gen.force_hold} "
          f"s1_light_reward={m.cand_gen.s1_light_reward}", flush=True)
    return m


def _has_light(bundle) -> bool:
    return any(int(op[0]) == LIGHTNING_OP for op in (bundle or ()))


class _Trace:
    """阶段 1 主循环的**只读埋点**（`_pick_group` / `_decode_group` 外面包一层计数器）。

    为什么需要：A/B/C/D 只回答"闪电卡在哪一层"，但 C（采样到没产出）还要回答**为什么**
    —— 是位置游标没走（`N[17]>0` 却从没 decode 到闪电槽），还是 decode 出来了却被
    `can_apply_operation(..., pending)` 丢掉（同一束里前面的 op 已经把金币花掉）。
    """

    def __init__(self) -> None:
        self.pick_with17 = 0            # 含 17 的束被采样到的次数
        self.shape_light_first = 0      # 含 17 且 **17 是最小类**（decode 顺序里第一个）的次数
        self.shape_light_only = 0       # 形状只含 17（= (17,) 或 (17,17)）
        self.shape_len = Counter()      # 含 17 的形状长度分布
        self.dec_with17 = 0             # `_decode_group` 里 17 在 group 里的次数
        self.light_emitted = 0          # 闪电 op 真的被解出来并留在 bundle 里的次数
        self.light_dropped = 0          # 闪电 op 被 `can_apply(pending)` 丢掉的次数
        self.light_dropped_nocoins = 0  # 其中"不带 pending 就合法"的（= 纯粹被前面的 op 花光了钱）
        self.drop_example = None
        self._orig_pick = None
        self._orig_dec = None


def _probe_one(state, player: int, dump_bundles: list) -> dict:
    """在一个决策点上重跑阶段 1，拦截 legal / N[17] / 池 / top-k。"""
    from my_ai.az_intent import unified_cand as _UC

    m = _searcher()
    gen = m.cand_gen
    net_fn = _SEARCHER["net_fn"]
    net_out = net_fn(state, int(player))
    tr = _Trace()
    tr._orig_pick = _UC.UnifiedCandidateGen._pick_group
    tr._orig_dec = _UC.UnifiedCandidateGen._decode_group
    _op_orig_pick = tr._orig_pick
    _op_orig_dec = tr._orig_dec

    def _pick(self, rng):
        shape, picked = _op_orig_pick(self, rng)
        if LIGHTNING_CLS in picked:
            tr.pick_with17 += 1
            sh = tuple(c for c in shape)
            tr.shape_len[len(sh)] += 1
            if sh and int(sh[0]) == LIGHTNING_CLS:
                tr.shape_light_first += 1
            if set(sh) == {LIGHTNING_CLS}:
                tr.shape_light_only += 1
        return shape, picked

    def _dec(self, group, positions):
        ops, classes = _op_orig_dec(self, group, positions)
        if LIGHTNING_CLS in group:
            tr.dec_with17 += 1
            if any(int(o[0]) == LIGHTNING_OP for o in ops):
                tr.light_emitted += 1
            else:
                tr.light_dropped += 1
                # 单独再解一次闪电槽：不带 pending 合法 ⇒ 丢掉纯粹是"前面 op 花光了钱"
                try:
                    from my_ai.az_intent.unified_cand import decode_channel_op
                    for ch, cell in zip(group, positions):
                        if int(ch) != LIGHTNING_CLS:
                            continue
                        _o = decode_channel_op(self.state, self.player, int(ch),
                                               int(cell[0]), int(cell[1]),
                                               decode_mode=self.decode_mode)
                        if _o is None:
                            continue
                        if bool(self.state.can_apply_operation(self.player, _o, [])):
                            tr.light_dropped_nocoins += 1
                            if tr.drop_example is None:
                                tr.drop_example = {
                                    "group": [int(c) for c in group],
                                    "ops_kept": [[int(x) for x in o] for o in ops],
                                    "light_cell": [int(cell[0]), int(cell[1])]}
                        break
                except Exception:                                   # noqa: BLE001
                    pass
        return ops, classes

    _UC.UnifiedCandidateGen._pick_group = _pick
    _UC.UnifiedCandidateGen._decode_group = _dec
    t0 = time.perf_counter()
    try:
        res = gen.generate(state, int(player), net_out, k=int(CAND_K))
    finally:
        _UC.UnifiedCandidateGen._pick_group = _op_orig_pick
        _UC.UnifiedCandidateGen._decode_group = _op_orig_dec
    ms = (time.perf_counter() - t0) * 1000.0
    legal = [int(c) for c in gen.legal]
    n17 = int(gen.N.get(LIGHTNING_CLS, 0))
    n_total = int(gen.N_total)
    # 池（picked_out）= 本决策所有 rollout 过的 bundle；`cache` 的键就是它们（`_reset_state` 清空）
    pool = []
    for key, vals in gen.cache.items():
        pool.append((tuple(tuple(int(x) for x in o) for o in key),
                     float(np.mean(vals)) if vals else 0.0))
    # top-k 的复原排序与 `generate` 完全一致（`picked_out.sort(key=(-score, key))`；λ=0）
    pool.sort(key=lambda kv: (-kv[1], kv[0]))
    light_pool = [i for i, (b, _s) in enumerate(pool) if _has_light(b)]
    final = [tuple(tuple(int(x) for x in o) for o in b) for b in res["bundles"]]
    light_final = [b for b in final if _has_light(b)]
    # 保真校验：重跑的 top-k 与 dump 里记的候选逐条比对（顺序也要一致）
    dump_set = tuple(tuple(tuple(int(x) for x in o) for o in b) for b in dump_bundles)
    got = tuple(final)
    return {
        "legal_has_17": bool(LIGHTNING_CLS in legal),
        "n_legal": len(legal),
        "legal": legal,
        "N17": n17,
        "N_total": n_total,
        "Nmap": {int(c): int(v) for c, v in gen.N.items()},
        "Q17": float(gen._q_util(LIGHTNING_CLS)) if LIGHTNING_CLS in gen.Q else None,
        "n_pool": len(pool),
        "n_cand": len(final),
        "pool_has_light": bool(light_pool),
        "n_pool_light": len(light_pool),
        "best_light_rank": int(light_pool[0]) if light_pool else None,
        "best_light_score": float(pool[light_pool[0]][1]) if light_pool else None,
        "final_has_light": bool(light_final),
        "n_final_light": len(light_final),
        "best_final_score": float(max((s for _b, s in pool[:len(final)]), default=0.0)),
        "stats": {k: v for k, v in (res.get("stats") or {}).items()
                  if k in ("n_pool", "n_cand", "n_dup", "attempts", "steps", "shapes",
                           "dead_shapes", "q_entries", "p1_ms", "s1_light_reward")},
        "ms": ms,
        "fidelity_ok": bool(got == dump_set),
        "fidelity_n_diff": int(sum(1 for a, b in zip(got, dump_set) if a != b)
                               + abs(len(got) - len(dump_set))),
        "n_dump_cand": len(dump_set),
        # 阶段 1 埋点（见 `_Trace`）：解释 C 的具体机理
        "tr": {"pick_with17": tr.pick_with17,
               "shape_light_first": tr.shape_light_first,
               "shape_light_only": tr.shape_light_only,
               "shape_len": {int(k): int(v) for k, v in tr.shape_len.items()},
               "dec_with17": tr.dec_with17,
               "light_emitted": tr.light_emitted,
               "light_dropped": tr.light_dropped,
               "light_dropped_nocoins": tr.light_dropped_nocoins,
               "drop_example": tr.drop_example},
    }


def _classify(r: dict) -> str:
    if not r["legal_has_17"]:
        return "A"
    if r["N17"] == 0:
        return "B"
    if not r["pool_has_light"]:
        return "C"
    if not r["final_has_light"]:
        return "D"
    # 阶段 1 明明有闪电候选进了 top-k，但 dump 里没有 ⇒ 数据/口径异常，单列
    return "X"


def stage_probe(limit: int = 0, which: str = "missing") -> None:
    recs = _load_scan()
    idx = _load_index()
    seg_of_file: dict[str, list[dict]] = defaultdict(list)
    for s in idx["segs"]:
        seg_of_file[s["fn"]].append(s)
    # `missing` = 目标：can_light=True 且 dump 候选里没有 op21（要解释的 23.5%）
    # `has`     = 对照组：can_light=True 且候选里**有** op21（看正常路径长什么样）
    if which == "missing":
        targets = [r for r in recs if r["cl"] and not r.get("has_light")]
        out_path = PROBE_PATH
    else:
        targets = [r for r in recs if r["cl"] and r.get("has_light")]
        out_path = PROBE_CTRL_PATH
    print(f"[probe] set={which}: 决策点 {len(targets)}", flush=True)

    # ① 把每个目标挂到 (file, 该局第几个决策) → 段 → seed
    #    dump 的 `decision` 字段 = searcher 的 `_decision_idx`（每次 search +1，从 1 开始）
    seg_list = idx["segs"]
    by_file: dict[str, list[dict]] = defaultdict(list)
    for s in seg_list:
        by_file[s["fn"]].append(s)
    for fn in by_file:
        by_file[fn].sort(key=lambda s: s["seg"])
    # 更稳的做法：直接按文件顺序重扫 scan（很小），把每条 can_light 目标记录定位到段
    file_recs: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        file_recs[r["fn"]].append(r)
    tgt_rows = []
    dup_key = Counter()
    for fn, rs in file_recs.items():
        segs = by_file.get(fn) or []
        if not segs:
            continue
        # 段边界：decision 回退处
        bounds = []
        for i, r in enumerate(rs):
            if i == 0 or r["d"] <= rs[i - 1]["d"]:
                bounds.append(i)
        bounds.append(len(rs))
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            seg = segs[k] if k < len(segs) else None
            if seg is None:
                continue
            for r in rs[a:b]:
                if r["cl"] and (bool(r.get("has_light")) == (which != "missing")):
                    off = int(r["d"]) - int(rs[a]["d"])
                    tgt_rows.append({"seg": seg["seg"], "seed": seg.get("seed"),
                                     "fn": fn, "decision": int(r["d"]), "off": off,
                                     "round": int(r["r"]), "player": int(r["p"]),
                                     "rs": r["rs"], "nc": r["nc"], "b": r["b"]})
    print(f"[probe] 定位到 {len(tgt_rows)} 条目标（seg/seed 已配 {sum(1 for t in tgt_rows if t['seed'])}）",
          flush=True)
    # 去重：(seg, off) 应该唯一
    seen = set()
    uniq = []
    for t in tgt_rows:
        key = (t["seg"], t["off"])
        if key in seen:
            dup_key[key] += 1
            continue
        seen.add(key)
        uniq.append(t)
    tgt_rows = uniq
    if limit:
        tgt_rows = tgt_rows[:int(limit)]
    print(f"[probe] 本轮跑 {len(tgt_rows)} 条", flush=True)

    # ② 按 seed 分组，一次 replay 拿全部目标状态
    by_seed: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(tgt_rows):
        if t["seed"] is None:
            continue
        by_seed[int(t["seed"])].append(i)
    rows = []
    done = 0
    t_all = time.time()
    for seed, idxs in sorted(by_seed.items()):
        want = {(int(tgt_rows[i]["round"]), int(tgt_rows[i]["player"])) for i in idxs}
        rep = _replay_seed(seed, want=want)
        for i in idxs:
            t = tgt_rows[i]
            st = rep["states"].get((int(t["round"]), int(t["player"])))
            if st is None:
                rows.append(dict(t, err="state_missing"))
                continue
            try:
                r = _probe_one(st, int(t["player"]), t["b"])
            except Exception as exc:                                    # noqa: BLE001
                print(f"[probe] ⚠️ {seed}/{t['round']}/{t['player']} 失败: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                rows.append(dict(t, err=f"{type(exc).__name__}: {exc}"))
                continue
            d = dict(t)
            d.update(r)
            d["cls"] = _classify(r)
            rows.append(d)
            done += 1
            if done % 20 == 0:
                print(f"[probe] {done}/{len(tgt_rows)}  {time.time() - t_all:.0f}s", flush=True)
    # 未配到 seed 的也记一行（列表里说明）
    for t in tgt_rows:
        if t["seed"] is None:
            rows.append(dict(t, err="seed_unmatched"))
    with open(out_path, "w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = Counter(r.get("cls") or ("ERR:" + str(r.get("err"))[:40]) for r in rows)
    print(f"[probe] 完成 {len(rows)} 条，{time.time() - t_all:.0f}s → {out_path}", flush=True)
    print(f"[probe] 分类计数: {dict(cnt)}", flush=True)


def _load_probe(path=None) -> list[dict]:
    p = Path(path) if path else PROBE_PATH
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def _game_n(dump_n: int, ok: int) -> int:
    """dump 侧 can_light 决策点总数（用来算 23.5% 的分母）。"""
    return int(dump_n)


# ── stage 4: 统计 ───────────────────────────────────────────────────────────
def stage_report() -> None:
    rows = _load_probe()
    ok = [r for r in rows if r.get("cls")]
    bad = [r for r in rows if not r.get("cls")]
    ctrl = [r for r in _load_probe(PROBE_CTRL_PATH) if r.get("cls")]
    recs = _load_scan()
    n_canlight = sum(1 for r in recs if r["cl"])
    n_missing = sum(1 for r in recs if r["cl"] and not r.get("has_light"))
    cnt = Counter(r["cls"] for r in ok)
    n = len(ok)
    lines = []

    def P(s=""):
        lines.append(s)
        print(s, flush=True)

    P(f"# 探针统计（{time.strftime('%Y-%m-%d %H:%M:%S')}）")
    P(f"dump 决策点总数 {len(recs)}，其中 `root_state.can_light=true` **{n_canlight}**，"
      f"其中候选清单里**没有任何 op21** 的 **{n_missing}** "
      f"= **{100.0 * n_missing / max(1, n_canlight):.1f}%**（本次探针对齐的口径）")
    P(f"目标决策点 {len(rows)}，成功重跑 {n}，失败/未配 {len(bad)}")
    if bad:
        P(f"  失败原因: {dict(Counter((r.get('err') or '?')[:60] for r in bad))}")
    P()
    P("| 类别 | 含义 | 数量 | 占比 |")
    P("|---|---|---|---|")
    name = {"A": "A 买不起/不合法（17 ∉ legal）",
            "B": "B 没采样到（N[17]==0）",
            "C": "C 采样到但没产出（池里无 op21）",
            "D": "D 生成了但被 top-k 砍掉",
            "X": "X 异常（top-k 有闪电但 dump 没有）"}
    for c in ("A", "B", "C", "D", "X"):
        if cnt.get(c):
            P(f"| {name[c]} | | **{cnt[c]}** | **{100.0 * cnt[c] / max(1, n):.1f}%** |")
    P()
    fid = sum(1 for r in ok if r.get("fidelity_ok"))
    P(f"保真校验（重跑 top-k == dump 候选，逐条含顺序）: {fid}/{n} = "
      f"{100.0 * fid / max(1, n):.1f}%")
    P(f"池大小（picked_out）: 中位 {np.median([r['n_pool'] for r in ok]):.0f}  "
      f"均值 {np.mean([r['n_pool'] for r in ok]):.1f}  "
      f">k(48) 的比例 {100.0 * sum(1 for r in ok if r['n_pool'] > CAND_K) / max(1, n):.1f}%")
    P(f"候选数（top-k）: 中位 {np.median([r['n_cand'] for r in ok]):.0f}  "
      f"均值 {np.mean([r['n_cand'] for r in ok]):.1f}")
    P(f"N[17]（闪电类被采样次数）: 中位 {np.median([r['N17'] for r in ok]):.0f}  "
      f"均值 {np.mean([r['N17'] for r in ok]):.1f}  "
      f"（N_total 中位 {np.median([r['N_total'] for r in ok]):.0f}）")
    P()
    for c in ("A", "B", "C", "D", "X"):
        rs = [r for r in ok if r["cls"] == c]
        if not rs:
            continue
        P(f"## {name[c]}（{len(rs)}）")
        P(f"  legal 里 17 的比例 {100.0 * sum(1 for r in rs if r['legal_has_17']) / len(rs):.0f}%  "
          f"N[17]>0 的比例 {100.0 * sum(1 for r in rs if r['N17'] > 0) / len(rs):.0f}%  "
          f"池里有 op21 的比例 {100.0 * sum(1 for r in rs if r['pool_has_light']) / len(rs):.0f}%  "
          f"top-k 里有 op21 的比例 {100.0 * sum(1 for r in rs if r['final_has_light']) / len(rs):.0f}%")
        P(f"  N[17] 中位 {np.median([r['N17'] for r in rs]):.0f}  "
          f"N_total 中位 {np.median([r['N_total'] for r in rs]):.0f}  "
          f"池中位 {np.median([r['n_pool'] for r in rs]):.0f}  "
          f"候选中位 {np.median([r['n_cand'] for r in rs]):.0f}")
        if c == "D":
            ranks = [r["best_light_rank"] for r in rs if r["best_light_rank"] is not None]
            if ranks:
                P(f"  最好闪电候选在池里的名次: 中位 {np.median(ranks):.0f}  "
                  f"最小 {min(ranks)}  最大 {max(ranks)}  "
                  f"（进 top-{CAND_K} 需要名次 < {CAND_K}）")
        if c in ("C", "D"):
            tr = [r.get("tr") or {} for r in rs]
            P(f"  埋点：含 17 的束被采样 {np.mean([t.get('pick_with17', 0) for t in tr]):.1f} 次/决策，"
              f"其中 17 是 decode 第一个类的 {np.mean([t.get('shape_light_first', 0) for t in tr]):.1f} 次，"
              f"形状只含 17（(17,) 或 (17,17)）的 {np.mean([t.get('shape_light_only', 0) for t in tr]):.1f} 次")
            P(f"        decode 到 17 槽 {np.mean([t.get('dec_with17', 0) for t in tr]):.1f} 次 → "
              f"闪电 op **真的留在 bundle 里** {np.mean([t.get('light_emitted', 0) for t in tr]):.1f} 次，"
              f"被 `can_apply(pending)` **丢掉** "
              f"{np.mean([t.get('light_dropped', 0) for t in tr]):.1f} 次"
              f"（其中 {np.mean([t.get('light_dropped_nocoins', 0) for t in tr]):.1f} 次"
              f"= 不带 pending 就合法 ⇒ 纯粹被同束前面的 op 花光了钱）")
            sl = Counter()
            for t in tr:
                for kk, vv in (t.get("shape_len") or {}).items():
                    sl[int(kk)] += int(vv)
            tot_sl = sum(sl.values())
            if tot_sl:
                P(f"        含 17 的形状长度分布: "
                  + "  ".join(f"len{k}={100.0 * v / tot_sl:.0f}%" for k, v in sorted(sl.items())))
            ex = next((t.get("drop_example") for t in tr if t.get("drop_example")), None)
            if ex:
                P(f"        丢闪电的例子: 束类序={ex['group']} 留下的 op={ex['ops_kept']} "
                  f"闪电落点={ex['light_cell']}")
        comp = Counter()
        for r in rs:
            comp[(r["rs"][0 + r["player"]], r["rs"][2 + r["player"]])] += 1
        P(f"  (coins, cd_light) 分布前 6: {comp.most_common(6)}")
        for r in rs[:2]:
            pl = r["player"]
            P(f"  · 样本 seed={r['seed']} round={r['round']} player={pl} "
              f"decision={r['decision']} coins={r['rs'][pl]} cd={r['rs'][2 + pl]} "
              f"towers={r['rs'][4 + pl]} ants={r['rs'][6 + pl]} hp={r['rs'][8 + pl]} | "
              f"legal17={r['legal_has_17']} N[17]={r['N17']}/{r['N_total']} "
              f"池={r['n_pool']}(闪电 {r['n_pool_light']}) "
              f"best_rank={r['best_light_rank']} → 候选={r['n_cand']} "
              f"(闪电 {r['n_final_light']}) fid={r['fidelity_ok']}")
        P()
    # 交叉表：有没有 17 / N17 / 池有闪电 / 候选有闪电
    P("## 交叉表（legal17 × N[17]>0 × 池有闪电 × 候选有闪电）")
    tab = Counter((r["legal_has_17"], r["N17"] > 0, r["pool_has_light"], r["final_has_light"])
                  for r in ok)
    P("| 17∈legal | N[17]>0 | 池有op21 | 候选有op21 | 数量 |")
    P("|---|---|---|---|---|")
    for k, v in sorted(tab.items()):
        P(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {v} |")
    P()
    if ctrl:
        P(f"## 对照组（can_light=True 且候选里**有** op21，随机 {len(ctrl)} 个）")
        P(f"  池里有 op21 的比例 {100.0 * sum(1 for r in ctrl if r['pool_has_light']) / len(ctrl):.0f}%  "
          f"top-k 里有 op21 的比例 {100.0 * sum(1 for r in ctrl if r['final_has_light']) / len(ctrl):.0f}%")
        P(f"  N[17] 中位 {np.median([r['N17'] for r in ctrl]):.0f}  "
          f"池中位 {np.median([r['n_pool'] for r in ctrl]):.0f}  "
          f"池里含 op21 的条数 中位 {np.median([r['n_pool_light'] for r in ctrl]):.0f}")
        tr = [r.get("tr") or {} for r in ctrl]
        P(f"  埋点：含 17 的束 {np.mean([t.get('pick_with17', 0) for t in tr]):.1f} 次/决策，"
          f"17 是 decode 第一个类 {np.mean([t.get('shape_light_first', 0) for t in tr]):.1f} 次，"
          f"形状只含 17 {np.mean([t.get('shape_light_only', 0) for t in tr]):.1f} 次；"
          f"闪电 op 留下 {np.mean([t.get('light_emitted', 0) for t in tr]):.1f} 次 / "
          f"丢掉 {np.mean([t.get('light_dropped', 0) for t in tr]):.1f} 次")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[report] → {REPORT_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report",
                    choices=["scan", "index", "probe", "control", "report", "all"])
    ap.add_argument("--limit", type=int, default=0, help="probe: 只跑前 N 个目标（小样本验证）")
    ap.add_argument("--limit-files", type=int, default=0, help="scan: 只扫前 N 个 dump 文件")
    a = ap.parse_args()
    if a.stage in ("scan", "all"):
        stage_scan(a.limit_files)
    if a.stage in ("index", "all"):
        stage_index()
    if a.stage in ("probe", "all"):
        stage_probe(a.limit, "missing")
    if a.stage == "control":
        stage_probe(a.limit, "has")
    if a.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
