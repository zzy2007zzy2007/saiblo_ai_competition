# -*- coding: utf-8 -*-
"""闪电落点「现算 Δhp_us@H」（s1hp）接进部署搜索候选生成：**零影响对拍 + 开启冒烟**。

计划/结果：`docs/light_s1hp_wiring_20261117.md`
上游证据：`docs/lightning_s1hp_vs_rule_20261117.md`（s1hp32 vs 规则 75.0%，Δhp +7.00 ± 0.78）

## 这个脚本验什么

**对拍框架直接复用 `probe_light_rule_wiring.py`**（`DPS` / `_load_dp_states` / `_one_dp` /
`_stats` / `_digest` / `STRICT_KEYS` 全部 import 过来，不复制一份口径），走同一条**部署装配路径**
（`az_bridge_ai.build_engine` + `AZAI_SEARCH=flat` + `AZAI_CAND_MODE=unified`
= `UnifiedCandFlatSearch`），在 11 个**真对局 dp** 上跑 `search()`，额外记录：

  · `s1hp`：`light_s1hp_h / light_s1hp_ms / light_s1hp_argmax / light_s1hp_changed`
    （生成器 `last_stats` 的新字段；env 关 ⇒ 恒 `None/0`）
  · `chosen_light_cell`：本决策**选中束**里的闪电落点（没有闪电 ⇒ `None`）
  · `n_cand_reject` / `n_ops_checked`：候选逐条 `can_apply_operation` 复核（按束内顺序、空 pending）

三种用法：

1. **零影响**（改代码前后各跑一次，严格集合上必须逐位相同；两遍都**不设** env）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_before.json
   #   ← 这里改代码（接 `AZAI_CAND_LIGHT_S1HP`）
   & $py -u code/test_match/probe_light_s1hp_wiring.py --out _tmp/s1hp_zi_after.json
   & $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_before.json _tmp/s1hp_zi_after.json
   ```
2. **接线是活的**（只把 env 打开，其余一字不改）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --s1hp 32 --out _tmp/s1hp_on.json
   & $py -u code/test_match/probe_light_s1hp_wiring.py --diff _tmp/s1hp_zi_after.json _tmp/s1hp_on.json --expect-diff
   ```
3. **冒烟读数**（落点变化率 / 单决策耗时 / can_apply / `light_s1hp_changed`；配对读 off↔on）
   ```powershell
   & $py -u code/test_match/probe_light_s1hp_wiring.py --report _tmp/s1hp_zi_after.json _tmp/s1hp_on.json
   ```
4. **覆盖率诊断**（`--coverage`；A/B 的稀释是不是"落点没生效"）—— 结果见
   `docs/light_s1hp_coverage_diagnosis_20261117.md`
   ```powershell
   # ① 从 192 局 collect_v3_full 里挑"闪电实际被选中"的 dp，跑 off/on 两臂
   & $py -u code/test_match/probe_light_s1hp_wiring.py --coverage --n 64 `
         --dump-root training_history/collect_v3_full --xcheck-files 1 `
         --phase2 cheap  --k 48 --steps-total 1024 --out _tmp/s1hp_cov_cheap.json
   # ② 同一条命令 + `--phase2 deploy`（= A/B 的 phase-2 预算：rollouts=64 random/opponent）
   # ③ 读写数（覆盖率 / 候选落点种数 / 改后来源 / 分座位 / 分规则同异 / off 臂对照）
   & $py -u code/test_match/probe_light_s1hp_wiring.py --report-cov `
         _tmp/s1hp_cov_cheap.json _tmp/s1hp_cov_deploy.json
   ```

**dp 是从哪来的**：`--coverage` 读 `collect_v3_full` 每局的 `az_selfplay_seed*.replay.json`
（逐回合的 `op0`/`op1` = 该决策**实际选中**的 op 列表，与 dump 的 `cands[].chosen.bundle`
是同一份真值），挑出 `op_type==21`（闪电）的行 ⇒ `(seed, round, player)`；再用
`counterfactual_probe.Replayer` 重放该 seed 取回**决策点状态**（与 `probe_critic_residual_r2.py`
同一条重放路径）。另有两层对拍：① 每个 dp 的 `hp_us/hp_opp/coins/towers/ants/cd_light`
与 `ents.jsonl` 的采集行逐项比；② `--xcheck-files k>0` 时扫 k 个 dump 文件
（3 GB/个，慢），把里面 `cands[].chosen.bundle` 含闪电的行按 `(round, player, 落点)`
逐行反查回 replay（证明两种"找 chosen"的方式指同一批决策点）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\2026智能体大赛_新2_distill")
for _p in [ROOT / "code", ROOT / "code" / "test_match", ROOT / "code" / "cpp_engine",
           ROOT / "Ant-Game", ROOT / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ⚠️ 先 import 框架（它顺手 setdefault 了部署口径的 env；本脚本不覆盖这些默认值）
import probe_light_rule_wiring as base  # noqa: E402

STRICT_KEYS = base.STRICT_KEYS          # 与 light_rule 那条轴**同一套**零影响判据
LIGHTNING_OP = 21

# s1hp 的统计字段（生成器 `last_stats`；env 关 ⇒ 全 None/0）
S1HP_KEYS = ("light_s1hp_h", "light_s1hp_ms", "light_s1hp_argmax",
             "light_s1hp_changed", "light_s1hp_n_scored", "light_s1hp_hold_hp",
             "light_s1hp_apply_fail")


def _light_cells_of(bundle):
    """束里的闪电落点（`op 21` 的 (x,y) 列表）。"""
    return [(int(o[1]), int(o[2])) for o in (bundle or ()) if int(o[0]) == LIGHTNING_OP]


def _can_apply_all(st, player: int, bundles) -> tuple[int, int]:
    """候选逐条 `can_apply_operation`（按束内顺序、空 pending 起）⇒ `(n_ops, n_reject)`。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    n_ops = n_reject = 0
    for b in bundles:
        pending = []
        for (t, a0, a1) in b:
            op = Operation(OperationType(int(t)), int(a0), int(a1))
            n_ops += 1
            if bool(st.can_apply_operation(player, op, pending)):
                pending.append(op)
            else:
                n_reject += 1
    return n_ops, n_reject


def _one_dp(mcts, net_fn, st, player: int) -> tuple[dict, dict]:
    """跑一个决策：框架的 `base._one_dp`（零影响判据）+ 本轴的 s1hp/合法性读数。"""
    row = base._one_dp(mcts, net_fn, st, player)
    cg = getattr(mcts, "cand_gen", None)
    stt = dict(getattr(cg, "last_stats", {}) or {})
    row["s1hp"] = {k: stt.get(k) for k in S1HP_KEYS}
    row["chosen_light_cell"] = ([list(c) for c in _light_cells_of(
        [tuple(o) for o in (row["chosen_bundle"] or [])])] or None)
    n_ops, n_rej = _can_apply_all(st, player, [tuple(tuple(x) for x in b) for b in row["bundles"]])
    row["n_ops_checked"] = int(n_ops)
    row["n_cand_reject"] = int(n_rej)
    row["n_light_cand"] = int(sum(len(_light_cells_of([tuple(o) for o in (b or [])]))
                                  for b in row["bundles"]))
    return row, stt


def run(out_path: str) -> int:
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    print(f"[s1hpw] env AZAI_CAND_LIGHT_S1HP={os.environ.get('AZAI_CAND_LIGHT_S1HP')!r} "
          f"CAND_MODE={os.environ.get('AZAI_CAND_MODE')} SEARCH={os.environ.get('AZAI_SEARCH')} "
          f"K={os.environ.get('AZAI_K')} steps_total={os.environ.get('AZAI_CAND_STEPS_TOTAL')} "
          f"ckpt={os.environ.get('AZAI_CKPT')}", flush=True)
    states = base._load_dp_states()
    mcts, _model, _feat = br.build_engine(seed=base.DPS[0][0], player=base.DPS[0][2])
    net_fn = mcts.net_fn
    rows = []
    for (seed, rnd, pl) in base.DPS:
        st = states[(seed, rnd, pl)]
        row, _stt = _one_dp(mcts, net_fn, st, pl)
        row.update(seed=int(seed), round=int(rnd))
        rows.append(row)
        s1 = row["s1hp"]
        print(f"  seed{seed}/r{rnd}/p{pl}: n_cand={len(row['bundles'])} "
              f"chosen={row['chosen_bundle']} light@chosen={row['chosen_light_cell']} "
              f"s1hp(h={s1.get('light_s1hp_h')} ms={s1.get('light_s1hp_ms')} "
              f"argmax={s1.get('light_s1hp_argmax')} changed={s1.get('light_s1hp_changed')}) "
              f"cand_reject={row['n_cand_reject']}/{row['n_ops_checked']}", flush=True)
    payload = dict(dps=[list(d) for d in base.DPS],
                   env={k: os.environ.get(k, "") for k in
                        ("AZAI_CAND_LIGHT_RULE", "AZAI_CAND_LIGHT_S1HP", "AZAI_CAND_MODE",
                         "AZAI_SEARCH", "AZAI_K", "AZAI_CAND_STEPS_TOTAL", "AZAI_MODE",
                         "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON", "AZAI_FLAT_ROLLOUT_MODE")},
                   rows=rows, smoke=[])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[s1hpw] -> {out_path}", flush=True)
    return 0


def diff(a_path: str, b_path: str, expect_diff: bool = False) -> int:
    """严格集合（= `probe_light_rule_wiring.STRICT_KEYS`）逐位对拍。"""
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  (AZAI_CAND_LIGHT_S1HP={A['env'].get('AZAI_CAND_LIGHT_S1HP')!r})")
    print(f"B = {b_path}  (AZAI_CAND_LIGHT_S1HP={B['env'].get('AZAI_CAND_LIGHT_S1HP')!r})")
    if len(A["rows"]) != len(B["rows"]):
        print(f"❌ 行数不同 {len(A['rows'])} vs {len(B['rows'])}")
        return 1
    n_diff = 0
    for ra, rb in zip(A["rows"], B["rows"]):
        d = [k for k in STRICT_KEYS if ra.get(k) != rb.get(k)]
        print(f"  seed={ra['seed']} r={ra['round']} p={ra['player']}: "
              f"{'同' if not d else '**不同**'}（严格 {len(STRICT_KEYS)} 字段，差异 {len(d)}：{d[:6]}）",
              flush=True)
        if d:
            for k in d[:6]:
                print(f"      {k}:\n        A={str(ra.get(k))[:140]}\n"
                      f"        B={str(rb.get(k))[:140]}")
        n_diff += len(d)
    same = (n_diff == 0)
    print()
    if expect_diff:
        print("✅ 期望**不同**：严格集合上确实有差异 ⇒ 接线是活的"
              if not same else
              "❌ 期望不同但逐位相同 ⇒ 接线没生效（或该批 dp 上 s1hp 与 posnet 恰好同格）")
        return 0 if not same else 1
    print("✅ 严格集合逐位相同（零影响）" if same else f"❌ 有 {n_diff} 个字段不同 ⇒ 破坏了默认路径")
    return 0 if same else 1


def report(off_path: str, on_path: str) -> int:
    """配对读数：落点变化率 / 单决策耗时 / can_apply / `light_s1hp_changed`。"""
    import numpy as np

    A = json.loads(Path(off_path).read_text(encoding="utf-8"))
    B = json.loads(Path(on_path).read_text(encoding="utf-8"))
    print(f"off = {off_path}（AZAI_CAND_LIGHT_S1HP={A['env'].get('AZAI_CAND_LIGHT_S1HP')!r}）")
    print(f"on  = {on_path}（AZAI_CAND_LIGHT_S1HP={B['env'].get('AZAI_CAND_LIGHT_S1HP')!r}）")
    rows = list(zip(A["rows"], B["rows"]))
    n = len(rows)
    ms, hs, nscored, holdhp, afail = [], [], [], [], []
    n_changed_argmax = 0
    n_pair_light = 0          # 两臂至少一个选中束里有闪电的 dp 数
    n_pair_light_diff = 0     # 其中落点（集合）不同的 dp 数
    n_cand_diff = 0
    n_chosen_diff = 0
    n_reject = n_ops = 0
    n_light_cand = 0
    n_changed_bad = 0
    print("\n  dp | posnet argmax → s1hp argmax | changed | ms | chosen 闪电落点 off → on")
    for (ra, rb) in rows:
        s = rb.get("s1hp") or {}
        bstats = rb.get("stats") or {}
        ostats = ra.get("stats") or {}
        ch = int(s.get("light_s1hp_changed") or 0)
        n_changed_argmax += ch
        if s.get("light_s1hp_ms") is not None:
            ms.append(float(s["light_s1hp_ms"]))
        if s.get("light_s1hp_h") is not None:
            hs.append(int(s["light_s1hp_h"]))
        nscored.append(int(s.get("light_s1hp_n_scored") or 0))
        holdhp.append(s.get("light_s1hp_hold_hp"))
        afail.append(int(s.get("light_s1hp_apply_fail") or 0))
        n_reject += int(rb.get("n_cand_reject") or 0)
        n_ops += int(rb.get("n_ops_checked") or 0)
        n_light_cand += int(rb.get("n_light_cand") or 0)
        n_cand_diff += int(ra.get("bundles") != rb.get("bundles"))
        n_chosen_diff += int(ra.get("chosen_bundle") != rb.get("chosen_bundle"))
        co = {tuple(c) for c in (ra.get("chosen_light_cell") or [])}
        cn = {tuple(c) for c in (rb.get("chosen_light_cell") or [])}
        if co or cn:
            n_pair_light += 1
            n_pair_light_diff += int(co != cn)
        # 自洽性：`light_s1hp_changed` 必须 ≡ (s1hp argmax ≠ posnet argmax)
        _pa, _am = bstats.get("light_argmax_posnet"), s.get("light_s1hp_argmax")
        n_changed_bad += int(ch != int(_pa != _am))
        print(f"  seed{ra['seed']}/r{ra['round']}/p{ra['player']} | "
              f"{_pa} → {s.get('light_s1hp_argmax')} | {ch} | "
              f"{s.get('light_s1hp_ms')} | {sorted(co)} → {sorted(cn)}")
    ms_a = np.asarray(ms, dtype=np.float64)
    _req_h = str(B["env"].get("AZAI_CAND_LIGHT_S1HP") or "").strip()
    req_h = int(_req_h) if _req_h.isdigit() else None
    print("\n[s1hpw] 冒烟读数：")
    checks = [
        ("统计字段 light_s1hp_h 恒 = 请求的 H", bool(hs) and set(hs) == {req_h},
         f"{sorted(set(hs))}（请求 {req_h}）"),
        ("`light_s1hp_changed` ≡ (s1hp argmax ≠ posnet argmax)", n_changed_bad == 0,
         f"不自洽 {n_changed_bad}/{n} dp"),
        ("落点 argmax 变化率（s1hp argmax ≠ posnet argmax）",
         n_changed_argmax > 0, f"{n_changed_argmax}/{n} dp"),
        ("**选中束**的闪电落点变化率（配对：至少一臂选了闪电的 dp）",
         n_pair_light_diff > 0, f"{n_pair_light_diff}/{n_pair_light} dp"),
        ("候选集 `bundles` 有变化的 dp", True, f"{n_cand_diff}/{n}（信息）"),
        ("**选中动作**有变化的 dp", True, f"{n_chosen_diff}/{n}（信息）"),
        ("候选全部 can_apply 通过", n_reject == 0, f"拒绝 {n_reject}/{n_ops} 条 op"),
        ("单决策 s1hp 耗时（ms）落在 70–150 区间",
         bool(ms) and 70.0 <= float(ms_a.mean()) <= 150.0,
         f"mean {ms_a.mean():.1f} / p50 {np.percentile(ms_a, 50):.1f} / "
         f"p95 {np.percentile(ms_a, 95):.1f} / max {ms_a.max():.1f}"),
        ("单决策 s1hp 耗时 < 400 ms（无 warning 阈值）", bool(ms) and float(ms_a.max()) < 400.0,
         f"max {ms_a.max():.1f} ms"),
        ("每决策打分的候选数（= clone 次数）", True,
         f"min {min(nscored)} max {max(nscored)} mean {np.mean(nscored):.1f}"),
        ("clone 上 can_apply 失败（helper meta.apply_fail）", sum(afail) == 0,
         f"合计 {sum(afail)}"),
        ("进 top-k 的闪电候选条数（on）", n_light_cand > 0, f"{n_light_cand} 条"),
    ]
    ok = True
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'} {name}（{detail}）")
        ok = ok and bool(passed)
    print(f"\n[s1hpw] {'✅ 全绿' if ok else '❌ 有失败项'}")
    return 0 if ok else 1


# ══════════════════════════════════════════════════════════════════════════
# B. 覆盖率诊断（`--coverage`）：A/B 的稀释到底是"阶段 2 把落点改掉了"、
#    "生成器压根没把 s1hp 落点放进候选"，还是"落点生效了但收益本来就小"？
#
# 为什么需要它：`docs/light_s1hp_wiring_20261117.md` §7 局限 3 —— s1hp 只影响
# **阶段 1 的格分值**（游标提议顺序 / top-k 排序），最终选中由**阶段 2** 的 flat
# rollout 重新打分决定；冒烟里已经出现过"s1hp argmax=(12,9) 但选中落点=(12,10)"。
# 完整 A/B 的 A 臂 stderr 里 `light_chosen_s1hp` 的覆盖率也远不是 100%。
#
# 量法：`collect_v3_full` 的 192 局真对局里挑出「闪电(21) 实际被选中」的决策点（≥60 个），
# 在**部署装配路径**上跑 off（现役）/ on（`AZAI_CAND_LIGHT_S1HP`）两臂，逐 dp 记：
#   · 候选里含闪电的候选条数 / **不同的闪电落点种数**（只有 1 种 ⇒ 阶段 2 无从改）；
#   · 每条候选的**阶段 2 分**、选中束的落点、s1hp/posnet/规则 三个基准落点；
#   · 分组读数：按座位、按 `s1hp argmax == 规则 argmax` 是否成立。
# ⚠️ 探针预算 ≠ 部署预算：`--phase2 cheap` 只是"能跑动"的便宜档；`--phase2 deploy`
#    才复刻 A/B 的 flat 参数（`rollouts=64 horizon=16 batch=32 random/opponent
#    decay(1.0,3.0) seed=53 share_prefix=1`）。两者都在 JSON 里逐条记录。
# ══════════════════════════════════════════════════════════════════════════
COV_DUMP_ROOT = ROOT / "training_history" / "collect_v3_full"
LIGHTNING_CH = 17

# phase-2 预算档（键 → env 名见 `_BUDGET_ENV`）
#   cheap  = 本文件 §1-3 一直在用的便宜档（rollouts=1 / idle ⇒ 与部署的差异**很大**）
#   deploy = `match_results/light_s1hp_vs_incumbent_ab_20261117` 里 A/B 臂的
#            `[unified] engine=flat rollouts=64 horizon=16 batch=32 rollout_mode=random
#             side=opponent prob=decay(1.0,3.0) rounds=49152 seed=53 share_prefix=1 k=48`
_BUDGET_ENV = dict(rollouts="AZAI_FLAT_ROLLOUTS", horizon="AZAI_FLAT_HORIZON",
                   batch="AZAI_FLAT_BATCH", mode="AZAI_FLAT_ROLLOUT_MODE",
                   side="AZAI_FLAT_RANDOM_SIDE", prob="AZAI_FLAT_PROB_MODE",
                   decay_c="AZAI_FLAT_DECAY_C", decay_k="AZAI_FLAT_DECAY_K",
                   seed="AZAI_FLAT_SEED", share_prefix="AZAI_FLAT_SHARE_PREFIX")
_COV_BUDGETS = {
    "cheap": dict(rollouts="1", horizon="16", batch="16", mode="idle", side="opponent",
                  prob="const", decay_c="0.6", decay_k="3.0", seed="0", share_prefix="0"),
    "deploy": dict(rollouts="64", horizon="16", batch="32", mode="random", side="opponent",
                   prob="decay", decay_c="1.0", decay_k="3.0", seed="53", share_prefix="1"),
}
# JSON 里要记录（= 事后能说清"这条读数用的什么预算"）的 env 白名单
_COV_ENV_KEYS = ("AZAI_CAND_LIGHT_S1HP", "AZAI_CAND_LIGHT_S1HP_TOPK", "AZAI_CAND_LIGHT_RULE",
                 "AZAI_CAND_MODE", "AZAI_SEARCH", "AZAI_K", "AZAI_CAND_STEPS_TOTAL",
                 "AZAI_MODE", "AZAI_FLAT_ROLLOUTS", "AZAI_FLAT_HORIZON", "AZAI_FLAT_BATCH",
                 "AZAI_FLAT_ROLLOUT_MODE", "AZAI_FLAT_RANDOM_SIDE", "AZAI_FLAT_PROB_MODE",
                 "AZAI_FLAT_DECAY_C", "AZAI_FLAT_DECAY_K", "AZAI_FLAT_SEED",
                 "AZAI_FLAT_SHARE_PREFIX", "AZAI_FLAT_ROUNDS", "AZAI_FLAT_EVAL", "AZAI_CKPT")


def _cov_pick_dps(dump_root: Path, n_want: int, cap_per_seed: int = 2) -> list[dict]:
    """从 `collect_v3_full` 的 replay 里挑「闪电实际被选中」的决策点。

    * 真相源 = `az_selfplay_seed<seed>.replay.json` 的 `steps[].op0/op1`（**逐回合实际
      下发的 op 列表**，就是 dump 里 `cands[].chosen.bundle` 的那一份；`--xcheck-files`
      会正面把两者对回去）；
    * 判据 = 该玩家的 op 列表里出现 `op_type == 21`（`USE_LIGHTNING_STORM`）；
    * 抽样 = 固定种子的 `random.Random(20261117)` 洗牌 + 每个 seed 最多 `cap_per_seed` 个，
      **跨 seed 轮流取** ⇒ 不集中在少数几局（也自然覆盖两个座位，自对弈每局两侧都落盘）。
    """
    import random

    seeds = sorted(int(p.name[len("az_selfplay_seed"):-len(".replay.json")])
                   for p in dump_root.glob("az_selfplay_seed*.replay.json"))
    if not seeds:
        raise SystemExit(f"{dump_root} 里没有 az_selfplay_seed*.replay.json")
    rng = random.Random(20261117)
    per_seed: dict[int, list] = {}
    n_all = 0
    for seed in seeds:
        items = _cov_light_items(dump_root, seed)
        n_all += len(items)
        if items:
            items = list(items)
            rng.shuffle(items)
            per_seed[seed] = items
    picked: list[dict] = []
    for _round in range(int(cap_per_seed)):
        for seed in seeds:
            lst = per_seed.get(seed) or []
            if not lst:
                continue
            picked.append(lst.pop())
            if len(picked) >= n_want:
                break
        if len(picked) >= n_want:
            break
    print(f"[cov] replay 里'闪电被选中'的决策点共 {n_all} 个（{len(per_seed)}/{len(seeds)} 局有），"
          f"本次抽 {len(picked)} 个（每局 ≤{cap_per_seed}）", flush=True)
    return picked


def _cov_load_states(dps: list[dict]) -> dict:
    """用 `counterfactual_probe.Replayer` 把每个 dp 的状态重放出来（只 clone，不改引擎）。"""
    import counterfactual_probe as cp

    cp.DATA = COV_DUMP_ROOT
    o = cp._engine()
    by_seed: dict[int, set] = {}
    for d in dps:
        by_seed.setdefault(int(d["seed"]), set()).add((int(d["round"]), int(d["player"])))
    states: dict = {}
    for seed, keys in sorted(by_seed.items()):
        rp = cp.Replayer(seed, o)
        for r, st, who in rp.states():
            pl = 0 if who == "p0" else 1
            if (int(r), int(pl)) in keys and (seed, int(r), pl) not in states:
                states[(seed, int(r), pl)] = st.clone()
    missing = [(d["seed"], d["round"], d["player"]) for d in dps
               if (d["seed"], d["round"], d["player"]) not in states]
    if missing:
        raise RuntimeError(f"重放里找不到 {len(missing)} 个 dp：{missing[:5]}")
    print(f"[cov] 重放完成：{len(by_seed)} 局 ⇒ {len(states)} 个 dp 状态", flush=True)
    return states


def _cov_state_summary(st, player: int) -> dict:
    """决策点摘要（与 dump `root_state` 同口径：[P0, P1]，`player` 视角的 cd）—— 只用来对拍。"""
    pl = int(player)
    return dict(
        round_index=int(st.round_index),
        coins=[int(st.coins[0]), int(st.coins[1])],
        cd_light=[int(st.weapon_cooldowns[0, 1]), int(st.weapon_cooldowns[1, 1])],
        n_towers=[len(st.towers_of(0)), len(st.towers_of(1))],
        n_ants=[len(st.ants_of(0)), len(st.ants_of(1))],
        base_hp=[int(st.bases[0].hp), int(st.bases[1].hp)],
        can_light=bool(int(st.weapon_cooldowns[pl, 1]) == 0 and int(st.coins[pl]) >= 90),
    )


def _cov_bases(st, player: int, net_out: dict) -> dict:
    """三个"落点基准"（**臂无关**，只算一次）：posnet / 规则 argmax + 闪电合法格。

    与生成器内部同源：`posnet` 用 `action_map[17]` 在 `make_position_masks(..., intent_decoding=False)[17]`
    上的 argmax；`rule` 用 `light_rule_vals`（= `AZAI_CAND_LIGHT_RULE=1` 的同一份实现）。
    ⚠️ 这是**只读**调用，不写 `unified_cand` 的任何状态；同一 dp 在 off/on 两臂共用这份基准。
    """
    import numpy as np
    from my_ai.az_intent.unified_cand import _ClassCells, light_rule_vals
    from my_ai.decoder import make_position_masks

    pmask = make_position_masks(st, int(player), intent_decoding=False)[LIGHTNING_CH]
    xs, ys = np.nonzero(pmask)
    if int(xs.size) == 0:
        return dict(n_legal=0, posnet=None, rule=None)
    am = net_out["action_map"]
    vals = am[LIGHTNING_CH][xs, ys].astype(np.float64)
    return dict(n_legal=int(xs.size),
                posnet=list(_ClassCells(xs, ys, vals).argmax_cell()),
                rule=list(_ClassCells(
                    xs, ys, light_rule_vals(st, int(player), xs, ys)).argmax_cell()))


def _cov_cells_of(bundle) -> list:
    return [(int(o[1]), int(o[2])) for o in (bundle or ()) if int(o[0]) == 21]


def _cov_lkey(rec: dict) -> tuple:
    """`(round, player, 闪电落点)`：dump 行与 replay 项之间的匹配键。

    只比**闪电那一格**、不比整条 bundle：dump 的 `cands[].chosen.bundle` 是**候选**的 op
    列表，replay 的 `op{player}` 是**实际下发**的 op 列表，两者可能差几条（候选里被
    `can_apply` 丢掉的 op 不会下发）⇒ 整条 bundle 严格匹配会假阴性。
    """
    cells = tuple(sorted((int(o[1]), int(o[2])) for o in rec["ops"] if int(o[0]) == 21))
    return (int(rec["round"]), int(rec["player"]), cells)


def _cov_one_dp(mcts, st, player: int, dp: dict, bases: dict) -> dict:
    """跑**一个决策**：记候选（含闪电的）落点 + 阶段 2 分 + 选中束 + 生成器读数。"""
    import numpy as np

    res = mcts.search(st.clone(), int(player))
    scores = getattr(mcts, "last_scores", None)
    sc = [float(v) for v in np.asarray(scores).ravel()] if scores is not None else []
    cg = getattr(mcts, "cand_gen", None)
    s1 = dict(getattr(cg, "light_s1hp", {}) or {})
    cands = []
    for i, b in enumerate(res.bundles):
        cells = _cov_cells_of(b)
        if not cells:
            continue
        cands.append(dict(cells=cells,
                          score=(sc[i] if i < len(sc) else None),
                          bundle=[[int(o[0]), int(o[1]), int(o[2])] for o in (b or ())],
                          size=len(b or ())))
    chosen_cells = _cov_cells_of(res.chosen_bundle)
    all_cells = sorted({c for c in cands for c in c["cells"]})
    row = dict(
        seed=int(dp["seed"]), round=int(dp["round"]), player=int(player),
        dp_ops=[list(o) for o in dp["ops"]],
        n_cand=len(res.bundles),
        n_light_cand=len(cands),
        cand_cells=all_cells,
        n_cell=len(all_cells),
        cands=cands,
        chosen_bundle=[[int(o[0]), int(o[1]), int(o[2])] for o in (res.chosen_bundle or ())],
        chosen_cells=chosen_cells,
        chosen_index=int(res.chosen_index),
        chosen_score=(sc[res.chosen_index] if 0 <= int(res.chosen_index) < len(sc) else None),
        s1hp=dict(argmax=s1.get("argmax"), posnet=s1.get("posnet_argmax"),
                  rule=s1.get("rule_argmax"), changed=s1.get("changed"),
                  h=s1.get("h"), ms=s1.get("ms"), n_scored=s1.get("n_scored"),
                  hold_hp=s1.get("hold_hp"), apply_fail=s1.get("apply_fail")),
        bases=dict(bases),
    )
    return row


def coverage_run(args) -> int:
    """`--coverage`：挑 dp → 重放 → off/on 两臂各跑一遍 → 落 JSON（报告用 `--report-cov`）。"""
    import torch
    torch.set_num_threads(1)
    import az_bridge_ai as br

    dump_root = Path(args.dump_root)
    dps = _cov_pick_dps(dump_root, int(args.n), int(args.cap_per_seed))
    states = _cov_load_states(dps)
    if int(args.xcheck_files) > 0:
        _cov_xcheck(dump_root, dps, states, int(args.xcheck_files))

    budget = _COV_BUDGETS[str(args.phase2)]
    print(f"[cov] phase2={args.phase2} budget={budget} K={args.k} "
          f"steps_total={args.steps_total} H={args.h} topk={args.topk}", flush=True)

    payload = dict(mode="coverage", dump_root=str(dump_root), phase2=str(args.phase2),
                   budget=dict(budget), k=int(args.k), steps_total=int(args.steps_total),
                   h=int(args.h), topk=int(args.topk),
                   dps=[dict(seed=d["seed"], round=d["round"], player=d["player"],
                             ops=[list(o) for o in d["ops"]]) for d in dps],
                   arms={}, env={})
    for tag, h in (("off", 0), ("on", int(args.h))):
        for k, v in budget.items():
            os.environ[_BUDGET_ENV[k]] = str(v)
        os.environ["AZAI_K"] = str(int(args.k))
        os.environ["AZAI_CAND_STEPS_TOTAL"] = str(int(args.steps_total))
        os.environ["AZAI_FLAT_ROUNDS"] = os.environ.get("AZAI_FLAT_ROUNDS", "39000")
        for env_name in ("AZAI_CAND_LIGHT_S1HP", "AZAI_CAND_LIGHT_S1HP_TOPK"):
            os.environ.pop(env_name, None)
        if h > 0:
            os.environ["AZAI_CAND_LIGHT_S1HP"] = str(int(h))
            os.environ["AZAI_CAND_LIGHT_S1HP_TOPK"] = str(int(args.topk))
        payload["env"][tag] = {k: os.environ.get(k, "") for k in _COV_ENV_KEYS}
        print(f"[cov] === 臂 {tag}：AZAI_CAND_LIGHT_S1HP="
              f"{os.environ.get('AZAI_CAND_LIGHT_S1HP', '')!r} "
              f"rollouts={os.environ.get('AZAI_FLAT_ROLLOUTS')} "
              f"mode={os.environ.get('AZAI_FLAT_ROLLOUT_MODE')} "
              f"side={os.environ.get('AZAI_FLAT_RANDOM_SIDE')} "
              f"prob={os.environ.get('AZAI_FLAT_PROB_MODE')} "
              f"decay=({os.environ.get('AZAI_FLAT_DECAY_C')},{os.environ.get('AZAI_FLAT_DECAY_K')}) "
              f"seed={os.environ.get('AZAI_FLAT_SEED')}", flush=True)
        mcts, _model, _feat = br.build_engine(seed=int(dps[0]["seed"]),
                                              player=int(dps[0]["player"]))
        rows = []
        t0 = __import__("time").time()
        for i, d in enumerate(dps):
            st = states[(d["seed"], d["round"], d["player"])]
            net_out = mcts.net_fn(st.clone(), int(d["player"]))
            bases = _cov_bases(st, int(d["player"]), net_out)
            row = _cov_one_dp(mcts, st, int(d["player"]), d, bases)
            rows.append(row)
            if (i + 1) % 10 == 0 or i + 1 == len(dps):
                print(f"  [{tag}] {i+1}/{len(dps)} 累计 {__import__('time').time()-t0:.0f}s "
                      f"(最后一 dp: n_cand={row['n_cand']} n_cell={row['n_cell']} "
                      f"chosen={row['chosen_cells']} argmax={row['s1hp']['argmax']})", flush=True)
        payload["arms"][tag] = rows
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[cov] -> {out}", flush=True)
    return 0


def _cov_xcheck(dump_root: Path, dps: list[dict], states: dict, n_files: int) -> int:
    """把"按 replay 挑出的 dp"对回**采集数据**（两层，都是硬对拍）。

    ① `ents.jsonl`（每决策一行，与 dump 的 `root_state` 同一时刻写出）：
       对**每个** dp 比 `hp_us / hp_opp / coins[2] / len(towers) / len(ants) / cd_light`。
    ② `--xcheck-files k > 0` 时额外扫 k 个 dump 文件（3 GB/个，慢，可选）：
       取该文件里 `cands[].chosen.bundle` 含 op 21 的行，用 `(round, player, ops)` 反查
       是哪一局（与 replay 的闪电决策集合做子集匹配），再把这些行与"按 replay 挑出的
       闪电 dp"对照 —— 证明两种"找 chosen"的方式指同一批决策点。
    """
    import collections

    # ── ① ents 逐 dp 对拍 ─────────────────────────────────────────────────
    need = collections.defaultdict(set)
    for d in dps:
        need[int(d["seed"])].add((int(d["round"]), int(d["player"])))
    rows = {}
    for seed, keys in need.items():
        p = dump_root / f"az_selfplay_seed{seed}.ents.jsonl"
        with open(p, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                e = json.loads(line)
                k = (int(e["round"]), int(e["player"]))
                if k in keys:
                    rows[(seed, k[0], k[1])] = e
    n_ok = 0
    bad = []
    for d in dps:
        key = (int(d["seed"]), int(d["round"]), int(d["player"]))
        e = rows.get(key)
        st = states[key]
        summ = _cov_state_summary(st, d["player"])
        pl = key[2]
        hp_us = summ["base_hp"][pl]
        hp_opp = summ["base_hp"][1 - pl]
        if e is None:
            bad.append((key, "缺 ents 行", None, None))
            continue
        conds = [
            int(e["hp_us"]) == hp_us,
            int(e["hp_opp"]) == hp_opp,
            [int(x) for x in e["coins"]] == summ["coins"],
            len(e["towers"]) == summ["n_towers"][0] + summ["n_towers"][1],
            len(e["ants"]) == summ["n_ants"][0] + summ["n_ants"][1],
            int(e["weapon_cd"][0][1]) == summ["cd_light"][0],
            int(e["weapon_cd"][1][1]) == summ["cd_light"][1],
        ]
        if all(conds):
            n_ok += 1
        else:
            bad.append((key, "字段不等", conds,
                        dict(hp_us=[hp_us, int(e["hp_us"])], hp_opp=[hp_opp, int(e["hp_opp"])],
                             coins=[summ["coins"], e["coins"]])))
    print(f"[cov] xcheck① ents：{n_ok}/{len(dps)} 个 dp 的 "
          f"hp_us/hp_opp/coins/towers/ants/cd_light 与采集行逐项相同"
          + ("" if not bad else f"；不一致 {bad[:3]}"), flush=True)
    rc = 0 if not bad else 1

    # ── ② （可选）扫 dump 的 `cands[].chosen` ───────────────────────────────
    if int(n_files) > 0:
        import re

        pat = re.compile(r'"round":\s*(\d+),\s*"player":\s*(\d+)')
        dump_rows = []
        files = sorted((dump_root / "dump").glob("*.jsonl"))[:int(n_files)]
        for f in files:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"kind": "decision"' not in line and '"kind":"decision"' not in line:
                        continue
                    if "[21," not in line:
                        continue
                    m = pat.search(line)
                    if not m:
                        continue
                    obj = json.loads(line)
                    ch = [c for c in (obj.get("cands") or []) if c.get("chosen")]
                    ops = [tuple(int(x) for x in o) for o in (ch[0]["bundle"] if ch else [])]
                    if any(o[0] == 21 for o in ops):
                        dump_rows.append(dict(file=f.name, round=int(m.group(1)),
                                              player=int(m.group(2)), ops=ops,
                                              root_state=obj.get("root_state") or {}))
            if dump_rows:
                break
        # 每行反查 `(round, player, 闪电落点)` 属于哪一（几）局 —— **逐行**查，不是整文件子集匹配：
        # 一个 dump 文件是一个进程写的，里面有多局（本次实测 12 局/文件、7568 个决策行）。
        if dump_rows:
            mapping: dict = {}
            for seed in _cov_all_light_seeds(dump_root):
                for x in _cov_light_items(dump_root, seed):
                    mapping.setdefault(_cov_lkey(x), set()).add(int(seed))
            n1 = n0 = nm = 0
            hit_seeds: set = set()
            miss = []
            for r in dump_rows:
                s = mapping.get(_cov_lkey(r), set())
                if len(s) == 1:
                    n1 += 1
                    hit_seeds |= s
                elif not s:
                    n0 += 1
                    miss.append((r["round"], r["player"], r["cells"]))
                else:
                    nm += 1
            print(f"[cov] xcheck② dump：{len(files)} 个文件里 {len(dump_rows)} 个"
                  f"'chosen 含闪电'的行；逐行反查到**唯一一局** {n1}/{len(dump_rows)}、"
                  f"查不到 {n0}、多局歧义 {nm}（涉及 {len(hit_seeds)} 局）"
                  + (f"；查不到的行 {miss[:3]}" if miss else ""), flush=True)
            rc = 0 if n0 == 0 else 1
    return rc


_COV_LIGHT_CACHE: dict = {}


def _cov_light_items(dump_root: Path, seed: int) -> list[dict]:
    """某一局 replay 里"闪电被选中"的决策点（`_cov_pick_dps` 的同一份口径，带缓存）。"""
    key = (str(dump_root), int(seed))
    if key in _COV_LIGHT_CACHE:
        return _COV_LIGHT_CACHE[key]
    j = json.loads((dump_root / f"az_selfplay_seed{int(seed)}.replay.json").read_text(
        encoding="utf-8"))
    items = []
    for s in j.get("steps", []):
        r = int(s["round"])
        for pl in (0, 1):
            ops = [(int(t), int(a0), int(a1)) for (t, a0, a1) in (s.get(f"op{pl}") or [])]
            if any(t == 21 for (t, _a0, _a1) in ops):
                items.append(dict(seed=int(seed), round=r, player=int(pl), ops=ops))
    _COV_LIGHT_CACHE[key] = items
    return items


def _cov_all_light_seeds(dump_root: Path) -> list[int]:
    return sorted(int(p.name[len("az_selfplay_seed"):-len(".replay.json")])
                  for p in dump_root.glob("az_selfplay_seed*.replay.json"))


def report_coverage(paths: list[str], rank_changed: bool = False) -> int:
    """读写数：覆盖率 / 候选落点种数 / 改后来源 / 分座位 / 分规则同异 / off 臂对照。

    `paths[0]` 是主口径（部署预算档优先），后面的只作旁证（打印同一套读数便于对照）。
    `rank_changed=True` 时额外对"落点被改掉"的 dp 重放 + 重算 s1hp Δ 表，
    报**改后落点在 Δ 降序里的名次**（回答"改后落点是不是随便挑的"）。
    """
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    for run in runs:
        _report_one(run)
        if rank_changed:
            _cov_rank_changed(run)
    return 0


def _cov_rank_changed(run: dict) -> None:
    """对**所有选了闪电**的 dp 重放 + 重算 s1hp Δ 表，回答两件事：

    ⑥a **Δ 最优率**：P(选中落点的 Δ == 该 dp 的最大 Δ)（**允许并列**）—— 覆盖率只认
        "== argmax 那一格"，而 Δ 表在顶部并列极多（wiring 文档 §4.5：5/11 dp 最大 Δ 并列），
        所以覆盖率会**低估**"落点有没有按 s1hp 生效"；这里给出更贴目标的读数。
    ⑥b 被改掉的 dp 逐条：改后落点在 Δ 降序里的名次、Δ 差、以及阶段 2 分差。
    """
    from my_ai.az_intent.light_s1hp import score_cells_s1hp_with_meta
    from my_ai.decoder import make_position_masks

    on = {(r["seed"], r["round"], r["player"]): r for r in run["arms"]["on"]}
    lit = [k for k, r in sorted(on.items()) if r["chosen_cells"]]
    if not lit:
        print("\n[rank] 没有'选了闪电'的 dp ⇒ 跳过 Δ 名次分析")
        return
    dps = [d for d in run["dps"]
           if (int(d["seed"]), int(d["round"]), int(d["player"])) in set(lit)]
    states = _cov_load_states(dps)
    n_opt = 0
    gap = {}
    changed = []
    for k in lit:
        r = on[k]
        st = states[k]
        pl = int(k[2])
        pmask = make_position_masks(st, pl, intent_decoding=False)[LIGHTNING_CH]
        d_by_cell, meta = score_cells_s1hp_with_meta(st, pl, pmask, horizon=int(run["h"]),
                                                     topk=int(run["topk"]))
        order = sorted(d_by_cell.items(), key=lambda kv: (-kv[1], kv[0]))
        keys = [c for c, _v in order]
        cell = (int(r["chosen_cells"][0][0]), int(r["chosen_cells"][0][1]))
        am = r["s1hp"].get("argmax")
        d_max = max(d_by_cell.values()) if d_by_cell else None
        d_ch = d_by_cell.get(cell)
        if d_max is not None and d_ch == d_max:
            n_opt += 1
        g = (None if (d_max is None or d_ch is None) else round(d_ch - d_max, 6))
        gap[g] = gap.get(g, 0) + 1
        if am is not None and cell != (int(am[0]), int(am[1])):
            rank = (keys.index(cell) + 1) if cell in keys else None
            am_ok = (keys[0] == (int(am[0]), int(am[1]))) if (keys and am is not None) else None
            changed.append((k, cell, d_ch, d_max, rank, len(keys), meta["n_scored"], am_ok))
    print(f"\n⑥a **Δ 最优率**：P(选中落点的 Δ == 该 dp 最大 Δ，允许并列) = "
          f"{n_opt}/{len(lit)} = {100.0*n_opt/max(len(lit),1):.1f}%"
          f"（Δ(选中)−Δ_max 分布 = {dict(sorted(gap.items(), key=lambda x: (x[0] is None, x[0]))) }）")
    print(f"⑥b 被改掉的 dp 逐条（{len(changed)} 个；重放重算 Δ 表，H={run['h']} "
          f"topk={run['topk']}）")
    for (k, cell, d_ch, d_max, rank, nk, nsc, am_ok) in changed:
        pos = (f"名次={rank}/{nk}" if rank is not None else "未打分(-inf)")
        dd = ("n/a" if (d_ch is None or d_max is None)
              else f"{d_ch - d_max:+.1f}")
        print(f"   seed{k[0]} r{k[1]} p{k[2]}: 改后落点={cell} Δ={d_ch} {pos}"
              f"（Δ(改后)−Δ_max={dd}；打分 {nsc} 格；重算 argmax 自洽={am_ok}）")


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} = {100.0 * a / b:.1f}%" if b else f"{a}/0 = n/a"


def _report_one(run: dict) -> None:
    import collections

    off = {(r["seed"], r["round"], r["player"]): r for r in run["arms"]["off"]}
    on = {(r["seed"], r["round"], r["player"]): r for r in run["arms"]["on"]}
    keys = sorted(off)
    budget = run["budget"]
    print("=" * 78)
    print(f"[cov] dump={run['dump_root']} phase2={run['phase2']} "
          f"K={run['k']} steps_total={run['steps_total']} H={run['h']} topk={run['topk']}")
    print(f"      phase2 预算 = rollouts {budget['rollouts']} / horizon {budget['horizon']} / "
          f"batch {budget['batch']} / mode {budget['mode']} / side {budget['side']} / "
          f"prob {budget['prob']}({budget['decay_c']},{budget['decay_k']}) / "
          f"seed {budget['seed']} / share_prefix {budget['share_prefix']}")
    print(f"      dp 数 = {len(keys)}（座位 p0 {sum(1 for k in keys if k[2]==0)} / "
          f"p1 {sum(1 for k in keys if k[2]==1)}；局数 = "
          f"{len({k[0] for k in keys})}）")

    # ── ① 门控（本决策到底有没有算 s1hp）────────────────────────────────────
    gate_on = [k for k in keys if (on[k]["s1hp"].get("argmax") is not None)]
    print(f"\n① 门控：on 臂算了 s1hp 的 dp {_pct(len(gate_on), len(keys))}"
          f"（其余 = 闪电不可放：cd>0 或 coins<90 ⇒ 这条干预在那一步根本没机会生效）")

    # ── ② 覆盖率（分母 = on 臂选中束里有闪电的 dp）──────────────────────────
    lit_on = [k for k in keys if on[k]["chosen_cells"]]
    hit_on = [k for k in lit_on
              if on[k]["s1hp"].get("argmax") is not None
              and tuple(on[k]["s1hp"]["argmax"]) in
              {(int(c[0]), int(c[1])) for c in on[k]["chosen_cells"]}]
    print(f"\n② 覆盖率（on 臂）：P(最终选中束的闪电落点 == s1hp argmax | 选了闪电) = "
          f"{_pct(len(hit_on), len(lit_on))}")
    n_eq_rule = sum(1 for k in gate_on if on[k]["s1hp"].get("rule") is not None
                    and tuple(on[k]["s1hp"]["argmax"]) == tuple(on[k]["s1hp"]["rule"]))
    n_eq_pos = sum(1 for k in gate_on if on[k]["s1hp"].get("posnet") is not None
                   and tuple(on[k]["s1hp"]["argmax"]) == tuple(on[k]["s1hp"]["posnet"]))
    print(f"   基准之间的关系（分母 = 门控开着的 {len(gate_on)} 个 dp）："
          f"s1hp argmax == 规则 argmax {_pct(n_eq_rule, len(gate_on))}；"
          f"== posnet argmax {_pct(n_eq_pos, len(gate_on))}")

    for label, fn in (("按座位", lambda k: f"seat{k[2]}"),
                      ("按 s1hp argmax 是否 == 规则 argmax",
                       lambda k: ("argmax==rule" if on[k]["s1hp"].get("argmax") is not None
                                  and on[k]["s1hp"].get("rule") is not None
                                  and tuple(on[k]["s1hp"]["argmax"])
                                  == tuple(on[k]["s1hp"]["rule"]) else "argmax!=rule"))):
        print(f"\n   {label}：")
        buckets = collections.defaultdict(lambda: [0, 0])   # [lit, hit]
        for k in lit_on:
            b = buckets[fn(k)]
            b[0] += 1
            b[1] += int(k in hit_on)
        for b in sorted(buckets):
            v = buckets[b]
            print(f"     {b}: 覆盖率 {_pct(v[1], v[0])}")

    # ── ③ 候选里到底有几种不同的闪电落点 ───────────────────────────────────
    for tag in ("on", "off"):
        rows = run["arms"][tag]
        lit = [r for r in rows if r["chosen_cells"] or r["n_light_cand"] > 0]
        dist = collections.Counter(r["n_cell"] for r in lit)
        one = sum(1 for r in lit if r["n_cell"] <= 1)
        nlc = [r["n_light_cand"] for r in lit]
        print(f"\n③ 候选落点种数（{tag} 臂；只看'候选里出现过闪电'的 {len(lit)} 个 dp）：")
        print(f"     n_cell 分布 = {dict(sorted(dist.items()))}；"
              f"只有 1 种落点 = {_pct(one, len(lit))}"
              f"（⇒ 阶段 2 **无从改**落点，覆盖率由阶段 1 决定；>1 种才是真在重评）")
        if nlc:
            print(f"     含闪电的候选条数 n_light_cand：均值 {sum(nlc)/len(nlc):.2f} / "
                  f"max {max(nlc)}（同一落点也可以有多条候选：闪电单独一条 + 闪电+建塔…）")

    # ── ④ 改后落点的来源 ───────────────────────────────────────────────────
    changed = [k for k in lit_on if k not in hit_on]
    src = collections.Counter()
    detail = []
    for k in changed:
        r = on[k]
        cell = (int(r["chosen_cells"][0][0]), int(r["chosen_cells"][0][1]))
        sp = r["s1hp"].get("posnet")
        sr = r["s1hp"].get("rule")
        if sr is not None and cell == tuple(sr):
            tag = "规则 argmax"
        elif sp is not None and cell == tuple(sp):
            tag = "posnet argmax"
        elif cell in {(int(c[0]), int(c[1])) for c in r["cand_cells"]}:
            tag = "其它候选落点"
        else:
            tag = "⚠️ 不在候选里"
        src[tag] += 1
        # 阶段 2 分的对照：选中束 vs "含 s1hp argmax 的候选"里最高分
        am = tuple(r["s1hp"]["argmax"]) if r["s1hp"].get("argmax") else None
        best_am = None
        for c in r["cands"]:
            if am is not None and am in {(int(x[0]), int(x[1])) for x in c["cells"]}:
                if c["score"] is not None and (best_am is None or c["score"] > best_am):
                    best_am = c["score"]
        detail.append((k, r["s1hp"].get("argmax"), cell, tag,
                       r["chosen_score"], best_am, r["n_cell"]))
    print(f"\n④ 落点被改掉的 dp = {_pct(len(changed), len(lit_on))}；来源：{dict(src)}")
    for (k, am, cell, tag, cs, bam, nc) in detail:
        d = ("n/a" if (cs is None or bam is None) else f"{cs - bam:+.4f}")
        print(f"     seed{k[0]} r{k[1]} p{k[2]}: argmax={am} → chosen={cell} [{tag}] "
              f"n_cell={nc} 阶段2分(选中−含argmax最高)={d}")

    # ── ⑤ off 臂对照（现役落点 = posnet；phase 2 自己会不会改落点）───────────
    lit_off = [k for k in keys if off[k]["chosen_cells"]]
    pos_off = [k for k in lit_off
               if off[k]["bases"].get("posnet") is not None
               and tuple(off[k]["bases"]["posnet"]) in
               {(int(c[0]), int(c[1])) for c in off[k]["chosen_cells"]}]
    rule_off = [k for k in lit_off
                if off[k]["bases"].get("rule") is not None
                and tuple(off[k]["bases"]["rule"]) in
                {(int(c[0]), int(c[1])) for c in off[k]["chosen_cells"]}]
    dist_off = collections.Counter(tuple(c) for k in lit_off for c in off[k]["chosen_cells"])
    print(f"\n⑤ off 臂（现役）对照：选中闪电 {_pct(len(lit_off), len(keys))}；"
          f"落点 == posnet argmax {_pct(len(pos_off), len(lit_off))}；"
          f"== 规则 argmax {_pct(len(rule_off), len(lit_off))}")
    print(f"     落点分布（off）：{dict(sorted(dist_off.items(), key=lambda x: -x[1]))}")
    dist_on = collections.Counter(tuple(c) for k in lit_on for c in on[k]["chosen_cells"])
    print(f"     落点分布（on ）：{dict(sorted(dist_on.items(), key=lambda x: -x[1]))}")
    print(f"     选了闪电的 dp 重叠：两臂都选 {len(set(lit_on) & set(lit_off))}；"
          f"只有 on 选 {len(set(lit_on) - set(lit_off))}；只有 off 选 "
          f"{len(set(lit_off) - set(lit_on))}")
    # 同一 dp 上"on 的落点 != off 的落点"的比例（干预有没有真的改变落点）
    both = [k for k in set(lit_on) & set(lit_off)]
    diff = [k for k in both if {(int(c[0]), int(c[1])) for c in on[k]["chosen_cells"]}
            != {(int(c[0]), int(c[1])) for c in off[k]["chosen_cells"]}]
    print(f"     两臂都选闪电的 dp 里，落点不同 = {_pct(len(diff), len(both))}")
    print("=" * 78)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--diff", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--report", nargs=2, default=None, metavar=("OFF", "ON"))
    ap.add_argument("--report-cov", nargs="+", default=None, metavar="JSON")
    ap.add_argument("--rank-changed", action="store_true",
                    help="配 `--report-cov`：对'落点被改掉'的 dp 重放重算 Δ 表，报名次")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--s1hp", type=int, default=None,
                    help="设 AZAI_CAND_LIGHT_S1HP=<H>（等价于环境里自己设）")
    # ── 覆盖率诊断（`--coverage`）──
    ap.add_argument("--coverage", action="store_true", help="覆盖率诊断：挑 dp + off/on 两臂")
    ap.add_argument("--dump-root", default=str(COV_DUMP_ROOT))
    ap.add_argument("--n", type=int, default=64, help="挑多少个'闪电被选中'的 dp")
    ap.add_argument("--cap-per-seed", type=int, default=2)
    ap.add_argument("--h", type=int, default=32, help="on 臂的 AZAI_CAND_LIGHT_S1HP")
    ap.add_argument("--topk", type=int, default=24)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--steps-total", type=int, default=1024)
    ap.add_argument("--phase2", choices=sorted(_COV_BUDGETS), default="cheap")
    ap.add_argument("--xcheck-files", type=int, default=0,
                    help="扫几个 dump 文件把挑出的 dp 对回 `cands[].chosen`（0=不查）")
    args = ap.parse_args()
    if args.report_cov:
        return report_coverage(args.report_cov, rank_changed=bool(args.rank_changed))
    if args.report:
        return report(args.report[0], args.report[1])
    if args.diff:
        return diff(args.diff[0], args.diff[1], expect_diff=args.expect_diff)
    if args.coverage:
        if not args.out:
            ap.error("--coverage 需要 --out <path>")
        return coverage_run(args)
    if not args.out:
        ap.error("要么 --out <path>，要么 --diff A B / --report OFF ON / --report-cov ... / --coverage")
    if args.s1hp is not None:
        os.environ["AZAI_CAND_LIGHT_S1HP"] = str(int(args.s1hp))
    return run(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
