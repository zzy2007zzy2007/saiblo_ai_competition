"""PPO v3 · **M1 冒烟**：`collect_game_policy` 端到端（真 C++ facade）+ 1 个 `update()`。

    D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/smoke_ppo_v3_m1.py
    ... --groups A          # 只跑 A（catalog，快）
    ... --groups B          # 只跑 B（s1hp，真位置层）
    ... --workers 8 --update-epochs 4

## A 组（快，`AZAI_PPO_V3_POS_SOURCE=catalog`）

* 串行采 **8 局**（seed 0..7）⇒ 每局决策数 / `class_hist(24)` / HOLD% / 耗时 / 单决策 p50·p95；
* **buffer 字段完整性**（10 列、dtype、`avail_mask[macro_id]` 全 True、`logp_old ≤ 0`、无 NaN）；
* **`logp_old` 可复算**（update 前用同一 policy 重算 64 行：`|Δ| < 1e-6` ⇒ 约束②的证据）；
* **`ratio@epoch0 == 1`**（`epochs=1, apply=False`）+ **float16 对照**（board 存 float16 会让它掉多少）；
* 并行骨架：同 8 个 seed 走 `collect_games_parallel(workers=8)`，与串行**逐位比对**；
* 1 个 `update(epochs=4)` ⇒ **30 个日志字段** + 逐项闸门 PASS/FAIL（设计 §7.3）。

## B 组（真，`AZAI_PPO_V3_POS_SOURCE=s1hp`）

* 采 **2 局**（seed 0,1），只测**耗时**（位置层 s1hp H=32 的真实成本）与正确性，不跑 update。

两组都报：每局决策数、`class_hist(24)`、HOLD%、每局耗时、单决策 p50/p95、
**非法/不可执行动作数（必须 0）**、`engine` 标签、buffer 字段完整性。

读数与结论写进 `docs/ppo_v3_m1_20261118.md`。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3 as P                              # noqa: E402
from my_ai.az_intent import ppo_v3_collect as C                      # noqa: E402
from my_ai.az_intent.ppo_v3 import (                                # noqa: E402
    BOARD_SHAPE, DEFAULT_CKPT, HOLD_CLS, NUM_CLASSES, PPOTrainer, Policy, REQUIRED_LOG_FIELDS,
    RolloutBuffer, aux_for_buffer, masked_log_softmax)
from my_ai.az_intent.ppo_v3_pos import (                            # noqa: E402
    POS_MAX_MS, POS_SOURCE_ENV, S1HP_H, class_semantics, engine_tag, pos_source)

OUT_DIR = _REPO_ROOT / "training_history" / "ppo_v3_m1_smoke"
GATE_EPS = 1e-6


# ─── 小工具 ────────────────────────────────────────────────────────────────
def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                              # noqa: BLE001
            pass


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q)) if xs else float("nan")


def _row_total(row: dict) -> float:
    return float(sum(row.get(k, 0.0) for k in ("t_avail", "t_encode", "t_forward",
                                               "t_aux", "t_pos", "t_engine")))


def _hist_str(hist) -> str:
    return " ".join(f"{i}:{int(v)}" for i, v in enumerate(hist) if int(v))


def _hist_top(hist, k: int = 6) -> str:
    pairs = sorted(((int(v), i) for i, v in enumerate(hist) if int(v)), reverse=True)[:k]
    return ", ".join(f"{class_semantics(i)}={v}" for v, i in pairs)


def report_game(tag: str, st: dict, rows: list[dict]) -> None:
    """每局一行 + class_hist + 单决策 p50/p95。"""
    totals = [_row_total(r) for r in rows]
    print(f"[{tag}] seed={st['seed']} 决策 {st['decisions']:>4} / 回合 {st['rounds']:>3} / "
          f"{'terminal' if st['terminal'] else '⛔TRUNCATED'} / hp {st['hp_final']} / "
          f"win={st['winner']} / HOLD {st['hold_pct']:5.1f}% / 非法 {st['illegal']} / "
          f"engine {st['engine']} / {st['wall_s']:6.2f}s "
          f"({1000 * st['wall_s'] / max(st['decisions'], 1):5.2f} ms/决策)", flush=True)
    print(f"[{tag}]   class_hist(24) = [{_hist_str(st['class_hist'])}]", flush=True)
    print(f"[{tag}]   决策最多: {_hist_top(st['class_hist'])}", flush=True)
    print(f"[{tag}]   单决策 p50 {1e3 * _pct(totals, 50):.2f} ms / p95 "
          f"{1e3 * _pct(totals, 95):.2f} ms / max {1e3 * max(totals):.2f} ms；"
          f"Σr_env seat0 {st['r_env_sum_seat0']:+.0f} seat1 {st['r_env_sum_seat1']:+.0f}"
          f"（望远镜 ⇒ 应 = ±终局差 {(st['hp_final'][0] - st['hp_final'][1]):+d}）", flush=True)


def report_timing(tag: str, stats: list[dict], rows: list[dict]) -> dict:
    """耗时分解：编码 / 前向 / aux / 位置(step_decision) / 引擎(apply) / advance_round。"""
    keys = ("encode", "forward", "aux", "pos", "engine", "avail", "advance")
    tot = {k: float(sum(s["t_sum"][k] for s in stats)) for k in keys}
    n = max(sum(s["decisions"] for s in stats), 1)
    denom = sum(tot.values())
    print(f"[{tag}] 耗时分解（{n} 决策，总 {denom:.2f}s）：", flush=True)
    for k in keys:
        print(f"[{tag}]   {k:>8}: {tot[k]:8.3f}s = {100.0 * tot[k] / max(denom, 1e-9):5.1f}% "
              f"⇒ {1e6 * tot[k] / n:7.0f} µs/决策", flush=True)
    return {k: {"s": tot[k], "us_per_decision": 1e6 * tot[k] / n,
                "share": tot[k] / max(denom, 1e-9)} for k in keys}


def check_buffer(tag: str, buf: RolloutBuffer) -> dict:
    """buffer 字段完整性（10 列 + dtype + 不变量）。返回读数 dict。"""
    cols = buf.tensors()
    want_dtype = {"board": torch.float32, "stats": torch.float32, "player": torch.int64,
                  "seat": torch.int64, "macro_id": torch.int64, "avail_mask": torch.bool,
                  "logp_old": torch.float32, "reward": torch.float64, "round": torch.int64,
                  "game_id": torch.int64, "q_center": torch.float64}
    problems: list[str] = []
    n = int(cols["reward"].shape[0])
    if set(cols) != set(RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS):
        problems.append(f"列不对：{sorted(cols)}")
    for k, dt in want_dtype.items():
        if cols[k].dtype != dt:
            problems.append(f"{k} dtype {cols[k].dtype} ≠ {dt}")
    if tuple(cols["board"].shape[1:]) != tuple(BOARD_SHAPE):
        problems.append(f"board 形状 {tuple(cols['board'].shape)} 不对")
    if int(cols["avail_mask"].shape[-1]) != NUM_CLASSES:
        problems.append(f"avail_mask 宽 {cols['avail_mask'].shape[-1]} ≠ 24")
    if not bool(cols["avail_mask"].gather(1, cols["macro_id"].view(-1, 1)).all()):
        problems.append("有行的 avail_mask[macro_id] 不是 True（B3 破）")
    if not bool(cols["avail_mask"][:, [HOLD_CLS]].any()):
        problems.append("HOLD 槽位不合法")
    if float(cols["logp_old"].max()) > 0.0 + 1e-9:
        problems.append(f"logp_old 有正值（max {float(cols['logp_old'].max()):.3e}）")
    for k in ("board", "stats", "logp_old", "reward"):
        if not bool(torch.isfinite(cols[k]).all()):
            problems.append(f"{k} 有 NaN/Inf")
    if int(cols["game_id"].max()) + 1 > len(set(cols["game_id"].tolist())):
        problems.append("game_id 不连续")
    print(f"[{tag}] buffer：{n} 行 × {len(cols)} 列；"
          f"{'✅ 字段完整/不变量全过' if not problems else '❌ ' + '; '.join(problems)}", flush=True)
    print(f"[{tag}]   列 = {list(cols)}", flush=True)
    n_av = cols["avail_mask"].sum(dim=1)
    print(f"[{tag}]   每决策可用类数：均值 {float(n_av.float().mean()):.2f} / 中位 "
          f"{float(n_av.float().median()):.0f} / max {int(n_av.max())}；"
          f"可用集只有 1 个类的决策 {int((n_av == 1).sum())}/{n} = "
          f"{100 * float((n_av == 1).float().mean()):.1f}%（无梯度、HOLD% 里的一大块）", flush=True)
    print(f"[{tag}]   board {tuple(cols['board'].shape)} {cols['board'].dtype} / "
          f"stats {tuple(cols['stats'].shape)} / avail {tuple(cols['avail_mask'].shape)} / "
          f"logp_old [{float(cols['logp_old'].min()):.3f}, {float(cols['logp_old'].max()):.3f}] / "
          f"reward {float(cols['reward'].abs().sum()):.1f}(Σ|r|) / "
          f"{cols['board'].numel() * 4 / 1e6:.1f} MB(board float32)", flush=True)
    return {"n": n, "problems": problems, "board_mb": cols["board"].numel() * 4 / 1e6}


def check_logp_recompute(tag: str, pol: Policy, buf: RolloutBuffer, *, k: int = 64,
                         seed: int = 0) -> dict:
    """**约束②的证据**：用同一 policy（**eval 模式**）重算 rollout 时的 `logp_old`（`|Δ| < 1e-6`）。

    同时量化"**train 模式**"的破坏：骨干是 BatchNorm（`posnet_A_k5_m32.pt`：`no_bn=False`）⇒
    train 模式下 BN 用**本 batch 的统计量**，单样本前向 ≠ 64 样本前向 ⇒ logp 差 **~2e-2**，
    `ratio@epoch0` 必挂。这就是 `collect_game_policy` 强制 `policy.eval()` 的理由（M1 抓到的真 bug）。
    """
    import copy

    cols = buf.tensors()
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(int(cols["reward"].shape[0]), generator=g)[: int(k)]
    board, stats = cols["board"][idx], cols["stats"][idx]
    avail, mid = cols["avail_mask"][idx], cols["macro_id"][idx]
    stored = cols["logp_old"][idx]

    pol_eval = copy.deepcopy(pol).eval()
    pol_train = copy.deepcopy(pol).train()          # 深拷贝：不污染真 policy 的 BN running stats

    def batch_logp(p: Policy) -> torch.Tensor:
        with torch.no_grad():
            lp = masked_log_softmax(p({"board": board, "stats": stats}), avail)
        return lp.gather(1, mid.view(-1, 1)).squeeze(1)

    def single_logp(p: Policy) -> torch.Tensor:
        out = []
        with torch.no_grad():
            for i in range(int(board.shape[0])):
                lp = masked_log_softmax(p({"board": board[i], "stats": stats[i]}).view(1, -1),
                                        avail[i].view(1, -1))
                out.append(float(lp[0, int(mid[i])]))
        return torch.as_tensor(out)

    d_batch_eval = float((batch_logp(pol_eval) - stored).abs().max())
    d_single_eval = float((single_logp(pol_eval) - stored).abs().max())
    d_batch_train = float((batch_logp(pol_train) - stored).abs().max())
    d_single_train = float((single_logp(pol_train) - stored).abs().max())
    print(f"[{tag}] logp_old 可复算（{int(k)} 行随机抽样，|Δ| 对照表）：", flush=True)
    print(f"[{tag}]   eval  模式 batch-{int(k)} 前向 : {d_batch_eval:.3e} "
          f"{'✅ <1e-6' if d_batch_eval < 1e-6 else '❌'}", flush=True)
    print(f"[{tag}]   eval  模式 单样本 ×{int(k)}   : {d_single_eval:.3e} "
          f"{'✅ <1e-6' if d_single_eval < 1e-6 else '❌'}", flush=True)
    print(f"[{tag}]   train 模式 batch-{int(k)} 前向 : {d_batch_train:.3e}"
          f"{'（✅）' if d_batch_train < 1e-6 else ' ❌ BN 用 batch 统计量 ⇒ 与 rollout 不同一套归一化'}", flush=True)
    print(f"[{tag}]   train 模式 单样本 ×{int(k)}   : {d_single_train:.3e}"
          f"{'（✅）' if d_single_train < 1e-6 else ' ❌ 同上'}", flush=True)
    return {"eval_batch": d_batch_eval, "eval_single": d_single_eval,
            "train_batch": d_batch_train, "train_single": d_single_train}


def check_float16(tag: str, trainer: PPOTrainer, buf: RolloutBuffer, aux, *,
                  epochs: int = 1, minibatch: int = 2048) -> dict[str, float]:
    """⚠️ 对照：把 board 存成 float16（AZ 管线的做法）⇒ `ratio@epoch0` 会掉多少。

    float32 的原样列必须 <1e-6；float16 往返是**有损**的 ⇒ 同一 policy 重算的 logits 会漂。
    这是"为什么 M1 的 buffer 必须存 float32"的实证（不是风格问题）。
    """
    out: dict[str, float] = {}
    cols = buf.tensors()
    log32 = trainer.update(buf, epochs=epochs, minibatch=minibatch, apply=False, aux=aux)
    buf16 = RolloutBuffer.from_arrays({**cols, "board": cols["board"].half().float()})
    log16 = trainer.update(buf16, epochs=epochs, minibatch=minibatch, apply=False, aux=aux)
    drop = float((cols["board"] - cols["board"].half().float()).abs().max())
    out = {"ratio_dev_max_float32": float(log32["ratio_dev_max"]),
           "ratio_dev_max_float16": float(log16["ratio_dev_max"]),
           "board_fp16_roundtrip_max": drop}
    print(f"[{tag}] epoch0 ratio（不 step）：float32 列 max|ratio−1| = {log32['ratio_dev_max']:.3e} "
          f"{'✅' if log32['ratio_dev_max'] < GATE_EPS else '❌'}；"
          f"float16 列 = {log16['ratio_dev_max']:.3e} "
          f"{'✅（也能过）' if log16['ratio_dev_max'] < GATE_EPS else '❌ 过不了 1e-6'}"
          f"；board fp16 往返 max|Δ| = {drop:.2e}", flush=True)
    return out


def check_aux_consistency(tag: str, buf: RolloutBuffer, rows: list[dict]) -> float:
    """采集时**逐决策**算的 `r_eff` 与 `update()` 里 `aux_for_buffer` 的结果是否一致。"""
    cols = buf.tensors()
    r_eff2, st = aux_for_buffer(cols["reward"].double(), cols["stats"], cols["avail_mask"],
                                cols["macro_id"])
    d = float(np.abs(r_eff2.numpy() - np.asarray([r["r_eff"] for r in rows])).max())
    print(f"[{tag}] aux 一致性（采集 r_eff vs update 的 aux_for_buffer）：max|Δ| = {d:.2e}"
          f"；Σ|aux| {st['aux_abs_sum']:.4f} / Σ|r| {st['r_abs_sum']:.1f} = "
          f"{st['aux_over_r']:.4f}（报警线 = 1.0）", flush=True)
    return d


# ─── 闸门（设计 §7.3 + §7.2.2） ─────────────────────────────────────────────
def gates(log: dict, epoch0_ratio_dev: float, illegal: int, hold_pct: float,
          n_avail_rejected: int = 0) -> list[dict]:
    g: list[dict] = [
        {"gate": "ratio@epoch0 == 1 ±1e-6", "value": epoch0_ratio_dev, "thr": f"<{GATE_EPS}",
         "pass": bool(epoch0_ratio_dev < GATE_EPS)},
        {"gate": "clip_frac < 0.2", "value": float(log["clip_frac"]), "thr": "<0.2",
         "pass": bool(float(log["clip_frac"]) < 0.2)},
        {"gate": "approx_kl < 0.02", "value": float(log["approx_kl"]), "thr": "<0.02",
         "pass": bool(float(log["approx_kl"]) < 0.02)},
        {"gate": "ratio_p99 < 3.0", "value": float(log["ratio_p99"]), "thr": "<3.0",
         "pass": bool(float(log["ratio_p99"]) < 3.0)},
        {"gate": "entropy > 0.3 nats", "value": float(log["entropy"]), "thr": ">0.3",
         "pass": bool(float(log["entropy"]) > 0.3)},
        {"gate": "decoder 一致率 = 100%", "value": int(illegal), "thr": "===0 非法",
         "pass": bool(illegal == 0 and n_avail_rejected == 0)},
        {"gate": "explained_var > 0.3 / R²_residual > 0.10", "value": None,
         "thr": "仅启用基线时", "pass": None},
        {"gate": "HOLD% ≤ 基线+10pp", "value": float(hold_pct), "thr": "无基线（M1 只记录）",
         "pass": None},
    ]
    return g


def print_gates(tag: str, gs: list[dict]) -> None:
    print(f"[{tag}] 闸门（设计 §7.3）：", flush=True)
    for g in gs:
        mark = "N/A " if g["pass"] is None else ("PASS" if g["pass"] else "FAIL")
        val = "" if g["value"] is None else f" = {g['value']:.4g}"
        print(f"[{tag}]   [{mark}] {g['gate']:<42} 实测{val}".ljust(96)
              + f"阈值 {g['thr']}", flush=True)


def print_log_fields(tag: str, log: dict) -> None:
    missing = [k for k in REQUIRED_LOG_FIELDS if k not in log]
    print(f"[{tag}] update() 日志字段 {len(REQUIRED_LOG_FIELDS)} 个"
          f"{'（全齐 ✅）' if not missing else f'（缺 {missing} ❌）'}：", flush=True)
    for i, k in enumerate(REQUIRED_LOG_FIELDS, 1):
        v = log.get(k)
        vs = f"{v:.6g}" if isinstance(v, float) else str(v)
        print(f"[{tag}]   {i:>2}. {k:<22} = {vs}", flush=True)
    extra = [k for k in log if k not in REQUIRED_LOG_FIELDS]
    if extra:
        print(f"[{tag}]   （另有额外字段：{ {k: log[k] for k in extra} }）", flush=True)


# ─── A 组 ───────────────────────────────────────────────────────────────────
def run_group_a(args: argparse.Namespace, out: dict) -> dict:
    os.environ[POS_SOURCE_ENV] = "catalog"
    seeds = list(range(int(args.games_a)))
    print(f"\n{'=' * 100}\n[A] POS_SOURCE=catalog；{len(seeds)} 局串行采集 + 1 个 update"
          f"（epochs={args.update_epochs}, minibatch={args.minibatch}）；"
          f"aux λ = {P.aux_lambda()}；S1HP_H={S1HP_H}\n{'=' * 100}", flush=True)
    pol = Policy(ckpt_path=args.ckpt, warm_start=True, seed=0)
    pol.eval()      # ⚠️ BatchNorm：rollout / 复算 / update 必须同一模式（train 下 logp_old 差 2e-2）
    print(f"[A] policy：{pol.param_counts()}；head_stats={pol.head_stats}；"
          f"M={pol.n_macro}；POS_SOURCE={pos_source()}；mode={'eval' if not pol.training else 'train'}"
          f"；BN = {any('running_mean' in k for k in pol.state_dict())}", flush=True)

    t0 = time.perf_counter()
    rows: list[dict] = []
    stats: list[dict] = []
    fps: list[dict] = []
    for i, seed in enumerate(seeds):
        st: dict = {}
        g_rows = C.collect_game_policy(pol, seed, game_id=i, stats_out=st, feat=C.default_feat())
        report_game("A", st, g_rows)
        stats.append(st)
        fps.append(C.buffer_fingerprint(g_rows))
        rows.extend(g_rows)
        gc.collect()
    wall_seq = time.perf_counter() - t0
    n_dec = sum(s["decisions"] for s in stats)
    print(f"[A] 串行 {len(seeds)} 局合计 {n_dec} 决策 / {wall_seq:.1f}s "
          f"= {n_dec / wall_seq:.0f} 决策/秒；engine 标签 = "
          f"{sorted({s['engine'] for s in stats})}", flush=True)
    timing = report_timing("A", stats, rows)

    buf = C.rows_to_buffer(rows)
    info = check_buffer("A", buf)
    d_logp = check_logp_recompute("A", pol, buf)
    d_aux = check_aux_consistency("A", buf, rows)
    C.save_buffer(buf, OUT_DIR / "buffer_A_catalog.pt")
    payload_path = OUT_DIR / "policy_payload.pt"       # **update 之前**存（并行要复现同一批 rollout）
    torch.save(C.policy_to_payload(pol, ckpt_path=args.ckpt), payload_path)
    del rows
    gc.collect()

    # ① epoch0（不 step）+ float16 对照 ② 真 update
    aux = C.resolve_aux()
    aux.note and print(f"[A] aux：{aux.note}（λ={aux.lam}）", flush=True)
    trainer = PPOTrainer(pol, seed=7)
    fp16 = check_float16("A", trainer, buf, aux, minibatch=int(args.minibatch))
    t1 = time.perf_counter()
    log = trainer.update(buf, epochs=int(args.update_epochs), minibatch=int(args.minibatch),
                         aux=aux, engine="cpp_native")
    wall_upd = time.perf_counter() - t1
    print(f"[A] update(epochs={args.update_epochs}) 用 {wall_upd:.1f}s"
          f"（{n_dec / wall_upd:.0f} 决策/秒）", flush=True)
    print_log_fields("A", log)
    hold_pct = 100.0 * sum(s["hold"] for s in stats) / max(n_dec, 1)
    gs = gates(log, fp16["ratio_dev_max_float32"], sum(s["illegal"] for s in stats), hold_pct)
    print_gates("A", gs)
    print(f"[A] 座位诊断（§7.2.2）：A_mean seat0 {log['adv_mean_seat0']:+.3f} / seat1 "
          f"{log['adv_mean_seat1']:+.3f} ⇒ 符号相反 = {log.get('seat_sign_opposite')}；"
          f"n {log['n_seat0']}/{log['n_seat1']}（imbalance {100 * log['seat_imbalance']:.2f}% < 5%）；"
          f"A_std {log['adv_std_seat0']:.3f}/{log['adv_std_seat1']:.3f}；"
          f"含 aux 的同号 = {log.get('seat_eff_same_sign')}", flush=True)

    # ③ 并行骨架（同 seeds，workers）：与串行逐位比对
    t2 = time.perf_counter()
    par_rows: list[dict] = []
    par_kw = {"rows_out": par_rows} if args.par_rows_out else {}
    buf_par, par_stats = C.collect_games_parallel(payload_path, seeds, int(args.workers), **par_kw)
    wall_par = time.perf_counter() - t2
    par_fps = []
    off = 0
    for st in par_stats:
        n = st["decisions"]
        par_fps.append(C.buffer_fingerprint(par_rows[off:off + n]))
        off += n
        gc.collect()
    same = comp = 0
    devs: list[float] = []
    for a, b in zip(fps, par_fps):
        same += int(a["board_stats_hash"] == b["board_stats_hash"])
        comp += int(a["cls"] == b["cls"] and a["round"] == b["round"] and a["r_env"] == b["r_env"])
        if len(a["logp"]) == len(b["logp"]):
            devs.append(float(np.abs(np.asarray(a["logp"]) - np.asarray(b["logp"])).max()))
    dl = max(devs) if devs else float("nan")
    n_ok = sum(1 for d in devs if d < 1e-6)
    print(f"[A] 并行骨架：workers={args.workers}，{len(seeds)} 局 wall {wall_par:.1f}s"
          f"（含 spawn 冷启动）⇒ {sum(s['decisions'] for s in par_stats) / wall_par:.0f} 决策/秒；"
          f"与串行逐位比对：board+stats sha256 相同 {same}/{len(seeds)}、"
          f"cls+round+r_env 相同 {comp}/{len(seeds)}、logp max|Δ| {dl:.1e}（<1e-6 的局 "
          f"{n_ok}/{len(devs)}）", flush=True)
    print(f"[A] 并行 buffer n = {len(buf_par)}；engine = {sorted({s['engine'] for s in par_stats})}",
          flush=True)
    del par_rows, buf_par
    gc.collect()

    out["A"] = {"games": stats, "timing": timing, "buffer": info, "logp_recompute": d_logp,
                "aux_consistency": d_aux, "float16": fp16, "log": log, "gates": gs,
                "hold_pct": hold_pct, "wall_seq": wall_seq, "wall_update": wall_upd,
                "wall_par": wall_par, "decisions": n_dec,
                "parallel_match": {"hash": f"{same}/{len(seeds)}", "exact": f"{comp}/{len(seeds)}",
                                   "logp_maxdev": dl}}
    return out["A"]


# ─── B 组 ───────────────────────────────────────────────────────────────────
def run_group_b(args: argparse.Namespace, out: dict) -> dict:
    os.environ[POS_SOURCE_ENV] = "s1hp"
    seeds = list(range(int(args.games_b)))
    print(f"\n{'=' * 100}\n[B] POS_SOURCE=s1hp（真位置层）；{len(seeds)} 局；S1HP_H={S1HP_H}；"
          f"单次位置层上限 {POS_MAX_MS:.0f} ms"
          f"\n{'=' * 100}", flush=True)
    pol = Policy(ckpt_path=args.ckpt, warm_start=True, seed=0)
    pol.eval()      # ⚠️ BatchNorm：采集必须 eval（见 A 组的 train/eval 对照）
    rows: list[dict] = []
    stats: list[dict] = []
    t0 = time.perf_counter()
    for i, seed in enumerate(seeds):
        st: dict = {}
        g_rows = C.collect_game_policy(pol, seed, game_id=i, stats_out=st, feat=C.default_feat())
        report_game("B", st, g_rows)
        stats.append(st)
        rows.extend(g_rows)
        gc.collect()
    wall = time.perf_counter() - t0
    n_dec = sum(s["decisions"] for s in stats)
    print(f"[B] {len(seeds)} 局合计 {n_dec} 决策 / {wall:.1f}s = {n_dec / wall:.2f} 决策/秒"
          f"（s1hp 只在采到类 0/17 时才算）", flush=True)
    timing = report_timing("B", stats, rows)
    buf = C.rows_to_buffer(rows)
    info = check_buffer("B", buf)
    C.save_buffer(buf, OUT_DIR / "buffer_B_s1hp.pt")
    print(f"[B] 位置层调用次数 = 类0 {sum(s['class_hist'][0] for s in stats)} + "
          f"类17 {sum(s['class_hist'][17] for s in stats)} = "
          f"{sum(s['class_hist'][0] + s['class_hist'][17] for s in stats)} 次"
          f"（每次 ~107/67 ms ⇒ 位置层是唯一的大头）", flush=True)
    out["B"] = {"games": stats, "timing": timing, "buffer": info, "wall": wall,
                "decisions": n_dec}
    return out["B"]


# ─── 并行骨架的吞吐（M2 开工条件：每局耗时到底可不可接受） ──────────────────
def run_scale_probe(args: argparse.Namespace, out: dict) -> dict:
    """串行 vs `workers` 并行的**稳态吞吐**（同 seed 集，排除 spawn 冷启动的干扰）。

    M1 冒烟里的"8 局/8 workers wall 17.8s"含有 ~10s 的 spawn+import 冷启动 ⇒ 不能直接当成
    并行吞吐。这里用 `N` 局摊薄冷启动，并同时报"pool 内时间"（含冷启动）与"总 wall"。
    """
    os.environ[POS_SOURCE_ENV] = "catalog"
    n = int(args.scale_games)
    seeds = [1000 + i for i in range(n)]
    print(f"\n{'=' * 100}\n[S] 吞吐探针：catalog；串行 {n} 局 vs {args.workers} workers {n} 局"
          f"\n{'=' * 100}", flush=True)
    pol = Policy(ckpt_path=args.ckpt, warm_start=True, seed=0).eval()
    t0 = time.perf_counter()
    rows = 0
    for i, seed in enumerate(seeds):
        rows += len(C.collect_game_policy(pol, seed, game_id=i))
    t_ser = time.perf_counter() - t0
    payload_path = OUT_DIR / "policy_payload_scale.pt"
    torch.save(C.policy_to_payload(pol, ckpt_path=args.ckpt), payload_path)
    gc.collect()
    t1 = time.perf_counter()
    buf, pstats = C.collect_games_parallel(payload_path, seeds, int(args.workers))
    t_par_total = time.perf_counter() - t1
    n_par = len(buf)
    print(f"[S] 串行：{n} 局 {rows} 决策 / {t_ser:.1f}s = {rows / t_ser:.0f} 决策/秒"
          f"（{1000 * t_ser / n:.0f} ms/局）", flush=True)
    print(f"[S] 并行 {args.workers} workers：{n} 局 {n_par} 决策 / {t_par_total:.1f}s = "
          f"{n_par / t_par_total:.0f} 决策/秒（{1000 * t_par_total / n:.0f} ms/局，含冷启动）"
          f" ⇒ 加速 {t_ser / t_par_total:.2f}×", flush=True)
    out.setdefault("S", {})["scale"] = {"n": n, "serial_s": t_ser, "par_s": t_par_total,
                                        "serial_dps": rows / t_ser,
                                        "par_dps": n_par / t_par_total,
                                        "speedup": t_ser / t_par_total}
    del buf
    gc.collect()
    return out["S"]["scale"]


# ─── main ──────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 · M1 冒烟（采集 + 1 个 update）")
    ap.add_argument("--groups", default="AB", help="A= catalog 快组；B= s1hp 真组")
    ap.add_argument("--games-a", type=int, default=8)
    ap.add_argument("--games-b", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8, help="并行骨架校验用（≤8）")
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default="", help="报告 JSON 路径（默认 training_history/...）")
    ap.add_argument("--no-par-rows", action="store_true", help="并行骨架不回传 rows（省内存）")
    ap.add_argument("--scale-games", type=int, default=0,
                    help=">0 时额外跑吞吐探针（串行 N 局 vs workers 并行 N 局）")
    args = ap.parse_args(argv)
    args.par_rows_out = not args.no_par_rows
    torch.set_num_threads(1)
    _utf8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = str(args.groups).upper()
    print(f"[M1] PPO v3 冒烟 | groups={groups} | ckpt={Path(args.ckpt).name} | "
          f"aux λ={P.aux_lambda()} | torch {torch.__version__} threads=1", flush=True)
    out: dict = {"meta": {"groups": groups, "ckpt": str(args.ckpt), "aux_lambda": P.aux_lambda(),
                          "torch": torch.__version__, "pos_source": pos_source()}}
    t_all = time.perf_counter()
    if "A" in groups:
        run_group_a(args, out)
    if "B" in groups:
        run_group_b(args, out)
    if int(args.scale_games) > 0:
        run_scale_probe(args, out)
    out["meta"]["wall_total_s"] = time.perf_counter() - t_all
    path = Path(args.out) if args.out else OUT_DIR / "report_m1.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print(f"\n[M1] 报告 → {path}；总 {out['meta']['wall_total_s']:.1f}s", flush=True)
    hard = [g for g in out.get("A", {}).get("gates", []) if g["pass"] is False]
    if hard:
        print(f"[M1] ⛔ 有闸门 FAIL：{[g['gate'] for g in hard]}", flush=True)
        return 1
    print("[M1] ✅ 冒烟结束（无 FAIL 闸门）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
