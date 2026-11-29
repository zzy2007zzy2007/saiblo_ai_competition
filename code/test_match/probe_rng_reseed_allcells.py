# -*- coding: utf-8 -*-
"""**全格穷举版 RNG 重掷探针**——「建塔/闪电的位置到底有没有信号」的第二次回答。

上游
----
* 计划（规格来源）：`docs/plan_posnet_retrain_20261115.md` §1/§2；
* 上一版探针：`code/test_match/probe_rng_reseed.py`（本脚本**复用**它的引擎引导 / `Replayer` /
  `legal_cells` / `rollout` / `derive_rng_state` / `load_models`，一行逻辑都不复制）；
* 上一版结论：`docs/rng_reseed_probe_20261115.md`（「建塔 σ_between_corr ≈ 0、spread 1.17 HP ⇒ 没信号」）；
* 本版结论：`docs/rng_reseed_allcells_20261115.md`。

为什么必须重跑
--------------
上一版每类只抽 **12/16 格**（建塔 = posnet top-6 + 均匀抽样 6 ⇒ 12/33；闪电 = top-8 + 抽样 8 ⇒ 16/271）。
抽样会**系统性低估**两个量：

1. `max−min`（spread）随样本量单调上升 ⇒ 12 个点的极差天然比 33/271 个点小；
2. 若价值集中在少数**热点格**（路口/封锁点/矿区），均匀抽样大概率抽不到尾部，
   连 `σ_between` 都被低估。

而我们真正关心的是「**能不能挑中最好的那一格**」= **尾部**问题 ⇒ 必须穷举**全合法格**。

本版口径（与上一版逐项对齐，只改「格集合」）
--------------------------------------------
* **决策点**：沿用上一版 4 个（round 155/202/244/280，p0/p1 交替），由
  `training_history/collect_v3_full/*.replay.json` 逐回合 replay 得到，`dp_id` 完全一致；
* **格 = 该决策点该类的全部合法格**：`legal_cells()`（`make_position_masks` + 引擎 dry-run 复核），
  **不抽样**。⚠️ 实测建塔合法格只有 **33** 个（= `HIGHLAND_CELLS[player]`，规则上塔只能建在高地，
  不是任务书估的 ~300），闪电 = 271 个非 VOID 格；
* **K=16 条流**，`paired` 臂：同一个 `k` 的**所有格共用同一条** RNG 流，HOLD 基线也共用
  （Δ = hp(cell,k) − hp(HOLD,k)）；
* **视界**：H=16/32/64/**终局** 全部落盘（`rollout` 一次推进到终局，四个视界是**同一个 rollout 的副产品**，
  分析重点看 **H=32** 与 **终局**）；
* 重掷 `s = blake2b(dp_id|k) & (2⁴⁸−1)`；落子后双方一律 HOLD（= `quiet_value` 的安静 rollout 口径）。

必须输出的读数（`--mode analyze` 的 report.txt 里逐个成表）
-----------------------------------------------------------
A 全格 spread（终局 / H=32）+ 值分布分位（p50/p90/p99/max）／B 集中度（多少个格落在「最优格 − 0.5 HP」内）／
C posnet argmax 的**真实分位** + 与最优格的 **headroom(HP)**／D posnet top-6 的**命中率**／
E **建 vs 不建**（`mean_cell E[Δ]`）／F `σ_within`、`σ_between`、`σ_between_corr`（与上一版公式一致）／
G **诚实性**（split-half 外样本、零点校准 `spread_null`、12 格 vs 全格的 bootstrap）／H 视界一致性。

用法
----
```powershell
$py = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:AZAI_TORCH_THREADS = "1"
# 全量：4 dp × 2 类 × 全格 × K=16，单进程 ≈4~6 分钟
& $py -u code/test_match/probe_rng_reseed_allcells.py --mode all --k 16 `
    --out match_results/rng_reseed_allcells_20261115
# 只重跑分析（复用 rows.json，秒级）
& $py -u code/test_match/probe_rng_reseed_allcells.py --mode analyze `
    --out match_results/rng_reseed_allcells_20261115
# 冒烟（1 个决策点、K=2，~15 s）
& $py -u code/test_match/probe_rng_reseed_allcells.py --mode all --k 2 --max-dps 1 `
    --out match_results/rng_reseed_allcells_smoke
```

⚠️ 硬边界（与上一版一致，写死别踩）：
1. 重掷**只能**用于标定/采集标签，**绝不能**进搜索 rollout（`docs/engine_rng_survey.md:441`）；
2. **纯只读**：不改 `code/my_ai/`、不改引擎源码、不新建 pyd（复用 `code/cpp_engine/rng_build/native_game.pyd`）；
3. 本探针**单进程**（≈1 核），不抢 CPU。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── 复用上一版的全部 helper（**唯一**的引擎/口径来源） ──────────────────────
from probe_rng_reseed import (  # noqa: E402
    CLASS_BUILD,
    CLASS_LIGHT,
    DEFAULT_CKPT,
    HKEYS,
    HORIZ_LABEL,
    OP_BUILD,
    OP_LIGHT,
    REPO,
    Replayer,
    bootstrap_rng,
    derive_rng_state,
    legal_cells,
    load_models,
    rollout,
    spearman,
)

DEFAULT_OUT = REPO / "match_results" / "rng_reseed_allcells_20261115"
PREV_OUT = REPO / "match_results" / "rng_reseed_probe_20261115"   # 上一版（12/16 格）的原始产物

# 上一版的 4 个决策点（顺序、seed/round/player 与 probe_rng_reseed 的确定性扫描结果一致；
# 每个 dp 的 `dp_id` 与上一版 rows.json 逐字相同 ⇒ 可直接对照）
DPS = (
    (9000543, 155, 0),
    (9000592, 202, 1),
    (9000426, 244, 0),
    (9000508, 280, 1),
)
CLS_NAME = {CLASS_BUILD: "建塔0", CLASS_LIGHT: "闪电17"}
CLS_SHORT = {CLASS_BUILD: "B0", CLASS_LIGHT: "L17"}


# ══════════════════════════════════════════════════════════════════════════
# 1. 采集：全格 × K 条流
# ══════════════════════════════════════════════════════════════════════════
def pos_action_map(st, player: int, models) -> np.ndarray:
    """位置网在该局面的 `action_map`（一次前向覆盖全盘；口径 `am[cls, x, y]`）。"""
    import torch
    feat, pos_model = models["feat"], models["pos_model"]
    obs = feat.encode_observation(st, player, np.zeros(96))
    with torch.no_grad():
        out = pos_model(torch.from_numpy(obs["board"]).unsqueeze(0).float(),
                        torch.from_numpy(obs["stats"]).unsqueeze(0).float())
    return out["action_map"][0].numpy()


def run_allcells(args) -> dict:
    t_all = time.time()
    rng_info = bootstrap_rng(verbose=True)
    models = load_models(Path(args.ckpt))
    print(f"[model] ckpt={args.ckpt}", flush=True)

    K = int(args.k)
    dps = DPS[: max(1, int(args.max_dps))]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = {"meta": {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(args.ckpt),
                     "k": K, "mode": "allcells", "horizons": list(HKEYS),
                     "dps_cfg": [list(d) for d in dps],
                     "engine": {k: v for k, v in rng_info.items() if k != "replay"}},
            "dps": []}

    for di, (seed, rnd, player) in enumerate(dps):
        dp_id = f"s{seed}r{rnd}p{player}"
        td = time.time()
        rp = Replayer(seed, verbose=True)
        st = rp.state_at_decision(rnd, player)
        rec = dict(dp_id=dp_id, seed=int(seed), round=int(rnd), player=int(player),
                   rounds=int(rp.rounds), remain=int(rp.rounds - rnd),
                   hp0=int(st.bases[0].hp), hp1=int(st.bases[1].hp),
                   coins=[int(x) for x in st.coins], base_rng=int(st._g.get_rng_state()),
                   n_towers=len(st.towers), n_ants=len(st.ants), hold={}, hold_ms={},
                   cells={})
        print(f"\n[dp {di + 1}/{len(dps)}] {dp_id} hp={rec['hp0']},{rec['hp1']} "
              f"coins={rec['coins']} towers={rec['n_towers']} ants={rec['n_ants']} "
              f"rng={rec['base_rng']} 剩余~{rec['remain']} 回合", flush=True)

        # ── 全格 + posnet 分数（一次前向） ──
        am = pos_action_map(st, player, models)
        cells_of, meta_of = {}, {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            cells = legal_cells(st, player, cls)
            sc = [float(am[cls, x, y]) for (x, y) in cells]
            order = np.argsort(-np.asarray(sc, dtype=np.float64), kind="mergesort")
            gx, gy = np.unravel_index(int(np.argmax(am[cls])), am[cls].shape)
            meta_of[cls] = dict(n_legal=len(cells),
                                pos_argmax_global=[int(gx), int(gy)],
                                pos_argmax_global_is_legal=bool((int(gx), int(gy)) in set(cells)),
                                top6=[list(cells[int(i)]) for i in order[:6]],
                                top1=[int(cells[int(order[0])][0]), int(cells[int(order[0])][1])]
                                if len(cells) else None)
            cells_of[cls] = [dict(x=int(x), y=int(y), pos=float(s),
                                  hp={h: [] for h in HKEYS}, ms={h: [] for h in HKEYS},
                                  applied=[])
                             for ((x, y), s) in zip(cells, sc)]
            print(f"[cell] 类{cls:>2}（{CLS_NAME[cls]}）全合法格 = {len(cells)}；"
                  f"posnet argmax(全盘)={meta_of[cls]['pos_argmax_global']} "
                  f"合法={meta_of[cls]['pos_argmax_global_is_legal']} "
                  f"top3={meta_of[cls]['top6'][:3]}", flush=True)

        # ── K 条流：HOLD 基线 + 全格（**同一个 k 共用一条流**） ──
        act = {cls: [(OP_BUILD if cls == CLASS_BUILD else OP_LIGHT, c["x"], c["y"])
                     for c in cells_of[cls]] for cls in (CLASS_BUILD, CLASS_LIGHT)}
        for k in range(K):
            rs = derive_rng_state(dp_id, k)
            h = rollout(st, player, None, rs)
            for hz in HKEYS:
                rec["hold"].setdefault(hz, []).append(int(h["hp"][hz]))
                rec["hold_ms"].setdefault(hz, []).append(float(h["ms"][hz]))
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                for i, c in enumerate(cells_of[cls]):
                    r = rollout(st, player, act[cls][i], rs)
                    for hz in HKEYS:
                        c["hp"][hz].append(int(r["hp"][hz]))
                        c["ms"][hz].append(float(r["ms"][hz]))
                    c["applied"].append(r["applied"])
            if (k + 1) % 4 == 0 or k + 1 == K:
                print(f"[roll] {dp_id} k={k + 1}/{K}  "
                      f"{time.time() - td:>6.1f}s（每 k ≈{(time.time() - td) / (k + 1):.1f}s）",
                      flush=True)

        rec["meta_cells"] = {str(cls): meta_of[cls] for cls in (CLASS_BUILD, CLASS_LIGHT)}
        rec["cells"] = {str(cls): cells_of[cls] for cls in (CLASS_BUILD, CLASS_LIGHT)}
        n_app_fail = {str(cls): sum(1 for c in cells_of[cls] for a in c["applied"] if a is False)
                      for cls in (CLASS_BUILD, CLASS_LIGHT)}
        rec["apply_fail"] = n_app_fail
        rows["dps"].append(rec)

        # 即时人读摘要
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            m = _metrics(cells_of[cls], rec["hold"], "T")
            m32 = _metrics(cells_of[cls], rec["hold"], "32")
            if m and m32:
                print(f"[dp] {CLS_NAME[cls]} 终局: n={m['n']:>3} spread={m['spread']:>6.2f} "
                      f"mean_cell={m['mean_cell']:>+6.2f} σ_w={m['s_w']:>5.2f} "
                      f"σ_b={m['s_b']:>5.2f} σb_corr={m['s_b_corr']:>5.2f} "
                      f"null范围={m['spread_null']:>5.2f} "
                      f"max={m['q_max']:>+6.2f} min={m['q_min']:>+6.2f} | "
                      f"H=32: spread={m32['spread']:>6.2f} mean_cell={m32['mean_cell']:>+6.2f}",
                      flush=True)
                print(f"[dp] {CLS_NAME[cls]} posnet: argmax={meta_of[cls]['top1']} "
                      f"分位={m['pos_pct']:.3f} headroom={m['pos_headroom']:.2f}HP "
                      f"top6含最优格={m['top6_hit']} 最优格posnet排名={m['best_rank']}/{m['n']} "
                      f"未生效={n_app_fail[str(cls)]}", flush=True)
        print(f"[dp] 用时 {time.time() - td:.1f}s", flush=True)
        # 增量落盘（中途崩了不至于全丢）
        (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    rows["meta"]["secs"] = round(time.time() - t_all, 1)
    (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"\n[out] -> {out_dir / 'rows.json'} "
          f"({(out_dir / 'rows.json').stat().st_size / 1e6:.1f} MB)", flush=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# 2. 单 (dp, 类, 视界) 的读数（**唯一**的统计口径，run/analyze 共用）
# ══════════════════════════════════════════════════════════════════════════
def _null_range(within: np.ndarray, K: int, reps: int = 20000, seed: int = 0) -> float:
    """零点校准：若**格标签毫无意义**，`max−min` 的期望是多少。

    逐格用实测的 `σ_within_i/√K` 当 SE 做蒙特卡洛（异方差版，比只用均值更贴）。
    ⚠️ 这是**保守**的零点：Δ 里的 −HOLD_k 在同一流内对所有格是同一常数（在 max−min 里抵消），
    但它被算进了 σ_within ⇒ 零点偏大 ⇒ 更容易判"没信号"。
    spread 只有明显大于它，才谈得上"格间真差异"。
    """
    w = np.asarray(within, dtype=np.float64)
    if w.size < 2 or K < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    se_i = w / math.sqrt(K)
    reps = int(reps)
    out = np.empty(reps, dtype=np.float64)
    for b in range(0, reps, 2000):                        # 分块，避免 271×20000 一次占内存
        m = min(2000, reps - b)
        x = rng.standard_normal((m, w.size)) * se_i[None, :]
        out[b:b + m] = x.max(axis=1) - x.min(axis=1)
    return float(out.mean())


def _metrics(cells: list, hold: dict, key: str) -> dict:
    """一个 (dp, 类, 视界) 的全部读数；`cells` = 该类的全合法格记录。"""
    if not cells:
        return {}
    hv = np.asarray(hold.get(key) or [], dtype=np.float64)
    if hv.size < 2:
        return {}
    M = np.asarray([c["hp"][key] for c in cells], dtype=np.float64)      # (n_cell, K)
    if M.ndim != 2 or M.shape[1] != hv.size:
        return {}
    D = M - hv[None, :]                      # Δ(cell,k) = hp(cell,k) − hp(HOLD,k)
    n, K = D.shape
    mean = D.mean(axis=1)
    within = D.std(axis=1, ddof=1)
    s_w = float(within.mean())
    s_b = float(mean.std(ddof=1)) if n > 1 else float("nan")
    s_b_corr = (math.sqrt(max(0.0, s_b * s_b - (s_w * s_w) / K))
                if n > 1 and K > 1 else float("nan"))
    se = s_w / math.sqrt(K) if K > 1 else float("nan")     # 每格 mean Δ 的 SE（pooled）
    spread = float(mean.max() - mean.min()) if n > 1 else float("nan")
    q = np.percentile(mean, [0, 5, 25, 50, 75, 90, 99, 100]) if n else np.zeros(8)
    pos = np.asarray([c["pos"] for c in cells], dtype=np.float64)
    best_i = int(np.argmax(mean))
    pos_i = int(np.argmax(pos))
    order = np.argsort(-pos, kind="mergesort")
    best_rank = int(np.where(order == best_i)[0][0]) + 1       # 1-based，越小越好
    out = dict(
        n=n, K=K, s_w=s_w, s_w_med=float(np.median(within)),
        s_b=s_b, s_b_corr=s_b_corr, se=se,
        ratio=(s_w / s_b_corr if s_b_corr and s_b_corr > 0 else float("inf")),
        snr=(s_b_corr / se if se and se > 0 and s_b_corr == s_b_corr else float("inf")),
        spread=spread,
        spread_over_se=(spread / se if se and se > 0 else float("nan")),
        spread_null=_null_range(within, K),
        q_min=float(q[0]), q05=float(q[1]), q25=float(q[2]), q50=float(q[3]),
        q75=float(q[4]), q90=float(q[5]), q99=float(q[6]), q_max=float(q[7]),
        mean_cell=float(mean.mean()), se_mean_cell=se / math.sqrt(n),
        std_cell=float(mean.std(ddof=1)),
        # 集中度
        f_within_05=float(np.mean(mean >= mean.max() - 0.5)),
        f_within_10=float(np.mean(mean >= mean.max() - 1.0)),
        f_within_20=float(np.mean(mean >= mean.max() - 2.0)),
        n_within_05=int(np.sum(mean >= mean.max() - 0.5)),
        n_within_10=int(np.sum(mean >= mean.max() - 1.0)),
        n_within_20=int(np.sum(mean >= mean.max() - 2.0)),
        # posnet
        pos_argmax_xy=[int(cells[pos_i]["x"]), int(cells[pos_i]["y"])],
        pos_argmax_val=float(mean[pos_i]),
        pos_pct=float(np.mean(mean < mean[pos_i])),            # 分位（0=最差，1=最好）
        pos_headroom=float(mean.max() - mean[pos_i]),          # 与最优格的 HP 差
        pos_rank=int(np.sum(mean > mean[pos_i])) + 1,
        pos_spearman=float(spearman(pos, mean)),
        best_xy=[int(cells[best_i]["x"]), int(cells[best_i]["y"])],
        best_val=float(mean[best_i]),
        best_pos=float(pos[best_i]),
        best_rank=best_rank,
        best_rank_pct=1.0 - (best_rank - 1) / max(1, n - 1),
        top6_hit=bool(best_rank <= 6),
        top6_best_val=float(mean[order[:6]].max()),
        top1_val=float(mean[order[0]]),
        D=D, mean=mean, pos=pos, hv=hv, cells=cells,
    )
    return out


# ══════════════════════════════════════════════════════════════════════════
# 3. 分析报告
# ══════════════════════════════════════════════════════════════════════════
def _fi(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "nan"
    if not np.isfinite(x) or abs(x) >= 9999:
        return "inf"
    return f"{x:.{nd}f}"


def _load_prev() -> dict:
    """读上一版（12/16 格 × K=32）的 rows.json ⇒ {dp_id: {cls: {"cells": {(x,y)}, "hp": {...}}}}。"""
    p = PREV_OUT / "rows.json"
    if not p.exists():
        return {}
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict = {}
    for d in j.get("dps") or []:
        per: dict = {}
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            got = {}
            for k, v in (d.get("cells") or {}).items():
                if not k.startswith(f"{cls}:"):
                    continue
                xy = tuple(int(t) for t in k.split(":")[1].split(","))
                got[xy] = v["hp"]                     # list of dict(h -> hp)
            if got:
                per[cls] = {"cells": set(got), "hp": got, "hold": d.get("hold_paired")}
        if per:
            out[d["dp_id"]] = per
    return out


def _top10_compactness(cells: list, mean: np.ndarray, reps: int = 500,
                       seed: int = 0) -> dict:
    """前 10 名格在棋盘上的**物理**聚集度：平均两两距离 vs 随机 10 格。

    比率 ≪ 1 ⇒ 热点是**聚集**的（路口/封锁点/敌方基地附近，像真的战术价值）；
    比率 ≈ 1 ⇒ 前 10 名是**散落**的（更像流噪声挑出来的）。
    """
    n = len(cells)
    if n < 20:
        return {}
    P = np.asarray([[c["x"], c["y"]] for c in cells], dtype=np.float64)
    top = np.argsort(-mean, kind="mergesort")[:10]

    def _md(idx):
        Q = P[list(idx)]
        d = np.sqrt(((Q[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(len(Q), 1)
        return float(d[iu].mean())

    rng = np.random.default_rng(seed)
    null = [ _md(rng.choice(n, size=10, replace=False)) for _ in range(int(reps)) ]
    obs = _md(top)
    return dict(top10_md=obs, null_md=float(np.mean(null)),
                ratio=(obs / float(np.mean(null)) if np.mean(null) > 0 else float("nan")),
                p_le=float(np.mean([x >= obs for x in null])))     # 观测这么"散"的概率


def _ascii_map(cells: list, mean: np.ndarray, size: int = 19) -> list:
    """把 E[Δ] 摊回 19×19 的 ASCII 图（非法格 = `.`）。"""
    grid = [["." for _ in range(size)] for _ in range(size)]
    for c, v in zip(cells, mean):
        grid[int(c["x"])][int(c["y"])] = f"{int(round(v)):+d}"
    return [" ".join(f"{t:>3}" for t in row) for row in grid]


def analyze(rows: dict, boot: int = 2000) -> str:
    L: list = []
    W = L.append

    def hr(title, ch="="):
        W("")
        W(ch * 128)
        W(f"=== {title} ===")
        W(ch * 128)

    m = rows["meta"]
    W("#" * 128)
    W("# 全格穷举版 RNG 重掷探针 —— 自动生成，勿手改；结论见 docs/rng_reseed_allcells_20261115.md")
    W("#" * 128)
    W(f"# 生成 {m['ts']}  ckpt={Path(m['ckpt']).name}  K={m['k']}  决策点={len(rows['dps'])}  "
      f"净耗时={m.get('secs')}s")
    W(f"# 引擎 {m.get('engine', {}).get('loaded')}")
    W("")
    W(f"{'决策点':<20}{'回合':>5}{'玩家':>5}{'剩余':>5}{'建塔格':>7}{'闪电格':>7}"
      f"{'hp0':>5}{'hp1':>5}{'coins':>13}  未生效(建/闪)")
    for d in rows["dps"]:
        nb = len(d["cells"]["0"])
        nl = len(d["cells"]["17"])
        af = d.get("apply_fail") or {}
        W(f"{d['dp_id']:<20}{d['round']:>5}{d['player']:>5}{d['remain']:>5}{nb:>7}{nl:>7}"
          f"{d['hp0']:>5}{d['hp1']:>5}{str(d['coins']):>13}  {af.get('0', 0)}/{af.get('17', 0)}")

    M = {}          # (dp_id, cls, key) -> metrics
    for d in rows["dps"]:
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            for key in HKEYS:
                mm = _metrics(d["cells"][str(cls)], d["hold"], key)
                if mm:
                    M[(d["dp_id"], cls, key)] = mm

    # ═════════════ Ⓐ 全格 spread + 值分布分位 ═════════════
    hr("Ⓐ 全格 spread：max_cell E[Δ] − min_cell E[Δ]（终局 / H=32 / H=16 / H=64 各一份）")
    W("  Δ(cell,k) = hp_diff(cell,k) − hp_diff(HOLD,k)（paired：同一个 k 的所有格共用一条流）")
    W("  spread_null = **零点校准**：逐格用实测 σ_within_i/√K 当 SE 做蒙特卡洛（格标签无意义时 max−min 的期望）")
    W("                ⇒ spread ≤ 零点 ⇒ 极差完全可以用流噪声解释；spread/零点 ≫1 ⇒ 真信号")
    W("                ⚠️ 这个零点**偏保守**（Δ 里的 −HOLD_k 在同流内逐格相同、在极差里抵消，却被算进 σ_within）")
    for key in ("T", "32", "16", "64"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<20}{'类':>5}{'n格':>5}{'mean_cell':>10}{'spread':>8}{'spread_null':>12}"
          f"{'spread/零点':>11}{'spread/SE':>10}{'σ_within':>10}{'σ_between':>10}"
          f"{'σb_corr':>9}{'p50':>8}{'p90':>8}{'p99':>8}{'max':>8}{'min':>8}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{x['n']:>5}{x['mean_cell']:>+10.2f}"
                  f"{x['spread']:>8.2f}{x['spread_null']:>12.2f}"
                  f"{_fi(x['spread'] / x['spread_null'] if x['spread_null'] > 0 else None, 2):>11}"
                  f"{_fi(x['spread_over_se'], 1):>10}"
                  f"{x['s_w']:>10.2f}{x['s_b']:>10.2f}{x['s_b_corr']:>9.2f}"
                  f"{x['q50']:>+8.2f}{x['q90']:>+8.2f}{x['q99']:>+8.2f}"
                  f"{x['q_max']:>+8.2f}{x['q_min']:>+8.2f}")
        # 汇总
        W("")
        W(f"  {'汇总(dp 均值)':<20}{'类':>5}{'n格':>5}{'mean_cell':>10}{'spread':>8}{'spread_null':>12}"
          f"{'spread/零点':>11}{'excess':>8}{'σ_within':>10}{'σ_between':>10}{'σb_corr':>9}")
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            lst = [M[(d["dp_id"], cls, key)] for d in rows["dps"]
                   if (d["dp_id"], cls, key) in M]
            if not lst:
                continue
            g = lambda k: float(np.mean([x[k] for x in lst]))          # noqa: E731
            W(f"  {'':<20}{CLS_SHORT[cls]:>5}{g('n'):>5.0f}{g('mean_cell'):>+10.2f}"
              f"{g('spread'):>8.2f}{g('spread_null'):>12.2f}"
              f"{(g('spread') / g('spread_null') if g('spread_null') > 0 else float('nan')):>11.2f}"
              f"{g('spread') - g('spread_null'):>+8.2f}"
              f"{g('s_w'):>10.2f}{g('s_b'):>10.2f}{g('s_b_corr'):>9.2f}")

    # ═════════════ Ⓑ 集中度 ═════════════
    hr("Ⓑ 集中度：有多少比例的合法格落在「最优格 − 0.5 HP」以内（判『少数热点』还是『普遍平坦』）")
    W("  f(≤best−x) = 满足 E[Δ] ≥ best − x 的格数 / 全合法格数；均匀平坦时 ≈ x 区间内的分布质量")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'≤best−0.5':>11}{'占比':>7}"
      f"{'≤best−1.0':>11}{'占比':>7}{'≤best−2.0':>11}{'占比':>7}{'E[Δ]std':>9}{'最优格E[Δ]':>10}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{x['n']:>5}"
                  f"{x['n_within_05']:>11}{x['f_within_05'] * 100:>6.1f}%"
                  f"{x['n_within_10']:>11}{x['f_within_10'] * 100:>6.1f}%"
                  f"{x['n_within_20']:>11}{x['f_within_20'] * 100:>6.1f}%"
                  f"{x['std_cell']:>9.2f}{x['best_val']:>+10.2f}")
        W("")
    W("  注：'−0.5HP占比' 高的那一列若同时 spread 也不大 ⇒ 既不是热点也没有梯度（真的平坦）；")
    W("      若 spread 大而 −0.5HP 占比很低 ⇒ **少数热点**（只有极少数格显著优于其它格）。")

    # ═════════════ Ⓒ posnet argmax 的真实分位 + headroom ═════════════
    hr("Ⓒ posnet（checkpoints/posnet_A_k5_m32.pt）argmax 格的真实分位与 headroom —— 位置网重训的真实天花板")
    W("  分位 = P(其它格 E[Δ] < argmax 格 E[Δ])（1.0 = 最优；0.5 = 中位；越小越差）")
    W("  headroom = max_cell E[Δ] − E[Δ](posnet argmax)（= 换成一个完美 argmax 还能多拿多少 HP）")
    for key in ("T", "32"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<20}{'类':>5}{'n格':>5}{'argmax格':>10}{'E[Δ]argmax':>11}{'分位':>7}"
          f"{'排名':>6}{'最优格':>10}{'E[Δ]best':>10}{'headroom':>9}{'top6最优':>9}"
          f"{'spearman(pos,Δ)':>16}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{x['n']:>5}"
                  f"{str(tuple(x['pos_argmax_xy'])):>10}{x['pos_argmax_val']:>+11.2f}"
                  f"{x['pos_pct']:>7.3f}{x['pos_rank']:>6.0f}"
                  f"{str(tuple(x['best_xy'])):>10}{x['best_val']:>+10.2f}"
                  f"{x['pos_headroom']:>9.2f}{str(x['top6_hit']):>9}"
                  f"{x['pos_spearman']:>16.3f}")
        W("")
        W(f"  {'汇总(dp 均值)':<20}{'类':>5}{'分位':>7}{'headroom':>10}{'top6命中率':>11}"
          f"{'spearman':>10}{'argmax vs mean_cell':>20}")
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            lst = [M[(d["dp_id"], cls, key)] for d in rows["dps"] if (d["dp_id"], cls, key) in M]
            if not lst:
                continue
            W(f"  {'':<20}{CLS_SHORT[cls]:>5}"
              f"{float(np.mean([x['pos_pct'] for x in lst])):>7.3f}"
              f"{float(np.mean([x['pos_headroom'] for x in lst])):>10.2f}"
              f"{float(np.mean([x['top6_hit'] for x in lst])):>11.2f}"
              f"{float(np.mean([x['pos_spearman'] for x in lst])):>10.3f}"
              f"{float(np.mean([x['pos_argmax_val'] - x['mean_cell'] for x in lst])):>+20.2f}")

    # ═════════════ Ⓓ posnet top-6 命中率 ═════════════
    hr("Ⓓ posnet top-6（该类合法格中 posnet 分数最高的 6 个）里有没有最优格 / 到了第几名")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'最优格名次':>10}{'名次分位':>9}"
      f"{'top6命中':>9}{'top6最好E[Δ]':>13}{'top1 E[Δ]':>10}{'headroom(top1)':>15}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{x['n']:>5}"
                  f"{x['best_rank']:>10}{x['best_rank_pct']:>9.3f}{str(x['top6_hit']):>9}"
                  f"{x['top6_best_val']:>+13.2f}{x['top1_val']:>+10.2f}"
                  f"{x['best_val'] - x['top1_val']:>15.2f}")
        W("")
    hit_T = [M[(d["dp_id"], cls, "T")]["top6_hit"] for d in rows["dps"]
             for cls in (CLASS_BUILD, CLASS_LIGHT) if (d["dp_id"], cls, "T") in M]
    W(f"  终局口径 top-6 命中率：{sum(hit_T)}/{len(hit_T)} = {100.0 * sum(hit_T) / max(1, len(hit_T)):.0f}%"
      "（随机基线：6/n ≈ 6/33 或 6/271）")

    # ═════════════ Ⓔ 建 vs 不建 ═════════════
    hr("Ⓔ 建 vs 不建：mean_cell E[Δ]（『随便挑一格落子』相对 HOLD 的平均效应）")
    W("  若这个 ≈ 0 且不显著 ⇒ idle+HP 口径本身测不出『塔有用』，位置信号更无从谈起；")
    W("  若显著为正/负 ⇒ 该类动作有整体效应，剩下的是『格间差异』能否在噪声里分辨。")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'mean_cell':>10}{'SE':>7}{'z':>7}{'显著':>6}"
      f"{'正比例':>7}{'格数':>5}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                z = x["mean_cell"] / x["se_mean_cell"] if x["se_mean_cell"] > 0 else float("nan")
                posr = float(np.mean(x["mean"] > 0))
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}"
                  f"{x['mean_cell']:>+10.2f}{x['se_mean_cell']:>7.2f}{z:>+7.2f}"
                  f"{'✓' if abs(z) > 2 else '':>6}{posr:>7.2f}{x['n']:>5}")
        W("")
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        for key in ("T", "32"):
            lst = [M[(d["dp_id"], cls, key)] for d in rows["dps"] if (d["dp_id"], cls, key) in M]
            if not lst:
                continue
            z = [x["mean_cell"] / x["se_mean_cell"] for x in lst if x["se_mean_cell"] > 0]
            W(f"  汇总 {CLS_NAME[cls]:<6} {HORIZ_LABEL[key]:>6}: mean_cell 均值="
              f"{np.mean([x['mean_cell'] for x in lst]):>+7.2f} HP  "
              f"逐 dp 的 z={[round(float(v), 2) for v in z]}  "
              f"平均 E[Δ]>0 的格比例={np.mean([float(np.mean(x['mean'] > 0)) for x in lst]):.2f}")
    W("")
    W("  ⚠️ SE 是「格间平均」的 SE（= σ_within/√K/√n格），格间真实差异会**抬高**它；")
    W("     所以 z 是**保守**的（真实 SE 更大 ⇒ 更不显著）。")

    # ═════════════ Ⓕ σ 口径（与上一版可比） ═════════════
    hr("Ⓕ 与上一版同口径：σ_within / σ_between / σ_between_corr（公式逐字沿用 probe_rng_reseed._delta_stats）")
    W("  σ_within     = mean_cell std_k(Δ)")
    W("  σ_between    = std_cell(mean_k Δ)")
    W("  σ_between_corr = sqrt(max(0, σ_between² − σ_within²/K))  ← 扣掉残余流噪声")
    W("  noise_floor  = σ_within/√K（每格均值的 SE）；within/bet = σ_within/σ_between_corr")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'σ_within':>10}{'σ_between':>11}"
      f"{'σb_corr':>9}{'noise_floor':>12}{'within/bet':>11}{'SNR':>7}{'需K(0.3σb)':>11}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                kn = ((x["s_w"] / (0.3 * x["s_b_corr"])) ** 2
                      if x["s_b_corr"] and x["s_b_corr"] > 0 else float("inf"))
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{x['n']:>5}"
                  f"{x['s_w']:>10.2f}{x['s_b']:>11.2f}{x['s_b_corr']:>9.2f}{x['se']:>12.2f}"
                  f"{_fi(x['ratio'], 2):>11}{_fi(x['snr'], 2):>7}{_fi(kn, 0):>11}")
        W("")

    # ═════════════ Ⓖ 诚实性检验 ═════════════
    hr("Ⓖ 诚实性检验（回答『能不能挑中最好的那一格』，而不是『in-sample 极差有多大』）")
    W("  G1 split-half：前 K/2 条流 vs 后 K/2 条流的 E[Δ]，跨**全格**的 Spearman（信号存在则 >0）")
    W("  G2 外样本 top-1：用前一半流挑 argmax 格，看它在**后一半流**上的 E[Δ]（相对格均值）还有多少")
    W("  G3 分位单调性：按前一半流把格分 5 档，看后一半流上各档的 E[Δ]（单调 ⇒ 排序可迁移）")
    rho_all = {}
    top1_gain = {}
    for key in ("T", "32", "16", "64"):
        W("")
        W(f"  ── 视界 {HORIZ_LABEL[key]} ──")
        W(f"{'决策点':<20}{'类':>5}{'n格':>5}{'G1 split-half ρ':>17}"
          f"{'G2 in-sample增益':>17}{'G2 外样本增益':>15}{'保留率':>8}")
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                D, K = x["D"], x["K"]
                h = K // 2
                sA, sB = D[:, :h].mean(axis=1), D[:, h:].mean(axis=1)
                rho = spearman(sA, sB)
                i = int(np.argmax(sA))
                gain_in = float(sA[i] - sA.mean())
                gain_out = float(sB[i] - sB.mean())
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{x['n']:>5}{_fi(rho, 3):>17}"
                  f"{gain_in:>+17.2f}{gain_out:>+15.2f}"
                  f"{(gain_out / gain_in if abs(gain_in) > 1e-9 else float('nan')):>8.2f}")
                rho_all.setdefault((cls, key), []).append(rho)
                top1_gain.setdefault((cls, key), []).append((gain_in, gain_out))
        W("")
        W(f"  G3 五分位单调性（后一半流上的 E[Δ] − 格均值；档 1 = 前一半流里最差，档 5 = 最好）")
        W(f"{'类':>5}{'档1':>9}{'档2':>9}{'档3':>9}{'档4':>9}{'档5':>9}{'档5−档1':>10}")
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            curves = []
            for d in rows["dps"]:
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                D, K = x["D"], x["K"]
                h = K // 2
                sA, sB = D[:, :h].mean(axis=1), D[:, h:].mean(axis=1)
                r = np.argsort(np.argsort(sA, kind="mergesort"), kind="mergesort")
                bins = np.array_split(np.argsort(r, kind="mergesort"), 5)
                curves.append([float(sB[b].mean() - sB.mean()) for b in bins])
            if not curves:
                continue
            c = np.mean(np.asarray(curves), axis=0)
            W(f"{CLS_SHORT[cls]:>5}" + "".join(f"{v:>+9.2f}" for v in c)
              + f"{c[-1] - c[0]:>+10.2f}")
    W("")
    W(f"  {'汇总(4 dp 均值)':<18}{'类':>5}{'视界':>6}{'G1 ρ 均值':>11}{'ρ>0 比例':>9}"
      f"{'G2 外样本增益':>14}")
    for (cls, key), v in sorted(rho_all.items()):
        g = np.mean([b for (_a, b) in top1_gain[(cls, key)]])
        W(f"  {'':<18}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{np.mean(v):>+11.3f}"
          f"{float(np.mean([x > 0 for x in v])):>9.2f}{g:>+14.2f}")

    # ═════════════ Ⓗ 12/16 格 vs 全格（bootstrap 复现上一版的低估） ═════════════
    hr("Ⓗ 上一版的 12/16 格抽样 vs 全格：同一批数据上重做上一版的抽样方案（bootstrap）")
    W("  上一版方案：建塔 = posnet top-6 + 均匀抽样 6（12/33）；闪电 = posnet top-8 + 均匀抽样 8（16/271）")
    W("  这里在**同一份全格数据**上重复该抽样 B 次 ⇒ spread / σb_corr 的抽样分布，与全格值对照")
    rng = np.random.default_rng(0xA11CE)
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'全格spread':>11}{'抽样spread中位':>15}"
      f"{'p10':>7}{'p90':>7}{'低估倍数':>9}{'全格σb_corr':>12}{'抽样σb_corr中位':>16}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                n = x["n"]
                n_top, n_rand = (6, 6) if cls == CLASS_BUILD else (8, 8)
                want = n_top + n_rand
                order = np.argsort(-x["pos"], kind="mergesort")
                spreads, sbs = [], []
                for _ in range(int(boot)):
                    sel = list(order[:n_top])
                    rest = [i for i in range(n) if i not in set(sel)]
                    if want - len(sel) > 0 and rest:
                        pick = rng.choice(len(rest), size=min(want - len(sel), len(rest)),
                                         replace=False)
                        sel += [rest[int(j)] for j in pick]
                    if len(sel) < 3:
                        continue
                    sub = x["mean"][sel]
                    spreads.append(float(sub.max() - sub.min()))
                    Ds = x["D"][sel]
                    sw = float(Ds.std(axis=1, ddof=1).mean())
                    sb = float(sub.std(ddof=1))
                    sbs.append(math.sqrt(max(0.0, sb * sb - sw * sw / x["K"])))
                if not spreads:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{x['spread']:>11.2f}"
                  f"{np.median(spreads):>15.2f}{np.percentile(spreads, 10):>7.2f}"
                  f"{np.percentile(spreads, 90):>7.2f}"
                  f"{(x['spread'] / max(1e-9, float(np.median(spreads)))):>9.2f}"
                  f"{x['s_b_corr']:>12.2f}{np.median(sbs):>16.2f}")
        W("")
    # Ⓗ2 上一版**实际抽到**的那 12/16 格，在同一份全格数据上的读数（最干净的对照）
    prev = _load_prev()
    if prev:
        W("  Ⓗ2 上一版**实际抽到**的那些格（从 `match_results/rng_reseed_probe_20261115/rows.json` 读回），")
        W("      用**本版同一份全格数据**重算 ⇒ 只差「格集合」，不差流/口径：")
        W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'上一版格数':>11}{'抽样spread':>11}"
          f"{'全格spread':>11}{'抽样σb_corr':>13}{'全格σb_corr':>13}{'抽样σ_within':>13}")
        agg = {}
        for key in ("T", "32"):
            for d in rows["dps"]:
                for cls in (CLASS_BUILD, CLASS_LIGHT):
                    x = M.get((d["dp_id"], cls, key))
                    p = prev.get(d["dp_id"], {}).get(cls)
                    if not x or not p:
                        continue
                    idx = [i for i, c in enumerate(x["cells"])
                           if (c["x"], c["y"]) in p["cells"]]
                    if len(idx) < 3:
                        continue
                    sub = x["mean"][idx]
                    Ds = x["D"][idx]
                    sw = float(Ds.std(axis=1, ddof=1).mean())
                    sb = float(sub.std(ddof=1))
                    sbc = math.sqrt(max(0.0, sb * sb - sw * sw / x["K"]))
                    sp = float(sub.max() - sub.min())
                    W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{len(idx):>11}"
                      f"{sp:>11.2f}{x['spread']:>11.2f}{sbc:>13.2f}{x['s_b_corr']:>13.2f}"
                      f"{sw:>13.2f}")
                    agg.setdefault((cls, key), []).append((sp, x["spread"], sbc, x["s_b_corr"]))
            W("")
        W(f"  {'汇总(dp 均值)':<12}{'类':>5}{'视界':>6}{'抽样spread':>11}{'全格spread':>11}"
          f"{'低估倍数':>9}{'抽样σb_corr':>13}{'全格σb_corr':>13}")
        for (cls, key), v in sorted(agg.items()):
            a = np.asarray(v, dtype=np.float64)
            W(f"  {'':<12}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{a[:, 0].mean():>11.2f}"
              f"{a[:, 1].mean():>11.2f}"
              f"{(a[:, 1].mean() / max(1e-9, a[:, 0].mean())):>9.2f}"
              f"{a[:, 2].mean():>13.2f}{a[:, 3].mean():>13.2f}")

    # ═════════════ Ⓘ 视界一致性 ═════════════
    hr("Ⓘ 视界一致性：Spearman(E[Δ_H], E[Δ_终局])（全格 ⇒ 比上一版 16 格的估计可靠得多）")
    W(f"{'决策点':<20}{'类':>5}{'n格':>5}{'H=16':>8}{'H=32':>8}{'H=64':>8}{'H=32 vs H=64':>14}")
    cons = {}
    for d in rows["dps"]:
        for cls in (CLASS_BUILD, CLASS_LIGHT):
            if (d["dp_id"], cls, "T") not in M:
                continue
            means = {k: M[(d["dp_id"], cls, k)]["mean"] for k in HKEYS
                     if (d["dp_id"], cls, k) in M}
            if "T" not in means:
                continue
            row = [spearman(means[h], means["T"]) for h in ("16", "32", "64")]
            row.append(spearman(means["32"], means["64"]) if "64" in means else float("nan"))
            W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{len(means['T']):>5}"
              + "".join(f"{v:>8.3f}" for v in row[:3]) + f"{row[3]:>14.3f}")
            for i, h in enumerate(("16", "32", "64")):
                cons.setdefault((cls, h), []).append(row[i])
    W("")
    W(f"  {'汇总':<14}{'类':>5}{'视界':>7}{'ρ中位':>9}{'ρ均值':>9}{'≥0.7 比例':>11}")
    for (cls, h), v in sorted(cons.items()):
        v2 = [x for x in v if not math.isnan(x)]
        if not v2:
            continue
        W(f"  {'':<14}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[h]:>7}{np.median(v2):>+9.3f}"
          f"{np.mean(v2):>+9.3f}{float(np.mean([x >= 0.7 for x in v2])):>11.2f}")

    # ═════════════ Ⓚ 热点的物理形状（聚集 or 散落）+ ASCII 热图 ═════════════
    hr("Ⓚ 热点是**聚集**的还是**散落**的：前 10 名格的平均两两距离 vs 随机 10 格（19×19 棋盘）")
    W("  比率 ≪1 ⇒ 热点在物理上扎堆（路口/封锁点/敌方基地附近，像真的战术价值）；")
    W("  比率 ≈1 ⇒ 前 10 名散落全盘（更像流噪声挑出来的）。p_le = 随机 10 格能这么『散』的概率。")
    W(f"{'决策点':<20}{'类':>5}{'视界':>6}{'n格':>5}{'top10平均间距':>14}{'随机基线':>9}"
      f"{'比率':>7}{'p_le':>7}")
    for key in ("T", "32"):
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                x = M.get((d["dp_id"], cls, key))
                if not x:
                    continue
                cc = _top10_compactness(x["cells"], x["mean"])
                if not cc:
                    continue
                W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}{HORIZ_LABEL[key]:>6}{x['n']:>5}"
                  f"{cc['top10_md']:>14.2f}{cc['null_md']:>9.2f}{cc['ratio']:>7.2f}"
                  f"{cc['p_le']:>7.3f}")
        W("")
    W("  终局 E[Δ] 的 19×19 热图（只画第 1 个决策点；行=x、列=y，`.` = 非法格/不在该类合法集）：")
    for cls in (CLASS_BUILD, CLASS_LIGHT):
        x = M.get((rows["dps"][0]["dp_id"], cls, "T"))
        if not x:
            continue
        W("")
        W(f"  ── {rows['dps'][0]['dp_id']} / {CLS_NAME[cls]}（n={x['n']}）──")
        for i, line in enumerate(_ascii_map(x["cells"], x["mean"])):
            W(f"  x={i:>2} | {line}")
    W("")

    # ═════════════ Ⓙ 成本 ═════════════
    hr("Ⓙ 成本实测")
    for key in ("16", "32", "64", "T"):
        vals = [float(ms) for d in rows["dps"] for c in d["cells"]["17"] for ms in c["ms"][key]]
        vals += [float(ms) for d in rows["dps"] for c in d["cells"]["0"] for ms in c["ms"][key]]
        if vals:
            W(f"  {HORIZ_LABEL[key]:>6}: rollout {len(vals):>6} 条  "
              f"中位 {np.median(vals):>6.2f} ms  mean {np.mean(vals):>6.2f} ms")
    n_roll = sum(len(d["cells"][s]) * len(d["hold"]["T"]) for d in rows["dps"]
                 for s in ("0", "17")) + sum(len(d["hold"]["T"]) for d in rows["dps"])
    W(f"  总计 = {n_roll} 条 rollout，净耗时 {m.get('secs')}s（单进程；四个视界是同一个 rollout 的副产品）")

    # ═════════════ Ⓛ 与上一版逐条对拍 ═════════════
    hr("Ⓛ 与上一版逐条对拍：重叠格在 k<K_prev 上应**逐位相同**（验证口径没变）")
    if not prev:
        W("  ⚠️ 找不到上一版的 rows.json，跳过。")
    else:
        W(f"{'决策点':<20}{'类':>5}{'重叠格':>7}{'重叠条数':>9}{'逐位相同':>9}{'最大差':>7}")
        tot_n = tot_same = 0
        for d in rows["dps"]:
            for cls in (CLASS_BUILD, CLASS_LIGHT):
                p = prev.get(d["dp_id"], {}).get(cls)
                if not p:
                    continue
                n = same = 0
                mx = 0.0
                for c in d["cells"][str(cls)]:
                    hp_prev = p["hp"].get((c["x"], c["y"]))
                    if not hp_prev:
                        continue
                    m = min(len(hp_prev), len(c["hp"]["T"]))
                    for k in range(m):
                        for hz in HKEYS:
                            a = int(c["hp"][hz][k])
                            b = int(hp_prev[k][hz])
                            n += 1
                            same += int(a == b)
                            mx = max(mx, abs(a - b))
                if n:
                    tot_n += n
                    tot_same += same
                    W(f"{d['dp_id']:<20}{CLS_SHORT[cls]:>5}"
                      f"{len([1 for c in d['cells'][str(cls)] if (c['x'], c['y']) in p['cells']]):>7}"
                      f"{n:>9}{same:>9}{mx:>7.0f}")
        W(f"  合计 {tot_same}/{tot_n} 条 (格×流×视界) 逐位相同 -> "
          f"{'✅ 口径一致，差异纯粹来自「格集合」' if tot_n and tot_same == tot_n else '❌ 有差异，先查口径'}")

    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════════════
# 4. main
# ══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="全格穷举版 RNG 重掷探针（只读）")
    ap.add_argument("--mode", choices=["all", "run", "analyze"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--k", type=int, default=16, help="每条格的流数（paired CRN）")
    ap.add_argument("--max-dps", type=int, default=len(DPS), help="只跑前 N 个决策点（冒烟用）")
    ap.add_argument("--boot", type=int, default=2000, help="Ⓗ 抽样对照的 bootstrap 次数")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"

    if args.mode == "analyze":
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        rep = analyze(rows, boot=int(args.boot))
        (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
        print(rep)
        return 0

    rows = run_allcells(args)
    rep = analyze(rows, boot=int(args.boot))
    (out / "report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
