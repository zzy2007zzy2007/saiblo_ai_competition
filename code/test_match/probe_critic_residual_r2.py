#!/usr/bin/env python
"""probe_critic_residual_r2.py —— 「值网比'当前血量差'到底多学到什么」的离线探针。

回答的是 PPO 设计文档 `docs/ppo_design_20261117.md` §5.3.1 预注册的那个问题：
    V 相比零参数基线 V0(s) = 当前血量差，有没有 >0.10 的额外解释力？
不达标 ⇒ critic 路线不通 ⇒ advantage 退回 `A_t = G_t − V0(s_t)`（纯 MC + 平凡基线）。

━━━ 口径（一律用 **D** = 「终局血量差」表述，避免 G/D 混算）━━━━━━━━━━━━━━━━━━━━
对玩家 p 的一个决策 t（p = 轮到走的那个座位）：

    diff(t)   = hp_us(t) − hp_opp(t)          # p 视角的**当前**血量差（"我方 − 对方"）
    D_true(t) = 终局血量差，同样取 p 视角       # 一局之内每个 p 只有一个值
    G_t       = D_true(t) − diff(t)           # γ=1 的 MC 回报 = 未来血量差变化

    ⚠️ 符号：任务书写 `hp_opp − hp_us`，本脚本写 `hp_us − hp_opp`。二者只是把 D 与 diff
       **同时**取反 ⇒ R² 逐位不变；但**不能混用**：现役 value 网的 value_target 恰好是
       `clip((hp_p − hp_opp)/20)`（collect 阶段已逐行验证这条恒等式），
       所以 `D̂_Vinc = 20·raw` 只有配本脚本的符号口径才对得上。

三个"预测终局差"的方式（本探针的全部内容）：

    D̂_V0(t)   = diff(t)                       # 零参数，"比分不会变"  ⇒ 它预测的 Ĝ 恒 0
    D̂_Vinc(t) = 20 · f_inc(s_t)               # 现役 value_state（f = tanh(raw) 或 raw）
    D̂_Vnew(t) = diff(t) + 50 · f_new(s_t)     # 新线性头，标签 = G_t / 50（**不 clip**）

    ⚠️ 等价换算（必须写清楚，否则会算错）：
       "预测器直接预测终局差 D̂" 与 "预测 G 的 Ĝ" 的关系恒为  D̂ = diff(t) + Ĝ
       ⇒ V0（"当前比分"）可写成 D̂ = diff ⇒ 它的 Ĝ 恒为 0。
       ⇒ 于是 "R²_total = 1 − Var(G−Ĝ)/Var(G)" 与 "R²_residual = 1 − Var(G−Ĝ)/Var(G−Ĝ_V0)"
          **在 G 表述下退化成同一个数**（V0 的 Ĝ ≡ 0 ⇒ 两处分母都是 Var(G)）。
       ⇒ 所以本脚本**在 D 上算 R²**（等价、不退化）：
              e = D_true − D̂
              R²_total    = 1 − Var(e) / Var(D_true)   # ⚠️ 被 diff(t) 基线抬高，会骗人
              R²_residual = 1 − Var(e) / Var(G)        # ← 真闸门；V0 恰好 = 0
          两者**分子完全相同**，只差分母；V0 的 R²_residual 恒为 0（"平凡预测器"的定义）。

━━━ 数据来源 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`training_history/collect_v3_full/` 里现成的 192 局真实自对弈 dump（**不新采**）：
    az_selfplay_seed<S>.npz          board(28,19,19) f16 / stats(42) f16 / player / value_target …
    az_selfplay_seed<S>.ents.jsonl   round / player / hp_us / hp_opp / coins / …
    az_selfplay_seed<S>.replay.json  终局 hp（⇒ D_true）
三者逐行 1:1 对齐；`collect` 阶段**硬校验**行数、player 序列、round 序列、
以及 `value_target ≡ clip(D_true/20)` 恒等式 —— 任何一条不成立就跳过该局并计数，
绝不静默错位。（这条恒等式同时**证明**现役 value 头的训练标签是**绝对**终局差 /20。）

━━━ 三个阶段（--mode collect|train|eval|all）━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
collect: 逐局读 dump → 校验 → 前向现役 value 网（raw / 64 维隐层 / 128 维 state_emb）
         → 落一份紧凑 cache（派生量，约 55 MB）。原始 board+stats **不重复存**：
         它们本来就在 dump 的每局 npz 里（131k 行 ≈ 2.65 GB），解冻骨干的臂按需重读。
train:   只在**训练局**上训 V_new（换头；可选解冻骨干全量微调）
eval:    只在**留出局**上评；按局 cluster bootstrap 给 CI；按 round / 座位分层

━━━ 用法 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    python -u code/test_match/probe_critic_residual_r2.py --mode all
    python -u code/test_match/probe_critic_residual_r2.py --mode eval
    python -u code/test_match/probe_critic_residual_r2.py --mode all --finetune
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

HP_SCALE_INC = 20.0      # 现役值网标签尺度：clip(diff / 20)（mcts.py:46 等）
HP_SCALE_NEW = 50.0      # 新 V 标签尺度：G / 50（不 clip，覆盖 ±50 满量程）
DEFAULT_DUMP = "training_history/collect_v3_full"
DEFAULT_CKPT = "checkpoints/posnet_A_k5_m32.pt"
DEFAULT_OUT = "_tmp/critic_r2_probe"

ROUND_BUCKETS = [("r_lt100", 0, 100), ("r_100_300", 100, 300), ("r_gt300", 300, 10 ** 9)]
SEATS = [("p0", 0), ("p1", 1)]


def _log(msg: str) -> None:
    print(f"[critic] {msg}", flush=True)


def _pick_device(dev: str) -> str:
    import torch
    if dev == "cpu":
        return "cpu"
    if dev == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1) 现役 value 网
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def load_value_model(ckpt_path: str):
    """只加载 `value_state` 那一份网（口径逐字照 `az_selfplay.load_three_models`）。"""
    import torch
    from my_ai.network import create_model, model_kwargs_from_ckpt

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "value_state" not in ckpt:
        raise SystemExit(f"{ckpt_path} 里没有 value_state（不是三网拆分 ckpt）")
    kw = model_kwargs_from_ckpt(ckpt)
    vkw = dict(kw)
    if "value_no_bn" in ckpt or "value_gn" in ckpt:
        vkw["no_bn"] = bool(ckpt.get("value_no_bn", False))
        vkw["gn"] = bool(ckpt.get("value_gn", False))
        vkw["gn_groups"] = int(ckpt.get("value_gn_groups", 8))
    vkw["value_pool"] = str(ckpt.get("value_value_pool", kw.get("value_pool", "gap")))
    model = create_model(**vkw)
    model.load_state_dict(ckpt["value_state"])
    model.eval()
    return model, ckpt


def extract_value_features(model, boards, stats, device, batch: int = 512):
    """批量前向，返回 (raw, feat64, feat128)。

    raw     = value_head(state_emb)             ← 未过 tanh 的原始输出
    feat64  = value_head[:2](state_emb)         ← "只换最后一层线性输出"时新头的输入
    feat128 = state_emb (board_emb ⧺ stats_emb) ← "换掉整个 value_head"时新头的输入
    """
    import torch

    n = boards.shape[0]
    out_raw = np.zeros(n, dtype=np.float32)
    f64 = np.empty((n, model.value_head[0].out_features), dtype=np.float16)
    f128 = np.empty((n, model.value_head[0].in_features), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(n, s + batch)
            b = torch.from_numpy(np.asarray(boards[s:e], dtype=np.float32)).to(device)
            st = torch.from_numpy(np.asarray(stats[s:e], dtype=np.float32)).to(device)
            o = model(b, st)
            emb = o["state_emb"]
            h = model.value_head[1](model.value_head[0](emb))     # Linear → ReLU
            raw = model.value_head[2](h).squeeze(-1)
            if s == 0:      # 一次性自检：切出来的 (h → raw) 必须与 forward 的 value 逐位一致
                d = float((raw - o["value"].squeeze(-1)).abs().max())
                if d > 1e-5:
                    raise SystemExit(f"extract 自检失败：切头后 raw 与 forward 不一致 max|Δ|={d:.3e}")
            out_raw[s:e] = raw.detach().float().cpu().numpy()
            f64[s:e] = h.detach().float().cpu().numpy().astype(np.float16)
            f128[s:e] = emb.detach().float().cpu().numpy().astype(np.float16)
    return out_raw, f64, f128


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2) collect：从现成 dump 建 cache（含强一致性自检）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _check_and_load_game(npz_path: str, dump: str) -> dict:
    """读一局三件套 + 硬校验；`reject` 字段非空 ⇒ 该局不合格。"""
    seed = int(os.path.basename(npz_path).split("seed")[1].split(".")[0])
    ents_path = npz_path.replace(".npz", ".ents.jsonl")
    replay_path = os.path.join(dump, f"az_selfplay_seed{seed}.replay.json")
    if not (os.path.exists(ents_path) and os.path.exists(replay_path)):
        return {"seed": seed, "reject": "缺 ents/replay 文件"}
    z = np.load(npz_path)
    with open(ents_path, "r", encoding="utf-8") as fh:
        ents = [json.loads(x) for x in fh]
    with open(replay_path, "r", encoding="utf-8") as fh:
        rp = json.load(fh)
    n = int(len(z["player"]))
    if n == 0 or len(ents) != n:
        return {"seed": seed, "reject": f"行数 npz={n} ents={len(ents)}"}
    pl = z["player"].astype(np.int64)
    pl_e = np.asarray([e["player"] for e in ents], dtype=np.int64)
    rd = np.asarray([e["round"] for e in ents], dtype=np.int64)
    if not np.array_equal(pl, pl_e):
        return {"seed": seed, "reject": "player 序列与 ents 不一致"}
    exp = []
    for s in rp.get("steps", []):
        exp.append((int(s["round"]), 0))
        exp.append((int(s["round"]), 1))
    got = list(zip(rd.tolist(), pl.tolist()))
    if got != exp and got != exp[:-1]:
        return {"seed": seed, "reject": f"round/player 序列与 replay steps 不符（got {len(got)} exp {len(exp)}）"}
    hp = rp.get("result", {}).get("hp")
    if not hp or len(hp) != 2:
        return {"seed": seed, "reject": "replay 缺终局 hp"}
    hp0, hp1 = int(hp[0]), int(hp[1])
    diff0 = hp0 - hp1
    d_true = np.where(pl == 0, float(diff0), -float(diff0)).astype(np.float64)
    z_vt = z["value_target"].astype(np.float64)
    if not (diff0 == 0 and rp.get("result", {}).get("winner") is not None):
        bad = np.abs(z_vt - np.clip(d_true / HP_SCALE_INC, -1.0, 1.0)) > 1e-6
        if bad.any():
            return {"seed": seed, "reject": f"value_target 恒等式不成立 {int(bad.sum())}/{n} 行"}
    hp_us = np.asarray([e["hp_us"] for e in ents], dtype=np.int64)
    hp_opp = np.asarray([e["hp_opp"] for e in ents], dtype=np.int64)
    # ⚠️ 符号约定（关键，踩过一次）：diff 一律取 **hp_us − hp_opp**（p 视角"我方 − 对方"）。
    #   任务书写的是 `hp_opp − hp_us`，但那样只是把 D 与 diff **同时**取反 ⇒ R² 完全不变；
    #   不能混用：现役 value 网的 value_target 恰好是 clip((hp_p − hp_opp)/20)（上面已逐行验证），
    #   所以 D̂_Vinc = 20·raw 只有配 `hp_us − hp_opp` 口径才对得上，否则 R² 会被符号错直接打崩。
    coins_us = np.asarray([e["coins"][int(p)] for e, p in zip(ents, pl)], dtype=np.int64)
    coins_opp = np.asarray([e["coins"][1 - int(p)] for e, p in zip(ents, pl)], dtype=np.int64)
    return {
        "seed": seed, "reject": None,
        "board": z["board"], "stats": z["stats"],
        "player": pl.astype(np.int8), "round": rd.astype(np.int16),
        "hp_us": hp_us.astype(np.int16), "hp_opp": hp_opp.astype(np.int16),
        "coins_us": coins_us.astype(np.int16), "coins_opp": coins_opp.astype(np.int16),
        "skipped": z["search_skipped"].astype(np.int8),
        "inject_src": z["inject_src"].astype(np.int8),
        "value_target": z_vt.astype(np.float32),
        "D_true": d_true.astype(np.float32),
        "diff_t": (hp_us - hp_opp).astype(np.float32),
        "final_hp": (hp0, hp1), "winner": rp.get("result", {}).get("winner"),
        "n_steps": len(rp.get("steps", [])),
    }


_PART_KEYS = ("player", "round", "hp_us", "hp_opp", "coins_us", "coins_opp", "skipped",
              "inject_src", "value_target", "D_true", "diff_t", "f_inc_raw",
              "feat64", "feat128", "stats42")


def cmd_collect(args) -> int:
    t0 = time.time()
    import torch
    torch.set_num_threads(1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.dump, "*.npz")))
    if not files:
        raise SystemExit(f"{args.dump} 里没有 *.npz")
    if args.games:
        files = files[: args.games]
    device = _pick_device(args.device)
    model, _ckpt = load_value_model(args.ckpt)
    model.to(device)
    _log(f"collect: dump={args.dump} 局={len(files)} ckpt={args.ckpt} device={device} "
         f"value_pool={getattr(model, 'value_pool', '?')} stats_dim={model.STATS_DIM}")

    parts: dict[str, list] = {k: [] for k in _PART_KEYS}
    seeds: list[np.ndarray] = []
    game_meta: list[dict] = []
    rejects: list[dict] = []
    t_read = t_fwd = 0.0
    for i, f in enumerate(files):
        _ta = time.time()
        g = _check_and_load_game(f, args.dump)
        t_read += time.time() - _ta
        if g.get("reject"):
            rejects.append({"seed": g["seed"], "why": g["reject"]})
            _log(f"  ✗ seed={g['seed']} 跳过：{g['reject']}")
            continue
        n = len(g["player"])
        _ta = time.time()
        raw, f64, f128 = extract_value_features(model, g["board"], g["stats"], device)
        t_fwd += time.time() - _ta
        gid = len(game_meta)
        seeds.append(np.full(n, g["seed"], dtype=np.int32))
        parts["f_inc_raw"].append(raw)
        parts["feat64"].append(f64)
        parts["feat128"].append(f128)
        parts["stats42"].append(np.asarray(g["stats"], dtype=np.float16))
        for k in _PART_KEYS[:11]:
            parts[k].append(g[k])
        game_meta.append({
            "game_id": gid, "seed": g["seed"], "n_rows": n,
            "final_hp": list(g["final_hp"]), "winner": g["winner"],
            "diff_final_p0": int(g["final_hp"][0] - g["final_hp"][1]),
            "rows_skipped": int(g["skipped"].sum()),
            "mean_absG": float(np.abs(g["D_true"] - g["diff_t"]).mean()),
            "max_round": int(g["round"].max()),
        })
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            _log(f"  … {i + 1}/{len(files)} 局，{sum(len(x) for x in parts['player'])} 行 "
                 f"({time.time() - t0:.0f}s；读 {t_read:.0f}s / 前向 {t_fwd:.0f}s)")

    if not game_meta:
        raise SystemExit("没有任何一局通过校验")
    cache = {k: np.concatenate(v) for k, v in parts.items()}
    cache["game_seed"] = np.concatenate(seeds)
    cache["game_id"] = np.repeat(np.arange(len(game_meta), dtype=np.int16),
                                 np.asarray([m["n_rows"] for m in game_meta], dtype=np.int64))
    cpath = out_dir / "cache.npz"
    np.savez_compressed(cpath, **cache)
    meta = {
        "dump": str(args.dump), "ckpt": str(args.ckpt), "cache": str(cpath),
        "n_games": len(game_meta), "n_rows": int(len(cache["player"])),
        "n_rejected": len(rejects), "rejects": rejects, "games": game_meta,
        "value_pool": getattr(model, "value_pool", "?"),
        "stats_dim": int(model.STATS_DIM),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    _log(f"collect 完成：{len(game_meta)} 局 / {meta['n_rows']} 行 / 拒 {len(rejects)} 局 → {cpath} "
         f"({time.time() - t0:.0f}s, {cpath.stat().st_size / 1e6:.0f} MB)")
    return 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3) 按局切分
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def split_games(cache: dict, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n_games = int(cache["game_id"].max()) + 1
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n_games)
    k = n_train if 0 < n_train < n_games else int(round(n_games * 2 / 3))
    return np.sort(order[:k]), np.sort(order[k:])


def _load_cache(out_dir: Path):
    cpath = out_dir / "cache.npz"
    if not cpath.exists():
        raise SystemExit(f"没有 cache：{cpath}（先跑 --mode collect）")
    z = np.load(cpath)
    cache = {k: z[k] for k in z.files}
    mp = out_dir / "cache_meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    return cache, meta


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4) train：V_new（换头 / 可选解冻骨干）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _huber(pred, target, delta):
    import torch
    d = pred - target
    a = d.abs()
    return torch.where(a <= delta, 0.5 * d * d, delta * (a - 0.5 * delta)).mean()


def _r2_torch(pred, target):
    e = pred - target
    return float(1.0 - e.var(unbiased=False) / target.var(unbiased=False))


def train_linear_head(feat, y, tr_mask, va_mask, args, tag="", seed=0) -> tuple[np.ndarray, float, dict]:
    """冻结骨干 + 新线性头（零初始化 ⇒ 起点等价于 V0）。feat: (N,d) f16；y: 已归一到 ±1 尺度。"""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(seed) + 101)      # 可复现：minibatch 顺序也定死
    device = _pick_device(args.device)
    X = torch.from_numpy(np.asarray(feat, dtype=np.float32))
    Y = torch.from_numpy(np.asarray(y, dtype=np.float32))
    lin = torch.nn.Linear(X.shape[1], 1).to(device)
    with torch.no_grad():
        lin.weight.zero_(); lin.bias.zero_()
    opt = torch.optim.Adam(lin.parameters(), lr=args.lr)
    Xtr = X[tr_mask].to(device); Ytr = Y[tr_mask].to(device)
    Xva = X[va_mask].to(device); Yva = Y[va_mask].to(device)
    ntr = Xtr.shape[0]
    bs = min(args.batch, ntr)
    curve = []
    for ep in range(args.epochs):
        perm = torch.randperm(ntr, device=device)
        tot, nb = 0.0, 0
        for s in range(0, ntr, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = _huber(lin(Xtr[idx]).squeeze(-1), Ytr[idx], args.huber_delta)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        with torch.no_grad():
            pva = lin(Xva).squeeze(-1)
            lva = float(_huber(pva, Yva, args.huber_delta).item())
            r2va = _r2_torch(pva, Yva)
            r2tr = _r2_torch(lin(Xtr).squeeze(-1), Ytr)
        curve.append({"epoch": ep + 1, "train_huber": tot / max(nb, 1), "val_huber": lva,
                      "train_r2": r2tr, "val_r2": r2va})
        _log(f"  [{tag}] ep{ep + 1:02d}/{args.epochs} train_huber={tot / max(nb, 1):.5f} "
             f"val_huber={lva:.5f} train_r2={r2tr:+.4f} val_r2={r2va:+.4f}")
    w = lin.weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
    b = float(lin.bias.detach().cpu().numpy()[0])
    return w, b, {"tag": tag, "dim": int(X.shape[1]), "curve": curve, "lr": args.lr,
                  "epochs": args.epochs, "huber_delta": args.huber_delta,
                  "init": "zero"}


def _read_boards(meta: dict, gids, dump: str):
    seeds = {int(g["game_id"]): int(g["seed"]) for g in meta["games"]}
    bb, ss = [], []
    for g in gids:
        z = np.load(os.path.join(dump, f"az_selfplay_seed{seeds[int(g)]}.npz"))
        bb.append(np.asarray(z["board"], dtype=np.float16))
        ss.append(np.asarray(z["stats"], dtype=np.float16))
    return np.concatenate(bb), np.concatenate(ss)


def train_finetune(cache, meta, tr_games, va_games, args):
    """解冻骨干全量微调（可选臂）：换线性头 + 全参数 Adam(lr=1e-4)。"""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(args.split_seed) + 202)   # 可复现
    device = _pick_device(args.device)
    model, _ = load_value_model(args.ckpt)
    with torch.no_grad():
        model.value_head[2].weight.zero_(); model.value_head[2].bias.zero_()
    model.to(device).train()
    gid = cache["game_id"]
    trm = np.isin(gid, tr_games); vam = np.isin(gid, va_games)
    scale = HP_SCALE_NEW if args.new_target == "residual" else HP_SCALE_INC
    _log(f"  [finetune] 读回 board+stats（train {len(tr_games)} / val {len(va_games)} 局，"
         f"label scale={scale:g}, target={args.new_target}）")
    btr, str_ = _read_boards(meta, tr_games, meta["dump"])
    bva, sva = _read_boards(meta, va_games, meta["dump"])
    if args.new_target == "residual":
        ytr = (cache["D_true"][trm] - cache["diff_t"][trm]) / scale
        yva = (cache["D_true"][vam] - cache["diff_t"][vam]) / scale
    else:
        ytr = cache["D_true"][trm] / scale
        yva = cache["D_true"][vam] / scale
    Ytr = torch.from_numpy(ytr.astype(np.float32)).to(device)
    Yva = torch.from_numpy(yva.astype(np.float32)).to(device)
    Btr = torch.from_numpy(btr); Str = torch.from_numpy(str_)
    Bva = torch.from_numpy(bva).to(device); Sva = torch.from_numpy(sva).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr_ft)
    ntr = Btr.shape[0]
    bs = min(args.batch, ntr)
    curve = []
    for ep in range(args.epochs_ft):
        perm = torch.randperm(ntr)
        tot, nb = 0.0, 0
        for s in range(0, ntr, bs):
            idx = perm[s:s + bs]
            b = Btr[idx].to(device, non_blocking=True).float()
            st = Str[idx].to(device, non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            loss = _huber(model(b, st)["value"].squeeze(-1), Ytr[idx], args.huber_delta)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        model.eval()
        with torch.no_grad():
            pv = []
            for s in range(0, Bva.shape[0], 1024):
                pv.append(model(Bva[s:s + 1024].float(), Sva[s:s + 1024].float())["value"].squeeze(-1))
            pv = torch.cat(pv)
        lva = float(_huber(pv, Yva, args.huber_delta).item())
        r2va = _r2_torch(pv, Yva)
        model.train()
        curve.append({"epoch": ep + 1, "train_huber": tot / max(nb, 1), "val_huber": lva,
                      "val_r2": r2va})
        _log(f"  [finetune] ep{ep + 1:02d}/{args.epochs_ft} train_huber={tot / max(nb, 1):.5f} "
             f"val_huber={lva:.5f} val_r2={r2va:+.4f}")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return sd, {"tag": "Vnew_finetune", "curve": curve, "lr": args.lr_ft,
                "epochs": args.epochs_ft, "new_target": args.new_target, "label_scale": scale}


def cmd_train(args) -> int:
    import torch
    torch.set_num_threads(1)
    out_dir = Path(args.out)
    cache, meta = _load_cache(out_dir)
    if not meta and (out_dir / "cache_meta.json").exists():
        meta = json.loads((out_dir / "cache_meta.json").read_text(encoding="utf-8"))
    tr_games, va_games = split_games(cache, args.n_train_games, args.split_seed)
    gid = cache["game_id"]
    trm = np.isin(gid, tr_games); vam = np.isin(gid, va_games)
    _log(f"train: 训练局 {len(tr_games)} ({int(trm.sum())} 行) / 留出局 {len(va_games)} "
         f"({int(vam.sum())} 行)；按局切分，同局样本不跨集")
    _log(f"train: skipped 占比 all={float(cache['skipped'].mean()):.3f} "
         f"train={float(cache['skipped'][trm].mean()):.3f} val={float(cache['skipped'][vam].mean()):.3f}")
    D = cache["D_true"].astype(np.float64)
    G = D - cache["diff_t"].astype(np.float64)

    heads: dict[str, dict] = {}
    specs = [
        ("Vnew_res_feat64", "feat64", G / HP_SCALE_NEW, "residual", HP_SCALE_NEW),
        ("Vnew_abs_feat64", "feat64", D / HP_SCALE_INC, "absolute", HP_SCALE_INC),
        ("Vnew_res_feat128", "feat128", G / HP_SCALE_NEW, "residual", HP_SCALE_NEW),
    ]
    for i, (tag, fk, y, tgt, sc) in enumerate(specs):
        w, b, info = train_linear_head(cache[fk], np.asarray(y, dtype=np.float32), trm, vam,
                                       args, tag=tag, seed=int(args.split_seed) + i)
        heads[tag] = {"w": w, "b": b, **info, "feat": fk, "new_target": tgt, "label_scale": sc}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "heads_linear.npz",
             **{f"{k}__{p}": heads[k][p] for k in heads for p in ("w", "b")})
    tlog = {k: {kk: vv for kk, vv in v.items() if kk not in ("w", "b")} for k, v in heads.items()}
    tlog.update({"n_train_games": len(tr_games), "n_val_games": len(va_games),
                 "train_games": tr_games.tolist(), "val_games": va_games.tolist(),
                 "split_seed": args.split_seed, "n_train_games_arg": args.n_train_games})
    if args.finetune:
        sd, ftinfo = train_finetune(cache, meta, tr_games, va_games, args)
        torch.save({"value_state": sd, "meta": ftinfo}, out_dir / "head_finetune.pt")
        tlog["Vnew_finetune"] = ftinfo
        _log(f"train: 解冻骨干臂 → {out_dir / 'head_finetune.pt'}")
    (out_dir / "train_log.json").write_text(json.dumps(tlog, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    _log(f"train: 线性头 → {out_dir / 'heads_linear.npz'}")
    return 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5) 指标：按局 cluster bootstrap 的 R²（D 表述）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _suff(game_id: np.ndarray, n_games: int, D, G, err) -> dict:
    """每局的充分统计量：n / ΣD / ΣD² / ΣG / ΣG² / Σe / Σe²。"""
    gi = np.asarray(game_id, dtype=np.int64)
    return {
        "n": np.bincount(gi, minlength=n_games).astype(np.float64),
        "sd": np.bincount(gi, weights=D, minlength=n_games),
        "sd2": np.bincount(gi, weights=D * D, minlength=n_games),
        "sg": np.bincount(gi, weights=G, minlength=n_games),
        "sg2": np.bincount(gi, weights=G * G, minlength=n_games),
        "se": np.bincount(gi, weights=err, minlength=n_games),
        "se2": np.bincount(gi, weights=err * err, minlength=n_games),
    }


def _var_from(s, s2, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
        return np.maximum(s2 / n - m * m, 0.0)


def _r2_from_suff(s: dict, w: np.ndarray) -> tuple[float, float, float, float]:
    """w = 每局 multiplicity。返回 (R²_total, R²_residual, Var(D_true), Var(G))。"""
    w = np.asarray(w, dtype=np.float64)
    n = float(w @ s["n"])
    if n <= 1:
        return float("nan"), float("nan"), float("nan"), float("nan")
    vd = float(_var_from(w @ s["sd"], w @ s["sd2"], n))
    vg = float(_var_from(w @ s["sg"], w @ s["sg2"], n))
    ve = float(_var_from(w @ s["se"], w @ s["se2"], n))
    r2t = 1.0 - ve / vd if vd > 1e-12 else float("nan")
    r2r = 1.0 - ve / vg if vg > 1e-12 else float("nan")
    return r2t, r2r, vd, vg


def _cells(cache: dict) -> list[tuple[str, np.ndarray]]:
    rd = cache["round"].astype(np.int64)
    pl = cache["player"].astype(np.int64)
    sk = cache["skipped"].astype(np.int64) > 0
    cells = [("ALL", np.ones(len(rd), dtype=bool)), ("noskip", ~sk), ("onlyskip", sk)]
    for nm, lo, hi in ROUND_BUCKETS:
        cells.append((nm, (rd >= lo) & (rd < hi)))
    for nm, s in SEATS:
        cells.append((nm, pl == s))
    return cells


def eval_predictor(cache: dict, D_hat: np.ndarray, name: str, boot: int, seed: int) -> dict:
    gid = np.asarray(cache["game_id"], dtype=np.int64)
    n_games = int(gid.max()) + 1
    D = cache["D_true"].astype(np.float64)
    diff = cache["diff_t"].astype(np.float64)
    G = D - diff
    err = D - np.asarray(D_hat, dtype=np.float64)
    ok = np.isfinite(err)
    res: dict = {"predictor": name, "cells": {}}
    for cname, mask in _cells(cache):
        idx = np.where(mask & ok)[0]
        if idx.size < 20:
            res["cells"][cname] = {"n_rows": int(idx.size), "n_games": 0}
            continue
        s = _suff(gid[idx], n_games, D[idx], G[idx], err[idx])
        one = np.ones(n_games)
        r2t, r2r, vd, vg = _r2_from_suff(s, one)
        out = {
            "n_rows": int(idx.size), "n_games": int(np.unique(gid[idx]).size),
            "R2_total": r2t, "R2_residual": r2r,
            "Var(D_true)": vd, "Var(G)": vg, "Var(err)": float(np.var(err[idx])),
            "mean_err": float(np.mean(err[idx])),
            # 标准差口径（惩罚偏置）的 R²，作对照：1 − MSE / Var
            "R2_total_se": float(1.0 - np.mean(err[idx] ** 2) / max(np.var(D[idx]), 1e-12)),
            "R2_residual_se": float(1.0 - np.mean(err[idx] ** 2) / max(np.var(G[idx]), 1e-12)),
        }
        present = np.unique(gid[idx])
        if boot > 0 and present.size > 2:
            rng = np.random.default_rng(int(seed) + 17)
            bt = np.empty(boot); br = np.empty(boot)
            for b in range(boot):
                pick = rng.choice(present, size=present.size, replace=True)
                w = np.bincount(pick, minlength=n_games).astype(np.float64)
                bt[b], br[b], _, _ = _r2_from_suff(s, w)
            out["ci_total"] = [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))]
            out["ci_residual"] = [float(np.nanpercentile(br, 2.5)), float(np.nanpercentile(br, 97.5))]
            out["boot"] = int(boot)
        res["cells"][cname] = out
    return res


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6) 参考臂：3 特征 / 43 特征线性回归（只在训练局拟合）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def fit_linear_baseline(Xtr, ytr, ridge=0.0):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    A = np.hstack([(Xtr - mu) / sd, np.ones((Xtr.shape[0], 1))])
    reg = np.zeros((A.shape[1], A.shape[1]))
    if ridge > 0:
        reg[:-1, :-1] = ridge * np.eye(A.shape[1] - 1)
    w = np.linalg.solve(A.T @ A + reg, A.T @ np.asarray(ytr, dtype=np.float64))
    return {"w": w[:-1], "b": float(w[-1]), "mu": mu, "sd": sd}


def apply_linear_baseline(m, X):
    X = np.asarray(X, dtype=np.float64)
    return ((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]


def fit_mlp_stats(cache: dict, trm: np.ndarray, args, scale: float) -> np.ndarray:
    """参考臂：**只看 stats42 + round** 的小 MLP（43→64→1）。说明"信息在不在 stats 里"。

    只在训练局上拟合 ⇒ 留出局的读数是样本外的。返回全部行的 Ĝ（HP 单位，不是归一化尺度）。
    """
    import torch
    torch.set_num_threads(1)
    device = _pick_device(args.device)
    X = np.hstack([cache["stats42"].astype(np.float32),
                   (cache["round"].astype(np.float32) / 500.0)[:, None]])
    D = cache["D_true"].astype(np.float64)
    G = D - cache["diff_t"].astype(np.float64)
    Xtr = torch.from_numpy(X[trm]).to(device)
    ytr = torch.from_numpy((G[trm] / scale).astype(np.float32)).to(device)
    torch.manual_seed(1234)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n = Xtr.shape[0]
    bs = 2048
    for ep in range(40):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(Xtr[idx]).squeeze(-1), ytr[idx])
            loss.backward()
            opt.step()
    net.eval()
    out = np.empty(X.shape[0], dtype=np.float32)
    with torch.no_grad():
        for s in range(0, X.shape[0], 8192):
            e = min(X.shape[0], s + 8192)
            out[s:e] = net(torch.from_numpy(X[s:e]).to(device)).squeeze(-1).cpu().numpy()
    return out.astype(np.float64) * scale


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7) eval
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _compile_predictors(cache, meta, tr_games, va_games, args) -> dict[str, np.ndarray]:
    import torch
    torch.set_num_threads(1)
    out_dir = Path(args.out)
    gid = cache["game_id"]
    trm = np.isin(gid, tr_games)
    vam = np.isin(gid, va_games)
    D = cache["D_true"].astype(np.float64)
    diff = cache["diff_t"].astype(np.float64)
    G = D - diff
    raw = cache["f_inc_raw"].astype(np.float64)
    preds: dict[str, np.ndarray] = {"V0(当前差)": diff.copy()}
    preds["Vinc_dep 20tanh (D^=20tanh(raw))"] = HP_SCALE_INC * np.tanh(raw)
    preds["Vinc_notanh 20raw"] = HP_SCALE_INC * raw
    preds["[对照] Vinc 当残差 20tanh+diff"] = diff + HP_SCALE_INC * np.tanh(raw)
    preds["[对照] Vinc 当残差 20raw+diff"] = diff + HP_SCALE_INC * raw

    hz_path = out_dir / "heads_linear.npz"
    if hz_path.exists():
        hz = np.load(hz_path)
        names = {"Vnew_res_feat64": "Vnew(res,换最后一层)",
                 "Vnew_abs_feat64": "Vnew(abs,标签D/20)",
                 "Vnew_res_feat128": "Vnew(res,换整个头)"}
        for tag, label in names.items():
            if f"{tag}__w" not in hz.files:
                continue
            w = hz[f"{tag}__w"].astype(np.float64); b = float(hz[f"{tag}__b"])
            fk = "feat64" if "feat64" in tag else "feat128"
            f = cache[fk].astype(np.float64) @ w + b
            if "_res_" in tag:
                preds[label] = diff + HP_SCALE_NEW * f
            else:
                preds[label] = HP_SCALE_INC * f
        # 闭式最小二乘（Huber-free）⇒ 检验"线性头是否收敛到最优"
        for tag, label, tgt, sc in (
                ("OLS_res_feat64", "[参照] OLS 线性头 G/50", G, HP_SCALE_NEW),
                ("OLS_abs_feat64", "[参照] OLS 线性头 D/20", D, HP_SCALE_INC)):
            F = cache["feat64"].astype(np.float64)
            m = fit_linear_baseline(F[trm], tgt[trm] / sc, ridge=1e-6 * int(trm.sum()))
            f = apply_linear_baseline(m, F)
            preds[label] = (diff + sc * f) if tgt is G else (sc * f)
    ftp = out_dir / "head_finetune.pt"
    if ftp.exists() and args.eval_finetune:
        blob = torch.load(ftp, map_location="cpu", weights_only=False)
        vm, _ = load_value_model(args.ckpt)
        vm.load_state_dict(blob["value_state"])
        dev = _pick_device(args.device)
        vm.to(dev).eval()
        ft = np.full(len(D), np.nan)
        seeds = {int(g["game_id"]): int(g["seed"]) for g in meta["games"]}
        with torch.no_grad():
            for g in va_games:
                idx = np.where(vam & (gid == g))[0]
                if idx.size == 0:
                    continue
                z = np.load(os.path.join(meta["dump"], f"az_selfplay_seed{seeds[int(g)]}.npz"))
                bb = np.asarray(z["board"]); ss = np.asarray(z["stats"])
                for s in range(0, bb.shape[0], 1024):
                    e = min(bb.shape[0], s + 1024)
                    o = vm(torch.from_numpy(np.asarray(bb[s:e], dtype=np.float32)).to(dev),
                           torch.from_numpy(np.asarray(ss[s:e], dtype=np.float32)).to(dev))
                    ft[idx[s:e]] = o["value"].squeeze(-1).detach().cpu().numpy()
        sc = float(blob.get("meta", {}).get("label_scale", HP_SCALE_NEW))
        if blob.get("meta", {}).get("new_target", "residual") == "residual":
            preds["Vnew_finetune(解冻骨干,res)"] = diff + sc * ft
        else:
            preds["Vnew_finetune(解冻骨干,abs)"] = sc * ft

    # 参考臂
    X3 = np.stack([diff, cache["coins_us"].astype(np.float64),
                   cache["round"].astype(np.float64)], axis=1)
    m3 = fit_linear_baseline(X3[trm], G[trm])
    preds["lin3(diff+coins+round)"] = diff + apply_linear_baseline(m3, X3)
    X43 = np.hstack([cache["stats42"].astype(np.float64),
                     cache["round"].astype(np.float64)[:, None]])
    m43 = fit_linear_baseline(X43[trm], G[trm], ridge=1e-3)
    preds["lin43(stats42+round)"] = diff + apply_linear_baseline(m43, X43)
    if not args.no_mlp_ref:
        fmlp = fit_mlp_stats(cache, trm, args, HP_SCALE_NEW)
        preds["mlp43(stats42+round, MLP)"] = diff + fmlp
    return preds


def _extra_report(cache, va_games, results, G, D, diff, raw) -> dict:
    gid = cache["game_id"]; rd = cache["round"].astype(np.int64)
    pl = cache["player"].astype(np.int64)
    va = np.isin(gid, va_games)
    out: dict = {}
    out["Var_D_true"] = float(np.var(D[va]))
    out["Var_G"] = float(np.var(G[va]))
    out["Var_diff_t"] = float(np.var(diff[va]))
    out["Var_G_over_Var_D"] = out["Var_G"] / out["Var_D_true"]
    out["mean_abs_G"] = float(np.mean(np.abs(G[va])))
    out["mean_abs_D"] = float(np.mean(np.abs(D[va])))
    # ⚠️ 局间/局内分解**必须按座位分开做**：把 p0/p1 混在一起时，D 与 diff 同时反号
    #   ⇒ 每局的 mean(G) 恒 ≈ 0 ⇒ 局间分量恒 0（退化）。下面按座位各算一次。
    def _decomp(mask):
        g = gid[va][mask]; y = G[va][mask]
        ug = np.unique(g)
        gm = np.asarray([y[g == k].mean() for k in ug])
        cnt = np.asarray([(g == k).sum() for k in ug], dtype=np.float64)
        vt = float(np.var(y))
        bt = float(np.sum(cnt * (gm - y.mean()) ** 2) / cnt.sum())
        # 局 × round 桶 组均值（留出局上 in-sample 拟合 ⇒ "粗局面能给的上界"）
        bu = np.zeros(len(y), dtype=np.int64)
        r = rd[va][mask]
        for i, (_nm, lo, hi) in enumerate(ROUND_BUCKETS):
            bu[(r >= lo) & (r < hi)] = i + 1
        key = g.astype(np.int64) * 10 + bu
        pred = np.zeros(len(y))
        for k in np.unique(key):
            m = key == k
            pred[m] = y[m].mean()
        return {"n_rows": int(mask.sum()), "Var_G": vt, "between": bt, "within": vt - bt,
                "between_share": bt / vt if vt > 0 else float("nan"),
                "groupmean_R2_residual": float(1.0 - np.var(y - pred) / vt) if vt > 0 else float("nan")}
    for nm, s in SEATS:
        out[f"decomp_{nm}"] = _decomp(pl[va] == s)
    out["decomp_pooled_note"] = ("p0/p1 混算时 D 与 diff 同时反号 ⇒ 每局 mean(G)≈0 ⇒ "
                                 "局间分量恒 0（退化），故分解按座位分开报")
    # 每个预测器的名义读数（供文档引用）
    out["R2_residual_of"] = {r["predictor"]: r["cells"]["ALL"].get("R2_residual")
                             for r in results}
    rawv = raw[va]; Dv = D[va]; Gv = G[va]
    out["corr_raw_vs_D_true"] = float(np.corrcoef(rawv, Dv)[0, 1])
    out["corr_raw_vs_G"] = float(np.corrcoef(rawv, Gv)[0, 1])
    out["std_raw"] = float(np.std(rawv))
    out["std_D_over20"] = float(np.std(Dv / HP_SCALE_INC))
    out["std_G_over20"] = float(np.std(Gv / HP_SCALE_INC))
    out["std_G_over50"] = float(np.std(Gv / HP_SCALE_NEW))
    out["frac_abs_raw_gt1"] = float(np.mean(np.abs(rawv) > 1.0))
    out["frac_abs_D_gt20"] = float(np.mean(np.abs(Dv) > HP_SCALE_INC))
    out["frac_abs_G_gt20"] = float(np.mean(np.abs(Gv) > HP_SCALE_INC))
    out["n_rows_skipped_val"] = int((cache["skipped"][va] > 0).sum())
    return out


def _fmt_ci(c: dict, key="ci_residual") -> str:
    ci = c.get(key)
    return "—" if not ci else f"[{ci[0]:+.3f},{ci[1]:+.3f}]"


def _print_tables(payload: dict) -> None:
    _log("=" * 132)
    _log(f"留出局 {payload['n_val_games']} 局 / {payload['n_val_rows']} 行；skipped 占比 "
         f"all={payload['skipped_share']:.3f} train={payload['skipped_share_train']:.3f} "
         f"val={payload['skipped_share_val']:.3f}；bootstrap={payload['boot']} 次（按局）")
    _log(f"{'预测器':34s} {'R2_total':>10s} {'R2_residual':>12s} {'res 95%CI':>20s} "
         f"{'t_se':>8s} {'r_se':>8s} {'mean_err':>9s}")
    for r in payload["results"]:
        c = r["cells"]["ALL"]
        if "R2_total" not in c:
            continue
        _log(f"{r['predictor']:34s} {c['R2_total']:+10.4f} {c['R2_residual']:+12.4f} "
             f"{_fmt_ci(c):>20s} {c['R2_total_se']:+8.3f} {c['R2_residual_se']:+8.3f} "
             f"{c['mean_err']:+9.3f}")
    for layer in ["noskip", "onlyskip", "r_lt100", "r_100_300", "r_gt300", "p0", "p1"]:
        _log("-" * 132)
        _log(f"分层 cell = {layer}")
        _log(f"{'预测器':34s} {'n_rows':>7s} {'n_games':>7s} {'R2_total':>10s} "
             f"{'R2_residual':>12s} {'res 95%CI':>20s}")
        for r in payload["results"]:
            c = r["cells"].get(layer) or {}
            if "R2_residual" not in c:
                continue
            _log(f"{r['predictor']:34s} {c['n_rows']:>7d} {c['n_games']:>7d} "
                 f"{c['R2_total']:+10.4f} {c['R2_residual']:+12.4f} {_fmt_ci(c):>20s}")
    e = payload["extra"]
    _log("=" * 132)
    _log(f"Var(D_true)={e['Var_D_true']:.3f} Var(G)={e['Var_G']:.3f} "
         f"(ratio={e['Var_G_over_Var_D']:.3f}) Var(diff_t)={e['Var_diff_t']:.3f} "
         f"mean|G|={e['mean_abs_G']:.3f} mean|D|={e['mean_abs_D']:.3f}")
    for nm in ("p0", "p1"):
        d = e.get(f"decomp_{nm}") or {}
        if d:
            _log(f"Var(G) 分解[{nm}]：总={d['Var_G']:.3f} 局间={d['between']:.3f}"
                 f"({100 * d['between_share']:.1f}%) 局内={d['within']:.3f}"
                 f"({100 * (1 - d['between_share']):.1f}%)；"
                 f"局×round桶 组均值 in-sample R²_residual={d['groupmean_R2_residual']:.3f}")
    _log(f"std(raw)={e['std_raw']:.3f} std(D/20)={e['std_D_over20']:.3f} "
         f"std(G/20)={e['std_G_over20']:.3f} std(G/50)={e['std_G_over50']:.3f}；"
         f"corr(raw,D_true)={e['corr_raw_vs_D_true']:+.4f} corr(raw,G)={e['corr_raw_vs_G']:+.4f}；"
         f"|raw|>1={e['frac_abs_raw_gt1']:.3f} |D|>20={e['frac_abs_D_gt20']:.3f} "
         f"|G|>20={e['frac_abs_G_gt20']:.3f}")
    for tag, info in (payload.get("train_log") or {}).items():
        if not isinstance(info, dict) or not info.get("curve"):
            continue
        _log(f"训练曲线 {tag}（lr={info.get('lr')} epochs={info.get('epochs')}）:")
        for p in info["curve"]:
            _log("   " + json.dumps(p, ensure_ascii=False))


def cmd_eval(args) -> int:
    import torch
    torch.set_num_threads(1)
    out_dir = Path(args.out)
    cache, meta = _load_cache(out_dir)
    tr_games, va_games = split_games(cache, args.n_train_games, args.split_seed)
    gid = cache["game_id"]
    va = np.isin(gid, va_games)
    _log(f"eval: 只在留出局上评 —— {len(va_games)} 局 / {int(va.sum())} 行 "
         f"(训练局 {len(tr_games)} / {int(np.isin(gid, tr_games).sum())} 行不参与读数)")
    D = cache["D_true"].astype(np.float64)
    G = D - cache["diff_t"].astype(np.float64)
    preds = _compile_predictors(cache, meta, tr_games, va_games, args)
    _log(f"eval: 预测器 {len(preds)} 个")
    results = []
    for name, D_hat in preds.items():
        dh = np.where(va, D_hat, np.nan)
        r = eval_predictor(cache, dh, name, args.boot, args.split_seed)
        results.append(r)
        c = r["cells"]["ALL"]
        _log(f"  {name:34s} R²_total={c['R2_total']:+.4f} R²_residual={c['R2_residual']:+.4f} "
             f"CI={_fmt_ci(c)}")
    extra = _extra_report(cache, va_games, results, G, D, cache["diff_t"].astype(np.float64),
                          cache["f_inc_raw"].astype(np.float64))
    tlog_path = out_dir / "train_log.json"
    tlog = json.loads(tlog_path.read_text(encoding="utf-8")) if tlog_path.exists() else {}
    payload = {
        "n_games": int(cache["game_id"].max()) + 1, "n_rows": int(len(D)),
        "n_val_games": len(va_games), "n_val_rows": int(va.sum()),
        "split_seed": args.split_seed, "n_train_games_arg": args.n_train_games,
        "skipped_share": float(cache["skipped"].mean()),
        "skipped_share_train": float(cache["skipped"][np.isin(gid, tr_games)].mean()),
        "skipped_share_val": float(cache["skipped"][va].mean()),
        "boot": args.boot,
        "results": results, "extra": extra,
        "train_log": {k: v for k, v in tlog.items() if isinstance(v, dict) and v.get("curve")},
        "ckpt": str(args.ckpt), "dump": str(meta.get("dump", args.dump)),
    }
    (out_dir / "eval_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    _print_tables(payload)
    _log(f"eval 完成 → {out_dir / 'eval_results.json'}")
    return 0


def cmd_report(args) -> int:
    """把 eval_results.json 渲染成 markdown（直接贴进 docs/）。"""
    out_dir = Path(args.out)
    p = json.loads((out_dir / "eval_results.json").read_text(encoding="utf-8"))
    L: list[str] = []
    L.append(f"留出局 **{p['n_val_games']} 局 / {p['n_val_rows']} 行**"
             f"（训练局 {p['n_games'] - p['n_val_games']} 局不参与读数；"
             f"按局 cluster bootstrap {p['boot']} 次）。\n")
    L.append("| 预测器 | R²_total | R²_residual | R²_residual 95%CI | R²_res(SE口径) | mean err |")
    L.append("|---|---|---|---|---|---|")
    for r in p["results"]:
        c = r["cells"]["ALL"]
        if "R2_total" not in c:
            continue
        L.append(f"| `{r['predictor']}` | {c['R2_total']:+.4f} | **{c['R2_residual']:+.4f}** | "
                 f"{_fmt_ci(c)} | {c['R2_residual_se']:+.4f} | {c['mean_err']:+.3f} |")
    L.append("")
    for layer, title in [("noskip", "不含 skipped 决策"), ("onlyskip", "只含 skipped 决策"),
                         ("r_lt100", "round < 100"), ("r_100_300", "round 100–300"),
                         ("r_gt300", "round > 300"), ("p0", "座位 p0"), ("p1", "座位 p1")]:
        L.append(f"### 分层：{title}（cell=`{layer}`）\n")
        L.append("| 预测器 | n_rows | n_games | R²_total | R²_residual | R²_residual 95%CI |")
        L.append("|---|---|---|---|---|---|")
        any_row = False
        for r in p["results"]:
            c = r["cells"].get(layer) or {}
            if "R2_residual" not in c:
                continue
            any_row = True
            L.append(f"| `{r['predictor']}` | {c['n_rows']} | {c['n_games']} | "
                     f"{c['R2_total']:+.4f} | **{c['R2_residual']:+.4f}** | {_fmt_ci(c)} |")
        if not any_row:
            L.append("| _（该 cell 样本不足，未计算）_ | | | | | |")
        L.append("")
    e = p["extra"]
    L.append("### 方差口径（留出局）\n")
    L.append("| 量 | 值 |")
    L.append("|---|---|")
    rows = [("Var(D_true)", e["Var_D_true"]), ("Var(G)", e["Var_G"]),
            ("Var(diff_t)", e["Var_diff_t"]), ("Var(G)/Var(D_true)", e["Var_G_over_Var_D"]),
            ("mean abs G", e["mean_abs_G"]), ("mean abs D_true", e["mean_abs_D"]),
            ("std(raw) 现役值网原始输出", e["std_raw"]),
            ("std(D_true/20)（现役标签尺度）", e["std_D_over20"]),
            ("std(G/20)", e["std_G_over20"]), ("std(G/50)（新 V 标签尺度）", e["std_G_over50"]),
            ("corr(raw, D_true)", e["corr_raw_vs_D_true"]),
            ("corr(raw, G)", e["corr_raw_vs_G"]),
            ("|D_true|>20 行占比（现役标签被 clip 的比例）", e["frac_abs_D_gt20"]),
            ("|G|>20 行占比", e["frac_abs_G_gt20"]),
            ("|raw|>1 行占比（现役输出超 tanh 线性区）", e["frac_abs_raw_gt1"])]
    for k, v in rows:
        L.append(f"| {k} | {v:.4f} |")
    L.append("")
    L.append("### 局间 / 局内分解（**按座位分开算**；p0/p1 混算会退化）\n")
    L.append("| 座位 | n_rows | Var(G) | 局间分量 | 局间占比 | 局×round桶 组均值 in-sample R²_residual |")
    L.append("|---|---|---|---|---|---|")
    for nm in ("p0", "p1"):
        d = (e.get(f"decomp_{nm}") or {})
        if not d:
            continue
        L.append(f"| {nm} | {d['n_rows']} | {d['Var_G']:.3f} | {d['between']:.3f} | "
                 f"{100 * d['between_share']:.1f}% | {d['groupmean_R2_residual']:+.4f} |")
    L.append(f"\n> {e.get('decomp_pooled_note', '')}\n")
    md = "\n".join(L)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    _log(f"report → {out_dir / 'report.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="值网 vs 当前血量差：R²_residual 探针")
    ap.add_argument("--mode", default="all",
                    choices=["collect", "train", "eval", "report", "all"])
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--games", type=int, default=0, help="collect 只收前 N 局（0 = 全部）")
    ap.add_argument("--n-train-games", type=int, default=128, help="训练局数（0 = 2/3）")
    ap.add_argument("--split-seed", type=int, default=20261117)
    ap.add_argument("--new-target", default="residual", choices=["residual", "absolute"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="冻结骨干时线性头 lr（Adam）。1e-4 在 64 维特征上 12 epoch 训不到位，"
                         "1e-3 与闭式 OLS 的读数一致（见 [参照] OLS 两行）")
    ap.add_argument("--huber-delta", type=float, default=0.04)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--finetune", action="store_true", default=True,
                    help="额外训一个解冻骨干全量微调臂（默认开；--no-finetune 关）")
    ap.add_argument("--no-finetune", dest="finetune", action="store_false")
    ap.add_argument("--epochs-ft", type=int, default=8)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--eval-finetune", action="store_true", default=True)
    ap.add_argument("--no-eval-finetune", dest="eval_finetune", action="store_false")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-mlp-ref", action="store_true",
                    help="不算参考臂 mlp43（只看 stats42+round 的小 MLP）")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    _log(f"argv={' '.join(sys.argv[1:])}")
    rc = {"collect": cmd_collect, "train": cmd_train, "eval": cmd_eval,
          "report": cmd_report}.get(
        args.mode, lambda a: (cmd_collect(a) or cmd_train(a) or cmd_eval(a) or cmd_report(a)))(args)
    _log(f"总耗时 {time.time() - t0:.1f}s rc={rc}")
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
