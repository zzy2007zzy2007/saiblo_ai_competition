"""把 **PPO 的类先验**蒸馏成"能看棋盘的小网"（`tiny_cnn`）或对照臂（`stats_mlp`）—— 离线、单进程。

## 要回答的问题（用户的假设 + 技术修正）

用户：*"用类先验的小 MLP 去蒸馏现在的 PPO 动作类网，先验没效也许只是那个 MLP 训练不好。"*
修正（M8 的读数）：**类决策 98% 由棋盘 embedding 驱动、stats 只解释 22%**，而历史先验是
**stats-only（42→24）** ⇒ 蒸馏进 stats-MLP 会**结构性**丢掉棋盘信息。所以：

* `--distill-prior-to tiny_cnn`（**首选**）：2 层 conv（28→16→16）+ GAP + (16+42)→24，**7,784 参数**，
  能看棋盘；每节点 ~0.1 ms（×512/决策 ≈ 50 ms，+2% of 2.7 s）。
* `--distill-prior-to stats_mlp`（**对照臂**）：历史那套 42→128→128→24 + Sigmoid（架构**逐字照抄**
  `sparse_ucb._StatsPriorNet`，产物能被 `AZAI_SPARSE_UCB_PRIOR_CKPT=` 直接加载）。
* 顺带**一定要报**：**历史 stats-MLP（`stats_mlp_bce_e30.pt`）相对 PPO 的一致率**——如果它本来就只有
  30-40%，那"先验没效"就有了定量解释（= 先验本身看不见棋盘），不用归咎于"训练质量"。

## 数据（**不新采**）

`training_history/collect_v3_full/*.replay.json`（192 局、`engine=cpp_native`、约 12.2 万决策）。
逐局**重放**（与 `ppo_v3_probe.make_probe` 同一条路：`make_facade(seed)` → 按 `op0/op1` apply →
`advance_round`），每个决策编码一次：

| 列 | 来源 |
|---|---|
| `board` (28,19,19) fp16 | `default_feat().encode_observation(state, seat, zeros(96))`（与 PPO 训练/评测**同一编码器**） |
| `stats` (42,) fp32 | 同上 |
| `mask` (24,) bool | `ppo_v3_pos.available_classes`（**只在合法类上归一化**，与搜索里 `_prepare` 同口径） |
| `target` (24,) fp32 | **teacher = PPO** 的 `policy({board,stats})` → **mask 后 softmax**（= 我们要蒸的类分布） |

## 判据（父任务给的门槛）

* `tiny_cnn` 相对 PPO：**top-1 一致率 ≥ 80%** 且 **每节点 ≤ 0.2 ms** ⇒ 值得上对局；
* 若 <60% ⇒ 报"再加几层/多少通道才够"的曲线（`--sweep-ch`）；
* 必报：`stats_mlp`（对照臂 + 历史 ckpt）相对 PPO 的一致率 / KL。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 首选：tiny_cnn（全量 192 局，CPU 单进程 ~10-15 min）
$P code/test_match/distill_ppo_class_prior.py --distill-prior-to tiny_cnn \
    --out checkpoints/ppo_cls_prior_tinycnn.pt
# ② 对照：stats_mlp（同一份数据、同一个 teacher）
$P code/test_match/distill_ppo_class_prior.py --distill-prior-to stats_mlp \
    --out training_history/qnet_action/stats_mlp_distill_ppo.pt
# ③ 快速冒烟（8 局）
$P code/test_match/distill_ppo_class_prior.py --games 8 --epochs 1 \
    --out _tmp/tinycnn_smoke.pt
```
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_DATA = "training_history/collect_v3_full"
DEFAULT_TEACHER = "training_history/ppo_v3_m5_long/iter0200.pt"
LEGACY_STATS_MLP = "training_history/qnet_action/stats_mlp_bce_e30.pt"
N_CLASS = 24


def _log(msg: str) -> None:
    print(f"[distill] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════════
# 1. 数据集：重放 192 局，逐决策记 (board, stats, mask, teacher 分布)
# ══════════════════════════════════════════════════════════════════════════
def build_dataset(data_dir: str, teacher: str, *, games: int = 0, max_decisions: int = 0,
                  device: str = "cpu", verbose: bool = True) -> dict:
    """返回 `{board, stats, mask, target, game, seat, round}`（board 存 **fp16** 省内存）。"""
    import torch

    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade
    from my_ai.az_intent.ppo_v3_pos import available_classes
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    sys.path.insert(0, str(_HERE))
    import importlib.util

    spec = importlib.util.spec_from_file_location("ppo_v3_ai_for_distill", _HERE / "ppo_v3_ai.py")
    ai = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(ai)

    files = sorted(glob.glob(str(Path(data_dir) / "*.replay.json")))
    if not files:
        raise FileNotFoundError(f"{data_dir} 里没有 *.replay.json")
    if games and games > 0:
        files = files[:games]
    # 第一遍：只数决策数（为了**预分配**，避免 np.stack 的双份内存 —— 12 万×28×19×19 fp16 ≈ 2.4 GB）
    counts, steps_all = [], []
    for f in files:
        steps = json.load(open(f, encoding="utf-8")).get("steps", [])
        steps_all.append(len(steps))
        counts.append(2 * len(steps))
    n_total = int(sum(counts))
    if max_decisions and 0 < max_decisions < n_total:
        n_total = int(max_decisions)
    _log(f"文件 {len(files)} 局，决策 {n_total}（预分配 board fp16 ≈ "
         f"{n_total * 28 * 19 * 19 * 2 / 2**30:.2f} GB）")

    board = np.zeros((n_total, 28, 19, 19), dtype=np.float16)
    stats_a = np.zeros((n_total, 42), dtype=np.float32)
    mask_a = np.zeros((n_total, N_CLASS), dtype=bool)
    tgt_a = np.zeros((n_total, N_CLASS), dtype=np.float32)
    game_a = np.zeros(n_total, dtype=np.int32)
    seat_a = np.zeros(n_total, dtype=np.int8)
    round_a = np.zeros(n_total, dtype=np.int16)

    pol, meta = ai.load_policy_from_ckpt(teacher, device=device)
    _log(f"teacher={teacher} iter={meta.get('iter')} train_scope={meta.get('train_scope')} "
         f"n_macro={meta.get('n_macro')} stats_dim={meta.get('stats_dim')}")
    macro = [int(c) for c in pol.macro_classes]
    if len(macro) != N_CLASS:
        raise RuntimeError(f"teacher 的 macro 有 {len(macro)} 类（本脚本假设 24）")
    feat = default_feat()
    t0 = time.perf_counter()
    w = 0
    for gi, f in enumerate(files):
        if w >= n_total:
            break
        rep = json.load(open(f, encoding="utf-8"))
        seed = int(rep.get("seed", gi))
        state = make_facade(seed, what=f"distill 重放 {Path(f).name}")
        for step in rep.get("steps", []):
            if w >= n_total:
                break
            rd = int(step.get("round", -1))
            for seat in (0, 1):
                obs = feat.encode_observation(state, int(seat), np.zeros(96))
                av = available_classes(state, int(seat))
                m = np.zeros(N_CLASS, dtype=bool)
                for _mid, c in av:
                    m[int(c)] = True
                with torch.no_grad():
                    _b = torch.from_numpy(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0)
                    _s = torch.from_numpy(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0)
                    logits = pol({"board": _b, "stats": _s})
                    lp = masked_log_softmax(logits.view(1, -1),
                                            torch.from_numpy(m).view(1, -1))[0]
                board[w] = np.asarray(obs["board"], dtype=np.float16)
                stats_a[w] = np.asarray(obs["stats"], dtype=np.float32)[:42]
                mask_a[w] = m
                tgt_a[w] = np.exp(np.asarray(lp.cpu().numpy(), dtype=np.float64)) * m
                game_a[w] = gi
                seat_a[w] = seat
                round_a[w] = rd
                w += 1
                if w >= n_total:
                    break
            ops0 = [Operation(OperationType(int(t)), int(a), int(b)) for (t, a, b) in (step.get("op0") or [])]
            ops1 = [Operation(OperationType(int(t)), int(a), int(b)) for (t, a, b) in (step.get("op1") or [])]
            state.apply_operation_list(0, ops0)
            state.apply_operation_list(1, ops1)
            if not state.terminal:
                state.advance_round()
        if verbose and (gi + 1) % 16 == 0:
            el = time.perf_counter() - t0
            _log(f"  重放 {gi + 1}/{len(files)} 局  决策 {w}/{n_total}  {el:.0f}s")
    dt = time.perf_counter() - t0
    _log(f"数据构建完成：{w} 个决策，{dt:.1f}s（{dt / max(1, w) * 1000:.2f} ms/决策）")
    return {"board": board[:w], "stats": stats_a[:w], "mask": mask_a[:w], "target": tgt_a[:w],
            "game": game_a[:w], "seat": seat_a[:w], "round": round_a[:w],
            "files": files, "teacher": teacher, "meta": meta}


# ══════════════════════════════════════════════════════════════════════════
# 2. 学生网 / 训练 / 评测
# ══════════════════════════════════════════════════════════════════════════
def make_student(kind: str, ch: tuple[int, ...] = (16, 16), hid: int = 128):
    """`tiny_cnn`（能看棋盘）或 `stats_mlp`（历史架构，逐字照抄 `sparse_ucb._StatsPriorNet`）。"""
    import torch
    import torch.nn as nn

    from my_ai.az_intent.cls_prior import make_tiny_cnn

    if kind == "tiny_cnn":
        return make_tiny_cnn(tuple(int(c) for c in ch), stats_dim=42, n_class=N_CLASS)
    if kind == "stats_mlp":
        # ⚠️ 与 `sparse_ucb._StatsPriorNet` **逐字相同**的 Sequential 形状（含 Sigmoid）⇒
        #    产物能被 `AZAI_SPARSE_UCB_PRIOR_CKPT=` 直接加载，不需要新代码路径。
        net = nn.Sequential(nn.Linear(42, int(hid)), nn.ReLU(),
                            nn.Linear(int(hid), int(hid)), nn.ReLU(),
                            nn.Linear(int(hid), N_CLASS), nn.Sigmoid())
        return net
    raise ValueError(f"kind 只能是 tiny_cnn|stats_mlp，得到 {kind!r}")


def _batch_forward(kind: str, net, idx, board_np, stats_np):
    """取一个 batch：tiny_cnn 吃 board+stats，stats_mlp 只吃 stats。"""
    import torch
    b = torch.from_numpy(np.asarray(board_np[idx], dtype=np.float32))
    s = torch.from_numpy(np.asarray(stats_np[idx], dtype=np.float32))
    if kind == "tiny_cnn":
        return net({"board": b, "stats": s})
    return net(s)


def _masked_logp(kind: str, logits, mask):
    import torch
    if kind == "tiny_cnn":
        # ⚠️ **不要用 `-inf`**：`tgt` 在非法类是 0，而 `0 * (-inf) = nan` ⇒ 整个 loss 变 nan
        #    （第一版就踩了：CE=nan、KL=nan）。用有限的 -1e4 就够了（exp(-1e4)=0，梯度有限）。
        return torch.log_softmax(logits.masked_fill(~mask, -1e4), dim=1)
    # stats_mlp：sigmoid 输出只在合法类上归一化（= `_StatsPriorNet.probs` + 搜索里的 renorm）
    y = logits * mask.float()
    s = y.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return torch.log((y / s).clamp(min=1e-12))


def train_student(kind: str, ds: dict, *, train_idx, epochs: int, batch: int, lr: float,
                  ch=(16, 16), hid: int = 128, device: str = "cpu", verbose: bool = True):
    import torch

    net = make_student(kind, ch=ch, hid=hid).to(torch.device(device))
    n_par = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    idx_all = np.asarray(train_idx, dtype=np.int64)
    t0 = time.perf_counter()
    for ep in range(int(epochs)):
        net.train()
        rng = np.random.default_rng(1234 + ep)
        order = idx_all[rng.permutation(len(idx_all))]
        tot, nb = 0.0, 0
        for i in range(0, len(order), int(batch)):
            sel = order[i:i + int(batch)]
            logits = _batch_forward(kind, net, sel, ds["board"], ds["stats"])
            mask = torch.from_numpy(ds["mask"][sel])
            tgt = torch.from_numpy(ds["target"][sel])
            logp = _masked_logp(kind, logits, mask)
            loss = -(tgt * logp).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        if verbose:
            _log(f"  epoch {ep + 1}/{epochs}  CE={tot / max(1, nb):.4f}  "
                 f"({time.perf_counter() - t0:.0f}s, {n_par} 参数)")
    net.eval()
    return net, n_par


def evaluate(kind: str, net, ds: dict, idx, device: str = "cpu") -> dict:
    """`{top1, kl, n, p50_ms, mean_ms, strat...}`：**top-1 一致率** + **KL(teacher‖student)**。

    ⚠️ **只报总 top-1 会误导**：PPO 在合法类上的 argmax 有 ~76% 是 HOLD ⇒ 一个"永远猜 HOLD"的
    先验也能拿到 ~76%。所以这里**必须分层**（`by_teacher := hold / nonhold`），否则"97% 一致率"
    可能只是"HOLD 猜得准"。分层读数同时用于回答"tiny_cnn 比 stats-MLP 好多少"。
    """
    import torch

    idx = np.asarray(idx, dtype=np.int64)
    hits, kls = 0, []
    strat = {"hold": [0, 0], "nonhold": [0, 0]}      # [命中, 总数]
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            sel = idx[i:i + 512]
            logits = _batch_forward(kind, net, sel, ds["board"], ds["stats"])
            mask = torch.from_numpy(ds["mask"][sel])
            tgt = torch.from_numpy(ds["target"][sel]).double()
            logp = _masked_logp(kind, logits, mask).double()
            p = logp.exp()
            hit = (p.argmax(dim=1) == tgt.argmax(dim=1)).cpu().numpy()
            t_arg = tgt.argmax(dim=1).cpu().numpy()
            hits += int(hit.sum())
            for h, a in zip(hit, t_arg):
                k = "hold" if int(a) == 23 else "nonhold"
                strat[k][0] += int(h)
                strat[k][1] += 1
            # KL(q || p) = Σ q (log q − log p)；q 在合法类上是分布（teacher softmax 后再 mask）
            q = tgt.clamp(min=1e-12)
            kl = (tgt * (torch.log(q) - logp)).sum(dim=1)
            kls.extend(float(x) for x in kl.cpu().numpy())
    # 每节点耗时（batch=1，真实调用形态：**含**编码吗？—— 不含，这里只量网络前向；
    # 端到端的每节点耗时（编码 + 前向）由 `_m20_cls_prior_unit.py` 在真 facade 上另测）
    ms = []
    with torch.no_grad():
        for _ in range(20):
            _batch_forward(kind, net, idx[:1], ds["board"], ds["stats"])   # 预热
        for _ in range(200):
            t0 = time.perf_counter()
            _batch_forward(kind, net, idx[:1], ds["board"], ds["stats"])
            ms.append((time.perf_counter() - t0) * 1000.0)
    ms_sorted = sorted(ms)
    out = {"top1": hits / max(1, len(idx)), "kl": float(np.mean(kls)) if kls else float("nan"),
           "n": int(len(idx)), "p50_ms": ms_sorted[len(ms_sorted) // 2],
           "p95_ms": ms_sorted[int(0.95 * (len(ms_sorted) - 1))],
           "mean_ms": float(np.mean(ms)), "params": None}
    for k, (h, n) in strat.items():
        out[f"top1_{k}"] = (h / n) if n else float("nan")
        out[f"n_{k}"] = int(n)
    return out


def evaluate_legacy_stats_mlp(ds: dict, idx, path: str = LEGACY_STATS_MLP) -> dict | None:
    """**历史 stats-MLP**（`stats_mlp_bce_e30.pt`）在**同一批**决策上的 top-1/KL —— 回答历史问题。"""
    try:
        from my_ai.az_intent.sparse_ucb import load_prior_net
        net = load_prior_net(path)
    except Exception as exc:                      # noqa: BLE001
        _log(f"⚠️ 加载历史 stats-MLP 失败（跳过该行）：{type(exc).__name__}: {exc}")
        return None
    idx = np.asarray(idx, dtype=np.int64)
    hits, kls = 0, []
    strat = {"hold": [0, 0], "nonhold": [0, 0]}
    t0_all = time.perf_counter()
    for i in idx:
        pr = np.asarray(net.probs(ds["stats"][i]), dtype=np.float64)
        m = ds["mask"][i]
        y = np.where(m, np.maximum(pr, 0.0), 0.0)
        s = float(y.sum())
        p = y / s if s > 1e-12 else np.full(N_CLASS, 1.0 / max(1, int(m.sum())))
        q = np.asarray(ds["target"][i], dtype=np.float64)
        hit = int(np.argmax(p) == np.argmax(q))
        hits += hit
        k = "hold" if int(np.argmax(q)) == 23 else "nonhold"
        strat[k][0] += hit
        strat[k][1] += 1
        qq = np.clip(q, 1e-12, None)
        kls.append(float(np.sum(q * (np.log(qq) - np.log(np.clip(p, 1e-12, None))))))
    ms_total = (time.perf_counter() - t0_all) * 1000.0
    out = {"top1": hits / max(1, len(idx)), "kl": float(np.mean(kls)), "n": int(len(idx)),
           "mean_ms": ms_total / max(1, len(idx)), "path": path}
    for k, (h, n) in strat.items():
        out[f"top1_{k}"] = (h / n) if n else float("nan")
        out[f"n_{k}"] = int(n)
    return out


# ══════════════════════════════════════════════════════════════════════════
# 3. CLI
# ══════════════════════════════════════════════════════════════════════════
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="把 PPO 的类先验蒸馏成 tiny_cnn / stats_mlp")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--distill-prior-to", default="tiny_cnn",
                    help="tiny_cnn | stats_mlp（可用逗号一次跑两个：tiny_cnn,stats_mlp —— 共用同一份数据）")
    ap.add_argument("--out", default="checkpoints/ppo_cls_prior_tinycnn.pt")
    ap.add_argument("--games", type=int, default=0, help="0 = 全部 192 局")
    ap.add_argument("--max-decisions", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", default="16,16", help="tiny_cnn 的通道（逗号分隔，如 16,16 / 32,32,32）")
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sweep-ch", action="store_true", help="跑一组通道宽度，报一致率曲线")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    kinds = [k.strip() for k in str(args.distill_prior_to).split(",") if k.strip()]
    for k in kinds:
        if k not in ("tiny_cnn", "stats_mlp"):
            raise SystemExit(f"[distill] !! --distill-prior-to 只支持 tiny_cnn|stats_mlp，得到 {k!r}")
    ds = build_dataset(args.data, args.teacher, games=args.games,
                       max_decisions=args.max_decisions, device=args.device)
    games = np.unique(ds["game"])
    n_hold = max(1, int(round(len(games) * float(args.holdout))))
    hold_games = set(int(g) for g in games[-n_hold:])
    hold_idx = [i for i in range(len(ds["game"])) if int(ds["game"][i]) in hold_games]
    train_idx = [i for i in range(len(ds["game"])) if int(ds["game"][i]) not in hold_games]
    _log(f"划分（按局）：train {len(train_idx)} 决策 / holdout {len(hold_idx)} 决策"
         f"（{len(hold_games)} 局）")

    report: dict = {"teacher": args.teacher, "data": args.data,
                    "decisions": int(len(ds["game"])), "games": int(len(games)),
                    "train": len(train_idx), "holdout": len(hold_idx), "arms": {}}

    # ① 历史 stats-MLP（回答"当年那个先验相对 PPO 到底多少"）
    legacy = evaluate_legacy_stats_mlp(ds, hold_idx)
    if legacy is not None:
        _log(f"历史 stats-MLP（{Path(legacy['path']).name}）：top-1 {100 * legacy['top1']:.1f}%  "
             f"KL {legacy['kl']:.4f}  {legacy['mean_ms']:.3f} ms/节点")
        _log(f"    分层：teacher=HOLD 的决策 {100 * legacy['top1_hold']:.1f}%"
             f"（n={legacy['n_hold']}）/ 非 HOLD **{100 * legacy['top1_nonhold']:.1f}%**"
             f"（n={legacy['n_nonhold']}）")
        report["legacy_stats_mlp"] = legacy

    # ② 蒸馏：每个 kind 一个学生
    for kind in kinds:
        ch = tuple(int(x) for x in str(args.ch).replace(";", ",").split(",") if x.strip())
        _log(f"=== 蒸馏 {kind}  ch={ch if kind == 'tiny_cnn' else '-'} ===")
        net, n_par = train_student(kind, ds, train_idx=train_idx, epochs=args.epochs,
                                   batch=args.batch, lr=args.lr, ch=ch, hid=args.hid,
                                   device=args.device)
        ev = evaluate(kind, net, ds, hold_idx, device=args.device)
        ev["params"] = n_par
        _log(f"{kind}：holdout top-1 **{100 * ev['top1']:.1f}%**  KL **{ev['kl']:.4f}**  "
             f"{ev['mean_ms']:.3f} ms/节点（p50 {ev['p50_ms']:.3f}）  {n_par} 参数")
        _log(f"    分层：teacher=HOLD {100 * ev['top1_hold']:.1f}%（n={ev['n_hold']}）/ "
             f"非 HOLD **{100 * ev['top1_nonhold']:.1f}%**（n={ev['n_nonhold']}）")
        report["arms"][kind] = ev
        # 落盘（两种 kind 用各自的格式）
        out = Path(args.out)
        if not out.is_absolute():
            out = _REPO / out
        if len(kinds) > 1:
            out = out.with_name(f"{out.stem}_{kind}{out.suffix}")
        out.parent.mkdir(parents=True, exist_ok=True)
        import torch
        if kind == "tiny_cnn":
            torch.save({"format": "ppo_cls_prior/1", "kind": "tiny_cnn",
                        "spec": {"ch": list(ch), "stats_dim": 42, "n_class": N_CLASS},
                        "teacher": args.teacher, "decisions": int(len(ds["game"])),
                        "games": int(len(games)), "metrics": ev,
                        "state_dict": net.state_dict()}, str(out))
        else:
            # 历史格式（`net.` 前缀）⇒ `AZAI_SPARSE_UCB_PRIOR_CKPT=` 直接可加载
            torch.save({"state_dict": {f"net.{k}": v for k, v in net.state_dict().items()},
                        "teacher": args.teacher, "metrics": ev}, str(out))
        _log(f"  -> {out}")

    # ③ 可选的通道扫描（"2 层不够的话要多少"）
    if args.sweep_ch and "tiny_cnn" in kinds:
        curve = {}
        for ch in ((8, 8), (16, 16), (32, 32), (32, 32, 32), (48, 48, 48)):
            net, n_par = train_student("tiny_cnn", ds, train_idx=train_idx, epochs=args.epochs,
                                       batch=args.batch, lr=args.lr, ch=ch, device=args.device,
                                       verbose=False)
            ev = evaluate("tiny_cnn", net, ds, hold_idx, device=args.device)
            curve[str(ch)] = {"top1": ev["top1"], "kl": ev["kl"], "mean_ms": ev["mean_ms"],
                              "params": n_par}
            _log(f"  扫宽 {ch}: top-1 {100 * ev['top1']:.1f}%  KL {ev['kl']:.4f}  "
                 f"{ev['mean_ms']:.3f} ms  {n_par} 参数")
        report["sweep_ch"] = curve

    if args.json:
        p = Path(args.json)
        if not p.is_absolute():
            p = _REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        _log(f"-> {p}")
    _log("汇总: " + json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                   for kk, vv in v.items() if kk in ("top1", "kl", "mean_ms", "params")}
                                for k, v in report["arms"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
