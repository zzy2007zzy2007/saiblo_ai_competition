"""**类头 CE** 的 β2 审计代理训练器（数据已不存在的那条线的复刻）。

背景：`code/my_ai/az_intent/train_class_outcome.py`（2026-10-05~10-11，R/M1/R4-29/AWR 共 6+ 次）
用 **CE 训类头**，历史读数一律是「loss 在降（7.46→1.88）但**跨局面 logit std 恒 0.023**
（常数类头基准≈0.02）⇒ 类头没变成依赖状态的函数」。**症状与 β2 塌缩完全同形**，
但那条线的数据（`training_history/vprior/data_*`、`data/posroll*`）**已经不存在**，无法原样重跑。

本脚本用**现存的** `training_history/qnet_action/cache` 复刻同一个任务：
  * 输入：与历史完全相同的 `posnet_A_k5_m32` 值的 encoder（`state_emb`）；
  * 目标：**实际执行的类** —— 缓存里的 `action.npy` = 每个决策的 24 维"类多重集"计数
    （`meta` 里 256 局 / 172,752 决策；实测 1.04 个类非零 ⇒ 实际就是单选）；
    目标分布 = 计数归一化（HOLD(23) 66.6% / 建塔(0) 15.7% / 降级(16) 12.9% / 其余 <1.5%）；
  * 损失：`CE(softmax(logits), 目标分布)`（= `train_class_outcome.py` 的 CE，只是把所有 head 合成一个）；
  * 危险配置照抄"大模型解冻 + 弱信号"：**encoder 的 conv/linear 全部解冻**（BN 仍 eval），
    head lr 1e-3 / encoder lr 1e-4。
  * 机制读数照抄历史：**跨局面 logit std**、argmax 命中率、HOLD 占比、非 HOLD 子集命中率。

用法：
  python -u code/test_match/beta2_audit/train_action_ce.py --epochs 4 --beta2 0.999 \
      --out training_history/beta2_audit/ckpt/E_action_ce_b0999.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

N_CLASS = 24
HOLD = 23


class ActionCE(nn.Module):
    """value encoder（state_emb）+ 24 类线性头。逻辑与 pmulti_net.PMultiNet 同构，只是去掉 softplus。"""

    def __init__(self, value_model, head_dim: int = 128):
        super().__init__()
        self.encoder = value_model
        for p in self.encoder.parameters():
            p.requires_grad = False
        for name, p in self.encoder.named_parameters():
            if name.startswith("stats_mlp") or name.startswith("initial_conv.0") \
                    or ".conv1." in name or ".conv2." in name:
                p.requires_grad = True
        self.state_dim = int(value_model.LATENT_DIM) * (int(value_model.value_mult) + 1)
        self.head = nn.Sequential(nn.Linear(self.state_dim, head_dim), nn.ReLU(),
                                  nn.Linear(head_dim, N_CLASS))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()          # BN 统计量不更新（与 pmulti/pmulti 一致）
        return self

    def forward(self, board, stats):
        return self.head(self.encoder(board, stats)["state_emb"])


@torch.no_grad()
def evaluate(model, b, s, tgt, idx, dev, batch_size):
    model.eval()
    ce_sum, n = 0.0, 0
    logits_all = []
    for i in range(0, len(idx), batch_size):
        j = idx[i:i + batch_size]
        bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
        ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
        tt = torch.from_numpy(np.asarray(tgt[j], dtype=np.float32)).to(dev)
        lg = model(bb, ss)
        ce = -(tt * F.log_softmax(lg, dim=-1)).sum(1)
        ce_sum += float(ce.sum()); n += len(j)
        logits_all.append(lg.float().cpu().numpy())
    lg = np.concatenate(logits_all, 0)
    pred = lg.argmax(1)
    targ = np.asarray(tgt[idx], dtype=np.float32).argmax(1)
    logit_std = float(lg.std(axis=0).mean())          # 历史口径："跨局面 logit std"（常数类头基准≈0.02）
    hold_share = float((pred == HOLD).mean())
    nonhold = targ != HOLD
    return {
        "ce": ce_sum / max(n, 1),
        "acc": float((pred == targ).mean()),
        "acc_nonhold": float((pred[nonhold] == targ[nonhold]).mean()) if nonhold.any() else float("nan"),
        "n_nonhold": int(nonhold.sum()),
        "logit_std": logit_std,
        "pred_hold": hold_share,
        "pred_entropy": float((-(F.softmax(torch.from_numpy(lg), -1)
                                * F.log_softmax(torch.from_numpy(lg), -1)).sum(1)).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3, help="head 学习率")
    ap.add_argument("--encoder-lr", type=float, default=1e-4)
    ap.add_argument("--freeze-encoder", action="store_true", help="冻住 encoder（默认解冻 conv/linear）")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="training_history/beta2_audit/ckpt/E_action_ce.pt")
    a = ap.parse_args()

    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.qnet_action import load_cache, _game_offsets

    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(a.seed)
    b, s, act, player, coins, cd, meta = load_cache(a.cache)
    counts = meta["counts"]
    offs = _game_offsets(counts)
    N = int(counts.sum())
    tgt = np.asarray(act, dtype=np.float32)
    tgt = tgt / np.clip(tgt.sum(1, keepdims=True), 1e-6, None)

    rng = np.random.default_rng(a.seed)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:a.val_games])
    val_idx = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in sorted(val_g)])
    tr_idx = np.concatenate([np.arange(offs[g], offs[g + 1])
                             for g in range(len(counts)) if g not in val_g])

    _, _, vm = load_three_models(a.ckpt)
    vm.to(dev).eval()
    model = ActionCE(vm).to(dev)
    if a.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    if enc_params:
        opt = torch.optim.Adam([{"params": enc_params, "lr": a.encoder_lr},
                                {"params": head_params, "lr": a.lr}],
                               betas=(a.beta1, a.beta2))
    else:
        opt = torch.optim.Adam(head_params, lr=a.lr, betas=(a.beta1, a.beta2))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[actionce] N={N}  train {len(tr_idx)} / val {len(val_idx)}  可训参数 {n_tr:,}"
          f"（{'encoder 冻结' if a.freeze_encoder else 'encoder 解冻 conv/linear'} + 24 类头）"
          f"  lr(head)={a.lr} lr(enc)={a.encoder_lr} betas=({a.beta1},{a.beta2})", flush=True)

    r0 = evaluate(model, b, s, tgt, val_idx, dev, a.batch_size)
    print("[actionce] **训练前** val " + fmt(r0), flush=True)

    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(tr_idx)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), a.batch_size):
            j = perm[i:i + a.batch_size]
            bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
            tt = torch.from_numpy(np.asarray(tgt[j], dtype=np.float32)).to(dev)
            lg = model(bb, ss)
            loss = -(tt * F.log_softmax(lg, dim=-1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        r = evaluate(model, b, s, tgt, val_idx, dev, a.batch_size)
        print("[actionce] epoch %d/%d  train CE=%.4f | val %s  (%.0fs)"
              % (ep, a.epochs, tot / max(nb, 1), fmt(r), time.time() - t0), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": model.head.state_dict(),
                "encoder_state": model.encoder.state_dict(),
                "cfg": vars(a)}, a.out)
    print(f"[actionce] -> {a.out}", flush=True)
    return 0


def fmt(r: dict) -> str:
    return ("CE=%.4f  命中=%.2f%%  非HOLD命中=%.2f%%(n=%d)  **跨局面 logit std=%.4f**  "
            "预测HOLD占比=%.1f%%  预测熵=%.3f"
            % (r["ce"], 100 * r["acc"], 100 * r["acc_nonhold"], r["n_nonhold"],
               r["logit_std"], 100 * r["pred_hold"], r["pred_entropy"]))


if __name__ == "__main__":
    raise SystemExit(main())
