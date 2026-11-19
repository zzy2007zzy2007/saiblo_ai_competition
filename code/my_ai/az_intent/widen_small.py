"""**M18 · 函数保持的通道加宽（net2net widening）**：把 `arch=small` 的策略从 `ch=32` 扩到 `ch=48`。

## 为什么需要"函数保持"

要在**同一个起点函数**上比较"容量"这一个变量：从 `ch=32` 的瓶颈 ckpt 加宽到 `ch=48`，
加宽前后 **logits 必须逐位等价**（`max|Δ| ≤ 1e-6`，float 结合律量级）。这样后面 40–50 iter 的
续训里，**唯一的变量就是容量**（而不是"换了个随机初始化"）。

## 复制方案（`dup = new_ch - old_ch = 16`，复制**前 16 个**通道）

记 `x` 为某层的输入（`x[k]` 对 `k < old_ch` 是原值，`x[old_ch + k'] = x[k']` 对 `k' < dup` 是复制），
要求输出 `y_new[j] = y_old[j]`（`j < old_ch`）且 `y_new[old_ch + j'] = y_old[j']`（`j' < dup`）。

**取"新增输入通道权重 = 0"的方案**（最简单且严格等价）：

```
W_new[j, k]          = W_old[j, k]              k < old_ch          ← 老输入原样
W_new[j, old_ch + k'] = 0                       k' < dup            ← 复制出来的输入不参与
W_new[old_ch + j', :] = W_new[j', :] 的拷贝                          ← 输出端复制
b_new[:old_ch] = b_old ;  b_new[old_ch:] = b_old[:dup]
```

* 输入层 `conv(28→ch)`：输入维不变 ⇒ 直接复制输出通道（权重 + bias）；
* 中间 `conv(ch→ch)`：按上式（新增输入权重 0、输出通道复制）；
* 头（`Linear(ch + stats → M)` / `ResidualHeadMLP.fc1` / `ValueHead.fc1`）：
  输入布局从 `[emb(old_ch), stats]` 变成 `[emb(old_ch), emb_dup(dup), stats]`
  ⇒ 老 emb 权重原样、复制块 **0**、**stats 块整体后移 `dup` 列**；
  `fc2`（若 `head_mlp` 的 `ResidualHeadMLP` 输出层）不变。

> 等价性说明：也可以把"复制出的输入"按 0.5/0.5 拆（`W[j,k]=0.5W_old`、`W[j,old_ch+k']=0.5W_old`），
> 与"0 + 原值"完全等价（`0.5·x + 0.5·x = x`）。本模块用**0 方案**（数值上最干净，没有 0.5 的舍入）。

## 用法

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 加宽一个 ckpt（函数保持；会打印 max|Δlogits| 与 max|ΔV|）
$P code/my_ai/az_intent/widen_small.py \
    --src training_history/ppo_v3_m5_long/iter0200.pt --ch 48 \
    --dst training_history/ppo_v3_m18_wide/iter0000.pt
```
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _widen_conv(w: torch.Tensor, dup: int) -> torch.Tensor:
    """`(out, in, k, k)` → `(out+dup, in+dup, k, k)`：新增输入权重 0、输出通道复制前 `dup` 个。"""
    out_c, in_c = int(w.shape[0]), int(w.shape[1])
    new = torch.zeros(out_c + dup, in_c + dup, w.shape[2], w.shape[3], dtype=w.dtype)
    new[:out_c, :in_c] = w
    new[out_c:, :in_c] = w[:dup]
    return new


def _widen_bias(b: torch.Tensor, dup: int) -> torch.Tensor:
    out_c = int(b.shape[0])
    new = torch.zeros(out_c + dup, dtype=b.dtype)
    new[:out_c] = b
    new[out_c:] = b[:dup]
    return new


def _widen_linear_first(w: torch.Tensor, dup: int, *, emb_in: int,
                        stats_in: int) -> torch.Tensor:
    """`Linear([emb(old) ⊕ stats] → H)` ⇒ `Linear([emb(old) ⊕ emb_dup ⊕ stats] → H)`。

    * 老 emb 列（`0..emb_in-1`）原样；
    * 复制块（`emb_in..emb_in+dup-1`）**0**；
    * stats 块（原 `emb_in..emb_in+stats_in-1`）整体后移 `dup` 列。
    """
    h = int(w.shape[0])
    new = torch.zeros(h, emb_in + dup + stats_in, dtype=w.dtype)
    new[:, :emb_in] = w[:, :emb_in]
    new[:, emb_in + dup:] = w[:, emb_in:emb_in + stats_in]
    # 复制块保持 0（`new[:, emb_in:emb_in+dup]` 已是 0）
    return new


def widen_channels(policy, new_ch: int, *, verbose: bool = True) -> dict[str, Any]:
    """**原地**把 `arch=small` 的策略从 `ch=old` 加宽到 `new_ch`（函数保持）。

    返回 `{"old_ch", "new_ch", "n_params_before", "n_params_after", "dup"}`。
    **调用方负责**用 `save_ckpt` 存新 ckpt（`spec["small"]["ch"]` 会跟着 `policy.enc.ch` 走）。
    """
    enc = getattr(policy, "enc", None)
    if str(getattr(policy, "arch", "bb")) != "small" or enc is None:
        raise ValueError("widen_channels 只支持 arch=small")
    old_ch = int(enc.ch)
    new_ch = int(new_ch)
    if new_ch <= old_ch:
        raise ValueError(f"new_ch={new_ch} 必须 > 当前 ch={old_ch}（**不支持变窄**；"
                         f"对已加宽的策略再调也会在这里报错）")
    dup = new_ch - old_ch
    stats_dim = int(enc.STATS_DIM)
    n_conv = int(enc.n_conv)
    dropout = float(enc.dropout_p)
    n_before = int(sum(p.numel() for p in policy.parameters()))

    from my_ai.az_intent.ppo_v3_arch import count_bn, make_small_net

    new_enc = make_small_net(stats_dim=stats_dim, ch=new_ch, n_conv=n_conv, dropout=dropout)
    # ① 骨干：逐层加宽（body 里 conv 与 ReLU 交替，只动 conv）
    old_convs = [m for m in enc.body if isinstance(m, nn.Conv2d)]
    new_convs = [m for m in new_enc.body if isinstance(m, nn.Conv2d)]
    if len(old_convs) != len(new_convs):
        raise AssertionError(f"卷积层数不一致：{len(old_convs)} vs {len(new_convs)}")
    with torch.no_grad():
        for a, b in zip(old_convs, new_convs):
            if int(a.in_channels) == int(b.in_channels):        # 输入层：只加宽输出
                b.weight.copy_(_widen_conv(a.weight.detach(), dup)[:, :int(a.in_channels)])
                b.bias.copy_(_widen_bias(a.bias.detach(), dup))
            else:                                                # ch→ch：输入输出都加宽
                b.weight.copy_(_widen_conv(a.weight.detach(), dup))
                b.bias.copy_(_widen_bias(a.bias.detach(), dup))
    new_enc.LATENT_DIM = new_ch          # 实例属性（类属性仍是 32）
    new_enc.ch = new_ch

    # ② 头：`[emb(old) ⊕ stats]` ⇒ `[emb(old) ⊕ emb_dup ⊕ stats]`
    old_head = policy.class_head
    head_in_new = new_ch + stats_dim if policy.head_stats else new_ch
    new_head = nn.Linear(head_in_new, int(old_head.out_features))
    with torch.no_grad():
        if policy.head_stats:
            new_head.weight.copy_(_widen_linear_first(old_head.weight.detach(), dup,
                                                      emb_in=old_ch, stats_in=stats_dim))
        else:
            new_head.weight.zero_()
            new_head.weight[:, :old_ch] = old_head.weight.detach()
        new_head.bias.copy_(old_head.bias.detach())

    # ③ `head_mlp` 的 fc1（如果有）
    new_mlp = None
    mlp = getattr(policy, "class_head_mlp", None)
    if mlp is not None:
        from my_ai.az_intent.ppo_v3_arch import make_residual_head

        new_mlp = make_residual_head(head_in_new, int(old_head.out_features), int(mlp.hidden))
        with torch.no_grad():
            if policy.head_stats:
                new_mlp.fc1.weight.copy_(_widen_linear_first(mlp.fc1.weight.detach(), dup,
                                                             emb_in=old_ch, stats_in=stats_dim))
            else:
                new_mlp.fc1.weight.zero_()
                new_mlp.fc1.weight[:, :old_ch] = mlp.fc1.weight.detach()
            new_mlp.fc1.bias.copy_(mlp.fc1.bias.detach())
            new_mlp.fc2.weight.copy_(mlp.fc2.weight.detach())
            new_mlp.fc2.bias.copy_(mlp.fc2.bias.detach())

    # ④ value head（`critic=vsmall` 时才跟着加宽；`vsep` 有**自己的**骨干，不动）
    new_vh = None
    vh = getattr(policy, "value_head", None)
    if vh is not None and str(getattr(policy, "critic", "none")) == "vsmall":
        from my_ai.az_intent.ppo_v3 import VALUE_HIDDEN, ValueHead

        new_vh = ValueHead(head_in_new, VALUE_HIDDEN, seed=0)
        with torch.no_grad():
            new_vh.fc1.weight.copy_(_widen_linear_first(vh.fc1.weight.detach(), dup,
                                                        emb_in=old_ch, stats_in=stats_dim))
            new_vh.fc1.bias.copy_(vh.fc1.bias.detach())
            new_vh.fc2.weight.copy_(vh.fc2.weight.detach())
            new_vh.fc2.bias.copy_(vh.fc2.bias.detach())

    # ⑤ 装回去（requires_grad 状态沿用：small 全程 full，所以全 True 也行，但显式保留更稳）
    policy.enc = new_enc
    policy.class_head = new_head
    policy.class_head_mlp = new_mlp
    if new_vh is not None:
        policy.value_head = new_vh
    policy.hidden = new_ch
    policy.head_in = head_in_new
    if getattr(policy, "small_kw", None) is not None:
        policy.small_kw["ch"] = new_ch
    policy.to(policy.device)
    n_after = int(sum(p.numel() for p in policy.parameters()))
    out = {"old_ch": old_ch, "new_ch": new_ch, "dup": dup,
           "n_params_before": n_before, "n_params_after": n_after,
           "ratio": n_after / max(n_before, 1), "bn_modules": int(count_bn(policy))}
    if verbose:
        print(f"[widen] ch {old_ch}→{new_ch}（dup {dup}）：参数 {n_before} → {n_after}"
              f"（{out['ratio']:.2f}×）；BN 模块 {out['bn_modules']}", flush=True)
    return out


def check_function_preserved(old_policy, new_policy, *, n: int = 16,
                             seed: int = 0) -> dict[str, float]:
    """逐位等价性检查：同一批随机 (board, stats) 上 logits 与 V 的 `max|Δ|`。"""
    g = torch.Generator().manual_seed(int(seed))
    old_policy.eval()
    new_policy.eval()
    board = torch.randn(n, 28, 19, 19, generator=g).to(old_policy.device)
    stats = torch.randn(n, 42, generator=g).to(old_policy.device)
    with torch.no_grad():
        a = old_policy({"board": board, "stats": stats})
        b = new_policy({"board": board, "stats": stats})
        out = {"logits_max_dev": float((a - b).abs().max())}
        if getattr(old_policy, "value_head", None) is not None and \
                getattr(new_policy, "value_head", None) is not None:
            va = old_policy.forward_value({"board": board, "stats": stats})
            vb = new_policy.forward_value({"board": board, "stats": stats})
            out["V_max_dev"] = float((va - vb).abs().max())
    return out


def main(argv: Sequence[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                              # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="M18 通道加宽（函数保持）")
    ap.add_argument("--src", required=True, help="源 ppo_v3_ckpt")
    ap.add_argument("--dst", required=True, help="目标 ppo_v3_ckpt（spec 里 small.ch 会写成新值）")
    ap.add_argument("--ch", type=int, default=48)
    args = ap.parse_args(argv)

    import copy

    from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt

    pol, meta = load_ckpt(args.src, device="cpu")
    if str(meta.get("critic") or "none") == "vsep":
        raise SystemExit("❌ critic=vsep 的 ckpt 不支持加宽（它的 value CNN 有独立通道数）")
    old = copy.deepcopy(pol)
    info = widen_channels(pol, int(args.ch))
    dev = check_function_preserved(old, pol)
    print(f"[widen] 函数保持：logits max|Δ| = {dev['logits_max_dev']:.3e}"
          + (f"；V max|Δ| = {dev['V_max_dev']:.3e}" if "V_max_dev" in dev else ""), flush=True)
    if dev["logits_max_dev"] > 1e-6 or dev.get("V_max_dev", 0.0) > 1e-6:
        raise SystemExit(f"❌ 加宽后函数不保持（容差 1e-6）：{dev}")
    save_ckpt(args.dst, pol, meta={"iter": int(meta.get("iter") or 0),
                                   "train_scope": str(meta.get("train_scope") or "full"),
                                   "aux_lambda": float(meta.get("aux_lambda") or 0.1),
                                   "gamma": float(meta.get("gamma") or 0.98),
                                   "ckpt_path": None})
    print(f"[widen] → {args.dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
