"""把三网 ckpt 的 `stats_mlp` 从 42 维扩宽到 42+extra（fireable 重训用）。

背景：`AZAI_FEAT_FIREABLE=1|2` 打开后 `encode_stats` 变成 66 维
（`docs/fireable_features_20261107.md`），而现役 ckpt 的 `stats_mlp.0.weight`
是 `(64, 42)` ⇒ 直接 `load_state_dict` 会 shape mismatch。本工具做**无损热启动**：

    new_w[:, :42] = old_w        # 旧特征列照抄
    new_w[:, 42:] = 0            # 新 fireable 列零初始化（初始对输出零影响）

这样扩宽后的网在 `fireable=0` 时与旧网**逐位等价**（零列乘任何输入都加 0），
训练再从这些列上学"fireable 意味着什么"。

用法：
    python code/tools/expand_stats_dim.py \
        --in checkpoints/posnet_A_k5_m32.pt \
        --out training_history/vprior/posnet_A_fireable.pt

    # 之后训练/评估都要同时打开编码开关：
    AZAI_FEAT_FIREABLE=2 python code/my_ai/az_intent/... --ckpt <out>

验证内建：扩宽后建 66 维网载入，并用 `stats=[旧 42, 0×24]` 与 42 维旧网对比
value（应逐位相同）；不通过则非零退出。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
for _p in [_REPO / "code", _REPO / "Ant-Game", _REPO / "Ant-Game" / "SDK"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.network import AntWarNetwork, model_kwargs_from_ckpt  # noqa: E402

STATE_KEYS = ("class_state", "pos_state", "value_state", "model_state", "state_dict")


def _expand_state_dict(sd: dict, old_dim: int, new_dim: int) -> tuple[dict, int]:
    out = dict(sd)
    n = 0
    for key, value in list(out.items()):
        if not key.endswith("stats_mlp.0.weight") or not isinstance(value, torch.Tensor):
            continue
        if value.shape[1] == new_dim:
            continue
        if value.shape[1] != old_dim:
            raise SystemExit(f"{key}: 期望第二维 {old_dim} 或 {new_dim}，实际 {tuple(value.shape)}")
        grown = torch.zeros((value.shape[0], new_dim), dtype=value.dtype)
        grown[:, :old_dim] = value
        out[key] = grown
        n += 1
    return out, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--old-dim", type=int, default=42)
    ap.add_argument("--extra-dim", type=int, default=24,
                    help="fireable 追加维度（默认 24，= FIREABLE_DIM）")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    new_dim = args.old_dim + args.extra_dim
    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SystemExit("ckpt 不是 dict")

    total = 0
    for key in STATE_KEYS:
        if key in ckpt and isinstance(ckpt[key], dict):
            ckpt[key], n = _expand_state_dict(ckpt[key], args.old_dim, new_dim)
            total += n
            print(f"  {key}: 扩宽 {n} 个 stats_mlp.0.weight → {new_dim}")
    if total == 0:
        raise SystemExit("没找到任何 stats_mlp.0.weight（检查 --old-dim 或 ckpt 结构）")
    ckpt["stats_dim"] = new_dim

    out = Path(args.dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print(f"[expand] {args.src} → {out}  (stats {args.old_dim}→{new_dim}，扩展列零初始化)")

    if args.no_verify:
        return

    # ── 验证 1：66 维网能载入扩展后的 value_state ─────────────────────────
    kw = model_kwargs_from_ckpt(ckpt)
    m66 = AntWarNetwork(**kw)
    sd = ckpt.get("value_state") or ckpt.get("model_state") or ckpt.get("state_dict")
    missing, unexpected = m66.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"载入失败：missing={missing[:5]} unexpected={unexpected[:5]}")
    print(f"[verify] 66 维网载入 value_state 成功（stats_mlp.in_features="
          f"{m66.stats_mlp[0].in_features}）")

    # ── 验证 2：新列置 0 时与 42 维旧网逐位等价 ───────────────────────────
    old_net = torch.load(args.src, map_location="cpu", weights_only=False)
    kw_old = model_kwargs_from_ckpt(old_net)
    kw_old.pop("stats_dim", None)
    m42 = AntWarNetwork(**kw_old, stats_dim=args.old_dim)
    sd_old = old_net.get("value_state") or old_net.get("model_state") or old_net.get("state_dict")
    m42.load_state_dict(sd_old, strict=False)
    m42.eval()
    m66.eval()

    rng = np.random.default_rng(0)
    board = torch.from_numpy(rng.standard_normal((2, 28, 19, 19)).astype(np.float32))
    stats42 = torch.from_numpy(rng.standard_normal((2, args.old_dim)).astype(np.float32))
    pad = torch.zeros((2, args.extra_dim), dtype=torch.float32)
    with torch.no_grad():
        v42 = m42(board, stats42)["value"]
        v66 = m66(board, torch.cat([stats42, pad], dim=1))["value"]
    diff = float((v42 - v66).abs().max())
    # 注意不能要求 ==0：K 从 42 变 66 会改变 GEMM 的累加顺序，零项虽精确加 0，
    # 但 42 个非零项的求和顺序变了 ⇒ 有 ~1e-8 的浮点重排误差（实测 5.96e-08）。
    print(f"[verify] value 最大差 = {diff:.3e}（应 ≤ 1e-6：只是 GEMM 累加顺序差）")
    if diff > 1e-6:
        raise SystemExit("扩展列零初始化后与旧网不等价")
    print("[verify] OK：fireable 列零初始化 ⇒ 热启动无损（≤1e-6）")


if __name__ == "__main__":
    main()
