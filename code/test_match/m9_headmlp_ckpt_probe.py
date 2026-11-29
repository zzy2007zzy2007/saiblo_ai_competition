"""M9 用**真 ckpt**（`training_history/ppo_v3_m5_long/iter0200.pt`，arch=small、线性头）验证：

1. `load_ckpt(head_mlp=64)` = **原地升级**（`head_mlp_upgraded=True`、参数 56136 → 62496）；
2. 升级前后 logits **逐位相同**（`max|Δ| == 0.0`）；
3. 存回 → 再读（`head_mlp=None` 跟 ckpt）⇒ `head_mlp == 64` 且 logits 逐位相同；
4. 64 的 ckpt 配 `head_mlp=0` ⇒ **ValueError**（不许静默丢支路）；
5. **worker 侧重建**（`policy_spec` → `build_policy`，即 8 个 rollout worker 走的那条路）
   ⇒ logits 与主进程**逐位相同**（否则采集与 update 的 logp 对不上）；
6. `configure_train_scope` 之后残差支路**可训**（`--train-scope head` 也不许把它冻住）。

只读 ckpt + 建网 + 前向（**不跑对局、不开子进程**）。配套文档：`docs/ppo_v3_m9_headmlp_20261118.md` §5.3。

```
D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/m9_headmlp_ckpt_probe.py
```
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game", _REPO / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                     # noqa: E402
from my_ai.az_intent.ppo_v3_train import (                          # noqa: E402
    configure_train_scope, load_ckpt, save_ckpt)

SRC = _REPO / "training_history" / "ppo_v3_m5_long" / "iter0200.pt"


def main() -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                           # noqa: BLE001
            pass
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(4242)
    board = torch.randn(4, 28, 19, 19, generator=g)
    stats = torch.randn(4, 42, generator=g)

    def fwd(pol):
        pol.eval()
        with torch.no_grad():
            return pol({"board": board, "stats": stats})

    p0, m0 = load_ckpt(SRC, device="cpu")
    p64, m64 = load_ckpt(SRC, device="cpu", head_mlp=64)
    l0, l64 = fwd(p0), fwd(p64)
    d_up = float((l0 - l64).abs().max())
    n0 = int(sum(p.numel() for p in p0.parameters()))
    n64 = int(sum(p.numel() for p in p64.parameters()))
    print(f"[m9] 源 ckpt：{SRC.name}（iter {m0['iter']}，arch {m0['arch']}，"
          f"head_mlp {m0['head_mlp']}，参数 {n0}）")
    print(f"[m9] ① 升级：head_mlp {m64['head_mlp_ckpt']}→{m64['head_mlp']}、"
          f"head_mlp_upgraded={m64['head_mlp_upgraded']}、参数 {n64}")
    print(f"[m9] ② 升级前后 logits max|Δ| = {d_up:.1e}")
    assert m64["head_mlp_upgraded"] is True and int(m64["head_mlp"]) == 64
    assert (n0, n64) == (56136, 62496), f"参数计数 {n0} → {n64}"
    assert d_up == 0.0, f"升级改变了 logits：{d_up:.3e}"

    tmp = Path(tempfile.mkdtemp(prefix="m9_ckpt_"))
    dst = tmp / "headmlp64.pt"
    save_ckpt(dst, p64, meta={"iter": 200, "train_scope": "head", "aux_lambda": 0.1,
                              "gamma": 0.98019867})
    p2, m2 = load_ckpt(dst, device="cpu")               # head_mlp=None ⇒ 跟 ckpt
    d_rt = float((l64 - fwd(p2)).abs().max())
    print(f"[m9] ③ 存/读往返：head_mlp={m2['head_mlp']}、upgraded={m2['head_mlp_upgraded']}、"
          f"logits max|Δ| = {d_rt:.1e}")
    assert int(m2["head_mlp"]) == 64 and m2["head_mlp_upgraded"] is False and d_rt == 0.0

    try:
        load_ckpt(dst, device="cpu", head_mlp=0)
        raise AssertionError("64 的 ckpt 用 head_mlp=0 读竟然成功了（静默丢支路！）")
    except ValueError as exc:
        print(f"[m9] ④ 64 配 head_mlp=0 → ValueError ✓：{str(exc)[:96]}…")

    spec = C.policy_spec(p64, ckpt_path=None)
    spec["device"] = "cpu"
    pw = C.build_policy(spec, {k: v.detach().cpu() for k, v in p64.state_dict().items()}, seed=0)
    d_w = float((l64 - fwd(pw)).abs().max())
    print(f"[m9] ⑤ worker 侧重建（spec.head_mlp={spec['head_mlp']}）：logits max|Δ| = {d_w:.1e}")
    assert d_w == 0.0, f"worker 重建与主进程不一致：{d_w:.3e}"

    configure_train_scope(p64, "head")                  # small ⇒ 内部强制 full
    tr = int(sum(p.numel() for p in p64.parameters() if p.requires_grad))
    res_tr = int(sum(p.numel() for p in p64.class_head_mlp.parameters() if p.requires_grad))
    print(f"[m9] ⑥ train_scope 之后：可训参数 {tr}（残差支路可训 {res_tr}/6360）")
    assert tr == 62496 and res_tr == 6360

    for f in (dst,):
        try:
            f.unlink()
        except OSError:
            pass
    print("[m9] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
