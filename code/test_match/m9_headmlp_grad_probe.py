"""M9 一次性读数：**零初始化残差头 ⇒ 第一步 `W1/b1` 的梯度恰为 0（∝ W2）**，第一步只训 `W2/b2`。

配套文档：`docs/ppo_v3_m9_headmlp_20261118.md` §4。只跑合成 buffer（**不碰引擎、不开多进程**）。

```
D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/m9_headmlp_grad_probe.py
```
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game", _REPO / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import PPOTrainer, Policy, make_synthetic_buffer, masked_log_softmax  # noqa: E402


def gsum(t: torch.Tensor | None) -> float:
    return 0.0 if t is None else float(t.detach().abs().sum())


def main() -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                     # noqa: BLE001
            pass
    torch.set_num_threads(1)
    torch.manual_seed(0)
    pol = Policy(backend="tiny", seed=0, head_mlp=64).eval()      # head_in = 32（tiny）
    res = pol.class_head_mlp
    print(f"[m9] head_in={pol.head_in}；残差支路参数 = {res.n_params()}；"
          f"总参数 = {sum(p.numel() for p in pol.parameters())}")
    assert gsum(res.fc2.weight) == 0.0 and gsum(res.fc2.bias) == 0.0, "W2/b2 不是零初始化"
    assert gsum(res.fc1.weight) > 0.0, "W1 也是零（那就不是'零初始化最后一层'了）"

    buf = make_synthetic_buffer(pol, 64, seed=11)
    cols = buf.tensors()
    opt = torch.optim.Adam([p for p in pol.parameters() if p.requires_grad], lr=3e-4,
                           betas=(0.9, 0.95))
    adv = torch.ones(int(cols["reward"].shape[0]))

    def one_step(tag: str):
        opt.zero_grad(set_to_none=True)
        logp, taken = None, None
        lp = masked_log_softmax(pol({"board": cols["board"], "stats": cols["stats"]}),
                                cols["avail_mask"])
        logp_taken = lp.gather(1, cols["macro_id"].view(-1, 1)).squeeze(1)
        loss = -(logp_taken * adv).mean()
        loss.backward()
        w1, b1 = gsum(res.fc1.weight.grad), gsum(res.fc1.bias.grad)
        w2, b2 = gsum(res.fc2.weight.grad), gsum(res.fc2.bias.grad)
        lin = gsum(pol.class_head.weight.grad)
        print(f"[m9] {tag}: |grad| 和 = W1 {w1:.3e} / b1 {b1:.3e} / W2 {w2:.3e} / b2 {b2:.3e} / "
              f"W_lin {lin:.3e}")
        opt.step()
        return w1, b1, w2, b2

    w1a, b1a, w2a, b2a = one_step("第 1 步（W2=0）")
    w1b, b1b, w2b, b2b = one_step("第 2 步（W2≠0）")
    print(f"[m9] 第 1 步后 |W2| 和 = {gsum(res.fc2.weight):.3e}（Adam 已经把它推离 0）")
    print(f"[m9] 结论：第 1 步 W1/b1 的梯度 **恰为 0** ⇒ 只有 W2/b2（+ 线性头/骨干）在动；"
          f"第 2 步 W1 的梯度 = {w1b:.3e} > 0 ⇒ 支路开始学。")
    assert w1a == 0.0 and b1a == 0.0, f"第 1 步 W1/b1 的梯度不是 0：{w1a:.3e}/{b1a:.3e}"
    assert w2a > 0.0 and b2a > 0.0, f"第 1 步 W2/b2 没有梯度：{w2a:.3e}/{b2a:.3e}"
    assert w1b > 0.0, f"第 2 步 W1 仍无梯度：{w1b:.3e}"
    print("[m9] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
