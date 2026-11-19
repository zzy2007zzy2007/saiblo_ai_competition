"""搜索先验的**三档**实现：`AZAI_CLS_PRIOR={off,tiny_cnn,ppo_root,ppo_all}`（2026-11-19）。

## 为什么会有这个文件

搜索（sparse UCB）每展开一个节点都要一次"类先验"。现役是 `sparse_ucb._StatsPriorNet`
（**stats-only**，42→128→128→24，`training_history/qnet_action/stats_mlp_bce_e30.pt`）。
M8 测过 **类决策 98% 由棋盘 embedding 驱动、stats 只解释 22%** ⇒ stats-only 先验**结构性**看不到
棋盘信息。用户的想法是"用类先验的小 MLP 去蒸馏 PPO 的类网"，但**不能**照原话说"蒸馏进 stats-MLP"：
那等于把一个能看棋盘的策略蒸馏进一个看不见棋盘的容量里。

## 调用频次决定档位（这次修正的核心）

`sparse_ucb.py:91` 注释：`tree.run(64)` ⇒ **64 次先验调用/候选**；per-decision 口径
`n_cand × 64 ≈ 512 次/决策`（实测见 `az_bridge_ai` 的 `[cls-prior]` 收尾行）：

| 先验 | 每次调用 | ×512/决策 | 可行性 |
|---|---|---|---|
| `stats_mlp`（当年） | ~0.01 ms | ~5 ms | ✅（这就是当年选它的原因） |
| **`tiny_cnn`**（本文件，~7.8k 参数） | ~0.1 ms | **~51 ms（+2% of 2.7 s）** | ✅ 首选 |
| 完整 PPO（`ppo_v3_ai` 的 SmallPolicyNet） | 2.3 ms | 1.18 s（+44%） | ❌ 不能每节点调 |

⇒ 三档（默认 `off` = **现役 stats-MLP，逐位不变**）：

* **`tiny_cnn`**：蒸馏 PPO 到一个小 CNN（能看棋盘），每节点 ~0.1 ms；
* **`ppo_root`**：**根附近**用完整 PPO（`AZAI_CLS_PRIOR_PLY` 控制深度，默认 0 = 只有根），
  深层回落到 stats-MLP —— 最省的分层方案（PUCT 的先验主要影响根附近方向）；
* **`ppo_all`**：每节点都用完整 PPO，**只作离线上界探针、不用于对局**（+44% 决策耗时）。

## 目标（teacher）是什么

**PPO 的类分布**：`policy({"board","stats"}) → logits(24)` 在**当前合法类**上做 softmax
（mask 在 softmax 之前，与 `ppo_v3_collect` / `ppo_v3_pos` 同口径）。teacher 的 ckpt 默认
`training_history/ppo_v3_m5_long/iter0200.pt`（对 rule_v4 in-process 84.4%）。

## 与 `sparse_ucb.py` 的接口（**只加一条分支，off 时一模一样**）

`SparseUcbTree._prepare()` 本来算：
```python
raw = self._prior.probs(stats)[classes]      # stats-only
```
现在变成：
```python
if self._cls_prior is not None and not node.cand_root:
    raw = self._cls_prior.probs_for(node.state, node.mover, classes, stats, self._prior,
                                    node.ply, self.cfg)
else:
    raw = self._prior.probs(stats)[classes]  # 现役路径，**一行没改**
```
`self._cls_prior` 在 `off` 时是 **None** ⇒ 短路，连一次属性比较的额外工作都可以忽略，且**决策逐位不变**
（自检见 `code/test_match/_m20_cls_prior_unit.py`）。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

N_CLASS = 24
BOARD_SHAPE = (28, 19, 19)
CKPT_FORMAT = "ppo_cls_prior/1"
ENV_KIND = "AZAI_CLS_PRIOR"                 # off | tiny_cnn | ppo_root | ppo_all
ENV_TINY_CKPT = "AZAI_CLS_PRIOR_CKPT"       # tiny_cnn 的权重
ENV_PPO_CKPT = "AZAI_CLS_PRIOR_PPO"         # ppo_root/ppo_all 的 teacher ckpt
ENV_PLY = "AZAI_CLS_PRIOR_PLY"              # ppo_root 的深度上限（默认 0 = 只有根）
ENV_DEVICE = "AZAI_CLS_PRIOR_DEVICE"        # cpu | cuda
KINDS = ("off", "tiny_cnn", "ppo_root", "ppo_all")
DEFAULT_TINY_CKPT = "checkpoints/ppo_cls_prior_tinycnn.pt"
DEFAULT_PPO_CKPT = "training_history/ppo_v3_m5_long/iter0200.pt"


def _log(msg: str) -> None:
    sys.stderr.write(f"[cls-prior] {msg}\n")
    sys.stderr.flush()


# ══════════════════════════════════════════════════════════════════════════
# 1. 学生网：2 层 conv（28→16→16）+ GAP + (16+42)→24
# ══════════════════════════════════════════════════════════════════════════
def make_tiny_cnn(ch: tuple[int, ...] = (16, 16), stats_dim: int = 42, n_class: int = N_CLASS):
    """教学两用的那个小网（`distill_ppo_class_prior.py` 训练它、本文件推理它 ⇒ 结构只有一份）。

    结构：`Conv(28→c0,3×3)+ReLU → Conv(c0→c1,3×3)+ReLU → GAP → concat(stats) → Linear(bn+42→24)`
    ⇒ 默认 `ch=(16,16)` 时 **7,784 参数**（含 bias），能看棋盘（这是 stats-MLP 缺的东西）。
    """
    import torch.nn as nn

    layers: list = []
    in_ch = BOARD_SHAPE[0]
    for c in ch:
        layers += [nn.Conv2d(in_ch, int(c), 3, padding=1), nn.ReLU(inplace=True)]
        in_ch = int(c)
    conv = nn.Sequential(*layers)

    class _TinyCnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = conv
            self.head = nn.Linear(in_ch + int(stats_dim), int(n_class))

        def forward(self, batch):
            x = batch["board"]                       # (B,28,19,19)
            s = batch["stats"]                       # (B,stats_dim)
            h = self.conv(x).mean(dim=(2, 3))        # GAP ⇒ (B,c1)
            return self.head(__import__("torch").cat([h, s], dim=1))

    return _TinyCnn()


def tiny_cnn_n_params(ch: tuple[int, ...] = (16, 16), stats_dim: int = 42) -> int:
    net = make_tiny_cnn(ch, stats_dim=stats_dim)
    return int(sum(p.numel() for p in net.parameters()))


# ══════════════════════════════════════════════════════════════════════════
# 2. 三档先验（统一接口 `probs_for`）
# ══════════════════════════════════════════════════════════════════════════
class _PriorBase:
    """统一接口：`probs_for(state, player, classes, stats, fallback, ply, cfg) -> (len(classes),)`。

    `classes` 是**当前合法类**（升序，与 `_prepare` 里 `np.nonzero(legalmask)` 一致）⇒ 归一化只在这些类上，
    与现役 stats-MLP 的口径（`raw[classes] / sum`）**完全一致**，可直接比 top-1 / KL。
    """

    kind = "base"

    def __init__(self) -> None:
        self.calls = 0
        self.ppo_calls = 0
        self.ms: list[float] = []
        self._t0 = time.perf_counter()

    # ---- 记账 ----
    def _tick(self, dt_ms: float) -> None:
        self.calls += 1
        self.ms.append(dt_ms)

    def summary(self) -> str:
        n = max(1, self.calls)
        ms = sorted(self.ms)
        q = (lambda p: ms[min(len(ms) - 1, int(p * (len(ms) - 1)))]) if ms else (lambda p: float("nan"))
        return (f"kind={self.kind} calls={self.calls} ppo_calls={self.ppo_calls} "
                f"mean={sum(self.ms) / n:.3f}ms p50={q(0.50):.3f}ms p95={q(0.95):.3f}ms "
                f"total={sum(self.ms) / 1000.0:.1f}s")

    def probs_for(self, state, player, classes, stats, fallback, ply, cfg) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class TinyCnnPrior(_PriorBase):
    """蒸馏来的小 CNN（`--distill-prior-to tiny_cnn` 的产物）。"""

    kind = "tiny_cnn"

    def __init__(self, path: str | Path, device: str = "cpu", feat=None) -> None:
        super().__init__()
        import torch

        p = Path(path)
        if not p.is_absolute():
            p = _REPO / p
        if not p.exists():
            raise FileNotFoundError(f"{ENV_TINY_CKPT} 指向的小 CNN 不存在: {p}（先用 "
                                   f"`code/test_match/distill_ppo_class_prior.py` 训一个）")
        blob = torch.load(str(p), map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or blob.get("format") != CKPT_FORMAT:
            raise ValueError(f"{p} 不是 {CKPT_FORMAT} 的 ckpt")
        spec = dict(blob.get("spec") or {})
        self.ch = tuple(int(c) for c in (spec.get("ch") or (16, 16)))
        self.stats_dim = int(spec.get("stats_dim") or 42)
        self.net = make_tiny_cnn(self.ch, stats_dim=self.stats_dim)
        self.net.load_state_dict(blob["state_dict"], strict=True)
        self.net.eval()
        self.device = torch.device(device)
        self.net.to(self.device)
        self.path = str(p)
        self.meta = {k: blob.get(k) for k in ("kind", "teacher", "metrics", "games", "decisions")}
        # 棋盘/统计的编码器：**必须**与 teacher 训练时同一份（`ppo_v3_collect.default_feat`）
        if feat is None:
            from my_ai.az_intent.ppo_v3_collect import default_feat
            feat = default_feat()
        self.feat = feat

    def _logits(self, state, player: int) -> np.ndarray:
        import torch

        obs = self.feat.encode_observation(state, int(player), np.zeros(96))
        board = torch.from_numpy(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0).to(self.device)
        stats = torch.from_numpy(np.asarray(obs["stats"], dtype=np.float32)[: self.stats_dim])
        stats = stats.unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.net({"board": board, "stats": stats})
        return np.asarray(out.squeeze(0).detach().cpu().numpy(), dtype=np.float64)

    def probs_for(self, state, player, classes, stats, fallback, ply, cfg) -> np.ndarray:
        t0 = time.perf_counter()
        logits = self._logits(state, player)[np.asarray(classes, dtype=np.int64)]
        self._tick((time.perf_counter() - t0) * 1000.0)
        return _softmax(logits)


class PpoPrior(_PriorBase):
    """**直接**用 PPO 策略当先验（`ppo_root` / `ppo_all`）。

    * `ppo_all`：每个节点都问 PPO（= 上界探针，+44% 决策耗时，**不用于对局**）；
    * `ppo_root`：只有 `ply <= AZAI_CLS_PRIOR_PLY`（默认 0）的节点问 PPO，更深的回落 `fallback`
      （= 现役 stats-MLP）⇒ 每决策的 PPO 调用数 ≈ 该深度上的节点数（远小于 512）。
    """

    kind = "ppo_root"

    def __init__(self, ckpt: str = "", device: str = "cpu", mode: str = "ppo_root",
                 ply_max: int = 0, feat=None) -> None:
        super().__init__()
        import importlib.util

        import torch

        self.mode = str(mode)
        self.kind = str(mode)
        self.ply_max = int(ply_max)
        self.device = torch.device(device)
        path = ckpt or DEFAULT_PPO_CKPT
        p = Path(path)
        if not p.is_absolute():
            p = _REPO / p
        if not p.exists():
            raise FileNotFoundError(f"PPO teacher ckpt 不存在: {p}")
        # 复用 `ppo_v3_ai.load_policy_from_ckpt`（**同一个加载器**，不另写一套）
        spec = importlib.util.spec_from_file_location(
            "ppo_v3_ai_for_cls_prior", _REPO / "code" / "test_match" / "ppo_v3_ai.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        self._ai = mod
        self.policy, self.meta = mod.load_policy_from_ckpt(str(p), device=str(device))
        if feat is None:
            from my_ai.az_intent.ppo_v3_collect import default_feat
            feat = default_feat()
        self.feat = feat
        self.path = str(p)

    def probs_for(self, state, player, classes, stats, fallback, ply, cfg) -> np.ndarray:
        if self.mode == "ppo_root" and int(ply) > self.ply_max and fallback is not None:
            t0 = time.perf_counter()
            out = _renorm(np.asarray(fallback.probs(stats)[np.asarray(classes, dtype=np.int64)],
                                     dtype=np.float64))
            self._tick((time.perf_counter() - t0) * 1000.0)
            return out
        import torch

        t0 = time.perf_counter()
        obs = self.feat.encode_observation(state, int(player), np.zeros(96))
        board = torch.from_numpy(np.asarray(obs["board"], dtype=np.float32)).unsqueeze(0).to(self.device)
        s = torch.from_numpy(np.asarray(obs["stats"], dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.policy({"board": board, "stats": s})
        lg = np.asarray(logits.squeeze(0).detach().cpu().numpy(), dtype=np.float64)
        self._tick((time.perf_counter() - t0) * 1000.0)
        self.ppo_calls += 1
        return _softmax(lg[np.asarray(classes, dtype=np.int64)])


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    m = float(np.max(x))
    e = np.exp(x - m)
    s = float(e.sum())
    return e / s if s > 1e-12 else np.full(x.size, 1.0 / x.size)


def _renorm(raw: np.ndarray) -> np.ndarray:
    raw = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
    s = float(raw.sum())
    return raw / s if s > 1e-12 else np.full(raw.size, 1.0 / raw.size)


# ══════════════════════════════════════════════════════════════════════════
# 3. 解析 / 缓存（`off` ⇒ 返回 None，**不 import torch、不加载任何东西**）
# ══════════════════════════════════════════════════════════════════════════
_CACHE: dict[tuple, _PriorBase] = {}
_ATEXIT_ARMED = False


def kind_from_env() -> str:
    return (os.environ.get(ENV_KIND, "off").strip().lower() or "off")


def resolve_cls_prior(cfg=None) -> _PriorBase | None:
    """按 `cfg.cls_prior`（或 env）返回先验对象；`off` ⇒ **None**（= 现役 stats-MLP 那条路）。"""
    mode = str(getattr(cfg, "cls_prior", "") or kind_from_env()).strip().lower() or "off"
    if mode in ("", "off", "0", "none", "false", "no"):
        return None
    if mode not in KINDS:
        raise ValueError(f"{ENV_KIND}={mode!r} 不认识（{'|'.join(KINDS)}）")
    ckpt = str(getattr(cfg, "cls_prior_ckpt", "") or os.environ.get(ENV_TINY_CKPT, "")
               or DEFAULT_TINY_CKPT)
    ppo_ckpt = str(getattr(cfg, "cls_prior_ppo", "") or os.environ.get(ENV_PPO_CKPT, "")
                   or DEFAULT_PPO_CKPT)
    ply = int(getattr(cfg, "cls_prior_ply", -1))
    if ply < 0:
        ply = int(os.environ.get(ENV_PLY, "0") or 0)
    device = os.environ.get(ENV_DEVICE, "cpu").strip() or "cpu"
    key = (mode, ckpt, ppo_ckpt, ply, device)
    if key not in _CACHE:
        if mode == "tiny_cnn":
            _CACHE[key] = TinyCnnPrior(ckpt, device=device)
        else:
            _CACHE[key] = PpoPrior(ppo_ckpt, device=device, mode=mode, ply_max=ply)
        _log(f"已装载（惰性）：{mode} tiny_ckpt={ckpt if mode == 'tiny_cnn' else '-'} "
             f"ppo={ppo_ckpt if mode != 'tiny_cnn' else '-'} ply_max={ply if mode == 'ppo_root' else '-'}")
        _arm_atexit()
    return _CACHE[key]


def _arm_atexit() -> None:
    """进程退出时打一行**总账**（每节点实测毫秒 —— 这是"值不值得上对局"的判据之一）。"""
    global _ATEXIT_ARMED
    if _ATEXIT_ARMED:
        return
    _ATEXIT_ARMED = True
    import atexit

    def _dump() -> None:
        for obj in _CACHE.values():
            try:
                _log("收尾 " + obj.summary())
            except Exception:           # noqa: BLE001 —— 收尾打印绝不能影响退出
                pass

    atexit.register(_dump)
