"""E3 小位置网的**推理 wrapper** —— 给搜索/探针提供一个 `action_map (24,19,19)` 来源。

E3 是什么（`docs/posnet_rng_train_20261115.md` §15、`docs/checkpoints.md` §2.13）
--------------------------------------------------------------------------
`checkpoints/posnet_rng_smallgeo_20261117.pt`（240 KB）= **58,584 参数**的从零小 CNN
（6 层 3×3 conv × 32ch + 1×1 → 24 通道），输入 = **28 通道 board + 12 张现算几何图**
（`pos_geo.build_geo_v2`），只输出 `action_map`（不带 class/value 头）。
OOF 捕获率 **+0.364**（incumbent −0.119），但**静态度量 ≠ 落点价值** ⇒ 装进搜索前先量（见
`docs/plan_e3_landing_probe_20261117.md`）。

⚠️ 三个**必须**遵守的口径（写死在这里，别在调用侧重新发明）
--------------------------------------------------------
1. **不是三网 ckpt**：`pos_state` 的架构对不上 ⇒ 只能用本 wrapper，不能塞进 `AZAI_CKPT`；
2. **几何图必须用 `pos_geo.build_geo_v2`**（训练/推理同一份实现），加载时会用 ckpt 里的
   `geo_spec` 做自检（不一致 ⇒ 响亮失败，不静默降级）；
3. **board 视角 = 决策者**（`FeatureExtractor.encode_observation(st, player, zeros)`，
   `zeros = np.zeros(96)`，不加 fireable）—— 与采集/训练时**同一个调用**。

默认零影响
---------
本模块只在 `AZAI_POS_SMALL_CKPT` 非空时被 `az_bridge_ai.build_engine` import；
env 为空 ⇒ 一次 import 都不会发生（现役路径逐位不变）。

用法
----
```python
from my_ai.az_intent.pos_small import load_pos_small
ps = load_pos_small("checkpoints/posnet_rng_smallgeo_20261117.pt")   # CPU
am = ps.action_map(obs["board"], player)            # (24,19,19) float32
am = ps.action_map_state(state, player, feat)       # 现算 encode_observation
```
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from my_ai.az_intent.pos_geo import (
    BOARD_CH,
    GEO_V2_CH,
    GEO_V2_NAME,
    assert_geo_spec,
    build_geo_v2,
)

ENV_POS_SMALL = "AZAI_POS_SMALL_CKPT"
ZEROS96 = np.zeros(96, dtype=np.float32)   # `FeatureExtractor.encode_observation` 的 stats 占位


def ckpt_from_env() -> str:
    """`AZAI_POS_SMALL_CKPT`（默认空 = 关闭）。相对路径按**仓库根**解析（bridge 的 cwd 不是仓库根）。"""
    raw = (os.environ.get(ENV_POS_SMALL, "") or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((Path(__file__).resolve().parents[3] / p).resolve())


class PosSmall:
    """E3 的推理包装（CPU / eval / no_grad；构造后不可训）。"""

    def __init__(self, ckpt: dict, path: str = "", device: str = "cpu"):
        import torch
        from my_ai.az_intent.train_pos_rng import make_small_posnet   # 架构也单一实现

        self.path = str(path)
        self.device = device
        self.arch = dict(ckpt["arch"])
        self.geo_spec = ckpt.get("geo_spec", "")
        self.meta = dict(ckpt.get("meta") or {})
        # ── 自检 ①（几何口径）──
        assert_geo_spec(self.geo_spec)
        # ── 自检 ②（架构与 spec 自洽）──
        if int(self.arch.get("geo_ch", -1)) != GEO_V2_CH:
            raise ValueError(f"ckpt arch.geo_ch={self.arch.get('geo_ch')} ≠ {GEO_V2_CH}")
        if int(self.arch.get("in_ch", -1)) != BOARD_CH:
            raise ValueError(f"ckpt arch.in_ch={self.arch.get('in_ch')} ≠ {BOARD_CH}")
        net = make_small_posnet(**self.arch)
        net.load_state_dict({k: v for k, v in ckpt["small_net"].items()})
        net.eval()
        net.to(device)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.n_params = int(sum(p.numel() for p in net.parameters()))
        # ── 自检 ③（首层真的吃 28+12 = 40 通道）──
        w0 = net[0].weight
        if tuple(w0.shape[1:]) != (BOARD_CH + GEO_V2_CH, 3, 3):
            raise ValueError(f"首层 conv 输入通道 {tuple(w0.shape)} 不是 "
                             f"{BOARD_CH}+{GEO_V2_CH}=40 ⇒ ckpt 与几何 spec 不匹配")

    # ── 前向 ──────────────────────────────────────────────────────────
    def action_map(self, board, player: int, geo_scale: float = 1.0) -> np.ndarray:
        """`board (28,19,19)` + 决策者 → `action_map (24,19,19) float32`（现算 12 张几何图）。

        `geo_scale`：几何通道的乘数，**只给消融用**。`0.0` = 把 12 张几何图全置 0
        （≈「同一批权重但看不到几何」的对照臂，见 `docs/plan_e3_landing_probe_20261117.md` §4）。
        它不是 G 臂（G = 只有 geo12 + 线性读出，312 参数，权重没落盘）。
        """
        import torch
        b = np.asarray(board, dtype=np.float32)
        if b.shape != (BOARD_CH, 19, 19):
            raise ValueError(f"board shape {b.shape} ≠ ({BOARD_CH},19,19)")
        geo = build_geo_v2(b, int(player))                      # (12,19,19) float32
        if geo_scale != 1.0:
            geo = geo * float(geo_scale)
        inp = np.concatenate([b, geo], axis=0)[None]            # (1,40,19,19)
        with torch.no_grad():
            out = self.net(torch.from_numpy(inp).to(self.device))["action_map"]
        return out[0].detach().cpu().numpy().astype(np.float32, copy=False)

    def action_map_obs(self, obs: dict, player: int, geo_scale: float = 1.0) -> np.ndarray:
        """`encode_observation` 的结果（含 `board`）→ action_map。"""
        return self.action_map(obs["board"], player, geo_scale=geo_scale)

    def action_map_state(self, state, player: int, feat, geo_scale: float = 1.0) -> np.ndarray:
        """从引擎状态现算（`feat` = `FeatureExtractor(max_actions=96)`）。"""
        obs = feat.encode_observation(state, player, ZEROS96)
        return self.action_map_obs(obs, player, geo_scale=geo_scale)

    def __repr__(self) -> str:
        return (f"PosSmall(path={self.path!r}, params={self.n_params}, arch={self.arch}, "
                f"geo={GEO_V2_NAME}/{GEO_V2_CH}ch, oof_cap={self.meta.get('oof_cap_med')})")


def load_pos_small(path, device: str = "cpu") -> PosSmall:
    """加载 E3 单文件 ckpt（`{"small_net","arch","geo_spec","meta"}`）。"""
    import torch
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"E3 ckpt 不存在：{p}")
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if "small_net" not in ck or "arch" not in ck:
        raise ValueError(f"{p} 不是 E3 小位置网 ckpt（缺 small_net/arch）；"
                         f"三网 ckpt 请用 az_selfplay.load_three_models")
    return PosSmall(ck, path=str(p), device=device)


# ══════════════════════════════════════════════════════════════════════════
# 搜索接线：`pos_prior_fn` 形状的钩子（现役先验的注入点，见 bundle_mcts.py:1061）
# ══════════════════════════════════════════════════════════════════════════
def make_pos_prior_fn(ckpt, feat, base=None, device: str = "cpu", root_only: bool = True):
    """返回 `pos_prior_fn(state, player, net_out, pinned_classes, is_root) -> action_map|None`。

    语义（与 `eval.py:_make_value_pos_prior` 的钩子契约一致）：
      * 只在**根节点**（`is_root`）生效（`root_only=True`，默认）⇒ 每次搜索只多付**一次**前向；
      * 只覆盖 `pinned_classes` 那些**类通道**（`pos-only` 模式 = 被钉的类；`joint` 模式 =
        全部合法类），其余通道原样 ⇒ 与现役先验可叠加（`base` 先跑，结果上再覆盖）；
      * 返回**新的** `(24,19,19)` 数组（不原地改 `net_out`），与现役钩子的返回约定一致。
    """
    ps = ckpt if isinstance(ckpt, PosSmall) else load_pos_small(ckpt, device=device)

    def fn(st, player, net_out, pinned, is_root):
        am_base = None
        if base is not None:
            am_base = base(st, player, net_out, pinned, is_root)
        if root_only and not is_root:
            return am_base
        src = np.asarray(am_base if am_base is not None else net_out["action_map"], dtype=np.float32)
        out = src.copy()
        e3 = ps.action_map_state(st, player, feat)
        cls_list = [int(c) for c in (pinned or []) if 0 <= int(c) < out.shape[0]]
        if not cls_list:
            return am_base
        out[cls_list] = e3[cls_list]
        return out

    fn.pos_small = ps          # 供日志/自检取元数据
    return fn


def prior_from_env(feat, base=None, device: str = "cpu"):
    """`AZAI_POS_SMALL_CKPT` 非空 ⇒ 返回叠加了 E3 的 `pos_prior_fn`；空 ⇒ **原样返回 base**（零影响）。"""
    ck = ckpt_from_env()
    if not ck:
        return base
    return make_pos_prior_fn(ck, feat, base=base, device=device)


__all__ = [
    "ENV_POS_SMALL", "PosSmall", "ckpt_from_env", "load_pos_small",
    "make_pos_prior_fn", "prior_from_env",
]
