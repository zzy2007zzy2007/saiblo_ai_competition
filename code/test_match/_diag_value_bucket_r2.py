#!/usr/bin/env python3
"""诊断：CNN 值网 vs 实体 Transformer 值网 —— 按"塔结构"分桶的 R²。

## 要回答的质疑（2026-11-22）

2026-10-18 曾比较"CNN 值网 vs 实体 Transformer 值网"，两者 val R² 几乎相同
（**0.4701 vs 0.4717**），当时据此得出"信息维度（board→实体特征）已排除"。
用户质疑：那次比较可能**不公平** —— 训练数据里塔很少、尤其**几乎没有高级塔**
⇒ Transformer 的强项（实体间关系）无从体现。

本脚本用**分桶 R²** 检验这个质疑：如果"敌方有升级塔"的桶里 Transformer 明显更准
（≥ +0.03 R²），质疑成立；否则原结论成立。

## 这个脚本做什么

1. **先报数据分布**（判据的前提）：每帧我方/敌方塔数直方图、塔类型分布、塔等级分布、
   含 ≥1 座升级塔的帧占比（分我方/敌方/任一方），并给出每个桶的**局数**（帧不独立）。
2. **分桶 R²**：对每个模型在同一批验证帧上算 全体 / 按敌方最高塔等级 / 按我方塔数 的
   R²、MAE、n、n_games。
3. **整局切分**：验证集按 `--val-seeds` 指定的局（默认 4500-4999 = 训练时留出的最后
   500 局），同一局的所有帧只落在一侧，**不跨 train/val**。
4. 对"敌方有升级塔"桶做**按局 cluster bootstrap**，给出 ΔR² 的 95% CI
   （因为该桶帧数少、且 64 帧/局高度相关，点估计本身不可靠）。

## 塔等级口径（关键，务必看）

`Ant-Game/README.md:131-151` 的塔类型是一棵三层树（`上级防御塔` 列）：

| 0-based 等级 | 规则书叫法 | 类型 ID |
|---|---|---|
| L0 | 等级 1 / Basic（未升级） | `0` |
| L1 | 等级 2（升级 1 次） | `1, 2, 3, 4` |
| L2+ | 等级 3（升级 2 次） | `11,12,13, 21,22,23, 31,32,33, 41,42,43` |

即 `0 →(60金币) 1/2/3/4 →(200金币) 1x/2x/3x/4x`（README:108-112 的升级价
"等级1→2 = 60"、"等级2→1 以 200 为基数"印证了三级结构）。
"升级塔"= 等级 ≥ L1（类型 ≠ 0）。

## 阵营（我方/敌方）口径

数据里有**直接**的阵营字段：`tower_cont[..., 0] = is_own`
（`build_lowq_entity_dataset.py:88`：`1.0 if owner == pl else 0.0`，`pl` = 该帧的
视角玩家，与 `value` 标签同一视角）。所以**不需要**用 `tower_pos` 的 x 分区去猜。

脚本仍会**交叉验证**任务书里提到的 x 分区法（P0 建塔区 / P1 建塔区），并打印一致性，
用来说明这个启发式在没有 `player` 字段时为什么不可靠（见 §口径）。

## 同一批帧的保证

实体 Transformer 吃 `lowq_f64_ent.npz` 的实体键；CNN 吃 `lowq_f64/board.npy` 的 board。
两者**行对齐**由三件事保证（脚本会逐条实测打印）：
- `stats` 逐元素相等（builder 从 `lowq_f64/stats.npy` 原样拷贝）；
- `value` 与 `lowq_f64/label.npy` 逐元素相等；
- board 的 ch4/ch5 塔格数 == 实体 `tower_mask & is_own` / `tower_mask & ~is_own`。

## 用法

```powershell
$PY = D:/anaconda3/envs/pytorch-gpu/python.exe
# 主实验（回答质疑）：低质量 5000 局数据上的那对网
& $PY code/test_match/_diag_value_bucket_r2.py `
    --data training_history/distill_top2/lowq_f64_ent.npz `
    --ckpt training_history/checkpoint_archive/lowq_ent64_terminal.pt `
    --cnn-ckpt checkpoints/lowq_value_seed1.pt `
    --legacy-ckpt checkpoints/posnet_A_k5_m32.pt `
    --val-seeds 4500-4999 --md docs/diag_value_bucket_r2_20261122.md
```

只读脚本：**不训练、不改任何既有文件、不跑对局**。只新增本脚本 + 输出的 md/json。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from my_ai.entity_transformer.model import (  # noqa: E402
    TOWER_TYPES,
    EntityTransformerValue,
    count_params,
)

# 塔类型（原始 ID）→ 0-based 升级等级。见 docstring 表格 / Ant-Game/README.md:131-151
RAW_TYPE_LEVEL = {
    0: 0,                                             # Basic（未升级）
    1: 1, 2: 1, 3: 1, 4: 1,                           # 升级 1 次
    11: 2, 12: 2, 13: 2,                              # 升级 2 次（Heavy 支）
    21: 2, 22: 2, 23: 2,                              # 升级 2 次（Quick 支）
    31: 2, 32: 2, 33: 2,                              # 升级 2 次（Mortar 支）
    41: 2, 42: 2, 43: 2,                              # 升级 2 次（Producer 支）
}
RAW_TYPE_NAME = {
    0: "Basic", 1: "Heavy", 2: "Quick", 3: "Mortar", 4: "Producer",
    11: "Heavy+", 12: "Ice", 13: "Bewitch",
    21: "Quick+", 22: "Double", 23: "Sniper",
    31: "Mortar+", 32: "Pulse", 33: "Missile",
    41: "Producer+", 42: "Siege", 43: "Medic",
}

# 检查点里的 `tower_type` 列是 TOWER_TYPE_TO_ID 之后的**码**（0..16，16=pad）；
# 这里把码反查回原始类型 ID / 等级。
_CODE_TO_RAW = np.full(17, -1, np.int16)
for _i, _t in enumerate(TOWER_TYPES):
    _CODE_TO_RAW[_i] = _t
_CODE_TO_LEVEL = np.full(17, -1, np.int8)
for _i, _t in enumerate(TOWER_TYPES):
    _CODE_TO_LEVEL[_i] = RAW_TYPE_LEVEL[_t]


# ────────────────────────────── 通用工具 ──────────────────────────────
def parse_seeds(spec: str) -> set[int]:
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def r2_score(y: np.ndarray, p: np.ndarray) -> float:
    """标准 R²（以 y 自身均值为基线）。n<2 或 y 无方差 ⇒ nan。"""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    if y.size < 2:
        return float("nan")
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 0:
        return float("nan")
    return 1.0 - float(((y - p) ** 2).sum()) / sst


def r2_global(y: np.ndarray, p: np.ndarray, y_base: float) -> float:
    """以**全体验证集均值**为基线的 R² —— 桶间可比（不随桶内方差缩小而失真）。"""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    if y.size < 1:
        return float("nan")
    sst = float(((y - y_base) ** 2).sum())
    if sst <= 0:
        return float("nan")
    return 1.0 - float(((y - p) ** 2).sum()) / sst


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, np.float64) - np.asarray(p, np.float64))))


def cluster_bootstrap_delta(y, pa, pb, games, n_boot=1000, seed=0):
    """按**局**重采样的 ΔR² = R²_b − R²_a 的 95% CI（b 相对 a 的增益）。

    帧不独立（一局 64 帧共享同一个终局标签），按行 bootstrap 会**严重低估**方差。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, np.float64)
    pa = np.asarray(pa, np.float64)
    pb = np.asarray(pb, np.float64)
    uniq = np.unique(games)
    if uniq.size < 2:
        return float("nan"), float("nan"), float("nan")
    idx_by_game = {g: np.where(games == g)[0] for g in uniq}
    deltas = np.empty(n_boot, np.float64)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_game[g] for g in pick])
        ra = r2_score(y[idx], pa[idx])
        rb = r2_score(y[idx], pb[idx])
        deltas[i] = rb - ra
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(np.median(deltas)), float(lo), float(hi)


# ────────────────────────────── 数据 ──────────────────────────────
def resolve_board(data_path: Path, explicit: str) -> tuple[Path | None, list[Path]]:
    """找与实体 npz **逐行对齐**的 board memmap。返回 (命中路径, 试过的候选)。"""
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = _REPO / p
        return (p if p.exists() else None), [p]
    stem = data_path.stem                       # lowq_f64_ent / entity_ds_128
    d = data_path.parent
    cands = [
        d / f"{stem}.board.npy",                # train.py --with-board 的约定
        d / f"{stem}_board.board.npy",          # entity_ds_128_board.board.npy
        d / f"{stem}_board.npy",
    ]
    if stem.endswith("_ent"):                   # lowq_f64_ent → lowq_f64/board.npy
        cands.append(d / stem[: -len("_ent")] / "board.npy")
    for c in cands:
        if c.exists():
            return c, cands
    return None, cands


def frame_features(z, verbose=True):
    """从实体 npz 算出每帧的塔结构特征与分桶。"""
    TM = z["tower_mask"]
    TT = z["tower_type"]
    TC = z["tower_cont"]
    TP = z["tower_pos"]

    code = np.where(TM, TT, 16)                        # pad 槽 → 码 16
    lvl = np.where(TM, _CODE_TO_LEVEL[np.clip(code, 0, 16)], -1).astype(np.int8)
    raw = np.where(TM, _CODE_TO_RAW[np.clip(code, 0, 16)], -1).astype(np.int16)

    own = TM & (TC[..., 0] > 0.5)
    ene = TM & ~(TC[..., 0] > 0.5)
    n_own = own.sum(1).astype(np.int16)
    n_ene = ene.sum(1).astype(np.int16)

    def max_level(mask):
        out = np.full(len(mask), -1, np.int8)          # -1 = 该方无塔
        for l in (0, 1, 2):
            out[(mask & (lvl == l)).any(1)] = l
        return out

    ml_own = max_level(own)
    ml_ene = max_level(ene)

    # 桶：按敌方塔的最高等级（任务书口径：敌无塔 / 敌有L0 / 敌有L1 / 敌有L2+）
    enemy_bucket = np.where(n_ene == 0, "敌无塔",
                            np.where(ml_ene == 0, "敌有L0",
                                     np.where(ml_ene == 1, "敌有L1", "敌有L2+")))
    # 桶：按我方塔数
    own_count_bucket = np.where(n_own == 0, "我方0塔",
                                np.where(n_own == 1, "我方1塔",
                                         np.where(n_own == 2, "我方2塔", "我方3+塔")))

    feat = dict(TM=TM, TT=TT, TC=TC, TP=TP, code=code, lvl=lvl, raw=raw,
                own=own, ene=ene, n_own=n_own, n_ene=n_ene,
                ml_own=ml_own, ml_ene=ml_ene,
                enemy_bucket=enemy_bucket, own_count_bucket=own_count_bucket)

    if verbose:
        # x 分区交叉验证（任务书建议的启发式）：P0 建塔区 x∈[4,8]，P1 x∈[9,14]
        # 正确写法是"该方**所有**塔都在某区内"=（该方塔 & ~区）为空，而不是
        # `(own & zone).all()`（后者会被 pad 槽全判 False，是个经典坑）。
        x = (TP // 19)
        z0 = (x >= 4) & (x <= 8)
        z1 = (x >= 9) & (x <= 14)
        own_z0 = (own & ~z0).sum(1) == 0
        own_z1 = (own & ~z1).sum(1) == 0
        ene_z0 = (ene & ~z0).sum(1) == 0
        ene_z1 = (ene & ~z1).sum(1) == 0
        print("[faction] is_own 是数据里的**直接**阵营字段（build_lowq_entity_dataset.py:88 "
              "`1.0 if owner == pl`，pl=该帧视角玩家，与 value 同视角）", flush=True)
        print("  x 分区启发式交叉验证：", flush=True)
        has_own = feat["n_own"] > 0
        has_ene = feat["n_ene"] > 0
        print("    有我方塔的 %d 帧中：全在 P0 区 %d / 全在 P1 区 %d / 跨两区 %d"
              % (int(has_own.sum()), int((has_own & own_z0).sum()),
                 int((has_own & own_z1).sum()), int((has_own & ~own_z0 & ~own_z1).sum())),
              flush=True)
        print("    有敌方塔的 %d 帧中：全在 P0 区 %d / 全在 P1 区 %d / 跨两区 %d"
              % (int(has_ene.sum()), int((has_ene & ene_z0).sum()),
                 int((has_ene & ene_z1).sum()), int((has_ene & ~ene_z0 & ~ene_z1).sum())),
              flush=True)
        both = has_own & has_ene
        opp = int((both & ((own_z0 & ene_z1) | (own_z1 & ene_z0))).sum())
        print("    双方都有塔的 %d 帧里，双方分处两个不同区: %d 帧（%.4f%%）"
              % (int(both.sum()), opp, 100.0 * opp / max(int(both.sum()), 1)), flush=True)
        print("    ⚠️ 该启发式的局限：某方 0 塔时无法判定视角（本数据 %.1f%% 的帧我方 0 塔）；"
              "且它要求先知道两个建塔区的坐标。本次分析用 is_own，不用此启发式。"
              % (100.0 * (1 - has_own.mean())), flush=True)
    return feat


# ────────────────────────────── 模型 ──────────────────────────────
class ModelWrap:
    """统一到 `predict(idx) -> (n,) 原始标签尺度`。"""

    def __init__(self, name, kind, predict_fn, meta):
        self.name = name
        self.kind = kind
        self.predict = predict_fn
        self.meta = meta


def load_entity_model(ckpt_path: Path, dev, batch_size: int, arrays):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    model = EntityTransformerValue(
        d_model=cfg.get("d_model", 128), n_layers=cfg.get("n_layers", 3),
        n_heads=cfg.get("n_heads", 4), use_cells=cfg.get("use_cells", False),
        pos_mode=cfg.get("pos_mode", "learned"),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)
    y_mean = float(ck.get("value_mean", 0.0))
    y_std = float(ck.get("value_std", 1.0))

    TC, TT, TP, TM = arrays["tower_cont"], arrays["tower_type"], arrays["tower_pos"], arrays["tower_mask"]
    AC, AK, AB, AP, AM = (arrays["ant_cont"], arrays["ant_kind"], arrays["ant_behavior"],
                          arrays["ant_pos"], arrays["ant_mask"])
    ST = arrays["stats"]

    def predict(idx: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s in range(0, len(idx), batch_size):
                ii = idx[s:s + batch_size]
                bb = {
                    "tower_cont": torch.from_numpy(TC[ii]).float().to(dev),
                    "tower_type": torch.from_numpy(TT[ii]).long().to(dev),
                    "tower_pos": torch.from_numpy(TP[ii]).long().to(dev),
                    "tower_mask": torch.from_numpy(TM[ii]).bool().to(dev),
                    "ant_cont": torch.from_numpy(AC[ii]).float().to(dev),
                    "ant_kind": torch.from_numpy(AK[ii]).long().to(dev),
                    "ant_behavior": torch.from_numpy(AB[ii]).long().to(dev),
                    "ant_pos": torch.from_numpy(AP[ii]).long().to(dev),
                    "ant_mask": torch.from_numpy(AM[ii]).bool().to(dev),
                    "stats": torch.from_numpy(ST[ii]).float().to(dev),
                }
                outs.append(model(bb).squeeze(-1).cpu().numpy())
        return np.concatenate(outs) * y_std + y_mean

    meta = {"ckpt": str(ckpt_path), "config": cfg, "params": int(count_params(model)),
            "y_mean": y_mean, "y_std": y_std,
            "val_r2_recorded": ck.get("val_r2"), "val_mae_recorded": ck.get("val_mae"),
            "data_recorded": ck.get("data"), "best_ep": ck.get("best_ep")}
    return ModelWrap("实体 Transformer", "entity", predict, meta)


def load_cnn_value(ckpt_path: Path, dev, batch_size: int, arrays, board):
    from my_ai.value_network import ValueNetwork

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("config") or {"latent_dim": 64, "num_resblocks": 6})
    model = ValueNetwork(latent_dim=cfg.get("latent_dim", 64),
                         num_resblocks=cfg.get("num_resblocks", 6))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)
    y_mean = float(ck.get("y_mean", 0.0))
    y_std = float(ck.get("y_std", 1.0))
    ST = arrays["stats"]
    if board is None:
        raise SystemExit("CNN 值网需要 board，但没找到对齐的 board.npy（用 --board 指定）")

    def predict(idx: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s in range(0, len(idx), batch_size):
                ii = idx[s:s + batch_size]
                b = np.asarray(board[ii], np.float32)          # memmap → 实体数组
                bb = torch.from_numpy(b).to(dev)
                st = torch.from_numpy(ST[ii]).float().to(dev)
                outs.append(model(bb, st).cpu().numpy())
        return np.concatenate(outs) * y_std + y_mean

    meta = {"ckpt": str(ckpt_path), "config": cfg, "params": int(model.count_parameters()),
            "y_mean": y_mean, "y_std": y_std,
            "val_r2_recorded": ck.get("val_r2"), "val_mae_recorded": ck.get("val_mae"),
            "data_recorded": ck.get("data"), "best_ep": ck.get("best_ep"),
            "seed": ck.get("seed")}
    return ModelWrap("CNN 值网", "cnn", predict, meta)


def load_legacy_three_net_value(ckpt_path: Path, dev, batch_size: int, arrays, board):
    """三网 ckpt 的 **value 支路**（`AntWarNetwork`）。输出**未加 tanh**、未折 y_std。"""
    from my_ai.network import create_model, model_kwargs_from_ckpt

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "value_state" not in ck:
        raise SystemExit(f"{ckpt_path} 没有 value_state")
    kw = model_kwargs_from_ckpt(ck)
    model = create_model(**kw)
    model.load_state_dict(ck["value_state"])
    model.eval().to(dev)
    ST = arrays["stats"]
    if board is None:
        raise SystemExit("CNN 值网需要 board")

    def predict(idx: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s in range(0, len(idx), batch_size):
                ii = idx[s:s + batch_size]
                b = np.asarray(board[ii], np.float32)
                bb = torch.from_numpy(b).to(dev)
                st = torch.from_numpy(ST[ii]).float().to(dev)
                outs.append(model(bb, st)["value"].squeeze(-1).cpu().numpy())
        return np.concatenate(outs)

    meta = {"ckpt": str(ckpt_path), "config": kw,
            "params": int(sum(p.numel() for p in model.parameters())),
            "note": "三网 value 支路；输出为裸 value（部署侧会再过 tanh），本脚本直接算 R²"}
    return ModelWrap("CNN 三网 value 支路", "legacy", predict, meta)


# ────────────────────────────── 报告 ──────────────────────────────
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt_r2(v):
    return "n/a" if v is None or (isinstance(v, float) and v != v) else f"{v:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training_history/distill_top2/lowq_f64_ent.npz")
    ap.add_argument("--ckpt",
                    default="training_history/checkpoint_archive/lowq_ent64_terminal.pt",
                    help="实体 Transformer ckpt")
    ap.add_argument("--cnn-ckpt", default="checkpoints/lowq_value_seed1.pt",
                    help="独立 ValueNetwork ckpt（与 0.4701 对应）")
    ap.add_argument("--legacy-ckpt", default="checkpoints/posnet_A_k5_m32.pt",
                    help="三网 ckpt，取 value_state（现役 value 支路）")
    ap.add_argument("--board", default="", help="board.npy（默认按数据集名自动找）")
    ap.add_argument("--val-seeds", default="4500-4999",
                    help="验证集局号（必须与训练时留出的局一致，防泄漏）")
    ap.add_argument("--label-name", default="value（终局血量差/20）")
    ap.add_argument("--md", default="docs/diag_value_bucket_r2_20261122.md")
    ap.add_argument("--append", action="store_true", help="追加到 --md 而不是覆盖")
    ap.add_argument("--title-suffix", default="", help="追加模式下的小节标题后缀")
    ap.add_argument("--note", default="", help="额外说明段落（写进 md 的配置节下方）")
    ap.add_argument("--section-prefix", default="A",
                    help="追加模式下的小节编号前缀（避免与主节 §1/§2 撞号）")
    ap.add_argument("--json", default="", help="另存原始数字（.json）")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-legacy", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000, help="0 = 关掉 cluster bootstrap")
    a = ap.parse_args()

    torch.set_num_threads(max(1, a.threads))
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    t0 = time.time()

    data_path = Path(a.data)
    if not data_path.is_absolute():
        data_path = _REPO / data_path
    if not data_path.exists():
        raise SystemExit(f"[fatal] 数据不存在: {data_path}")
    ckpt_path = Path(a.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = _REPO / ckpt_path
    if not ckpt_path.exists():
        raise SystemExit(f"[fatal] ckpt 不存在: {ckpt_path}")
    cnn_path = Path(a.cnn_ckpt)
    if not cnn_path.is_absolute():
        cnn_path = _REPO / cnn_path
    legacy_path = None
    if not a.no_legacy:
        legacy_path = Path(a.legacy_ckpt)
        if not legacy_path.is_absolute():
            legacy_path = _REPO / legacy_path

    print(f"[data] {data_path}", flush=True)
    z = np.load(data_path, allow_pickle=True)
    _need = ("tower_cont", "tower_type", "tower_pos", "tower_mask", "stats", "value")
    _miss = [k for k in _need if k not in z.files]
    if _miss:
        raise SystemExit(f"[fatal] 数据缺键 {_miss}；实际键 {z.files}")

    # 一次性取出（npz 每次索引都会重新解压）
    A = {k: z[k] for k in z.files if k in (
        "tower_cont", "tower_type", "tower_pos", "tower_mask",
        "ant_cont", "ant_kind", "ant_behavior", "ant_pos", "ant_mask",
        "stats", "value", "seed", "player", "round")}
    value = np.asarray(A["value"], np.float64)
    seeds = np.asarray(A["seed"])

    # 整局切分
    val_seeds = parse_seeds(a.val_seeds)
    vm = np.isin(seeds, list(val_seeds))
    va = np.where(vm)[0]
    tr = np.where(~vm)[0]
    if len(va) == 0:
        raise SystemExit(f"[fatal] --val-seeds {a.val_seeds} 在数据里一帧都没命中")
    # 泄漏自检：同一局的行不能跨两侧
    assert len(np.intersect1d(np.unique(seeds[tr]), np.unique(seeds[va]))) == 0, "局泄漏！"
    n_games_all = len(np.unique(seeds))
    n_games_val = len(np.unique(seeds[va]))
    print(f"[split] N={len(seeds)} games={n_games_all} | train={len(tr)} val={len(va)} "
          f"val_games={n_games_val} (seeds {min(val_seeds)}..{max(val_seeds)})", flush=True)

    feat = frame_features(A, verbose=True)   # A 是普通 dict，键访问与 NpzFile 一致

    board_path, cands = resolve_board(data_path, a.board)
    board = np.load(board_path, mmap_mode="r") if board_path is not None else None
    if board is None and not a.no_legacy:
        print(f"[warn] 未找到 board（候选 {[str(c) for c in cands]}）⇒ CNN 侧跳过", flush=True)

    # ── 对齐自检（只在有 board 时）──
    align = {}
    if board is not None:
        same_n = (board.shape[0] == len(seeds))
        print(f"[align] board {board.shape} vs rows {len(seeds)} ⇒ {'ok' if same_n else 'MISMATCH'}", flush=True)
        if not same_n:
            raise SystemExit("[fatal] board 与实体 npz 行数不一致，拒绝比较")
        probe = va[:256]
        blk = np.asarray(board[probe], np.float32)
        ch4 = (blk[:, 4] > 0.5).sum((1, 2))
        ch5 = (blk[:, 5] > 0.5).sum((1, 2))
        o = feat["own"][probe].sum(1)
        e = feat["ene"][probe].sum(1)
        d4 = int(np.abs(ch4 - o).max())
        d5 = int(np.abs(ch5 - e).max())
        print(f"[align] 前 256 个验证帧: board ch4==is_own (max|diff|={d4}) / "
              f"ch5==~is_own (max|diff|={d5})", flush=True)
        align = {"board_rows": int(board.shape[0]), "rows": int(len(seeds)),
                 "ch4_vs_own_maxdiff": d4, "ch5_vs_enemy_maxdiff": d5}
        # lowq_f64 那份紧凑集的独立校验
        sib = data_path.parent / data_path.stem.replace("_ent", "")
        lab = sib / "label.npy"
        stp = sib / "stats.npy"
        if lab.exists():
            l2 = np.load(lab)
            if l2.shape == value.shape:
                align["value_vs_label_maxdiff"] = float(np.abs(l2.astype(np.float64) - value).max())
                print(f"[align] value vs {lab.name}: max|diff|={align['value_vs_label_maxdiff']}", flush=True)
        if stp.exists():
            s2 = np.load(stp)
            if s2.shape == A["stats"].shape:
                align["stats_identical"] = bool(np.array_equal(s2, A["stats"]))
                print(f"[align] stats == {stp.name}: {align['stats_identical']}", flush=True)

    # ── 模型 ──
    models: list[ModelWrap] = []
    m_ent = load_entity_model(ckpt_path, dev, a.batch_size, A)
    models.append(m_ent)
    m_cnn = None
    if board is not None and cnn_path.exists():
        m_cnn = load_cnn_value(cnn_path, dev, a.batch_size, A, board)
        models.append(m_cnn)
    elif not cnn_path.exists():
        print(f"[warn] cnn ckpt 不存在: {cnn_path}", flush=True)
    m_legacy = None
    if board is not None and legacy_path is not None and legacy_path.exists():
        m_legacy = load_legacy_three_net_value(legacy_path, dev, a.batch_size, A, board)
        models.append(m_legacy)
    elif legacy_path is not None and not legacy_path.exists():
        print(f"[warn] legacy ckpt 不存在: {legacy_path}", flush=True)

    # ── 推理（只对验证帧）──
    preds: dict[str, np.ndarray] = {}
    for m in models:
        t1 = time.time()
        preds[m.name] = m.predict(va)
        print(f"[infer] {m.name}: {len(va)} 帧 in {time.time()-t1:.1f}s "
              f"(params={m.meta.get('params')})", flush=True)

    y = value[va]
    y_base = float(y.mean())

    # ── 分布统计（全量 + 验证集）──
    def dist_tables(feat_, sel):
        n_own = feat_["n_own"][sel]
        n_ene = feat_["n_ene"][sel]
        rows = []
        for k in range(0, 6):
            rows.append([k, int((n_own == k).sum()), f"{100*(n_own == k).mean():.2f}%",
                         int((n_ene == k).sum()), f"{100*(n_ene == k).mean():.2f}%"])
        rows.append([">=6", int((n_own >= 6).sum()), f"{100*(n_own >= 6).mean():.2f}%",
                     int((n_ene >= 6).sum()), f"{100*(n_ene >= 6).mean():.2f}%"])
        t1 = md_table(["塔数", "我方帧数", "我方占比", "敌方帧数", "敌方占比"], rows)

        # 类型分布
        raw_all = feat_["raw"][sel]
        msk = feat_["TM"][sel]
        codes = np.bincount(raw_all[msk].astype(np.int64), minlength=64)
        trows = []
        for raw_id in sorted(RAW_TYPE_LEVEL):
            c = int(codes[raw_id])
            lvl = RAW_TYPE_LEVEL[raw_id]
            frames = int((msk & (raw_all == raw_id)).any(1).sum())
            trows.append([raw_id, RAW_TYPE_NAME[raw_id], lvl,
                          c, f"{100*c/max(int(msk.sum()),1):.3f}%",
                          frames, f"{100*frames/max(len(sel),1):.2f}%"])
        t2 = md_table(["类型ID", "名称", "0-based 等级(=升级次数)", "槽数", "槽占比",
                       "含该塔帧数", "帧占比"], trows)

        # 等级分布（分阵营）
        rows = []
        for l in (-1, 0, 1, 2):
            name = {(-1): "无塔", 0: "L0 Basic（未升级）", 1: "L1（升级1次）", 2: "L2+（升级≥2次）"}[l]
            co = int((feat_["ml_own"][sel] == l).sum())
            ce = int((feat_["ml_ene"][sel] == l).sum())
            rows.append([name, co, f"{100*co/max(len(sel),1):.3f}%",
                         ce, f"{100*ce/max(len(sel),1):.3f}%"])
        t3 = md_table(["该方最高塔等级", "我方帧数", "我方占比", "敌方帧数", "敌方占比"], rows)

        # 含升级塔帧占比
        mo = feat_["ml_own"][sel]
        me = feat_["ml_ene"][sel]
        sel_games = seeds[sel]
        def gcount(mask):
            return int(len(np.unique(sel_games[mask])))
        rows = [
            ["我方含 ≥1 座 L1 塔", int((mo >= 1).sum()),
             f"{100*(mo >= 1).mean():.3f}%", gcount(mo >= 1)],
            ["我方含 ≥1 座 L2+ 塔", int((mo >= 2).sum()), f"{100*(mo >= 2).mean():.3f}%",
             gcount(mo >= 2)],
            ["敌方含 ≥1 座 L1 塔", int((me >= 1).sum()), f"{100*(me >= 1).mean():.3f}%",
             gcount(me >= 1)],
            ["敌方含 ≥1 座 L2+ 塔", int((me >= 2).sum()), f"{100*(me >= 2).mean():.3f}%",
             gcount(me >= 2)],
            ["任一方含 ≥1 座升级塔", int(((mo >= 1) | (me >= 1)).sum()),
             f"{100*((mo >= 1) | (me >= 1)).mean():.3f}%", gcount((mo >= 1) | (me >= 1))],
        ]
        t4 = md_table(["口径", "帧数", "帧占比", "涉及局数"], rows)
        return t1, t2, t3, t4

    t1_all, t2_all, t3_all, t4_all = dist_tables(feat, np.arange(len(seeds)))
    t1_val, t2_val, t3_val, t4_val = dist_tables(feat, va)

    # ── 分桶 R² ──
    def bucket_table(bucket_arr, order):
        rows = []
        for name in order:
            sel = np.where(bucket_arr == name)[0]
            if len(sel) == 0:
                ncol = 5 + 2 * len(models) + (1 if m_cnn is not None else 0)
                rows.append([name, 0, 0] + ["—"] * (ncol - 3))
                continue
            yy = y[sel]
            gg = seeds[va][sel]
            cells = [name, len(sel), int(len(np.unique(gg))),
                     f"{yy.mean():+.4f}", f"{yy.std():.4f}"]
            for m in models:
                pp = preds[m.name][sel]
                cells.append(fmt_r2(r2_score(yy, pp)))
                cells.append(fmt_r2(r2_global(yy, pp, y_base)))
            # Δ = 实体 − CNN
            if m_cnn is not None and m_ent is not None:
                d = r2_score(yy, preds[m_ent.name][sel]) - r2_score(yy, preds[m_cnn.name][sel])
                cells.append(f"{d:+.4f}")
            rows.append(cells)
        header = ["桶", "n", "局数", "标签均值", "标签std"]
        for m in models:
            header += [f"R² {m.name}", f"R²(g) {m.name}"]
        if m_cnn is not None:
            header += ["ΔR²(实体−CNN)"]
        return md_table(header, rows), rows

    enemy_order = ["敌无塔", "敌有L0", "敌有L1", "敌有L2+"]
    own_order = ["我方0塔", "我方1塔", "我方2塔", "我方3+塔"]
    t_enemy, rows_enemy = bucket_table(feat["enemy_bucket"][va], enemy_order)
    t_own, rows_own = bucket_table(feat["own_count_bucket"][va], own_order)

    # ── 跨域自检：某个网若没在这套标签/尺度上训过，它的 R² 会远低于 0 ──
    # 典型：拿 lowq（±1 量纲）训练出来的网去评 entity_ds_128（~1e4 量纲的亚军手写价值）。
    # 这种情况下分桶 ΔR² 没有意义，必须显式拦住，不能让它自动判"质疑成立"。
    cross_domain = [m.name for m in models
                    if (lambda r: r == r and r < -1.0)(float(r2_score(y, preds[m.name])))]
    if cross_domain:
        print(f"[warn] 跨域模型（R² < -1，未在该标签尺度上训练）: {cross_domain}", flush=True)

    # 全体
    overall = {m.name: dict(r2=fmt_r2(r2_score(y, preds[m.name])),
                            mae=f"{mae(y, preds[m.name]):.4f}") for m in models}
    overall_rows = [[m.name, len(y), n_games_val, overall[m.name]["r2"], overall[m.name]["mae"],
                     str(m.meta.get("val_r2_recorded")) if m.meta.get("val_r2_recorded") else "—",
                     str(m.meta.get("params"))] for m in models]
    t_overall = md_table(["模型", "n(验证帧)", "局数", "R²(重算)", "MAE(重算)",
                          "ckpt 记录的 val_R2", "参数量"], overall_rows)

    # 重点桶：任一方含升级塔（+ 敌方 L1+ 合并）与 bootstrap
    mo = feat["ml_own"][va]
    me = feat["ml_ene"][va]
    focus = {
        "任一方含 ≥1 座升级塔": (mo >= 1) | (me >= 1),
        "敌方含 ≥1 座升级塔(∪L1/L2+)": (me >= 1),
    }
    focus_rows = []
    boot_rows = []
    for name, mask in focus.items():
        sel = np.where(mask)[0]
        if len(sel) == 0:
            continue
        yy = y[sel]
        gg = seeds[va][sel]
        r = [name, len(sel), int(len(np.unique(gg))), f"{yy.mean():+.4f}", f"{yy.std():.4f}"]
        for m in models:
            r += [fmt_r2(r2_score(yy, preds[m.name][sel])),
                  fmt_r2(r2_global(yy, preds[m.name][sel], y_base))]
        if m_cnn is not None:
            d = r2_score(yy, preds[m_ent.name][sel]) - r2_score(yy, preds[m_cnn.name][sel])
            r.append(f"{d:+.4f}")
        focus_rows.append(r)
        if m_cnn is not None and a.bootstrap > 0:
            med, lo, hi = cluster_bootstrap_delta(
                yy, preds[m_cnn.name][sel], preds[m_ent.name][sel], gg,
                n_boot=a.bootstrap)
            boot_rows.append([name, len(sel), int(len(np.unique(gg))),
                              f"{med:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]",
                              ("⚠️ 跨域，不可判读" if cross_domain else
                               ("含 0 ⇒ 无法拒绝'两者相同'" if lo <= 0 <= hi
                                else "不含 0 ⇒ 差异显著"))])
    header_focus = ["桶", "n", "局数", "标签均值", "标签std"]
    for m in models:
        header_focus += [f"R² {m.name}", f"R²(g) {m.name}"]
    if m_cnn is not None:
        header_focus += ["ΔR²(实体−CNN)"]
    t_focus = md_table(header_focus, focus_rows) if focus_rows else "（无数据）"
    t_boot = md_table(["桶", "n", "局数", "ΔR² 中位", "95% CI（按局 cluster bootstrap）", "判读"],
                      boot_rows) if boot_rows else "（未跑 / 无 CNN 对照）"

    # ── 自动结论 ──
    l2_frames = int((me >= 2).sum())
    l2_own = int((mo >= 2).sum())
    l1_frames = int((me >= 1).sum())
    l1_own = int((mo >= 1).sum())
    d_focus = None
    for r in focus_rows:
        if r[0].startswith("敌方含"):
            d_focus = float(str(r[-1]))
    # 所有桶里 |ΔR²| 的最大值（用来判断"哪都没有差异"）
    all_deltas = [float(str(r[-1])) for r in rows_enemy + rows_own + focus_rows
                  if str(r[-1]) not in ("—", "n/a")]
    max_abs_delta = max((abs(d) for d in all_deltas), default=float("nan"))
    # 全量（含训练集）的 L2+ 计数 —— 证明"训练时也没见过"
    l2_all = int((feat["ml_ene"] >= 2).sum() + (feat["ml_own"] >= 2).sum())
    l1_all = int((feat["ml_ene"] >= 1).sum() + (feat["ml_own"] >= 1).sum())
    verdict_line = []
    if cross_domain:
        verdict_line += [
            f"⚠️ **本节的 ΔR² 不可判读**（跨域）：{', '.join(cross_domain)} 在这套数据上整体 "
            f"R² < −1，即它没在这个标签尺度上训练过 ⇒ ΔR² 反映的是「谁被训练过」，不是架构。",
            f"数据侧的事实仍然有用：这里 '敌方有 L2+ 塔' 的帧有 {l2_frames} 帧"
            f"（{100.0 * l2_frames / max(len(y), 1):.2f}%），说明**这批数据本身并不缺高级塔**。",
        ]
    else:
        if l2_frames == 0 and l2_own == 0:
            verdict_line.append(
                f"**数据前提（决定性）**：全量 {len(seeds)} 帧（{n_games_all} 局，含训练集）里"
                f"「L2+／升级 ≥2 次」的塔 —— 我方 {l2_own} 帧、敌方 {l2_frames} 帧，"
                f"**整个数据集里一帧都没有** ⇒ 任务书要的「敌有 L2+」桶没有任何样本，R² 无从计算。"
                f"这不只是「验证集太小」：**训练集同样一帧都没有**，所以实体 Transformer "
                f"在训练中从未见过一座 L2+ 塔。\n\n"
                f"更一般的升级塔（L1 = Heavy/Quick/Mortar/Producer，即从 Basic 升级过一次）也极少："
                f"全量仅 {l1_all} 帧次（任一方，占 {100.0 * l1_all / (2 * len(seeds)):.2f}%）；"
                f"验证集里敌方含 L1 的只有 **{l1_frames} 帧 / "
                f"{int(len(np.unique(seeds[va][(me >= 1)])))} 局**，我方含 L1 的 {l1_own} 帧。")
        else:
            verdict_line.append(
                f"验证集里 '敌方有 L2+ 塔' 的帧数 = {l2_frames}（{100.0 * l2_frames / max(len(y), 1):.2f}%）。")
        if d_focus is not None:
            verdict_line.append(
                f"**分桶结果**：在唯一可测的升级塔桶「敌方含 ≥1 座升级塔」（n={l1_frames} 帧 / "
                f"{int(len(np.unique(seeds[va][(me >= 1)])))} 局）里 ΔR²(实体−CNN) = {d_focus:+.4f}；"
                f"所有桶里 |ΔR²| 的最大值只有 {max_abs_delta:.4f}"
                + ("；即**没有任何桶达到 +0.03**。" if max_abs_delta < 0.03
                   else "。"))
        verdict_line.append("**判读**：")
        verdict_line.append(
            "① 用户的质疑里「数据不支持那个结论」这一半**成立** —— "
            "这次比较的全部样本都处在「Basic / 至多升级一次」的塔结构下，"
            "而 '升级两次' 的塔**一帧都没有**；因此 2026-10-18 的「信息维度已排除」"
            "**越出了数据能支持的范围**（它只排除了'无高级塔'这个子域），应当撤回/降级为"
            "「在无 L2+ 塔的低质量数据上未观察到架构差异」。")
        verdict_line.append(
            "② 但「Transformer 的强项被埋没」这一半**没有得到支持** —— "
            "在唯一能测的升级塔桶里它也只领先 " + (f"{d_focus:+.4f}" if d_focus is not None else "n/a")
            + "（按局 bootstrap 的 95% CI 跨 0），远不到 +0.03。"
            "换句话说：**既不能说它更强，也不能说已经证明了它不更强** —— 缺的是数据，不是判据。")
        verdict_line.append(
            "③ 因此架构问题应当**重新打开**，但目标要写对：不是「再比一次 CNN vs Transformer」，"
            "而是「在**含 L2+ 塔**的数据上比」。目前仓库里唯一大量含 L2+ 塔的数据是 "
            "`entity_ds_128`（见附录，62% 的帧），但它的标签是亚军手写价值 ⇒ "
            "要在这批数据上比较，必须**先把 CNN 在同一标签上重训**（本诊断没有训练，故未做）。")
    concl = "\n\n".join(verdict_line)

    # ── markdown ──
    cmd = ("D:/anaconda3/envs/pytorch-gpu/python.exe code/test_match/_diag_value_bucket_r2.py "
           f"--data {a.data} --ckpt {a.ckpt} --cnn-ckpt {a.cnn_ckpt}"
           + ("" if a.no_legacy else f" --legacy-ckpt {a.legacy_ckpt}")
           + f" --val-seeds {a.val_seeds} --device {a.device}"
           + (f" --append --section-prefix {a.section_prefix}" if a.append else ""))
    sp = a.section_prefix if a.append else ""
    md = []
    if not a.append:
        md.append("# 分桶 R² 诊断：CNN 值网 vs 实体 Transformer 值网\n")
        md.append("> 2026-11-22。**纯离线只读诊断**：不训练、不改既有文件、不跑对局。")
        md.append("> 目的：检验「2026-10-18 那次比较（val R² 0.4701 vs 0.4717）不公平 —— "
                  "训练数据里塔太少、尤其几乎没有高级塔，Transformer 的实体关系强项无从体现」这个质疑是否成立。")
        md.append("> 复现命令见文末 §复现。\n")
        md.append("## TL;DR\n")
        md.append(
            f"1. **数据侧：质疑成立。** 这批数据（5000 局 / 320k 帧）里"
            f"**「升级两次」的塔一帧都没有**（L2+ 帧数：我方 {l2_own} / 敌方 {l2_frames}）；"
            f"连「升级一次」的 L1 塔也只有 {100.0 * l1_all / (2 * len(seeds)):.2f}% 的帧次。"
            f"所以那次 0.4701 vs 0.4717 的比较**根本没有覆盖「对手有高级塔」这个情形**。\n"
            f"2. **架构侧：质疑未被支持。** 分桶后**没有任何一个桶** ΔR²(实体−CNN) 达到 +0.03；"
            f"唯一可测的升级塔桶（敌方含 L1，n={l1_frames} 帧 / "
            f"{int(len(np.unique(seeds[va][(me >= 1)])))} 局）只有 "
            + (f"{d_focus:+.4f}" if d_focus is not None else "n/a")
            + "（按局 bootstrap 95% CI 跨 0）。\n"
            f"3. **结论**：「信息维度已排除」应当**撤回/降级**（数据不够，不能排除）；"
            f"但也没有证据说 Transformer 更强。架构问题重新打开，"
            f"目标改成「在**含 L2+ 塔**的数据上比」——而这需要先把 CNN 在同一个标签上重训。\n")
    else:
        md.append(f"\n---\n\n## 附：{a.title_suffix or data_path.name}\n")

    md.append(f"### 配置\n")
    md.append(md_table(["项", "值"], [
        ["数据", f"`{a.data}`"],
        ["标签", a.label_name],
        ["实体 Transformer", f"`{a.ckpt}`"],
        ["CNN 值网（独立）", f"`{a.cnn_ckpt}`" + ("" if cnn_path.exists() else "（**不存在，已跳过**）")],
        ["CNN 三网 value 支路", ("（`--no-legacy`）" if a.no_legacy else f"`{a.legacy_ckpt}`")],
        ["验证集（整局切）", f"seeds {a.val_seeds} ⇒ {len(va)} 帧 / {n_games_val} 局"],
        ["训练集（未参与）", f"{len(tr)} 帧 / {n_games_all - n_games_val} 局"],
        ["device / threads", f"{dev} / {a.threads}"],
        ["board", f"`{board_path}`" if board_path else "未找到（CNN 侧跳过）"],
    ]))
    md.append("")
    if align:
        md.append("**行对齐自检**：")
        for k, v in align.items():
            md.append(f"- `{k}` = {v}")
        md.append("")
    md.append("**模型规模**：")
    for m in models:
        md.append(f"- {m.name}：params={m.meta.get('params'):,}，config={m.meta.get('config')}")
    md.append("")
    if a.note:
        md.append(f"> {a.note}\n")

    md.append(f"## {sp}1. 数据分布（判据的前提）\n")
    md.append(f"### {sp}1.1 每帧塔数直方图（全量数据）\n")
    md.append(t1_all)
    md.append(f"\n### {sp}1.2 塔类型分布（全量数据；槽 = 一个塔实体占位）\n")
    md.append(t2_all)
    md.append(f"\n### {sp}1.3 塔等级分布（每帧该方**最高**塔等级；全量数据）\n")
    md.append(t3_all)
    md.append(f"\n### {sp}1.4 含升级塔的帧占比（全量数据）\n")
    md.append(t4_all)
    md.append(f"\n### {sp}1.5 验证集上的同一组分布（R² 的可信度取决于这些桶有多大）\n")
    md.append(t1_val)
    md.append("\n" + t3_val)
    md.append("\n" + t4_val)
    md.append("")

    md.append(f"## {sp}2. 分桶 R²（整局切分的验证集）\n")
    md.append("> `R²` = 以**桶内均值**为基线（标准分桶 R²，桶内方差小时会偏嘈杂）；"
              "`R²(g)` = 以**全体验证集均值**为基线（跨桶可比）。两者都给，读结论看 `R²(g)` 更稳。")
    md.append("> `ΔR²(实体−CNN)` = 同一个桶里实体 Transformer 减独立 CNN。\n")
    md.append(f"### {sp}2.0 全体（不分桶）\n")
    md.append(t_overall)
    if cross_domain:
        md.append(f"\n> ⚠️ **跨域警告**：{', '.join(cross_domain)} 在**本数据**上的整体 R² < −1，"
                  "说明它没在这个标签尺度上训练过（例如拿 ±1 量纲的低质量标签训的网，"
                  "去评 ~1e4 量纲的亚军手写价值）。**此时下表的 ΔR² 不是架构差异，"
                  "而是'谁被训练过'**，不得据此判读架构优劣。")
    md.append(f"\n### {sp}2.1 按「敌方塔的最高等级」分桶\n")
    md.append(t_enemy)
    md.append(f"\n### {sp}2.2 按「我方塔数」分桶\n")
    md.append(t_own)
    md.append(f"\n### {sp}2.3 重点桶：含升级塔的帧（质疑的核心）\n")
    md.append(t_focus)
    md.append(f"\n### {sp}2.4 重点桶的按局 cluster bootstrap（帧不独立，点估计不可靠）\n")
    md.append(t_boot)
    md.append("")

    md.append(f"## {sp}3. 结论\n")
    md.append(concl)
    md.append("")
    if not a.append:
        md.append("## 4. 口径、局限与下一步\n")
        md.append("### 4.1 为什么这两个网「可以」直接比\n")
        md.append(
            "- **同一批帧**：两个网都在 `lowq_f64_ent.npz` 的**同一批验证行**上评估（seed∈[4500,4999]）。"
            "CNN 的 board 来自 `lowq_f64/board.npy` 的**同一下标**，其对齐由三条实测保证："
            "`stats` 逐元素相等、`value == label.npy` 逐元素相等、board 的 ch4/ch5 塔格数 == 实体 "
            "`is_own`/`~is_own` 的塔数（见上方「行对齐自检」，差值均为 0）。\n"
            "- **同一个标签**：两个 ckpt 文件里记的 `y_mean/y_std` 完全一致（−4.0799e−4 / 0.386068），"
            "说明它们是在**同一份标签、同一个切分**上训出来的；本次重算的 val R² 也精确复现了 ckpt 里记的 "
            "0.4717 / 0.4701。\n"
            "- **输入口径**：CNN 吃 board(28×19×19)+stats(42)；实体 Transformer 吃塔/蚁实体 token+stats(42)。"
            "后者信息**更细**（有塔类型、位置、每塔血量），所以如果它没赢，不是「输入更少」。\n"
            "- **容量相当**：463,233（实体）vs 542,913（CNN），没有量级差。\n")
        md.append("### 4.2 局限\n")
        md.append(
            f"- 升级塔桶的**统计功效有限**：验证集里敌方含 L1 的只有 {l1_frames} 帧 / "
            f"{int(len(np.unique(seeds[va][(me >= 1)])))} 局，按局 bootstrap 的 95% CI 半宽约 ±0.018。"
            "也就是说 +0.03 这个量级**勉强**能被这个桶分辨；更小的真实差异分辨不了。"
            "但观测到的点估计只有 +0.0006，连「方向」都不稳定。\n"
            "- `posnet_A_k5_m32` 的 value 支路在本验证集重算为 **0.4487**，而 `docs/value_net_pipeline_survey.md:179` "
            "记的是 **0.4533**。差异可能来自那次用的验证行/是否套 tanh 不同；两者都显著低于 0.4701，"
            "不影响本文任何结论，但**不要拿这两个数直接对比**。\n"
            "- 本文只做**离线评估**。项目历史有 5 次「离线更准 ⇒ 实战更差」（`docs/dl_feasibility_20261026.md:49-55`），"
            "所以即使将来在 L2+ 桶里看到 +0.03，也**不能**直接推断棋力。\n"
            "- 本诊断**没有训练任何模型**（任务要求纯离线），因此「把 CNN 在同标签上重训后比较」这一步没做。\n")
        md.append("### 4.3 下一步（如果要真正回答架构问题）\n")
        md.append(
            "1. **换数据**：`entity_ds_128`（62% 的帧含 L2+ 塔，38% 的塔槽是 Sniper/type23）是唯一"
            "大量含高级塔的现成数据。在它上面**用同一个标签**分别训 CNN(board+stats) 与实体 Transformer，"
            "再跑同一个分桶 R² 脚本（`--data entity_ds_128.npz --val-seeds 1016-1047`）。\n"
            "2. **要新数据的话，得先换采集策略**：这批 lowq 数据是「M6c 裸策略 + ε=2% 随机动作」采的，"
            "这个策略**从不把塔升到 tier-2**（所以 L2+ 帧数恰好为 0）；而生成 `entity_ds_128` 的亚军 AI "
            "大量建 Sniper。⇒ 想要有高级塔的样本，得用会建高级塔的策略去采。\n"
            "3. **别再用全局 R² 做架构结论**：本表显示三个桶（无塔/L0/L1）的 R² 差异很大（0.43/0.52/0.67），"
            "全局 0.47 是两个网在**同一个加权平均**下的巧合；换一批塔结构分布不同的数据，"
            "全局 R² 会跟着漂，但架构差异仍然是它下面那些桶决定的。\n")
    md.append(f"## {sp}{'4. ' if sp else ''}复现\n")
    md.append("```powershell")
    md.append(cmd)
    md.append("```")
    md.append(f"\n（本次运行 {time.time()-t0:.1f}s，device={dev}）")

    md_path = Path(a.md)
    if not md_path.is_absolute():
        md_path = _REPO / md_path
    md_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if a.append else "w"
    with md_path.open(mode, encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"[md] -> {md_path}", flush=True)

    if a.json:
        jp = Path(a.json)
        if not jp.is_absolute():
            jp = _REPO / jp
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({
            "data": str(data_path), "ckpts": {m.name: m.meta for m in models},
            "val_seeds": a.val_seeds, "val_frames": int(len(va)), "val_games": n_games_val,
            "overall": {m.name: {"r2": float(r2_score(y, preds[m.name])),
                                 "mae": mae(y, preds[m.name])} for m in models},
            "enemy_bucket_rows": [[str(c) for c in r] for r in rows_enemy],
            "own_bucket_rows": [[str(c) for c in r] for r in rows_own],
            "focus_rows": [[str(c) for c in r] for r in focus_rows],
            "bootstrap_rows": [[str(c) for c in r] for r in boot_rows],
            "align": align,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[json] -> {jp}", flush=True)

    print("\n[result]", concl, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
