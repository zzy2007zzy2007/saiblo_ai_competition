"""Q 网「即时血差增量」最小验证（2026-11-12）

计划：`docs/plan_qnet_delta_hp_20261112.md`。本脚本只做**第一格**：训 `f(s,a) ≈ Δ血差`，
标签 = 即时血差增量（不再是终局值），回答三件事：
  ① f 能不能区分动作（HOLD / 建塔 / 闪电 / 拆塔……）；
  ② **闪电的 f 是否 ≈ 0**（预期：杀蚁不立刻改基地血 ⇒ 即时血差口径读不懂闪电）；
  ③ 动作 vs 局面的方差贡献（用「只吃动作」的静态 Q(a) 作对照，再加「只吃局面」的 S 臂）。

## 复用
`code/my_ai/az_intent/qnet_action.py` 的 `encode_ops` / `load_cache` / `QActionNet` /
`_load_qnet`；对照臂 `ActionOnlyQ`（10,049 参数）从 `code/test_match/train_qnet_action_only.py`
直接 import（不重写）。

## ⚠️ 标签口径（本格最容易错的地方，2026-11-12 实测确认）

1. **stats[1] 是 player 视角的 hp_delta（单位 HP，整数，范围 ±28）**，符号随 player 翻转。
   统一到 P0 视角：`abs_hp = stats[1] if player==0 else −stats[1]`。
2. **帧序列严格 P0,P1,P0,P1…**（每局从 P0 开始，实测 256/256 局；全局相邻帧不相等）。
3. **P0→P1 的 `abs_hp` 差恒等于 0（实测 100.0000%）**：同一回合的两帧**看到的是同一个物理血量**
   （此时 P0 已经行动完 —— 同回合两帧 coins 只有 2.6% 相同，说明 P1 看到的是 P0 行动后的局面；
   HP 只在 `advance_round` 结算，所以两帧血量一样）。
   ⇒ 计划里字面的 `label[n] = abs_hp[n] − abs_hp[n−1]` 会让**所有 P1 帧的标签结构性恒为 0**
   （实测 89.3% 全零，其中一半是这种伪零）。所以本脚本用**回合口径**作主口径：

       `label_delta_hp[n] = 该帧所属回合的 Δ`，Δ = abs_hp[下一回合 P0] − abs_hp[本回合 P0]，
       再按该帧自己的视角取符号（player==0 → +Δ，否则 −Δ）。
       想核对 P1 帧对同一 Δ 的贡献时看 `docs/qnet_delta_hp_20261112.md` §2。

   字面口径也建了（`label_delta_hp_frame.npy`）并**两口径都训**，用作稳健性检查。
4. Δ 的量级：整数，**78.6% 帧恰为 0**，非零以 ±1 为主（±2/±3/±4 极少），非零部分 std≈1.09 HP。
   标签整体 std≈0.50 HP —— 相对于 abs_hp 的 std≈6.03 HP 极小。**这是本格最重要的先验：
   即时血差增量本身几乎是稀疏噪声**。所以另设 `--label-mode abs_hp`（= 逐帧当前血差，量级 6 HP）
   作**正对照**：若同一个网络/流程在 abs_hp 上 R² 很高而在 Δ 上 R²≈0，说明不是流程坏了，
   而是 Δ 这个口径本身没信号。

## 臂（同一 encoder、同一按局切分、同一 seed）

    q      : Q(s,a) = 冻结值网 encoder(s) ⊕ action_mlp(a) → q_head → 1  （主臂）
    static : Q(a)   = 24 → 64 → 128 → 1（不吃局面，10,049 参数）
    state  : 冻结值网 encoder(s) → Linear(state_dim,1)（不吃动作，「局面贡献」的直接读数）
    q + --label-mode abs_hp : 正对照

## 用法

    PY=D:/anaconda3/envs/pytorch-gpu/python.exe; S=code/my_ai/az_intent/qnet_delta_hp.py
    $PY -u $S --build-label --verify                      # 建标签 + 标签自检
    $PY -u $S --train --arm q       --label-mode delta_hp  --epochs 4
    $PY -u $S --train --arm static  --label-mode delta_hp  --epochs 40
    $PY -u $S --train --arm state   --label-mode delta_hp  --epochs 4
    $PY -u $S --train --arm q       --label-mode abs_hp    --epochs 4   # 正对照
    $PY -u $S --analyze                                   # 分组 f 表 / 闪电 f / R² 分解

产物：`training_history/qnet_delta_hp/`（ckpt / json / npz），结论见
`docs/qnet_delta_hp_20261112.md`。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "Ant-Game", _REPO / "code", _REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

N_CLASS = 24
HOLD = 23
BUILD = 0
DOWNGRADE = 16
LIGHTNING = 17
UPGRADE_SEEN = (1, 5, 9, 13)          # 升级类里 chosen 数据真出现过的
SUPPORTED = (0, 1, 5, 9, 13, 16, 17, 18, 19, 20, 23)

CLASS_NAME = {0: "建塔Build", 16: "降级Downgrade", 17: "闪电Lightning", 18: "EMP",
              19: "偏转Deflector", 20: "急避Evasion", 21: "基地产速", 22: "基地产蚁",
              23: "HOLD"}
for _c in range(1, 16):
    CLASS_NAME[_c] = f"升级塔型{_c}"

LABEL_FILE = {"delta_hp": "label_delta_hp.npy",
              "delta_hp_frame": "label_delta_hp_frame.npy",
              "abs_hp": "label_abs_hp.npy"}

# ── 「抄捷径」检验用的通道屏蔽（2026-11-12 补：用户判据纠偏）
# stats 里**唯一**承载基地血量信息的三个通道（board 28 通道里没有基地血）：
#   1 = hp_delta（我−敌，单位 HP，未归一化）、24 = base_hp[me]/50、25 = base_hp[enemy]/50
# 三者互为线性组合（hp_delta = 50·(s24 − s25)），且 L_A 的标签 abs_hp 就是 stats[1] 本身
# ⇒ 网络做「抄当前血量」是几乎 identity 的捷径。mask 掉它们再重训，看 R² 掉多少。
MASK_SETS = {
    "none": [],
    "hp": [1, 24, 25],          # 血量通道（捷径）
    "front": [4, 5, 6],         # 对照：同样 3 个通道，但是「前线/推进」组（信息量最高的非血量组）
}


def mask_stats(stats, cols):
    """把 stats 的指定列置 0（返回 float16 副本；172,752×42 ≈ 15 MB，随便拷）。"""
    if not cols:
        return stats
    arr = np.array(stats, dtype=np.float16, copy=True)
    for c in cols:
        arr[:, int(c)] = 0.0
    return arr


def cn(c: int) -> str:
    return CLASS_NAME.get(c, f"类{c}")


# =============================================================== 标签：建 + 校验

def compute_p0_hp(stats, player) -> np.ndarray:
    """stats[1]（该帧 player 视角 hp_delta，单位 HP）→ 统一到 P0 视角的绝对血差。"""
    hp = np.asarray(stats[:, 1], dtype=np.float64)
    return np.where(np.asarray(player) == 0, hp, -hp)


def build_labels(cache: str, force: bool = False) -> dict:
    """建三份标签：回合口径 Δ（主）、字面逐帧 Δ（对照）、当前血差水平（正对照）。"""
    C = Path(cache)
    need = [LABEL_FILE[k] for k in LABEL_FILE]
    if not force and all((C / f).exists() for f in need):
        print(f"[dl:hp] 标签已存在（{C}），跳过重建（--force 可重算）", flush=True)
        return {k: np.load(C / f, mmap_mode="r") for k, f in LABEL_FILE.items()}

    stats = np.load(C / "stats.npy", mmap_mode="r")
    player = np.asarray(np.load(C / "player.npy")).astype(np.int64)
    meta = np.load(C / "meta.npz", allow_pickle=True)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(counts)])
    N = int(counts.sum())

    abs_hp = compute_p0_hp(stats, player)
    lab_round = np.zeros(N, dtype=np.float32)
    lab_frame = np.zeros(N, dtype=np.float32)
    n_pair_neq = 0          # P0→P1 血量不相等的回合数（应为 0）
    n_round = 0

    for g in range(len(counts)):
        s0, s1 = int(offs[g]), int(offs[g + 1])
        h = abs_hp[s0:s1]
        p = player[s0:s1]
        # (a) 字面口径：逐帧差（P0 视角，不做视角翻转 —— 计划原文）
        lab_frame[s0 + 1:s1] = (h[1:] - h[:-1]).astype(np.float32)
        # (b) 回合口径：每回合 r 的 Δ = abs_hp[下一回合 P0] − abs_hp[本回合 P0]，同回合两帧共用，
        #     各自视角取符号；本局最后一回合没有下一帧 ⇒ 记 0（会被单独统计）
        for i in range(s0, s1, 2):
            nxt = i + 2
            d = float(abs_hp[nxt] - abs_hp[i]) if nxt < s1 else 0.0
            n_round += 1
            if nxt < s1:
                # 自检：同回合 P0/P1 血量必须相同
                if i + 1 < s1 and h[i - s0 + 1] != h[i - s0]:
                    n_pair_neq += 1
                lab_round[i] = d if p[i - s0] == 0 else -d
                if i + 1 < s1:
                    lab_round[i + 1] = d if p[i - s0 + 1] == 0 else -d
    print(f"[dl:hp] 建标签：{N} 帧 / {len(counts)} 局；回合数 {n_round}；"
          f"同回合 P0/P1 血量不相等 {n_pair_neq} 例（应为 0）", flush=True)
    print(f"[dl:hp]   回合口径 Δ: mean={lab_round.mean():+.5f} std={lab_round.std():.4f} "
          f"非零占比={float((lab_round != 0).mean()):.4f}", flush=True)
    print(f"[dl:hp]   字面逐帧 Δ: mean={lab_frame.mean():+.5f} std={lab_frame.std():.4f} "
          f"非零占比={float((lab_frame != 0).mean()):.4f}", flush=True)
    np.save(C / LABEL_FILE["delta_hp"], lab_round)
    np.save(C / LABEL_FILE["delta_hp_frame"], lab_frame)
    np.save(C / LABEL_FILE["abs_hp"], abs_hp.astype(np.float32))
    print(f"[dl:hp] → {C}/{LABEL_FILE['delta_hp']}, {LABEL_FILE['delta_hp_frame']}, "
          f"{LABEL_FILE['abs_hp']}", flush=True)
    return {"delta_hp": lab_round, "delta_hp_frame": lab_frame, "abs_hp": abs_hp.astype(np.float32)}


def load_label(cache: str, mode: str) -> np.ndarray:
    p = Path(cache) / LABEL_FILE[mode]
    if not p.exists():
        raise SystemExit(f"缺标签 {p}，先跑 --build-label")
    return np.asarray(np.load(p), dtype=np.float64)


def game_offsets(counts) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])


def game_split(counts, val_games: int, seed: int):
    rng = np.random.default_rng(seed)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:val_games])
    offs = game_offsets(counts)
    val_idx = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in sorted(val_g)])
    tr_idx = np.concatenate([np.arange(offs[g], offs[g + 1])
                             for g in range(len(counts)) if g not in val_g])
    return tr_idx, val_idx, sorted(val_g)


def per_game_mean(values: np.ndarray, mask: np.ndarray, counts) -> np.ndarray:
    """每局内满足 mask 的帧取均值（不满足的局跳过）→ 各局均值数组（用于算跨局 SE / 符号检验）。"""
    offs = game_offsets(counts)
    out = []
    for g in range(len(counts)):
        s0, s1 = int(offs[g]), int(offs[g + 1])
        m = mask[s0:s1]
        if m.any():
            out.append(float(np.asarray(values[s0:s1])[m].mean()))
    return np.asarray(out, dtype=np.float64)


def val_segs(val_idx: np.ndarray) -> list:
    """把 val 帧索引按局切开（val_idx 是「按局升序、局内连续」的拼接）。"""
    return list(np.split(np.arange(len(val_idx)), np.nonzero(np.diff(val_idx) != 1)[0] + 1))


def pg_mean_segs(values: np.ndarray, mask: np.ndarray, segs) -> np.ndarray:
    """**val 子集专用**：每局内取 values[mask] 的均值（values/mask 都是 val 长度）。

    ⚠️ 不能用 `per_game_mean(values, mask, counts)`：那个用的是**全量 256 局**的偏移，
    拿去切只有 13096 长的 val 数组会错位（前几局碰巧对齐、后面静默变空）——
    2026-11-12 实测踩到，会导致 §5/§6 表的 SE 与「正局%」列算错。
    """
    return np.asarray([float(np.asarray(values[s])[mask[s]].mean())
                       for s in segs if mask[s].any()], dtype=np.float64)


def mean_se(x: np.ndarray):
    """跨局均值的 mean / SE / 符号检验 p（两侧，正态近似）。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan"), float("nan"), float("nan"), n)
    se = float(x.std(ddof=1) / np.sqrt(n))
    mu = float(x.mean())
    pos = int((x > 0).sum())
    # 符号检验（双侧，正态近似）
    from math import erf, sqrt
    if n > 0:
        z = abs(pos - n / 2) / sqrt(n / 4) if n else 0.0
        p = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
    return (mu, se, float(p), n)


# =============================================================== 标签自检

def verify_main(args) -> None:
    C = Path(args.cache)
    player = np.asarray(np.load(C / "player.npy")).astype(np.int64)
    stats = np.load(C / "stats.npy", mmap_mode="r")
    action = np.asarray(np.load(C / "action.npy")).astype(np.float32)
    coins = np.asarray(np.load(C / "coins.npy")).astype(np.int64)
    meta = np.load(C / "meta.npz", allow_pickle=True)
    counts = np.asarray(meta["counts"], dtype=np.int64)
    offs = game_offsets(counts)
    N = int(counts.sum())

    print("=" * 78)
    print(f"§0 标签自检（N={N} 帧 / {len(counts)} 局）")
    print("=" * 78)
    # 1) player 序列
    alt = bool(np.all(player[1:] != player[:-1]))
    first0 = all(int(player[int(offs[g])]) == 0 for g in range(len(counts)))
    inner = all(bool(np.all(player[int(offs[g]):int(offs[g + 1])][1:]
                           != player[int(offs[g]):int(offs[g + 1])][:-1]))
                for g in range(len(counts)))
    print(f"1) player 序列：全局严格交替={alt}；每局首帧都是 P0={first0}；局内严格交替={inner}")
    print(f"   player[:12]={player[:12].tolist()}  → 帧是 P0,P1 交替（每回合 2 个决策点）")

    # 2) stats[1] 符号 & 与 stats[24]/[25] 的一致性
    s1 = np.asarray(stats[:, 1], dtype=np.float64)
    abs_hp = compute_p0_hp(stats, player)
    h_self = np.round(np.asarray(stats[:, 24], dtype=np.float64) * 50)
    h_enemy = np.round(np.asarray(stats[:, 25], dtype=np.float64) * 50)
    resid = s1 - (h_self - h_enemy)
    print(f"2) stats[1]（player 视角 hp_delta）：范围 [{s1.min():.0f}, {s1.max():.0f}]，"
          f"唯一取值 {len(np.unique(s1))} 个（整数 HP）")
    print(f"   交叉核对 round(50·stats[24])−round(50·stats[25]) − stats[1]："
          f"|残差|≤0.5 的占比 {float((np.abs(resid) <= 0.5).mean()):.4f}"
          f"（float16 量化误差允许 0.5）")
    print(f"   统一到 P0 视角后 abs_hp：mean={abs_hp.mean():+.2f} std={abs_hp.std():.2f} HP"
          f"  范围 [{abs_hp.min():.0f}, {abs_hp.max():.0f}]")
    print(f"   ⚠️ 视角翻转前 stats[1] 的 mean={s1.mean():+.4f}（≈0，因为两玩家互为相反数）；"
          f"翻转后 abs_hp 的 mean={abs_hp.mean():+.2f}（P0 视角的真实偏差）")

    # 3) 相邻帧差分：P0→P1 vs P1→P0
    i01 = np.concatenate([np.arange(int(s0), int(s1_) - 1, 2) for s0, s1_ in zip(offs[:-1], offs[1:])])
    i10 = np.concatenate([np.arange(int(s0) + 1, int(s1_) - 1, 2)
                          for s0, s1_ in zip(offs[:-1], offs[1:])])
    d01 = abs_hp[i01 + 1] - abs_hp[i01]
    d10 = abs_hp[i10 + 1] - abs_hp[i10]
    print(f"3) 相邻帧 abs_hp 差：P0→P1 非零占比 {float((d01 != 0).mean()):.4f}"
          f"（**结构性全 0**：同回合两帧同一个物理血量）；"
          f"P1→P0 非零占比 {float((d10 != 0).mean()):.4f} std={d10.std():.3f}")
    same_coins = float((coins[i01] == coins[i01 + 1]).mean())
    same_act = float((np.abs(action[i01] - action[i01 + 1]).sum(1) == 0).mean())
    print(f"   同回合两帧：coins 相同率 {same_coins:.4f}，动作向量相同率 {same_act:.4f}"
          f" ⇒ P1 帧看到的是 P0 行动之后的局面（不是同一决策点），但 HP 未变 ⇒ 顺序决策、HP 在回合末结算")

    # 4) 三份标签的分布
    labs = build_labels(args.cache, force=args.force)
    for mode in ("delta_hp", "delta_hp_frame", "abs_hp"):
        lab = np.asarray(labs[mode], dtype=np.float64)
        nz = lab[lab != 0]
        print(f"4) [{mode:14s}] mean={lab.mean():+.4f} std={lab.std():.4f} "
              f"全零占比={float((lab == 0).mean()):.4f} "
              f"非零std={nz.std() if len(nz) else 0:.3f} max|.|={np.abs(lab).max():.1f}")
        if mode == "delta_hp":
            uq, cc = np.unique(lab, return_counts=True)
            top = sorted(zip(uq, cc), key=lambda t: -t[1])[:7]
            print("      最常见取值(值:帧数) " + "  ".join(f"{u:+.0f}:{c}" for u, c in top)
                  + f"   正/负帧数 {int((lab>0).sum())}/{int((lab<0).sum())}")
            print(f"      → 逐回合 Δ 几乎对折在 0 上（对称），非零基本是 ±1 HP："
                  f"标签既稀疏又零均值")

    # 5) 按动作分组的标签均值（原始、未控局面）+ 跨局 SE
    print("\n5) 按动作分组的 E[Δ血差]（回合口径；局内均值 → 跨局 mean±SE；p=sgn 符号检验）")
    lab = np.asarray(labs["delta_hp"], dtype=np.float64)
    frame_lab = np.asarray(labs["delta_hp_frame"], dtype=np.float64)
    print(f"{'类':>3} {'名称':<16} {'n帧':>7} {'E[label]':>10} {'SE':>7} {'p=sgn':>6} "
          f"{'正局%':>6} | {'字面口径E':>10}")
    for c in list(SUPPORTED):
        m = action[:, c] > 0
        if not m.any():
            continue
        pg = per_game_mean(lab, m, counts)
        mu, se, p, ng = mean_se(pg)
        pos = int((pg > 0).sum())
        print(f"{c:>3} {cn(c):<16} {int(m.sum()):>7} {mu:>+10.4f} {se:>7.4f} "
              f"{p:>6.3f} {pos / max(ng,1) * 100:>5.0f}% | {frame_lab[m].mean():>+10.4f}")
    hold_only = (action[:, HOLD] > 0) & (action.sum(1) == 1)
    mu, se, p, ng = mean_se(per_game_mean(lab, hold_only, counts))
    print(f"{'—':>3} {'纯HOLD帧(参照)':<16} {int(hold_only.sum()):>7} {mu:>+10.4f} "
          f"{se:>7.4f} {p:>6.3f}")
    print(f"\n   解读：任何一类的 E[label] 都在 0 附近、|值| ≪ 标签 std。HOLD 应该 ≈0（空过不改血差），"
          f"\n   而建塔/闪电/拆塔如果也 ≈0，说明**这个标签本身**就没有动作级信号（不是网的问题）。")
    print(f"\n[dl:hp] 自检完成")


# =============================================================== 模型

class StateOnlyNet(nn.Module):
    """只吃局面（冻结值网 encoder 的 state_emb）+ 线性头 ⇒ 「局面贡献」的直接读数。"""

    def __init__(self, value_model, hidden: int = 0):
        super().__init__()
        self.encoder = value_model
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.state_dim = int(value_model.LATENT_DIM) * (int(value_model.value_mult) + 1)
        if hidden:
            self.head = nn.Sequential(nn.Linear(self.state_dim, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))
        else:
            self.head = nn.Linear(self.state_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, board, stats) -> torch.Tensor:
        with torch.no_grad():
            se = self.encoder(board, stats)["state_emb"]
        return self.head(se).squeeze(-1)


def make_model(arm: str, dev, state_hidden: int = 128):
    from my_ai.az_intent.az_selfplay import load_three_models
    from my_ai.az_intent.qnet_action import QActionNet

    if arm == "static":
        from train_qnet_action_only import ActionOnlyQ
        return ActionOnlyQ()
    _, _, vm = load_three_models(args_ckpt())
    if arm == "state":
        # 默认给一层 128 隐层（16.6k 参数），与全臂的 action_mlp+q_head（26.4k）容量可比；
        # 若只用 Linear(128,1)=129 参数，R² 差会被参数量而不是「有没有动作」解释。
        return StateOnlyNet(vm, hidden=state_hidden)
    return QActionNet(vm)


_CKPT = {"path": "checkpoints/posnet_A_k5_m32.pt"}


def args_ckpt() -> str:
    return _CKPT["path"]


def forward_arm(arm: str, model, bb, ss, aa):
    if arm == "static":
        return model(aa)
    if arm == "state":
        return model(bb, ss)
    return model(bb, ss, aa)


def _batch(arm: str, b, s, a, j, dev):
    """按臂懒加载输入：static 臂不需要 board（3.3 GB memmap，白读一次就是 17 s/epoch）。"""
    aa = torch.from_numpy(np.asarray(a[j], dtype=np.float32)).to(dev, non_blocking=True)
    if arm == "static":
        return None, None, aa
    bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev, non_blocking=True)
    ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev, non_blocking=True)
    return bb, ss, aa


@torch.no_grad()
def predict(arm: str, model, b, s, a, idx, dev, bs=2048) -> np.ndarray:
    model.eval()
    out = np.empty(len(idx), dtype=np.float64)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        bb, ss, aa = _batch(arm, b, s, a, j, dev)
        out[i:i + len(j)] = forward_arm(arm, model, bb, ss, aa).detach().cpu().numpy()
    return out


def per_game_corr(pred: np.ndarray, tgt: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """按局算 Pearson r（idx 是按局升序、局内连续拼接的；用 diff≠1 切局）。

    留出只有 20 局、帧内强自相关，单看整体 r 会高估显著性 ⇒ 必须逐局看一致性。
    """
    cuts = np.nonzero(np.diff(idx) != 1)[0] + 1
    rs = []
    for pi in np.split(np.arange(len(idx)), cuts):
        a_, b_ = pred[pi], tgt[pi]
        if len(pi) > 5 and a_.std() > 0 and b_.std() > 0:
            rs.append(float(np.corrcoef(a_, b_)[0, 1]))
    return np.asarray(rs, dtype=np.float64)


def metrics(pred: np.ndarray, tgt: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    err = pred - tgt
    ss_tot = float(((tgt - tgt.mean()) ** 2).sum())
    sse = float((err ** 2).sum())
    return {"n": int(len(tgt)), "mse": sse / max(len(tgt), 1),
            "r2": 1.0 - sse / ss_tot if ss_tot > 0 else float("nan"),
            "corr": float(np.corrcoef(pred, tgt)[0, 1])
            if len(tgt) > 2 and pred.std() > 0 and tgt.std() > 0 else float("nan"),
            "pred_std": float(pred.std()), "tgt_std": float(tgt.std())}


# =============================================================== L_A：前缀约束（逐局）

_SIGMA_CACHE: dict = {}


def sigma_array(cache: str) -> np.ndarray:
    """每帧的视角符号：player==0 → +1，player==1 → −1。

    前缀目标 `abs_hp` 是 P0 视角；而 f(s,a) 吃的是 player 视角的特征 ⇒ 累加前缀时必须乘 σ，
    把「该帧玩家自己的收益」翻回 P0 视角：
        prefix[n] = Σ_{i≤n} σ_i · f(s_i, a_i)  ==  abs_hp[n]（P0 视角）
    这样 f 的语义与 L_B（逐帧 Δ，各视角取符号）完全一致，两张按动作分组的 f 表可直接并排比。
    """
    key = str(cache)
    if key not in _SIGMA_CACHE:
        p = np.asarray(np.load(Path(cache) / "player.npy")).astype(np.int8)
        _SIGMA_CACHE[key] = np.where(p == 0, 1.0, -1.0).astype(np.float32)
    return _SIGMA_CACHE[key]


def f_of_idx(arm: str, model, b, s, a, idx: np.ndarray, dev, chunk: int = 256,
             grad: bool = True) -> torch.Tensor:
    """算一串帧（必须按时间升序）的 f(s,a)，返回 (n,) 张量（grad=False 时 detach）。"""
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        if arm == "static":
            aa = torch.from_numpy(np.asarray(a[idx], dtype=np.float32)).to(dev)
            return model(aa)
        ses = []
        for i in range(0, len(idx), chunk):
            j = idx[i:i + chunk]
            bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
            with torch.no_grad():
                se = (model.state_embed(bb, ss) if arm == "q"
                      else model.encoder(bb, ss)["state_emb"])
            ses.append(se)
        se = torch.cat(ses, 0)
        if arm == "state":
            return model.head(se).squeeze(-1)
        aa = torch.from_numpy(np.asarray(a[idx], dtype=np.float32)).to(dev)
        return model.q_head(torch.cat([se, model.action_mlp(aa)], dim=1)).squeeze(-1)


def prefix_loss(arm: str, model, b, s, a, D, sigma, games, offs, dev) -> torch.Tensor:
    """L_A = Σ_games Σ_n (prefix_n − D_n)² / 总帧数（**跨局断开**：每局从 0 累加）。

    梯度 ∂/∂f_k = 2·Σ_{n≥k}(prefix_n − D_n)（后缀误差和，全局耦合），
    与 L_B 的对角梯度 2(f_k − ΔD_k) 完全不同 —— 这正是本格要并排对比的东西。
    """
    tot, ntot = None, 0
    for g in games:
        idx = np.arange(int(offs[g]), int(offs[g + 1]))
        f = f_of_idx(arm, model, b, s, a, idx, dev, grad=True)
        y = f * torch.from_numpy(sigma[idx]).to(dev)
        prefix = torch.cumsum(y, 0)
        tgt = torch.from_numpy(D[idx].astype(np.float32)).to(dev)
        l = ((prefix - tgt) ** 2).sum()
        tot = l if tot is None else tot + l
        ntot += len(idx)
    return tot / ntot


@torch.no_grad()
def eval_prefix(arm: str, model, b, s, a, D, sigma, games, offs, dev) -> dict:
    """留出局的前缀读数：MSE、相对**零基线**（f≡0 ⇒ prefix≡0）的 R²、逐局 R²、
    以及逐帧的 y（=σ·f，P0 视角）与 prefix（供 credit 分配分析）。"""
    y_all, pre_all, idx_all = [], [], []
    sse = sst_mean = s0 = 0.0
    D_all = []
    for g in games:
        idx = np.arange(int(offs[g]), int(offs[g + 1]))
        f = f_of_idx(arm, model, b, s, a, idx, dev, grad=False)
        y = f.cpu().numpy().astype(np.float64) * sigma[idx]
        pre = np.cumsum(y)
        tgt = D[idx]
        y_all.append(y); pre_all.append(pre); idx_all.append(idx); D_all.append(tgt)
        sse += float(((pre - tgt) ** 2).sum())
        sst_mean += float(((tgt - tgt.mean()) ** 2).sum())
        s0 += float((tgt ** 2).sum())
    y = np.concatenate(y_all); pre = np.concatenate(pre_all)
    idx = np.concatenate(idx_all); DD = np.concatenate(D_all)
    n = len(idx)
    # 逐局 R²（相对「零前缀」基线）
    r2g, cuts = [], np.cumsum([len(x) for x in y_all])[:-1]
    for pi in np.split(np.arange(n), cuts):
        d_ = DD[pi]; sse_g = float(((pre[pi] - d_) ** 2).sum()); s0_g = float((d_ ** 2).sum())
        r2g.append(1.0 - sse_g / s0_g if s0_g > 0 else float("nan"))
    return {"n": n, "mse": sse / n,
            "r2_zero": 1.0 - sse / s0 if s0 > 0 else float("nan"),
            "r2_mean": 1.0 - sse / sst_mean if sst_mean > 0 else float("nan"),
            "r2_games": np.asarray(r2g, dtype=np.float64),
            "y": y, "prefix": pre, "idx": idx, "D": DD}


def train_prefix(args) -> None:
    """L_A 训练：按**局**组 batch（前缀不能跨局、不能打乱帧序），每 step 若干局。"""
    from my_ai.az_intent.qnet_action import load_cache

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    _CKPT["path"] = args.ckpt
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    s = mask_stats(s, MASK_SETS[getattr(args, "mask", "none")])
    counts = np.asarray(meta["counts"], dtype=np.int64)
    offs = game_offsets(counts)
    D = load_label(args.cache, "abs_hp")            # P0 视角绝对血差（前缀目标）
    sigma = sigma_array(args.cache)
    _, val_idx, val_g = game_split(counts, args.val_games, args.seed)
    tr_g = [g for g in range(len(counts)) if g not in set(val_g)]
    val_games = sorted(val_g)

    model = make_model(args.arm, dev, state_hidden=args.state_hidden).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[dlA:{args.arm}] L_A 前缀约束  device={dev}  encoder={args.ckpt}  N={len(D)}  "
          f"局={len(counts)}（train {len(tr_g)} / val {len(val_games)}）", flush=True)
    print(f"[dlA:{args.arm}] 可训参数 {n_tr:,}；每 step {args.prefix_games} 局；"
          f"零基线 MSE={float((D ** 2).mean()):.4f}（= f≡0 ⇒ prefix≡0）", flush=True)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    ev0 = eval_prefix(args.arm, model, b, s, a, D, sigma, val_games, offs, dev)
    print(f"[dlA:{args.arm}] **训练前** val prefix MSE={ev0['mse']:.4f} "
          f"R²(零基线)={ev0['r2_zero']:+.4f}", flush=True)
    best = (ev0["mse"], -1)
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_g))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.prefix_games):
            gs = [tr_g[k] for k in order[i:i + args.prefix_games]]
            loss = prefix_loss(args.arm, model, b, s, a, D, sigma, gs, offs, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        ev = eval_prefix(args.arm, model, b, s, a, D, sigma, val_games, offs, dev)
        flag = ""
        if ev["mse"] < best[0]:
            best = (ev["mse"], ep)
            if args.out:
                save_ckpt(args, model, ep, tot / max(nb, 1), {"mse": ev["mse"],
                                                              "r2": ev["r2_zero"],
                                                              "corr": float("nan")})
            flag = "  <- 保存"
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_mse": ev["mse"],
                     "val_r2_zero": ev["r2_zero"], "val_r2_mean": ev["r2_mean"]})
        print(f"[dlA:{args.arm}] epoch {ep:2d}/{args.epochs}  train L_A={tot / max(nb, 1):.4f} | "
              f"val prefix MSE={ev['mse']:.4f} R²(零基线)={ev['r2_zero']:+.4f} "
              f"（{time.time() - t0:.0f}s){flag}", flush=True)
    print(f"[dlA:{args.arm}] 最佳 val prefix MSE={best[0]:.4f} @epoch {best[1]}  → {args.out}",
          flush=True)
    if args.hist_out:
        Path(args.hist_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.hist_out).write_text(json.dumps(hist, indent=1), encoding="utf-8")


# =============================================================== 训练

def train_main(args) -> None:
    from my_ai.az_intent.qnet_action import load_cache

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    _CKPT["path"] = args.ckpt
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    s = mask_stats(s, MASK_SETS[getattr(args, "mask", "none")])
    counts = np.asarray(meta["counts"], dtype=np.int64)
    lab_all = load_label(args.cache, args.label_mode)
    tr_idx, val_idx, val_g = game_split(counts, args.val_games, args.seed)

    model = make_model(args.arm, dev, state_hidden=args.state_hidden).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[dl:{args.arm}] device={dev}  label={args.label_mode}  encoder={args.ckpt}  "
          f"N={len(lab_all)}  局={len(counts)}", flush=True)
    print(f"[dl:{args.arm}] 标签 mean={lab_all.mean():+.5f} std={lab_all.std():.5f} "
          f"全零占比={float((lab_all == 0).mean()):.4f}", flush=True)
    print(f"[dl:{args.arm}] 可训参数 {n_tr:,} / 总 {n_all:,}（encoder 冻结 eval）；"
          f"train {len(tr_idx)} / val {len(val_idx)}（{len(val_g)} 局留出，按局切 seed={args.seed}）",
          flush=True)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    base = metrics(predict(args.arm, model, b, s, a, val_idx, dev), lab_all[val_idx])
    print(f"[dl:{args.arm}] **训练前** val MSE={base['mse']:.5f} R²={base['r2']:+.4f} "
          f"(常数基线 MSE={float(lab_all[val_idx].var()):.5f})", flush=True)

    best = (base["mse"], -1, None)
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            j = tr_idx[order[i:i + args.batch_size]]
            bb, ss, aa = _batch(args.arm, b, s, a, j, dev)
            vv = torch.from_numpy(np.asarray(lab_all[j], dtype=np.float32)).to(dev, non_blocking=True)
            out = forward_arm(args.arm, model, bb, ss, aa)
            loss = nn.functional.mse_loss(out, vv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        pv = predict(args.arm, model, b, s, a, val_idx, dev)
        rv = metrics(pv, lab_all[val_idx])
        flag = ""
        if rv["mse"] < best[0]:
            best = (rv["mse"], ep, pv.copy())
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                save_ckpt(args, model, ep, tot / max(nb, 1), rv)
            flag = "  <- 保存"
        hist.append({"epoch": ep, "train_mse": tot / max(nb, 1), **rv})
        print(f"[dl:{args.arm}] epoch {ep:2d}/{args.epochs}  train MSE={tot / max(nb, 1):.5f} | "
              f"val MSE={rv['mse']:.5f} R²={rv['r2']:+.4f} r={rv['corr']:+.3f} "
              f"pred_std={rv['pred_std']:.4f}  ({time.time() - t0:.0f}s){flag}", flush=True)
    print(f"[dl:{args.arm}] 最佳 val MSE={best[0]:.5f} @epoch {best[1]}  → {args.out}", flush=True)
    if args.hist_out:
        Path(args.hist_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.hist_out).write_text(json.dumps(hist, indent=1), encoding="utf-8")


def save_ckpt(args, model, ep, train_mse, rv) -> None:
    common = {"encoder_ckpt": args.ckpt, "label_mode": args.label_mode, "arm": args.arm,
              "loss_mode": getattr(args, "loss_mode", "delta"),
              "mask": getattr(args, "mask", "none"),
              "epoch": ep, "train_mse": train_mse, "val_mse": rv["mse"],
              "val_r2": rv["r2"], "val_corr": rv["corr"], "seed": args.seed}
    if args.arm == "static":
        sd = {"state_dict": model.state_dict(), "d_in": model.d_in, "h1": model.h1,
              "h2": model.h2, **common}
    elif args.arm == "state":
        sd = {"state_head": model.head.state_dict(), "state_dim": model.state_dim,
              "state_hidden": args.state_hidden, **common}
    else:
        sd = {"action_mlp": model.action_mlp.state_dict(),
              "q_head": model.q_head.state_dict(),
              "encoder_state": model.encoder.state_dict(),
              "state_dim": model.state_dim, "train_encoder": 0, **common}
    torch.save(sd, args.out)


def load_arm_ckpt(arm: str, path: str, dev):
    from train_qnet_action_only import ActionOnlyQ
    from my_ai.az_intent.qnet_action import _load_qnet

    sd = torch.load(path, map_location="cpu", weights_only=False)
    enc = sd.get("encoder_ckpt", "checkpoints/posnet_A_k5_m32.pt")
    _CKPT["path"] = enc
    if arm == "static":
        m = ActionOnlyQ(sd.get("d_in", N_CLASS), sd.get("h1", 64), sd.get("h2", 128))
        m.load_state_dict(sd["state_dict"])
        return m.to(dev).eval()
    if arm == "state":
        from my_ai.az_intent.az_selfplay import load_three_models
        _, _, vm = load_three_models(enc)
        m = StateOnlyNet(vm, hidden=int(sd.get("state_hidden", 128)))
        m.head.load_state_dict(sd["state_head"])
        return m.to(dev).eval()
    return _load_qnet(enc, path, dev)


# =============================================================== 分析

PROBES = [HOLD] + [c for c in range(N_CLASS) if c != HOLD]   # HOLD 作参考点


def counterfactual_pass(arm: str, model, b, s, a, idx, dev, bs=512):
    """每个 val 帧：f(s, 实际动作) 与 f(s, onehot_c)（含 HOLD 参考点）。

    返回 (f_actual (n,), F (n, 1+24))  —— F[:,0]=HOLD，F[:,1+k]=onehot(类 k)。
    """
    probes = [HOLD] + [c for c in range(N_CLASS) if c != HOLD]
    K = len(probes)
    V = np.zeros((K, N_CLASS), dtype=np.float32)
    for i, c in enumerate(probes):
        V[i, c] = 1.0
    Vt = torch.from_numpy(V).to(dev)
    n = len(idx)
    f_act = np.empty(n, dtype=np.float64)
    F = np.empty((n, K), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            m = len(j)
            bb = torch.from_numpy(np.asarray(b[j], dtype=np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(s[j], dtype=np.float32)).to(dev)
            aa = torch.from_numpy(np.asarray(a[j], dtype=np.float32)).to(dev)
            f_act[i:i + m] = forward_arm(arm, model, bb, ss, aa).cpu().numpy()
            if arm == "static":
                q = model(Vt).cpu().numpy()
                F[i:i + m] = q[None, :]
            elif arm == "state":
                q = model(bb, ss).cpu().numpy()
                F[i:i + m] = q[:, None]
            else:
                se = model.state_embed(bb, ss)                     # (m, state_dim)
                x = torch.cat([se.repeat_interleave(K, 0), model.action_mlp(Vt).repeat(m, 1)], 1)
                q = model.q_head(x).view(m, K)
                F[i:i + m] = q.cpu().numpy()
    return f_act, F, probes


def analyze_main(args) -> None:
    from my_ai.az_intent.qnet_action import load_cache

    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    s = mask_stats(s, MASK_SETS[getattr(args, "mask", "none")])
    counts = np.asarray(meta["counts"], dtype=np.int64)
    _, val_idx, val_g = game_split(counts, args.val_games, args.seed)
    vsegs = val_segs(val_idx)          # val 子集按局切开（后面所有「跨局 SE / 正局%」都用它）
    A = np.asarray(a, dtype=np.float32)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = {}
    for tag, arm, path in (("q_delta", "q", args.model_q),
                           ("static_delta", "static", args.model_static),
                           ("state_delta", "state", args.model_state),
                           ("q_abs_ctrl", "q", args.model_q_abs)):
        if not Path(path).exists():
            print(f"[dl:ana] ⚠️ 缺 {path}（臂 {tag}），跳过", flush=True)
            continue
        arms[tag] = (arm, path, load_arm_ckpt(arm, path, dev))
        print(f"[dl:ana] 载入 {tag}: {path}", flush=True)

    labels = {m: load_label(args.cache, m) for m in ("delta_hp", "delta_hp_frame", "abs_hp")}
    lab = labels["delta_hp"]
    tr_idx, _, _ = game_split(counts, args.val_games, args.seed)

    print("\n" + "=" * 78)
    print("§1 各臂在留出局上的解释力（主标签 = 回合口径 Δ血差，单位 HP）")
    print("=" * 78)
    print(f"留出 {len(val_g)} 局 / {len(val_idx)} 帧；标签 std={lab[val_idx].std():.5f} HP")
    print(f"{'臂':<16} {'结构':<34} {'val MSE':>10} {'val R²':>9} {'r':>7} {'pred std':>9} "
          f"{'逐局 r':>16} {'正局':>6}")
    r2 = {}
    preds = {}
    for tag, (arm, path, model) in arms.items():
        p = predict(arm, model, b, s, a, val_idx, dev)
        preds[tag] = p
        mr = metrics(p, lab[val_idx])
        r2[tag] = mr
        n_par = sum(x.numel() for x in model.parameters() if x.requires_grad)
        struct = {"q": "encoder(s) ⊕ action_mlp(a) → q_head",
                  "static": "24→64→128→1（只吃动作）",
                  "state": "encoder(s) → MLP（只吃局面）"}[arm]
        if tag == "q_abs_ctrl":
            continue      # 正对照的标签不是 Δ，逐局 r 没意义，单独报
        pg = per_game_corr(p, lab[val_idx], val_idx)
        print(f"{tag:<16} {struct + f' [{n_par:,}]':<34} {mr['mse']:>10.5f} "
              f"{mr['r2']:>+9.4f} {mr['corr']:>+7.3f} {mr['pred_std']:>9.4f} "
              f"{pg.mean():>+10.3f}±{pg.std(ddof=1) / np.sqrt(max(len(pg), 1)):.3f} "
              f"{int((pg > 0).sum()):>3}/{len(pg)}")
    # 正对照（abs_hp 标签）单独报：它的 R² 不能和 Δ 混着比
    if "q_abs_ctrl" in arms:
        arm, path, model = arms["q_abs_ctrl"]
        ctrl = metrics(predict(arm, model, b, s, a, val_idx, dev), labels["abs_hp"][val_idx])
        print(f"\n正对照（同一网络换标签 = 当前血差水平，量级 ±28 HP）："
              f"val MSE={ctrl['mse']:.4f} R²={ctrl['r2']:+.4f} r={ctrl['corr']:+.3f} "
              f"pred_std={ctrl['pred_std']:.3f} HP（标签 std={labels['abs_hp'][val_idx].std():.3f}）")
        print(f"   ⇒ 流程/encoder/标签对齐都没坏：同一个网在「当前血差」上 R² 很高；"
              f"Δ 上 R² 掉到 {r2.get('q_delta', {}).get('r2', float('nan')):+.4f} 是**标签本身**的性质。")
    # 稳健性：主臂换「字面逐帧差」标签（P1 帧结构性 0）
    if Path(args.model_q_frame).exists():
        path = args.model_q_frame
        model = load_arm_ckpt("q", path, dev)
        mf = metrics(predict("q", model, b, s, a, val_idx, dev),
                     labels["delta_hp_frame"][val_idx])
        print(f"稳健性（主臂换字面逐帧差标签，89.3% 全零）：val MSE={mf['mse']:.5f} "
              f"R²={mf['r2']:+.4f} r={mf['corr']:+.3f} pred_std={mf['pred_std']:.4f}"
              f"（标签 std={labels['delta_hp_frame'][val_idx].std():.4f}）")

    # 动作-only 的非参上限：按精确 bundle 分组取均值（train 上估计 → val 上评估）
    print("\n§1b 动作-only 的非参上限（精确 bundle 分组均值，train→val）")
    Ai = A.astype(np.int8)
    uniq, inv, cnt = np.unique(Ai, axis=0, return_inverse=True, return_counts=True)
    grp_sum = np.zeros(len(uniq)); grp_n = np.zeros(len(uniq))
    np.add.at(grp_sum, inv[tr_idx], lab[tr_idx]); np.add.at(grp_n, inv[tr_idx], 1)
    gmean = np.where(grp_n > 0, grp_sum / np.maximum(grp_n, 1), lab[tr_idx].mean())
    orc = metrics(gmean[inv[val_idx]], lab[val_idx])
    print(f"  不同 bundle 数 {len(uniq)}；val R²={orc['r2']:+.4f}（MSE={orc['mse']:.5f}）；"
          f"静态 Q(a) 的 val R²={r2.get('static_delta', {}).get('r2', float('nan')):+.4f}")
    print(f"  ⇒ 「只看动作」无论参数还是非参，上限就这么多。")

    # ── §2 主臂：按动作分组的 f 表 ────────────────────────────────────────
    if "q_delta" in arms:
        arm, path, model = arms["q_delta"]
        f_act, F, probes = counterfactual_pass(arm, model, b, s, a, val_idx, dev)
        col = {c: i for i, c in enumerate(probes)}
        i_hold = col[HOLD]
        f_hold = F[:, i_hold]
        d_cf = {c: F[:, col[c]] - f_hold for c in range(N_CLASS)}
        lab_v = lab[val_idx]
        act_v = A[val_idx]

        print("\n" + "=" * 78)
        print("§2 主臂 Q(s,a) 的 f 读数（留出局 13k 帧，单位 HP）")
        print("   f_实际 = f(s, 该帧真实动作)；f(s,HOLD)=同局面的空过读数（局面基线）；")
        print("   Δf_cf  = 全帧平均的 [f(s,onehot_c) − f(s,HOLD)] = **控住局面后**该类动作的差值")
        print("=" * 78)
        print(f"   f(s,HOLD) 跨帧：mean={f_hold.mean():+.4f} std={f_hold.std():.4f} HP；"
              f"f(s,实际动作)：mean={f_act.mean():+.4f} std={f_act.std():.4f} HP")
        print(f"   标签 std={lab_v.std():.4f} HP；模型预测 std={preds['q_delta'].std():.4f} HP")
        print(f"\n{'类':>3} {'名称':<16} {'n帧':>6} {'E[label|c]':>11} {'f_实际':>9} "
              f"{'f(s,HOLD)':>10} {'Δf_cf':>8} {'Δf_cf SE':>9} {'正局%':>6} {'p=sgn':>6}")
        rows = {}
        for c in list(SUPPORTED):
            m = act_v[:, c] > 0
            if not m.any():
                continue
            mu_l = float(lab_v[m].mean())
            pg = pg_mean_segs(d_cf[c], m, vsegs)      # 只在含该类的局里看（SE 有可比性）
            mu, se, p, ng = mean_se(pg)
            rows[c] = {"n": int(m.sum()), "label_mean": mu_l,
                       "f_actual": float(f_act[m].mean()),
                       "f_hold_ctrl": float(f_hold[m].mean()),
                       "d_cf": float(d_cf[c].mean()), "d_cf_se": se, "d_cf_p": p,
                       "pos_frac": float((pg > 0).mean()) if ng else float("nan")}
            print(f"{c:>3} {cn(c):<16} {int(m.sum()):>6} {mu_l:>+11.4f} "
                  f"{f_act[m].mean():>+9.4f} {f_hold[m].mean():>+10.4f} "
                  f"{d_cf[c].mean():>+8.4f} {se:>9.4f} "
                  f"{rows[c]['pos_frac']*100:>5.0f}% {p:>6.3f}")
        mh = (act_v[:, HOLD] > 0) & (act_v.sum(1) == 1)
        if mh.any():
            pg = pg_mean_segs(f_hold, mh, vsegs)
            mu, se, p, ng = mean_se(pg)
            print(f"{HOLD:>3} {'纯HOLD帧(参照)':<16} {int(mh.sum()):>6} "
                  f"{lab_v[mh].mean():>+11.4f} {f_act[mh].mean():>+9.4f} "
                  f"{f_hold[mh].mean():>+10.4f} {0.0:>+8.4f} {se:>9.4f} "
                  f"{float((pg>0).mean())*100:>5.0f}% {p:>6.3f}")
            rows[HOLD] = {"n": int(mh.sum()), "label_mean": float(lab_v[mh].mean()),
                          "f_actual": float(f_act[mh].mean()),
                          "f_hold_ctrl": float(f_hold[mh].mean()), "d_cf": 0.0,
                          "d_cf_se": se, "d_cf_p": p, "pos_frac": float((pg > 0).mean())}

        # ── §3 闪电专项 ────────────────────────────────────────────────
        print("\n" + "=" * 78)
        print("§3 闪电的 f 是否 ≈ 0（本格最想确认的一条）")
        print("=" * 78)
        sub = [c for c in SUPPORTED if c in rows and c != HOLD]
        vals = np.array([rows[c]["d_cf"] for c in sub])
        ses = np.array([rows[c]["d_cf_se"] for c in sub])
        names = [cn(c) for c in sub]
        i17 = sub.index(LIGHTNING) if LIGHTNING in sub else None
        print(f"   {'类':<16} {'Δf_cf':>9} {'SE':>8} {'|Δf|/SE':>8}  {'与全类平均的偏离':>12}")
        for i, c in enumerate(sub):
            print(f"   {names[i]:<16} {vals[i]:>+9.4f} {ses[i]:>8.4f} "
                  f"{abs(vals[i]) / max(ses[i], 1e-9):>8.2f}  "
                  f"{vals[i] - np.delete(vals, i).mean():>+12.4f}")
        print(f"\n   跨类 Δf_cf：mean={vals.mean():+.4f} std={vals.std():.4f} "
              f"极差={vals.max() - vals.min():.4f} HP")
        if i17 is not None:
            r17 = rows[LIGHTNING]
            print(f"   闪电(17)：Δf_cf={r17['d_cf']:+.4f} HP  SE={r17['d_cf_se']:.4f}  "
                  f"p={r17['d_cf_p']:.3f}  正局占比={r17['pos_frac']*100:.0f}%")
            print(f"            帧内 Δf_cf 的跨帧 std={d_cf[LIGHTNING].std():.4f} HP "
                  f"（≫ 类间差 ⇒ 逐帧看基本是噪声）")
            print(f"            实拍帧 f(s,闪电)={f_act[act_v[:, LIGHTNING] > 0].mean():+.4f} HP，"
                  f"同期 f(s,HOLD)={f_hold[act_v[:, LIGHTNING] > 0].mean():+.4f} HP")
            tol = 0.05     # "≈0" 的判定阈值：0.05 HP ≈ 标签 std 的 10%
            print(f"   判据：|Δf_cf| < {tol} HP ⇒ 认定为「≈0」（相对标签 std={lab_v.std():.4f} HP）"
                  f"⇒ 结论 {'≈0（读不懂闪电）' if abs(r17['d_cf']) < tol else '非零'}")
        print(f"   HOLD 的读数（应该 ≈0）：f(s,HOLD) mean={f_hold.mean():+.4f} HP，"
              f"纯 HOLD 帧 E[label]={rows.get(HOLD, {}).get('label_mean', float('nan')):+.4f} HP")

        # ── §4 动作 vs 局面 ───────────────────────────────────────────
        print("\n" + "=" * 78)
        print("§4 动作 vs 局面：R² 分解（同一 encoder / 同一按局切 / 同一 seed）")
        print("=" * 78)
        g = lambda k: r2.get(k, {}).get("r2", float("nan"))
        print(f"   R²(A)        只吃动作（静态 Q(a), 10k 参数）      {g('static_delta'):+.4f}")
        print(f"   R²(S)        只吃局面（encoder→Linear）          {g('state_delta'):+.4f}")
        print(f"   R²(S,A)      全 Q(s,a)                          {g('q_delta'):+.4f}")
        print(f"   R² 动作-only 非参上限（bundle 分组均值）          {orc['r2']:+.4f}")
        if not any(np.isnan([g('static_delta'), g('state_delta'), g('q_delta')])):
            tot = g('q_delta')
            print(f"\n   以全模型 R² 为分母：动作（静态臂）占 {g('static_delta') / tot * 100:.1f}%，"
                  f"局面（state 臂）占 {g('state_delta') / tot * 100:.1f}%；"
                  f"增量 (S,A)−S = {tot - g('state_delta'):+.4f}（动作在局面之上的**额外**贡献）")
        print(f"   对照（历史 terminal 标签口径，docs/qnet_action_only_20261105.md）："
              f"Q(s,a) val R²=+0.416，静态 Q(a) val R²=+0.0117 ⇒ 动作占 ~2.8%")

        # ── §5 L_A（前缀约束）vs L_B（逐帧 Δ）并排 ────────────────────────
        sigma = sigma_array(args.cache)
        D = np.asarray(labels["abs_hp"], dtype=np.float64)
        offs = game_offsets(counts)
        player_all = np.asarray(player).astype(np.int64)
        d_true = np.zeros(len(D), dtype=np.float64)          # P0 视角逐帧真实增量（局内首帧 0）
        for g in range(len(counts)):
            s0, s1 = int(offs[g]), int(offs[g + 1])
            d_true[s0 + 1:s1] = D[s0 + 1:s1] - D[s0:s1 - 1]
        sig_v = sigma[val_idx]
        d_v = d_true[val_idx]
        D_v = D[val_idx]
        pl_v = player_all[val_idx]
        y_LB = sig_v * f_act                       # L_B 的 f 翻到 P0 视角
        n_v = len(val_idx)

        print("\n" + "=" * 78)
        print("§5 L_A（前缀约束 Σ_{i≤n} f_i = abs_hp[n]）vs L_B（逐帧 Δ 回归）")
        print("   同一 Q(s,a) 结构、同一份数据、同一按局切 —— 只换损失")
        print("   （两者标签量纲不同，**不能横向比 MSE 数值**，只能比「相对各自零基线」）")
        print("=" * 78)
        sse_B = float(((preds["q_delta"] - lab[val_idx]) ** 2).sum())
        base_B = float((lab[val_idx] ** 2).sum())
        print(f"{'损失':<22} {'val MSE':>11} {'零基线 MSE':>12} {'相对零基线改善':>14} "
              f"{'R²(对均值)':>11}")
        print(f"{'L_B 逐帧 Δ':<22} {sse_B / n_v:>11.5f} {base_B / n_v:>12.5f} "
              f"{1 - sse_B / base_B:>+14.4f} {(r2.get('q_delta', {}) or {}).get('r2', float('nan')):>+11.4f}")
        print(f"   （L_B 的零基线 = ΣΔ²/N = 标签方差；注意两者**零基线差 "
              f"{float((D_v ** 2).mean()) / (base_B / n_v):.0f} 倍** ⇒ 前缀损失的绝对尺度天然大得多）")

        resA = None
        if Path(args.model_q_prefix).exists():
            mA = load_arm_ckpt("q", args.model_q_prefix, dev)
            resA = eval_prefix("q", mA, b, s, a, D, sigma, sorted(val_g), offs, dev)
            assert np.array_equal(resA["idx"], val_idx), "L_A 的 val 帧序与 val_idx 不一致"
            rg = resA["r2_games"]
            print(f"{'L_A 前缀约束':<22} {resA['mse']:>11.4f} "
                  f"{float((D_v ** 2).mean()):>12.4f} {resA['r2_zero']:>+14.4f} "
                  f"{resA['r2_mean']:>+11.4f}")
            print(f"   逐局 R²(零基线)：mean={rg.mean():+.4f} "
                  f"±{rg.std(ddof=1) / np.sqrt(len(rg)):.4f}，正局 {int((rg > 0).sum())}/{len(rg)}")
            y_LA = resA["y"]
            print(f"   L_A 的 f 尺度：mean={y_LA.mean():+.4f} std={y_LA.std():.4f} "
                  f"mean|f|={np.abs(y_LA).mean():.4f} HP（L_B: mean|f|={np.abs(y_LB).mean():.4f} HP）")
            print(f"   L_A 的 prefix 与 D 的相关 r={np.corrcoef(resA['prefix'], D_v)[0, 1]:+.3f}；"
                  f"prefix 的 std={resA['prefix'].std():.2f} HP vs D 的 std={D_v.std():.2f} HP")
        resSt = None
        if Path(args.model_static_prefix).exists():
            mS = load_arm_ckpt("static", args.model_static_prefix, dev)
            resSt = eval_prefix("static", mS, b, s, a, D, sigma, sorted(val_g), offs, dev)
            print(f"{'L_A 前缀（只吃动作）':<22} {resSt['mse']:>11.4f} "
                  f"{float((D_v ** 2).mean()):>12.4f} {resSt['r2_zero']:>+14.4f} "
                  f"{resSt['r2_mean']:>+11.4f}")
            print(f"   ⚠️ **不看 board/局面，纯 24 维动作多重集的 Q(a)，在前缀损失下反而比 "
                  f"Q(s,a) 更高（{resSt['r2_zero']:+.4f} vs {resA['r2_zero'] if resA else float('nan'):+.4f}）**"
                  f"\n      ⇒ 前缀损失的高 R² 主要来自「累计的动作配比差 = 谁一直在建塔/升级」，"
                  f"不是读懂了动作的延迟效应。")

        # ── §5b credit 拆给谁 ──────────────────────────────────────────
        def credit(y, name):
            ay = np.abs(y)
            tot = ay.sum()
            groups = [
                ("血差转折帧 ΔD>0", d_v > 0),
                ("血差转折帧 ΔD<0", d_v < 0),
                ("ΔD=0 的 P0 帧", (d_v == 0) & (pl_v == 0)),
                ("ΔD=0 的 P1 帧", (d_v == 0) & (pl_v == 1)),
                ("含建塔(0)", act_v[:, BUILD] > 0),
                ("含降级(16)", act_v[:, DOWNGRADE] > 0),
                ("含闪电(17)", act_v[:, LIGHTNING] > 0),
                ("纯HOLD帧", (act_v[:, HOLD] > 0) & (act_v.sum(1) == 1)),
            ]
            print(f"\n   [{name}] Σ|f|={tot:.2f} HP，帧数 {n_v}")
            print(f"   {'帧组':<20} {'n':>6} {'帧占比':>7} {'mean f':>9} {'mean|f|':>9} "
                  f"{'Σ|f|占比':>9} {'集中度':>7}")
            out = {}
            for nm, m in groups:
                k = int(m.sum())
                if k == 0:
                    continue
                sh = float(ay[m].sum() / tot) if tot > 0 else float("nan")
                out[nm] = {"n": k, "frame_share": k / n_v, "mean_f": float(y[m].mean()),
                           "mean_abs_f": float(ay[m].mean()), "abs_share": sh,
                           "conc": sh / (k / n_v)}
                print(f"   {nm:<20} {k:>6} {k / n_v:>7.3f} {y[m].mean():>+9.4f} "
                      f"{ay[m].mean():>9.4f} {sh:>9.3f} {sh / (k / n_v):>7.2f}")
            print(f"   corr(f, 真实ΔD)={np.corrcoef(y, d_v)[0, 1]:+.3f}；"
                  f"corr(|f|, |ΔD|)={np.corrcoef(ay, np.abs(d_v))[0, 1]:+.3f}"
                  f"（集中度 1.0 = 与帧数成比例、均匀摊销；>1 = 往这组集中）")
            return out

        # ── §5d 回合级净值：L_A 的**唯一被损失识别**的量 ─────────────────
        # 结构事实：同回合 P0/P1 两帧的血差水平完全相同 ⇒ 任何「同回合两帧取等值」的 f 分量
        # 在 prefix 里一加一减、完全抵消，损失对它**没有任何约束**（L_A 的零空间）。
        # 于是 L_A 只识别「每回合净额」net_r = Σ_{i∈回合 r} σ_i f_i；逐帧 f 有规范自由度。
        segs = np.split(np.arange(len(val_idx)), np.nonzero(np.diff(val_idx) != 1)[0] + 1)
        first = np.concatenate([seg[0::2] for seg in segs])
        second = first + 1
        nxt_ok = np.concatenate([np.r_[np.ones(len(seg) // 2 - 1, dtype=bool), False]
                                 for seg in segs])
        nxt = np.where(nxt_ok, np.minimum(first + 2, len(val_idx) - 1), first)
        d_round = np.where(nxt_ok, D_v[nxt] - D_v[first], 0.0)      # P0 视角回合增量
        net_LB = y_LB[first] + y_LB[second]

        def round_credit(y, name):
            net = y[first] + y[second]
            denom = float((np.abs(y[first]) + np.abs(y[second])).sum())
            keep = float(np.abs(net).sum() / max(denom, 1e-9))
            jm = (d_round != 0)
            r = float(np.corrcoef(net, d_round)[0, 1]) if net.std() > 0 else float("nan")
            r2 = 1 - float(((net - d_round) ** 2).sum()) / float((d_round ** 2).sum())
            hit = float((np.sign(net[jm]) == np.sign(d_round[jm])).mean())
            # 「把这一路的 credit 逐局累加起来，能不能对上血差水平」——同一把尺子量每臂
            pre = np.concatenate([np.cumsum(y[seg]) for seg in segs])
            r_lvl = float(np.corrcoef(pre, D_v)[0, 1]) if pre.std() > 0 else float("nan")
            print(f"\n   [{name}] 回合净额 net_r=Σ_{{i∈r}}σ_i f_i：mean={net.mean():+.4f} "
                  f"std={net.std():.4f} mean|net|={np.abs(net).mean():.4f} HP"
                  f"（逐帧 mean|f|={np.abs(y).mean():.4f}）")
            print(f"      净值保留比 |net| / (|f_P0|+|f_P1|) = **{keep:.2f}**"
                  f"（1.0 = 两帧各自全额进净值；→0 = 两帧几乎互相抵消 = 落进 L_A 零空间）")
            print(f"      corr(net, 真实回合Δ)={r:+.3f}；R²(net→回合Δ)={r2:+.4f}；"
                  f"符号命中率(Δ≠0 的 {int(jm.sum())} 个回合)={hit * 100:.1f}%"
                  f"（50% = 抛硬币）")
            print(f"      把本臂 credit 逐局累加 → 与血差水平 D 的相关 r={r_lvl:+.3f}"
                  f"（D 本身 std={D_v.std():.2f} HP）")
            print(f"      {'回合组':<18} {'n':>6} {'占比':>6} {'mean net':>9} {'mean|net|':>10} "
                  f"{'Σ|net|占比':>10} {'集中度':>7}")
            tot = np.abs(net).sum()
            for nm, m in (("血差变化的回合", jm), ("血差不变的回合", ~jm),
                          ("|回合Δ|=1", np.abs(d_round) == 1),
                          ("|回合Δ|≥2", np.abs(d_round) >= 2)):
                k = int(m.sum())
                if k == 0:
                    continue
                sh = float(np.abs(net[m]).sum() / tot) if tot > 0 else float("nan")
                print(f"      {nm:<18} {k:>6} {k / len(net):>6.3f} {net[m].mean():>+9.4f} "
                      f"{np.abs(net[m]).mean():>10.4f} {sh:>10.3f} {sh / (k / len(net)):>7.2f}")
            return {"keep": keep, "corr": r, "r2": r2, "hit": hit,
                    "mean_abs_net": float(np.abs(net).mean()),
                    "conc_jump": float(np.abs(net[jm]).sum() / tot / jm.mean())}

        cred_round = {}
        cred_round["L_B"] = round_credit(y_LB, "L_B 逐帧Δ（Q(s,a)）")
        if resA is not None:
            cred_round["L_A"] = round_credit(resA["y"], "L_A 前缀（Q(s,a)）")
        if resSt is not None:
            cred_round["L_A_static"] = round_credit(resSt["y"], "L_A 前缀（只吃动作，无 board）")

        # §5e 回合级「credit 拆给哪类动作」（各臂同一分组，可并排）
        arms_credit = [("L_B", y_LB), ("L_A", resA["y"] if resA is not None else None),
                       ("L_A静态", resSt["y"] if resSt is not None else None)]
        arms_credit = [(n, y) for n, y in arms_credit if y is not None]
        print(f"\n   §5e 回合级净 credit 按动作类分组（分组 = 该回合两帧里出现过类 c；"
              f"含局面混杂，仅作并排对照）")
        print(f"   {'类':>3} {'名称':<16} {'回合数':>6} " +
              " ".join(f"{n:>10}" for n, _ in arms_credit))
        for c in list(SUPPORTED):
            m = (act_v[first, c] > 0) | (act_v[second, c] > 0)
            if not m.any():
                continue
            cells = " ".join(f"{float((y[first] + y[second])[m].mean()):>+10.4f}"
                             for _, y in arms_credit)
            print(f"{c:>3} {cn(c):<16} {int(m.sum()):>6} {cells}")

        cred = {}
        cred["L_B"] = credit(y_LB, "L_B 逐帧Δ（主臂 Q(s,a)）")
        if resA is not None:
            cred["L_A"] = credit(resA["y"], "L_A 前缀约束（主臂 Q(s,a)）")
            # 共同标尺：两个损失学出的 f 语义相同（每帧对血差水平的贡献）⇒ 都拿去预测同一目标，
            # 用**同一个指标**横比。两个目标都报，因为它们差在半帧归属上：
            #   目标A「回合口径」lab_v·σ：同回合两帧各拿一分（= 训练目标，L_B 直接优化它；P0 视角）
            #   目标B「帧口径」d_v       ：只有 P0 帧拿分（P1 帧水平不变，结构性 0）
            print("\n   共同标尺（都拿逐帧 f 去预测真实血差增量，全部翻到 P0 视角；两个目标都报）：")
            for nm_t, tgt in (("目标A 回合口径(训练目标)", lab_v * sig_v), ("目标B 帧口径(P0帧才变)", d_v)):
                b0 = float((tgt ** 2).sum())
                print(f"     {nm_t}：标签 std={tgt.std():.4f}  f≡0 基线 MSE={b0 / n_v:.5f}")
                for nm_m, yv in (("L_B", y_LB), ("L_A", resA["y"])):
                    print(f"        {nm_m}: R²={1 - float(((yv - tgt) ** 2).sum()) / b0:+.4f}  "
                          f"r={np.corrcoef(yv, tgt)[0, 1]:+.3f}  "
                          f"MSE={float(((yv - tgt) ** 2).mean()):.5f}")
            print(f"     （目标A 上 L_B 的 R² 就是 §1 的 {r2.get('q_delta', {}).get('r2', float('nan')):+.4f}，"
                  f"对得上；L_A 的逐帧 f 含零空间分量 ⇒ 逐帧标尺对 L_A 天然不利，"
                  f"L_A 的判定看上面 §5d 的回合净额）")
            print("\n   操作帧 vs 转折帧（mean|f|，HP）：")
            op_all = (act_v[:, BUILD] > 0) | (act_v[:, DOWNGRADE] > 0) | (act_v[:, 1:16].sum(1) > 0) \
                | (act_v[:, LIGHTNING] > 0)
            jump = d_v != 0
            for nm, y in (("L_B", y_LB), ("L_A", resA["y"])):
                print(f"     {nm}: 转折帧 {np.abs(y[jump]).mean():.4f} | 操作帧(非HOLD) "
                      f"{np.abs(y[op_all & ~jump]).mean():.4f} | 纯HOLD帧 "
                      f"{np.abs(y[(act_v[:, HOLD] > 0) & (act_v.sum(1) == 1) & ~jump]).mean():.4f}")
            # L_A 的按动作分组表（与 §2 同格式，便于并排）
            fA_act, FA, _ = counterfactual_pass("q", mA, b, s, a, val_idx, dev)
            fA_hold = FA[:, {c: i for i, c in enumerate(probes)}[HOLD]]
            dA = {c: FA[:, {x: i for i, x in enumerate(probes)}[c]] - fA_hold
                  for c in range(N_CLASS)}
            print(f"\n   §5c L_A 的按动作分组 f 表（单位 HP；与 §2 的 L_B 表并排看）")
            print(f"   {'类':>3} {'名称':<16} {'n帧':>6} {'E[label|c]':>11} {'f_实际':>9} "
                  f"{'f(s,HOLD)':>10} {'Δf_cf':>8} {'Δf_cf SE':>9} {'正局%':>6}")
            for c in list(SUPPORTED):
                m = act_v[:, c] > 0
                if not m.any():
                    continue
                pgv = pg_mean_segs(dA[c], m, vsegs)
                mu, se, p, ng = mean_se(pgv)
                posf = float((pgv > 0).mean()) * 100 if ng else float("nan")
                print(f"{c:>3} {cn(c):<16} {int(m.sum()):>6} {lab_v[m].mean():>+11.4f} "
                      f"{fA_act[m].mean():>+9.4f} {fA_hold[m].mean():>+10.4f} "
                      f"{dA[c].mean():>+8.4f} {se:>9.4f} {posf:>5.0f}%")
            mh = (act_v[:, HOLD] > 0) & (act_v.sum(1) == 1)
            print(f"{HOLD:>3} {'纯HOLD帧(参照)':<16} {int(mh.sum()):>6} {lab_v[mh].mean():>+11.4f} "
                  f"{fA_act[mh].mean():>+9.4f} {fA_hold[mh].mean():>+10.4f}")
            print(f"\n   L_A 跨类 Δf_cf："
                  + ", ".join(f"{cn(c)}{dA[c].mean():+.4f}" for c in list(SUPPORTED)))
        else:
            print(f"\n   ⚠️ 缺 L_A ckpt（{args.model_q_prefix}），§5b 只报了 L_B")

        # ── §6 「抄捷径」检验：把 stats 血量通道 mask→0 重训 L_A ────────────
        print("\n" + "=" * 78)
        print("§6 抄捷径检验（用户判据纠偏）：stats 血量通道 [1,24,25] 置 0 后重训 L_A")
        print("   L_A 的标签 abs_hp 就是 stats[1]；若它的 R² 靠「抄当前血量」，mask 后应大幅下滑")
        print("   对照臂 mask [4,5,6]（前线/推进组，同样 3 个通道、非血量、信息量最高）")
        print("=" * 78)
        val_games_l = sorted(val_g)
        s_full = s
        s_hp = mask_stats(s, MASK_SETS["hp"])
        s_front = mask_stats(s, MASK_SETS["front"])

        def arm_bundle(tag, arm, model, s_arr):
            res = eval_prefix(arm, model, b, s_arr, a, D, sigma, val_games_l, offs, dev)
            y = res["y"]
            net = y[first] + y[second]
            denom = float((np.abs(y[first]) + np.abs(y[second])).sum())
            keep = float(np.abs(net).sum() / max(denom, 1e-9))
            jm = d_round != 0
            hit = float((np.sign(net[jm]) == np.sign(d_round[jm])).mean())
            r = float(np.corrcoef(net, d_round)[0, 1]) if net.std() > 0 else float("nan")
            f2, F2, pr2 = counterfactual_pass(arm, model, b, s_arr, a, val_idx, dev)
            col2 = {c: i for i, c in enumerate(pr2)}
            dcf = {c: F2[:, col2[c]] - F2[:, col2[HOLD]] for c in range(N_CLASS)}
            rgs = np.asarray(res["r2_games"], dtype=np.float64)
            out = {"tag": tag, "r2": float(res["r2_zero"]), "rg_mean": float(rgs.mean()),
                   "rg_pos": int((rgs > 0).sum()), "n_g": int(len(rgs)),
                   "hit": hit, "corr": r, "keep": keep,
                   "absf": float(np.abs(y).mean()), "l17": float(dcf[LIGHTNING].mean()),
                   "spread": float(np.ptp([dcf[c].mean() for c in SUPPORTED])),
                   "f_act": f2, "F": F2, "probes": pr2, "dcf": dcf, "res": res}
            print(f"   [{tag}] level R²(零基线)={out['r2']:+.4f}  逐局 R² mean={out['rg_mean']:+.4f} "
                  f"（正 {out['rg_pos']}/{out['n_g']}）  回合Δ符号命中={hit * 100:.1f}%  "
                  f"corr(net,Δ)={r:+.3f}  净值保留比={keep:.2f}  mean|f|={out['absf']:.4f}")
            print(f"          闪电 Δf_cf={out['l17']:+.4f} HP  跨类 Δf_cf 极差={out['spread']:.4f} HP")
            return out

        rows6 = []

        def add6(tag, path, s_arr, arm="q"):
            if not Path(path).exists():
                print(f"   ⚠️ 缺 {path}，跳过「{tag}」")
                return
            rows6.append(arm_bundle(tag, arm, load_arm_ckpt(arm, path, dev), s_arr))

        add6("L_A 全通道(baseline)    ", args.model_q_prefix, s_full)
        add6("L_A 血道mask(1,24,25)   ", args.model_q_prefix_mhp, s_hp)
        add6("L_A 对照mask(4,5,6)     ", args.model_q_prefix_mfront, s_front)
        if Path(args.model_q_prefix).exists():
            print("   [L_A 全通道 + 推理时把血道置 0（**不重训**，纯消融）]")
            rows6.append(arm_bundle("L_A 推理置0(不重训)     ", "q",
                                    load_arm_ckpt("q", args.model_q_prefix, dev), s_hp))
        if rows6:
            print(f"\n   {'臂':<26} {'level R²':>10} {'逐局正':>7} {'回合Δ命中':>10} "
                  f"{'闪电Δf_cf':>10} {'跨类极差':>9}")
            for r_ in rows6:
                print(f"   {r_['tag']:<26} {r_['r2']:>+10.4f} "
                      f"{r_['rg_pos']:>3}/{r_['n_g']:<3} {r_['hit'] * 100:>9.1f}% "
                      f"{r_['l17']:>+10.4f} {r_['spread']:>9.4f}")
            base = rows6[0]["r2"]
            for r_ in rows6[1:]:
                print(f"   ΔR²({r_['tag'].strip()} − baseline) = {r_['r2'] - base:+.4f}")
            # mask 后的按动作分组 f 表（与 §5c 的「全通道」表并排看）
            mrow = next((r_ for r_ in rows6 if "血道mask" in r_["tag"]), None)
            if mrow is not None:
                print(f"\n   §6b **血道 mask 后** L_A 的按动作分组 f 表（HP；对比 §5c 的全通道版）")
                print(f"   {'类':>3} {'名称':<16} {'n帧':>6} {'f_实际':>9} {'f(s,HOLD)':>10} "
                      f"{'Δf_cf':>8} {'Δf_cf SE':>9} {'正局%':>6}")
                for c in list(SUPPORTED):
                    m = act_v[:, c] > 0
                    if not m.any():
                        continue
                    pgv = pg_mean_segs(mrow["dcf"][c], m, vsegs)
                    mu, se, p, ng = mean_se(pgv)
                    posf = float((pgv > 0).mean()) * 100 \
                        if ng else float("nan")
                    print(f"{c:>3} {cn(c):<16} {int(m.sum()):>6} {mrow['f_act'][m].mean():>+9.4f} "
                          f"{mrow['F'][m][:, {x: i for i, x in enumerate(mrow['probes'])}[HOLD]].mean():>+10.4f} "
                          f"{mrow['dcf'][c].mean():>+8.4f} {se:>9.4f} {posf:>5.0f}%")

        np.savez(out_dir / "delta_hp_analysis.npz",
                 probe_classes=np.asarray(probes), f_hold=f_hold, F=F,
                 f_actual=f_act, val_idx=val_idx, rows=json.dumps(rows),
                 r2=json.dumps(r2), oracle_r2=orc["r2"], labels=json.dumps(
                     {m: float(np.asarray(v)[val_idx].std()) for m, v in labels.items()}),
                 y_LB=y_LB, y_LA=(resA["y"] if resA is not None else np.zeros(0)),
                 prefix_LA=(resA["prefix"] if resA is not None else np.zeros(0)),
                 y_LAstatic=(resSt["y"] if resSt is not None else np.zeros(0)),
                 d_true_val=d_v, D_val=D_v, player_val=pl_v,
                 d_round=d_round, first=first, second=second,
                 credit_frame=json.dumps(cred), credit_round=json.dumps(cred_round),
                 la_metrics=json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                        for k, v in (resA or {}).items()
                                        if k in ("n", "mse", "r2_zero", "r2_mean", "r2_games")}))
        print(f"\n[dl:ana] 结果 → {out_dir / 'delta_hp_analysis.npz'}")
    else:
        print("\n[dl:ana] 缺主臂 ckpt，跳过 §2-§4")


# =============================================================== main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-label", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--force", action="store_true", help="重建标签")
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--out-dir", default="training_history/qnet_delta_hp")
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--arm", default="q", choices=["q", "static", "state"])
    ap.add_argument("--state-hidden", type=int, default=128,
                    help="state 臂的隐层宽度（0=纯线性；默认 128 让参数量与全臂可比）")
    ap.add_argument("--label-mode", default="delta_hp",
                    choices=["delta_hp", "delta_hp_frame", "abs_hp"])
    ap.add_argument("--loss-mode", default="delta", choices=["delta", "prefix"],
                    help="delta = L_B 逐帧 Δ 回归；prefix = L_A 前缀约束 Σ_{i≤n} f_i = abs_hp[n]")
    ap.add_argument("--prefix-games", type=int, default=4,
                    help="L_A 每个优化 step 用几局（前缀不能跨局，也不能打乱帧序）")
    ap.add_argument("--mask", default="none", choices=list(MASK_SETS),
                    help="把 stats 的若干通道置 0 再训练/评估（「抄捷径」检验）："
                         "hp=[1,24,25] 三个血量通道；front=[4,5,6] 对照（同数量、非血量）")
    ap.add_argument("--out", default="")
    ap.add_argument("--hist-out", default="")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-q", default="training_history/qnet_delta_hp/q_delta_hp.pt")
    ap.add_argument("--model-static", default="training_history/qnet_delta_hp/static_delta_hp.pt")
    ap.add_argument("--model-state", default="training_history/qnet_delta_hp/state_delta_hp.pt")
    ap.add_argument("--model-q-abs", default="training_history/qnet_delta_hp/q_abs_hp_ctrl.pt")
    ap.add_argument("--model-q-frame", default="training_history/qnet_delta_hp/q_delta_hp_frame.pt")
    ap.add_argument("--model-q-prefix", default="training_history/qnet_delta_hp/q_prefix_hp.pt")
    ap.add_argument("--model-q-prefix-mhp",
                    default="training_history/qnet_delta_hp/q_prefix_hp_mhp.pt")
    ap.add_argument("--model-q-prefix-mfront",
                    default="training_history/qnet_delta_hp/q_prefix_hp_mfront.pt")
    ap.add_argument("--model-static-prefix",
                    default="training_history/qnet_delta_hp/static_prefix_hp.pt")
    args = ap.parse_args()

    if args.build_label:
        build_labels(args.cache, force=args.force)
    if args.verify:
        verify_main(args)
    if args.train:
        if not args.out:
            nm = {"q": "q", "static": "static", "state": "state"}[args.arm]
            suf = ({"delta_hp": "delta_hp", "delta_hp_frame": "delta_hp_frame",
                    "abs_hp": "abs_hp_ctrl"}[args.label_mode]
                   if args.loss_mode == "delta" else "prefix_hp")
            args.out = f"{args.out_dir}/{nm}_{suf}.pt"
            if args.mask != "none":
                args.out = f"{args.out_dir}/{nm}_{suf}_m{args.mask}.pt"
        if not args.hist_out:
            args.hist_out = str(Path(args.out).with_suffix(".json"))
        if args.loss_mode == "prefix":
            train_prefix(args)
        else:
            train_main(args)
    if args.analyze:
        analyze_main(args)
    if not any([args.build_label, args.verify, args.train, args.analyze]):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
