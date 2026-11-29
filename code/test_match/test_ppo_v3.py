"""PPO v3 · M0 单测（20 个，全部**不跑对弈**、不碰真实训练）。

`python code/test_match/test_ppo_v3.py`（或 `python code/my_ai/az_intent/ppo_v3.py --selftest`）。

| # | 测什么 | 判据 |
|---|---|---|
| T1 | `ratio@epoch0 == 1`（B1 回归） | `epochs=1, apply=False` ⇒ `max|ratio−1| < 1e-6` |
| T2 | `logp_old` 可逐位复算（B1 的正解） | 同张量 `<1e-9`；跨内存块/打乱 `<1e-6`；错位对照 ≫ |
| T3 | mask 生效（B2 回归） | 非法槽位 logπ 恰为 `-inf`；`exp(logπ)` 合法项和 = 1 |
| T4 | γ=1,λ=1 望远镜恒等式 | `G_t == Σr − prefix_{<t}`（`<1e-9`） |
| T5 | 座位反对称（§7.2.2，**关 aux** 隔离） | 分座位 `A_mean` 符号相反、样本数平衡 ≤5%、归一化后均值 ≈0 |
| T6 | 跨局/跨座位不串 | 两 `game_id`、同局两 `seat` 交错 ⇒ 与分开算逐位相同 |
| T7 | 动作集合法性 + 与 decode 一致（真 dp） | 每类 `can_apply`；可用性判据与 `decode_action` **逐类一致**（不合法就过滤） |
| T8 | 热启（真 ckpt） | 5 张量逐位；骨干冻结；头参数 = `128·M+M` |
| **T9** | **直接子类型升级（§3.3.1①）** | BASIC 塔 ⇒ 恰好 **4** 个升级类 `{1,5,9,13}`；HEAVY 塔 ⇒ `{2,3,4}`；op = `UPGRADE(tower_id, 子类型)` |
| **T10** | **空地只有建塔** | 初始局面合法动作 = `{HOLD, BUILD}`，`len==2`（类 1-15 全被过滤） |
| **T11** | **超武必须当场买得起（§3.3.1②）** | `coins<90` ⇒ 闪电不在；`coins≥90` ⇒ 在；`cd>0` ⇒ 不在 |
| **T12** | **aux 决策内中心化（§5.4）** | `Σ_{legal}(Q−mean)=0`（`<1e-6`）；合成轨迹 `|Σaux| < 10%·Σ|r|`；λ=0 ⇒ 恒等 |
| **T13** | **真位置层接线**（s1hp，H 缩到 2） | 返回 op `can_apply`、落在合法掩码内、重复调用同解 |
| **T20** | **零初始化残差 MLP 头（M9，`--head-mlp {0,64}`）** | `64` vs `0` 的 logits `max|Δ| == 0.0`；参数 56,136 → 62,496；BN=0 且 train/eval 逐位；`W2≠0` 后交互项 ≠ 0；`ratio@epoch0 < 1e-5`；ckpt 往返 + `64` 配 `--head-mlp 0` 抛错 |
| **T21** | **预分配 buffer 等价（M13）** | 同一批 rows 走 `copy`（`np.stack`）与 `prealloc`（`np.empty`+逐行写）⇒ **所有列逐位相同**；再测**共享内存**版（生产路径）；fp32/fp16 各一遍 |
| **T22** | **board fp16 一致性（M13）** | (a) buffer 的 board dtype = `float16` 且 == `board32.astype(fp16)`；(b) update 侧前向（fp16 列）与 rollout 侧（`fp16→fp32`）logits **逐位相同 0.0**；(c) 与 fp32 前向的 logits 差 ≤ 1e-3；(d) `ratio@epoch0 ≤ 1e-5` |
| **T23** | **`critic=none` 逐位回归（M14）** | 与"改前 `update` 的逐字复刻"在同一 buffer 上比：**所有共有日志字段逐位相等** + `apply=True` 的最终权重 `max|Δ| == 0`；新字段恒为 `None`；参数总量不变（没多出 4,865） |
| **T24** | **critic + GAE(λ<1)（M14）** | (a) `compute_gae` vs 朴素双重循环 `<1e-9`；(b) `lam<1 & critic=none` 三处入口都抛错；(c) `V≡0` ⇒ 折扣求和（λ<1 是 **γλ**、λ=1 是 γ）；(d) `explained_var`：完美 V = 1.0、V≡0 = 0.0、V=−R < −1；(e) `critic=vsmall` 的 `ratio@epoch0 ≤ 1e-5` 且 logits 与 none **逐位相同**；(f) value head 4,865 参数 / BN=0 / `train_scope` 三档都可训 |

每个测试都打印 `[PASS]` 行；任一失败 ⇒ 非零退出（**不绕过**）。
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game",
           _REPO_ROOT / "code" / "cpp_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3 as P  # noqa: E402
from my_ai.az_intent import ppo_v3_pos as POS  # noqa: E402 —— 位置层/可用集（已拆成独立模块）
from my_ai.az_intent.ppo_v3 import (  # noqa: E402
    AUX_CKPT, CONSERVATIVE_MACRO_CLASSES, DEFAULT_CKPT, HOLD_CLS, NUM_CLASSES, PPOTrainer,
    Policy, RolloutBuffer, assert_cpp_engine, available_classes, aux_for_buffer,
    class_semantics, compute_returns, decode_action, direct_child_class, engine_tag,
    logprobs_by_macro, macro_classes, make_synthetic_buffer, masked_entropy,
    masked_log_softmax, step_decision)

TORCH_THREADS = 1
ALL_CLASSES = frozenset(range(NUM_CLASSES))     # 测试里显式传，避免被外部 env 干扰


def _utf8_stdout() -> None:
    """Windows 控制台默认 GBK ⇒ `✓/−/⇒/π` 会 UnicodeEncodeError（实测踩过）；改成 utf-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                        # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
            pass


def _tiny(seed: int = 0) -> Policy:
    return Policy(backend="tiny", seed=seed)


def _op_key(op) -> tuple[int, int, int]:
    return (int(op.op_type), int(op.arg0), int(op.arg1))


def _abuf(rewards, game_ids, seats, n_macro=None, logp_old=0.0):
    """由奖励/分组列造一个最小 buffer（board/stats 全 0；只有 reward/game/seat 有意义）。"""
    r = torch.as_tensor(rewards, dtype=torch.float64)
    n = int(r.shape[0])
    m = int(n_macro if n_macro is not None else len(macro_classes()))
    cols = {"board": torch.zeros(n, 28, 19, 19), "stats": torch.zeros(n, 42),
            "player": torch.zeros(n, dtype=torch.int64), "seat": torch.as_tensor(seats),
            "macro_id": torch.zeros(n, dtype=torch.int64),
            "avail_mask": torch.zeros(n, m, dtype=torch.bool),
            "logp_old": torch.full((n,), float(logp_old)), "reward": r,
            "round": torch.arange(n), "game_id": torch.as_tensor(game_ids)}
    cols["avail_mask"][:, 0] = True
    return RolloutBuffer.from_arrays(cols)


# ─── T1：ratio@epoch0 == 1（B1 的回归） ─────────────────────────────────────
def t1_ratio_epoch0(verbose: bool = True) -> str:
    pol = _tiny()
    buf = make_synthetic_buffer(pol, 128, seed=11)
    log = PPOTrainer(pol, seed=7).update(buf, epochs=1, minibatch=64, apply=False, aux_lam=0.0)
    dev = log["ratio_dev_max"]
    assert dev < 1e-6, f"epoch0 的 max|ratio-1| = {dev:.3e} ≥ 1e-6（B1 没修好？）"
    pol2 = _tiny()
    buf2 = make_synthetic_buffer(pol2, 128, seed=11)
    log2 = PPOTrainer(pol2, seed=7).update(buf2, epochs=1, minibatch=64, apply=True, aux_lam=0.0)
    assert log2["ratio_dev_max"] > 0.0, "step 后 ratio 仍恒为 1 ⇒ ratio 没接上策略"
    return (f"epoch0 max|ratio-1| = {dev:.3e} (<1e-6)；step 后 max|ratio-1| = "
            f"{log2['ratio_dev_max']:.3e} (>0，非空洞)；ratio_p50 = {log['ratio_p50']:.9f}")


# ─── T2：logp_old 可逐位复算 ────────────────────────────────────────────────
def t2_logp_recompute(verbose: bool = True) -> str:
    """⚠️ 实测：**同一张量**重算逐位相同（0.0）；但 buffer 的列是 `stack` 出来的另一块内存 ⇒
    CPU 卷积/GEMM 换内存对齐会走不同 kernel，logp 偶尔差 **1 ulp = 1.19e-07**（6 次里约 1 次）。
    ⇒ 「同张量」用 `<1e-9`，「跨块/打乱」用 `<1e-6`（= 设计 §7.3 的 `ratio@epoch0 ±1e-6` 同尺度），
    另加**错位 1 个下标**的对照组（B1 型错误是 O(1)，不会被 1e-6 吞掉）。
    """
    pol = _tiny()
    buf = make_synthetic_buffer(pol, 64, seed=22)
    cols = buf.tensors()

    def recompute(board, stats, avail, mid):
        with torch.no_grad():
            lp = masked_log_softmax(pol({"board": board, "stats": stats}), avail)
        return lp.gather(1, mid.view(-1, 1)).squeeze(1)

    r1 = recompute(cols["board"], cols["stats"], cols["avail_mask"], cols["macro_id"])
    r2 = recompute(cols["board"], cols["stats"], cols["avail_mask"], cols["macro_id"])
    d_same = float((r1 - r2).abs().max())                  # ① 同一张量重算两次
    d_store = float((r1 - buf.logp_old).abs().max())       # ② 与存下的列比（另一块内存）
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(3))
    d_perm = float((recompute(cols["board"][perm], cols["stats"][perm],
                              cols["avail_mask"][perm], cols["macro_id"][perm])
                    - buf.logp_old[perm]).abs().max())     # ③ 打乱顺序（B1 的现场）
    d_wrong = float((r1 - torch.roll(buf.logp_old, 1)).abs().max())   # ④ 错位 1 个下标
    assert d_same < 1e-9, f"同一张量重算不稳定：{d_same:.3e}"
    assert d_store < 1e-6, f"与存下的 logp_old 差 {d_store:.3e} ≥ 1e-6"
    assert d_perm < 1e-6, f"打乱序复算差 {d_perm:.3e} ≥ 1e-6"
    assert d_wrong > 1e-2, f"错位对照只有 {d_wrong:.3e}，这条断言是空洞的"
    return (f"同张量重算 Δ={d_same:.1e}（<1e-9）；与存下的列 Δ={d_store:.2e}、打乱序 Δ="
            f"{d_perm:.2e}（<1e-6，1 ulp 来自跨内存块的 kernel 选择）；"
            f"错位对照 Δ={d_wrong:.2e}（≫1e-6 ⇒ 断言非空洞）")


# ─── T3：mask 生效（B2 的回归） ─────────────────────────────────────────────
def t3_mask_effective(verbose: bool = True) -> str:
    m = len(macro_classes())
    g = torch.Generator().manual_seed(33)
    logits = torch.randn(16, m, generator=g)
    avail = torch.rand(16, m, generator=g) < 0.5
    avail[:, 0] = True
    logp = masked_log_softmax(logits, avail)
    illegal = ~avail
    assert torch.isinf(logp[illegal]).all() and (logp[illegal] < 0).all(), "非法槽位不是 -inf"
    dev = float((logp.exp().sum(dim=-1) - 1.0).abs().max())
    assert dev < 1e-6, f"exp(logπ) 合法项和偏离 1：{dev:.3e}"
    only = torch.zeros(1, m, dtype=torch.bool)
    only[0, 0] = True
    lp = masked_log_softmax(torch.linspace(5.0, -5.0, m).view(1, -1), only)
    assert abs(float(lp[0, 0])) < 1e-9 and torch.isinf(lp[0, 1:]).all()
    return (f"M={m}：非法槽位 logπ 全是 -inf（{int(illegal.sum())} 个）；Σ_{'{合法}'}exp(logπ) "
            f"最大偏差 {dev:.3e}；只留 HOLD 时 logπ[HOLD] = {float(lp[0, 0]):.1e}")


# ─── T4：γ=1,λ=1 的望远镜恒等式 ─────────────────────────────────────────────
def t4_telescoping(verbose: bool = True) -> str:
    rewards = np.random.default_rng(0).integers(-3, 4, size=32).astype(np.float64)
    buf = _abuf(rewards, [0] * 32, [0] * 32)
    G = compute_returns(buf, gamma=1.0, lam=1.0).numpy()
    ref = rewards.sum() - np.concatenate([[0.0], np.cumsum(rewards)[:-1]])
    dev = float(np.abs(G - ref).max())
    assert dev < 1e-9, f"G_t != Σr − prefix_{{<t}}：max|Δ| = {dev:.3e}"
    try:
        compute_returns(buf, gamma=1.0, lam=0.95)
        raise AssertionError("lam=0.95 竟然被接受了（v3 必须拒绝）")
    except AssertionError as exc:
        assert "critic" in str(exc), f"拒绝理由不对：{exc}"
    return (f"32 步随机奖励：max|G_t − (Σr − prefix_{{<t}})| = {dev:.3e}（<1e-9）；"
            f"G_0 = {G[0]:.1f} = Σr = {rewards.sum():.1f}；lam=0.95 被拒 ✓")


# ─── T5：座位反对称（§7.2.2；**关 aux** 隔离） ──────────────────────────────
def t5_seat_antisymmetry(verbose: bool = True) -> str:
    n_games, per_game = 8, 8
    rewards, gids, seats = [], [], []
    for g in range(n_games):
        for _k in range(per_game):
            rewards.extend([3.0, -5.0])          # 座位 0 全 +3，座位 1 全 −5（|A| 不同）
            gids.extend([g, g])
            seats.extend([0, 1])
    buf = _abuf(rewards, gids, seats)
    # aux 不是反对称的 ⇒ 这条检查必须在**环境回报**上做（update 内部用的是 g_env，见 §7.2.2 注）
    log = PPOTrainer(_tiny(), seed=7).update(buf, epochs=1, minibatch=64, apply=False, aux_lam=0.0)
    m0, m1 = log["adv_mean_seat0"], log["adv_mean_seat1"]
    assert m0 > 0 > m1, f"分座位 A_mean 没符号相反：seat0={m0:.3f} seat1={m1:.3f}"
    assert log["seat_sign_opposite"] is True
    assert log["seat_imbalance"] <= 0.05, f"样本数不平衡 {log['seat_imbalance']:.2%} > 5%"
    assert abs(log["adv_mean_after_norm"]) < 1e-5, \
        f"归一化后整体均值 {log['adv_mean_after_norm']:.3e} 不为 0"
    ratio = abs(m0 / m1)
    assert abs(ratio - 3 / 5) < 0.02, f"|A_mean| 比 {ratio:.3f} 与奖励比 3/5 不符"
    return (f"seat0 A_mean={m0:+.3f} / seat1 A_mean={m1:+.3f}（符号相反 ✓，|比|={ratio:.3f}≈3/5）；"
            f"n0=n1={log['n_seat0']}（imbalance={log['seat_imbalance']:.1%}≤5%）；"
            f"归一化后 mean={log['adv_mean_after_norm']:+.1e}≈0")


# ─── T6：跨局/跨座位不串 ────────────────────────────────────────────────────
def t6_no_cross_game_leak(verbose: bool = True) -> str:
    rewards = [1.0, 10.0, 2.0, 20.0, 3.0, 100.0, 4.0]
    gids = [0, 1, 0, 1, 0, 9, 9]
    seats = [0, 0, 0, 0, 0, 1, 0]
    G = compute_returns(_abuf(rewards, gids, seats)).numpy()
    g0 = compute_returns(_abuf([1.0, 2.0, 3.0], [0, 0, 0], [0, 0, 0])).numpy()
    g1 = compute_returns(_abuf([10.0, 20.0], [1, 1], [0, 0])).numpy()
    g9s0 = compute_returns(_abuf([4.0], [9], [0])).numpy()
    g9s1 = compute_returns(_abuf([100.0], [9], [1])).numpy()
    exp = np.array([g0[0], g1[0], g0[1], g1[1], g0[2], g9s1[0], g9s0[0]])
    dev = float(np.abs(G - exp).max())
    assert dev < 1e-12, f"交错结果与分开算不一致：max|Δ| = {dev:.3e}（G={G}, exp={exp}）"
    return (f"交错 G = {[round(float(x), 1) for x in G]} == 分开算 "
            f"{[round(float(x), 1) for x in exp]}（max|Δ| = {dev:.1e}）；同局两座位各自独立"
            f"（g9: seat1 {g9s1[0]:.0f} / seat0 {g9s0[0]:.0f}）")


# ─── 真 dp 的小工具（T7/T9/T10/T11/T13 共用） ──────────────────────────────
def _real_state(rounds: int = 0, coins: float | None = None, *, facade: bool = False):
    if facade:
        try:                                     # C++ 引擎（快 ~37×，s1hp 用；不可用则退回 Python）
            from my_ai.az_intent.game_state_facade import GameStateFacade
            s = GameStateFacade.initial(seed=0, cold_handle_rule_illegal=True)
        except Exception:                        # noqa: BLE001
            from SDK.backend.engine import GameState
            s = GameState.initial(seed=0, cold_handle_rule_illegal=True)
    else:
        from SDK.backend.engine import GameState
        s = GameState.initial(seed=0, cold_handle_rule_illegal=True)
    for _ in range(int(rounds)):
        s.advance_round()
    if coins is not None:
        s.coins[0] = int(coins)
    return s


def _avail(state, macro=None) -> list[tuple[int, int]]:
    return available_classes(state, 0, macro=macro, allowed=ALL_CLASSES)


def _apply(state, ops) -> None:
    state.apply_operation_list(0, list(ops))


# ─── T7：动作集合法性 + 与 decode 一致（真 dp） ─────────────────────────────
def t7_action_set_legality(verbose: bool = True) -> str:
    """① HOLD 恒在；② 每类 `decode_action` 成功且 `can_apply`；③ **可用性判据与 decode 逐类一致**
    （`available` 里的类必须能解码；不在里面的类必须解不出来或 `can_apply` 失败）；④ 期望动作数。"""
    old_h = POS.S1HP_H
    POS.S1HP_H = 2                                        # 只为省时间（每格成本 ∝ H）
    try:
        def check(state, tag):
            av = _avail(state)
            cls_set = {c for _m, c in av}
            assert HOLD_CLS in cls_set, f"{tag}: HOLD 不在动作集里"
            for _m, cls in av:                          # 可用 ⇒ 必须能解码且可执行
                op = decode_action(state, 0, cls)
                if cls == HOLD_CLS:
                    assert op is None, f"{tag}: HOLD 竟产生了 op"
                    continue
                assert op is not None, f"{tag}: 类 {cls} 在可用集里却解不出来"
                assert state.can_apply_operation(0, op), f"{tag}: 类 {cls} 的 op 不可执行"
            for cls in range(NUM_CLASSES):               # 不可用 ⇒ 必须有理由
                if cls in cls_set:
                    continue
                op = decode_action(state, 0, cls)
                assert op is None or not state.can_apply_operation(
                    0, op) or cls == HOLD_CLS, \
                    f"{tag}: 类 {cls} 可执行却不在可用集里（采样不到合法动作）"
            return cls_set

        s = _real_state(coins=50, facade=True)          # 引擎红线：s1hp 只许 C++ facade
        cls0 = check(s, "初始局面")
        assert cls0 == {0, HOLD_CLS}, f"初始局面应为 {{0,23}}，实际 {sorted(cls0)}"
        s = _real_state(rounds=40, coins=400, facade=True)
        cls1 = check(s, "金币 400（无塔）")
        assert 0 < len(cls1) and 1 not in cls1 and 16 not in cls1, f"无塔时不该有升级/降级：{sorted(cls1)}"
        assert 17 in cls1, "金币 400、cd 0 ⇒ 闪电必须在动作集里"
        for c, cost in ((18, 135), (19, 60), (20, 60)):   # 冷却 + 买得起 + 有候选落点
            targets = s.towers_of(1) if c == 18 else s.ants_of(0)
            want = bool(targets) and int(s.weapon_cooldowns[0, c - 16]) == 0 and 400 >= cost
            assert (c in cls1) == want, f"类 {c} 出现条件错（want={want}）"
        _apply(s, [decode_action(s, 0, 0)])               # 建一座塔 ⇒ 升级/降级出现
        s.advance_round()
        s.coins[0] = 400
        cls2 = check(s, "有塔之后")
        assert {1, 5, 9, 13} <= cls2, f"BASIC 塔的直接子类型应可升：{sorted(cls2)}"
        assert 16 in cls2, "有塔 ⇒ 降级必须在动作集里"
        return (f"初始 {sorted(cls0)}（{len(cls0)} 个）；金币 400 无塔 → {len(cls1)} 个 {sorted(cls1)}；"
                f"建塔后 {len(cls2)} 个 {sorted(cls2)}；可用集与 decode **逐类一致**、op 全 can_apply ✓")
    finally:
        POS.S1HP_H = old_h


# ─── T8：热启（真 ckpt） ────────────────────────────────────────────────────
def t8_warm_start(verbose: bool = True) -> str:
    if not DEFAULT_CKPT.exists():
        raise AssertionError(f"找不到热启 ckpt：{DEFAULT_CKPT}（M0 的必要条件）")
    cs = torch.load(str(DEFAULT_CKPT), map_location="cpu", weights_only=False)["class_state"]
    pol = Policy(ckpt_path=DEFAULT_CKPT, warm_start=True, head_stats=True)
    last = len(pol.enc.resblocks) - 1
    pairs = {"initial_conv.0.weight": pol.enc.initial_conv[0].weight,
             "resblocks.0.conv1.weight": pol.enc.resblocks[0].conv1.weight,
             f"resblocks.{last}.conv2.weight": pol.enc.resblocks[-1].conv2.weight,
             "stats_mlp.0.weight": pol.enc.stats_mlp[0].weight,
             "policy_base.0.weight": pol.enc.policy_base[0].weight}
    bad = [k for k, v in pairs.items() if not torch.equal(v.detach().cpu(), cs[k].cpu())]
    assert not bad, f"热启后权重不一致：{bad}"
    assert all(not p.requires_grad for p in pol.enc.parameters()), "骨干没冻住"
    counts = pol.param_counts()
    assert counts["trainable"] == pol.class_head.weight.numel() + pol.class_head.bias.numel()
    with torch.no_grad():
        logits = pol({"board": torch.zeros(28, 19, 19), "stats": torch.zeros(42)})
    assert tuple(logits.shape) == (len(macro_classes()),), f"logits 形状 {tuple(logits.shape)} 不对"
    return (f"逐位热启 {len(pairs)} 个张量 ✓（{cs['initial_conv.0.weight'].shape[0]} 通道、"
            f"{last + 1} 个 resblock）；骨干全冻结；head_stats={pol.head_stats}；可训练 "
            f"{counts['trainable']} / 骨干 {counts['backbone']} 参数；前向 logits = {tuple(logits.shape)}")


# ─── T9：直接子类型升级（§3.3.1① 的核心） ─────────────────────────────────
def t9_direct_child_upgrades(verbose: bool = True) -> str:
    """BASIC 塔上合法升级 = **恰好 4 个**（HEAVY/QUICK/MORTAR/PRODUCER 对应的类 1/5/9/13），
    **不是** 15 个可达类型；每个 op 都是 `UPGRADE_TOWER(tower_id, 直接子类型)`。
    再升到 HEAVY 后，合法升级变成 `{2,3,4}`（HEAVY_PLUS/ICE/BEWITCH）。"""
    s = _real_state(rounds=40, coins=400)
    _apply(s, [decode_action(s, 0, 0, pos_fn=lambda st, pl, cl: _stub_build(st))])
    s.advance_round()
    s.coins[0] = 400
    tower = s.towers_of(0)[0]
    assert tower.tower_type.name == "BASIC", f"期望 BASIC 塔，实际 {tower.tower_type.name}"
    up = {c: _op_key(decode_action(s, 0, c)) for c in range(1, 16)
          if c in {m for _m, m in _avail(s)}}
    assert sorted(up) == [1, 5, 9, 13], f"BASIC 的直接子类型类应恰为 [1,5,9,13]，实际 {sorted(up)}"
    children = {1: "HEAVY", 5: "QUICK", 9: "MORTAR", 13: "PRODUCER"}
    for c, key in up.items():
        assert key[0] == 12 and key[1] == int(tower.tower_id), f"类 {c} 的 op 不是 UPGRADE(tower, ·)：{key}"
        assert key[2] == _child_type(int(tower.tower_type), c), \
            f"类 {c} 的 op 目标不是直接子类型：{key}"
        assert direct_child_class(tower.tower_type, c) == key[2]
    # 升到 HEAVY ⇒ 下一层：{HEAVY_PLUS(2), ICE(3), BEWITCH(4)}
    _apply(s, [decode_action(s, 0, 1)])
    s.advance_round()
    s.coins[0] = 400
    t2 = s.towers_of(0)[0]
    assert t2.tower_type.name == "HEAVY", f"期望 HEAVY，实际 {t2.tower_type.name}"
    up2 = sorted({m for _m, m in _avail(s) if 1 <= m <= 15})
    assert up2 == [2, 3, 4], f"HEAVY 塔的直接子类型类应恰为 [2,3,4]，实际 {up2}"
    return (f"BASIC 塔：升级类 = {sorted(up)}（4 个，孩子 = {children}），每个 op 都是 "
            f"UPGRADE(id={int(tower.tower_id)}, 子类型)；升到 HEAVY 后 = {up2}（3 个）⇒ "
            f"**15 种可达类型没有混进来** ✓")


def _child_type(tower_type, cls: int) -> int:
    v = direct_child_class(tower_type, cls)
    assert v is not None
    return v


def _stub_build(state):
    """T9 用：建塔位置的 stub（省掉 s1hp；只要求"某个合法格"）。"""
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    occ = {(int(t.x), int(t.y)) for t in state.towers_of(0)}
    for (x, y) in HIGHLAND_CELLS[0]:
        op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
        if (int(x), int(y)) not in occ and state.can_apply_operation(0, op):
            return (int(OperationType.BUILD_TOWER), int(x), int(y))
    return None


# ─── T10：空地只有建塔 ──────────────────────────────────────────────────────
def t10_empty_ground_only_build(verbose: bool = True) -> str:
    from SDK.utils.constants import OperationType

    s = _real_state(coins=50)                          # 买得起建塔(15)、买不起闪电(90)
    av = _avail(s)
    cls_set = {c for _m, c in av}
    assert cls_set == {0, HOLD_CLS}, f"空地 + 金币够建塔 ⇒ 合法动作应为 {{0,23}}，实际 {sorted(cls_set)}"
    assert len(av) == 2, f"len(动作集) 应为 2，实际 {len(av)}"
    for c in range(1, 16):                             # 类 1-15 因"无塔可升"被过滤
        op = decode_action(s, 0, c, pos_fn=lambda st, pl, cl: _stub_build(st))
        assert op is None or int(op.op_type) != int(OperationType.UPGRADE_TOWER)
    return (f"空地（金币 50）：动作集 = {sorted(cls_set)}，len={len(av)}；类 1-15 全被过滤"
            f"（没有己方塔可升）✓")


# ─── T11：超武必须当场买得起（§3.3.1②） ───────────────────────────────────
def t11_superweapon_must_afford(verbose: bool = True) -> str:
    s = _real_state(coins=50)                          # 50 < 90
    assert 17 not in {c for _m, c in _avail(s)}, "coins=50 < 90 ⇒ 闪电不该在动作集里"
    s.coins[0] = 90
    assert 17 in {c for _m, c in _avail(s)}, "coins=90 ≥ 90 ⇒ 闪电必须在动作集里"
    s.coins[0] = 50                                    # 冷却>0 ⇒ 也不在
    s.weapon_cooldowns[0, 1] = 5                       # SuperWeaponType.LIGHTNING_STORM = 1
    s.coins[0] = 400
    assert 17 not in {c for _m, c in _avail(s)}, "cd>0 ⇒ 闪电不该在动作集里"
    s.weapon_cooldowns[0, 1] = 0
    assert 17 in {c for _m, c in _avail(s)}, "cd=0 且买得起 ⇒ 闪电必须在动作集里"
    # 而且**绝不会**"拆塔凑钱"：金币 50 + 有一座塔时，闪电仍然不可选（不允许自动降级）
    s2 = _real_state(rounds=40, coins=400)
    _apply(s2, [decode_action(s2, 0, 0, pos_fn=lambda st, pl, cl: _stub_build(st))])
    s2.advance_round()
    s2.coins[0] = 50                                   # 50 < 90
    assert 17 not in {c for _m, c in _avail(s2)}, "有塔也不许把闪电变成可选的（不得拆塔凑钱）"
    return ("coins 50 ⇒ 无闪电；coins 90 ⇒ 有；cd=5 ⇒ 无；cd=0+买得起 ⇒ 有；"
            "有塔且 coins=50 ⇒ 仍无（**不拆塔凑钱**）✓")


# ─── T12：aux 决策内中心化（§5.4） ─────────────────────────────────────────
def t12_aux_centering(verbose: bool = True) -> str:
    aux = P.AuxReward()
    if aux.net is None:
        raise AssertionError(f"Q 网加载失败，T12 无法验证：{aux.note}")
    g = torch.Generator().manual_seed(1201)
    n = 200
    stats = torch.randn(n, 42, generator=g)
    avail = torch.rand(n, NUM_CLASSES, generator=g) < 0.5
    avail[:, HOLD_CLS] = True
    avail[avail.sum(dim=1) < 2, 1] = True
    macro_id = torch.multinomial(avail.float() / avail.float().sum(dim=1, keepdim=True),
                                 1, generator=g).squeeze(1)
    # ① 中心化恒等式：Σ_{a∈legal}(Q − mean) == 0
    q = aux.q_classes(stats).double()                 # float64 复算（与模块内同口径）
    m = avail.double()
    mean_q = (q * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    resid = ((q - mean_q.unsqueeze(1)) * m).sum(dim=1).abs().max()
    assert float(resid) < 1e-6, f"决策内中心化不成立：max|Σ(Q−mean)| = {float(resid):.3e}"
    # ② 合成轨迹：|Σaux| « Σ|r|
    reward = torch.randint(-3, 4, (n,), generator=g).double()
    r_eff, st = aux_for_buffer(reward, stats, avail, macro_id, lam=0.1, aux=aux)
    assert st["aux_over_r"] < 0.10, f"|Σaux|/Σ|r| = {st['aux_over_r']:.3f} ≥ 10%"
    # ③ λ=0 ⇒ 恒等（不改变奖励）
    r0, st0 = aux_for_buffer(reward, stats, avail, macro_id, lam=0.0, aux=aux)
    assert torch.equal(r0, reward) and st0["aux_abs_sum"] == 0.0
    # ④ 中心化保留动作排序：同一行里 Q 最大的类 aux 也最大
    i = 0
    a = (q[i] - mean_q[i])
    assert int(torch.argmax(q[i])) == int(torch.argmax(a))
    return (f"Σ(Q−mean) 残差 {float(resid):.1e} (<1e-6)；{n} 步轨迹 |Σaux|/Σ|r| = "
            f"{st['aux_over_r']:.4f} (<10%)；λ=0 恒等 ✓；中心化保留 Q 的 argmax ✓"
            f"（Q 网：{aux.note}）")


# ─── T13：真位置层接线（s1hp，H 缩到 2） ───────────────────────────────────
def t13_position_wiring(verbose: bool = True) -> str:
    """测**真的**位置层（`light_s1hp` + `make_position_masks` + `can_apply`），但把 H 调到 2
    （生产值 32；每格成本 ∝ H ⇒ H=32 时建塔 ~3.8 s/闪电 ~2.3 s，见交付文档 §5 的成本读数）。"""
    old_h = POS.S1HP_H
    POS.S1HP_H = 2
    try:
        # ① 正确性红线：Python 引擎必须 raise（不是 warning 后继续）
        py = _real_state(rounds=5, coins=400)            # Python SDK 引擎
        assert engine_tag(py) == "python_sdk", f"引擎标签错：{engine_tag(py)}"
        try:
            assert_cpp_engine(py)
            raise AssertionError("Python 引擎竟然通过了 assert_cpp_engine（正确性红线破了）")
        except RuntimeError as exc:
            assert "GameStateFacade" in str(exc), f"raise 的理由不对：{exc}"
        try:                                             # s1hp 层也必须直接炸（不是慢跑）
            POS.rule_position(py, 0, 0)
            raise AssertionError("Python 引擎上的 s1hp 没 raise")
        except RuntimeError:
            pass
        s = _real_state(rounds=40, coins=400, facade=True)
        assert engine_tag(s) == "cpp_native", f"引擎标签错：{engine_tag(s)}"
        assert_cpp_engine(s)                             # facade ⇒ 通过
        from my_ai.decoder import make_position_masks
        out = []
        for cls, want_type in ((0, 11), (17, 21)):
            op1 = decode_action(s, 0, cls)
            op2 = decode_action(s, 0, cls)
            assert op1 is not None, f"类 {cls} 的位置层返回 None"
            assert _op_key(op1) == _op_key(op2), f"类 {cls} 位置层不可复现：{_op_key(op1)} vs {_op_key(op2)}"
            assert int(op1.op_type) == want_type, f"类 {cls} 的 op 类型应为 {want_type}，实际 {int(op1.op_type)}"
            assert s.can_apply_operation(0, op1), f"类 {cls} 的 op 不可执行：{_op_key(op1)}"
            mask = make_position_masks(s, 0)[cls]
            assert bool(mask[int(op1.arg0), int(op1.arg1)]), \
                f"类 {cls} 的落点 {(_op_key(op1))} 不在合法掩码里"
            out.append(f"类{cls}→{_op_key(op1)}")
        return (f"H=2（生产 32）：{', '.join(out)}；两次调用同解、can_apply、落在 position_mask 内 ✓；"
                f"engine = {engine_tag(s)}；Python 引擎被 assert_cpp_engine 直接拒 ✓")
    finally:
        POS.S1HP_H = old_h


# ─── T14：位置层性能（性能硬约束：**不 build/不 rerank** ⇒ 亚毫秒/类） ─────
def t14_position_cost(verbose: bool = True) -> str:
    """在 1 个真 dp 上对**全部 24 类**各算一次 `rule_position`（0/17 的 s1hp 换 stub，避免数百 ms
    掩盖其余类的成本）。朴素打分应 **< 50 ms 总计**；`AZAI_PPO_V3_POS_RERANK=1`（一步推演重排）
    只记录、不设上限（那是平方级的对照臂）。"""
    import time as _time

    s = _real_state(rounds=40, coins=400)
    old = dict(POS.POS_FN)
    POS.POS_FN[0] = lambda st, pl, cl: POS._pos_catalog(st, pl, 0)  # 建塔：官方打分（stub s1hp）
    POS.POS_FN[17] = lambda st, pl, cl: POS._pos_catalog(st, pl, 17)
    try:
        t0 = _time.perf_counter()
        pos = {c: P.rule_position(s, 0, c) for c in range(NUM_CLASSES)}
        ms = (_time.perf_counter() - t0) * 1000.0
    finally:
        POS.POS_FN.clear()
        POS.POS_FN.update(old)
    rerank = P.pos_rerank()
    hit = {c: v for c, v in pos.items() if v is not None}
    assert len(hit) >= 3, f"24 类里只算出了 {len(hit)} 个位置：{hit}"
    if not rerank:
        assert ms < 50.0, f"24 类朴素定位耗时 {ms:.2f} ms ≥ 50 ms（是不是又调 build()/rerank 了？）"
    return (f"{NUM_CLASSES} 类朴素定位 = **{ms:.2f} ms**（{'rerank 臂，仅记录' if rerank else '上限 50 ms'}）；"
            f"有位置 {len(hit)} 个：{ {P.class_semantics(c): v for c, v in hit.items()} }")


# ─── T15：动作空间不变量（aux 不许影响动作集/位置；采样必须可解码 = B3 守卫） ──
def t15_action_space_invariants(verbose: bool = True) -> str:
    """① `aux λ=0` 与 `λ=0.5` 时，多个真 dp 上的 `available_classes` 与 `rule_position` **逐位相同**
    （aux 只改奖励，不许影响动作空间/位置）；
    ② `step_decision`（**生产代码**里的 B3 守卫）：采样到不在可用集的类 ⇒ `DecodeMismatchError`
    且带 dp 快照（含 engine 标签）；正常类 ⇒ 返回可执行 op。"""
    old_h = POS.S1HP_H
    POS.S1HP_H = 2                                       # 只让 s1hp 便宜；不影响断言
    try:
        dps = [_real_state(rounds=r, coins=c, facade=True) for r, c in
               ((0, 50), (5, 400), (40, 400), (80, 400), (120, 250))]   # 5 个真 dp
        sig = {}
        for lam in ("0", "0.5"):                         # ① aux 不许影响动作空间/位置
            os.environ[P.AUX_ENV] = lam
            sig[lam] = [(tuple(POS.available_classes(st, 0)),
                         tuple(POS.rule_position(st, 0, c) for c in range(NUM_CLASSES)))
                        for st in dps]
        os.environ.pop(P.AUX_ENV, None)
        assert sig["0"] == sig["0.5"], "aux λ 改变了可用集或落点（aux 不许碰动作空间）"
        st = dps[2]
        av = POS.available_classes(st, 0)
        cls_set = {c for _m, c in av}
        off = next((c for c in range(NUM_CLASSES) if c not in cls_set and c != HOLD_CLS), None)
        assert off is not None, f"这个 dp 上所有类都可用，选不出对照类：{sorted(cls_set)}"
        try:                                             # ② B3 守卫
            step_decision(st, 0, off, av=av)
            raise AssertionError(f"采样到不在可用集的类 {off} 竟没抛异常（B3 守卫失效）")
        except P.DecodeMismatchError as exc:
            assert "dp 快照" in str(exc) and "cpp_native" in str(exc), f"异常没带快照/engine：{exc}"
        good = next(c for _m, c in av if c != HOLD_CLS)   # ③ 正常类 ⇒ 可执行 op
        op, snap = step_decision(st, 0, good, av=av)
        assert op is not None and st.can_apply_operation(0, op), f"正常类 {good} 没解出可执行 op"
        assert snap["engine"] == "cpp_native" and snap["cls"] == good
        return (f"λ=0 vs λ=0.5：{len(dps)} 个真 dp × 24 类的 avail/落点**逐位相同** ✓；"
                f"越界采样（类 {off}）→ DecodeMismatchError（含 dp 快照 + engine=cpp_native）✓；"
                f"正常类 {good} → {_op_key(op)} 可执行 ✓")
    finally:
        POS.S1HP_H = old_h


def t16_available_implies_decodable():
    """T16 **不变式**：`available_classes` 列出某个类 ⇒ `decode_action` 必须能解出**可执行**的 op。

    回归 2026-11-18 M2b iter31 崩的那次：round 254、**场上一个塔都没有**、双方各 4 只蚂蚁时，
    类 17（闪电）在可用集里，但位置层给不出 op（`_pos_super_fallback` 只写了 18/19/20 的分支，
    17 掉进"闪避"分支 ⇒ op 类不匹配 ⇒ None）⇒ B3 守卫抛 `DecodeMismatchError`。
    """
    from my_ai.az_intent.ppo_v3_pos import available_classes, decode_action

    # ⚠️ **不要在 facade 上强写金币**：`state.coins` 是只读快照（引擎里的金币不能这么改），
    #    早先这里传 `coins=400` 直接造出过"可用集说 17 可选、引擎说没钱"的假 bug。
    #    改成**靠自然积累**（HOLD-only 跑到不同回合，金币自然涨），既真实又覆盖超武可放/不可放两侧。
    cases = (0, 20, 60, 120, 254, 300)
    bad, checked, by_cls = [], 0, {}

    def _sweep(s, tag):
        nonlocal checked
        for p in (0, 1):
            for _mid, cls in available_classes(s, p):
                if int(cls) == 23:                             # HOLD 无 op，跳过
                    continue
                checked += 1
                by_cls[int(cls)] = by_cls.get(int(cls), 0) + 1
                op = decode_action(s, p, int(cls))
                if op is None:
                    bad.append((tag, p, cls, "decode=None", list(s.coins)))
                elif not s.can_apply_operation(int(p), op):
                    bad.append((tag, p, cls, "can_apply=False", list(s.coins)))

    for rounds in cases:
        _sweep(_real_state(rounds, None, facade=True), rounds)
    # 再覆盖"场上有塔"的情形（否则升级 1-15 / 降级 16 永远进不了可用集）
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType
    for rounds in (60, 120, 254):
        s = _real_state(rounds, None, facade=True)
        for p in (0, 1):
            built = 0
            for (x, y) in HIGHLAND_CELLS[p]:
                op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
                if s.can_apply_operation(p, op):
                    s.apply_operation_list(p, [op])
                    built += 1
                    break
            if built:
                _sweep(s, f"{rounds}+tower(p{p})")
    assert checked > 0, "没有检查到任何 (局面,座位,类)"
    assert any(c in by_cls for c in (17, 18, 19, 20)), f"没覆盖到超武类：{by_cls}"
    assert not bad, f"『可用 ⇒ 可解码』违反 {len(bad)} 次：{bad[:6]}"
    return (f"{checked} 个 (局面,座位,类) 全部满足 可用⇒可解码（0 违反）；"
            f"覆盖类 = {sorted(by_cls)}；含超武 {sorted(c for c in by_cls if c in (17, 18, 19, 20))}")


def t17_small_arch() -> str:
    """T17 **小参数量 CNN（`arch="small"`，M2c）**：零 BN + train/eval 一致 + 梯度到 conv。

    为什么重要：`bb` 是"冻结 4.5M 骨干 + 只训 3k 头"，表达力被锁死；`small` 从零训（~56k 参数、
    **零 BatchNorm**）⇒ M1 的 **P1**（BN 在 rollout 单样本 / update 2048 样本两套统计量 ⇒ `logp_old`
    对不上）**从架构上消失**，不再依赖"永远 eval + 冻结 BN"这条纪律。

    断言（5 条，全部实测）：
    1. 参数总量 ∈ [4e4, 9e4]（报实测值）；
    2. `BatchNorm*` 模块数 **== 0**；
    3. **`train()` 与 `eval()` 的 logits 逐位相同**（`max|Δ| == 0.0`）—— 注意必须在
       **`dropout=0`** 的变体上断言：带 `Dropout2d(0.1)` 时 train 模式会产生**随机掩码**（那是
       Dropout 的语义，不是 BN 的统计量不一致）；我们**管线永远 eval**（D-M2-4b）⇒ 两者等价。
       同时报 `dropout=0.1` 的 train/eval 差值作为"dropout 只在 train"的对照。
    4. small 架构下跑一次 `update`：`ratio@epoch0 = 1 ± 1e-6`；
    5. 梯度确实流到 **第一个 conv 的权重**（`.grad` 非 None 且 `abs().sum() > 0`）。
    """
    from my_ai.az_intent.ppo_v3_arch import count_bn, make_small_net
    from my_ai.az_intent.ppo_v3 import Policy, PPOTrainer, make_synthetic_buffer

    torch.manual_seed(0)
    pol = Policy(arch="small", seed=0)                     # 生产配置：dropout=0.1、head_stats=True
    counts = pol.param_counts()
    n_total = int(counts["total"])
    assert 4e4 <= n_total <= 9e4, f"small 参数量 {n_total} 不在 [4e4, 9e4]"
    n_bn = count_bn(pol)
    assert n_bn == 0, f"small 架构里竟然有 {n_bn} 个 BatchNorm"
    n_tr = int(sum(p.numel() for p in pol.parameters() if p.requires_grad))
    assert n_tr == n_total, f"small 应该全量可训：{n_tr} ≠ {n_total}"

    # ③ train/eval 逐位（dropout=0 变体；另报 dropout=0.1 的对照）
    g = torch.Generator().manual_seed(5)
    board = torch.randn(8, 28, 19, 19, generator=g)
    stats = torch.randn(8, 42, generator=g)
    p0 = Policy(arch="small", seed=0, small_dropout=0.0).eval()
    with torch.no_grad():
        l_eval = p0({"board": board, "stats": stats})
        l_eval2 = p0({"board": board, "stats": stats})
    p0.train()
    with torch.no_grad():
        l_train = p0({"board": board, "stats": stats})
    d_train_eval = float((l_eval - l_train).abs().max())
    d_eval_twice = float((l_eval - l_eval2).abs().max())
    assert d_eval_twice == 0.0, f"eval 两次不一致：{d_eval_twice:.3e}"
    assert d_train_eval == 0.0, (f"dropout=0 时 train/eval 应逐位相同，实测 {d_train_eval:.3e}"
                                 f"（BN 的统计量不一致会表现成这里非 0）")
    pd = Policy(arch="small", seed=0, small_dropout=0.1).eval()
    with torch.no_grad():
        ld_eval = pd({"board": board, "stats": stats})
    pd.train()
    with torch.no_grad():
        ld_train = pd({"board": board, "stats": stats})
    d_dropout = float((ld_eval - ld_train).abs().max())

    # ④ small 下跑一次 update ⇒ ratio@epoch0 == 1
    pol.eval()
    buf = make_synthetic_buffer(pol, 128, seed=11)
    log = PPOTrainer(pol, seed=7).update(buf, epochs=1, minibatch=64, apply=False, aux_lam=0.0)
    assert log["ratio_dev_max"] < 1e-6, f"small 的 ratio@epoch0 = {log['ratio_dev_max']:.3e} ≥ 1e-6"

    # ⑤ 梯度流到第一个 conv（真 backward，取小 batch 省时间）
    for p in pol.parameters():
        p.grad = None
    pol.train()                                            # 只为让 dropout 也参与（梯度更真）
    with torch.no_grad():
        pol.class_head.bias.add_(0.0)
    out = pol({"board": board[:4], "stats": stats[:4]})
    out.sum().backward()
    pol.eval()
    conv0 = pol.enc.body[0].weight
    gsum = 0.0 if conv0.grad is None else float(conv0.grad.abs().sum())
    assert conv0.grad is not None and gsum > 0, f"第一个 conv 没拿到梯度（grad={conv0.grad}）"

    return (f"参数 {n_total}（骨干 {counts['backbone']}、头 {pol.head_in}→24；全量可训 {n_tr}）、"
            f"**BN 模块 {n_bn} 个**；dropout=0 时 train-vs-eval max|Δ| = {d_train_eval:.1e}"
            f"（eval 两次 = {d_eval_twice:.1e}）；dropout=0.1 时 train-vs-eval = {d_dropout:.2e}"
            f"（= Dropout 的随机掩码，管线永远 eval 故不用它）；small 的 ratio@epoch0 = "
            f"{log['ratio_dev_max']:.1e}；第一个 conv 的 |grad| 和 = {gsum:.3e}（梯度确实到 conv）")


def t18_gamma_discount() -> str:
    """T18 **γ<1（折扣回报）**：M4 消融的支撑。

    用户提议 `γ = e^{−1/τ}`（τ≈50 ⇒ 0.98019867）：动作信号占比只有 ~5%，γ<1 能**大幅降低回报方差**
    （有效视界 ~50 步）。已知代价：**早期动作背更多未来折扣 ⇒ advantage 有时间偏差**（文档化，不隐藏）。

    断言（5 条）：
    1. **γ=1 仍是望远镜**（T4 的恒等式在 `compute_returns` 上继续成立）；
    2. **γ=0.98 与朴素双重循环** `G_t = Σ_{k≥t} γ^{k−t} r_k` 差 `< 1e-9`（float64）；
    3. **γ=0.98 时 |G_t| 随 t 递减**（早期更大）—— γ<1 的**已知偏差**，测试里断言之（不是 bug）；
    4. `lam=0.95` 仍被拒（v3 无 critic ⇒ 只允许纯 MC）；
    5. γ<1 时 `G_t` 有界（`Σ|r|/(1−γ)`）。
    """
    from my_ai.az_intent.ppo_v3 import RolloutBuffer, compute_returns

    rng = np.random.default_rng(3)
    rewards = rng.integers(-3, 4, size=40).astype(np.float64)
    cols = {"board": torch.zeros(40, 28, 19, 19), "stats": torch.zeros(40, 42),
            "player": torch.zeros(40, dtype=torch.int64), "seat": torch.zeros(40, dtype=torch.int64),
            "macro_id": torch.zeros(40, dtype=torch.int64),
            "avail_mask": torch.zeros(40, len(macro_classes()), dtype=torch.bool),
            "logp_old": torch.zeros(40), "reward": torch.as_tensor(rewards),
            "round": torch.arange(40), "game_id": torch.zeros(40, dtype=torch.int64)}
    cols["avail_mask"][:, 0] = True
    buf = RolloutBuffer.from_arrays(cols)

    # ① γ=1 望远镜（与 T4 同款）
    g1 = compute_returns(buf, gamma=1.0, lam=1.0).numpy()
    ref1 = rewards.sum() - np.concatenate([[0.0], np.cumsum(rewards)[:-1]])
    d1 = float(np.abs(g1 - ref1).max())
    assert d1 < 1e-9, f"γ=1 的望远镜恒等式破了：{d1:.3e}"

    # ② γ=0.98019867 vs 朴素双重循环
    gam = float(np.exp(-1.0 / 50.0))
    gd = compute_returns(buf, gamma=gam, lam=1.0).numpy()
    naive = np.zeros(40)
    for t in range(40):
        s = 0.0
        for k in range(t, 40):
            s += (gam ** (k - t)) * rewards[k]
        naive[t] = s
    d2 = float(np.abs(gd - naive).max())
    assert d2 < 1e-9, f"γ<1 与朴素双重循环不一致：{d2:.3e}"

    # ③ γ<1 的**折扣结构**：同号奖励下 `G_t` 严格随 t 递减（回溯窗口变短）
    #    ⚠️ 用**随机符号**奖励时这条不成立（晚期少数项同号就能让 |G_t| 上升）⇒ 必须用全 +1 检验
    pos = np.ones(40, dtype=np.float64)
    cols_pos = {**cols, "reward": torch.as_tensor(pos)}
    buf_pos = RolloutBuffer.from_arrays(cols_pos)
    gp = compute_returns(buf_pos, gamma=gam, lam=1.0).numpy()
    mono = bool(np.all(np.diff(gp) < 0))
    assert mono, f"同号奖励下 γ<1 的 G_t 应严格递减，实测 {gp[:3]} ... {gp[-3:]}"
    early, late = float(np.abs(gd[:10]).mean()), float(np.abs(gd[-10:]).mean())

    # ④ lam≠1 仍被拒
    try:
        compute_returns(buf, gamma=gam, lam=0.95)
        raise AssertionError("lam=0.95 竟然被接受（v3 无 critic，只允许纯 MC）")
    except AssertionError as exc:
        assert "lam" in str(exc), f"拒绝理由不对：{exc}"

    # ⑤ 数值有界
    bound = float(np.abs(rewards).sum() / (1.0 - gam))
    d5 = float(np.abs(gd).max())
    assert d5 <= bound + 1e-9, f"|G| {d5:.2f} 超过 γ<1 的上界 {bound:.2f}"

    return (f"γ=1 望远镜 max|Δ| {d1:.1e}；γ=0.98019867 vs 朴素双重循环 max|Δ| {d2:.1e}（<1e-9）；"
            f"同号奖励下 G_t 严格递减 ✓（G_0 {gp[0]:.2f} → G_39 {gp[-1]:.2f}）；"
            f"随机符号时 early |G| {early:.2f} vs late {late:.2f}（**不单调**，故 ③ 用同号检验）；"
            f"lam=0.95 仍被拒 ✓；|G|max {d5:.2f} ≤ 上界 {bound:.2f}")


def t19_multiop_turn() -> str:
    """T19 **多动作版语义**（`HOLD` = 结束回合；MDP 变更，独立实验用，不进当前长跑）。

    断言（5 条）：
    1. **HOLD 就停**：`hold_turns > 0`（有回合第 0 个 op 就是 HOLD ⇒ 该回合 0 个 op）；
    2. **到 K 就停**：`max(n_ops_in_turn) == K`（且 `<= K`，无回合超限）；
    3. **同一塔不在同一回合被用两次**：从 `stats_out["trace"]` 原样重放，逐回合收 `tower_id` 断言无重复；
    4. **轨迹里每个 op 都能 `can_apply`**：重放时逐个断言；
    5. **奖励记在回合最后一个 op 上**：每回合除最后一行外 `reward == 0`。
    """
    import os as _os

    _os.environ.setdefault("AZAI_PPO_V3_POS_SOURCE", "catalog")
    from my_ai.az_intent.ppo_v3_multiop import collect_game_multiop

    K = 2
    pol = _tiny(seed=0)
    st: dict = {}
    rows = collect_game_multiop(pol, 3, K=K, max_rounds=5, stats_out=st)
    trace = st["trace"]
    assert st["hold_turns"] > 0, f"没有任何回合是 HOLD 结束的（hold_turns={st['hold_turns']}）"
    mx = max((r["n_ops_in_turn"] for r in rows), default=0)
    assert mx <= K, f"有回合超过 K={K} 个 op（max={mx}）"
    assert mx == K, f"没有触到上限 K={K}（max={mx}）⇒ 测不到『到 K 就停』"

    # ③④⑤ 重放 trace：同回合塔唯一 + 每个 op 可执行 + 奖励只记最后一行
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType

    from my_ai.az_intent.ppo_v3_collect import make_facade

    state = make_facade(3, what="T19 重放")
    by_turn: dict[int, list[dict]] = {}
    for r in rows:
        by_turn.setdefault(int(r["turn_idx"]), []).append(r)
    n_checked = 0
    for t in trace:
        tid_used: set[int] = set()
        for (t_, a0, a1) in t["ops"]:
            op = Operation(OperationType(int(t_)), int(a0), int(a1))
            assert state.can_apply_operation(int(t["seat"]), op), \
                f"重放失败：turn {t['turn_idx']} 的 op {op} 在当时的局面不可执行"
            if int(t_) in (int(OperationType.UPGRADE_TOWER),
                           int(OperationType.DOWNGRADE_TOWER)):
                tid = int(a0)
                assert tid not in tid_used, \
                    f"同一塔 {tid} 在 turn {t['turn_idx']} 被用了两次（used_tower 过滤失效）"
                tid_used.add(tid)
            state.apply_operation_list(int(t["seat"]), [op])
            n_checked += 1
        if int(t["seat"]) == 1 and not state.terminal:
            state.advance_round()
        if state.terminal:
            break
    n_multi = sum(1 for t in trace if len(t["ops"]) > 1)
    for tid, rs in by_turn.items():
        for r in rs[:-1]:
            assert float(r["reward"]) == 0.0, f"turn {tid} 的非末行 op 竟带奖励 {r['reward']}"

    return (f"K={K}、{st['turns']} 回合 / {st['ops']} op（ops/回合 {st['ops_per_turn']:.2f}、"
            f"HOLD 结束 {st['hold_turns']} 回合、多 op 回合 {n_multi} 个）；"
            f"重放 {n_checked} 个 op 全部 can_apply ✓、同回合塔无重复 ✓、奖励只记每回合最后一行 ✓")


def t20_head_mlp_residual() -> str:
    """T20 **零初始化残差 MLP 头（M9，`--head-mlp {0,64}`）**。

    动机（结构性）：骨干只看 board、`stats` 只在头里**线性**拼进来 ⇒ `board × stats` 的**乘性交互**
    结构上不存在（"金币够 **且** 敌蚁靠近时才建塔"表达不出来）。M9 加一条残差支路：

    ```
    logits = (W_lin·x + b_lin) + [W2·ReLU(W1·x + b1) + b2]，  W2 = 0、b2 = 0
    ```

    断言（6 组，全部实测）：
    1. **逐位等价**：`head_mlp=0` vs `head_mlp=64`（零初始化残差）在同一输入上 `max|Δlogits| == 0.0`；
       两条路都测：① 同 seed 新建；② 从 0 **原地升级**（`add_head_mlp`，线性头一个 bit 不动）；
    2. **参数计数**：0 ⇒ 56,136；64 ⇒ **62,496**（±1）；
    3. **BN 模块数仍为 0**；`dropout=0` 变体下 `train()` vs `eval()` 的 logits **逐位相同**；
    4. **非线性真的存在**：把 `W2` 随机置非零后，可加性检验
       `f(u,v) − f(u,0) − f(0,v) + f(0,0) ≠ 0`；而线性头（`head_mlp=0`）该项为 0
       （严格 0 只能对"支路输出"说，已在 ① 断言 `== 0.0`；这里 `f` 是 float64 下的**四次减法**，
       实测舍入地板 3.5e-17 ⇒ 判据取 `< 1e-10`）；
    5. `head_mlp=64` 下 `ratio@epoch0 == 1 ±1e-5`（用现有的 tiny buffer）；
    6. **ckpt 往返**：存 `head_mlp=64`（残差支路**非零**，否则"往返相同"是空洞的）→ 读回 →
       `head_mlp` 字段正确、logits 逐位相同；再用 `head_mlp=0` 读 64 的 ckpt ⇒ **必须抛错**
       （不许静默丢支路）；另测 0 的 ckpt 用 64 读 ⇒ 升级 + 逐位相同。
    """
    import copy
    import tempfile

    from my_ai.az_intent.ppo_v3_arch import count_bn

    g = torch.Generator().manual_seed(2026)
    board = torch.randn(8, 28, 19, 19, generator=g)
    stats = torch.randn(8, 42, generator=g)

    # ── ① 逐位等价（同 seed 新建）────────────────────────────────────────────
    torch.manual_seed(0)
    p0 = Policy(arch="small", seed=0, small_dropout=0.0).eval()
    torch.manual_seed(0)
    p64 = Policy(arch="small", seed=0, small_dropout=0.0, head_mlp=64).eval()
    sd0, sd64 = p0.state_dict(), p64.state_dict()
    same_body = all(torch.equal(sd0[k], sd64[k]) for k in sd0)   # 0 的键是 64 的子集
    with torch.no_grad():
        l0 = p0({"board": board, "stats": stats})
        l64 = p64({"board": board, "stats": stats})
    d_fresh = float((l0 - l64).abs().max())
    # 残差支路的输出必须**恰为 0.0**（不是 1e-7）
    with torch.no_grad():
        be, se = p64.encode_parts(board, stats)
        x = torch.cat([be, se], dim=-1)
        res = p64.class_head_mlp(x)
    res_zero = bool((res == 0.0).all()) and float(res.abs().max()) == 0.0

    # ①-b 原地升级路径（线性头原样保留 ⇒ 逐位等价）
    p0u = copy.deepcopy(p0)
    _up = p0u.add_head_mlp(64)
    with torch.no_grad():
        l64u = p0u({"board": board, "stats": stats})
    d_upg = float((l0 - l64u).abs().max())
    assert same_body, "head_mlp=64 与 0 的骨干/线性头参数不一致（同 seed 新建应逐位相同）"
    assert res_zero, f"零初始化残差支路输出不是纯 0：max|res| = {float(res.abs().max()):.3e}"
    assert d_fresh == 0.0, f"新建 head_mlp=64 与 0 的 logits 不逐位相同：max|Δ| = {d_fresh:.3e}"
    assert d_upg == 0.0, f"原地升级后 logits 变了：max|Δ| = {d_upg:.3e}（线性头被重新初始化了？）"

    # ── ② 参数计数 ──────────────────────────────────────────────────────────
    n0 = int(sum(p.numel() for p in p0.parameters()))
    n64 = int(sum(p.numel() for p in p64.parameters()))
    res_n = int(sum(p.numel() for p in p64.class_head_mlp.parameters()))
    assert abs(n0 - 56136) <= 1, f"head_mlp=0 参数量 {n0} ≠ 56136（±1）"
    assert abs(n64 - 62496) <= 1, f"head_mlp=64 参数量 {n64} ≠ 62496（±1）"
    assert res_n == 6360, f"残差支路 {res_n} 参数 ≠ 6360（74→64:4736 + b1 64 + 64→24:1536 + b2 24）"
    assert _up["n_params_residual"] == res_n

    # ── ③ 零 BN + dropout=0 下 train/eval 逐位 ───────────────────────────────
    n_bn = count_bn(p64)
    assert n_bn == 0, f"head_mlp=64 引入了 {n_bn} 个 BatchNorm"
    p64.train()
    with torch.no_grad():
        l_train = p64({"board": board, "stats": stats})
    p64.eval()
    d_te = float((l_train - l64).abs().max())
    assert d_te == 0.0, f"dropout=0 时 train/eval 的 logits 不逐位相同：max|Δ| = {d_te:.3e}"

    # ── ④ 非线性真的存在（可加性检验，float64 排除舍入）────────────────────
    p0d, p64d = copy.deepcopy(p0).double(), copy.deepcopy(p64).double()
    gg = torch.Generator().manual_seed(77)
    hidden = int(p0.hidden)
    u = torch.randn(1, hidden, generator=gg, dtype=torch.float64)
    v = torch.randn(1, p0.head_in - hidden, generator=gg, dtype=torch.float64)
    zero_u, zero_v = torch.zeros_like(u), torch.zeros_like(v)

    def _inter(pol, uu, vv):
        """`f(u,v) − f(u,0) − f(0,v) + f(0,0)`（float64；线性函数恒 0，非线性 > 0）。"""
        with torch.no_grad():
            f = lambda a, b: pol.head_logits(torch.cat([a, b], dim=-1))  # noqa: E731
            return (f(uu, vv) - f(uu, zero_v) - f(zero_u, vv) + f(zero_u, zero_v))

    inter_lin = float(_inter(p0d, u, v).abs().max())        # 线性头：恒 0
    inter_mlp0 = float(_inter(p64d, u, v).abs().max())      # 零初始化残差：也恒 0
    with torch.no_grad():                                  # 把 W2/b2 随机置非零
        gW = torch.Generator().manual_seed(99)
        p64d.class_head_mlp.fc2.weight.normal_(0.0, 0.1, generator=gW)
        p64d.class_head_mlp.fc2.bias.normal_(0.0, 0.1, generator=gW)
    inter_mlp = float(_inter(p64d, u, v).abs().max())
    # ⚠️ 严格 0 只能对"残差支路输出"说（已在 `res_zero` 断言 `== 0.0`）；这里 f 是 float64 下的
    #    **若干次减法**，即使是纯线性函数也有 ~1e-17 的舍入（实测 3.5e-17）⇒ 判据取 1e-10。
    assert inter_lin < 1e-10, f"线性头的交互项应恒为 0，实测 {inter_lin:.3e}"
    assert inter_mlp0 < 1e-10, f"W2=0 时交互项应为 0，实测 {inter_mlp0:.3e}"
    assert inter_mlp > 1e-3, f"W2 非零后交互项仍 ~0（{inter_mlp:.3e}）⇒ 残差头没接上"

    # ── ⑤ ratio@epoch0 == 1（tiny buffer）──────────────────────────────────
    polm = Policy(backend="tiny", seed=0, head_mlp=64).eval()
    buf = make_synthetic_buffer(polm, 128, seed=11)
    log = PPOTrainer(polm, seed=7).update(buf, epochs=1, minibatch=64, apply=False, aux_lam=0.0)
    dev = float(log["ratio_dev_max"])
    assert dev < 1e-5, f"head_mlp=64 的 ratio@epoch0 = {dev:.3e} ≥ 1e-5"

    # ── ⑥ ckpt 往返（64 → 读回；64 配 0 ⇒ 抛错；0 配 64 ⇒ 升级且逐位）──────
    from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt

    pm = Policy(arch="small", seed=0, small_dropout=0.0, head_mlp=64).eval()
    with torch.no_grad():                     # 让残差支路**非零**（否则往返相同是空洞的）
        gn = torch.Generator().manual_seed(3)
        pm.class_head_mlp.fc2.weight.normal_(0.0, 0.05, generator=gn)
        pm.class_head_mlp.fc2.bias.normal_(0.0, 0.05, generator=gn)
    with torch.no_grad():
        lm = pm({"board": board, "stats": stats})
    tmpdir = tempfile.mkdtemp(prefix="t20_headmlp_")
    path64 = Path(tmpdir) / "headmlp64.pt"
    save_ckpt(path64, pm, meta={"iter": 1, "train_scope": "full", "aux_lambda": 0.1, "gamma": 1.0})
    pm2, meta2 = load_ckpt(path64, device="cpu")
    pm2.eval()
    with torch.no_grad():
        lm2 = pm2({"board": board, "stats": stats})
    d_rt = float((lm - lm2).abs().max())
    assert int(meta2["head_mlp"]) == 64, f"读回的 head_mlp = {meta2['head_mlp']} ≠ 64"
    assert meta2["head_mlp_upgraded"] is False, "64 读 64 不该被标记为升级"
    assert d_rt == 0.0, f"ckpt 往返 logits 不逐位相同：max|Δ| = {d_rt:.3e}"
    # 反向兼容：64 的 ckpt 配 head_mlp=0 ⇒ **必须抛错**（不许静默丢残差支路）
    try:
        load_ckpt(path64, device="cpu", head_mlp=0)
        raise AssertionError("head_mlp=64 的 ckpt 用 head_mlp=0 读竟然成功了（静默丢支路！）")
    except ValueError as exc:
        assert "head_mlp" in str(exc), f"抛错理由不对：{exc}"
    # 升级通路：0 的 ckpt 用 64 读 ⇒ 线性头原样 + 零初始化支路 ⇒ 逐位相同
    pz = Policy(arch="small", seed=0, small_dropout=0.0).eval()      # head_mlp=0
    with torch.no_grad():
        lz = pz({"board": board, "stats": stats})
    path0 = Path(tmpdir) / "headmlp0.pt"
    save_ckpt(path0, pz, meta={"iter": 1, "train_scope": "full", "aux_lambda": 0.1, "gamma": 1.0})
    pz2, meta_z2 = load_ckpt(path0, device="cpu", head_mlp=64)
    pz2.eval()
    with torch.no_grad():
        lz2 = pz2({"board": board, "stats": stats})
    d_up = float((lz - lz2).abs().max())
    assert meta_z2["head_mlp_upgraded"] is True and int(meta_z2["head_mlp"]) == 64
    assert d_up == 0.0, f"0→64 升级后 logits 变了：max|Δ| = {d_up:.3e}"
    for p in (path64, path0):
        try:
            p.unlink()
        except OSError:
            pass

    return (f"① 零残差支路输出 = **{float(res.abs().max()):.1f}**（全元素 == 0）；"
            f"logits max|Δ|（新建 64 vs 0）= **{d_fresh:.1f}**、原地升级 = **{d_upg:.1f}**；"
            f"② 参数 {n0} → {n64}（残差支路 {res_n} = 4736+64+1536+24）；"
            f"③ BN {n_bn} 个；dropout=0 时 train-vs-eval max|Δ| = {d_te:.1f}；"
            f"④ 可加性：线性头 {inter_lin:.1e}、W2=0 的 MLP {inter_mlp0:.1e}（均 <1e-10 = float64 舍入）、"
            f"W2 非零后 **{inter_mlp:.4f}** ≠ 0；⑤ head_mlp=64 的 ratio@epoch0 = {dev:.1e}（<1e-5）；"
            f"⑥ ckpt 64 往返 max|Δ| = {d_rt:.1f}（head_mlp 字段 = {int(meta2['head_mlp'])}）、"
            f"64 配 head_mlp=0 → ValueError ✓、0→64 升级（head_mlp_upgraded=True）max|Δ| = {d_up:.1f}")


# ─── T21/T22：**M13** 预分配 buffer + board fp16 ─────────────────────────────
def _fake_m13_rows(pol: Policy, n_games: int = 4, *, rows_per_game: int = 7,
                   board_dtype: str = "fp32", seed: int = 0,
                   logp_from_fp32: bool = False) -> tuple[list[dict], np.ndarray]:
    """造一批与 `collect_game_policy` **同构**的行（**不碰引擎**），返回 `(rows, board32)`。

    board 走生产路径 `C.quantize_board`（fp16 时**存 fp16、前向吃 fp16→fp32**），`logp_old` 由
    **单样本前向**（= rollout 的那一次）产出、`macro_id` 由该 logp 采样 —— 这正是 P2 的"同源"要求。
    `logp_from_fp32=True` 是**反例**（存 fp16 但 logp 用 fp32 前向算），只用于报"闸门余量"，不断言。
    """
    from my_ai.az_intent import ppo_v3_collect as C

    g = np.random.default_rng(int(seed))
    m_dim = int(pol.n_macro)
    rows: list[dict] = []
    boards32 = []
    for gi in range(int(n_games)):
        for j in range(int(rows_per_game)):
            # 值域 [0,1) + 几个**极小数**（真实 board 里有 1.14e-5/3.84e-5 这类值 ⇒ 排除 uint8 方案）
            b32 = g.random((28, 19, 19), dtype=np.float32)
            if j == 0:
                b32.flat[0], b32.flat[1] = 1.14e-5, 3.84e-5
            bq, b_in = C.quantize_board(b32, board_dtype)
            st = g.standard_normal(42).astype(np.float32)
            av = np.zeros(m_dim, dtype=bool)
            av[int(g.integers(m_dim))] = True
            av[0] = True                                   # HOLD（槽 0）恒在
            feed = b32 if logp_from_fp32 else b_in         # ← 前向吃哪一份：同源 / 反例
            with torch.no_grad():
                lg = pol({"board": torch.from_numpy(feed), "stats": torch.from_numpy(st)})
                lp = masked_log_softmax(lg.view(1, -1), torch.from_numpy(av).view(1, -1))[0]
                gt = torch.Generator().manual_seed(int(seed) * 7919 + gi * 97 + j)
                m_id = int(torch.multinomial(lp.exp(), 1, generator=gt).item())
            rows.append({"board": bq, "stats": st, "player": j % 2, "seat": j % 2,
                         "macro_id": m_id, "avail_mask": av, "logp_old": float(lp[m_id]),
                         "reward": float(j - 3), "r_env": float(j - 3), "r_eff": float(j - 3),
                         "q_center": float(0.25 * j), "lam": 0.1, "round": j // 2,
                         "game_id": gi, "cls": m_id, "done": (j == rows_per_game - 1),
                         "truncated": False, "n_avail": int(av.sum()), "hp_us": 50,
                         "hp_opp": 50, "diff": 0, "op": None, "engine": "synthetic",
                         "t_avail": 0.0, "t_encode": 0.0, "t_forward": 0.0, "t_aux": 0.0,
                         "t_pos": 0.0, "t_engine": 0.0})
            boards32.append(b32)
    return rows, np.stack(boards32, axis=0)


def t21_prealloc_equivalence() -> str:
    """T21 **预分配 buffer 等价（M13）**：`copy`（`np.stack`）vs `prealloc`（`np.empty`+逐行写）。

    三条路径比同一批 rows 的**所有列逐位**：
    1. `rows_to_buffer`（copy，旧路径）；
    2. `rows_to_buffer_prealloc`（预分配，普通内存）；
    3. **共享内存**版（生产路径：worker 写进 `SharedMemory` 的列视图，主进程
       `torch.from_numpy` 零拷贝接管）——这条才是长跑真正用的。
    fp32 与 fp16 两种 board dtype 各一遍（fp16 的 board 列必须仍是 fp16，不能被悄悄升回 fp32）。
    """
    from multiprocessing import shared_memory

    from my_ai.az_intent import ppo_v3_collect as C

    pol = Policy(backend="tiny", seed=0).eval()
    out = []
    for bd in ("fp32", "fp16"):
        rows, _b32 = _fake_m13_rows(pol, board_dtype=bd, seed=21)
        a = C.rows_to_buffer(rows)                       # ① copy
        b = C.rows_to_buffer_prealloc(rows)              # ② prealloc
        rep = C.assert_buffers_equal(a, b, tag=f"T21-{bd}")
        n_cols = len(rep["cols"])
        assert all(rep["cols"].values()), f"{bd}: 列不等 {rep['cols']}"
        # ③ 共享内存（生产路径）：布局 ⇒ 列视图 ⇒ 逐行写 ⇒ zero-copy 接管
        plan = C.column_plan(len(rows), int(pol.n_macro), stats_dim=42, board_dtype=bd)
        shm = shared_memory.SharedMemory(create=True, size=max(int(plan["nbytes"]), 1))
        try:
            cols = C.columns_from_buffer(shm.buf, plan)
            written = C.write_rows_into(cols, 0, rows)
            c = RolloutBuffer.from_tensors(cols, board_dtype=bd, resources=[shm])
            fp_src = C.rows_fingerprint(rows, board_dtype=bd)
            fp_dst = C.columns_fingerprint(cols, 0, len(rows))
            rep3 = C.assert_buffers_equal(a, c, tag=f"T21-{bd}-shm")
            assert written == len(rows), f"{bd}: 写入 {written} 行 ≠ {len(rows)}"
            assert fp_src["sha256"] == fp_dst["sha256"], f"{bd}: 指纹不符（偏移/布局写错？）"
            assert all(rep3["cols"].values())
            plan_mb = plan["nbytes"] / 1e6
        finally:
            c.release()                                  # 关掉共享内存句柄（Windows：最后一个视图关掉即销毁）
            del c
        assert a.board.dtype == torch.float16 if bd == "fp16" else a.board.dtype == torch.float32
        assert b.board.dtype == a.board.dtype == c_dtype(bd)
        out.append(f"{bd}: {len(rows)} 行 × {n_cols} 列全部逐位相同（copy=prealloc=shm），"
                   f"布局 {plan_mb:.2f} MB、指纹一致")
    return "；".join(out) + "；board dtype 未被升回 fp32"


def c_dtype(bd: str) -> torch.dtype:
    return torch.float16 if str(bd) == "fp16" else torch.float32


# ─── T23/T24 的公用件（**M14**：critic + GAE） ──────────────────────────────
def _ref_update_pre_m14(policy: Policy, buf, *, epochs: int, minibatch: int, clip: float,
                        ent_coef: float, lr_head: float, apply: bool, gamma: float,
                        lam: float, aux_lam: float, seed: int = 1234,
                        max_grad_norm: float = 0.5) -> dict:
    """**M14 之前** `PPOTrainer.update` 的逐字复刻 —— T23 的基准。

    ⚠️ 这份代码是**故意**留成老写法的（`A = G`、没有 V、没有 critic 分支）。它存在的唯一目的是
    把"加 critic 之后 `critic=none` 有没有被动到"变成一个**可执行**的断言，而不是靠读 diff。
    """
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr_head), betas=(0.9, 0.95))
    cols = buf.tensors()
    n = int(cols["reward"].shape[0])
    r_env = cols["reward"].double()
    if bool(torch.any(cols["q_center"] != 0.0)):                   # D-M2-2：aux 只算一次
        picked = float(aux_lam) * cols["q_center"].double()
        r_eff = r_env + picked
        aux_stat = {"aux_lambda": float(aux_lam), "aux_abs_sum": float(picked.abs().sum()),
                    "r_abs_sum": float(r_env.abs().sum()), "aux_mode": "q_center",
                    "aux_over_r": (float(picked.abs().sum())
                                   / max(float(r_env.abs().sum()), 1e-9))}
    else:                                                          # M0 通路
        r_eff, aux_stat = aux_for_buffer(r_env, cols["stats"], cols["avail_mask"],
                                         cols["macro_id"], lam=float(aux_lam), aux=None)
        aux_stat = {**aux_stat, "aux_mode": "recompute"}
    g_eff = compute_returns({**cols, "reward": r_eff}, gamma=float(gamma), lam=float(lam))
    adv = ((g_eff - g_eff.mean()) / (g_eff.std(unbiased=False) + 1e-8)).float()
    policy.eval()
    gen = torch.Generator().manual_seed(int(seed))
    mb_size = max(1, min(int(minibatch), n))
    ratios, kls, ents, losses, grads = [], [], [], [], []
    for _epoch in range(int(epochs)):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, mb_size):
            mb = perm[start:start + mb_size]
            logp, logp_taken = logprobs_by_macro(policy, cols["board"][mb], cols["stats"][mb],
                                                 cols["avail_mask"][mb], cols["macro_id"][mb])
            log_ratio = logp_taken - cols["logp_old"][mb]
            ratio = torch.exp(log_ratio)
            a = adv[mb]
            l_pi = -torch.min(ratio * a,
                              torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a).mean()
            ent = masked_entropy(logp, cols["avail_mask"][mb]).mean()
            loss = l_pi - float(ent_coef) * ent
            if apply:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grads.append(float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm)))
                opt.step()
            ratios.append(ratio.detach())
            kls.append(float(((ratio.detach() - 1.0) - log_ratio.detach()).mean()))
            ents.append(float(ent.detach()))
            losses.append(float(l_pi.detach()))
    all_ratio = torch.cat(ratios).double()
    dev = (all_ratio - 1.0).abs()
    return {"ratio_p50": float(torch.quantile(all_ratio, 0.50)),
            "ratio_p99": float(torch.quantile(all_ratio, 0.99)),
            "ratio_dev_max": float(dev.max()),
            "clip_frac": float((dev > clip).double().mean()),
            "approx_kl": float(np.mean(kls)), "entropy": float(np.mean(ents)),
            "loss_pi": float(np.mean(losses)),
            "grad_norm": float(np.mean(grads)) if grads else None,
            "adv_mean": float(g_eff.mean()), "adv_std": float(g_eff.std(unbiased=False)),
            "adv_mean_after_norm": float(adv.mean()), **aux_stat}


def _same(a, b) -> bool:
    """逐位比较（`float` 用 `==`；两端都是 NaN 视为相同）。"""
    if isinstance(a, float) and isinstance(b, float):
        return (a == b) or (a != a and b != b)
    return a == b


def _bitwise_report(ref: dict, got: dict) -> tuple[list[str], int]:
    """比 `ref` 的每个键：返回值不同/缺失的键名 + 比过的键数。"""
    bad = [k for k, v in ref.items() if not _same(v, got.get(k, "<missing>"))]
    return bad, len(ref)


def t23_critic_none_bitwise() -> str:
    """T23 **`critic=none` 与 M14 之前逐位相同**（同 seed、同数据、同一份 buffer 上的 update）。

    做法：`_ref_update_pre_m14()`（老 `update` 的逐字复刻）与新的 `PPOTrainer.update(critic="none")`
    在**两份权重完全相同**的 policy 副本上各跑一遍，比：
    1. 日志里所有共有数值字段**逐位相等**（`==`，不是 `≈`）；
    2. `apply=True` 时**最终权重逐位相等**（Adam 的每一步都同源）；
    3. 新字段在 `critic=none` 时必须为 `None`（`loss_v`/`explained_var`/`v_mean`/`v_std`）、
       `critic="none"`、`gae_lam=1.0`、`policy.critic=="none"`、`value_head is None`、
       参数总量与 M13 一致（**没有偷偷多出 4,865 个参数**）。
    两条 aux 通路各一遍（`aux_lam=0` 的 recompute 早退 + 带 `q_center` 的 D-M2-2 通路）。
    """
    import copy

    pol0 = _tiny(seed=3)

    def _bufs(pol):
        b1 = make_synthetic_buffer(pol, 96, seed=11)
        b2 = make_synthetic_buffer(pol, 96, seed=12)
        cols = b2.tensors()
        g = torch.Generator().manual_seed(99)
        qc = (torch.rand(96, generator=g, dtype=torch.float64) - 0.5) * 0.6   # λ-free、非全零
        b2 = RolloutBuffer.from_arrays({**cols, "q_center": qc})
        return b1, b2

    b1, b2 = _bufs(pol0)
    out = []
    for name, buf, aux_lam, epochs, apply in (("recompute(aux=0)", b1, 0.0, 1, False),
                                              ("q_center(aux=0.1)", b2, 0.1, 2, True)):
        pa, pb = copy.deepcopy(pol0), copy.deepcopy(pol0)
        ref = _ref_update_pre_m14(pa, buf, epochs=epochs, minibatch=32, clip=0.2,
                                  ent_coef=0.01, lr_head=3e-4, apply=apply, gamma=1.0,
                                  lam=1.0, aux_lam=aux_lam, seed=1234)
        got = PPOTrainer(pb, lr_head=3e-4, seed=1234).update(
            buf, epochs=epochs, minibatch=32, clip=0.2, ent_coef=0.01, lr_head=3e-4,
            apply=apply, gamma=1.0, lam=1.0, aux_lam=aux_lam, critic="none",
            engine="synthetic")
        bad, nk = _bitwise_report(ref, got)
        assert not bad, f"[{name}] 与 M14 之前的实现**不是逐位相同**：{bad}"
        sd_a, sd_b = pa.state_dict(), pb.state_dict()
        dmax = max(float((sd_a[k].double() - sd_b[k].double()).abs().max())
                   for k in sd_a if sd_a[k].is_floating_point())
        assert dmax == 0.0, f"[{name}] 最终权重 max|Δ| = {dmax:.3e} ≠ 0"
        for k in ("loss_v", "explained_var", "v_mean", "v_std", "clip_vloss"):
            assert got[k] is None, f"[{name}] critic=none 时 {k} 应为 None，实测 {got[k]!r}"
        assert got["critic"] == "none" and float(got["gae_lam"]) == 1.0
        out.append(f"{name}: {nk} 个日志字段逐位相同、权重 max|Δ|=0")

    pol_none = _tiny(seed=3)
    assert pol_none.value_head is None and pol_none.critic == "none"
    pc = pol_none.param_counts()
    assert pc["value_head"] == 0 and pc["total"] == 12696, f"critic=none 的参数变多了：{pc}"
    return ("；".join(out) + f"；critic=none ⇒ value_head={pol_none.value_head}、"
            f"参数 {pc['total']}（= M13 的 tiny 总量，**没多出 4,865 个**）")


def t24_critic_gae() -> str:
    """T24 **critic=vsmall + GAE(λ<1)**（M14 的六条）。

    (a) `compute_gae` 与**朴素双重循环**（先算 δ，再 `Σ (γλ)^k δ`）逐位一致 `<1e-9`；
    (b) `lam<1 & critic=none` **抛错**（`check_critic_lam` / `update` / `compute_returns` 三处）；
    (c) `V≡0` 时 GAE 退化成**折扣求和**：`lam<1` ⇒ 折扣是 **γλ**（与 `compute_returns(γλ)` 同，`<1e-9`）、
        `lam=1` ⇒ 与 `compute_returns(γ)` 同（这是任务描述里那条，**只有 λ=1 才成立**）；
    (d) `explained_var`：V 完美 ⇒ **1.0**、V≡0 ⇒ **0.0**（逐位）；
    (e) `critic=vsmall` 的 `ratio@epoch0 ≤ 1e-5`（加 V 不动 logits）；
    (f) value head：**4,865** 参数、**BN=0**、`train_scope` 三档都把它纳入可训。
    """
    from my_ai.az_intent.ppo_v3 import check_critic_lam, compute_gae, explained_var
    from my_ai.az_intent.ppo_v3_train import TRAIN_SCOPES, configure_train_scope

    # ── (a) GAE vs 朴素双重循环（3 局 × 2 座位、长度不等、跨局交错）────────────────
    rng = np.random.default_rng(14)
    gids = np.array([0, 0, 1, 0, 1, 1, 1, 2, 0, 2, 2, 2, 0, 1, 2, 0])
    seats = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
    n = int(gids.shape[0])
    rewards = rng.integers(-3, 4, size=n).astype(np.float64)
    vals = rng.normal(0.0, 2.0, size=n).astype(np.float64)
    gamma, lam = 0.99, 0.95
    buf = _abuf(rewards.tolist(), gids.tolist(), seats.tolist())
    got = compute_gae(buf, torch.as_tensor(vals), gamma=gamma, lam=lam).numpy()
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (g_, s_) in enumerate(zip(gids.tolist(), seats.tolist())):
        groups.setdefault((int(g_), int(s_)), []).append(i)
    naive = np.zeros(n)
    for idxs in groups.values():
        deltas = [rewards[i] + (gamma * vals[idxs[j + 1]] if j + 1 < len(idxs) else 0.0)
                  - vals[i] for j, i in enumerate(idxs)]
        for j, i in enumerate(idxs):
            s = 0.0
            for k in range(j, len(idxs)):
                s += (gamma * lam) ** (k - j) * deltas[k]
            naive[i] = s
    d_a = float(np.abs(got - naive).max())
    assert d_a < 1e-9, f"GAE 与朴素双重循环不一致：{d_a:.3e}"
    assert abs(float(got[tuple(groups[(0, 0)][:1])[0]])) > 0.0, "GAE 全 0（没算？）"

    # ── (b) lam<1 & critic=none 抛错（三处入口）────────────────────────────────
    msgs = []
    for tag, fn in (("check_critic_lam", lambda: check_critic_lam("none", 0.95)),
                    ("update", lambda: PPOTrainer(_tiny(), seed=1).update(
                        buf, epochs=1, minibatch=8, apply=False, lam=0.95, aux_lam=0.0)),
                    ("compute_returns", lambda: compute_returns(buf, lam=0.95))):
        try:
            fn()
        except (ValueError, AssertionError) as exc:
            assert "lam" in str(exc) or "λ" in str(exc), f"{tag} 的报错信息没提 λ：{exc}"
            msgs.append(tag)
        else:
            raise AssertionError(f"{tag}(lam=0.95, critic=none) 竟然没抛错")
    assert len(msgs) == 3, f"只有 {msgs} 抛了错"

    # ── (c) V≡0 ⇒ 退化成折扣求和（λ<1 用 γλ；λ=1 用 γ）──────────────────────────
    zeros = torch.zeros(n, dtype=torch.float64)
    gae_lam = compute_gae(buf, zeros, gamma=gamma, lam=lam).numpy()
    ref_gl = compute_returns(buf, gamma=gamma * lam, lam=1.0).numpy()
    d_c1 = float(np.abs(gae_lam - ref_gl).max())
    gae_one = compute_gae(buf, zeros, gamma=gamma, lam=1.0).numpy()
    ref_g = compute_returns(buf, gamma=gamma, lam=1.0).numpy()
    d_c2 = float(np.abs(gae_one - ref_g).max())
    assert d_c1 < 1e-9, f"V≡0 时 GAE(γ,λ) ≠ 折扣求和(γλ)：{d_c1:.3e}"
    assert d_c2 < 1e-9, f"V≡0、λ=1 时 GAE ≠ compute_returns(γ)：{d_c2:.3e}"
    assert abs(lam - 1.0) > 1e-12 and d_c1 >= 0.0

    # ── (d) explained_var：完美 V ⇒ 1.0；V≡0 ⇒ 0.0 ─────────────────────────────
    rets = torch.as_tensor(rng.normal(0.0, 3.0, size=n))
    ev_perfect = explained_var(rets, rets)
    ev_zero = explained_var(zeros, rets)
    ev_inv = explained_var(-rets, rets)          # 反号 ⇒ < 0（不是恒 0 的空洞实现）
    assert ev_perfect == 1.0, f"V 完美时 explained_var = {ev_perfect!r} ≠ 1.0"
    assert ev_zero == 0.0, f"V≡0 时 explained_var = {ev_zero!r} ≠ 0.0"
    assert ev_inv < -1.0, f"V=−R 时 explained_var = {ev_inv:.3f} 应显著 < 0（说明非空洞）"

    # ── (e) critic=vsmall 的 ratio@epoch0 ≤ 1e-5（V 不影响 logits）──────────────
    polv = Policy(arch="small", seed=0, critic="vsmall").eval()   # ⚠️ eval：Dropout2d 只在 train() 生效
    pc = polv.param_counts()
    assert pc["value_head"] == 4865, f"value head 参数 {pc['value_head']} ≠ 4,865"
    from my_ai.az_intent.ppo_v3_arch import count_bn

    assert count_bn(polv) == 0, "critic=vsmall 时出现了 BatchNorm"
    buf_s = make_synthetic_buffer(polv, 128, seed=11)
    log = PPOTrainer(polv, seed=7).update(buf_s, epochs=1, minibatch=64, apply=False,
                                          aux_lam=0.0, critic="vsmall", lam=0.95)
    dev = float(log["ratio_dev_max"])
    assert dev <= 1e-5, f"critic=vsmall 的 ratio@epoch0 = {dev:.3e} > 1e-5"
    assert log["loss_v"] is not None and np.isfinite(log["loss_v"]), "loss_v 没算出来"
    assert log["explained_var"] is not None and np.isfinite(log["explained_var"])
    assert abs(float(log["gae_lam"]) - 0.95) < 1e-12
    # V 必须**非平凡**（不是恒 0 的空壳）：随机初始化下 V 的 std > 0
    with torch.no_grad():
        v_s = polv.forward_value({"board": buf_s.board[:64], "stats": buf_s.stats[:64]})
    assert float(v_s.std()) > 0.0, "V 恒为常数（value head 没接上特征？）"
    # 与**不带 V** 的 logits 逐位相同 ⇒ 加 critic 不改策略行为
    with torch.no_grad():
        l_v = polv({"board": buf_s.board[:64], "stats": buf_s.stats[:64]})
    pol0 = Policy(arch="small", seed=0, critic="none").eval()
    pol0.load_state_dict({k: v for k, v in polv.state_dict().items()
                          if not str(k).startswith("value_head.")}, strict=True)
    with torch.no_grad():
        l_0 = pol0({"board": buf_s.board[:64], "stats": buf_s.stats[:64]})
    d_logits = float((l_v - l_0).abs().max())
    assert d_logits == 0.0, f"critic=vsmall 与 none 的 logits 差 {d_logits:.3e}（应逐位 0）"

    # ── (f) train_scope 三档都含 value head、且断言 BN=0 ────────────────────────
    scope_out = []
    for scope in TRAIN_SCOPES:
        p = Policy(backend="tiny", seed=0, critic="vsmall")
        info = configure_train_scope(p, scope)
        n_vh = int(sum(q.numel() for q in p.value_head.parameters()))
        n_tr = int(sum(q.numel() for q in p.value_head.parameters() if q.requires_grad))
        assert n_tr == n_vh, f"scope={scope} 时 value head 只有 {n_tr}/{n_vh} 可训"
        assert info["value_head_params"] == n_vh and info["value_head_trainable"] == n_vh
        scope_out.append(f"{scope}:{n_vh}")
    bad_dtype = [k for k, v in polv.state_dict().items()
                 if "value_head" in str(k) and not v.is_floating_point()]
    assert not bad_dtype, f"value head 里有非浮点参数：{bad_dtype}"

    # ── (g) **worker 路径往返**：ckpt → spec → build_policy(spec, state) → logits 与 V 逐位 ────
    #    这是 8 个 rollout worker / 评测端真正走的那条路（M9 对 `head_mlp` 做过同款检查）：
    #    只要 `policy_spec` 漏了 `critic`，worker 就会按"无 value head"重建 ⇒ `strict=True` 加载
    #    立刻报 unexpected keys。T24(g) 把这条钉死。
    import tempfile

    from my_ai.az_intent import ppo_v3_collect as C
    from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt

    g2 = torch.Generator().manual_seed(23)
    b_probe = torch.randn(8, 28, 19, 19, generator=g2)
    s_probe = torch.randn(8, 42, generator=g2)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "vsm.pt"
        save_ckpt(ck, polv, meta={"iter": 0, "train_scope": "full", "aux_lambda": 0.1,
                                  "gamma": 0.99, "gae_lam": 0.95, "vf_coef": 0.5})
        pol2, meta2 = load_ckpt(ck, device="cpu")
        assert meta2["critic"] == "vsmall" and meta2["critic_upgraded"] is False
        spec = C.policy_spec(pol2, ckpt_path=None)
        assert spec.get("critic") == "vsmall", f"policy_spec 漏了 critic：{spec.get('critic')!r}"
        pw = C.build_policy({**spec, "device": "cpu"},
                            {k: v.detach().cpu() for k, v in pol2.state_dict().items()}, seed=0)
        assert pw.critic == "vsmall" and pw.value_head is not None, "worker 侧没建 value head"
        assert set(pw.state_dict()) == set(pol2.state_dict()), "键集合不一致（IPC 会挂）"
        n_vw = int(sum(q.numel() for q in pw.value_head.parameters()))
        assert n_vw == 4865, f"worker 侧 value head {n_vw} ≠ 4,865"
        with torch.no_grad():
            l_src, v_src = polv({"board": b_probe, "stats": s_probe}), \
                polv.forward_value({"board": b_probe, "stats": s_probe})
            l_dst, v_dst = pw({"board": b_probe, "stats": s_probe}), \
                pw.forward_value({"board": b_probe, "stats": s_probe})
        d_l = float((l_src - l_dst).abs().max())
        d_v = float((v_src - v_dst).abs().max())
        assert d_l == 0.0 and d_v == 0.0, \
            f"worker 路径重建后不逐位：logits max|Δ| = {d_l:.3e}、V max|Δ| = {d_v:.3e}"
        # ckpt 里三处记录必须一致（`spec` / 平铺 / `policy_state` 的 value_head.* 键）
        import torch as _t

        blob = _t.load(str(ck), map_location="cpu", weights_only=False)
        assert blob["spec"]["critic"] == blob["critic"] == "vsmall"
        assert any(str(k).startswith("value_head.") for k in blob["policy_state"])
        # vsmall 的 ckpt 配 `critic=none` ⇒ 拒绝静默丢 V
        try:
            load_ckpt(ck, device="cpu", critic="none")
        except ValueError as exc:
            assert "critic" in str(exc), f"拒绝理由不对：{exc}"
        else:
            raise AssertionError("vsmall ckpt + critic=none 竟然被接受（静默丢训过的 V）")

    # ── (h) **ret_norm=1**：价值目标 = G/σ（本批 std），explained_var 对缩放不变 ──────────
    polr = Policy(arch="small", seed=0, critic="vsmall").eval()
    buf_r = make_synthetic_buffer(polr, 128, seed=11)
    log_r = PPOTrainer(polr, seed=7).update(buf_r, epochs=1, minibatch=64, apply=False,
                                            aux_lam=0.0, critic="vsmall", lam=1.0,
                                            ret_norm=True)
    cols_r = buf_r.tensors()
    g_mc = compute_returns({**cols_r, "reward": cols_r["reward"].double()}, gamma=1.0, lam=1.0)
    sig = float(g_mc.std(unbiased=False))
    assert log_r["ret_std"] is not None and abs(float(log_r["ret_std"]) - sig) < 1e-12, \
        f"ret_std {log_r['ret_std']} ≠ std(G) {sig}"
    assert abs(float(log_r["sigma"]) - sig) < 1e-12
    # `A = G/σ − V`、`R^λ = A + V = G/σ` ⇒ `v_target_std == std(G/σ) == 1`（望远镜，逐位级）
    assert abs(float(log_r["v_target_std"]) - 1.0) < 1e-9, \
        f"γ=1,λ=1 时 R^λ 应恰为 G/σ ⇒ std 应为 1，实测 {log_r['v_target_std']}"
    # 归一化后 loss_v 是 O(1)（同数据不归一化时 ≈ 0.5·E[G²]，大一个量级）
    assert float(log_r["loss_v"]) < 5.0, f"ret_norm 后 loss_v = {log_r['loss_v']} 不是 O(1)"
    assert abs(float(log_r["adv_std_scaled"]) - 1.0) < 0.05, \
        f"归一化单位的 adv std 应 ≈1，实测 {log_r['adv_std_scaled']}"
    assert abs(float(log_r["adv_std"]) - sig * float(log_r["adv_std_scaled"])) < 1e-9, \
        "adv_std（原始单位）应 = σ × adv_std_scaled"
    # `explained_var` 对**共同的尺度缩放**不变（定义是方差比）
    ev_a = explained_var(torch.as_tensor(g_mc.numpy()), torch.as_tensor(g_mc.numpy() * 0.5))
    ev_b = explained_var(torch.as_tensor(g_mc.numpy() / 3.7),
                         torch.as_tensor(g_mc.numpy() * 0.5 / 3.7))
    assert abs(ev_a - ev_b) < 1e-12, f"explained_var 不是尺度不变：{ev_a} vs {ev_b}"
    assert float(log_r["loss_v_scaled"]) >= 0.0

    # ── (i) **ret_norm=0 与改动前逐位相同**（σ≡1.0 ⇒ 除法/乘法都是精确恒等）─────────
    polx = Policy(arch="small", seed=0, critic="vsmall").eval()
    cols_b = buf_r.tensors()
    with torch.no_grad():                       # 独立复算 update 内部那一份 V（eval 模式确定）
        v_ref = polx.forward_value({"board": cols_b["board"],
                                    "stats": cols_b["stats"]}).double()
    g_ref = compute_gae({**cols_b, "reward": cols_b["reward"].double()}, v_ref,
                        gamma=1.0, lam=1.0)
    log_0 = PPOTrainer(polx, seed=7).update(buf_r, epochs=1, minibatch=64, apply=False,
                                            aux_lam=0.0, critic="vsmall", lam=1.0)
    assert _same(float(log_0["adv_std"]), float(g_ref.std(unbiased=False))), \
        "ret_norm=0 的 adv_std 与逐字复算的 GAE 不一致（σ≢1？）"
    assert _same(float(log_0["v_mean"]), float(v_ref.mean())), "ret_norm=0 的 V 被改动了"
    assert _same(float(log_0["v_target_std"]), float((g_ref + v_ref).std(unbiased=False)))
    for k in ("ret_std", "sigma", "vf_grad_ratio"):
        assert log_0[k] is None, f"ret_norm=0 时 {k} 应为 None，实测 {log_0[k]!r}"
    # `loss_v_scaled` = vf_coef·loss_v（两种模式都报；它是价值项**对总 loss 的实际贡献**）
    assert abs(float(log_0["loss_v_scaled"]) - 0.5 * float(log_0["loss_v"])) < 1e-9
    assert abs(float(log_r["loss_v_scaled"]) - 0.5 * float(log_r["loss_v"])) < 1e-9
    # 同配置再跑一次 ⇒ 逐位相同（确定性；σ 通路确实没被走）
    polx2 = Policy(arch="small", seed=0, critic="vsmall").eval()
    polx2.load_state_dict(polx.state_dict())
    log_0b = PPOTrainer(polx2, seed=7).update(buf_r, epochs=1, minibatch=64, apply=False,
                                             aux_lam=0.0, critic="vsmall", lam=1.0,
                                             ret_norm=False)
    for k in ("loss_v", "loss_pi", "v_mean", "explained_var", "ratio_dev_max"):
        assert _same(float(log_0[k]), float(log_0b[k])), f"ret_norm=0 两次不一致：{k}"
    # 归一化确实把价值损失降了一个量级（同 buffer、同一份初始权重）
    assert float(log_0["loss_v"]) > 2.0 * float(log_r["loss_v"]), \
        f"ret_norm 没把 loss_v 降下来：{log_0['loss_v']} vs {log_r['loss_v']}"
    # `ret_norm=1` 配 critic=none ⇒ 抛错
    try:
        check_critic_lam("none", 1.0, True)
    except ValueError as exc:
        assert "ret_norm" in str(exc), f"拒绝理由不对：{exc}"
    else:
        raise AssertionError("ret_norm=1 & critic=none 竟然被接受")

    # ── (j) **vf_detach=1**：价值项对共享骨干**零梯度**，但 value head 自己还在学 ────────
    #    动机（实测）：共享骨干版中后期 `vf_grad_ratio ≈ 18×`、`grad_norm` 1.27（对照 0.73、
    #    100% 被 clip 到 0.5）⇒ 骨干基本在学预测 V。detach 是这件事的直接解药。
    def _one(seed: int, **kw):
        torch.manual_seed(int(seed) + 1234)     # ⚠️ small 的卷积权重吃**全局** RNG ⇒ 必须种
        p = Policy(arch="small", seed=0, critic="vsmall").eval()
        b = make_synthetic_buffer(p, 96, seed=11)
        lg = PPOTrainer(p, seed=7).update(b, epochs=1, minibatch=48, clip=0.2, ent_coef=0.01,
                                          lr_head=3e-4, apply=True, gamma=1.0, lam=1.0,
                                          aux_lam=0.0, critic="vsmall", **kw)
        gsum = float(sum(q.grad.abs().sum() for q in p.value_head.parameters()
                         if q.grad is not None))
        return lg, gsum, p

    log_d, gsum_d, pol_d = _one(0, vf_detach=True)
    assert float(log_d["vf_grad_ratio"]) == 0.0, \
        f"vf_detach=1 时 vf_grad_ratio = {log_d['vf_grad_ratio']}（应**恰好** 0.0）"
    assert gsum_d > 0.0, "vf_detach=1 时 value head 自己也没梯度（V 学不动 ⇒ 这是冻住而不是 detach）"
    assert bool(log_d["vf_detach"]) is True
    log_s, gsum_s, _pol_s = _one(0)                     # 共享版：比值应 > 0
    assert float(log_s["vf_grad_ratio"]) > 0.0, "共享版的 vf_grad_ratio 竟然是 0（读数没接上）"
    assert log_s["vf_detach"] is False
    # detach=0 与"显式 vf_detach=False"逐位相同（默认路径没被动过）
    log_s2, _g2, _p2 = _one(0, vf_detach=False)
    for k in ("loss_v", "loss_pi", "vf_grad_ratio", "explained_var", "v_mean", "ratio_dev_max"):
        assert _same(float(log_s[k]), float(log_s2[k])), f"detach=0 两次不一致：{k}"
    # `vf_detach=1` 配 critic=none ⇒ 抛错
    try:
        check_critic_lam("none", 1.0, False, True)
    except ValueError as exc:
        assert "vf_detach" in str(exc), f"拒绝理由不对：{exc}"
    else:
        raise AssertionError("vf_detach=1 & critic=none 竟然被接受")

    # ── (k) **critic=vsep（独立骨干）**：结构上不可能污染策略骨干 ──────────────────
    from my_ai.az_intent.ppo_v3_value import make_value_net

    torch.manual_seed(7)
    pol_v = Policy(arch="small", seed=0, critic="vsep").eval()
    pcv = pol_v.param_counts()
    v_net = pol_v.value_head
    ids_pi = {id(q) for q in list(pol_v.enc.parameters())
              + list(pol_v.class_head.parameters())}
    ids_v = {id(q) for q in v_net.parameters()}
    assert not (ids_pi & ids_v), "vsep 与策略**共享**了参数（那就不是独立骨干了）"
    assert count_bn(v_net) == 0, "vsep 的 value CNN 里有 BatchNorm"
    assert int(v_net.n_params()) == 31457, f"vsep value CNN 参数 {v_net.n_params()} ≠ 31,457"
    assert pcv["value_head"] == 31457 and pcv["total"] == 56136 + 31457, \
        f"vsep 总参数 {pcv['total']} ≠ 56,136 + 31,457"
    # (k1) 价值头**能学**：合成数据 y = w·stats，小号 vsep（ch=8、1 层）跑 150 步 Adam
    g3 = torch.Generator().manual_seed(31)
    b_v = torch.zeros(128, 28, 19, 19)
    s_v = torch.randn(128, 42, generator=g3)
    w_v = torch.randn(42, generator=g3)
    y_v = s_v @ w_v
    net = make_value_net(stats_dim=42, ch=8, n_conv=1, seed=0)
    opt_v = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _step in range(150):
        opt_v.zero_grad(set_to_none=True)
        ((net(b_v, s_v) - y_v) ** 2).mean().backward()
        opt_v.step()
    with torch.no_grad():
        ev_learn = explained_var(net(b_v, s_v), y_v)
    assert ev_learn > 0.9, f"vsep 的价值头学不动：explained_var = {ev_learn:.3f}"

    # (k2) **不污染**：vf_coef=0 与 vf_coef=0.5 两次 update ⇒ **策略侧参数逐位相同**
    #      ⚠️ 必须把 max_grad_norm 放大（默认 0.5 会把两臂的梯度按不同比例裁剪 ⇒ 耦合）
    def _upd_vsep(vf: float):
        torch.manual_seed(9)
        p = Policy(arch="small", seed=0, critic="vsep").eval()
        b = make_synthetic_buffer(p, 96, seed=11)
        PPOTrainer(p, seed=7, max_grad_norm=1e9).update(
            b, epochs=1, minibatch=48, clip=0.2, ent_coef=0.01, lr_head=3e-4, apply=True,
            gamma=1.0, lam=1.0, aux_lam=0.0, critic="vsep", ret_norm=True, vf_coef=vf)
        return p

    p_v0, p_v5 = _upd_vsep(0.0), _upd_vsep(0.5)
    sd0, sd5 = p_v0.state_dict(), p_v5.state_dict()
    bad_pi = [k for k in sd0 if not str(k).startswith("value_head.")
              and not torch.equal(sd0[k], sd5[k])]
    assert not bad_pi, f"vf_coef 改了**策略侧**参数：{bad_pi[:3]}"
    d_vh = max(float((sd0[k].double() - sd5[k].double()).abs().max())
               for k in sd0 if str(k).startswith("value_head."))
    assert d_vh > 0.0, "vf_coef=0.5 时 value head 没变（价值项没生效？）"
    # vsep 的 vf_grad_ratio 口径：**结构上** 0.0（没有共享参数），不是"测出来很小"
    log_vsep = PPOTrainer(pol_v, seed=7).update(
        make_synthetic_buffer(pol_v, 96, seed=11), epochs=1, minibatch=48, apply=True,
        aux_lam=0.0, critic="vsep", gamma=1.0, lam=1.0, ret_norm=True)
    assert float(log_vsep["vf_grad_ratio"]) == 0.0 and bool(log_vsep["vf_detach"]) is False

    # (k3) ckpt 往返 + worker 路径（与 (g) 同款），V 由**自己的骨干**算
    with tempfile.TemporaryDirectory() as td:
        ckv = Path(td) / "vsep.pt"
        save_ckpt(ckv, pol_v, meta={"iter": 0, "train_scope": "full", "aux_lambda": 0.1,
                                    "gamma": 1.0, "gae_lam": 1.0})
        pv2, mv2 = load_ckpt(ckv, device="cpu")
        assert mv2["critic"] == "vsep"
        specv = C.policy_spec(pv2, ckpt_path=None)
        assert specv["critic"] == "vsep" and int(specv["value_cnn"]["ch"]) == 32, \
            f"vsep 的 value_cnn 没进 spec：{specv.get('value_cnn')}"
        pwv = C.build_policy({**specv, "device": "cpu"},
                             {k: v.detach().cpu() for k, v in pv2.state_dict().items()}, seed=0)
        assert pwv.critic == "vsep" and int(pwv.value_head.n_params()) == 31457
        assert set(pwv.state_dict()) == set(pv2.state_dict())
        with torch.no_grad():
            lv_a = pol_v({"board": b_probe, "stats": s_probe})
            vv_a = pol_v.forward_value({"board": b_probe, "stats": s_probe})
            lv_b = pwv({"board": b_probe, "stats": s_probe})
            vv_b = pwv.forward_value({"board": b_probe, "stats": s_probe})
        d_lv = float((lv_a - lv_b).abs().max())
        d_vv = float((vv_a - vv_b).abs().max())
        assert d_lv == 0.0 and d_vv == 0.0, \
            f"vsep 的 worker 路径不逐位：logits {d_lv:.3e}、V {d_vv:.3e}"

    return (f"(a) GAE vs 朴素双重循环 max|Δ| = {d_a:.1e}（<1e-9）；"
            f"(b) lam<1 & critic=none 在 {msgs} 三处都抛错；"
            f"(c) V≡0：GAE(γ,λ) vs compute_returns(γλ) {d_c1:.1e}、λ=1 vs γ {d_c2:.1e}；"
            f"(d) explained_var：完美 V {ev_perfect:.1f}、V≡0 {ev_zero:.1f}、V=−R {ev_inv:.2f}；"
            f"(e) ratio@epoch0 = {dev:.1e}、loss_v = {log['loss_v']:.3g}、"
            f"explained_var = {log['explained_var']:.3f}、V_std = {float(v_s.std()):.4f}、"
            f"logits vs critic=none max|Δ| = {d_logits:.1f}；"
            f"(f) value head {pc['value_head']} 参数、BN {count_bn(polv)} 个、"
            f"各 scope 可训 {scope_out}；"
            f"(g) worker 路径（ckpt→spec→build_policy）键集合相同、"
            f"logits max|Δ| = {d_l:.1f}、V max|Δ| = {d_v:.1f}、n_params_value_head = {n_vw}；"
            f"(h) ret_norm=1：σ = {sig:.4f}（= std(G)）、v_target_std = "
            f"{log_r['v_target_std']:.12f}、loss_v = {log_r['loss_v']:.2f}（O(1)）、"
            f"adv_std {log_r['adv_std']:.3f} ⇒ {log_r['adv_std_scaled']:.3f}（归一化单位）；"
            f"(i) ret_norm=0：adv_std 与逐字复算的 GAE 逐位相同、ret_std/σ/vf_grad_ratio 全 None、"
            f"loss_v = {log_0['loss_v']:.2f}（未归一化，> 2× 归一化值）、两次跑逐位相同；"
            f"(j) vf_detach=1：vf_grad_ratio = {log_d['vf_grad_ratio']:.1f}（**恰好 0**）、"
            f"value head 自己的 |grad| 和 = {gsum_d:.2e}（还在学）；共享版比值 "
            f"{log_s['vf_grad_ratio']:.2f} > 0；detach=0 两次逐位相同；"
            f"(k) **critic=vsep（独立骨干）**：参数 {pcv['value_head']}（总 {pcv['total']} = 56,136 + "
            f"{pcv['value_head']}）、与策略参数 id 不相交、BN {count_bn(v_net)} 个；"
            f"小号 vsep 学 y=w·stats 150 步后 explained_var = {ev_learn:.3f}（>0.9）；"
            f"**vf_coef 0 vs 0.5 的策略侧参数逐位相同**（value head 自身差 {d_vh:.1e} ⇒ 价值项真在生效）"
            f"；vk 的 worker 路径 logits {d_lv:.1f}/V {d_vv:.1f} 逐位相同")


def t22_board_fp16() -> str:
    """T22 **board fp16 一致性（M13）**：P2 的教训（量化必须在**编码时**发生）。

    断言 4 组：
    (a) buffer 里 board 的 dtype = `float16` 且**逐位等于** `board32.astype(float16)`；
    (b) **前向一致性**：update 侧（读 buffer 的 fp16 列）与 rollout 侧（`fp16→fp32` 的那一份）
        的 logits **逐位相同 = 0.0**（`Policy.forward` 里 `as_tensor(dtype=float32)` 与 numpy 的
        `astype(float32)` 对 fp16 是同一个精确转换）；
    (c) 与纯 fp32 前向的 logits 差 ≤ 1e-3（报实测值；差值 ≠ 0 说明量化真的发生了，非空洞）；
    (d) 在该 buffer 上跑一次 `update(epochs=1, apply=False)` ⇒ **`ratio@epoch0 ≤ 1e-5`**（P2 闸门）。
    另报一个**反例**读数（存 fp16、但 `logp_old` 用 fp32 前向算）的 ratio 偏差，用来显示闸门余量。
    """
    from my_ai.az_intent import ppo_v3_collect as C

    # 用**真骨干**（M12 的 `posnet_A_k5_m32.pt`）测最有意义 —— 它是长跑/部署真正用的前向；
    # 缺 ckpt 时退回 tiny（判据完全相同，只是量化敏感性弱一些，报告里会写清用的哪个）。
    if Path(DEFAULT_CKPT).exists():
        pol, who = Policy(ckpt_path=DEFAULT_CKPT, warm_start=True, seed=0).eval(), "真骨干"
    else:
        pol, who = Policy(backend="tiny", seed=0).eval(), "tiny(无 ckpt)"
    rows, b32 = _fake_m13_rows(pol, board_dtype="fp16", seed=22)
    buf = C.rows_to_buffer_prealloc(rows, board_dtype="fp16")
    assert buf.board_dtype == "fp16", f"buffer 的 board_dtype = {buf.board_dtype} ≠ fp16"
    # ── (a) 存储 dtype + 逐位等于 astype(fp16) ────────────────────────────────
    assert buf.board.dtype == torch.float16, f"board 列 dtype = {buf.board.dtype} ≠ float16"
    q16 = torch.from_numpy(np.stack([r["board"] for r in rows]))     # 行里存的就是量化值
    assert torch.equal(buf.board, q16), "buffer 的 board 列 ≠ 行里的 fp16（写坏了）"
    q_expect = torch.from_numpy(b32.astype(np.float16))
    assert torch.equal(buf.board, q_expect), "buffer 的 board ≠ board32.astype(fp16)"
    quant_delta = float((b32.astype(np.float16).astype(np.float32) - b32).__abs__().max())
    # ── (b) 前向一致性：update 侧 vs rollout 侧（逐位 0.0）────────────────────
    with torch.no_grad():
        l_upd = pol({"board": buf.board, "stats": buf.stats})                  # update 侧
        l_roll = pol({"board": torch.from_numpy(b32.astype(np.float16).astype(np.float32)),
                      "stats": buf.stats})                                     # rollout 侧
        l_f32 = pol({"board": torch.from_numpy(b32), "stats": buf.stats})      # 纯 fp32 对照
    d_bit = float((l_upd - l_roll).abs().max())
    d_f32 = float((l_upd - l_f32).abs().max())
    assert d_bit == 0.0, f"fp16 前后向不逐位相同：max|Δlogits| = {d_bit:.3e}"
    assert d_f32 <= 1e-3, f"fp16 vs fp32 的 logits 差 {d_f32:.3e} > 1e-3（量化太粗？）"
    # ── (d) 该 buffer 上的 ratio@epoch0（P2 的回归闸门）──────────────────────
    log = PPOTrainer(pol, seed=7).update(buf, epochs=1, minibatch=len(buf), apply=False,
                                         aux_lam=0.0)
    dev = float(log["ratio_dev_max"])
    assert dev <= 1e-5, f"fp16 buffer 的 ratio@epoch0 = {dev:.3e} > 1e-5（P2 复发：不同源！）"
    # ── 反例读数（不断言，只报余量）：存 fp16 但 logp_old 用 fp32 前向 ─────────
    bad_rows, _ = _fake_m13_rows(pol, board_dtype="fp16", seed=22, logp_from_fp32=True)
    bad = C.rows_to_buffer_prealloc(bad_rows, board_dtype="fp16")
    dev_bad = float(PPOTrainer(pol, seed=7).update(bad, epochs=1, minibatch=len(bad),
                                                   apply=False, aux_lam=0.0)["ratio_dev_max"])
    return (f"[{who}] (a) board dtype **{buf.board.dtype}**、== board32.astype(fp16) **逐位相同**"
            f"（量化 |Δ| = {quant_delta:.2e}，非零 ⇒ 确实量化了）；"
            f"(b) update 侧 vs rollout 侧 logits max|Δ| = **{d_bit:.1f}**（逐位）；"
            f"(c) fp16 vs fp32 logits max|Δ| = **{d_f32:.2e}**（≤1e-3）；"
            f"(d) ratio@epoch0 = **{dev:.2e}**（≤1e-5）；"
            f"反例（存 fp16 但 logp 用 fp32 前向算）= {dev_bad:.2e}")


def t25_ban_classes() -> str:
    """T25 **`--ban-classes`（M17）**：**动作空间仍是 24 维**、指定类**永不进入可用集**。

    为什么要这条：M17 的两条臂（禁闪电 / 禁拆塔）靠"永久 mask 一个类"来做因果实验，前提是
    ① 动作空间/槽位/ckpt **一点不变**（所以能从 `m5_long/iter0200` resume）；
    ② mask 在 rollout 与 update 两侧是**同一个**函数（⇒ `logp_old` 自洽、`ratio@epoch0 = 1`）。

    断言：
    (a) `ban={17}` ⇒ 在"冷却好了 + 买得起"的 dp 上闪电**也不出现**；其余类与不 ban **逐位相同**；
    (b) `ban={16}` ⇒ 拆塔类消失，其余不变；
    (c) `ban=()` ⇒ 与"从不设 env"**完全一样**（默认逐位不变）；
    (d) `ban={23}`（HOLD）/越界类号 ⇒ 抛错（不静默降级）；
    (e) 24 槽位的 buffer（mask 里 17 恒 False）上 `update` ⇒ `ratio@epoch0 ≤ 1e-5`。
    """
    from my_ai.az_intent.ppo_v3_pos import BAN_ENV, banned_classes

    def _av(s) -> list[int]:
        return [int(c) for _m, c in _avail(s)]

    base = _real_state(coins=400)
    base.coins[0] = 400
    base.weapon_cooldowns[0, 1] = 0                 # LIGHTNING_STORM 冷却好
    ref = _av(base)
    assert 17 in ref, f"前提不成立：金币 400 + cd=0 时闪电不在可用集（{ref}）"

    os.environ[BAN_ENV] = "17"
    try:
        got = _av(base)
    finally:
        os.environ.pop(BAN_ENV, None)
    assert 17 not in got, "ban=17 时闪电仍然可用"
    assert [c for c in ref if c != 17] == got, f"ban=17 改动了别的类：{ref} vs {got}"

    os.environ[BAN_ENV] = "16"
    try:
        got16 = _av(base)
    finally:
        os.environ.pop(BAN_ENV, None)
    assert 16 not in got16 and [c for c in ref if c != 16] == got16, "ban=16 的结果不对"
    assert banned_classes() == frozenset(), "清掉 env 后 banned_classes() 应该为空"

    for bad, why in (("23", "HOLD"), ("24", "越界"), ("abc", "非整数")):
        os.environ[BAN_ENV] = bad
        try:
            banned_classes()
        except ValueError:
            pass
        else:
            raise AssertionError(f"ban={bad}（{why}）竟然被接受")
        finally:
            os.environ.pop(BAN_ENV, None)
    # (c) 默认不变：不设 env ⇒ 与 ban=() 等价
    os.environ[BAN_ENV] = ""
    try:
        assert _av(base) == ref
    finally:
        os.environ.pop(BAN_ENV, None)

    # (e) 24 槽位 + mask 里 17 恒 False ⇒ update 的 ratio@epoch0 仍然是 1
    pol = _tiny(seed=5)
    pol.eval()
    buf = make_synthetic_buffer(pol, 128, seed=11)
    cols = buf.tensors()
    avail = cols["avail_mask"].clone()
    avail[:, 17] = False
    mid = cols["macro_id"].clone()
    mid[mid == 17] = HOLD_CLS                        # 被 ban 的类不可能是"已执行的动作"
    with torch.no_grad():
        _lp, taken = logprobs_by_macro(pol, cols["board"], cols["stats"], avail, mid)
    buf = RolloutBuffer.from_arrays({**cols, "avail_mask": avail, "macro_id": mid,
                                     "logp_old": taken.double()})
    assert int(buf.tensors()["avail_mask"].shape[-1]) == NUM_CLASSES, "ban 改了动作空间维度！"
    log = PPOTrainer(pol, seed=7).update(buf, epochs=1, minibatch=64, apply=False, aux_lam=0.0)
    dev = float(log["ratio_dev_max"])
    assert dev <= 1e-5, f"ban 之后的 ratio@epoch0 = {dev:.3e}（mask 与 logp_old 不同源？）"
    return (f"(a) ban=17：闪电从可用集消失，其余 {len(ref) - 1} 类**逐位相同**；"
            f"(b) ban=16：拆塔消失、其余不变；(c) ban 空 ⇒ 与默认完全一样；"
            f"(d) ban HOLD/越界/非整数 都抛错；(e) 24 槽位不变、"
            f"mask 里 17 恒 False 的 buffer 上 ratio@epoch0 = {dev:.1e}（≤1e-5）")


def t26_widen_channels() -> str:
    """T26 **通道加宽（net2net，函数保持）**：`ch=32 → 48`。

    为什么要它：M18 要测"容量是不是瓶颈"，做法是从瓶颈 ckpt **加宽后继续训**——
    前提是**加宽本身不改变函数**（否则"容量"这个变量被随机初始化污染）。

    断言：
    (a) 参数 56,136 → **118,248**（2.11×）、BN 仍 0；
    (b) **logits 逐位不变**（`max|Δ| ≤ 1e-6`，实测报 0.0）；
    (c) `--head-mlp 64` 与 `--critic vsmall` 两种组合也保持（logits 与 V 都 ≤1e-6）；
    (d) 变窄 / 对已加宽的再加宽 ⇒ 抛错（不静默重建、不丢已训权重）；
    (e) 存成 ckpt 后 `spec["small"]["ch"] == 48` ⇒ `load_ckpt` 按新通道数重建、logits 逐位相同。
    """
    import copy
    import tempfile

    from my_ai.az_intent.ppo_v3_arch import count_bn
    from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt
    from my_ai.az_intent.widen_small import check_function_preserved, widen_channels

    torch.manual_seed(0)
    pol = Policy(arch="small", seed=0).eval()
    n0 = int(sum(p.numel() for p in pol.parameters()))
    assert n0 == 56136, f"ch=32 的参数 {n0} ≠ 56,136"
    old = copy.deepcopy(pol)
    info = widen_channels(pol, 48, verbose=False)
    n1 = int(sum(p.numel() for p in pol.parameters()))
    assert n1 == 118248, f"ch=48 的参数 {n1} ≠ 118,248（预期 2.11×）"
    assert int(count_bn(pol)) == 0, "加宽后出现了 BatchNorm"
    dev = check_function_preserved(old, pol)
    assert dev["logits_max_dev"] <= 1e-6, f"加宽后 logits 变了：{dev['logits_max_dev']:.3e}"

    # (c) head_mlp=64
    torch.manual_seed(0)
    p_mlp = Policy(arch="small", seed=0, head_mlp=64).eval()
    old_mlp = copy.deepcopy(p_mlp)
    widen_channels(p_mlp, 48, verbose=False)
    d_mlp = check_function_preserved(old_mlp, p_mlp)["logits_max_dev"]
    assert d_mlp <= 1e-6, f"head_mlp=64 加宽后 logits 变了：{d_mlp:.3e}"
    # (c) critic=vsmall
    torch.manual_seed(0)
    p_cr = Policy(arch="small", seed=0, critic="vsmall").eval()
    with torch.no_grad():                    # 让 V 不是常数（否则 0.0 的等价性是空洞的）
        for q in p_cr.value_head.fc2.parameters():
            q.normal_(0.0, 0.5)
    old_cr = copy.deepcopy(p_cr)
    widen_channels(p_cr, 48, verbose=False)
    dc = check_function_preserved(old_cr, p_cr)
    assert dc["logits_max_dev"] <= 1e-6, f"critic=vsmall 加宽后 logits 变了：{dc['logits_max_dev']:.3e}"
    assert dc.get("V_max_dev", 0.0) <= 1e-6, f"critic=vsmall 加宽后 V 变了：{dc.get('V_max_dev')}"
    _gv = torch.Generator().manual_seed(77)
    with torch.no_grad():
        v_std = float(p_cr.forward_value({"board": torch.randn(8, 28, 19, 19, generator=_gv),
                                          "stats": torch.randn(8, 42, generator=_gv)}).std())
    assert v_std > 0.0, "V 恒为常数 ⇒ (c) 的 V 等价性检验是空洞的"

    # (d) 变窄 / 再加宽 ⇒ 抛错
    for bad in (32, 40):
        try:
            widen_channels(copy.deepcopy(pol), bad, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f"widen 到 {bad}（≤ 当前 48）竟然被接受")

    # (e) ckpt 往返：spec 记 ch=48，load 回来逐位相同
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "wide.pt"
        save_ckpt(ck, pol, meta={"iter": 0, "train_scope": "full", "aux_lambda": 0.1,
                                 "gamma": 0.98})
        pol2, m2 = load_ckpt(ck, device="cpu")
        n2 = int(sum(p.numel() for p in pol2.parameters()))
        ch2 = int(getattr(pol2.enc, "ch", -1))
        assert ch2 == 48 and n2 == 118248, f"load 回来 ch={ch2}、参数 {n2}（应为 48 / 118,248）"
        d2 = check_function_preserved(pol, pol2)["logits_max_dev"]
        assert d2 == 0.0, f"加宽 ckpt 往返后 logits 变了：{d2:.3e}"

    return (f"(a) 参数 56,136 → **{n1}**（{n1 / n0:.2f}×、BN {count_bn(pol)} 个）；"
            f"(b) 加宽前后 logits max|Δ| = **{dev['logits_max_dev']:.1f}**（≤1e-6）；"
            f"(c) head_mlp=64：{d_mlp:.1e}；critic=vsmall：logits {dc['logits_max_dev']:.1e} / "
            f"V {dc.get('V_max_dev', 0.0):.1e}（V 的 std {v_std:.3f} ⇒ 非空洞）；"
            f"(d) 变窄/再加宽都抛错；(e) ckpt 往返 ch=48、参数 {n2}、logits max|Δ| = {d2:.1f}")


def t27_stage2_scorers() -> str:
    """T27 **三档二阶段打分器（M21）**：`stage2 ∈ {idle, policy, tree}`。

    动机（M19 的发现）：`idle` 口径（s1hp，H=32）里"建塔恒正、HOLD 恒 0" ⇒ **系统性惩罚耐心**。
    `policy` 档把 rollout 里的行动者换成**当前策略**（双方都用策略下 N 回合）⇒ 才可能看见长期收益。

    断言：
    (a) `stage2=idle` 的分数与 `light_s1hp.score_cells_s1hp` **逐位相同**；
    (b) `policy` 档：同一 `(state, class, cell, seed)` **两次打分相同**（CRN/确定性）；
    (c) `policy` 档**降低"建塔偏置"**：人工局面（coins 高、场上无塔）里
        `(HOLD − BUILD)` 在 `policy` 下**严格大于**在 `idle` 下（idle 的 BUILD 恒为正）；
    (d) `policy` 档**不改原 state**（clone 语义）：hp / coins / 塔数 / 回合数都不变；
    (e) 两档返回同一签名的 `(op, info)`，`info["scores"]` 覆盖全部非 HOLD 合法类。
    """
    from my_ai.az_intent.light_s1hp import (H_DEFAULT, make_build_op,
                                            score_cells_s1hp_with_meta)
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.stage2_score import choose_action, score_idle, score_policy

    torch.manual_seed(0)
    pol = Policy(arch="small", seed=0).eval()
    feat = default_feat()
    macro = tuple(pol.macro_classes)

    def _mid_state(warm: int):
        """**有战斗的中局**：双方 HOLD 推进 `warm` 回合（让蚂蚁出生），再给满金币、场上无塔。

        ⚠️ 不能用 `warm=0`：那时场上没有蚂蚁，**idle rollout 的 32 回合里 hp 一点不变**
        ⇒ 所有分数都是 0，测试变成空洞的。
        """
        s = _real_state(rounds=0, coins=400)
        for _ in range(int(warm)):
            s.apply_operation_list(0, [])
            s.apply_operation_list(1, [])
            s.advance_round()
        s.coins[0] = 400
        return s

    st = _mid_state(20)

    # ── (a) idle 与 s1hp 逐位相同 ─────────────────────────────────────────────
    from SDK.backend.model import Operation
    from SDK.utils.constants import HIGHLAND_CELLS, OperationType

    cell = None
    for (x, y) in HIGHLAND_CELLS[0]:
        op = Operation(OperationType.BUILD_TOWER, int(x), int(y))
        if st.can_apply_operation(0, op):
            cell = (int(x), int(y))
            break
    assert cell is not None, "找不到可建塔的格"
    op_build = Operation(OperationType.BUILD_TOWER, cell[0], cell[1])
    mask = np.zeros((19, 19), dtype=bool)
    mask[cell[0], cell[1]] = True
    ref, meta = score_cells_s1hp_with_meta(st, 0, mask, horizon=H_DEFAULT,
                                           make_op=make_build_op, prescreen=False)
    ref_score = float(ref[cell])
    mine, base_mine = score_idle(st, 0, [op_build], horizon=H_DEFAULT)
    assert float(base_mine) == float(meta["hold_hp"]), "idle 的 hold_hp 与 s1hp 不同"
    d_idle = abs(float(mine[0]) - ref_score)
    assert d_idle == 0.0, f"idle 档与 s1hp 不是逐位相同：Δ = {d_idle:.3e}"

    # ── (b)(d) policy 档：确定性 + 不改 state ────────────────────────────────
    snap = (int(st.coins[0]), int(st.coins[1]), int(st.bases[0].hp), int(st.bases[1].hp),
            len(st.towers_of(0)), len(st.towers_of(1)), int(st.round_index))
    s1, _b1 = score_policy(st, 0, [op_build], policy=pol, feat=feat, macro=macro,
                           rounds=16, mode="argmax", seed=7)
    s2, _b2 = score_policy(st, 0, [op_build], policy=pol, feat=feat, macro=macro,
                           rounds=16, mode="argmax", seed=7)
    assert s1[0] == s2[0] and _b1 == _b2, f"policy 档不确定：{s1} vs {s2}"
    s3, _b3 = score_policy(st, 0, [op_build], policy=pol, feat=feat, macro=macro,
                           rounds=16, mode="sample", seed=7)
    s4, _b4 = score_policy(st, 0, [op_build], policy=pol, feat=feat, macro=macro,
                           rounds=16, mode="sample", seed=7)
    assert s3[0] == s4[0] and _b3 == _b4, f"policy(sample) 档不确定：{s3} vs {s4}"
    snap2 = (int(st.coins[0]), int(st.coins[1]), int(st.bases[0].hp), int(st.bases[1].hp),
             len(st.towers_of(0)), len(st.towers_of(1)), int(st.round_index))
    assert snap == snap2, f"policy 档改了原 state：{snap} vs {snap2}"

    # ── (c) 耐心：policy 档必须降低"建塔偏置" ───────────────────────────────
    idle_build = float(mine[0])                    # idle 口径下建塔的 Δhp
    pol_build = float(s3[0])                       # policy 口径（sample、16 回合）下建塔的 Δhp
    idle_hold_minus_build = 0.0 - idle_build
    pol_hold_minus_build = 0.0 - pol_build
    assert idle_build > 0.0, f"idle 口径下建塔应当恒正（短视偏置），实测 {idle_build}"
    assert pol_hold_minus_build > idle_hold_minus_build, (
        f"policy 档没有降低建塔偏置：idle(hold−build) = {idle_hold_minus_build:.3f}，"
        f"policy = {pol_hold_minus_build:.3f}")

    # ── (e) 同签名 (op, info) ────────────────────────────────────────────────
    op_i, info_i = choose_action(st, 0, mode="idle")
    op_p, info_p = choose_action(st, 0, mode="policy", policy=pol, feat=feat, macro=macro,
                                 rounds=16, policy_mode="argmax", seed=7)
    for info in (info_i, info_p):
        assert set(info) >= {"scores", "HOLD", "n_cand", "ms_per_cand", "ms_total"}
        assert info["HOLD"] == 0.0 and info["n_cand"] == len(info["scores"]) > 0
    # ⚠️ HOLD 也参与 argmax ⇒ `op` 可能为 None（= 选 HOLD）；用 `picked_hold` 交叉校验
    assert (op_i is None) == bool(info_i["picked_hold"]), "idle 的 op/picked_hold 不一致"
    assert (op_p is None) == bool(info_p["picked_hold"]), "policy 的 op/picked_hold 不一致"
    assert info_i["n_cand"] > 0 and info_p["n_cand"] > 0
    try:
        choose_action(st, 0, mode="tree")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("stage2=tree 竟然没抛 NotImplementedError")
    _o, info_i2 = choose_action(st, 0, mode="idle")
    assert info_i["scores"] == info_i2["scores"], "idle 档两次调用分数不同"
    snap3 = (int(st.coins[0]), int(st.bases[0].hp), len(st.towers_of(0)), int(st.round_index))
    assert snap3 == (snap[0], snap[2], snap[4], snap[6]), f"choose_action 改了 state：{snap3}"

    return (f"(a) idle vs s1hp 逐位相同（Δ = {d_idle:.1e}，hold_hp {int(base_mine)}）；"
            f"(b) policy 档确定性：argmax {s1[0]:.1f}=={s2[0]:.1f}、"
            f"sample {s3[0]:.1f}=={s4[0]:.1f}（seed 7、16 回合）；"
            f"(c) **耐心**：idle 下建塔 Δhp = **{idle_build:.1f}**（⇒ HOLD−BUILD = "
            f"{idle_hold_minus_build:.1f}），policy 下建塔 Δhp = **{pol_build:.1f}**"
            f"（⇒ HOLD−BUILD = **{pol_hold_minus_build:+.1f}**）⇒ 建塔偏置被压低 "
            f"{pol_hold_minus_build - idle_hold_minus_build:+.1f} HP；"
            f"(d) 原 state 未被改（coins/hp/塔数/回合都一致）；"
            f"(e) 同签名 (op, info)，|avail|={info_i['n_cand']}"
            f"（idle 选中 HOLD={op_i is None}、policy 选中 HOLD={op_p is None}），"
            f"idle {info_i['ms_per_cand']:.2f} ms/候选 vs policy "
            f"{info_p['ms_per_cand']:.2f} ms/候选（16 回合）；tree 抛 NotImplementedError")


TESTS = [("T1 ratio@epoch0==1", t1_ratio_epoch0),
         ("T2 logp_old 逐位可复算", t2_logp_recompute),
         ("T3 mask 生效", t3_mask_effective),
         ("T4 望远镜恒等式(γ=1,λ=1)", t4_telescoping),
         ("T5 座位反对称", t5_seat_antisymmetry),
         ("T6 跨局不串", t6_no_cross_game_leak),
         ("T7 动作集合法性+decode 一致", t7_action_set_legality),
         ("T8 热启逐位", t8_warm_start),
         ("T9 直接子类型升级", t9_direct_child_upgrades),
         ("T10 空地只有建塔", t10_empty_ground_only_build),
         ("T11 超武当场买得起", t11_superweapon_must_afford),
         ("T12 aux 决策内中心化", t12_aux_centering),
         ("T13 真位置层接线", t13_position_wiring),
         ("T14 位置层性能(<50ms/24类)", t14_position_cost),
         ("T15 动作空间不变量(aux 无关+B3 守卫)", t15_action_space_invariants),
         ("T16 可用⇒可解码(B3 不变式)", t16_available_implies_decodable),
         ("T17 小 CNN(arch=small, 零BN)", t17_small_arch),
         ("T18 γ<1 折扣回报", t18_gamma_discount),
         ("T19 多op回合语义(multiop)", t19_multiop_turn),
         ("T20 零初始化残差MLP头(--head-mlp 64)", t20_head_mlp_residual),
         ("T21 预分配等价(copy==prealloc==shm)", t21_prealloc_equivalence),
         ("T22 board fp16 一致性(ratio@epoch0)", t22_board_fp16),
         ("T23 critic=none 逐位回归(M14)", t23_critic_none_bitwise),
         ("T24 critic=vsmall + GAE(λ<1)(M14)", t24_critic_gae),
         ("T25 --ban-classes(M17)", t25_ban_classes),
         ("T26 通道加宽(net2net, M18)", t26_widen_channels),
         ("T27 三档二阶段打分器(idle/policy/tree, M21)", t27_stage2_scorers)]


def main(argv=None) -> int:
    argv = list(argv or [])
    only = [a for a in argv if a.startswith("T") or a.isdigit()]
    torch.set_num_threads(TORCH_THREADS)          # 纪律：单线程
    _utf8_stdout()
    print(f"# PPO v3 M0 单测（{len(TESTS)} 个；macro = {len(macro_classes())} 类；"
          f"收缩版仍可切 = {CONSERVATIVE_MACRO_CLASSES}；aux λ = {P.aux_lambda()}；"
          f"threads={TORCH_THREADS}）", flush=True)
    fails = []
    for idx, (name, fn) in enumerate(TESTS, start=1):
        if only and f"T{idx}" not in only and str(idx) not in only:
            continue
        try:
            info = fn()
            print(f"[PASS] {name}: {info}", flush=True)
        except Exception as exc:                   # noqa: BLE001 —— 汇总所有失败再退出
            fails.append((name, exc))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
    print(f"\n# 结果：{len(TESTS) - len(fails)}/{len(TESTS)} PASS"
          + ("" if not fails else f"；FAIL = {[n for n, _ in fails]}"), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
