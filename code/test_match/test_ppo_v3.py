"""PPO v3 · M0 单测（7 个，全部**不跑对弈**、不碰真实训练）。

`python code/test_match/test_ppo_v3.py`（或 `python code/my_ai/az_intent/ppo_v3.py --selftest`）。

| # | 测什么 | 判据 |
|---|---|---|
| T1 | `ratio@epoch0 == 1`（B1 回归） | `epochs=1, apply=False` ⇒ `max|ratio−1| < 1e-6` |
| T2 | `logp_old` 可逐位复算（B1 的正解） | 重算 `log_softmax(mask(logits))[macro_id]` 与存下的列 `< 1e-9` |
| T3 | mask 生效（B2 回归） | 非法槽位 logπ 恰为 `-inf`；`exp(logπ)` 合法项和 = 1（`<1e-6`） |
| T4 | γ=1,λ=1 望远镜恒等式 | `G_t == Σr − prefix_{<t}`（`<1e-9`） |
| T5 | 座位反对称（设计 §7.2.2） | 对称 batch ⇒ 分座位 `A_mean` 符号相反、样本数平衡 ≤5%、归一化后整体均值 ≈0 |
| T6 | 跨局/跨座位不串 | 两 `game_id`（且同局两 `seat`）交错 ⇒ 与分开算**逐位相同** |
| T7 | 宏观动作合法性（真 dp） | HOLD 恒在；闪电只在 `class_mask[17]` 真时出现；每个动作 `can_apply` 通过；买得起时闪电出现 |
| T8 | 热启（真 ckpt，轻量） | `initial_conv/resblocks/stats_mlp/policy_base` 与 `class_state` 逐位相同；头是新初始化的 |

每个测试都打印 `[PASS]` 行；任一失败 ⇒ 非零退出（**不绕过**）。
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "code", _REPO_ROOT / "Ant-Game"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3 import (  # noqa: E402
    DEFAULT_CKPT, HOLD_CLS, PPOTrainer, Policy, RolloutBuffer, compute_returns,
    macro_action_list, macro_classes, make_synthetic_buffer, masked_log_softmax,
    rule_operation)

TORCH_THREADS = 1


def _utf8_stdout() -> None:
    """Windows 控制台默认 GBK ⇒ `✓/−/⇒/π` 会 UnicodeEncodeError（实测踩过）；改成 utf-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                        # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
            pass


def _tiny(seed: int = 0) -> Policy:
    return Policy(backend="tiny", seed=seed)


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
    trainer = PPOTrainer(pol, seed=7)
    log = trainer.update(buf, epochs=1, minibatch=64, apply=False)
    dev = log["ratio_dev_max"]
    assert dev < 1e-6, f"epoch0 的 max|ratio-1| = {dev:.3e} ≥ 1e-6（B1 没修好？）"
    # 非空洞性检查：真 step 之后 ratio 必须偏离 1（否则说明 ratio 根本没接上策略）
    pol2, buf2 = _tiny(), None
    buf2 = make_synthetic_buffer(pol2, 128, seed=11)
    log2 = PPOTrainer(pol2, seed=7).update(buf2, epochs=1, minibatch=64, apply=True)
    assert log2["ratio_dev_max"] > 0.0, "step 后 ratio 仍恒为 1 ⇒ ratio 没接上策略"
    return (f"epoch0 max|ratio-1| = {dev:.3e} (<1e-6)；step 后 max|ratio-1| = "
            f"{log2['ratio_dev_max']:.3e} (>0，非空洞)；ratio_p50 = {log['ratio_p50']:.9f}")


# ─── T2：logp_old 可逐位复算 ────────────────────────────────────────────────
def t2_logp_recompute(verbose: bool = True) -> str:
    """`logp_old` 可复算。

    ⚠️ 实测（2026-11-18）：**同一份张量**重算 ⇒ 逐位相同（0.0）；但 buffer 的列是 `stack`
    出来的另一块内存 ⇒ CPU 卷积/GEMM 换了内存对齐会走到不同 kernel，logp 偶尔差 **1 ulp
    = 1.19e-07**（6 次里约 1 次）。所以：
      * 「同一张量」用严格 `<1e-9`；
      * 「跨内存块 / 打乱顺序」用 `<1e-6`（与设计 §7.3 的 `ratio@epoch0 = 1.0 ± 1e-6` 同尺度）；
      * 另加**对照组**：故意把 `macro_id` 错位 1 个 ⇒ 偏差必须 ≫1e-6（B1 型错误是 O(0.1~10)），
        以证明这条断言不是空洞的。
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
    g = torch.Generator().manual_seed(33)
    logits = torch.randn(16, len(macro_classes()), generator=g)
    avail = torch.rand(16, len(macro_classes()), generator=g) < 0.5
    avail[:, 0] = True
    logp = masked_log_softmax(logits, avail)
    illegal = ~avail
    assert torch.isinf(logp[illegal]).all(), "非法槽位不是 -inf"
    assert (logp[illegal] < 0).all(), "非法槽位不是 -inf（正向）"
    sums = logp.exp().sum(dim=-1)
    dev = float((sums - 1.0).abs().max())
    assert dev < 1e-6, f"exp(logπ) 合法项和偏离 1：{dev:.3e}"
    # 手工极端例：只有 HOLD 合法 ⇒ logp[HOLD] 必须恰为 0（softmax 只在合法项上归一）
    only = torch.zeros(1, len(macro_classes()), dtype=torch.bool)
    only[0, 0] = True
    lp = masked_log_softmax(torch.tensor([[5.0, -1.0, 0.5, 2.0, 0.0, 1.0, -3.0]]), only)
    assert abs(float(lp[0, 0])) < 1e-9 and torch.isinf(lp[0, 1:]).all()
    return (f"非法槽位 logπ 全是 -inf（{int(illegal.sum())} 个）；Σ_{'{合法}'}exp(logπ) 最大偏差 "
            f"{dev:.3e}；只留 HOLD 时 logπ[HOLD] = {float(lp[0, 0]):.1e}")


# ─── T4：γ=1,λ=1 的望远镜恒等式 ─────────────────────────────────────────────
def t4_telescoping(verbose: bool = True) -> str:
    rng = np.random.default_rng(0)
    rewards = rng.integers(-3, 4, size=32).astype(np.float64)
    buf = _abuf(rewards, [0] * 32, [0] * 32)
    G = compute_returns(buf, gamma=1.0, lam=1.0).numpy()
    ref = rewards.sum() - np.concatenate([[0.0], np.cumsum(rewards)[:-1]])
    dev = float(np.abs(G - ref).max())
    assert dev < 1e-9, f"G_t != Σr − prefix_{{<t}}：max|Δ| = {dev:.3e}"
    # λ≠1 必须被拒（无 critic 时不许 bootstrap）
    try:
        compute_returns(buf, gamma=1.0, lam=0.95)
        raise AssertionError("lam=0.95 竟然被接受了（v3 必须拒绝）")
    except AssertionError as exc:
        assert "critic" in str(exc), f"拒绝理由不对：{exc}"
    return (f"32 步随机奖励：max|G_t − (Σr − prefix_{{<t}})| = {dev:.3e}（<1e-9）；"
            f"G_0 = {G[0]:.1f} = Σr = {rewards.sum():.1f}；lam=0.95 被拒 ✓")


# ─── T5：座位反对称（设计 §7.2.2） ──────────────────────────────────────────
def t5_seat_antisymmetry(verbose: bool = True) -> str:
    n_games, per_game = 8, 8                     # 每局每座位 8 个决策 ⇒ 两座各 64 行
    rewards, gids, seats = [], [], []
    for g in range(n_games):
        for k in range(per_game):
            rewards.append(3.0)                  # 座位 0：全 +3
            gids.append(g)
            seats.append(0)
            rewards.append(-5.0)                 # 座位 1：全 −5（|A| 不同 ⇒ 归一化非平凡）
            gids.append(g)
            seats.append(1)
    buf = _abuf(rewards, gids, seats)
    log = PPOTrainer(_tiny(), seed=7).update(buf, epochs=1, minibatch=64, apply=False)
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
    # (game 0, seat 0) 与 (game 1, seat 0) 交错；再混入同一局的两个座位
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
    return (f"交错 G = {[round(float(x), 1) for x in G]} == 分开算 {[round(float(x), 1) for x in exp]}"
            f"（max|Δ| = {dev:.1e}）；同局两座位各自独立（g9: seat1 {g9s1[0]:.0f} / seat0 {g9s0[0]:.0f}）")


# ─── T7：宏观动作合法性（真 dp，不跑对弈） ─────────────────────────────────
def t7_macro_legality(verbose: bool = True) -> str:
    from SDK.backend.engine import GameState
    from SDK.utils.constants import OperationType

    from my_ai.decoder import make_class_mask

    def check(state, player, tag):
        cm = make_class_mask(state, player)
        ml = macro_action_list(cm, player, state)
        cls_list = [c for _, c in ml]
        assert HOLD_CLS in cls_list, f"{tag}: HOLD 不在宏观动作里"
        assert (17 in cls_list) == bool(cm[17]), \
            f"{tag}: 闪电出现条件错（in_list={17 in cls_list}, mask17={bool(cm[17])}）"
        for _mid, cls in ml:
            op = rule_operation(state, player, cls)
            if cls == HOLD_CLS:
                assert op is None, f"{tag}: HOLD 竟产生了 op"
                continue
            assert op is not None, f"{tag}: 类 {cls} 的 rule_operation 为 None"
            assert state.can_apply_operation(player, op), \
                f"{tag}: 类 {cls} 的 op {(int(op.op_type), op.arg0, op.arg1)} 不可执行"
        return cm, ml

    s = GameState.initial(seed=0, cold_handle_rule_illegal=True)
    cm, ml = check(s, 0, "初始局面")
    assert 17 not in [c for _, c in ml], "初始金币 50 < 90，闪电不该出现"
    n_initial = len(ml)
    for _ in range(40):                          # 攒钱 + 有敌蚁（不跑对弈，只是空转回合）
        s.advance_round()
    s.coins[0] = 400
    cm, ml = check(s, 0, "金币 400")
    cls_list = [c for _, c in ml]
    assert 17 in cls_list, "买得起时闪电必须出现"
    s.apply_operation(0, rule_operation(s, 0, 0))   # 建一座塔 ⇒ 让"升级"宏观动作有落点
    s.advance_round()
    s.coins[0] = 400
    cm, ml = check(s, 0, "有塔之后")
    cls_list = [c for _, c in ml]
    assert 1 in cls_list, "有基础塔且金币够时，升级(类 1)必须出现"
    up = rule_operation(s, 0, 1)
    assert int(up.op_type) == int(OperationType.UPGRADE_TOWER) and int(up.arg1) == 1, \
        f"升级 op 不对：{(int(up.op_type), up.arg0, up.arg1)}"
    return (f"初始 → {n_initial} 个动作（无闪电，金币 {50}<90 ✓）；金币 400 → "
            f"{len(ml)} 个（{', '.join(str(c) for c in cls_list)}）；建塔后升级 op = "
            f"UPGRADE_TOWER(id={up.arg0}, type={up.arg1}) 且 can_apply ✓")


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
    with torch.no_grad():                        # 真前向一次：形状 (M,)
        logits = pol({"board": torch.zeros(28, 19, 19), "stats": torch.zeros(42)})
    assert tuple(logits.shape) == (len(macro_classes()),), \
        f"logits 形状 {tuple(logits.shape)} 不对（期望 ({len(macro_classes())},)，" \
        f"type={type(logits).__name__}）"
    return (f"逐位热启 {len(pairs)} 个张量 ✓（{cs['initial_conv.0.weight'].shape[0]} 通道、"
            f"{last + 1} 个 resblock）；骨干全冻结；可训练 {counts['trainable']} / "
            f"骨干 {counts['backbone']} 参数；前向 logits = {tuple(logits.shape)}")


TESTS = [("T1 ratio@epoch0==1", t1_ratio_epoch0),
         ("T2 logp_old 逐位可复算", t2_logp_recompute),
         ("T3 mask 生效", t3_mask_effective),
         ("T4 望远镜恒等式(γ=1,λ=1)", t4_telescoping),
         ("T5 座位反对称", t5_seat_antisymmetry),
         ("T6 跨局不串", t6_no_cross_game_leak),
         ("T7 宏观动作合法性", t7_macro_legality),
         ("T8 热启逐位", t8_warm_start)]


def main(argv=None) -> int:
    argv = list(argv or [])
    only = [a for a in argv if a.startswith("T") or a.isdigit()]
    torch.set_num_threads(TORCH_THREADS)          # 纪律：单线程
    _utf8_stdout()
    print(f"# PPO v3 M0 单测（{len(TESTS)} 个；宏观动作 = {macro_classes()}；"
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
