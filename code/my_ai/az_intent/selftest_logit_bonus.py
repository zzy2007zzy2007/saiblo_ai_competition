"""**变体 B（logit 偏置）的两条自检** —— 证据链见 `docs/plan_logit_bonus_exploration_20261122.md` §9.4。

```
① λ=0 逐位不变：`cmp-run` 比较"改前/改后"两次 **同 ckpt、同 seed、同参数** 的 1-iter 冒烟：
      · buffer 的 11 列（`board/stats/player/seat/macro_id/avail_mask/logp_old/reward/round/
        game_id/q_center`）逐列 `torch.equal`
      · iter ckpt 的每个张量逐位
      · train.jsonl 的**共有数值字段**逐位（计时/内存类字段天然不同，显式排除）
② λ>0 on-policy 一致：`onpolicy` 在 **CPU、单进程** 上采集几局（带冻结偏置），然后
      a. `logit_bias_rows` 对"整块 mask"与"逐行 mask"输出 `np.array_equal`（同一实现的确定性）
      b. **逐行 batch=1** 重算 logp（与 rollout 完全同形状/同路径）+ 同一份 f ⇒ 与 `logp_old` 逐位相同
      c. 去掉偏置重算 ⇒ Δ 很大（证明偏置**真的被用上**，没被悄悄丢掉）
      d. batch=N 重算（update 的真实形状）⇒ Δ ≈ 1 ulp（**改动前就有的**卷积 batch 差异，非新增漂移）

用法：
  python code/my_ai/az_intent/selftest_logit_bonus.py cmp-run --a DIR --b DIR
  python code/my_ai/az_intent/selftest_logit_bonus.py onpolicy --ckpt training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt \
      --counts-from training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl --lam 0.5 --games 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "Ant-Game", _REPO_ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                          # noqa: E402
from my_ai.az_intent.ppo_v3 import (                                    # noqa: E402
    Policy, RolloutBuffer, masked_log_softmax)

#: train.jsonl 里**天然不可能逐位相同**的字段（计时/内存/RSS/进程数）⇒ 比较时显式排除。
SKIP_EXACT = ("iter", "probe", "profile", "peak")
SKIP_PREFIX = ("wall_", "rss_", "cuda_", "mem_", "ipc_", "busy_", "worker_rss", "parent_rss",
               "collect_", "elapsed", "spawn_", "epoch0_s", "update_s")
SKIP_SUFFIX = ("_s", "_mb", "_mb_min", "_mb_peak", "_mb_end", "_mb_before", "_mb_after",
               "_mb_total_peak", "_mb_after_alloc", "_mb_after_dump", "_mb_after_rows",
               "_per_s", "_rss")


def _skip(k: str) -> bool:
    return (k in SKIP_EXACT or k.startswith(SKIP_PREFIX) or k.endswith(SKIP_SUFFIX))


def _num(v: Any) -> Any:
    """把可比较的标量原样返回；list/bool/str/None ⇒ 只比"是否相等"（返回 repr）。"""
    if isinstance(v, bool) or isinstance(v, str) or v is None:
        return ("scalar", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                        for x in v):
        return ("list", [float(x) for x in v])
    return ("repr", json.dumps(v, ensure_ascii=False, sort_keys=True))


def _eq_num(a: Any, b: Any) -> bool:
    """数值字段判等：**两个 NaN 算相等**（`collect-only`/`critic=none` 时很多字段是 NaN，
    `float('nan') != float('nan')` 会把"完全相同"误报成不同）。"""
    if a[0] != b[0]:
        return False
    if a[0] == "num":
        x, y = a[1], b[1]
        if x != x and y != y:          # 两个 NaN
            return True
        return bool(x == y)
    if a[0] == "list":
        xa, ya = a[1], b[1]
        return len(xa) == len(ya) and all(
            (xi == yi) or (xi != xi and yi != yi) for xi, yi in zip(xa, ya))
    return bool(a[1] == b[1])


def _policy_tensors(ck: dict) -> dict:
    """从 ckpt 里取出**真正的策略权重**。

    ⚠️ 2026-11-24 修：旧版只找 `policy`/`state_dict`，但本仓库的 ckpt 用的是
    **`policy_state`** ⇒ 旧版悄悄退化成"比较 ckpt 的顶层键"，一个张量都没比
    （`iter0001.pt` 只报了 `18 个键`，而 `policy_state` 本身是 dict 被跳过）。
    """
    for k in ("policy_state", "policy", "state_dict", "model"):
        v = ck.get(k)
        if isinstance(v, dict) and any(isinstance(t, torch.Tensor) for t in v.values()):
            return v
    return {k: v for k, v in ck.items() if isinstance(v, torch.Tensor)}


def cmd_cmp_run(args: argparse.Namespace) -> int:
    a_dir, b_dir = Path(args.a), Path(args.b)
    ok = True
    allow = tuple(k.strip() for k in str(getattr(args, "allow_new_keys", "") or "").split(",")
                  if k.strip())
    print("=" * 78)
    print(f"① buffer 11 列逐位比较：\n   A={a_dir/'buf.pt'}\n   B={b_dir/'buf.pt'}")
    buf_a = C.load_buffer(a_dir / "buf.pt")
    buf_b = C.load_buffer(b_dir / "buf.pt")
    ca, cb = buf_a.tensors(), buf_b.tensors()
    n_cols = len(RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS)
    print(f"   n = {len(buf_a)} vs {len(buf_b)}；列数 = {n_cols}；"
          f"board_dtype = {buf_a.board_dtype} vs {buf_b.board_dtype}")
    if len(buf_a) != len(buf_b):
        print("   ✗ 行数不同"); ok = False
    n_col_cmp = 0
    for k in (RolloutBuffer.COLUMNS + RolloutBuffer.EXTRA_COLUMNS):
        x, y = np.asarray(ca[k]), np.asarray(cb[k])
        same = bool(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y))
        n_col_cmp += 1
        print(f"   {'✓' if same else '✗'} {k:<12} dtype={x.dtype} shape={x.shape} "
              f"逐位{'相同' if same else '不同'}")
        ok = ok and same
    print(f"   比较的列数 = {n_col_cmp}（必须 = {n_cols}）")
    if n_col_cmp == 0:                    # ← 空转闸门
        print("   ✗ 一列都没比较（`n_col_cmp == 0`）⇒ 这个自检什么都没证明")
        ok = False

    print("=" * 78)
    print(f"② policy_state 逐位比较：\n   A={a_dir/'iter0001.pt'}\n   B={b_dir/'iter0001.pt'}")
    sa = torch.load(str(a_dir / "iter0001.pt"), map_location="cpu", weights_only=False)
    sb = torch.load(str(b_dir / "iter0001.pt"), map_location="cpu", weights_only=False)
    ta, tb = _policy_tensors(sa), _policy_tensors(sb)
    keys = sorted(set(ta) & set(tb))
    n_bad = 0
    for k in keys:
        x, y = ta[k], tb[k]
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
            continue
        if x.shape != y.shape or not torch.equal(x, y):
            n_bad += 1
            print(f"   ✗ {k}: shape {tuple(x.shape)} vs {tuple(y.shape)}，"
                  f"max|Δ|={float((x.float() - y.float()).abs().max()):.3e}")
    print(f"   A 独有键 {sorted(set(ta) - set(tb))}；B 独有键 {sorted(set(tb) - set(ta))}")
    print(f"   policy_state 张量 {len(keys)} 个，逐位不同 {n_bad} 个（0 = 逐位相同）")
    ok = ok and n_bad == 0 and set(ta) == set(tb)
    # 🔴 **空转闸门**（审计 R3 / Y10）：旧版在"两侧都取不到策略张量"时 `keys=[]` ⇒ 循环空转 ⇒
    #    `n_bad=0` ⇒ **PASS**。那正是历史上 `cmp-run` 找错键名那次事故的同一形状。
    if len(keys) == 0:
        print("   ✗ **`len(keys) == 0`** ⇒ 一个张量都没比较（ckpt 里没有 `policy_state`/`policy`/"
              "`state_dict`/`model`，也没有顶层张量）⇒ 这里**不能**判定为逐位相同")
        ok = False

    print("=" * 78)
    print("③ train.jsonl **共有**数值字段逐位比较（排除计时/内存字段）")
    ra = [json.loads(l) for l in (a_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
          if l.strip()]
    rb = [json.loads(l) for l in (b_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
          if l.strip()]
    print(f"   行数 {len(ra)} vs {len(rb)}")
    if not ra or not rb:
        print("   ✗ 有一侧 jsonl 是空的 ⇒ 无可比较的对象")
        return 1
    only_a = sorted(set(ra[0]) - set(rb[0]))
    only_b = sorted(set(rb[0]) - set(ra[0]))
    if only_a:
        print(f"   A 独有键：{only_a}")
    if only_b:
        print(f"   B 独有键（改后新增）：{only_b}")
    # 🔴 **空转闸门**（审计 R3 / Y10）：`only_a/only_b` 之前**只打印不判定** ⇒
    #    "键集合不变"这条承诺没有任何自动判定。现在走**显式白名单**（`--allow-new-keys`）。
    if only_b and not set(only_b) <= set(allow):
        print(f"   ✗ B 侧新增键不在白名单里：{sorted(set(only_b) - set(allow))}"
              f"（白名单 = {list(allow) or '空'}；要允许就传 `--allow-new-keys k1,k2`）")
        ok = False
    if only_a:
        print(f"   ✗ A 侧出现新键：{only_a}（A 是改前产物 ⇒ 不该有改后才加的键）")
        ok = False
    n_cmp, n_diff = 0, 0
    cfg_diff: list[str] = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        for k in sorted(set(x) & set(y)):
            if _skip(k):
                continue
            # **字符串/布尔/None = 配置字段**（不是训练数值）：单独列出来，不计入"逐位"判定
            if isinstance(x[k], str) or isinstance(x[k], bool) or x[k] is None:
                if x[k] != y[k]:
                    cfg_diff.append(f"iter{i} {k}: {x[k]!r} → {y[k]!r}")
                continue
            va, vb = _num(x[k]), _num(y[k])
            n_cmp += 1
            if not _eq_num(va, vb):
                n_diff += 1
                print(f"   ✗ iter{i} {k}: {va[1]} vs {vb[1]}")
    print(f"   共比较 {n_cmp} 个**训练数值**字段值，不同 {n_diff} 个（0 = 逐位相同）")
    if cfg_diff:
        print(f"   配置类字段（字符串，非训练数值）的差异 {len(cfg_diff)} 处：{cfg_diff}")
    ok = ok and n_diff == 0
    if n_cmp == 0:
        print("   ✗ **`n_cmp == 0`** ⇒ 一个训练数值字段都没比较（全被跳过 / 只有字符串）⇒ "
              "这里**不能**判定为逐位相同")
        ok = False
    print("=" * 78)
    print(f"结论：{'✅ 全部逐位相同' if ok else '❌ 有不一致（见上）'}")
    return 0 if ok else 1


def _tiny_cols(n: int = 4, m: int = 3) -> dict:
    """一份最小的 11 列 buffer 张量（只给自检用：`from_tensors` 需要全部列）。"""
    return {"board": torch.zeros(n, 2, 2, 2), "stats": torch.zeros(n, 42),
            "player": torch.zeros(n, dtype=torch.int64), "seat": torch.tensor([0, 1, 0, 1]),
            "macro_id": torch.tensor([0, 0, 1, 1]), "avail_mask": torch.ones(n, m, dtype=torch.bool),
            "logp_old": torch.zeros(n), "reward": torch.ones(n, dtype=torch.float64),
            "round": torch.tensor([1, 1, 2, 2]), "game_id": torch.zeros(n, dtype=torch.int64),
            "q_center": torch.zeros(n, dtype=torch.float64)}


def cmd_sig_guard(args: argparse.Namespace) -> int:
    """**变体 B 的偏置签名守卫**（审计 R3：旧版是 `()` vs `()` ⇒ 永远通过）。

    这条自检直接调 **`update()` 用的那个函数**（`ppo_v3.check_logit_bonus_guard`），
    不是复制一份逻辑 ⇒ "自检测的不是 update 那一份"这种形状被堵掉。
    """
    from my_ai.az_intent.ppo_v3 import RolloutBuffer, check_logit_bonus_guard
    from my_ai.az_intent.ppo_v3_train import LogitBonusController, subsample_buffer

    ok = True
    n_macro = 24
    ctrl = LogitBonusController(n_macro, lam=5.0, eps=0.2, scope="available", fname="share")
    ctrl.counts[:] = np.arange(n_macro) * 100        # 造一份非均匀的 N（f 才有内容）
    lb = ctrl.freeze()
    print("=" * 78)
    print("① `freeze()` 真的返回签名（旧版**没有** `sig` 键 ⇒ 守卫比的是 `()` vs `()`）")
    print(f"   freeze() 的键 = {sorted(lb)}")
    print(f"   sig = {lb.get('sig')}")
    ok = ok and "sig" in lb and len(tuple(lb["sig"])) == 6
    print(f"   {'✓' if 'sig' in lb else '✗'} `'sig' in freeze()` = {'sig' in lb}")

    print("=" * 78)
    print("② buffer 打标（与 `train.py` 主循环里那一行同一写法）+ **子样本搬运**")
    buf = RolloutBuffer.from_tensors(_tiny_cols())
    buf.logit_bonus_active = True
    buf.logit_bonus_sig = tuple(lb.get("sig") or ())
    sub = subsample_buffer(buf, 2, seed=0)
    print(f"   buf.logit_bonus_sig = {buf.logit_bonus_sig}")
    print(f"   subsample_buffer(k=2) 的 sig = {getattr(sub, 'logit_bonus_sig', None)}"
          f" ⇒ 与父 buffer 相同 = "
          f"{getattr(sub, 'logit_bonus_sig', None) == buf.logit_bonus_sig}")
    ok = ok and getattr(sub, "logit_bonus_sig", None) == buf.logit_bonus_sig
    check_logit_bonus_guard(buf, lb)
    check_logit_bonus_guard(sub, lb)
    print("   ✓ 正例：`check_logit_bonus_guard(buf, lb)` 与 `(sub, lb)` 都不 raise")

    def _raises(b, d) -> bool:
        try:
            check_logit_bonus_guard(b, d)
            return False
        except AssertionError:
            return True

    print("=" * 78)
    print("③ **反向验证**（每一条在旧代码下都是「不 raise」，现在必须 raise）")
    c2 = LogitBonusController(n_macro, lam=5.000001, eps=0.2, scope="available", fname="share")
    c2.counts[:] = np.arange(n_macro) * 100
    lb_lam = c2.freeze()
    r1 = _raises(buf, lb_lam)
    print(f"   λ 5 → 5.000001（同 scope/one_sided/f）⇒ raise = {r1}（要求 True）")
    ok = ok and r1
    c3 = LogitBonusController(n_macro, lam=5.0, eps=0.2, scope="all", fname="share")
    c3.counts[:] = np.arange(n_macro) * 100
    r2 = _raises(buf, c3.freeze())
    print(f"   scope available → all ⇒ raise = {r2}（要求 True）")
    ok = ok and r2
    c4 = LogitBonusController(n_macro, lam=5.0, eps=0.2, scope="available", fname="share",
                              one_sided=True)
    c4.counts[:] = np.arange(n_macro) * 100
    r3 = _raises(buf, c4.freeze())
    print(f"   one_sided 0 → 1 ⇒ raise = {r3}（要求 True）")
    ok = ok and r3
    c5 = LogitBonusController(n_macro, lam=5.0, eps=0.2, scope="available", fname="share")
    c5.counts[:] = np.arange(n_macro) * 100 + 1      # **同一 iter 却换了 f**（f 变了）
    r4 = _raises(buf, c5.freeze())
    print(f"   同一 λ/scope 但 f 不同（N 差 1）⇒ raise = {r4}（要求 True；f 的字节指纹在签名里）")
    ok = ok and r4
    r5 = _raises(buf, {k: v for k, v in lb.items() if k != "sig"})
    print(f"   update 侧缺 `sig`（旧版的形状：`tuple(d.get('sig') or ()) == ()`）⇒ raise = {r5}"
          f"（要求 True ⇒ 旧版那种「空签名」不再被当成通过）")
    ok = ok and r5
    r6 = _raises(buf, None)
    print(f"   buffer 带偏置标记但 update 给 `None` ⇒ raise = {r6}（要求 True；这一层旧版就有）")
    ok = ok and r6
    buf2 = RolloutBuffer.from_tensors(_tiny_cols())         # 完全没带偏置的 buffer
    r7 = _raises(buf2, lb)
    print(f"   buffer 没标记但 update 给了偏置 ⇒ raise = {r7}（要求 True）")
    ok = ok and r7
    print("=" * 78)
    print(f"结论：{'✅ 签名守卫真的会 raise（正例仍然通过）' if ok else '❌ 见上'}")
    return 0 if ok else 1


def cmd_gates(args: argparse.Namespace) -> int:
    """**反向验证 `cmp-run` 的两道空转闸门**（不训练；造合成 out-dir）。

    旧代码的形状是"比较 0 个对象也报 ✅" ⇒ 只有**故意造一个退化输入**才能证明闸门真的生效。
    这里造 4 组：
      1. 两侧都取不到策略张量（`len(keys)==0`）+ jsonl 只有被跳过的键（`n_cmp==0`）⇒ **必须 rc=1**；
      2. 健康输入（张量逐位相同 + 一个共有数值字段相同）⇒ **rc=0**（证明闸门不是"永远 FAIL"）；
      3. B 侧多一个白名单外的键 ⇒ **rc=1**；白名单允许时 ⇒ rc=0；
      4. 两侧该数值字段都是 NaN ⇒ rc=0（NaN==NaN 算相同；旧版 `a[k] != b[k]` 会误报）。
    """
    import tempfile

    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="cmp_run_gates_"))

    def make(name: str, *, tensors: bool, jl: dict) -> Path:
        d = tmp / name
        d.mkdir(parents=True, exist_ok=True)
        buf = RolloutBuffer.from_tensors(_tiny_cols())
        C.save_buffer(buf, d / "buf.pt")
        ck = {"format": "ppo_v3", "iter": 1}
        if tensors:                        # 真的 `policy_state`（28 个张量这里只放 2 个，够用）
            ck["policy_state"] = {"w": torch.arange(4, dtype=torch.float32),
                                  "b": torch.zeros(2, dtype=torch.float32)}
        torch.save(ck, str(d / "iter0001.pt"))
        (d / "train.jsonl").write_text(json.dumps(jl, ensure_ascii=False) + "\n", encoding="utf-8")
        return d

    def run(a_dir: Path, b_dir: Path, allow: str = "") -> int:
        return int(cmd_cmp_run(argparse.Namespace(a=str(a_dir), b=str(b_dir),
                                                  allow_new_keys=allow)))

    print("=" * 78)
    print("① 退化输入：两侧都没有策略张量 + jsonl 只有被跳过的键 ⇒ **必须 rc=1**")
    dz = {"iter": 0, "wall_iter_s": 1.0, "rss_mb_after": 2.0}
    rc1 = run(make("degA", tensors=False, jl=dz), make("degB", tensors=False, jl=dz))
    print(f"   rc = {rc1}（要求 1）")
    ok = ok and rc1 == 1

    print("=" * 78)
    print("② 健康输入：张量逐位相同 + 共有数值字段相同 ⇒ **rc=0**（闸门不是永远 FAIL）")
    hl = {"iter": 0, "reward_mean": 1.5, "explore_beta": 0.0}
    rc2 = run(make("okA", tensors=True, jl=hl), make("okB", tensors=True, jl=hl))
    print(f"   rc = {rc2}（要求 0）")
    ok = ok and rc2 == 0

    print("=" * 78)
    print("③ B 侧多一个**白名单外**的键 ⇒ **rc=1**；白名单允许时 ⇒ rc=0")
    hl_b = dict(hl, brand_new_key_xyz=1.0)
    rc3 = run(make("newA", tensors=True, jl=hl), make("newB", tensors=True, jl=hl_b))
    print(f"   rc = {rc3}（要求 1）")
    ok = ok and rc3 == 1
    rc3b = run(make("newA", tensors=True, jl=hl), make("newB", tensors=True, jl=hl_b),
               allow="brand_new_key_xyz")
    print(f"   允许白名单后 rc = {rc3b}（要求 0）")
    ok = ok and rc3b == 0

    print("=" * 78)
    print("④ 两侧该字段**都是 NaN** ⇒ rc=0（NaN==NaN；旧版 `a[k] != b[k]` 会误报成不同）")
    nanl = {"iter": 0, "reward_mean": float("nan"), "explore_beta": 0.0}
    rc4 = run(make("nanA", tensors=True, jl=nanl), make("nanB", tensors=True, jl=nanl))
    print(f"   rc = {rc4}（要求 0）")
    ok = ok and rc4 == 0

    print("=" * 78)
    print(f"结论：{'✅ 四组反向验证全过（闸门真的会 FAIL、健康输入仍然 PASS）' if ok else '❌ 见上'}")
    print(f"（临时目录 {tmp}，可删）")
    return 0 if ok else 1


def _load_policy(ckpt: str) -> Policy:
    """⚠️ **必须走 `load_ckpt`**（与 `ppo_v3_train.main()` 同一条路）。

    `Policy(ckpt_path=..., arch="small")` 会打印
    `[Policy] ⚠️ arch=small 从零训 ⇒ 忽略 ckpt_path 的骨干权重` ⇒ 拿到的是**随机骨干**，
    与训练里真正用的那份**不是同一个策略**（第一版自检踩过这个坑：重放一局的决策数 514 vs 参考 1024）。
    `load_ckpt` 才是"resume 一个 ckpt"的正路。
    """
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, meta = load_ckpt(ckpt, device="cpu", head_mlp=64, critic="vsep")
    pol.to(torch.device("cpu"))
    pol.device = torch.device("cpu")
    pol.eval()
    print(f"[selftest] 载入 ckpt：iter={meta.get('iter')} params={pol.param_counts()}")
    return pol


def _logp_one(pol: Policy, board: Any, stats: Any, avail: np.ndarray, m_id: int,
              bias_row: np.ndarray | None) -> float:
    """**与 `collect_game_policy` 完全同形状（batch=1）** 的一次前向 ⇒ logp[被选中的类]。"""
    b = torch.from_numpy(np.asarray(board, dtype=np.float32))
    s = torch.from_numpy(np.asarray(stats, dtype=np.float32))
    mask = torch.from_numpy(np.asarray(avail, dtype=bool)).view(1, -1)
    with torch.no_grad():
        logits = pol({"board": b, "stats": s}).view(1, -1)
        if bias_row is not None:
            logits = logits + torch.from_numpy(np.asarray(bias_row, dtype=np.float32)).view(1, -1)
        logp = masked_log_softmax(logits, mask)[0]
    return float(logp[int(m_id)])


def cmd_onpolicy(args: argparse.Namespace) -> int:
    from my_ai.az_intent.ppo_v3_train import (
        GOAL_CTRL_TOKEN, GOAL_KEY_CLASSES, GoalBiasController, LogitBonusController,
        SubsetBiasController, goal_key_logits, load_class_hist_sum, load_goal_bias_table,
        parse_goal_bias_pool)

    counts = load_class_hist_sum(args.counts_from) if args.counts_from else None
    pol = _load_policy(args.ckpt)
    macro = list(pol.macro_classes)
    if args.mode == "goal":
        # **A1**：每局抽一个目标 j（这里用 --p/--pool 控覆盖率），该局所有决策 += η_j·v_j/‖v_j‖
        # **A1 退火（2026-11-24）**：`--c0 > 0` ⇒ `--p` 被忽略、p_eff 由
        #   `Σw/(Σw+C(t))` 现算；`--eta-end < 1` ⇒ 表里每行再乘时间排程的 η 比值。
        #   ⇒ 这里跑出的是**开了退火之后**的 rollout，用来做 on-policy 一致（自检②）。
        pool = list(parse_goal_bias_pool(args.pool))
        table = load_goal_bias_table(args.table, n_macro=len(macro))
        ctrl_g = GoalBiasController(len(macro), p=float(args.p), pool=pool, table=table,
                                    macro=macro, seed=int(args.seed_subset),
                                    seat=int(args.seat), ctrl_eta=float(args.ctrl_eta),
                                    c0=float(args.c0), c_grow=float(args.c_grow),
                                    eta_end=float(args.eta_end),
                                    avail_weight=float(args.avail_weight),
                                    eps=float(args.eps), k_min=int(args.min_count),
                                    gate_fallback_frac=float(args.gate_fallback_frac))
        lb, pick, p_eff = ctrl_g.draw(int(args.iter_t), int(args.iters_anneal),
                                      list(range(int(args.games))))
        print(f"[onpolicy] **A1：目标条件探索** p={ctrl_g.p} (p_eff={p_eff}) seat={ctrl_g.seat} "
              f"pool={pool} 表={args.table} hash={ctrl_g.table_hash}")
        if ctrl_g.anneal or ctrl_g.eta_anneal:
            _wsum = ctrl_g.last_p_info.get("w_sum", float("nan"))
            print(f"[onpolicy] **退火开**：c0={ctrl_g.c0:g} grow={ctrl_g.c_grow:g} "
                  f"eps={ctrl_g.eps:g} γ={ctrl_g.avail_weight:g} | t={args.iter_t}/"
                  f"{int(args.iters_anneal) - 1} ⇒ p_eff={p_eff:.4f}"
                  f"（{'门控期：冻结在 p_high' if ctrl_g.last_p_info.get('gated') else f'Σw={_wsum:.4f}'}"
                  f"，C={ctrl_g.last_c:.4g}）| **η_eff/η_table={ctrl_g.last_eta_scale:.4f}**"
                  f" ⇒ 表里的幅值应当 = 原值 × {ctrl_g.last_eta_scale:.4f}")
        if ctrl_g.gate:
            print(f"[onpolicy] **门控开**：K={ctrl_g.k_min} p_high={ctrl_g.p_high:.4f} | "
                  f"{ctrl_g.last_gate} | t_open={ctrl_g.t_open}"
                  f"（N_j 从 0 起 ⇒ 正常情况这里是 None = 门还没开）")
        print(f"[onpolicy] 逐局目标={pick}")
        for g in sorted(pick):
            gcls = pick[g]
            if gcls is None:
                print(f"[onpolicy]   game {g}: 无目标（该局**不加任何偏置** ⇒ 天然对照）")
                continue
            # ⚠️ 一律从 **`lb["table"]` 的那一行**读（不是从 `entries[j]["bias"]` 读）：
            #    开了 η 退火之后**表里那一行**才是真正加到 logits 上的东西（= η_table 的向量 × 比值）
            row = np.asarray(lb["table"][int(g)], dtype=np.float64)
            if gcls == GOAL_CTRL_TOKEN:
                e = ctrl_g.ctrl_entry
                k5 = {"目标(—)": 0.0, "父类(—)": 0.0,
                      **{f"{nm}({c})": float(row[ctrl_g.macro.index(int(c))])
                         for nm, c in GOAL_KEY_CLASSES}}
                print(f"[onpolicy]   game {g}: **{GOAL_CTRL_TOKEN}（伪目标）** η={e['eta']:g}"
                      f"×{ctrl_g.last_eta_scale:.4f} ‖v‖={e['norm']:.4f} ⇒ "
                      f"表里这一行**实际加上的 logits**："
                      + " ".join(f"{k}={v:+.4f}" for k, v in k5.items())
                      + f" | 表的 max={float(row.max()):+.3f} min={float(row.min()):+.3f}")
                continue
            e = ctrl_g.entries[int(gcls)]
            k5 = {"目标(%d)" % int(gcls): float(row[int(e["slot"])]),
                  "父类(%s)" % (e.get("parent") if e.get("parent") is not None else "—"):
                      (float(row[int(e["parent_slot"])]) if e.get("parent_slot") is not None
                       else 0.0),
                  **{f"{nm}({c})": float(row[ctrl_g.macro.index(int(c))])
                     for nm, c in GOAL_KEY_CLASSES}}
            print(f"[onpolicy]   game {g}: 目标 {gcls}:{e['name']} η={e['eta']:g}"
                  f"×{ctrl_g.last_eta_scale:.4f}={e['eta'] * ctrl_g.last_eta_scale:.4g} "
                  f"‖v‖={e['norm']:.4f} ⇒ 表里这一行**实际加上的 logits**："
                  + " ".join(f"{k}={v:+.4f}" for k, v in k5.items())
                  + f" | 表的 max={float(row.max()):+.3f} min={float(row.min()):+.3f}")
    elif args.mode == "subset":
        pool = [int(x) for x in str(args.pool).replace(";", ",").split(",") if x.strip()]
        ctrl_s = SubsetBiasController(len(macro), p=float(args.p), k=int(args.k),
                                      b=float(args.b), pool=pool, seed=int(args.seed_subset),
                                      seat=int(args.seat))
        lb, pick, p_eff = ctrl_s.draw(0, 1, list(range(int(args.games))))
        print(f"[onpolicy] **变体 C：子集偏置** p={ctrl_s.p} (p_eff={p_eff}) k={ctrl_s.k} "
              f"b={ctrl_s.b} seat={ctrl_s.seat} pool={pool}；逐局子集={pick}")
    else:
        ctrl = LogitBonusController(len(macro), lam=float(args.lam), eps=float(args.eps),
                                    scope=str(args.scope), init_counts=counts, fname=str(args.f),
                                    one_sided=bool(int(args.one_sided)))
        lb = ctrl.freeze()
        print(f"[onpolicy] λ={ctrl.lam} f={ctrl.fname} one_sided={int(ctrl.one_sided)} ε={ctrl.eps} "
              f"scope={ctrl.scope}；f max={lb['f'].max():+.6f} mean={lb['f'].mean():+.6f}；"
              f"ΣN={int(ctrl.counts.sum())}")

    rows: list[dict] = []
    for g in range(int(args.games)):
        st: dict[str, Any] = {}
        rows.extend(C.collect_game_policy(pol, int(args.seed) + g, max_rounds=int(args.max_rounds),
                                          game_id=g, stats_out=st, logit_bonus=lb))
    n = len(rows)
    av = np.stack([np.asarray(r["avail_mask"], dtype=bool) for r in rows])
    print(f"[onpolicy] 采集完成：{n} 个决策（{args.games} 局）；"
          f"avail 平均宽度 {av.sum(axis=1).mean():.2f}")

    print("=" * 78)
    if args.mode == "goal":
        print("a. `goal_bias_rows` 的确定性：整块（update 侧的调用）vs 逐行（rollout 侧的调用）")
        whole = C.goal_bias_rows(lb["table"], [int(r["game_id"]) for r in rows],
                                 [int(r["seat"]) for r in rows],
                                 game_id0=int(lb["game_id0"]), seat=int(lb["seat"]))
        per_row = np.stack([C.goal_bias_rows(lb["table"], [int(r["game_id"])],
                                            [int(r["seat"])],
                                            game_id0=int(lb["game_id0"]),
                                            seat=int(lb["seat"]))[0] for r in rows])
    elif args.mode == "subset":
        print("a. `subset_bias_rows` 的确定性：整块（update 侧的调用）vs 逐行（rollout 侧的调用）")
        whole = C.subset_bias_rows(lb["table"], [int(r["game_id"]) for r in rows],
                                   [int(r["seat"]) for r in rows],
                                   game_id0=int(lb["game_id0"]), seat=int(lb["seat"]))
        per_row = np.stack([C.subset_bias_rows(lb["table"], [int(r["game_id"])],
                                              [int(r["seat"])],
                                              game_id0=int(lb["game_id0"]),
                                              seat=int(lb["seat"]))[0] for r in rows])
    else:
        print("a. `logit_bias_rows` 的确定性：整块 mask vs 逐行 mask 切片")
        whole = C.logit_bias_rows(lb["f"], av, lb["lam"], lb["scope"],
                                  one_sided=bool(lb.get("one_sided", False)))
        per_row = np.stack([C.logit_bias_rows(lb["f"], av[i:i + 1], lb["lam"], lb["scope"],
                                              one_sided=bool(lb.get("one_sided", False)))[0]
                            for i in range(n)])
    same = bool(np.array_equal(whole, per_row))
    print(f"   {'✓' if same else '✗'} 逐位相同 = {same}")
    ok = same
    print(f"   偏置读数（logit 单位）：整块 max={whole.max():+.3f} min={whole.min():+.3f} "
          f"|mean|={np.abs(whole).mean():.3f}；**只看可用项** "
          f"max={np.nanmax(np.where(av, whole, np.nan)):+.3f} "
          f"min={np.nanmin(np.where(av, whole, np.nan)):+.3f}")
    frac = float((np.where(av, np.abs(whole), 0.0) > 1.0).any(axis=1).mean())
    print(f"   有任一可用项偏置 >1 logit 的行占比 = {100.0 * frac:.2f}%")

    print("=" * 78)
    print("b. **逐行 batch=1 + 同一份逐局偏置** 重算 logp vs `logp_old`（必须逐位相同）")
    rec = [_logp_one(pol, r["board"], r["stats"], np.asarray(r["avail_mask"], bool),
                     int(r["macro_id"]), whole[i]) for i, r in enumerate(rows)]
    old = np.array([float(r["logp_old"]) for r in rows], dtype=np.float64)
    d = np.abs(np.array(rec) - old)
    print(f"   max|Δlogp| = {d.max():.3e}（{n} 个决策；0 = 逐位相同）")
    ok_b = bool(d.max() == 0.0)
    print(f"   {'✓' if ok_b else '✗'} 逐位相同 = {ok_b}"
          f"{'' if ok_b else '（≠0 ⇒ 偏置没被两边一致地施加）'}")
    ok = ok and ok_b

    if args.mode == "goal":
        # ── (e) **座位对称性**（E11b 的核心前提：`--seat -1` ⇒ 两座位目标相同）─────────────
        print("=" * 78)
        print("e. **座位对称性**：`--seat -1` ⇒ 同一局两个座位的偏置向量必须**逐位相同**且都非零")
        _seats = np.array([int(r["seat"]) for r in rows])
        _gids = np.array([int(r["game_id"]) for r in rows])
        _d = np.abs(np.array(rec) - old)
        n_pair, n_bad_pair, n_biased_g = 0, 0, 0
        for _g in np.unique(_gids):
            _m = _gids == _g
            _v0 = whole[_m & (_seats == 0)]
            _v1 = whole[_m & (_seats == 1)]
            if int(lb.get("seat", -1)) < 0:
                if np.abs(_v0).max() > 0:
                    n_biased_g += 1
                if _v0.size == 0 or _v1.size == 0:
                    continue
                n_pair += 1
                if not (np.array_equal(_v0, _v1) and float(np.abs(_v0).max()) > 0.0):
                    n_bad_pair += 1
        print(f"   本批 {int(args.games)} 局里被偏置的局 = {n_biased_g}；"
              f"可比较的两座位局 = {n_pair}；**两座位向量不同/为零的局 = {n_bad_pair}**")
        for _s in (0, 1):
            _m = np.flatnonzero(_seats == _s)
            if _m.size:
                print(f"   seat {_s}: {_m.size} 个决策，max|Δlogp|（同一份逐局偏置重算 vs logp_old）"
                      f" = {_d[_m].max():.3e}")
        ok_e = (n_bad_pair == 0) if int(lb.get("seat", -1)) < 0 else True
        if int(lb.get("seat", -1)) < 0:
            print(f"   {'✓' if ok_e else '✗'} 两座位目标相同 = {ok_e}"
                  f"（一局只抽一次目标 ⇒ 不是'各抽一个'）")
        else:
            print(f"   （seat={lb.get('seat')} ⇒ 只给该座位加；另一座位的行偏置恒为 0："
                  f"seat0 max|bias|={np.abs(whole[_seats == 0]).max():.3f} "
                  f"seat1 max|bias|={np.abs(whole[_seats == 1]).max():.3f}）")
        ok = ok and ok_e

    print("=" * 78)
    print("c. **去掉偏置**重算（证明偏置真的被用上，不是被悄悄丢掉）")
    rec0 = [_logp_one(pol, r["board"], r["stats"], np.asarray(r["avail_mask"], bool),
                      int(r["macro_id"]), None) for r in rows]
    d0 = np.abs(np.array(rec0) - old)
    print(f"   max|Δlogp| = {d0.max():.3e}；mean = {d0.mean():.3e}；"
          f"Δlogp 的 p99 = {np.percentile(d0, 99):.3e}")
    print(f"   （非零 ⇒ `logp_old` 里确实含有偏置 ⇒ update 侧必须补同一份）")
    # 🔴 **断言化**（审计 R3 / Y11）：这一段以前只 print，λ 小到 float32 没变化（或偏置被静默
    #    丢掉）时脚本仍然 ✅。现在计入 `ok`：去掉偏置后 Δ 必须**真的非零**。
    ok_c = bool(np.isfinite(d0).all() and d0.max() > 0.0)
    print(f"   {'✓' if ok_c else '✗'} **计入判定**：`d0.max() > 0` = {ok_c}"
          f"（阈值 0：只要偏置**有任何**影响就必须有差异；实测 {d0.max():.3e}）")
    ok = ok and ok_c
    n_bias_rows = int((d0 > 1e-6).sum())
    print(f"`d0 > 1e-6` 的行 = {n_bias_rows}/{n} ⇒ "
          f"{'偏置在多数行上都被用上' if n_bias_rows > n // 2 else '⚠️ 偏置只影响少数行'}")
    ok = ok and n_bias_rows > 0

    print("=" * 78)
    print("d. batch=N 重算（update 的真实形状）+ 同一份 f：Δ 应 ≈ 1 ulp（**改动前就有**）")
    dn = None
    with torch.no_grad():
        for dev in ("cpu",):
            b_all = torch.from_numpy(np.stack([np.asarray(r["board"], np.float32) for r in rows]))
            s_all = torch.from_numpy(np.stack([np.asarray(r["stats"], np.float32) for r in rows]))
            lg = pol({"board": b_all, "stats": s_all}) + torch.from_numpy(whole)
            lp = masked_log_softmax(lg, torch.from_numpy(av))
            mid = torch.tensor([int(r["macro_id"]) for r in rows])
            taken = lp.gather(1, mid.view(-1, 1)).squeeze(1).double().numpy()
            dn = np.abs(taken - old)
            print(f"   device={dev}：max|Δlogp| = {dn.max():.3e}（ref: 本次 1-iter 冒烟的 "
                  f"ratio_dev_max_epoch0 ≈ 7.15e-07 ⇒ 同量级）")
    # 🔴 **断言化**（审计 R3 / Y11）：d 段是**唯一**能抓"rollout(batch=1) vs update(batch=N) 漂移"
    #    的那一条（b 段同形状 ⇒ 必然通过），以前只 print ⇒ 退出码实际只由 a/b/e 决定。
    ok_d = bool(dn is not None and np.isfinite(dn).all() and dn.max() < 1e-5)
    print(f"   {'✓' if ok_d else '✗'} **计入判定**：`batch=N` 的 max|Δlogp| < 1e-5 = {ok_d}"
          f"（实测 {0.0 if dn is None else dn.max():.3e}；"
          f"训练循环里同一条闸门是 `ratio@epoch0 < 1e-5`）")
    ok = ok and ok_d
    print("=" * 78)
    print(f"结论：{'✅ on-policy 一致（a/b 逐位；c 证明偏置生效；d 只有既有的 1-ulp）' if ok else '❌ 见上'}")
    return 0 if ok else 1


def cmd_replay_l0(args: argparse.Namespace) -> int:
    """**λ=0 逐位不变（不需要训练）**：用当前代码重放一局，与"改前代码"落的 buffer 逐字段比。

    为什么这样也能证明：`--logit-bonus-lambda 0` ⇒ `main()` **不建控制器**、`logit_bonus=None`
    一路传下去 ⇒ rollout 里那三个 `if` 全不执行。只要重放出来的 11 列与改前**逐位相同**，
    就说明默认路径没被动过（`--logit-bonus-f` 也不会被读到，因为 f 只在 λ>0 时才算）。
    """
    import os as _os
    from my_ai.az_intent.ppo_v3_pos import POS_SOURCE_ENV
    _os.environ.setdefault(POS_SOURCE_ENV, str(args.pos_source))

    ref = C.load_buffer(args.ref)
    rc = ref.tensors()
    gid = int(args.game_id)
    keep = np.asarray(rc["game_id"]) == gid
    n_ref = int(keep.sum())
    if n_ref == 0:
        print(f"✗ 参考 buffer 里没有 game_id={gid}")
        return 2
    print(f"[replay-l0] 参考 buffer {args.ref}：game_id={gid} 有 {n_ref} 个决策"
          f"（全表 {len(ref)} 行）；POS_SOURCE={_os.environ[POS_SOURCE_ENV]}")
    pol = _load_policy(args.ckpt)
    st: dict[str, Any] = {}
    rows = C.collect_game_policy(pol, int(args.seed), game_id=gid, stats_out=st,
                                 max_rounds=int(args.max_rounds), logit_bonus=None)
    print(f"[replay-l0] 重采 seed={args.seed}：{len(rows)} 个决策（参考 {n_ref}）")
    if len(rows) != n_ref:
        print(f"✗ 决策数不同：{len(rows)} vs {n_ref}")
        return 1
    ok = True
    for k in ("board", "stats", "player", "seat", "macro_id", "avail_mask", "logp_old",
              "reward", "round", "game_id"):
        if k == "board":
            got = np.stack([np.asarray(r["board"], dtype=np.float32) for r in rows])
        elif k == "stats":
            got = np.stack([np.asarray(r["stats"], dtype=np.float32) for r in rows])
        elif k == "avail_mask":
            got = np.stack([np.asarray(r["avail_mask"], dtype=bool) for r in rows])
        elif k == "logp_old":
            got = np.asarray([np.float32(r["logp_old"]) for r in rows])
        elif k == "reward":          # buffer 的 reward 列 = 结算后的 `r_env`（λ=0 ⇒ 没写 r_aux）
            got = np.asarray([np.float64(r["r_env"]) for r in rows])
        else:
            got = np.asarray([int(r[k]) for r in rows], dtype=np.int64)
        want = np.asarray(rc[k])[keep]
        same = bool(got.shape == want.shape and got.dtype == want.dtype
                    and np.array_equal(got, want))
        print(f"   {'✓' if same else '✗'} {k:<12} shape={got.shape} dtype={got.dtype} "
              f"逐位{'相同' if same else '不同'}")
        if not same:
            ok = False
            if got.shape == want.shape and got.dtype.kind in "fiu":
                d = np.abs(got.astype(np.float64) - want.astype(np.float64))
                print(f"      max|Δ|={d.max():.3e}  n_diff={int((d != 0).sum())}")
    hist = np.asarray(st["class_hist"], dtype=np.int64)
    want_hist = np.bincount(np.asarray(rc["macro_id"])[keep].astype(np.int64), minlength=24)
    h_same = bool(np.array_equal(hist, want_hist))
    print(f"   {'✓' if h_same else '✗'} class_hist（本局统计）与参考 buffer 的 macro_id 计数"
          f"{'相同' if h_same else '不同'}")
    ok = ok and h_same
    print("=" * 78)
    print(f"结论：{'✅ λ=0 路径逐位不变（row 级全同）' if ok else '❌ 有不一致（见上）'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="变体 B（logit 偏置）自检")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("replay-l0", help="λ=0 逐位不变（重放一局 vs 改前 buffer；不训练）")
    p0.add_argument("--ref", required=True, help="改前代码采的 buffer（`--save-buffer` 产物）")
    p0.add_argument("--ckpt", default="training_history/ppo_v3_e6a_scratch_noexplore/iter0080.pt")
    p0.add_argument("--game-id", type=int, default=0)
    p0.add_argument("--seed", type=int, default=0)
    p0.add_argument("--pos-source", default="s1hp")
    p0.add_argument("--max-rounds", type=int, default=C.DEFAULT_MAX_ROUNDS)
    p0.set_defaults(func=cmd_replay_l0)

    p1 = sub.add_parser("cmp-run", help="λ=0 逐位不变（buffer/ckpt/jsonl）")
    p1.add_argument("--a", required=True, help="改前的 out-dir（含 buf.pt/iter0001.pt/train.jsonl）")
    p1.add_argument("--b", required=True, help="改后的 out-dir")
    p1.add_argument("--allow-new-keys", default="",
                    help="B 侧**允许**新增的 jsonl 键（逗号分隔，**显式白名单**）。"
                         "不给 ⇒ 任何新增键都 FAIL（审计 R3：旧版只打印不判定）")
    p1.set_defaults(func=cmd_cmp_run)

    p3 = sub.add_parser("gates", help="**反向验证 cmp-run 的两道空转闸门**（造合成 out-dir，秒级）")
    p3.set_defaults(func=cmd_gates)

    p4 = sub.add_parser("sig-guard", help="**变体 B 的偏置签名守卫**（正例 + 6 条反向验证）")
    p4.set_defaults(func=cmd_sig_guard)

    p2 = sub.add_parser("onpolicy", help="λ>0 的 on-policy 一致性")
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--counts-from", default="", help="train.jsonl（N 的初值）")
    p2.add_argument("--lam", type=float, default=0.5)
    p2.add_argument("--eps", type=float, default=0.2,
                    help="变体 B 的 ε（`1/(N+ε)`）；**A1 退火的 `w_j = 1/(N_j+ε)` 也用这一个**"
                         "（与 `--explore-eps` / `--goal-bias-*` 同口径）")
    p2.add_argument("--f", default="share", choices=("share", "inv_cum"),
                    help="f 的口径（默认 share = 份额；inv_cum = 旧口径 1/(N+ε)）")
    p2.add_argument("--one-sided", type=int, default=0, choices=(0, 1),
                    help="1 = 只抬不压（中心化后 max(0,·)）")
    p2.add_argument("--mode", default="f", choices=("f", "subset", "goal"),
                    help="f = 变体 B（f 偏置）；subset = 变体 C（逐局子集 +b）；"
                         "**goal = A1（逐局一个目标，加 η·v/‖v‖）**")
    p2.add_argument("--table", default="code/test_match/goal_bias_table_a1.json",
                    help="A1：B 矩阵表 JSON（默认用手工 A1 表）")
    p2.add_argument("--p", type=float, default=0.25, help="变体 C：每局限置概率；A1：每局设目标概率")
    p2.add_argument("--k", type=int, default=2, help="变体 C：子集大小")
    p2.add_argument("--b", type=float, default=2.5, help="变体 C：固定偏置幅度（logits）")
    p2.add_argument("--pool", default="1,5,9,17,18,19,20,21,22",
                    help="变体 C：候选池；A1：目标池（默认沿用 C 的，用时显式给 `5,9,8,CTRL` —— "
                         "`CTRL` 是伪目标：只有 HOLD/DOWN/闪电、**无目标项/父类项**）")
    p2.add_argument("--ctrl-eta", type=float, default=10.8,
                    help="A1：**CTRL 伪目标**的 η（默认 10.8；与 `--goal-bias-ctrl-eta` 同口径）")
    p2.add_argument("--seat", type=int, default=-1, choices=(-1, 0, 1),
                    help="变体 C / A1：-1=两座位都加；0/1=只给该座位")
    p2.add_argument("--c0", type=float, default=0.0,
                    help="**A1 的 p 退火**（默认 0 = 关）：>0 ⇒ **忽略 `--p`**，"
                         "`p_eff = Σw/(Σw+C(t))`、`C(t)=C0·grow^(t/(T-1))`")
    p2.add_argument("--c-grow", type=float, default=8.0, help="A1 的 C 增长倍数（默认 8）")
    p2.add_argument("--eta-end", type=float, default=1.0,
                    help="**A1 的 η 时间排程**（默认 1.0 = 关）：末 iter 保留比例 r")
    p2.add_argument("--avail-weight", type=float, default=0.0,
                    help="A1：`w_j ← w_j·(可用率^γ)` 的 γ（默认 0 = 关）")
    p2.add_argument("--min-count", type=int, default=0,
                    help="**A1 的覆盖驱动门控** K（默认 0 = 关；>0 需要 `--c0 > 0`）。"
                         "这里 N_j 从 0 起 ⇒ 门控**一定是关着的** ⇒ p 冻结在 p_high"
                         "（正好用来验『开门控时 on-policy 仍然一致』）")
    p2.add_argument("--gate-fallback-frac", type=float, default=0.75,
                    help="门控的安全阀：`round(frac·(T−1))` 时强制放行（0 = 不要）")
    p2.add_argument("--iters-anneal", type=int, default=40,
                    help="A1 退火的总 iter 数 T（默认 40，与 E11/E13 一致）")
    p2.add_argument("--iter-t", type=int, default=0,
                    help="A1 退火里『当前』是第几个 iter t（默认 0 ⇒ C=C0、η 乘子=1）")
    p2.add_argument("--seed-subset", type=int, default=0, help="变体 C：抽子集的 RNG 基准 seed")
    p2.add_argument("--scope", default="available", choices=("all", "available"))
    p2.add_argument("--games", type=int, default=2)
    p2.add_argument("--seed", type=int, default=777_000)
    p2.add_argument("--max-rounds", type=int, default=C.DEFAULT_MAX_ROUNDS)
    p2.set_defaults(func=cmd_onpolicy)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
