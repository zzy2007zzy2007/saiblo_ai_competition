"""**纯 import + 纯算术**：确认三个"看起来在测、实际没测"的洞。

 ① 变体 B 的 `freeze()` 里根本没有 `sig` 键 ⇒ update 侧"签名守卫"是 `()` vs `()`，永不 raise；
 ② `code/_goal_anneal_selftest.py:841` 的 `old_eq` 在 `be is not None` 时恒为 True（优先级）；
 ③ `code/test_match/_e21_smoke_diff.py:34` 的 `a[k] != b[k]` 对 NaN 的行为（两侧都 NaN ⇒ 误报"不同"）。

配套文档：`docs/ppo_pipeline_audit_20261123.md` 的 R3 / Y12 / Y13。
用法（仓库根目录）::

    $P code/_audit_ppo/probe_selftest_holes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_train import LogitBonusController   # noqa: E402

ctrl = LogitBonusController(24, lam=5.0, eps=0.2, scope="available", fname="share")
frozen = ctrl.freeze()
print("① freeze() 的键 =", sorted(frozen))
print("   'sig' in freeze() =", "sig" in frozen,
      "⇒ train.py:2947 得到 ()，ppo_v3.py:812 得到 () ⇒ 永不 raise")
print("   唯一真正生效的守卫是 `logit_bonus_active`（开/关），λ/scope/one_sided 变了抓不住")

b0, be, T = 0.02, 0.0, 40


def _bad(*_a, **_k):
    """故意返回恒不相等的两个对象，模拟"老路径与新路径其实不同"。"""
    return object()


old_eq = all(_bad(1) == _bad(2) if be is None else True for t in range(T))
print(f"② 把两个 operand 换成恒不相等的对象、be={be} ⇒ `old_eq` = {old_eq}"
      "（⇒ _goal_anneal_selftest.py:841 在 be 非 None 时不可能失败）")

a = {"x": float("nan"), "y": 1.0}
b = {"x": float("nan"), "y": 1.0}
diff = [k for k in a if a[k] != b[k]]
print("③ 两侧都是 NaN 时被计入 diff 的键 =", diff,
      " ⇒ _e21_smoke_diff.py 没有 NaN==NaN 判等（selftest_logit_bonus._eq_num 已经修过这个坑）")
