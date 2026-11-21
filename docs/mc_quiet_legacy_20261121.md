# `AZAI_MC_LEGACY=1`：**故意保留的"全 bug 版" mc_quiet**

- 日期：2026-11-21（夜）
- 实现：`bundle_mcts.py` 的 MC 仲裁候选解析处，`AZAI_MC_LEGACY=1` 时走 **2026-10-22 之前的原文路径**
- 默认：**0 = 现役逐位不变**（`_smoke_arm.sh` 已验证）

## 1. 为什么保留一个故意带 bug 的模式（用户点名要求）

| 理由 | 说明 |
|---|---|
| **复现性** | 历史所有读数（BASE 打亚军 12.5%、`always_hold_ab` 的 25% vs 12.5%、`pin_k2_ab` 等）都是在**带 (c) bug 的代码**上测的。不保留这个模式，那些数字**无法复现**，也无法回答"当时为什么是这个数" |
| **实用性** | **若它更强，就该直接用它**（用户原话）—— 这是唯一能验证"旧版是不是更好"的途径 |
| **可对照性** | 只有 **L（全 bug）/ B（现役）/ F（全修）** 三臂才能回答"修 bug 到底是好是坏" |

## 2. 复现的是什么（原文抄自 `184d7b6^`，不是凭记忆重写）

```python
_ccls = (int(_c[0]) if isinstance(_c, (tuple, list)) else int(_c))
if isinstance(_c, (tuple, list)) and _c[0] == 'op':
    self.mc_last_explicit = (int(_c[1]), int(_c[2]), int(_c[3]))
    _ccls = 12
else:
    self.mc_last_explicit = None
```

⇒ 当 `_c = ('op', 12, tid, tgt)`（**显式升级候选**）时 `int('op')` 抛 `ValueError` ⇒
被外层宽 `except` 吞掉 ⇒ 走 fallback ⇒ `mc_last_explicit` **永远为 None** ⇒
**升级动作从落地以来一次都没被执行过**
（历史实测量：30 个真实中局里升级候选 **27 次进菜单、中位排名 2.0、被选中 0 次**）。

现役修复（2026-10-22）：**先判 `'op'` 再取 `int(_c[0])`**，并且 `else` 分支必须给 `_ccls` 赋值
（后者是 `ce9beed` 修的第二个 bug：漏赋值 ⇒ `NameError` 被吞 ⇒ 仲裁整体失效 ⇒ 8 局 51 个 op 全是闪电）。

## 3. 代码位置与可观测性

* `bundle_mcts.py`：`if _os.environ.get("AZAI_MC_LEGACY", "0") in ("1","true","True"): <legacy>` `else: <现役修复路径>`
  （现役路径**整体缩进进 else**，语义逐位不变）；
* 新增 `mcts.legacy_taken` 计数；收尾打 `[legacy] mc_legacy_taken=N`；
* 臂：`code/test_match/az_bridge_ai_legacy.py`（`AZAI_MC_LEGACY=1` + `POSPIN=mc_quiet` 硬断言）；
* `_smoke_arm.sh` 通过：`[arm] L(全bug) MC_LEGACY=1` → `[mech] ✓ {pospin:1, mc_cell:1}` → rc=0。

## 4. 硬自检（**必须做，否则"复现"只是看起来像**）

```
LEGACY=1 下 **UPGRADE% 必须 ≈ 0**
LEGACY=0 下 **UPGRADE% 应 > 0**（K2 实测 4.3% 就是证据）
```
做法：L vs B 那批**先各跑 1 局**（seed 7），从裁判日志数 `UPGRADE_TOWER` 的次数；
**若 L 的升级数 ≠ 0 或 B 的升级数 = 0 ⇒ 复现失败，立刻停并修**（不允许硬着头皮跑 16 局）。

## 5. ⚠️ 使用限制

> **`LEGACY=1` 是故意复现缺陷**，除**对照 / 复现历史**之外**不要用于新实验**。
> 任何在 `LEGACY=1` 下测出来的"更强"结论，都必须先在 `LEGACY=0` 上复测确认，
> 才能判断是"bug 的功劳"还是"两者本来就是噪声差异"。

## 6. 三臂设计（回答"修复版整体 vs 未修复版"）

| 臂 | 配置 | 回答 |
|---|---|---|
| **L（全 bug）** | BASE + `AZAI_MC_LEGACY=1` | 旧版是不是真的更强 |
| **B（现役）** | BASE 原样 | 基准（= 全 bug − (c)）|
| **F（全修）** | BASE + `MENU_EXTRA=build` + `PIN_K=3` + tie-break + skip1-fix | 再多修几处会不会更好 |

⚠️ **为什么做不了"整体版 vs 未修复版"的严格对照**：
(c) 的修复已进代码、且**回滚它需要改代码**（本文件做的正是这件事，所以 L 有了）；
(d) 平局破平、(e) `SKIP1` 白烧**没有开关** ⇒ 需要先补（~30 min）；
⇒ 所以现阶段只能测**逐子项的因果效应**：(b) `PIN_K=3` = **6.2%**（修了更差）、(a) 补建塔候选 = **E-A 待测**。
