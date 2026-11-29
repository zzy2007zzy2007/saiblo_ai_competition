# unified_single 消融：单类约束能不能解释 pin 强（2026-11-04）

## 一句话

pin 的动作组是"单类"（3 个头钉同一类、只选位置），unified 是"多类混合"（3 个独立类采样）。
把 unified 的类采样从"3 个独立 → 1 个共用"后：**单类约束让 unified 显著变强（vs unified 87.5%），
也向 pin 逼近一大截（vs pin 从 0-16 → 3-13），但还没追上 pin** ⇒ "动作组单类"只能解释 pin 强的**一部分**。

## 1. 实现（`AZAI_CAND_MODE=unified_single`，默认关、零影响）

`code/my_ai/az_intent/unified_cand.py` 的 `UnifiedCandidateGen._pick_group`：

- `unified`（现役）：3 个头各自选类——头 0 = UCB argmax，头 1..2 = `softmax(UCB/τ)` 采样（允许重复）。
- `unified_single`：**只采 1 个类**（UCB argmax），`picked = [c] * 3` 把 3 个头全钉这个类
  （≈ pin 的 `pinned=[_ccls]*3`）。
- 位置游标照常给这个类选位置（合法位置可能填不满 3 个 ⇒ 自然出 1-2 op 的束，HOLD 兜底）；
  阶段 2 flat rollout 一字不动；其余参数（k/beta/ucb_c/pool/tau/steps/decode）与 unified 逐字一致。

单测：`unified → picked=(0,23,16)`（3 类混合），`unified_single → picked=(0,0,0)`（单类）。
smoke：unified_single 候选 `长度分布={2:48}`（全部 2-op 单类束、同类多op=48），对比 unified 的
`{2:15, 0:1, 1:3}`（混合类+HOLD）。

## 2. 结果（两组各 16 局，seeds 100-107 × 2，8 并行）

### 2.1 unified_single vs 原版 unified

| 读数 | 值 |
|---|---|
| 胜率 | **14W-2L（87.5%）**，Wilson 95% [0.64, 0.97] |
| 血差 Δhp | **+9.9**，t95 [+4.1, +15.8]（se 2.5，显著） |
| 闪电 | A 64 vs B 46 |
| 建塔 / 降级 | A 804/833 vs B 901/970 |

⇒ **单类约束让 unified 显著变强**（+9.9 hp，87.5% 胜）。

### 2.2 unified_single vs pin

| 读数 | 值 |
|---|---|
| 胜率 | **3W-13L（18.75%）**，Wilson 95% [0.07, 0.43] |
| 血差 Δhp | **-11.6**，t95 [-16.1, -7.1]（se 1.9，显著负） |
| 闪电 | A 55 vs B 150 |
| 建塔 / 降级 | A 1017/1011 vs B 1422/1301 |

⇒ **仍输 pin，但比 unified 强一大截**：unified vs pin 是 0-16 / Δhp ≈ -18~-21（见
`docs/pin_inject_and_force_salvage_20261103.md`），unified_single 收到 3-13 / -11.6。

## 3. 结论

1. **单类约束是 unified 的一个明确增益**：vs unified 87.5%、Δhp +9.9（显著）——"混类"确实在害 unified
   （3 个独立类采样会构造出评估器评不准的混合束，如 `[build,lightning]`）。
2. **但"单类"不足以解释 pin 的全部优势**：unified_single 仍 3-13 输 pin、Δhp -11.6，
   且行为上仍比 pin 保守得多（闪电 55 vs 150、建塔 1017 vs 1422）。
3. **推论**：pin 强 = "单类"×"别的东西"。"单类"是必要非充分。剩下那部分大概率就是前一个
   诊断的结论——**评估器**（pin 的类仲裁/flat 评估选对了类，unified 的 bandit+flat 在
   类选择和候选排序上仍不如 pin）。下一步方向：把 unified_single 的"单类"再叠上一个更准的
   类选择/评估，而不是回到混类。

## 4. 单类 + Q 网先验的叠加/分解（2026-11-05，terminal Q 网）

在单类基础上叠 Q 网机制，看能不能 1+1>1。B = 纯 unified_single。

| 臂（A） | 组成 | vs B 胜率 | 血差 Δhp（t95） |
|---|---|---|---|
| combo | 单类 + 类先验 + s2混合(0.3) | 9W-7L（56.3%） | +2.8（n.s.） |
| prior | 单类 + 类先验 | 9W-7L（56.3%） | +3.3（[-2.9, +9.5]，n.s.） |
| s2mix | 单类 + s2混合(0.3) | 10W-6L（62.5%） | +4.9（[+0.1, +9.6]，勉强显著） |

结论：
- **类先验在单类上冗余/冲突**：单类 bandit 的 argmax 已经把"选类"这件事做简单了，类先验不再加分
  （+3.3 n.s.）；而且 combo 里它和 s2 混合叠一起（+2.8）反而比 s2mix 单独（+4.9）更差 ⇒ 有轻微冲突。
- **s2 混合还有一点用**：评估层的 Q 网混合在单类上仍有弱加成（+4.9，勉强显著），说明"单类"解决了
  "选类"，但"评估/排序"这层还没干透，s2 混合仍有一丝增量。
- **整体**：单类 ≈ 把"类先验"的活干了；剩下那点可榨的是评估层的 s2 混合，但幅度很小（远小于单类
  本身 vs unified 的 +9.9）。要逼近 pin，杠杆仍在前一节结论说的**评估器**，而不是继续叠 Q 网先验。
