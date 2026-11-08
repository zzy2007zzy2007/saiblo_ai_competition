# per-decision 稀疏 UCB 树：实现 + 冒烟 + A/B（2026-11-08）

> 方案：`docs/plan_sparse_ucb_perdecision_20261107.md`（commit c074bcf + 74687c8；§1 明确"跨树不可比是误诊"，
> 附录 A 是误诊复盘）。承接 `docs/sparse_ucb_impl_20261107.md`（per-candidate 本体）与
> `docs/sparse_ucb_ladder_ab_20261107.md`（阶梯 A/B）。
> 代码：`code/my_ai/az_intent/sparse_ucb.py`（`SparseUcbTree(candidates=...)`）+
> `flat_rollout_greedy.py`（`AZAI_SPARSE_UCB_PERDECISION` 分支、`_sparse_ucb_perdecision`）。
> 脚本：`smoke_sparse_ucb_perdecision.py`（A/B/C/D 四段冒烟）、`bench_sparse_ucb_perdecision_cost.py`（成本分解）、
> `_sparse_ucb_perdecision_ab.sh`（16 局 A/B）。

## §0 TL;DR

| 项 | 结果 |
|---|---|
| **关开关 = 逐位一致** | ✅ 7 个(局面×候选) 的 root value / 叶子值序列 / `n_nodes`/`n_advances`/`n_illegal` 与改动前逐字拷贝**逐位相同**；搜索级 `last_perdec=None`、`last_sparse` 仍每候选一条 |
| **开开关跑通** | ✅ `n_illegal=0`、两次跑逐位可复现、**`Σcand_n == 候选数×64`**（总迭代不省） |
| **候选访问分布是不是动态的** | ✅ **是**：16 候选时 min 12 / 中位 18 / **max 705**（= 均匀 64 的 **11.0×**），`corr(n,Q)=+0.68`；4 候选时 2.3×、`corr=+0.91`。现役 per-candidate 恒 **1.0×** |
| **"更快 0.59×"是缓存还是欠探索** | **不是欠探索**（叶子平均 tail 长度比 **1.01×**，深度没变浅）；是"**不同叶子更少**"（`n_nodes` 0.76× / `n_leaf_evals` 0.76× / `n_advances` 0.75×）⇒ 同 3072 迭代下**有效不同样本少约 24%**，所以"同算力"成立、"同信息量"不成立（§4） |
| **A/B（16 局）** | 见 §5（跑完填） |

---

## §1 实现

### 1.1 一棵树、根 = 决策点

```
根（决策点，_Node.cand_root=True）── 动作池 = 48 个候选下标，先验均匀（v1）
  ├─ 候选 0（bundle）→ 施加后的局面 → 稀疏 PUCT 子层（ply 0/1/2…）
  ├─ 候选 1（bundle）→ …
  └─ …
总迭代 = 候选数 × 每候选迭代数 = 48×64 = 3072（与现役**同成本**，不省）
```

* 根的 `_Edge.op` = 该候选的**整个 bundle**（多 op）；`_expand` 新增"候选支"：
  clone → `apply_operation_list(root_player, bundle)` →（我方是 P1 则 `advance_round()`）→
  子节点 `_Node(state, ply=0, rounds_done=0, mover=0)`
  —— **与 per-candidate 形态的树根完全同构**，所以后续**一行都没改**地复用现役稀疏 PUCT
  （稀疏回合 {1,4,8}、双方单动作 PUCT、对手 negamax、V 网叶子、叶子缓存）。
* 选择 = 根上各候选边的 `Q = W/N`（`search()` 把 `scores[i]` 填成这个；后续的 `argmax`/
  `AZAI_QNET_S2_MIX` 混分逻辑**完全不变**，所以两形态在 stage-2 上仍然可比）。
* 迭代预算：`n_cand × n_rollouts`（部署 = 48×64 = 3072）。

### 1.2 开关

| env | 默认 | 说明 |
|---|---|---|
| `AZAI_SPARSE_UCB_PERDECISION` | `0` | `1` = per-decision（一棵树跨候选）；`0` = 现役 per-candidate（**逐位不变**） |

dump 复用现有格式：per-decision 时一行里的 `cands[]` **就是根的 48 个候选**
（`bundle` / `score`=Q / `n_visits`=N / `chosen`），树本体只存一份（挂在中选候选上）。
建议配 `AZAI_SPARSE_UCB_DUMP_CANDS=all` + `AZAI_SPARSE_UCB_DUMP_TREES=0`（只留候选清单，体积小）。

---

## §2 正确性冒烟（`code/test_match/smoke_sparse_ucb_perdecision.py`）

### 2.1 关开关 = 与改动前**逐位一致**

对照物 = `code/test_match/_sparse_ucb_preperdec.py`（`git show HEAD` 逐字拷贝）：

```
seed100_r120_p0 build      value=-0.145319 叶子27 ⇒ ✅
seed100_r120_p0 hold       value=-0.176000 叶子27 ⇒ ✅
seed100_r120_p1 downgrade  value=+0.080841 叶子32 ⇒ ✅
seed100_r120_p1 hold       value=+0.151814 叶子26 ⇒ ✅
seed102_r180_p0 build      value=+0.404310 叶子32 ⇒ ✅
seed102_r180_p0 downgrade  value=+0.384737 叶子31 ⇒ ✅
seed102_r180_p0 hold       value=+0.387300 叶子32 ⇒ ✅
[search] 候选 16，last_sparse 条数 16，last_perdec=None ⇒ ✅
[A] ✅ 关开关零影响（7 个(局面×候选) + 1 个搜索级）
```

### 2.2 开开关：跑通 / 可复现 / 总迭代不省

```
seed100_r120_p0: 候选 16 迭代 1024 Σcand_n=1024 非法op=0 可复现=True 有限=True | 决策 2027 ms ⇒ ✅
seed100_r120_p1: 候选  4 迭代  256 Σcand_n=256  非法op=0 可复现=True 有限=True | 决策  858 ms ⇒ ✅
[B] ✅ 跑通、可复现、总迭代不省（2 个决策点）
```

---

## §3 离线判据：候选访问分布**是动态的**

| 局面 | 候选 | 总迭代 | 均匀应是 | min / 中位 / max | max÷均匀 | `corr(n, Q)` | argmax(Q) | argmax(访问) |
|---|---|---|---|---|---|---|---|---|
| seed100_r120_p0 | 16 | 1024 | 64 | 12 / 18 / **705** | **11.02×** | **+0.68** | 候选 1（选中 1） | 候选 1 |
| seed100_r120_p1 | 4 | 256 | 64 | 26 / 41 / 148 | 2.31× | +0.91 | 候选 1（选中 1） | 候选 1 |

⇒ **赢家拿 2~11 倍迭代、冷门被压到均匀的 1/5~1/3**，且**访问数与 Q 正相关**（PUCT 的"利用"在起作用）。
现役 per-candidate 的这个比值恒为 **1.0×**（每候选恰好 64 次）。

同局面同候选 vs per-candidate（仅换树的形态）：

```
per-decision 选中 ((11,6,11),) score -0.0821 | per-candidate 选中 ((11,6,11),) score -0.0803
  ⇒ 同选；分数排序 spearman ρ=0.788
决策墙钟：per-decision 1890 ms | per-candidate 200.5 ms/候选 (共 3208 ms)
```

---

## §4 "更快 0.59×"是**缓存/集中**还是**欠探索**？（`bench_sparse_ucb_perdecision_cost.py`）

同局面、同总迭代，两形态的三个计数：

| 局面 | 形态 | 候选 | 迭代 | `n_advances` | `n_leaf_evals` | `n_nodes` | adv/leaf | leaf/it | ms |
|---|---|---|---|---|---|---|---|---|---|
| r120_p0 | per-candidate | 16 | 1024 | 8094 | 636 | 636 | 12.73 | 0.62 | 4390 |
| r120_p0 | **per-decision** | 16 | 1024 | 4849 | 366 | 366 | **13.25** | 0.36 | 2660 |
| r120_p1 | per-candidate | 4 | 256 | 2723 | 206 | 206 | 13.22 | 0.80 | 1358 |
| r120_p1 | **per-decision** | 4 | 256 | 2176 | 164 | 164 | **13.27** | 0.64 | 1101 |
| r180_p0 | per-candidate | 48 | 3072 | 35974 | 2710 | 2710 | 13.27 | 0.88 | 17458 |
| r180_p0 | **per-decision** | 48 | 3072 | 25324 | 1936 | 1936 | **13.08** | 0.63 | 12976 |
| r180_p1 | per-candidate | 32 | 2048 | 20936 | 1686 | 1686 | 12.42 | 0.82 | 10961 |
| r180_p1 | **per-decision** | 32 | 2048 | 18674 | 1489 | 1489 | **12.54** | 0.73 | 9801 |

逐局面比（per-decision / per-candidate）：

| 局面 | adv | leaf | nodes | **adv/leaf** | wall |
|---|---|---|---|---|---|
| r120_p0 | 0.60 | 0.58 | 0.58 | **1.04** | 0.61 |
| r120_p1 | 0.80 | 0.80 | 0.80 | **1.00** | 0.81 |
| r180_p0 | 0.70 | 0.71 | 0.71 | **0.99** | 0.74 |
| r180_p1 | 0.89 | 0.88 | 0.88 | **1.01** | 0.89 |
| **中位** | **0.75** | **0.76** | **0.76** | **1.01** | **0.78** |

**结论（结论说清楚：不是欠探索，是"不同叶子更少"）**：

1. **叶子深度没变浅**：`n_advances / n_leaf_evals`（每个叶子的平均 tail 长度）**两形态几乎相同
   （比 0.99~1.04，中位 1.01×）** ⇒ 树的"走多深"没变，**不是欠探索**。
2. **三个计数同比例下降（0.75~0.76×）**：`n_nodes == n_leaf_evals`（每个新节点恰好一次 V 网），
   `n_advances` 跟着它们一起降 ⇒ **同 3072 次迭代下，per-decision 只覆盖 ~1936 个不同叶子，
   而 per-candidate 覆盖 2710 个（−29%）**。原因正是"动态分配"：PUCT 把迭代集中到少数候选，
   同一条路径被反复走 ⇒ **命中叶子缓存**、只花记账时间。
3. ⇒ **wall 0.78×（最好局面 0.61×）确实来自缓存/集中，不是欠探索**；但它同时意味着
   **"同迭代 ≠ 同信息量"**：per-decision 用更少的**不同**叶子换了更集中的分配。
   所以**不能把 0.78× 当成纯粹的效率优势**——如果 A/B 输了，"每次迭代的信息更少"是一个竞争解释；
   如果赢了，那是"更少样本也够用"的真实效率收益。这一点在 §5 的结论里必须带着。
4. 顺带：两形态的 `leaf/it` 都 ≤0.88（不是 1.0）⇒ **per-candidate 自己也有大量叶子缓存命中**
   （6 层小树 + 64 次迭代 ⇒ 很多迭代走回同一批叶子），所以"缓存"不是 per-decision 独有的。

---

## §5 16 局 A/B（A = per-decision vs B = per-candidate）

（跑完填：胜率 / 配对 Δhp / 候选访问分布 / 行为。）
