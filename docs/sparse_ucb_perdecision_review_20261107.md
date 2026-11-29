# per-decision 稀疏 UCB 树：独立审核（2026-11-07）

> 审核对象：`90d473a`（per-decision 实现）+ 其后 `3338929` / `282c602`（成本分解 / 过早锁定诊断）。
> **补审（同日晚）**：审核期间出现的探索修复（`firstvisit` + `root_c_puct`，已由实现者提交为 `0121c56`），
> 见 §6——我把它也审了、并**重跑了它的 c_puct 扫描复现了那 6 个数**。
> 审核范围：`code/my_ai/az_intent/sparse_ucb.py` 的 `cand_root` 形态、`code/my_ai/az_intent/flat_rollout_greedy.py`
> 的 `_perdec_done` 分支、dump、以及"关开关"口径。**只读审核，未改一行代码。**
> 审核者：独立（非实现者），因此下面按"我看到的现象 + 为什么不对劲"写，不预设结论。

## §0 TL;DR（三句话）

1. **找到 12 个问题**（按严重度见 §2）：3 个 P0（会让 A/B 结论失真 / 让 P0 座位的叶子值不真实）、5 个 P1、4 个 P2。
   另有**补审**：这次探索修复（`0121c56`）本身还有 4 个问题（§6-F1~F4）。
   最要紧的两个是 ①**候选层对 P0/P1 不对称：P0 的每个候选在同一回合多出**一手自己**的动作**（实测：
   `round_index` 不变、塔 1→2、金币 425→395，见附录 A.2）；②**第一轮迭代永远落在候选 0**（实测 3 个 seed
   都是 `cand_n=[1,0,0]`），所以已知的"早期锁死"不只是锁了噪声，而是**确定性地锁 bundle[0]**。
2. **negamax / 总迭代记账 / 关开关：三条都对。回合顺序：对一半**——P1 座位正确（候选子节点 = 下一回合
   起点、结算恰好一次、horizon 与 random 臂一致），**P0 座位错**（候选子节点被当成"回合起点"，
   导致本回合多出一手自己的动作）。
3. **这版能不能信：结构/记账层可信，结论层不可信。** A/B 结果**技术上是有效对照**（两臂都确定、可复现、
   开关逐位干净），但它**不能回答方案唯一要问的问题**（动态分配 vs 均匀分配）——A 臂当前的行为约等于
   "候选 0 若首张叶子 V>0 就锁它 ~400 次"。**必须先修首采 + tie-break（+ 根上 c_puct），A/B 才可信；
   P0 回合 bug 另开一次改动、两臂一起重跑，别混进 v1 的 A/B。**
4. **补审（探索修复 `0121c56`）**：方向对（首采 + 只作用于 `cand_root` 的 `root_c_puct`），我重跑扫描
   复现了它的 6 个数（`c_root=2.0 ⇒ top1 15.1% / min 13 / max 464`，`零样本@it48 = 0`）。
   但有 **4 个问题**（§6）：①smoke 的"动态"判据被放宽到 `max ≥ 1.3×均匀`——**刚好会把"近似均匀"的
   `c_root=8.0`（top1 2.9%、90/64=1.41×）判成 ✅ 动态**；②`_select` 里留了一句"默认 5.0×/探索项 0.36"的
   旧注释与 `2.0` 矛盾；③首采顺序仍是 bundle 下标顺序（残余确定性偏置，P0-2 未清零）；
   ④k=1 只把 argmax 噪声从"1 vs 1223"降到"13 vs 464"（还差 6×，P0-3 缓解未消除）。

---

## §1 审核方法与证据

1. 读方案（`plan_sparse_ucb_perdecision_20261107.md`、附录 A 误诊复盘）、实现文档
   （`sparse_ucb_impl_20261107.md`）、回合规则（`Ant-Game/README.md` §9 结算流程 + §3.3 流程图）、
   引擎实现（`SDK/backend/engine.py`: `apply_operation_list` / `advance_round` / `resolve_turn`）。
2. 逐行读 `git show 90d473a` 的两个文件 diff（确认"关开关"到底改了什么）。
3. **实测**（脚本在 `%TEMP%\revperdec\`，未进仓库；用真引擎 `GameStateFacade` + 真 `SparseUcbTree`）：
   - A.1 首采顺序：3 候选（[HOLD, 塔A, 塔B]）× 3 个 seed，`run(1)` 看 `cand_n`；
   - A.2 候选层时序：`root_player=0/1`，候选 = 单塔 bundle，逐节点打印 `(ply, rounds_done, mover, round_index, 塔数, 金币)`；
   - A.3 非法 op：`apply_operation_list` 到底抛不抛异常 / 会不会把状态标终局；
   - A.4 树形状/记账：1 候选 6 迭代的 `payload()`。
4. 交叉核对 `282c602`/`3338929` 里的诊断数字（`max=402`、`47/48 零样本`、`Q≈+0.417`）与 PUCT 公式，
   确认它们的机制解释是对的（我用公式手算出的交叉点就是 ~400，见 §2 P0-2 的表）。

---

## §2 问题清单（按严重度）

### P0-1 候选层对 P0/P1 不对称：P0 的每个候选在本回合多出一手自己的动作

**位置**：`sparse_ucb.py` `_expand()` 的候选支 `L718-735`，关键是 `L729-730`（只有 P1 才 `advance_round`）
+ `L732` `child = _Node(st, 0, 0, 0)`。

**现象（实测，附录 A.2）**：`root_player=0`、候选 = "建一座塔"、根局面 `round=120 / 塔=0 / 金币=440`：

| 节点 | ply | rounds_done | mover | round_index | 塔数 | 金币 |
|---|---|---|---|---|---|---|
| 候选子节点（打完 bundle） | 0 | 0 | 0 | **120** | 1 | 425 |
| 它的第一个孩子（P0 又落一手后） | 1 | 0 | 1 | **120** | **2** | **395** |

⇒ 在**同一个 `round_index=120`** 里，P0 落了**两**手（候选 bundle + 树里 ply0 的一手），对手才在 ply1 落一手。
`root_player=1` 的同一实验：候选子节点 `round=121`（已结算本回合）、塔 1、金币 435，然后 ply0 才是 P0 的一手
——**P1 时序正确**。

**为什么不对劲**：方案的"回合 = `(r,P0)` → `(r,P1)`"要求树根是**回合起点**（`sparse_ucb_impl_20261107.md` §回合顺序），
而 `search()` 里 `child` 对 P0 是"本回合 P0 已落子、P1 未落子"的**回合中**状态（`flat_rollout_greedy.py:826-834`
只对 `player==1` 调 `advance_round`）。把回合中状态当回合起点 ⇒ 树又在同一回合给 P0 一手。
（引擎不拦：`apply_operation_list` 只查 `can_apply_operation`，不查"这一回合你动过没有"，实测 A.3。）

**影响**：
- **正确性**：P0 座位下，每个候选的叶子 V 都是"我们多拿一手、也多花一份金币"的局面 ⇒ 候选 Q 系统性偏离真值；
  **HOLD 候选更严重**：HOLD 的子树从 ply0 开始就落一手自己的动作 ⇒ HOLD 不再是"空过"，而是"HOLD + 树替我们
  挑的最优一手"，直接被高估（项目里"HOLD vs 乱建"恰恰是最关心的判据之一）。
- **A/B**：per-candidate 的树根与 per-decision 的候选子节点**同构**（都是 `_Node(child,0,0,0)`），所以两臂**同样有**
  这个 bug ⇒ **per-decision vs per-candidate 的 A/B 是公平的**；但**稀疏 vs pin（flat）的阶梯结论被污染**：
  flat 臂对 P0 走的是"候选 → 对手随机一手 → advance"（`_decide_actions` 在 `rollout_random_side=opponent` 下只让
  对手动，实测代码 `L316-317`），**没有**这多出来的一手 ⇒ 稀疏臂在 P0 座位上有系统性优势。
- 这不是 per-decision 新引入的（per-candidate 就有），但 per-decision 把这条假设**显式写进了新分支**，所以这次一并算它头上。

**修法方向（不要混进 v1 的 A/B）**：候选子节点按座位给 `(ply, rounds_done, mover)`：P0 ⇒ `(1, 0, 1)`（P1 先动），
P1 ⇒ `(0, 0, 0)`。这样 P0 的稀疏回合正好落在 `R / R+3 / R+7`，`advance_round` 次数也对得上。**同时**要改
`run()` 的 per-candidate 树根（`L844`），否则两臂又不同构。这是一次"改模型"的改动 ⇒ 两臂一起重跑。

---

### P0-2 第一轮迭代**永远**落在候选 0（确定性索引偏置），已知的"早期锁死"锁的是 bundle[0]

**位置**：`sparse_ucb.py` `_select()` `L668-684`（`sqrt_n = sqrt(node.n)` + `sc > best` 的严格大于 tie-break）
+ `run()` `L839-842`（根先验均匀）。

**现象（实测，附录 A.1）**：3 候选 `[HOLD, 塔A, 塔B]`，`run(1)`，seed = 0 / 12345 / 987654 ⇒ **三个 seed 都是
`cand_n=[1,0,0]`**。原因：`N_root=0` ⇒ `sqrt(0)=0` ⇒ 所有候选分数都恰好 `0.0` ⇒ `>` 使第一个候选胜出。

**为什么不对劲**：`282c602` 的诊断说"前 300 次迭代 47/48 零样本"，现象对、归因还差一层：锁死的**目标不是
"运气好的那个"，而是恒定的 `bundles[0]`**（= 阶段 1 候选列表的第一个，网络类轴顺序）。它首张叶子 V>0 就锁，
V<0 才会去看别人。⇒ 这是**确定性**偏置，不是随机噪声；换 seed 不换结论。

**影响**：
- **A/B 结论**：A 臂的决策 ≈ "候选 0 若 V>0 就选它"。这**不是**"动态分配"，所以 16 局 A/B 即使跑完也只能读成
  "v1 实现 vs per-candidate"，不能读成"动态 vs 均匀"（与 `282c602` §6.5 的结论一致，但原因更硬）。
- **位置合法性**：候选 0 是否恒为同一类/同一 bundle？若是（阶段 1 顺序稳定），A 臂等价于对某个固定类加了偏置。

**状态（补审）**：工作区里的 `firstvisit` 已经消掉了"零样本"（实测 `零@it48 = 0`），但**首采的顺序仍是
`classes` 下标顺序**——偏置从"只锁候选 0"变成"候选 0 优先拿第 1 个样本"，见 §6-F3。

**修法注意**：first-play urgency 只解决"每个候选至少 1 次"，**不解决**"第一轮按什么顺序"。若实现成
"未访问的按 `classes` 下标顺序依次首采"，则前 48 次迭代的**顺序**仍是确定的（bundle 顺序偏置从"只锁 0"
变成"0 优先拿到第 1 个样本"）。建议顺手把 tie-break 随机化，或把"未访问"的 Q 初始化为**父节点 Q**
（parent-Q FPU，Leela/AlphaZero 的常见做法），这样第 1 轮就是"按父值挑"，而不是"按列表下标挑"。

---

### P0-3 最终 `argmax` 在**样本数极不均衡**的 Q 上取 max：max-of-noise 偏置远大于 per-candidate

**位置**：`flat_rollout_greedy.py` `L869-870`（per-decision 用 `cand_q` 填 `scores`）+ `L1011-1014`（`nanargmax`）。

**现象**：per-decision 的候选访问数天然从 6 到 1223（`282c602` 的实测）；而 per-candidate 是**每候选恰好 64**。
最终选择是 `argmax_i Q_i`，`Q_i` 的样本数是 6 vs 1223 ⇒ `SE ≈ σ/√n` 分别 ≈ 0.12σ vs 0.009σ。

**为什么不对劲**：方案附录 A 说"optimizer's curse 任何 max 类搜索都有，per-decision 不例外"——这句对，
但**量级**错了：均匀分配下 48 个候选的噪声尺度一样，max 的偏置是 `σ/√64` 级；动态分配 + argmax 之后，
**最可能赢的是样本最少、噪声最大的那个**（1 张叶子就能顶到 +0.5）。这跟"动态分配是不是更样本高效"是
两个独立问题，但会**直接污染 A/B 的决策质量**。

**影响**：A 臂的选择方差比 B 臂大；修好 FPU 后仍有（FPU 只保证 1 个样本，1 个样本的 Q 依然能赢 argmax）。
**建议**：最终选择不要裸 `argmax(Q)`——至少要求 `n ≥ k`（如 k=8~16）或按 `Q - c·σ/√n` 选
（LCB / 收缩到父值）；per-candidate 的 64 是天然下限，A 臂没有，这是"同成本"设计里没算进去的一项。

**状态（补审）**：`firstvisit` + `root_c_puct=2.0` 之后实测 min 访问从 6 升到 **13**（`max=464`），
噪声尺度差从 `√(1223/6)≈14×` 降到 `√(464/13)≈6×` ⇒ **缓解、没消除**（k=1 不够，见 §6-F4）。

---

### P1-4 未访问候选的 `score` 写成 `0.0`（而不是"未知"），可能选出一次都没采过的候选

**位置**：`flat_rollout_greedy.py` `L869-870`：`scores[_i] = float(_q) if _q is not None else 0.0`。

**现象/为什么不对劲**：`cand_q[i] = None` 明确表示"没样本"，这里却折成 `0.0`（="和棋"）。
若最后所有**被访问过**的候选 Q 都 <0（完全可能：模型在劣势局面下 V<0），则 47 个 `0.0` 全都赢过它们 ⇒
`nanargmax` 选到**一个从没被搜索过的候选**（下标最小的那个），或者触发 `L1011` 的"全相等"回退
⇒ `argmax(priors)`（per-decision 下 `priors` 是**网络候选的先验**，不是树的结果）。
**影响**：选择正确性（边缘但真实）；也让 dump 里的 `score` 把"没样本"写成"Q=0"。
**建议**：未访问给 `-inf`/`NaN`（让退化回退接手）或给根均值；dump 里写 `null`。
**状态（补审）**：`firstvisit=1`（默认）下每个候选至少 1 次 ⇒ 未访问候选**不会出现**，这条降级为
"只在 `AZAI_SPARSE_UCB_FIRSTVISIT=0` 时触发"；但 `0.0` 这个折法本身还是该改（dump 也在用）。

---

### P1-5 非法/失败 bundle 的处理与注释不符：`try/except` 是死代码，`n_illegal` 恒 0

**位置**：`sparse_ucb.py` `L718-731`（候选支）与 `L745-758`（普通支）；注释写"失败当 HOLD"。

**现象（实测 A.3）**：`GameStateFacade.apply_operation_list(P1, 在 P0 高地建塔)` **返回 `None`、不抛异常、
状态不变、`terminal` 仍 False**；`engine.apply_operation_list` 内部把非法项放进 `illegal` 列表返回（不 raise），
`cold_handle_rule_illegal=True`（bridge 用的就是 True，`az_bridge_ai.py:1530`）时**静默丢弃**。
⇒ ①`try/except Exception` 永远不会因为"非法"触发；②façade 把返回值吞了（返回 None）⇒ 连检查也做不到；
③`self.n_illegal` 只有 `_make_op` 那条路会加，候选层加不到。
**影响**：候选 bundle 里只要有一个 op 非法，就会**静默变成"部分 bundle"**（钱花了、效果少一半/完全不同），
而 `n_illegal=0` 让所有冒烟/诊断都显示"全合法"。语义与注释不一致（不是 HOLD，也不是整包失败）。
**建议**：候选层施加前用 `can_apply_operation` 逐 op 预检（或核对返回的 illegal 列表），不合法就整包当 HOLD 并计数。

---

### P1-6 探索修复缺"根上专用"旋钮：全局 `c_puct` 会同时改后续层与 B 臂

**位置**：`sparse_ucb.py` `SparseUcbConfig.__slots__`（无 root 专用项）、`_select()` `L679`（唯一一处 `c_puct`）。

**现象**：`AZAI_SPARSE_UCB_C_PUCT` 是全局的；把它调大，①per-decision 根的 48 候选探索项变大（想要），
②**每棵子树每个节点的探索项同比例变大**（不想要：深层 `N` 小、先验更尖，`c` 一放大就变成到处乱探），
③**B 臂（per-candidate）每棵小树的根/内部节点也一起变**（不想要：A/B 就不再"只差树的形态"）。
**影响**：修复会与 A/B 混淆；而且无法分别扫"根上"和"层内"。
**建议**：加 `AZAI_SPARSE_UCB_C_PUCT_ROOT`（默认 1.0），只在 `node.cand_root` 时乘上；B 臂逐位不变。
**状态（补审）**：工作区里的修复**正好按这个做了**（`root_c_puct` 只在 `node.cand_root` 生效）✅；
但 `_select` 里还留着一句"默认 5.0× / N=1 时探索项 ≈0.36"的旧文案，与实际的 `2.0` 矛盾（§6-F2）。

---

### P1-7 "同迭代 ≠ 同成本 ≠ 同信息量"：A/B 的差值不能读成"分配策略的样本效率"

**位置**：`flat_rollout_greedy.py` `L861-876`（迭代数 = `n_cand * n_rollouts`）。

**现象**：`3338929` 实测 per-decision 在**同 3072 迭代**下只做 0.75× 的 `advance_round` / 0.76× 的不同叶子 / 0.78× wall。
**为什么不对劲**：方案 §3 的对照表写"总成本 3072 = 相同"，只对"迭代数"成立，对"信息量"和"wall"都不成立。
⇒ A 臂拿到的**独立 V 网样本少 24%**，B 臂多 24%。所以 A/B 的差值里混了"更少样本"和"更集中"两件事。
**影响**：即使修好探索，"A 输"也不能直接读成"动态分配不如均匀"（可能是样本更少）；"A 赢"才是硬结论。
**建议**：A/B 结论里必须带这一条（`3338929` 已写，但 §5 的结论模板要照它读）；若想干净，补一组
**等叶子数**（而不是等迭代）的对照。

---

### P1-8 dump：per-decision 行的字段语义漂了三处（`score` 假 0、`n_iters` 变总量、`DUMP_VERSION` 没 +1）

**位置**：`flat_rollout_greedy.py` `L1024-1036`；`sparse_ucb.py` `dump_decision` `L993-1040`（新字段 `n_visits` `L1028`）、
`get_dump_writer` `L985`（header 加 `perdecision`）、`DUMP_VERSION` 仍是 `1`。

**现象**：
1. `score` 对未访问候选落 `0.0`（同 P1-4），与 per-candidate 的"真分数"混在同一个字段里；
2. `n_iters` 在 per-decision 传的是 `n_cand*n_rollouts`（= 3072），而 `docs/sparse_ucb_dump_format_20261107.md` §1.2
   把它定义为"**每个候选**的 PUCT 迭代数（= AZAI_FLAT_ROLLOUTS）"⇒ 任何按 `n_iters` 归一的分析脚本会差 48×；
3. 新增 `n_visits` 字段（per-candidate 下恒 `null`），但 `DUMP_VERSION` 没 +1，而格式文档写"字段变动就 +1"；
4. `outs=[None]*n_cand` ⇒ 每条候选记录的 `root_value/root_n/root_classes/root_children/n_nodes/n_leaves/n_advances/n_illegal`
   **全是 null**（树本体只挂在中选候选上）。想按候选看 `n_illegal`/`n_leaves` 的诊断会读到 null。

**影响**：不影响对局，影响"从 dump 反推结论"的可信度（尤其 §1.2 的 `n_iters` 口径）。
**建议**：+1 版本号；`score` 未访问写 `null`；`n_iters` 改叫 `n_iters_total` 或补 `n_iters_per_cand`；
`outs` 至少给中选候选一份真读数。

---

### P2-9 per-decision 下 `children` 白建一次（48 次 clone+apply 丢弃）

**位置**：`flat_rollout_greedy.py` `L826-834` 先无条件建 `children`，`L861-876` 的 per-decision 分支又从
`state`+`bundles` 重算（`_expand` 里）。`L877` `enumerate([] if _perdec_done else children)` 直接丢掉。
**影响**：每次决策白花 ~`n_cand` 次 clone+apply（48 次，相对 1~2 s 的搜索约 0.3~1%，性能级）。
顺带：`children` 上**没有** `try/except`，候选 bundle 非法时行为与树内也不完全一致（`_expand` 有 try/except）。

### P2-10 `last_perdec` 不重置：非 per-decision 决策会读到上一次的陈旧树

**位置**：`flat_rollout_greedy.py` `L181-182` 初始化后**再没清过**；`L780-783` 只清 `last_sparse/last_sparse_times`。
`L749-755`（无候选提前 return）也不清。**影响**：诊断读数串台（不影响决策）。

### P2-11 `AZAI_ROLLOUT_SAMPLES=1` 时 per-decision 的 `last_samples = [None]*n_cand`

**位置**：`flat_rollout_greedy.py` `L845` / `L971-972`；per-decision 分支不填 `_samples_buf`。
**影响**：开了采样记录的下游脚本拿到 None 列表（`_REC_SAMPLES` 默认关，故列 P2）。

### P2-12 其它小口径问题（合并成一条）

- `run()` 的 `out["value"] = root.w/root.n` 在 per-decision 下是**全树叶子均值**（不是中选候选的 Q）；
  只有 `last_perdec` 会带它，但名字容易误读（`BundleSearchResult.root_value` 用的是 `scores[best]`，正确）。
- `cfg.perdecision`（env）与 `candidates is not None`（实现）是**两个源**：直接调库时设 `perdecision=1`
  但没传 `candidates` ⇒ 静默退回 per-candidate（无警告）。
- 根局面已终局时：`run()` 的 while 立刻 break ⇒ 迭代全记到 root、`cand_n` 全 0 ⇒ `scores` 全 0 ⇒ 回退 `prior[0]`。
  search() 正常不会在终局被调用，但库层没有防御/警告。

---

## §3 逐条回答 10 个审核点

| # | 审核点 | 结论 | 一句话理由 |
|---|---|---|---|
| 1 | 回合顺序（候选层 + 后续层、P1 后 `advance_round`） | **P1 对 / P0 不对** | P1：候选子节点 = 下一回合起点、本回合恰好结算一次、16 回合口径与 random 臂一致；P0：候选子节点被当成回合起点 ⇒ 本回合多一手自己的动作（P0-1，实测）。 |
| 2 | negamax（对手取 min）符号 | **对** | 根 `mover=root_player`（`run()` `L839`）⇒ 根上 `sign=+1`（我们 maximize 候选）；候选子 `mover=0` ⇒ `root_player=1` 时 `sign=-1`（P0 最小化我们的值）。且 `w` 始终累积"我方视角"，符号只作用于选路 ⇒ 不会串到候选分里。 |
| 3 | 候选层正确性（`_Edge.op`=整包、子节点 reset、P1 结算） | **结构对，P0 的 reset 前提错** | `edge.op` = 整包 ✓；P1 结算**恰好一次** ✓（`L729-730`，且 `st.terminal` 时跳过）；`_Node(st,0,0,0)` 只对 P1 成立。horizon 不会多算/少算：P0 全程 16 次 settle（末态 = R+15 末）、P1 17 次（= R+16 末），与 flat/random 臂两座位各自一致（手算 + A.4 实测 `n_adv` 对得上）。 |
| 4 | 总迭代记账 `Σcand n == n_cand × n_rollouts` | **对** | 每次迭代必然经过**恰好一条**根候选边并 backprop 一次（`L849-879`），`_select` 只在 `classes` 里选、`edge.child` 必被填；例外只有"根就是终局"（全打给 root）。实测 1 候选 6 迭代 ⇒ `cand_n=[6]`；冒烟 16 候选 1024 ⇒ `Σ=1024`。 |
| 5 | 候选分 `W/N` 的视角 / Q 符号污染 | **对** | `leaf_fn` 恒按 `root_player` 估值（`_leaf_values_with(..., player)`），backprop 无条件加同一 `v`；对手层只用 `sign` 影响**选路**，不改 `w`。⇒ `cand_q` 就是"该候选下我方的 minimax 均值"，与 per-candidate 的 `value` 同尺度。 |
| 6 | 关开关逐位一致 | **对**（搜索层） | `git show 90d473a` 里 per-candidate 路径唯一的变化是：新增属性赋值、`if node.cand_root` 守卫、`run()` 的 `if self.candidates is not None` 分支；`_prepare/_select/_leaf_value/_expand` 的普通支一字未改。**唯一非逐位**的是 dump：`n_visits` 字段 + header 的 `perdecision`（多两个 null/false），见 P1-8。 |
| 7 | 探索修复（first-play / 放大 c_puct） | **提交里没有；补审时工作区已有实现，方向对、4 处要改**（§6） | 诊断的机制**对**（我用 PUCT 手算，`P=1/48, c=1, Q=0.417` ⇒ 第 2 个候选首次被访需要 `N=(48×0.417)²≈400`，与实测 `max=402` 精确吻合）。修复本身：①`root_c_puct` 只作用 `cand_root` ✅；②首采的**顺序**仍是下标顺序（偏置未清零）；③k=1 救不了最终 argmax（噪声尺度仍差 6×）；④smoke 判据被放宽到 1.3×，会把"近似均匀"判成"动态"。 |
| 8 | 叶子缓存 / 转置安全 | **对** | `_expand` 每次 `clone` 后造**新** `_Node`，一个节点只有一个父、`edges` 按 `(父,cls)` 唯一；`leaf_v` 只依赖 `node.state`（`_leaf_value` 还先 `clone` 再 advance，不改节点状态）⇒ 不可能多父共享串 backprop。重复 bundle 只是重复算，不共享。 |
| 9 | dump 结构 / `n_visits` | **结构对，字段有 3 处口径问题** | `payload()` 的 `cand_root` 树：根 `id=0`、根子 `in_cls` = 候选下标、`op` = 整包 ✓；`n_visits` = 根边 `n` ✓。问题见 P1-8（`score` 假 0 / `n_iters` 语义 / 版本号 / `outs=null`）。另：所有候选子节点的 `ply` 都是 0（不是真实深度），按 `ply` 推深度的脚本会误读。 |
| 10 | 边界：HOLD / terminal / n_cand=0,1 / `max_ply` | **基本对，HOLD 受 P0-1 影响** | HOLD=空 bundle：P1 ⇒ 正确"空过"；**P0 ⇒ 不是空过**（树在同一回合落一手）。候选 0 个：`if not bundles: return` + `n_cand>0` 双保险 ✓。候选 1 个：迭代 = `1×n_rollouts`（不是 3072）✓，且必然走"全相等回退"（只有一个候选，无差别）✓。`max_ply=2K` 截断 ✓（`ply>=max_ply` 才 break，`rounds[ply//2]` 不会越界）。终局根见 P2-12。 |

---

## §4 结论：这版能不能信 / A/B 结果可不可用

**分三层看：**

1. **实现正确性（结构、记账、符号、开关）：可信。** 没有会崩、会串号、会多算/少算迭代的地方；
   关开关逐位干净（除 dump 多了两个 null 字段）。`Σcand_n == n_cand×n_rollouts` 成立且已被冒烟覆盖。
2. **物理/规则正确性：P0 座位不可信。** 候选层对 P0 多给一手自己的动作（P0-1）。两臂共有 ⇒ **A/B 对照公平**，
   但 P0 侧的叶子值不是"真规则下的值"。这条同时说明**之前"稀疏 vs pin"的阶梯结论在 P0 座位上是偏的**。
3. **决策层：当前 A/B 不可用于回答方案的问题。** 因为：
   - 第一轮恒选候选 0 + `Q` 单张叶子 ⇒ 前 ~400 次迭代（`c_puct=1.0` 时）锁 bundle[0]（P0-2）；
   - 最终 argmax 在 6~1223 样本的 Q 上取 max（P0-3）；
   - 同迭代下 A 臂少 24% 的不同叶子（P1-7）。

⇒ **判定：A/B 结果"技术上有效、科学上为 null"。** 它能证明"这版 per-decision 实现比 per-candidate 强/弱多少"
（作为一次工程对照），但**不能**证明/证伪"动态分配 vs 均匀分配"——方案 §2 唯一想回答的问题。
**必须先修（按序）**：①first-play / 每个候选至少 k 次（k≥8，顺带解决 P0-3 的 argmax 噪声）+
tie-break 随机化/父值 FPU；②根专用 `c_puct_root`（8~12）；
然后才重跑 16 局，A/B 才可信。**P0-1 的回合 bug 另开一次改动、两臂一起重跑**（别混进这次 A/B，否则又分不清是
"回合顺序修正"还是"探索修正"带来的差异）。

**补审更新**：工作区里的修复已经做了 ①（k=1）和 ②（`root_c_puct=2.0`），我复现了它的扫描数字
（§6.1）。⇒ 修完这批之后 **A/B 可以跑**，但要注意三件事：
- **(a) 判据别放宽**：smoke 的"动态"阈值从 `max≥2×均匀 且 max≥3×min` 改成 `max≥1.3×均匀 且 min≥1`，
  按这版扫描，`c_root=8.0`（top1 2.9% = 1.41× 均匀）也会被判 ✅ —— 而它其实已退化到近似均匀（§6-F1）。
- **(b) A/B 要重写结论口径**：修完之后两臂的差别不再只是"树的形态"，还多了"per-decision 独有的
  首采 + 2× 根探索"。这是修复的必然代价，但写结论时必须说明，别再说"只差树的形态"。
- **(c) k=1 仍留 6× 的样本数不平衡**（min 13 vs max 464）⇒ 选择噪声仍偏大；要不要 k≥8 是个**成本/方差**
  的取舍（48×8 = 384 迭代 = 12.5% 预算），建议至少扫一次 `k=1 / 4 / 8` 看"选中候选与大队列一致率"。

---

## §5 附：修复清单（按性价比排序，本次不动代码）

| 优先级 | 改动 | 触到谁 | 备注 |
|---|---|---|---|
| 1 | 首采：每个候选至少 `k` 次（k=1 也能治病根，但要 k≥8 才治 P0-3） | 只 `cand_root` | 用"未访问的 Q=父节点Q"实现比"强制轮询"更省事且无顺序偏置 |
| 2 | 根专用 `AZAI_SPARSE_UCB_C_PUCT_ROOT`（默认 10，只乘 `cand_root`） | 只 `cand_root` | 别动全局 `C_PUCT`，否则 B 臂也变 |
| 3 | 未访问候选的 `score` 改 `-inf`/根均值（别再写 0.0） | `flat_rollout_greedy.py` | 与 1 一起做最省 |
| 4 | 候选层 `(ply,rounds_done,mover)` 按座位定：P0 ⇒ `(1,0,1)` | `_expand` 候选支 + `run()` 的 per-candidate 根 | **两臂同时改、重跑基线**，别混进探索修复的 A/B |
| 5 | 候选层 op 预检（`can_apply_operation`）+ `n_illegal` 计数 | `_expand` 候选支 | 顺便把"失败当 HOLD"的注释改成真的 |
| 6 | dump：`DUMP_VERSION+1`、`score` 未访问写 null、`n_iters` 语义拆开、`outs` 给中选候选真读数 | `dump_decision` / 格式文档 | 只影响分析 |
| 7 | 删掉 per-decision 下白建的 `children`；`last_perdec` 每决策重置 | `search()` | 性能/诊断 |

---

## §6 补审：探索修复（`firstvisit` + `root_c_puct`，commit `0121c56`）

> 审核期间 `code/my_ai/az_intent/sparse_ucb.py` 出现了这版改动（我读 diff 时它还在工作区、随后被提交为
> `0121c56`，内容与我读的一致）。§1-§5 是对 `90d473a` 的结论；这一节只审这个 diff，并**重跑了它的扫描脚本**：
> `python code/test_match/sweep_sparse_ucb_root_cpuct.py`（seed102 r180 p0，48 候选，3072 迭代，`fv=1`）。

### 6.0 改动内容（`git diff`）

* `SparseUcbConfig` 新增 `firstvisit`（默认 True）/ `root_c_puct`（默认 2.0），env
  `AZAI_SPARSE_UCB_FIRSTVISIT` / `AZAI_SPARSE_UCB_ROOT_C_PUCT`；
* `_select()`：①`node.cand_root and cfg.firstvisit` 时**先按 `classes` 顺序返回第一个 `n==0` 的候选**
  （= visit-all-children-once）；②`c_puct` 改成 `root_c_puct if node.cand_root else c_puct`；
* `smoke_sparse_ucb_perdecision.py` 的"动态"判据改了（见 F1）；
* 新增 `code/test_match/sweep_sparse_ucb_root_cpuct.py`（未跟踪）。

### 6.1 我复现的扫描结果（与代码注释里的 6 个数**逐个吻合**）

```
  c_root  fv  cand   零@48   top1%   top3%   max  min  max/min  argmaxQ==leader
     0.5   1    48      0   48.8%   85.6%  1500    3    500.0             True
     1.0   1    48      0   52.1%   67.0%  1600    7    228.6             True
     2.0   1    48      0   15.1%   35.4%   464   13     35.7             True
     3.0   1    48      0    7.0%   17.9%   214   18     11.9             True
     5.0   1    48      0    3.5%   10.0%   106   26      4.1             True
     8.0   1    48      0    2.9%    8.4%    90   35      2.6             True
```
（均匀基线 = 1/48 = 2.08%。）⇒ 两点确认：**首采确实治好了"零样本"**（`零@48 = 0`，v1 是 47/48）；
**光首采不够**（`c_root=0.5/1.0` 仍是 top1≈50%，即在首采之后又锁死），必须配 `root_c_puct`。

### 6-F1（P1，真问题）smoke 的"动态"判据被放宽到会把"近似均匀"判成 ✅

**位置**：`code/test_match/smoke_sparse_ucb_perdecision.py`（`dyn = (mx >= 1.3*per_cand) and (mn >= 1)`，
原来是 `mx >= 2.0*per_cand and mx >= 3*max(1,mn)`），`per_cand = round(sum(cnd)/n_c)`。

**现象**：按 §6.1，`c_root=8.0` 时 `max=90`、均匀=64 ⇒ `90/64 = 1.41 ≥ 1.3` 且 `min=35 ≥ 1`
⇒ **新判据会把它判成"✅ 动态"**，而它的 top1 只有 2.9%（≈均匀的 1.4×），**实际上已经退化回均匀分配**
（也就是把 per-decision 做成了 per-candidate）。同时旧判据的"集中度"维度（`max ≥ 3×min`）被整个删掉了。
**为什么不对劲**：这个判据是"per-decision 到底有没有动态分配"的唯一自动化闸门；在**同一次改动里**
同时放宽它、又引入一个能把分布压成均匀的新旋钮 ⇒ 之后任何人扫 `c_root` 都会看见 ✅，闸门失效。
**影响**：结论层的误判（"动态分配没问题"），不影响到对局。
**建议**：保留两个维度而不是替换：`(mn >= 1) and (mx >= 2.0*per_cand)`（或干脆把判据写成
"`argmax(Q)` 与 4× 迭代的参考队列一致率 ≥ x%"——见 F4 的 (b)）。

### 6-F2（P2，文案）`_select` 里留着一句旧默认值，与代码矛盾

**位置**：`sparse_ucb.py` `_select()` 的注释 `# ② 根上单独的探索系数（默认 5.0×）：首采之后 N=1 时探索项 ≈0.36`。
**现象**：实际默认 `root_c_puct=2.0`，`SparseUcbConfig` 里的注释也写 `2.0→0.14`。而且"N=1 时"应为
"首采一轮之后 `N=48`"（`2·(1/48)·√48/2 = 0.144` 对应的是 `N=48`；`N=1` 时 `√1=1` ⇒ 0.021）。
**影响**：下一个人照着 5.0 去调，会直接把动态分配调成近似均匀（§6.1：5.0 ⇒ top1 3.5%）。

### 6-F3（P2，偏置）首采顺序 = `classes` 下标顺序 ⇒ 残余确定性偏置

**位置**：`sparse_ucb.py` `_select()` 的首采循环 `for c in node.classes: ... return int(c)`。
**现象**：前 `n_cand` 次迭代严格按候选下标 0..47 各采一次 ⇒ "候选 0 永远第一个拿到样本"这个偏置
（P0-2）**没有清零**，只是被"每个候选都有 1 个样本"摊薄了。位置采样也跟着下标走（同一个 rng 流）。
**影响**：小（`n_cand/3072 = 1.6%` 的迭代受影响），但若以后把 `n_rollouts` 调小（如 1~4），
首采占比会升到 25~100%，就变成主要因素。
**建议**：首采集合打乱（用 `self.rng` 洗 `classes` 的副本，可复现），或换成"未访问 Q = 父节点 Q"
（parent-Q FPU）——后者连"首采顺序"这个概念都不需要。

### 6-F4（P1，方差）k=1 只把 argmax 的样本数不平衡从 14× 降到 6×

**位置**：首采只保证 1 次（`e.n == 0` 才触发）；最终选择仍是 `flat_rollout_greedy.py` `L1014` 的裸 `argmax`。
**现象**：`c_root=2.0` 实测 `min=13 / max=464` ⇒ `Q` 的噪声尺度差 `√(464/13) ≈ 6×`（v1 是
`√(1223/6) ≈ 14×`）。⇒ **缓解、未消除**（P0-3）。
**建议**：这一步是**成本/方差取舍**，别拍脑袋：48×8 = 384 迭代 = 12.5% 预算。建议扫 `k ∈ {1,4,8}`
并换一个**决策质量**判据（当前 sweep 只看"分配形状"，没看"选得对不对"）：
> (a) `argmax(Q)` 是否等于"把该局面用 4~16× 预算（或 per-candidate 每候选 512）重算"得到的 argmax；
> (b) 不同 k / c_root 下"选中同一个候选"的一致率。

### 6.2 这次修复做对了的地方（确认）

* `root_c_puct` / `firstvisit` 都**只作用于 `node.cand_root`** ⇒ per-candidate 臂与深层节点**逐位不变** ✅
  （正是 P1-6 要求的口径；B 臂仍然只有"每候选 64 次"这一个变量）。
* `firstvisit` 是**硬闸门**（不参与打分），不会污染 `w/n` 记账；`Σcand_n == iters` 仍然成立 ✅。
* `_prepare` 在闸门之前调用 ⇒ 根上 `classes/priors` 已就绪；`edges.get(c) is None or e.n == 0` 两种情况都覆盖 ✅。
* 副作用是好的：`firstvisit=1` 时**每个候选至少 1 个样本** ⇒ P1-4 的"未访问 `score=0.0` 可能被选中"不再发生 ✅。
* 默认值 `2.0` 与扫描一致、且注释里把"5~10× 会退化回近似均匀"的证据写清楚了 ✅（这点很好，省了下一个人重跑）。

### 6.3 对"能不能信"的影响

修完这批（且按 F1 改回判据）⇒ **A/B 可以跑、结果可读**，但结论口径要改：两臂现在除了"树的形态"
还差了"per-decision 独有的首采 + 2× 根探索"⇒ 只能说"这版 per-decision 实现 vs per-candidate"，
不能说"动态分配 vs 均匀分配"的纯效应。P0-1（P0 座位多一手）仍然**两臂共有**、A/B 公平，
但 P0 侧叶子值不真实这顶帽子还在——要摘掉必须另开一次改动 + 两臂一起重跑。

---

## 附录 A：实测记录（脚本在 `%TEMP%\revperdec\`，未进仓库）

环境：`GameStateFacade.initial(seed=100)` + 空转到 `round=120`（`terminal=False`，`base_hp=[28,29]`），
真 `SparseUcbTree`（`rounds=(1,4,8)`，`prior_mode=uniform` 以便读结构）。

### A.1 第一轮迭代的候选选择（3 候选，`run(1)`）

```
seed=0      第一轮迭代后 cand_n = [1, 0, 0]   （候选顺序 [HOLD, 塔A, 塔B]）
seed=12345  第一轮迭代后 cand_n = [1, 0, 0]
seed=987654 第一轮迭代后 cand_n = [1, 0, 0]
```
⇒ `N_root=0 ⇒ sqrt(0)=0 ⇒ 所有分数 0.0 ⇒ 严格大于 ⇒ 下标 0 恒定胜出`，与 seed 无关。

### A.2 候选层时序（候选 = 单塔 bundle；逐节点打印）

```
player=0  根: round=120 towers=0 coins=440
  ply=0 rd=0 mover=0 | round=120 towers=1 coins=425   ← 打完候选（本回合 P0 已动）
  ply=1 rd=0 mover=1 | round=120 towers=2 coins=395   ← P0 在同一回合又动了一手（P1 还没动）
player=1  根: round=120 towers=0 coins=450
  ply=0 rd=0 mover=0 | round=121 towers=1 coins=435   ← 打完候选 + 本回合已结算
  ply=1 rd=0 mover=1 | round=121 towers=1 coins=435   ← P0 在下一回合动一手（结构正确）
```
⇒ P0 的"一个回合"里 P0 动 2 次、P1 动 1 次；P1 座位是 1:1。

### A.3 非法 op 的实际行为

```
apply_operation_list(P1, 在 P0 高地建塔) -> None
after: terminal=False winner=None towers1=0 coins=[440,450]   （状态不变、无异常、无标记）
```
⇒ `try/except` 捕捉不到"非法"；`n_illegal` 也不会加；`cold_handle_rule_illegal=True` 时是静默丢弃。

### A.4 树形状 / 记账（1 候选，`run(6)`，`payload()`）

```
cfg.rounds=[1,4,8] max_ply=6
nodes=7 edges=6 cand_n=[6] n_adv=96
root(ply0,n=6) --候选0(bundle)--> cand_child(ply0,mover=0,n=6) --cls=0/1/5/9/16--> 5 个 ply1 叶子(各 n=1)
```
⇒ 6 次迭代 = 根边 6 次（`Σcand_n == iters` ✓）；每迭代恰好展开 1 个新节点（MCTS 正常）；
`n_adv=96 = 6×16`（ply1 节点 `rounds_done=0` ⇒ tail 16 回合，与 random 臂的 16 回合口径一致）。
