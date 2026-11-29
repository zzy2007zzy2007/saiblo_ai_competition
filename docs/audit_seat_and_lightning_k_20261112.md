# 只读审计：现役座位效应复核（+P0-1 回读）与 `AZAI_LEAF_LIGHTNING_K` 实现审查（2026-11-12）

> 任务：① 从已有镜像 A/B 日志统计"现役 per-decision v3 的 P0/P1 差"，对照历史范围 27~47pp
> （`docs/project_history_digest.md:102`）；② 回读 P0-1 修复（`sparse_ucb.py` `_self_acted_node`）；
> ③ 逐处审查 `f593942` 的 `AZAI_LEAF_LIGHTNING_K`（照 `K_BUILD` 模板），重点查"一个 bundle 多条闪电"。
>
> **纪律**：全程只读 —— 不跑对局、不跑训练、不改任何搜索行为/代码。唯一"执行"的是
> 仓库自带的 `smoke_leaf_lightning_k.py`（重放已有 replay + 48/64 次迭代的小树，只读验证）与一段
> 一次性探针脚本（放 `%TEMP%`，未入库，关键片段见附录 C）。

---

## A. 现役座位差（P0 总胜率 vs P1 总胜率）

### A.1 口径

* 每局读 bridge 的 `RESULT ... engine_winner=N`：**0 = P0 赢、1 = P1 赢**（与 `winner_side=p0/p1` 一致）。
* 两批都是 `--paired-sides` 镜像：文件名 `_p<side>` = **A 臂的座位**，每 seed 两局（A 坐 P0、A 坐 P1）
  ⇒ P0/P1 天然配对，**不分臂直接数 `engine_winner`** 就是"P0 总胜率"：
  `P0 胜率 = (A@P0 赢 + B@P0 赢) / n`。
* 两批全部 `verdict=engine`、0 无效局、每文件恰好 1 条 `RESULT`（脚本已校验）：
  `value_v1_vs_incumbent_ab_20261111` 48/48、`coin_kill_combo_ab_20261108/{g1,g2,g3}` 16+16+16。
* 座位差记 **P1 − P0（pp）**，正 = 后手（P1）优势，与历史"后手优势 38-44pp"同号。
* 批次身份（从每局日志的 `[bridge] AI0/AI1 spec` env 里读）：
  * `value_v1_vs_incumbent_ab_20261111`：A = `checkpoints/v1_terminal_grafted.pt`、B = `checkpoints/posnet_A_k5_m32.pt`，
    其余 env 逐字相同（都 `AZAI_SPARSE_UCB_PERDECISION=1`）⇒ **两个不同值网的镜像**；
  * `coin_kill_combo_ab_20261108`：A/B 是**同一个 checkpoint**（`posnet_A_k5_m32.pt`），只差叶子系数
    （g1 `AZAI_LEAF_COIN_ALPHA=0.1`；g2 `+KILL_K=0.01`；g3 `+KILL_K=0.03`）⇒ **近同臂镜像**，
    这是"座位效应"最干净的一把尺。

### A.2 结果表（不复现日志，只数 `RESULT`）

| 批次 | 目录 | n | P0 胜 | P1 胜 | **差(P1−P0)** | P0 Wilson95 | 配对 McNemar |
|---|---|---|---|---|---|---|---|
| V₁ vs 现役 | `match_results/value_v1_vs_incumbent_ab_20261111/` | 48 | 22 (45.8%) | 26 (54.2%) | **+8.3pp** | [32.6, 59.7] | 5↔7，**p=0.77** |
| COIN×KILL g1 | `.../coin_kill_combo_ab_20261108/g1/` | 16 | 3 (18.8%) | 13 (81.2%) | **+62.5pp** | [6.6, 43.0] | 0↔5，p=0.062 |
| COIN×KILL g2 | `.../g2/` | 16 | 4 (25.0%) | 12 (75.0%) | **+50.0pp** | [10.2, 49.5] | 1↔5，p=0.22 |
| COIN×KILL g3 | `.../g3/` | 16 | 4 (25.0%) | 12 (75.0%) | **+50.0pp** | [10.2, 49.5] | 1↔5，p=0.22 |
| **COIN 合计** | `.../g{1,2,3}/` | **48** | 11 (22.9%) | 37 (77.1%) | **+54.2pp** | [13.3, 36.5] | 2↔15，**p=0.0024** |

"配对 McNemar"= 逐 seed 看 A 臂是否**只**在某个座位赢：`A 只赢 P0` ↔ `A 只赢 P1` 的 discordant 对数
（座位效应的配对检验，与"臂强弱"无关：臂强则双赢/双输，不进统计；两批都是每 seed 两局齐全，无缺局）。

同口径的"臂内座位差"（和上面互为交叉验证，近同臂时两数相等）：

| 批次 | A 臂当 P0 | A 臂当 P1 | 差 |
|---|---|---|---|
| V₁ | 13W-11L = **54.2%** | 15W-9L = **62.5%** | +8.3pp |
| COIN g1 / g2 / g3 | 25.0% / 25.0% / 37.5% | 87.5% / 75.0% / 87.5% | +62.5 / +50.0 / +50.0pp |
| COIN 合计 | 7W-17L = **29.2%** | 20W-4L = **83.3%** | +54.1pp |

（与各组 `_run.log` 里 `A 在 P0 / A 在 P1` 那两行逐位一致 ⇒ 解析口径没错。）

### A.3 结论

1. **COIN×KILL 48 局（近同臂，最干净的读数）：+54.2pp 后手优势**，三组重复一致（62.5/50/50），
   两个半批（seed100-103 = +50.0、104-107 = +58.3）也一致。⇒ **高于历史范围 27~47pp 的上界**
   （对 27pp 是 27pp / 12.1pp ≈ **2.2 SE** 的偏离；对 47pp 只差 7pp ≈ 0.6 SE，在 n=48 的 2SE≈12pp 内 ⇒ 与上界相容）。
   ⚠️ 但历史那个 47pp 来自 `prior_ceiling:128`（f10 当 P0 25% / 当 P1 72%，**同臂内口径**，
   与上表"臂内"那行同型可比）—— 那批是 2026-10 的 f10/hybrid 时代配置，不是现役。
2. **V₁ vs 现役 48 局：+8.3pp**，配对检验 p=0.77（完全不显著），符号仍是后手优势。
   ⇒ **远低于历史范围下界（27pp）**，是"异常小"。两半批：seed100-111 = +16.7pp、112-123 = +0.0pp
   ⇒ 这一批自己也不太稳。
3. **两批不自洽：差 46pp。** 差别在哪很清楚：**V₁ 批的 A/B 是两个不同值网**
   （`v1_terminal_grafted` vs `posnet_A_k5_m32`，A 总胜率 58.3%），COIN 批 A/B 近乎同一策略。
   注意"不分臂的 P0 总胜率"在两臂强弱差大时会**向 50% 收缩**（强臂不论座位都赢 ⇒ 两边各贡献一半），
   所以 V₁ 批的 8.3pp **按构造就是"混合读数"**，天然低估座位效应。反证：V₁ 批 A 只有 58.3%（不是压倒性），
   所以收缩不足以解释 47pp→8pp 的全部 —— 但也足以说明**不能用 V₁ 批当座位基线**。
4. **可执行结论**：
   * 要干净的座位基线，用 **COIN 批（近同臂）⇒ 现役座位差 ≈ +50~54pp**，比历史范围上界还大一点；
   * **不要**用 V₁ 批"座位差不显著"去主张"现在可以不分座位"（COIN 批仍是 50-62pp）；
   * V₁ 批的 8.3pp 要么复跑确认（A 臂换值网这一步是否真的动了座位不对称），要么只在报告里标注
     "混合读数、非座位基线"。
5. 附带一致性读数（同批日志）：Δhp(P0−P1) 均值 = V₁ **−4.12**、COIN g1/g2/g3 **−13.62/−9.69/−9.88**
   （= 后手血差为正），与胜率方向同号；**均回合数** 307~340，两批量级相当（不是"V₁ 换成了另一种对局"）。

---

## B. P0-1 修复回读（现役代码是否还是修过的版本）

| 检查 | 期望（`plan_sparse_ucb_perdecision_fix_20261107.md` §3.1 /
`sparse_ucb_perdecision_ab_20261107.md` §8.2） | 现役代码 `sparse_ucb.py:698-714` | 判定 |
|---|---|---|---|
| 我方是 **P0**（`root_player==0`） | `(ply=1, rounds_done=0, mover=1)`（本轮接下来是对手 P1） | `return _Node(st, 1, 0, 1)` | ✅ |
| 我方是 **P1**（`root_player==1`） | `(ply=0, rounds_done=0, mover=0)`（本回合已结算，下回合 P0 起手） | `return _Node(st, 0, 0, 0)` | ✅ |
| 没被覆盖回 `(0,0,0)` | — | `git log -L 698,715:code/my_ai/az_intent/sparse_ucb.py` ⇒ **只有 `5a41dff` 动过这几行**，之后再无提交触及 | ✅ |
| 两形态同构（cand_root 子节点 + per-candidate 树根） | 都走这条规则 | `_expand` cand_root 分支 `:919` 调 `_self_acted_node`；`run()` 的 per-candidate 支 `:1092` 也是；cand_root 根自己 `:1086` `_Node(st,0,0,root_player,cand_root=True)` | ✅ |

⇒ **P0-1 还是修过的版本，P0/P1 分支都对，且没有被后续改动（含 `f593942`）覆盖回去。**
（本次未重跑 `smoke_sparse_ucb_turnorder.py`，只做代码 + git 历史回读；该冒烟的结论见
`sparse_ucb_perdecision_ab_20261107.md` §8.3。）

---

## C. `AZAI_LEAF_LIGHTNING_K`（`f593942`）逐处审查

对照模板 `AZAI_LEAF_BUILD_K`（`_builds_in` / `K_BUILD`）逐条看；行号均为现役 `HEAD=f593942`。

| # | 检查项 | 结论 | 证据 |
|---|---|---|---|
| 1 | op 类型号是 **21**（`USE_LIGHTNING_STORM`），不是 24 类动作空间里的 **17** | ✅ | `Ant-Game/SDK/utils/constants.py:125 USE_LIGHTNING_STORM = 21`；`_lightnings_in` 用 `OperationType.USE_LIGHTNING_STORM` 而非硬编码（`:774`）；冒烟 C 段 `21→1、11/12→0` 实测通过 |
| 2 | `getattr(op, "op_type", op[0])` 对 tuple / Operation 都对 | ⚠️ 潜在坑 | tuple 调用**恒走** `op[0]`（默认值先求值）⇒ 正确；`Operation` 是 `@dataclass(slots=True)`（不可下标）⇒ `op[0]` 会先抛 `TypeError`，被外层 `except Exception: return 0` 吞掉 ⇒ **静默数 0**。现役 `_Edge.op` 恒为 tuple（`:615` 注释 + `run():1111` `list(self.candidates[cls])`；非 cand_root 支来自 `_make_op` 也返回 tuple 列表）⇒ **当前无实际影响**；与 `_builds_in` 一模一样的模板缺陷（复制而来）⇒ 不建议本次改（会破坏"逐字同构"的说法），但要记在案 |
| 3 | `_lightnings_in` **按出现次数**计（不是"有就 +1"） | ✅ | `:776-779` `for op in ops: if t == tgt: n += 1`；冒烟 C 段 `[21,11,21] → 2` 实测通过 |
| 4 | `_expand` **cand_root** 支：`child.lightnings = node.lightnings + _lightnings_in(edge.op)` | ✅ | `:925-927`，guarded by `lightning_k != 0.0`；候选 bundle 全由 root_player 落 ⇒ 无需归属判断（与 `builds` 注释一致） |
| 5 | `_expand` **非 cand_root** 支：**只在 `node.mover == self.root_player` 时累加**（对手闪电不计） | ✅ | `:964-966`；冒烟 D 段实测：`root_player=0` 时根 mover=1（对手）⇒ 塞闪电 `child.lightnings=0`；推进到我方后再塞 ⇒ `+1`（我也重跑了整支冒烟，D 段通过） |
| 6 | `_leaf_value`：`if lightning_k != 0.0 and not st.terminal: v += K × lightnings` | ✅ | `:1009-1013`；`not st.terminal` 与 `K_BUILD/:1004`、`K_TOWER/:996` 同口径；`node.v_raw` 在加之前记（闪电是**最后**一个块 ⇒ `v_raw` 语义干净） |
| 7 | `SparseUcbConfig.__slots__` / `__init__` / `config_from_env` | ✅ | `__slots__ :169`、`__init__ :178` + 赋值 `:252-261`、`config_from_env :327 _env_float("AZAI_LEAF_LIGHTNING_K", 0.0)` |
| 8 | `_Node.__slots__` / `__init__`（`lightnings=0`） | ✅ | `:632-634`、`:651`；`_self_acted_node` 造的新节点自然带 0 ⇒ 不会漏初始化 |
| 9 | dump header `cfg.lightning_k` | ✅ | `:1237` |
| 10 | 叶子 `info` 加 `lightnings` / `v_raw` | ✅ | `:1025-1032`（只在 `kill/tower/build/lightning` 任一非 0 时才加键 ⇒ 老 dump 解析不受影响，`DUMP_VERSION` 不必 +1，与 K_BUILD 同处置） |
| 11 | 默认 0 = **零开销、逐位不变** | ✅（结构上） | 三处累加与叶子项全被 `!= 0.0` 守卫；`lightning_k=0` 时 `_lightnings_in` 一次都不会被调用 |
| 12 | env 能真的传进 A/B 臂 | ✅ | 部署路径每次 `search()` 都 `config_from_env(...)`（`flat_rollout_greedy.py:813-817`，非缓存）⇒ 进程启动时设的 `AZAI_LEAF_LIGHTNING_K` 生效；bridge 把整份 env 打进日志（`[bridge] AI0 spec ... env={...}`），可事后核对臂身份；驱动脚本 `_leaf_lightning_k_ab.sh` 也硬校验"只差 `AZAI_LEAF_LIGHTNING_K`"且 A 臂不许带 `AZAI_LEAF_KILL_K`（`:57-75`）✅ |
| 13 | 冒烟 **A**（不设 vs `=0` 逐位一致）是否用了**含闪电动作的局面** | ⚠️ **空测**（对闪电这一维） | 4 个局面实测**都放不出闪电**：`seed100_r120_p0 coins=34 cd=29`、`seed100_r120_p1 coins=14 cd=14`、`seed102_r180_p0 coins=148 cd=31`、`seed103_r240_p1 coins=54 cd=0`（coins<90）⇒ 候选里一个闪电都没有（`candidate_bundles` 只有 build/downgrade/hold）。所以 A 段只证明"没泄漏/不崩"，不证明"闪电记账关掉后行为不变"。**不算 bug**（K=0 时那几行根本不执行，做不到影响行为），但别把它当强证据 |
| 14 | 冒烟 **B**（`leaf_v − v_raw == K × lightnings`）的 lightnings 是否真的 >0 | ✅ 真的 >0 | 我重跑了整支冒烟（`exit 0`）：3 个"闪电可放"局面各 **3~4 个叶子 `lightnings>0`**，`max|Δv − K·n| = 4.6e-07~5.0e-07`（= dump 6 位小数舍入量级）；B 段的候选是 `[(lightning,), ()]`，确实走 cand_root 分支 |
| 15 | 冒烟 **C/D** 覆盖 | ✅（D 有轻微 gap） | C 纯函数；D 直接调 `_expand` 验归属守卫。gap：非 cand_root 形态**没有端到端**走到 `_leaf_value`（只到 `_expand`）；不过现役是 per-decision，这条支是 legacy ⇒ 可接受 |
| 16 | **一个 bundle 里多条闪电**（重点） | ⚠️ **计数器按次数计（对），但数的是"过滤前"的 edge.op ⇒ 病态 bundle 会多计 1；现役部署路径不可达** | 见 §C.1 |

### C.1 第 6 条：一个 bundle 多条闪电（重点）

**(a) 计数器口径**：`_lightnings_in` 是 `n += 1`（`:776-779`）⇒ **按次数**，和 `_builds_in` 同语义 ✅。

**(b) 引擎现实**：同一次 pending 里**第二条同类超武非法** ——
`engine.py:944 if any(op.op_type == operation.op_type for op in pending_list): return False`
⇒ 一条 bundle 里就算写了两条闪电，**只有第一条生效**（第二条静默丢弃）。

**(c) 因此的理论偏差**：cand_root 支累加的是 `_lightnings_in(edge.op)`（**原始 bundle**），不是
`_expand` 里过滤后的 `ok_ops` ⇒ 病态 bundle 会**多计 1**，该支的叶子值多拿 `K×1` 的虚奖励。
**实测**（一次性只读探针，附录 C）：

```
局面 seed100_r220_p0  第一条=(21,14,5) 第二条=(21,0,8)
bundle=[(21,14,5),(21,0,8)] → child.lightnings=2   n_illegal=1（被 can_apply 丢掉 1 条）
raw apply_operation_list: 只放第一条 super_weapon_usage=6；放两条 super_weapon_usage=6 ⇒ 真的只生效 1 条
child.state.super_weapon_usage=6（子节点局面 = 只放了一条）
```

**(d) 现役可达性 = 不可达**，两道独立防线：
1. 候选生成 `unified_cand._decode_group` 对每条 op 逐条 `can_apply_operation(self.player, op, pending)`
   （`unified_cand.py:550`，`pending` 累积同束已收 op）⇒ 第二条闪电在那里就被丢掉，**进不了 bundle**；
2. 非 cand_root 支的 op 由 `sample_op_for_class` 造，**每类只返回 1 个 op**（`sparse_ucb.py:547-594`；
   闪电类 17 走 `:590-594`）⇒ 也不可能一条 edge 里两条闪电。
   另外 `_decode_group` 还有 `seen` 集合按 `(op_type,arg0,arg1)` 去三重，但那是"同一格"才拦；
   真正拦住"两条不同格闪电"的是引擎的 pending 同类规则。

**(e) 与 build 的语义差别（为什么 build 没这个坑）**：同一 bundle 里**两条 BUILD_TOWER 是合法的**
（不同格、币够就行）⇒ build 的"数 edge.op 的次数"恰好等于"生效次数"；闪电不是（每回合/每 pending 限 1）。
⇒ 结论：**"与 build 同构"在"按次数计数"这层成立；在"数的是 edge.op 而非实际生效 op"这层，
两者有同一类偏差，但只有闪电会被这条偏差咬到（前提：bundle 真的出现两条闪电）。**

**(f) 残留风险 & 建议**：若某条把外部动作塞进树根的通道（`set_extra_bundles`：oracle 亚军注入 / pin 注入，
`az_bridge_ai.py` 多处 / `flat_rollout_greedy.py:686`）塞进含两条闪电的 bundle，就会多计 1
（**本次未审那条通道的合法性校验**）。最低成本修法二选一（本次按"只读"要求**未改**）：
* cand_root 支改成数 **`ok_ops`**（已通过 `can_apply` 真的落下去的那几条）——一行改动，且顺手把
  `_builds_in` 同样的偏差一起修掉（非法建塔被丢弃时也不再多计）；
* 或在 `_lightnings_in` 返回前 `n = min(1, n)` / 用 `"USE_LIGHTNING_STORM" in {...}` 若确认"每 bundle 至多一次"。

### C.2 顺手核过的量纲（未复核其标定）

`leaf ∈ [-1,1] = 20HP ⇒ +4.10HP = 0.205 V`，λ 三档 {0.05, 0.10, 0.20} = 1/2/4 HP
（`docs/leaf_lightning_k_20261112.md` §1）。量纲换算本身**沿用了计划文档的口径，本次未独立复核**
（`±1 = 20HP` 这个标定属于值网训练侧的事，不在本次审查范围）。另 `K_KILL` 与 `K_LIGHTNING` 的不叠加
约束（闪电的 +4.1 已含击杀）在实现注释 `:255-260` 与驱动脚本 `_leaf_lightning_k_ab.sh:46,67` 里都硬校验了 ✅。

---

## D. 本次没做的事（诚实边界）

* 没跑对局、没跑训练、没改任何代码/搜索行为；只重跑了 `smoke_leaf_lightning_k.py`（通过）与一段临时探针。
* 没重跑 `smoke_sparse_ucb_turnorder.py` / `smoke_leaf_build_k.py`（P0-1 与 K_BUILD 的结构冒烟）——
  P0-1 只用代码 + `git log -L` 回读确认。
* 没审 `set_extra_bundles` 注入通道对"多闪电 bundle"的合法性校验（§C.1(f) 的残留风险）。
* 没复核值网 `±1 = 20HP` 的标定（§C.2）。

---

## 附录：复现命令

```bash
# A. 座位差（只读日志；把 engine_winner 数一遍）
python - <<'PY'
import re, glob, os, collections
for name, pat in [
  ("V1",  "match_results/value_v1_vs_incumbent_ab_20261111/seed*_p*.log"),
  ("COIN","match_results/coin_kill_combo_ab_20261108/g*/seed*_p*.log"),
]:
    w = collections.Counter()
    for p in sorted(glob.glob(pat)):
        m = re.search(r"^\s*RESULT .*?engine_winner=(\d+)", open(p, encoding="utf-8", errors="replace").read(), re.M)
        w[int(m.group(1))] += 1
    n = sum(w.values())
    print(name, "n=", n, "P0=", w[0], f"({100*w[0]/n:.1f}%)", "P1=", w[1], f"diff={100*(w[1]-w[0])/n:+.1f}pp")
PY

# B. P0-1 回读
sed -n '698,715p' code/my_ai/az_intent/sparse_ucb.py
git log --oneline -L 698,715:code/my_ai/az_intent/sparse_ucb.py   # ⇒ 只有 5a41dff

# C. 冒烟（只读；不跑对局）
python code/test_match/smoke_leaf_lightning_k.py     # ⇒ 总结: ✅ 全部通过（A/B/C/D）

# C.1(c) 病态 bundle 探针（写进 %TEMP%，不入库）：核心 3 行
#   tree = SparseUcbTree(st0.clone(), 0, 16, ck, lf(0), seed=99, candidates=[[lop1],[lop1,lop2]])
#   child = tree._expand(_Node(st0.clone(),0,0,0,cand_root=True), _Edge(0, [lop1, lop2]))
#   ⇒ child.lightnings == 2 而 child.state.super_weapon_usage 与"只放 lop1"相同（n_illegal == 1）
```
