# decode 随机 shuffle + 不完整类组作废重采样：实现 + 冒烟（A/B 待跑）

日期：2026-11-14
设计：`docs/unified_cand_design_20261029.md` **§7**
证据：`docs/lightning_cand_missing_probe_20261114.md`（377/408 决策重跑、保真 100%：
`_decode_group` 按类号升序 + 逐条 `can_apply` 静默丢弃 ⇒「能放闪电但候选清单没有闪电」的
**98.4%** 是**闪电(17)排最后、被前面的 op 花光金币**）
计划：`docs/plan_cand_resample_20261114.md`
实现：`code/my_ai/az_intent/unified_cand.py`（+ `sparse_ucb.py` 抄一列 dump header）
冒烟：`code/test_match/smoke_cand_resample.py`（四关全过）
A/B：`code/test_match/_cand_resample_ab.sh` + `code/test_match/analyze_cand_resample.py`（**未跑**，见 §6）

> **一句话结论**：默认关（`AZAI_CAND_RESAMPLE` 未设/`0`）**逐位不变**——不只是"自己和自己一致"，
> 4 个真实决策点的候选清单与**采集时 dump 记录**逐条（含顺序）相同。开关打开后，探针里
> 「能放闪电但候选 0 条」的 4 个目标决策点**全部**出现含 `op21` 的候选（合计 34 条，其中
> 出现「拆塔(13)退币 → 建塔(11) → 闪电(21)」这种**顺序敏感**的完整类组），且每条都来自
> **没有被静默丢弃**的类组；作废的采样**不记 `N[c]`**（逐槽可对账）；同局面两遍跑**逐字一致**。

## 1. 改了哪几个函数（`code/my_ai/az_intent/unified_cand.py`）

| 函数 | 改动 | 开关关时 |
|---|---|---|
| `_decode_group` | ① 用 `self._rng`（状态指纹种子化）`permutation` shuffle **索引序**，再按序取 `group[i]`/`positions[i]`（**必须同时**打乱配对）；② 逐槽丢弃统计写进 `self._last_drop`（`n_slots/kept/none/dup/illegal/incomplete/incomplete_strict`） | 不 shuffle（`range(len(group))`）、返回值仍是 `(ops, classes)` ⇒ 逐位不变 |
| `_positions_for` | 新增 `peek=True`：只算这一格、**不推进游标**（作废的类组"不推进位置游标"靠它实现） | 默认 `peek=False` ⇒ 与改动前逐字相同 |
| `_commit_pos`（新） | 把 peek 过的那一格正式提交（`t += 1`、`pos.append`） | 只有 resample 路径调用 |
| `_pick_group` | 新增 `account: bool = True` 形参；`False` ⇒ **不在这里记 `N[c]`** | 默认 `True` ⇒ 与改动前逐字相同 |
| `_account`（新） | 记账本体（`N[c] += 1; N_total += 1`），从 `_pick_group` 抽出来 | `_pick_group` 内部照旧调用它 |
| `generate` 里的 `_advance_shape` | 返回值从 `bool` 变 `(got, status)`（`ok/dup/abort/dead/stop`）；resample 路径走 **peek → decode → 完整性检查 → 提交游标 → emit** | 走原来的分支（`_positions_for` 直接推进 + decode + emit），逐位不变 |
| `generate` 主循环 | 新增 resample 分支：**作废 ⇒ 不记账、不推进、continue**；`status in ("ok","dup")` ⇒ `_account(picked)`；连续作废达 `resample_limit`(8) ⇒ **单类束兜底**（`_single_fallback_class()` 跳过位置已穷尽的形状），再不行才 `break` | 整段被 `if self.resample:` 包住 ⇒ 不进 |
| `_single_fallback_class`（新，内嵌） | 连续作废上限时的兜底臂：按 UCB 降序挑一个 `(c,)` 形状**未穷尽**的 legal 类 | 不调用 |
| `last_stats` | 新增 `resample / resample_limit / resample_n / resample_hit / resample_stop / resample_dup_slots` | 字段恒存在（值 0），下游可无脑读 |
| verbose `[cand] gen ...` | **仅 ON 时**追加 ` 重采样=作废N/命中M/停K(去重槽D)` | 日志逐字不变 |
| `[unified] engine=flat ...` | **仅 ON 时**追加 ` resample=1(limit=8)` | 日志逐字不变 |
| `make_unified_searcher_class` | 从 env 读 `AZAI_CAND_RESAMPLE`（`"1"` 才开）/ `AZAI_CAND_RESAMPLE_LIMIT`（默认 8）；新增 `_env_int`（空串/坏值 ⇒ 默认，照 `_env_float` 写法） | 默认 `0` ⇒ `resample=False` |

`code/my_ai/az_intent/sparse_ucb.py`：`SparseUcbConfig.cand_resample`（**本模块不消费**，只抄进
dump header，照 `cand_light_reward` 的先例）⇒ 从 dump 就能确认 A/B 每一臂开没开。
`code/test_match/az_bridge_ai.py`：`[cand] mode=...` 配置行**仅 ON 时**追加 ` resample=1(limit=..)`。

### 1.1 与设计 §7.2 字面的一处**有意**出入（`dup` 不算不完整）

§7.2 写的是 `len(classes) < len(shape)` ⇒ 作废。实现里把丢弃**分了两类**：

* `none`/`illegal`（解不出 op / `can_apply(pending)` 失败）= **真丢** ⇒ `incomplete=True` ⇒ **作废**；
* `dup`（同一 `(op_type,arg0,arg1)` 三元组重复，如 `(21,21)` 两槽都解出
  `UPGRADE_GENERATION_SPEED`、`(17,17,17)` 三槽都解出同一个闪电）= **有意去重**，bundle 语义不变
  ⇒ **不作废**。

理由（冒烟第一版踩到的，值得记）：把 `dup` 也算不完整，那些"永远不可能完整"的形状
（基地升级 ×2、单格重复类、`(17,17,17)`）**永远不被接受 ⇒ `N[c]` 不涨 ⇒ UCB 探索项一直最高
⇒ 被反复采样 ⇒ 连续作废打满上限 ⇒ 提前 `break`**。冒烟实测：某点候选池从 31 条塌到 **17 条**、
只剩 1 条闪电候选。分开之后池回到 45-48 条。§7.2 的字面口径保留在
`_last_drop["incomplete_strict"]` 里（诊断/可随时切换）。

### 1.2 兜底为什么要"跳过位置已穷尽的形状"

首版兜底 = `_ucb_pick()` 单类束。紧金币局面下单类形状的位置组合很快被走完（进 `self.dead`），
而 UCB 会**反复**选中同一个已死的形状 ⇒ 兜底失败 ⇒ `break` ⇒ 池塌。改成按 UCB 降序挑
**未穷尽**的单类形状后，同样两个点的池从 17/30 回到 47/45。

## 2. 冒烟四关（`code/test_match/smoke_cand_resample.py`，**全过**，exit 0）

口径：4 个「能放闪电 + coins 刚过 90」的真实决策点（探针 §3.1 的表），状态由
`training_history/collect_v3_full/az_selfplay_seed<N>.replay.json` 重放重建，
生成器走**部署同一条** `az_bridge_ai.build_engine → UnifiedCandidateGen(...)` 构造路径，
4 个子进程分别以 `env 未设` / `=0` / `=1` / `=1`（重跑）启动。

| 点 | coins | cd | 候选(关) | 候选(开) | 含 op21(关) | 含 op21(开) |
|---|---|---|---|---|---|---|
| seed 9000412 r59 p0 | 93 | 0 | 25 | 46 | **0** | **13** |
| seed 9000400 r159 p0 | 96 | 0 | 31 | 45 | **0** | **3** |
| seed 9000400 r166 p1 | 91 | 0 | 31 | 47 | **0** | **1** |
| seed 9000413 r38 p1 | 92 | 0 | 44 | 48 | **0** | **17** |

| 关 | 判据 | 结果 |
|---|---|---|
| 0（接线） | env → 构造器 → dump header | 未设 ⇒ 0/0；`=0` ⇒ 0/0；`=1` ⇒ 1/1（`gen.resample` / `cfg_header_resample` 双读）✅ |
| **A** | 不设 env vs 显式 `=0`：`bundles/keys/scores/池/Q/N/N_total/stats` **逐字一致** | 4 个点**全部逐字一致** ✅ |
| **A+（更强）** | 关臂的候选清单与**采集时 dump 里的记录**逐条（含顺序）比对 | **4/4 完全一致**（25/31/31/44 条）✅ —— "现役逐位不变"是对**生产记录**说的 |
| **B** | `=1`：候选里**出现**含 op21 的候选，且来自**完整**类组 | 0→13 / 0→3 / 0→1 / 0→17，**合计 34 条**；34 条**全部**有"没有真丢槽"的 decode 记录 ✅ |
| **C** | 作废的类组**没记账**（`N[17]` 只统计「完整接受」的采样） | 4 个点逐槽对账全过（合计 1133 次作废）；`N_total == ΣN`；埋点作废数 == `stats.resample_n` ✅ |
| **D** | 同局面同 seed 跑两遍：候选/池/bandit 逐字一致 | 4 个点**逐字一致**（46/45/47/48 条）✅ |

关 C 的逐点对账（槽位 = `N[c]` 的记账单位，`(17,17)` 记 2）：

| 点 | 采样(含17的槽) | 作废(含17的槽) | 兜底(含17的槽) | `N[17]` | 期望 = 采样−作废+兜底 |
|---|---|---|---|---|---|
| r59p0 | 139 | 136 | 12 | **15** | 139−136+12 = 15 ✅ |
| r159p0 | 72 | 68 | 1 | **5** | 5 ✅ |
| r166p1 | 64 | 61 | 0 | **3** | 3 ✅ |
| r38p1 | 146 | 135 | 9 | **20** | 20 ✅ |

**关 B 读出来的东西（这是这次改动真正兑现的证据）**：

* 单闪电候选（`op_types=[21]`）最多，来自单类束 `(17,)` 与 `(17,17,17)`（后者靠**有意去重**只剩
  1 个 op —— 这正是 §1.1 分开 `dup` 的理由）；
* 更关键的是**顺序敏感的组合真的出现了**：seed 9000413 r38p1 里出现
  `op_types=[13, 11, 21]`（**降级/拆塔退币(13) → 建塔(11) → 闪电(21)**）与
  `op_types=[21, 13, 11]`（闪电在前、降级在后）两种**不同顺序**的完整类组；
  seed 9000400 r159 p0 里出现 `[21, 13, 11]`。这些在现役（类号升序）下**不可能**出现
  （13<21 ⇒ 闪电恒最后，且前面花光钱）。

### 2.1 非闪电局的读数（担心"作废重采样把池搞塌" ⇒ 实测不会，但**池构成**会变）

同一条管线，换 4 个普通决策点（同一 seed 的 r20/r40/r100/r150）：

| 点 | coins | 池(关→开) | 候选(关→开) | 作废/命中/停 | stage1 耗时(关→开) |
|---|---|---|---|---|---|
| r20 p0 | 26 | 4 → 4 | 4 → 4 | 0/0/0 | 29 → 29 ms |
| r40 p0 | 6 | 8 → 7 | 8 → 7 | 0/0/0 | 56 → 52 ms |
| r100 p0 | 59 | 8 → 7 | 8 → 7 | 0/0/0 | 57 → 49 ms |
| r150 p0 | 31 | 32 → 33 | 32 → 33 | 343/44/1 | 299 → 388 ms |

⇒ 普通局面（金币少 ⇒ legal 类少 ⇒ 单类束就够）**几乎不作废**；只有中局"多个类都买得起、但
一束里只买得起一个"时作废率高。最坏情况 stage 1 慢 **+30%（+90 ms/决策）**，相对阶段 2
（flat rollout 是秒级）可忽略。

**诚实边界（A/B 必须读它）**：作废重采样会把候选池从「组合束」推向「单类束」——
紧金币局面下单次采样的作废率可达 90%+，池里新增的候选大多来自单类束兜底。
这是设计 §7.2 明确接受的（"收敛到单类束或真买得起的组合束"），但它**改变了池的构成**
（不只是"多了闪电候选"）⇒ 读 A/B 时必须同时看**束长分布 / 池大小**，否则会把
"池构成变了"的效应算到"闪电进菜单"头上。

## 3. 复现

```bash
PY=D:/anaconda3/envs/pytorch-gpu/python.exe
# 冒烟四关（4 个子进程，单进程低 CPU；exit 0 = 全过）
PYTHONIOENCODING=utf-8 $PY -u code/test_match/smoke_cand_resample.py
# 换局面
PYTHONIOENCODING=utf-8 $PY -u code/test_match/smoke_cand_resample.py --points "9000412:20:0;9000412:150:0"
```
中间产物（**不进库**，`match_results/` 已被 .gitignore）在
`match_results/cand_resample_smoke_20261114/`：`smoke.log`（四关全文）、
`A_unset.json` / `A0_zero.json` / `B1_on.json` / `B2_on.json`（逐决策池/bandit/埋点）、
`norm_0.json` / `norm_1.json`（§2.1 的普通局面读数）。

## 4. 判据（预注册，写进 A/B 脚本与分析脚本，避免事后挑指标）

* 主判据：A 胜率 > 50% **或** Δhp(A−B) > 0；
* 机制判据：**能放就放的释放率 ↑** 且 **闪电/局 ↑**；
* 否决项（churn）：建塔 < 0.75×B、拆塔 > 1.5×B、闪电/局 < 0.7×B；
* 混杂因素（必须在结论里提）：池大小 / 束长分布会一起变。

## 5. A/B 协议（脚本已就绪，**未跑**）

`code/test_match/_cand_resample_ab.sh`（镜像 A/B，照 `_leaf_lightning_k_ab.sh` 的写法）：

* A 臂 = 现役 + `AZAI_CAND_RESAMPLE=1`；B 臂 = 现役（未设）；
* 现役 = BASE + `AZAI_CAND_MODE=unified` + `AZAI_FLAT_SPARSE_UCB=1` + `AZAI_SPARSE_UCB_PERDECISION=1`；
* 32 局（seeds 100-115 × 2 座位），`ab_search_modes.py --paired-sides`，`jobs=$JOBS`；
* dump：`DUMP=1 + CANDS=chosen + EVERY=4`（口径同 lightning_k / s1_light_reward 那两批）；
* 启动前硬校验：① 两臂 env **只差**一个变量（`A_MINUS == B_BASE`）；② BASE 里不许有闪电奖励
  （`AZAI_LEAF_LIGHTNING_K` / `AZAI_LEAF_KILL_K` / `AZAI_CAND_LIGHTNING_S1_REWARD`）；
  ③ **CPU 抢占检查**：`ps -W | grep -c python.exe` ≥ `MAX_PY`(默认 8) ⇒ 直接退出（exit 3）。
* 分析：`code/test_match/analyze_cand_resample.py`（复用
  `analyze_leaf_lightning_k_lambda.scan_logs/scan_dump` ⇒ 释放率/闪电·局与那两批逐列可比）。

## 6. 为什么还没跑 A/B（状态）

2026-11-14 19:5x 实测：机器上 **9 个 python 进程**（`az_selfplay.py --seeds 9000500..9000595
--workers 8` 的 192 局采集，pwsh-54）仍在跑，CPU 紧。按任务要求"等采集跑完或 CPU 空闲
（python 进程 < 8）再启动"⇒ **A/B 未启动**，脚本 + 分析器已就绪。

（期间踩过一次坑并已修：首版 CPU 检查用 `tasklist /FI`，git-bash 会把 `/FI` 当路径转换
⇒ 计数恒为 0 ⇒ 误启动了一次 A/B。已 `job_kill` 掉、删掉半成品 `match_results/cand_resample_vs_incumbent_ab_20261114/`，
检查改用 `ps -W`，现在会正确地 `exit 3` 拒绝启动。）

启动方式（CPU 空闲后）：

```bash
JOBS=8 bash code/run_logged.sh cand_resample_ab bash code/test_match/_cand_resample_ab.sh
D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/analyze_cand_resample.py \
    --root match_results/cand_resample_vs_incumbent_ab_20261114 \
    --md-out docs/cand_resample_ab_20261114.md
```
