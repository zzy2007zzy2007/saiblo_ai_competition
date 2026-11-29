# 搜索管线权威手册（AZ 部署/评测用搜索 AI）

> **这是唯一权威文件。** 其它 `docs/*.md` 里的搜索配置数字都是历史现场记录，行号会漂；
> 本文件把"**哪个 env 真的被读、默认值是多少、什么组合有意义、哪些组合别再试**"钉死。
>
> - 适用对象：`code/test_match/az_bridge_ai.py`（以及它的依赖 `code/my_ai/az_intent/*`）
> - 快照：2026-11-20，`commit ff82915` + **工作区未提交改动**。**所有 `文件:行号` 都是在这个状态上用 AST + grep 逐条核过的**
> - ⚠️ **重要**：`AZAI_POSPIN=ppo`（M30）那一支**还没入库**——`az_bridge_ai.py` 相对 HEAD 有 23 行未提交插入，
>   `code/test_match/pos_menu_ppo.py` 是**未跟踪文件**（`git status` = `??`）。所以 `:1274-1291` 那几行**在 HEAD 上不存在**，
>   别人 clone 下来按本文配 `POSPIN=ppo` 会 `ImportError`。其余所有行号在 HEAD 上均成立。
> - 性质：只读整理（未跑对局、未训练、未改任何代码）
> - 核查脚本：`_tmp/envscan3.py` + `_tmp/envagg.py`（可用同法复现，见 §8）

⚠️ **本文覆盖的是 AZ 搜索管线，不是 PPO。** 现在线上主力是 PPO（入口 `code/test_match/ppo_bridge_ai.py`，
参数是 `AZAI_PPO_*`，见 `code/test_match/ppo_bridge_ai.py:29-144` 的自述）；两者**只共享"阶段 1/阶段 2"这个骨架**，
env 名字不通用。当有人说"现役 BASE"时，先问是**哪个入口**：

| 入口 | 参数族 | 谁在用 |
|---|---|---|
| `code/test_match/az_bridge_ai.py` | `AZAI_*`（本文主角） | AZ 搜索（pin/flat/unified/稀疏 UCB）、历史对局、镜像 A/B |
| `code/test_match/ppo_bridge_ai.py` + `ppo_v3_ai.py` | `AZAI_PPO_*` | PPO v3 现役部署（M20+） |

---

## TL;DR：一句话读懂当前推荐

**现在推荐用哪套？**

| 场景 | 用哪套 | 一句话 |
|---|---|---|
| **打外部对手**（亚军 exe / `rv4_pkg` / 冠军） | **§4.1 现役 BASE**：`_us_vs_external.sh` 的 `BASE` 串（pin + flat，k48/N64/h16/49152/seed53） | 唯一有 A 层外部读数的配置；换任何一个变量都不是同一制度 |
| **做镜像 A/B**（"我的改动有没有用"） | **§4.1 原样**，只改一个变量，`ab_search_modes.py --paired-sides --flat-env <挑战> --mcts-env <现役>` | 必须**同 seed 同座位**（`AZAI_FLAT_SEED` 能挪 10-30pp），判据用 **DiD**（§5.7），别读裸胜率 |
| 复现"对 rule_v4 很强" | §4.2 **A4** | 但必须同时报"内部对打只有 53.1%"这条打折 |
| 想再往上试搜索 | §4.5 **v2-impl3**（`FLAT_SPARSE_UCB=1;SPARSE_UCB_PERDECISION=1`） | 唯一有显著镜像读数（68.8%）却**零绝对口径**的一代；打 pin/亚军，别再只做镜像 |

**别再用（一句话理由）**

- `AZAI_SEARCH=mcts`：0.656/0.672，同批 flat 高 **+23.5pp**（§7）
- `AZAI_SEARCH=unified`（搜索器）：**没有任何对局读数**，死支
- `AZAI_CANDS=topk`：**−10.2pp**
- 稀疏 UCB **v1** 打外部：**50%**，同批 flat **75%**
- `AZAI_FORCE_SALVAGE_LIGHT=2` + 稀疏 UCB：三档同向 −12.5pp
- 任何"配了但不生效"的组合（`TCLASS`@pos-only、`SKIP1`@flat、`MC_TOPK/TOP2/M4`@`MC_CELLS>0`、`AZAI_DEVICE`、`AZAI_SPARSE_UCB_HORIZON`）——见 §2.9
- `AZAI_FLAT_SPARSE_UCB` 之外的 17 个树级旋钮：**只有 `PRIOR_MODE` 被真正设过**，其余"从没测过"，别把"没测"当"有效"

**想改管线，入口在哪？**

| 想改什么 | 改哪里 |
|---|---|
| 换成别的候选生成器（阶段 1） | `az_bridge_ai.py:1368-1371` 的 `candidate_fn` 钩子（`AZAI_POSPIN=ppo` / `AZAI_MENU3=1` 都走这条），或 `bundle_mcts.py:691-1027` 的 pos-only 路径 |
| 换成别的评估器（阶段 2） | `az_bridge_ai.py:1438`（flat 分支，插在这里最省事）/ `:1495`（unified 分支）/ `:1527`（BundleMCTS 兜底分支） |
| 只想换叶子打分 | `flat_rollout_greedy.py:_leaf_values()` + `AZAI_LEAF_*` 系数；或 `AZAI_VALUE_CKPT` 换整张值网 |
| 加一个 env 开关 | 一律在 `build_engine()`（`az_bridge_ai.py:1195-1545`）里读，**并在 `:1540-1544` 的 `engine built` 日志串里打出来**（否则现场无法判断配没配上） |

---

## 目录

- [TL;DR 当前推荐](#tldr一句话读懂当前推荐)
- [§1 管线总览](#1-管线总览)
- [§2 参数全表](#2-参数全表) ← **最重要**
- [§3 模式组合矩阵](#3-模式组合矩阵)（含 §3.5 迭代史）
- [§4 历史上验证过的好配置](#4-历史上验证过的好配置)
- [§5 已知陷阱清单](#5-已知陷阱清单)
- [§6 常用命令速查](#6-常用命令速查)
- [§7 变更日志 / 别再往这些方向试](#7-变更日志--别再往这些方向试)
- [§8 本文的核查方法与盲区](#8-本文的核查方法与盲区)

---

## §1 管线总览

### 1.1 一句话

一次决策 = **阶段 1 决定"有哪几个候选束"** → **阶段 2 决定"在这几个候选里选哪个"** → 解码成 op 发给 bridge。

### 1.2 ASCII 流程图（带实现位置）

```
                          ┌──────────────────────────────────────────────┐
  bridge 送来局面文本 ──►  │ az_bridge_ai.main()  az_bridge_ai.py:1548     │
  (init: player seed)      │  ├ 对拍文本 assert（STATS["mismatch"]）        │
                          │  └ build_engine()    az_bridge_ai.py:1195     │
                          └───────────────┬──────────────────────────────┘
                                          │
                        ┌─────────────────▼──────────────────┐
                        │ 载模型（三网 ckpt）                  │
                        │ az_selfplay.make_net_fn_from_ckpt   │
                        │ az_bridge_ai.py:1236                │
                        │ 可选：类条件价值头 / Q 网 / 叶子值网   │
                        │  :1208(AZAI_Q_CKPT) :1226(QNET)     │
                        │  :1378(value_override)              │
                        └─────────────────┬──────────────────┘
                                          │
   ╔══════════════════════════════════════▼═══════════════════════════════════╗
   ║ 阶段 1 = 候选生成（"这一手有哪几个候选"）                                    ║
   ║                                                                          ║
   ║  ① 快捷通道（整段接管候选，跳过策略采样）                                    ║
   ║     AZAI_POSPIN=ppo → pos_menu_ppo.make_ppo_menu_fn   az_bridge_ai.py:1283║
   ║     AZAI_MENU3=1   → menu3_candidates.make_menu3_fn    az_bridge_ai.py:1369║
   ║     两条都走同一个钩子 candidate_fn（消费方 bundle_mcts.py:648-669）        ║
   ║                                                                          ║
   ║  ② 现役路线 pin：BundleMCTS._expand 的 pos-only 路径                       ║
   ║     bundle_mcts.py:691-1027                                              ║
   ║       ├ 建掩码 decoder.make_class_mask / make_position_masks  :672-675     ║
   ║       ├ 定"钉哪个类"：pos_pin        bundle_mcts.py:695-912               ║
   ║       │    argmax / playable / mc_quiet / mc_light / reserve / masked ...  ║
   ║       │    mc_quiet 的菜单 = {闪电?}∪{HOLD}∪{经济类×最热 mc_cells 格}      ║
   ║       │                    ∪{经济类×我方每座塔格}   :735-762               ║
   ║       │    打分：mc_quiet.mc_quiet_choose  mc_quiet.py:166                 ║
   ║       ├ 3 个 head 同钉该类       bundle_mcts.py:870  pinned=[_ccls]*3      ║
   ║       ├ 类内按 action_map 采样位置 t_pos     bundle_mcts.py:1040-1047       ║
   ║       ├ 每束逐条 can_apply 过滤                bundle_mcts.py:309           ║
   ║       └ 去重 + top-K 截断（K=AZAI_K）          bundle_mcts.py:1097          ║
   ║                                                                          ║
   ║  ③ 另一条路线 unified：UnifiedCandFlatSearch / UnifiedCandidateGen         ║
   ║     AZAI_CAND_MODE=unified|shape_pin|unified_* → unified_cand.py:1-48      ║
   ║     （类 UCB bandit + 位置游标；**必须**配 AZAI_SEARCH=flat，否则忽略）      ║
   ║                                                                          ║
   ║  ④ 候选补丁（可叠加，但见 §3 的互斥表）                                      ║
   ║     AZAI_PIN_K        bundle_mcts.py:1006-1027                            ║
   ║     AZAI_MC_UPG       bundle_mcts.py:798-834                              ║
   ║     AZAI_UPG_BUNDLES  az_bridge_ai.py:2428 → set_extra_bundles             ║
   ║     AZAI_ORACLE_INJECT(_B) az_bridge_ai.py:1664/1995（外部进程注入）        ║
   ╚═══════════════════════════════════╤═══════════════════════════════════════╝
                                       │ 候选束列表 bundles（每束 ≤3 op）
   ╔═══════════════════════════════════▼═══════════════════════════════════════╗
   ║ 阶段 2 = 评估选优（"在这几个候选里选哪个"）                                  ║
   ║   AZAI_SEARCH 选择器  az_bridge_ai.py:1392                                ║
   ║     ├ "flat"    → FlatRolloutGreedy      az_bridge_ai.py:1438-1494        ║
   ║     │             每候选 N 次 h 回合真实引擎 rollout → 叶值网均值 → nanargmax║
   ║     │             flat_rollout_greedy.py:868-871（预算）/ 972-990（rollout）/║
   ║     │             :1046-1049（选择）                                       ║
   ║     │             可选：稀疏树 UCB 替换评估器                                ║
   ║     │               AZAI_FLAT_SPARSE_UCB=1 → sparse_ucb.SparseUcbTree       ║
   ║     │               flat_rollout_greedy.py:802-916；v2 再加                  ║
   ║     │               AZAI_SPARSE_UCB_PERDECISION=1 → flat_rollout_greedy.py:889║
   ║     ├ "unified" → UnifiedActionSearch     az_bridge_ai.py:1495-1526        ║
   ║     │             （枚举原子动作 + 剩余预算复评 top-k；**死支，见 §7**）       ║
   ║     └ 其它任何值 → BundleMCTS             az_bridge_ai.py:1527             ║
   ║                   PUCT 树，257 次 net_fn（ITERS=256/DEPTH=4）               ║
   ║                   bundle_mcts.py:354                                       ║
   ╚═══════════════════════════════════╤═══════════════════════════════════════╝
                                       │ chosen_index + bundles
                          ┌────────────▼───────────────┐
                          │ 输出 op                     │
                          │ · mc_last_explicit 直通      │ az_bridge_ai.py:2788-2792
                          │   （MC_UPG 选中就绕过评估器） │
                          │ · 否则取 bundles[chosen]     │ bundle_mcts.py:1120+
                          │ · 非法则 check_ops 兜底      │ match_via_sdk.check_ops
                          │ → struct.pack(">I",len)+data │ az_bridge_ai.py:19（协议）
                          └────────────────────────────┘
```

### 1.3 三个概念纠偏（最容易配错的点）

1. **`AZAI_SEARCH` 只有 3 个有效值**：`flat` / `unified` / 其它→`BundleMCTS`
   （`az_bridge_ai.py:1392,1438,1495,1527`）。默认值是 **`mcts`**（不是 flat！）。
2. **稀疏 UCB 不是 `AZAI_SEARCH` 的取值**，它是 `AZAI_SEARCH=flat` **内部**的阶段 2 评估器替换
   （`flat_rollout_greedy.py:805`）。写成 `AZAI_SEARCH=sparse_ucb` 会静默落到 `BundleMCTS`。
3. **`AZAI_CAND_MODE=pin` 是"什么都没设"的默认值**（`az_bridge_ai.py:1401`），
   而且 `pin` 构造出的类**就是** `FlatRolloutGreedy`（同一个类，`:1448-1449`）。
   所以历史串里"没有 `AZAI_CAND_MODE`"和"写了 `=pin`"是一回事。

### 1.4 **模式-参数有效性矩阵**（2026-11-20 补：哪些参数在哪种 `AZAI_MODE` 下**根本不生效**）

> 这是今天**三次事故**换来的表（都是"配了但静默不生效"）：
> ① `AZAI_POSPIN` 在 `joint` 下是**死参数**（`pos_pin` 分支只在 `if self.search_mode == "pos-only":` 里读，
>    `bundle_mcts.py:691`）⇒ M30 的 B 臂写了 `POSPIN=mc_quiet` 却跑成了"无菜单 + 网络自身采样"；
> ② `AZAI_TCLASS` 只在 `pos-only` 被读（`class_probs_arg=None` 那条分支）；
> ③ `AZAI_MC_TOPK` 在 `MC_CELLS>0` 的 `elif` 链里根本走不到。

| 参数 | `AZAI_MODE=joint`（默认） | `AZAI_MODE=pos-only` | `AZAI_MODE=class-only` | 不生效时的表现 |
|---|---|---|---|---|
| `AZAI_POSPIN`（argmax/playable/reserve/mc_light/**mc_quiet**/…） | **不读**（死参数） | **读**（类由 pos_pin 定） | **不读** | 静默退化成"策略采样" |
| `AZAI_MC_CELLS` / `AZAI_MC_TOPK` / `AZAI_MC_M4` / `AZAI_MC_UPG` | **不读** | 读（`pos_pin=mc_quiet` 时） | 不读 | 菜单仍是纯类、没有"类+格"候选 |
| **`AZAI_MC_LEGACY`**（**故意复现 (c) bug**）| 读 | 读 | 读 | **只用于复现/对照**：`1` ⇒ `mc_last_explicit` 恒 None ⇒ **升级永不执行**（升级率应 **≈0**）；默认 `0` = 现役（升级可执行）。原文抄自 `184d7b6^`，见 §4.1b / `docs/mc_quiet_legacy_20261121.md` |
| `AZAI_TCLASS`（类采样温度） | 读 | **不读**（`class_probs_arg=None`） | 读 | 温度调了没反应 |
| `AZAI_TPOS`（位置温度） | 读 | 读 | **不读**（位置被钉成 argmax） | 位置分布不变 |
| `candidate_fn`（`AZAI_MENU3=1` / **`AZAI_POSPIN=ppo`**） | **读**（优先级最高，`expand()` 里先短路） | 读 | 读 | — |
| `AZAI_FLAT_SPARSE_UCB` / `AZAI_SPARSE_UCB_PERDECISION` | 读（属阶段 2，与 MODE 无关） | 读 | 读 | 拼错/没设 ⇒ 静默用 flat |

**护栏（`az_bridge_ai.py`，`AZAI_EXPECT_MECH=<a,b,c>`）**：
启动即按上表校验"你声明的机制在当前配置下**可能**被读到"（不可能 ⇒ **raise**），
逐回合落盘 `mech=pospin:N,mc_cell:N`，收尾断言 N>0，否则打 `[FATAL][mech]` 且 **rc=2**。
可用机制名：`pospin` / `mc_cell` / `sparse_ucb` / `perdecision` / `cand_fn` / `tiebreak`。
负例（M30 的 B 臂配置 `MODE=joint POSPIN=mc_quiet` + `AZAI_EXPECT_MECH=pospin`）实测：
```
[FATAL][mech] AZAI_EXPECT_MECH 里的 ['pospin'] 在当前配置下**不可能被读到**
（MODE=joint POSPIN=mc_quiet MC_CELLS=None SPARSE_UCB=None PERDECISION=None）⇒ 这就是'配了但不生效'，实验会作废
```
⇒ **以后每个实验臂都该写 `AZAI_EXPECT_MECH`**（M30 那种误标当场就能抓）。

**实测输出原文**（2026-11-20，直接调 `build_engine`）：

负例 —— M30 的 B 臂配置（`AZAI_MODE=joint` + `AZAI_POSPIN=mc_quiet`）+ `AZAI_EXPECT_MECH=pospin`：

```
✓ 启动即 raise: [FATAL][mech] AZAI_EXPECT_MECH 里的 ['pospin'] 在当前配置下**不可能被读到**
（MODE=joint POSPIN=mc_quiet MC_CELLS=None SPARSE_UCB=None PERDECISION=None）
⇒ 这就是'配了但不生效'，实验会作废
```

（M30 真正犯的就是这个：`POSPIN=mc_quiet` 在 joint 下从没被读过，B 臂实际跑成"无菜单 + 网络自身采样"。
把 `EXPECT_MECH=pospin` 写进臂里，这类事故**在启动第一秒就炸**，不用等 16 局跑完。）

正例 —— `AZAI_MODE=pos-only` + `AZAI_POSPIN=mc_quiet` + `AZAI_MC_CELLS=4` + `EXPECT_MECH=pospin,mc_cell`：

```
✓ 正例通过（没有 raise）；armed = {'pospin': True, 'mc_cell': True}
```

臂启动时的一行（M32 的 A 臂）：

```
[arm] MODE=pos-only POSPIN=ppo MC_CELLS=4 SKIP1=1 SPARSE_UCB=None PERDECISION=None EXPECT_MECH='cand_fn'
```

---

## §2 参数全表

**列说明**

- **阶段**：`1`=候选生成 / `2`=评估选优 / `全`=引擎级（两个阶段都吃）/ `驱动`=评测驱动器 / `诊断`=只影响日志/dump
- **读点**：`文件:行号`（短名；`bridge` = `code/test_match/az_bridge_ai.py`）。同一变量有多个读点时列第一个"决定性"的。
- **是否真被读**：✅=有 `os.environ.get`/`_env` 直读；⚠️=读了但**默认路径下不生效**（详见 §5）；❌=**死参数**（配了没人读）
- 行号快照：`ff82915`。历史文档里的行号（例如 `az_bridge_ai.py:1380`）已漂到 `:1401`，**以本表为准**。

> 合计：本管线内 `AZAI_*` **177 个**（171 个 AST 直读 + 6 个经常量间接读），`MVS_*` **8 个**，
> 另有 `DSH_PROGRESS_*`/`PATH` 3 个。其中**真死参数 2 个**、**读了但不生效 5 个**（见 §2.9）。

### 2.1 引擎级 / 模型加载（阶段=全）

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_CKPT` | 全 | 三网 ckpt（类/位置/值同源） | `""` | 路径 | ✅ | 加载 ~1 s、常驻 ~100 MB | `bridge:1201` | 空 ⇒ `RuntimeError`（`:1202-1203`）；相对路径**按仓库根**解析（`:1204-1206`），不是 cwd |
| `AZAI_TORCH_THREADS` | 全 | torch 线程数 | `1` | int | ✅ | >1 会与 JOBS 抢核 | `bridge:1200` | 8 路并发时设 >1 ⇒ 总进程线程爆核（用户纪律 16 核） |
| `AZAI_VALUE_TANH` | 全 | 值网输出是否 tanh 到 ±1 | `1` | 0/1 | ✅ | 无 | `bridge:1238` | 与 ckpt 训练口径绑定，**别乱改** |
| `AZAI_REL2ABS` | 全 | 相对→绝对 hp 缩放 | `0` | float | ✅ | 无 | `bridge:1239` | 非 0 时搜索尺度整体平移 |
| `AZAI_VALUE_SRC` | 全 | 值来源 | `net` | `net`/`handcrafted` | ✅ | handcrafted 走亚军打分器 ⇒ 变慢 | `bridge:1242` | handcrafted 必须配 `OFFSET/SCALE` 归一 |
| `AZAI_VALUE_OFFSET` | 全 | handcrafted 线性归一偏移 | `10000` | float | ✅ | 无 | `bridge:1243` | 只在 `VALUE_SRC=handcrafted` 时有意义 |
| `AZAI_VALUE_SCALE` | 全 | handcrafted 线性归一尺度 | `2000` | float | ✅ | 无 | `bridge:1244` | 同上 |
| `AZAI_VALUE_CKPT` | 2 | **叶子值网替换**（独立 `ValueNetwork`） | `""` | 路径 | ✅ | 每叶 1 次小 forward | `value_override.py:46`（间接读：`ENV_VAR` 常量） | 空 = 逐位不变（`value_override.py:168`）；必须已折 `y_std/y_mean` |
| `AZAI_Q_CKPT` | 全 | 类条件价值头（QHead） | `""` | 路径 | ✅ | +1 head forward | `bridge:1208,1246` | **会被写回 `os.environ`**（`:1212`，为了子进程对齐）；相对路径按仓库根 |
| `AZAI_QNET_CKPT` | 2 | Q 网（动作级）偏置 | `""` | 路径 | ✅ | +1 网 forward | `bridge:1226` | 空 = 不加载、零影响；用 ckpt 内 `encoder_ckpt` 重载 |
| `AZAI_QNET_CLASS_PRIOR` | 1 | bandit 的 Q[c] 用 Q(s,a_c) 初始化 | `0` | 0/1 | ✅ | 需 `QNET_CKPT` | `unified_cand.py:1677`、`bridge:1233` | **只在 `CAND_MODE=unified*` 生效**；pin 下读进 kw 但无消费者 |
| `AZAI_QNET_S1_MIX` | 1 | 阶段 1 混 Q 的权重 | `0` | float | ✅ | 同上 | `unified_cand.py:1678` | 同上（unified 专属） |
| `AZAI_QNET_S2_MIX` | 2 | 阶段 2 排序分混 `w×zscore(Q)` | `0` | float | ✅ | 每候选 1 次 Q forward | `flat_rollout_greedy.py:232` | pin/flat 下**有效**（这是它和上面两个的区别） |
| `AZAI_FEAT_FIREABLE` | 全 | 66 维编码（stats42+fireable24） | `0` | 0/1 | ✅ | 编码变宽 | `bridge:1544`（**只用于日志**）；真消费方 `my_ai/network.py:stats_dim_from_env` | 开了但 ckpt 仍是 42 维 ⇒ 静默跑成另一个实验（`bridge:1529-1533` 注释） |
| `AZAI_POSPRIOR` | 1 | 根节点位置先验 | `off` | `off`/`value`/`uniform` | ✅ | `value` 多跑 1 次价值网 | `bridge:1266` | 默认 off 是为了让 A0/A1 逐字节复现；打开=**协议变更**，要记档 |
| `AZAI_POS_SMALL_CKPT` | 1 | E3 小位置网覆盖 pos 通道 | `""` | 路径 | ✅ | +1 次小 CNN（58,584 参数） | `pos_small.py:48`（间接读）、`bridge:1300` | 只覆盖**被钉类**的 pos 通道、只在根节点算一次 |
| `AZAI_TEMP` | 2 | 最终决策温度 | `1e-6` | float | ✅ | 无 | `bridge:1553` | `1e-6` = 硬 argmax；`visits` 会被 argmax 成 one-hot ⇒ 要软策略得读 `visits_raw` |
| `AZAI_MODE` | 1 | 搜索模式 | `joint` | `joint`/`class-only`/`pos-only` | ✅ | 无 | `bridge:1323` | **部署口径永远是 `pos-only`**；`joint` 会重开类轴 churn |
| `AZAI_TRACE` | 诊断 | 逐回合打印 | `1` | 0/1 | ✅ | stderr 体积 | `bridge:1551` | 默认**开**；大批量跑会写很多日志 |
| `AZAI_VERIFY` | 诊断 | 局面文本对拍 | `1` | 0/1 | ✅ | 每回合一次字符串比对 | `bridge:1552` | 关掉后 mismatch 静默为 0，**别关** |

### 2.2 阶段 1 —— 候选生成主开关

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_POSPIN` | 1 | **钉哪个类**（pin 路线） | `argmax` | `argmax`/`playable`/`reserve`/`reserve_up`/`mc_quiet`/`mc_light`/`q`/`masked`/`ppo` | ✅ | `mc_quiet` ≈0.33 s/决策；`ppo` 更快 | `bridge:1280`；消费 `bundle_mcts.py:693-709,927,970,982`（不认识的值落到 else=argmax） | `ppo` 是**阶段 1 整段接管**（`:1283`）并把 `pos_pin` 强制回 `argmax`（`:1287`）；`BundleMCTS` 本身不认识 `ppo` |
| `AZAI_POSPIN_PPO_CKPT` | 1 | ppo 菜单的 ckpt | `training_history/ppo_v3_m5_long/iter0200.pt` | 路径 | ✅ | 加载 1 次 | `bridge:1286` | **默认值是个可能不存在的旧路径**；只在 `POSPIN=ppo` 时读 |
| `AZAI_POSPIN_PPO_TOPK` | 1 | ppo 菜单每决策给几个类 | `1` | int | ✅ | 线性于 k | `pos_menu_ppo.py:233`（真消费）；`bridge:1289` 只打日志 | 只在 `POSPIN=ppo` |
| `AZAI_POSPIN_PPO_KPOS` | 1 | ppo 菜单每类几个位置 | `8` | int | ✅ | 线性 | `pos_menu_ppo.py:234` | 同上 |
| `AZAI_POSPIN_PPO_BUILD_SCORE` | 1 | 建塔位置打分器 | `s1hp` | `s1hp`/`catalog` | ✅ | `s1hp` ~107 ms/建塔决策；`catalog` ~3 ms | `pos_menu_ppo.py:235` | `catalog` 是快档，但打分 0% 平局且边际仅 0.4%（§5.3） |
| `AZAI_MENU3` | 1 | 3 候选菜单接管（闪电/HOLD/一个经济类） | `0` | 0/1 | ✅ | 极少 | `bridge:1251,1369` | 与 `POSPIN=ppo` 同一钩子，**同时开会冲突**（`candidate_fn` 三元表达式 `:1368-1369`，ppo 优先） |
| `AZAI_MC_EVERY` | 1 | 每 N 回合做一次 MC 仲裁 | `1` | int ≥0 | ✅ | **线性**：1 比 5 贵 ~5× | `bridge:1334`；`bundle_mcts.py:733` | `0` = 完全关闭仲裁（等价 argmax）；设成 `100000` 是"关掉仲裁"的惯用写法 |
| `AZAI_MC_ROOTONLY` | 1 | MC 只在根节点 | `0` | 0/1 | ✅ | 关 ⇒ **树上每节点仲裁** ⇒ ~20 min/局 | `bundle_mcts.py:732-734` | 部署**必须 =1**，否则单局跑不完 |
| `AZAI_MC_CELLS` | 1 | MC 菜单放"经济类 × 最热 n 格"+"× 每座塔格" | `0` | int | ✅ | 线性于格数 | `bundle_mcts.py:743-762` | **`>0` 会把 `MC_TOPK/MC_TOP2/MC_M4` 整段吞掉**（elif 链，见 §5.1） |
| `AZAI_MC_HORIZON` | 1 | 安静 rollout 推进回合上限 N | `100`（`bridge:1331`）**/ `256`（`bridge:282`）** | int | ✅ | 线性；N=16 是部署口径 | `bridge:1331`（仲裁）+ `bridge:282`（`DUMP_QUIET` 标签） | **一个变量两个默认值**（100 vs 256）；历史 A4 用 256、现役 BASE 用 16 |
| `AZAI_MC_SCORE` | 1 | 仲裁打分口径 | `""` | `""`/`net`/`delta`/`value_only` | ✅ | `net` 需挂批量值函数（0.82→0.33 s） | `bridge:1352,1375`；`mc_quiet.py:213-235` | `""`=终局 HP 差；`net`=叶值网均值 —— **两者读数不可比** |
| `AZAI_MC_NET_SAMPLES` | 1 | 每候选采样几个叶 | `4` | int | ✅ | 线性 | `bridge:1357`；`mc_quiet.py:222-232` | 只在 `MC_SCORE=net` 时有意义 |
| `AZAI_MC_BIDIR` | 1 | K 步双向 rollout | `0` | int | ✅ | 线性 | `bridge:1333` | 0 = 安静行为一字不变 |
| `AZAI_MC_NODOWN` | 1 | 候选里排除类 16（降级） | `0` | 0/1 | ✅ | 无 | `bridge:1336`；`bundle_mcts.py:717` | 只在 `pos_pin=mc_*` 生效 |
| `AZAI_MC_M4` | 1 | 菜单显式含类 16 | `0` | 0/1 | ⚠️ | 无 | `bridge:1338`；`bundle_mcts.py:788` | **被 `MC_CELLS>0` 或 `MC_TOPK>0` 或 `MC_TOP2` 吞掉**（`:787` 的 else 分支） |
| `AZAI_MC_TOP2` | 1 | 候选放两个不同经济类 | `0` | 0/1 | ⚠️ | 无 | `bridge:1342`；`bundle_mcts.py:776` | 同上：`MC_CELLS>0` 或 `MC_TOPK>0` ⇒ 永不执行 |
| `AZAI_MC_TOPK` | 1 | 菜单加宽到前 k 个互不相同的类 | `0` | int | ⚠️ | 无 | `bridge:1344`；`bundle_mcts.py:763` | 同上：`MC_CELLS>0` ⇒ 永不执行（现役 BASE 是 `MC_CELLS=4`） |
| `AZAI_MC_UPG` | 1 | 显式升级候选（最多 n 座塔） | `0` | int | ✅ | 小 | `bridge:1348`；`bundle_mcts.py:798-834` | **选中就直接执行、绕过阶段 2**（`bridge:2788-2792`）；**unified 模式下被忽略**（`bridge:1420-1425`） |
| `AZAI_MC_UPG_TARGETS` | 1 | 每座塔给几个升级目标 | `1` | int | ✅ | 线性 | `bridge:1360` | 是**可加**而非 elif，不会挤掉经济候选 |
| `AZAI_MC_UPG_BONUS` | 1 | 升级的显式奖励分 | `0` | float | ✅ | 无 | `bridge:1359` | 与 `mc_upg_targets` 配套 |
| `AZAI_MC_MARGIN` | 1 | 分差门控 τ | `0` | float | ⚠️ | 无 | `bridge:1350`；`mc_quiet.py:261` | **`0` ⇒ 整段不执行**（`if margin_gate and float(margin_gate) > 0`）；分差 < τ 就不接管 |
| `AZAI_MC_SELFSPEND` | 1 | rollout 里我方继续出招 K 回合 | `0` | int | ✅ | 线性 | `bridge:1354`；`mc_quiet.py` | 让评分"看见花钱的代价" |
| `AZAI_MC_SELFSPEND_MIX` | 1 | 上面那项的混合权重 | `1.0` | float | ✅ | 无 | `bridge:1355` | |
| `AZAI_MC_NO_LIGHT` | 1 | 闪电不进 MC 菜单 | `0` | 0/1（字符串比较 `"1"`） | ✅ | 无 | `bridge:1362`；`bundle_mcts.py:740` | 注意这里是**字符串**比较，`true`/`True` 都不算 |
| `AZAI_MC_ROLLOUT_CLASSES` | 1 | 安静 rollout 的"类预算" | `4` | int ≥1 | ✅ | 线性 | `mc_quiet.py:28`（模块级常量） | **只在 import 时读一次** ⇒ 对局内改无效；`bridge:2992` 只把它打进日志 |
| `AZAI_MC_DUMP` | 诊断 | MC 决策 dump 到 jsonl | `""` | 路径 | ✅ | 磁盘 IO | `bundle_mcts.py:886` | 只在 `pos_pin=mc_*` 有内容 |
| `AZAI_PIN_K` | 1 | 整束允许落在 K 个不同类上 | `0` | int ≥0 | ✅ | 线性于 K | `bridge:1365`；`bundle_mcts.py:1006-1027` | K=2 把 `n_cand==1` 从 82.3%→0.7%；**unified 下被忽略**（`bridge:1420`）；历史 A/B 中止、**无结论** |
| `AZAI_SAMPLE_MULT` | 1 | 每类位置采样倍数 | `1`（部署 15） | int | ✅ | 线性（k×mult 次采样） | `bridge:1310`；`bundle_mcts.py:682` | 部署口径 15 ⇒ 3×15 头 × 48 ≈ 720 次采样 |
| `AZAI_K` | 1 | 候选束数上限 | `1` | int | ✅ | 线性于 K | `bridge:1309` | **不设 = 1**（不是 48！）；unified 下 `bridge:1414-1416` 自动补 48 |
| `AZAI_CANDS` | 1 | 候选确定化策略 | `sample` | `sample`/`topk` | ⚠️ | `topk` 更便宜 | `bridge:1312`；`bundle_mcts.py:550-629` | `topk` 实测 **−10.2pp**，已否决（§7） |
| `AZAI_CANDS_K` | 1 | `topk` 模式取前 k 名 | `0` | int | ⚠️ | 线性 | `bridge:1313` | 只在 `CANDS=topk` 生效 |
| `AZAI_CANDS_COMBO` | 1 | 类组合数 | `1` | int | ⚠️ | 线性 | `bridge:1314` | 同上 |
| `AZAI_CANDS_PRIOR` | 1 | 候选先验 | `uniform` | `uniform`/… | ⚠️ | 无 | `bridge:1315` | 同上 |
| `AZAI_SEED_STATE` | 1 | 用局面哈希当 RNG 种子 | `0` | 0/1 | ✅ | 无 | `bridge:1316` | 开了 ⇒ 同局面必然同结果（可复现但失去多样性） |
| `AZAI_VISIT_RANK` | 1 | 取访问排序第 r 名 | `1` | int | ✅ | 无 | `bridge:1318` | `1`=argmax=旧行为 |
| `AZAI_CLASSPIN_PROB` | 1 | 类探索（随机钉类）概率 | `0` | float 0-1 | ✅ | 无 | `bridge:1327` | **只用于采集**，评测别开 |
| `AZAI_RESERVE` | 1 | `pos_pin=reserve*` 的闪电储备门槛 | `90` | int | ✅ | 无 | `bridge:1329` | 只在 `POSPIN=reserve/reserve_up` 生效 |
| `AZAI_ITERS` | 1 | 树搜索迭代数 | `256` | int | ✅ | **flat 下不参与**；mcts 下 ≈ 257 次 net_fn/决策 | `bridge:1307` | 在 flat 里读进 `_kw` 但 `FlatRolloutGreedy` 不用它 ⇒ **flat 下配了不变** |
| `AZAI_DEPTH` | 1 | 树深度（回合层） | `4` | int | ✅ | 同上 | `bridge:1308` | 同上 |
| `AZAI_C_PUCT` | 1 | PUCT 探索常数 | `1.25` | float | ✅ | 无 | `bridge:1321` | 只对 `BundleMCTS` 有效 |
| `AZAI_TCLASS` | 1 | **类**采样温度 | `0.5` | float | ⚠️ | 无 | `bundle_mcts.py:1030`（`head_class_probs`） | **`pos-only` 下逐位不变**（类被钉死，见 §5.1-1） |
| `AZAI_TPOS` | 1 | **位置**采样温度 | `1.0` | float | ✅ | 无 | `bundle_mcts.py:1079`（`t_pos=eff_t_pos`） | 这是 pos-only 下**真正**起作用的温度；`1.0` = 按 `action_map` softmax 采样（不是 top-1） |
| `AZAI_CLASS_FEAS_MASK` | 1 | 类采样前的可行性掩蔽（C1.1） | `0` | 0/1 | ✅ | 无 | `bundle_mcts.py:48` | 开了会改变"哪些类可能被采样"⇒ 与历史读数不可比 |
| `AZAI_MC_TAIL` | 1 | 尾部类混合（mc 菜单尾部） | `""` | 见代码 | ✅ | 小 | `bundle_mcts.py:844` | 与 `MC_TAIL_MIX` 配套；历史臂少 |
| `AZAI_MC_TAIL_MIX` | 1 | 上面那项的混合权重 | `1.0` | float | ✅ | 无 | `bundle_mcts.py:846` | |
| `AZAI_S1HP_H` | 1 | `light_s1hp` 的静默推进回合数 H | `32` | int | ✅ | 线性（~107 ms/建塔决策 @H=32） | `light_s1hp.py:50` | 只在 `POSPIN_PPO_BUILD_SCORE=s1hp` / PPO 位置层用到 |
| `AZAI_S1HP_TOPK` | 1 | `light_s1hp` 的预筛格子数 top-K | `24` | int | ✅ | 线性 | `light_s1hp.py:51` | 同上 |

### 2.3 阶段 1 —— `unified` 候选生成专属（`AZAI_CAND_MODE=unified*`）

> **整组前提**：`AZAI_SEARCH=flat`，否则 `bridge:1406-1410` 直接把 `CAND_MODE` 打回 `pin` 并打警告 ⇒ 下面**全部不生效**。

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_CAND_MODE` | 1 | 候选生成器选择 | `pin` | `pin`/`unified`/`shape_pin`/`unified_noupg`/`unified_single` | ✅ | unified 略便宜 | `bridge:1401`（另一处 `az_selfplay.py:873` 默认 `""`） | 不认识的值 ⇒ 静默按 `pin`（`:1402-1404`，只有一行日志） |
| `AZAI_CAND_BETA` | 1 | 类 UCB 的玻尔兹曼 β | `3.0` | float | ✅ | 无 | `unified_cand.py:1630`（另 `bridge:1428` 只日志） | |
| `AZAI_CAND_UCBC` | 1 | 类 UCB 探索常数 c | `1.0` | float | ✅ | 无 | `unified_cand.py:1631` | |
| `AZAI_CAND_POOL` | 1 | 候选池倍数 | `1.5` | float | ✅ | 线性 | `unified_cand.py:1632` | |
| `AZAI_CAND_ATTEMPTS` | 1 | 位置游标推进的最大尝试次数 | `6` | int | ✅ | 线性 | `unified_cand.py:1633` | |
| `AZAI_CAND_FORCE_HOLD` | 1 | 强制 HOLD 在候选里 | `1` | 0/1 | ✅ | 无 | `unified_cand.py:1634` | |
| `AZAI_CAND_TAU` | 1 | bandit 温度 | `1.0` | float | ✅ | 无 | `unified_cand.py:1635` | |
| `AZAI_CAND_STEPS` | 1 | bandit 决策内步数 | `12` | int | ✅ | 线性 | `unified_cand.py:1636` | |
| `AZAI_CAND_STEPS_TOTAL` | 1 | 总步数（0=用 STEPS） | `0` | int | ✅ | 线性 | `unified_cand.py:1637` | |
| `AZAI_CAND_SEED` | 1 | bandit 随机流种子 | `0` | int | ✅ | 无 | `unified_cand.py:1638` | |
| `AZAI_CAND_DECODE` | 1 | 解码策略 | `legacy` | `legacy`/`shuffle`… | ✅ | 无 | `unified_cand.py:1639` | |
| `AZAI_CAND_RESAMPLE` | 1 | 不完整类组作废重采样 | `0` | 0/1 | ✅ | 增加重采 | `unified_cand.py:1647`、`bridge:1437` | 只在 unified 生效 |
| `AZAI_CAND_RESAMPLE_LIMIT` | 1 | 重采样上限 | `8` | int | ✅ | 线性 | `bridge:1436` | 只在 `RESAMPLE=1` 时进日志 |
| `AZAI_CAND_LIGHT_RULE` | 1 | 闪电规则化（只建/闪） | `0` | 0/1 | ✅ | 无 | `unified_cand.py:1653` | |
| `AZAI_CAND_LIGHT_HOLD_ONLY` | 1 | 闪电类只允许 HOLD | `0` | 0/1 | ✅ | 无 | `unified_cand.py:806` | 与 `FORCE_SALVAGE_LIGHT` 组合会改变闪电行为 |
| `AZAI_CAND_BUILD_RULE` | 1 | 建塔规则化 | `0` | 0/1 | ✅ | 无 | `unified_cand.py:1662` | |
| `AZAI_PIN_INJECT` | 1 | 同进程再建一个 pin 搜索器并把它的动作注入 unified 候选 | `0` | 0/1 | ✅ | **≈2× 搜索成本** | `bridge:1485` | 只在 unified 下生效（历史读数为负，见 §7） |

### 2.4 阶段 2 —— 搜索器选择与 flat 参数

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_SEARCH` | 2 | 选评估器 | **`mcts`** | `flat`/`unified`/其它→`BundleMCTS` | ✅ | mcts 2.45 s；flat 3.1-3.4 s（部署口径）；unified 2.45 s | `bridge:1392,1438,1495,1527` | **默认不是 flat**；写错名字 = 静默跑 mcts（没有警告） |
| `AZAI_FLAT_ROLLOUTS` | 2 | 每候选 rollout 次数 N | `16` | int | ✅ | 线性（受 `FLAT_ROUNDS` 压） | `bridge:1454`；`flat_rollout_greedy.py:871` | 部署 64；实际 N 被预算公式压小 |
| `AZAI_FLAT_HORIZON` | 2 | 每次 rollout 回合数 h | `64` | int | ✅ | 线性 | `bridge:1455`；`flat_rollout_greedy.py:972` | 部署 16；h 越大越"近视修正"但也越贵 |
| `AZAI_FLAT_BATCH` | 2 | 叶子值网批大小 | `32` | int | ✅ | CPU 实测 32 最优 | `bridge:1458,1386,1492,1518` | 也被 `MC_SCORE=net` 的批量值函数复用（`:1386`） |
| `AZAI_FLAT_EVAL` | 2 | 叶子评估方式 | `net` | `net`/其它 | ✅ | 无 | `bridge:1459,1492,1519` | flat 与 unified 都读它 |
| `AZAI_FLAT_ROUNDS` | 2 | 每决策总引擎回合预算 | `39000` | int | ✅ | **硬预算**，超了自动压 N | `bridge:1460`；`flat_rollout_greedy.py:868-871` | 部署 49152；它才是真正的成本闸门 |
| `AZAI_FLAT_VERBOSE` | 诊断 | 逐候选打日志 | `0` | 0/1 | ✅ | 日志体积 | `bridge:1461` | |
| `AZAI_FLAT_ROLLOUT_MODE` | 2 | rollout 里是否随机出招 | `idle` | `idle`/`random` | ✅ | random 更慢（要采样动作） | `bridge:1463` | **`idle`=双方不出招=确定性**；部署是 `random`。两者读数不可比 |
| `AZAI_FLAT_ACT_PROB` | 2 | random 模式出招概率 | `0.5` | float | ✅ | 无 | `bridge:1464` | |
| `AZAI_FLAT_BUILD_RATIO` | 2 | random 模式建塔占比 | `0.7` | float | ✅ | 无 | `bridge:1465` | |
| `AZAI_FLAT_RANDOM_SIDE` | 2 | 哪一侧随机出招 | `opponent` | `opponent`/… | ✅ | 无 | `bridge:1467`；`flat_rollout_greedy.py:322-323` | `opponent` = 测"这一手的抗性" |
| `AZAI_FLAT_PROB_MODE` | 2 | 随机概率随回合的形态 | `const` | `const`/`decay` | ✅ | 无 | `bridge:1468`；`flat_rollout_greedy.py:248-250` | 部署 `decay` |
| `AZAI_FLAT_DECAY_C` | 2 | decay 的 C | `0.6`（部署 1.0） | float | ✅ | 无 | `bridge:1469` | |
| `AZAI_FLAT_DECAY_K` | 2 | decay 的 K | `3.0` | float | ✅ | 无 | `bridge:1470` | |
| `AZAI_FLAT_SEED` | 2 | rollout 随机流种子 | `0`（部署 **53**） | int | ✅ | 无 | `bridge:1466,1719,1785,2362` | **读数大杀器**：53 vs 61 轨迹 Jaccard 仅 8.1%，能挪 10-30pp ⇒ A/B 必须**同种子** |
| `AZAI_FLAT_SHARE_PREFIX` | 2 | 前缀树记忆化 | `0` | 0/1 | ✅ | 省 21~91% | `bridge:1471`；`flat_rollout_greedy.py:931-951` | 部署 =1 |
| `AZAI_FLAT_DEDUPE` | 2 | 去重权重 | `0` | 0/1 | ✅ | 无 | `bridge:1472` | |
| `AZAI_FLAT_DUMP_TREE` | 诊断 | dump rollout 树 | `0` | 0/1 | ✅ | 磁盘 | `flat_rollout_greedy.py:394` | |
| `AZAI_FLAT_RNG_PERTURB` | 2 | **只在诊断** | `0` | int | ✅ | 无 | `flat_rollout_greedy.py:195` | 改了会破坏 CRN 配对 |
| `AZAI_SKIP1` | 2 | 单候选时跳过搜索 | `0` | 0/1 | ⚠️ | 语义上省 1024 回合 | `bridge:1325`；唯一消费者 `bundle_mcts.py:1163` | **flat 下完全不生效**（flat 不引用它，§5.1） |
| `AZAI_UNI_HORIZON` | 2 | `SEARCH=unified` 的 rollout 回合数 | `32` | int | ✅ | 线性 | `bridge:1510,1523` | 只在 `SEARCH=unified` |
| `AZAI_UNI_CAP` | 2 | unified 候选上限 | `256` | int | ✅ | 线性 | `bridge:1511,1524` | 同上 |
| `AZAI_UNI_TOPK` | 2 | unified 复评 top-k | `8` | int | ✅ | 线性 | `bridge:1512,1524` | 同上 |
| `AZAI_UNI_ROUNDS` | 2 | unified 总回合预算 | `39000` | int | ✅ | 硬预算 | `bridge:1513,1525` | 同上 |
| `AZAI_UNI_MINSAMP` | 2 | unified 每候选最少采样 | `30` | int | ✅ | 线性 | `bridge:1514` | 同上 |
| `AZAI_UNI_MAXLIGHT` | 2 | unified 闪电候选上限 | `32` | int | ✅ | 线性 | `bridge:1515,1526` | 同上 |
| `AZAI_UNI_VERBOSE` | 诊断 | unified 日志 | `0` | 0/1 | ✅ | 日志 | `bridge:1520` | 同上 |

### 2.5 阶段 2 —— 稀疏树 UCB（`AZAI_SEARCH=flat` 内的替换器）

> 激活：`AZAI_FLAT_SPARSE_UCB=1`（v1 per-candidate）/ 再 `+AZAI_SPARSE_UCB_PERDECISION=1`（v2 per-decision）。
> **树级 17 个旋钮里只有 `PRIOR_MODE` 被任何实验真正设过**（`docs/sparse_ucb_version_rank_20261119.md:211-246`）。

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_FLAT_SPARSE_UCB` | 2 | 稀疏 UCB 总开关（v1） | `0` | 0/1 | ✅ | 每决策 ≈5.9 s（vs flat 7.5 s） | `flat_rollout_greedy.py:805`、`sparse_ucb.py:179` | 不是 `AZAI_SEARCH` 的取值 |
| `AZAI_SPARSE_UCB_PERDECISION` | 2 | v2：一棵树跨候选 | `0` | 0/1 | ✅ | 比 v1 便宜 0.59× | `sparse_ucb.py:382`、`flat_rollout_greedy.py:889-911` | 必须同时开 `FLAT_SPARSE_UCB=1` |
| `AZAI_SPARSE_UCB_ROUNDS` | 2 | 每决策稀疏回合列表 | `""`（内置 `1,4,8`） | 逗号分隔 int | ✅ | 线性 | `sparse_ucb.py:350` | **从未被实验设过** |
| `AZAI_SPARSE_UCB_SEED` | 2 | 位置采样种子 | `""` → 用 `FLAT_SEED`(53) | int | ✅ | 无 | `sparse_ucb.py:356` | 从未被设过 |
| `AZAI_SPARSE_UCB_PRIOR_MODE` | 2 | 先验类型 | `prob` | `prob`/`uniform` | ✅ | 无 | `sparse_ucb.py:363` | **唯一被真设过的树级旋钮**（=uniform，镜像 68.8%） |
| `AZAI_SPARSE_UCB_PRIOR_CKPT` | 2 | 先验网 | `training_history/qnet_action/stats_mlp_bce_e30.pt` | 路径 | ✅ | 加载 1 次 | `sparse_ucb.py:364` | 从未被设过 |
| `AZAI_SPARSE_UCB_LEAF_CKPT` | 2 | 叶子值网（空=调用方） | `""` | 路径 | ✅ | 加载 1 次 | `sparse_ucb.py:365` | 从未被设过 |
| `AZAI_SPARSE_UCB_MASK` | 2 | 候选掩码口径 | `fireable` | `fireable`/`classmask` | ✅ | 无 | `sparse_ucb.py:366` | `classmask` 从未跑过 |
| `AZAI_SPARSE_UCB_DUMP` | 诊断 | dump 开关 | `0` | 0/1 | ✅ | 磁盘 | `sparse_ucb.py:372` | |
| `AZAI_SPARSE_UCB_DUMP_PATH` | 诊断 | dump 目录 | `""` | 路径 | ✅ | 磁盘 | `sparse_ucb.py:373` | |
| `AZAI_SPARSE_UCB_DUMP_CANDS` | 诊断 | dump 哪些候选 | `chosen` | `chosen`/`chosen+hold`… | ✅ | 磁盘 | `sparse_ucb.py:374` | |
| `AZAI_SPARSE_UCB_SNAP` | 诊断 | 快照 dump | `0` | 0/1 | ✅ | 磁盘 | `sparse_ucb.py:383` | 只用于 bench 探针 |
| `AZAI_SPARSE_UCB_SNAP_ITERS` | 诊断 | 快照迭代点 | `48,150,300,600,1200,3072` | 逗号 int | ✅ | 无 | `sparse_ucb.py:384` | |
| `AZAI_BAN_CLASSES` | 2 | 禁掉的类（稀疏 UCB 内） | `""` | 逗号 int | ✅ | 无 | `sparse_ucb.py:539` | 与 `AZAI_BAN_OPS`（bridge 侧，`:2864`）是**两套** |
| `AZAI_CLS_PRIOR` | 2 | 类先验来源 | `off` | `off`/`tiny_cnn`/`ppo_root`/`ppo_all` | ✅ | 小 | `sparse_ucb.py:401`；`cls_prior.py:69` | `off` 时整段不加载 |
| `AZAI_CLS_PRIOR_CKPT` | 2 | tiny_cnn 权重 | `""` | 路径 | ✅ | 加载 | `sparse_ucb.py:402`；`cls_prior.py:70` | 只在 `CLS_PRIOR=tiny_cnn` |
| `AZAI_CLS_PRIOR_PPO` | 2 | ppo_root/ppo_all 的 teacher | `""` | 路径 | ✅ | 加载 | `sparse_ucb.py:403`；`cls_prior.py:71` | |
| `AZAI_CLS_PRIOR_PLY` | 2 | ppo_root 的深度上限 | `0`（只有根） | int | ✅ | 线性 | `cls_prior.py:72` | 间接读（`ENV_PLY` 常量） |
| `AZAI_CLS_PRIOR_DEVICE` | 2 | 类先验设备 | `cpu` | `cpu`/`cuda` | ✅ | GPU 可用 | `cls_prior.py:73` | 间接读；**另一个 `AZAI_DEVICE` 是死参数，别混** |
| `AZAI_QMLP_CKPT` | 2 | 叶子 Q-MLP 权重 | `checkpoints/qmlp_leaf_stats42_search.pt` | 路径 | ✅ | +1 次小 forward/动作节点 | `sparse_ucb.py:397` | 从未被设过 |
| `AZAI_QMLP_LEAF_K` | 2 | 叶子 Q-MLP 的 λ | `0` | float | ✅ | λ≠0 才有成本 | `sparse_ucb.py`（`qmlp_leaf.py`） | λ=0.5 显著负（−10.9±4.4） |
| `AZAI_LEAF_COIN_ALPHA` | 2 | 叶子上"金币"项系数 | `0` | float | ✅ | 无 | `flat_rollout_greedy.py:217` | |
| `AZAI_LEAF_COIN_MODE` | 2 | 金币项形态 | `linear` | `linear`/… | ✅ | 无 | `flat_rollout_greedy.py:220` | |
| `AZAI_LEAF_ANT_K` | 2 | 叶子上"蚂蚁"项系数 | `0` | float | ✅ | 无 | `flat_rollout_greedy.py:227` | 0.144 是 **0.0%（0-16）** 的灾难值 |
| `AZAI_LEAF_HP_K` | 2 | 叶子上 hp 项系数 | `0` | float | ✅ | 无 | `flat_rollout_greedy.py:228` | |
| `AZAI_ROLLOUT_SAMPLES` | 2 | rollout 采样数（旧） | `0` | int | ✅ | 线性 | `flat_rollout_greedy.py:38` | 0=不启用 |

### 2.6 规则闸门 / 注入 / 只保留额外候选

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_ALWAYS_HOLD` | 1 | HOLD 恒为候选（消融臂） | `0` | 0/1 | ✅ | 小 | `bridge:2599` | **unified 下被忽略**（`bridge:1420`） |
| `AZAI_UPG_BUNDLES` | 1 | 每回合塞最多 N 条升级候选 | `0` | int | ✅ | 小 | `bridge:2428` | **不是** `MC_UPG`（那个绕过评估器）；unified 下被忽略 |
| `AZAI_NO_DOWNGRADE` | 1 | 禁降级（bridge 侧） | `0` | 0/1 | ✅ | 无 | `bridge:2824` | 与 `MC_NODOWN`（MC 菜单侧）不同层 |
| `AZAI_BUILD_MIN_COINS` | 1 | 建塔金币门槛 | `0` | int | ✅ | 无 | `bridge:2853` | 规则层硬闸，会改变动作分布 |
| `AZAI_LIGHT_MIN_COINS` | 1 | 闪电金币门槛 | `0` | int | ✅ | 无 | `bridge:2841` | 同上 |
| `AZAI_BAN_OPS` | 1 | 禁掉的 op_type | `""` | 逗号 int | ✅ | 无 | `bridge:2864` | 与 `BAN_CLASSES` 不同层 |
| `AZAI_FORCE_UPG` | 1 | 强制升级 | `0` | int | ✅ | 无 | `bridge:2717,2722,2733` | 诊断臂 |
| `AZAI_FORCE_SALVAGE_LIGHT` | 1 | 强制拆塔（闪电拆） | `0` | 0/1/2 | ✅ | 无 | `bridge:2746,2777` | **2 = 更强的强制**；对稀疏 UCB 掉 12.5pp（§4） |
| `AZAI_PROBE_UPG` | 诊断 | 升级选择探针 | `0` | 0/1 | ✅ | 日志 | `bridge:2668` | |
| `AZAI_ORACLE_INJECT` | 1 | 外部 AI 动作注入（A 会话） | `""` | 可执行路径 | ✅ | **每回合一次跨进程查询**（10-20 s 超时） | `bridge:1664` | 路径必须是 **Windows 绝对路径**（`D:/…`）否则静默不启用（`_us_vs_external.sh:55-58`） |
| `AZAI_ORACLE_INJECT_B` | 1 | 第二个注入会话（B） | `""` | 路径 | ✅ | 同上 | `bridge:1995` | E4 里 A=冠军、B=亚军 |
| `AZAI_ORACLE_TIMEOUT` | 1 | 单次读包超时 (s) | `10`（`bridge:1672`）/ `20`（`:2001` 转给 B） | float | ✅ | 直接决定单步墙钟上限 | `bridge:1672` | 冠军用 20、亚军 15 |
| `AZAI_ORACLE_TIMEOUT_B` | 1 | B 会话超时 | 继承 A | float | ✅ | 同上 | `bridge:2001` | `None` 时回落到 A |
| `AZAI_ORACLE_MODE` | 1 | 注入模式 | `""` | 见代码 | ✅ | 无 | `bridge:509` | 只用于子进程 env 覆写 |
| `AZAI_ORACLE_EXTRA_ENV` | 1 | 给 oracle 子进程的额外 env | `""` | `K=V;K=V` | ✅ | 无 | `bridge:503` | |
| `AZAI_ORACLE_SKIP_HOLD` | 1 | oracle 给 HOLD 时不注入 | `0` | 0/1 | ✅ | 无 | `bridge:1687` | |
| `AZAI_ORACLE_SKIP_HOLD_B` | 1 | 同上（B） | 继承 A | 0/1 | ✅ | 无 | `bridge:2016` | |
| `AZAI_ORACLE_REBUILD_MAX` | 1 | oracle 重建次数上限 | `6` | int | ✅ | 每次重建 ~秒级 | `bridge:1676,1679` | 亚军 exe 会**杀完重启**（反调试）⇒ 这个必须 >0 |
| `AZAI_ORACLE_REBUILD_MAX_B` | 1 | 同上（B） | 继承 A | int | ✅ | 同上 | `bridge:2006` | |
| `AZAI_ORACLE_RESTART_EVERY` | 1 | 每 N 回合主动重启 oracle | `0` | int | ✅ | 重启开销 | `bridge:1681` | 0=不主动重启 |
| `AZAI_ORACLE_RESTART_EVERY_B` | 1 | 同上（B） | 继承 A | int | ✅ | 同上 | `bridge:2011` | |
| `AZAI_ORACLE_DEBUG` | 诊断 | oracle 调试日志 | `0` | 0/1 | ✅ | 日志 | `bridge:979,1033,1743,2042` | |
| `AZAI_ORACLE_VERBOSE` | 诊断 | oracle 逐回合日志 | `0` | 0/1 | ✅ | 日志 | `bridge:1897,2141` | |
| `AZAI_ORACLE_PLACEBO` | 1 | 安慰剂臂（注入噪声动作） | `0` | 0/1 | ✅ | 与注入同价 | `bridge:1697,1700` | 用来测"注入本身的成本" |
| `AZAI_ORACLE_PLACEBO_HOLD_P` | 1 | 安慰剂给 HOLD 的概率 | `0` | float | ✅ | 无 | `bridge:1703` | |
| `AZAI_PLACEBO_VERBOSE` | 诊断 | 安慰剂日志 | `0` | 0/1 | ✅ | 日志 | `bridge:1800` | |
| `AZAI_ONLY_EXTRA` | 1 | **候选集只保留额外候选** | `0` | 0/1 | ✅ | 无（更便宜，候选变少） | `bridge:1426,2348` | **与 `CAND_MODE=unified*` 冲突**（`bridge:1426-1427`：会丢掉 unified 候选） |
| `AZAI_ONLY_EXTRA_RANDOM` | 1 | 额外候选里随机挑（不看分） | `0` | 0/1 | ✅ | 无 | `bridge:2349` | 隐含 `ONLY_EXTRA=1` |
| `AZAI_ONLY_EXTRA_SEED` | 1 | 上面随机流的种子 | `None`→`FLAT_SEED` | int | ✅ | 无 | `bridge:2362` | |

### 2.7 dump / 诊断

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `AZAI_DUMP_RAW_DIR` | 诊断 | 裸观测 `.bin` dump 目录 | `""` | 路径 | ✅ | 每次决策一次写盘 | `bridge:1571` | **边打边追加**（收尾写会被 bridge 硬杀，`bridge:111-116`） |
| `AZAI_AZ_DUMP` | 诊断 | AZ 软策略 jsonl dump 目录 | `""` | 路径 | ✅ | 写盘 | `bridge:229` | 与 `.bin` 按 (seed,player,n) 对齐 |
| `AZAI_AZ_DUMP_RAW` | 诊断 | 在 jsonl 里附原始局面 | `0` | 0/1 | ✅ | jsonl 变大 | `bridge:260` | |
| `AZAI_DUMP_QUIET` | 诊断 | 附 `quiet_value` 标签 | `0` | 0/1 | ✅ | **每决策一次完整 rollout**（贵） | `bridge:278` | 用 `AZAI_MC_HORIZON`=256 的默认值（`:282`） |
| `AZAI_CAND_VERBOSE` | 诊断 | 逐回合打实际发出的 op | `0` | 0/1 | ✅ | 日志 | `bridge:322,1433`；`flat_rollout_greedy.py:156`；`az_selfplay.py:874` | **模块级读一次**；统一候选 A/B 的"行为差异"全靠它 |
| `AZAI_TIMING` | 诊断 | 计时 | `0` | 0/1 | ✅ | 无 | `timing.py`（`bridge:2799`） | |
| `AZAI_TIMING_FILE` | 诊断 | 计时输出文件 | `""` | 路径 | ✅ | 写盘 | `timing.py` | |
| `AZAI_TIMING_EVERY` | 诊断 | 每 N 决策打一次计时 | `25` | int | ✅ | 日志 | `bridge:2978` | |
| `AZAI_SLOW_DECISION_SEC` | 诊断 | "慢决策"阈值（只影响计数） | `20` | 秒 | ✅ | 无 | `bridge:2967` | 规则硬约束是 10 s/步，日志另有常驻 `dec_ge10/20/30`（`bridge:315-319`） |

### 2.8 驱动侧（`MVS_*` / `LADDER_*` / `DSH_PROGRESS_*`）

> 这些**不进 AI 进程的搜索逻辑**，只控制"怎么跑一局、日志写哪、超时多久"。

| 变量 | 阶段 | 作用 | 默认值 | 合法取值 | 真被读 | 成本影响 | 读点 | 陷阱 |
|---|---|---|---|---|---|---|---|---|
| `MVS_TIMEOUT_SECONDS` | 驱动 | **单次读包**超时（卡死检测），不是每步预算 | `300` | 秒 | ✅ | 超时 ⇒ 该局 `verdict=timeout` | `match_via_sdk.py:132` | 冠军/慢 AI 要放到 1800；**改了不影响判词，只影响"多久放弃"** |
| `LADDER_TIMEOUT` | 驱动 | **单局墙钟**上限 | `7200` | 秒 | ✅ | 超时 ⇒ `verdict=timeout_hard` | `_tmp_ladder.py:61` | 冠军批次放到 10800/21600；我们自己的搜索是预算制、不吃墙钟 |
| `LADDER_EXTRA_ARGS` | 驱动 | 传给 `_tmp_ladder.py` 的附加参数 | 空（多数脚本默认 `--retry-invalid 2 --final-sweep --watchdog-stall-min 90`） | 字符串 | ✅ | 重试=多跑 | `_us_vs_external.sh:371` | 不设 ⇒ 无效局不重跑，读数里混进 timeout |
| `LADDER_SH` | 驱动 | **脚本内部变量**（后台实验 shell 的 pid），不是配置 | — | — | ⚠️ | 无 | `_oracle_kill_rebuild_test.sh:38` | 别在外部设它 |
| `MVS_STDERR_SUFFIX` | 驱动 | `=1` ⇒ stderr 文件名加 `DSH_PROGRESS_SUFFIX` | 空（关） | 1 | ✅ | 无 | `match_via_sdk.py:697` | **并发/同 seed 两座位必须开**，否则同名覆盖、历史读数被误读 |
| `DSH_PROGRESS_SUFFIX` | 驱动 | 上面那个后缀内容 | `""` | 字符串 | ✅ | 无 | `match_via_sdk.py:687,697` | 每个脚本自己设 |
| `DSH_PROGRESS_TAG` | 驱动 | 进度日志标签 | `match` | 字符串 | ✅ | 无 | `match_via_sdk.py:685` | |
| `MVS_MAGICA_DLL_DIR` | 驱动 | magica 的 DLL 目录 | `""` | 路径 | ✅ | 无 | `match_via_sdk.py:67` | 只对冠军（magica）需要 |
| `MVS_FAULTHANDLER` | 驱动 | 子进程开 faulthandler | `""` | 1 | ✅ | 无 | `match_via_sdk.py:589` | 排查 native crash 用 |
| `MVS_RAW_STATE_DIR` | 诊断 | dump 原始局面 | `""` | 路径 | ✅ | 写盘 | `match_via_sdk.py:735` | |
| `MVS_RUNNERUP_DEBUG` | 诊断 | 亚军 oracle 调试级别 | `summary` | `summary`/… | ✅ | 日志 | `match_via_sdk.py:707` | |
| `MVS_RUNNERUP_VALUE_DUMP` | 诊断 | 亚军价值 dump 路径 | `""` | 路径 | ✅ | 写盘 | `match_via_sdk.py:710` | |
| `MVS_RUNNERUP_VALUE_STRIDE` | 诊断 | 上面 dump 的采样间隔 | `500` | int | ✅ | 写盘量 | `match_via_sdk.py:717` | |
| `AZAI_COLD_ILLEGAL` | 驱动 | 非法 op 的严格/宽松口径 | `""` | 路径/标志 | ✅ | 无 | `match_via_sdk.py:187` | 影响"非法算不算负" |
| `AZAI_DUMP_ROUND` | 诊断 | 只 dump 指定回合 | `""` | int | ✅ | 写盘量 | `match_via_sdk.py:154` | |
| `PATH` | 驱动 | 子进程查找 | `""` | — | ✅ | 无 | `match_via_sdk.py:75` | 只做拼接 |

### 2.9 ⚠️ 死参数 / 假活参数总表（**最重要的一节**）

| 类别 | 变量 | 症状 | 证据 |
|---|---|---|---|
| ❌ **真死**（配了完全没人读） | `AZAI_DEVICE` | 文件头 docstring 写着 `AZAI_DEVICE(cpu|auto)`，**全仓库没有任何读取点**；只有 `probe_e3_zero_impact.py:53` 在设它 | `az_bridge_ai.py:29` 是唯一"定义"；AST 扫描 0 命中 |
| ❌ **真死** | `AZAI_SPARSE_UCB_HORIZON` | 两个脚本在设（`analyze_q_vs_real16.py:231`、`train_td_residual_mlp.py:143`），`sparse_ucb.py` **一个字都没读** ⇒ 想控稀疏 rollout 长度得用 `AZAI_SPARSE_UCB_ROUNDS` / `AZAI_FLAT_ROLLOUTS` | `grep AZAI_SPARSE_UCB_HORIZON code/` 只有 setter |
| ⚠️ **假活**（读了但默认路径不执行） | `AZAI_TCLASS` | `pos-only` 下类被钉死 ⇒ 类温度采样整段不执行，**逐位不变**（连 `n_cand` 直方图每格都一样） | `docs/why_effective_candidates_collapse_20261028.md:155-167`、`docs/pin_stage1_bug_chain_20261119.md:311` |
| ⚠️ **假活** | `AZAI_SKIP1` | 唯一消费者 `bundle_mcts.py:1163` 在 `BundleMCTS.search()` 里，而 **flat 不调用它** ⇒ 单候选时照样烧 1×64×16 = 1024 回合 | `docs/why_effective_candidates_collapse_20261028.md:192-194`、`docs/why_no_upgrade_20261028.md:157` |
| ⚠️ **假活** | `AZAI_MC_TOPK` / `AZAI_MC_TOP2` / `AZAI_MC_M4` | 被 `MC_CELLS>0` 的 elif 链吞掉（现役 BASE 是 `MC_CELLS=4`） | `bundle_mcts.py:743,763,776,787-790` |
| ⚠️ **假活** | `AZAI_MC_MARGIN` | `0` ⇒ `mc_quiet.py:261` 的整段不执行（`if margin_gate and > 0`） | `mc_quiet.py:261-264` |
| ⚠️ **假活（模式专属）** | `AZAI_ITERS` / `AZAI_DEPTH` / `AZAI_C_PUCT` / `AZAI_TCLASS` / `AZAI_TPOS` / `AZAI_SAMPLE_MULT` / `AZAI_VISIT_RANK` / `AZAI_SKIP1` | 都只对 `BundleMCTS` 的树逻辑有意义；`AZAI_SEARCH=flat` 时**预算与选择完全由 `AZAI_FLAT_*` 决定** | `flat_rollout_greedy.py:868-1049` |
| ⚠️ **模式专属** | `AZAI_QNET_CLASS_PRIOR` / `AZAI_QNET_S1_MIX` / `AZAI_CAND_*` / `AZAI_PIN_INJECT` | 只在 `CAND_MODE=unified*` 被消费 | `unified_cand.py`、`bridge:1420-1425` |

---

## §3 模式组合矩阵

### 3.1 `AZAI_SEARCH` × `AZAI_CAND_MODE`（**这是最容易配错的一对**）

| SEARCH \ CAND_MODE | `pin`（默认） | `unified` / `shape_pin` / `unified_noupg` / `unified_single` |
|---|---|---|
| **`flat`** ✅ | **现役 BASE**。阶段 1 = pin（MC 仲裁定类 + 类内采样），阶段 2 = flat rollout。历史上所有 A4/L4/P1 都在这一格 | **唯一合法的 unified 组合**。阶段 1 = 类 UCB bandit + 位置游标；阶段 2 = flat 原样 |
| **`unified`（搜索器）** | 有意义但**无任何对局读数**（死支，§7） | ❌ **静默降级**：`bridge:1406-1410` 把 CAND_MODE 打回 `pin`，只打一行 `[cand] ⚠️`。你以为在测 unified 候选，其实在跑 pin |
| **`mcts`（默认！）** | 有意义：完整 BundleMCTS 树（A1/A2，0.656/0.672） | ❌ **同上静默降级**（最常见事故：抄了 unified 串但漏了 `AZAI_SEARCH=flat`） |
| 其它任意字符串 | 静默落 `BundleMCTS`（= mcts） | 同左 |

### 3.2 `AZAI_POSPIN` × `AZAI_SEARCH`

| POSPIN | 与 `flat` 组合 | 与 `mcts` 组合 | 备注 |
|---|---|---|---|
| `argmax` | ✅ 有意义（早期 A0/A1 口径） | ✅ 有意义 | 类 = 每头 logits argmax |
| `mc_quiet` | ✅ **现役 BASE** | ✅（但每节点仲裁 ⇒ 极慢，除非 `MC_ROOTONLY=1`） | |
| `mc_light` | ✅（M6 口径，`MC_EVERY=4/5`） | ✅ | |
| `playable` / `masked` / `reserve` / `reserve_up` | ✅ 有意义 | ✅ | 诊断臂，多为历史 |
| **`ppo`** | ✅ **M30 新路径**（阶段 1 由 PPO 类先验菜单接管） | ✅ | ⚠️ 内部把 `pos_pin` 改回 `argmax`（`bridge:1287`）⇒ **`MC_*` 全部失效**；`candidate_fn` 与 `AZAI_MENU3` 抢同一个钩子 |

### 3.3 有效 / 无效 / 互斥/冲突 三类清单

**有效的（历史上真的跑过、有读数）**
1. `flat` + `pin` + `pospin=mc_quiet` + `MC_ROOTONLY=1` + `MC_CELLS=4` + `MC_SCORE=net` → 现役 BASE（§4.1）
2. `flat` + `pin` + `pospin=mc_quiet` + `MC_HORIZON=256` + `K=24` + `CELLS=0` + `ROLLOUT_MODE=idle` → A4/V1（对 `rv4_pkg` 63-1-0）
3. `flat` + `unified*` + `FLAT_SPARSE_UCB=1`（±`SPARSE_UCB_PERDECISION=1`）→ P1/L4 系列（§4.3/§4.4）
4. `mcts` + `pin` → A1/A2（0.656/0.672，已被 flat 取代）
5. `flat` + `pin` + `ORACLE_INJECT*` / `ONLY_EXTRA*` → E1/E2/E3/E4/E4R（`_us_vs_external.sh`）

**无效 / 等价（配了读数不变 —— 别浪费一次 A/B）**

| 组合 | 为什么无效 | 证据 |
|---|---|---|
| 任何 + `AZAI_TCLASS` 变化（`MODE=pos-only`） | 类被钉死，类温度不参与 | `pin_stage1_bug_chain:311` |
| `SEARCH=flat` + `AZAI_SKIP1=1` | 无人消费 | `why_no_upgrade_20261028.md:157` |
| `MC_CELLS>0` + `MC_TOPK/TOP2/M4` | elif 链吞掉 | `bundle_mcts.py:743-790` |
| `MC_MARGIN=0`（默认） | 门控整段不执行 | `mc_quiet.py:261` |
| `SEARCH=flat` + `AZAI_ITERS/AZAI_DEPTH` | flat 不建树 | `flat_rollout_greedy.py:868-1049` |
| `CAND_MODE=pin` + `AZAI_CAND_*` / `QNET_CLASS_PRIOR` / `QNET_S1_MIX` / `PIN_INJECT` | 只有 unified 生成器读它们 | `bridge:1420-1425` |
| `AZAI_FLAT_SPARSE_UCB=0` + 任何 `AZAI_SPARSE_UCB_*` | 稀疏树根本没建 | `flat_rollout_greedy.py:805` |
| `AZAI_DEVICE=…`（任何值） | **没人读** | §2.9 |
| `AZAI_SPARSE_UCB_HORIZON=…` | **没人读** | §2.9 |
| `AZAI_ONLY_EXTRA=0` + `AZAI_ONLY_EXTRA_SEED` | 随机流没建 | `bridge:2348-2362` |

**互斥 / 冲突（会 crash、或静默失效一边）**

| 组合 | 后果 | 证据 |
|---|---|---|
| `CAND_MODE=unified*` + `SEARCH≠flat` | **静默降级成 pin**（不 crash，只一行日志） | `bridge:1406-1410` |
| `CAND_MODE=unified*` + `AZAI_ONLY_EXTRA=1` | **unified 候选被整批丢掉**（候选集=只有额外候选） | `bridge:1426-1427` |
| `CAND_MODE=unified*` + `PIN_K` / `ALWAYS_HOLD` / `MC_UPG` / `MC_CELLS` / `UPG_BUNDLES` | **这些补丁全部不再生效**（unified 独占候选生成） | `bridge:1420-1425` |
| `POSPIN=ppo` + `AZAI_MENU3=1` | 两者抢同一个 `candidate_fn`，**ppo 优先**（`MENU3` 静默失效） | `bridge:1368-1369` |
| `POSPIN=ppo` + 任何 `AZAI_MC_*` | `pos_pin` 被改回 `argmax` ⇒ MC 整段不执行 | `bridge:1287` |
| `ORACLE_INJECT` + `ONLY_EXTRA_RANDOM` | 后者不看分 ⇒ 注入的动作虽有评估但选择随机 | `bridge:2349` |
| `ORACLE_INJECT` 路径给成 git-bash `/d/...` 形态 | `Path.is_absolute()` 判 False ⇒ 拼成 `<repo>/d/...` ⇒ Popen `FileNotFoundError` ⇒ **注入整局静默不启用** | `_us_vs_external.sh:55-58` |
| `MVS_STDERR_SUFFIX` 未设 + 同 seed 两座位并发 | stderr **同名互相覆盖**（读数被误读） | `match_via_sdk.py:691-697` |

---

### 3.5 迭代史：每个模式**当初是为什么被加进来的**

> 目的：看到一堆开关时不只知道"它能配什么"，还知道"**它当年想解决什么问题、后来怎么被判**"。
> 时间取自 `git log` 的首次提交日 / 文档日期；**"动机未记录"= 我在仓库里没找到作者写明的原因，不编**。

| 时间 | 当时的动机（尽量引原文） | 具体做法（新增了什么） | 结果（对谁 / 多少局） | 判定 | 现状 |
|---|---|---|---|---|---|
| **2026-10-06** | **类决策受制于叶评价**：价值网**看不到动作**（类级 adv ~80% 并列）；换视野改行为但"128 局验收 **−7.0pp** ⇒ 学出来的叶评价这条路走不通"（`prereg_20261006_mc_class.md:5-8`） | 新增 `mc_class.py` / `pos_pin=mc_light`：对每个候选类**克隆局面 → 打这一手 → 双方贪心打到底**，用**终局 HP 差**选类（`prereg_20261006_mc_class.md:10-11`） | 验收基线 A1 `0.5312`；M6 用 8 局（`prereg:17,22`） | 有效（方向） | 保留；被下一步的 `mc_quiet` 取代（贪心太慢且会崩） |
| **2026-10-06/07** | M6 的"贪心打到底"**在确定性局面下原生崩溃**（128 局里 **32% INVALID**）⇒ 换成"只打候选那一手、之后谁都不出招地推进到终局"，成本降到 **~0.3-0.5 s/候选** ⇒ **每个回合都能比**（`bundle_mcts.py:709-713` 原文注释） | 新增 `mc_quiet.py`、`pos_pin=mc_quiet`、`AZAI_MC_HORIZON/AZAI_MC_EVERY/AZAI_MC_ROOTONLY` | 类维价值 **+64.9pp**（`MC_EVERY=100000` ⇒ p̂ `0.0312` vs `0.6797`）、位置维 +13.3pp（`actionnet_retrain_summary.md:341-344`） | 有效（价值层面） | **现役阶段 1 主力**（`AZAI_POSPIN=mc_quiet`） |
| **2026-10-07** | "现有菜单的经济候选**实际上永远是类 0 或类 16**（跨类 map 最大值不可比），导致我们只会'铺一级塔 + 反复降级'、**从不升级**（对手 9.4 次升级/局）"（`bundle_mcts.py:764-766`） | `AZAI_MC_TOPK` / `MC_TOP2` / `MC_M4` / `MC_UPG` 菜单加宽 | 均被后续的 `MC_CELLS` elif 链**吞掉** | 无效（被结构取代） | **保留但不用**（配了也不生效，§5.1-2） |
| **2026-10-21** | 树搜索**每决策 257 次 net_fn、1.95 s 网络时间（占搜索 81.8%）**；想知道"换个更便宜的评估器会不会更好"（`findings_flat_rollout_vs_tree.md:3,16-25`） | 新增 `flat_rollout_greedy.py` + `AZAI_SEARCH=flat`；**候选来源/类判定/值网完全不动，只换"怎么打分"**（同文 `:14-25`） | **100 局同种子镜像 86W-14L = 86.0%（t≈7.2）击败 M6c-ROOT**，且每决策更便宜（`:9-10`）；vs rule_v4 A4 63-1-0（已打折） | **有效（决定性的）** | **现役阶段 2**。原文档自己留了警告："绝对强度尚未校验，必须先确认 A1 复现 0.7344"（`:12`） |
| **2026-10-22** | 一批**静默 bug** 让"升级从不出现"被误读成"值网不行"：`int('op')` 抛 ValueError 被宽 except 吞 ⇒ `mc_last_explicit` 永远 None ⇒ **升级从落地以来一次都没执行过**（30 个真实中局里升级候选 27 次进菜单、中位排名 2.0、被选中 0 次） | 修 `bundle_mcts.py` 的候选解析顺序 + `_ccls` 赋值；`[x][y]` 轴转置修复 | 修复后才轮到"候选生成"背锅（见下条） | 有效（修 bug） | 已修，但**留下了"pin 很强"的错误印象**（见 2026-11-19 那条） |
| **2026-10-28** | "现役把 **48 束钉在一个类**上，78% 回合钉成 HOLD、`n_cand==1` 占 **82.3%**"⇒ 搜索**没有选择余地**（`why_effective_candidates_collapse_20261028.md`） | `AZAI_PIN_K=K`（把 720 次采样轮流分给 K 个类，**pinned 本身不动**）；`AZAI_UPG_BUNDLES`（升级候选进束、与网络候选同台被 flat 打分） | PIN_K=2 把 `n_cand==1` 从 **82.3%→0.7%**、中位 **1→14**；但 **A/B 因机器待机误判"卡死"而中止 ⇒ 无结论性读数**（`pin_k2_ab_20261028.md`） | **未验证**（不是"无效"） | 保留但不用（默认 0） |
| **2026-10-28** | 要分离"**候选生成不行**"还是"**评估器不行**"：给评估器两个**外部强 AI 的动作**当候选，它能不能挑对？（`_us_vs_external.sh:2-9`、`us_vs_champion_20261028.md`） | `AZAI_ORACLE_INJECT(_B)`（跨进程问冠军/亚军动作）+ `AZAI_ONLY_EXTRA(_RANDOM)`（候选集只保留额外候选 / 随机挑） | E4/E4R 批次；`nonhold_inject_ab_20261029.md`：补 HOLD + 注入亚军非HOLD = 45.8%，配对 **+29.2pp**（p=0.039） | 有效（作为诊断手段） | **保留**（这是"评估器够用、候选生成不行"的判决性证据来源） |
| **2026-10-29/30** | 由上一行直接推出：既然"评估器够用"，那**正解是换候选生成**——"把候选生成从『先钉一个类（`pinned=[_ccls]*3`）』改成『从 `action_map` 全图**跨类×位置**取 top-k』，评估器完全不动"（`unified_cand_design_20261029.md:9,11-17`） | 新增 `unified_cand.py`（类 UCB bandit + 位置游标）、`AZAI_CAND_MODE=unified`、`make_unified_searcher_class()` | **打不过 pin**：`shape_pin` vs pin **1W-15L（6.25%）**、`unified_noupg` vs pin **0%**、各先验臂 **0-4 全负**（`shape_pin_mode_20261102.md:104`、`noupg_mode_20261102.md:55`） | **被推翻**（结构上更好、战绩更差） | **保留但不用**（默认 `pin`）；后续只作为调试/对照臂 |
| **2026-11-01/07** | 闪电**"5.7% 进了 top-k 却被 s2 压下去"**，怀疑"闪电候选被采样得太少" ⇒ 先做了"只许闪电/HOLD"的硬编码（`CAND_LIGHT_HOLD_ONLY`），再改成给网络喂特征（`lightning_candidate_sampling_20261102.md:3`、`fireable_features_20261107.md:5-7`） | `AZAI_CAND_LIGHT_HOLD_ONLY=1`（硬规则）→ 后来被 `AZAI_FEAT_FIREABLE`（24 个动作类各一个"能不能执行"输入位，让值网自己学）替代（`fireable_features_20261107.md:5-11`） | 猜想先被否："闪电类采样并不少… s2 低分的主因是值网在 16 回合叶子上偏好『持久资产』胜过『一次性伤害』"（同文 `:5`）；fireable 值网在稀疏 UCB 上 **31.2%（−6.00±1.83 显著负）** | 硬规则=**无效**；fireable=**在稀疏 UCB 上更差** | `CAND_LIGHT_HOLD_ONLY` 保留但不用；`FEAT_FIREABLE` 保留（PPO 侧仍用 66 维） |
| **2026-11-05/06** | 之前 `AZAI_FORCE_SALVAGE_LIGHT=1` 有**实验设计缺陷**：它不只强制拆塔，还**强制在第一个高地格放闪电**（`HIGHLAND_CELLS[0]`，**跳过搜索**）⇒ `0-16 / Δhp −21.2` 这个结论可能被"闪电放在任意位置"污染（`plan_force_salvage_only_20261105.md:3-8`） | `=2`（新）：**只强制拆塔**（出 90 金币）、**不放闪电**、返回降级 op ⇒ 下一回合金币≥90、cd 从 0 起，**闪电位置交给搜索决定** | 稀疏 UCB 上三档同向：`FORCE_SALVAGE_LIGHT=2` 让稀疏 UCB 相对 flat 掉 **≈12.5pp**（`sparse_ucb_version_rank:113-114`） | **无效/有害**（对稀疏 UCB） | 保留但不用（默认 0） |
| **2026-11-07** | 阶段 2 flat rollout 是"候选 → 16 回合**对手随机 churn** → V 网叶子"，而随机 churn **有偏且低信息**（"对手随机"不真实、"我方 idle"看不到后续决策、**16 回合会把一次性效果稀释**——闪电清场被"敌蚁 1:1 补回"）。想用**子树累积的动作价值 W/N** 替代"随机 churn 的叶子值"（`plan_sparse_ucb_rollout_20261107.md:3-16`） | 新增 `sparse_ucb.py` `SparseUcbTree` + `AZAI_FLAT_SPARSE_UCB=1`（**v1 per-candidate：每个候选各一棵树**，N=`FLAT_ROLLOUTS`）+ 16 个 `AZAI_SPARSE_UCB_*` 旋钮 | 打 pin **8-8 = 50.0%**（Δhp −2.31±3.02，t95 含 0），同批 **flat 75.0%** ⇒ **差 25pp**；v1 阶梯内部 50%→31.2%（`sparse_ucb_version_rank:58-60,107-111`） | **被推翻**（对外不如 flat） | 保留但不用（默认 0） |
| **2026-11-08** | v1 的"每个候选各一棵树"**浪费预算**（47/48 候选零样本），改成**一棵树跨候选**（根的动作池 = 全部候选，总迭代 = n_cand×64） | `AZAI_SPARSE_UCB_PERDECISION=1`（v2）；后续 v2-impl3/v3 = +P0-1 回合顺序修复 + 未访问写 NaN + 非法 bundle 真校验 + `MINVISIT=1` | 镜像 **11W-5L = 68.8%，Δhp +7.25±2.11（显著）**——**唯一干净的树形态读数**；但**从未在绝对口径下测过**（`sparse_ucb_version_rank:35,43,103,168-180`） | **未验证**（镜像显著、绝对未测） | 保留；**最值得重测的一条**（§4.5） |
| **2026-11-12** | 反事实差分探针测出**闪电的因果贡献 +4.10 HP**（t=19、胜率 +20pp，四重口径稳定），降级 −0.78、其余动作类 0.04~0.5 HP ⇒ 想把"动作价值表"**直接做成叶子系数**（不用 Q 网、不在线算）（`plan_leaf_lightning_k_20261112.md:3-11`） | `AZAI_LEAF_LIGHTNING_K / LEAF_KILL_K / LEAF_COIN_ALPHA / LEAF_TOWER_K / LEAF_ANT_K / LEAF_BUILD_K`（叶子 `v += λ·Σ 路径上该类动作次数`） | `K_KILL=0.01/0.03` 镜像 **62.5%**、三档合并 48 局 **60.4%**（勉强显著）；`LIGHTNING_K=0.20` 59.4%；但 `TOWER_K=−0.05` **12.5%**、`ANT_K=0.144` **0.0%（0-16）**、`QMLP_K=0.5` 31.2%（−10.9±4.4）（`sparse_ucb_version_rank:123-141`） | **部分有效（小系数）/ 大系数有害** | 保留；`KILL_K 0.01~0.03` 是唯一值得留的方向 |
| **2026-11-15** | 现成的 Q 网 `QActionNet` 的 encoder 是 **board CNN**，搜索里"**每动作打一次**"太慢 ⇒ 做一个只吃 `stats42 + action24` 的小 MLP（66→128→128→1，~25k 参数、无 conv），**标签 = 搜索 Q（`leaf_mean`）**（`plan_qmlp_leaf_20261115.md:9-16`） | `qmlp_leaf.py` + `AZAI_QMLP_LEAF_K=λ`、`AZAI_QMLP_CKPT` | λ=0.1 → 59.4%（+1.8）、λ=0.2 → 53.1%、λ=0.3 → 46.9%、λ=0.5 → **31.2%（−10.9 [−15.3,−6.5] 显著负）**（`sparse_ucb_version_rank:128-139`） | **无效**（U 形，右腿显著负） | 保留但不用（λ 默认 0） |
| **2026-11-17** | 位置层**两个落点都不行**：规则建塔/闪电落点 vs 位置网——**规则 67.2% vs 位置网 32.8%（n=256）**（`lightning_s1hp_vs_rule_20261117.md:8` 引 `lightning_landing_net_vs_rule_20261117.md`）⇒ 想要一个**决策时现算、纯 CRN 配对**的打分器：单次 `clone` + 静默推进 H 回合读 `Δhp_us` | 新增 `light_s1hp.py`（`score_cells_s1hp`，H=`AZAI_S1HP_H`=32、top-K=`AZAI_S1HP_TOPK`=24） | **闪电落点**：`s1hp32` **75.0% [69.4,79.9]** 赢规则（n=256，Δhp +7.00±0.78），`s1hp8` 只有 **29.3%** ⇒ **H 太小就废**；**建塔落点** `bs1hp*` 同构结论（`build_s1hp_vs_rule_20261117.md`） | **有效（对规则基线）** | **在用**：PPO 位置层默认 `s1hp`（`ppo_bridge_ai.py:192-193`）；AZ 侧的 `AZAI_POSPIN_PPO_BUILD_SCORE=s1hp` 也用它 |
| **2026-11-17** | `s1hp` 被扩到**拆塔(16)/升级(1-15)**（M27/M28）：既然闪电/建塔能用"现算 Δhp"打，这两个也该能 | `AZAI_PPO_V3_POS_SOURCE_DOWNGRADE/UPGRADE=s1hp` + catalog 平局键开关（`CATALOG_TIEBREAK`） | **拆塔 s1hp 显著更差**（配对 **DiD −3.00 ± 1.14** hp，胜率 40.6% vs 60.9%）；**升级零效应**（DiD −0.45±0.40，升级率 0.56→1.01/100 决策但等级分布不变）（`ppo_v3_pos_downgrade_upgrade_20261120.md:9-11,220-221`） | **两维都否** | 保留但不用 |
| **2026-11-19** | 用户问"pin 那个搜索为什么这么好使" ⇒ 做**因果链考古** | 结论：**`pin` 的"效果好"里有一大块是 bug 叠加**，不是搜索本身强（`pin_stage1_bug_chain_20261119.md:1,328-437`）：主链 = ①MC 把 78% 决策钉成 HOLD（空束 ⇒ `n_cand=1`）②HOLD 束解出空 op ⇒ 表现得"会攒钱、忍得住" ③`SKIP1` 在 flat 下不生效 ⇒ 那 1 条候选照样烧满 1024 回合 | 无新代码（纯考古）；产出一张"别再读错"的证伪表（同文 `:459-499`） | "搜索的增益 100% 在位置轴"**是在类头坍缩制度下测的结论**，不能当通用结论（同文 `:404-437`） | **推翻旧结论** | 文档已固化；**读旧文档必须避开 F1-F10**（同文 §4） |
| **2026-11-19/20** | PPO 已经是"网络侧最强口径"（`ppo_v3_m5_long/iter0200.pt` 对 rule_v4 **84.4% / Δhp +8.78**，24 局 paired），而"纯网络历史最好 43-47%、pin+flat 100%" ⇒ 想把**PPO 策略当搜索的先验**（`plan_hybrid_policy_search_20261119.md:3-5`） | `AZAI_POSPIN=ppo` + `pos_menu_ppo.py`（`make_ppo_menu_fn` 接管 `candidate_fn`，**阶段 2 一行不动**）；`AZAI_POSPIN_PPO_{CKPT,TOPK,KPOS,BUILD_SCORE}` | **尚未有对局读数**；⚠️ 这套代码**当前还没入库**（`pos_menu_ppo.py` 未跟踪、`az_bridge_ai.py` 有 23 行未提交） | **未验证** | 新路径（**工作区专属**）；试的时候记得 §3.1 的坑：`POSPIN=ppo` 会把 `pos_pin` 改回 `argmax` ⇒ 所有 `MC_*` 失效 |

**读这张表的三个提醒**

1. **"有效"几乎都是对某个特定基线说的**：`flat` 是对 M6c-ROOT、`s1hp` 是对**规则/位置网**、`mc_quiet` 是"价值层面"而不是胜率。别把 A 的相对结论直接套到 B 上。
2. **两次"结构上更对、战绩更差"**：`unified` 候选生成（跨类×位置 top-k 明显更对，但 6.25%）、`sparse UCB`（用树累积价值明显更对，但 50% vs 75%）。→ 在这套引擎里，**"结构更对"不等于"更强"**，必须打出来。
3. **动机文档常常自带打折声明**（例如 `findings_flat_rollout_vs_tree.md:12` 自己写"绝对强度尚未校验"）。抄结论时**连打折一起抄**。

---

## §4 历史上验证过的好配置（防丢失）

**可信度分层**（沿用 `docs/sparse_ucb_version_rank_20261119.md:10-26`）
- **A 层**：打外部对手、n ≥ 16 ⇒ 可当依据
- **B 层**：镜像（我方 vs 我方）n ≥ 16 ⇒ 只能读方向，会**低估**劣势（同配置镜像只差 6pp，打 pin 却差 25pp）
- **C 层**：n < 16 或被原文档自己打折 ⇒ 不可采信

### 4.1 ⭐ 现役 BASE（默认推荐）—— A 层

**名字**：`V2 = pin(MC_EVERY=1/CELLS=4/net) + flat(k48/N64/h16)`
**来源（唯一权威串）**：`code/test_match/_us_vs_external.sh:68`（与 `_inject_vs_runnerup.sh:48` 逐字相同，脚本 `:146-154` 有硬断言）

```bash
AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_PROB_MODE=decay;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53
```

**读数**

| 对手 | 读数 | n | 出处 |
|---|---|---|---|
| 部署 pin（镜像，B 臂） | P1-B **75.0%（12-4）**，Δhp **+9.38 ± 2.02**（t95 不含 0） | 16 | `docs/sparse_ucb_version_rank_20261119.md:60` |
| 亚军本体 `cpp_lure_v4.exe` | **0W-16L = 0.0%**（k48/N64 那批） | 16 | `match_results/ladder_logs/VS_RU_k48rand/`；`find_pin_search_config:218` |
| 亚军本体（同族） | **4W-11L-1INVALID = 26.7%**（有效 4/15） | 16 | `find_pin_search_config:220` |
| runnerup（E1 不注入） | 16 局（含 1 局 aborted） | 16 | `match_results/ladder_logs/INJECT_VS_RU_B/` |
| `rv4_pkg`（Python 重写版） | **93.8%~100%** 档 | 32-64 | `find_pin_search_config:202-211` ⚠️ 已打折 |

**已知局限**
- 对 **`rule_v4`（Python `rv4_pkg`）** 强 ≠ 对**亚军本体**强，两者**量级差 20-25pp**（`find_pin_search_config:222`）
- 阶段 1 的**类轴退化**：78% 决策被钉在 HOLD(23) ⇒ `n_cand==1` 占 **82.3%**、中位 1（`why_effective_candidates_collapse_20261028.md:262`）⇒ **阶段 2 在 4/5 的决策里没有做选择**
- 类头坍缩制度下测的（2026-10 早期）；`AZAI_SKIP1=1` 在这里是**白配**（flat 不生效）
- `MC_SCORE=net` 的分数是**叶值网均值**，不是终局 HP 差 ⇒ 与 A4 的读数不可直接比

### 4.2 A4 / V1（"对 rule_v4 那个 100%"）—— C 层（已打折）

**名字**：`A4 = flat + MC_EVERY=1`（pin 候选 + flat 评估器，**H=256、K=24、CELLS=0、idle 确定性 rollout**）
**来源**：`code/test_match/_ab_2x2.sh:15-20,38`（**逐字核对过脚本**，不是从日志抄的）

```bash
AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_K=24;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_HORIZON=256;AZAI_MC_ROOTONLY=1;AZAI_MC_EVERY=1;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_TRACE=1;AZAI_VERIFY=1
```

⚠️ **这条串里没有任何 `AZAI_FLAT_*`** —— 脚本全靠默认值：
`FLAT_ROLLOUTS=16 / FLAT_HORIZON=64 / FLAT_ROLLOUT_MODE=idle / FLAT_PROB_MODE=const(0.6/3.0) / FLAT_SHARE_PREFIX=0 / FLAT_ROUNDS=39000 / FLAT_SEED=0`。
（早期日志里 `AZAI_CKPT=training_history/vprior/posnet_A_k5_m32.pt` 那个路径**现在已不存在**，
`checkpoints/posnet_A_k5_m32.pt` 才是活的副本 ⇒ 照日志抄会 `FileNotFoundError`。）

**读数**

| 臂 | 读数 | n | 出处 |
|---|---|---|---|
| A4（`every1`） | **63W-1L-0D = 1.000**，终局血差 **+16.23** | 64（seeds 7..38 ×2 座） | `findings_flat_rollout_vs_tree.md:82`、run `20261021_135353_ab_2x2_mc_coverage`、commit `c60c590` |
| A3（`every5`） | 57W-7L = **0.891**（+12.02 hp） | 64 | `findings_flat_rollout_vs_tree.md:81` |
| A1/A2（`mcts`） | 0.656 / 0.672 | 64 各 | 同上 `:79-80` |
| H 扫描（every5 基座） | H=256→0.891、**H=128→0.984**、H=64→0.946、H=32→0.953 | 64/64/56/64 | `_ab_horizon.sh`、`experiment_log.md:11671` |

**已知局限（必须读）**：A4 的 1.000 **已被它自己的内部对打判为"rule_v4 天花板假象"**——
同配置 `every1` vs `every5` 内部对打只有 **34W-30L = 53.1%（不显著）**，Δhp +1.44 CI[−1.0,+3.8]。
原文教训："**所有 vs `rule_v4` 在 0.89 以上的读数都要打折，判别必须用内部对打**"（`findings_flat_rollout_vs_tree.md:98-110`，commit `ceeae5d`）。

#### 4.2b ⭐ §4.1 与 §4.2 的逐项 diff（最常被问的问题）

两者**同源**（同一份 ckpt、同一套 pin 候选、同一个 flat 评估器、`MC_EVERY` 都是 1），差别**只在"MC 怎么打分"和"rollout 怎么跑"两处制度**：

| 维度 | §4.1 现役 BASE（V2，2026-10-28 后） | §4.2 A4（V1，2026-10-21） | 后果 |
|---|---|---|---|
| `AZAI_K` | **48** | **24** | 候选束上限减半 ⇒ 阶段 2 可选项更少 |
| `AZAI_MC_CELLS` | **4** | 不设（=0） | BASE 的 MC 菜单 = `{闪电?}∪{HOLD}∪{经济类×最热4格}∪{经济类×每座塔格}`；A4 只有 `{闪电?, HOLD, 经济类}`，**没有"类×格"** ⇒ A4 结构上不可能表达"选格" |
| `AZAI_MC_SCORE` | **net** | 不设（`""`） | BASE 用**叶值网均值**打分；A4 用**终局 HP 差**（`quiet_value`）。两者分数**不可比** |
| `AZAI_MC_NET_SAMPLES` | 4 | 不设（默认 4，但无意义） | 只在 `MC_SCORE=net` 生效 |
| `AZAI_MC_HORIZON` | **16** | **256** | BASE=每个叶子只推 16 回合（便宜、短视）；A4=推到接近终局（贵、更"真"但更慢） |
| `AZAI_FLAT_ROLLOUTS` | **64** | 不设（默认 **16**） | 每候选 rollout 次数 4× |
| `AZAI_FLAT_HORIZON` | **16** | 不设（默认 **64**） | 单次 rollout 长度 4×（与上一行**恰好反向**，总回合数因此接近） |
| `AZAI_FLAT_ROLLOUT_MODE` | **random** | 不设（默认 **idle**） | BASE=对手随机 churn（测"这一手的抗性"）；A4=**双方都不出招 = 完全确定性** |
| `AZAI_FLAT_PROB_MODE` / `_DECAY_C` | **decay / 1.0** | 不设（**const / 0.6**） | 随机概率随回合衰减（BASE）vs 恒定（A4，但 idle 下不生效） |
| `AZAI_FLAT_SHARE_PREFIX` | **1** | 不设（默认 0） | 前缀树记忆化（BASE 省 21~91%） |
| `AZAI_FLAT_ROUNDS` | **49152** | 不设（默认 39000） | 每决策引擎回合硬预算 |
| `AZAI_FLAT_SEED` | **53** | 不设（默认 **0**） | 随机流种子；53 vs 61 就能挪 10-30pp ⇒ 这一项本身就让两边读数**不可配对** |
| `AZAI_MC_ROOTONLY` | 1 | **1**（脚本设了） | 相同 |
| `AZAI_FLAT_RANDOM_SIDE` / `_BATCH` / `_DECAY_K` | opponent / 32 / 3.0 | 不设（默认同值） | **相同**（A4 靠默认值恰好一致） |
| `AZAI_ITERS` / `DEPTH` / `TCLASS` / `SKIP1` / `TPOS` / `TEMP` / `POSPRIOR` / `MODE` / `POSPIN` / `MC_EVERY` | 256/4/0.5/1/1.0/1e-6/off/pos-only/mc_quiet/1 | 完全相同 | 相同；其中 `ITERS/DEPTH/TCLASS/SKIP1` 在 flat 下**本来就不生效**（§2.9） |
| 成本（实测） | **≈3.1-3.4 s/决策**（49152 回合 + net 打分仲裁 0.33 s） | **≈1-2 s/决策**（`findings_flat_rollout_vs_tree.md:52-58`） | BASE 慢约 2× |

**一句话**：A4 = "**确定性 rollout + 打到终局的 MC 打分 + 少候选**"；BASE = "**对手随机 churn + 16 回合叶值网打分 + 多候选 + 前缀共享 + 固定种子**"。
⇒ **两组读数不在同一制度下**，A4 的 1.000 不能拿来和 BASE 的 75.0%/26.7% 比（§4.1 表）。
要复现 A4 就用 §4.2 那串原样（**别把 BASE 的 `AZAI_FLAT_*` 混进去**，那会变成第三个配置）。

### 4.3 P1 = L4 优化 + 稀疏 UCB v1（打外部的最好稀疏配置）—— A 层

**来源**：`code/test_match/_sparse_ucb_ladder_ab.sh:32,42,59-60,63`

```bash
# BASE = 4.1 的现役串（AZAI_CAND_MODE 默认 pin），再叠：
;AZAI_CAND_MODE=unified_single
;AZAI_FORCE_SALVAGE_LIGHT=2
;AZAI_CAND_LIGHT_HOLD_ONLY=1
;AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt
;AZAI_QNET_S2_MIX=0.3
;AZAI_CAND_VERBOSE=1
;AZAI_FLAT_SPARSE_UCB=1
;AZAI_SPARSE_UCB_DUMP=1
;AZAI_SPARSE_UCB_DUMP_PATH=match_results/sparse_ucb_p1_vs_pin_20261107/dump
;AZAI_SPARSE_UCB_DUMP_CANDS=chosen+hold
```

**读数**

| 臂 | 读数 | n / seeds | 出处 |
|---|---|---|---|
| **P1**（v1） | **8W-0D-8L = 50.0%**，Δhp **−2.31 ± 3.02**（t95 含 0） | 16（seeds 100-107 ×2 座，2026-11-08） | `sparse_ucb_version_rank:58` |
| P2（+`FEAT_FIREABLE=1` + fireable 值网） | 5W-0D-11L = **31.2%**，Δhp −6.00 ± 1.83（**显著更差**） | 16 | 同上 `:59` |
| P1-B（同批 flat 对照） | 12W-0D-4L = **75.0%**，Δhp +9.38 ± 2.02 | 16 | 同上 `:60` |

**已知局限 = 三条，都严重**
1. 稀疏 UCB 在这个口径下**只与 pin 打平**（50%），同批 flat 是 **75%** ⇒ **flat 高 25pp**
2. 座位效应 **+75pp**（A 在 P0 只有 1W-7L=12.5%、在 P1 是 7W-1L=87.5%）⇒ 比"臂间差异"大一个量级
3. 跑在**带 P0-1 回合顺序 bug** 的代码上（修复 commit `5a41dff` 晚于该批 12 小时）⇒ 读数被污染
4. **全部稀疏臂的候选生成都是 `unified*`；"稀疏 UCB + pin 候选"从来没有记录**

### 4.4 L4（v1 阶梯里"最好"的那档）—— B 层

**来源**：`_sparse_ucb_ladder_ab.sh`（L0~L4 阶梯）
`L4 = L3 + AZAI_QNET_S2_MIX=0.3`、`L3 = L2 + AZAI_CAND_LIGHT_HOLD_ONLY=1`、`L2 = L1 + AZAI_FORCE_SALVAGE_LIGHT=2`、`L1 = unified_single (+ 只差 AZAI_FLAT_SPARSE_UCB)`

| 臂 | 镜像胜率 | n | Δhp | 出处 |
|---|---|---|---|---|
| L0（裸 unified） | 50.0% | 16 | +1.81 ± 2.88 | `sparse_ucb_version_rank:108` |
| L1 | 50.0% | 16 | +3.31 ± 4.90 | `:107` |
| L2（+强制拆塔） | **31.2%** | 16 | −5.44 ± 2.71 | `:111` |
| L3 | 37.5% | 16 | −3.81 ± 2.51 | `:110` |
| L4 | 43.8% | 16 | −4.19 ± 2.97 | `:109` |

**已知局限**：原文档自己打折——单档 2SE ≈ ±25pp、Δhp t95 宽 ±6~14，"四档差异都在噪声量级，只能读方向"
（`sparse_ucb_perdecision_ab_20261107.md:25-28`）。合并读法：v1 无强制拆塔 **50.0%**、有强制拆塔 **37.5%**
⇒ `FORCE_SALVAGE_LIGHT=2` 让稀疏 UCB 相对 flat 掉 ≈**12.5pp**（三档同向）。

### 4.5 v2-impl3（per-decision 修复版，"唯一干净镜像"）—— B 层，**从未打过外部对手**

**名字**：`v3 = FLAT_SPARSE_UCB=1 + SPARSE_UCB_PERDECISION=1`（+ 从 v3 起变成默认的 `FIRSTVISIT=1 / ROOT_C_PUCT=2.0 / MINVISIT=1`）

```bash
# 基座 = 4.3 的 P1 串，把 AZAI_FLAT_SPARSE_UCB 之后再加：
;AZAI_SPARSE_UCB_PERDECISION=1
```

**读数**：**11W-5L = 68.8%**，Δhp **+7.25 ± 2.11（显著）**，n=16，2026-11-09，commit `882465b`
（`sparse_ucb_version_rank:103`）

**已知局限**
- **纯镜像**（自己人打自己人）⇒ 按同文档 `:96` 的警告，会**低估**劣势；同族"镜像 68.8% vs 打外部 50%"就是前车之鉴
- `PERDECISION=1` 在历史上**从未在绝对口径下测过**（`sparse_ucb_version_rank:168-180`：9 个带它的驱动脚本全是 `ab_search_modes.py --paired-sides`）
- `PRIOR_MODE=uniform` 也是 68.8%（未修的 v2 上），两者**从未同场对打** ⇒ "v2 最佳组合"是未知

### 4.6 E4 / 只保留额外候选（注入外部动作）—— B 层

**来源**：`code/test_match/_us_vs_external.sh:74`（`E4_ENV`）

```bash
;AZAI_ONLY_EXTRA=1;AZAI_ORACLE_INJECT=$CHAMP;AZAI_ORACLE_TIMEOUT=20;AZAI_ORACLE_INJECT_B=$RU;AZAI_ORACLE_TIMEOUT_B=20
# E4R 再加 ;AZAI_ONLY_EXTRA_RANDOM=1
```

**用法**：`EXP=E4 OPP=champion|runnerup`。读数见 `docs/us_vs_champion_20261028.md:§5`、`docs/e4_only_extra_20261029.md`。
**已知局限**：候选集只剩 2 条（冠军动作 + 亚军动作），阶段 1 完全被绕过 ⇒ 测的是"给评估器两个选项它会不会挑"，
**不是**搜索本身。

### 4.7 `ab_search_modes.py` 的默认口径（`M6c-ROOT` 基线）—— A/B 层混用，注意它不是现役 BASE

**来源**：`code/test_match/ab_search_modes.py:64-73`（两个臂的**默认** env，不改就是它）

```bash
# A 臂（--flat-env 默认）：扁平 rollout 评估器
AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_K=24;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=5;AZAI_MC_HORIZON=256;AZAI_MC_ROOTONLY=1;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_FLAT_ROLLOUTS=16;AZAI_FLAT_HORIZON=64;AZAI_FLAT_BATCH=32;AZAI_FLAT_ROUNDS=39000
# B 臂（--mcts-env 默认）= 上面去掉 flat 四项 + AZAI_SEARCH=mcts
```

**读数**：该 `DEFAULT_CANON_ENV` = `M6cROOT_128` 臂，**对 rule_v4 0.7344**，被 `experiment_log.md:11337` 标为
"M6c-ROOT 基线"；flat 版 A4 是 1.000（§4.2）。

**已知局限（**这条最坑**）**
- 它的 `MC_EVERY=**5**`、`K=**24**`、`HORIZON=256`、`FLAT_ROLLOUTS=16`、`FLAT_HORIZON=64`、`FLAT_ROUNDS=39000`
  —— **一个都不是现役 BASE 的值**（现役是 `EVERY=1 / K=48 / H=16 / N=64 / h=16 / 49152`）。
  所以"`ab_search_modes.py` 跑出来的读数"和"`_us_vs_external.sh` 跑出来的读数"**不在同一个制度下，不能混着比**。
- `--flat-env` / `--mcts-env` 只是**臂 A / 臂 B 的历史命名**，不代表"必须在里面放 flat/mcts"——
  两臂放任何串都行，**约定 A = 挑战臂、B = 现役臂**。

### 4.8 推荐结论（**只记这一张表**）

| 想干什么 | 用哪个 | 为什么 |
|---|---|---|
| **默认 / 部署 / 基线** | **§4.1 现役 BASE** | 唯一有 A 层外部读数（vs pin 75%、vs 亚军 26.7%）且是历史所有对局的参照系 |
| **对照臂（"我的改动有没有用"）** | §4.1 **原样**，只改一个变量 | 镜像 A/B 必须同种子同座位，否则 `FLAT_SEED` 能挪 10-30pp |
| **复现"对 rule_v4 很强"的历史** | §4.2 A4 | 但**必须**同时报"内部对打 53.1%"这条打折信息 |
| **想再试更强搜索** | §4.5 v2-impl3，**打 pin / 打亚军**（不要只做镜像） | 它是唯一有显著镜像读数却零绝对口径的一代；16 局 JOBS=8 ≈ 1.5 h |
| **别用** | `SEARCH=mcts`（0.656）、`SEARCH=unified`（无读数）、`CANDS=topk`（−10.2pp）、任何稀疏 UCB + pin 候选（无记录，且 flat 高 25pp） | §7 |

---

## §5 已知陷阱清单

#### 4.1b ⚠️ **复现性警告：照抄 BASE 串不足以复现 2026-10-22 之前的读数**（2026-11-21 新增）

`_us_vs_external.sh:68` 的 BASE 串**单独不足以复现旧读数**。
原因：`184d7b6`（**2026-10-22**）修了 `int('op')` 吞异常（(c) bug）⇒ `mc_last_explicit` 不再恒 None
⇒ **升级从那之后开始能被执行**。

* **该 commit 之前**测出的所有读数，复现时必须**额外加 `AZAI_MC_LEGACY=1`**（= 故意复现 (c) bug）；
* **该 commit 之后**的读数用默认（`AZAI_MC_LEGACY=0`）；
* 判别方法：看读数日期 / 看该批的 commit hash 是否早于 `184d7b6`。

#### 哪批读数需要 `MC_LEGACY=1`（**已逐行核过日期**）

| 读数 | 出处 | 测于 | 相对 `184d7b6`（2026-10-22）| 复现需要 |
|---|---|---|---|---|
| flat 对照 **75.0%（12W-0D-4L）** | `docs/sparse_ucb_version_rank_20261119.md:60` | **2026-11-08** | **晚于** | 不需要（但该文自己注明 P1 的 50.0% 受 `5a41dff` 回合顺序 bug 污染）|
| 稀疏 P1 **50.0%** | 同上 `:15` | 2026-11-08 | 晚于 | 不需要（受 `5a41dff`（同日 23:28）污染）|
| BASE 打亚军 0-16 / 4-11 | `docs/find_pin_search_config_20261119.md` | **2026-11-19** | **晚于** | 不需要 |
| `unified` 6.25% / 0% | `docs/unified_why_worse_analysis_20261101.md` 等 | **2026-11-01** | **晚于** | 不需要 |
| `ALWAYS_HOLD` 25.0% vs 12.5% | `docs/always_hold_ab_20261029.md` | **2026-10-29** | **晚于** | 不需要 |
| `pin_k2_ab` 两次（作废）| `experiment_log.md:13380/13396` | 2026-10-28 前后 | 晚于 | 不需要（但两批都因机器清场作废，无有效读数）|
| K2 / P3 / P3b / E-A / BAN_DB8（今晚）| 本会话 | 2026-11-21 | 晚于 | 不需要 |
| **2026-10-22 之前**的 BASE 读数（打亚军 / `_ab_2x2.sh` 那批 A4 93.8-100%）| `docs/project_history.md` 等 | **未核实**（文档未给逐批日期）| **早于**（按代码时间推）| **需加 `MC_LEGACY=1`** |

> ⚠️ 最后一行**我没有逐批核实日期**（那些文档只给了汇总数、没给每批的 commit/日期）
> ⇒ **要用那些数字做对照前，先用 `git log --format='%h %ad %s' --date=short -- code/my_ai/az_intent/bundle_mcts.py`
> 把该批的 commit 与 `184d7b6` 并列核实**，不要猜。

## 5.00 纪律总表（2026-11-21 一夜踩出来的 8 条，按严重度排序）

| # | 纪律 | 触发它的具体事故 | 现在的做法 |
|---|---|---|---|
| **1** | **"镜像变强" ≠ 变强；必须先过外部验证才能叫改进** | `ban-downgrade-building` 镜像 **90.6%（+10.97）**、对称性检查完美镜像；对外部 `rv4_pkg` **85.9% → 32.8%（−53pp）** | 任何镜像结果先写"镜像口径，未做外部验证"；外部验证 = `rv4_pkg` 64 局（搜索侧 = `_tmp_ladder` vs 亚军 exe，~1.5 h/16 局）|
| **2** | **批次运行期间不改源码** | `M36_BANDB8`/`BANDB8s` **16/16 `rounds=1 aborted`**：非原子 `write_text` ⇒ 子进程读到半截文件 ⇒ **静默 EOF**（`code None`、无 traceback、进程还活着）。同命令不改源码即跑满 512 回合、`verdict=engine` | 先按 PID 停批 → 改 → `_smoke_arm.sh` 验 → 再重起 |
| **3** | **清场必须按 PID，禁止按进程名批量杀** | `Get-Process python \| Kill` 杀掉过：正在跑的 P3b（7 局 aborted）、可能还有看板/别人的实验 | `Start-Process -PassThru` 记 PID；停用 `Stop-Process -Id`/`taskkill /PID /T`；清残留先 `Get-CimInstance Win32_Process \| Select ProcessId,CommandLine` 看清单，或按 `CommandLine -match <tag>` 挑 |
| **4** | **新臂上对局前必须过 smoke（启动断言 + 1 个真实决策 + 计数器）** | ① `mc_cell` 矩阵不认 `mc_quiet_ppo` ⇒ 启动即 raise ⇒ P3 首批 16 局全灭；② `_ban_db_filter` 签名没跟上传参 ⇒ **第一次真实决策**才 TypeError ⇒ BAN_DB8 首批全灭 | `bash code/test_match/_smoke_arm.sh <arm.py>` |
| **5** | **守卫/计数开关必须真跑一次 on 路径** | `vetoed/checked` 只累加**从不打印** ⇒ 结果 ≈50% 时分不清"没用" vs "没触发"；`checked>0` 断言还会误杀短局（天然 0）| 三层计数 `calls/checked/vetoed`；断言只用 `calls>0` |
| **6** | **照抄 BASE 串 ≠ 复现历史读数** | `184d7b6`（10-22）修了 `int('op')` 吞异常 ⇒ 升级从那之后才可执行 | 早于它的读数复现要加 `AZAI_MC_LEGACY=1`（见 §4.1b 对照表）|
| **7** | **"X 是强度代理"必须先做反例检查（同值不同胜负的臂对）** | 今晚 7 条代理/解释被推翻：cd 死特征、vleaf 单候选、tanh 饱和、闪电率代理（Spearman +0.158）、金币<40 判死、K2=churn、L vs B 能答"旧版更强" | 任何代理主张先找一对"指标相同、胜负不同"的臂；找不到才敢用 |
| **8** | **聚合指标解释不了强度** | M30 的 PPO 臂 93.8% 与 M32 的 PPO 臂 25%，**ops/回 0.12 vs 0.13、闪/回 0.0270 vs 0.0271、BUILD 45.1 vs 42.9**（几乎一样）| 只能靠 A/B + 外部验证；聚合行为只用来**解释机制** |

**一句话**：今晚所有"看起来很有道理"的机制解释，**平均 30 分钟内被一批更细的读数推翻或收窄**；
收敛路径都是同一条 —— **同批对照 + 按臂归属 + 分布而不只是均值 + 外部验证**。

## 5.0 操作纪律：**清场必须按 PID，永远不要按进程名批量杀**

> 2026-11-21 踩过：为了清掉一批已经全失败的实验，执行了
> `Get-Process python | ForEach-Object { $_.Kill() }` —— 结果**把当时正在跑的另一批（P3b）一起杀了**
> （7 局 `verdict=aborted, rounds=0`）。按进程名杀还可能杀掉：
> **看板服务**（`127.0.0.1:8770`）、**别的会话/agent 正在跑的实验**、**正在训练**的作业。

**正确做法**：
```powershell
# 1) 起进程时记住 PID
$p = Start-Process -FilePath python -ArgumentList "..." -PassThru
# 2) 停的时候只停自己的那棵进程树
Stop-Process -Id $p.Id -Force          # 或: taskkill /PID <pid> /T /F
# 3) 要清残留，先"看清单再挑"，或用命令行匹配自己的 tag
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Select-Object ProcessId, CommandLine | Format-List
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'M35_P3b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```
**推论**：`OSError: [Errno 22] Invalid argument`（spawn 失败）通常是**上次没按 PID 清干净留下的残留**
导致的，不是"进程数上限"本身 ⇒ 先按上面的方法清干净，再重起。

## 5.0a 纪律：**"镜像变强"必须先过外部验证，才能叫改进**

2026-11-21 的教科书案例：`ban-downgrade-building`（禁拆建龄 <8 的塔）
* **镜像**：E3+ban vs E3 **90.6%（+10.97 HP）**，对称性检查完美镜像（3/32 反向）⇒ 看起来是铁证；
* **对外部**（`rv4_pkg`，64 局）：**无 ban 85.9% → 有 ban 32.8%（−53pp）**。

⇒ **机制**：ban 让策略"克制自己的祖先"（自对弈里双方都不 churn ⇒ 镜像大胜），
但对外部对手，"建了就拆"是**回收资源/灵活换位**的手段 ⇒ 禁掉就把塔锁死、金币锁死。

⇒ **纪律**：任何"镜像 A/B 变强"的结果，**必须先做外部验证（`rv4_pkg` 64 局）才能称为改进**；
   否则一律写成"镜像口径，未做外部验证"。
   （镜像 A/B 仍是最好的**机制探针**，但它不是**强度**证据。）

## 5.0b 陷阱：**照抄 BASE 串 ≠ 复现历史读数**

`184d7b6`（2026-10-22）之后代码默认行为已变（**升级可以被执行了**）⇒
要复现该 commit **之前**的读数必须加 `AZAI_MC_LEGACY=1`，否则你会得到一个"升级率 >0"的**另一个实验**。
（2026-11-21 用户点名要求记录；详见 §4.1b 的对照表）

## 5.0c 陷阱：**批次运行期间不要改源码**

今晚（2026-11-21）`M36_BANDB8` / `BANDB8s` 两批 **16/16 全部 `rounds=1 aborted`**，
真因不是实验臂、而是**我在批次运行时反复用 `write_text` 重写 `az_bridge_ai.py`**（非原子写）⇒
新 spawn 的子进程读到**半截文件/不一致状态** ⇒ **静默 EOF**（`code None`，无 traceback、进程仍活着）。
证据：同一命令、不改源码后，**单局跑满 512 回合、`verdict=engine`**。

⇒ 纪律：**先按 PID 停批 → 改 → `_smoke_arm.sh` 验 → 再重起**。离线分析（读日志）不影响，但**不要写 `code/`**。

## 5.1 配了但没生效（静默，最贵的一类）

| # | 现象 | 机制 | 证据 |
|---|---|---|---|
| 1 | `AZAI_TCLASS` 在 `pos-only` 下**逐位不变** | 类被钉死 ⇒ `decode_head` 走 `class_id` 分支，类温度采样整段不执行 | `bundle_mcts.py:1030` 才用到 `t_class`；`docs/why_effective_candidates_collapse_20261028.md:155-167`："…逐项相同（连 `n_cand` 直方图的每个格子都一样）" |
| 2 | `AZAI_MC_TOPK / MC_TOP2 / MC_M4` 被吞 | 单一 if/elif 链：`if mc_cells>0: … elif mc_topk>0: … elif mc_top2: … else: [mc_m4 在这里]` ⇒ 现役 `MC_CELLS=4` 让后三个**永不执行** | `bundle_mcts.py:743,763,776,787-790` |
| 3 | `AZAI_SKIP1` 在 `flat` 下无效 | 唯一消费者在 `BundleMCTS.search()`（`bundle_mcts.py:1163`），flat 走自己的预算路径 | `docs/why_effective_candidates_collapse_20261028.md:192-194`："候选只有 1 条时**照样跑 1×64×16 = 1024 回合**（白烧）" |
| 4 | `AZAI_MC_MARGIN=0` ⇒ 整段不执行 | `if margin_gate and float(margin_gate) > 0` | `mc_quiet.py:261-264` |
| 5 | `AZAI_SPARSE_UCB_HORIZON` **完全没读** | 两个脚本在设，`sparse_ucb.py` 无读取点 | `analyze_q_vs_real16.py:231`、`train_td_residual_mlp.py:143`；`grep` 全仓库只有 setter |
| 6 | `AZAI_DEVICE` **完全没读** | 只出现在文件头 docstring 与一个探针的 `setdefault` | `az_bridge_ai.py:29`、`probe_e3_zero_impact.py:53` |
| 7 | `AZAI_CAND_MODE=unified*` + `SEARCH≠flat` ⇒ 静默按 pin | 显式覆盖 + 一行日志，**不报错** | `bridge:1406-1410` |

### 5.2 静默覆盖

| # | 现象 | 证据 |
|---|---|---|
| 1 | **`AZAI_Q_CKPT` 被自己写回** `os.environ`（相对路径→绝对路径），下游子进程看到的是改写后的值 | `bridge:1208-1212` |
| 2 | **oracle 子进程的 `AZAI_CAND_MODE` 被强改**成 `<mode>`（如 `pin`）并清掉注入键，防止递归注入 | `bridge:499-511` |
| 3 | **`AZAI_POS_SOURCE` 类的"位置层来源"被 worker 覆盖回 `catalog`**：`eval_ppo_v3.py:308` / `ppo_v3_ai.py:271,408` 默认 `catalog`；`ppo_bridge_ai.py:192-193` 反过来在空值时**强制写 `s1hp`** | `code/test_match/eval_ppo_v3.py:308`、`ppo_bridge_ai.py:192-193` |
| 4 | **overlay 变量没进 `PPO_ENV` 白名单** ⇒ 白名单外的变量进不到子进程（`_m20_ppo_vs_external.sh:75-76` 显式转发 6 个 `AZAI_PPO_OVERLAY*`，少一个就被静默丢掉） | `code/test_match/_m20_ppo_vs_external.sh:58,75-76` |
| 5 | 驱动脚本会**清空继承来的 `AZAI_*`**再用自己的 `BASE` 重建 ⇒ 在 shell 里 `export AZAI_K=24` 通常**没用**，必须改脚本的 `BASE` 或走 `--ai0-env` | `_us_vs_external.sh:102-118`（先抓 4 个特殊变量，再清） |
| 6 | `match_via_sdk` 的 stderr 文件名**不含 tag** ⇒ 同 seed 不同批次互相覆盖（`MVS_STDERR_SUFFIX=1` + `DSH_PROGRESS_SUFFIX` 才能唯一化） | `match_via_sdk.py:691-697`、`_us_vs_external.sh:102-106` |

### 5.3 刀锋 argmax：建塔打分"0% 平局但边际只有 0.4%"

**现象**：`catalog` 位置层建塔打分**没有平局**（每格分数都不同），但**边际极小**：
某个真实局面上 P0 的 argmax 与第二名是 **(6,9)=27.070 vs (5,9)=26.970**，边际仅 **0.4%**
⇒ 数值上永远同一格、且对任何微小扰动都翻面。
**证据**：`docs/ppo_v3_pos_downgrade_upgrade_20261120.md:195`、`docs/ppo_v3_pos_random_ab_20261120.md`。
**含义**：**"0% 平局"不等于"打分有信息"**。判位置层好不好，必须看"换规则/换评分后的改选率"和 DiD，不能看平局率。

### 5.4 平局键：s1hp 建塔平局率 78.3%，`-x` 破平 ⇒ 位置由平局键决定

**现象**：143 次建塔决策里 **78.3%** 的最高分被 **≥2 格共享**（34.3% 是所有候选格**全 0**）；
选中格的 `x == 全体候选最小 x` 占 51.7% ⇒ 位置大半由平局键 `-x` 决定，**不是**由 Δhp 决定。
P0 建塔 `x=4` 占 39.5%、P1 `x=9` 占 65.7%（两座位都压最左列，但战术含义相反）。
**证据**：`docs/ppo_v3_pos_tiebreak_20261120.md:3,21,72`、`experiment_log.md:16579`。
**⚠️ 别搞混**：78.3% 是 **s1hp 的 Δhp** 平局率，**catalog 的打分没有平局**（`ppo_v3_pos_downgrade_upgrade_20261120.md:206`）。
**可换的键**：`AZAI_PPO_POS_TIEBREAK ∈ {minx(默认), mid, maxcov, nearant}`（`ppo_bridge_ai.py:248-268`），
`mid` 的整局 A/B = 53.1% / +1.81（弱正）。

### 5.5 轴转置：`[x][y]` vs `[ch,y,x]`；地图 x 是深度轴

- **历史 bug**：`action_map` 的空间轴是 **`[x][y]`**（`decoder` 里 `x, y = unravel_index(...)`，
  `make_position_masks` 写 `mask[ch, x, y]`）。曾写成 `[y][x]` ⇒ 调用方传真 `(x,y)` 时**解码落到转置格**：
  空格变成在那儿建塔、非法格退化成第一个合法格 ⇒ **本该表达升级的塔格候选静默失效（无任何日志）**
  （`docs/pin_stage1_bug_chain_20261119.md:269-272`）。
- 配套坑：`np.where` 返回 `(axis0, axis1) = (x_idx, y_idx)`；原代码命名 `_ys,_xs` 并传 `(y,x)`，
  **与解码器的转置互相抵消** ⇒ 表面没坏，**只修一边就坏到另一个方向**（同文 `:279-282`）。
- **地图几何**：**x 是深度轴、y 是横向轴**；P0 可建 **x∈[4,8]**、P1 可建 **x∈[9,14]**
  （`Ant-Game/README.md:45-96`）⇒ 任何"位置"分析必须先确认自己在哪个轴上。

### 5.6 BOM：bash 脚本带 BOM ⇒ `#!/bin/bash: No such file or directory`，但**脚本仍会继续跑**

Windows 编辑器另存为 UTF-8-BOM 后，`bash script.sh` 报 shebang 找不到，**但 bash 仍会继续执行后续行**
⇒ 前几行注释/`set -e` 被吞、读数看起来"照跑"，很容易误判成"脚本没问题"。
**规避**：新脚本一律无 BOM（`Set-Content -Encoding utf8NoBOM`）；跑之前 `head -c 3 file | xxd` 确认不是 `ef bb bf`。
（本条是**工程经验/踩坑口述**，仓库内没有留下 `文件:行号` 级证据；`code/test_match/*.sh` 现有脚本都是无 BOM 的。）

### 5.7 镜像 A/B 的 A 侧漂移 ⇒ **判据必须用 DiD**

**现象**：`R1` 是 **A=B 同一配置**（本该 50%），实测 **60.9%**（39/64），Δhp **+1.66 ± 1.11**。
⇒ 座位/并发/调度带来的系统偏置有 **+10.9pp** 量级，**裸胜率根本不是判据**。
**证据**：`docs/ppo_v3_pos_downgrade_upgrade_20261120.md:96`。
**正确做法**：判据 = **对同一参照臂的差分中的差分（DiD）**：同 seed 同座位的 `Δhp(A−R1)` 之差；
裸胜率只用于展示。`docs/ppo_v3_pos_downgrade_upgrade_20261120.md:103-110` 给了可复用的做法。

### 5.8 `Ant-Game/README.md` 的数据过时：建塔价

README `:106` 写建塔价 **`15×2^i`**，**引擎实际是 15/30/45/90/135/270**（每两座 ×3）。
以 `m1_support.cpp`（官方 C++ 引擎源码）为准，不要按 README 算经济。
（另见 `docs/antwar2规则勘误_造塔价格.md`。）

### 5.9 其它值得记的静默失效

| 现象 | 证据 |
|---|---|
| `_op_label` 失败时**静默返回 `(23,-1,-1)`=HOLD** ⇒ 升级/降级 op 被标成"空过"，**污染训练标签** | `bridge:211-219` |
| `GameStateFacade.apply_operation_list` 返回 **None**（accepted 计数被丢）⇒ `len(bad) if bad else 0` **恒为 0**，`STATS["illegal"]` 从来没数到东西 | `bridge:324-330` |
| `AZAI_FEAT_FIREABLE=1` 但 ckpt 是 42 维 ⇒ 静默跑成另一个实验（日志里 `stats_dim` 靠 `stats_dim_from_env()` 才看得见） | `bridge:1529-1537` |
| `AZAI_CAND_VERBOSE` / `AZAI_MC_ROLLOUT_CLASSES` 是**模块级读一次** ⇒ 对局内改无效 | `bridge:322`、`mc_quiet.py:28` |

---

### 5.x **`status.txt` 的 W/L 在自对弈批次里不可信**（2026-11-20 修）

`_tmp_ladder.py` 的 status 写入原来按"label 里含 `az_bridge_ai`"猜哪边是我们：

```python
_ours_p0 = "az_bridge_ai" in str(_g.get("p0_label") or "")
_won = (_ws == "p0") == _ours_p0          # ← 自对弈时 _ours_p0 恒 True ⇒ 实际是"P0 是否赢"
```

**自对弈批次**（两臂都是 `az_bridge_ai_*`：`ppo`/`quiet`、`ucbv2`/`flat`、`truebase`/`ppo_base` …）
⇒ `_ours_p0` **恒为 True** ⇒ status 里的 胜/负 = "**P0 是否赢**"，与"AI0 是否赢"无关。

**实例（M31）**：`9` winner=p0 记"胜"、`9r` winner=p1 记"负"；
但 `9r` 里 AI0 坐 **P1** ⇒ AI0 其实赢了 ⇒ 真实 **2:0** 被 status 报成 **1:1**。

**修法**（已提交）：用 **token 的 `r` 后缀**判定 AI0 标签（与最终配对表 `:1004` **同一逻辑**）：

```python
ai0_label = p1_label if token.endswith("r") else p0_label
_won = (winner_label == ai0_label)
```

并在"两边标签都像我们且推不出 AI0 标签"时打 `[ladder][WARN] … status 的 W/L 不可信`，
**跳过计数**而不是给错数。**一臂是外部 AI 的老批次逐位不变**（只有自对弈这一支变）。

**`status.txt` 里 `hp` 的口径**（免得再猜）：它来自 RESULT 行的 `base_hp=a,b`
⇒ **`hp = (P0 的基地血, P1 的基地血)`**，**不是** `(我方, 敌方)`。
所以判断胜负**只能**用 `p0_label`/`p1_label` + token 后缀 + `winner`（label），
**不要**用 hp 顺序、也不要用"label 含 az_bridge_ai"这种字符串启发式。

**纪律**：我方 vs 我方的批次，**只看最终配对表（`AI0 得分 / 2`）**，不看 status 的 W/L。

---

## §6 常用命令速查

> 全部在**仓库根目录**、**git-bash** 下执行。`P=D:/anaconda3/envs/pytorch-gpu/python.exe`。
> 大实验用 `bash code/run_logged.sh <实验名> <命令…>` 包一层（自动记 commit/dirty/耗时并追加 `docs/experiment_log.md`）。

### 6.1 打 pin（自家人；最快的"冒烟 + 定标"）

镜像 A/B，**A = 挑战臂 → 传给 `--flat-env`**、**B = 现役臂 → 传给 `--mcts-env`**
（`--flat-env`/`--mcts-env` 只是历史命名；**A 胜率 >50% 或 Δhp(A−B)>0 = 挑战臂更好**）：

```bash
BASE="AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_PROB_MODE=decay;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53"

bash code/run_logged.sh ab_pin_smoke \
  $P -u code/test_match/ab_search_modes.py --paired-sides \
  --seeds 100 101 102 103 104 105 106 107 --jobs 8 \
  --out-dir training_history/ab_myrun \
  --flat-env "$BASE;AZAI_PIN_K=2" --mcts-env "$BASE"
```

- `--seeds` 收**空格分隔的整数列表**（不是 `100-107`）；`--paired-sides` 让每个 seed 跑**两个座位**（`_p0`/`_p1`）
- **时长**：16 局（8 seed × 2 座位），JOBS=8 ⇒ **约 20-40 min**（单局 4-10 min）
- **进程数**：JOBS 个对局进程 × 2 个 AI；**JOBS ≤ 8** 是这机器的甜点（16 核）
- **产物**：`training_history/ab_myrun/seed<N>_p<seat>.log` + `status.json`/进度文件；有效局口径 = `verdict=engine`（`ab_search_modes.py:77`）
- **不改 env 时**它用的是 §4.7 的 `M6c-ROOT` 口径（**不是**现役 BASE），别混着比

### 6.2 打 `rv4_pkg`（Python 重写版 rule_v4，快）

```bash
bash code/run_logged.sh vs_rv4_16 \
  env JOBS=6 SEEDS="7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r" EXP=E1 OPP=champion \
  bash code/test_match/_us_vs_external.sh   # 若要走 rv4_pkg，见下面 §6.2b 的直接调用
```

更直接（`--ai0-env` 传整串，`;` 分隔）：

```bash
$P -u code/test_match/match_via_sdk.py \
  --ai0=code/test_match/az_bridge_ai.py --ai1=code/test_match/rv4_pkg/main.py \
  --ai0-env="<§4.1 的 BASE 串>" 7 7r 8 8r 9 9r 10 10r
```

- **时长**：8 局 ≈ **10-20 min**（rv4_pkg 是 Python，慢但可接受）；JOBS 不限（串行即可）
- **产物**：`match_results/` 下的 `RESULT` 日志；`--rounds=` 可截断冒烟

### 6.3 打亚军 exe（`cpp_lure_v4.exe`，**唯一能一键跑的对外标尺**）

```bash
bash code/run_logged.sh us_vs_runnerup_base \
  env JOBS=6 EXP=E1 OPP=runnerup bash code/test_match/_us_vs_external.sh
```

- **时长**：16 局（seeds 7..14 ×2 座）≈ **1.5-2 h @JOBS=6**；单局 31-46 min
- **进程数**：JOBS 局并发 + 每局 2 个 AI ⇒ JOBS=6 ⇒ ~12 进程
- **产物**：`match_results/us_vs_external/<TAG>/`（`_run.log`、每局 `.log`/`.stderr.log`）
- 脚本会断言 DLL 齐全（`_us_vs_external.sh:136-141`）；超时口径已设好（`LADDER_TIMEOUT=10800`、`MVS_TIMEOUT_SECONDS=1800`）
- ⚠️ 亚军 exe 会**杀进程重启**（反调试）⇒ `AZAI_ORACLE_REBUILD_MAX` 要 >0（默认 6）

### 6.4 镜像 A/B（两臂不同位置层 / 不同搜索）

```bash
# 两臂只差搜索器：A(=--flat-env) = 稀疏 UCB v2，B(=--mcts-env) = 现役 flat
bash code/run_logged.sh ab_sparse_v2 \
  $P -u code/test_match/ab_search_modes.py --paired-sides \
  --seeds 100 101 102 103 104 105 106 107 --jobs 8 \
  --out-dir training_history/ab_sparse_v2 \
  --flat-env "$BASE;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1" \
  --mcts-env "$BASE"
```

- **座位约定（必须记住）**：**A = 被测试/挑战臂，B = 现役/对照臂**；读结果时 A 胜率 >50% 或 Δhp(A−B)>0 = 挑战臂更好。
  （历史上出现过"A=现役"导致 62.5% 被误读成挑战臂赢。）
- **时长**：16 局 ≈ 1.5 h @JOBS=8（稀疏 UCB 每决策 5.9 s，比 flat 慢）
- **必须**：`MVS_STDERR_SUFFIX=1` + `DSH_PROGRESS_SUFFIX=_<TAG>`（同 seed 两座位并发，否则日志互覆盖）
- **判据**：用 **DiD**（§5.7），不要读裸胜率

### 6.5 采集 dump（训练数据）

```bash
# ① 裸观测 .bin（边打边追加）
AZAI_DUMP_RAW_DIR=match_results/dump/obs <§4.1 BASE> ... /path/az_bridge_ai.py
# ② AZ 软策略 jsonl（+原始局面）
AZAI_AZ_DUMP=match_results/dump/az AZAI_AZ_DUMP_RAW=1 <BASE>
# ③ 附 quiet 标签（**贵**：每决策一次完整 rollout）
AZAI_DUMP_QUIET=1 AZAI_MC_HORIZON=256 <BASE>
# ④ MC 仲裁 dump
AZAI_MC_DUMP=.../mc.jsonl <BASE>
# ⑤ 行为差异（统一候选 A/B 必开）
AZAI_CAND_VERBOSE=1 <BASE>
```

- 产物：`obs_seed<N>_p<seat>.bin`（定长记录）/ `az_seed<N>_p<seat>.jsonl`（按 `n` 对齐）/ `mc.jsonl`
- ⚠️ **收尾写会丢**（bridge 硬杀）⇒ 只信"边打边追加"的路径（`bridge:111-116`）
- 采集≥192 局的成型脚本：`code/test_match/_collect_v3_full_192.sh`（详见 `docs/collect_v3_full_runner_20261113.md`）

### 6.6 日志 / 超时相关的 `MVS_*` / `LADDER_*` 怎么设

| 想干的事 | 设什么 | 推荐的量级 |
|---|---|---|
| 单局别被掐断（慢对手） | `LADDER_TIMEOUT` | 冠军 10800，夜里/休眠 21600，本地快 AI 7200 |
| 别把"慢但没死"的局当卡死 | `MVS_TIMEOUT_SECONDS`（**单次读包**，不是每步预算） | 我们 300；冠军 1800；冒烟 600-900 |
| 无效局自动重跑 | `LADDER_EXTRA_ARGS="--retry-invalid 2 --final-sweep --watchdog-stall-min 90"` | 正式批次必开 |
| 日志别互相覆盖 | `MVS_STDERR_SUFFIX=1` + `DSH_PROGRESS_SUFFIX=_<TAG>` | 并发必开 |
| 看每步墙钟 | 日志常驻 `dec_ge10/20/30`（写死阈值）+ `AZAI_SLOW_DECISION_SEC`（计数用） | 规则硬约束 10 s/步 |
| native crash 排查 | `MVS_FAULTHANDLER=1` | 出事时才开 |

---

## §7 变更日志 / 别再往这些方向试

### 7.1 已被证伪 / 废掉的模式

| 方向 | 历史读数 | 为什么废 | 证据 |
|---|---|---|---|
| **`AZAI_SEARCH=mcts`**（BundleMCTS 树） | **0.656 / 0.672**（vs rule_v4，64 局） | 同批 flat 是 0.891 / 1.000 ⇒ **flat 高 +23.5pp**；内部对打 flat 86W-14L=86.0% 击败 M6c-ROOT | `findings_flat_rollout_vs_tree.md:79-82`、`project_history.md:138` |
| **`AZAI_SEARCH=unified`**（UnifiedActionSearch） | **无任何对局读数**（只有设计文档） | 被 flat（候选来自类仲裁）取代；代码里是死支 | `search_variants_archaeology:73-75` |
| **`AZAI_CANDS=topk`**（候选确定化） | **−10.2pp** | 采样比 top-k 好；`topk` 连"位置网 top-1"的假设也没兑现 | `project_history.md:124`；`find_pin_search_config:196` |
| **稀疏 UCB（v1，per-candidate）** | 打 pin **50.0%**，同批 **flat 75.0%** | 更贵（5.9 s vs 3.1 s）且更弱 ⇒ 至少在这个口径下**不如 flat** | `sparse_ucb_ladder_ab_20261107.md:200-210` |
| **稀疏 UCB + `FEAT_FIREABLE` 值网** | **31.2%**（−6.00 ± 1.83 显著负） | fireable 66 维值网在这条路上显著更差 | `sparse_ucb_version_rank:59` |
| **`AZAI_PIN_K=2/3/5`** | n_cand 从 82.3%→0.7%，中位 1→14 | **A/B 因机器待机误判"卡死"中止 ⇒ 无结论**；不是"不好"，是"没测完" | `handoff_pin_k2_20261029.md`、`pin_k2_ab_20261028.md` |
| **`FORCE_SALVAGE_LIGHT=2`**（配合稀疏 UCB） | v1 三档同向 −12.5pp | 强制拆塔把稀疏 UCB 的优势吃掉 | `sparse_ucb_version_rank:113-114` |
| **叶子系数乱调** | `LEAF_TOWER_K=−0.05`→12.5%、`LEAF_ANT_K=0.144`→**0.0%**、`QMLP_LEAF_K=0.5`→31.2%（−10.9±4.4） | 大系数直接毁掉"更差方向"的搜索 | `sparse_ucb_version_rank:137-141` |
| **`AZAI_PIN_INJECT=1`**（unified + 同进程 pin 注入） | 历史读数为负 | 2× 成本，收益不抵 | `docs/pin_inject_and_force_salvage_20261103.md` |
| **`AZAI_MODE=joint`** | 类轴 churn 风暴（`legal_nonlight_classes` 注释） | 部署恒 `pos-only` | `bundle_mcts.py:58,94-99` |
| **对 `rule_v4` 的 ≥0.89 读数当结论** | A4 1.000 → 内部对打 **53.1%** | "rule_v4 天花板假象"；必须用内部对打/DiD 判别 | `findings_flat_rollout_vs_tree.md:98-110` |

### 7.2 还没被证伪、但**没人测完**（别当成"有效"）

- `AZAI_SPARSE_UCB_TOPK / ROUNDS / C_PUCT / ROOT_C_PUCT / MINVISIT / OPP_MINIMAX / KEEP_HOLD / MASK=classmask / OP_TRIES / PRIOR_CKPT / LEAF_CKPT / SEED`——树级 17 个旋钮里**只有 `PRIOR_MODE` 被真正设过**
- v2（per-decision）在**任何绝对口径**下都没测过
- "稀疏 UCB + pin 候选"**零记录**
- `LEAF_LIGHTNING_K=0.5 / 1.0` 各 32 局**数据在盘上但读数从未记录**（`docs/leaf_lightning_k_20261112.md:143-146`）⇒ 白跑 64 局，可用现成脚本零成本回收

### 7.3 版本谱系一句话

`mcts`（0.656）→ `unified` 搜索器（死支）→ **`flat`（现役，86% 内部对打）**
阶段 1：`argmax` → `mc_light` → **`mc_quiet`（现役）** → `pin_k`（未测完）→ `unified` 候选生成（打不过 pin）→ `ppo` 菜单（M30 最新）
阶段 2 替换器：`flat` → 稀疏 UCB v1（50%）→ v2/v3（镜像 68.8%，绝对口径未测）

---

## §8 本文的核查方法与盲区

**怎么做"是否真的被读取"这一列**（可复现，只读）
1. 用 `ast` 扫部署路径的全部模块，抓 `os.environ.get("X", default)` / `os.getenv` / `_env("X", default)`（薄包装）
   与 `os.environ["X"] = …` 写入点：
   - `python _tmp/envscan2.py` → `_tmp/envscan.json` → `python _tmp/envagg.py` → **`_tmp/env_by_var.txt`**（变量→读点/默认值）
   - `python _tmp/envscan3.py` → `_tmp/env_by_var2.txt`（把 PPO 桥接那几个入口也算进来，用于区分"哪个入口读"）
2. 用 `grep -rho "AZAI_[A-Z0-9_]*" code/my_ai/az_intent/*.py code/test_match/az_bridge_ai.py | sort -u` 拿全集
3. **对差集**：`grep -rho 'AZAI_[A-Z0-9_]*' --include=*.sh code/ | sort -u` 减去第 1 步的读点
   ⇒ 得到"脚本里设过但部署路径不读"的候选死参数（本次结果：`AZAI_SPARSE_UCB_HORIZON` 等）
4. 每个"看起来该生效却没生效"的开关，去**消费方**那一行确认（例如 `skip_single_candidate` 只在 `bundle_mcts.py:1163`）

**已知盲区（下次记得）**
- **间接读**：`ENV_VAR = "AZAI_VALUE_CKPT"` 这类"先存常量再 `os.environ.get(ENV_VAR)`"的写法，
  AST 直扫会漏。本文已手工补 6 个（`AZAI_VALUE_CKPT`、`AZAI_POS_SMALL_CKPT`、`AZAI_CLS_PRIOR_PLY`、
  `AZAI_CLS_PRIOR_DEVICE`、以及 `ppo_v3_pos.py` 那一族 `AZAI_PPO_V3_*`，后者属 PPO 管线）。
- 只在**注释/docstring** 里出现的变量（如 `AZAI_DEVICE`）看起来像参数，实际是死参数。
- 行号会漂：本文所有行号对应 `commit ff82915`；`docs/*.md` 里的行号是各自写作时的快照，**冲突时以本文 + 当前代码为准**。

**本文明确没做的事**：没跑任何对局、没训练、没起多进程、没改任何一行业务代码。
所有读数都是**转抄**历史文档/`match_results` 记录，并标注了出处与可信度层。

---

## 1.5 当前最强外部配置（2026-11-22，M48）：**打平亚军本体 8/16**

> 这是**第一次**有我们的 AI 在亚军 `ai_cpp_lure_v4.exe` 身上拿到胜场（此前 BASE / m5 / E3 无 ban 全是 **0/16**）。
> 臂文件：`code/test_match/az_bridge_ai_ppo_e3.py`（M43 建的臂，M48 用它打外部）。

### 1.5.1 配置 = BASE **只改 5 个变量**（其余逐字沿用 §4.1 的 BASE）

| 变量 | BASE | **本配置** | 作用 |
|---|---|---|---|
| `AZAI_POSPIN` | `mc_quiet` | **`ppo`** | 阶段 1 的类菜单改由 PPO 给（top-1 类）|
| `AZAI_POSPIN_PPO_CKPT` | — | **`training_history/ppo_v3_e3_long/iter0150.pt`** | PPO 三网（class/pos），E3 谱系 |
| `AZAI_POSPIN_PPO_TOPK` | — | **`1`** | 只取 PPO 的 **top-1 类** |
| `AZAI_POSPIN_PPO_KPOS` | — | **`8`** | 该类的位置候选取 **top-8** |
| `AZAI_POSPIN_PPO_BUILD_SCORE` | — | **`s1hp`** | **建塔位置用 s1hp（ΔHP rollout）打分**，不是 action_map |

其余全部 = BASE：`AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt`、`AZAI_ITERS=256`、`AZAI_DEPTH=4`、
`AZAI_SAMPLE_MULT=15`、`AZAI_MODE=pos-only`、`AZAI_MC_*`（EVERY=1/ROOTONLY=1/CELLS=4/HORIZON=16/SCORE=net/NET_SAMPLES=4）、
`AZAI_SKIP1=1`、`AZAI_TCLASS=0.5`、`AZAI_TPOS=1.0`、`AZAI_TEMP=1e-6`、`AZAI_POSPRIOR=off`、
`AZAI_SEARCH=flat`、`AZAI_FLAT_*`（BATCH=32/HORIZON=16/SHARE_PREFIX=1/K=48/**ROLLOUTS=64**/
ROLLOUT_MODE=random/RANDOM_SIDE=opponent/PROB_MODE=decay/DECAY_C=1.0/DECAY_K=3.0/ROUNDS=49152/**SEED=53**）。
臂内另设 `AZAI_VERIFY=1`、`AZAI_TRACE=1`、`AZAI_EXPECT_MECH=cand_fn`，并有 3 条启动断言（pos-only / POSPIN=ppo / ckpt 必须含 `e3_long`）。

### 1.5.2 外部战绩（每批 16 局 = seeds 7..14 × 两座位，**座位配对**）

| 批次 | 对手 | 结果 | Δhp（我方−对方）| 分座位 |
|---|---|---|---|---|
| **M48** | **亚军本体** `ai_cpp_lure_v4.exe`（JOBS=6）| **8W-8L = 50.0%**（Wilson 28.0–72.0）| **−3.94 ± 3.55** | p0 2/8、p1 6/8 |
| **M49** | **冠军本体** `magica_v3_O0.exe`（JOBS=8）| **4W-12L = 25.0%**（Wilson 10.2–49.5）| −7.63 ± 3.36 | p0 0/8、p1 4/8 |
| M50 | 亚军（**只把 KPOS 8→24**）| 6W-10L = 37.5% | −4.88 ± 3.86 | p0 2/8、p1 4/8 |

* 三批都 `verdict=engine` 全 engine、两侧 `illegal=0`、影子对拍 `mismatch=0`。
* **KPOS=24 在镜像里更强（M46：62.5%）但外部更差（37.5%）** ⇒ **保持 KPOS=8**（又一次"镜像 ≠ 强度"，见 §5.0a）。

### 1.5.3 代价：**每决策耗时接近 3 s 限制**

| 臂 | p50 | p95 | 全局 max |
|---|---|---|---|
| 本配置（critic/legacy 叶）| 0.48–0.57 s | **3.05 s** | 4.19–5.39 s |
| 结构成因 | \multicolumn{3}{l}{每决策 ≈ `0.30 ms × n_cand × FLAT_ROLLOUTS(64) × FLAT_HORIZON(16)` ⇒ n_cand=9（PPO 说建塔）时 **2.76 s**} |

⇒ 官方评测平台（`docs/aaarena_survey_20261122.md`）**每回合默认 3.0 s**，且平局第 4 顺位比"AI 总耗时更低"
⇒ **本配置在该平台上会因超时弃权**。

⚠️ **修复方向是「工程提速」，不是「砍 rollout 数」**：削减 `FLAT_ROLLOUTS` 会降低搜索准确度、可能直接掉强度
（亚军恰恰相反——它做了大量工程优化把 rollout 数**做上去**，虽然它的搜索形式与我们差别不小）。
按 `docs/search_cpp_rewrite_feasibility_20261122.md` 的 profiling，可动的工程项（按占比）：
引擎 `deep_clone` 提速 **17.4%**（只改 C++ 一个函数）、`encode_board` 下沉 C++ **11.5%**、
叶值特征**批量编码**（现在是逐叶 `encode_observation`，是那 11.5% 的主要部分）。
这三项都**不改变搜索语义** ⇒ 提速后应该拿去**换更多 rollout**，而不是更少。

### 1.5.4 复现命令

```bash
TAG=M48_xxx OPP=runnerup AZAI_BRIDGE=code/test_match/az_bridge_ai_ppo_e3.py JOBS=8 \
  SEEDS="7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r" \
  bash code/test_match/_m20_ppo_vs_external.sh
```

结果目录：`match_results/m20_ppo_vs_external/M48_E3TOP1_VS_RUNNERUP/{summary.json,ladder_logs/}`。

