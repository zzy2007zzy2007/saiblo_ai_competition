# fireable（可执行）特征脚手架 —— 让值网自己学"该攒钱 / 该升级 / 该放超武"

> 2026-11-07 ｜ 实施文档（方案 + 实现 + 冒烟）
> 目标：把上一轮硬编码的 `AZAI_CAND_LIGHT_HOLD_ONLY=1`（cd==0 只许闪电/HOLD，对 unified 93.8% 但**是手写决策**）换成 **"特征脚手架 + AI 学权重"**：给 24 个动作类各一个"现在能不能执行"（fireable）输入位，让值网从终局标签里自己学出经济与时机。
> 开关：`AZAI_FEAT_FIREABLE=0|1|2`，**默认 0 = 与现役逐位相同（42 维）**。

---

## §0 背景：为什么"把合取算好喂进去"比"让网络自己学"更对

现役值网 `posnet_A_k5_m32` 的输入 = **42 维 stats + 28 通道 board**。它**不是看不到**经济量：

| 输入位 | 含义 | 出处 |
|---|---|---|
| `stats[22]` | 我方金币 `/300`（⇒ 90 币 = 0.30） | [features.py:227](../Ant-Game/SDK/utils/features.py) |
| `stats[26]` | 我方闪电剩余冷却 `/35`（0 = 已好） | [features.py:231](../Ant-Game/SDK/utils/features.py) |
| `stats[31]` | 敌方 EMP 剩余冷却 `/45`（敌方四个超武冷却在 30-33） | [features.py:239-246](../Ant-Game/SDK/utils/features.py) |

病在**表征**：让 64 个隐单元从"单一终局血量差标量"里学出 `(coins ≥ 90) ∧ (cd == 0)` 这种**又稀又尖的非线性合取**，等于让网络先学会算一个只有人类才知道该算的折点。金币于是退化成一个弱线性斜率（实测 `∂V/∂coins ≈ +0.037/币`，见 [value_net_coin_pricing_hypothesis_20261030.md](value_net_coin_pricing_hypothesis_20261030.md)、[resource_economy_rl_survey_20261102.md](resource_economy_rl_survey_20261102.md) §3）。

两手写补丁的对照：
- `AZAI_CAND_LIGHT_HOLD_ONLY=1`（cd==0 只许闪电/HOLD）能 87.5%→93.8% 赢 unified，**但那是人替 AI 做了"钱该攒着"的决策**；
- 本方案：把"现在能不能放闪电/现在能不能升级"算成**一阶输入位**，网络只需学"fireable 意味着什么价值"（Bitter Lesson：少写规则、多给可学的表征）。

一句话：**不替 AI 决策，只把决策所需的合取变成它看得见的东西。**

---

## §1 每个动作类的 fireable 条件

### §1.1 口径来源

三个来源，优先级从高到低：

1. **引擎真实规则**（[`SDK/backend/engine.py:can_apply_operation`](../Ant-Game/SDK/backend/engine.py) / [`game/src/coin.cpp`](../Ant-Game/game/src/coin.cpp)）——"现在能不能执行"的最终裁判；
2. **`Ant-Game/README.md`** 的规则文字（费用、EMP、升级树）；
3. **意图解码的类掩码** [`code/my_ai/decoder.py`](../code/my_ai/decoder.py) 的 `make_class_mask` / `make_position_masks`（`intent_decoding=False`，即"连金币一起查"）。

实现取 **引擎真实规则**，与 `make_class_mask` 的差异**全部记在 §1.3**（都是"我们更严"，冒烟逐条核对：`fireable ⊆ mask`，不允许我们比掩码更宽）。

### §1.2 条件表（类号 = 动作类轴，与 `NUM_CLASSES=24` 一致）

记号：`coins` = `state.coins[player]`；`n` = `state.tower_count(player)`；**EMP** = 敌方 EMP 区域（`is_shielded_by_emp(player,x,y)`）；塔的"直接父级"= `TOWER_UPGRADE_TREE` 的直接子节点关系（= 引擎 `is_upgrade_type_valid` 的真实条件）。

| 类 | 动作 | 结构条件（现在"存在可执行实例"） | 费用 | 备注 |
|---|---|---|---|---|
| **0** | 建塔 → BASIC | ∃ 空格 highland（未被敌方 EMP 覆盖） | `15·3^(n//2)·2^(n%2)`：15, 30, 45, 90, 135, 270… | 建造价**不是** README 写的 `15·2^i`（§1.4） |
| **1** | 升 → HEAVY | ∃ BASIC 塔（不在 EMP） | 60 | |
| **2** | 升 → HEAVY_PLUS | ∃ HEAVY 塔 | 200 | |
| **3** | 升 → ICE | ∃ HEAVY 塔 | 200 | |
| **4** | 升 → BEWITCH | ∃ HEAVY 塔 | 200 | |
| **5** | 升 → QUICK | ∃ BASIC 塔 | 60 | |
| **6** | 升 → QUICK_PLUS | ∃ QUICK 塔 | 200 | |
| **7** | 升 → DOUBLE | ∃ QUICK 塔 | 200 | |
| **8** | 升 → SNIPER | ∃ QUICK 塔 | 200 | |
| **9** | 升 → MORTAR | ∃ BASIC 塔 | 60 | |
| **10** | 升 → MORTAR_PLUS | ∃ MORTAR 塔 | 200 | |
| **11** | 升 → PULSE | ∃ MORTAR 塔 | 200 | |
| **12** | 升 → MISSILE | ∃ MORTAR 塔 | 200 | |
| **13** | 升 → PRODUCER_FAST | ∃ PRODUCER 塔 | 200 | 父级是 PRODUCER（类轴里没有 PRODUCER 自己） |
| **14** | 升 → PRODUCER_SIEGE | ∃ PRODUCER 塔 | 200 | |
| **15** | 升 → PRODUCER_MEDIC | ∃ PRODUCER 塔 | 200 | |
| **16** | 降级 / 拆塔 | ∃ 我方塔（不在 EMP） | 0（反而退款 `90%·对应价·hp/max_hp`） | 塔存在即可 |
| **17** | 闪电风暴 | `weapon_cooldowns[player,1] == 0` | 90 | 与金币的合取是本方案的主目标 |
| **18** | EMP 轰炸 | `weapon_cooldowns[player,2] == 0` | 135 | |
| **19** | 引力护盾 | `weapon_cooldowns[player,3] == 0` | 60 | |
| **20** | 紧急回避 | `weapon_cooldowns[player,4] == 0` | 60 | |
| **21** | 基地升产速 | `generation_level < 2` | `BASE_UPGRADE_COST[level]` = 200 / 250 | 上限 2 级 |
| **22** | 基地升产蚁 | `ant_level < 2` | 200 / 250 | 上限 2 级 |
| **23** | HOLD | 恒真 | 0 | 恒 1（给网络一个"什么都不做"的锚） |

**费用来源**：塔升级按**目标类型**（`state.upgrade_tower_cost(target)`：目标 2 级 = 60、3 级 = 200，与 [`engine.py:329`](../Ant-Game/SDK/backend/engine.py)、[`coin.cpp:51`](../Ant-Game/game/src/coin.cpp) 一致）；建造按 `state.build_tower_cost(tower_count)`；超武按 `SUPER_WEAPON_STATS[sw].cost`；基地按 `BASE_UPGRADE_COST`。全部走 state 接口，**不硬编码数字**，官方改价自动跟随。

### §1.3 与 `decoder.make_class_mask(intent_decoding=False)` 的 4 处刻意差异

| # | `make_class_mask` 的行为 | 引擎真实规则 / 本实现 | 影响 |
|---|---|---|---|
| ① | 把"在空格上建 BASIC"记到**类 0-15 全部**（`make_position_masks` 对空 highland 一视同仁；`_decode_tower_action` 也确实建 BASIC） | 只记到**类 0** | 否则 16 个塔类在"能建塔"时同亮，"该升级"完全不可见 |
| ② | 升级用 `upgrade_step`（"朝目标走一步"）：场上只有 BASIC 时，选类 2（HEAVY_PLUS）也算合法，实际执行的是升 HEAVY | 要求目标是某座塔的**直接子节点**（= 引擎 `is_upgrade_type_valid`） | 类 2/3/4 等 3 级目标必须有对应 2 级父级才算 fireable |
| ③ | 升级费用按**当前塔**等级取 60/200：当前是 HEAVY 时它认为 60 币能升 HEAVY_PLUS | 费用按**目标**等级（HEAVY_PLUS = 200） | **掩码会过度乐观**：`coins∈[60,200)` 时掩码说能升 3 级目标，引擎拒绝 |
| ④ | 不看 EMP 区域 | EMP 区域禁建/禁升/禁降 | 掩码会把 EMP 下的塔当成可操作 |

冒烟在 1106 个局面上**逐类逐状态**核对（脚本 `[3]`）：`fireable(模式1) ⊆ make_class_mask` 恒成立（没有一次我们更宽）；差异 9655 处，全部归因：EMP 16、升级真实费用 171、掩码更宽（①/②）9468、**无法解释 0**。

> **附带发现（建议单独修，不在本 PR 范围）**：`make_position_masks` 的 ③ 意味着搜索/候选枚举会把"60 币升 3 级塔"当成可行动作，随后被 `can_apply_operation` 拒掉（浪费预算、也让"可执行性"标签自相矛盾）。修法：把取费改成 `state.upgrade_tower_cost(step)`、补 EMP 判断、把 `upgrade_step` 换成直接子节点（或在掩码里保留"中间步"但**标明**是中间步）。

### §1.4 README 与代码的两处不一致（以代码/C++ 源码为准）

- **建造价**：README §106 写 `15·2^i`（15/30/60/120…），但 [`coin.cpp:11`](../Ant-Game/game/src/coin.cpp) 与 [`constants.py:tower_build_cost_for_count`](../Ant-Game/SDK/utils/constants.py) 都是 `15·3^(n//2)·2^(n%2)` ⇒ **15, 30, 45, 90, 135, 270…**（交替 ×2 / ×1.5）。冒烟用 3 塔时 45→90 的翻倍点做了断言。
- **升级价**：README §108 只写了"1→2 级 60"，§112 的退款说明隐含"2→3 级 200"；`coin.cpp:51` 的 `LEVEL1_PRICE=60, LEVEL2_PRICE=200` 与 Python 引擎一致。**60 / 200 是对的**。
- **基地价**：README §189 = 200 / 250，与 `BASE_UPGRADE_COST=(200,250)` 一致。

---

## §2 特征设计

### §2.1 形状与位置

- **24 维**，与动作类轴一一对齐（0-22 类 + 23=HOLD），**追加在 42 维 stats 的末尾** ⇒ 开 = **66 维**，关 = 42 维（逐位不变）。
- 追加在末尾的好处：前 42 维语义/数值不动 ⇒ 新网与现役网共用同一套读取代码；A/B 时只需换 `stats_mlp` 的第一层宽度。
- board 不变（28 通道）；`encode_observation` 无需改签名（它调用 `encode_stats`）。

### §2.2 两种编码（`AZAI_FEAT_FIREABLE`）

**模式 1（0/1，简单版）**

```
fireable[c] = 1 if 类 c 现在存在一个"结构可用 ∧ 买得起"的实例 else 0
```

- 语义最干净：**1 = 现在按下去就能成**；与 §1.2 表一一对应。
- 适合第一轮 A/B：只增加 24 个 0/1 位，不改任何尺度假设。

**模式 2（带裕度，推荐重训用）**

设 `cost_c` = 该类**最便宜的可执行实例**费用（结构不可用则无定义）：

```
若类 c 结构不可用（没有父级 / 冷却没好 / 基地满级 / 无塔可降）: fireable[c] = 0
否则:
    margin = clip((coins - cost_c) / max(cost_c, 1), -1, +1)
    fireable[c] = 1 + margin                       ∈ [0, 2]
```

| 取值 | 含义 |
|---|---|
| `0` | 结构上不可用（再攒钱也没用，先得造/等冷却/升级父级） |
| `(0,1)` | 结构可用但**差钱**：`1-v` = 还差的钱占价格的比例（例：升级要 60、有 45 ⇒ v=0.75） |
| `1` | **刚好够**（`coins == cost`） |
| `(1,2]` | 富余：`v-1` = 富余占价格的比例（封顶 1） |
| 免费类（16 降级 / 23 HOLD） | 恒 `1.0` |

- 与模式 1 严格自洽：**`mode1[c] == (mode2[c] >= 1)`**（冒烟在 1106 个状态上逐元素验证，最大偏差 0）。
- 比 0/1 多出的信息正是"**还差多少钱**"：`coins=89 & cd=0` 时模式 1 与 `coins=0` 同为 0，模式 2 是 0.99（差 1 币），值网可以学出"再攒一回合就够"的期权价值。
- 尺度：∈[0,2]，与 stats 里已有的 `safe_coin`（原始币数）、`coins/300` 同量级，不需要额外归一化。

### §2.3 为什么是 24 维而不是更少

- 与类轴对齐 ⇒ 后续可以直接接"每类价值头"（`qnet_action` 的口径）或按类做消融；换成压缩维（build/upgrade_L2/upgrade_L3/…）就失去这个对齐。
- 代价是共线：`1/5/9` 都只要求 BASIC 父级 + 60 币 ⇒ 三者恒等（冒烟分布里都是 45.6%）。这是**游戏升级树本身**的性质（BASIC 的三个 2 级子节点同价），不是实现冗余；3 级目标各自要求不同父级，已经区分开（2/3/4 只认 HEAVY…）。
- 如果重训后发现"`1-15` 的权重几乎只按父级分组"（即同父级下的 3 个目标权重几乎相同），再压成 5 维（build / upgrade_L2 / upgrade_L3 / downgrade / HOLD）也不会丢信息 —— 见 §4.4。

### §2.4 开销

实测（CPU，一个有 4 塔的中局，`encode_stats` × 300 次取最优，包装版）：

| 模式 | `encode_stats` | 维度 |
|---|---|---|
| 0（关） | **34.6 µs** | 42 |
| 1 | **53.4 µs** | 66 |
| 2 | **53.9 µs** | 66 |

`encode_board` 同局 ≈ **1110 µs** ⇒ fireable 只占 `encode_observation` 的 **+1.8%**。值网搜索的热路径是 board 卷积/前向，这点开销可忽略。

---

## §3 实现位置与开关

### §3.1 改动清单（**不改 Ant-Game 子模块**）

| 文件 | 改了什么 |
|---|---|
| [`code/my_ai/fireable_features.py`](../code/my_ai/fireable_features.py) | **新增**：24 类条件 + 费用表 + 两种模式；`FeatureExtractor` 子类（drop-in，只在 `encode_stats` 里 append）；显式包装 `encode_stats_with_fireable` / `encode_observation_with_fireable`（给手里是 SDK 原版 extractor 的调用点）；`append_fireable` 幂等 |
| `code/**` 共 **107 个文件** | `from SDK.utils.features import FeatureExtractor` → `from my_ai.fireable_features import FeatureExtractor`（一行替换，别名/注释原样保留）。这样"造 extractor 的地方"统一走包装类，任何脚本开开关都得到 66 维 |
| [`code/my_ai/network.py`](../code/my_ai/network.py) | `stats_dim_from_env()`（42 / 66，读我们自己的 `fireable_extra_dim`）；`AntWarNetwork(..., stats_dim=None)`、`create_model(..., stats_dim=None)`、`create_zero_model(..., stats_dim=None)`；`model_kwargs_from_ckpt` 带上 `stats_dim` |
| [`code/tools/expand_stats_dim.py`](../code/tools/expand_stats_dim.py) | 把现役 ckpt 的 `stats_mlp.0.weight` 从 `(64,42)` 无损扩宽到 `(64,66)`（新列零初始化），用于**热启动**重训；内建等价性验证 |
| [`code/test_match/smoke_fireable_features.py`](../code/test_match/smoke_fireable_features.py) | 冒烟自检：子模块干净 / 关=逐位不变 / 开=forward / 语义探针 / 口径核对 / 表不漂移 |

**为什么不改子模块**：`Ant-Game` 是官方子模块（主仓库只存 gitlink），改它会把实现留在**嵌套仓库**里（clone/推送都带不走，还会把 gitlink 指到本地 sha）。第一版确实那样做过（子模块提交 `dd73b2b`），按用户要求已 **revert 回 `ef9e653`**，实现全部搬到我们自己的 `code/my_ai/fireable_features.py`。

**为什么换 107 处 import 而不是只改几个调用点**：值网的 stats 来自 `FeatureExtractor.encode_observation`，而"造 extractor"的位置散布在部署（`az_bridge_ai`）、搜索（`az_selfplay` 的 `make_net_fn` / `flat_rollout_greedy` / `value_batch`）、采集（`collect_value_*`）、评估（`eval.py`）、诊断（`probe_*`）里。只改其中几个，开开关时其余路径仍产 42 维 → 喂 66 维网直接报 shape 错（好在是**响亮失败**而不是静默错）。统一换成包装类后：默认关时与 SDK 原版**逐位相同**（冒烟 1106 局面验证），开时所有路径一致变 66。

例外（故意不换）：
- `code/test_match/eval_official_az.py` —— 评估**官方 AZ scaffold 自己的 numpy 网**，必须保持 42 维；
- `code/test_match/rv4_pkg/common.py` —— 规则 AI（rule_v4）的 obs 构造，不喂我们的网，且该包不保证 `code/` 在 sys.path 上。

### §3.2 开关

```powershell
$env:AZAI_FEAT_FIREABLE = "0"   # 默认：42 维，与改动前逐位相同
$env:AZAI_FEAT_FIREABLE = "1"   # 24 维 0/1
$env:AZAI_FEAT_FIREABLE = "2"   # 24 维带裕度 [0,2]
```

- 每次调用现读 env（不在 import 时缓存），所以同一个进程里可以来回切（冒烟就是这么测的）；部署/重训时**编码端和网络端必须同时开**。
- 写错值（`"on"` 能认，`"fireable"` 不认）会打印警告并按 0 处理 —— 不允许"静默变回 baseline"（这是 `AZAI_BAN_CLASSES` 踩过的坑）。
- 老 42 维 ckpt 在开关关时**原样加载**（实测 `checkpoints/posnet_A_k5_m32.pt` 的 `value_state` 可载入并通过 forward）；开关开时网络是 66 维，**与老 ckpt 不兼容**（预期内，需重训）。

### §3.3 冒烟结果（`python code/test_match/smoke_fireable_features.py`）

```
[0] Ant-Game 干净（HEAD=ef9e653c），SDK.utils.features 无 fireable 名字   ← 子模块零改动
[4] 24 类映射表与 decoder 相等；类 1-15 的目标都在 TOWER_UPGRADE_TREE 里
[1] 1106 个状态 × 42 维，逐位不同 0 个            ← 关 = 与 SDK 原版逐位一致
[2b] 模式 1/2：60 个状态 × (子类 + 显式包装 + 幂等) 通过，42→66
[2] mode2∈[0,2] 且 (mode2>=1)==mode1：全部 1106 个状态通过（最大偏差 0.0）
[3] fireable ⊆ make_class_mask；9655 处差异全部可解释（EMP 16 / 升级真实费用 171 / 掩码更宽 9468 / 其他 0）
[5] 42 维：stats_mlp.in_features=42，forward value 有限
    66 维：stats_mlp 梯度有限，fireable 列梯度范数 ~5e-01（每次随机初始化略有不同）
ALL CHECKS PASSED ✔
```

> 部署端的 `GameStateFacade`（cpp 引擎）**没能在本机冒烟**：`native_game` DLL 加载失败（`ImportError: DLL load failed`）。实现只用了 facade 已暴露的接口（`coins` / `towers_of` / `build_tower_cost` / `upgrade_tower_cost` / `bases` / `weapon_cooldowns` / `active_effects`），且 facade 的 `upgrade_tower_cost(target)` 也是按目标取费（[game_state_facade.py:304](../code/my_ai/az_intent/game_state_facade.py)）；漏掉的只是"cpp 后端跑一遍"的端到端确认。

定向探针（全部 assert 通过，节选）：

| 探针 | 结果 |
|---|---|
| `coins=89, cd=0` | 闪电 `0`（模式 2 = 0.99：差 1 币） |
| `coins=90, cd=0` | 闪电 `1`（模式 2 = 1.0 刚好够） |
| `coins=200, cd=0` | 闪电模式 2 = 2.0（封顶） |
| `coins=90, cd=45` | 闪电 `0` 且模式 2 = 0（结构不可用） |
| 无塔 / 有塔 | 降级 `0 / 1` |
| 0 塔 `coins=14/15` | 建塔 `0 / 1` |
| 3 塔 `coins=89/90` | 建塔 `0 / 1`（第 4 座 90 = 15·3·2） |
| BASIC 在场、`coins=59/60` | 升 HEAVY `0 / 1` |
| BASIC 在场、`coins=200` | 升 HEAVY_PLUS `0`（缺 HEAVY 父级） |
| HEAVY 在场、`coins=60` | 升 HEAVY_PLUS `0`（引擎要 200；decoder 掩码说 1） |
| HEAVY 在场、`coins=200` | 升 HEAVY_PLUS `1` |
| 敌方 EMP 盖住唯一塔 | 升级类 1-15 全 0、降级 0；类 0 仍 1（别处能建）；decoder 掩码仍说类 1 可用 |
| `coins=200` 基地 | 两条线都是 `1`（1→2 都是 200）；`coins=199` → 0；2→3 要 250 |
| HOLD | 恒 1 |

冒烟局面分布下的逐类点亮率（**只代表这套启发式对局分布，不代表实战分布**）：

| 类 | 点亮率 | 类 | 点亮率 |
|---|---|---|---|
| 0 建塔 | 61.3% | 13-15 产兵系 3 级 | 0.4% |
| 1/5/9 升 2 级（BASIC 分支） | 45.6% | 16 降级 | 87.4% |
| 2/3/4 HEAVY 系 3 级 | 0.0% | 17 闪电 | **17.4%** |
| 6/7/8 QUICK 系 3 级 | 1.4% | 18 EMP | 13.0% |
| 10-12 MORTAR 系 3 级 | 0.7% | 19/20 偏转/急避 | 26.2% |
| | | 21/22 基地 | 17.4% |
| | | 23 HOLD | 100% |

### §3.4 子模块状态（已 revert 干净）

- `Ant-Game` 子模块 **HEAD = `ef9e653` = 主仓库 gitlink**，`git -C Ant-Game status` 无任何改动；
- 第一版曾在子模块提交 `dd73b2b`（改 `SDK/utils/features.py`），按用户要求已 **revert**：`git -C Ant-Game checkout ef9e653` + 主仓库 `git add Ant-Game`。`dd73b2b` 现在只是本地 dangling commit，**不再被任何 gitlink 引用**（`git gc` 后会被回收），不影响 clone/推送；
- 结论：**fireable 的实现完全在主仓库 `code/` 里**，子模块保持官方原样，不再有"推主仓库时子模块 sha 找不到"的问题。

---

## §4 下一步：重训值网 + A/B

### §4.1 数据（好消息：npz 路线不用改格式）

- `collect_value_data.py` / `collect_value_prior.py` / `pkl_to_value_npz.py` / `collect_value_seq.py` 都是**直接 stack `obs["stats"]`**（宽度无关），开关一开就自动产出 66 列。
- **例外**：bridge/self-play 的**二进制 dump**（`az_selfplay` / `ingest_bridge_dump` / `postprocess_*`）把一条记录写死成 `board(f16)+stats(42 f16)+…=20328 B`，`RESHAPE(42)` 的地方要一起加宽（或先用 npz 路线绕开）。**已加守卫**：`az_bridge_ai._record_obs` 与 `match_via_sdk._dump_raw` 在写盘前检查宽度，开 fireable（66 维）时直接抛错，避免把定长记录写错位、静默产出垃圾训练数据。
- **另一条例外**：`code/my_ai/train_value_net.py` 用的是**独立旧小网** `ValueNetwork`（`value_network.py`，`STATS_DIM=42` 写死），不在本方案覆盖内；posnet 值网重训走 `az_intent` 那套（`build_model` → `network.create_model`，自动 42/66）。

### §4.2 三个训练臂（同一份终局标签、同一超参）

| 臂 | 编码 | stats 宽 |
|---|---|---|
| A（baseline） | 现役 42 维 | 42 |
| B | `AZAI_FEAT_FIREABLE=1` | 66 |
| C | `AZAI_FEAT_FIREABLE=2` | 66 |

`AntWarNetwork` / `create_model` 会自动按 env 建 66 维的 `stats_mlp`；只需在训练/采集/评估**三处都设同一个 env**。

**热启动（强烈建议，别 from scratch）**：现役 ckpt 的 `stats_mlp.0.weight` 是 `(64,42)`，直接载入 66 维网会 shape mismatch。先用工具无损扩宽：

```powershell
python code/tools/expand_stats_dim.py `
    --in checkpoints/posnet_A_k5_m32.pt `
    --out training_history/vprior/posnet_A_fireable.pt
# → class/pos/value_state 三个 stats_mlp 都变 (64,66)，新 24 列零初始化；
#   内建验证：新列=0 时与旧网 value 差 ≤1e-6（实测 5.96e-08，只是 GEMM 累加顺序）
```

扩宽后的 ckpt 里写了 `stats_dim=66`，`load_three_models` 会按它建 66 维网；**但编码端仍必须开 `AZAI_FEAT_FIREABLE`**，否则喂进去的是 42 维（会报 shape 或读错）。该端到端路径已手工验证：扩宽 `posnet_A_k5_m32` → `load_three_models` 建 66 维网 → `AZAI_FEAT_FIREABLE=2` 的 `obs["stats"]`(66) → value forward 正常。

### §4.3 验证（先看"学没学会"，再看"赢不赢"）

1. **金币曲线台阶**：`code/test_match/probe_value_coin_curve.py`（固定其他 stats、扫 `coins`）—— 重训后 `V` 应在 **90**（闪电）出现台阶、在 **60/200**（升级价）出现斜率变化；这是"把阈值学成线性可见"的直接判据。
2. **条件价值差**：同一局面下 `fireable[17]=1` vs `0`（只改 cd，其余冻结）的 `V` 差 —— 应显著为正（"现在能放闪电"本身值钱）。
3. **消融**：在 `AZAI_CAND_LIGHT_HOLD_ONLY=0`（拆掉手写限制）下测胜率。**终极判据**是：**不靠手写规则**，B/C 的胜率能追上或超过 93.8% 那条线；否则说明"特征有了但权重没学出来"，问题在标签/训练而不在表征。
4. 建议先跑 B（0/1）做干净对照，再跑 C（裕度）；若 C 明显更好，说明"还差多少钱"的信息有用。

### §4.4 若 1-15 共线

看训练后 `stats_mlp.weight[:, 42:]` 的分组（同一父级的 3 列是否几乎相同）。若是，压成 5 维：`[可建塔, 可升2级, 可升3级, 可降级, 其它]`，把省下的 19 维让给别的特征（例如 `time_to_afford_lightning = max(0, (90-coins)/income_rate)`、`liquidity_surplus = coins - max(90, next_tower_cost)` —— [resource_economy_rl_survey_20261102.md](resource_economy_rl_survey_20261102.md) 处方 1 的另外三条）。

### §4.5 顺带值得修的（不是本 PR）

- `decoder.make_position_masks` 的升级取费/EMP/中间步（§1.3）：掩码"可执行"和引擎"可执行"不一致，搜索会浪费在非法动作上，也让任何"用掩码当标签"的训练带上噪声。
- 建造价 README 与代码不一致（§1.4）：README 是给选手看的规则，建议同步成 `15·3^(n//2)·2^(n%2)`（或确认官方是否另有版本）。

---

## §5 复现

```powershell
# 冒烟（不依赖 GPU；会自动断言 Ant-Game 子模块干净、HEAD == 主仓库 gitlink）
python code/test_match/smoke_fireable_features.py
python code/test_match/smoke_fireable_features.py --verbose

# 手工看 24 维（模式 2）
$env:AZAI_FEAT_FIREABLE = "2"
python -c "from my_ai.fireable_features import fireable_features; ..."   # 见冒烟脚本里的 probe_basic
```

冒烟**不依赖 GPU**（CPU torch 即可，实测约 **7 s**）。

---

## §6 三句话

1. **fireable 条件表**：0=有空格且不在 EMP（建造价 15/30/45/90…）；1-15=场上存在**直接父级**的塔（1/5/9←BASIC、2/3/4←HEAVY、6/7/8←QUICK、10/11/12←MORTAR、13/14/15←PRODUCER，费用按目标 60/200）；16=有我方塔；17-20=冷却为 0（+费用 90/135/60/60）；21/22=基地未满级（200/250）；23=恒真。
2. **特征设计**：24 维、与动作类轴对齐、追加在 42 维之后（66 维）；模式 1 = 0/1 掩码，模式 2 = `1+clip((coins-cost)/cost, -1, 1) ∈ [0,2]`（`0` 结构不可用 / `(0,1)` 差钱 / `1` 刚好够 / `>1` 富余），两种模式严格自洽 `mode1 == (mode2>=1)`；推荐先跑模式 1 的干净 A/B、重训用模式 2。
3. **实现 + 冒烟**：**不改子模块** —— 新增 `code/my_ai/fireable_features.py`（24 类条件 + 两种模式 + `FeatureExtractor` 子类/显式包装），并把 `code/**` 里 **107 处** `FeatureExtractor` import 统一换成这个包装类；`code/my_ai/network.py` 的 `stats_dim` 自动 42/66；`AZAI_FEAT_FIREABLE` 默认 0 ⇒ 1106 个局面与 SDK 原版**逐位相同**，开时 forward/backward 正常、定向探针与 "`fireable ⊆ decoder 掩码`" 核对全过（差异全部可解释）；Ant-Game 子模块已 revert 干净（HEAD=gitlink=ef9e653）。
