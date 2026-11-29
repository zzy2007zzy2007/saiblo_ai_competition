# fireable 重训计划 —— 66 维数据 / 三臂重训 / 探针判据

> 2026-11-07 ｜ 计划文档（写代码前的方案）
> 前置：`docs/fireable_features_20261107.md`（24 维 fireable 特征已实现并冒烟，`AZAI_FEAT_FIREABLE=0|1|2`，默认关=42 维逐位不变）
> 目标：**不靠硬编码 `AZAI_CAND_LIGHT_HOLD_ONLY`**，让值网靠 fireable 输入位自己学出"cd==0 时攒钱放闪电"的经济平衡。

---

## §1 要证的判据（先定死，再跑）

现役值网 `checkpoints/posnet_A_k5_m32.pt`（42 维，terminal 标签）已知：

| 读数 | 现役值 | 判据"学会了"的门槛 |
|---|---|---|
| 金币曲线在 90 币处的折点比（左斜率/右斜率） | **1.03–1.14×** | > 1.5×（真的长出 90 台阶） |
| cd==0 vs cd>0 的金币条件比 | **0.93–1.22×** | > 1.5×（cd==0 时金币显著更值钱） |

两条都过 = fireable 值网学会了经济平衡；只过一条 = 半会；都不过 = fireable 值不值得要打问号。

**注意 tanh**：部署/训练里 `value = tanh(裸输出)`（`az_selfplay.make_three_net_fn`），但现役锚点（1.03–1.14 / 0.93–1.22×）是在**裸输出**上量的。主读数仍用裸输出（可比），tanh 后的数只作附注（tanh 单调，台阶比只会被压缩，不会凭空长出来）。

---

## §2 66 维数据怎么造：**replay 重建 state**（不用 board+stats 反推）

`collect_v2_s1/` 每局有 `az_selfplay_seed*.replay.json`（`seed` + 每回合双方**被实际执行的** ops），
`verify_replay.py` 已验证 `seed + ops` 能逐位重建终局。所以走 **replay**：

```
GameStateFacade.initial(seed, cold_handle_rule_illegal=True)   # cpp_native（与采集时同一引擎）
for step in replay["steps"]:
    for p in (0,1):
        在 decision 时刻:  # (round, player) 与 ents.jsonl 逐行对齐
            stats42 = feat.encode_stats(state, p)      # 与 npz 的 f16 stats 校验
            cost24  = _class_costs(state, p)           # 结构可用性 + 每类最便宜实例的费用
            fire1   = fireable_features(state, p, 1)
            fire2   = fireable_features(state, p, 2)
        apply_operation_list(p, ops[p])
    advance_round()
```

**为什么不反推**：`board+stats` 能拿到 `coins=stats[22]*300`、`cd=stats[26]*35`、塔数/塔等级和（board 通道 + `stats[9..12]`），
但 `_class_costs` 需要**每座塔的类型与坐标**（升级树父级关系 + EMP 覆盖范围 + `build_tower_cost(tower_count)`），
EMP 还要 `active_effects` 的圆心/半径；这些从 19×19 的 28 通道 board 反推等于重新实现一遍引擎。
replay 是**精确**的（实测 1 局 634 行，ents 校验 0 mismatch，重算的 42 维 stats 与 npz f16 差 ≤ 0.0134 = f16 量化步长），
成本只有 **0.21 s/局 ⇒ 256 局 ≈ 1 分钟**。反推省不下时间，还引入近似错误。

**额外存一张 `cost` 表（24 维）**：`-1` = 结构不可用、`0` = 免费（降级/HOLD）、`>0` = 该类最便宜实例的费用。
有了它，**任意金币下的 fireable 都能精确重算** —— 这是探针能做"一致 sweep"的关键（见 §4.2）：

```
mode1(c) = cost(c) >= 0 and coins >= cost(c)
mode2(c) = 0 if cost<0; 1 if cost==0; 1 + clip((coins-cost)/cost, -1, 1) otherwise
```

落盘：`training_history/fireable_v1/<game>.npz`（每局一个 sidecar：`fire1 (T,24) f16` / `fire2 (T,24) f16` / `cost (T,24) f32`），
**board 复用原 npz 不复制**（3.3 GB 不搬家）。训练时 `stats66 = concat(stats42, fire)`。

---

## §3 重训：三臂 + 热启动

| 臂 | 输入 | 热启动 | 用途 |
|---|---|---|---|
| **A42-ctl** | 42 维（fireable 关） | `posnet_A_k5_m32` 原样 | **对照**：同一份数据/同一超参重训一次，扣掉"换数据"的效应 |
| **B66-m1** | 66 维，模式 1（0/1） | `expand_stats_dim.py` 扩宽（新列零初始化） | fireable 0/1 |
| **C66-m2** | 66 维，模式 2（带裕度） | 同上 | fireable 带裕度 |

- 标签：**terminal**（npz 的 `value_target`，= `clip(终局 HP 差/20)`，逐 player 换号），与现役值网同口径。
- 损失：`MSE(tanh(value), target)`（与 `train_value_antwar.py` 一致）。
- 切分：**按局**（256 局，留 32 局验证），避免同局相邻帧泄漏。
- 超参三臂完全一致（epochs / lr / batch / seed / 可训练参数范围），诚实对照。
- 热启动等价性：扩展列零初始化 ⇒ step 0 的 B66/C66 与 A42 **逐位等价**（`expand_stats_dim.py` 内建验证 ≤1e-6），
  所以三臂的初始状态相同，差异只来自"训练时能不能看到 fireable"。
- 产出：`training_history/fireable_v1/ckpt/{A42,B66m1,C66m2}.pt`（三网 ckpt，只替换 `value_state`，`class_state`/`pos_state` 逐位保留）。

---

## §4 探针（核心判据）

### §4.1 两种 sweep 口径

| 口径 | 做法 | 用途 |
|---|---|---|
| **raw**（与现役锚点可比） | 只改 `stats[22]`（coins/300），其余 41 + fireable 列**逐位不动** | 直接对照 1.03–1.14×（现役就是这么量的） |
| **consistent**（部署真实路径） | `stats[22]`、`stats[3]`（safe_coin）、`stats[2]`（coin_ratio）**联动**，并用 `cost` 表按新金币**重算 fireable** | "真实部署时金币变了，网看到的整个输入会怎么变" |

- raw 口径对 66 维网是**故意不一致**的（金币变了但 fireable 还是旧值）⇒ 它只测"stats[22] 这一维自己有没有台阶"，
  是**下界**；consistent 口径才是部署时真实发生的输入变化。
- 两个口径都报，避免"用不利口径宣布失败 / 用有利口径宣布成功"。

### §4.2 cd 条件的探针

`stats[26]`（我方闪电冷却/35）钉成 0 / 0.6 / 1.0，同时用 `cost` 表把 `fireable[17]`（闪电，费用 90 恒定）按
`(coins, cd)` 重算：`cd>0 ⇒ fireable[17]=0`，`cd==0 ⇒ modefun(coins, 90)`。
其余 23 个 fireable 位不动（它们的结构条件与闪电冷却无关）。
读数：`∂V/∂coins | cd=0` vs `cd≥0.6` 的比值。

### §4.3 同时报的三个量

1. **90 折点比**：90 币左/右局部斜率比（逐局面、11 个 cd 层）；
2. **cd 条件比**：上；
3. **V(fireable[17] 从 0→1)**：同一局面、同一金币，只把 `fireable[17]` 翻成 1 的 ΔV —— "现在能放闪电"本身值多少 HP。

样本：从 256 局里抽 ~300 个真实局面（有塔 / 无塔各半，cd==0 与 cd>0 分层）。

---

## §5 可选：Q 网

`code/my_ai/az_intent/qnet_action.py` 同一套：66 维重训 Q 网，看 `∂Q/∂a` 是否更 state-conditional
（同一动作在不同 `cd`/金币状态下的相对价值是否分化）。时间不够就只写"没做 + 为什么"。

---

## §6 交付

- `code/tools/build_fireable_value_data.py`（§2）
- `code/tools/train_value_fireable.py`（§3）
- `code/test_match/probe_fireable_coin_curve.py`（§4）
- `docs/fireable_retrain_20261107.md`（结果 + 结论）
- commit（仓库身份 + `Co-authored-by` + `Session-Id` + `Session-Parent`）

---

## §7 风险与预案

| 风险 | 预案 |
|---|---|
| 256 局里 `cd==0 且 coins<90` 的局面太少 ⇒ 没法学 | 先统计分布；不够就说明"数据不够"而不是"fireable 没用" |
| fireable 列被训练成 0 权重（网络忽略它） | 直接读 `stats_mlp.weight[:, 42:]` 的范数 vs 前 42 列；接近 0 = 没学会用 |
| 重训把 42 维基线也带偏 ⇒ 无法归因 | 正是 A42-ctl 的作用；三臂同样超参 |
| 值网学会台阶但**不改变行为**（因为搜索用的是相对比较） | 明确写进结论：特征学会了 ≠ 胜率提升，胜率要另做 A/B |
