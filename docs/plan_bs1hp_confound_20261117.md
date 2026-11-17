# 计划：把 42pt 拆成「多流平均」与「格采样/训练」—— `bs1hp32sel12` + 逐流 argmax 一致率

日期：2026-11-17
上游读数：`docs/build_s1hp_vs_rule_20261117.md`（`bs1hp32 vs rule` = 83.6%；
`bs1hp32K8 vs rule` = 66.4%；`e3 vs rule` = 41.0%）

## 0. 已被指出的两个混淆变量

| 臂 | 随机流 | 候选格 | vs 规则 |
|---|---|---|---|
| `bs1hp32` | **单流**（这一局这条流） | **全部** 31.5 | **83.6%** |
| `bs1hp32K8` | K=8 平均 | 全部 | **66.4%** |
| E3（训成网） | K=128 平均 | **12 格（4 posnet-top + 8 均匀，有偏）** | **41.0%** |

* 多流平均（格集合相同）：83.6% → 66.4% = **17 pt**
* 剩下的 **~25 pt** 与「格采样 / 训练」混在一起，没分开。

## 1. 实验 A：`bs1hp32sel12`（直接量格采样的贡献）

* 候选格 = **与训练语料完全相同的 12 格**：4 个现役 `posnet_A_k5_m32` 的 `action_map[0]` top +
  8 个均匀随机，**直接 import 采集器的 `collect_pos_rng_labels.sample_cells` / `_seed_of`**，
  `dp_id = s{seed}r{round}p{player}`、`np.random.default_rng(_seed_of(dp_id))`、`n_cells=12, n_top=4`
  —— 一行都不自己写；
* **单流**（`set_rng_state` 一次不用，与 `bs1hp32` 逐字同口径）、H=32；
* 配对：`vs rule` 两批（seed 42000–42063 + 43000–43063 = **n=256**）+ `vs bs1hp32`（128 局）；
* 必报：胜率 + Wilson CI、Δhp、**选中格与 `bs1hp32` 的重合率**（影子双向 + 臂内诊断）。
* 判读：≈41~55% ⇒ **格采样是主因**；≈83.6% ⇒ 采样不是问题。

## 2. 实验 B：逐流 argmax 一致率（回答"原理"问题）

对 **30~50 个中局决策点**（门控开、`round ≥ 60`、`n_legal ≥ 20`），用 `bs1hp` 同一套 helper：

1. 全部合法格 × **K=32 条独立重掷流**（`blake2b(seed|serial|cell|k)`，与 `bs1hpK8` 同一份
   `derive_rng_state`）算 `Δ_k(cell)`；另加**真实流**（不重掷）的 `Δ(cell)`；
2. 每条流各自 argmax ⇒ 32 个"该流下最优格"；
3. 报：① 众数占比；② 两两一致率；③ 与**均匀随机基线**对照（同一 `n_legal` 上模拟抽样，
   而不是拍脑袋用 1/31.5）；④ 真实流 argmax 落在众数簇里的比例；
   ⑤ **跨流平均 Δ 的 argmax** 落在"多数流最优格"里的比例、是否等于真实流 argmax；
   ⑥ K=1/4/8/16/32 的"平均后 argmax vs 单流最优格"一致率曲线（前缀 + 随机子集两种）；
   ⑦ 真实流 argmax 在"平均 Δ 排序"里的分位（平均能不能指认这一流该选的格）。
4. 附带：这批 dp 上的 `σ_within` / `σ_between`（H=32），与
   `docs/posnet_rng_train_20261115.md` 的 1.40 / 0.29 对照。

**判读**：众数占比 ≈ 随机基线（~10%）⇒ 平均**原理上**指认不了当前流该选的格 ⇒ 42pt 结构性；
≈ >50% ⇒ 平均有效，锅在采样/训练。

## 3. 纪律

* `--workers 2`（机器上 13 进程的完整搜索 A/B 在跑，总上限 16）；实验 B 单进程。
* 复用 `light_s1hp.rollout_hp_us_after` / `lb_build_s1hp.*`；不改引擎/pyd/Ant-Game；
  不改正在跑的 A/B 驱动；`lb_build_common.py` 不再动。
* 增量提交：脚本先 commit，结果再 commit 文档（`docs/bs1hp_confound_decomposition_20261117.md`）。
