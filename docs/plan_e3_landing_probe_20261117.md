# 计划：把 E3 小位置网接进搜索/探针，量它的**落点价值**

日期：2026-11-17
上游：`docs/posnet_rng_train_20261115.md` §14/§15、`docs/checkpoints.md` §2.13
产物：`code/my_ai/az_intent/pos_geo.py`、`code/my_ai/az_intent/pos_small.py`（+ 接线）、
`code/test_match/probe_landing_e3.py`、`docs/e3_landing_probe_20261117.md`

---

## 0. 一句话

E3（58,584 参数、6×32 从零训 + 12 张现算几何图）在**静态 OOF** 上赢麻了（捕获率 +0.364 vs incumbent
−0.119），但**静态排序好 ≠ 落点好**：它从没被放进搜索/反事实口径量过。本计划做三件事：
①把几何特征抽成**单一实现**（训练与推理同一份代码）；②加一个**默认零影响**的 E3 推理 wrapper + 搜索接线；
③用现成的反事实探针框架量「闪电(17) / 建塔(0) 的落点 HP」，**判据 = E3 的落点价值配对差 CI 排除 0**。

## 1. 纪律（硬约束）

1. **默认路径逐位不变**：所有新代码只在 `AZAI_POS_SMALL_CKPT` 非空时执行；不设 ⇒ 一个字节都不跑。
   验证方式见 §5（改前 dump / 改后 dump 逐位 diff）。
2. **纯只读/新增**：不改 `Ant-Game/`、不改引擎、不新建 pyd、不改搜索的默认数学。
3. `torch.set_num_threads(1)`；探针 `--workers ≤ 4`（机器上另有 6-worker 采集在跑，总进程 ≤12）。
4. 增量提交：`pos_geo.py` + wrapper 先 commit；探针出结果再 commit 文档。
5. **报告诚实**：E3 的落点价值若没有优于 incumbent，照实写，不为"A/B 有名目"硬推。

## 2. 件 1：`code/my_ai/az_intent/pos_geo.py`（单一实现）

**问题**：`build_geo_v2` 现在只活在 `train_pos_rng.py`（训练脚本）里。推理侧若**重写一遍**，
两份实现一旦漂移，ckpt 的输入分布就错了 —— 而且是**静默**错（loss 会涨，但没人会去看）。

**做法（反向 import，不复制粘贴）**：

- 把 `build_geo`（v1，8 通道）与 `build_geo_v2`（12 通道）的实现**原样搬进** `pos_geo.py`；
- `train_pos_rng.py` 改成 `from my_ai.az_intent.pos_geo import build_geo, build_geo_v2`
  ⇒ 训练脚本与推理 wrapper 引用**同一个函数对象**（`is` 相等，可用 `assert` 钉住）；
- 接口：`build_geo_v2(board: np.ndarray (28,19,19) float32, player: int) -> (12,19,19) float32`
  （批量形态 `(N,28,19,19)` 同样支持，与训练脚本逐字一致）；
- 常量：`GEO_V2_CH = 12`、`GEO_V2_CHANNEL_NAMES`（逐通道名字，供自检/文档）、
  `GEO_V2_SPEC_KEY = ("build_geo_v2", 12)`；
- 自检：`assert_geo_spec(ckpt["geo_spec"])` —— 从 ckpt 里那串人话 `"build_geo_v2（12 通道；…）"`
  解析出函数名 + 通道数，和 `GEO_V2_SPEC_KEY` 不一致就**响亮失败**（不静默降级）。
  另外 wrapper 加载时再断言首层 conv `in_channels == 28 + 12`。

**成本**：文档口径「单 dp <0.1 ms」。本计划要求**实测**（§5 会给实测量，不达标就优化热点，
但**不许改动数值语义**：任何等价改写都要附 old-vs-new 的 max|Δ| 对拍）。

## 3. 件 2：`code/my_ai/az_intent/pos_small.py`（推理 wrapper）

- `load_pos_small(path)`：读 `{"small_net", "arch", "geo_spec", "meta"}` → 用
  `train_pos_rng.make_small_posnet(**arch)`（**架构也复用同一个构造函数**，不重写）→
  `load_state_dict` → `eval()` + `requires_grad_(False)`；
- `PosSmall.action_map(board, player)` → `(24,19,19) float32`：
  `inp = cat([board(28), build_geo_v2(board, player)(12)], 0)[None]` → net → `["action_map"][0]`；
- `PosSmall.action_map_state(st, player, feat)` / `action_map_obs(obs, player)`：
  用**同一个** `FeatureExtractor(max_actions=96)` + `np.zeros(96)`（= 采集/训练时的编码口径）；
- `make_pos_prior_fn(ckpt, feat, base=None)`：**照现役 `pos_prior_fn` 的签名**
  `(state, player, net_out, pinned_classes, is_root) -> action_map | None`：
  只覆盖 `pinned_classes` 那些类通道（joint 模式 = 全部合法类），其余通道原样；
  若 `base` 非 None 则先跑 base，再在它的结果上覆盖（可叠加 `AZAI_POSPRIOR`）。

**接线点（已查清）**：现役 pos 先验的唯一注入点是
`BundleMCTS.pos_prior_fn`（消费方 `bundle_mcts.py:1061-1065`「拿到 net_out 之后、sample_bundle 之前」），
提供方 `eval.py:_make_value_pos_prior`，**部署侧装配点是 `code/test_match/az_bridge_ai.py:1265-1272`（`ppf`）**。
⇒ 接线 = 在那一块后面加一个 `if AZAI_POS_SMALL_CKPT:` 分支，把 `ppf` 换成
`pos_small.make_pos_prior_fn(ckpt, feat, base=ppf)`。默认（env 空）⇒ `ppf` 原样 ⇒ 逐位不变。

> 为什么不用「在 `bundle_mcts._expand` 里无条件覆盖」：那会让**所有**搜索入口（eval/selfplay/
> unified）在设了 env 时行为都变，且与现役先验的优先级关系不明；走 `pos_prior_fn` 则天然继承
> 「只在根节点 / 只对 legal 类」的既有语义，且**零新增调用点**。

## 4. 件 3：`code/test_match/probe_landing_e3.py`（落点探针，只读）

**复用**（直接 import，不改）：`counterfactual_probe.py` 的
`Replayer / _census_one / rollout_to_end / _apply_and_check / pick_action / env_of / stat / _t975 /
ALL_CLASSES / CELLS_VALID`，抽样照抄
`counterfactual_posnet_lightning.py:build_plan`（同一 rng 顺序 ⇒ 同 seed 下与旧读数可对齐）。

**口径**（与闪电探针档 1a 逐位一致）：
`Γ(s,x) = 施加 x 后双方 HOLD 到终局的己方视角血差`，`Δ(x) = Γ(s,x) − Γ(s,HOLD)`。

**三个（+1）先验**，同一 dp 上比：

| 臂 | 落点 | 说明 |
|---|---|---|
| ① incumbent `posnet_A_k5_m32` | `am[cls]` 在**合法格**上 argmax | 基线；闪电已知 +3.724 HP |
| ② **E3** | E3 `action_map[cls]` 同口径 argmax | 本计划的主角 |
| ③ geo0（消融） | E3 但把 12 张几何图**置 0** | 「geo 通道贡献」的隔离；不是 G 臂（G 的 312 参数没落盘） |
| ④ 启发式（探针主口径） | `pick_action(cls)`（闪电 = 敌蚁最多格；建塔 = STRATEGIC_BUILD_ORDER 首个合法格） | 已知锚点 +4.100（闪电） |

**类**：`17`（闪电）与 `0`（建塔），各 ~20 个**中局** dp（回合 ∈ [60, 400)，两类都必须合法）。

**输出**：每类 × 每臂的 `Δ mean / std / 95%CI / 正% / 中位`；**按 dp 配对差**（E3 − incumbent）的
mean + t-CI（外加按局 cluster bootstrap 复核）；「E3 argmax 在 incumbent 排序里的分位」
与「incumbent argmax 在 E3 排序里的分位」；两臂落点是同一格的比例。

**判据（上 A/B 的闸门）**：E3 − incumbent 的**配对差 95%CI 排除 0 且 mean > 0**。
不满足 ⇒ 照实写「落点价值没有优于 incumbent」，**不上镜像 A/B**。

**样本量与「扩展读数」的预注册**（在跑之前写死，避免看到数字再挑样本量）：
- 主读数 = **每类 20 dp**（任务书口径，成本 ≈ 2 min）；
- 配对差的 σ 主要由「两臂落在不同格」贡献（历史：落点价值的 spread ≈ 2.3 HP，随机↔最优），
  n=20 的 iid t-CI 半宽约 ±2.4 HP ⇒ **可能不足以判定**；
- 因此预先规定：若主读数的配对 CI 半宽 > 2 HP（= 判定力不足），**追加**一次
  「扩展读数」（每类 80 dp、**不同抽样 seed**、同一口径）作为独立复现；
  结论必须**同时**引用主读数与扩展读数，两者不一致就写「不一致」，不许只报有利的那一个。
- 无论过没过，四个臂 + 配对 + 名次分位都**全量报告**（含 geo0 消融与启发式锚点）。

**成本**：20 dp × 2 类 × 5 条 rollout/dp ≈ 200 条 HOLD-to-end rollout
（实测 ≈ 2 s/dp 串行，含 3 次前向 + 271 格 `can_apply` 过滤）⇒ `--workers 4` 下 <1 min；
扩展读数（80/类）≈ 3 min。`--games 96` 只用于 census（≈ 15 s）。

## 5. 验收清单

1. `pos_geo` 与旧实现：同一批真 board 上 `max|Δ| == 0`（逐位）；
2. `train_pos_rng.build_geo_v2 is pos_geo.build_geo_v2` ⇒ True；
3. geo 单 dp 墙钟（报实测值）；
4. **零影响**：`probe_e3_zero_impact.py` 在**同一 dp** 上 dump
   `action_map / head_logits / 候选 bundle 清单 / chosen / visits / leaf 值`，
   改动前 vs 改动后（env 不设）逐位相同；再设 `AZAI_POS_SMALL_CKPT` 跑一次确认**确实变了**（否则接线是死的）；
5. 探针出数：三/四臂表 + 配对 CI + 判据结论。

## 6. 已知风险（写在这里，出结果时逐条回答）

1. **静态 OOF 好 ≠ 落点好**：OOF 是「12 格排序的捕获率」，落点是「argmax 那一格真的值多少 HP」。
   argmax 对**标签噪声**最敏感（OOF ρ 只有 0.25）；E3 的 in-sample=1.000 说明它**拟合了 60 局**，
   换到反事实终局口径可能没有优势。
2. **口径差**：训练标签是 `Δhp_us@32`（8 折视界内的血量变化，K=128 条流平均），探针是
   **双方 HOLD 到终局**的血差。两者不是同一个量 ⇒ E3 可能「学对了 32 步、押错了终局」。
3. **分布差**：训练 dp 是 `chan60_k128.npz` 里**建塔类**的 12 格（60 局 selfplay），
   探针 dp 来自 `collect_v2_s1` 的 256 局 replay，且闪电类的合法格 ~271 个（不是 12 个）。
   ⇒ E3 在闪电通道上**没被训练过落点**（12 格标签只覆盖建塔），闪电落点大概率是「未训练行为」。
   **这条如果成立，就是本探针最重要的结论**（比数字本身重要）。
4. **单条 rollout 的确定性**：1a 档双方 HOLD ⇒ Δ 无采样噪声（历史已对拍两次逐位一致），
   所以 n=20 的 CI 反映的是**局面异质性**，不是 rollout 噪声。

## 7. 交付

- commit ①：`pos_geo.py` + `pos_small.py` + `train_pos_rng.py`（反向 import）+ `az_bridge_ai.py`（env 门控接线）
  + `probe_e3_zero_impact.py` + 零影响对拍结论
- commit ②：`probe_landing_e3.py` + `docs/e3_landing_probe_20261117.md`（口径 + 对比表 + 判据 + 风险）
  + `docs/checkpoints.md` §2.13 补「wrapper 用法」一行
