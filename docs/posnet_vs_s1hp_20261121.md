# M34 插队：**位置网（posnet）vs s1hp** —— 两个 posnet 都**惨败**（0/16、1/16）

- 日期：2026-11-21
- 目的：`checkpoints/posnet_rng_smallgeo_20261117.pt`（0.23 MB 小 CNN，OOF 捕获率 0.364）
  从没和 `s1hp` 比过 ⇒ 本节补上。同时也把**老网** `posnet_A_k5_m32.pt`（三网 ckpt 的 pos 支路）拉进来。
- 口径：镜像零和、`--rng-mode actor`（精确镜像）、32 局 = 8 seeds × 2 座位、`--workers 4`、
  ckpt = `m5_long/iter0200`（两臂同一个策略，**只换位置层**）。

## 0. ⚠️ **先更正一条口径（2026-11-21）：`POS_SOURCE=rollout` 的读数不能引用**

`AZAI_PPO_V3_POS_SOURCE=rollout` 的实现是 **8 回合 × 双方按策略 rollout × 原始基地 HP**。
它**不是**"真搜索":`docs/SEARCH_PIPELINE_README.md` 的权威口径是
**16 回合 rollout + 叶子用值网 V**（`:131` "每候选 N 次 h 回合真实引擎 rollout → **叶值网均值** → nanargmax"；
`:341` `AZAI_FLAT_EVAL` 默认 `net`；`:646` BASE 用 `MC_SCORE=net`），
而"终局 HP 差"是另一套（A4）口径。

⇒ 所以 **"原始 HP + 8 回合" 当位置层**得出的任何读数（含任何"0/16"一类）
**只能读成"这个口径不能用"**，**不能**读成"真搜索不如 s1hp"。
真搜索口径的位置层见 `POS_SOURCE=vleaf`（`AZAI_PPO_V3_POS_VLEAF_*`）：
`clone → 落 op → 双方策略推进 H=16 → **叶值网 V(leaf)**（根视角、tanh）→ argmax`，
实测 **p50 521 ms / p90 674 ms**（⇒ 只用于评测，训练用不起）。

## 1. 实现

`AZAI_PPO_V3_POS_SOURCE=posnet`（默认不用 ⇒ 逐位不变）：

* 取分：`action_map[cls]` 在**合法格**上 `lexsort(-score, x, y)` 取 argmax + `can_apply` 校验
  （与 s1hp 同一破平序）；
* 只对**格子型类**启用（默认 `0,17`，`AZAI_PPO_V3_POSNET_CLASSES`）⇒ 覆盖面与 s1hp **一致**
  （类 16/1-15 本来就都是 catalog，见 M27）；
* **两种 ckpt 都支持**（按 ckpt 路径缓存，支持两臂不同网）：
  * 新网（有 `small_net`/`arch`/`geo_spec` 键）⇒ `pos_small.load_pos_small`；
  * 老网（三网 ckpt）⇒ 新写的 `_PosNetOld`（`pos_model(board, stats)["action_map"]`，与
    `train_pos_rng.py:200` 同一个调用）；
* eval 新增 `--posnet-a/--posnet-b`。

**推理成本（实测，真 facade）**：

| 位置层 | p50 | 说明 |
|---|---|---|
| **posnet（新，0.23 MB）** | **3.08 ms** | 首调用 1.9 s（懒加载+CUDA init） |
| **posnet（老，6.44 MB）** | 4.50 ms | 走三网 ckpt 的 pos 支路 |
| s1hp（现役） | 107 ms（建塔）/ 67 ms（闪电） | ⇒ posnet 便宜 **35×** |

## 2. 结果（三组，各 32 局；`A` 见下表）

| 实验 | A 胜 | Wilson 95%CI | Δhp(A−B) | 配对（双杀/1-1/双杀）|
|---|---|---|---|---|
| **新 posnet vs 老 posnet** | **3/16 = 18.8%** | 6.6–43.0% | **−5.88 ± 1.20** | 0/3/5 |
| **新 posnet vs s1hp** | **0/16 = 0.0%** | 0–19.4% | **−19.00 ± 1.83** | 0/0/8 |
| **老 posnet vs s1hp** | **1/16 = 6.2%** | 1.1–28.3% | **−14.19 ± 2.02** | 0/1/7 |

（第一组只跑了 16 局，后两组各 16 局；三组均无截断、无非法 op。）

分座位（都是"座位 1 略好"，与已知的座位不对称一致）：

| 实验 | A 坐 p0 | A 坐 p1 |
|---|---|---|
| 新 vs 老 | 1/8（−7.25） | 2/8（−4.50） |
| 新 vs s1hp | 0/8（−20.88） | 0/8（−17.12） |
| 老 vs s1hp | 0/8（−14.75） | 1/8（−13.62） |

## 3. 判定（按预注册判据）

> | 结果 | 结论 |
> |---|---|
> | ≥58% | 用网络替代搜索 |
> | ≈50% | 打平（仍用 posnet，便宜 35×）|
> | ≤42% | 小网不如 s1hp |

**实测 0/16（新网）、1/16（老网）⇒ 落在第三段的最极端处：**

> **两个位置网当"argmax 位置层"都远不如 s1hp**（新网 −19.0 HP / 老网 −14.2 HP），
> 便宜的 35× **完全不值**。⇒ **`POS_SOURCE=posnet` 不采纳**，E3 长训练仍用 **s1hp**。

**为什么这么惨（机制，可检验）**：把一个**近乎常数**的 `action_map` 拿来做 argmax，
等于退化成"永远选同一个格（按 (x,y) 字典序第一个）"—— 这正是 M26 里 `catalog` 的病
（518 次建塔只用 43 格、p0 55% 在 (6,9)），而 M26 实测**均匀随机都比 catalog 好 20pp**。
老网虽然闪电通道 Spearman +0.738，但**建塔通道只有 +0.046**（几乎无信号）
⇒ 在建塔这个主导类上它就是在"死磕一格"。
⇒ **结论：位置网的瓶颈不是精度，而是"argmax 单点 = 常数落点"这个用法**。
如果以后要用它，正确用法是**当先验/打分器喂给搜索**（top-K 候选 + 阶段 2 打分），
**不是**直接 argmax 当位置层。（这也解释了 `docs/posnet_rng_train_20261115.md` 第 8 条为什么把
"搜索内落点探针 + 镜像 A/B"排在"采数据重训"之前。）

## 4. 复现

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe; CK=training_history/ppo_v3_m5_long/iter0200.pt
$P -u code/test_match/eval_ppo_v3_vs_ppo.py --ckpt-a $CK --ckpt-b $CK \
   --games 8 --workers 4 --rng-mode actor \
   --pos-a posnet --pos-b s1hp --posnet-a checkpoints/posnet_rng_smallgeo_20261117.pt
# 老网：--posnet-a checkpoints/posnet_A_k5_m32.pt
```
