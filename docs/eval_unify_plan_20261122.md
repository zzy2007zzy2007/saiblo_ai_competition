# 评测层统一（`arms.py` + `stats.py` + 一个 runner）—— 计划（2026-11-22）

> 状态：**已按用户 2026-11-22 的第二意见收窄范围（见 §9 修订）**。
> 触发原因：2026-11-21 一晚上 5 个 bug **全部**出自"评测层被重复实现了 4 遍"。
>
> ⚠️ **§9 是最终版本**：只做"两个外科手术" + 一个"搜索管线阶段 2 开关"；
> §4 的 P2/P3/P4 分期迁移**取消**（被判定为过度设计）。

## 0. 一句话

**不重构被测系统（SUT），只重构"怎么跑对局、怎么算结果"。**
把 4 个入口 ~2600 行的重复逻辑收敛成 `arms.py`（臂 = 入口脚本 + 完整 env）+
`stats.py`（只读 `RESULT` 行）+ 一个统一 CLI；**每个开关只在一个地方定义**。

---

## 1. 动机：今晚的 5 个 bug 与它们的来源

| # | 症状 | 根因 | 出自 |
|---|---|---|---|
| 1 | `AZAI_PPO_FORCE_UPGRADE_*` 静默失效 | 脚本有 **env 白名单**，不在名单里的 `AZAI_*` 被 `unset` | `_m20_ppo_vs_external.sh:75-82` |
| 2 | 第一次跑到的是 **m5** 而不是 E3 | 脚本读 `AZAI_PPO_CKPT`，调用方传了 `CKPT=` | 同上 |
| 3 | `summary.json` 报 `n_valid=0`（实际 12 局有 `verdict=engine`）| 统计跟着"文件名后缀"走，后缀一变就认不出 | `_m20_summarize.py` |
| 4 | `AZAI_PPO_POS_SOURCE=flatroll` 直接崩 | bridge 自己维护 `catalog\|s1hp` 白名单，与 `ppo_v3_pos.POS_SOURCES` 不同步 | `ppo_bridge_ai.py:192-205` |
| 5 | 日志硬编码打印 `POS_SOURCE=catalog`（误导我判读）| 打印字符串写死，不读真实生效值 | `eval_ppo_v3_vs_rv4.py:317` |

⇒ 共同结构：**同一个概念（"这一臂是什么配置"）在 4 个地方各实现一次**。

## 2. 现状盘点（要收敛的东西）

| 入口 | 行数 | 用途 | 座位约定 | env 传递 | 统计 |
|---|---|---|---|---|---|
| `_tmp_ladder.py` | ~750 | 搜索臂镜像 / vs exe | `7R` token | 子进程继承（整 env）| 自己算 |
| `ab_search_modes.py` | 534 | 搜索镜像 A/B（`--paired-sides`）| A=挑战臂 | 自己拼 | 自己算 |
| `eval_ppo_v3_vs_ppo.py` | 555 | PPO 镜像 A/B（**进程内**，快）| A=挑战臂 | `set_pos_source_override` | 自己算 |
| `eval_ppo_v3_vs_rv4.py` | 346 | PPO vs rv4（进程内）| — | `POS_FN` 覆盖 | 自己算 |
| `_m20_ppo_vs_external.sh` | 251 | PPO vs exe | A=挑战臂 | **白名单** ⚠️ | 转调 `_m20_summarize` |
| `_m20_summarize.py` | 225 | 上面那套的统计 | — | — | ⚠️ 后缀敏感 |

⇒ 合计 ~2660 行，其中**至少 60% 是四个"座位/胜负/Δhp/配对"实现的互相复制**。

## 3. 目标设计

### 3.1 `code/test_match/arms.py` —— 臂就是"入口 + 完整 env"

```python
@dataclass(frozen=True)
class Arm:
    name: str                       # 实验里的短名（日志/结果都用它）
    entry: str                      # 仓库相对路径：*_bridge_ai.py / *_pkg/main.py / *.exe
    env: Mapping[str, str] = {}     # **完整** env（不做白名单、不做过滤）
    kind: str = "search"            # search | ppo | external（只影响统计口径与超时默认）
    def to_spec(self, seed: int, seat: int) -> dict: ...
```

* **取消白名单**：`env` 就是臂的一部分，原样传给子进程（继承父 env + 覆盖）；
* 提供现成构造器免得每处手写 30 项：

```python
BASE_SEARCH   = arm_search("BASE",   "code/test_match/az_bridge_ai_flat.py")
BASE_PPO_E3   = arm_ppo("E3",        ckpt="training_history/ppo_v3_e3_long/iter0150.pt",
                        pos="s1hp")
RV4           = arm_external("rv4_pkg", "code/test_match/rv4_pkg/main.py")
RUNNERUP      = arm_external("runnerup", "其他版本ai/.../ai_cpp_lure_v4.exe")
```

* **`BASE_SEARCH` 的 env 从 `_us_vs_external.sh:68` 的串解析出来**（单一真相源），
  并在 `arms.py` 里附一条断言：解析结果 == `az_bridge_ai_flat.py` 的 `BASE` dict（30 项）。

### 3.2 `code/test_match/stats.py` —— 只认 `RESULT` 行

```python
def parse_results(logdir: Path) -> list[Row]     # 扫 *.log 里的 `RESULT ...`（唯一真相源）
def summarize(rows, *, a_name, b_name) -> Summary
    # wins/losses/draws/winrate + Wilson + dhp_mean ± se + 配对(双杀/1-1/双杀)
    # + 分座位 + 僵局/无效分类 + 每局 rounds/hp/coins
def mech_from_stderr(logdir) -> dict             # 机制读数（ops/回、类直方图、否决率…）
```

* **不看文件名后缀、不看各脚本自产的 json**；`RESULT` 是 `match_via_sdk` 唯一稳定的输出；
* `n_valid` 的定义：`verdict in {engine}` 才算有效；`aborted/no_side/truncated` 单列；
* **硬编码字符串一律禁止**（bug #5）：所有打印的配置值都从实际生效的 dict 里取。

### 3.3 `code/test_match/run_eval.py` —— 一个 CLI 跑所有对局

```bash
python code/test_match/run_eval.py --a BASE --b P3 --seeds 7-14 --jobs 8 \
    --set A.AZAI_POSPIN=mc_quiet_ppo        # 单点覆盖，写进日志与 json
python code/test_match/run_eval.py --a E3 --b RV4 --games 64 --workers 6 --fast
```

* `--fast` ⇒ 走**进程内**路径（PPO/PPO 或 PPO/rv4，今天的 `eval_ppo_v3_*` 内核）；
  否则走 `match_via_sdk`（搜索臂、exe）；
* 输出统一目录：`match_results/runs/<tag>/{logs,dec,stderr,summary.json,config.json}`；
* 启动时**打印完整的 A/B env 与"实际生效值"**（含 ckpt 的 sha1 前 8 位）⇒ 杜绝 #2/#5。

### 3.4 两阶段协议（**轻量适配器，不重写 AI**）

```python
class ClassSource(Protocol):     # 阶段 1：给出 [(类, 先验)]
    def propose(self, state, player) -> list[tuple[int, float]]: ...
# 现成实现：mc_quiet / econ_rank / ppo / ppo_distill / scripted

class PositionSource(Protocol):  # 阶段 2：给定类，给出位置（或 None = 该类自带位置）
    def place(self, state, player, cls) -> tuple[int, int] | None: ...
# 现成实现：catalog / s1hp / flatroll / posnet / vleaf / random
```

* 目的只是**让交叉组合一条命令可配**（如"PPO 类 + flatroll 位置"）；
* 实现方式：薄适配层转调现有 `POS_FN` / `POSPIN` / `mc_quiet_choose`，**不改它们的内部逻辑**。

## 4. 迁移步骤（每期可独立回滚）

| 期 | 内容 | 验收 |
|---|---|---|
| **P1** | 新建 `arms.py` + `stats.py`（**只新增文件，不改任何现有脚本**）| 能用 `stats.py` 复算 M38/E3 vs 亚军 = **0/16、Δhp −27.375**；复算 M42 |
| **P2** | 新建 `run_eval.py`（走 `match_via_sdk` 与进程内两条路径）| 用同一 seeds 跑 P3 vs BASE，与 `_tmp_ladder` 结果**逐位一致** |
| **P3** | 把 4 个旧入口改成薄壳（保留 CLI 兼容，内部转调 P1/P2）| 旧命令输出不变；`git diff` 后旧脚本 < 60 行 |
| **P4** | 两阶段适配器 + 删掉重复统计代码 | 一次交叉组合实验（PPO 类 + flatroll 位置）能一条命令跑通 |

**硬约束**：P1 期间 M42 在跑 ⇒ **只新增文件，绝不修改现有脚本**（纪律 §5.0c）。

## 5. 回归验证（这是"重构没引入变化"的唯一证据）

1. **统计层**：`stats.py` 复算已知批次
   * M38 `E3 vs 亚军` ⇒ 必须得到 `16 局 / 0 胜 / Δhp −27.375±1.805`；
   * M40 `R=0..16 vs rv4` ⇒ 必须得到 `85.9 / 73.4 / 45.3 / 34.4 / 15.6%`。
2. **运行层**：同一 seeds 用 `run_eval.py` 重跑 P3 vs BASE（16 局），
   胜负/回合数/hp/coins 与 `_tmp_ladder` 的 `RESULT` 行**逐位一致**。
3. **配置层**：`arms.py` 的 `BASE_SEARCH.env` 与 `_us_vs_external.sh:68` 串、
   与 `az_bridge_ai_flat.py` 的 `BASE` dict **三方一致**（30 项）——已成为 CI 式自检。

## 6. 风险与回滚

| 风险 | 缓解 |
|---|---|
| 重构期间跑了实验 ⇒ 结果不可比 | P1 只加文件；P2 起用独立 tag，不复用旧 tag |
| `stats.py` 与旧统计口径不一致 | 先用它复算 2 个已知批次，数值必须逐位相同 |
| 进程内路径与子进程路径行为不同 | `--fast` 只用于 PPO 系；搜索臂一律走子进程 |
| 旧的 4 个入口被别处引用 | P3 保留薄壳 + CLI 兼容，不删参数 |

## 7. 明确**不做**的事

* ❌ 不重写 AI 管线（`bundle_mcts` / `ppo_v3_pos` / `mc_quiet`）——现在是搜索期，SUT 要稳定；
* ❌ 不改座位约定（A = 挑战臂 / B = 现役，见 `CLAUDE.md`）；
* ❌ 不改 `RESULT` 行格式（下游脚本都在读它）；
* ❌ 不新建第二套日志目录规范（沿用 `match_results/ladder_logs/<TAG>`，新增 `match_results/runs/<TAG>` 作为软链/归并视图）。

## 8. 完成后的预期收益

1. **加一个开关只改一处**（`arms.py` 的构造器），白名单/漏传类 bug 归零；
2. 任何两组对局（搜索/PPO/外部）用**同一条命令**跑、**同一套统计**读；
3. 每次实验自动落 `config.json`（含完整 env + ckpt sha1）⇒ **可复现性从"靠文档"变成"靠产物"**；
4. 两阶段交叉组合（`ClassSource × PositionSource`）成为**一条命令**，而不是三次改代码。

---

## 9. 修订（2026-11-22，用户第二意见后的**最终范围**）

### 9.0 为什么收窄

用户指出："**给搜索管线加一个 catalog / s1hp 的二阶段模式就行，PPO 的一阶段之前已经做好了**"——核查后成立：

```
`az_bridge_ai.decide()` 里位置是**烘在** `HIGHLAND_CELLS` + 束构造里的
⇒ 搜索管线**没有**可插拔的位置函数（阶段 1 有 `AZAI_POSPIN`，阶段 2 什么都没有）
⇒ 真正缺的只有**一个开关**，不是一整套框架迁移
```

⇒ **§4 的 P2 / P3 / P4 全部取消**（判定为过度设计）。

### 9.1 交付物（最终，只有 4 项）

| # | 内容 | 改哪里 | 验收 |
|---|---|---|---|
| **A** | **`AZAI_SEARCH` 扩两个取值：`catalog` / `s1hp`**（与 `flat` / 稀疏 UCB / `mcts` **同一轴**）| `az_bridge_ai.py:1392` 的分派 + 新 `my_ai/az_intent/stage2_eval.py` | 默认（不设 `AZAI_SEARCH`，或 `flat`）**逐位不变**；`catalog`/`s1hp` 真的被调用（计数器 `stage2_calls` 证明）|
| **B** | env 白名单 ⇒ **直通** | `_m20_ppo_vs_external.sh` | 传 `AZAI_PPO_FORCE_UPGRADE_R=30` 时，桥的启动打印里能看到它 |
| **C** | `n_valid` 只认 `RESULT` 行 | `_m20_summarize.py`（或改用新 `stats.py`）| 复算 M38 = `16 局 / 0 胜 / Δhp −27.375±1.805` |
| **D** | 删硬编码打印 | `eval_ppo_v3_vs_rv4.py:317` | 打印值 = **实际生效**的 env |

### 9.2 明确**不做**

* `run_eval.py` 统一 CLI（P2）、4 个入口改薄壳（P3）、`ClassSource×PositionSource` 抽象（P4）；
* `arms.py` / `stats.py` 保留，但**只当工具**（不强制把其它脚本迁到它们上面）。

### 9.3 改完之后应能一条命令跑（目标）

```bash
# ① PPO 类 + s1hp 位置（用户点名要的组合）—— 缺的就是 AZAI_POS2=s1hp
AZAI_POSPIN=mc_quiet_ppo AZAI_POS2=s1hp  az_bridge_ai_p3.py    vs  az_bridge_ai_truebase.py
# ② 搜索类 + s1hp 位置
AZAI_POSPIN=mc_quiet      AZAI_POS2=s1hp  az_bridge_ai_flat.py  vs  az_bridge_ai_truebase.py
# ③ 现役（阶段 2 = 束构造，行为不变）
AZAI_POSPIN=mc_quiet      AZAI_POS2=bundle
```

### 9.4 顺序（受纪律 §5.0c 约束）

1. **M42 批次跑完**（期间不改 `code/`）；
2. 先做 **B / C / D** 三个外科手术（不碰对局逻辑，风险最低）；
3. 再做 **A**（`AZAI_POS2`）：必须先 `_smoke_arm.sh` + 一条"`bundle` 档逐位不变"的自检；
4. 回归：`bundle` 档用同一 seeds 复跑 2 局，`RESULT` 与现役**逐位一致**。

### 9.5 阶段 2 求值器：catalog / s1hp 与 flat / UCB / mcts 并列（用户第三意见后的**正确设计**）

#### 9.5.0 复盘：§9.1 的旧设计（`AZAI_POS2` 轴）为什么错

```
旧设计：另开一个轴 `AZAI_POS2 ∈ {bundle, catalog, s1hp}`
错在：把"位置选择"当成与阶段 2 无关的新事
实际：README §1.2/§1.3 —— 阶段 1 产出的是**完整候选束**（位置已在束里），
      阶段 2 = "给这些束**打分选优**"，`flat` / 稀疏 UCB / `BundleMCTS` 就是三种打分实现
⇒ catalog（用 action_map 分值）与 s1hp（用 ΔHP 打分）**也是在给同一批束打分**
⇒ 属于同一个枚举，不该另开一轴。用户第三意见成立。
```

#### 9.5.1 最终设计：`AZAI_SEARCH` 取值表

| `AZAI_SEARCH` | 阶段 2 怎么给候选束打分 | 代价/决策 | 现役 |
|---|---|---|---|
| **`flat`**（部署） | 每束 N 次真实引擎 rollout（H 回合）→ 叶值网均值 → argmax | ~3 s | ✅ 默认 |
| `mcts`（缺省值，勿混） | BundleMCTS 的 PUCT 树（ITERS=256 / DEPTH=4） | ~3 s | — |
| ~~`unified`~~ | **不是阶段 2 的可选实现**：`AZAI_SEARCH=unified` 是**死支**（README §7「没有任何对局读数」）；真正的 unified 属**阶段 1**（`AZAI_CAND_MODE=unified*` → `unified_cand.py`）| — | ❌ 死支 |
| （flat 内）`AZAI_FLAT_SPARSE_UCB=1` | 稀疏树 UCB 替换 flat 的评估器 | ~3 s | B 层 |
| **`catalog`**（新） | 每束取该 op 的 action_map 分值（建塔=格子值；拆/升级=通道值；闪电=固定值）→ argmax | **~1 ms** | ❌ 新 |
| **`s1hp`**（新） | 每束打出去后**静默推到底**（双方 HOLD）→ 终局 ΔHP → argmax | **~70-110 ms** | ❌ 新 |

#### 9.5.1b ⚠️ 已有先验（**别当成新问题**）：flatroll vs s1hp 昨天就测过

```
`docs/pos_flatroll_vs_s1hp_20261121.md`（M34，2026-11-21，**PPO 位置层**口径）：
  A(flatroll) vs B(s1hp) = **5/8 = 62.5%**、Δhp **+2.50 ± 6.22（t=0.40 ⇒ 不显著）**
  成本：flatroll **~13 s/位置**（24-50 min/局） vs s1hp **~107 ms**
⇒ 原文结论：「**不能说 flatroll 比 s1hp 强，也不能说等价**」
⇒ 也就是说「**rollout 值不值 30 倍成本**」这个问题，**已经被'不显著 + 120× 成本'回答过了**
```

因此本方案的价值要**如实降级**为：

| 价值 | 说明 |
|---|---|
| ✅ **部署提速** | 把搜索管线的阶段 2 从 flat（3.1 s/决策）换成 s1hp（~0.1 s）或 catalog（~1 ms） |
| ✅ **`catalog` 是唯一没测过的便宜档** | 它从没被当"束打分器"用过 |
| ❌ **不是棋力改进** | 先验很强：M34 已表明"换成 s1hp 在强度上分辨不出" |
| ⚠️ **仍需外部验证** | 按 §5.0a：任何"不掉"都要过 rv4 64 局 + 亚军 16 局，否则只能说"镜像不掉" |

#### 9.5.1c 收益（修正后的说法）

阶段 2 从"只有秒级实现"变成"毫秒 / 百毫秒 / 秒级三档" ⇒ 能回答一个**部署向**问题：
**"把阶段 2 换成便宜档，强度掉不掉？"** —— 预期"不掉"（M34 先验），若成立则部署提速 ~30×。

#### 9.5.2 最小实现（不重构）

```
新增 code/my_ai/az_intent/stage2_eval.py
    class Stage2(Protocol):  def choose(self, bundles, state, player) -> int
    class CatalogStage2   # 复用 action_map（与 `_pos_catalog` 同源）
    class S1hpStage2      # 复用 light_s1hp.rollout_hp_us（**返回绝对 HP ⇒ 必须取差分**）
    def make_stage2(kind) -> Stage2 | None     # kind ∈ {catalog, s1hp}

改 az_bridge_ai.py:1392 的分派（**只加一个 if**）：
    if _search_kind in ("catalog", "s1hp"): _stage2 = make_stage2(_search_kind)
    elif flat / unified / else: 原样不动
⇒ 不设 / `flat` / `mcts` 时**逐位不变**（新分支不进）
```

#### 9.5.3 必须同时做的护栏

```
① `AZAI_EXPECT_MECH` 增加机制名 `stage2_catalog` / `stage2_s1hp`
② 每决策计数器 `stage2_calls`，收尾断言 >0，否则 `[FATAL][mech]` + rc=2
③ 启动打印**实际生效**的 stage2 类型（禁止硬编码字符串）
④ README §1.3「`AZAI_SEARCH` 只有 3 个有效值」必须改成 5 个
⑤ README §2.4 / §3.1 矩阵、§1.4 有效性表同步更新
```

#### 9.5.4 验收

```
① 逐位不变：同一 seeds 复跑 2 局，`RESULT` 与现役完全一致
② 三档对比（阶段 1 固定为 BASE 的 mc_quiet）：flat vs s1hp vs catalog
   · 镜像是机制探针；按纪律 §5.0a，**要叫"更好"必须过 rv4 64 局 + 亚军本体 16 局**
③ 先验：s1hp ≈ flat（今晚已多次证明"评估精度不是瓶颈"）⇒ 若成立，部署可提速 ~30×
```

### 9.6 与 §9.1 的关系

* **B / C / D 不变，仍需做**（env 直通、`n_valid` 只认 `RESULT`、删硬编码打印）；
* **A 被 §9.5 取代**（`AZAI_POS2` 轴作废，改为 `AZAI_SEARCH` 扩两个取值）。
