# 评测层统一（`arms.py` + `stats.py` + 一个 runner）—— 计划（2026-11-22）

> 状态：**计划已批准（用户 2026-11-22 "就这样做吧"）**，实现分 4 期，**不改 AI 管线本身**。
> 触发原因：2026-11-21 一晚上 5 个 bug **全部**出自"评测层被重复实现了 4 遍"。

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
