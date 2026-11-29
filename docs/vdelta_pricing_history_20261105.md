# `V(after)−V(before)`「给花钱定价」的 git 史（2026-11-05 追查）

> 追查对象：`code/my_ai/az_intent/mc_quiet.py` 里 `mc_quiet_choose(..., score_mode=..., v_before=...)`
> 的 **`value_only`** 与 **`delta`** 两个评分模式（即 `scores[_key] = _v - v_before` 与 `scores[_key] = _q + (_v - v_before)`）。
>
> 方法：**只读** git 历史 + `docs/` + DSH 会话存档（`$DSH_HOME/sessions/<workspace>/<sid>/session.v4.jsonl.zstd`），
> **没有改任何代码**。所有日期以 **commit 时间 / 会话事件时间戳** 为准（见 §1 末尾的"日期小坑"）。

## 0. 一句话结论

**两个 score_mode 是同一个 commit、同一次改动加进来的**：`2868f13`（2026-10-07 **07:53:56** +0800，作者 `dsh-agent <agent@local>`）；
动机是第 7 轮刚测出的"剂量-反应正线索"——**安静 rollout 只看终局血量差，金币在"没人再出招"的世界里没有价值 ⇒ 花钱的好处看得见、代价看不见**，
所以想把"花钱"的代价塞进 MC 的评分里（`delta` = potential-based shaping，`value_only` = 纯价值网差分）。
它确实是在**十一假期、AI 自主 goal 循环的第 8 轮**里加的（**不是**子会话，是**顶层 goal 会话**的自动轮），
而且**写实现只用了 ~10 秒、8 分钟后的冒烟读数就把它推翻了、11 分钟后提交**——现在的代码是**默认关闭的历史闸门**（`score_mode=''`）。

---

## 1. 时间线：谁、哪天、哪个 commit

### 1.1 主事件（首次引入，一次全加）

| 项 | 值 |
|---|---|
| commit | **`2868f13aec207dece6b1e114a568eb9e902f7cb6`**（短 `2868f13`）|
| 作者 / 提交者 | `dsh-agent <agent@local>`（提交命令里显式 `git -c user.name='dsh-agent' -c user.email='agent@local'`）|
| 时间 | **2026-10-07 07:53:56 +0800**（author date = committer date）|
| parent | `9737ce4dc2aa72c7283c7cbe111c4ad5ac3abc5d`（第 7 轮次臂结果）|
| 标题 | `第8轮: MC 评分函数'脆'(delta建塔22->32/value_only->48/selfspend->0 三个极端) ⇒ 三条都未过机制前置判据、按预注册不筛不下结论；教训: 手工整形评分这条路关闭, 资源账要'学出来'；附两次探针静默失败(facade.coins 是缓存副本/原生无可写 coins)` |
| trailer | **无**（既无 `Session-Id` 也无 `Co-authored-by`——仓库的 trailer 约定 2026-10-29 才立，见 §3.2）|
| 改动面 | 8 文件 +260/−4：`code/my_ai/az_intent/mc_quiet.py`(+37/−4)、`bundle_mcts.py`(+18)、`az_bridge_ai.py`(+4)、新探针 `code/test_match/probe_value_coin_slope.py`、**新预注册 `docs/prereg_20261008_mc_value_delta.md`**、`docs/experiment_log.md`、`docs/goal_register.md`、`docs/next_step_ideas.md` |

这个 commit **同时**加了三样东西（三条臂）：

1. `v_before`（每决策只算一次的 `V(before)`）+ `score_mode='value_only'` ⇒ `scores[_key] = _v - v_before`
2. `score_mode='delta'` ⇒ `scores[_key] = _q + (_v - v_before)`（`_q` = 安静 rollout 的终局血量差）
3. `selfspend_k`（单侧支出：rollout 里只有我方继续出招 K 回合）——**这条不是用户提的"V 差分"**，见 §3.4

引入时的原始代码（`git show 2868f13 -- code/my_ai/az_intent/mc_quiet.py`，节选）：

```python
        if int(selfspend_k) > 0 and net_fn is not None:
            scores[_key] = selfspend_value(st, player, net_fn, int(selfspend_k),
                                           max_rounds=max_rounds)
        elif int(bidir_k) > 0 and net_fn is not None:
            ...
        else:
            _key = (_cand if isinstance(_cand, (tuple, list)) else int(cid))
        if score_mode == 'value_only' and net_fn is not None:
            # 纯价值网差分：完全不做 rollout ⇒ 更快；价值网输入含 stats（金币在里）⇒ 会给花钱定价
            _v = float(net_fn(st, player)['value'])
            scores[_key] = _v - float(v_before)
        else:
            _q = quiet_value(st, player, max_rounds=max_rounds)
            if score_mode == 'delta' and net_fn is not None:
                # potential-based shaping（Φ=V）：只修掉"安静 rollout 看不见花钱代价"的短视
                _v = float(net_fn(st, player)['value'])
                _q = _q + (_v - float(v_before))
            scores[_key] = _q
```

`V(before)` 的调用点在 `bundle_mcts.py`（同一 commit 加入，**每决策只算一次**，不在候选循环里重复前向）：

```python
# 评分用（delta / value_only 需要 V(before)）：只算一次，成本 ≈ 一次前向
_v_before = 0.0
if self.mc_score in ('delta', 'value_only'):
    _v_before = float(self.net_fn(node.state, node.player)['value'])
```
开关从 `AZAI_MC_SCORE` 进（`az_bridge_ai.py`：`mc_score=_env("AZAI_MC_SCORE", "")`）。

### 1.2 之后动过这几行的 commit（语义都没变）

| commit | 时间 | 作者 | 做了什么 | 对"定价"语义的影响 |
|---|---|---|---|---|
| `61333aa` | 2026-10-08 15:38:14 +0800 | `dsh-agent` | 修两个真 bug（`_key` 未赋值 ⇒ `UnboundLocalError` 被宽 `except` 吞掉；bidir 分数被后面的安静分数覆盖）⇒ 评分改成**单一 if/elif 链** | **无**（纯重排）。但**现在的缩进/行号来自这里**：`git blame` 会把 208/209/211/212 行算给它 |
| `79e0cdc` | 2026-10-21 20:18:47 +0800 | `agent` | 新增 `elif score_mode == 'net'`（控制实验：rollout+值网当仲裁器），注释里把 `value_only`/`delta` 当对照描述 | 无（只加分支）|
| `945f94e` | 2026-10-21 20:43:09 +0800 | `agent` | `net` 支持批量 `value_fn`；**删掉** 79e0cdc 里那两行对照注释 | 无 |
| `171ea05` | 2026-10-10 11:01:18 +0800 | `dsh-agent` | `delta` 分支的 `quiet_value(...)` 多了 `tail_fn/tail_mix`（MC_TAIL 截断补尾，默认关） | 无（默认参数逐位不变）|

⇒ **首次引入 ≤> 只有 `2868f13` 一个 commit**；`value_only` 与 `delta` **没有各自独立的引入 commit**。
`git log -S "v_before"` / `-S "value_only"` / `-S "score_mode == 'delta'"` 在该文件上首条命中的都是 `2868f13`。

### 1.3 顺带查清的两处"历史坑"

- **`git blame` 会误导**：现在的第 204–212 行分别归 `2868f13` / `61333aa`——但 `61333aa` 只是把 `if score_mode == 'delta'` 从内层 `if` 提升成 `elif` 并重排缩进，**公式一个字没改**。
- **日期小坑（重要，别按文件名引用）**：预注册文件叫 `prereg_20261008_mc_value_delta.md`、正文第一行写"**2026-10-08** 第 8 轮写"，
  但它是在 **2026-10-07 07:42:45** 由 `write` 工具创建的（下一轮紧接的 `07:43:00` 起跑冒烟）⇒ **文件名/正文的日期比实际晚一天**
  （AI 当时自己把日子写错了，`experiment_log` 里那条"# 记录：第 8 轮… > 2026-10-08"同样是这个笔误）。
  同类问题：`61333aa` 代码注释写"2026-10-18 修"，而 commit 是 **2026-10-08**（注释日期比 commit 晚 10 天）。
  ⇒ **追历史一律以 commit 时间戳 + 会话事件时间戳为准。**

---

## 2. 当时的动机：commit message 与配套文档怎么论证"花钱定价"

### 2.1 直接前因：第 7 轮的剂量-反应线索（= 这个机制的"出生证明"）

紧挨着的上一个 commit **`9737ce4`（2026-10-07 07:42:19，比 `2868f13` 只早 11 分 37 秒）**：

> `result(建塔门槛次臂 τ=60): p_hat=0.6875(+3.1pp) 与 τ=90(+4.7) 同号、机制随阈值单调(建塔24.8->22.7->16.7) ⇒ 本任务第一个剂量-反应正线索；机理=安静 rollout 看不见金币代价 ⇒ 系统性过度花钱；停车位写下轮首选(MC_SCORE=value_delta)`

第 7 轮的会话收尾（`session-3c418250`，turn 76 @ 2026-10-07 07:42:26）把动机讲得最完整：

> **安静 rollout 的评分 = 终局血量差**，而**金币在"没人再出招"的世界里没有价值**
> ⇒ **花钱的好处（塔立刻生效）看得见，代价（金币没了）看不见** ⇒ **机制系统性过度花钱**。
>
> 这一个机理同时解释了本轮之前的几条大败：
> - **强制升级 = 0/64**（把钱全砸进升级 ⇒ 过度花钱的极端版）；
> - **仲裁加密（EVERY=2）= −14.1pp**（建塔 24.8→35.5 ⇒ 更多过度花钱）；
> - 而**"给花钱加门槛"是正号** ⇒ **问题不在"花不花"，而在"评价器不知道钱值多少"**。
>
> ## 四、下一轮（第 8 轮）计划：把这条变成**可交付的方法侧改动**
> 按章程②，手写阈值**只能当诊断**；可交付的版本是**让 MC 的评分给花钱定价**。三个候选（越往下越方法侧）：
> 1. **`MC_SCORE=value_delta`（首选，无新超参）**：分数 = `V(after) − V(before)`（**价值网的输入含 `stats`（金币在其中）** ⇒ 它天然会给花钱定价），而不是"没人再出招"的终局血量差；
> 2. 混合：`安静 rollout 分 + w·(V(after)−V(before))`（w 需标定 ⇒ 偏手写，次选）；
> 3. 让 rollout 里**我们自己把钱花掉**（双向 rollout）—— 已测 K=8/32 **无效** ⇒ 不优先。

**这两条硬约束解释了为什么是"V 差分"这种形式**：① 章程第二类反捷径 —— **手写阈值（τ=60/90）只能当诊断臂，不能当交付物**，
所以要一个"不含人手设超参"的方法侧版本；② 判据已写死（`P1`：机制激活必须表现为**建塔数下降**）。

### 2.2 配套预注册 `docs/prereg_20261008_mc_value_delta.md` 的论证（当时是这么自洽的）

标题就叫「**预注册：让 MC 的评分"给花钱定价"**（`AZAI_MC_SCORE=delta` / `value_only`）」。核心论证三段：

1. **由来（三条读数）**：τ60 ⇒ 0.6875(+3.1pp)、τ90 ⇒ 0.7031(+4.7pp)，建塔 24.8 → 22.7 → **16.7**（≈对手 16.6）、闪电 10.5→11.1，两个阈值同号；
   机理 = 安静 rollout 里**金币没有价值** ⇒ 系统性过度花钱；并**反推**解释两个大败（强制升级 0/64、仲裁加密 −14.1pp）。
   > ⇒ **花钱的好处立刻可见、代价不可见** ⇒ 机制**系统性过度花钱**（我们建塔 24.8 vs 对手 16.6）。

2. **"为什么这两臂都不算新超参"**（直接引用原表）：

   | 臂 | 评分 | 为什么是"无新超参" |
   |---|---|---|
   | **D（delta）** | `安静 rollout 分 + (V(after) − V(before))` | ① 第二项是 **potential-based shaping**（Φ=V）⇒ 理论上不改最优策略，只**修掉 rollout 的短视**；② 两项**同为 ±1 量纲**（HP 差已 ÷`HP_SCALE`）⇒ **1:1 相加**，没有自由权重 |
   | **V（value_only）** | `V(after) − V(before)` | 纯用**学到的**价值网（其输入 `stats` **含金币**）⇒ 天然给资源定价；且**不用 rollout ⇒ 更快** |

   > - 价值网输入含 `stats` ⇒ 它**见过"钱少/钱多"的局面**（不像安静 rollout 里钱永远没用）。

3. **判据（看数据前写死）**：晋级线 `p̂ ≥ 0.6562 + 8pp = 0.7362`；
   **机制前置判据 P1 = 我方建塔数必须下降**（"给花钱定价"若生效就会少花钱），"若建塔没降 ⇒ 机制没激活 ⇒ 即使分数好看也不作结论"；
   并预测 **D 臂 +0～+4pp**、**V 臂方向不确定**（已预警"价值网分辨率可能低于 0.05 HP 粒度"）。

### 2.3 结果是**当场自我推翻**（这就是 commit message 里"评分函数是脆的"的来源）

同一轮（turn 77）的冒烟读数，**方向与预测相反**：

| `AZAI_MC_SCORE` | 我方建塔/局（seed 7 单局冒烟）| 降级 | 闪电 |
|---|---|---|---|
| `''`（现状）| **22**（与历史逐条一致 ✓）| 12 | 10 |
| `delta`（rollout + V 差分）| **32** | 18 | 10 |
| `value_only`（只有 V 差分）| **48** | 41 | **3** |

⇒ P1 **失败（建塔反而上升）** ⇒ 按预注册**不跑 64 局筛选、不下结论**（省 ~50 min）。
`docs/experiment_log.md` 第 8 轮条目给的解释：

> **可读出的东西**：价值网的**全差分**不是"资源定价器"——塔数增加会让 V 上升，所以把 V 差分加进分数等于**奖励花钱**。
> **MC 的评分函数是"脆"的**：两种本来都合理的"给花钱定价"改法，**一个把建塔推到 32–48、另一个推到 0**，
> 而**手写门槛**（τ=90）落在**中间（16.7）并 +4.7pp**。
> ⇒ 想让机制"会算资源的账"，**必须让那个账从数据里学出来**（价值/资源目标的训练），**而不是**在评分函数上手工整形。

`docs/goal_register.md` 同轮记的结论强度是"**中强**（三个方向的行为极值都可复核）"，
`docs/next_step_ideas.md` 则直接写「⚠️ **手工整形 MC 评分这条路已关**（第 8 轮）：`delta`/`value_only`/`selfspend` 三个方向分别把建塔推到 32 / 48 / 0」。

### 2.4 这条线后来的结局（想引用"花钱定价"时更该引的读数）

- **`value_only` 在真判据尺度上 = `0.3438`**（第 27 轮，2026-10-09，`MC1 + VALUE` vs `example` 32 对 ⇒ "证伪（churn 风暴）"）。
  后来又换两张网再测：终局目标网 **0.4531**、搜索值网 **0.2031**，对照安静 rollout **0.9375**。
- **`delta` 在真判据尺度上 = `0.6797`**（第 65 轮，2026-10-10，`AB_DELTA_vsearch_vs_baseline` 128 局；= MC1 本身，低于最好 0.7188），
  且**机制再次反向**（建塔 29→37、降级 20→28、有操作回合 46→60，与 10-07 那次"机制反向"一致）。
- ⇒ `docs/goal2_vs_baseline_report.md`：「"价值网替代/混合 rollout 当裁判"共 **五次否证**（`value_only`×3 张网 + `delta` + 前史旧设定）⇒ 该方向在本管线**彻底关闭**」。

**结论口径**：这个机制值得记住的不是"它有效"（它从未有效过一次），而是
**"安静 rollout 看不见金币代价"这个机理诊断是对的，而"用 V 的全差分去补"这个药方是错的**——
错因也是可复核的：**环境里"多建塔 ⇒ 终局 V 更高"是真实相关**（`800` 塔能让 V 上升），所以 `−V(before)` 抵不过 `+V(after)`，
差分不是"资源定价"，而是"奖励当前看起来更好的局面"。

---

## 3. 是不是"AI 自由探索"期间加的？——时间与 Session 链证据

### 3.1 时间：**十一假期（国庆长假）期间**，与用户回忆吻合

- 落地时刻：第 8 轮的 `goal_round` 注入 **07:42:28**，`07:42:45` 写预注册、`07:42:52/55` 写实现脚本并应用、`07:43:00` 起跑冒烟、
  `07:50:57` 读到**反向**机制读数、`07:53:55` 提交。**2026 年国庆假期在 10 月上旬**
  ⇒ **是"十一假期"，不是暑假**（项目 6 月底起跑，暑假是 7–8 月，那是另一批 commit）。
- 更精确的"无人时段"证据（见 §3.3）：**2026-10-06 21:51:39 → 2026-10-07 09:47:29 之间，会话里没有任何人类消息**，
  而第 8 轮（07:42）正落在这段空窗里；第 5–8 轮（10-07 03:50 → 07:54）全在这段空窗内。

### 3.2 为什么不能靠 commit trailer 追：**当时的 commit 没有 `Session-Id`**

- 仓库的 `Session-Id` / `Session-Parent` trailer 约定是 **2026-10-29** 才立的：
  `762f1ea`（Session-Id，09:22）、`977274d`（Session-Parent，09:31）。全仓 1471 个 commit 里只有 204 个带 `Session-Id`，**全部在 10-29 之后**。
- 因此 10-07 的这段历史**只能从 DSH 会话存档重建**：`$DSH_HOME/sessions/--D-2026~667A~80FD~4F53~5927~8D5B_~65B02--/<sid>/session.v4.jsonl.zstd`。
  ⚠️ 注意 workspace 目录名：当时的 cwd 是 **`D:\2026智能体大赛_新2`**（今天的 `_distill` 副本的会话记录**从 2026-10-17 才开始**，查这段历史要去原 workspace 的存档）。

### 3.3 Session 链证据（可复现）

**发这个 commit 的会话 = `session-3c418250-56e7-4156-8616-4ed4e24a21a1`**，证据：

- 该会话 `turn 77 / step 18 / seq 12720` 的 `tool/call` 就是提交命令，原文含
  `cd 'D:\2026智能体大赛_新2'; ... git -c user.name='dsh-agent' -c user.email='agent@local' commit -q -m "第8轮: MC 评分函数'脆'..."`，
  紧接着 `seq 12721` 的 `tool/result` 回显 `2868f13 第8轮: ...` ⇒ **时间戳 2026-10-07 07:53:55.666 / 07:53:56.298**。
- 这个 turn 的起点是一条**自动注入的目标轮**（`source.kind = "goal"`，不是人打字）：

  ```
  {"type":"user/message","seq":12614,"time":1791330148141,
   "data":{"content":[{"type":"text","text":"<goal_round>\nObjective: \"按照 `docs/task_ruleV4_90_charter.md` … 目标：**vs `rule_v4` 的配对胜率 ≥90%** …\"\nRound: 8/256\n\nContinue working toward the objective in this same session. …"}],
           "source":{"kind":"goal","goalId":"goal-d5668e70-6a9c-49c8-8048-565f8cf2b5cc","round":8}, …}, …}
  ```

  （`time` 1791330148141 = **2026-10-07 07:42:28.141**；同一 `goalId` 的 round 1 = 10-06 21:57:20，round 9 = 10-07 07:54:06，即第 8 轮是**定时自动接续**的一轮。）
  实测时间线：`goal_round` **round 8 @ 10-07 07:42:28** → turn 77 开始 → 07:42:45 assistant 开口"第 8 轮：…让 MC 的评分给花钱定价"
  → 07:43:00"实现在位、编译通过" → 07:50:57"机制的走向与我预测的相反" → **07:53:56 commit**。
  ⇒ **AI 自己说的"第 8 轮"** 就是 goal 的 **round 8**（两者 1:1 对齐：第 5 轮=round5 03:50、第 6 轮=round6 05:41、第 7 轮=round7 06:41、第 8 轮=round8 07:42）。
- **不是 subagent 子会话**：`session-3c418250` 的 header 是 `delegationDepth: 0`、`origin` 为空 ⇒ **顶层会话**；
  同期真正干活的子会话（如 `96931cb6`＝第 14 轮的 subagent）是 `origin:"subagent"`、`delegationDepth:1`、`parentSession: session-3c418250`。

**Session-Parent 链（header 里的 `parentSession` / `isSeeded`，逐条来自存档）**：

| 会话 | createdAt（+0800） | isSeeded | parentSession | 角色 |
|---|---|---|---|---|
| `session-8f0f8f50-2533-4ad0-942b-cb6f153041c7` | 2026-10-05 01:26:01 | false | **（无）** | **链的根**：用户开的顶层会话；`01:26:56` 创建 goal **`goal-405f5a74`**（≥70% 里程碑，`maxGoalRounds=256`）|
| `session-f38ae268-a293-4be5-82e2-6e3add02b5ef` | 2026-10-06 15:56:43 | **true** | `session-8f0f8f50` | seeded 续跑（继承上文，turns 1..66）|
| **`session-3c418250-56e7-4156-8616-4ed4e24a21a1`** | 2026-10-06 20:00:08 | **true** | `session-f38ae268` | **第 8 轮就在这里**（turns 1..88，事件跨 10-05 01:26 … 10-08 10:13）；`21:57:20` 创建 goal **`goal-d5668e70`**（**≥90%** 里程碑，两段各 128 局）|
| `session-429edf4c-3de7-40df-b0e3-630a9977a5d3` | 2026-10-08 10:13:51 | true | `session-3c418250` | 第 8 轮之后的后续轮（本 goal 跑到第 65+ 轮）|
| `session-02fe8cbf-fce1-4aea-99df-f86837034082` | 2026-10-08 14:58:49 | true | `session-429edf4c` | 继续 |
| `session-357851d6-aec1-420e-a39b-a2e60a11357f` | 2026-10-08 15:04:48 | true | `session-02fe8cbf` | 继续（10-09/10-10 的第 27/65 轮在这里及其子会话）|

⇒ **是一串"seeded 续跑"的顶层 goal 会话链**（上下文满了就 fork 一个新会话、带上一个 `parentSession`），**不是子 agent**。
`Session-Parent` 这个字段今天写在 commit trailer 里，当年它只存在于会话存档的 header。

**人类干预的边界（诚实版）**：这个会话里 `source.kind == "user"` 的人类消息共 **30 条**，10-05 → 10-08 都有；
但 **10-06 21:51:39 之后到 10-07 09:47:29 之前一条都没有**，而第 8 轮就在这段空窗里。
⇒ 可以把第 8 轮定性为"**AI 自主轮**"，但**不能说整个 goal 是无人参与的**：用户 10-05 创造了 goal、10-06 多次改章程/任务文档/判据（"我改了一点章程和任务文档"×3）。

### 3.4 这个机制到底是谁想到的？——AI 提的，但**前一条用户提示值得记一笔**

- **`V(after)−V(before)` 的处方 = AI 自己**：出自第 7 轮收尾的"四、下一轮计划"（§2.1 引文，07:42:26），
  依据是它自己测的两条 τ 读数 + 对"安静 rollout 里金币无价值"的机理推断。用户提示里**没有**出现"V 差分 / potential shaping"。
- **但同一 commit 里的 `selfspend`（"让我方在 rollout 里继续出招"）方向，用户 10-06 21:51:39 提过一句**：

  > 目前有两个可能的方向，一个是继续优化rollout,现在安静rollout其实是残缺的对吧，理论上用真实决策会更好吧？还有就是现在位置网的问题。
  > 以及我把章程和任务文档更新了，加了一个想法文档部分，也许可以把可能的方向记录进去

  ⇒ 也就是说：**"rollout 里用真实决策"是用户的方向性提示**（对应 `selfspend`/`bidir` 那族），
  **"用价值网差分给花钱定价"是 AI 在第 7 轮读数上自己长出来的**。两者被同一个 commit 打包提交，容易在回忆里混成一件。
- 制度上也确实是"自由探索"：`docs/goal_longrun_plan.md`（2026-09-23）写明

  > 用户 2026-09-23 定的基调：**唯一目标是打败冠军；短期目标 AI 可以自己定、自己发挥。**
  > ⚠️ 不预设"要建经济"这类人工先验当修复方向

  第 7 轮那条"要不要去查 `∂V/∂coins`"、第 8 轮"要不要换个定价形式"，都是 AI 自己按这个基调决定的。

---

## 4. 结论

1. **`value_only` 与 `delta` 是同一个 commit 加的**：`2868f13`，**2026-10-07 07:53:56 +0800**，`dsh-agent <agent@local>`，
   commit message 标题是「第8轮: MC 评分函数'脆'…」；`v_before`（`V(before)`，每决策一次前向）与它们同时进 `mc_quiet.py` + `bundle_mcts.py`。
   之后只有 `61333aa`（重排成 if/elif 链，**语义不变**）与 10-21 的 `net` 分支碰过这几行。
   查历史时注意两个坑：`git blame` 会把公式行算给 `61333aa`；预注册文件名/正文的"2026-10-08"**比真实时间晚一天**。
2. **动机**：第 7 轮首次拿到"剂量-反应"正线索（τ60 0.6875 / τ90 0.7031，建塔 24.8→22.7→16.7），
   AI 把机理归结为"**安静 rollout 只算终局血量差 ⇒ 金币在没人再出招的世界里没有价值 ⇒ 花钱的好处看得见、代价看不见 ⇒ 系统性过度花钱**"；
   因为章程禁止把手写阈值当交付物，所以要一个"无新超参"的方法侧版本：
   `delta` = `安静 rollout 分 + (V(after)−V(before))`（自称 **potential-based shaping，Φ=V**，两项同 ±1 量纲 ⇒ 1:1 相加），
   `value_only` = `V(after)−V(before)`（纯学到的评价器，且**不用 rollout 更快**）；
   判据先写死为 **P1：建塔数必须下降，否则不算机制激活**。**结果是机制反向**（建塔 22→32/48，闪电塌到 3）⇒ 按预注册不筛、不下结论，
   并得出"**MC 的评分函数是脆的；手工整形评分这条路关闭，资源账要学出来**"。该方向后来在真判据上被彻底否证（`value_only` 0.3438、`delta` 0.6797）。
3. **是 AI 自由探索期间加的**：时间落在**十一假期**（10-07 凌晨/清晨），
   制度上是用户 2026-09-23 定的"总目标人工定、**短期目标 AI 自己定**"的长跑 goal；
   会话上，commit 由**顶层** goal 会话 **`session-3c418250-56e7-4156-8616-4ed4e24a21a1`** 在 **turn 77** 发出，
   该 turn 由 `<goal_round> Round 8`（`goal-d5668e70`，≥90% 里程碑）在 **07:42:28 自动注入**，
   前后最近的人类消息分别在 **10-06 21:51:39** 与 **10-07 09:47:29** ⇒ 本轮无人干预。
   Session 链 = `8f0f8f50`（10-05 根，无 parent）→ `f38ae268`（10-06 15:56）→ **`3c418250`（10-06 20:00，第 8 轮）** → `429edf4c`（10-08）→ `02fe8cbf` → `357851d6`，
   全部 `delegationDepth=0`、`isSeeded=true` 的**顶层续跑会话**（**不是** subagent 子会话；当年也没有 `Session-Id` trailer，约定 10-29 才立）。
   唯一需要说清的边界：**"用真实决策替换安静 rollout"这个方向用户提示过**（10-06 21:51），
   **"用 V 差分给花钱定价"是 AI 自己在第 7 轮读数上推出来的**。

---

## 附：复现命令（只读）

```powershell
# ① 首次引入是哪个 commit（在该文件上）
git log -S "v_before" --format='%h|%ad|%s' --date=iso -- code/my_ai/az_intent/mc_quiet.py
git log -S "value_only" --format='%h|%ad|%s' --date=iso -- code/my_ai/az_intent/mc_quiet.py
git log -S "score_mode == 'delta'" --format='%h|%ad|%s' --date=iso -- code/my_ai/az_intent/mc_quiet.py

# ② 看引入时的完整改动 + 预注册
git show 2868f13 -- code/my_ai/az_intent/mc_quiet.py code/my_ai/az_intent/bundle_mcts.py
git show 2868f13:docs/prereg_20261008_mc_value_delta.md

# ③ 看这几行的"真实归属"（会显示 61333aa 的重排）
git blame -L 195,215 --date=short code/my_ai/az_intent/mc_quiet.py

# ④ 全仓 Session-Id 覆盖率（说明为什么不能靠 trailer 追这段）
git log --format='%(trailers:key=Session-Id)' | Where-Object { $_ -ne '' } | Measure-Object -Line
git log --format='%h|%ad|%s|%(trailers:key=Session-Id,valueonly)' --date=iso | Select-Object -Last 3
```

```python
# ⑤ 从 DSH 会话存档取第 8 轮（原 workspace，不是 _distill）
import os, json, zstandard, datetime
base = os.path.expandvars(r"%USERPROFILE%\.dsh\sessions\--D-2026~667A~80FD~4F53~5927~8D5B_~65B02--")
sid  = "session-3c418250-56e7-4156-8616-4ed4e24a21a1"
f    = os.path.join(base, sid, "session.v4.jsonl.zstd")
data = zstandard.ZstdDecompressor().stream_reader(open(f, "rb")).read().decode("utf-8", "replace")
for ln in data.splitlines():
    o = json.loads(ln) if ln.startswith('{"') else None
    if o and o.get("seq") in (12720, 12721):        # git commit 的 tool/call + tool/result
        print(datetime.datetime.fromtimestamp(o["time"]/1000), o["type"], ln[:300])
```
