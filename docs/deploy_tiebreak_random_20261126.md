# E26b：部署侧 s1hp 平局键 `random` vs 默认 `x` —— **已起跑、按用户要求叫停，没有产出强度数字**（2026-11-26）

> **一句话**：这一步（部署侧只换 `AZAI_S1HP_TIEBREAK=random`，再跑镜像 32 局 + 打亚军 16 局）
> 在 **18:05:43 起跑、18:15:25 被用户叫停**（父 agent 按 PID 停掉），
> **8 局全部 `no_result`、没有任何可用的胜负/Δhp 数字**。
> ⇒ **"部署侧换 random 之后强度变不变"这件事：未验证；用户决定不测。**
> 谁也别把本文件当成"已验证无害"的证据。
>
> 本次唯一新产出的实测是**离线复算**（§5.1）：用现役 M48 的 16 局日志量出
> **部署侧**（不是采集侧）的建塔 `dx=0` 只有 **17.3%**，不是采集侧的 43.9%
> —— 也就是说"top-8 菜单被压在贴基地那一列"这个前提**在部署侧本来就弱得多**
> （短名单只有 8 格 + 阶段 2 的 64 次 rollout 已经在散开），这大概也是用户认为不值得再跑对局的理由。

---

## 0. 原本要问什么

审计（`docs/pos_tiebreak_random_20261126.md`）确认：**部署侧和采集侧读同一个平局键**
（`AZAI_S1HP_TIEBREAK`，默认 `x` = 同分取 x 最小；部署侧接线在 `pos_menu_ppo.py:174-194`）。
采集侧 `x` 把 43.94% 的建塔压在"贴自家基地那一列"（`dx=0`），`random` 后是 14.21%。

⇒ 原假设：**部署侧也换 `random`，top-8 短名单散开 → 64 次 rollout 能看到更分散的落点 → 强度不变差/变好**。
不需要训练、只改一个 env。

## 1. 起臂前已经做完的（这些是**已提交、可复用**的东西）

### 1.1 A/B 的"只差一个 env"是**机器复核**过的

`code/test_match/_e26b_deploy_tiebreak.py verify` 用 `ast` 读两个已提交臂文件的 `BASE` 字典，
逐键逐值比对，并断言两侧 env 字符串只差一个键，不过就 `exit 2` 拒绝起臂：

```
[env] ✅ 复核通过：M48_ENV == az_bridge_ai_ppo_e3.py.BASE（34 个键）
[env] ✅ A = M48_ENV + AZAI_S1HP_TIEBREAK=random（az_bridge_ai_m51_tierandom.py 口径，仅此一处不同）
[env] ✅ B = M48_ENV 原样（平局键 = 默认 x）
```

* A 侧 = M48 现役 34 个 env + `AZAI_S1HP_TIEBREAK=random`；
* B 侧 = 同一串去掉那一项（默认 `x`）；
* `AZAI_S1HP_TIEBREAK_SEED=53` 两侧都带（= `AZAI_FLAT_SEED` 的默认回退值）⇒ 差异仍只有**一个键**；
* `AZAI_EXPECT_MECH` 不参与比对（纯断言开关，不改决策），两侧都不给 ⇒ 对称。

### 1.2 工具链（都跑通过，随时能再起）

| 工具 | 作用 | 状态 |
|---|---|---|
| `code/test_match/_e26b_deploy_tiebreak.py` | `mirror`（32 局镜像）/ `runnerup`（16 局外战）/ `verify` / `smoke` | ✅ 全跑过 |
| `code/test_match/_e26b_summary.py` | 只读日志出：胜负/座位/Δhp±se/作废计数/建塔 `dx` 分布/`exp(H)`/逐决策墙钟 | ✅ 用 M48 的 16 局日志验证过（复现了已发表的 8W-8L、Δhp −3.94±3.55、座位 2/8 与 6/8）|
| `MVS_DEC_LAT=1`（`match_via_sdk.py` 新增，**默认关**）| 逐决策墙钟（3s/手 那条规则的实测读数），收尾多打一行 `[lat]`；不设 ⇒ 行为逐字不变 | ✅ 冒烟验证 |

**冒烟读数**（`smoke`：1 seed × 2 座位 × 25 回合、jobs=1，不是数据）：
`[lat] seed=7 p0 n=24 p50=516 p95=594 p99=4672 max=4765 | p1 n=24 p50=546 p95=985 p99=1015 max=4282`
⇒ 搜索本身 ~0.5 s/手；`max` 是**第一次决策**（含模型/JIT 预热）那一手，不是稳态。

## 2. 那一批发生了什么（如实记录）

| 项 | 值 |
|---|---|
| 命令 | `bash code/run_logged.sh E26B_DEPLOY_TIEBREAK_MIRROR python -u code/test_match/_e26b_deploy_tiebreak.py mirror --jobs 8` |
| 记录 | `training_history/runs/20261126_180543_E26B_DEPLOY_TIEBREAK_MIRROR/{cmd.txt,meta.txt,output.log}` |
| 起跑 | **18:05:43**（起跑前确认过：16:35 那队 8-worker `ppo_v3_e25e_g995_k150` 已在 18:05:11 结束，python 进程只剩 2 个）|
| 规模 | 16 seed × 2 座位 = 32 局，`--jobs 8`，`--paired-sides --resume --retry-invalid 2 --game-timeout-s 5400` |
| 第一波 | 8 局（seed 7-10 × 2 座位），日志跑到 **round≈307/512** |
| 结束 | **18:15:25（9.7 min）8 局同时 `rc=4294967295`、日志无 `RESULT` ⇒ `verdict=no_result`** |
| 原因 | **父 agent 按用户要求、按 PID 停掉**（用户看到 26 个 python 占 ~10 GB 内存后叫停）。**不是**代码问题、**不是**机器过载；`ab_search_modes` 的 `kill_game_tree` 只按 PID 杀、与本批无关 |
| 产物 | 已删除：`match_results/e26b_deploy_tiebreak_random/`（8 个半场日志 + `_attempts/`）、对应 `training_history/progress/e26b_deploy_tiebreak_random_*`、`match_results/_e26b_smoke/`。**证据保留**在 run_logged 的 `output.log`（含 8 条 `rc=4294967295` / `verdict=no_result`）|

> 同一时间窗里还有别的活动（另一位 agent 的 `ppo_v3_e25g` 8-worker 训练 18:07:35 起、
> `training_history/_alias_check` 的 bridge 对局），但**本批的死因是上面那条人工停止**，
> 不要把两件事混起来。

## 3. 因此**没有**的东西（别去别处找）

1. 镜像 A/B 的**胜负、座位分解、Δhp、非法/中止计数**：全部没有（8 局 `no_result`，不算分）；
2. **打亚军 16 局**（与 M48 的 8/16 对比）：没有跑；
3. **部署侧落点分布**（`random` vs `x` 的 `dx=0`、`exp(H)`）：没有跑，因此**不能**说
   "部署侧的落点被 random 摊平了" —— **摊平是采集侧（训练数据）的实测结论**。

## 4. 已有的、可以引用的旧证据（口径不同，别混用）

| 来源 | 口径 | 结果 |
|---|---|---|
| M51（`docs/m51_tiebreak_random_20261122.md`）| **旧口径 M44**（`POSPIN=ppo`+E3 ckpt，同一套 `BASE`）镜像 16 局 | A(random) **9W-7L = 56.2%**、Δhp **+4.38 ± 2.89**（95%CI 跨 0）；建塔落归一最小 x：20.7% → **13.2%** |
| E26（`docs/pos_tiebreak_random_20261126.md`）| **采集侧**（`--pos-source s1hp`）5 iter A/B | `dx=0` **43.94% → 14.21%**、`exp(H)` 29.57 → 46.04、同 seed 逐位可复现；训练读数同量级 |
| 本文 §5.1 | **现役 M48 外战**（vs 亚军）日志**离线复算** | 见下 |

### 5.1 本次唯一的新实测：**部署侧**的 `dx=0` 本来就不高（17.3%）

用 `_e26b_summary.py` 复算已提交的 M48 16 局日志（`match_results/ladder_logs/M48_E3TOP1_VS_RUNNERUP/`，
**只读日志、不跑对局**；同一脚本复现了已发表的 8W-8L / Δhp −3.94±3.55 / 座位 2-6，说明解析口径对得上）：

| 项 | 我方（现役 M48，平局键 `x`） | 亚军 |
|---|---|---|
| 建塔次数（16 局，座位归一） | **635**（39.7/局）| 1156（72.2/局）|
| 归一 x 均值 / p50 | 6.34 / 6.0 | 6.07 / 6.0 |
| **`dx=0`（贴自家基地那一列）占比** | **17.3%** | 18.5% |
| 归一 x 直方图（%） | 4:**17.3** 5:14.5 6:18.4 7:16.4 8:**33.4** | 4:18.5 5:19.3 6:23.8 7:13.9 8:24.5 |
| 有效落点 `exp(H)` / 出现过的格数 / 最热单格 | 28.27 / 33 / 7.1% | 27.21 / 32 / 9.5% |

**怎么读**：采集侧 `x` 是 43.94%，而**部署侧现役口径只有 17.3%** —— 两者差 26.6pp。
原因就是 `docs/pos_tiebreak_random_20261126.md` §1.4 说的"作用面不同"：
部署侧平局键只决定 **top-8 短名单**，最终落点由阶段 2 的 64 次 rollout 连续打分决定
⇒ **搜索本身已经把落点散开了**，"被挤在一列"的问题主要存在于**采集数据**里。
这直接削弱了"改部署侧平局键能提强度"的先验（改动的作用面小得多），
也是本次决定**不为此再跑对局**的一个客观依据。

## 6. 建议

1. **不改部署默认**：`AZAI_S1HP_TIEBREAK` 的默认值保持 `x`（现状逐位不变）。
   理由：部署侧换 `random` 的强度**未验证**，而 §5.1 显示它的作用面本来就小（部署侧 `dx=0` 只有 17.3%）。
2. **采集侧要不要切 `random`，与部署侧解耦地看**：如果目标是"训练数据别系统性地偏一列"，
   那件事的证据是硬的（43.94% → 14.21%、`exp(H)` 29.57 → 46.04、同 seed 可复现），
   但**两侧必须一起切**（否则新增一处训练/部署不一致，见 E26 §6.1）。
3. **如果以后又要回答"部署侧 random 强不强"**：工具已经就绪，一条命令（约 1.2 h，jobs=8）：
   ```
   bash code/run_logged.sh E26B_DEPLOY_TIEBREAK_MIRROR \
       D:/anaconda3/envs/pytorch-gpu/python.exe -u code/test_match/_e26b_deploy_tiebreak.py mirror --jobs 8
   python code/test_match/_e26b_summary.py --mirror-dir match_results/e26b_deploy_tiebreak_random \
       --json match_results/e26b_deploy_tiebreak_random.json
   ```
   判据（起臂前写死、事后不改）：A 胜率 ≥ 40% **或** Δhp ≥ −2 ⇒ 再去打亚军 16 局；
   对亚军 ≥ 8/16 ⇒ 记为候选改进（与 M48 的 8/16 同口径）；≤ 6/16 ⇒ 无提升。

## 7. 复现 / 产物

| 路径 | 内容 |
|---|---|
| `training_history/runs/20261126_180543_E26B_DEPLOY_TIEBREAK_MIRROR/` | 被叫停那一批的 cmd/meta/output（**8 条 `no_result` 的原始证据**）|
| `code/test_match/_e26b_deploy_tiebreak.py` | 起臂器（`mirror` / `runnerup` / `verify` / `smoke`）+ env 单变量 AST 复核 |
| `code/test_match/_e26b_summary.py` | 只读日志的汇总（胜负/座位/Δhp/作废/建塔 `dx`/`exp(H)`/墙钟）|
| `code/test_match/match_via_sdk.py` | 新增 `MVS_DEC_LAT=1`（默认关）逐决策墙钟 |
