# C032：Lightning 即时与延迟同状态终局分支计划

## 问题与预注册判断

本实验测试：当 C002 对局状态允许施放 Lightning 时，把已观察到的 Lightning 提前到当前 C002 决策点，或推迟到下一次己方决策点，是否改变实际终局结果。比较依赖真实 C002 对局、原始 C002 搜索与引擎状态；结果是有限根上的诊断，不是完整策略强度评测。

源局胜负与 HP 标签在选点时不用于筛选，也不用于改变动作规则。主要比较是四个冠军来源 HOLD 根上的 `now` 对 `defer/stock`，以及两个对手来源 LIGHTNING 根上的 `defer` 对 `now/stock`；另外报告全部根分层与 seed 聚类的描述性区间。鉴于固定源局每个根只有一次终局，不把多个动作分支称为独立种子。

## 来源与预先固定的入选规则

- 亚军源：`match_results/ladder_logs/E3_G99_CRITICLEAF_VS_RUNNERUP_16`（seed 7–14，归档 `training_history/runs/20261128_222702_e3_g99_critic_leaf_vs_runnerup_16`）和 `match_results/ladder_logs/C002_M52_RU_15_22_J8_20261203`（seed 15–22，归档 `training_history/runs/20261203_085834_c002_m52_runnerup_seed15_22_16g_jobs8_20261203/output.log`）。冠军源：`match_results/ladder_logs/C002_M52_CHAMP_15_30_J8_20261203`，归档 `training_history/runs/20261203_095256_c002_m52_champion_seed15_30_32g_jobs8_20261203/output.log`。三批均要求逐局 `verdict=engine`、完整终局、`illegal=0`，且恰有一侧为 C002。
- 仅在绝对轮数 `round<=470`、根状态真实 C002 与对手 HP 差绝对值 `<=5`、本方 Lightning 操作通过 C++ 引擎合法性检查时入池。按源日志并重放到根状态核对玩家、HP、冷却、金币、合法操作及 C002 动作；不以终局结果筛选。
- 已知完整库存：过滤后 RU 侧174个合法 Lightning 根且没有 HOLD 根；冠军侧180个根，其中176个 LIGHTNING、4个 HOLD。该过滤条件下的动作类别不平衡是真实库存结果；不为填充亚军 HOLD 人为放宽阈值。四个冠军 HOLD 根全部纳入，分别来自 token `21r` r63、`22r` r74、`28` r109、`29r` r314。四者均需在其后首次己方决策仍可施放 Lightning。
- 这四个 HOLD 根后续首次己方决策分别在 r64/r75/r110/r315，归档实际动作为 Lightning（位置分别 `(2,10)/(0,8)/(5,14)/(4,8)`）；必须由正式准备阶段以同一 scorer 复核，不能只依赖此计划中的库存摘要。四根 HOLD 当下的 Lightning-only top-1 预检位置为 `(10,4)/(1,10)/(3,15)/(2,10)`，正式 manifest 重算并保存分数。
- 另各选 RU 与冠军来源4个实际 LIGHTNING 根，共8个。每组在 P0/P1 × early(`0–160`)/later(`161–470`) 四个格子中各选一个；源游戏与 seed 尽可能不重复，冠军 LIGHTNING 根避开上述四个 HOLD 来源局。格内对 eligible distinct games 和根做固定种子 `32032` 的伪随机打乱，取首个满足不同 seed 约束的根；seed 不可避免重复时按打乱顺序及已选根少数原则取舍并在 manifest 标记。恰有一个 C032 根来自每个源局。若某格库存不满足，按偏离格子数最少、不同 seed 最多、然后轮次较早的固定顺序回退，并在运行前写入 manifest；不查看源局终局标签。
- 因完整库存限制，样本预计12根：4个冠军 HOLD、4个 RU LIGHTNING、4个冠军 LIGHTNING。预先记录 P0/P1、early/later、绝对 HP gap、金币、Lightning 冷却和真实合法菜单计数；不将库存不平衡解释为对手类型差异。

## 分支定义

所有新分支继续由 SDK/C++ 引擎运行，C002 仍是 `code/test_match/az_bridge_ai_m52_criticleaf.py`，外部对手分别使用亚军 `cpp_lure_v4.exe` 和冠军 `magica_v3_O0.exe`。两边沿用源局 seed、先手、原对手 executable 与环境；C002 明确使用 `checkpoints/ppo_e3_vsep_g99_tierandom_iter0050.pt`、gamma `.99`、HP scale `1.0`、位置菜单 KPOS=8、Flat N=64/H=16、现役 C002 rollout/search，其它 C002 参数不变。源局序列只用于状态与动作前缀校验；根分歧后双方均使用实时正常策略，不回放任何未来源动作。

每根报告三种策略轨迹：

1. **stock**：精确复用已归档的源局完整终局。验证源日志 C002 对局配置、行动序列和终局；在可行处重新构建根状态、fingerprint/RNG、根动作与首个己方后续动作。
2. **now**：源根 action 若本来就是 Lightning，则完全复用 stock 结果。源根为 HOLD 时，将根动作换成 `Lightning-only` 动作集中按同一 S1HP→KPOS8→Flat64/H16/G99 搜索分数选择的最高 Lightning。根替换仅一次，之后两边恢复正常策略。
3. **defer**：根处发送 HOLD；恰在下一次己方决策点，从当前状态重新生成 top-8 合法 S1HP Lightning 候选并按相同 Flat64/H16/G99 scorer 选分最高者，若仍合法则施放一次，之后恢复正常策略；不继续等待。若下一次己方决策到来时 Lightning 不再可用/无合法候选/游戏已结束，记录明确原因，仍保留该分支作意向处理。源根为 HOLD 的四局若归档下一己方动作恰好与相同重算所得 Lightning 一致，defer 轨迹与 stock 完全一致时复用 stock，而不重复对局；否则运行新分支。

Light-only scorer 只在明确的 C032 branch spec 下启用。它暂存并恢复主 C002 searcher 的决策索引及 `last_*` 读数，不改变该回合正常搜索选出的 stock action、后续随机流或 `decision_idx`。`now`/`defer` 强制动作须经 `facade.can_apply_operation` 通过，并核对 operation trace；同一回合只覆盖一次，绝不把两个 Lightning 放进同一 operation block。操作必须发生在源根或唯一的下一己方决策点。

## 验证和运行

- 先登记 C032 与本计划，然后完成一根 P0 与一根 P1 的短 smoke：源前缀逐条一致、状态文本+引擎 RNG fingerprint 匹配、正常 C002 stock action 与 archive 一致、Lightning 候选全合法、now/defer intervention 在正确轮次出现、`defer` 的等待/无可用情形被正确记载；并确认主 searcher 的 `decision_idx` 和后续 C002 动作未因 auxiliary scoring 改变。短 smoke 不计入正式终局样本。
- 正式队列最多12根，每根最多一个新的 now/defer 终局分支；如果身份校验允许复用，预计12个新终局分支，最多16个。八 worker，逐局 trace、AI stderr 分流且 tag 唯一，使用 `D:/Program Files/Git/bin/bash.exe` 启动 `code/run_logged.sh`。不改官方 `Ant-Game` 子模块。先核查其他作业的实际活动 CPU，确保整个工作负载不超过16个活动核心。
- 每条正式 branch 必须 `exit=0`、`verdict=engine`、terminal、illegal=0；根前缀和 root action 通过完整 trace 比对，stock-source reuse 必须校验 source hash/根动作/下一己方 Lightning（如适用）。任何前缀偏差、错误 seed/seat/opponent、缺失 trace、动作 marker 与操作 trace 不一致均不能作为有效比较。

## 主要读数与局限

- 每根记录 source/branch HP 差与胜者、`now−stock`、`defer−stock`、`defer−now` 的终局差及方向；胜负与 HP 平局分开。主要分层是 HOLD 4根、RU Lightning 4根、冠军 Lightning 4根。seed 作为聚类单位给出 bootstrap 描述区间，并列出每个 seed 的根数；不以12根推断胜率。
- 报告 Lightning 的 root action、延迟动作 round、是否成功施放、不可用原因、位置、开火/冷却和是否在结果前被摧毁；另外报告匹配源局与各 treatment 的真实对手行动、终局 wall time。若额外 scorer 的耗时可测，明确区分 auxiliary scoring 与整局并发 wall time。
- 根状态受近终局过滤且四个 HOLD 根只来自冠军、early/later 分布由真实库存决定；branch 改变后对手与本方继续策略会重规划。这个实验只能说明选定源局上即时/延迟的一次 Lightning 变化，不测通用政策价值，也不能把 HOLD 根上的 stock 与 Lightning 根上的 now 合并成无混杂的总体估计。

## Smoke gate 调整（正式局启动前）

双 seat smoke 中 RU seed12 P0 r92 的 defer 分支保持了截至 r92 的完整源前缀，正确在 r92 以 HOLD 替换 Lightning，并于下一己方决策 r93 按八位置 Lightning-only scorer 施放 [21,10,4]；`same_as_stock=1` 指它等于这个反事实 HOLD 分支中 C002 正常搜索的 r93 操作，不表示与归档源局相同（源局在 r92 已施放 Lightning，r93 处于冷却），非法数为0。

冠军 seed21 P1 r63 的 now smoke 在根介入前已偏离历史：最早差异为外部 champion P0 r34。原归档 MCTS 在5秒限制下耗时5224ms后选择 HOLD；smoke 中同位置耗时5069ms，产生降级+升级。C002 至该点之前一致，但完整 root fingerprint 不再相同，通用 branch hook 随即拒绝覆盖 r63 的不同 stock 动作。该差异来自冠军的5秒时间限制搜索而非 Lightning hook。故不能把历史 champion 终局当作匹配 stock，也不能在不恢复 archived opponent prefix 的情况下纳入 champion 分支。

为遵守同状态校验，首个正式队列先运行四个 RU Lightning 根；每个 defer 分支与对应 archive stock 配对，now 使用原 Lightning stock。冠军归档对手在5秒 MCTS wall-time fence 下会偶发改变分支，因此冠军不复用归档终局作为新的 counterfactual 对照。C032 已追加使用 `MVS_RECOVER_OPS_JSON` 的 Magica 官方前缀恢复协议：从 seed/r0 起逐轮注入归档 champion actions，同时由 live C002 重放并逐动作核验其归档前缀；根轮 C002 侧保持 live，且须由 branch hook 检查根状态文本、引擎 RNG、源 C002 action 和 intervention marker。根后两侧回到实时策略。

冠军恢复支路每根都跑新的 live identity-stock 对照：HOLD 根跑 stock/HOLD、now、defer 三个终局轨迹；LIGHTNING 根的 stock 与 now 是相同根操作，因此同一 recovered identity-stock 轨迹用于两者，再另跑 defer。结果将 archive 终局仅作描述性参考，primary 比较使用同根 fresh recovered stock。全部20个 champion 新 continuation 分支与4个 RU defer 分支分阶段调度，合计最多8个 match slot；运行前完成 P0/P1 recovered-prefix smoke，恢复轮数/seat/根前缀必须全匹配。首个 RU `run_logged` 不覆盖尚未实现的 champion recovered-control 设计，champion 作为独立 logged batch 报告。
