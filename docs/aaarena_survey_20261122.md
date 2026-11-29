# AAArena 评测 API 调研（申请 / 提交格式 / 我们能否打包 / 值不值得）

> 调查对象：`其他版本ai/AAArena/`（子模块 `origin = https://github.com/THU-CST-SAST/AAArena.git`，
> 本地 HEAD `fd52d233`，2026-10-09，`git describe` 无 tag）。
> 调查日期：2026-11-22。**只读**：没有装依赖、没有跑对局、没有解 `assets/*.tar.gz`（只用 `tar -tzf` 列目录）、
> 没有改任何既有文件，只新增本文件。CPU/GPU 上有训练在跑，全程未起任何重活。
>
> 引用格式 `<文件>:<行号>`，路径相对 `其他版本ai/AAArena/`（除特别标注）。

---

## 0. 一句话结论

**值得申请（成本≈一个 GitHub issue，产出=能打 191 个冻结强敌 + 拿 detailed 回放的正式 Elo/rank），
但真正的卡点不是 token 而是「我们的 AI 依赖 Windows 版 pybind 引擎 `native_game.pyd`，服务端是 Debian 13 x86-64」；
所以第一步不是去提 issue，而是在 Linux（WSL2/Docker）上把 `native_game` 编成 `cp310` 的 `.so` 并跑通一次
纯 Python 的 `main.py` 提交包——这一步做完，PPO 桥的整包约 1.9 MB（含 `.so`；不含则约 0.7 MB），
离 32 MiB 上限还有 16 倍余量，申请才立刻有产出。**

---

## 1. 调查范围与方法

读过的文件：`README.md`(363 行)、`docs/evaluation-api.md`、`docs/remote-evaluation.md`、`docs/runtime.md`、
`docs/offline.md`、`pyproject.toml`、`PACKAGE-MANIFEST.json`（schema=1, name=AAArena, version=0.4.0,
12 games + 272 个文件哈希）、`scripts/evaluate_policy.py|practice.py|validate_remote.py`、
`src/aa_arena/benchmark/{remote,evaluation_server,service,matches,experiment}.py`、
`src/aa_arena/{resources,core/player_entry,core/python_sdk,core/native_sdk,core/player_environment,saiblo/judger,sandbox/model,sandbox/systemd}.py`、
`results/elo/antwar2/*`、`results/availability/*`、`environment/player-requirements.txt`、
以及本地副本 `其他版本ai/AAArena规则/antwar2/{rules.md,game.yaml,decision_space.yaml,README.md}`。

antwar2 的 GamePack 内容用 `tar -tzf assets/antwar2.tar.gz` 列（3694 个条目），关键结构：

```text
games/antwar2/public_sdk/main.py  ai.py  common.py  protocol.py        ← Python 选手入口（历史 starter）
games/antwar2/public_sdk/SDK/{backend/{engine,state,model,core,runtime,forecast}.py,
                               utils/*.py, training/*.py, alphazero.py, native_adapter.py}
games/antwar2/public_sdk_cpp/{INTERFACE.md, Makefile, main.cpp}        ← C++ 参考实现（alternatives）
games/antwar2/backend/logic/gamecode_logic/game/{src,include}/*        ← 规则权威：官方 C++ 后端
games/antwar2/evaluator/{arena,runtime,replay,narrate}.py  plugin.py
games/antwar2/players/pool/  ← 91 个已公开选手包（另 players/manifest.tsv、publication.json）
```

（`public_sdk_cpp` 只有 3 个文件，不含引擎源码，见 `src/aa_arena/core/native_sdk.py:125` 要求
`public_sdk_cpp/native_sdk_catalog.json` 才能做 native overlay。）

---

## 2. ① 怎么申请评测 API

### 2.1 明文写了什么

`README.md:154`（唯一一句申请说明，逐字）：

> **Request a personal evaluation token from the maintainers through a GitHub issue; never post tokens in an issue or commit them.**

配合 `docs/remote-evaluation.md:3`：

> Ask the repository maintainers for access; tokens have per-user run quotas and are never included in the repository.

所以：**确实写了「去 GitHub 提 issue 向维护者申请个人 token」**，但——
**仓库里没有任何 issue 模板**（`glob **/ISSUE_TEMPLATE*` 与 `.github/` 在本子模块里都不存在；
根目录只有 `.gitignore/LICENSE/PACKAGE-MANIFEST.json/README.md/pyproject.toml` + 10 个目录），
也**没写 issue 里要填什么字段**、**没写审核标准**、**没写等待多久**。

唯一的"官方地址"是仓库本身：`README.md:57` 的 `git clone https://github.com/THU-CST-SAST/AAArena.git`，
和本地子模块的 `origin` 一致 ⇒ issue 就提在这个仓库的 Issues 页（**具体 URL 需要去 GitHub 确认**，本机无法验证该页存在）。

### 2.2 URL 从哪来 —— **公开的，不用申请**

| 变量 | 来源 | 证据 |
|---|---|---|
| `AA_ARENA_EVAL_URL` | 默认值写死在客户端：`https://101.42.12.204` | `src/aa_arena/benchmark/remote.py:99` |
| 同上（文档口径） | "Formal ... use the authenticated HTTPS service at `https://101.42.12.204`" | `README.md:46`、`README.md:157`、`docs/remote-evaluation.md:3` |
| 同上（可换部署） | `AA_ARENA_EVAL_URL` 可指向另一个兼容的 HTTPS 部署 | `docs/remote-evaluation.md:3`、`evaluation-api.md:20` |
| `AA_ARENA_EVAL_TOKEN` | **申请后私发**，每用户 Bearer token，仓库里没有 | `docs/evaluation-api.md:3`、`README.md:163` |

证书：IP 直连有受信证书，不需要域名、不需要关校验（`README.md:163`）。
客户端拒绝重定向、远程必须 HTTPS（`remote.py:106-118`、`remote.py:92-94`）。

⇒ **URL 是公开常量；只有 token 需要申请。**（这点容易搞反：`AA_ARENA_EVAL_URL` 看起来像"申请后给你"，
实际上是仓库里就写死的公网 IP；它出现在环境变量里只是为了能切部署/做测试。）

### 2.3 配额 / 审核 / 等待时间

有配额，写得很硬（服务端代码可查），但**没有"审核流程/等待时间"的字样**：

| 约束 | 数值 | 证据 |
|---|---|---|
| 每次 run 的预算 | 最多 `128 small + 16 large`（新 run 硬上限） | `evaluation_server.py:152-153`、`evaluation-api.md:12`、`README.md:229` |
| small 单位消耗 | 每个对手 1 单位（一 job 可带 1–8 个对手） | `evaluation-api.md:12`、`evaluation_server.py:210-212` |
| large 单位消耗 | 1 单位 = 打完**完整冻结池**（antwar2 = 191 人，见 §5.1） | `evaluation-api.md:12`、`evaluation_server.py:233-238` |
| 续跑（continuation） | 完成的 128/16 run 可**一次性**扩到 `384/48`（+256/+32） | `evaluation_server.py:138-150`、`README.md:240-248` |
| 每账号 run 数 | 服务端 `max_runs` 默认 **100**（可被部署方改） | `evaluation_server.py:154-156` |
| 并发 | 每 run **只允许 1 个** queued/running job | `evaluation-api.md:18`、`evaluation_server.py:193-200` |
| 幂等 | `submission_id` 是幂等键，相同内容重试不二次扣费；不同内容复用同 ID 被拒 | `evaluation-api.md:12`、`evaluation_server.py:178-180` |
| 匿名访问 | **没有** | `README.md:163` |

**仓库里没写**：申请要等多久、有没有人工审核、token 有效期、不同人配额的差异、是否按游戏分开发。
`README.md:163` 只有一句 "Each token has a run quota."，具体配额只有运维侧知道 ⇒ **需要去 GitHub/邮件问维护者确认**。

### 2.4 申请所需材料清单（据仓库可推断的部分；**没有真的去提 issue**）

仓库没有模板，以下是"从服务端实现反推 + 礼貌必备"的清单，**标注了哪些是仓库明确要求、哪些是我们的补充**：

**A. 仓库/文档明确要求（必需）**
1. 一个 GitHub 账号（issue 要挂在账号上，token 是 per-user 的：`evaluation-api.md:3`）。
2. **不要在 issue 里贴 token / 密钥**（`README.md:154` 明文禁止；token 由维护者私发）。
3. 说明你要评的游戏（12 个 CLI 标识符之一，antwar2 = `antwar2`，见 `README.md:31-38`）。
4. 说明用途是**评测自己的策略**（服务端模型/代码在本地跑，只有冻结候选策略被上传：
   `docs/remote-evaluation.md:5`、`README.md:46`）。

**B. 从服务端实现能反推、建议一起给的（便于维护者开账号）**
5. 希望的账号标识（`owner` 名，服务端 `users{owner:{token_sha256,max_runs}}` 以它为键：`evaluation_server.py:78-85`、`tests/test_remote_evaluation.py:74-77`）。
6. 估计的 run 数量 / 是否要用续跑 384/48（对应 `max_runs` 与配额设定：`evaluation_server.py:154-156`）。
7. 是否需要 detailed（带轨迹）还是 binary（只给胜负）——这决定 run 的 `experiment.feedback`，且**创建 run 后不可改**
   （`evaluation-api.md:14`、`evaluation_server.py:124-130`）。
8. 是否需要 `AA_ARENA_EVAL_URL` 指向别的部署（否则默认 `https://101.42.12.204`）。
9. 自报模型/环境无关——**不需要**模型 API key：模型推理在本地，provider 凭证与评测凭证是分开的
   （`README.md:154`）。也不要求腾讯云凭证（`evaluation-api.md:31`）。

**C. 仓库里没写、必须问的**
10. 单次申请的配额（128/16 是"每个 run"的上限，**每个 token 能开几个 run 没说**）。
11. 是否接受"非论文复现用途"的申请（README 通篇是论文协议口径，是否允许只用来做对手池评测未写）。
12. issue 的标题/标签约定。

---

## 3. ② 提交格式与打包要求

### 3.1 上传编码（确切要求）

`docs/evaluation-api.md:16`：

> Uploaded strategies are directories encoded as a list of `{path,data,executable}` objects, with base64 file contents.
> Absolute paths, traversal, symlinks and oversized uploads are rejected. Both standalone source files and
> multi-file buildable policies use this format. The evaluated strategy must implement the selected game's SDK interface.

实现见 `src/aa_arena/benchmark/remote.py:41-65`（`pack_strategy`）：

- 每个普通文件一条：`{"path": <相对 posix 路径>, "data": <base64>, "executable": <st_mode & 0o111 是否为真>}`（`remote.py:56-62`）；
- **符号链接直接报错**（`remote.py:46-47`）；**硬链接也报错**（`st_nlink != 1`，`remote.py:50-51`）；
- 路径规则：不能为空、不能含 `\`、不能含 `\x00`、不能绝对、不能有 `.`/`..`/空段（`remote.py:28-38`）；
- 上限：**`MAX_FILES = 4096`**、**`MAX_UPLOAD = 32 MiB`（解 base64 后总字节）**（`remote.py:18-19`）；
- 服务端解包时重算同样的限制，并把 `executable` 映射成 `0o700/0o600`（`remote.py:68-89`）。
- 响应上限 64 MiB（`remote.py:20`）；回放 artifact 只收 `.json`/`.md` 且总 ≤ 32 MiB（`remote.py:286`、
  `evaluation_server.py:356-364`）。

**入口可执行文件叫什么**：不是"指定名字的可执行文件"，而是**入口类型**：
服务端 preflight 要求策略树里**存在** `main.py` / `Makefile` / `makefile` / `CMakeLists.txt` 之一
（`benchmark/service.py:290-292`）；找 Python 入口时**优先根目录 `main.py`**，否则取最浅层 `main.py`
（`core/player_entry.py:49-63`）。

### 3.2 语言限制 / 是否允许 Python / 是否要自带解释器

- **明确允许 Python**，而且 antwar2 的**历史 starter 就是 Python**：
  `src/aa_arena/resources.py:104-112`（`("antwar2","default")` 的提交说明）逐字：

  > Submit the entire directory with `main.py` at its root; do not replace the stdio protocol loop.
  > `ai.py` must export `class AI`. The recommended path is to inherit `common.BaseAgent` and implement
  > `choose_bundle(self, state: BackendState, player: int, bundles: list[ActionBundle] | None) -> ActionBundle`.
  > `self.list_bundles(state, player)` returns protocol-legal candidates...
  > Preflight: `python -m py_compile main.py ai.py common.py protocol.py`; submission command: `python main.py`.

- C++ 也允许（`public_sdk_cpp` 是 alternatives：`resources.py:60`，`tar` 里有 `INTERFACE.md/Makefile/main.cpp`；
  构建约定见 `README.md:87`，GCC/G++ 14.2，Make/CMake，编译器身份进 build-cache key）。
- **不需要自带解释器**：选手统一用服务端的 shared player env（venv，**Python 3.10**）执行
  `<player-env>/bin/python main.py`（`core/player_environment.py:127`、`:143-146`、`:167-176`）。
- **依赖白名单 = 那个 player env 的 pinned 列表**（`environment/player-requirements.txt:1-21`），其中：
  `torch==2.2.2+cpu`、`numpy==1.26.4`、`scipy==1.12.0`、`scikit-learn==1.4.2`、`numba==0.59.1`、
  `gym==0.26.2`、`opencv-python-headless`、`tensorflow-cpu==2.15.1`、`pettingzoo`、`tianshou` 等。
  ⇒ **torch 有，但是 CPU 版；numpy 是 1.26.4（不是 2.x）**。
- **不能装包、不能联网**：选手跑在隔离的 filesystem+network namespace 里（`docs/runtime.md:3`、
  `README.md:85` "AI9 players execute in separate filesystem and network namespaces"）。
- **不能靠环境变量配置**：选手进程的环境是白名单 `PATH/LANG/LC_*/SYSTEMROOT/TMPDIR/HOME`
  + `PYTHONUNBUFFERED/PYTHONDONTWRITEBYTECODE` + BLAS 线程数=1 + `HOME=/tmp/home`
  （`src/aa_arena/sandbox/model.py:55-71`、`sandbox/systemd.py:509-522`）
  ⇒ 我们那套 `AZAI_*` 环境变量契约**在提交里全部失效**，必须写死默认值 + 用相对路径找 ckpt。

### 3.3 antwar2 的入口协议，和"官方 SDK"的关系

- 协议：**Saiblo stdio 帧**。选手→判题器是 `4 字节大端长度前缀 + UTF-8 JSON 载荷`，
  判题器→选手是裸 JSON（`其他版本ai/AAArena规则/antwar2/decision_space.yaml:70-74`：
  `player_frame: length_prefixed_i32_be`、`judge_payload: raw_json_payload`）。
  本地实现：`src/aa_arena/saiblo/protocol.py:61-88`（`encode_init`/`encode_ai_message`）、
  `saiblo/judger.py:558`（`_write(player.stdin, content.encode())`）。
- 决策接口：**`ai.py` 里的 `class AI`**，推荐继承 `common.BaseAgent` 实现 `choose_bundle(...)`，
  返回 `self.list_bundles()` 给出的合法候选之一（`resources.py:106-111`）。
  与"测量契约"的差异要注意：`decision_space.yaml:8` 写的是 `entry_symbol: AI.choose_operations`
  （那是 IG/KL 测量的入口口径），**历史 starter 的真实入口是 `choose_bundle`**（`resources.py:107-110`）。
- 初始帧：`"<player> <seed>\n"`，之后每回合是"局面文本 + 对手操作文本"
  （我们自己的复刻器 `code/test_match/az_bridge_ai.py:16-19` 与 `rv4_pkg/protocol.py` 已核准这条时序）。
- **和官方 SDK 的关系**：SDK 是**随策略一起提交的**（`public_sdk/` 整目录：`main.py`、`protocol.py`、
  `common.py`、`SDK/` 树），服务端只做**可选 overlay**：
  `core/python_sdk.py:34-89` 是唯一一个 antwar2 overlay（`antwar2-refund-forwarding-v1`），
  **仅当** 提交里 `SDK/backend/state.py` 的 sha256 = `93114a0f…` 且 `SDK/backend/engine.py` = `fdf2c49e…`
  时才生效（`python_sdk.py:12-16`、`:41-44`），且**不改你的文件**，只在 runtime copy 上改（`:59-82`）。
  ⇒ 提交里必须**自带 SDK**（服务端不会替你补 Python 侧 SDK 文件）；C++ 侧才有 "把缺失的 SDK 文件拷进 staging"
  的机制（`core/native_sdk.py:289` 附近）。

### 3.4 硬限制一览（大小 / 超时 / 依赖 / 沙箱）

| 项 | 限制 | 证据 |
|---|---|---|
| 上传总大小 | 32 MiB（解 base64 后） | `remote.py:19` |
| 文件数 | 4096 | `remote.py:18` |
| 单路径长度/形态 | 相对 posix、禁 `\`/`..`/绝对/空段；禁 symlink、禁硬链接 | `remote.py:28-51` |
| 每回合决策时限 | **默认 3.0 s**，实际以官方后端下发的 `RoundConfig.time` 为准（judger 收到就用它覆盖） | `saiblo/judger.py:282`、`:511-518` |
| 单场比赛总时限 | **1800 s** | `saiblo/judger.py:44`、`benchmark/matches.py:208` |
| 回合上限 | 512 轮；未分胜负时依次比 基地HP→击杀敌蚁数→超级武器更少→**AI 总耗时更低** | `AAArena规则/antwar2/rules.md:59-60` |
| 选手环境 | Python 3.10 venv（固定 pinned 依赖，CPU torch）；无网络；FS 只读+包目录 | `player_environment.py:143`、`player-requirements.txt`、`docs/runtime.md:3` |
| 自定义 env | **不支持**（白名单） | `sandbox/model.py:55-71` |
| 回放大小 | 单个 public replay ≤ 256 KiB（会裁剪），源回放 >64 MiB 直接不外发 | `src/aa_arena/replay/public_json.py:19-20` |
| 失败重试 | 仅 `error.retryable=true` 时用**同 ID 同内容**重试；改策略要用新 submission_id 并**再扣 1 单位** | `evaluation-api.md:18` |
| 平台 | **只支持 Debian 13 x86-64 Linux**；Windows/macOS/ARM 本地跑不了 | `README.md:52`、`:63`、`docs/runtime.md:5` |

---

## 4. ③ 我们能打包吗

### 4.1 结论先说

| 我们的臂 | 能不能按现状打包 | 卡在哪 | 需要哪些文件 | 估算体积 |
|---|---|---|---|---|
| **PPO 桥**（`ppo_bridge_ai.py` → `ppo_v3_ai.py`） | **能，但要 3 处改造 + 1 次 Linux 构建** | ① 依赖 `native_game`（Windows `.pyd`）② 没有 `ai.py/BaseAgent` 外壳 ③ 配置走 `AZAI_*` env（提交里没有 env） | `main.py/protocol.py/common.py` + `SDK/`(26 个 py) + `ai.py`(需新写) + `my_ai/{network,fireable_features,decoder}.py` + `az_intent/{ppo_v3,ppo_v3_pos,ppo_v3_collect,ppo_v3_arch,ppo_v3_value,light_s1hp,qmlp_leaf,value_net,flat_rollout_greedy,game_state_facade,ppo_v3_train,az_selfplay}.py` + `iter0200.pt` + `native_game.cpython-310-x86_64-linux-gnu.so` | **≈1.9 MB**（不含 `.so` 时 ≈0.7 MB；明细见 §4.4） |
| **搜索臂**（`az_bridge_ai.py` + `bundle_mcts`） | **能，但改造量比 PPO 大** | 同上 ①②③，且 ④ `az_bridge_ai.py` 自带一套"影子裁判"（`import match_via_sdk`），提交里**用不上**，得剥掉；⑤ 依赖模块更多（`menu3_candidates`、`unified_cand`、`sparse_ucb`、`critic_leaf`…） | 同 PPO 的协议壳+SDK+`.so` + `az_bridge_ai.py`(213 KB) 或改写后的 `ai.py` + `az_intent/{bundle_mcts,unified_cand,sparse_ucb,flat_rollout_greedy,value_net,value_override,critic_leaf,menu3_candidates,az_selfplay}.py` + `my_ai/*` | **≈2.0–2.5 MB**（`my_ai` 关键模块合计 954,590 B，实测；py 全量 3.09 MB/223 文件，需裁剪） |

⇒ **两套都能塞进 32 MiB / 4096 文件**（体积完全不是问题）；**真正的硬卡点是"Linux 原生引擎"**，
而不是大小、不是超时（PPO 单次前向 + 位置层在 C++ 引擎上实测 107/67 ms，远低于 3 s；换成 Python 引擎是 3812/2278 ms，
**会直接被 3 s 判超时**，见 `code/my_ai/az_intent/ppo_v3_pos.py:536-554` 的注释）。

### 4.2 共同死结：`native_game`

- 我们的状态机是 **C++ 引擎的鸭子类型壳**：`GameStateFacade.initial()` 里 `import native_game`
  （`code/my_ai/az_intent/game_state_facade.py:142-161`），底层是 `code/cpp_engine/native_game.pyd`
  （**Windows x64，1,236,574 B**，旁边还带 `libstdc++-6.dll`/`libwinpthread-1.dll`/`libgcc_s_seh-1.dll`，
  由 `code/cpp_engine/Makefile` / `build.sh` MinGW 构建）⇒ **在 Debian 13 上 `import` 必然失败**。
- 而且这是**硬红线**：`assert_cpp_engine()` 只要 `type(state).__name__ != "GameStateFacade"` 就 `raise`
  （`code/my_ai/az_intent/ppo_v3_pos.py:532-554`），PPO 在**建局时**和**每次决策前**都会过它
  （`code/test_match/ppo_v3_ai.py:239-248`、`:437`）。搜索臂同理（`az_bridge_ai.py:1271-1295` 用
  `bundle_mcts` + `fireable_features`，局面也来自 facade）。
- 为什么不能用服务端的纯 Python 引擎兜底：`Ant-Game/SDK/backend/engine.py:1-11` 确实是**纯 Python + numpy**
  （26 个 py，288,878 B），但（a）`assert_cpp_engine` 会拒绝；（b）实测慢 34–37 倍（`ppo_v3_pos.py:536-554`），
  3 s 回合限制下会 forfeit；（c）`CLAUDE.md` 明确"官方 python 引擎实现的有些问题，c++ 引擎才对"。

**可解，但需要一次 Linux 构建**：`native_game` 的来源是 `code/cpp_engine/{binding.cpp,m1_support.cpp}` +
`Ant-Game/game/src`（CLAUDE.md：antwar2 的 C++ 后端与本地 Ant-Game 引擎逐字节相同），用 g++14 + pybind11
在 x86-64 Linux 上编出 `native_game.cpython-310-x86_64-linux-gnu.so`，塞进包目录根即可（服务端 player Python = 3.10，
ABI 对得上；glibc 需 ≤ 2.41，建议在 Debian 12/13 或 Ubuntu 24.04 容器里编，`-static-libstdc++` 更稳）。

### 4.3 `ai.py` 缺失：两套都还没有 BaseAgent 外壳

- 全仓库只有 `rule_v4` 有：`code/test_match/rv4_pkg/ai.py`（`BaseAgent`）——那是我们用 rule_v4 当**对照/known-good** 的壳。
- PPO 侧有 `code/test_match/ppo_v3_ai.py`，但它是一个**整进程的协议朗读器**（自己读帧、自己回包：
  `_PROTO_OUT = sys.stdout.buffer` 在 `ppo_v3_ai.py:85`，`main()` 在 `:382`），不是 `BaseAgent`。
  ⇒ 要么把它当 `main.py` 直接提交（走它自己的 stdio 循环，风险：与 AAArena 版 `protocol.py` 是否逐字节同源**未验证**），
  要么抽一个 `ai.py: class AI(BaseAgent)` 只复用它的决策路径（`available_classes → encode → forward →
  masked_log_softmax → 采样/argmax → step_decision`，见 `ppo_v3_ai.py:22-26` 的自述）。
- 搜索臂连"整进程朗读器"都得靠 `az_bridge_ai.py`，而它 `import` 了我们自己的裁判
  （`az_bridge_ai.py:93-110` 加载 `match_via_sdk.py`；`match_via_sdk.py:25` 再 `import GameStateFacade`）
  —— 提交到 AAArena 时这套影子裁判**是冗余的**（服务端自己就是裁判），保留只会带进 60 KB 无用代码和路径耦合。

### 4.4 PPO 桥：最省的一条路

现成材料（都已在本仓）：

| 文件/目录 | 体积 | 说明 |
|---|---|---|
| `training_history/ppo_v3_m5_long/iter0200.pt` | **234,893 B** | 现役 ckpt（`ppo_bridge_ai.py:159` 的 `DEFAULT_CKPT`） |
| `Ant-Game/SDK/`（26 个 py） | **288,878 B** | 官方 Python SDK（`SDK/backend/engine.py` 83 KB 是纯 Python） |
| `code/my_ai/{network,fireable_features,decoder}.py` | 20,638 + 11,334 + 22,583 | 网络 / 特征 / 位置掩码 |
| `code/my_ai/az_intent/{ppo_v3,ppo_v3_pos,ppo_v3_collect,ppo_v3_arch,ppo_v3_value,light_s1hp,qmlp_leaf,value_net,flat_rollout_greedy,game_state_facade,ppo_v3_train,az_selfplay,pos_small}.py` | ≈620 KB | 决策链 + 依赖（`ppo_v3_pos` 会 import `ppo_v3_train.load_ckpt`、`az_selfplay.load_three_models`） |
| `native_game.*.so`（**还没有**） | ≈1.2 MB | 唯一需要新建的二进制 |
| `main.py/protocol.py/common.py` + 新写 `ai.py` | ≈20 KB | 协议壳；`rv4_pkg/` 里已有前三个的可用副本 |

- **GPU 依赖：无**。PPO 推理在 CPU，且服务端只有 `torch==2.2.2+cpu`（`player-requirements.txt:15`）。
- **总大小**：≈1.9 MB（含 `.so`），远低于 32 MiB；文件数 <100，远低于 4096。
- **额外风险**：服务端 `numpy==1.26.4`（我们是本机 numpy，版本未核）；`torch 2.2.2` 读 2.x 存的 ckpt 一般没问题，
  但要以实测 `torch.load(iter0200.pt)` 为准；服务端 `SDK/backend/state.py` 哈希与我们的副本**不一致**
  （AAArena pinned `93114a0f…`/`fdf2c49e…`，见 `python_sdk.py:12-16`；我们 `Ant-Game/SDK/backend/state.py` =
  `cefff231…`，`engine.py` = `2d22da38…`）⇒ 那个 refund-forwarding overlay 不会触发，**语义可能与"论文口径"差一点点**。
  要不要对齐，取决于我们是否愿意用包里的 `public_sdk/` 原样替换本地 SDK（需要解 tar 对比，本次被纪律禁止）。

### 4.5 三条可选路线与成本（建议按 1→2→3 排）

1. **先 Linux 化 + PPO 单文件提交（成本最低，1–2 天）**：WSL2/Debian 13 里编 `native_game.so` →
   写 15 行的 `ai.py(BaseAgent)` 只包 PPO 决策 → 本地用 `scripts/practice.py --list/--rank` 打公开子集
   （不需要 token，`README.md:48`、`scripts/practice.py:1-21`）→ 再申请 token 打 191 人池。
2. **搜索臂后置（成本中，2–4 天）**：把 `bundle_mcts` 直接接到 `BackendState`→facade 的适配层（不经过
   `az_bridge_ai` 的影子裁判），再处理它的 env 依赖（`AZAI_CKPT/AZAI_ITERS/...` 现在只能写死默认值）。
3. **C++ 重写（成本最高，不建议）**：`public_sdk_cpp` 只有 `INTERFACE.md/Makefile/main.cpp`，不含引擎；
   真要走 C++ 得把 `Ant-Game/game/src` 整个编进包（服务端确实支持 Makefile/CMake 原生包，`resources.py:117`），
   等于把搜索/PPO 用 C++ 再实现一遍。

---

## 5. ④ 值不值得

### 5.1 拿到 token 后能测什么（这是全仓最有价值的部分）

- **对手池 = 冻结的完整人类池，antwar2 有 191 个对手**：
  `results/elo/antwar2/measured_ranking.tsv` **191 行**（表头 1 行，见 "rank player_id measured_elo …"），
  最高 `measured_elo = 2335.64`（rank 1），最低 `383.39`（rank 191）；
  `results/availability/antwar2/runnable.json` 里 `"verified": 191`；
  `results/availability/README.md:5` 说明"进入 archive 不等于能当对手，每个 run 会把确切对手清单封存到
  `controller/opponent-pool.json`"。服务端要求"私有池 == 公开元数据"（`evaluation_server.py:90-97`）。
  （注：`AAArena规则/antwar2/game.yaml:23` 说 pool 有 500 个 submission；`tar` 里 `players/pool/` 只有 **91** 个已公开包。
  191 是**可用对手数**，91 是**公开源码包数**，两者不是一回事。）
- **small 可以手挑对手**：`scripts/evaluate_policy.py --opponents <id…>`（`evaluate_policy.py:17`、`:38-42`），
  服务端只对 `top4/top5/clone/offpolicy` 这些实验臂加限制，`policy == "model"`（默认）时**只要 ID 在池子里就接受**
  （`evaluation_server.py:202-232`）⇒ **可以直接点名打 rank 1–8 那些"源码永不公开"的强敌**（`README.md:44`）。
  一 job 最多 8 个对手，128 单位 = 128 盘。
- **detailed 会给回放**：`feedback=detailed` 返回 public trajectory（`.json` 回放 + `.md` 叙述，
  `evaluation-api.md:14`、`evaluation_server.py:346-373`）；`binary` 只给 win/non-win 且**不含** dense replay
  （`evaluation-api.md:14`、`validate_remote.py:38-43`）。**对手源码永不外发**（`evaluation-api.md:3`、`README.md:44`）。
- **large 给完整池的 Elo/rank/逐对手统计**，但没有 dense 轨迹（`evaluation-api.md:14`、`README.md:46`）。
- **拿不到**：off-policy replay catalog（"hosted catalog is not provisioned"，`README.md:296`、`docs/offline.md:22`）；
  对手之间的对局；对手源码。

### 5.2 对我们两个缺口的帮助

| 我们的缺口 | API 帮不帮得上 | 说明 |
|---|---|---|
| **缺少"敌方 L2+ 塔"的数据** | **帮一半，且不是最便宜的解法** | 能拿到的是"**我们 vs 强敌**"的 detailed 回放，而回放里"敌方塔"是可解析的：`towers` 是**增量流**（`type == -1` 删除，否则按全局塔 ID 创建/更新，见 `AAArena规则/antwar2/replay_format.md:11`），`op0/op1` 是双方**同轮被接受的有序原子操作**（`replay_format.md:23-25`）⇒ 敌方每一次 `12 UPGRADE_TOWER(tower_id, target_type)`、每一座塔的 HP/等级变化都能逐帧还原。但样本量受配额限制（128 盘/run），而且要先把包打出来。**更便宜的替代**：本地生成 human-vs-human replay catalog（`docs/offline.md:1-20` 的 `scripts/offline/make_pool_dense_catalog.py`，**不需要 token**，只用 91 个公开包，注意是"两两对打"所以很贵），这个才是"批量造敌方塔数据"的正路。 |
| **缺少多样强敌** | **帮得上，而且是唯一途径** | 191 个冻结对手、含 top-8（源码不给但能打），还有 side-balanced（`game.yaml:17` `roles_symmetric: false`，需两边各打一次：`benchmark/matches.py:301-308`）。我们现在的外部标尺只有 rule_v4 / 亚军 exe（`docs/champ_ladder_plan.md` 提的"从没跟冠军/亚军打过"问题，`az_bridge_ai.py:3-5`），这套 API 正好补"冠军那一端"。 |
| 想要"正式 Elo/rank"发表口径 | 帮得上 | large 一次打完整个 191 人池（1 单位），给 Elo/rank/逐对手统计。 |

### 5.3 成本与风险（值不值得的量化）

- **申请成本**：一个 GitHub issue（材料见 §2.4），**零金钱成本**（模型 API key 与评测 token 分离，`README.md:154`）。
- **使用成本**：每 run 128 small + 16 large；续跑一次性 +256/+32（`evaluation_server.py:138-150`）。
  一次 antwar2 全池 large = 1 单位，即 **一个 128/16 的 run 可以测 16 次全池 Elo**。
- **我们自己的前置成本**（才是真成本）：Linux 化 + `.so` + `ai.py` 外壳，估 **1–2 天**（PPO）/ **2–4 天**（搜索臂）。
- **风险**：
  1. 服务端 3 s/回合 + 512 回合上限（`judger.py:282`、`rules.md:59-60`）——我们的搜索在 Windows 上没有硬时限跑，
     第一次提交很可能因超时 forfeit（而且**每次失败都扣预算**，`evaluation-api.md:18`）。
     ⇒ 上线前应该在本地把"单决策 p99"量到 <2.5 s。
  2. 服务端 SDK 版本与我们本地不一致（§4.4 的哈希差异），可能导致"本地好、远端差"的读数漂移。
  3. 平台只有 Debian 13 x86-64（`README.md:63`）⇒ 我们**必须**先有 Linux 环境，否则连本地 practice 都跑不了。

---

## 6. 建议的下一步（按顺序，先不花钱不申请）

1. **WSL2/Debian 13 里编 `native_game` 的 `.so`**（源：`code/cpp_engine/binding.cpp` + `m1_support.cpp` +
   `Ant-Game/game/src`；pybind11；目标 `cp310`），在容器里 `import native_game` + 跑一次
   `GameStateFacade.initial(seed=42)` 冒烟。**这一步不依赖 AAArena，先做**。
2. **在 Linux 上装 AAArena 的公开子集做本地 practice**（`scripts/setup_local.py` / `scripts/practice.py`，
   `README.md:56-61`、`README.md:146-150`）——不需要 token，就能验证"我们的包能被服务端 preflight + 裁判接受"，
   还能顺便用 91 个公开对手补多样强敌。
3. **写 PPO 的 `ai.py(BaseAgent)` 最小外壳 + 打包脚本**（把 `AZAI_*` 全部写死默认值，ckpt 用 `__file__` 相对路径），
   本地 practice 打通后再去提 issue 申请 token（此时 128 单位立刻能变成有效读数，而不是拿公费 debug）。
4. 若目标是"敌方 L2+ 塔数据"：**先跑 §5.2 的本地 catalog 生成**（不需要 token），API 只用来做最终标尺。

---

## 7. 关键证据索引（便于复核）

| 主题 | 证据 |
|---|---|
| 申请入口（唯一一句） | `README.md:154`；`docs/remote-evaluation.md:3` |
| 仓库地址 | `README.md:57`；子模块 `origin = https://github.com/THU-CST-SAST/AAArena.git` |
| 无 issue 模板 | 本子模块无 `.github/`、无 `*ISSUE_TEMPLATE*`（`glob` 全仓无命中） |
| URL 默认公有 | `remote.py:99`、`README.md:46`、`README.md:157`、`README.md:163` |
| token 私有 | `evaluation-api.md:3`、`README.md:163` |
| 配额 | `evaluation_server.py:152-156`、`:138-150`、`evaluation-api.md:12`、`README.md:229`、`:240-248` |
| 上传格式 | `evaluation-api.md:16`、`remote.py:41-65`、`:18-19` |
| 入口要求 | `service.py:290-292`、`player_entry.py:49-63`、`resources.py:104-112` |
| 语言/依赖 | `player-requirements.txt:1-21`、`player_environment.py:127`/`:143-146`/`:167-176` |
| env 白名单 | `sandbox/model.py:55-71`、`sandbox/systemd.py:509-522` |
| 时限 | `saiblo/judger.py:44`、`:282`、`:511-518`；`rules.md:59-60` |
| SDK 关系/overlay | `resources.py:40-53`、`:58-67`、`python_sdk.py:12-16`、`:34-89` |
| 池大小 | `results/elo/antwar2/measured_ranking.tsv`(191 行)、`results/availability/antwar2/runnable.json`(`verified: 191`)、`game.yaml:23`(500 submission)、`tar` 里 `players/pool/` 91 个包 |
| detailed/binary | `evaluation-api.md:14`、`validate_remote.py:38-43`、`evaluation_server.py:346-373` |
| 我们的死结 | `game_state_facade.py:142-161`、`ppo_v3_pos.py:532-554`、`ppo_v3_ai.py:239-248`/`:437`、`code/cpp_engine/native_game.pyd`(Windows) |
| 我们的 ckpt / 体积 | `training_history/ppo_v3_m5_long/iter0200.pt` = 234,893 B；`Ant-Game/SDK` 26 py = 288,878 B；关键 `my_ai` 模块合计 = 954,590 B |
| 免 token 的替代 | `README.md:48`、`:144-150`、`scripts/practice.py:1-21`、`docs/offline.md:1-20` |

## 8. 仓库里没写 / 需要外部确认的（不要当成已知）

1. **issue 的 URL、模板、要填的字段**、审核标准、等待时间、token 有效期 ⇒ 需去 GitHub 确认。
2. **每个 token 的真实配额**（128/16 是 per-run 上限；`max_runs` 默认 100 是服务端默认值，实际配给未写）。
3. **antwar2 官方后端下发的 `RoundConfig.time` 到底是多少秒**（judger 默认 3.0 s 只是初始值；
   `rules.md`/`decision_space.yaml` 都没写具体秒数）⇒ 需实测一局或问维护者。
4. **`games/antwar2/evaluator/` 里有没有额外 `preflight_candidate` 约束**（它在这个 tar 里，
   本次不许解包 ⇒ 未读）。若有，可能在 preflight 阶段就拒掉我们的包。
5. **服务端 `public_sdk/` 与我们本地 `Ant-Game/SDK/` 的逐文件差异**（哈希已确认不同，
   但差异内容需解 `assets/antwar2.tar.gz` 才能对比，本次未做）。
6. 服务端 player env 里 `numpy==1.26.4` 与我们本机 numpy 版本的兼容性、`torch 2.2.2` 能否直接吃
   `iter0200.pt` ⇒ 需在 Linux player env 里实测。
