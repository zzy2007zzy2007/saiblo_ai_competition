# 极小二进制回放格式 `replay_min`（2026-11-30）

状态：**完成**（2026-11-30；§3 的 278 局逐位复现 + §4 的体积数字都是本机实测，命令都写在文里可复现）

## 0. 计划（先写再动手）

目标：一个"极小 + 可逐位复现 + 支持 O(1) 随机读"的二进制回放格式，并给出**实测**体积。

| 步骤 | 内容 | 产物 |
|---|---|---|
| P0 | 确认事实：引擎确定性（`docs/ppo_design_20261117.md` §1.1）、op 语义（`Ant-Game/SDK/backend/model.py:Operation.to_protocol_tokens`） | 本文 §1/§2 |
| P1 | 写格式库：单局 blob（位打包）+ shard（块级独立压缩帧 + footer 索引）+ CLI | `code/test_match/replay_min.py` |
| P2 | 造语料：写一个**毫秒级规则 AI**（走官方协议、真 C++ 引擎裁判），批量跑 ≥20 局真对局；dump 里带 `ops_history` + 逐回合状态指纹 | `code/test_match/replay_min_ai.py`、`code/test_match/replay_min_probe.py` |
| P3 | 逐位复现验证：dump→`.rpl`→reader→**真引擎重放**→逐回合 hp/coins/塔数/全状态 sha1 与终局比对 | 本文 §3 |
| P4 | 体积实测：①官方 JSON、②裸位打包、③+zlib(9)、④+zstd；⑤ 块帧 shard（8/32/256/1000/10000 局/片） | 本文 §4 |
| P5 | 随机读耗时：20 个不同 game_id 的中位数 | 本文 §4.4 |

纪律：不改 `Ant-Game/`；测试产物写 `match_results/replay_min_probe_20261130/`；同时运行的进程数 ≤8。

**执行结果**（对照计划）：P1 产物 `replay_min.py`（writer+reader+CLI）✅；P2 语料 **278 局**
（270 局脚本 AI + 4 局亚军 `rule_v4` + 4 局专项覆盖）✅；P3 **278/278 逐位相同（80,530 回合）** ✅；
P4 五档体积 + 8/32/256/1000/10000 局/片的摊销曲线 ✅；P5 随机读 **0.23-0.29 ms/局** ✅。
唯一偏离：原计划"用 `match_via_sdk.py` 的 `DUMP_ROUND` 出 dump"，实测该路径在本仓**坏了**
（`copy.deepcopy(GameStateFacade)` 碰 `native_game.NativeGame` 不可 pickle），改为在驱动进程内挂
两个钩子（见 §6.2 的说明），产出的 dump 与官方 schema 一致。

### 0.1 中途收到、已采纳的两条设计要求（2026-11-30）

1. **shard 必须支持 O(1) 随机读**：不能整片一个压缩流。⇒ 块级独立帧（默认 256 局/帧）+ footer 索引
   `{game_id -> (frame_idx, offset_in_frame)}`。读单局 = seek 一帧 + inflate ~150 KB。
2. **局数可变 + 自描述**：`n_games` 是 varint，头部带 provenance（run_name/iter/config_id/seed0/
   created_at/engine_id/notes）；`ShardWriter` 支持 `roll_every_games=32`（PPO 一个 iter 一片）与
   `roll_at_bytes=8_000_000`（长期收集）两种滚动策略。⇒ §4 按 8/32/256/1000/10000 局/片分档报摊销。

---

## 1. 结论

**推荐"日常随便存"档 = ⑤ 块帧 shard（`frame_games=256`、zlib-9 帧、局数任意）：实测
163.6 B/局（含 header/footer/索引摊销）** ⇒ 10 万局 **16.4 MB**、100 万局 **163.6 MB**。
同样的 278 局，官方 JSON replay 是 **19,637.7 B/局** ⇒ 这一档省 **120×**。

| 档位 | B/局（均值） | 10 万局 | 100 万局 | 说明 |
|---|---|---|---|---|
| ① 官方 JSON replay（现状） | **19,637.7** | 1.96 GB | 19.6 GB | `state_dump_to_replay.py` 结构 |
| ② 位打包，裸 blob | **231.7** | 23.2 MB | 232 MB | 单局字节串本体（无容器） |
| ③ ② + zlib(9) | 235.3 | 23.5 MB | 235 MB | **单局压缩是负收益**（+1.6%） |
| ④ ② + zstd(19) | 242.1 | 24.2 MB | 242 MB | 单局更亏（+4.5%，zstd 帧头 ~13 B） |
| **⑤ 块帧 shard 256 局/帧 + zlib** | **163.6** | **16.4 MB** | **164 MB** | **推荐**：跨局冗余才是压缩的来源 |
| ⑤' 同上但 zstd 帧（278 局实测） | 158.6 | 15.9 MB | 159 MB | 再省 3.6%，但依赖 zstd 后端 |

> ②③④ 是**裸 blob**（`encode_game()` 的输出）；如果写成"单局 `.rpl` 文件"（= 1 局 shard，
> 多 ~32 B 的 header+footer），三档变成 **263.6 / 267.3 / 274.1 B/局**。
> 结论不变：**单局压缩越压越大，压缩只在跨局时成立**。

两个反直觉但重要的实测结论：
1. **单局压缩 = 负收益**（裸 blob 231.7 → +zlib 235.3 → +zstd 242.1；写成单局文件是
   263.6 → 267.3 → 274.1）。位打包后的单局字节流已经接近熵界，压缩器只剩下"加头"的作用。
   **压缩必须跨局做**（同一批对局的 op 分布高度相似）。
2. **块帧让"每局成本"与 shard 局数解耦**：8 局/片 209 B/局 → 32 局 187 B → 256 局 163.6 B →
   1000 局 163.3 B → 10000 局 163.4 B（§4.3）。所以**不必为了压缩率把几万局塞一个文件**：
   256 局/片就已经拿到全部收益，剩下的差异只有 header/footer 的个位数 B/局。
   ⇒ 小 shard（32 局 ≈ PPO 一个 iter）只贵 **+23.6 B/局（+14%）**，灵活性很划算；
   8 局/片贵 +45 B/局（+28%），适合"一次对战一批"但别用它存长期语料。

## 2. 格式规格

实现：`code/test_match/replay_min.py`（writer + reader + CLI，**只用标准库**）。所有多字节整数
都是**小端**；位流按 **LSB-first**（第 1 个 bit 落在第 1 个字节的最低位）打包。

### 2.1 单局 blob（`RPLM`）—— 一局 = 一个自包含字节串

```
偏移  长度      字段
0     4         magic = "RPLM"
4     1         version = 1
5     1         engine_id（1 = cpp_engine：Ant-Game/game/src 官方 C++ 源码的 pybind 包装）
6     varint    seed（ULEB128；实测 seed ≤ 3300 ⇒ 2 B，最大 10 B）
…     varint    n_rounds（回合数，实测 4-380 ⇒ 1-2 B）
…     ⌈bits/8⌉  body（位流，见 2.2）
```

### 2.2 body 位流（逐回合、按列分通道）

```
for r in 0 .. n_rounds-1:
    round_cont   1 bit   # 1 = 本回合 = 上回合+1（正常对局恒为 1）
    if round_cont == 0:
        round    9 bit   # 绝对回合号（0..511），只有历史有断裂时才出现
    (n_ops0, n_ops1)     # 联合前缀码，见下表
    op0[0..n_ops0-1]     # 先 p0 的整条流
    op1[0..n_ops1-1]     # 再 p1 的整条流
```

`(n_ops0, n_ops1)` **联合**前缀码（实测 ~88% 的"侧·回合"是 0 个 op、~11% 是 1 个：
两侧各用一元码是 ~2.2 bit/回合，联合起来只要 ~1.2 bit ⇒ 省 ~36 B/局）：

| (n_ops0,n_ops1) | 码字 | 位数 |
|---|---|---|
| (0,0) | `0` | 1 |
| (1,0) | `10` | 2 |
| (0,1) | `110` | 3 |
| (1,1) | `1110` | 4 |
| 其它（0..63） | `1111` + 6 bit n0 + 6 bit n1 | 16 |

### 2.3 每个 op 的位布局

`type` 是 4 bit，9 个合法值：`11/12/13/21/22/23/24/31/32` → 码 0..8。
**按类型只有需要的字段存在**（token 个数也由类型决定，所以格式里不用存长度）：

| op 类型 | 语义 | 码 | 字段（bit） | 合计 |
|---|---|---|---|---|
| 11 | BUILD_TOWER | 0 | x 5 + y 5 | **14** |
| 12 | UPGRADE_TOWER | 1 | tower_id 8 + 目标类型 4 | **16** |
| 13 | DOWNGRADE_TOWER | 2 | tower_id 8 | **12** |
| 21 | LIGHTNING_STORM | 3 | x 5 + y 5 | **14** |
| 22 | EMP_BLASTER | 4 | x 5 + y 5 | **14** |
| 23 | DEFLECTOR | 5 | x 5 + y 5 | **14** |
| 24 | EMERGENCY_EVASION | 6 | x 5 + y 5 | **14** |
| 31 | UPGRADE_GENERATION_SPEED | 7 | — | **4** |
| 32 | UPGRADE_GENERATED_ANT | 8 | — | **4** |

窄字段的 escape（都留了余量，超了就在写的时候报错，**不会静默截断**）：

| 字段 | 位宽 | escape | 覆盖范围 |
|---|---|---|---|
| `x`,`y` | 5 | 31 ⇒ +8 bit（存 `v-31`） | 0..286（实测 0..18，`MAP_SIZE=19`） |
| `tower_id` | 8 | 255 ⇒ +8 bit（存 `v-255`） | 0..510（实测 ≤48） |
| `n_ops0/n_ops1` | 1-4 | `1111` ⇒ +6+6 bit | 0..63（实测 ≤2） |
| UPGRADE 目标 | 4 | 无（只有 16 个合法值） | `TowerType` ∈ {1,2,3,4,11,12,13,21,22,23,31,32,33,41,42,43} |

> UPGRADE 目标为什么只有 16 个：0 级塔（BASIC=0）只能升成 1/2/3/4；1 级塔（族 t）只能升成
> `10t+{1,2,3}`；2 级塔不能再升（`coin.cpp:isEnough_tower_upgrade` 的 default 分支返回 false）。
> 16 个值正好塞进 4 bit ⇒ 不需要 8 bit 存原始枚举值。

### 2.4 shard（`RPLS`）—— 多局一片，块级独立压缩帧 + footer 索引

```
[header]
  0   4    magic = "RPLS"
  4   1    version = 1
  5   1    frame_codec（0=raw, 1=zlib, 2=zstd；**每帧独立压缩**）
  6   1    engine_id
  7   varint n_games        ← **可变**：8 / 32 / 256 / 10000 都行
  …   varint n_frames       ← = ⌈n_games / frame_games⌉，默认 frame_games=256
  …   4    created_at（unix 秒，0=未知）
  …   varint seed0（第一局的 seed）
  …   varint iter（训练/对战的迭代号，0=无）
  …   str   run_name       （str = varint 长度 + utf-8）
  …   str   config_id
  …   str   notes
[frame 0]  codec( 该帧内所有局 blob 的**裸拼接** )   ← 帧内不写长度前缀，长度在 footer 里
[frame 1]  ...
[footer]
  varint × n_frames  每帧的**绝对文件偏移**（帧 i 的压缩字节数 = offset[i+1]-offset[i]
                     或 footer 起点-offset[last]）
  varint × n_frames  每帧的局数
  varint × n_games   每局 blob 的**未压缩长度**
  varint × n_games   每局 game_id 的增量（第 1 个存绝对值；要求严格递增）
  4                   footer 体长度
  4                   magic = "RPLF"      ← 从文件尾 8 字节往前定位 footer
```

**O(1) 随机读**：`ShardReader` 打开时只读 header + footer（几 KB），在内存里建
`game_id → (frame_idx, offset_in_frame)`；读一局 = `seek` 到那一帧 + inflate 一帧（256 局 ≈
150 KB）+ 按 offset/len 切片。实测见 §4.4。

**为什么每帧独立**（而不是整片一个压缩流）：整片一个流时读第 9000 局要解压前面 9000 局；
每局一帧又会让压缩率掉 10-20%（丢掉跨局冗余，而跨局冗余正是这个格式最大的杠杆——单局 blob
231.7 B，256 局一片摊到 **163.6 B/局**）。256 局/帧是实测的折中点（§4.3）。

### 2.5 局数可变 + 自描述（provenance）

`n_games` 是 varint，所以一个 shard 可以是 8 局（一次对战批）也可以是 10000 局（长期收集）。
`ShardWriter` 两种滚动策略（调用方选其一即可）：

| 策略 | 用法 | 场景 |
|---|---|---|
| `roll_every_games=32` | 每 32 局换一个文件（`s_0001.rpls`, `s_0002.rpls`, …） | PPO 一个 iter 一片 |
| `roll_at_bytes=8_000_000` | 当前文件压缩后 ~8 MB 就换 | 对战/长期收集，限制单文件大小 |

两种策略都不设 ⇒ 单文件写完。**注意**：滚动只影响"文件切分"，帧内压缩不变 ⇒ 小 shard 的代价
只有 header/footer 的固定开销（§4.3 有实测曲线）。

---

## 3. 复现验证

**278/278 局逐位相同（100%），共比对 80,530 个回合，0 处差异。**

方法（`replay_min.py verify-dir`，证据文件 `match_results/replay_min_probe_20261130/verify_all.json`）：

1. 采集：`replay_min_probe.py` 在**真对局**里挂 `parse_ops_text`（拿每回合双方 op 的
   `to_protocol_tokens()`）与 `state_to_text`（每回合结算后拿局面）两个钩子 ⇒
   得到 `ops_history`（与官方 `state_dump.json` 同 schema）+ 逐回合状态指纹。
2. 编码：`ops_history` → `.rpl`（位打包）→ reader 解码 → **断言 `history == ops_history` 逐条相等**
   （含 token 个数：13 是 2 个 token、31/32 是 1 个）。
3. 重放：用**真 C++ 引擎**（`GameStateFacade`，与裁判同一个 `native_game.pyd`）从 `seed` 起，
   逐回合 `apply_operation_list(0)` → `apply_operation_list(1)` → `advance_round()`，
   在**与采集完全同一拍**（`advance_round` 之后）取状态指纹。
4. 比对：每回合比 **hp / coins / 塔数 / 蚁数 / terminal / winner / 全状态 sha1**，
   终局再比回合数与终局 hp。任何一处不等就记"第几回合、哪个字段、orig vs replay"并判失败
   （`first_diffs` 至今为空）。

| 语料 | 局数 | 回合数（均值/最大） | op 数（均值/最大） | 逐位相同 |
|---|---|---|---|---|
| 脚本 AI 自对弈（4 批 seed 段、多个 AI 版本） | 270 | 289.7 / 380 | 75.6 / 101 | **270/270** |
| 亚军 `rule_v4`(python) 自对弈 | 4 | 336.8 / 375 | 87.8 / 101 | **4/4** |
| 专项覆盖局（`FOCUS=base/emp`，专打 31/22） | 4 | 295.0 / 380 | 13.5 / 24 | **4/4** |
| **合计** | **278** | **289.7 / 380** | **75.6 / 101** | **278/278 = 100%** |

> 全状态 sha1 覆盖：双方金币、双方基地(hp/生成等级/蚁等级)、**每座塔**(id/位置/类型/hp)、
> **每只蚂蚁**(id/位置/hp/等级/年龄/状态/行为/种类)、4 种超武冷却、超武使用次数、
> 存活效果、击杀/老死计数。比任务要求的"hp/coins/塔数"严格得多。

> 语料覆盖到的 op 类型（条数）：BUILD 8023、UPGRADE 5768、DOWNGRADE 4678、DEFLECTOR 1352、
> LIGHTNING 773、EVASION 386、BASE_GEN 17、EMP 15。`BASE_ANT(32)` 在语料里没自然出现
> （基地生成等级还没升满就结束了），但它的编码路径与 `31` 逐位相同（都是 4 bit 类型码、无负载），
> 并在 `replay_min.py selftest` 里做了往返校验。

## 4. 体积实测

命令（一条出全部数字）：
```bash
python code/test_match/replay_min.py bench \
    --dumps match_results/replay_min_probe_20261130/all/dumps \
    --out match_results/replay_min_probe_20261130/bench_all.json
```
语料：**278 局**（`all/dumps`；汇总自 `scripted/ real_ai/ corpus/ corpus_b/ focus_base/ focus_emp/`）。
合计 **80,530 回合 / 21,012 个 op**，回合数 289.7（均值）/ 380（最大），op 数 75.6（均值）/ 101（最大）。

### 4.1 四档 + 块帧档（每局，字节）

**裸 blob**（`encode_game()` 的输出，不含任何容器）：

| 档 | 均值 | 中位数 | 最大 | 最小 | 相对官方 |
|---|---|---|---|---|---|
| ② 位打包裸 blob | **231.7** | 237.0 | 297 | 68 | **84.8×** 小 |
| ③ ② + zlib(9) | 235.3 | 240.5 | 303 | 31 | 83.5× 小 |
| ④ ② + zstd(19) | 242.1 | 247.0 | 310 | 40 | 81.1× 小 |

**写成单局 `.rpl` 文件**（= 1 局 shard：header + 帧 + footer）：

| 档 | 均值 | 中位数 | 最大 | 最小 |
|---|---|---|---|---|
| ① 官方 JSON replay | 19,637.7 | 19,706.5 | 24,518 | 11,572 |
| ②' `.rpl` raw | 263.6 | 269.0 | 328 | 99 |
| ③' `.rpl` zlib(9) | 267.3 | 272.5 | 335 | 62 |
| ④' `.rpl` zstd(19) | 274.1 | 279.0 | 341 | 71 |
| ⑤ **块帧 shard（256/帧, zlib）** | **163.6** | — | — | — |

> 单局文件比裸 blob 多 ~32 B（header ~20 + footer ~13），所以"存一局一个文件"这一档
> 天然比 shard 贵；⑤ 的 163.6 B 是"每局摊销"（`shard 总字节 / n_games`，含 header/footer/索引）。

### 4.2 zstd 与 zlib 的分档对比（278 局直接压成 shard）

| shard 帧压缩 | 文件字节 | B/局 | 相对 zlib |
|---|---|---|---|
| raw（不压） | 65,289 | 234.9 | +43% |
| zlib(9) | 45,740 | 164.5 | 1× |
| zstd(19) | 44,102 | 158.6 | **−3.6%** |

⇒ **单局用 zlib/zstd 都是亏的（§1），只有"跨局 + 帧压缩"才有效**；在 shard 级别 zstd 比 zlib
省 3.6%，但本机没有 zstd 的 Python 模块（只有 `zstd.exe`），默认仍用 zlib。

### 4.3 局数可变：每局成本 vs shard 局数（块帧 256/帧，zlib）

| shard 局数 | 总字节 | **B/局（含摊销）** | header B | footer B | 帧数 | footer 摊到每局 |
|---|---|---|---|---|---|---|
| 8 | 1,672 | **209.0** | 26 | 34 | 1 | 4.25 |
| 32 | 5,989 | **187.2** | 27 | 106 | 1 | 3.31 |
| 256 | 41,885 | **163.6** | 29 | 774 | 1 | 3.02 |
| 1,000 | 163,290 | **163.3** | 30 | 3,000 | 4 | 3.00 |
| 10,000 | 1,634,500 | **163.4** | 31 | 29,955 | 40 | 3.00 |

读法：
- **256 局/帧之后完全平台化**（163.3~163.6，差 0.2%）⇒ 帧内压缩已经把跨局冗余吃干净，
  再增大 shard 只是"多叠几个同样的帧"。
- **小 shard 的代价全是固定开销**：8 局/片贵 +45.4 B/局（+27.8%），32 局/片贵 +23.6 B/局（+14.4%）。
  其中 header 只占 26-31 B（整片摊！），真正贵的是"8 局填不满一帧 ⇒ 帧内压缩率差"。
- ⇒ **建议阈值**：`roll_every_games` 取 **32 局以上**（PPO 一个 iter 32 局完全可接受，+14%）；
  长期语料用 **256~1000 局/片**（+0%）；**不要** 8 局一片存长期语料（+28%）。
- 表里的 header 是 **provenance 全空**时的 26-31 B。带 `run_name/config_id/notes` 会长几十 B
  （实测 278 局那个 shard 带 run_name+notes 是 48 B），但它是**整片一次**的 ⇒ 1000 局摊 0.05 B/局。

### 4.4 随机读一局的实测耗时（O(1)）

20 个随机 `game_id`，同一个进程内已打开 shard（footer 已解析）。计时 = `seek 帧 + inflate 一帧
+ 按 offset/len 切片 + 解出 ops`：

| shard 局数 | 帧未压缩大小 | 帧压缩大小 | 随机读中位数 | p95 |
|---|---|---|---|---|
| 256 | ~59 KB | 41 KB | **0.001 ms** | 0.001 ms |
| 1,000 | ~59 KB/帧 | 40 KB/帧 | **0.231 ms** | 0.288 ms |
| 10,000 | ~59 KB/帧 | 40 KB/帧 | **0.291 ms** | 0.307 ms |

（256 局那片只有 1 帧 ⇒ 早已在内存缓存里，所以是"切片时间"；1,000/10,000 是"真的要 inflate 一帧"
的冷读时间。）⇒ **读一局 ≈ 0.2-0.3 ms**，与 shard 里有多少局**无关**（只与帧大小有关）。
这就是"不整片一个压缩流"的全部意义：整片一个流时读第 10,000 局要解压前面 39 帧（~2.3 MB）。

### 4.5 op 数与每个 op 的 bit 成本

op 数分布（278 局）：**均值 75.6 / 中位 79 / 最大 101 / 最小 4**；回合数 289.7 / 380。

一个 blob 的 bit 预算（均值）：

| 组成 | bit | 占比 |
|---|---|---|
| op 本体（type + 字段） | 1,065.4 | 57.5% |
| 回合框架（1 bit cont + 联合 n_ops 码） | 708.2 | 38.2% |
| 头部（magic/ver/engine/seed/n_rounds） | 79.9 | 4.3% |
| **合计** | **1,853.5 bit = 231.7 B** | 100% |

回合框架摊到每回合 = **2.44 bit**（1 bit "连续" + ~1.44 bit 的 `(n_ops0,n_ops1)` 联合码）。

每个 op 实际占的 bit（含 4 bit 类型码）：

| op | bit | 说明 |
|---|---|---|
| BUILD (11) | **14** | 4 + x5 + y5 |
| LIGHTNING / EMP / DEFLECTOR / EVASION (21-24) | **14** | 4 + x5 + y5 |
| UPGRADE (12) | **16** | 4 + id8 + 目标4 |
| DOWNGRADE (13) | **12** | 4 + id8 |
| BASE_GEN / BASE_ANT (31/32) | **4** | 只有类型码 |
| **加权平均** | **14.02** | 实测 21,012 个 op |

### 4.6 投影（"n 字节/局 ⇒ 10 万局 / 100 万局"）

| 档 | B/局 | 10 万局 | 100 万局 | 1000 万局 |
|---|---|---|---|---|
| ① 官方 JSON | 19,637.7 | 1.96 GB | 19.6 GB | 196 GB |
| ② 裸 blob | 231.7 | 23.2 MB | 232 MB | 2.3 GB |
| ③ 裸 blob + zlib | 235.3 | 23.5 MB | 235 MB | 2.4 GB |
| ④ 裸 blob + zstd | 242.1 | 24.2 MB | 242 MB | 2.4 GB |
| ⑤ 8 局/片 | 209.0 | 20.9 MB | 209 MB | 2.1 GB |
| ⑤ 32 局/片 | 187.2 | 18.7 MB | 187 MB | 1.9 GB |
| **⑤ 256 局/片（推荐）** | **163.6** | **16.4 MB** | **164 MB** | **1.6 GB** |
| ⑤' zstd 帧（158.6 B/局） | 158.6 | 15.9 MB | 159 MB | 1.6 GB |

## 5. 局限

### 5.1 引擎版本**必须**跟着文件走（旧回放会失效）
回放 = `seed` + 双方 op 序列，**没有存任何局面**。所以正确性完全依赖"同一份引擎 + 同一套规则"：
- 文件头有 1 B `engine_id`（现在只有 `1 = cpp_engine: pybind over Ant-Game/game/src 官方 C++ 源码`）。
- 引擎（`Ant-Game/game/src`）或规则常量（`MAP_SIZE` / 价格 / 塔属性 / RNG 抽样策略）任何改动 ⇒
  **旧 `.rpl` 可能重放出不同的局**。改动时**必须**加新的 `engine_id` / 升 `VER`，不要复用旧号。
- 同理 `cold_handle_rule_illegal`（非法操作是"静默跳过"还是"判负"）也会改变语义。本格式**不存**
  这个标志：它假定**所有 op 都合法**（本任务的语料 `illegal_total=0`，实测 100%）。
  一局如果**因非法操作被判负**，最后那半个回合（记了 op 但没应用）无法用本格式复现。

### 5.2 没存的东西（刻意的）
| 没存 | 为什么不需要 |
|---|---|
| AI 版本 / checkpoint / 搜索参数 | 回放只要 op 序列；ops 已经是"AI 想过什么"的完整结果 |
| 每回合局面（塔/蚁/金币/hp） | 能从 `seed+ops` 重算出来；存了会大 2-3 个数量级（每回合局面几百 B × 300 回合） |
| 胜负 / 终局判定 | 引擎终局时自己会给（`terminal` / `winner`）；重放到最后自然得到 |
| 随机数状态快照 | `rng_state` 是 `seed` 的确定性函数 |
| 观战/注释/时间戳 | 与复现无关 |

### 5.3 编码的硬上限（超了会**报错**，不会静默截断）
| 上限 | 值 | 依据 |
|---|---|---|
| `tower_id` | ≤510（8 bit + escape） | 实测 ≤48；一局最多同时 10 座塔 + 重建 |
| 每侧每回合 op 数 | ≤63 | 实测 ≤2 |
| `x`,`y` | ≤286 | 实测 ≤18（`MAP_SIZE=19`） |
| 非连续回合号 | 9 bit（≤511）⇒ 回合数本身是 varint，不受 `MAX_ROUND=512` 限制 | 正常对局回合号恒连续（1 bit/回合） |

### 5.4 读取的代价（不是"随机读零成本"）
- 随机读一局 = 读 footer（每局 ~3 B，1 万局 30 KB）+ **inflate 一整帧**（默认 256 局 ≈ 59 KB）。
  实测中位数 **0.23-0.29 ms**（§4.4）。想更快可以把 `frame_games` 调小（代价是压缩率，§4.3 有曲线）。
- **帧不能单独解压**：帧内是 blob 的裸拼接，长度在 footer 里 ⇒ 必须能读 footer（
  即"文件尾部完好"）。这是 `+3 B/局` 索引换来的（相对"帧内每条前面写 varint 长度"）。

### 5.5 压缩后端
- zlib 是标准库，永远可用。
- **zstd 没有装 Python 模块**（本机 `zstandard`/`pyzstd`/`zstd` 都没有），所以本仓默认走
  `zstd.exe` 命令行（`D:/anaconda3/Library/bin/zstd.exe`）。没有模块也没有 CLI 的机器上，
  `codec_id("zstd")` 会直接报"这一档跳过"，不会静默降级。
- **单局**用 zstd 比 zlib 更亏（+4.5% vs +1.6%，§4.1）；但**帧级别** zstd 比 zlib 小 **3.6%**
  （278 局：44,102 vs 45,740 B，§4.2）。默认 zlib 的理由只是"零依赖 + 已经够小"。

### 5.6 语料的局限
- 主体语料是 `replay_min_ai.py`（毫秒级规则 AI）自对弈：它是**真对局**（真引擎、真协议、真
  `ops_history`），但**棋力没有意义**，op 分布（~75 op/局、~270 回合）比"冠军 vs 亚军"窄。
- 附加了 4 局**亚军 rule_v4（python 移植）**自对弈（~88 op/局、~337 回合）作对照，以及 4 局
  "专门打冷门 op"的对局（`REPLAY_MIN_AI_FOCUS=base|emp`，保证 22/31 进 verification 集）。
  ⇒ 两者的每局字节数差 ~15%，说明**B/局 与 op 数近似线性**（§4.5 的 `bit/op` 才是硬指标）。

## 6. 用法

### 6.1 一行命令

```bash
# 写：官方 state_dump.json -> 单局 .rpl（zlib 压缩，最小的"日常存档"单位）
python code/test_match/replay_min.py encode --dump state_dump.json --out a.rpl

# 读：.rpl -> ops_history json（逐条等于原始 dump）
python code/test_match/replay_min.py decode --in a.rpl --out ops.json

# 校验：编码 → 解码 → 真引擎重放 → 逐回合 hp/coins/塔数/全状态 sha1 比对
python code/test_match/replay_min.py verify --dump state_dump.json --trace trace.json

# 一片多局（PPO 一个 iter / 一批对战）：局数任意
python code/test_match/replay_min.py shard --dumps dumps/ --out s.rpls --frame-games 256

# 随机读一局（O(1)；game_id 从 1 起，见 cmd_shard）
python code/test_match/replay_min.py shard-get --in s.rpls --game-id 107 --out ops.json

# 体积/随机读实测（§4 的全部数字都是这条命令出来的）
python code/test_match/replay_min.py bench --dumps dumps/ --out report.json
```

### 6.2 采集语料（造"真对局"）

```bash
# 毫秒级规则 AI 自对弈（一局 ~8-12 s；真 C++ 引擎裁判）。本次语料就是这两条：
python code/test_match/replay_min_probe.py --seeds 3001-3150 \
    --out-dir match_results/replay_min_probe_20261130/corpus
python code/test_match/replay_min_probe.py --seeds 3151-3300 \
    --out-dir match_results/replay_min_probe_20261130/corpus_b

# 换成真 AI（亚军 rule_v4 的 python 移植）：一局 ~2 min
python code/test_match/replay_min_probe.py --seeds 7-10 \
    --ai0=code/test_match/rv4_pkg/main.py --ai1=code/test_match/rv4_pkg/main.py \
    --out-dir match_results/replay_min_probe_20261130/real_ai

# 冷门 op 覆盖（22/31）：环境变量切人格
REPLAY_MIN_AI_FOCUS=base python code/test_match/replay_min_probe.py --seeds 4001-4002 --out-dir .../focus_base
REPLAY_MIN_AI_FOCUS=emp  python code/test_match/replay_min_probe.py --seeds 4101-4102 --out-dir .../focus_emp
```

> 说明：`match_via_sdk.py --dump-round=0` 在本仓**用不了**（`copy.deepcopy(GameStateFacade)`
> 会因为 `native_game.NativeGame` 不可 pickle 而 TypeError）。`replay_min_probe.py` 改成在驱动
> 进程内挂 `parse_ops_text` / `state_to_text` 两个钩子，产出的 dump 与官方 `state_dump.json`
> **同 schema**，既有工具（如 `state_dump_to_replay.py`）照常能读。

### 6.3 Python API

```python
import sys; sys.path.insert(0, "code/test_match")
import replay_min as R

blob = R.encode_game(seed=1007, history=[[[11,7,9], None, [[12,3,1]]], ...])  # 单局
d = R.decode_game(blob)                      # d["history"] == 原 history（逐条相等）
R.replay_verify(d["seed"], d["rounds"], trace)          # → {"ok": True, ...}

with R.ShardWriter("s.rpls", frame_games=256, provenance={"run_name": "ppo iter 12",
                                                          "iter": 12}) as w:
    for gid, hist in games:
        w.add_game(gid, R.encode_game(seed, hist))
with R.ShardReader("s.rpls") as r:
    d = r.get_game(game_id=1007)             # 只 inflate 一帧
```

### 6.4 PPO 对局

在 `my_ai.az_intent.ppo_v3_train` 或 `my_ai.az_intent.ppo_position_train` 的启动命令中加入
`--save-replays`。每轮采集完成后会在训练输出目录的 `replays/iterNNNN.rpls` 写入一份 shard。
编号取训练日志里的 `iter`，例如 `iter=23` 对应 `iter0023.rpls`。该选项默认关闭。
动作类训练从 `iter0000.rpls` 开始，独立位置网训练从 `iter0001.rpls` 开始。回放含实际对局的
引擎种子和双方动作，搜索中的模拟分支不落盘。

使用 `ShardReader.ids` 查看文件里的局号，再用 `get_game(game_id=...)` 或 `shard-get` 读取。
可以把读出的 `seed` 和 `rounds` 交给 `replay_rounds(..., cold_illegal=True)` 重放。
若训练设置了最大回合数，回放停在采集到的最后一轮，可能尚未到达引擎终局。
如果某局超出 §5.3 的 v1 编码上限，保存会报出该局的种子和局号。

```powershell
python code/test_match/replay_min.py shard-get --in training_history/my_run/replays/iter0000.rpls --game-id 0 --out ops.json
```

实现与验证见 [PPO 对局回放采集接入计划](plan_ppo_replay_20261203.md)。
