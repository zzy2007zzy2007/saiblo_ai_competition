# 进度文件 / status 的**胜负统计链路**审计（2026-11-20）

- 范围：`training_history/progress/<TAG>/status.txt`、`az_progress_seed<token>_<TAG>.txt`、
  `match_results/ladder_logs/<TAG>/<token>.log` 的 `RESULT` 行，以及三套读它们的统计器
  （`_tmp_ladder.py` / `code/test_match/analyze_paired.py` / `code/test_match/_m20_summarize.py` /
  `_tmp_m30_analyze.py`）。
- 方法：**静态审计 + 离线重算**（审计时机器上有 25 个 python、M31 有 7 局在飞 ⇒ 不跑对局）。
  金标准用**已知答案**的批次：`--rng-mode actor` + A=B 同 ckpt 的 32 局
  （`match_results/m31_rng_actor2.json`，正确答案 AI0 **16 胜 16 负 / 0 双杀**）。
- 审计工具（新增，只读）：`_tmp_audit_stats.py`
  （`--tag/--status/--golden`，四种口径并排重算 + 合成金标准批次）。

---

## §1 status.txt 每个字段的口径（定义 + 代码行）

写入者：`_tmp_ladder.update_status()`（本次从 `run_one` 内联代码抽出，`_tmp_ladder.py:691`）
→ `code/test_match/progress.py:191 write_status()`。

`_tmp_ladder.py:207` 原样：
```python
head = f"tag={tag}  total={total}  done={done}  W={wins} L={losses}  无效={invalid}"
```

| 字段 | 口径 | 代码 |
|---|---|---|
| `total` | 本批 **token 个数**（= 命令行给的 token 数，不是 seed 数） | `_tmp_ladder.py:746`（`total=len(tokens)`） |
| `W` / `L` | **AI0 视角**：AI0 赢 / AI0 输。AI0 的**座位**只由 token 的 `r` 后缀定（`7`⇒AI0 坐 P0、`7r`⇒AI0 坐 P1）；胜负只由 `RESULT` 的 `winner_side` 定 ⇒ **与 label 无关** | `_tmp_ladder.py:653 _ai0_won`、`:736-744` |
| `无效` | **已结束但判词不可用**：`verdict != engine`，或 `winner=INVALID`，或侧别判不出（`_ai0_won` 返回 None）。**不含还在飞的局** | `_tmp_ladder.py:730-736` |
| `在跑` | 日志已在写、但**还没有 RESULT 行**的 token 数（本次新增；为 0 时不打印） | `_tmp_ladder.py:721-727`、`progress.py:207-209` |
| `未开始` | 连日志都没有的 token 数（本次新增；同上） | `_tmp_ladder.py:725` |
| `done` | **已结束**局数 = `W + L + 无效`；恒有 `done + 在跑 + 未开始 = total` | `_tmp_ladder.py:746` |
| `now` / `elapsed` | `now` = 写文件的钟点；`elapsed = (now - started)/60`，`started` = **驱动进程启动时刻**（`_T0`，不是第一局开始跑的时刻） | `progress.py:210-213`、`_tmp_ladder.py:748` |
| `eta` | `elapsed / done * (total - done)`（线性外推；`done=0` 时不打印） | `progress.py:215` |
| `inflight: N 局（回合 …）` | 在跑局的**当前回合数**，降序最多列 10 个；`N` = 列表长度（= `在跑` 那一批里有进度文件的） | `_tmp_ladder.py:676 _inflight_round`、`progress.py:217-219` |
| `最近完成: …` | 最近 **6** 条已完成（含无效）读数，按**日志 mtime 降序**；`胜/负` = AI0 视角 | `_tmp_ladder.py:741-745`、`progress.py:220-221` |
| `hp=(a, b)`（在 `最近完成` 行里） | **`(P0 的基地血, P1 的基地血)`**，来自 RESULT 的 `base_hp=a,b` ⇒ **不是"我方,敌方"** | `match_via_sdk.py:1096-1101`、`_tmp_ladder.py:743` |
| `az_progress_*.txt` 的 `terminal winner=N hp=[a,b] rounds=R` | `winner` = **座位下标 0/1**（`0`=P0 胜、`1`=P1 胜），不是"1=我方"；`hp=[P0 血, P1 血]`（`[int(b.hp) for b in state.bases]`，`bases[0]` 是 P0 的基地） | `progress.py:167-180`、`match_via_sdk.py:868`、`:901` |

**hp 顺序的三处证据**（同一局应互相印证）：
```
seed9 : RESULT ... winner_side=p0 ... base_hp=12,0   ⇔  terminal winner=0 hp=[12, 0]
seed9r: RESULT ... winner_side=p1 ... base_hp=0,30    ⇔  terminal winner=1 hp=[0, 30]
```
（`base_hp` 与 `terminal hp` 是同一个 `[b.hp for b in state.bases]`；`terminal winner` 是
`state.winner` = `0/1` 座位下标，`RESULT ... engine_winner=0/1` 就是它 ⇒ 两者同源。）

**有效性门槛**：`VALID_VERDICT = "engine"`（`_tmp_ladder.py:64`）——只有
`timeout / aborted / illegal_strict / hp_tiebreak / 无 RESULT / 无日志` 之外的 `engine` 算有效。
注意 `analyze_paired.py` 的 §4 门槛更严（额外要求 `illegal=0`、`rounds>0`、`terminal=True`），
`_m20_summarize.py:170` 更松（把 `hp_tiebreak` 也算有效）——**三处门槛不同**，见 §3 备注。

---

## §2 已知 bug 清单（是否已修 / 修得对不对）

| # | 位置 | bug | 状态 |
|---|---|---|---|
| A | `_tmp_ladder.py` status W/L | `_ours_p0 = "az_bridge_ai" in p0_label` ⇒ 自对弈批次恒真 ⇒ `W/L` = "P0 是否赢" | **已修**（a1c5e4e） |
| B | `_tmp_ladder.py` status `无效` | 旧定义 = "日志存在但没有可用 `winner_side`" ⇒ **把还在飞的局当成无效** | **未修 → 本次修** |
| C | `_tmp_ladder.py` status `inflight` | 扫**所有** `az_progress_seed*.txt`（新+旧目录、不区分 token、含已终局文件）⇒ 长期虚高 | **未修 → 本次修** |
| D | `_tmp_ladder.py` 配对表（`same_label` 分支） | 只做"读数逐字段相同"检查：**A=B 时根本不给 AI0 得分**；且对 `--rng-mode actor` 的真镜像会误报"读数不同!" | **未修 → 本次修** |
| E | `_tmp_ladder.py` 胜负汇总 | `Counter(winner 标签)` 在同标签批次把胜和负装进同一个桶（`{ppo: 32}` 可能是 32 胜，也可能是 8 胜 8 负） | **未修 → 本次修（仅同标签批次追加 AI0 行）** |
| F | `_tmp_m30_analyze.py:44-49` | `tok = RESULT 的 group(1)` = **seed 数字**，`r` 后缀丢失 ⇒ 入口就丢了 AI0 座位；胜负按 `winner.endswith("ppo")`（label 启发式） | **未修 → 本次修** |
| G | `_tmp_m30_analyze.py:97` | `Δhp = hp[0]-hp[1]`（= P0−P1）却标成 **Δhp(A−B)** ⇒ 镜像批次里均值**恒≈0**（M30 16D 实测 −0.06，真值 **+8.69**） | **未修 → 本次修** |
| H | `analyze_paired.py:234` | `--us-label` 默认写死 `"az_bridge_ai"` + `assert us_label == args.us_label` ⇒ 新薄壳标签（`az_bridge_ai_ucbv2` 等）**直接 AssertionError 崩掉** | **未修 → 本次修（默认 None=自动取）** |
| I | `analyze_paired.py:165-168` | 把"**没有 RESULT 行**（还在跑）"与"RESULT 判词无效"混成同一个 `winner 缺失/INVALID` | **未修 → 本次修（措辞分开）** |
| J | `_tmp_ladder.py` / `analyze_paired.py` 的 `--retry-invalid` | 重跑前把旧日志搬到 `_attempts/<tok>.attempt<k>.log`，**没有任何统计器读 `_attempts/`** ⇒ 若重跑失败（新日志没有 RESULT），上一次那个**有效的 RESULT 在读数里消失** | **未修（只记录，见下）** |

### B 的证据（本审计最硬的一条）
`status.txt` 里 M31 的历史快照（`training_history/progress/M31_UCB_VS_FLAT_20261120_185039/status.txt`）：
```
tag=M31_UCB_VS_FLAT  total=16  done=9  W=1 L=8  无效=7
now=20:06:07  elapsed=75.5m  eta=58.7m
inflight: 7 局（回合 337, 277, 273, 234, 225, 199, 189）
```
`无效=7` 与 `inflight: 7 局` **完全相等**，而那 7 个 token（`11r 12 12r 13 13r 14 14r` + 一个刚起跑的）
**全部在正常跑**（进程表里 7 个 `match_via_sdk.py` 活着）。⇒ `无效` 真实含义是
「**日志存在但还没有可用 `winner_side` 的 token 数**」，即 **在飞 + 真·坏**。
所以用户看到的 `done=2 无效=7` 拆开是：**2 局完成 + 7 局在跑 + 7 局还没起跑 = 16**，
`2+7=9 > 8` 并不矛盾（8 是**并发上限**，不是"曾经起跑过的局数"）。

### A 修得对不对？——**只对一半**
a1c5e4e 的修法（`ai0_label = p1_label if token.endswith("r") else p0_label`，
再比 `winner` 标签）修好了 "两臂标签不同" 的自对弈（M30/M31），但**两臂同标签**时
（`--ai0=X --ai1=X` 的自镜像批次，`_tmp_ladder.py` 头注释第 6-8 行就是这种用法）：
`winner_side` 指向的那一侧的标签 **永远等于** AI0 的标签（两侧同名）⇒ `_won` **恒真** ⇒
`W = done, L = 0`。金标准批次实测：**32 胜 0 负**（真值 16-16）。见 §3。

### J 的正确做法（未实施，留给后续）
读数时若 `<token>.log` **没有 RESULT 行**，则回退到 `_attempts/<token>.attempt<k>.log`
（取 k 最大的、且含 `verdict=engine` 的那一个），并在读数里标 `(来自 attempt<k>)`。
`_judge_token` **不能**这么回退（它决定"是否重跑"，回退会阻止合法重试）——只用于统计展示。

---

## §3 交叉验证（金标准 + M30 + M31）

### 3.1 金标准：`--rng-mode actor` + A=B 同 ckpt，32 局 = 16 seeds×2

来源 `match_results/m31_rng_actor2.json`（`a_wins=16 b_wins=16 pair.splits=16 a_sweeps=0 b_sweeps=0
dhp_mean=0.0`）。用 `_tmp_audit_stats.py --golden` 把这 32 局**合成**成 ladder 日志
（两臂同标签 `az_bridge_ai_ppo`，`winner_side`/`base_hp` 按座位摆放）写进
`match_results/ladder_logs/AUDIT_AB_ACTOR32/`，再喂给真实统计器：

| 统计器 / 口径 | AI0 胜-负 | 与金标准（16-16） |
|---|---|---|
| `_tmp_ladder` status，**旧启发式**（A 之前） | **6-26** | ✗（= "P0 是否赢"） |
| `_tmp_ladder` status，**a1c5e4e 的修法**（比标签） | **32-0** | ✗（同标签恒胜） |
| `_tmp_ladder` status，**本次修法**（座位口径） | **16-16** | ✓ |
| `_tmp_ladder` 配对表（`same_label` 分支，修后） | **16/32，均值 1.000 方差 0.0000** | ✓ |
| `_tmp_ladder` 胜负汇总（修后追加的 AI0 行） | **16 胜 16 负** | ✓ |
| `analyze_paired.py`（`--us-label` 自动） | p̂=**0.5000**，`2-0:0 / 1-1:16 / 0-2:0` | ✓ |
| `_m20_summarize.py` | **16W-16L**，Δhp(我−敌) **+0.00 ± 1.30** | ✓ |
| 每 seed 精确镜像 | 16/16 对"按座位读数逐字段相同" | ✓ |

> 这个批次的**正确读法**必须是"A=B ⇒ 只看座位口径"：`winner` 标签 32 局全是同一个字符串，
> 任何"比标签"的写法都只能给出 32-0 或 0-32。
> 修前 `_tmp_ladder` 的 `same_label` 分支**根本不给 AI0 得分**（只说"配对分不可用"）⇒
> 这个金标准批次从 ladder 里**读不出 16-16**（这也是为什么它会一直没被发现）。

### 3.2 M30（`ppo` vs `quiet`，16 局，tag `M30_PPO_VS_QUIET16D`）

| 统计器 / 口径 | 读数 |
|---|---|
| 金标准（`docs/az_pin_stage1_ppo_20261120.md:126/133`） | **15-1（93.8%）/ Δhp +8.69 ± 1.62 / 配对 7-0-1** |
| status，旧启发式 | 9-7 ✗（= P0 胜） |
| status，a1c5e4e | 15-1 ✓ |
| status，本次 | 15-1 ✓（`在跑=0 未开始=0 无效=0`） |
| 配对表（`_tmp_ladder --reanalyze`） | 8 对，均值 0.9375 ✓ |
| `analyze_paired.py` | p̂=**0.9375**，`2-0:7 / 1-1:1 / 0-2:0` ✓ |
| `_m20_summarize.py` | 15W-1L，Δhp(我−敌) **+8.69 ± 1.62**，座位 P0 8/8、P1 7/8 ✓ |
| `_tmp_m30_analyze.py`（修前） | 15/16 ✓ 但 **Δhp 报 −0.06**（标的却是 Δhp(A−B)）✗ |
| `_tmp_m30_analyze.py`（修后） | 15/16，Δhp(AI0−对手) **+8.69 ± 1.62** ✓ |

### 3.3 M31（`ucbv2` = AI0 vs `flat` = AI1，16 局在飞）

三个时间点的快照（同一批，随着对局结束数字在长）：

| 统计器 / 口径 | 8 局（7..10r，用户问的那批）| 9 局（19:46 现场）| 12 局（20:27，审计时） |
|---|---|---|---|
| status，旧启发式（= P0 胜） | **1-7** ✗ | **1-8** ✗ | 1-11 ✗ |
| status，a1c5e4e | 4-4 ✓ | 5-4 ✓ | 7-5 ✓ |
| status，本次（座位口径） | **4-4** ✓ | **5-4** ✓ | **7-5** ✓ |
| `analyze_paired.py` | — | 5 完整对 `2-0:1 / 1-1:4` → 6-4 ✓ | 6 完整对 `2-0:1 / 1-1:5` → **7-5** ✓ |
| 座位 0 胜率 | 1/8 = 12.5% | 1/9 = 11.1% | 1/12 = **8.3%** |
| Δhp(AI0−对手) | — | +0.56 | **+1.75** |

（20:33 又跑完几局：15/16 已终局 ⇒ **AI0(ucbv2) 9 胜 6 负**、座位 0 胜 4/15 = 26.7%、
Δhp(AI0−对手) = +2.13；最后一局 `14r` 还在打。**以 `14r` 结束后重跑上面 §4 的命令为准**。）

> **用户问题的答案**：
> - `9`：`p0=ucbv2 p1=flat winner=ucbv2 winner_side=p0` ⇒ AI0(ucbv2) 坐 P0 赢 ⇒ **AI0 胜**；
> - `9r`：`p0=flat p1=ucbv2 winner=ucbv2 winner_side=p1` ⇒ AI0(ucbv2) 坐 **P1** 赢 ⇒ **AI0 胜**。
> - ⇒ **seed 9 是 AI0 的 2:0**，不是 1:1。
> - 困惑的根源：**"胜者坐在哪一侧"每局都会变**（这里 9 是 p0 胜、9r 是 p1 胜），
>   而**赢的人一直是同一个 AI**。"AI0 赢 ⇔ 赢的那一方的 label == AI0 的 label"，与座位无关；
>   等价的可复算写法是 **`winner_side == (token 以 r 结尾 ? "p1" : "p0")`**。
> - 顺带：`9` 是这批 8 局里**唯一** P0 赢的局（座位 0 只赢 8.3%–12.5%），所以"两个都该是 P1 赢"
>   的直觉其实是在说"两个都该是**坐在 P1 的那个**赢"——而 `9` 里坐 P1 的是 flat。

### 3.4 三处统计的**结构性差异**（不是数值错，别混用）

| | 有效性门槛 | 归属判据 | hp 口径 | 无效/在跑 |
|---|---|---|---|---|
| `_tmp_ladder` status | `verdict=engine` | 座位（修后） | `(P0,P1)` | 拆成 `无效/在跑/未开始` |
| `_tmp_ladder` 配对表/汇总 | 只跳 `winner 缺失/INVALID`（**不看 verdict**） | 座位（修后） | `(P0,P1)` | 只跳 `INVALID` |
| `analyze_paired.py` | `engine` + `illegal=0` + `rounds>0` + `terminal=True` | 座位（一直是对的） | 座位相对 | `invalid` 里含"没有 RESULT（在跑）" |
| `_m20_summarize.py` | `engine` **或** `hp_tiebreak` | 座位（一直是对的） | `hp[side]` 座位相对 | 同左 |

⚠️ 所以"三处给出不同局数"最常见的原因是**门槛不同**（例如 M31 在飞时：
`_m20`/status 不把在跑的算无效，`analyze_paired` 算 6 局无效），**不是**归属错。

---

## §4 推荐的**唯一可信读数**口径

**纪律：只认 `RESULT` 行的 `winner_side` + token 的 `r` 后缀；永远不看 label、不看 hp 顺序。**

```bash
P=D:/anaconda3/envs/pytorch-gpu/python.exe
# ① 最省事：三处一致的独立脚本（本审计新增，只读）
$P _tmp_audit_stats.py --tag M31_UCB_VS_FLAT --tokens "7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r"
# ② 配对/双杀（us-label 现在可省略）
$P code/test_match/analyze_paired.py --tag M31_UCB_VS_FLAT --seeds 7-14
# ③ 含 Δhp(我−敌) / 逐局座位
$P code/test_match/_m20_summarize.py --tag M31_UCB_VS_FLAT \
    --logdir match_results/ladder_logs/M31_UCB_VS_FLAT \
    --seeds "7 7r 8 8r 9 9r 10 10r 11 11r 12 12r 13 13r 14 14r"
# ④ 整批 status（跑完后再看；在飞时看 `在跑` 而不是 `无效`）
$P _tmp_audit_stats.py --status --tag M31_UCB_VS_FLAT --tokens "..."
```

**从 RESULT 行独立重算（< 20 行，可直接抄进任何脚本）**：

```python
import re, sys
from pathlib import Path
RES = re.compile(r"RESULT seed=\d+ p0=(\S+) p1=(\S+) winner=(\S+) (?:winner_side=(\S+) )?"
                 r"verdict=(\S+) engine_winner=\S+ rounds=\S+ terminal=\S+ base_hp=(\d+),(\d+)")
def ai0_won(log, tok):
    last = None
    for ln in log.read_text("utf-8", errors="replace").splitlines():
        m = RES.search(ln)
        if m: last = m
    if last is None: return None                       # 在跑 / 被中断
    side, verdict = last.group(4), last.group(5)
    if verdict != "engine" or last.group(3) == "INVALID": return None   # 无效，不计分
    hp = (int(last.group(6)), int(last.group(7)))       # (P0 血, P1 血)
    if side is None:                                    # 旧日志兜底
        side = "p0" if hp[0] > hp[1] else ("p1" if hp[1] > hp[0] else None)
    return side == ("p1" if tok.endswith("r") else "p0")   # ← 唯一判据
d, toks = Path(sys.argv[1]), sys.argv[2:]
r = [ai0_won(d / f"{t}.log", t) for t in toks]
print(f"AI0 {r.count(True)} 胜 {r.count(False)} 负，无效/在跑 {r.count(None)}")
```

**配对（双杀/1-1）与座位**：`AI0 得分 = Σ 每局(赢=1, 输=0) / 2`（每 seed 两局满 2.0）；
并且**必须同时报座位分布**（`winner_side` 的计数）——座位不对称（M31 座位 0 只赢 8%）
时，`AI0 得分` 才是唯一能跨批次比较的量。

---

## §5 修法清单（已提交）

| 文件 | 行 | 改动 |
|---|---|---|
| `_tmp_ladder.py` | `:653` | 新增 `_ai0_won(g, token)`：**座位口径**判 AI0 胜负（`r` 后缀定座位 + `winner_side` 定胜负），并把两个历史错误口径写进 docstring |
| `_tmp_ladder.py` | `:676` | 新增 `_inflight_round(tag, token)`：只读**该 token 自己**的进度文件、且要求最后一行是 `round=` |
| `_tmp_ladder.py` | `:691` | 新增 `update_status(tag, tokens, started=None)`：整批 status 的唯一写入点（字段口径见 §1）；`无效` 只数**已结束但判词不可用**，并新增 `在跑` / `未开始` |
| `_tmp_ladder.py` | `:606-611` | `run_one` 里原来的 67 行内联 status 代码 → 一行 `update_status(...)` |
| `_tmp_ladder.py` | `:993-1012` | 胜负汇总：**仅当存在同标签局**才追加一行 `AI0 N 胜 M 负`（老批次 stdout 逐字不变） |
| `_tmp_ladder.py` | `:1047-1083` | `same_label` 配对分支：改按座位算 **AI0 得分 /2 + 均值方差**，镜像检查区分"同盘重放"与"精确镜像"（不再对真镜像误报"读数不同!"） |
| `_tmp_ladder.py` | `:1093-1099` | 普通配对分支：判胜负也走 `_ai0_won`（标签不同时与原逻辑等价） |
| `code/test_match/progress.py` | `:191-209` | `write_status` 新增 `running` / `pending` 参数；**仅在非 0 时**追加 `在跑=N 未开始=M`（跑完的老批次 status.txt 与改动前逐字相同）；`done` 文档改成"已结束（含无效）" |
| `_tmp_m30_analyze.py` | `:37-64` | token 取**文件名**（含 `r`）；胜负按座位；新增 `ai0_won` / `dhp`（我方−对手） |
| `_tmp_m30_analyze.py` | `:110-120` | 报 `AI0 胜 aw/n` 与 **Δhp(AI0−对手)**（原来是 `hp[0]-hp[1]` 却标成 Δhp(A−B)，镜像批次恒≈0） |
| `code/test_match/analyze_paired.py` | `:51-70`（新增 `_ai0_label`）、`:120-123`、`:230-234`、`:296-300` | `--us-label` 默认 `None` = 从日志自动取（旧默认写死 `az_bridge_ai`，在新薄壳标签上直接崩）；`opp_label` 改成"AI0 的另一侧"（同标签时也能取到） |
| `code/test_match/analyze_paired.py` | `:146-152`、`:162-174` | 记 `has_result`；把"**没有 RESULT 行**（还在跑）"与"RESULT 判词无效"分开报 |
| `_tmp_audit_stats.py` | 新增 | 审计器：四口径并排重算 / `--status` 复算字段 / `--golden` 合成金标准批次 |

**"一臂是我们、一臂是外部 AI" 的老批次逐位不变**的依据：
`_ai0_won` 与旧启发式在数学上等价 —— 当 AI0 是"我们"时，
`winner_side == ai0_side` ⇔ `win 的 label == 我们`；M30 16D / M31 的 a1c5e4e 与本次读数完全相同
（15-1 / 7-5）。**只有两类批次的读数会变**（且都是改对）：
① 两臂**同标签**（16-16 而不是 32-0）；② 两臂**都是外部 AI**（原来报"P1 胜"，现在报"AI0 胜"）。

---

## 附：本次提交后仍然存在的坑（未修，写清以便下次）

1. **§2-J**：`--retry-invalid` 成功后旧日志进 `_attempts/`，**没有统计器读它** ⇒ 若重跑失败，
   上一次有效的 RESULT 在读数里"消失"（从"有效"变"在跑/无效"）。要做就得在**读数层**回退，
   不能在 `_judge_token` 里回退（会阻止合法重试）。
2. **门槛不统一**：ladder=engine；analyze_paired=engine+illegal=0+rounds>0+terminal；
   `_m20_summarize`=engine|hp_tiebreak。跨工具对比局面数前先对齐门槛。
3. `_tmp_ladder` 汇总表**不看 `verdict`**（只跳 `winner` 缺失/INVALID）⇒ 一个 `hp_tiebreak`
   的局也会进配对分。要么统一门槛，要么在读汇总时自己看 `判词来源:` 那一行。
4. `status.txt` 的 `hp` 仍是 `(P0, P1)` 的裸元组（`hp=(4, 14)`）。**判胜负不要用它**；
   要看"我方/敌方"就按 `winner_side` 与实际座位取。
