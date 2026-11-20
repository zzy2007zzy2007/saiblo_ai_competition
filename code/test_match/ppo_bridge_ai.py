"""PPO v3 · **M20 的 SDK 协议桥**（`code/test_match/ppo_bridge_ai.py`）。

任务：把 **PPO 策略**接成"会讲官方 stdin/stdout 协议"的外部 AI，好让
`code/test_match/match_via_sdk.py` / `_tmp_ladder.py` 这些**现成**的评测 harness 能直接量它
—— 尤其是量它打**亚军**（`ai_cpp_lure_v4.exe`，真对手）的胜率。这是 PPO 第一次上外部标尺。

## 1. 这个文件为什么这么薄（**协议层一行都没有重写**）

`code/test_match/ppo_v3_ai.py`（2026-11-18，为 M2b 写的"PPO SDK 适配器"）已经把最难的一块
做完了，而且**跑通过**（`match_results/ai*_ppo_v3_ai_seed*.stderr.log` 里 `mismatch=0`、
`illegal_total=0`、`terminal=True`；当时 ckpt 还是未训练的 `m2a_v2/iter0005`，100% HOLD —— 那是
策略的问题，不是桥的问题）。它包含：

* **协议流保护**（`sys.stdout = sys.stderr`，真通道存 `_PROTO_OUT`）—— 任何漏出来的 `print`
  （torch/SDK/warning）都会把长度前缀冲掉 ⇒ 整局腐坏（`az_bridge_ai.py:75-79` 的纪律）；
* **影子局面同步**：裁判用的是 `match_via_sdk` 进程内的 `GameStateFacade`，我们在子进程里用
  **同一个类 + 同一个 seed** 建影子局面，按裁判的确切顺序重放（init → 每回合 p0 先动 → 收对手
  操作 → apply → `advance_round`）⇒ 两边状态**按构造同步**；每回合再用 `state_to_text(facade)`
  与收到的字节**对拍**，分歧计 `mismatch`（不是靠解析文本反猜局面）；
  ⇒ "PPO 的 obs 与 SDK 的 state 结构不一致"这条**不成立**：决策吃的就是我们自己的
  `GameStateFacade`（与训练时**同一个对象类型**），文本只用于对拍。
* **决策路径**（与 `ppo_v3_collect.collect_game_policy` 严格同口径）：
  `available_classes` → `feat.encode_observation` → `policy.eval()` 前向 →
  `masked_log_softmax`（mask 在 softmax 之前）→ 采样/argmax → `step_decision(...)`
  （只给被采到的类算一次位置 + B3 守卫）→ `can_apply` 复核 → fail-closed 退化 HOLD。

所以本文件只做**评测口径封装**（三件事），然后**原样委派** `ppo_v3_ai.main()`：

1. **环境变量契约**：`AZAI_PPO_CKPT` / `AZAI_PPO_POS_SOURCE` / `AZAI_PPO_MODE`
   （+ `AZAI_PPO_POS_MAX_MS`、`AZAI_PPO_DEVICE`、`AZAI_PPO_DEC_LOG`、`AZAI_PPO_LOG_EVERY`）。
2. **M20 的默认值**：ckpt = `training_history/ppo_v3_m5_long/iter0200.pt`（现役最优，对
   `rule_v4` in-process 84.4%）；位置层 = `s1hp`（部署口径，与 M10/M11 一致）。
3. 启动时把**实际生效**的配置打一行 stderr，然后委派。

## 2. `AZAI_PPO_MODE`（任务书要求的第三件）↔ 既有 `AZAI_PPO_TEMP`

| `AZAI_PPO_MODE` | 映射 | 含义 |
|---|---|---|
| `sample`（M20 现役口径） | `AZAI_PPO_TEMP=1.0` | 按策略概率 `multinomial` 采样；种子 = `sha256("ppov3\\|seed\\|player\\|dec_n")` ⇒ 固定 seed 可复现 |
| `argmax`（别名 `greedy`） | `AZAI_PPO_TEMP=0` | 贪心（确定） |

⚠️ 显式给出的 `AZAI_PPO_TEMP` **优先**于 `AZAI_PPO_MODE`（诊断"采样 vs 贪心"时用；
M10 已证 sample ≈ argmax，但 **sample 才是现役口径**，所以 M20 默认 sample）。
⚠️ `ppo_v3_ai._pick` 里 `temp` 只当**开关**用（不缩放 logits）⇒ 1.0 = 精确按策略分布采样。

## 3. 顺序纪律（两个坑，都会**静默**毁掉读数）

1. `AZAI_PPO_V3_POS_MAX_MS` 必须在 `my_ai.az_intent.ppo_v3_pos` **被 import 之前**写进
   `os.environ` —— 那个模块在 import 时就把 `POS_MAX_MS` 读成模块常量（`ppo_v3_pos.py:66`）。
   ⇒ 本文件**先设 env、再 import** `ppo_v3_ai`（它 import 时还不会 import `ppo_v3_pos`）。
2. 本文件**不能**先动 `sys.stdout`：`ppo_v3_ai` 在 import 时把 `sys.stdout.buffer` 存成协议通道。
   若我们先把它指到 stderr，`_PROTO_OUT` 会变成 **stderr 的 buffer** ⇒ 操作包写进 stderr、
   裁判在 stdout 上永远读不到 ⇒ 整局静默弃权（和当年 C++ AI 那类事故同型）。

## 4. `RESULT` 行由谁打（重要，别在这里重复实现）

`_tmp_ladder.py` 读的 `RESULT seed=... p0=... p1=... winner=... verdict=...` 是**裁判**
`code/test_match/match_via_sdk.py:1064/1096` 打的，不是 AI 打的（`az_bridge_ai.py` 也一行都不打）。
AI 只往 **stderr** 写日志（`match_results/ai{0,1}_<stem>_seed<N>.stderr.log`）。
⇒ 桥这边不需要、也**不该**打 RESULT：多打一行只会污染自己的 stderr 读数。

## 5. 用法

```bash
# 手动冒烟（一般不用手敲，走 _m20_ppo_vs_external.sh）
AZAI_PPO_CKPT=training_history/ppo_v3_m5_long/iter0200.pt \
AZAI_PPO_MODE=sample AZAI_PPO_POS_SOURCE=s1hp \
  $P code/test_match/match_via_sdk.py --ai0=code/test_match/ppo_bridge_ai.py \
     --ai1=code/test_match/rv4_pkg/main.py --rounds=24 7
```

## 6. 部署层 overlay：`AZAI_PPO_OVERLAY`（默认 **off ⇒ 一个钩子都不装、逐位不变**）

`AZAI_PPO_OVERLAY` 是**逗号分隔的子开关列表**（`off` / 空 = 全关），可叠加：`midfield,sniper`。

### 6.1 `sniper`（类选择；M20 轨迹诊断的因果链）

亚军**不放闪电**（0.83/100 决策 vs 我们 2.57）⇒ 攒钱（终局金币中位 468 vs 57）⇒ 造 **SNIPER**
（射程 4 唯一；16 局 33 座 vs 我们 0 座）⇒ 我们的蚂蚁半路被打死、敌方基地 HP 钉在 ~32 ⇒ 被线性磨死。

| 分支 | 条件 | 动作 |
|---|---|---|
| ③ `sniper` | `coins ≥ 200` **且** 类 8（QUICK→SNIPER）在可用集里 | **强制类 8**（位置层走现役默认路径） |
| ① `quick` | `coins ≥ 60` **且** 场上**没有** level≥1 的塔（`Tower.level`，BASIC=0）**且** 类 5（BASIC→QUICK）合法 | **强制类 5** |
| ② `ban_light` | 有 level≥1 的塔 **且** `coins < 200` | **把类 17（闪电）从可用集剔掉** ⇒ 概率为 0（等价"重采样"，但只花一次前向） |
| ④ `policy` | 其它 | 策略原动作 |

（③ 的 `coins≥200` 蕴含 ① 的 `coins≥60`，但 ③ 要求场上有 QUICK 塔、与 ① 的"没有 level≥1 的塔"互斥 ⇒ 顺序只是保险。）

### 6.2 `midfield`（**建塔位置**；2026-11-19 经济账）

动机（16 局 vs 亚军，双方每回合）：收入 **3.32 vs 5.12（1.54×）**；支出/收入 **99%（月光）vs 83%**；
建塔 **35 vs 67 座/局** ⇒ 差距在**击杀赏金**。而我们的建塔位置**两极化**（贴基地 + 深入敌境各约三成），
对手**集中中场**。机制假设：塔只打蚂蚁、蚂蚁也打塔 ⇒ **建在敌方腹地的塔会被啃死**
（M17b：我们 97.5% 的塔活不过 20 回合）⇒ 那不是进攻，是**送钱**（回收还要打 6-9 折）。

规则（**只作用于类 0 = 建塔的位置层**，升级/闪电/拆塔一律不管）：

```
dist = **深度** = 离自己基地的 x 距离（P0: x−2；P1: 16−x；可建高地 P0 x∈[4,8] ⇒ 深度 2..6、
       P1 x∈[9,14] ⇒ 2..7）                                       # build_dist_map()
建塔候选：dist >= AZAI_PPO_OVERLAY_MAX_DIST（默认 13）⇒ 从候选格集里剔除
          剔完没格子 ⇒ 回退原候选集（+1 fallback_no_cand）
```

⚠️ **2026-11-19 修正（M24）**：本函数以前用 **y**（`P0: y / P1: 17−y`）——**口径错了**。
地图的**深度轴是 x**（`PLAYER_BASES=((2,9),(16,9))`，可建区 P0 `x∈[4,8]`、P1 `x∈[9,14]`），
**y 是横向（1..17）**。修正后真实深度只有 **2..6 / 2..7** ⇒ `MAX_DIST=13` 现在**剔不到任何格**
（等价 off）。要真的做深度限制请给 `4`/`5`/`6`。同理 O2 那张"贴基地 24.6% / 深入敌境 30.1%"
的建塔位置表也是按 y 算的 ⇒ **作废待重算**（`build_dist_hist` 已改成正确口径，见 M24 文档）。
（历史事实：白名单 bug 在，`midfield` 从**没**被任何批次真正跑过 ⇒ 没有要撤回的对局读数。）

**实现**：走 `ppo_v3_pos.POS_FN[0]`（**公开注入点**，`rule_position` 第一优先看它）⇒ **不改 `ppo_v3_pos.py`**。
没剔到任何格时**直接调现役 `_pos_build`**（不重算 ⇒ 与 off 逐位一致）；剔到了才用**同一个** s1hp 打分器
（`score_cells_s1hp` + `make_build_op` + `S1HP_H`，argmax 排序键逐字相同）在受限格集上取点。

### 6.3 `diag`（只装仪表，**一条规则都不改**）

用来在**同一套读数**下量基线（收入/回合、支出比、建塔深度直方图、塔寿命、**逐塔 HP 轨迹**）——
否则 O2 臂有这些读数、基线没有，就没法比。**`diag` 与 `off` 的决策序列必须逐位相同**
（`_m20_overlay_off_check.sh` 里有这一臂）。

**逐塔读数（M24 塔轮换探针，2026-11-19 新增）**：`towers[]` 里每座塔一条，含
`tid/x/y/depth/lat/build_round/btrace=[[round,hp,max_hp],…]/end/end_round/life/near_sum/sale`
—— 细节见 `_SniperOverlay._trace_towers` 的 docstring。这是"掉血 vs 轮换成本"唯一的数据源
（旧版 `tower_life` 只有存活回合聚合，**没有 HP**）。

### 6.4 每局读数（`AZAI_PPO_OVERLAY_LOG=<目录>`，**每个决策重写一次**）

`branches{quick,sniper,ban_light,policy}`、`forced{5,8}`、`forced_hollow`、`light_removed`、
`blocked{quick,sniper}_no_target`、`peak_towers{quick,sniper}`、
**`midfield{max_dist,decisions,blocked_deep_cells,fallback_no_cand,builds,build_dist_hist}`**、
**`econ{income_per_round,n_income,coins_first,coins_last,rounds,income_total_est,spend_ratio}`**、
**`tower_life{n_killed,mean,median,pct_lt20,n_alive_end,n_self_downgraded}`**、
**`towers[]`（逐塔，见 §6.3）**、`last{round,coins,our_towers,...}`。
* 收入用 **HOLD 决策后的那段增量**估（HOLD 那回合没花钱 ⇒ 增量≈收入）；
* 支出比 = `(首币 + 估算总收入 − 末币) / 估算总收入`（1.0 = 月光）；
* 塔寿命 = 同一 `tower_id` 出现到消失的回合差（升级不换 id）。

### 6.5 门槛 env

`AZAI_PPO_OVERLAY_MAX_DIST`(13)、`AZAI_PPO_OVERLAY_QUICK_MIN_COINS`(60)、
`AZAI_PPO_OVERLAY_SNIPER_MIN_COINS`(200)、`AZAI_PPO_OVERLAY_LIGHT_MAX_COINS`(200)、
`AZAI_PPO_OVERLAY_LOG`(<目录>)。O2b 臂 = `AZAI_PPO_OVERLAY=midfield,sniper`。

⚠️ **判"有没有塔"必须用 facade 的 `towers`**（`state.towers_of(player)`），不能靠"造过几座"——
`DOWNGRADE` 会**移除**塔（M20 里全场塔数中位只有 2 座，拆塔占 6.8% 决策）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent

#: M20 现役 ckpt（对 rule_v4 in-process 84.4%；`docs/ppo_v3_m18_wide_20261119.md` §4）
DEFAULT_CKPT = "training_history/ppo_v3_m5_long/iter0200.pt"
#: `AZAI_PPO_POS_MAX_MS` ⇒ 写进 `AZAI_PPO_V3_POS_MAX_MS`（`ppo_v3_pos._check_slow` 的第三道防线）。
#: 部署口径给 2500 ms：facade H=32 实测建塔/闪电 107/67 ms，2500 是"引擎选错/视界太大"的报警线，
#: 不是预算（**不会**因为慢而拦截正常决策）。
DEFAULT_POS_MAX_MS = "2500"
#: `AZAI_PPO_MODE` → `AZAI_PPO_TEMP`（见 docstring §2）
_MODE_TO_TEMP = {"sample": "1.0", "argmax": "0", "greedy": "0"}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _log(msg: str) -> None:
    sys.stderr.write(f"[ppo-bridge] {msg}\n")
    sys.stderr.flush()


def bootstrap_env() -> dict:
    """把 M20 的环境契约落进 `os.environ`（**必须在 import `ppo_v3_ai` 之前调用**）。

    只做"填默认值 / 校验 / 名字映射"，**不覆盖显式给出的值**（环境优先，方便诊断臂）。
    返回一份"实际生效"的字典（供启动那行日志）。"""
    # ① mode → temp（显式 TEMP 优先：诊断"采样 vs 贪心"时不必改 MODE）
    mode = _env("AZAI_PPO_MODE", "sample").strip().lower()
    if mode not in _MODE_TO_TEMP:
        raise SystemExit(f"[ppo-bridge] !! AZAI_PPO_MODE={mode!r} 不认识（sample|argmax）")
    if not _env("AZAI_PPO_TEMP").strip():
        os.environ["AZAI_PPO_TEMP"] = _MODE_TO_TEMP[mode]
    temp = _env("AZAI_PPO_TEMP").strip()

    # ② ckpt / 位置层 / 设备 的默认值（M20 部署口径）
    os.environ.setdefault("AZAI_PPO_CKPT", DEFAULT_CKPT)
    if not _env("AZAI_PPO_POS_SOURCE").strip():
        os.environ["AZAI_PPO_POS_SOURCE"] = "s1hp"
    os.environ.setdefault("AZAI_PPO_DEVICE", "cpu")

    # ③ POS_MAX_MS：`ppo_v3_pos` 在 import 时读成常量 ⇒ 必须现在写
    pos_max_ms = _env("AZAI_PPO_POS_MAX_MS").strip() or DEFAULT_POS_MAX_MS
    try:
        float(pos_max_ms)
    except ValueError as exc:
        raise SystemExit(f"[ppo-bridge] !! AZAI_PPO_POS_MAX_MS={pos_max_ms!r} 不是数字") from exc
    os.environ["AZAI_PPO_V3_POS_MAX_MS"] = pos_max_ms

    return {"mode": mode, "temp": temp, "ckpt": _env("AZAI_PPO_CKPT").strip(),
            "pos_source": _env("AZAI_PPO_POS_SOURCE").strip(),
            "pos_max_ms": pos_max_ms, "device": _env("AZAI_PPO_DEVICE").strip(),
            "dec_log": _env("AZAI_PPO_DEC_LOG").strip(),
            "log_every": _env("AZAI_PPO_LOG_EVERY").strip() or "25"}


def _load_ppo_ai():
    """加载 `ppo_v3_ai.py`（**同目录**，它不是包 ⇒ 走 importlib）。

    它 import 时做的 `sys.stdout = sys.stderr` 就是协议流保护 —— 所以本模块**不要**在它之前动
    `sys.stdout`（见 docstring §3 第 2 条）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ppo_v3_ai_for_m20", _HERE / "ppo_v3_ai.py")
    mod = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise SystemExit("[ppo-bridge] !! 加载 ppo_v3_ai.py 失败（loader=None）")
    spec.loader.exec_module(mod)
    return mod


# ─── M20b：部署层规则覆盖 `AZAI_PPO_OVERLAY=sniper`（默认 off）────────────────────────
# 设计见模块 docstring §6。**off 时下面一个钩子都不装**（`_install_overlay` 直接 return），
# 所以 off 的决策路径与改动前**逐位相同**（自检脚本 `_m20_overlay_off_check.sh` 会真的比一遍）。
OVERLAY_ENV = "AZAI_PPO_OVERLAY"
OVERLAY_LOG_ENV = "AZAI_PPO_OVERLAY_LOG"
#: 类号（= `ppo_v3_pos.CLASS_SHORT`；注意**不是** TowerType 的值）：
#: 5 = 升 QUICK（`TowerType.QUICK`）、8 = 升 SNIPER（`TowerType.SNIPER`=23）、17 = 闪电、23 = HOLD
CLS_UP_QUICK, CLS_UP_SNIPER, CLS_LIGHT = 5, 8, 17
#: TowerType 值（`SDK.utils.constants.TowerType`）：只用于统计"最后有几座 QUICK/SNIPER"
TT_QUICK, TT_SNIPER, TT_BASIC = 2, 23, 0
#: 可叠加的子开关（`AZAI_PPO_OVERLAY=midfield,sniper`）。`diag` = **只装仪表、一条规则都不改**
#: （用来在**同一套读数**下量基线：收入/回合、塔寿命、建塔距离直方图）。
#: `posdiag` = **位置层平局探针**（M25-prep，2026-11-20）：跑与 `_pos_build` **完全相同**的 s1hp
#: 打分，只记"最高分被几个格共享 / 各平局规则会选哪一格"，**返回的格子与现役逐位相同**。
OVERLAY_MODES = ("diag", "midfield", "sniper", "posdiag", "tiebreak")
#: `posdiag` 的"中间带"（x 轴；P0/P1 互为镜像 `18−x`，都对应**深度 3-5**）
MID_BAND = {0: (5, 7), 1: (11, 13)}
#: **位置层平局规则**（M25-prep）。`minx` = 现役（`max(key=(score,−x,−y))`，平局取最小 x）
#: ⇒ **默认值，逐位不变**；其余只在"最高分被多个格共享"时换一个选择：
#:   * `mid`     ：平局格里优先 x 落在**中间带**（P0 5-7 / P1 11-13 = 深度 3-5）；
#:   * `maxcov`  ：平局格里优先"2 格内敌蚁最多"的格（拦截点）；
#:   * `nearant` ：平局格里优先"离最近敌蚁最近"的格。
TIEBREAK_ENV = "AZAI_PPO_POS_TIEBREAK"
TIEBREAK_MODES = ("minx", "mid", "maxcov", "nearant")


def pos_tiebreak() -> str:
    """`AZAI_PPO_POS_TIEBREAK`：`minx`（默认）| `mid` | `maxcov` | `nearant`（见 `TIEBREAK_MODES`）。"""
    raw = _env(TIEBREAK_ENV, "minx").strip().lower()
    if raw not in TIEBREAK_MODES:
        raise SystemExit(f"[ppo-bridge] !! {TIEBREAK_ENV}={raw!r} 不认识（{'|'.join(TIEBREAK_MODES)}）")
    return raw


def _overlay_cfg() -> dict:
    """overlay 的开关与门槛（全部可 env 覆盖）。

    `AZAI_PPO_OVERLAY` 是**逗号分隔的子开关列表**（`off`/空 = 全关）：
      * `midfield`：建塔位置限制（`AZAI_PPO_OVERLAY_MAX_DIST`，默认 13 ⇒ 现口径下**已是 no-op**）
      * `sniper`  ：类选择规则（① QUICK / ② 禁闪电 / ③ SNIPER，门槛三个 env）
      * `diag`    ：只装仪表，**不改任何决策**（基线读数用：经济/塔寿命/逐塔 HP）
      * `posdiag` ：位置层**平局探针**（只读：记 s1hp 最高分的共享格数 + 各平局规则会选哪）
      * `tiebreak`：换成 `AZAI_PPO_POS_TIEBREAK` 指定的**平局规则**（默认 `minx` ⇒ 不装）
    """
    raw = _env(OVERLAY_ENV, "off").strip().lower()
    modes = [m.strip() for m in raw.replace(";", ",").split(",") if m.strip()]
    if modes in ([], ["off"]):
        modes = []
    tb = pos_tiebreak()
    if tb != "minx" and "tiebreak" not in modes:
        modes = modes + ["tiebreak"]          # 隐式：只要 POS_TIEBREAK 不是 minx 就装（默认 minx ⇒ 不装）
    for m in modes:
        if m not in OVERLAY_MODES:
            raise SystemExit(f"[ppo-bridge] !! {OVERLAY_ENV}={raw!r}：未知子开关 {m!r}"
                             f"（{'|'.join(OVERLAY_MODES)}，或 off 用逗号叠加）")
    return {
        "modes": modes, "mode": ",".join(modes) or "off",
        "midfield": "midfield" in modes, "sniper": "sniper" in modes,
        "posdiag": "posdiag" in modes, "tiebreak": tb,
        "tiebreak_on": tb != "minx",
        "max_dist": int(float(_env("AZAI_PPO_OVERLAY_MAX_DIST", "13"))),
        "quick_min": float(_env("AZAI_PPO_OVERLAY_QUICK_MIN_COINS", "60")),
        "sniper_min": float(_env("AZAI_PPO_OVERLAY_SNIPER_MIN_COINS", "200")),
        "light_max": float(_env("AZAI_PPO_OVERLAY_LIGHT_MAX_COINS", "200")),
        "log_dir": _env(OVERLAY_LOG_ENV, "").strip(),
    }


def _pos_tie_stats(scores: dict, enemy_xy=(), player: int = 0) -> dict:
    """**位置层平局结构**（纯函数，`posdiag` 与单测共用）。

    输入 `scores = {(x, y): Δhp}`（`score_cells_s1hp` 的原样输出）、`enemy_xy` = 敌蚁坐标列表。
    输出（全部可 JSON 序列化）：

    | 键 | 含义 |
    |---|---|
    | `n_cand` / `n_pos` / `n_zero` | 候选格数 / 分数 >0 / 分数 ==0 |
    | `max_score` / `n_tie` | 最高分 / **最高分被几个格共享**（平局数） |
    | `chosen` | **现役规则**（`max(key=(score,−x,−y))`）选中的格 = 平局里 x 最小、再 y 最小 |
    | `chosen_x` / `chosen_y` | 同上，便于分组统计 |
    | `is_minx_all` | 选中的 x 是否等于**全体候选**的最小 x（= "永远贴最左列"的检验） |
    | `tied_xs` | 平局格的 x 取值集合（排序后） |
    | `mid_tied` | 平局规则 `mid`：平局格里落在中间带的最佳格（没有则 None） |
    | `band_best` | 把候选**先限制在中间带**再取 argmax 的格（= `midfield` 式约束） |
    | `maxcov` / `nearant` | 平局规则 `maxcov`（平局格里 2 格内敌蚁最多）/ `nearant`（离最近敌蚁最近） |

    ⚠️ `chosen` 必须与 `ppo_v3_pos._pos_build` 的 `max(scores.items(), key=(v,−x,−y))` **逐位相同**：
    `min(tied, key=(x, y))` 就是它（tie 里 x 最小、再 y 最小）。
    """
    from SDK.utils.geometry import hex_distance

    out = {"n_cand": len(scores), "n_pos": 0, "n_zero": 0,
           "max_score": None, "n_tie": 0, "chosen": None, "chosen_x": None,
           "chosen_y": None, "is_minx_all": None, "tied_xs": [],
           "mid_tied": None, "band_best": None, "maxcov": None, "nearant": None}
    if not scores:
        return out
    bv = max(scores.values())
    cands = sorted(scores)                                   # [(x, y), …] 按 x 再 y
    tied = [k for k in cands if scores[k] == bv]
    out["max_score"] = float(bv)
    out["n_tie"] = len(tied)
    out["n_pos"] = sum(1 for v in scores.values() if v > 0)
    out["n_zero"] = sum(1 for v in scores.values() if v == 0)
    chosen = min(tied, key=lambda k: (int(k[0]), int(k[1])))
    out["chosen"] = [int(chosen[0]), int(chosen[1])]
    out["chosen_x"], out["chosen_y"] = int(chosen[0]), int(chosen[1])
    minx_all = min(cands, key=lambda k: (int(k[0]), int(k[1])))
    out["is_minx_all"] = int(chosen[0]) == int(minx_all[0])
    out["tied_xs"] = sorted({int(k[0]) for k in tied})
    lo, hi = MID_BAND.get(int(player), (0, 18))

    def _mid_dist(k):
        cx = (lo + hi) / 2.0
        inside = 0 if lo <= int(k[0]) <= hi else 1
        return (inside, abs(int(k[0]) - cx), int(k[1]))

    in_band_tied = [k for k in tied if lo <= int(k[0]) <= hi]
    if in_band_tied:
        b = min(in_band_tied, key=_mid_dist)
        out["mid_tied"] = [int(b[0]), int(b[1])]
    band_cands = [k for k in cands if lo <= int(k[0]) <= hi]
    if band_cands:
        bb = max(band_cands, key=lambda k: (scores[k], -int(k[0]), -int(k[1])))
        out["band_best"] = [int(bb[0]), int(bb[1])]
    ants = [(int(a[0]), int(a[1])) for a in enemy_xy]

    def _near2(k):
        return sum(1 for ax, ay in ants if hex_distance(int(k[0]), int(k[1]), ax, ay) <= 2)

    def _nearest(k):
        return min((hex_distance(int(k[0]), int(k[1]), ax, ay) for ax, ay in ants), default=99)

    if ants and len(tied) > 1:
        c = min(tied, key=lambda k: (-_near2(k), int(k[0]), int(k[1])))
        out["maxcov"] = [int(c[0]), int(c[1])]
        n = min(tied, key=lambda k: (_nearest(k), int(k[0]), int(k[1])))
        out["nearant"] = [int(n[0]), int(n[1])]
    return out


def build_dist_map(player: int) -> "np.ndarray":
    """**深度** = 离自己基地的 **x** 距离（0 = 贴着自家基地那一列，7 = 最靠前）。

    地图的**深度轴是 x**（`PLAYER_BASES = ((2, 9), (16, 9))`；可建高地 P0 `x ∈ [4,8]`、
    P1 `x ∈ [9,14]`；**y 是横向 1..17**，`HIGHLAND_CELLS`）：
      * `P0: dist = x − 2` ⇒ 可建深度 **2..6**
      * `P1: dist = 16 − x` ⇒ 可建深度 **2..7**

    ⚠️ **2026-11-19 修正**：本函数以前用 **y**（`P0: y / P1: 17−y`）—— 口径错了（y 是横向）。
    修正后真实深度只有 2..7 ⇒ 旧默认 `MAX_DIST=13` 变成**纯 no-op**（剔不到任何格，等价 off）。
    """
    import numpy as np

    d = np.zeros((19, 19), dtype=np.int32)
    p = int(player)
    for x in range(19):
        d[x, :] = (x - 2) if p == 0 else (16 - x)
    return d


def _tower_level(t) -> int:
    """塔的等级：用官方 `Tower.level`（BASIC=0 / 一级=1 / 二级=2）；拿不到就用 `tower_type` 推。"""
    lv = getattr(t, "level", None)
    if lv is not None:
        try:
            return int(lv)
        except (TypeError, ValueError):
            pass
    tt = int(t.tower_type)
    return 0 if tt == TT_BASIC else (1 if tt < 10 else 2)


class _SniperOverlay:
    """部署层 overlay（`AZAI_PPO_OVERLAY`）：类选择规则（`sniper`）+ 建塔位置限制（`midfield`）。

    每局的读数写进 `AZAI_PPO_OVERLAY_LOG` 目录下的 `overlay_seed<N>_p<座位>.json`
    （**每个决策重写一次**：bridge 收尾会硬杀子进程，收尾才写会丢；文件很小，500 次重写可忽略）。

    `diag`（或任何子开关）装上都**顺带**记录这些**经济/位置读数**（同一套公式 ⇒ 各臂可比）：
      * `income_per_round`：用 **HOLD 决策后的那段增量**估（HOLD 那回合没花钱 ⇒ 增量≈收入）；
      * `spend_ratio`：`(首币 + 估算总收入 − 末币) / 估算总收入`（1.0 = 月光）；
      * `build_dist_hist`：**真的建出去**的塔的"离自己基地距离"直方图；
      * `tower_life`：塔的存活回合数（用 `tower_id` 出现/消失的回合差；升级不换 id）。
    """

    def __init__(self, decider, cfg: dict, repo_root: Path | str | None = None) -> None:
        self.dec = decider
        self.cfg = dict(cfg)
        self.player = int(decider.player)
        self.seed = int(decider.seed)
        #: 每个决策的"计划"（`available_classes` 里算，`_pick` / `__call__` 里读）
        self.plan: dict | None = None
        self.dec_n = 0
        self.branches = {"sniper": 0, "quick": 0, "ban_light": 0, "policy": 0}
        self.forced = {str(CLS_UP_QUICK): 0, str(CLS_UP_SNIPER): 0}
        self.forced_hollow = 0      # 强制了类、但最后没发出 op（位置层 decode 失败 ⇒ 退 HOLD）
        self.light_removed = 0      # ② 真的从候选里剔掉闪电的次数
        self.blocked = {"quick_no_target": 0, "sniper_no_target": 0}
        self.peak = {"quick": 0, "sniper": 0}     # 任一决策时刻"我方 QUICK/SNIPER 塔"的最大座数
        self.last: dict = {}
        # ── midfield（建塔位置限制，2026-11-19）──────────────────────────────
        self.blocked_deep = 0        # 被剔掉的**高地格次数**（每次建塔决策累加被剔的格数）
        self.midfield_decisions = 0  # 建塔决策数（位置层被调用次数）
        self.fallback_no_cand = 0    # 剔完没格子 ⇒ 回退原候选集的次数
        self.build_dist_hist: dict[str, int] = {}   # 真的建出去的距离直方图
        self._builds = 0
        # ── 经济/寿命读数（任何子开关装上都会记）──────────────────────────────
        self._prev = None            # (round, our_coins, prev_ops_empty)
        self._income: list[float] = []
        self._coins_first = None
        self._coins_last = None
        self._born: dict[int, tuple[int, int]] = {}      # tid -> (首次观测回合, tower_type)
        self._life: list[int] = []
        self._self_removed: set[int] = set()   # 我们自己 DOWNGRADE 掉的塔（不算"被啃死"）
        self._self_removed_at: dict[int, int] = {}   # tid -> 我们拆它的回合（M24 逐塔用）
        self._n_self_removed = 0
        self._life_max = 0
        # ── 逐塔 HP 轨迹（M24，见 `_trace_towers`）──────────────────────────────
        self._tw: dict[int, dict] = {}       # tid -> 塔记录
        self._pending_build: list[tuple[int, int, int]] = []   # [(build_round, x, y)]
        #: `posdiag` 的平局读数（每局落盘）
        self.pos_diag = {"n_dec": 0, "n_tie": 0, "n_all_zero": 0, "n_empty": 0,
                         "n_minx_all": 0, "n_rule_diff": 0,
                         "n_mid_tied_diff": 0, "n_band_diff": 0,
                         "n_maxcov_diff": 0, "n_nearant_diff": 0, "rows": []}
        self.log_path = None
        d = self.cfg.get("log_dir") or ""
        if d:
            # 相对路径按**仓库根**解析（bridge 用 `cwd=exe.parent` 起我们 ⇒ 不能信 cwd）
            out = Path(d)
            if not out.is_absolute():
                out = Path(repo_root) / out if repo_root else out.resolve()
            out.mkdir(parents=True, exist_ok=True)
            self.log_path = out / f"overlay_seed{self.seed:05d}_p{self.player}.json"

    # ---- 每个决策：算计划（sniper 的 ①③④ 分派）+ 记账 -------------------------------
    def begin_decision(self, state, av: list) -> None:
        self.dec_n += 1
        rnd = int(getattr(state, "round_index", -1))
        cls_set = {int(c) for _m, c in av}
        coins = int(state.coins[self.player])
        towers = list(state.towers_of(self.player))
        level_any = any(_tower_level(t) >= 1 for t in towers)

        # ── 收入估计：上一个决策是 HOLD ⇒ 这段增量就是"这回合的收入"（没花钱）──
        if self._prev is not None:
            pr, pc, ph = self._prev
            if ph and rnd > pr:
                self._income.append(max(0.0, (coins - pc) / float(rnd - pr)))
        if self._coins_first is None:
            self._coins_first = coins
        self._coins_last = coins

        # ── 塔的寿命：按 `tower_id` 出现/消失的回合差（升级不换 id）──
        #   ⚠️ **必须把"我们自己拆的"分出去**：`DOWNGRADE` 是退钱手段（M20 里 6.8% 的决策），
        #   把那些算成"被啃死"会把存活期读成假的（实测会从 ~4 回合涨回来一截）。
        present = {}
        for t in towers:
            present[int(t.tower_id)] = int(t.tower_type)
        for tid, tet in present.items():
            if tid not in self._born:
                self._born[tid] = (rnd, tet)
        for tid, (r0, _tt) in list(self._born.items()):
            if tid not in present:
                if tid in self._self_removed:
                    self._self_removed.discard(tid)
                    self._n_self_removed += 1
                else:
                    self._life.append(max(0, rnd - r0))
                del self._born[tid]
        self._life_max = max(self._life_max, rnd)

        # ── M24：逐塔 HP 轨迹（**只记读数、不改决策**）──
        self._trace_towers(state, towers, rnd)

        # ── sniper 的类选择规则（**没开 sniper 就恒为 ④ policy**）──
        plan = {"branch": "policy", "force": None, "ban": ()}
        if self.cfg["sniper"]:
            if coins >= self.cfg["sniper_min"] and CLS_UP_SNIPER in cls_set:
                plan = {"branch": "sniper", "force": CLS_UP_SNIPER, "ban": ()}
            elif coins >= self.cfg["quick_min"] and not level_any and CLS_UP_QUICK in cls_set:
                plan = {"branch": "quick", "force": CLS_UP_QUICK, "ban": ()}
            elif level_any and coins < self.cfg["light_max"] and CLS_LIGHT in cls_set:
                plan = {"branch": "ban_light", "force": None, "ban": (CLS_LIGHT,)}
            # 诊断：门槛满足了但"没有目标"（这类决策不计入 ①/③，会被算成 ④ policy）
            if coins >= self.cfg["quick_min"] and not level_any and CLS_UP_QUICK not in cls_set:
                self.blocked["quick_no_target"] += 1
            if coins >= self.cfg["sniper_min"] and CLS_UP_SNIPER not in cls_set:
                self.blocked["sniper_no_target"] += 1
        self.plan = plan
        self.branches[plan["branch"]] += 1
        if plan["force"] is not None:
            self.forced[str(plan["force"])] += 1
        if plan["ban"]:
            self.light_removed += 1

        # 塔的实时读数（峰值 + 最后一次快照）
        nq = sum(1 for t in towers if int(t.tower_type) == TT_QUICK)
        ns = sum(1 for t in towers if int(t.tower_type) == TT_SNIPER)
        self.peak["quick"] = max(self.peak["quick"], nq)
        self.peak["sniper"] = max(self.peak["sniper"], ns)
        by_type: dict = {}
        for t in towers:
            k = str(int(t.tower_type))
            by_type[k] = by_type.get(k, 0) + 1
        self.last = {"round": rnd,
                     "coins": [int(c) for c in state.coins],
                     "our_coins": coins,
                     "our_towers": len(towers), "our_towers_by_type": by_type,
                     "our_levels": sorted(_tower_level(t) for t in towers),
                     "their_towers": len(list(state.towers_of(1 - self.player)))}

    # ---- M24：逐塔 HP 轨迹（"塔存活期掉血 vs 轮换成本"探针的唯一数据源）─────────────
    def depth_of(self, x: int) -> int:
        """**深度**（x 轴）：P0 = `x−2`、P1 = `16−x`（见 `build_dist_map` 的修正说明）。"""
        return (int(x) - 2) if self.player == 0 else (16 - int(x))

    def _trace_towers(self, state, towers, rnd: int) -> None:
        """每个决策点给**每座己方塔**记一条观测（`round`, `hp`, `max_hp`）+ 结束方式。

        * **只读**：不碰 `plan` / 不碰可用集 ⇒ `diag` 与 `off` 的决策序列逐位相同；
        * `build_round` 用**我们发出的 BUILD op 坐标**反查（精确）；查不到（坐标被复用/上局
          遗留）就退"首次观测回合"并标 `build_round_src="first_seen"`；
        * `near_sum`/`near_max` = 每个观测点 `hex_distance ≤ 2` 的**敌蚁**数累加/最大值
          —— 引擎不暴露"被攻击次数"，这是**代理**（报告里必须标注）；
        * 结束方式：`self_downgrade`（我们 DOWNGRADE 掉的，`_self_removed_at` 精确区分）、
          `killed`（消失了但没拆）、`alive_end`（活到最后一个决策点，落盘时补）。
        """
        from SDK.utils.geometry import hex_distance

        # 清掉过期/没生效的 BUILD 记录（op 被 can_apply 拒掉时不会留下塔）
        if self._pending_build:
            self._pending_build = [b for b in self._pending_build if int(rnd) - int(b[0]) <= 5]
        enemy = []
        try:
            enemy = list(state.ants_of(1 - self.player))
        except Exception:                     # noqa: BLE001 —— 拿不到敌蚁就只丢"密度代理"
            enemy = []
        seen: set[int] = set()
        for t in towers:
            tid = int(t.tower_id)
            seen.add(tid)
            hp = int(getattr(t, "hp", 0))
            mx = max(int(getattr(t, "max_hp", 1) or 1), 1)
            rec = self._tw.get(tid)
            if rec is None:
                x, y = int(getattr(t, "x", -1)), int(getattr(t, "y", -1))
                br, src = int(rnd), "first_seen"
                for i, (b_rnd, bx, by) in enumerate(self._pending_build):
                    if int(bx) == x and int(by) == y:
                        br, src = int(b_rnd), "op"
                        del self._pending_build[i]
                        break
                rec = {"tid": tid, "x": x, "y": y, "depth": self.depth_of(x), "lat": int(y),
                       "build_round": br, "build_round_src": src,
                       "btype": int(t.tower_type), "btrace": [],
                       "near_sum": 0, "near_max": 0}
                self._tw[tid] = rec
            rec["btrace"].append([int(rnd), hp, mx])
            rec["etype"] = int(t.tower_type)
            rec["level"] = int(getattr(t, "level", -1))
            n_near = 0
            for a in enemy:
                if hex_distance(rec["x"], rec["y"], int(a.x), int(a.y)) <= 2:
                    n_near += 1
            rec["near_sum"] += int(n_near)
            rec["near_max"] = max(int(rec["near_max"]), int(n_near))
        for tid, rec in self._tw.items():
            if tid in seen or rec.get("end"):
                continue
            rec["end"] = "self_downgrade" if tid in self._self_removed_at else "killed"
            rec["end_round"] = int(rnd)

    def _sale_record(self, rec: dict, count_before: int, rnd: int) -> dict:
        """我们拆这座塔时的读数（**引擎精确退款公式**：`coin.cpp::income_tower_destroy`）。

        * `level 0`（Basic，塔**消失**）：`floor(9 · price(count−1) · hp / (10 · max_hp))`
        * `level 1/2`（**降级**，塔还在）：`floor(9 · 60|200 · hp / (10 · max_hp))`

        `frac_of_price` = 退款 / 单位价（满血 Basic ⇒ 0.9，取整后可能略低）。
        """
        hp, mx = ((int(rec["btrace"][-1][1]), int(rec["btrace"][-1][2]))
                  if rec.get("btrace") else (0, 1))
        lv = int(rec.get("level", 0) if rec.get("level", 0) >= 0 else 0)
        unit = _build_cost(max(int(count_before) - 1, 0)) if lv == 0 else (60 if lv == 1 else 200)
        refund = (9 * int(unit) * max(int(hp), 0)) // (10 * max(int(mx), 1))
        return {"round": int(rnd), "hp": int(hp), "mx": int(mx),
                "frac": (float(hp) / float(mx)) if mx else 0.0,
                "level": lv, "count_before": int(count_before),
                "unit_price": int(unit), "refund": int(refund),
                "frac_of_price": (float(refund) / float(unit)) if unit else 0.0}

    def tower_records(self) -> list:
        """落盘用的逐塔列表（补 `alive_end` / `life` / 残值率 / 掉血速率，按建造回合排序）。

        ⚠️ **纯函数、不改内部状态**：本方法在每个决策点都会被调一次（每决策重写 JSON），
        若在这里把"还活着的塔"标成 `alive_end`，它们就再也更新不到后面的 `killed` 了。
        """
        out = []
        for rec in self._tw.values():
            tr = rec.get("btrace") or []
            build = int(rec["build_round"])
            end = rec.get("end")
            end_round = rec.get("end_round")
            if not end:
                end = "alive_end"
                end_round = int(tr[-1][0]) if tr else build
            end_round = int(end_round)
            fracs = [(float(h[1]) / float(max(h[2], 1))) for h in tr] or [1.0]
            life = int(end_round) - build
            row = dict(rec)
            row["end"] = end
            row["end_round"] = end_round
            row["life"] = int(life)
            row["n_obs"] = len(tr)
            row["frac_first"] = round(float(fracs[0]), 4)
            row["frac_end"] = round(float(fracs[-1]), 4)
            row["frac_min"] = round(float(min(fracs)), 4)
            row["drop_total"] = round(float(fracs[0] - min(fracs)), 4)
            row["drop_per_round"] = round(float(fracs[0] - min(fracs)) / float(max(life, 1)), 4)
            row["dmg_taken"] = round(float(sum(max(0.0, fracs[i - 1] - fracs[i])
                                              for i in range(1, len(fracs)))), 4)
            out.append(row)
        out.sort(key=lambda r: (int(r["build_round"]), int(r["tid"])))
        return out

    # ---- `posdiag`：位置层**平局探针**（只读；返回的格子与现役逐位相同）────────────────
    def build_pos_probe(self, state, player: int, cls: int = 0, rule: str = "minx"):
        """类 0 的位置层替身：**跑与 `_pos_build` 完全相同的 s1hp 打分**，只记平局结构。

        * 打分调用与 `ppo_v3_pos._pos_build` **逐字相同**
          （`_position_mask[BUILD_CLS]` + `score_cells_s1hp(..., horizon=S1HP_H, make_op=make_build_op,
          prescreen=False)`）⇒ 分数一样、代价一样（**不重复计算**）；
        * `rule="minx"`（默认）⇒ 用**同一个 argmax 键** `(score, −x, −y)` ⇒ 与 `off` **逐位相同**；
        * `rule="mid"|"maxcov"|"nearant"` ⇒ **只在平局格里**换一个选择（无平局/无候选时退回 minx）；
        * 每一项读数见 `_pos_tie_stats`。
        """
        import time as _time

        from my_ai.az_intent import ppo_v3_pos as P
        from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp
        from SDK.utils.constants import OperationType

        player = int(player)
        t0 = _time.perf_counter()
        cells = P._position_mask(state, player)[P.BUILD_CLS]
        scores = score_cells_s1hp(state, player, cells, horizon=P.S1HP_H,
                                  make_op=make_build_op, prescreen=False)
        P._check_slow(t0, "建塔 s1hp(posdiag)")
        if not scores:
            self.pos_diag["n_empty"] += 1
            return (P._pos_build(state, player, int(cls))
                    or P._pos_legal_fallback(state, player, int(cls)))
        try:
            enemy = [(int(a.x), int(a.y)) for a in state.ants_of(1 - player)]
        except Exception:                     # noqa: BLE001 —— 拿不到敌蚁就只丢 maxcov/nearant
            enemy = []
        row = _pos_tie_stats(scores, enemy, player)
        row["round"] = int(getattr(state, "round_index", -1))
        row["ms"] = round((_time.perf_counter() - t0) * 1000.0, 2)
        pick = row["chosen"]
        if rule != "minx":
            alt = row.get({"mid": "mid_tied", "maxcov": "maxcov", "nearant": "nearant"}.get(rule, ""))
            if alt is not None:
                pick = alt
        row["rule"] = rule
        row["picked"] = pick
        self.pos_diag["rows"].append(row)
        self.pos_diag["n_dec"] += 1
        if int(row["n_tie"]) >= 2:
            self.pos_diag["n_tie"] += 1
        if int(row["n_pos"]) == 0:
            self.pos_diag["n_all_zero"] += 1
        if row["is_minx_all"]:
            self.pos_diag["n_minx_all"] += 1
        if pick != row["chosen"]:
            self.pos_diag["n_rule_diff"] += 1
        if row["mid_tied"] is not None and row["mid_tied"] != row["chosen"]:
            self.pos_diag["n_mid_tied_diff"] += 1
        if row["band_best"] is not None and row["band_best"] != row["chosen"]:
            self.pos_diag["n_band_diff"] += 1
        if row["maxcov"] is not None and row["maxcov"] != row["chosen"]:
            self.pos_diag["n_maxcov_diff"] += 1
        if row["nearant"] is not None and row["nearant"] != row["chosen"]:
            self.pos_diag["n_nearant_diff"] += 1
        x, y = pick
        self._record_build_dist(int(x))
        return (int(OperationType.BUILD_TOWER), int(x), int(y))

    # ---- `midfield`：建塔位置限制（类 0 的位置层；**其它类一律不管**）────────────────────
    def build_pos(self, state, player: int, cls: int = 0):
        """类 0（建塔）的位置层替身：**剔掉 `dist >= max_dist` 的高地格**再按 s1hp 打分。

        * 一个格子都没被剔 ⇒ **直接调现役 `_pos_build`**（保证与 off 逐位一致，不做任何重算）；
        * 剔完没格子 ⇒ **回退原候选集** + `fallback_no_cand += 1`（绝不返回 None 让上层退 HOLD）；
        * 其余情况 ⇒ 用**同一个** s1hp 打分器（`score_cells_s1hp` + `make_build_op` + `S1HP_H`）
          在**受限格集**上打分，取 argmax（排序键与现役 `_pos_build` 逐字相同）。
        ⚠️ 不改 `ppo_v3_pos.py`：走它公开的注入点 `POS_FN[0]`（`rule_position` 第一优先看它）。
        """
        from my_ai.az_intent import ppo_v3_pos as P

        player = int(player)
        self.midfield_decisions += 1
        mask = P._position_mask(state, player)[P.BUILD_CLS]
        keep = mask & (build_dist_map(player) < int(self.cfg["max_dist"]))
        blocked = int(mask.sum()) - int(keep.sum())
        if blocked > 0:
            self.blocked_deep += blocked
        if not keep.any():                       # 全被剔掉 ⇒ 回退（计数，不发 HOLD）
            self.fallback_no_cand += 1
            pos = (P._pos_build(state, player, int(cls))
                   or P._pos_legal_fallback(state, player, int(cls)))
        elif blocked == 0:                       # 没剔到东西 ⇒ 原样走现役实现
            pos = (P._pos_build(state, player, int(cls))
                   or P._pos_legal_fallback(state, player, int(cls)))
        else:
            pos = self._pos_build_restricted(state, player, keep)
            if pos is None:                      # 受限集被 s1hp 预筛空 ⇒ 同样回退
                self.fallback_no_cand += 1
                pos = (P._pos_build(state, player, int(cls))
                       or P._pos_legal_fallback(state, player, int(cls)))
        if pos is not None and int(pos[0]) == int(_build_op_type()):
            self._record_build_dist(int(pos[1]))
        return pos

    def _pos_build_restricted(self, state, player: int, keep):
        """在**给定的布尔格集**上跑现役 s1hp 建塔打分（与 `ppo_v3_pos._pos_build` 同一套调用）。"""
        import time as _time

        from my_ai.az_intent import ppo_v3_pos as P
        from my_ai.az_intent.light_s1hp import make_build_op, score_cells_s1hp
        from SDK.utils.constants import OperationType

        t0 = _time.perf_counter()
        scores = score_cells_s1hp(state, player, keep, horizon=P.S1HP_H,
                                  make_op=make_build_op, prescreen=False)
        P._check_slow(t0, "建塔 s1hp(midfield)")
        if not scores:
            return None
        (x, y), _v = max(scores.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        return (int(OperationType.BUILD_TOWER), int(x), int(y))

    def _record_build_dist(self, x: int) -> None:
        """记一条"真的建出去"的**深度**（x 轴，见 `build_dist_map` 的修正说明）。"""
        d = self.depth_of(int(x))
        self.build_dist_hist[str(d)] = self.build_dist_hist.get(str(d), 0) + 1
        self._builds += 1

    # ---- ①/③ 的"过滤"：在 mask 构造之前把被 ban 的类剔掉 ----------------------------
    def filter_av(self, av: list) -> list:
        ban = tuple(self.plan["ban"]) if self.plan else ()
        if not ban:
            return av
        return [(m, c) for (m, c) in av if int(c) not in ban]

    # ---- ② 的"强制"：直接返回被强制类的槽位（后面全走原逻辑）------------------------
    def pick(self, orig_pick, logp, avail_mask) -> int:
        plan = self.plan
        if plan is None or plan["force"] is None:
            return int(orig_pick(logp, avail_mask))
        cls = int(plan["force"])
        macro = [int(c) for c in self.dec.macro]
        try:
            return macro.index(cls)
        except ValueError:                     # 该类不在槽位表里（不该发生）⇒ 退回策略
            return int(orig_pick(logp, avail_mask))

    # ---- 事后统计 + 落盘 -------------------------------------------------------------
    def after_decision(self, state, ops: list) -> None:
        plan = self.plan or {}
        if plan.get("force") is not None and not ops:
            self.forced_hollow += 1
        # 记下"我们自己拆掉的塔 id"（寿命统计要把它从"被啃死"里剔出去）
        # + M24：卖出读数（引擎精确退款公式）与 BUILD 坐标（用于反查精确建造回合）
        if ops:
            try:
                from SDK.utils.constants import OperationType as _OT

                _down = int(_OT.DOWNGRADE_TOWER)
                _build = int(_OT.BUILD_TOWER)
                _rnd = int(getattr(state, "round_index", -1))
                _cnt = len(list(state.towers_of(self.player)))
                for _o in ops:
                    _ot = int(getattr(_o, "op_type", -1))
                    if _ot == _down:
                        _tid = int(getattr(_o, "arg0", -1))
                        _rec = self._tw.get(_tid)
                        if _rec is not None:
                            _sale = self._sale_record(_rec, int(_cnt), _rnd)
                            _rec["sale"] = _sale
                            if int(_sale["level"]) == 0:
                                _cnt -= 1          # Basic 塔：拆掉后塔数 −1
                        else:
                            _cnt -= 1
                        self._self_removed.add(_tid)
                        self._self_removed_at[_tid] = _rnd
                    elif _ot == _build:
                        _cnt += 1
                        self._pending_build.append((_rnd, int(getattr(_o, "arg0", -1)),
                                                    int(getattr(_o, "arg1", -1))))
            except Exception:            # noqa: BLE001 —— 统计失败绝不影响对局
                pass
        self._prev = (int(getattr(state, "round_index", -1)),
                      int(state.coins[self.player]), not ops)
        rnd = int(getattr(state, "round_index", -1))
        n_inc = len(self._income)
        inc = (sum(self._income) / n_inc) if n_inc else float("nan")
        rounds = max(1, rnd)
        inc_total = inc * rounds if n_inc else float("nan")
        spend_ratio = float("nan")
        if n_inc and inc_total > 0 and self._coins_first is not None and self._coins_last is not None:
            spend = float(self._coins_first) + inc_total - float(self._coins_last)
            spend_ratio = spend / inc_total
        life = sorted(self._life)
        rec = {
            "tag": "ppo_overlay", "mode": self.cfg["mode"], "seed": self.seed,
            "player": self.player, "decisions": self.dec_n,
            "branches": dict(self.branches),
            "forced": dict(self.forced), "forced_hollow": int(self.forced_hollow),
            "light_removed": int(self.light_removed), "blocked": dict(self.blocked),
            "peak_towers": dict(self.peak),
            # ── midfield ──
            "midfield": {"max_dist": int(self.cfg["max_dist"]),
                         "decisions": int(self.midfield_decisions),
                         "blocked_deep_cells": int(self.blocked_deep),
                         "fallback_no_cand": int(self.fallback_no_cand),
                         "builds": int(self._builds),
                         "build_dist_hist": dict(sorted(self.build_dist_hist.items(),
                                                        key=lambda kv: int(kv[0])))},
            # ── 经济（估算；公式见类 docstring）──
            "econ": {"income_per_round": inc, "n_income": int(n_inc),
                     "coins_first": self._coins_first, "coins_last": self._coins_last,
                     "rounds": rounds, "income_total_est": inc_total,
                     "spend_ratio": spend_ratio},
            # ── 塔寿命（回合；**只算被对手打死的**，我们自己 DOWNGRADE 掉的单列）──
            "tower_life": {"n_killed": len(life), "n_self_downgraded": int(self._n_self_removed),
                           "mean": (sum(life) / len(life)) if life else None,
                           "median": (life[len(life) // 2] if life else None),
                           "pct_lt20": (100.0 * sum(1 for x in life if x < 20) / len(life)) if life else None,
                           "n_alive_end": len(self._born)},
            # ── M24：逐塔 HP 轨迹（"掉血 vs 轮换成本"探针）──
            "towers": self.tower_records(),
            # ── posdiag：位置层平局结构（M25-prep）──
            "posdiag": dict(self.pos_diag, rows=list(self.pos_diag["rows"])),
            "cfg": {k: v for k, v in self.cfg.items() if k != "log_dir"},
            "last": self.last,
        }
        if self.log_path is not None:
            try:
                self.log_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                _log(f"⚠️ overlay 日志写失败（不影响对局）：{exc}")


def _build_cost(n: int) -> int:
    """建第 `n+1` 座塔的价格（**引擎逐字**：`coin.cpp::tower_build_cost_for_count`）。

    `15 / 30 / 45 / 90 / 135 / 270 / 405 …`（每两座 ×3，奇数再 ×2）。
    ⚠️ README 里的 `15×2^i` 是**错的**（M24 已确认）。
    """
    n = max(int(n), 0)
    c = 15
    for _ in range(n // 2):
        c *= 3
    if n % 2 == 1:
        c *= 2
    return c


def _build_op_type() -> int:
    from SDK.utils.constants import OperationType

    return int(OperationType.BUILD_TOWER)


def _install_overlay(PPO) -> dict | None:
    """把 `_SniperOverlay` 装到 `PPO.PpoDecider` 上；**空/`off` ⇒ 什么都不做**并返回 None。

    为什么替换的是"类"而不是"实例"：`ppo_v3_ai.main()` 里 `decider = PpoDecider(...)` 是自己
    构造的，我们拿不到那个对象 ⇒ 只能包一层子类（`__init__` 里装钩子）。
    """
    cfg = _overlay_cfg()
    if not cfg["modes"]:
        return None
    base = PPO.PpoDecider
    try:
        _root = Path(PPO.MVS.REPO_ROOT)
    except Exception:                     # noqa: BLE001 —— 拿不到就按当前 cwd 解析
        _root = None

    class _OverlayDecider(base):                    # type: ignore[misc, valid-type]
        """只多了三件事：`available_classes` 过滤、`_pick` 强制、`__call__` 事后统计。

        ⚠️ `__call__` **必须在类上**重写：`decider(state)` 走的是**类型级**特殊方法查找，
        实例属性 `self.__call__ = ...` 对 `decider(...)` **无效**（踩过：那样钩子静默不生效）。"""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ov = _SniperOverlay(self, cfg, repo_root=_root)
            self._overlay = ov
            orig_av, orig_pick = self.available_classes, self._pick

            def avail(state, player, **kw):
                av = list(orig_av(state, player, **kw))
                ov.begin_decision(state, av)
                return ov.filter_av(av)

            def pick(logp, avail_mask):
                return ov.pick(orig_pick, logp, avail_mask)

            self.available_classes, self._pick = avail, pick

            # `midfield`：把**类 0 的位置层**换成"先剔深层格"的版本（走 `ppo_v3_pos.POS_FN` 注入点，
            #   不 import 就别改文件）。**只有开了 midfield 才注册**；注册是幂等的。
            if cfg["midfield"]:
                from my_ai.az_intent import ppo_v3_pos as _P

                _P.POS_FN[int(0)] = ov.build_pos
            # `posdiag` / `tiebreak`：同一个注入点（类 0 的位置层）。
            #   `posdiag` 只记平局结构（`rule=minx` ⇒ 与 off 逐位相同）；`tiebreak` 才真的换规则。
            if not cfg["midfield"] and (cfg["posdiag"] or cfg["tiebreak_on"]):
                from my_ai.az_intent import ppo_v3_pos as _P

                _rule = cfg["tiebreak"] if cfg["tiebreak_on"] else "minx"
                _P.POS_FN[int(0)] = (
                    lambda _st, _pl, _c, _r=_rule, _ov=ov: _ov.build_pos_probe(_st, _pl, _c, rule=_r))

        def __call__(self, state):
            ops = super().__call__(state)           # ← 原决策路径，一行不改
            self._overlay.after_decision(state, ops)
            return ops

    PPO.PpoDecider = _OverlayDecider
    _log(f"overlay={cfg['mode']} 已装载（max_dist={cfg['max_dist']} "
         f"quick_min={cfg['quick_min']:g} sniper_min={cfg['sniper_min']:g} "
         f"light_max={cfg['light_max']:g} log={cfg['log_dir'] or '<off>'}）")
    return cfg


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # `--mode` 只是"能写在命令行上"的方便开关（bridge 不会传 argv ⇒ 正式批次走 env）；
    # 其余参数原样透传给 `ppo_v3_ai.main`（它用 parse_known_args，未知参数会被忽略）。
    for i, a in enumerate(argv):
        if a == "--mode" and i + 1 < len(argv):
            os.environ["AZAI_PPO_MODE"] = argv[i + 1]      # 后面那个 token 由 ppo_v3_ai 忽略
        elif a.startswith("--mode="):
            os.environ["AZAI_PPO_MODE"] = a.split("=", 1)[1]

    cfg = bootstrap_env()
    PPO = _load_ppo_ai()          # ← 这里完成 `sys.stdout → stderr` 的协议流保护
    _log(f"配置: ckpt={cfg['ckpt']} mode={cfg['mode']} temp={cfg['temp']} "
         f"pos_source={cfg['pos_source']} pos_max_ms={cfg['pos_max_ms']} device={cfg['device']} "
         f"dec_log={cfg['dec_log'] or '<off>'} log_every={cfg['log_every']}")
    ov = _install_overlay(PPO)    # off ⇒ 直接 None，一个钩子都不装（逐位不变）
    _log(f"overlay={'off' if ov is None else ov['mode']}")
    return PPO.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
