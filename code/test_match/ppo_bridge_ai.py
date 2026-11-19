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

## 6. M20b：部署层规则覆盖 `AZAI_PPO_OVERLAY=sniper`（默认 **off ⇒ 一个钩子都不装、逐位不变**）

M20 的轨迹诊断给了一条因果链（`docs/ppo_v3_m20_vs_runnerup_20261119.md` §6）：亚军**不放闪电**
（0.83/100 决策 vs 我们 2.57）⇒ 攒钱（终局金币中位 468 vs 我们 57）⇒ 造 **SNIPER**（全游戏唯一
射程 4 的塔；16 局 33 座，我们 0 座）⇒ 我们的蚂蚁被打死、敌方基地 HP 钉在 ~32 ⇒ 我们被线性磨死。
本 overlay 就是**不动训练**、只在部署端把这条链的动作补上，用来**因果验证**它。

**四个分支（优先级从上到下，互斥；每个决策只记一个）**

| 分支 | 条件 | 动作 |
|---|---|---|
| ③ `sniper` | `coins ≥ 200` **且** 类 8（QUICK→SNIPER）在可用集里 | **强制类 8**（位置层走现役默认路径） |
| ① `quick` | `coins ≥ 60` **且** 场上**没有** level≥1 的塔（`Tower.level`，BASIC=0）**且** 类 5（BASIC→QUICK）合法 | **强制类 5** |
| ② `ban_light` | 有 level≥1 的塔 **且** `coins < 200` | **把类 17（闪电）从可用集剔掉** ⇒ 概率为 0（等价"重采样"，但只花一次前向） |
| ④ `policy` | 其它 | 策略原动作 |

优先级说明：③ 的 `coins≥200` 蕴含 ① 的 `coins≥60`，但 ③ 要求场上**有 QUICK 塔**
（类 8 只从 QUICK 升），与 ① 的"没有 level≥1 的塔"互斥 ⇒ 两条不会同时满足，顺序只是保险。

**实现（不改 `ppo_v3_ai.py` / `ppo_v3_pos.py` / 训练代码）**：只替换 **decider 实例**上的三个属性 ——
`available_classes`（在 mask 构造**之前**过滤可用集）、`_pick`（返回被强制类的槽位）、
`__call__`（事后统计）。`PpoDecider.__call__` 本来就是
`av → mask → logits → _pick → cls = macro[m_id] → step_decision`，所以
"过滤" = 少给一个类；"强制" = `_pick` 直接返回那个类的槽位 ⇒ 后面的位置层 / `can_apply` 复核 /
`class_hist` / 逐决策 dump **全部照旧**（被强制的类在读数里如实出现，不污染统计）。

⚠️ **判"有没有塔"必须用 facade 的 `towers`**（`state.towers_of(player)`），不能靠"造过几座"——
`DOWNGRADE` 会**移除**塔（M20 里全场塔数中位只有 2 座，拆塔占 6.8% 决策）。

**门槛都可 env 覆盖**（O2 臂就是只改 `AZAI_PPO_OVERLAY_LIGHT_MAX_COINS`）：
`AZAI_PPO_OVERLAY_QUICK_MIN_COINS`(60)、`AZAI_PPO_OVERLAY_SNIPER_MIN_COINS`(200)、
`AZAI_PPO_OVERLAY_LIGHT_MAX_COINS`(200)、`AZAI_PPO_OVERLAY_LOG`(<目录> = 逐局摘要 JSON)。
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


def _overlay_cfg() -> dict:
    """overlay 的门槛与日志目录（全部可 env 覆盖；默认 = 任务书的 O1 臂）。"""
    return {
        "mode": _env(OVERLAY_ENV, "off").strip().lower(),
        "quick_min": float(_env("AZAI_PPO_OVERLAY_QUICK_MIN_COINS", "60")),
        "sniper_min": float(_env("AZAI_PPO_OVERLAY_SNIPER_MIN_COINS", "200")),
        "light_max": float(_env("AZAI_PPO_OVERLAY_LIGHT_MAX_COINS", "200")),
        "log_dir": _env(OVERLAY_LOG_ENV, "").strip(),
    }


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
    """`AZAI_PPO_OVERLAY=sniper`：在策略给出动作**之后**、写协议**之前**加一层规则（4 个分支）。

    每局的读数写进 `AZAI_PPO_OVERLAY_LOG` 目录下的 `overlay_seed<N>_p<座位>.json`
    （**每个决策重写一次**：bridge 收尾会硬杀子进程，收尾才写会丢；文件很小，500 次重写可忽略）。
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
        self.log_path = None
        d = self.cfg.get("log_dir") or ""
        if d:
            # 相对路径按**仓库根**解析（bridge 用 `cwd=exe.parent` 起我们 ⇒ 不能信 cwd）
            out = Path(d)
            if not out.is_absolute():
                out = Path(repo_root) / out if repo_root else out.resolve()
            out.mkdir(parents=True, exist_ok=True)
            self.log_path = out / f"overlay_seed{self.seed:05d}_p{self.player}.json"

    # ---- 每决策：算计划（①③④ 分派 + ①③ 的"门槛到了但没目标"诊断）------------------
    def begin_decision(self, state, av: list) -> None:
        self.dec_n += 1
        cls_set = {int(c) for _m, c in av}
        coins = int(state.coins[self.player])
        towers = list(state.towers_of(self.player))
        level_any = any(_tower_level(t) >= 1 for t in towers)
        plan = {"branch": "policy", "force": None, "ban": ()}
        if coins >= self.cfg["sniper_min"] and CLS_UP_SNIPER in cls_set:
            plan = {"branch": "sniper", "force": CLS_UP_SNIPER, "ban": ()}
        elif coins >= self.cfg["quick_min"] and not level_any and CLS_UP_QUICK in cls_set:
            plan = {"branch": "quick", "force": CLS_UP_QUICK, "ban": ()}
        elif level_any and coins < self.cfg["light_max"] and CLS_LIGHT in cls_set:
            plan = {"branch": "ban_light", "force": None, "ban": (CLS_LIGHT,)}
        self.plan = plan
        self.branches[plan["branch"]] += 1
        if plan["force"] is not None:
            self.forced[str(plan["force"])] += 1
        if plan["ban"]:
            self.light_removed += 1
        # 诊断：门槛满足了但"没有目标"（这类决策不计入 ①/③，会被算成 ④ policy）
        if coins >= self.cfg["quick_min"] and not level_any and CLS_UP_QUICK not in cls_set:
            self.blocked["quick_no_target"] += 1
        if coins >= self.cfg["sniper_min"] and CLS_UP_SNIPER not in cls_set:
            self.blocked["sniper_no_target"] += 1
        # 塔的实时读数（峰值 + 最后一次快照）
        nq = sum(1 for t in towers if int(t.tower_type) == TT_QUICK)
        ns = sum(1 for t in towers if int(t.tower_type) == TT_SNIPER)
        self.peak["quick"] = max(self.peak["quick"], nq)
        self.peak["sniper"] = max(self.peak["sniper"], ns)
        by_type: dict = {}
        for t in towers:
            k = str(int(t.tower_type))
            by_type[k] = by_type.get(k, 0) + 1
        self.last = {"round": int(getattr(state, "round_index", -1)),
                     "coins": [int(c) for c in state.coins],
                     "our_coins": coins,
                     "our_towers": len(towers), "our_towers_by_type": by_type,
                     "our_levels": sorted(_tower_level(t) for t in towers),
                     "their_towers": len(list(state.towers_of(1 - self.player)))}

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
        rec = {
            "tag": "ppo_overlay", "mode": self.cfg["mode"], "seed": self.seed,
            "player": self.player, "decisions": self.dec_n,
            "branches": dict(self.branches),
            "forced": dict(self.forced), "forced_hollow": int(self.forced_hollow),
            "light_removed": int(self.light_removed), "blocked": dict(self.blocked),
            "peak_towers": dict(self.peak),
            "cfg": {k: v for k, v in self.cfg.items() if k != "log_dir"},
            "last": self.last,
        }
        if self.log_path is not None:
            try:
                self.log_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                _log(f"⚠️ overlay 日志写失败（不影响对局）：{exc}")


def _install_overlay(PPO) -> dict | None:
    """把 `_SniperOverlay` 装到 `PPO.PpoDecider` 上；`mode=off` ⇒ **什么都不做**并返回 None。

    为什么替换的是"类"而不是"实例"：`ppo_v3_ai.main()` 里 `decider = PpoDecider(...)` 是自己
    构造的，我们拿不到那个对象 ⇒ 只能包一层子类（`__init__` 里装钩子）。
    """
    cfg = _overlay_cfg()
    if cfg["mode"] in ("", "off", "0", "none", "false", "no"):
        return None
    if cfg["mode"] not in ("sniper",):
        raise SystemExit(f"[ppo-bridge] !! AZAI_PPO_OVERLAY={cfg['mode']!r} 不认识（off|sniper）")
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

        def __call__(self, state):
            ops = super().__call__(state)           # ← 原决策路径，一行不改
            self._overlay.after_decision(state, ops)
            return ops

    PPO.PpoDecider = _OverlayDecider
    _log(f"overlay=sniper 已装载（quick_min={cfg['quick_min']:g} sniper_min={cfg['sniper_min']:g} "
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
