"""PPO v3 · **SDK 协议适配器** —— 把 PPO 的"纯网络策略 + 规则位置"接进现有对战框架（2026-11-18）。

这是 **M2b 主判据**的前置：PPO 的策略是 in-process 的（吃 `GameStateFacade`），而
`code/test_match/match_via_sdk.py`（打 rule_v4 等外部 AI）要求被测臂能当**外部 SDK AI**
（收 init 行 / 收局面文本 / 发长度前缀包）。本文件就是那层壳。

## 协议层：**逐字照抄 `az_bridge_ai.py`**（不发明新东西）

* `_PROTO_OUT = sys.stdout.buffer; sys.stdout = sys.stderr`
  —— stdout 是"长度前缀"的二进制通道，任何漏出去的 `print`（torch/SDK/warning）都会把后续
  所有包的长度前缀冲掉 ⇒ 整局腐坏（`az_bridge_ai.py:75-79` 的纪律）。
* `_load_bridge_module()`：`state_to_text` / `ops_to_text` / `parse_ops_text` / `GameState`
  **从 `match_via_sdk.py` import**，绝不在这里重打（重打 = 对拍失效）。
* `ProtocolIO`：`recv_line` / `recv_ops`（首行数量 + N 行 token）/ `send_ops`（`struct.pack(">I", n)`）。

## 状态同步：影子局面 + 每回合对拍（同 `az_bridge_ai.py`）

裁判用的就是 `match_via_sdk` 进程内的 `GameStateFacade`；我们在子进程里用**同一个类 + 同一个
seed** 建影子局面，按裁判的确切顺序重放（init → 每回合 p0 先动 → 收对手操作 → apply →
`advance_round`）⇒ 两边状态**按构造同步**。每回合再用 `state_to_text(facade)` 与收到的字节
**对拍**，分歧计数（`mismatch`）——不是靠解析那份文本去反猜局面。

⚠️ 所以"PPO 的 obs 与 SDK 的 state 结构不一致"这条**不成立**：决策吃的是我们自己影子
`GameStateFacade`（与训练时**同一个对象类型**）；局面文本只用于对拍。

## 决策路径（与 `ppo_v3_collect.collect_game_policy` 严格同口径）

```
av     = available_classes(state, player)                     # ppo_v3_pos：精确且便宜
obs    = feat.encode_observation(state, player, np.zeros(96)) # 与采集器同一编码器
pol.eval()                                                    # ⚠️ BN：train 模式会让前向与训练不一致（P1）
logits = policy({"board": obs.board, "stats": obs.stats})      # (M,)
logp   = masked_log_softmax(logits, avail_mask)                # mask 在 softmax 之前（B2）
m_id   = argmax(logp)          # AZAI_PPO_TEMP=0（默认，确定）；>0 ⇒ 按温度采样（种子可复现）
cls    = macro[m_id]
op     = step_decision(state, player, cls, av=av, macro=macro) # 只给被采到的类算位置 + B3 守卫
```

* **必须 `assert_cpp_engine`**：建局即过红线，`step_decision` 每决策再过一次
  ⇒ 有人把 Python 引擎接进来时**当场 raise**（不静默降级）。
* **不许加载三网 ckpt 的搜索**：本文件只 `torch.load` PPO 的 `ppo_v3_ckpt/1`，再
  `ppo_v3_collect.build_policy(spec, state)` 重建策略；**没有** `BundleMCTS` / `net_fn` /
  `AZAI_CKPT` 的任何引用。
* **fail-closed**：类解码失败 / 决策异常 / `can_apply` 复核失败 ⇒ **本回合 HOLD** 并计数
  （`decode_fail` / `error_hold` / `illegal_self`）。HOLD 恒合法；发一个非法 op 在严格模式下
  = 当场判负，宁可空过也绝不发。

## 环境变量（bridge 用 `Popen([sys.executable, path])` 起 .py AI，**不传参数** ⇒ 只能走 env）

| 变量 | 默认 | 含义 |
|---|---|---|
| `AZAI_PPO_CKPT` | **必填** | `ppo_v3_ckpt/1` 路径（相对路径按**仓库根**解析：bridge 的 `cwd=exe.parent`） |
| `AZAI_PPO_TEMP` | `0` | 0 = argmax（确定）；>0 = 按温度采样，种子 = `sha256("ppov3\\|seed\\|player\\|dec_n")` ⇒ 可复现 |
| `AZAI_PPO_POS_SOURCE` | `catalog` | 位置层来源，写进 `AZAI_PPO_V3_POS_SOURCE`。**评测默认 catalog**（亚毫秒）；`s1hp` 建塔/闪电各 ~107/67 ms |
| `AZAI_PPO_DEVICE` | `cpu` | **评测时别抢 GPU**（训练在用） |
| `AZAI_PPO_POSITION_CKPT` | 空 | 可选独立位置策略 checkpoint；给已选 E3 类在合法位置中做 top-1 |
| `AZAI_PPO_FUTURE_INPUT` | `real` | 静默未来消融。仅评测用，`repeat_board` 、`repeat_stats` 或 `repeat_both` 将对应有效帧替换为当前值，保留终局时刻及填充。 |
| `AZAI_PPO_TRACE` | `0` | 每回合一行轨迹（stderr） |
| `AZAI_PPO_LOG_EVERY` | `25` | 每 N 个决策打一行累计 `p50/p95/illegal`（收尾 REPORT 常被 bridge 硬杀） |
| `AZAI_PPO_DEC_LOG` | 空 | 目录：逐决策 JSONL（`dec_seed*_p*.jsonl`）⇒ 评测器**精确**算 p50/p95/非法数 |
| `AZAI_PPO_SUMMARY` | 空 | 收尾把本局汇总 JSON 写进该文件（可选） |
| `AZAI_LOGIT_BIAS` | 空 | **类 logit 偏置**（2026-11-27，`"8:+15,6:-15"` = 类号:增量，逗号分隔）。逐决策加在**该类**的 logit 上，位置在"logits 已算出、掩码 softmax 之前" ⇒ **可用性判定完全照旧**（不可用的类仍被掩成 `-inf`，偏置对它们不生效）。**空 = 一行都不加 ⇒ 逐位不变** |
| `AZAI_MASK_CLASSES` | 空 | 屏蔽类（逗号分隔），实现方式 = 给这些类加 **−1e9 的巨型负偏置**（**不是**硬删候选）⇒ 语义上与"压死"等价，但走的是同一条 logit 通道（`AZAI_LOGIT_BIAS` 的语法糖）。不许屏蔽 HOLD(23) |
| `AZAI_PPO_DEC_LOG_EXTRA` | `0` | `1` ⇒ 逐决策 JSONL 里**额外**记录 `coins`/`cls_avail`（"金币够 200 的决策占比"这类统计要用）。默认 0 ⇒ 文件一个字节都不变 |

## 与 `az_bridge_ai.py` 的关系

只共用**协议层与同步层**；决策层完全另起一套（那边是 MCTS 搜索 + 三网，这边是一次前向 +
规则位置）。⇒ 这两个文件可以同时被同一个评测脚本评测，读数可配对比较（同对手/同 seed/同座位）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent

# ⚠️ 协议流保护（照抄 `az_bridge_ai.py:75-79`）：先把真 stdout 存下来，再把 sys.stdout 指到 stderr
# ⇒ 任何漏出来的 print 都去 stderr（bridge 收进日志），二进制通道永远不会被冲掉。
_PROTO_OUT = sys.stdout.buffer
sys.stdout = sys.stderr

CKPT_FORMAT = "ppo_v3_ckpt/1"


def _load_bridge_module():
    """加载 `match_via_sdk`，拿到**同一份** state_to_text/ops_to_text/parse_ops_text/GameState。

    必须用它、不能重写：对拍要求逐字节一致，而"重打一遍等价逻辑"正是记忆里点名过的坑。
    附带好处：它 import 时做的 `os.add_dll_directory`（cpp_engine 的 DLL）也一并生效。
    """
    spec = importlib.util.spec_from_file_location("mvs_for_ppo_v3", _HERE / "match_via_sdk.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MVS = _load_bridge_module()
GameState = MVS.GameState
state_to_text = MVS.state_to_text
ops_to_text = MVS.ops_to_text
parse_ops_text = MVS.parse_ops_text

#: 本进程自己的非法操作计数（口径同 `az_bridge_ai`：**真的发出去**的非法 op；被拦下的另计）
ILLEGAL_STATS = MVS.IllegalStats()

STATS: dict[str, Any] = {
    "seed": 0, "player": 0, "rounds": 0, "dec_n": 0, "dec_times": [], "mismatch": 0,
    "hold": 0, "sent_ops": 0, "illegal_self": 0, "decode_fail": 0, "error_hold": 0,
    "class_hist": [0] * 24, "engine": "", "pos_source": "", "temp": 0.0,
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _log(msg: str) -> None:
    sys.stderr.write(f"[ppo] {msg}\n")
    sys.stderr.flush()


def _resolve(path: str) -> str:
    """相对路径按**仓库根**解析（bridge 用 `cwd=exe.parent` 起我们 ⇒ 不能信 cwd）。"""
    p = Path(path)
    return str(p if p.is_absolute() else (Path(MVS.REPO_ROOT) / p).resolve())


# ─── 1b. **类 logit 偏置**（2026-11-27；`AZAI_LOGIT_BIAS` / `AZAI_MASK_CLASSES`）──────
# 动机：训练时用"目标类偏置"（goal_bias / explore）把某类的 logit 抬起来就能翻转 argmax
#   （实测 +7.2~+14.4），所以**部署侧**要测"升 SNIPER vs 升 QUICK_PLUS"就应当用**同一类干预**：
#   只改 logit，不改可用集、不改位置层、不改任何搜索 ⇒ 两臂之差 = 纯"偏好"效应。
# 纪律（关键）：偏置加在 `masked_log_softmax` **之前**、且只加在**本决策可用**的类上
#   ⇒ 不可用的类照旧被掩成 `-inf`，偏置**不可能**把非法类变成可选的（可用性判定完全照旧）。
# 默认（两个 env 都不设）⇒ `logit_bias_map()` 返回 `{}` ⇒ `__call__` 里那一段**一次都不进**
#   ⇒ 决策路径与改动前逐位相同（证据：`code/test_match/_logit_bias_off_check.sh`）。
BIAS_ENV = "AZAI_LOGIT_BIAS"
MASK_ENV = "AZAI_MASK_CLASSES"
#: `AZAI_MASK_CLASSES` 的偏置量：**巨大负值**（不是硬 mask）。软最大化里 -1e9 ⇒ 概率恰为 0
#: （浮点上 exp(-1e9)=0），但语义上它仍然是"一条 logit 偏置"，与 `+15` 走同一条通道。
MASK_BIAS = -1e9
NUM_CLASSES = 24
HOLD_CLS_ = 23


def _parse_class_bias(spec: str, env_name: str) -> dict[int, float]:
    """`"8:+15,6:-15"` → `{8: 15.0, 6: -15.0}`（`;` 也当分隔符；重复类号**累加**）。

    解析失败 ⇒ **当场抛**（配置错了要立刻看见，不能静默按"没设"处理 —— 那会让整批读数
    变成"偏置臂 = 对照臂"却毫无提示，是仓库历史上踩过的"配了不生效"同型事故）。
    """
    out: dict[int, float] = {}
    for part in str(spec).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f"[ppo] !! {env_name}={spec!r}：`{part}` 不是 `类号:增量` 形式")
        k, v = part.split(":", 1)
        try:
            cls = int(k.strip())
            delta = float(v.strip())
        except ValueError as exc:
            raise SystemExit(f"[ppo] !! {env_name}={spec!r}：`{part}` 解析失败（{exc}）") from exc
        if not 0 <= cls < NUM_CLASSES:
            raise SystemExit(f"[ppo] !! {env_name}={spec!r}：类号 {cls} 越界（要 0..23）")
        out[cls] = float(out.get(cls, 0.0)) + float(delta)
    return out


def logit_bias_map() -> dict[int, float]:
    """`AZAI_LOGIT_BIAS` + `AZAI_MASK_CLASSES` 合成的 `{类号: logit 增量}`（**空 dict = 完全关闭**）。

    * `AZAI_LOGIT_BIAS`：`类号:增量`，逗号/分号分隔（例 `"8:+15,6:-15,2:-15"`）；
    * `AZAI_MASK_CLASSES`：逗号分隔的类号 ⇒ 各自加 `MASK_BIAS`（**−1e9**，等价压死但仍是偏置）；
      **不许**屏蔽 HOLD(23)：HOLD 是回合兜底动作，压死它等于不许空过（规则上非法）。
    """
    out = _parse_class_bias(os.environ.get(BIAS_ENV, ""), BIAS_ENV)
    raw_mask = os.environ.get(MASK_ENV, "").strip()
    if raw_mask:
        for part in raw_mask.replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                cls = int(part)
            except ValueError as exc:
                raise SystemExit(f"[ppo] !! {MASK_ENV}={raw_mask!r}：`{part}` 不是类号") from exc
            if not 0 <= cls < NUM_CLASSES:
                raise SystemExit(f"[ppo] !! {MASK_ENV}={raw_mask!r}：类号 {cls} 越界（要 0..23）")
            if int(cls) == HOLD_CLS_:
                raise SystemExit(f"[ppo] !! {MASK_ENV}={raw_mask!r}：不许屏蔽 HOLD({HOLD_CLS_})"
                                 "（HOLD 是回合兜底动作）")
            out[int(cls)] = float(out.get(int(cls), 0.0)) + float(MASK_BIAS)
    return out


def bias_desc(bias: dict[int, float]) -> str:
    """一行可读的偏置描述（日志与 summary 共用；空 ⇒ `"<off>"`）。"""
    if not bias:
        return "<off>"
    return ",".join(f"{c}:{bias[c]:+.6g}" for c in sorted(bias))


# ─── 1. 策略加载（**只认 PPO 的 ckpt，不加载任何三网搜索**） ─────────────────
def load_policy_from_ckpt(path: str, device: str = "cpu"):
    """`ppo_v3_ckpt/1` → `(policy, meta)`；`policy` 已在 **eval 模式**、在 `device` 上。

    ⚠️ **eval 模式不能省**：骨干是 BatchNorm，train 模式用本 batch 统计量 ⇒ 单样本前向与训练时
    的归一化不同（M1 踩过：logp 差 1.88e-2，`ratio@epoch0` 直接挂）。评测同理：train 模式会让
    我们评的**不是**训练出来的那个策略。
    """
    import torch

    from my_ai.az_intent.ppo_v3_collect import build_policy

    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or blob.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} 不是 PPO v3 ckpt（format={blob.get('format') if isinstance(blob, dict) else type(blob)}，"
                         f"要 {CKPT_FORMAT}）")
    spec = dict(blob["spec"])
    # 训练时存的是 cuda ⇒ 评测按 AZAI_PPO_DEVICE 覆盖（默认 cpu：训练在占 GPU）
    spec["device"] = str(device)
    # 热启源（三网 `class_state`）只用来确定**初始化**；权重随后被 `policy_state` 严格覆盖。
    # 若那个文件不在了也不影响评测 ⇒ 换成 backbone 重建（`build_policy` 支持），不让评测因为
    # 一个与最终权重无关的文件而崩。
    _cp = spec.get("ckpt_path")
    if _cp and not Path(_cp).exists():
        _log(f"⚠️ spec.ckpt_path 不存在（{_cp}）⇒ 用 backbone 重建（权重随后严格加载，结果不变）")
        spec["ckpt_path"] = None
    pol = build_policy(spec, blob["policy_state"], seed=0)
    pol.to(torch.device(device))
    pol.device = torch.device(device)
    pol.board_dtype = str(spec.get("board_dtype", blob.get("board_dtype", "fp32"))).lower()
    pol.eval()
    # ⚠️ 2026-11-19（M20）：`stats_dim` 原来直接读 `pol.enc.stats_mlp[0].in_features`
    #   —— 那只对 **arch="bb"** 成立；`arch="small"` 的编码器是 `SmallPolicyNet`，**没有**
    #   `stats_mlp`（stats 原样拼进头），于是 `AttributeError` 在**加载完权重之后**才炸
    #   ⇒ 现役最优 ckpt（`m5_long/iter0200`，arch=small）根本起不来。
    #   正确口径是 `ppo_v3_collect.policy_stats_dim`（它同时覆盖 bb/small，采集器也用它）。
    from my_ai.az_intent.ppo_v3_collect import policy_stats_dim as _policy_stats_dim

    meta = {
        "iter": blob.get("iter"), "train_scope": blob.get("train_scope"),
        "head_stats": blob.get("head_stats"), "aux_lambda": blob.get("aux_lambda"),
        "encoder_hash": blob.get("encoder_hash"), "n_macro": int(pol.n_macro),
        "stats_dim": int(_policy_stats_dim(pol)),
        "device": str(device),
    }
    return pol, meta


# ─── 2. 协议层（**照抄** `az_bridge_ai.ProtocolIO`） ─────────────────────────
class ProtocolIO:
    """AI 侧协议：收裸文本行、发 4 字节长度前缀的包。"""

    def __init__(self) -> None:
        self._in = sys.stdin.buffer
        self._out = _PROTO_OUT

    def recv_line(self) -> str | None:
        raw = self._in.readline()
        if not raw:
            return None
        return raw.decode("utf-8", errors="replace").rstrip("\n").rstrip("\r")

    def recv_ops(self) -> list | None:
        """读一段操作文本（首行数量 + 若干行 token）。EOF 返回 None。"""
        head = self.recv_line()
        if head is None:
            return None
        try:
            count = int(head.strip())
        except ValueError:
            _log(f"!! 操作文本首行不是数量: {head!r}")
            return []
        lines = [head]
        for _ in range(count):
            ln = self.recv_line()
            if ln is None:
                return None
            lines.append(ln)
        return parse_ops_text("\n".join(lines))

    def send_ops(self, ops: list) -> None:
        data = ops_to_text(ops).encode("utf-8")
        self._out.write(struct.pack(">I", len(data)))
        self._out.write(data)
        self._out.flush()


# ─── 3. 决策层（**PPO 自己的**：一次前向 + 规则位置，无搜索） ─────────────────
FUTURE_ENV = "AZAI_PPO_FUTURE_INPUT"


def _future_input_mode(policy) -> str:
    """Validate before the SDK's per-decision HOLD fallback can hide a bad configuration."""
    mode = _env(FUTURE_ENV, "real")
    if mode not in ("real", "repeat_board", "repeat_stats", "repeat_both"):
        raise ValueError(f"{FUTURE_ENV}={mode!r} requires real, repeat_board, repeat_stats or repeat_both")
    if mode != "real" and not getattr(policy, "quiet_future", False):
        raise ValueError(f"{FUTURE_ENV}={mode!r} requires a quiet_future checkpoint")
    return mode


def _future_input(obs: dict, mode: str) -> dict:
    """Intervene on unbatched SDK observations after the ordinary quiet simulation."""
    if mode == "real":
        return obs
    if mode == "repeat_both":
        return _future_input(_future_input(obs, "repeat_board"), "repeat_stats")
    key = {"repeat_board": "board", "repeat_stats": "stats"}[mode]
    field = "future_" + key
    frames = obs[field].clone()
    frames[obs["future_valid"]] = obs[key].to(frames)
    return {**obs, field: frames}


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    xs = sorted(float(v) for v in vals)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


class PpoDecider:
    """把"局面 → 一手 op"包起来（每局一个实例；`__call__` 返回 `list[Operation]`）。"""

    def __init__(self, policy, feat, macro, *, seed: int, player: int, temp: float,
                 dec_log_dir: str = "", trace: bool = False, log_every: int = 25):
        import torch

        from my_ai.az_intent.ppo_v3 import masked_log_softmax
        from my_ai.az_intent.ppo_v3_collect import policy_stats_dim
        from my_ai.az_intent.ppo_v3_collect import quantize_board
        from my_ai.az_intent.ppo_cls_prior import actor_observation
        from my_ai.az_intent.ppo_v3_pos import (DecodeMismatchError, HOLD_CLS, assert_cpp_engine,
                                                available_classes, class_semantics, step_decision)

        self.torch = torch
        self.masked_log_softmax = masked_log_softmax
        self.available_classes = available_classes
        self.step_decision = step_decision
        self.quantize_board = quantize_board
        self.actor_observation = actor_observation
        self.class_semantics = class_semantics
        self.DecodeMismatchError = DecodeMismatchError
        self.assert_cpp_engine = assert_cpp_engine
        self.HOLD_CLS = int(HOLD_CLS)

        self.policy, self.feat = policy, feat
        self.device = torch.device(getattr(policy, "device", "cpu"))
        # Optional independent position top-1. Class selection remains the frozen
        # E3 class policy above; only its selected spatial action is reranked.
        self.position_net = None
        self.position_ckpt = _env("AZAI_PPO_POSITION_CKPT", "").strip()
        if self.position_ckpt:
            from my_ai.az_intent.ppo_position_future import (FuturePositionNet,
                                                             load_position_checkpoint)
            self.position_ckpt = _resolve(self.position_ckpt)
            self.position_net = load_position_checkpoint(self.position_ckpt, device=self.device)
            self.position_is_future = isinstance(self.position_net, FuturePositionNet)
            _log(f"position_top1=on ckpt={self.position_ckpt} future={self.position_is_future} "
                 f"device={self.device}")
        else:
            self.position_is_future = False
        self.future_input = _future_input_mode(policy)
        if FUTURE_ENV in os.environ:
            _log(f"{FUTURE_ENV}={self.future_input}")
        self.macro = tuple(int(c) for c in macro)
        self.seed, self.player, self.temp = int(seed), int(player), float(temp)
        self.want_stats = policy_stats_dim(policy)
        self.trace, self.log_every = bool(trace), int(log_every)
        self.times_ms: list[float] = []
        self.n_hold = self.n_sent = 0
        # ── **类 logit 偏置**（2026-11-27，`AZAI_LOGIT_BIAS` / `AZAI_MASK_CLASSES`）──────────
        #   `{}`（默认）= 完全关闭 ⇒ `__call__` 里那一段一次都不进 ⇒ 逐位不变。
        self.bias = logit_bias_map()
        self.bias_raw = (f"{BIAS_ENV}={os.environ.get(BIAS_ENV, '')!r} "
                         f"{MASK_ENV}={os.environ.get(MASK_ENV, '')!r}")
        self.n_bias_dec = 0            # **生效**的决策数（≥1 个可用类真的被加过量）
        self.bias_cls_avail: dict[int, int] = {}   # 类 → 该偏置生效时可用的决策数
        self.bias_hit: dict[int, int] = {}         # 类 → 被加过量（计入 avail）的次数
        self.bias_sel: dict[int, int] = {}         # 类 → **实际被选中**的次数
        self.dec_extra = _env("AZAI_PPO_DEC_LOG_EXTRA", "0") not in ("", "0")

        self.dec_fh = None
        if dec_log_dir:
            out = Path(dec_log_dir)
            if not out.is_absolute():
                out = Path(MVS.REPO_ROOT) / out
            out.mkdir(parents=True, exist_ok=True)
            self.dec_path = str(out / f"dec_seed{self.seed:05d}_p{self.player}.jsonl")
            self.dec_fh = open(self.dec_path, "w", encoding="utf-8")
            self.dec_fh.write(json.dumps({
                "tag": "header", "engine": None, "ckpt": _env("AZAI_PPO_CKPT", ""),
                "seed": self.seed, "player": self.player, "temp": self.temp,
                "pos_source": _env("AZAI_PPO_POS_SOURCE", "catalog"),
                "device": str(self.device)}, ensure_ascii=False) + "\n")
            self.dec_fh.flush()

    def close(self) -> None:
        if self.dec_fh is not None:
            self.dec_fh.close()
            self.dec_fh = None

    # ---- 采样：temp=0 ⇒ argmax（确定）；temp>0 ⇒ 固定种子采样（可复现） ----
    def _apply_class_bias(self, logits, av):
        """把 `self.bias` 加进 logits（**只加在本决策可用的类上**），返回新的 logits。

        口径（与任务书一致）：
          * `av` = `available_classes()` 的结果（**现有的**合法性/可用性判定，不自己发明）；
          * 只有在 `av` 里出现的类才被加偏置 ⇒ 不可用的类**照旧**被掩成 `-inf`，
            偏置**不可能**凭空造出一个可选的类；
          * 计数：`n_bias_dec`（本决策 ≥1 个类被加过）、`bias_cls_avail[类]`（该类可用且被加过的次数）。
        """
        avail_cls = {int(c) for _m, c in av}
        idx_of = {int(c): i for i, c in enumerate(self.macro)}
        touched = 0
        out = logits.clone()                # 不改策略输出（只在开了偏置时才走到这里）
        flat = out.view(-1)
        for cls, delta in self.bias.items():
            c = int(cls)
            if c not in avail_cls:          # 不可用 ⇒ 偏置不生效（可用性判定照旧）
                continue
            i = idx_of.get(c)
            if i is None:                   # 该类不在本 ckpt 的类槽位表里（正常不会发生）
                continue
            flat[i] = flat[i] + float(delta)
            self.bias_cls_avail[c] = int(self.bias_cls_avail.get(c, 0)) + 1
            self.bias_hit[c] = int(self.bias_hit.get(c, 0)) + 1
            touched += 1
        if touched:
            self.n_bias_dec += 1
        return out

    def _pick(self, logp, avail_mask) -> int:
        torch = self.torch
        if self.temp <= 0.0:
            return int(torch.argmax(logp))
        h = hashlib.sha256(f"ppov3|{self.seed}|{self.player}|{STATS['dec_n']}".encode()).digest()
        gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(h[:8], "big"))
        probs = torch.where(torch.as_tensor(avail_mask, dtype=torch.bool).to(self.device),
                            logp.exp(), torch.zeros_like(logp))
        probs = probs / probs.sum().clamp(min=1e-12)
        return int(torch.multinomial(probs.cpu(), 1, generator=gen))

    def _position_top1(self, state, cls: int, board: np.ndarray):
        """Score only actual legal positions for the selected class; return its op."""
        from my_ai.az_intent.ppo_position_train import legal_position_ops
        candidates = legal_position_ops(state, self.player, int(cls))
        if not candidates:
            raise self.DecodeMismatchError(f"available class {cls} has no legal position")
        mask = np.zeros((19, 19), dtype=np.bool_)
        for x, y in candidates:
            mask[x, y] = True
        # The position trainer receives board_in after an fp16 round trip.
        board16 = np.asarray(board).astype(np.float16).astype(np.float32)
        board_t = self.torch.from_numpy(board16)[None].to(self.device)
        with self.torch.inference_mode():
            if self.position_is_future:
                from my_ai.az_intent.ppo_position_future import future_inputs
                future = future_inputs(state, self.player)
                args = [self.torch.from_numpy(future["future_board"])[None].to(
                            self.device, dtype=self.torch.float32),
                        self.torch.from_numpy(future["future_stats"])[None].to(
                            self.device, dtype=self.torch.float32),
                        self.torch.from_numpy(future["future_valid"])[None].to(self.device)]
                logits = self.position_net(board_t, *args)["action_map"][0, int(cls)]
            else:
                logits = self.position_net(board_t)["action_map"][0, int(cls)]
        legal = self.torch.from_numpy(mask).to(self.device)
        cell = int(logits.masked_fill(~legal, -self.torch.inf).reshape(-1).argmax().item())
        xy = (cell // 19, cell % 19)
        chosen = candidates[xy]
        return chosen, xy, len(candidates)

    @staticmethod
    def _chosen_position(op):
        from my_ai.az_intent.ppo_v3_pos import _op_to_pos
        return _op_to_pos(op)

    def __call__(self, state) -> list:
        """一个决策点 ⇒ `[]`（HOLD）或 `[Operation]`。**任何异常都退化成 HOLD**（fail-closed）。"""
        torch = self.torch
        t0 = time.perf_counter()
        n_dec = int(STATS["dec_n"])
        av: list = []
        cls, m_id, op, snap = -1, -1, None, None
        try:
            av = self.available_classes(state, self.player, macro=self.macro)
            obs = self.feat.encode_observation(state, self.player, np.zeros(96))
            board = np.asarray(obs["board"], dtype=np.float32)
            stats = np.asarray(obs["stats"], dtype=np.float32)
            board_forward = board
            if self.policy.arch == "hybrid":
                _board_stored, board_forward = self.quantize_board(
                board, getattr(self.policy, "board_dtype", "fp32"))
            if stats.shape[0] != self.want_stats:
                raise RuntimeError(
                    f"obs stats 维度 {stats.shape[0]} ≠ 策略期望 {self.want_stats}"
                    f"（`AZAI_FEAT_FIREABLE` 开着？PPO v3 训练口径是 42 维）")
            m_dim = len(self.macro)
            avail_mask = np.zeros(m_dim, dtype=bool)
            for m_id_, _c in av:
                avail_mask[int(m_id_)] = True
            if not avail_mask.any():
                raise AssertionError(f"可用集为空（HOLD 恒在，不该发生）：player={self.player}")
            with torch.no_grad():
                model_obs = self.actor_observation(
                    self.policy, state, self.player, self.feat, board_forward, stats,
                    device=self.device, batched=False)
                logits = self.policy(_future_input(model_obs, self.future_input))
                # **类 logit 偏置**（默认 `self.bias` 为空 ⇒ 这一行都不执行 ⇒ 逐位不变）。
                #   位置：logits 已算出、`masked_log_softmax` **之前** ⇒ 偏置只是加数，
                #   不可用的类仍被掩成 -inf（**不会**因为偏置变成可选的）。
                if self.bias:
                    logits = self._apply_class_bias(logits, av)
                logp = self.masked_log_softmax(
                    logits.view(1, -1),
                    torch.from_numpy(avail_mask).view(1, -1).to(self.device))[0]
                m_id = self._pick(logp, avail_mask)
            cls = int(self.macro[m_id])
            # **偏置生效的读数**（默认 `self.bias` 为空 ⇒ 一次都不进）：该类被选中的次数。
            if self.bias and cls in self.bias:
                self.bias_sel[cls] = int(self.bias_sel.get(cls, 0)) + 1
            # 位置层：**只给被采到的类**算一次；内含 B3 守卫（类不在可用集 / decode 不出 ⇒ 抛）
            if self.position_net is not None and 0 <= cls <= 20:
                chosen, xy, n_legal = self._position_top1(state, cls, board_forward)
                op, snap = self.step_decision(
                    state, self.player, cls, av=av, macro=self.macro,
                    pos_fn=lambda *_: self._chosen_position(chosen))
                if self._chosen_position(op) != self._chosen_position(chosen):
                    raise RuntimeError(f"position decode mismatch: selected={xy} op={op}")
                if self.trace:
                    _log(f"position_top1 cls={cls} xy={xy} legal={n_legal} "
                         f"ckpt={self.position_ckpt}")
            else:
                op, snap = self.step_decision(state, self.player, cls, av=av, macro=self.macro)
            if op is not None and not state.can_apply_operation(int(self.player), op):
                # 理论上 `step_decision` 已保证；这里是"发出去之前"的最后一道复核
                STATS["illegal_self"] += 1
                _log(f"🛡️ 类 {cls}（{self.class_semantics(cls)}）的 op 复核失败 ⇒ 本回合 HOLD；"
                     f"op={(int(op.op_type), int(op.arg0), int(op.arg1))} round={STATS['rounds']}")
                op = None
        except self.DecodeMismatchError as exc:
            STATS["decode_fail"] += 1
            _log(f"⚠️ 类解码失败 ⇒ 本回合 HOLD（round={STATS['rounds']} dec={n_dec}）：{exc}")
            op = None
        except Exception as exc:                       # noqa: BLE001 —— 评测绝不能因为一类 bug 中断整局
            STATS["error_hold"] += 1
            import traceback
            _log(f"!! 决策异常 ⇒ 本回合 HOLD（round={STATS['rounds']} dec={n_dec}）："
                 f"{type(exc).__name__}: {exc}")
            sys.stderr.write(traceback.format_exc())
            op = None
        ops = [] if op is None else [op]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        STATS["dec_n"] = n_dec + 1
        STATS["dec_times"].append(dt_ms)
        if ops:
            self.n_sent += 1
            STATS["sent_ops"] += 1
        else:
            self.n_hold += 1
            STATS["hold"] += 1
        if 0 <= cls < 24:
            STATS["class_hist"][cls] += 1

        if self.dec_fh is not None:
            rec = {"tag": "dec", "dec": n_dec, "round": int(getattr(state, "round_index", -1)),
                   "seat": self.player, "cls": cls, "navail": len(av), "ms": round(dt_ms, 3),
                   "op": (None if op is None else (int(op.op_type), int(op.arg0), int(op.arg1))),
                   "engine": STATS["engine"]}
            if self.dec_extra:
                # `AZAI_PPO_DEC_LOG_EXTRA=1`（默认 0 ⇒ 文件一个字节都不变）：
                #   `coins` = 本决策时**我方**金币（"金币 ≥ 200 的决策占比"要用）；
                #   `cls_avail` = 本决策可用类号列表（判"该 L2 类到底可不可用"要用）。
                try:
                    rec["coins"] = int(state.coins[int(self.player)])
                except Exception:                     # noqa: BLE001
                    rec["coins"] = -1
                rec["cls_avail"] = sorted({int(c) for _m, c in av})
                if self.bias:
                    rec["bias_on"] = sorted(int(c) for c in self.bias
                                            if int(c) in {int(c2) for _m2, c2 in av})
            self.dec_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.dec_fh.flush()

        if self.trace:
            _log(f"round={STATS['rounds']} dec={n_dec} cls={cls}"
                 f"（{self.class_semantics(cls) if 0 <= cls < 24 else '?'}）n_avail={len(av)} "
                 f"{dt_ms:.1f}ms ops={[(int(o.op_type), int(o.arg0), int(o.arg1)) for o in ops]}")
        if self.log_every > 0 and (n_dec + 1) % self.log_every == 0:
            self._log_periodic()
        return ops

    def bias_stats(self) -> dict:
        """偏置读数（**每局**打印；默认偏置为空 ⇒ 全部 0 / 空 dict，日志里一眼看得出"没开"）。"""
        return {"bias": bias_desc(self.bias), "raw": self.bias_raw,
                "applied_decisions": int(self.n_bias_dec),
                "cls_avail": {str(k): int(v) for k, v in sorted(self.bias_cls_avail.items())},
                "cls_bias_hit": {str(k): int(v) for k, v in sorted(self.bias_hit.items())},
                "cls_selected": {str(k): int(v) for k, v in sorted(self.bias_sel.items())}}

    def bias_line(self) -> str:
        """一行 `[bias]` 日志：`forced_bias=<生效决策数>` + 每类"被加过多少次 / 被选多少次"。"""
        st = self.bias_stats()          # 注意：里面的键是 **str**（JSON 安全）⇒ 下面取数也用 str
        per = " ".join(f"{c}:avail{st['cls_avail'].get(str(c), 0)}"
                       f"/sel{st['cls_selected'].get(str(c), 0)}"
                       for c in sorted({int(k) for k in list(st['cls_avail']) + list(st['cls_selected'])}))
        return (f"[bias] seed={STATS['seed']} seat={STATS['player']} bias={st['bias']} "
                f"forced_bias={st['applied_decisions']}（生效决策数） dec={STATS['dec_n']} "
                f"每类可用/被选: {per or '<无>'} class_hist="
                f"{{{', '.join(f'{i}:{v}' for i, v in enumerate(STATS['class_hist']) if v)}}}")

    def _log_periodic(self) -> None:
        """对局中周期读数（**必须**：bridge 拿到终局就 TerminateProcess，收尾报告常被砍掉）。"""
        dt = STATS["dec_times"]
        if not dt:
            return
        _log(f"⏱️ 决策耗时 p50={_pct(dt, 0.50) / 1000.0:.2f}s p95={_pct(dt, 0.95) / 1000.0:.2f}s "
             f"max={max(dt) / 1000.0:.2f}s n={len(dt)}")
        _log("非法操作自检: " + ILLEGAL_STATS.summary(int(STATS["seed"]), False))
        # 偏置读数**对局中**周期打印（只在开了偏置时打一行；默认零日志）
        if self.bias:
            _log(self.bias_line())


# ─── 4. 主循环（**照抄** `az_bridge_ai.main` 的时序） ──────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PPO v3 · SDK 协议适配器（纯网络策略 + 规则位置）")
    ap.add_argument("--ckpt", default="", help="覆盖 AZAI_PPO_CKPT")
    ap.add_argument("--temp", type=float, default=None, help="覆盖 AZAI_PPO_TEMP（0 = argmax）")
    ap.add_argument("--pos-source", default="", help="覆盖 AZAI_PPO_POS_SOURCE（catalog|s1hp）")
    ap.add_argument("--device", default="", help="覆盖 AZAI_PPO_DEVICE（默认 cpu）")
    args, _rest = ap.parse_known_args(argv)

    import torch

    torch.set_num_threads(int(_env("AZAI_PPO_TORCH_THREADS", "1")))    # 纪律：单线程
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                     # noqa: BLE001 —— 不是 TextIOWrapper 就跳过
            pass

    io = ProtocolIO()
    init = io.recv_line()
    if init is None:
        _log("!! 没有收到 init 行就 EOF 了")
        return 1
    player, seed = (int(x) for x in init.split())
    STATS["seed"], STATS["player"] = int(seed), int(player)

    # ⚠️ 位置层来源必须在**任何** `ppo_v3_pos` 调用之前写进环境（`pos_source()` 每次现读）
    pos_src = (args.pos_source or _env("AZAI_PPO_POS_SOURCE", "catalog")).strip()
    if pos_src not in ("catalog", "s1hp", "adaptive_flat"):
        _log(f"!! AZAI_PPO_POS_SOURCE={pos_src!r} 不认识（catalog|s1hp|adaptive_flat）")
        return 2
    os.environ["AZAI_PPO_V3_POS_SOURCE"] = pos_src
    if pos_src == "adaptive_flat":
        from my_ai.az_intent.ppo_v3_pos import set_random_game_seed
        set_random_game_seed(seed)
    STATS["pos_source"] = pos_src
    temp = float(args.temp if args.temp is not None else _env("AZAI_PPO_TEMP", "0"))
    STATS["temp"] = temp
    device = (args.device or _env("AZAI_PPO_DEVICE", "cpu")).strip() or "cpu"
    ckpt = args.ckpt or _env("AZAI_PPO_CKPT", "")
    if not ckpt:
        _log("!! 必须设 AZAI_PPO_CKPT 指向 PPO 的 ckpt（ppo_v3_ckpt/1）")
        return 2
    ckpt = _resolve(ckpt)

    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.ppo_v3_pos import assert_cpp_engine, engine_tag

    t0 = time.perf_counter()
    policy, meta = load_policy_from_ckpt(ckpt, device=device)
    feat = default_feat()
    _log(f"init: player={player} seed={seed} pid={os.getpid()} ckpt={ckpt} "
         f"iter={meta['iter']} train_scope={meta['train_scope']} "
         f"head_stats={meta['head_stats']} device={meta['device']} "
         f"temp={temp:g} pos_source={pos_src} 加载 {time.perf_counter() - t0:.1f}s")
    # 偏置配置**启动就打**（"配了不生效"是本仓库的高频事故；这里让它在第一行日志里可见）
    _bias_cfg = logit_bias_map()
    _log(f"{BIAS_ENV}={os.environ.get(BIAS_ENV, '')!r} {MASK_ENV}={os.environ.get(MASK_ENV, '')!r}"
         f" ⇒ logit_bias={bias_desc(_bias_cfg)}"
         f"（{'关：决策路径逐位不变' if not _bias_cfg else '只加在可用类上，可用性判定照旧'}）")

    # ── 影子局面：与**裁判**同类的 C++ facade、同 seed ⇒ 按构造同步 ──
    facade = GameState.initial(seed=int(seed),
                               cold_handle_rule_illegal=bool(getattr(MVS, "COLD_ILLEGAL", False)))
    assert_cpp_engine(facade, what="SDK 适配器建局")     # **正确性红线**（硬 raise，无逃生口）
    STATS["engine"] = engine_tag(facade)
    _log(f"engine={STATS['engine']}（assert_cpp_engine 已过）")

    decider = PpoDecider(policy, feat, policy.macro_classes, seed=int(seed), player=int(player),
                         temp=temp, dec_log_dir=_env("AZAI_PPO_DEC_LOG", ""),
                         trace=bool(int(_env("AZAI_PPO_TRACE", "0"))),
                         log_every=int(_env("AZAI_PPO_LOG_EVERY", "25")))

    def _legal_check(pl: int, ops: list, tag: str) -> list:
        """**只读**逐条合法性自检（与 `match_via_sdk` 判题同一个检查器），只记日志/计数。"""
        if not ops:
            return []
        try:
            return MVS.check_ops(facade, int(pl), ops, ILLEGAL_STATS, seed=int(seed),
                                 round_index=int(STATS["rounds"]), tag=str(tag), cold=False,
                                 log=_log)
        except Exception as exc:              # noqa: BLE001 —— 检查器坏了也不能影响对局
            _log(f"⚠️ 合法性自检异常（忽略）: {type(exc).__name__}: {exc}")
            return []

    def _apply(pl: int, ops: list, tag: str) -> None:
        _legal_check(pl, ops, tag)
        facade.apply_operation_list(int(pl), ops)

    try:
        while not facade.terminal:
            if int(player) == 0:
                self_ops = decider(facade)
                io.send_ops(self_ops)
                _apply(0, self_ops, "decide_final")
                opp = io.recv_ops()
                if opp is None:
                    break
                _apply(1, opp, "opponent")
            else:
                opp = io.recv_ops()
                if opp is None:
                    break
                _apply(0, opp, "opponent")
                self_ops = decider(facade)
                io.send_ops(self_ops)
                _apply(1, self_ops, "decide_final")

            # ---- 回合结束：收"推进后"的局面文本，并与影子状态对拍 ----
            facade.advance_round()
            expected = state_to_text(facade)
            n_expect = len(expected.split("\n")) - 1      # 末尾的 "" 不算一行
            got: list[str] = []
            eof = False
            for _ in range(n_expect):
                ln = io.recv_line()
                if ln is None:
                    eof = True
                    break
                got.append(ln)
            if eof:
                break
            STATS["rounds"] += 1
            if "\n".join(got) + "\n" != expected:
                STATS["mismatch"] += 1
                if STATS["mismatch"] <= 3:
                    gl, el = got, expected.split("\n")[:-1]
                    _log(f"!! 第 {STATS['rounds']} 回合局面文本对拍不一致"
                         f"（mismatch #{STATS['mismatch']}）")
                    for i in range(max(len(gl), len(el))):
                        a = gl[i] if i < len(gl) else "<缺>"
                        b = el[i] if i < len(el) else "<缺>"
                        if a != b:
                            _log(f"   line{i}: 收到={a!r}  影子={b!r}")
            if decider.trace:
                _log(f"round={STATS['rounds']} hp={[b.hp for b in facade.bases]} "
                     f"coins={list(facade.coins)} towers={len(facade.towers)} "
                     f"mismatch={STATS['mismatch']}")
    except BrokenPipeError:
        _log("bridge 关掉了管道（正常收尾）")
    except Exception as exc:                      # noqa: BLE001
        import traceback
        _log(f"!! EXC {type(exc).__name__}: {exc}")
        sys.stderr.write(traceback.format_exc())
        decider.close()
        return 1

    summary = _finish(facade, decider, ckpt, meta)
    decider.close()
    _write_summary(summary)
    return 0


def _finish(facade, decider: PpoDecider, ckpt: str, meta: dict) -> dict:
    """收尾读数（**在"结束"之前打**：bridge 拿到终局就 TerminateProcess 我们）。"""
    dt = STATS["dec_times"]
    hist = {int(i): int(v) for i, v in enumerate(STATS["class_hist"]) if v}
    summary = {
        "seed": int(STATS["seed"]), "player": int(STATS["player"]),
        "rounds": int(STATS["rounds"]), "decisions": int(STATS["dec_n"]),
        "engine": STATS["engine"], "ckpt": ckpt, "iter": meta.get("iter"),
        "train_scope": meta.get("train_scope"), "head_stats": meta.get("head_stats"),
        "pos_source": STATS["pos_source"], "temp": STATS["temp"], "device": meta.get("device"),
        "terminal": bool(facade.terminal),
        "hp": [int(b.hp) for b in facade.bases],
        "mismatch": int(STATS["mismatch"]),
        "illegal_total": int(ILLEGAL_STATS.total), "illegal_checked": int(ILLEGAL_STATS.checked),
        "illegal_self": int(STATS["illegal_self"]), "decode_fail": int(STATS["decode_fail"]),
        "error_hold": int(STATS["error_hold"]),
        "hold": int(STATS["hold"]), "hold_pct": (100.0 * STATS["hold"] / max(1, STATS["dec_n"])),
        "sent_ops": int(STATS["sent_ops"]), "class_hist": hist,
        "p50_ms": (_pct(dt, 0.50) if dt else float("nan")),
        "p95_ms": (_pct(dt, 0.95) if dt else float("nan")),
        "max_ms": (max(dt) if dt else float("nan")),
        "logit_bias": bias_desc(getattr(decider, "bias", {})),
        "bias_stats": (decider.bias_stats() if hasattr(decider, "bias_stats") else {}),
    }
    _log(f"⏱️ 决策耗时 p50={summary['p50_ms'] / 1000.0:.2f}s "
         f"p95={summary['p95_ms'] / 1000.0:.2f}s max={summary['max_ms'] / 1000.0:.2f}s "
         f"n={summary['decisions']}")
    _log("非法操作自检汇总: " + ILLEGAL_STATS.summary(int(STATS["seed"]), False))
    # 偏置生效证据（**每局一行**；默认偏置关 ⇒ `bias=<off> forced_bias=0`，不会误导）
    if hasattr(decider, "bias_line"):
        _log(decider.bias_line())
    _log(f"结束: rounds={summary['rounds']} terminal={summary['terminal']} "
         f"hp={summary['hp']} mismatch={summary['mismatch']} "
         f"illegal={STATS['illegal_self']} illegal_total={ILLEGAL_STATS.total} "
         f"hit_checked={ILLEGAL_STATS.checked} hold={summary['hold']}"
         f"({summary['hold_pct']:.1f}%) decode_fail={STATS['decode_fail']} "
         f"error_hold={STATS['error_hold']} class_hist={hist} engine={STATS['engine']}")
    _log("[summary] " + json.dumps(summary, ensure_ascii=False))
    return summary


def _write_summary(summary: dict) -> None:
    path = _env("AZAI_PPO_SUMMARY", "")
    if not path:
        return
    try:
        p = Path(path)
        if not p.is_absolute():
            p = Path(MVS.REPO_ROOT) / p
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False)
    except Exception as exc:                  # noqa: BLE001
        _log(f"⚠️ 写 summary 失败（不影响对局）：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
