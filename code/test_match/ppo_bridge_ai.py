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
"""
from __future__ import annotations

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
    return PPO.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
