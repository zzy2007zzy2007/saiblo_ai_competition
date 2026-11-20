"""M25 平局规则 A/B 的**挑战臂包装**：设好 `AZAI_PPO_POS_TIEBREAK` 再把控制权交给 `ppo_bridge_ai`。

为什么需要它（而不是直接用 env）：镜像 A/B 里**两个座位都是我们的桥**，而
`code/test_match/_m20_ppo_vs_external.sh` 只有**一套** `PPO_ENV`（同一份 env 传给 ai0/ai1）
⇒ 想在同一个对局里让 A 用 `mid`、B 用 `minx`，只能把开关**烘进各自的启动文件**。

用法（见 `docs/ppo_v3_pos_tiebreak_20261120.md` §A/B）：

```bash
AZAI_M25_RULE=mid AZAI_BRIDGE=code/test_match/_m25_tie_arm.py \
AZAI_OPP_BRIDGE=code/test_match/ppo_bridge_ai.py \
AZAI_PPO_CKPT=... AZAI_PPO_POS_SOURCE=s1hp \
TAG=M25_TB_MID OPP=mirror SEEDS="..." JOBS=4 \
  bash code/test_match/_m20_ppo_vs_external.sh
```

* `AZAI_M25_RULE` ∈ `minx|mid|maxcov|nearant|band`（默认 `mid`）；
  `minx` = 现役 ⇒ 本包装退化成"原样跑桥"（可当自检）。
* ⚠️ `band` 目前**只有探针里有**（`_pos_tie_stats.band_best`），`AZAI_PPO_POS_TIEBREAK` 还不认它；
  要用它得先在 `ppo_bridge_ai.TIEBREAK_MODES` 里加实现（会在报告里标注）。

只做两件事：**写 env** + `runpy` 跑桥（桥自己的协议流保护/影子局面同步一行不动）。
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def main() -> None:
    rule = os.environ.get("AZAI_M25_RULE", "mid").strip().lower()
    os.environ["AZAI_PPO_POS_TIEBREAK"] = rule
    # `AZAI_PPO_OVERLAY` 不用显式设：桥里只要 `POS_TIEBREAK != minx` 就**隐式**装 overlay
    os.environ.setdefault("AZAI_PPO_OVERLAY_LOG", "")
    sys.stderr.write(f"[m25-tie-arm] rule={rule} ⇒ AZAI_PPO_POS_TIEBREAK={rule}\n")
    sys.stderr.flush()
    runpy.run_path(str(_HERE / "ppo_bridge_ai.py"), run_name="__main__")


if __name__ == "__main__":
    main()
