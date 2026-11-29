"""一次性：从 buffer 直接数逐类 `n_avail`（给 A1 的判据①一个**同 init 的 p=0 基线**）。

用法： python code/_tmp_l2_from_buf.py <buf.pt> [...]
"""
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent import ppo_v3_collect as C                          # noqa: E402
from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT                      # noqa: E402

L1 = (1, 5, 9)
L2 = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)

for p in sys.argv[1:]:
    b = C.load_buffer(p)
    c = b.tensors()
    av = c["avail_mask"].numpy()
    mid = c["macro_id"].numpy()
    na = av.sum(0)
    nc = np.bincount(mid, minlength=24)
    n_games = len(np.unique(c["game_id"].numpy()))
    print(f"{p}: {len(b)} 决策 / {n_games} 局")
    print(f"  L2 n_avail 合计 = {int(na[list(L2)].sum())}；逐类 "
          + " ".join(f"{x}:{CLASS_SHORT[x]}={int(na[x])}" for x in L2))
    print(f"  L1 n_avail: " + " ".join(f"{x}:{CLASS_SHORT[x]}={int(na[x])}" for x in L1)
          + f"；HOLD%={100.0 * nc[23] / len(b):.2f}")
    print("  L2 n_chosen 合计 = " + str(int(nc[list(L2)].sum())))
