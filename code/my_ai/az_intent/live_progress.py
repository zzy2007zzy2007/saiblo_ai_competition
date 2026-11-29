"""采样阶段的「实时进度」旁路文件：`<run>/live.json`。

用途：一个 iter 的 rollout 要 1~2 分钟，这期间 `train.jsonl` 还没写、日志也是静的 ⇒
看板只能干等。这里在**每完成一块就覆盖一次**很小的 JSON，看板读它就能显示
`本轮采样 12/32 局 · 已 1m08s · 剩约 40s`。

约定
----
* **只写旁路、绝不参与训练**：所有异常一律吞掉（写不进去就当没有），不要因为"画进度"把训练搞挂。
* **原子替换**（先写 `.tmp` 再 `os.replace`）⇒ 读方永远看不到半个文件。
* 字段：`phase`（`rollout` / `assemble` / `update` / `idle`）、`iter`、`done`、`total`、
  `elapsed_s`、`eta_s`、`decisions`、`ts`（epoch 秒）。
* 粒度取决于采集器怎么切 job：位置模式是**每局**一条，动作类模式是**每个 worker 块**一条
  （`n_chunk = min(workers, 局数)`，8 workers ⇒ 32 局每 iter 有 8 次更新）。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def write(path: str | Path | None, **kw: Any) -> None:
    """覆盖写 `live.json`（原子；失败静默）。"""
    if not path:
        return
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        kw.setdefault("ts", time.time())
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:                                        # noqa: BLE001  绝不打断训练
        pass


def clear(path: str | Path | None) -> None:
    """删掉 `live.json`（例如训练结束时）。失败静默。"""
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:                                        # noqa: BLE001
        pass


class Tracker:
    """一个 iter 的进度累加器：`on_chunk(局数, 决策数)` 每次完成一块就更新文件。

    用法（采集器里）::

        tr = Tracker(live_path, iter=it, total=len(seeds))
        for res in ...:
            tr.advance(len(res["stats"]), len(res["rows"]))
        tr.finish()        # phase="assemble"
    """

    def __init__(self, path: str | Path | None, *, iter: int | None = None,
                 total: int | None = None, phase: str = "rollout") -> None:
        self.path = path
        self.iter = iter
        self.total = int(total) if total else None
        self.done = 0
        self.decisions = 0
        self.t0 = time.perf_counter()
        self.phase = phase
        self._push()

    def advance(self, games: int = 1, decisions: int = 0) -> None:
        self.done += int(games)
        self.decisions += int(decisions)
        self._push()

    def finish(self, phase: str = "assemble") -> None:
        self.phase = phase
        self._push()

    def _push(self) -> None:
        if not self.path:
            return
        el = max(0.0, time.perf_counter() - self.t0)
        eta = None
        if self.total and self.done > 0 and self.done < self.total:
            eta = el * (self.total - self.done) / self.done
        write(self.path, phase=self.phase, iter=self.iter, done=self.done,
              total=self.total, elapsed_s=round(el, 1),
              eta_s=(round(eta, 1) if eta is not None else None),
              decisions=self.decisions)
