"""采样阶段的「实时进度」旁路文件：`<run>/live.json`。

用途：一个 iter 的 rollout 要 1~2 分钟（位置模式能到 5 分钟），这期间 `train.jsonl` 还没写、
日志也是静的 ⇒ 看板只能干等。这里在**每完成一块就覆盖一次**很小的 JSON，看板读它就能显示
`本轮采样 12/32 局 · 已 1m08s · 剩约 40s`。

约定
----
* **只写旁路、绝不参与训练**：所有异常一律吞掉（写不进去就当没有），不要因为"画进度"把训练搞挂。
* **原子替换**（先写唯一临时文件再 `os.replace`）⇒ 读方永远看不到半个文件；
  临时名带 pid + 计数，**心跳线程与主循环并发写也不会互相踩**。
* **心跳**：`Tracker` 起一个 daemon 线程，每 `beat_s`（默认 10 s）重写一次当前状态（只刷新
  `elapsed_s`/`ts`）。为什么需要它：进度只在"一块打局完成"时才前进，而一块可能要 1~3 分钟
  （64 局 / 8 workers、每局 40 s ⇒ 一块 4 局 ≈ 160 s）⇒ 没有心跳的话，看板那条"最后一小时没更新
  就当作没有"的判定会把卡片藏起来又冒出来（用户实测到的"闪一下不见了、过会又出现"）。
* 字段：`phase`（`rollout` / `assemble` / `update` / `idle`）、`iter`、`done`、`total`、
  `elapsed_s`、`eta_s`、`decisions`、`ts`（epoch 秒）。
* 粒度取决于采集器怎么切 job：位置模式是**每局**一条，动作类模式是**每个 worker 块**一条。
"""
from __future__ import annotations

import itertools
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_SEQ = itertools.count()


def write(path: str | Path | None, **kw: Any) -> None:
    """覆盖写 `live.json`（原子；失败静默）。"""
    if not path:
        return
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        kw.setdefault("ts", time.time())
        tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{next(_SEQ)}")
        tmp.write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:                                        # noqa: BLE001  绝不打断训练
        pass


def clear(path: str | Path | None) -> None:
    """删掉 `live.json`（训练开始/结束）。失败静默。"""
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:                                        # noqa: BLE001
        pass


class Tracker:
    """一个 iter 的进度累加器：`advance(局数, 决策数)` 每次完成一块就更新文件。

    用法（采集器里）::

        tr = Tracker(live_path, iter=it, total=len(seeds))
        for res in ...:
            tr.advance(len(res["stats"]), len(res["rows"]))
        tr.finish("assemble")          # 写 phase=assemble 并停掉心跳
    """

    def __init__(self, path: str | Path | None, *, iter: int | None = None,
                 total: int | None = None, phase: str = "rollout",
                 beat_s: float = 10.0) -> None:
        self.path = path
        self.iter = iter
        self.total = int(total) if total else None
        self.done = 0
        self.decisions = 0
        self.t0 = time.perf_counter()
        self.phase = phase
        self.beat_s = float(beat_s)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self._push()
        if self.path:
            self._th = threading.Thread(target=self._beat, name="live-progress-beat",
                                        daemon=True)
            self._th.start()

    # -- 心跳 ----------------------------------------------------------------
    def _beat(self) -> None:
        while not self._stop.wait(self.beat_s):
            self._push()                       # 只刷新 elapsed/ts，done 不变

    def _push(self) -> None:
        if not self.path:
            return
        with self._lock:
            el = max(0.0, time.perf_counter() - self.t0)
            eta = None
            if self.total and self.done > 0 and self.done < self.total:
                eta = el * (self.total - self.done) / self.done
            write(self.path, phase=self.phase, iter=self.iter, done=self.done,
                  total=self.total, elapsed_s=round(el, 1),
                  eta_s=(round(eta, 1) if eta is not None else None),
                  decisions=self.decisions)

    # -- 对外 ----------------------------------------------------------------
    def advance(self, games: int = 1, decisions: int = 0) -> None:
        with self._lock:
            self.done += int(games)
            self.decisions += int(decisions)
        self._push()

    def finish(self, phase: str = "assemble") -> None:
        self.phase = phase
        self._stop.set()                       # 先停心跳，再写最后一次（顺序反了会被心跳覆盖）
        if self._th is not None:
            self._th.join(timeout=2.0)
        self._push()

    def close(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)
