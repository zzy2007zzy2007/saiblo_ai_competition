"""来源自动发现 + 实例管理。

`pkgutil.iter_modules(__path__)` 把 `code/dash/sources/` 下所有**不以 `_` 开头**的模块 import 一遍
（`base.py` 除外），模块里的 `@register` 会自动登记。⇒ **加一个文件就多一个来源，主程序不改**。
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
import threading
import traceback

from .sources import base as sbase
from .sources.base import (BaseSource, Card, Param, Series, Source, Table, Text,  # noqa: F401
                           register, registered, clear_registry)

REPO = sbase.REPO

__all__ = ["Card", "Table", "Series", "Text", "Param", "Source", "BaseSource", "register",
           "all_sources", "get", "payload", "discover", "load_errors", "warnings"]

_INSTANCES: dict[str, object] = {}
_LOADED = False
_ERRORS: list[str] = []


def load_errors() -> list[str]:
    """import 失败的来源模块（页面上会显示，别静默吞掉）。"""
    return list(_ERRORS)


def discover(force: bool = False) -> None:
    """import 所有来源模块（幂等）。单个模块炸了不影响别的来源。"""
    global _LOADED
    if _LOADED and not force:
        return
    from . import sources as pkg  # noqa: PLC0415  （相对 import：包名是 `dash` 还是 `code.dash` 都成立）
    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        full = f"{pkg.__name__}.{mod.name}"
        try:
            importlib.import_module(full)
        except Exception:                                        # noqa: BLE001
            _ERRORS.append(f"{full}:\n{traceback.format_exc(limit=3)}")
    _LOADED = True


def _check(cls: type) -> list[str]:
    """协议体检：缺方法只警告（页面照样能开），name/title/order 缺了才真报错。"""
    warn: list[str] = []
    for meth in ("cards", "tables", "series", "raw_paths"):
        if not callable(getattr(cls, meth, None)):
            warn.append(f"{cls.__name__} 缺少 {meth}()")
    for attr in ("name", "title", "order"):
        if not hasattr(cls, attr):
            warn.append(f"{cls.__name__} 缺少属性 {attr}")
    return warn


_warnings: list[str] = []


def warnings() -> list[str]:
    return list(_warnings)


def all_sources() -> list[object]:
    """所有来源实例，按 `order`（然后 title）排序。"""
    discover()
    for name, cls in registered().items():
        if name not in _INSTANCES:
            for w in _check(cls):
                _warnings.append(w)
            try:
                _INSTANCES[name] = cls()
            except Exception as exc:                             # noqa: BLE001
                _ERRORS.append(f"{cls.__module__}.{cls.__name__} 实例化失败: {exc!r}")
    insts = list(_INSTANCES.values())
    insts.sort(key=lambda s: (getattr(s, "order", 100), getattr(s, "title", "")))
    return insts


def get(name: str):
    for s in all_sources():
        if getattr(s, "name", "") == name:
            return s
    return None


def _safe(fn, default):
    try:
        return fn()
    except Exception as exc:                                     # noqa: BLE001
        _ERRORS.append(f"{fn.__qualname__}: {exc!r}")
        return default


#: 每个来源一把可重入锁：`payload()` 会先 `configure(params)` 把参数塞进**共享实例**的
#: `self.p`，再调 `view()/cards()/series()` 读它。server 是多线程的，后台还有 5 s 一次的
#: "预热"线程会拿**空参数**去算同一个实例 ⇒ 不加锁就会串台（网页刚打开时 iframe 偶尔指向
#: "最新的 run"而不是 URL 里指定的那个，就是这个竞态）。锁只按来源分，不同来源之间互不阻塞。
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(name: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lk = _LOCKS.get(name)
        if lk is None:
            lk = _LOCKS[name] = threading.RLock()
        return lk


def payload(name: str, params: dict | None = None, light: bool = False) -> dict:
    """把一个来源渲染成 JSON payload（server 和 --list 共用同一份结构）。

    `light=True`（网页前端在来源有 `view()` 时用）：只算 view/params/notes，跳过
    cards/tables/series —— 有自定义视图时前端根本不显示它们，省得每 5 s 白算一遍。
    """
    src = get(name)
    if src is None:
        return {"ok": False, "error": f"没有这个来源：{name}"}
    with _lock_for(getattr(src, "name", name)):        # 同一来源的"设参数→读参数"必须原子
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        cfg = getattr(src, "configure", None)
        if callable(cfg):
            _safe(lambda: cfg(params), None)

        view = str(_safe(src.view, "") or "")
        paras = _safe(src.params, []) or []
        skip = bool(light and view)
        cards = [] if skip else (_safe(src.cards, []) or [])
        tables = [] if skip else (_safe(src.tables, []) or [])
        # 参数默认值补上（前端 select 要显示当前选中项；--list 也一样）
        cur = dict(params)
        for p in paras:
            if p.name not in cur and p.default:
                cur[p.name] = str(p.default)
        return {
            "ok": True,
            "name": getattr(src, "name", name),
            "title": getattr(src, "title", name),
            "order": getattr(src, "order", 100),
            "cards": [c.to_dict() for c in cards],
            "tables": [t.to_dict() for t in tables],
            "series": [] if skip else [s.to_dict() for s in _safe(src.series, []) or []],
            "texts": [] if skip else [t.to_dict() for t in (_safe(src.texts, []) or [])],
            "view": view,
            "paths": [] if skip else [str(p) for p in (_safe(src.raw_paths, []) or [])],
            "notes": [str(n) for n in (_safe(src.notes, []) or [])],
            "params": [p.to_dict() for p in paras],
            "params_value": cur,
            "errors": load_errors()[-5:],
            "warnings": warnings()[-10:],
            "server_ts": __import__("time").time(),
        }
