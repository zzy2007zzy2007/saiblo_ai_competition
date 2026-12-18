"""数据源的**协议 + 数据结构 + 注册装饰器**（这是"数据源可扩展接口"的全部契约）。

加一个新来源就三步：
    1. 新建 `code/dash/sources/xxx.py`；
    2. 写一个类（继承 `BaseSource` 或自己实现这 5 个方法），填 `name / title / order`；
    3. 文件末尾 `@register` 你的类。

主程序（`registry.py` / `server.py` / `dash.py`）用 `pkgutil.iter_modules` 自动发现，**不需要改任何一行**。

必须实现的 5 个方法（就是页面上"每个来源至少提供"的那 4 件事 + 原始路径）：

    cards()      -> list[Card]     概览卡片（"正在跑"的用 state="running"）
    tables()     -> list[Table]    表格（前端负责排序/翻页/筛选）
    series()     -> list[Series]   曲线（前端画内联 SVG）
    raw_paths()  -> list[str]      底层文件路径（让用户能去 grep / 复制）

可选的扩展钩子（都有默认实现，按需覆盖）：

    params()  -> list[Param]   来源自己的下拉选择器（例如"选哪个 TAG"），前端渲染成 <select>
    notes()   -> list[str]     页面底部的小字口径提示（悬浮/脚注）
    texts()   -> list[Text]    纯文本块（markdown 原文渲染用）
    view()    -> str           自定义整块视图（HTML）。返回非空时**页面上只渲染这块**，
                               由来源自己负责布局（例：PPO 直接把原版 `check_progress_web`
                               的 canvas 面板用 iframe 嵌进来）。`--list` 仍用 cards/tables/series。
    configure(params: dict)    主程序把 `?p_xxx=yyy` 传进来（覆盖后自己从 self.p 里读）

约定：所有方法都是**只读**、不要去改仓库里的数据；返回的数值/字符串由 `to_dict()` 统一做
JSON 安全清洗（NaN/inf -> None、bool -> 0/1）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

#: 仓库根（`code/dash/sources/base.py` -> repo）
REPO = Path(__file__).resolve().parents[3]

STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_STALE = "stale"
#: 比 stale 轻一档：最近 2~10 分钟没写入 ⇒ "可能卡住"（黄色）。见 `_common.activity_state()`
STATE_WARN = "warn"


def _clean(v: Any) -> Any:
    """JSON 安全的标量：NaN/inf -> None，bool -> 0/1，其余原样（数字压一下精度）。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v if abs(v) < 2 ** 53 else str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return round(v, 6)
    if isinstance(v, str):
        return v
    return str(v)


@dataclass
class Card:
    """概览卡片：`state` 决定左边那条色条 —— running(绿) / done(灰) / stale(黄)。"""

    title: str
    value: str
    sub: str = ""
    state: str = STATE_DONE
    href: str = ""

    def to_dict(self) -> dict:
        return {"title": str(self.title), "value": _clean(self.value), "sub": str(self.sub or ""),
                "state": (self.state if self.state in (STATE_RUNNING, STATE_DONE, STATE_STALE, STATE_WARN)
                          else STATE_DONE),
                "href": str(self.href or "")}


@dataclass
class Table:
    """表格。前端负责排序（点表头）/ 每页 50 行 / 客户端正则筛选。

    `raw` 可选：和 `rows` 等长的底层文件路径列表（点行尾的"路径"按钮能直接看文件）。
    """

    columns: list[str]
    rows: list[list]
    title: str = ""
    note: str | None = None
    raw: list[str] | None = None
    #: 行可点的"详情"钩子（可选）。目前只有 `"ladder"`：点一行 → 前端 `openLadderDetail(row[0])`
    #: 调 `/api/ladder_detail?tag=…` 看该批次的 status.txt + 逐局进度日志。空 = 行不可点。
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "title": str(self.title or ""),
            "columns": [str(c) for c in self.columns],
            "rows": [[_clean(c) for c in row] for row in self.rows],
            "note": None if self.note is None else str(self.note),
            "raw": None if self.raw is None else [str(r) for r in self.raw],
            "detail": str(self.detail or ""),
        }


@dataclass
class Series:
    """一条曲线。`x` 可以是数字（iter/时间戳）或字符串（日期），前端两种都能画。"""

    name: str
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    unit: str = ""
    title: str = ""
    kind: str = "line"          # line | bar
    note: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": str(self.name), "title": str(self.title or self.name),
            "x": [_clean(v) for v in self.x], "y": [_clean(v) for v in self.y],
            "unit": str(self.unit or ""), "kind": self.kind if self.kind in ("line", "bar") else "line",
            "note": None if self.note is None else str(self.note),
        }


@dataclass
class Text:
    """纯文本块（`<pre>` 渲染）。markdown 不解析，只做转义后原样显示——够用了。"""

    title: str
    body: str
    note: str | None = None

    def to_dict(self) -> dict:
        return {"title": str(self.title), "body": str(self.body),
                "note": None if self.note is None else str(self.note)}


@dataclass
class Param:
    """来源自己的下拉选择器（可选钩子）。`options` 是 [(value, label), ...]。"""

    name: str
    label: str
    options: list = field(default_factory=list)
    default: str = ""

    def to_dict(self) -> dict:
        return {"name": str(self.name), "label": str(self.label), "default": str(self.default or ""),
                "options": [{"value": str(v), "label": str(lab)} for v, lab in self.options]}


@runtime_checkable
class Source(Protocol):
    """来源协议（typing 层面）。运行时用的是 `registry.py` 里的 `_check()`，不依赖 isinstance。"""

    name: str        # URL slug（/api/source?name=<name>）
    title: str       # 侧栏显示名
    order: int       # 侧栏排序（小的在前）

    def cards(self) -> list[Card]: ...
    def tables(self) -> list[Table]: ...
    def series(self) -> list[Series]: ...
    def raw_paths(self) -> list[str]: ...


class BaseSource:
    """方便用的基类：五个方法给空实现，可选钩子给默认值。继承它就行。"""

    name: str = ""
    title: str = ""
    order: int = 100

    def __init__(self) -> None:
        self.p: dict[str, str] = {}          # 当前请求的 params（?p_xxx=yyy）

    # ---- 必须实现（这里给空，避免半成品来源让整页 500）----
    def cards(self) -> list[Card]:
        return []

    def tables(self) -> list[Table]:
        return []

    def series(self) -> list[Series]:
        return []

    def raw_paths(self) -> list[str]:
        return []

    # ---- 可选钩子 ----
    def params(self) -> list[Param]:
        return []

    def notes(self) -> list[str]:
        return []

    def texts(self) -> list[Text]:
        return []

    def view(self) -> str:
        """自定义整块视图（HTML 字符串）。返回非空则页面上**只**渲染它（`--list` 不受影响）。"""
        return ""

    def configure(self, params: dict) -> None:
        """主程序在每个请求前调用（params 是 `?p_xxx` 剥掉前缀后的 dict）。"""
        self.p = dict(params or {})


# --------------------------------------------------------------------------- 注册表
_REGISTRY: dict[str, type] = {}


def register(cls: type) -> type:
    """类装饰器：把来源登记进全局表。`name` 必须唯一且非空。"""
    name = getattr(cls, "name", "") or ""
    if not name:
        raise ValueError(f"{cls.__module__}.{cls.__name__}: 来源必须定义非空的 name")
    if not getattr(cls, "title", ""):
        cls.title = name
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"来源 name 重复：{name}（{_REGISTRY[name]} vs {cls}）")
    _REGISTRY[name] = cls
    return cls


def registered() -> dict[str, type]:
    """已登记的 {name: class}（拷贝）。"""
    return dict(_REGISTRY)


def clear_registry() -> None:
    """只给测试用（验证"加一个文件就多一个来源"）。"""
    _REGISTRY.clear()
