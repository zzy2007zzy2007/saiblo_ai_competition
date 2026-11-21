"""文件读取缓存：**所有**磁盘读取都按 `(path, mtime, size)` 去重。

这个仓库里 `training_history/progress/` 有 430 个目录、`match_results/ladder_logs/` 有 144 个
TAG / 2600+ 个逐局日志、`docs/` 有 460 个 md —— 每次刷新全读一遍是不可接受的（页面 5 s 刷一次）。
所以：

* `cached(kind, path, loader)`：命中条件 = 同一路径且 `st_mtime_ns/size` 都没变 ⇒ 直接用上次的解析结果；
* `dir_listing(path, ttl)`：目录列表（名字 + mtime 排序）带 TTL，避免每 5 s 对 430 个目录重新 stat；
* 大文件只读尾巴（`tail_bytes`），逐局日志的 `RESULT` 行只在最后 64 KB 里找。

线程安全：一把 `RLock`；后台预热线程和 HTTP handler 线程会同时读。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

_LOCK = threading.RLock()
_CACHE: dict[tuple[str, str], tuple[tuple[int, int], Any]] = {}
_DIR_TTL = 3.0
_DIR_CACHE: dict[str, tuple[float, list[tuple[str, float]]]] = {}
_ENTRY_CACHE: dict[str, tuple[float, list[dict]]] = {}
_MEMO: dict[str, tuple[float, Any]] = {}
_STATS = {"hit": 0, "miss": 0, "dir_hit": 0, "dir_miss": 0, "memo_hit": 0}


def stats() -> dict:
    with _LOCK:
        out = dict(_STATS)
    total = out["hit"] + out["miss"]
    out["hit_rate"] = round(out["hit"] / total, 3) if total else None
    out["entries"] = len(_CACHE)
    return out


def reset() -> None:
    with _LOCK:
        _CACHE.clear()
        _DIR_CACHE.clear()
        _ENTRY_CACHE.clear()
        _MEMO.clear()
        for k in _STATS:
            _STATS[k] = 0


def cached(kind: str, path: Path | str, loader: Callable[[Path], Any]) -> Any:
    """按 (mtime, size) 缓存 `loader(path)` 的结果。文件不存在 / 读失败 ⇒ None。"""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size)
    key = (kind, str(p))
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] == sig:
            _STATS["hit"] += 1
            return hit[1]
    val = loader(p)
    with _LOCK:
        _CACHE[key] = (sig, val)
        _STATS["miss"] += 1
        if len(_CACHE) > 20000:                      # 兜底，别无限涨
            for k in list(_CACHE)[:5000]:
                _CACHE.pop(k, None)
    return val


def dir_listing(path: Path | str, ttl: float = _DIR_TTL) -> list[tuple[str, float]]:
    """目录下**子目录**的 [(name, mtime)]，mtime 倒序，带 TTL 缓存。"""
    key = str(Path(path))
    now = time.time()
    with _LOCK:
        hit = _DIR_CACHE.get(key)
        if hit is not None and now - hit[0] < ttl:
            _STATS["dir_hit"] += 1
            return hit[1]
    out: list[tuple[str, float]] = []
    try:
        with __import__("os").scandir(key) as it:
            for e in it:
                try:
                    if not e.is_dir():
                        continue
                    out.append((e.name, e.stat().st_mtime))
                except OSError:
                    continue
    except OSError:
        out = []
    out.sort(key=lambda x: x[1], reverse=True)
    with _LOCK:
        _DIR_CACHE[key] = (now, out)
        _STATS["dir_miss"] += 1
    return out


def dir_entries(path: Path | str, ttl: float = _DIR_TTL) -> list[dict]:
    """目录下所有条目 [{name, path, mtime, size, is_dir}]，mtime 倒序，带 TTL 缓存。

    用 `os.scandir`：目录项的类型/时间戳在一次 scandir 里就拿到了，不用再逐个 `stat`
    （`match_results/` 顶层有几千个条目，逐个 `Path.is_file()` 会慢到 100 ms+）。
    """
    key = str(Path(path))
    now = time.time()
    with _LOCK:
        hit = _ENTRY_CACHE.get(key)
        if hit is not None and now - hit[0] < ttl:
            _STATS["dir_hit"] += 1
            return hit[1]
    out: list[dict] = []
    try:
        with __import__("os").scandir(key) as it:
            for e in it:
                try:
                    st = e.stat()
                    out.append({"name": e.name, "path": e.path, "mtime": st.st_mtime,
                                "ctime": st.st_ctime, "size": st.st_size, "is_dir": e.is_dir()})
                except OSError:
                    continue
    except OSError:
        out = []
    out.sort(key=lambda x: x["mtime"], reverse=True)
    with _LOCK:
        _ENTRY_CACHE[key] = (now, out)
        _STATS["dir_miss"] += 1
    return out


def list_files(path: Path | str, suffix: str = "", ttl: float = _DIR_TTL) -> list[dict]:
    """目录下的**文件**（可按后缀过滤），mtime 倒序。"""
    return [e for e in dir_entries(path, ttl) if not e["is_dir"] and e["name"].endswith(suffix)]


def count_files(path: Path | str, suffix: str = "", ttl: float = _DIR_TTL) -> int:
    return len(list_files(path, suffix, ttl))


def memo(key: str, ttl: float, loader: Callable[[], Any]) -> Any:
    """纯内存 TTL 缓存：给"一次计算要遍历几百个文件"的聚合函数用（例如解析 experiment_log.md）。"""
    now = time.time()
    with _LOCK:
        hit = _MEMO.get(key)
        if hit is not None and now - hit[0] < ttl:
            _STATS["memo_hit"] += 1
            return hit[1]
    val = loader()
    with _LOCK:
        _MEMO[key] = (now, val)
    return val


# --------------------------------------------------------------------------- loaders
def load_text(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def load_jsonl(path: Path) -> list[dict]:
    """逐行 JSON（正在写的最后一行可能不完整 ⇒ 跳过坏行，不抛）。"""
    rows: list[dict] = []
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows


def tail_bytes(path: Path, n: int = 65536) -> str:
    """文件尾部 n 字节（大日志不用整份读）。"""
    p = Path(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as fh:
            fh.seek(max(0, size - n))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def tail_lines(path: Path, n: int = 4, back: int = 65536) -> list[str]:
    """文件最后 n 行非空行（az_progress 那种几十 KB 的逐回合日志只要最后一行）。"""
    txt = tail_bytes(path, back)
    if not txt:
        return []
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    return lines[-n:]


def get_text_cached(path: Path) -> str | None:
    return cached("text", path, load_text)


def get_json_cached(path: Path) -> Any:
    return cached("json", path, load_json)


def get_jsonl_cached(path: Path) -> list[dict]:
    return cached("jsonl", path, load_jsonl) or []
