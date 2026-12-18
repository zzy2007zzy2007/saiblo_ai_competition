"""各来源共用的路径常量 + 解析器（下划线开头 ⇒ 不会被注册表当成来源）。

这里放的全部是**只读解析**：status.txt / 逐局 RESULT 行 / az_progress 尾巴 / H2H json /
train.jsonl 尾巴 / experiment_log.md。所有落盘读取都过 `dash.cache`，按 (mtime,size) 缓存。

### 口径（踩过坑的地方，页面上会再提示一遍）
* **不要用 `status.txt` 里的 `W=/L=` 判胜负**：自对弈（我方 vs 我方）批次里它按"座位名"统计，
  对 AI0 的胜负不一定成立 —— 历史上把 62.5% 报成 25% 就是这类错。
  正确规则：`ai0_label = p1_label if token.endswith("r") else p0_label`；`AI0 赢 ⇔ winner == ai0_label`。
* **只有 `verdict=engine` 才算有效局**（真正的引擎判胜负）；`hp_tiebreak / draw / timeout /
  aborted / illegal_strict` 单列，别混进胜率。
* `base_hp` 是 **`(P0, P1)` 顺序**，不是"(我方, 敌方)"。
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .. import cache
from .base import REPO

HIST = REPO / "training_history"
PROGRESS = HIST / "progress"
RUNS_DIR = HIST / "runs"
LADDER = REPO / "match_results" / "ladder_logs"
MRES = REPO / "match_results"
DOCS = REPO / "docs"
EXP_LOG = DOCS / "experiment_log.md"

#: "正在跑"判定：文件最近一次写入在这么多秒内 ⇒ running
RUNNING_FAST_S = 120
#: 超过这个还没写入 ⇒ 不再算 running（只标"空闲"）；2~10 分钟之间标"可能卡住"
RUNNING_WINDOW_S = 600

VALID_VERDICTS = ("engine",)
INVALID_VERDICTS = ("hp_tiebreak", "draw", "timeout", "aborted", "illegal_strict")

_KV = re.compile(r"([^\s=]+)=(\S+)")
_DUR = re.compile(r"([0-9]+(?:\.[0-9]+)?)([smh])")
_RUNLOG_TOKENS = re.compile(r"tokens=\[([^\]]*)\]")
#: progress 目录名常带 `_20261120_203813` 时间后缀，但 ladder_logs 里的 TAG 目录没有
_DIR_TS = re.compile(r"_\d{8}_\d{6}$")

# `code/` 上 sys.path（`check_progress` / `check_progress_web` 都在那一层，别重写一份公式）
_CODE = REPO / "code"
if str(_CODE) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_CODE))

#: 升级类按**目标塔型**分组（basic = 0 级）：目标塔型 < 10 = **L1**（类 1/5/9 = HEAVY/QUICK/MORTAR），
#: ≥ 10 = **L2**（类 2/3/4/6/7/8/10/11/12/14/15）。
#: **类 13 是歧义类，单列、不计入 L1/L2**：24 类空间里没有 `BASIC→PRODUCER` 的独立通道，
#: `ppo_v3_pos.tower_type_to_class()` 用 `m.setdefault(PRODUCER, 13)` 把 `PRODUCER(4)` 也映射成 13
#: ⇒ 同一类号既可能是 `basic→PRODUCER`（L1，60 金）也可能是 `PRODUCER→PRODUCER_+`（L2，200 金）。
#:
#: **两个数据源口径不同**：训练侧 `class_hist` 只有类号 ⇒ 必然带一个"混合"列；
#: 对局日志的 `UPGRADE_TOWER(tower_id, child_type)` 里 `child_type` 直接可判等级 ⇒ 不需要混合列。
#: 2026-11-21 起 `train.jsonl` 另记 `upg_trans_hist`（`(父塔型, 子塔型)` 直方图）⇒ 新 run 可精确拆开。
#: 依据：`Ant-Game/README.md` 塔表 + `SDK/utils/constants.py: TOWER_UPGRADE_TREE`
#: + `SDK/backend/model.py: Tower.level`；口径的**唯一权威定义**在 `code/check_progress_web.py`
#: 的 `UPGRADE1_CLASSES / UPGRADE2_CLASSES / AMBIG_CLASSES`。
try:                                                      # noqa: SIM105
    import check_progress_web as _cpw                      # noqa: E402
    UPG1_CLASSES = tuple(_cpw.UPGRADE1_CLASSES)
    UPG2_CLASSES = tuple(_cpw.UPGRADE2_CLASSES)
    AMBIG_CLASSES = tuple(_cpw.AMBIG_CLASSES)
    OTHER_CLASSES = tuple(_cpw.OTHER_CLASSES)
except Exception:                                         # noqa: BLE001
    UPG1_CLASSES = (1, 5, 9)
    UPG2_CLASSES = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
    AMBIG_CLASSES = (13,)
    OTHER_CLASSES = (18, 19, 20, 21, 22)


# --------------------------------------------------------------------------- 小工具
def rel(p: Path | str) -> str:
    """仓库相对路径（纯字符串运算，不做 resolve —— 几千次调用时 `Path.resolve()` 能吃掉 100 ms）。"""
    try:
        return Path(os.path.relpath(str(p), str(REPO))).as_posix()
    except (ValueError, OSError):
        return str(p)


def age_of(path: Path | str) -> float | None:
    try:
        return time.time() - Path(path).stat().st_mtime
    except OSError:
        return None


def mtime_of(path: Path | str) -> float | None:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def activity_state(age: float | None) -> str:
    """按"最后一次写入有多久"给状态：**running(≤2min) / warn(2~10min，可能卡住) / stale(>10min)**。"""
    if age is None:
        return "stale"
    if age <= RUNNING_FAST_S:
        return "running"
    return "warn" if age <= RUNNING_WINDOW_S else "stale"


def state_from_age(age: float | None, done: bool = False) -> str:
    if done:
        return "done"
    return activity_state(age)


def fmt_dur(sec: float | None) -> str:
    if sec is None or sec != sec or sec < 0:
        return "—"
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    if sec < 86400:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    return f"{sec // 86400}d{(sec % 86400) // 3600:02d}h"


def fmt_age(sec: float | None) -> str:
    if sec is None:
        return "—"
    if sec < 60:
        return f"{int(sec)}s 前"
    if sec < 3600:
        return f"{int(sec // 60)} 分钟前"
    if sec < 86400:
        return f"{sec / 3600:.1f} 小时前"
    return f"{sec / 86400:.1f} 天前"


def fmt_ts(ts: float | None, fmt: str = "%m-%d %H:%M") -> str:
    if not ts:
        return "—"
    return time.strftime(fmt, time.localtime(ts))


def fmt_eta(sec: float | None) -> str:
    """ETA 文字：剩余时长 + 预计完成时刻。"""
    if sec is None or sec != sec or sec <= 0 or sec > 10 * 86400:
        return "—"
    done = time.strftime("%H:%M", time.localtime(time.time() + sec))
    return f"{fmt_dur(sec)}（约 {done}）"


def short(s, n: int = 60) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _num(v, default=0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if f == f else default


# --------------------------------------------------------------------------- status.txt
def parse_status(path: Path) -> dict | None:
    """`training_history/progress/<TAG>/status.txt`：

        tag=M32...  total=16  done=16  W=4 L=12  无效=0
        now=21:36:30  elapsed=58.3m  eta=0.0m
        最近完成: 13 负 hp=(10, 10) (512 回合)

    ⚠️ 这里读出来的 `W/L` 只用于**对照显示**（同名槽里的 `status_w/status_l`），不当真；
    真正的胜负由逐局 `RESULT` 行重算（见 `ladder_games()`）。
    """
    txt = cache.get_text_cached(path)
    if not txt:
        return None
    out: dict = {"tag": "", "dir": path.parent.name, "status_path": str(path),
                 "status_mtime": mtime_of(path), "status_age_s": age_of(path),
                 "total": None, "done": None, "status_w": None, "status_l": None,
                 "invalid": None, "elapsed_s": None, "eta_s": None, "recent": []}
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return out
    for k, v in _KV.findall(lines[0]):
        if k == "tag":
            out["tag"] = v
        elif k == "total":
            out["total"] = int(_num(v))
        elif k == "done":
            out["done"] = int(_num(v))
        elif k in ("W",):
            out["status_w"] = int(_num(v))
        elif k in ("L",):
            out["status_l"] = int(_num(v))
        elif k in ("无效", "invalid", "bad"):
            out["invalid"] = int(_num(v))
    if len(lines) > 1:
        for k, v in _KV.findall(lines[1]):
            if k == "now":
                out["now"] = v
            elif k == "elapsed":
                out["elapsed_s"] = _parse_dur(v)
            elif k == "eta":
                out["eta_s"] = _parse_dur(v)
    for ln in lines[2:]:
        if ln.startswith("最近完成") or ln.startswith("最近"):
            out["recent"].append(ln)
    total = out.get("total") or 0
    done = out.get("done") or 0
    out["inflight"] = max(0, total - done)
    # 刚写完的 status.txt 就算"在跑"：刚启动的批次第一行可能还没有 total/done
    out["running"] = bool((out.get("status_age_s") or 1e9) <= RUNNING_WINDOW_S
                          and (not total or done < total))
    return out


def status_state(st: dict) -> str:
    """一批次的人话状态（配合 2 分钟/10 分钟两个阈值）：

    已完成 / 运行中（≤2min 有写入）/ 可能卡住（2~10min）/ 空闲（>10min）/ 无进度行
    """
    total, done = st.get("total"), st.get("done")
    if total and done is not None and done >= total:
        return "已完成"
    age = st.get("last_write_age_s")
    if age is None:
        return "无进度行"
    if age <= RUNNING_FAST_S:
        return "运行中"
    if age <= RUNNING_WINDOW_S:
        return "可能卡住"
    return "空闲"

def _parse_dur(tok: str) -> float | None:
    m = _DUR.fullmatch(tok.strip())
    if not m:
        return None
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0}[m.group(2)]
    return float(m.group(1)) * mult


# --------------------------------------------------------------------------- 逐局日志
def parse_result_tail(path: Path) -> dict | None:
    """只读逐局日志的最后 64 KB，找 `RESULT ...` 行并解析成 dict。"""
    tail = cache.tail_bytes(Path(path), 65536)
    hit = None
    for line in tail.splitlines():
        if line.strip().startswith("RESULT "):
            hit = line.strip()
    if hit is None:
        return None
    out: dict = {"result_line": hit}
    for k, v in _KV.findall(hit):
        out[k] = v
    hp = out.get("base_hp")
    if isinstance(hp, str) and "," in hp:
        try:
            out["hp_pair"] = [int(x) for x in hp.split(",")[:2]]
        except ValueError:
            out["hp_pair"] = None
    return out


def ai0_label_for(token: str, p0: str | None, p1: str | None) -> str | None:
    """座位约定：token 以 `r` 结尾 ⇒ AI0 坐 p1 位；否则 AI0 坐 p0 位。"""
    if token.endswith("r"):
        return p1
    return p0


def ai0_seat_for(token: str) -> int:
    """token → **被测方（AI0）** 的座位 0/1。两套 token 约定都要认：

    * ladder 批次：token 以 `r` 结尾 ⇒ AI0 坐 P1，否则坐 P0（同 `ai0_label_for`）；
    * 换座 A/B 批次（`ab_search_modes.py --paired-sides`，进度文件带 `DSH_PROGRESS_SUFFIX=_p0/_p1`）：
      后缀就是 **flat = A 臂（被测试/挑战臂）** 的座位，AI0 也按 A 臂算 ⇒ `_p1` 坐 P1、`_p0` 坐 P0。
      （文件名 e.g. `az_progress_seed9895500_<tag>_p1.txt` → token `9895500_p1`）

    只认 `_p1` / `_p0` 结尾；其它 token 退回到 ladder 的 `r` 规则。
    """
    t = str(token or "")
    if t.endswith("_p1"):
        return 1
    if t.endswith("_p0"):
        return 0
    return 1 if t.endswith("r") else 0


def verdict_bucket(verdict: str | None) -> str:
    if verdict in VALID_VERDICTS:
        return "有效"
    if verdict is None:
        return "无RESULT"
    return "无效"


def az_progress_tail(path: Path) -> dict | None:
    """逐回合进度文件（`az_progress_seed<tok>.txt`）的最后一行 ⇒ 当前回合 / HP。"""
    lines = cache.tail_lines(Path(path), 1, 4096)
    if not lines:
        return None
    last = lines[-1]
    out: dict = {"round": None, "hp0": None, "hp1": None, "terminal": False,
                 "winner": None, "rounds": None, "hp": None, "raw": short(last, 100)}
    if last.startswith("terminal"):
        out["terminal"] = True
        m = re.search(r"winner=(\d+)", last)
        out["winner"] = int(m.group(1)) if m else None
        m = re.search(r"rounds=(\d+)", last)
        out["rounds"] = int(m.group(1)) if m else None
        m = re.search(r"hp=\[(\d+),\s*(\d+)\]", last)
        out["hp"] = [int(m.group(1)), int(m.group(2))] if m else None
        return out
    m = re.search(r"round=(\d+)", last)
    if m:
        out["round"] = int(m.group(1))
    m = re.search(r"HP0=(\d+)", last)
    if m:
        out["hp0"] = int(m.group(1))
    m = re.search(r"HP1=(\d+)", last)
    if m:
        out["hp1"] = int(m.group(1))
    return out


def _tokens_from_run_log(tag: str) -> tuple[list[str] | None, str]:
    """`match_results/ladder_logs/<TAG>/_run.log` 里的 `tokens=[...]` ⇒ 这一批实际要跑哪些 token。"""
    p = LADDER / tag / "_run.log"
    if not p.is_file():
        return None, ""
    txt = cache.get_text_cached(p) or ""
    m = _RUNLOG_TOKENS.search(txt)
    if not m:
        return None, ""
    toks = [t.strip().strip("'\"") for t in m.group(1).split(",")]
    toks = [t for t in toks if t]
    return (toks, "_run.log") if toks else (None, "")


def _max_rounds(tag: str) -> int | None:
    """`[bridge] max_rounds=512`（在逐局日志的表头）⇒ 估算 ETA 用的"一局最多多少回合"。"""
    d = LADDER / tag
    if not d.is_dir():
        return None
    for e in cache.list_files(d, ".log", ttl=5.0)[:3]:
        head = cache.cached("loghead", Path(e["path"]), lambda p: _read_head(p, 4096)) or ""
        m = re.search(r"max_rounds=(\d+)", head)
        if m:
            return int(m.group(1))
    return None


def az_summary(progress_dir: Path | str, tag: str = "") -> dict:
    """**没有 `status.txt` 的批次**：从 `az_progress_seed*.txt` 反推进度。

    * `total`：优先 `ladder_logs/<TAG>/_run.log` 的 `tokens=[...]`；没有就退化成
      "目录里出现过的 az_progress 文件数"（并给出 `tokens_source="files"`，UI 上要标注）；
    * `done`  = 最后一行是 `terminal winner=...` 的局数；
    * `inflight` = 有 `round=` 但没有 terminal 的局数；
    * `eta`   ≈ 已完成局的平均墙钟（文件 mtime − 创建时间 ctime）× 剩余波次 / 并行数。
    """
    d = Path(progress_dir)
    mine = [e for e in cache.list_files(d, ".txt", ttl=1.0)
            if e["name"].startswith("az_progress_seed")]
    games = []
    for e in mine:
        p = Path(e["path"])
        g = cache.cached("azgame", p, az_progress_tail) or {}
        tok = e["name"][len("az_progress_seed"):-len(".txt")]
        games.append({
            "token": tok, "path": str(p), "mtime": e["mtime"], "ctime": e.get("ctime"),
            "terminal": bool(g.get("terminal")), "round": g.get("round"),
            "rounds": g.get("rounds"), "winner": g.get("winner"), "hp": g.get("hp"),
            "elapsed_s": (e["mtime"] - e["ctime"]) if e.get("ctime") else None,
        })
    done = [g for g in games if g["terminal"]]
    inflight = [g for g in games if not g["terminal"]]
    tokens, src = _tokens_from_run_log(tag) if tag else (None, "")
    total = len(tokens) if tokens else len(games)
    if tokens:
        known = set(tokens)
        unseen = [t for t in tokens if t not in {g["token"] for g in games}]
    else:
        known, unseen = set(), []
    el = [g["elapsed_s"] for g in done if g["elapsed_s"] and g["elapsed_s"] > 0]
    avg_s = (sum(el) / len(el)) if el else None
    jobs = max(1, len(inflight) or len(games) or 1)
    remain = max(0, total - len(done))
    rounds_live = [g["round"] for g in inflight if g.get("round") is not None]
    round_max = max(rounds_live) if rounds_live else None
    round_target = _max_rounds(tag) if tag else None
    eta_s = None
    if avg_s and remain:
        import math
        eta_s = avg_s * math.ceil(remain / jobs)
    elif round_max and round_target and round_target > round_max:
        # 还没跑完任何一局：用"每回合墙钟 × 剩余回合"估（比按局数估靠谱）
        per_round = [((g["elapsed_s"] or 0) / max(1, (g["round"] or 0) + 1))
                     for g in inflight if g.get("elapsed_s") and g.get("round")]
        if per_round:
            eta_s = (sum(per_round) / len(per_round)) * (round_target - round_max)
    return {
        "n_files": len(games), "total": total, "done": len(done), "inflight": len(inflight),
        "tokens": tokens, "tokens_source": src or ("files" if games else ""),
        "not_started": len(unseen), "known": len(known),
        "avg_game_s": avg_s, "jobs": jobs, "eta_s": eta_s,
        "round_max": round_max, "round_target": round_target,
        "round_live": rounds_live,
        "last_mtime": max([g["mtime"] for g in games], default=None),
        "games": games,
    }


# --------------------------------------------------------------------------- 批次详情（点批次行）
def progress_dir_for_tag(tag: str) -> Path | None:
    """TAG → `training_history/progress/<dir>`。

    先按 `status_index(40)` 里 status.txt 的 `tag=` 找（和页面上的批次表同口径）；
    找不到再退回目录名 == `<tag>` 或以 `<tag>_` 开头的（同名批次的目录名会带 `_YYYYMMDD_HHMMSS` 后缀），
    取 mtime 最新的那个。
    """
    tag = (tag or "").strip()
    if not tag:
        return None
    try:
        for st in status_index(40):
            if (st.get("tag") or st["dir"]) == tag:
                return PROGRESS / st["dir"]
    except Exception:                                        # noqa: BLE001
        pass
    try:
        cands = [p for p in PROGRESS.iterdir()
                 if p.is_dir() and (p.name == tag or p.name.startswith(tag + "_"))]
    except OSError:
        return None
    if not cands:
        return None
    cands.sort(key=lambda p: mtime_of(p) or 0, reverse=True)
    return cands[0]


def _az_token(name: str, tag: str = "") -> str:
    """`az_progress_seed<..>.txt` 文件名 → 逐局 token（与 `ladder_logs/<tag>/<token>.log` 对齐）。

    例：`az_progress_seed10_c099_runnerup_7_22_20261217.txt` + tag=`c099_…` ⇒ `10`；
        `az_progress_seed8755100_c097_vs_c098_64_8755100_20261216_p0.txt` ⇒ `8755100_p0`。
    """
    tok = name or ""
    if tok.startswith("az_progress_seed"):
        tok = tok[len("az_progress_seed"):]
    if tok.endswith(".txt"):
        tok = tok[:-len(".txt")]
    if tag:
        if tok.endswith("_" + tag):
            tok = tok[: -(len(tag) + 1)]
        elif ("_" + tag + "_") in tok:
            tok = tok.replace("_" + tag + "_", "_", 1)
    return tok


def _az_natkey(s: str):
    """`10` < `10r` < `11` < `8755100_p0` —— 数字前缀按数值排。"""
    m = re.match(r"(\d+)(.*)", s or "")
    return (0, int(m.group(1)), m.group(2)) if m else (1, 0, s or "")


#: `az_progress_seed*.txt` 的逐回合行：`round=14 HP0=50 HP1=50 G0=56 G1=56 P0=[DOWNGRADE(id=1), BUILD(8,2)]    P1=[]`
_AZ_ROUND = re.compile(r"^round=(\d+)\s+HP0=(-?\d+)\s+HP1=(-?\d+)\s+G0=(-?\d+)\s+G1=(-?\d+)\s+"
                       r"P0=\[(.*?)\]\s+P1=\[(.*?)\]\s*$")


def _split_ops(s: str) -> list:
    """`DOWNGRADE(id=1), BUILD(8,2)` → ['DOWNGRADE(id=1)', 'BUILD(8,2)']。
    括号内的逗号**没有空格**（`UPGRADE(id=8,tgt=1)`）⇒ 只在 `, `（**至少一个空格**）后跟字母处切。
    ⚠️ 别写成 `,\\s*`：那会让 `UPGRADE(id=8,tgt=1)` 被切成 `UPGRADE(id=8` + `tgt=1)`（v1.30 的 bug，
    `analyze_az_progress` 数出多余的动作类型 `tgt` 才发现的）。
    """
    s = (s or "").strip()
    if not s:
        return []
    return [x.strip() for x in re.split(r",\s+(?=[A-Za-z_])", s) if x.strip()]


def parse_az_progress(text: str) -> dict:
    """`az_progress_seed*.txt` 的逐回合日志 → 结构化的表（「对局批次详情页」画表用；不再直接显示原文）。

    行：`round=14 HP0=50 HP1=50 G0=56 G1=56 P0=[DOWNGRADE(id=1), BUILD(8,2)]    P1=[]`
    末行（有的话）：`terminal winner=1 hp=[5, 27] rounds=512`
    ⇒ `{rows: [{round, hp0, hp1, g0, g1, p0:[…], p1:[…]}], terminal: {winner, hp, rounds}|None,
        n_rows, bad_lines}`（认不出的行只计数，不丢原文 —— 页面上有「原文」折叠块）。
    """
    rows: list = []
    terminal = None
    bad = 0
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("terminal"):
            hp = re.search(r"hp=\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", ln)
            wr = re.search(r"winner=(-?\d+)", ln)
            rr = re.search(r"rounds=(\d+)", ln)
            terminal = {"winner": int(wr.group(1)) if wr else None,
                        "hp": [int(hp.group(1)), int(hp.group(2))] if hp else None,
                        "rounds": int(rr.group(1)) if rr else None}
            continue
        m = _AZ_ROUND.match(ln)
        if not m:
            bad += 1
            continue
        rows.append({"round": int(m.group(1)), "hp0": int(m.group(2)), "hp1": int(m.group(3)),
                     "g0": int(m.group(4)), "g1": int(m.group(5)),
                     "p0": _split_ops(m.group(6)), "p1": _split_ops(m.group(7))})
    return {"rows": rows, "terminal": terminal, "n_rows": len(rows), "bad_lines": bad}


#: 24 类短名 —— 与 `ppo_v3_pos.CLASS_SHORT` **逐位相同**（0=BUILD_BASIC … 23=HOLD）。
#: dash 是零依赖服务，不 import ppo_v3_pos（它会拉 numpy/torch）⇒ 这里抄一份；改那边要同步。
_AZ_CLASS_SHORT = [
    "BUILD_BASIC", "UP_HEAVY", "UP_HEAVY_PLUS", "UP_ICE", "UP_BEWITCH",
    "UP_QUICK", "UP_QUICK_PLUS", "UP_DOUBLE", "UP_SNIPER", "UP_MORTAR",
    "UP_MORTAR_PLUS", "UP_PULSE", "UP_MISSILE", "UP_PRODUCER_FAST",
    "UP_PRODUCER_SIEGE", "UP_PRODUCER_MEDIC", "DOWNGRADE", "LIGHTNING", "EMP",
    "DEFLECTOR", "EVASION", "UP_BASE_SPEED", "UP_BASE_ANT", "HOLD",
]
#: `UPGRADE(id=..,tgt=T)` 的 tgt（TowerType 值）→ 24 类号。同 `ppo_v3_pos.tower_type_to_class()`
#: （= `CHANNEL_TO_TOWER_TYPE` 的反表 + PRODUCER(4)→13 的歧义归并）。
_AZ_TGT_TO_CLASS = {0: 0, 1: 1, 11: 2, 12: 3, 13: 4, 2: 5, 21: 6, 22: 7, 23: 8,
                    3: 9, 31: 10, 32: 11, 33: 12, 41: 13, 42: 14, 43: 15, 4: 13}
#: 非 UPGRADE 的操作名 → 24 类号（`test_match/progress.fmt_op` 的名字；`az_selfplay._fmt_op` 把基地升级叫
#: UP_SPEED / UP_ANT_HP ⇒ 两种写法都收）
_AZ_OP_CLASS = {"BUILD": 0, "DOWNGRADE": 16, "LIGHTNING": 17, "EMP": 18, "DEFLECTOR": 19,
                "EVASION": 20, "UP_SPEED": 21, "UP_BASE_SPEED": 21,
                "UP_ANT": 22, "UP_ANT_HP": 22, "UP_BASE_ANT": 22, "HOLD": 23}


def _az_op_kind(op: str) -> str:
    """`BUILD(7,8)` → `BUILD`；`UPGRADE(id=8,tgt=1)` → `UPGRADE`。"""
    m = re.match(r"([A-Za-z_]+)", op or "")
    return m.group(1) if m else (str(op or "?")[:24] or "?")


def _az_op_class(op: str) -> int | None:
    """一条操作串 → 24 类号；认不出 ⇒ None（只计数，不猜）。

    UPGRADE 按 `tgt=`（目标塔型）查 `_AZ_TGT_TO_CLASS` ⇒ 与 PPO 的 24 类空间一致
    （tgt=1 HEAVY→1 UP_HEAVY、tgt=23 SNIPER→8、tgt=4 PRODUCER→13）。
    """
    k = _az_op_kind(op)
    if k == "UPGRADE":
        m = re.search(r"tgt=(-?\d+)", op or "")
        return _AZ_TGT_TO_CLASS.get(int(m.group(1))) if m else None
    return _AZ_OP_CLASS.get(k)


def analyze_az_progress(parsed: dict, token: str = "") -> dict | None:
    """一局的逐回合日志（`parse_az_progress` 的输出）→ **实际测试双方**分开的对局分析（详情页「对局分析」用）。

    两方不是座位 P0/P1，而是**实际测试的双方**（座位每局会交换）：
      * `ai0` = AI0（被测方）：座位见 `ai0_seat_for(token)` —— ladder 的 token 以 `r` 结尾 ⇒ 坐 p1，否则 p0；
      换座 A/B 的 token 以 `_p1`/`_p0` 结尾 ⇒ 坐 p1/p0（后缀就是 flat = A 臂 = 被测方的座位）；
      * `opp` = 对手（对面）。
    日志里仍是座位：`P0=[…] P1=[…]` 是该回合座位 0/1 的操作，空 = 没出操作（HOLD）；
    `HP0/HP1` = 座位 0/1 的基地血量，`G0/G1` = 座位 0/1 的金币。返回的每个 dict 按 `ai0` / `opp` 归并，
    `seat_ai0` 记本局 AI0 坐哪（"p0"/"p1"）。

    动作统计按**完整 24 类**（和 PPO 叶子面板的「② 动作分布」同一套类号/类名，类 0..23，零次的也列）：
      * `classes`: 24 条 `{cls, name, ai0, opp}`；
      * 空回合记作 **HOLD（类 23）**；`hold` = 该方空回合数；
      * `ops` = 非 HOLD 操作数；`unknown` = 认不出类的操作数（样例里是 0）；
      * `total_actions` = Σ classes = ops − unknown + hold（**占比的分母**）。
    还带：`n_rounds, round_last, terminal, hp{ai0,opp,diff(=ai0−opp)}, hp_max, hp_min, gold, gold_max`。
    没有任何回合 ⇒ None。
    """
    rows = (parsed or {}).get("rows") or []
    if not rows:
        return None

    def side(s: str) -> dict:
        hp = [int(r["hp" + s]) for r in rows]
        g = [int(r["g" + s]) for r in rows]
        cls = [0] * 24
        ops = hold = unknown = 0
        multi = extra = 0                    # 动作组：一回合出 ≥2 个操作的回合数 / 多出来的操作数
        for r in rows:
            lst = r.get("p" + s) or []
            if not lst:
                hold += 1
                cls[23] += 1                       # 没出操作 = HOLD（类 23）
                continue
            if len(lst) >= 2:
                multi += 1
                extra += len(lst) - 1
            for op in lst:
                ops += 1
                c = _az_op_class(op)
                if c is None:
                    unknown += 1
                else:
                    cls[c] += 1
        return {"hp_last": hp[-1], "hp_max": max(hp), "hp_min": min(hp),
                "g_last": g[-1], "g_max": max(g), "g_min": min(g),
                "classes": cls, "ops": ops, "hold": hold, "unknown": unknown,
                "multi": multi, "extra": extra,
                "total_actions": sum(cls)}

    s0, s1 = side("0"), side("1")
    flip = ai0_seat_for(token) == 1                  # ladder: r 结尾 / 换座 A/B: _p1 结尾 ⇒ AI0 坐 P1
    a, b = (s1, s0) if flip else (s0, s1)          # a = AI0（被测方）, b = 对手
    return {"n_rounds": len(rows), "round_last": int(rows[-1]["round"]),
            "seat_ai0": "p1" if flip else "p0",
            "terminal": (parsed or {}).get("terminal"),
            "hp": {"ai0": a["hp_last"], "opp": b["hp_last"], "diff": a["hp_last"] - b["hp_last"]},
            "hp_max": {"ai0": a["hp_max"], "opp": b["hp_max"]},
            "hp_min": {"ai0": a["hp_min"], "opp": b["hp_min"]},
            "gold": {"ai0": a["g_last"], "opp": b["g_last"]},
            "gold_max": {"ai0": a["g_max"], "opp": b["g_max"]},
            "ops": {"ai0": a["ops"], "opp": b["ops"]},
            "hold": {"ai0": a["hold"], "opp": b["hold"]},
            "unknown": {"ai0": a["unknown"], "opp": b["unknown"]},
            "total_actions": {"ai0": a["total_actions"], "opp": b["total_actions"]},
            "multi_rounds": {"ai0": a["multi"], "opp": b["multi"]},   # 动作组（≥2 操作/回合）的回合数
            "extra_ops": {"ai0": a["extra"], "opp": b["extra"]},      # 动作组多出来的操作数
            "classes": [{"cls": c, "name": _AZ_CLASS_SHORT[c],
                         "ai0": int(a["classes"][c]), "opp": int(b["classes"][c])}
                        for c in range(24)]}


def analyze_az_batch(items: list) -> dict | None:
    """**整个批次**的对局分析（详情页右上「对局分析」的默认口径；用户：对局分析对这个批次的所有对局做）。

    `items`: `[{"token": "19r", "parsed": parse_az_progress(txt)}, …]`（一批 32 个文件，含进行中的）。
    逐局用 `analyze_az_progress(parsed, token)`（**已按实际测试双方归并：AI0 / 对手** —— 座位每局交换），
    再逐局累加 / 取平均：
      * `n_games` / `n_terminal`、`winner{ai0,opp}`（terminal 的 winner 按该局 AI0 的座位归到实际方）；
      * `n_r` = AI0 坐 P1 的局数（ladder: token 以 r 结尾；换座 A/B: `_p1` 结尾），`n_p0` = AI0 坐 P0 的；
      * `rounds_total` / `rounds_avg` / `rounds_max`；
      * `hp{ai0,opp,diff}` = 各局最后一行 HP 的平均（diff = 逐局 (ai0−opp) 的平均）；`hp_max_avg`；`gold` = 平均末金币；
      * `ops` / `hold` / `unknown` / `total_actions` = 各局**求和**；`classes` 24 类求和；
    没有任何局有回合 ⇒ None。
    """
    games = [it for it in (items or []) if (it.get("parsed") or {}).get("rows")]
    if not games:
        return None
    cls0 = [0] * 24
    cls1 = [0] * 24
    tot = {"ai0": 0, "opp": 0}
    ops = {"ai0": 0, "opp": 0}
    hold = {"ai0": 0, "opp": 0}
    unk = {"ai0": 0, "opp": 0}
    rounds = []
    hp0 = []
    hp1 = []
    diff = []
    hpmax0 = []
    hpmax1 = []
    gold0 = []
    gold1 = []
    win = {"ai0": 0, "opp": 0}
    multi = {"ai0": 0, "opp": 0}
    extra = {"ai0": 0, "opp": 0}
    n_r = 0
    n_p0 = 0
    for it in games:
        p = it.get("parsed") or {}
        tok = str(it.get("token") or "")
        a = analyze_az_progress(p, tok)
        if not a:
            continue
        if a.get("seat_ai0") == "p1":
            n_r += 1
        else:
            n_p0 += 1
        rounds.append(a["n_rounds"])
        hp0.append(a["hp"]["ai0"])
        hp1.append(a["hp"]["opp"])
        diff.append(a["hp"]["diff"])
        hpmax0.append(a["hp_max"]["ai0"])
        hpmax1.append(a["hp_max"]["opp"])
        gold0.append(a["gold"]["ai0"])
        gold1.append(a["gold"]["opp"])
        for s in ("ai0", "opp"):
            ops[s] += a["ops"][s]
            hold[s] += a["hold"][s]
            unk[s] += a["unknown"][s]
            tot[s] += a["total_actions"][s]
            multi[s] += a["multi_rounds"][s]
            extra[s] += a["extra_ops"][s]
        for k in a["classes"]:
            cls0[k["cls"]] += k["ai0"]
            cls1[k["cls"]] += k["opp"]
        t = p.get("terminal") or {}
        w = t.get("winner") if t else None
        if w in (0, 1):
            ai0_seat = 1 if a.get("seat_ai0") == "p1" else 0
            if w == ai0_seat:
                win["ai0"] += 1
            else:
                win["opp"] += 1
    n = len(rounds)
    if not n:
        return None
    avg = lambda xs: round(sum(xs) / len(xs), 2)
    return {"n_games": n, "n_terminal": win["ai0"] + win["opp"],
            "winner": win, "n_r": n_r, "n_p0": n_p0,
            "rounds_total": int(sum(rounds)), "rounds_avg": avg(rounds), "rounds_max": max(rounds),
            "hp": {"ai0": avg(hp0), "opp": avg(hp1), "diff": avg(diff)},
            "hp_max_avg": {"ai0": avg(hpmax0), "opp": avg(hpmax1)},
            "gold": {"ai0": avg(gold0), "opp": avg(gold1)},
            "ops": ops, "hold": hold, "unknown": unk, "total_actions": tot,
            "multi_rounds": multi, "extra_ops": extra,
            "classes": [{"cls": c, "name": _AZ_CLASS_SHORT[c], "ai0": int(cls0[c]), "opp": int(cls1[c])}
                        for c in range(24)]}


_ST_RECENT = re.compile(
    r"^最近完成[:：]\s*(\S+)\s+(\S+)\s+hp=\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\((\d+)\s*回合\)")
#: 换座 A/B（`ab_search_modes --paired-sides`）的「最近完成」写法：
#:   `最近完成: seed(9895528, 1) P1 胜 hp=(0, 8) (500 回合)` —— 括号里第 2 个数 = flat(A 臂) 的座位；
#:   P1/胜/负 也是 flat(A=被测方) 视角；hp 仍是 (P0, P1) 座位顺序。
_ST_RECENT_P = re.compile(
    r"^最近完成[:：]\s*seed\(\s*(-?\d+)\s*,\s*(\d+)\s*\)\s+P([01])\s*(胜|负|平)\s+"
    r"hp=\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\((\d+)\s*回合\)")


def parse_status_detail(text: str) -> dict:
    """`status.txt` → 结构化的「总进度 / in-flight 回合 / 最近完成表」（详情页画表用）。

        tag=c099_…  total=32  done=26  W=17 L=9  无效=0  在跑=6 未开始=0
        now=10:44:41  elapsed=64.3m  eta=14.8m
        inflight: 6 局（回合 308, 299, 262, 250, 231, 165）
        最近完成: 19r 胜 hp=(0, 39) (492 回合)

    ⇒ `{pairs: [[k, v(int|str)], …]（第一行，按原顺序）, now, elapsed_s, eta_s,
        inflight_rounds: [int], recent: [{token,result,hp:[p0,p1],rounds}]}`
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    out: dict = {"pairs": [], "now": None, "elapsed_s": None, "eta_s": None,
                 "inflight_rounds": [], "recent": []}
    if not lines:
        return out
    for k, v in _KV.findall(lines[0]):
        out["pairs"].append([k, int(v) if re.fullmatch(r"-?\d+", v) else v])
    if len(lines) > 1:
        for k, v in _KV.findall(lines[1]):
            if k == "now":
                out["now"] = v
            elif k == "elapsed":
                out["elapsed_s"] = _parse_dur(v)
            elif k == "eta":
                out["eta_s"] = _parse_dur(v)
    for ln in lines[2:]:
        if ln.startswith("最近完成"):
            m = _ST_RECENT.match(ln)
            if m:
                out["recent"].append({"token": m.group(1), "result": m.group(2),
                                      "hp": [int(m.group(3)), int(m.group(4))],
                                      "rounds": int(m.group(5))})
            else:
                mp = _ST_RECENT_P.match(ln)
                if mp:                      # 换座 A/B 的 seed(…, side) P1 胜 … 写法
                    out["recent"].append({"token": f"{mp.group(1)}_p{mp.group(2)}",
                                          "result": mp.group(4),
                                          "hp": [int(mp.group(5)), int(mp.group(6))],
                                          "rounds": int(mp.group(7))})
        elif "inflight" in ln.lower() and "回合" in ln:
            out["inflight_rounds"] = [int(x) for x in re.findall(r"\d+", ln.split("回合", 1)[1])]
    return out


def ladder_detail(tag: str, token: str | None = None) -> dict:
    """对局批次的详情（dash「点批次行 → 详情」浮层的数据）。

    * `status`：`status.txt` 原文（`text`）+ `parse_status` 的解析结果（`parsed`；没有 status.txt ⇒ exists=False）
    * `games`：`az_progress_seed*.txt` 的**清单**（每局：token / 行数 / 大小 / mtime / 是否终局 /
      round / rounds / hp / winner / 最后一行）—— 不在这里传正文（26 个文件 ~900 KB 太大）
    * 给了 `token` ⇒ 多带 `log`：那一局进度日志的**全文**（`az_progress_seed*.txt` 的逐回合行）。

    只读；不改任何文件。改动中的文件按 (mtime,size) 缓存，所以跟页面上的数字一致。
    """
    tag = (tag or "").strip()
    if not tag:
        return {"ok": False, "error": "缺少 tag"}
    d = progress_dir_for_tag(tag)
    if d is None or not d.is_dir():
        return {"ok": False, "error": f"找不到批次 {tag} 的 progress 目录（training_history/progress/）"}
    now = time.time()
    sp = d / "status.txt"
    stext = cache.get_text_cached(sp) if sp.is_file() else None
    st = cache.cached("status", sp, parse_status) if sp.is_file() else None
    games: list[dict] = []
    parsed_items: list[dict] = []          # 整个批次（所有 az_progress）→ analyze_az_batch 用
    for e in cache.list_files(d, ".txt", ttl=1.0):
        nm = e.get("name") or ""
        if not (nm.startswith("az_progress_seed") and nm.endswith(".txt")):
            continue
        p = Path(e["path"])
        txt = cache.get_text_cached(p) or ""
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        tail = az_progress_tail(p) or {}
        hp = tail.get("hp")
        if not hp and tail.get("hp0") is not None:
            hp = [tail.get("hp0"), tail.get("hp1")]
        mt = e.get("mtime")
        tok = _az_token(nm, tag)
        parsed_items.append({"token": tok, "parsed": parse_az_progress(txt)})
        games.append({
            "token": tok, "file": nm, "size": e.get("size"),
            "mtime": mt, "age_s": round(now - mt, 1) if mt else None,
            "lines": len(lines), "terminal": bool(tail.get("terminal")),
            "round": tail.get("round"), "rounds": tail.get("rounds"),
            "hp": hp, "winner": tail.get("winner"),
            "last": short(lines[-1], 160) if lines else "",
        })
    games.sort(key=lambda g: _az_natkey(g["token"]))
    out: dict = {"ok": True, "tag": tag, "dir": rel(d),
                 "status": {"exists": bool(stext is not None), "text": stext or "", "parsed": st,
                            # 结构化版本（详情页画表用）：第一行 kv → 一行表 + in-flight 回合 + 最近完成表
                            "detail": parse_status_detail(stext or "") if stext else None},
                 "games": games, "n_games": len(games),
                 "n_terminal": sum(1 for g in games if g["terminal"]),
                 "n_inflight": sum(1 for g in games if not g["terminal"]),
                 "now": now}
    if not token:
        # 整批汇总的「对局分析」（默认口径；用户：对局分析是对这个批次的所有对局做，不是只分析一局）——
        # 只在要清单的那次请求算（带 token 的日志请求不用它，省掉重复解析）。
        ba = analyze_az_batch(parsed_items)
        # 两方 = 实际测试双方：从 ladder 逐局 RESULT 里拿名字（AI0 昵称 / 对面昵称），只用于显示。
        try:
            lg = ladder_games(tag)
            a_names = [g.get("ai0") for g in lg if g.get("ai0")]
            o_names = [(g.get("p0") if g.get("seat") == "p1" else g.get("p1")) for g in lg if g.get("seat")]
            if ba is not None:
                ba["names"] = {"ai0": a_names[0] if a_names else None,
                               "opp": o_names[0] if o_names else None}
        except Exception:                                # noqa: BLE001 —— 名字拿不到就不显示，不影响统计
            pass
        out["batch_analysis"] = ba
    if token:
        hit = next((g for g in games if g["token"] == token or g["file"] == token), None)
        if hit is None:
            out["ok"] = False
            out["error"] = f"没有这一局的进度文件：{token}"
        else:
            txt = cache.get_text_cached(d / hit["file"]) or ""
            if len(txt) > 1_000_000:                       # 正常一份 ~45 KB，防病态文件
                txt = txt[:1_000_000] + "\n…（已截断到 1 MB）"
            out["log"] = {"token": hit["token"], "file": hit["file"], "text": txt,
                          "lines": hit["lines"], "size": hit["size"], "mtime": hit["mtime"],
                          "age_s": hit["age_s"], "terminal": hit["terminal"],
                          "rounds": hit["rounds"], "round": hit["round"], "hp": hit["hp"],
                          # 结构化版本（详情页画「回合 / HP0 / HP1 / G0 / G1 / P0 / P1」表用）
                          "parsed": parse_az_progress(txt)}
            out["log"]["analysis"] = analyze_az_progress(out["log"]["parsed"], hit["token"])
    return out


def ladder_games(tag: str, limit: int | None = None) -> list[dict]:
    """一个 TAG 的逐局结果（token 从文件名来，胜负按 AI0 口径重算）。"""
    d = LADDER / tag
    if not d.is_dir():
        return []
    files = [(e["name"][:-4], e["mtime"], Path(e["path"]))
             for e in cache.list_files(d, ".log", ttl=5.0)]
    files.sort(key=lambda x: x[1])
    if limit:
        files = files[-limit:]
    out = []
    for token, mt, p in files:
        res = cache.cached("result", p, parse_result_tail)
        g: dict = {"token": token, "log": str(p), "mtime": mt}
        if res is None:
            g.update({"verdict": None, "bucket": "无RESULT", "wrong": None,
                      "p0": None, "p1": None, "ai0": None, "rounds": None, "hp": None,
                      "winner": None})
            out.append(g)
            continue
        p0, p1 = res.get("p0"), res.get("p1")
        ai0 = ai0_label_for(token, p0, p1)
        winner = res.get("winner")
        wrong = None if (ai0 is None or winner is None) else (winner == ai0)
        g.update({
            "p0": p0, "p1": p1, "ai0": ai0,
            "seat": "p1" if token.endswith("r") else "p0",
            "verdict": res.get("verdict"),
            "bucket": verdict_bucket(res.get("verdict")),
            "wrong": wrong,
            "winner": winner,
            "winner_side": res.get("winner_side"),
            "rounds": int(_num(res.get("rounds"), 0)) or None,
            "hp": res.get("hp_pair"),
            "hp_raw": res.get("base_hp"),
            "illegal": res.get("illegal"),
            "result_line": res.get("result_line"),
        })
        out.append(g)
    return out


def ladder_agg(games: list[dict]) -> dict:
    """按口径汇总：只把 verdict=engine 算有效；hp 用 `(P0,P1)` 原样。"""
    valid = [g for g in games if g.get("bucket") == "有效" and g.get("wrong") is not None]
    w = sum(1 for g in valid if g["wrong"])
    l = sum(1 for g in valid if g["wrong"] is False)
    invalid = [g for g in games if g.get("bucket") == "无效"]
    nores = [g for g in games if g.get("bucket") == "无RESULT"]
    bad = {v: sum(1 for g in invalid if g.get("verdict") == v) for v in INVALID_VERDICTS}
    bad = {k: v for k, v in bad.items() if v}
    hp_ai0 = [g["hp"][0] if g["seat"] == "p0" else g["hp"][1] for g in valid if g.get("hp")]
    hp_opp = [g["hp"][1] if g["seat"] == "p0" else g["hp"][0] for g in valid if g.get("hp")]
    dhp = [a - b for a, b in zip(hp_ai0, hp_opp)]
    return {
        "games": len(games), "valid": len(valid), "wins": w, "losses": l,
        "winrate": (w / len(valid)) if valid else None,
        "invalid": len(invalid), "invalid_breakdown": bad,
        "nores": len(nores),
        "dhp_mean": (sum(dhp) / len(dhp)) if dhp else None,
        "rounds_mean": (sum(g["rounds"] for g in valid if g.get("rounds"))
                        / max(1, sum(1 for g in valid if g.get("rounds")))) if valid else None,
    }


def ladder_tags() -> list[tuple[str, float]]:
    """所有 TAG（`match_results/ladder_logs/*`）按目录 mtime 倒序。"""
    return cache.dir_listing(LADDER, ttl=10.0)


def progress_tags() -> list[tuple[str, float]]:
    """`training_history/progress/*` 全部目录（430 个）按 mtime 倒序 —— 只是目录列表，不解内容。"""
    return cache.dir_listing(PROGRESS, ttl=10.0)


def _dir_max_mtime(d: Path, ttl: float = 3.0) -> tuple[float | None, int]:
    """目录里最新一个文件的 mtime + 文件数（判断"还在写"用）。

    `status.txt` 不一定存在/不一定及时更新（有些批次从头到尾只写 az_progress），
    目录 mtime 也只在**新建**文件时变（追加内容不改目录 mtime），所以要看文件的 mtime。
    "最后写入"这种要跟眼前文件系统对齐的数字用 `ttl=1.0`。
    """
    files = cache.list_files(d, ttl=ttl)
    if not files:
        return None, 0
    return max(f["mtime"] for f in files), len(files)


def status_index(limit: int = 40) -> list[dict]:
    """最近改动的 progress 目录（只 stat / 只看最近 `limit` 个）→ 解析出的 status.txt。

    430 个目录里逐个读 status.txt 是不可接受的；按目录 mtime 取前 `limit` 个 + 每文件按
    (mtime,size) 缓存 ⇒ 只有真正在写的那个批次会产生新的读取。
    每个条目的 `running` 用**目录内最新一次写入**判定（见 `_dir_max_mtime`）。
    """
    out: list[dict] = []
    now = time.time()
    for name, mt in progress_tags()[:limit]:
        d = PROGRESS / name
        st = cache.cached("status", d / "status.txt", parse_status)
        if st is None:
            st = {"tag": "", "dir": name, "status_path": str(d / "status.txt"),
                  "status_mtime": None, "status_age_s": None, "recent": [],
                  "total": None, "done": None, "status_w": None, "status_l": None,
                  "invalid": None, "elapsed_s": None, "eta_s": None, "missing": True}
        else:
            st = dict(st)
        st["dir"] = name
        st["dir_mtime"] = mt
        # status.txt 第一行的 `tag=` 才是真 TAG（ladder_logs 用它建目录）；
        # 还没写第一行时退回目录名，但要把 `_20261120_203813` 这种时间戳后缀去掉。
        if not st.get("tag"):
            st["tag"] = _DIR_TS.sub("", name)
        tag = st["tag"]
        # ① "最后写入" 要看**三处**的最新 mtime：status.txt、progress 目录里的文件（az_progress）、
        #    以及 match_results/ladder_logs/<TAG>/*.log。TTL 只给 1 s —— 这个数必须跟眼前的
        #    文件系统对得上（以前只看 status.txt，遇到没有 status.txt 的批次会落后好几分钟）。
        fm, nf = _dir_max_mtime(d, ttl=1.0)
        ldir = LADDER / tag
        lm, nlog = _dir_max_mtime(ldir, ttl=1.0) if ldir.is_dir() else (None, 0)
        st["files_mtime"] = fm
        st["n_files"] = nf
        st["logs_mtime"] = lm
        st["n_logs"] = nlog
        last = max([x for x in (st.get("status_mtime"), fm, lm) if x], default=None)
        st["last_write_mtime"] = last
        st["last_write_age_s"] = (now - last) if last else None

        # ② 没有 status.txt（或它还没写 total/done）⇒ 从 az_progress_seed*.txt 反推
        inferred = False
        if st.get("total") is None or st.get("done") is None:
            az = az_summary(d, tag)
            if az["n_files"]:
                inferred = True
                st["az"] = {k: v for k, v in az.items() if k != "games"}
                if st.get("total") is None:
                    # status.txt 连 total 都没写 ⇒ done/in-flight 也一起用推断值，
                    # 别出现"done 来自半行的 status、total 来自 az"的混搭（会算出 done>total 之类的鬼数）
                    st["total"] = az["total"]
                    st["done"] = az["done"]
                elif st.get("done") is None:
                    st["done"] = az["done"]
                st["inflight"] = az["inflight"]
                if st.get("eta_s") is None:
                    st["eta_s"] = az["eta_s"]
                st["tokens_source"] = az["tokens_source"]
                st["not_started"] = az["not_started"]
                st["round_max"] = az["round_max"]
                st["round_target"] = az["round_target"]
                if st.get("total"):
                    st["pct"] = 100.0 * (st.get("done") or 0) / st["total"]
        st["inferred"] = inferred

        total, done = st.get("total"), st.get("done")
        if st.get("inflight") is None:
            st["inflight"] = max(0, (total or 0) - (done or 0)) if total else None
        finished = bool(total and done is not None and done >= total)
        st["finished"] = finished
        # ③ running：>10 分钟没写入就不算跑；2~10 分钟之间是"可能卡住"（warn），
        #    但仍然算在跑（页面上用黄色区分），10 分钟以上变灰。
        st["state"] = state_from_age(st["last_write_age_s"], done=finished)
        st["running"] = bool(st.get("state") == "running" and not finished)
        st["active"] = bool(st.get("state") in ("running", "warn") and not finished)
        if inferred and st["state"] == "stale" and not finished:
            # 推断出来的 ETA 只在"还在写"时有意义；一个 20 小时没动的批次谈 ETA 是误导
            st["eta_s"] = None
            st["eta_note"] = "批次已停（>10 分钟无写入），推断的 ETA 不显示"
        out.append(st)
    return out


def source_label(st: dict) -> str:
    """这批进度是"真读数"还是"推断"——UI 上要标出来，别让人以为是 status.txt 写的。"""
    if st.get("missing"):
        return "az_progress（推断，无 status.txt）"
    if st.get("inferred"):
        src = (st.get("tokens_source") or "")
        return "az_progress（推断，tokens 来自 %s）" % ("_run.log" if src == "_run.log" else "文件数")
    return "status.txt"


# --------------------------------------------------------------------------- H2H json
def h2h_kind(d: dict) -> str:
    if isinstance(d, dict) and "a_winrate" in d:
        return "h2h"
    if isinstance(d, dict) and "winrate" in d and "games" in d:
        return "vs_rule"
    return "other"


def h2h_records() -> list[dict]:
    """`match_results/*.json` 一行一个（按 mtime 倒序）。

    两层缓存：目录列表 TTL 3 s（scandir 一次拿全）+ 每个文件的解析按 (mtime,size) 缓存；
    再把整体 memo 3 s —— 一个 payload 里 cards/tables/series 会各要一次，别重复算。
    """
    return cache.memo("h2h_records", 3.0, _build_h2h_records)


def _build_h2h_records() -> list[dict]:
    out = []
    for e in cache.list_files(MRES, ".json", ttl=3.0):
        p = Path(e["path"])
        d = cache.get_json_cached(p)
        if not isinstance(d, dict):
            continue
        kind = h2h_kind(d)
        rec = {"file": p.name, "rel": rel(p), "path": str(p), "mtime": e["mtime"], "kind": kind}
        if kind == "h2h":
            wil = d.get("wilson") or [None, None]
            pair = d.get("pair") or {}
            rec.update({
                "a": d.get("ckpt_a"), "b": d.get("ckpt_b"),
                "games": d.get("games"), "a_wins": d.get("a_wins"), "b_wins": d.get("b_wins"),
                "draws": d.get("draws"), "winrate": d.get("a_winrate"),
                "wilson_lo": wil[0] if len(wil) > 0 else None,
                "wilson_hi": wil[1] if len(wil) > 1 else None,
                "dhp_mean": d.get("dhp_mean"), "dhp_se": d.get("dhp_se"),
                "sweeps_a": pair.get("a_sweeps"), "splits": pair.get("splits"),
                "sweeps_b": pair.get("b_sweeps"), "undecided": pair.get("undecided"),
                "n_seeds": pair.get("n_seeds"), "seeds": d.get("seeds"),
                "pos_a": d.get("pos_a"), "pos_b": d.get("pos_b"),
                "rng_mode": d.get("rng_mode"), "pos_source": d.get("pos_source"),
                "engine": d.get("engine"), "wall_s": d.get("wall_s"),
                "decisions": d.get("decisions"), "per_seed": d.get("per_seed"),
            })
        elif kind == "vs_rule":
            wil = d.get("wilson") or [None, None]
            rec.update({
                "a": d.get("policy"), "b": d.get("tag"),
                "games": d.get("games"), "a_wins": d.get("wins"), "b_wins": d.get("losses"),
                "draws": d.get("draws"), "winrate": d.get("winrate"),
                "wilson_lo": wil[0] if len(wil) > 0 else None,
                "wilson_hi": wil[1] if len(wil) > 1 else None,
                "dhp_mean": d.get("dhp_mean"), "dhp_se": d.get("dhp_se"),
                "wall_s": d.get("wall_s"), "pos_source": d.get("pos_source"),
            })
        out.append(rec)
    return out


# --------------------------------------------------------------------------- PPO run
try:                                          # 复用 check_progress 的口径（统计公式不另写一份）
    import check_progress as cp               # noqa: E402,PLC0415
except Exception:                             # noqa: BLE001
    cp = None


def ppo_runs() -> list[dict]:
    """所有带 `train.jsonl` 的 run（mtime 倒序）：iter/总数/速度/ETA/状态。整体 memo 3 s。"""
    return cache.memo("ppo_runs", 3.0, _build_ppo_runs)


def _build_ppo_runs() -> list[dict]:
    out = []
    try:
        cand = [p for p in HIST.iterdir() if p.is_dir() and (p / "train.jsonl").is_file()]
    except OSError:
        return []
    cand.sort(key=lambda p: mtime_of(p / "train.jsonl") or 0, reverse=True)
    for run in cand:
        f = run / "train.jsonl"
        rows = cache.cached("jsonl", f, cache.load_jsonl) or []
        st = {"iters_done": len(rows), "eta_s": None, "speed_last": None, "per_iter_avg_s": None,
              "age_s": age_of(f), "started_ts": None}
        total = None
        if rows:
            try:
                total = cp.resolve_total(run) if cp else None
            except Exception:                 # noqa: BLE001
                total = None
            try:
                if cp is not None:
                    st = cp.stats(run, rows, total)
            except Exception:                 # noqa: BLE001
                pass
        last = rows[-1] if rows else {}
        kind = ("leaf" if "leaves" in last and "class_entropy" in last
                else "position" if "n_position" in last and "by_class" in last
                else "tree" if (isinstance(last.get("audit"), dict)
                                and "sample_changed" in last["audit"] and "actions" in last)
                else "class")
        if kind == "position":
            st = _position_run_stats(run, rows, total)
        elif kind in ("leaf", "tree"):
            st = _leaf_run_stats(run, rows, total)
        # 动作类专有的百分比（来源 = 24 类 class_hist）；位置/叶子模式没有这个字段 ⇒ 留 None
        # （以前写 `ch = last.get("class_hist") or [0]*24` ⇒ 叶子 run 会显示成 0% 的假数据）
        ch = last.get("class_hist") if kind == "class" else None
        d = max(1, int(last.get("decisions", 1) or 1))
        n_ckpt = _ckpt_count(run)
        out.append({
            "name": run.name, "dir": str(run), "rel": rel(run),
            "kind": kind, "n_position": last.get("n_position"),
            "ratio_epoch0_logerr": last.get("ratio_epoch0_logerr"),
            "illegal": last.get("illegal"),
            "rows": len(rows), "total": total, "iters_done": st.get("iters_done"),
            "eta_s": st.get("eta_s"), "speed_last": st.get("speed_last"),
            "speed_avg": st.get("speed_avg"), "per_iter_avg_s": st.get("per_iter_avg_s"),
            "age_s": st.get("age_s"), "last_mtime": mtime_of(f),
            "started_ts": st.get("started_ts"),
            "decisions_total": st.get("decisions_total"),
            "hold_pct": last.get("hold_pct"), "entropy": last.get("entropy"),
            "loss_pi": last.get("loss_pi"), "clip_frac": last.get("clip_frac"),
            "approx_kl": last.get("approx_kl"),
            "build_pct": (100.0 * ch[0] / d) if ch else None,
            "downgrade_pct": (100.0 * ch[16] / d) if ch and len(ch) > 16 else None,
            "upgrade_pct": (100.0 * sum(ch[1:16]) / d) if ch and len(ch) > 16 else None,
            # 升级% 按目标塔型拆：< 10 = L1（1/5/9）；≥ 10 = L2；类 13 = 歧义（一/二级混合）
            "upgrade_l1_pct": (100.0 * sum(ch[i] for i in UPG1_CLASSES if i < len(ch)) / d) if ch and len(ch) > 16 else None,
            "upgrade_l2_pct": (100.0 * sum(ch[i] for i in UPG2_CLASSES if i < len(ch)) / d) if ch and len(ch) > 16 else None,
            "upgrade_ambig_pct": (100.0 * sum(ch[i] for i in AMBIG_CLASSES if i < len(ch)) / d) if ch and len(ch) > 16 else None,
            "lightning_pct": (100.0 * ch[17] / d) if ch and len(ch) > 17 else None,
            # 其他动作（18 EMP / 19 偏转 / 20 急避 / 21 基地产速 / 22 基地产蚁）
            "other_pct": (100.0 * sum(ch[i] for i in OTHER_CLASSES if i < len(ch)) / d) if ch and len(ch) > 22 else None,
            "games": last.get("games"), "decisions": last.get("decisions"),
            "gates_pass": last.get("gates_pass"),
            # ── 叶子评分 PPO（ppo_leaf）专有（其它 kind 为 None；只用于 run 列表的类型列/卡片）──
            "leaves": last.get("leaves"), "mean_candidates": last.get("mean_candidates"),
            "greedy_action_change": last.get("greedy_action_change"),
            "hp_diff": last.get("hp_diff"), "wins": last.get("wins"),
            "n_ckpt": n_ckpt, "size_mb": (f.stat().st_size / 1e6) if f.exists() else None,
            "state": state_from_age(st.get("age_s"),
                                    done=bool(total and (st.get("iters_done") or 0) >= int(total))),
        })
    return out


def _leaf_run_stats(run: Path, rows: list[dict], total: int | None) -> dict:
    """叶子评分 PPO（`ppo_leaf_train.py`，2026-12-14）：日志里没有 `decisions_per_s`，
    用 `wall_iter_s`（它自己记的，精确）算速度与 ETA；其余口径同 `cp.stats()`。"""
    f = run / "train.jsonl"
    last = rows[-1]
    done = int(last.get("iter", len(rows) - 1)) + 1
    walls = [_fnum(r.get("wall_iter_s")) for r in rows]
    walls = [w for w in walls if w and w > 0]
    recent = walls[-10:]
    avg = sum(recent) / len(recent) if recent else None
    dts = [_fnum(r.get("decisions")) for r in rows]
    lw = _fnum(last.get("wall_iter_s"))
    age = age_of(f)
    started = (time.time() - age - sum(walls)) if (age is not None and walls) else None
    return {"iters_done": done,
            "eta_s": avg * max(0, total - done) if avg and total else None,
            "speed_last": (dts[-1] / lw) if lw and dts else None,
            "speed_avg": (sum(dts) / sum(walls)) if walls and sum(walls) > 0 else None,
            "per_iter_avg_s": avg,
            "age_s": age, "started_ts": started,
            "decisions_total": int(sum(dts))}


def _fnum(v) -> float:
    """宽松转 float（None/坏值 ⇒ 0.0）。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _position_run_stats(run: Path, rows: list[dict], total: int | None) -> dict:
    """Position logs lack class-PPO timing fields; use checkpoint mtimes for ETA."""
    f = run / "train.jsonl"
    done = int(rows[-1].get("iter", len(rows)))
    checkpoints = sorted(run.glob("iter[0-9][0-9][0-9][0-9].pt"))
    recent_ckpts = checkpoints[-11:]
    intervals = [b.stat().st_mtime - a.stat().st_mtime
                 for a, b in zip(recent_ckpts, recent_ckpts[1:])]
    intervals = [v for v in intervals if v > 0]
    avg = sum(intervals) / len(intervals) if intervals else None
    latest = rows[-1]
    speed = (int(latest.get("decisions", 0) or 0) / avg) if avg else None
    return {"iters_done": done, "eta_s": avg * max(0, total - done) if avg and total else None,
            "speed_last": speed, "speed_avg": speed, "per_iter_avg_s": avg,
            "age_s": age_of(f), "started_ts": (checkpoints[0].stat().st_mtime - avg)
            if checkpoints and avg else None,
            "decisions_total": sum(int(r.get("decisions", 0) or 0) for r in rows)}


def _ckpt_count(run: Path) -> int:
    """run 目录下 `iter*.pt` 的个数。缓存 key 是**目录本身**的 (mtime,size) —— 新增 .pt 会改目录 mtime。"""
    def _count(d: Path) -> int:
        try:
            return sum(1 for f in d.iterdir() if f.name.startswith("iter") and f.suffix == ".pt")
        except OSError:
            return 0
    return cache.cached("ckptcount", run, _count) or 0


# --------------------------------------------------------------------------- experiment_log.md
_SEC = re.compile(r"^##\s+(.*)$")
_FIELD = re.compile(r"^-\s+\*\*(commit|exit|cmd|output|result)\*\*:\s*(.*)$")


def experiment_entries() -> list[dict]:
    """`docs/experiment_log.md` 的 `## ` 小节 → [{time, name, commit, exit, result, output}]。"""
    return cache.cached("explog", EXP_LOG, _parse_experiment_log) or []


def _parse_experiment_log(path: Path) -> list[dict]:
    txt = cache.get_text_cached(path)
    if not txt:
        return []
    entries: list[dict] = []
    cur: dict | None = None
    field: str | None = None
    for line in txt.splitlines():
        m = _SEC.match(line)
        if m:
            if cur:
                entries.append(cur)
            title = m.group(1).strip()
            cur = {"raw_title": title, "time": "", "name": title, "commit": "", "exit": "",
                   "output": "", "result": "", "line": 0}
            mm = re.match(r"^(\d{4}-\d\d-\d\d(?:[ T]\d\d:\d\d(?::\d\d)?)?)\s*[—-]?\s*(.*)$", title)
            if mm:
                cur["time"] = mm.group(1)
                cur["name"] = mm.group(2).strip() or title
            field = None
            continue
        if cur is None:
            continue
        fm = _FIELD.match(line)
        if fm:
            field = fm.group(1)
            cur[field] = fm.group(2).strip()
            continue
        if field and line.startswith((" ", "\t", ">")) and line.strip():
            cur[field] = (cur[field] + " " + line.strip()).strip() if cur[field] else line.strip()
        elif line.strip() and not line.startswith(("```", "-", "|", ">", "###")):
            if field in ("result", "cmd"):
                cur[field] = (cur[field] + " " + line.strip()).strip()
    if cur:
        entries.append(cur)
    for e in entries:
        e["result"] = short(e.get("result") or "", 160)
        e["commit"] = short(e.get("commit") or "", 60)
    entries.reverse()                           # 新的在前
    return entries


def doc_pages() -> list[dict]:
    """`docs/*.md`（按 mtime 倒序）：名字/时间/大小/首个标题。整体 memo 5 s。"""
    return cache.memo("doc_pages", 5.0, _build_doc_pages)


def _read_head(path: Path, n: int = 4096) -> str:
    """只读文件前 n 字节（462 篇文档取"首标题"用，别整份读）。"""
    try:
        with Path(path).open("rb") as fh:
            return fh.read(n).decode("utf-8", "replace")
    except OSError:
        return ""


def _build_doc_pages() -> list[dict]:
    out = []
    for e in cache.list_files(DOCS, ".md", ttl=5.0):
        p = Path(e["path"])
        head = ""
        txt = cache.cached("head", p, _read_head) or ""
        for line in txt.splitlines():
            if line.startswith("#"):
                head = line.lstrip("#").strip()
                break
        out.append({"name": p.name, "rel": rel(p), "path": str(p), "mtime": e["mtime"],
                    "size_kb": round(e["size"] / 1024, 1), "title": head})
    return out


def doc_text(path: Path | str, limit: int = 200_000) -> str:
    txt = cache.get_text_cached(Path(path)) or ""
    return txt if len(txt) <= limit else txt[:limit] + f"\n\n…（已截断，原文 {len(txt)} 字符）"
