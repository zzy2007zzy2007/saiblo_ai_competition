#!/usr/bin/env python
"""PPO 训练进度可视化面板（零第三方依赖）：**左边数字表 + 右边图表**，浏览器里一直挂着看。

用法：
    python code/check_progress_web.py                      # 自动选最近修改的 run，开 http://127.0.0.1:8765/
    python code/check_progress_web.py training_history/ppo_v3_e3_long
    python code/check_progress_web.py --port 8800 --no-open
    python code/check_progress.py --web                    # 等价入口

数据来源与 `check_progress.py` 完全一样（同一个 `_load/stats/resolve_total`），只读，不干扰训练。
页面每 `--interval` 秒轮询（页面上也能改），所以不用反复敲命令、也不用在外层套 shell 循环。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import check_progress as cp  # noqa: E402  （同目录，复用统计口径）

STATIC = HERE / "progress_web"
DEFAULT_PORT = 8765

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

# 这些键太大/是快照，展平进表没意义；`class_hist` 单独换算成 calc.* 列
SKIP_KEYS = {"probe", "profile", "class_hist", "class_hist_of_buffer",
             "by_class", "hp_final", "train_seat_hist"}

#: 升级类按**目标塔的等级**分组（basic = 0 级）。依据三条，别自己拍：
#:   1. `Ant-Game/README.md` 塔表 + `SDK/utils/constants.py: TOWER_UPGRADE_TREE`：
#:        BASIC → (HEAVY, QUICK, MORTAR, **PRODUCER**)    ← 这四个都是**一级塔**（**包含 Producer**）
#:        HEAVY → (HEAVY_PLUS, ICE, BEWITCH) / QUICK → (QUICK_PLUS, DOUBLE, SNIPER)
#:        MORTAR → (MORTAR_PLUS, PULSE, MISSILE) / PRODUCER → (PRODUCER_FAST, SIEGE, MEDIC)
#:   2. `SDK/backend/model.py: Tower.level` —— `BASIC→0；tower_type.value < 10 → 1；否则 2`
#:      （PRODUCER=4 ⇒ 一级；PRODUCER_FAST=41 ⇒ 二级）
#:   3. `decoder.CHANNEL_TO_TOWER_TYPE`（类号 → 目标塔型）
#:        1=HEAVY 5=QUICK 9=MORTAR                     ⇒ 目标塔型 < 10 ⇒ **L1**
#:        2=HEAVY_PLUS 3=ICE 4=BEWITCH 6=QUICK+ 7=DOUBLE 8=SNIPER
#:        10=MORTAR+ 11=PULSE 12=MISSILE 14=PRODUCER_SIEGE 15=PRODUCER_MEDIC
#:                                                     ⇒ 目标塔型 ≥ 10 ⇒ **L2**
#:   ⚠️ **类 13 是歧义类：单列，且不计入 L1/L2**。24 类空间里没有 `BASIC→PRODUCER` 的独立通道，
#:      `ppo_v3_pos.tower_type_to_class()` 用 `m.setdefault(PRODUCER, 13)` 把 `PRODUCER(4)` 也映射成 13
#:      ⇒ 同一个类号既可能是 `basic→Producer`（**L1**，60 金）也可能是 `Producer→Producer+`
#:      （**L2**，200 金），只看 `class_hist` 分不开。
#:
#: **两个数据源的口径不一样，别混成一套**：
#:   * **训练侧 `class_hist`**：只有类号 ⇒ 必然带一个"混合"列（就是本文件这套 `calc.upgrade_*`）。
#:     2026-11-21 起 `train.jsonl` 另记 `upg_trans_hist`（`(父塔型, 子塔型)` 直方图）+
#:     `upg_l1 / upg_l2 / upg_producer_root` ⇒ **新 run 可以精确拆开**，混合列可以退休
#:     （见 `code/my_ai/az_intent/ppo_v3_collect.py: UPG_HIST_ENV`）。
#:   * **对局日志的 op**：`UPGRADE_TOWER(tower_id, child_type)` 的 `child_type` 直接可判等级
#:     ⇒ 对局统计**不需要**混合列，直接给干净的 L1/L2 两列。
UPGRADE1_CLASSES = (1, 5, 9)
UPGRADE2_CLASSES = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
AMBIG_CLASSES = (13,)

#: **其他动作**：上面没单列的 5 个类 —— 18 EMP / 19 偏转 / 20 急避 / 21 基地产速 / 22 基地产蚁。
#: 加上 建(0) / 拆(16) / 升(1..15) / 闪(17) / HOLD(23)，正好**不重不漏地铺满 24 类**
#: ⇒ `HOLD% + 建% + 拆% + 升L1% + 升L2% + 类13% + 闪% + 其他% == 100%`（见 §5.8）。
OTHER_CLASSES = (18, 19, 20, 21, 22)

_RUNS_CACHE: tuple[float, dict] | None = None


def _num(v):
    """JSON 友好的数值：bool→0/1，NaN/inf→None（Python 默认会写出 JS 解析不了的 NaN）。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        f = float(v)
        if not math.isfinite(f):
            return None
        # 压一下长度：payload 小一点、前端也更好读
        if abs(f) >= 1000:
            return round(f, 3)
        if abs(f) >= 1:
            return round(f, 6)
        return float(f"{f:.6g}") if f else 0.0
    return None


def _tail_row(path: Path, back: int = 65536) -> dict | None:
    """只读文件尾部，拿最后一条完整 JSON（run 列表用；避免整份 train.jsonl 全读一遍）。"""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - back))
            chunk = fh.read()
    except OSError:
        return None
    for line in reversed(chunk.decode("utf-8", "replace").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue                      # 正在写的最后一行可能不完整
        if isinstance(obj, dict):
            return obj
    return None


def _class_pcts(row: dict) -> dict:
    """和 CLI 表格同一套公式（建%=类0、拆%=类16、升级%=类1..15、闪%=类17，除决策数）。

    额外把 `升级%` 按**目标塔型**拆成 `upgrade_l1_pct`（< 10：类 1/5/9）、
    `upgrade_l2_pct`（≥ 10：类 2/3/4/6/7/8/10/11/12/14/15）和 `upgrade_ambig_pct`
    （**类 13 = 歧义** —— 同一个类号可能落成 L1 的 `basic→Producer`，也可能是 L2 的
    `Producer→Producer+`，所以**单列、不计入 L1/L2**）。依据见 `UPGRADE1_CLASSES` 上面的注释。
    三者之和 == `upgrade_pct`。另外给 `other_pct`（类 18-22：EMP/偏转/急避/基地产速/基地产蚁）
    ⇒ 加上 hold/build/downgrade/upgrade/lightning 正好铺满 24 类（各项之和 = 100%）。
    """
    ch = row.get("class_hist") or [0] * 24
    d = max(1, int(row.get("decisions", 1) or 1))
    g = int(row.get("games", 0) or 0)

    def _sum_pct(idxs) -> float | None:
        if not ch:
            return None
        return 100 * sum(ch[i] for i in idxs if i < len(ch)) / d

    return {
        "calc.hold_pct": _num(row.get("hold_pct")),
        "calc.build_pct": _num(100 * ch[0] / d),
        "calc.downgrade_pct": _num(100 * ch[16] / d),
        "calc.upgrade_pct": _num(100 * sum(ch[1:16]) / d),
        "calc.upgrade_l1_pct": _num(_sum_pct(UPGRADE1_CLASSES)),
        "calc.upgrade_l2_pct": _num(_sum_pct(UPGRADE2_CLASSES)),
        "calc.upgrade_ambig_pct": _num(_sum_pct(AMBIG_CLASSES)),
        "calc.lightning_pct": _num(100 * ch[17] / d),
        # 其他动作（18 EMP / 19 偏转 / 20 急避 / 21 基地产速 / 22 基地产蚁）
        "calc.other_pct": _num(_sum_pct(OTHER_CLASSES)),
        "calc.decisions_per_game": _num(d / g if g else None),
    }


#: ── 叶子评分 PPO（`ppo_leaf_train.py`，2026-12-14）专用 ───────────────────────────────
#: 一行的字段和动作类/位置模式都不一样（没有 class_hist / wall_rollout_s …），
#: 所以**单独一份列序 + 单独的派生列**，不去套 `_class_pcts()`（class_hist 缺失时它会算出一堆 0）。
LEAF_ORDER = [
    "iter", "games", "decisions", "active", "leaves", "mean_candidates", "p95_candidates",
    "max_candidates", "calc.trainable_pct", "calc.win_rate_pct",
    "calc.hold_pct", "calc.build_pct", "calc.downgrade_pct", "calc.upgrade_pct",
    "calc.lightning_pct", "calc.other_pct", "calc.leaves_per_active",
    "calc.decisions_per_game",
    "entropy", "class_entropy", "pos_entropy", "sample_nll",
    "approx_kl", "clip_frac", "ratio_epoch0_logerr", "loss_pi", "grad_norm",
    "mean_abs_correction", "saturated_frac", "gap_over6",
    "greedy_action_change", "greedy_class_change", "second_class_rate",
    "median_class_gap", "sampled_position_gap", "two_class",
    "rollout_s", "update_s", "wall_iter_s", "cuda_mib", "board_mib",
    "adv0_mean", "adv0_std", "adv1_mean", "adv1_std", "hp_diff", "wins", "fallback",
]

#: `actions.{cls}` 是"该 iter 各动作类被选次数"（和 == decisions）⇒ 可直接换算占比。
#: 类号：0 建塔、1..15 升级、16 拆塔、17 闪电、18..22 其他、23 HOLD（见 `ppo_v3_pos`）。
_LEAF_ACT_CLASSES = {"calc.build_pct": (0,), "calc.downgrade_pct": (16,), "calc.lightning_pct": (17,),
                     "calc.upgrade_pct": tuple(range(1, 16)),
                     "calc.other_pct": (18, 19, 20, 21, 22), "calc.hold_pct": (23,)}


def _leaf_pcts(row: dict) -> dict:
    """叶子模式的派生列：`actions` 计数 → 行为占比；`active/decisions`、`wins/games` 同理。"""
    d = _num(row.get("decisions")) or 0
    g = _num(row.get("games")) or 0
    act = row.get("actions") or {}

    def cnt(cls: int) -> float:
        return _num(act.get(str(cls))) or 0.0

    out: dict = {}
    for name, classes in _LEAF_ACT_CLASSES.items():
        out[name] = _num(100.0 * sum(cnt(c) for c in classes) / d) if d else None
    a = _num(row.get("active"))
    lv = _num(row.get("leaves"))
    out["calc.trainable_pct"] = _num(100.0 * a / d) if d and a is not None else None
    out["calc.win_rate_pct"] = _num(100.0 * (_num(row.get("wins")) or 0) / g) if g else None
    out["calc.leaves_per_active"] = _num(lv / a) if a and lv is not None else None
    # 局长度 = 决策/局（与动作类模式同一个列名 `calc.decisions_per_game`）
    out["calc.decisions_per_game"] = _num(d / g) if d and g else None
    return out


#: ── 树搜索 PPO（`ppo_tree_train.py`，2026-12-17：quiet-PUCT 整棵树的 Q-softmax PPO）──────────────────
#: 行里没有 leaf 的 leaves / mean_candidates / class_entropy / pos_entropy / greedy_* / timing.* …，
#: 只有 `actions`（24 类被选次数）+ `audit`（采样/Q 改动作、访问、展开、强制步、金币、闪电到期/短钱）。
TREE_ORDER = [
    "iter", "games", "decisions", "active", "calc.trainable_pct", "calc.win_rate_pct",
    "calc.hold_pct", "calc.build_pct", "calc.downgrade_pct", "calc.upgrade_pct",
    "calc.lightning_pct", "calc.other_pct",
    "calc.sample_changed_pct", "calc.q_changed_pct", "calc.forced_pct",
    "mean_sources", "mean_gold", "lightning_per_1k", "short_at_expiry",
    "hp_diff", "wins", "terminal_games",
    "entropy", "sample_nll", "approx_kl", "clip_frac", "loss_pi", "grad_norm",
    "mean_abs_correction", "saturated_frac", "ratio_epoch0_logerr",
    "q_max_error", "q_error_p99", "logp_error_p99",
    "adv0_mean", "adv0_std", "adv1_mean", "adv1_std",
    "rollout_s", "update_s", "wall_iter_s", "gpu_peak_mib", "board_mib",
    "calc.decisions_per_game",
]


def _tree_pcts(row: dict) -> dict:
    """树搜索 PPO（tree）的派生列：`actions` → 6 个行为占比（同 leaf 的 `_leaf_pcts`）
    ＋ `audit.*` → `calc.sample_changed_pct`（Q-softmax 采样 vs 访问贪心 不同）/ `calc.q_changed_pct`
    （Q argmax vs 访问贪心 不同）/ `calc.forced_pct`（强制步）—— 分母都是 decisions。"""
    out = _leaf_pcts(row)
    au = row.get("audit") or {}
    d = _num(row.get("decisions")) or 0

    def pct(v):
        return _num(100.0 * (_num(v) or 0.0) / d) if d else None

    out["calc.sample_changed_pct"] = pct(au.get("sample_changed"))
    out["calc.q_changed_pct"] = pct(au.get("q_changed"))
    out["calc.forced_pct"] = pct(au.get("forced"))
    return out


def detect_kind(rows: list) -> str:
    """run 类型：leaf（叶子评分 PPO）/ position（位置 PPO）/ tree（整棵树 quiet-PUCT PPO）/ class（旧动作类）。"""
    last = rows[-1] if rows else {}
    if "leaves" in last and "class_entropy" in last:
        return "leaf"
    if "n_position" in last and "by_class" in last:
        return "position"
    if isinstance(last.get("audit"), dict) and "sample_changed" in last["audit"] and "actions" in last:
        return "tree"
    return "class"


def build_table(rows: list[dict], *, kind: str = "class") -> tuple[list[str], list[list]]:
    """把 train.jsonl 的每行展平成 (列名, 数值矩阵)，顺手加 calc.* 派生列。"""
    if kind == "leaf":
        # 叶子评分 PPO：先按 LEAF_ORDER 定序（缺的列也保留 ⇒ 老/新 run 的列位置稳定），
        # 再把剩下的数值列（`timing.*` / `actions.*` / `pairs.*` / `class_changes.*` 及将来的新字段）按首次出现追加。
        order: list[str] = list(LEAF_ORDER)
        seen = set(order)
        for r in rows:
            for k, v in r.items():
                if k in SKIP_KEYS:
                    continue
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        nm = f"{k}.{k2}"
                        if nm not in seen and _num(v2) is not None:
                            seen.add(nm)
                            order.append(nm)
                elif k not in seen and _num(v) is not None:
                    seen.add(k)
                    order.append(k)
        idx = {name: i for i, name in enumerate(order)}
        mat = []
        for r in rows:
            vals: list = [None] * len(order)
            for k, v in r.items():
                if k in SKIP_KEYS:
                    continue
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        n = _num(v2)
                        if n is not None:
                            vals[idx[f"{k}.{k2}"]] = n
                else:
                    n = _num(v)
                    if n is not None:
                        vals[idx[k]] = n
            for k, n in _leaf_pcts(r).items():
                if k in idx:
                    vals[idx[k]] = n
            mat.append(vals)
        return order, mat
    if kind == "tree":
        # 树搜索 PPO：和 leaf 一样摊平（dict → actions.* / audit.*），列序 = TREE_ORDER，再自动追加剩下的数值列。
        order: list[str] = list(TREE_ORDER)
        seen = set(order)
        for r in rows:
            for k, v in r.items():
                if k in SKIP_KEYS:
                    continue
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        nm = f"{k}.{k2}"
                        if nm not in seen and _num(v2) is not None:
                            seen.add(nm)
                            order.append(nm)
                elif k not in seen and _num(v) is not None:
                    seen.add(k)
                    order.append(k)
        idx = {name: i for i, name in enumerate(order)}
        mat = []
        for r in rows:
            vals: list = [None] * len(order)
            for k, v in r.items():
                if k in SKIP_KEYS:
                    continue
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        n = _num(v2)
                        if n is not None:
                            vals[idx[f"{k}.{k2}"]] = n
                else:
                    n = _num(v)
                    if n is not None:
                        vals[idx[k]] = n
            for k, n in _tree_pcts(r).items():
                if k in idx:
                    vals[idx[k]] = n
            mat.append(vals)
        return order, mat
    if kind == "position":
        order = ["iter", "games", "decisions", "n_position", "calc.position_pct",
                 "entropy", "approx_kl", "clip_frac", "ratio_epoch0_logerr",
                 "illegal", "r_env_abs", "aux_abs", "calc.decisions_per_game"]
        for cls in range(21):
            order.extend(f"pos.{cls}.{field}" for field in
                         ("available", "selected", "n", "raw_mean", "adv_mean"))
        mat = []
        for row in rows:
            values = {k: _num(row.get(k)) for k in order}
            d = _num(row.get("decisions"))
            g = _num(row.get("games"))
            n = _num(row.get("n_position"))
            values["calc.position_pct"] = _num(100 * n / d) if d and n is not None else None
            values["calc.decisions_per_game"] = _num(d / g) if d and g else None
            by_class = row.get("by_class") or {}
            for cls in range(21):
                rec = by_class.get(str(cls)) or {}
                for field in ("available", "selected", "n", "raw_mean", "adv_mean"):
                    values[f"pos.{cls}.{field}"] = _num(rec.get(field))
            mat.append([values[k] for k in order])
        return order, mat
    order: list[str] = []
    seen: set[str] = set()

    def push(name: str) -> None:
        if name not in seen:
            seen.add(name)
            order.append(name)

    for r in rows:                        # 先定列序（按字段首次出现的顺序）
        for k, v in r.items():
            if k in SKIP_KEYS:
                continue
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    if _num(v2) is not None:
                        push(f"{k}.{k2}")
            elif _num(v) is not None:
                push(k)

    for name in ("calc.hold_pct", "calc.build_pct", "calc.downgrade_pct",
                 "calc.upgrade_pct", "calc.upgrade_l1_pct", "calc.upgrade_l2_pct",
                 "calc.upgrade_ambig_pct", "calc.lightning_pct", "calc.other_pct",
                 "calc.decisions_per_game"):
        push(name)

    idx = {name: i for i, name in enumerate(order)}
    mat: list[list] = []
    for r in rows:
        vals: list = [None] * len(order)
        for k, v in r.items():
            if k in SKIP_KEYS:
                continue
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    n = _num(v2)
                    if n is not None:
                        vals[idx[f"{k}.{k2}"]] = n
            else:
                n = _num(v)
                if n is not None:
                    vals[idx[k]] = n
        for k, n in _class_pcts(r).items():
            vals[idx[k]] = n
        mat.append(vals)
    return order, mat


#: 这些字段是**字符串/字典**，`build_table` 不会把它们展平成数值列（`_num` 返回 None），
#: 但 iter 详情窗要显示（例：`explore_f="share"`、`goal_bias_group_cnt={'5': 11, ...}`）。
#: 单独走 `meta_rows` 通道，避免为了显示字符串硬塞进表格。
META_KEYS = (
    "explore_f", "explore_f_shift", "explore_scope",
    "goal_bias_eta_eff", "goal_bias_group_cnt", "goal_bias_goal_cnt", "goal_bias_n_draw",
    "goal_bias_n_hit", "goal_bias_hit_rate", "goal_bias_bias_pct", "goal_bias_none_pct",
    "goal_bias_w", "goal_bias_w_sum", "goal_bias_p_high", "goal_bias_c0",
    "goal_bias_gate_fallback", "goal_bias_gate_eta", "goal_bias_gate_short",
    "goal_bias_gate_min_draw", "goal_bias_eta_anneal", "goal_bias_p_anneal", "logit_bonus_mode",
)


def _rel(run: Path) -> str:
    try:
        return run.relative_to(REPO).as_posix()
    except ValueError:
        return str(run)


def json_safe(obj):
    """把 `NaN` / `Infinity` / `-Infinity` 递归换成 `None`（JSON 没有这些字面量）。

    为什么必须有这一层（2026-11-27 的事故）：`json.dumps(..., allow_nan=False)` 碰到 NaN 会抛
    `ValueError: Out of range float values are not JSON compliant` ⇒ 整个 `/api/progress` 500。
    触发源是 trainer 在 count 模式下仍写 `goal_bias_w_sum: NaN`（该字段已废弃）——**正在跑的 run
    每个 iter 都会写**，所以只能在读端兜住，不能等 trainer 改。
    **语义**：NaN/Inf 一律当"这个值没有" ⇒ 前端显示 `—`，不整页报错。
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


#: `goal_bias_games.csv` 的解析缓存：`{csv_path: ((mtime, size), {iter: {名字: 局数}})}`
_GOAL_CSV_CACHE: dict[str, tuple[tuple[float, int], dict]] = {}


def goal_games_by_iter(run: Path) -> dict:
    """`training_history/<run>/goal_bias_games.csv` → `{iter: {目标类名: 局数}}`。

    CSV 每行一局（列：`iter,game_id,biased,goal_cls,goal_name,...`）。这里只数"该 iter 抽到哪些
    目标类、各几局"；`goal_cls` 为空（未抽中目标）记成 `none`。
    文件不存在 / 读失败 ⇒ `{}`（前端会退化成读 `train.jsonl` 的 `goal_bias_group_cnt`，
    再不行就在窗口里标"该 run 无此字段"）。
    """
    p = run / "goal_bias_games.csv"
    try:
        st = p.stat()
    except OSError:
        return {}
    key = str(p)
    sig = (st.st_mtime, st.st_size)
    hit = _GOAL_CSV_CACHE.get(key)
    if hit and hit[0] == sig:
        return hit[1]
    out: dict[str, dict] = {}
    try:
        with p.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                it = (row.get("iter") or "").strip()
                if not it:
                    continue
                name = (row.get("goal_name") or "").strip()
                if not name:
                    cls = (row.get("goal_cls") or "").strip()
                    name = f"cls{cls}" if cls else "none"
                bucket = out.setdefault(it, {})
                bucket[name] = int(bucket.get(name, 0)) + 1
    except OSError:
        return {}
    _GOAL_CSV_CACHE[key] = (sig, out)
    return out


def _ints(lst, n: int):
    """把 list 前 `n` 个值转成 int；长度不够 / 不是序列 ⇒ `None`。

    NaN/Inf/非数一律当 0（否则 `int(nan)` 会抛 `ValueError: cannot convert float NaN to integer`，
    又是一次 500 —— 由 2026-11-27 的 NaN 回归测试抓到的）。
    """
    if not isinstance(lst, (list, tuple)) or len(lst) < n:
        return None
    out = []
    for x in lst[:n]:
        try:
            v = float(x)
        except (TypeError, ValueError):
            out.append(0)
            continue
        out.append(int(v) if math.isfinite(v) else 0)
    return out


def _ints_any(lst, n_min: int = 1):
    """把 list **全部**元素转成 int（长度 ≥ `n_min` 才收，否则 `None`）。

    给"桶数会变"的直方图用：金币直方图 2026-12-13 从 5 桶（…/200+）扩到 6 桶（…/200-260/260+），
    老 run 的 jsonl 里仍是 5 个数 ⇒ 这里不截断，长度原样传给前端，由前端按长度选桶边界。
    NaN/Inf/非数一律当 0（同 `_ints`，防止 `int(nan)` 抛异常）。
    """
    if not isinstance(lst, (list, tuple)) or len(lst) < n_min:
        return None
    out = []
    for x in lst:
        try:
            v = float(x)
        except (TypeError, ValueError):
            out.append(0)
            continue
        out.append(int(v) if math.isfinite(v) else 0)
    return out


def _iter_wall(run: Path, rows: list) -> tuple[list, str | None]:
    """每 iter 墙钟（秒）+ 数据来源。**不写死数值**：拿不到就是 `None`。

    ① `train.jsonl` 自己有 `wall_iter_s` ⇒ 直接用（精确，`ppo_v3_train` 就是这么记的）；
    ② 没有这个键（例：`ppo_position_train` 目前不记）⇒ 退化用**相邻 ckpt 的 mtime 差值**
       （该 run 每个 iter 存一个 `iter####.pt`，写入时间就在该 iter 结束时 ⇒ 差值是很好的近似，
        误差量级 = 存盘时间，~0.5 s；若某 iter 没存 ckpt 则留 `None`，不猜）；
    ③ 都不行 ⇒ 全 `None`（前端显示 `—`，不给一个假数字）。
    """
    cks: dict[int, float] = {}
    for p in cp.ckpt_list(run):
        m = re.fullmatch(r"iter(\d+)\.pt", p.name)
        if not m:
            continue
        try:
            cks[int(m.group(1))] = p.stat().st_mtime
        except OSError:
            pass
    ck_iters = sorted(cks)
    out: list = []
    source: str | None = None
    for r in rows:
        w = r.get("wall_iter_s")
        if isinstance(w, (int, float)) and math.isfinite(w) and w > 0:
            out.append(float(w))
            source = source or "jsonl"
            continue
        it = r.get("iter")
        it = int(it) if isinstance(it, (int, float)) and math.isfinite(it) else None
        t = cks.get(it) if it is not None else None
        prev = None
        if it is not None:
            for k in reversed(ck_iters):
                if k < it:
                    prev = k
                    break
        if t is not None and prev is not None and t > cks[prev]:
            out.append(round(t - cks[prev], 1))
            source = source or "ckpt"
        else:
            out.append(None)
    return out, source


def live_progress(run: Path) -> dict | None:
    """采样阶段的实时进度 `<run>/live.json`（训练器每完成一局/一块就覆盖一次，另有 10 s 心跳）。

    返回 `{phase, iter, done, total, elapsed_s, eta_s, decisions, ts, age_s}`；
    不显示（返回 `None`）的条件：
      * 文件不存在 / 读坏了；
      * `phase == "idle"`（训练自己说"我这轮结束了"）；
      * **超过 180 s 没更新**（训练停了 / 电脑睡了）。⚠️ 这个阈值必须明显大于"一块打局"的耗时：
        64 局 / 8 workers、每局 40 s ⇒ 一块 4 局 ≈ 160 s，阈值太小会让卡片闪一下不见再冒出来
        （用户实测到的问题）；训练器现在还有 10 s 心跳，正常情况下 age 不会超过 ~15 s。
    """
    p = run / "live.json"
    try:
        st = p.stat()
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    if str(d.get("phase") or "") == "idle":
        return None
    age = max(0.0, time.time() - st.st_mtime)
    if age > 180:
        return None
    out = {k: d.get(k) for k in ("phase", "iter", "done", "total", "elapsed_s", "eta_s",
                                 "decisions", "ts")}
    out["age_s"] = round(age, 1)
    return out


def payload_progress(run: Path) -> dict:
    rows = cp._load(run)
    if not rows:
        return {"ok": False, "error": f"{run.name}: train.jsonl 还没有内容",
                "run": {"name": run.name, "rel": _rel(run)}}
    total = cp.resolve_total(run)
    st = cp.stats(run, rows, total)
    kind = detect_kind(rows)
    cks = cp.ckpt_list(run)
    if kind == "position":
        st = _position_stats(run, rows, total, cks)
    elif kind in ("leaf", "tree"):
        st = _leaf_stats(run, rows, total)
    now = time.time()
    cols, mat = build_table(rows, kind=kind)
    # 每 iter 耗时：`train.jsonl` 的 `wall_iter_s` 优先，没有就用相邻 ckpt 的 mtime 差值（`_iter_wall`）。
    # 补成**列**（而不是单独的 payload 字段）⇒ 数字表 / iter 明细 / 自定义指标 三处都能直接用。
    walls, wall_source = _iter_wall(run, rows)
    cols = list(cols)
    if "wall_iter_s" not in cols:
        # 插在"决策/update"附近，而不是甩到 120 个 pos.* 列的末尾（明细里好找）
        for anchor in ("wall_train_s", "decisions", "iter"):
            if anchor in cols:
                idx = cols.index(anchor) + 1
                break
        else:
            idx = len(cols)
        cols.insert(idx, "wall_iter_s")
        for v, w in zip(mat, walls):
            v.insert(idx, w)
    else:
        wi = cols.index("wall_iter_s")
        for v, w in zip(mat, walls):
            if w is not None:
                v[wi] = w
    # 每个 iter 的 24 类原始计数（与 `rows` 一一对应）——给前端的"点数字看桶内明细"用。
    # 单独一个字段而不是 24 个 `calc.*` 列：既不撑宽表格，也不污染"自定义指标"下拉。
    hist24 = []
    for r in rows:
        # 只有**动作类**模式才有 class_hist（24 类计数）；位置模式没有，叶子模式也没有
        # （它的动作构成在 `actions.<类>` 里，是"被选次数"不是"24 类直方图"）
        hist24.append(None if kind != "class" else (_ints(r.get("class_hist"), 24) or [0] * 24))
    # 金币直方图（**桶数不固定**：新 run 6 桶 ‹<50/50-100/100-150/150-200/200-260/260+›，
    # 老 run 5 桶、最右是 200+；见 `ppo_v3_collect` 的 coins_hist）。老 run 没这个字段 ⇒ None
    coins_hist = [_ints_any(r.get("coins_hist"), 5) for r in rows]
    # 该 iter 抽到哪些目标类（CSV 优先；前端还会退化成读 train.jsonl 的 goal_bias_group_cnt）
    goal_games = goal_games_by_iter(run)
    # 每类的**累计**执行次数（= explore 的 `N_i`，退火 `f = 1/(max(0,N-K)+eps)` 用的那个值）
    # + 累计"可用"次数。`train.jsonl` 的 `explore_counts` / `explore_avail_counts` 都是**累计**值，
    # 与 `<run>/explore_counts.csv` 的 `n_cum` / `n_avail_cum` 逐位一致（e22c iter15 已核对）。
    explore_counts = [_ints(r.get("explore_counts"), 24) for r in rows]
    explore_avail = [_ints(r.get("explore_avail_counts"), 24) for r in rows]
    # 字符串/字典型字段（iter 详情窗用；表格里不展平）。走一遍 `json_safe`：count 模式下
    # `goal_bias_w_sum` 会写成 NaN（字段已废弃）⇒ 在这里就变成 None，前端显示 `—`。
    meta_rows = [json_safe({k: r.get(k) for k in META_KEYS if k in r}) for r in rows]
    return {
        "ok": True,
        "kind": kind,
        "run": {"name": run.name, "rel": _rel(run)},
        "total": total,
        "stats": st,
        "ckpt_count": len(cks),
        "ckpts": [{"name": c.name,
                   "mb": round(c.stat().st_size / 1e6, 2),
                   "age_s": now - c.stat().st_mtime,
                   "mtime": c.stat().st_mtime} for c in cks[-6:]],
        "cols": cols,
        "rows": mat,
        "class_hist": hist24,
        # 每 iter 耗时的来源：`jsonl`（精确）/ `ckpt`（用相邻 ckpt mtime 差值推算）/ None（都没有）
        "wall_source": wall_source,
        # 采样阶段的实时进度（训练器每完成一局/一块写一次 `<run>/live.json`）；没有就是 None
        "live": live_progress(run),
        "coins_hist": coins_hist,
        "explore_counts": explore_counts,
        "explore_avail": explore_avail,
        "goal_games": goal_games,
        "meta_rows": meta_rows,
        "server_ts": now,
    }


def _position_stats(run: Path, rows: list[dict], total: int | None,
                    checkpoints: list[Path]) -> dict:
    """Position trainer logs no wall times; adjacent checkpoint times give ETA."""
    f = run / "train.jsonl"
    done = int(rows[-1].get("iter", len(rows)))
    recent = checkpoints[-11:]
    intervals = [b.stat().st_mtime - a.stat().st_mtime for a, b in zip(recent, recent[1:])]
    intervals = [v for v in intervals if v > 0]
    avg = sum(intervals) / len(intervals) if intervals else None
    last = rows[-1]
    speed = int(last.get("decisions", 0) or 0) / avg if avg else None
    mtime = f.stat().st_mtime
    return {"iters_done": done, "n_rows": len(rows),
            "decisions_total": sum(int(r.get("decisions", 0) or 0) for r in rows),
            "speed_last": speed, "speed_avg": speed, "per_iter_avg_s": avg,
            "eta_s": avg * max(0, total - done) if avg and total else None,
            "age_s": time.time() - mtime, "last_write_ts": mtime,
            "started_ts": recent[0].stat().st_mtime - avg if recent and avg else None}


def _leaf_stats(run: Path, rows: list[dict], total: int | None) -> dict:
    """叶子评分 PPO（`ppo_leaf_train.py`）的 ETA / 速度。

    它的 jsonl 没有 `decisions_per_s` / `wall_rollout_s` 这类旧字段，`cp.stats()` 会把 `speed_*`
    算成 0（看着像"训练停了"）。这里用 `wall_iter_s`（它自己记的，精确）算：
    速度 = decisions / wall_iter_s；每 iter 均速 = 最近 10 个 `wall_iter_s` 的均值。
    """
    f = run / "train.jsonl"
    last = rows[-1]
    done = int(last.get("iter", len(rows) - 1)) + 1
    walls = [_num(r.get("wall_iter_s")) for r in rows]
    walls = [w for w in walls if w and w > 0]
    recent = walls[-10:]
    avg = sum(recent) / len(recent) if recent else None
    dts = [_num(r.get("decisions")) or 0 for r in rows]
    last_dec = dts[-1] if dts else 0
    last_wall = _num(last.get("wall_iter_s"))
    mtime = f.stat().st_mtime
    return {"iters_done": done, "n_rows": len(rows),
            "decisions_total": int(sum(dts)),
            "speed_last": (last_dec / last_wall) if last_wall else None,
            "speed_avg": (sum(dts) / sum(walls)) if walls and sum(walls) > 0 else None,
            "per_iter_avg_s": avg,
            "eta_s": avg * max(0, total - done) if avg and total else None,
            "age_s": time.time() - mtime, "last_write_ts": mtime,
            "started_ts": (mtime - sum(walls)) if walls else None}


def payload_runs() -> dict:
    # 每次请求都要 stat/读 35+ 个 run 的尾巴，没必要比自己刷新的间隔还勤
    global _RUNS_CACHE
    if _RUNS_CACHE is not None and time.time() - _RUNS_CACHE[0] < 2.0:
        return _RUNS_CACHE[1]
    now = time.time()
    out = []
    for p in cp._runs():
        f = p / "train.jsonl"
        try:
            st = f.stat()
        except OSError:
            continue
        last = _tail_row(f)
        out.append({
            "name": p.name,
            "rel": _rel(p),
            "age_s": now - st.st_mtime,
            "iters": (int(last.get("iter", 0)) + (0 if "n_position" in last else 1)) if last else None,
            "size_mb": round(st.st_size / 1e6, 2),
            "mtime": st.st_mtime,
        })
    res = {"runs": out, "server_ts": now}
    _RUNS_CACHE = (now, res)
    return res


def _find_run(arg: str) -> Path | None:
    if not arg:
        runs = cp._runs()
        return runs[0] if runs else None
    p = Path(arg)
    if not p.is_absolute():
        cand = REPO / p
        p = cand if cand.exists() else p
    if p.is_dir() and (p / "train.jsonl").is_file():
        return p
    # 也允许只给 run 名（自动补到 training_history/ 下）
    alt = cp.HIST / arg
    return alt if (alt / "train.jsonl").is_file() else None


class Handler(BaseHTTPRequestHandler):
    server_version = "check-progress/1.0"
    verbose = False

    def log_message(self, fmt, *args):     # noqa: A003
        if self.verbose:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------- 发送 ----------
    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        """写响应。浏览器刷新/关标签/切 run 时会中途掐断连接（Windows 上是 WinError 10053
        ConnectionAbortedError），这属于正常现象，不能让它变成 traceback 甚至 500 处理里的二次异常。"""
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)
        except OSError:                    # BrokenPipe/ConnectionReset/ConnectionAborted 都是它的子类
            self.close_connection = True

    def _json(self, obj, code: int = 200) -> None:
        # `json_safe`：NaN/Inf → None。trainer 可能写出 NaN（例如 count 模式下废弃的
        # `goal_bias_w_sum`），`allow_nan=False` 会直接抛错 ⇒ 整页 500。这里兜住，前端显示 `—`。
        body = json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        ctype = MIME.get(path.suffix.lower(), "application/octet-stream")
        self._send(200, path.read_bytes(), ctype)

    # ---------- 路由 ----------
    def do_GET(self):                      # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                self._file(STATIC / "index.html")
            elif u.path in ("/app.js", "/style.css"):
                self._file(STATIC / u.path.lstrip("/"))
            elif u.path == "/api/runs":
                self._json(payload_runs())
            elif u.path == "/api/progress":
                run = _find_run((qs.get("run") or [""])[0].strip())
                if run is None:
                    self._json({"ok": False, "error": "找不到这个 run（没有 train.jsonl）"}, 404)
                    return
                self._json(payload_progress(run))
            elif u.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as exc:                                  # noqa: BLE001
            # 面板出问题也要能看到信息，而不是浏览器里一片空白；
            # 但客户端已经断开时别再往同一个死 socket 上写（否则又是一层 traceback）
            self.close_connection = True
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


class Server(ThreadingHTTPServer):
    """线程版 HTTP server：把"客户端正常断开"这类 OSError 的 traceback 吞掉，避免刷屏。"""
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, OSError):        # WinError 10053/10054、BrokenPipe… 都是客户端先走了
            return
        super().handle_error(request, client_address)


def serve(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PPO 训练进度可视化面板（左表 + 右图）")
    ap.add_argument("run_dir", nargs="?", default="", help="training_history/ppo_v3_xxx（默认最近修改的）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--interval", type=float, default=3.0, help="页面自动刷新间隔秒（默认 3）")
    ap.add_argument("--no-open", dest="open", action="store_false", help="不自动开浏览器")
    ap.add_argument("--verbose", action="store_true", help="打印每个请求日志")
    ap.add_argument("--tries", type=int, default=20, help="端口被占时向后找多少个端口")
    a = ap.parse_args(argv)

    if not STATIC.is_dir():
        print(f"缺少前端目录：{STATIC}")
        return 1

    run = _find_run(a.run_dir)
    if run is None and a.run_dir:
        print(f"找不到 run：{a.run_dir}")
        return 1

    Handler.verbose = a.verbose
    httpd = None
    port = a.port
    for _ in range(max(1, a.tries)):
        try:
            httpd = Server((a.host, port), Handler)
            break
        except OSError as exc:
            print(f"端口 {port} 不可用（{exc}），换下一个…")
            port += 1
    if httpd is None:
        print("没找到可用端口")
        return 1

    url = f"http://{a.host}:{port}/"
    print(f"面板已启动：{url}")
    print(f"   run   : {_rel(run) if run else '（还没找到 run，页面会空着）'}")
    print(f"   间隔  : 页面默认 {a.interval:g}s 自动刷新（页面上可改）")
    print("   Ctrl+C 退出")
    sys.stdout.flush()
    if a.open:
        try:
            webbrowser.open(url)
        except Exception:                                         # noqa: BLE001
            pass
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n再见。")
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1:]))
