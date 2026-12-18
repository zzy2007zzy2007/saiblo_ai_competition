"""PPO 训练来源：run 列表 + 9 条曲线 + 最近 iter 表。

统计口径**直接复用** `code/check_progress.py`（`resolve_total / stats / _load`），
所以网页上的 iter/ETA/速度 和 `python code/check_progress.py` 命令行里看到的**同一个数**。
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import cache
from . import _common as C
from .base import BaseSource, Card, Param, Series, Table, register

#: 升级类按**目标塔型**分组（basic = 0 级）。口径只有一份，定义写 `check_progress_web.py`。
#: 目标塔型 < 10 = **L1**（类 1/5/9 = HEAVY/QUICK/MORTAR）；≥ 10 = **L2**（类 2..15 里除 13）；
#: **类 13 = 歧义**（24 类空间没有 `BASIC→PRODUCER` 的独立通道，`TowerType.PRODUCER` 被并进 13
#: ⇒ 同一类号可能落成 L1 的 `basic→PRODUCER` 或 L2 的 `PRODUCER→PRODUCER_+`），单列、不计入 L1/L2。
try:                                              # noqa: SIM105
    _UPG1, _UPG2, _AMBIG = C.UPG1_CLASSES, C.UPG2_CLASSES, C.AMBIG_CLASSES
except Exception:                                 # noqa: BLE001
    _UPG1, _UPG2, _AMBIG = (1, 5, 9), (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15), (13,)

#: 曲线列：名字 -> (取值函数, 单位, 说明)
CURVES = {
    "loss_pi": (lambda r: r.get("loss_pi"), "", "策略损失"),
    "entropy": (lambda r: r.get("entropy"), "nats", "策略熵"),
    "hold_pct": (lambda r: r.get("hold_pct"), "%", "HOLD 占决策比"),
    "build_pct": (lambda r: _cls_pct(r, 0), "%", "建塔占决策比"),
    "downgrade_pct": (lambda r: _cls_pct(r, 16), "%", "拆塔占决策比"),
    "upgrade_l1_pct": (lambda r: _cls_pct_set(r, _UPG1), "%", "升L1占决策比（目标塔型 < 10，类 1/5/9）"),
    "upgrade_l2_pct": (lambda r: _cls_pct_set(r, _UPG2), "%", "升L2占决策比（目标塔型 ≥ 10，不含歧义类 13）"),
    "upgrade_ambig_pct": (lambda r: _cls_pct_set(r, _AMBIG), "%", "歧义类 13 占决策比（一/二级混合）"),
    "lightning_pct": (lambda r: _cls_pct(r, 17), "%", "闪电占决策比"),
    "other_pct": (lambda r: _cls_pct_set(r, C.OTHER_CLASSES), "%",
                  "其他动作占决策比（EMP/偏转/急避/基地产速/基地产蚁 = 类 18-22）"),
    "clip_frac": (lambda r: r.get("clip_frac"), "", "PPO 裁切比例"),
    "approx_kl": (lambda r: r.get("approx_kl"), "", "近似 KL（对旧策略）"),
    "decisions_per_s": (lambda r: r.get("decisions_per_s"), "/s", "决策吞吐"),
    "wall_iter_s": (lambda r: r.get("wall_iter_s"), "s", "每个 iter 耗时"),
    "r_sum_per_game": (lambda r: r.get("r_sum_per_game"), "", "reward/局（seat0 视角）"),
}


def _cls_pct(r: dict, idx: int):
    ch = r.get("class_hist") or []
    d = max(1, int(r.get("decisions", 1) or 1))
    return (100.0 * ch[idx] / d) if len(ch) > idx else None


def _cls_pct_set(r: dict, idxs) -> float | None:
    """给定类集合 → 占决策数的百分比（`升级% = 升1级% + 升2级% + 生产系%`）。"""
    ch = r.get("class_hist") or []
    if not ch:
        return None
    d = max(1, int(r.get("decisions", 1) or 1))
    return 100.0 * sum(ch[i] for i in idxs if i < len(ch)) / d


@register
class PpoTrain(BaseSource):
    name = "ppo_train"
    title = "PPO 训练"
    order = 20

    # ---------------------------------------------------------------- params
    def params(self) -> list[Param]:
        runs = C.ppo_runs()
        opts = [(r["name"], f'{r["name"]} · {r["iters_done"]} iter · {C.fmt_age(r["age_s"])}')
                for r in runs[:40]]
        return [Param("run", "选 run", opts, default=runs[0]["name"] if runs else "")]

    def _sel(self):
        runs = C.ppo_runs()
        want = (self.p or {}).get("run") or ""
        for r in runs:
            if r["name"] == want:
                return r, runs
        return (runs[0] if runs else None), runs

    # ---------------------------------------------------------------- cards
    def cards(self) -> list[Card]:
        sel, runs = self._sel()
        running = [r for r in runs if r["state"] == "running"]
        out = [Card("PPO run 数", str(len(runs)),
                    f"正在跑 {len(running)} 个（train.jsonl 最近 2 分钟内有写入；"
                    f"2~10 分钟 = 可能卡住）",
                    state="running" if running else "done")]
        for r in runs:
            detail = (f"位置更新 {int(r['n_position'] or 0):,} · "
                      f"每 iter {(r['per_iter_avg_s'] or 0):.0f}s"
                      if r.get("kind") == "position" else
                      f"树搜索 PPO · 胜 {_f(r.get('wins'), 0)}/{_f(r.get('games'), 0)} · "
                      f"每 iter {(r['per_iter_avg_s'] or 0):.0f}s"
                      if r.get("kind") == "tree" else
                      f"叶/根 {_f(r.get('mean_candidates'), 1)} · 改动作 {_f(100 * (r.get('greedy_action_change') or 0), 1)}% · "
                      f"胜 {_f(r.get('wins'), 0)}/{_f(r.get('games'), 0)} · 每 iter {(r['per_iter_avg_s'] or 0):.0f}s"
                      if r.get("kind") == "leaf" else
                      f"{(r['speed_last'] or 0):,.0f} 决策/s · "
                      f"每 iter {(r['per_iter_avg_s'] or 0):.0f}s · hold {_f(r['hold_pct'])}")
            out.append(Card(
                f"训练中 · {r['name']}",
                f"{r['iters_done']}/{r['total'] or '?'} iter"
                + (f"（{100 * r['iters_done'] / r['total']:.0f}%）" if r["total"] else ""),
                f"ETA {C.fmt_eta(r['eta_s'])} · {detail}",
                state="running", href=f"#?s=ppo_train&p_run={r['name']}"))
        if sel:
            detail = (f"位置更新 {int(sel['n_position'] or 0):,} · "
                      f"epoch0 logp 误差 {_f(sel['ratio_epoch0_logerr'], 7)} · "
                      f"非法 {sel['illegal']} · ckpt {sel['n_ckpt']} 个"
                      if sel.get("kind") == "position" else
                      f"树搜索 PPO · 胜 {_f(sel.get('wins'), 0)}/{_f(sel.get('games'), 0)} · "
                      f"血差 {_f(sel.get('hp_diff'), 2)} · ent {_f(sel['entropy'], 3)} · ckpt {sel['n_ckpt']} 个"
                      if sel.get("kind") == "tree" else
                      f"叶/根 {_f(sel.get('mean_candidates'), 1)} · 改动作 {_f(100 * (sel.get('greedy_action_change') or 0), 1)}% · "
                      f"胜 {_f(sel.get('wins'), 0)}/{_f(sel.get('games'), 0)} · 血差 {_f(sel.get('hp_diff'), 2)} · "
                      f"ckpt {sel['n_ckpt']} 个"
                      if sel.get("kind") == "leaf" else
                      f"hold {_f(sel['hold_pct'])}% · ent {_f(sel['entropy'], 3)} · "
                      f"loss_pi {_f(sel['loss_pi'], 4)} · ckpt {sel['n_ckpt']} 个")
            out.append(Card(
                f"选中 run · {sel['name']}",
                f"{sel['iters_done']}/{sel['total'] or '?'} iter",
                f"{detail} · 最后写入 {C.fmt_age(sel['age_s'])}",
                state=sel["state"]))
            if sel["total"]:
                frac = min(1.0, (sel["iters_done"] or 0) / sel["total"])
                out.append(Card("进度", f"{100 * frac:.1f}%",
                                f"{(sel['iters_done'] or 0) * (sel['per_iter_avg_s'] or 0) // 3600:.1f} h 已跑 · "
                                f"剩余 {C.fmt_dur(sel['eta_s'])}", state=sel["state"]))
        return out

    # ---------------------------------------------------------------- tables
    def tables(self) -> list[Table]:
        sel, runs = self._sel()
        cols = ["run", "类型", "iter", "总", "进度%", "状态", "最后写入", "速度(决策/s)", "每iter(s)",
                "ETA", "hold%", "ent", "loss_pi", "建%", "拆%", "升L1%", "升L2%", "类13%",
                "闪%", "其他%", "ckpt", "train.jsonl(MB)", "改动作%", "叶/根"]
        rows = []
        for r in runs:
            rows.append([
                r["name"], {"position": "位置", "leaf": "叶子", "tree": "树搜索"}.get(r.get("kind"), "动作类"),
                r["iters_done"], r["total"] or "",
                round(100 * (r["iters_done"] or 0) / r["total"], 1) if r["total"] else "",
                _ZH.get(r["state"], r["state"]), C.fmt_age(r["age_s"]),
                round(r["speed_last"] or 0), round(r["per_iter_avg_s"] or 0, 1),
                C.fmt_dur(r["eta_s"]) if r["eta_s"] else "",
                _f(r["hold_pct"], 1), _f(r["entropy"], 3), _f(r["loss_pi"], 4),
                _f(r["build_pct"], 2), _f(r["downgrade_pct"], 2),
                _f(r["upgrade_l1_pct"], 2), _f(r["upgrade_l2_pct"], 2), _f(r["upgrade_ambig_pct"], 2),
                _f(r["lightning_pct"], 2), _f(r["other_pct"], 2), r["n_ckpt"], _f(r["size_mb"], 2),
                # 叶子评分 PPO 专有（其它 kind 留空）：贪心改动作%、每个根的候选叶数
                _f(100 * r["greedy_action_change"], 1) if r.get("kind") == "leaf" else "",
                _f(r.get("mean_candidates"), 1) if r.get("kind") == "leaf" else "",
            ])
        out = [Table(cols, rows, title=f"run 列表（{len(runs)} 个，按 train.jsonl mtime 倒序）",
                     note="点表头排序。『速度』= 最近一个 iter 的 decisions/s；『每iter』= 最近 10 iter 均值。"
                          "『类型』：动作类（旧的类 PPO）/ 位置（位置 PPO）/ 叶子（ppo_leaf：根叶共享修正器，"
                          "见 docs/plan_ppo_leaf_scorer_20261214.md）；叶子 run 的 hold/建/拆… 这些列来自 class_hist，"
                          "它没有 ⇒ 留空（别当成 0）。",
                     raw=[r["rel"] for r in runs])]
        if sel:
            if sel.get("kind") == "position":
                out.extend(self._position_tables(sel))
            elif sel.get("kind") == "leaf":
                out.extend(self._leaf_tables(sel))
            elif sel.get("kind") == "tree":
                out.extend(self._tree_tables(sel))
            else:
                out.append(self._iter_table(sel))
        return out

    def _leaf_tables(self, sel) -> list[Table]:
        """叶子评分 PPO（ppo_leaf）的两张表：逐 iter 指标 + 最新 iter 的采样耗时分解。"""
        rows_all = cache.cached("jsonl", Path(sel["dir"]) / "train.jsonl", cache.load_jsonl) or []
        cols = ["iter", "局", "决策", "决策/局", "可训练", "候选叶", "叶/根", "胜率%", "血差", "改动作%", "跨类%",
                "二类采样%", "|f|均值", "饱和%", "熵", "类H", "位置H", "KL", "clip%", "采样(s)", "更新(s)"]
        rows = []
        for r in rows_all[-100:]:
            d = _num(r.get("decisions"), 1.0) or 1.0
            g = _num(r.get("games"), 0.0)
            rows.append([
                r.get("iter"), int(g), int(_num(r.get("decisions"))),
                _f(d / g if g else None, 1),
                int(_num(r.get("active"))),
                int(_num(r.get("leaves"))), _f(r.get("mean_candidates"), 1),
                _f(100 * _num(r.get("wins")) / g if g else None, 1), _f(r.get("hp_diff"), 2),
                _f(100 * _num(r.get("greedy_action_change")), 1),
                _f(100 * _num(r.get("greedy_class_change")), 1),
                _f(100 * _num(r.get("second_class_rate")), 1),
                _f(r.get("mean_abs_correction"), 3), _f(100 * _num(r.get("saturated_frac")), 2),
                _f(r.get("entropy"), 3), _f(r.get("class_entropy"), 3), _f(r.get("pos_entropy"), 3),
                _f(r.get("approx_kl"), 6), _f(100 * _num(r.get("clip_frac")), 3),
                _f(r.get("rollout_s"), 1), _f(r.get("update_s"), 1),
            ])
        main = Table(cols, rows, title=f"{sel['name']} · 叶子评分 PPO 最近 {len(rows)} iter",
                     note="每个根（一次决策）：冻结动作网给合法 Top-2 类 → 展开全部候选落点 → 每个候选一次静默 H16 → "
                          "冻结 critic 打底 b + 可训练修正 fθ → 联合概率 P(类)·P(位置|类) 采样。"
                          "『可训练』= active（去掉全终局/单候选的强制步）；『改动作%』= 新分数 argmax 与零修正 argmax "
                          "选出的具体动作不同的比例（同根比较）；『跨类%』= 其中跨动作类的比例；『二类采样%』= 有两个类时采到第二类的比例；"
                          "『胜率%』是训练对局（有采样温度），不是贪心评测。")
        out = [main]
        last = rows_all[-1] if rows_all else {}
        timing = last.get("timing") or {}
        if timing:
            tot = sum(v for v in (_num(x) for x in timing.values()) if v > 0) or 0.0
            order = ["decision_s", "candidates_s", "advance_s", "encode_s", "critic_s", "total_s"]
            keys = [k for k in order if k in timing] + [k for k in timing if k not in order]
            trows = [[k, _f(timing.get(k), 1), _f(100 * _num(timing.get(k)) / tot if tot else None, 1)]
                     for k in keys]
            out.append(Table(["阶段", "秒（worker 内累加）", "占比%"], trows,
                             title=f"最新 iter（iter {last.get('iter')}）采样耗时分解",
                             note="这些秒数是 **worker 内训练方决策的累加**（不是墙钟）；"
                                  "『占比』分母 = 各阶段之和。rollout_s 才是主进程墙钟（含 IPC/等待）。"))
        return out

    def _tree_tables(self, sel) -> list[Table]:
        """树搜索 PPO（ppo_tree_train.py，2026-12-17）的逐 iter 表：没有 class_hist / leaves，用 actions + audit。"""
        rows_all = cache.cached("jsonl", Path(sel["dir"]) / "train.jsonl", cache.load_jsonl) or []
        cols = ["iter", "局", "决策", "决策/局", "可训练", "采样改%", "Q改%", "强制步%", "来源/根",
                "HOLD%", "建%", "拆%", "升级%", "闪%", "其他%", "|f|均值", "熵", "KL", "clip%",
                "采样(s)", "更新(s)"]
        rows = []
        for r in rows_all[-100:]:
            d = _num(r.get("decisions"), 1.0) or 1.0
            g = _num(r.get("games"), 0.0)
            au = r.get("audit") or {}
            act = r.get("actions") or {}

            def cnt(c):
                return _num(act.get(str(c)), 0.0)

            rows.append([
                r.get("iter"), int(g), int(_num(r.get("decisions"))),
                _f(d / g if g else None, 1),
                int(_num(r.get("active"))),
                _f(100 * _num(au.get("sample_changed")) / d, 1),
                _f(100 * _num(au.get("q_changed")) / d, 1),
                _f(100 * _num(au.get("forced")) / d, 2),
                _f(r.get("mean_sources"), 1),
                _f(100 * cnt(23) / d, 1), _f(100 * cnt(0) / d, 1), _f(100 * cnt(16) / d, 1),
                _f(100 * sum(cnt(c) for c in range(1, 16)) / d, 2),
                _f(100 * cnt(17) / d, 2), _f(100 * sum(cnt(c) for c in range(18, 23)) / d, 2),
                _f(r.get("mean_abs_correction"), 3), _f(r.get("entropy"), 3),
                _f(r.get("approx_kl"), 6), _f(100 * _num(r.get("clip_frac")), 2),
                _f(r.get("rollout_s"), 1), _f(r.get("update_s"), 1),
            ])
        return [Table(cols, rows, title=f"{sel['name']} · 树搜索 PPO（ppo_tree）最近 {len(rows)} iter",
                      note="quiet-PUCT 整棵树的 PPO：根保留的具体动作按 Q 做温度 1 的 softmax 采样（训练时），部署按访问次数贪心。"
                           "『采样改%』= 采样动作 ≠ 访问贪心 的决策占比；『Q改%』= 根上 Q argmax ≠ 访问贪心 的占比；"
                           "『强制步%』= 菜单 forced 的占比。actions 只按 24 类计数 ⇒ 升级% 是类 1..15 合并，不拆 L1/L2。")]

    def _position_tables(self, sel) -> list[Table]:
        rows_all = cache.cached("jsonl", Path(sel["dir"]) / "train.jsonl", cache.load_jsonl) or []
        cols = ["iter", "局", "决策", "位置更新", "位置占比%", "ent", "KL", "clip%",
                "epoch0 |Δlogp|", "非法", "建塔位置", "降级位置", "闪电位置", "辅助奖励绝对和"]
        rows = []
        for r in rows_all[-100:]:
            bc = r.get("by_class") or {}
            d = int(r.get("decisions", 0) or 0)
            n = int(r.get("n_position", 0) or 0)
            rows.append([r.get("iter"), r.get("games"), d, n,
                         _f(100 * n / d if d else None, 2), _f(r.get("entropy"), 4),
                         _f(r.get("approx_kl"), 7),
                         _f(100 * _num(r.get("clip_frac")), 3),
                         _f(r.get("ratio_epoch0_logerr"), 8), r.get("illegal"),
                         (bc.get("0") or {}).get("n", 0),
                         (bc.get("16") or {}).get("n", 0),
                         (bc.get("17") or {}).get("n", 0),
                         _f(r.get("aux_abs"), 3)])
        main = Table(cols, rows, title=f"{sel['name']} · 位置 PPO 最近 {len(rows)} iter",
                     note="位置占比的分母是双方所有决策；位置更新只来自轮换的训练座位。"
                          "KL/熵/clip 是位置策略指标，未包含固定的动作类网。")
        last = rows_all[-1] if rows_all else {}
        detail = last.get("by_class") or {}
        coverage = Table(["动作类", "可用", "被选", "位置更新", "回报均值", "位置优势均值"],
                         [[c, (detail.get(str(c)) or {}).get("available", 0),
                           (detail.get(str(c)) or {}).get("selected", 0),
                           (detail.get(str(c)) or {}).get("n", 0),
                           _f((detail.get(str(c)) or {}).get("raw_mean"), 3),
                           _f((detail.get(str(c)) or {}).get("adv_mean"), 3)]
                          for c in range(21)],
                         title="最新 iter：各位置通道采样覆盖",
                         note="零样本通道正常：固定 E3 类网主要使用少数动作类。")
        return [main, coverage]

    def _iter_table(self, sel) -> Table:
        f = Path(sel["dir"]) / "train.jsonl"
        rows_all = cache.cached("jsonl", f, cache.load_jsonl) or []
        tail = rows_all[-100:]
        cols = ["iter", "games", "decisions", "决策/局", "ent", "hold%", "建%", "拆%",
                "升L1%", "升L2%", "类13%", "闪%", "其他%",
                "clip_frac", "approx_kl", "loss_pi", "iter耗时(s)", "决策/s", "闸门"]
        rows = []
        for r in tail:
            ch = r.get("class_hist") or [0] * 24
            d = max(1, int(r.get("decisions", 1) or 1))
            g = int(r.get("games", 0) or 0)
            rows.append([
                int(r.get("iter", 0)), g, int(r.get("decisions", 0) or 0),
                round(d / g if g else 0, 1), _f(r.get("entropy"), 4),
                _f(r.get("hold_pct"), 1),
                round(100 * ch[0] / d, 2), round(100 * ch[16] / d, 2),
                _f(_cls_pct_set(r, _UPG1), 2), _f(_cls_pct_set(r, _UPG2), 2),
                _f(_cls_pct_set(r, _AMBIG), 2),
                round(100 * ch[17] / d, 2),
                round(_cls_pct_set(r, C.OTHER_CLASSES), 2),
                _f(r.get("clip_frac"), 5), _f(r.get("approx_kl"), 6), _f(r.get("loss_pi"), 6),
                _f(r.get("wall_iter_s"), 1), round(_num(r.get("decisions_per_s"))),
                r.get("gates_pass"),
            ])
        return Table(cols, rows,
                     title=f"{sel['name']} · 最近 {len(tail)} 个 iter（共 {len(rows_all)} 行）",
                     note="『建/拆/升L1/升L2/类13/闪/其他%』都是**占决策数**的比例，"
                          "分类维度是**目标塔型**：< 10 = L1（类 1/5/9 = HEAVY/QUICK/MORTAR），"
                          "≥ 10 = L2（类 2/3/4/6/7/8/10/11/12/14/15）。"
                          "『类13%』是**歧义类**（24 类空间没有 `BASIC→PRODUCER` 的独立通道，"
                          "`basic→PRODUCER`(L1) 与 `PRODUCER→PRODUCER_+`(L2) 共用类 13），"
                          "单列且**不计入** L1/L2；升L1+升L2+类13 = 原来的『升级%』。"
                          "『其他%』= 类 18-22（EMP/偏转/急避/基地产速/基地产蚁）——"
                          "**加上 HOLD/建/拆/升/闪/其他 正好铺满 24 类，各项之和 = 100%**。"
                          "新 run 的 `train.jsonl` 另有 `upg_trans_hist/upg_l1/upg_l2/upg_producer_root`，"
                          "可以精确拆开（对局日志的 `UPGRADE_TOWER(..., child_type)` 天生不需要混合列）。")

    # ---------------------------------------------------------------- series
    def series(self) -> list[Series]:
        sel, _ = self._sel()
        if not sel:
            return []
        f = Path(sel["dir"]) / "train.jsonl"
        rows = cache.cached("jsonl", f, cache.load_jsonl) or []
        if len(rows) < 2:
            return []
        rows = rows[-400:]
        x = [int(r.get("iter", i)) for i, r in enumerate(rows)]
        if sel.get("kind") == "position":
            curves = (("n_position", "位置更新数", ""),
                      ("entropy", "位置策略熵", "nats"),
                      ("approx_kl", "位置策略 KL", ""),
                      ("clip_frac", "位置 PPO 裁切比例", ""),
                      ("ratio_epoch0_logerr", "更新前 logp 对齐误差", ""))
            out = [Series(name=k, x=x, y=[r.get(k) for r in rows], title=title, unit=unit)
                   for k, title, unit in curves]
            for cls, title in ((0, "建塔位置样本"), (16, "降级位置样本"), (17, "闪电位置样本")):
                out.append(Series(name=f"position_class_{cls}", x=x,
                                  y=[(r.get("by_class") or {}).get(str(cls), {}).get("n", 0)
                                     for r in rows], title=title))
            return out
        if sel.get("kind") == "leaf":
            curves = (("mean_candidates", "候选叶/根", ""),
                      ("leaves", "候选叶总数 / iter", ""),
                      ("entropy", "联合策略熵（总）", "nats"),
                      ("class_entropy", "类熵", "nats"),
                      ("pos_entropy", "位置条件熵", "nats"),
                      ("approx_kl", "联合 PPO KL", ""),
                      ("clip_frac", "clip 比例", ""),
                      ("greedy_action_change", "贪心改动作比例", ""),
                      ("greedy_class_change", "跨类改动作比例", ""),
                      ("mean_abs_correction", "平均 |f|", ""),
                      ("grad_norm", "grad norm", ""),
                      ("hp_diff", "平均血差", ""),
                      ("rollout_s", "采样耗时", "s"),
                      ("update_s", "更新耗时", "s"))
            return [Series(name=k, x=x, y=[r.get(k) for r in rows], title=title, unit=unit)
                    for k, title, unit in curves]
        if sel.get("kind") == "tree":
            d = [max(1.0, _num(r.get("decisions"), 1.0)) for r in rows]
            au = [(r.get("audit") or {}) for r in rows]
            curves = (("entropy", "策略熵", "nats", [r.get("entropy") for r in rows]),
                      ("approx_kl", "PPO KL", "", [r.get("approx_kl") for r in rows]),
                      ("clip_frac", "clip 比例", "", [r.get("clip_frac") for r in rows]),
                      ("mean_abs_correction", "平均 |f|", "", [r.get("mean_abs_correction") for r in rows]),
                      ("saturated_frac", "饱和比例", "", [r.get("saturated_frac") for r in rows]),
                      ("sample_changed_pct", "采样改动作 %（Q softmax vs 访问贪心）", "%",
                       [100 * _num(a.get("sample_changed")) / dd for a, dd in zip(au, d)]),
                      ("q_changed_pct", "Q argmax 改动作 %", "%",
                       [100 * _num(a.get("q_changed")) / dd for a, dd in zip(au, d)]),
                      ("hp_diff", "平均血差", "", [r.get("hp_diff") for r in rows]),
                      ("mean_sources", "来源 / 根", "", [r.get("mean_sources") for r in rows]),
                      ("mean_gold", "平均金币", "", [r.get("mean_gold") for r in rows]),
                      ("rollout_s", "采样耗时", "s", [r.get("rollout_s") for r in rows]),
                      ("update_s", "更新耗时", "s", [r.get("update_s") for r in rows]))
            return [Series(name=k, x=x, y=ys, title=title, unit=unit) for k, title, unit, ys in curves]
        out = []
        for name, (get, unit, desc) in CURVES.items():
            ys = [get(r) for r in rows]
            if all(v is None for v in ys):
                continue
            out.append(Series(name=name, x=x, y=ys, unit=unit, title=f"{desc}（{name}）"))
        return out

    # ---------------------------------------------------------------- view（原版面板）
    def view(self) -> str:
        """**直接用原来的 PPO 面板**（`code/progress_web/` + `check_progress_web.py` 的
        `/api/runs` `/api/progress`）嵌进来，而不是另写一套。

        原因：原面板是 canvas 画的 13 张图 + 133 个指标可选的逐 iter 明细 + 行数/时间窗/
        悬停比对，重写一遍既费事又必然会跟原版漂移；而它本来就是**只读 + 零依赖**的静态页面，
        换个路由（`/ppo`）直接 iframe 就能用。数据仍走同一个 `check_progress.stats()`，
        所以和 `--list` / `python code/check_progress.py` 的数字一定一致。
        """
        sel, _ = self._sel()
        if sel and sel.get("kind") == "position":
            return ""  # 新看板通用组件；旧动作类 iframe 会把缺失的 class_hist 误画为 0%
        name = (sel or {}).get("name", "")
        from urllib.parse import quote
        src = "/ppo" + (f"?run={quote(name)}" if name else "")
        bar = (
            '<div class="pv-bar">'
            '<span class="pv-t">PPO 面板 <span class="muted">· 原版 check_progress_web（canvas 13 图 / '
            '逐 iter 明细 / 行数·时间窗）</span></span>'
            f'<a class="pv-link" href="{src}" target="_blank" rel="noopener">新窗口打开 ↗</a>'
            "</div>"
        )
        return bar + f'<iframe class="dashframe" src="{src}" title="PPO 训练面板"></iframe>'

    # ---------------------------------------------------------------- paths
    def raw_paths(self) -> list[str]:
        sel, runs = self._sel()
        out = [C.rel(C.HIST)]
        if sel:
            d = Path(sel["dir"])
            out += [C.rel(d / "train.jsonl"), C.rel(d / "summary.json"), C.rel(d)]
            for name in ("cmd.txt", "output.log"):
                p = d / name
                if p.exists():
                    out.append(C.rel(p))
            # run_logged 的 output.log 在 training_history/runs/<ts>_<名字>/
            out.append("training_history/runs/*_%s/output.log" % sel["name"].replace("ppo_v3_", ""))
        out.append(C.rel(C.RUNS_DIR) + "/*/cmd.txt  ← 跑的过程中 `--iters` 的总数就从这里来")
        return out

    def notes(self) -> list[str]:
        return [
            "总 iter 数：`summary.json` 只在跑完才写 ⇒ 过程中从 `training_history/runs/*/cmd.txt` 的 `--iters N` 里认领"
            "（先按目录名后缀匹配，再按 `--out-dir` 末段匹配）。",
            "ETA = 最近 10 个 iter 的平均耗时 × 剩余 iter（比全程平均更能反映当前负载）。",
            "『正在跑』= train.jsonl 最近 **2 分钟**内有写入；2~10 分钟标黄『可能卡住』；"
            "超过 10 分钟只算空闲，不会当成跑完。",
            "『升L1%』= 目标塔型 < 10 的升级（类 1/5/9 = HEAVY/QUICK/MORTAR）；"
            "『升L2%』= 目标塔型 ≥ 10 的升级（类 2/3/4/6/7/8/10/11/12/14/15）；"
            "『类13%』= **歧义类** —— 24 类空间没有 `BASIC→PRODUCER` 的独立通道，"
            "`tower_type_to_class()` 把 `PRODUCER` 也映射成 13，所以同一类号可能是 L1 的 "
            "`basic→PRODUCER` 或 L2 的 `PRODUCER→PRODUCER_+`；单列、不计入 L1/L2。"
            "三者之和 = 原来的『升级%』。依据：`Ant-Game/README.md` 塔表 + "
            "`SDK/utils/constants.py: TOWER_UPGRADE_TREE` + `SDK/backend/model.py: Tower.level`。",
            "『叶子』类型 = 2026-12-14 的 `ppo_leaf_train.py`（根叶共享修正器 / 静默叶子评分 PPO，"
            "见 `docs/plan_ppo_leaf_scorer_20261214.md`）：它没有 `class_hist`，所以 hold%/建%/拆%… 留空；"
            "看它的指标请点 run 名进面板（叶子模式的数字表/图表，或看下面 `_leaf_tables` 的逐 iter 表）。",
            "『树搜索』类型 = 2026-12-17 的 `ppo_tree_train.py`（quiet-PUCT 整棵树、根上按 Q 温度 1 的 softmax 采样训练，"
            "部署按访问次数贪心）：也没有 `class_hist` / `leaves` ⇒ 动作占比来自 `actions`（`_tree_tables` 里算），"
            "『采样改%』/『Q改%』来自 `audit.sample_changed` / `audit.q_changed`。",
        ]


_ZH = {"running": "运行中", "done": "已完成", "warn": "可能卡住", "stale": "已停/空闲"}


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _f(v, nd: int = 1):
    """数值格式化；None/NaN -> ''（表格里留空比显示 nan 好）。"""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if f != f:
        return ""
    return round(f, nd)
