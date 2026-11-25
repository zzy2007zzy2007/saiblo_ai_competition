"""经济是可学的吗？—— 用**闪电**当探针（纯读盘，不训练、不跑对局）。

问题
----
闪电要 **90 币**（且 cd 就绪）。若策略学会了"管钱"，那"**闪电可用**"的**比例**应该随 iter 上升，
而不是只有"放得多"。两条互斥的解释：

* **经济可学**：`n_avail(17)/decisions`（可用率）与 `lightning_per_game`（用量）**同步上升**；
* **只是"能放就放"**：只有 `lightning_per_game` 上升、可用率不动、`P(放|可用)` 一路涨到接近 1。

数据（全部来自现成的 `train.jsonl`，每 iter 一行）
--------------------------------------------------
* 主臂 `training_history/ppo_v3_e8b_scratch_control/train.jsonl`（从零 40 iter，无偏置，最干净）
* 辅臂 `training_history/ppo_v3_e6a_scratch_noexplore/train.jsonl`（从零 80 iter，看更长趋势）

口径（**没有用代理，全部是实测直读字段**）
------------------------------------------
| 量 | 来源 | 说明 |
|---|---|---|
| `decisions` | `decisions` | 该 iter 铺进 buffer 的决策点数（n） |
| `n_avail(17)` | **`n_light_avail`** | `ppo_v3_collect.py:835-838`：`17 in avail_set` 的决策数。`avail_set` 由引擎 `available_classes` 给出 ⇒ **已含"≥90 币 且 cd 就绪 且 合法"三重条件** |
| 可用率 | `100*n_light_avail/decisions` | 与 jsonl 自带的 `light_avail_pct`（`ppo_v3_train.py:467`）**同一口径**，脚本内做恒等断言 |
| 闪电次数 | `lightning_per_game` | `ppo_v3_train.py:3171`：`per_game[17]` = 选中类 17 的 op 数 / 局 |
| `n_chosen(17)` | `lightning_per_game * games` | `games`=32 恒定 ⇒ 恒等反解；脚本用 `p_light_given_avail`（`ppo_v3_train.py:468`）**交叉验证，误差 0** |
| `P(放|可用)` | `lightning_per_game*games / n_light_avail` | 即 jsonl 的 `p_light_given_avail` |
| `coins_ge90_pct` | `coins_ge90_pct` | `ppo_v3_train.py:472`：`100*n_coins_ge90/n`，**百分数**（`n_coins_ge90` = `coins_before>=90` 的决策数，**不看 cd**） |
| `coins_p50/p10/p90` | 同名字段 | 每局分位数的 iter 均值 |

🔑 **为什么 `n_light_avail` 是"可用率"而不是"有钱率"**：
`n_coins_ge90` 只看金币（`ppo_v3_collect.py:847`），`n_light_avail` 还要求 cd 就绪 + 合法。
⇒ 两者之比 `n_light_avail / n_coins_ge90` = **"有钱时 cd 恰好在转好"的比例**，是额外的"择时"读数；
⇒ 若策略学会管钱，这个比也应变高（在 cd 转好前把钱攒住）。

判据
----
1. **可用率**（`n_avail(17)/decisions`）与 **`coins_ge90_pct`** 随 iter 的走势；
2. **逐 iter Spearman**：`lightning_per_game` × {可用率, `coins_ge90_pct`}（外加 `coins_p50` 作参照）；
3. **分段对照**：early（iter 0-9）vs late（末 10 iter）三者的均值与**比值**；
4. **乘性分解**（精确恒等式，用来区分"同步"与"能放就放"）：
   `lightning_per_game = (decisions/局) × 可用率 × P(放|可用)`
   ⇒ 用量涨得比可用率快多少，就有多少来自 `P(放|可用)` 上升。

用法
----
```
P=D:/anaconda3/envs/pytorch-gpu/python.exe
$P -u code/_measure_lightning_affordability.py            # 主臂 + 辅臂
$P -u code/_measure_lightning_affordability.py --only main
$P -u code/_measure_lightning_affordability.py --early 0 9 --late 30 39
```
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]

MAIN = "training_history/ppo_v3_e8b_scratch_control"
AUX = "training_history/ppo_v3_e6a_scratch_noexplore"

#: 闪电（LIGHTNING_STORM）在 `ppo_v3` 的类 id
LIGHT_CLS = 17
#: 其它用到的类 id（与 `_e12_gamma_readout.py` 的 G_BUILD/G_DOWN/G_HOLD 逐字一致）
BUILD_CLS, DOWNGRADE_CLS, HOLD_CLS = 0, 16, 23
#: 闪电冷却（回合）。来源 `Ant-Game/game/src/item.cpp:5` `get_item_cd` → `{35,45,25,25}`，闪电=35。
#: ⚠️ `Ant-Game/README.md:168` 的超级武器表里闪电"冷却"列也是 **35**，两处一致。
LIGHT_CD = 35



# ─── 读盘 ────────────────────────────────────────────────────────────────
def load_rows(d: Path) -> list[dict]:
    p = Path(d) / "train.jsonl"
    if not p.exists():
        print(f"[light-afford] {d} 没有 train.jsonl ⇒ 跳过")
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r["iter"]))
    return rows


def derive(rows: list[dict], tag: str) -> list[dict]:
    """每 iter 合成一条读数（含恒等断言，防口径漂移）。"""
    out: list[dict] = []
    for r in rows:
        it = int(r["iter"])
        dec = int(r["decisions"])
        games = int(r.get("games", 32))
        lpg = float(r["lightning_per_game"])              # 闪电 op / 局（**双方合计**，自对弈）
        n_lav = int(r["n_light_avail"])                   # 17 可用的决策数
        # 选中 17 的 op 数：优先直读 `class_hist[17]`（= 全 buffer 的类直方图），
        # 缺失时用 `lightning_per_game * games` 反解；两者必须相等（实测逐 iter 相等）。
        ch = r.get("class_hist")
        n_chosen_hist = int(ch[LIGHT_CLS]) if ch is not None and len(ch) > LIGHT_CLS else None
        n_chosen = lpg * games
        if n_chosen_hist is not None:
            assert abs(n_chosen_hist - n_chosen) < 1e-9, (tag, it, "class_hist[17] vs lightning_per_game")
            n_chosen = float(n_chosen_hist)
        coins_ge90 = float(r["coins_ge90_pct"]) / 100.0 * dec   # n_coins_ge90（反解）

        avail_pct = 100.0 * n_lav / dec                   # 可用率（%）
        fire_pct = 100.0 * n_chosen / dec                 # 使用率（%）
        p_fire = n_chosen / n_lav if n_lav else float("nan")
        cd_ready = n_lav / coins_ge90 if coins_ge90 else float("nan")

        # ── 恒等断言：与训练侧落盘的同名字段必须逐 iter 一致 ──────────────────
        if "light_avail_pct" in r and r["light_avail_pct"] is not None:
            assert abs(avail_pct - float(r["light_avail_pct"])) < 1e-9, (tag, it, "light_avail_pct")
        if "p_light_given_avail" in r and r["p_light_given_avail"] is not None:
            assert abs(p_fire - float(r["p_light_given_avail"])) < 1e-9, (tag, it, "p_light_given_avail")
        assert n_lav <= coins_ge90 + 1e-9, (tag, it, "avail ⊄ coins≥90")

        # ── 各类动作数（直读 `class_hist`，用来算"每 100 决策"的动作率）──────────
        cls_cnt = {}
        if ch is not None:
            for c in (BUILD_CLS, DOWNGRADE_CLS, LIGHT_CLS, HOLD_CLS):
                cls_cnt[f"n_cls{c}"] = int(ch[c]) if len(ch) > c else 0

        out.append({
            "iter": it,
            **cls_cnt,
            "decisions": dec,
            "games": games,
            "dec_per_game": dec / games,
            "lightning_per_game": lpg,
            "n_light_avail": n_lav,
            "avail_pct": avail_pct,
            "n_light_chosen": n_chosen,
            "fire_pct": fire_pct,
            "p_fire_given_avail": p_fire,
            "coins_ge90_pct": coins_ge90 / dec * 100.0,
            "n_coins_ge90": coins_ge90,
            "cd_ready_given_rich": cd_ready,
            "coins_p10": float(r.get("coins_p10", float("nan"))),
            "coins_p50": float(r.get("coins_p50", float("nan"))),
            "coins_p90": float(r.get("coins_p90", float("nan"))),
        })
    return out


# ─── 统计 ────────────────────────────────────────────────────────────────
def spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    """返回 (rho, p_two_sided)。scipy 可用就用 scipy，否则退回秩+Pearson。"""
    try:
        from scipy.stats import spearmanr                           # noqa: PLC0415
        res = spearmanr(np.asarray(x, float), np.asarray(y, float))
        return float(res.statistic), float(res.pvalue)
    except Exception:                                              # noqa: BLE001
        rx = _rank(x)
        ry = _rank(y)
        rho = float(np.corrcoef(rx, ry)[0, 1])
        n = len(x)
        t = rho * math.sqrt((n - 2) / max(1e-12, 1 - rho * rho))
        from scipy.stats import t as _t                              # noqa: PLC0415
        return rho, float(2 * _t.sf(abs(t), n - 2))


def _rank(v: list[float]) -> np.ndarray:
    a = np.asarray(v, float)
    order = a.argsort()
    r = np.empty(len(a), float)
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    # 并列取平均秩
    uniq, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    for k in np.nonzero(cnt > 1)[0]:
        m = inv == k
        r[m] = r[m].mean()
    return r


def seg(rows: list[dict], lo: int, hi: int) -> dict:
    """段内读数。`*_agg` = **池化**（把段内所有决策合起来算一次，按决策数加权）；
    其余为**逐 iter 均值**。乘性分解必须用 `_agg`（逐 iter 均值之积 ≠ 均值之积）。"""
    sub = [r for r in rows if lo <= r["iter"] <= hi]
    if not sub:
        return {}
    keys = ("lightning_per_game", "avail_pct", "coins_ge90_pct", "p_fire_given_avail",
            "cd_ready_given_rich", "coins_p10", "coins_p50", "coins_p90",
            "dec_per_game", "fire_pct")
    d: dict = {"n": len(sub), "iters": (sub[0]["iter"], sub[-1]["iter"])}
    for k in keys:
        v = np.asarray([r[k] for r in sub], float)
        d[k] = float(v.mean())
        d[k + "__sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        d[k + "__se"] = d[k + "__sd"] / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    d["n_light_avail_sum"] = int(sum(r["n_light_avail"] for r in sub))
    d["n_light_chosen_sum"] = int(round(sum(r["n_light_chosen"] for r in sub)))
    d["decisions_sum"] = int(sum(r["decisions"] for r in sub))
    d["games_sum"] = int(sum(r["games"] for r in sub))
    d["n_coins_ge90_sum"] = float(sum(r["coins_ge90_pct"] / 100.0 * r["decisions"] for r in sub))
    dec, g = d["decisions_sum"], d["games_sum"]
    d["dec_per_game_agg"] = dec / g
    d["lpg_agg"] = d["n_light_chosen_sum"] / g
    d["avail_pct_agg"] = 100.0 * d["n_light_avail_sum"] / dec
    d["p_fire_agg"] = d["n_light_chosen_sum"] / d["n_light_avail_sum"]
    d["fire_pct_agg"] = 100.0 * d["n_light_chosen_sum"] / dec
    # 分布形状（尺度无关）：(p90-p50)/(p50-p10) —— 尾厚不厚，与"整体更富"解耦
    spread = d["coins_p50"] - d["coins_p10"]
    d["coin_tail_ratio"] = (d["coins_p90"] - d["coins_p50"]) / spread if spread else float("nan")
    d["coin_scale"] = (d["coins_p90"] - d["coins_p10"]) / 2.563 if spread else float("nan")
    return d


# ─── 打印 ────────────────────────────────────────────────────────────────
def print_iter_table(rows: list[dict], tag: str) -> None:
    print(f"\n### {tag}：逐 iter 表（{len(rows)} iter，iter {rows[0]['iter']}→{rows[-1]['iter']}）\n")
    print("| iter | decisions | 闪电/局 | n_avail(17) | **可用率%** | coins_ge90% | P(放\\|可用) | "
          "**上限占比** | coins_p10 | coins_p50 | coins_p90 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        ceil = r["dec_per_game"] / LIGHT_CD                     # 闪电/局 的物理上限
        print(f"| {r['iter']} | {r['decisions']} | {r['lightning_per_game']:.4f} | {r['n_light_avail']} | "
              f"**{r['avail_pct']:.4f}** | {r['coins_ge90_pct']:.4f} | {r['p_fire_given_avail']:.4f} | "
              f"{r['lightning_per_game'] / ceil:.3f} | {r['coins_p10']:.3f} | {r['coins_p50']:.3f} | "
              f"{r['coins_p90']:.3f} |")


def print_spearman(rows: list[dict], tag: str) -> None:
    lpg = [r["lightning_per_game"] for r in rows]
    avail = [r["avail_pct"] for r in rows]
    rich = [r["coins_ge90_pct"] for r in rows]
    p50 = [r["coins_p50"] for r in rows]
    it = [float(r["iter"]) for r in rows]
    print(f"\n### {tag}：逐 iter Spearman（n={len(rows)}）\n")
    print("| X | Y | rho | p (two-sided) | 判读 |")
    print("|---|---|---:|---:|---|")
    pairs = [
        ("闪电/局", "可用率%(n_avail17/dec)", lpg, avail),
        ("闪电/局", "coins_ge90%", lpg, rich),
        ("闪电/局", "coins_p50", lpg, p50),
        ("可用率%(n_avail17/dec)", "coins_ge90%", avail, rich),
        ("iter", "闪电/局", it, lpg),
        ("iter", "可用率%(n_avail17/dec)", it, avail),
        ("iter", "coins_ge90%", it, rich),
        ("iter", "P(放|可用)", it, [r["p_fire_given_avail"] for r in rows]),
    ]
    for nx, ny, x, y in pairs:
        rho, p = spearman(x, y)
        if abs(rho) < 0.2:
            s = "几乎无关"
        elif rho > 0:
            s = "正相关" + ("（强）" if rho > 0.6 else "")
        else:
            s = "负相关" + ("（强）" if rho < -0.6 else "")
        if p < 0.05:
            s += "，显著"
        print(f"| {nx} | {ny} | {rho:+.4f} | {p:.3e} | {s} |")


def print_segments(rows: list[dict], tag: str,
                   early: tuple[int, int], late: tuple[int, int]) -> dict:
    """分段对照 + 物理上限 + 乘性分解 + 份额归因。返回 ratios。"""
    E = seg(rows, *early)
    L = seg(rows, *late)
    print(f"\n### {tag}：分段对照 early(iter {early[0]}-{early[1]}, n={E['n']}) "
          f"vs late(iter {late[0]}-{late[1]}, n={L['n']})\n")
    print("| 量 | early 均值 | late 均值 | late/early | 走向 |")
    print("|---|---:|---:|---:|:---:|")
    for k, lab, fmt in (("lightning_per_game", "**闪电/局**", "{:.4f}"),
                        ("avail_pct", "**可用率%** = n_avail(17)/decisions", "{:.4f}"),
                        ("coins_ge90_pct", "**coins_ge90%**（≥90 币的决策占比）", "{:.4f}"),
                        ("p_fire_given_avail", "P(放|可用)", "{:.4f}"),
                        ("coins_p10", "coins_p10", "{:.3f}"),
                        ("coins_p50", "coins_p50", "{:.3f}"),
                        ("coins_p90", "coins_p90", "{:.3f}"),
                        ("dec_per_game", "决策/局", "{:.2f}"),
                        ("fire_pct", "闪电/100 决策", "{:.4f}")):
        ratio = L[k] / E[k] if E[k] else float("nan")
        arrow = "↑" if ratio > 1.02 else ("↓" if ratio < 0.98 else "≈")
        print(f"| {lab} | {fmt.format(E[k])} | {fmt.format(L[k])} | **{ratio:.3f}×** | {arrow} |")
    print("\n| 汇总计数 | early | late |")
    print("|---|---:|---:|")
    print(f"| n_avail(17) 合计 | {E['n_light_avail_sum']} | {L['n_light_avail_sum']} |")
    print(f"| n_chosen(17) 合计 | {E['n_light_chosen_sum']} | {L['n_light_chosen_sum']} |")
    print(f"| decisions 合计 | {E['decisions_sum']} | {L['decisions_sum']} |")

    # ── 物理上限（cd = 35 回合 ⇒ 每 35 个决策点最多放一次）─────────────────
    print(f"\n**物理上限**（`Ant-Game/game/src/item.cpp:5`：闪电 cd = **{LIGHT_CD}** 回合；"
          f"每人每回合 1 个决策点 ⇒ 可用率上限 = 100/{LIGHT_CD} = **{100.0 / LIGHT_CD:.4f}%**，"
          f"闪电/局上限 = 决策/局 ÷ {LIGHT_CD}）：\n")
    print("| 量 | early | late | 上限 | early 达上限 | late 达上限 |")
    print("|---|---:|---:|---:|---:|---:|")
    ceil_lpg_e = E["dec_per_game_agg"] / LIGHT_CD
    ceil_lpg_l = L["dec_per_game_agg"] / LIGHT_CD
    print(f"| 闪电/局 | {E['lpg_agg']:.4f} | {L['lpg_agg']:.4f} | {ceil_lpg_e:.2f} → {ceil_lpg_l:.2f} | "
          f"{E['lpg_agg'] / ceil_lpg_e:.1%} | **{L['lpg_agg'] / ceil_lpg_l:.1%}** |")
    print(f"| 可用率% | {E['avail_pct_agg']:.4f} | {L['avail_pct_agg']:.4f} | {100.0 / LIGHT_CD:.4f} | "
          f"{E['avail_pct_agg'] / (100.0 / LIGHT_CD):.1%} | **{L['avail_pct_agg'] / (100.0 / LIGHT_CD):.1%}** |")
    print(f"| 有钱余量 coins_ge90% ÷ 可用率上限 | "
          f"{E['coins_ge90_pct'] / (100.0 / LIGHT_CD):.2f}× | "
          f"{L['coins_ge90_pct'] / (100.0 / LIGHT_CD):.2f}× | — | — | — |")
    print("  （最后一行 = 「钱够的次数是 cd 机会的几倍」；→1 就说明**钱不再是约束**）")

    # ── 额外观察：可用率是否**超过**「钱 × cd 独立」的预测（= 择时对齐）─────────
    print("\n**额外观察：「有钱」与「cd 就绪」是否对齐**（独立基准 = 两个边际相乘）：\n")
    print("| 量 | early | late |")
    print("|---|---:|---:|")
    print(f"| n_avail(17) 实测 | {E['n_light_avail_sum']} | {L['n_light_avail_sum']} |")
    print(f"| 上限 = decisions / {LIGHT_CD} | {E['decisions_sum'] / LIGHT_CD:.0f} | "
          f"{L['decisions_sum'] / LIGHT_CD:.0f} |")
    print(f"| 独立预测 = n_coins_ge90 / {LIGHT_CD} | {E['n_coins_ge90_sum'] / LIGHT_CD:.0f} | "
          f"{L['n_coins_ge90_sum'] / LIGHT_CD:.0f} |")
    print(f"| **对齐度 = 实测 ÷ 独立预测** | "
          f"**{E['n_light_avail_sum'] / (E['n_coins_ge90_sum'] / LIGHT_CD):.2f}×** | "
          f"**{L['n_light_avail_sum'] / (L['n_coins_ge90_sum'] / LIGHT_CD):.2f}×** |")
    print("  ⚠️ 这一行**不能**直接读成「择时能力」：① 放闪电本身花 90 币，"
          "cd 窗口的起点正好是破财点、终点（35 回合后）天然更富；")
    print("  ② 金币过程强自相关 ⇒ 独立相乘不是合适的零假设。故只作观察，不作判据。")

    # ── 乘性分解：闪电/局 = 决策/局 × 可用率 × P(放|可用)  【池化，精确】 ──
    r_dec = L["dec_per_game_agg"] / E["dec_per_game_agg"]
    r_av = L["avail_pct_agg"] / E["avail_pct_agg"]
    r_pf = L["p_fire_agg"] / E["p_fire_agg"]
    r_lpg = L["lpg_agg"] / E["lpg_agg"]
    recon = r_dec * r_av * r_pf
    print("\n**乘性分解**（精确恒等式 `闪电/局 = 决策/局 × 可用率 × P(放|可用)`，**池化口径**）：\n")
    print("```")
    print(f"闪电/局  {r_lpg:7.3f}x  =  决策/局 {r_dec:6.3f}x  x  可用率 {r_av:6.3f}x  x  P(放|可用) {r_pf:6.3f}x")
    print(f"                            (复现校验 {recon:.3f}x vs {r_lpg:.3f}x，"
          f"相对误差 {abs(recon - r_lpg) / max(abs(r_lpg), 1e-12):.1e})")
    print("```")

    # ── 份额归因：用量增量里有多少来自"可用率"vs"能放就放" ─────────────────
    log_tot = math.log(r_lpg) if r_lpg > 0 else float("nan")
    if abs(log_tot) > 1e-9:
        share_dec = math.log(r_dec) / log_tot
        share_av = math.log(r_av) / log_tot
        share_pf = math.log(r_pf) / log_tot
        print(f"\n对数份额归因（占 `闪电/局` 变化的百分比）：决策/局 **{share_dec:+.1%}**、"
              f"可用率 **{share_av:+.1%}**、P(放|可用) **{share_pf:+.1%}**")

    # ── 金币分布形状：是"整体更富"还是"更会攒在 90 附近" ───────────────────
    print("\n**金币分布形状**（区分「整体更富」与「专门为 90 门槛攒钱」）：\n")
    print("| 量 | early | late | late/early |")
    print("|---|---:|---:|---:|")
    for k, lab in (("coin_scale", "尺度 (p90-p10)/2.563 ≈ σ"), ("coin_tail_ratio", "尾厚 (p90-p50)/(p50-p10)")):
        a, b = E[k], L[k]
        print(f"| {lab} | {a:.4f} | {b:.4f} | {b / a:.3f}× |")
    # 正态近似下 P(coins≥90)：μ≈p50、σ≈上述尺度
    def z(c: dict) -> float:
        s = c["coin_scale"]
        return 0.5 * (1.0 - math.erf((90.0 - c["coins_p50"]) / (s * math.sqrt(2)))) if s else float("nan")
    ze, zl = z(E), z(L)
    print(f"| 正态近似 P(coins≥90) | {ze:.4%} | {zl:.4%} | {zl / ze:.3f}× |")
    print(f"| 实测 coins_ge90% | {E['coins_ge90_pct'] / 100:.4%} | {L['coins_ge90_pct'] / 100:.4%} | "
          f"{L['coins_ge90_pct'] / E['coins_ge90_pct']:.3f}× |")
    print("  ⇒ 若「正态近似」已能解释绝大部分实测（比值接近实测比值），则**没有额外的「择时攒钱」**，"
          "只是均值上移把右尾推过了 90。")

    return {"lightning_per_game": r_lpg, "avail_pct": r_av,
            "p_fire_given_avail": r_pf,
            "coins_ge90_pct": L["coins_ge90_pct"] / E["coins_ge90_pct"],
            "cd_ready_given_rich": L["cd_ready_given_rich"] / E["cd_ready_given_rich"],
            "near_ceiling_late": L["avail_pct_agg"] / (100.0 / LIGHT_CD),
            "early": E, "late": L}


def print_saturation(rows: list[dict], tag: str, windows: list[tuple[int, int]]) -> None:
    """**饱和检测**：可用率是否已与「有钱」解耦（钱不再是约束）。

    逻辑：`n_avail(17)` = 钱够 ∧ cd 就绪 ∧ 合法。若**钱**是约束，可用率会紧跟 `coins_ge90%` 的
    逐 iter 波动（两者高相关、CV 同量级）；若**cd**是约束（钱早就够了），一旦 `P(放|可用)≈1`，
    可用率就会被 cd 钉死在 `100/35 %` 附近 ⇒ 对 `coins_ge90%` 的大幅波动**不敏感**（CV 塌陷）。
    """
    print(f"\n### {tag}：饱和检测（可用率对「有钱」是否已脱敏）\n")
    print("| 窗口 | 可用率% 均值 | 可用率 CV | 可用率 max/min | coins_ge90% 均值 | "
          "coins_ge90% CV | coins_ge90% max/min | rho(可用率, coins_ge90%) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lo, hi in windows:
        sub = [r for r in rows if lo <= r["iter"] <= hi]
        if len(sub) < 3:
            continue
        a = np.asarray([r["avail_pct"] for r in sub], float)
        c = np.asarray([r["coins_ge90_pct"] for r in sub], float)
        rho, _p = spearman(a.tolist(), c.tolist())
        print(f"| iter {lo}-{hi} (n={len(sub)}) | {a.mean():.4f} | {a.std() / a.mean():.3f} | "
              f"{a.max() / a.min():.2f}× | {c.mean():.3f} | {c.std() / c.mean():.3f} | "
              f"{c.max() / c.min():.2f}× | {rho:+.4f} |")
    print("  ⇒ 后半段若「可用率 CV ≪ coins_ge90% CV」且 可用率 max/min ≈ 1 ⇒ **cd 绑死、钱不再是约束**。")


def print_behavior(rows: list[dict], tag: str, early: tuple[int, int], late: tuple[int, int]) -> None:
    """**行为背景**：金币变多的同时，`HOLD` 与建塔/拆塔的频率怎么动了。

    这是"买得起"的**关键混淆**：净金币 = 收入 − 支出，而 `class_hist` 能精确给出"每 100 决策
    做了多少动作"。若 `HOLD%` 大涨、建/拆率大跌 ⇒ "更富"里有多大成分是"**少花钱**"而非"多赚钱"，
    本数据**无法分离**（jsonl 没有收入字段）。
    """
    def rates(lo: int, hi: int) -> dict:
        sub = [r for r in rows if lo <= r["iter"] <= hi]
        dec = sum(r["decisions"] for r in sub)
        return {f"cls{c}": 100.0 * sum(r.get(f"n_cls{c}", 0) for r in sub) / dec
                for c in (BUILD_CLS, DOWNGRADE_CLS, LIGHT_CLS, HOLD_CLS)}
    E, L = rates(*early), rates(*late)
    names = {f"cls{BUILD_CLS}": "建塔", f"cls{DOWNGRADE_CLS}": "拆塔",
             f"cls{LIGHT_CLS}": "**闪电**", f"cls{HOLD_CLS}": "**HOLD**"}
    print(f"\n### {tag}：行为背景（每 100 决策的各类动作数，直读 `class_hist`）\n")
    print("| 类 | early/100决策 | late/100决策 | late/early |")
    print("|---|---:|---:|---:|")
    for k, lab in names.items():
        print(f"| {lab} | {E[k]:.4f} | {L[k]:.4f} | **{L[k] / E[k]:.3f}×** |")
    print("  ⚠️ 净金币 = 收入 − 支出。若 HOLD% 翻倍、建/拆率腰斩 ⇒ \"更富\"的主要来源可能是"
          "**少花钱**而不是**多赚钱**（本数据无收入字段，无法分离）⇒ 见文档「这份读数不能说明什么」一节。")


def report(d: Path, tag: str, windows: list[tuple[tuple[int, int], tuple[int, int]]],
           sat: list[tuple[int, int]]) -> dict:
    rows = derive(load_rows(d), tag)
    if not rows:
        return {}
    print("=" * 100)
    print(f"# {tag}  ({d})")
    print("=" * 100)
    print_iter_table(rows, tag)
    print_spearman(rows, tag)
    print_behavior(rows, tag, windows[0][0], windows[0][1])
    print_saturation(rows, tag, sat)
    ratios = []
    for early, late in windows:
        ratios.append((f"{tag} [{late[0]}-{late[1]}]", print_segments(rows, tag, early, late)))
    return {"rows": rows, "ratios": ratios}


def main() -> int:
    ap = argparse.ArgumentParser(description="闪电可用性 vs 使用量：经济可学吗（纯读盘）")
    ap.add_argument("--main", default=MAIN)
    ap.add_argument("--aux", default=AUX)
    ap.add_argument("--only", choices=("both", "main", "aux"), default="both")
    ap.add_argument("--early", type=int, nargs=2, default=(0, 9), metavar=("LO", "HI"))
    ap.add_argument("--late", type=int, nargs=2, default=(30, 39), metavar=("LO", "HI"))
    ap.add_argument("--out", default="", help="同时把原始输出写进这个文件（utf-8）")
    a = ap.parse_args()

    # Windows 控制台默认 GBK ⇒ 中文/箭头会乱码或被吞。强制 utf-8，并（可选）落盘。
    try:
        sys.stdout.reconfigure(encoding="utf-8")                    # type: ignore[attr-defined]
    except Exception:                                              # noqa: BLE001
        pass
    if a.out:
        _p = Path(a.out)
        _p.parent.mkdir(parents=True, exist_ok=True)
        _fh = _p.open("w", encoding="utf-8")
        _orig = sys.stdout

        class _Tee:                                                # noqa: D401
            def write(self, s: str) -> int:
                _orig.write(s)
                _fh.write(s)
                return len(s)

            def flush(self) -> None:
                _orig.flush()
                _fh.flush()

        sys.stdout = _Tee()                                        # type: ignore[assignment]

    res = {}
    if a.only in ("both", "main"):
        res["main"] = report(_REPO / a.main, "main (e8b scratch control)",
                             [(tuple(a.early), tuple(a.late))],
                             [(0, 9), (20, 39)])
    if a.only in ("both", "aux"):
        res["aux"] = report(_REPO / a.aux, "aux (e6a scratch noexplore)",
                            [(tuple(a.early), (30, 39)), ((0, 9), (70, 79))],
                            [(0, 9), (40, 79)])

    # ── 两臂重叠区间是否**同一条轨迹**（决定"辅臂"是不是独立复现）────────────
    if res.get("main") and res.get("aux"):
        print("\n" + "=" * 100)
        print("# 两臂重叠区间的一致性检查")
        print("=" * 100)
        m = {r["iter"]: r for r in res["main"]["rows"]}
        n_common = n_same = 0
        for r in res["aux"]["rows"]:
            q = m.get(r["iter"])
            if q is None:
                continue
            n_common += 1
            if (q["lightning_per_game"] == r["lightning_per_game"]
                    and q["n_light_avail"] == r["n_light_avail"]
                    and q["decisions"] == r["decisions"]):
                n_same += 1
        print(f"\n重叠 iter 数 {n_common}，其中 `decisions`/`n_light_avail`/`lightning_per_game` "
              f"**完全相等**的 {n_same} 个")
        if n_common and n_same == n_common:
            print("⇒ **两臂在重叠区间是同一条轨迹**（同 seed 决定性复现）⇒ 辅臂**不是独立重复**，"
                  "只提供更长的窗口（40 → 80 iter）")

    print("\n" + "=" * 100)
    print("# 汇总判定")
    print("=" * 100)
    for tag, r in res.items():
        if not r:
            continue
        for name, rr in r["ratios"]:
            print(f"\n[{name}] late/early：闪电/局 **{rr['lightning_per_game']:.3f}x**、"
                  f"可用率 **{rr['avail_pct']:.3f}x**、coins_ge90% **{rr['coins_ge90_pct']:.3f}x**、"
                  f"P(放|可用) **{rr['p_fire_given_avail']:.3f}x**")
            if rr["avail_pct"] > 1.2 and rr["lightning_per_game"] > 1.2:
                print("  ⇒ 可用率与用量同步上升 ⇒ **经济可学**")
            elif rr["lightning_per_game"] > 1.2 and rr["avail_pct"] <= 1.1:
                print("  ⇒ 用量涨、可用率不涨 ⇒ **只是「能放就放」，经济管理没学到**")
            else:
                print("  ⇒ 两者都不动或一动一降 ⇒ **没有经济学习**")
            if rr["p_fire_given_avail"] > 0.95 and rr["near_ceiling_late"] > 0.85:
                print(f"  ⇒ 但 late 的 P(放|可用) = {rr['late']['p_fire_agg']:.4f}、"
                      f"可用率已达物理上限的 {rr['near_ceiling_late']:.1%}"
                      f" ⇒ 经济**已经学到头**，此后「能放就放」就是最优（钱不再是约束）")
    if a.out:
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
