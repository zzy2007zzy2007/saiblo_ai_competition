"""为 `collect_v2_s1` 的 256 局造 **66 维（42 + 24 fireable）** 训练数据。

做法：**replay** `*.replay.json` 的 `(seed, 每回合双方被实际执行的 ops)` 精确重建每个决策时刻的
`BackendState`，在那一刻算 fireable。理由与取舍见 `docs/fireable_retrain_plan_20261107.md` §2：

  · `board + stats` 反推拿不到"每座塔的类型/坐标"和 EMP 圆心半径（= `_class_costs` 的必需输入），
    等于重写一遍引擎；而且要按 `build_tower_cost(tower_count)` 精确算建造价。
  · replay 是精确的：单局 634 行、ents 的 coins/hp 0 mismatch、重算的 42 维 stats 与 npz 的 f16 差
    ≤ 0.0134（= f16 在 42.5 附近的量化步长 0.015625 的半格）⇒ 差全部来自 f16 存储，不是 replay 漂。
  · 成本 0.21 s/局 ⇒ 256 局约 1 分钟。

产出（每局一个 sidecar，**不复制 board**）：

    <out>/<game>.npz
        fire1 (T,24) f16   模式 1（0/1）
        fire2 (T,24) f16   模式 2（带裕度 [0,2]）
        cost  (T,24) f32   -1 = 结构不可用 / 0 = 免费 / >0 = 最便宜实例的费用
                           ⇒ 任意金币下可用 `fireable_from_cost_vector` **逐位重算** fireable
        coins (T,) i32     = state.coins[player]（重算 fireable 的输入）
        cd_light (T,) i32  我方闪电剩余冷却（分层统计用）
        n_tower (T,) i8    我方塔数
        round (T,) i16, player (T,) i8
        stats_maxdiff (T,) f32  重算的 42 维 stats 与 npz 的最大绝对差（f16 量化噪声上界）
    <out>/_summary.json   全局统计（逐类点亮率 / cd==0 子集 / 校验结果）

用法：
    python code/tools/build_fireable_value_data.py \\
        --data training_history/collect_v2_s1 --out training_history/fireable_v1
    # 冒烟：
    python code/tools/build_fireable_value_data.py --limit 4 --out training_history/fireable_v1_smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "code" / "cpp_engine",
           _REPO / "Ant-Game", _REPO / "Ant-Game" / "SDK"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
try:  # cpp 引擎 DLL（native_game.pyd 依赖）
    os.add_dll_directory(str(_REPO / "code" / "cpp_engine"))
    os.add_dll_directory(r"C:/mingw64/bin")
except OSError:
    pass
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from my_ai.fireable_features import (  # noqa: E402
    FIREABLE_DIM,
    FeatureExtractor,
    cost_vector,
    fireable_from_cost_vector,
)
from SDK.backend.model import Operation  # noqa: E402
from SDK.utils.constants import OperationType  # noqa: E402

CLASS_NAMES = [
    "build", "up_HEAVY", "up_HEAVY_PLUS", "up_ICE", "up_BEWITCH",
    "up_QUICK", "up_QUICK_PLUS", "up_DOUBLE", "up_SNIPER",
    "up_MORTAR", "up_MORTAR_PLUS", "up_PULSE", "up_MISSILE",
    "up_PROD_FAST", "up_PROD_SIEGE", "up_PROD_MEDIC",
    "downgrade", "LIGHTNING", "EMP", "DEFLECTOR", "EVASION",
    "base_speed", "base_ant", "HOLD",
]


def _make_state(seed: int, engine: str):
    if engine.startswith("cpp"):
        from my_ai.az_intent.game_state_facade import GameStateFacade
        return GameStateFacade.initial(seed=seed, cold_handle_rule_illegal=True)
    from SDK.backend.engine import GameState
    return GameState.initial(seed=seed, cold_handle_rule_illegal=True)


def build_one(replay_path: Path, data_dir: Path, feat: FeatureExtractor) -> dict:
    """replay 一局，返回该局的 sidecar 数组 + 校验读数。"""
    rp = json.loads(replay_path.read_text(encoding="utf-8"))
    seed = int(rp["seed"])
    engine = str(rp.get("engine", "cpp_native"))
    stem = replay_path.name.replace(".replay.json", "")
    npz_path = data_dir / f"{stem}.npz"
    ents_path = data_dir / f"{stem}.ents.jsonl"
    z = np.load(npz_path)
    n_rows = int(z["stats"].shape[0])
    ents = []
    if ents_path.exists():
        ents = [json.loads(x) for x in ents_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    st = _make_state(seed, engine)
    fire1, fire2, costs, coins_c, cd_c, ntw, rounds, players, maxdiff = (
        [], [], [], [], [], [], [], [], [])
    ei = 0
    ents_bad = 0
    n_apply_fail = 0
    for step in rp["steps"]:
        rnd = int(step["round"])
        for p in (0, 1):
            if st.terminal:
                break
            if ei < len(ents) and int(ents[ei]["round"]) == rnd and int(ents[ei]["player"]) == p:
                e = ents[ei]
                got = (int(st.coins[0]), int(st.coins[1]),
                       int(st.bases[p].hp), int(st.bases[1 - p].hp))
                want = (int(e["coins"][0]), int(e["coins"][1]),
                        int(e["hp_us"]), int(e["hp_opp"]))
                if got != want:
                    ents_bad += 1
                s42 = feat.encode_stats(st, p)
                if ei < n_rows:
                    maxdiff.append(float(np.abs(
                        s42.astype(np.float32) - z["stats"][ei].astype(np.float32)).max()))
                cv = cost_vector(st, p)
                coins = int(st.coins[p])
                fire1.append(fireable_from_cost_vector(cv, coins, 1))
                fire2.append(fireable_from_cost_vector(cv, coins, 2))
                costs.append(cv)
                coins_c.append(coins)
                cd_c.append(int(st.weapon_cooldowns[p][1]))
                ntw.append(len(st.towers_of(p)))
                rounds.append(rnd)
                players.append(p)
                ei += 1
            ops = step.get(f"op{p}") or []
            try:
                st.apply_operation_list(
                    p, [Operation(OperationType(int(t)), int(a0), int(a1)) for (t, a0, a1) in ops])
            except Exception:  # noqa: BLE001
                n_apply_fail += 1
        if not st.terminal:
            st.advance_round()

    out = {
        # f32 而不是 f16：模式 2 的值在 1.0 附近有 f16 量化（step 5e-4），会打破
        # "mode1 == (mode2>=1)" 的严格自洽；而探针要按 cost 表**逐位**重算，所以存 f32
        # （体积代价：256 局共 33 MB）。
        "fire1": np.asarray(fire1, dtype=np.float32),
        "fire2": np.asarray(fire2, dtype=np.float32),
        "cost": np.asarray(costs, dtype=np.float32),
        "coins": np.asarray(coins_c, dtype=np.int32),
        "cd_light": np.asarray(cd_c, dtype=np.int32),
        "n_tower": np.asarray(ntw, dtype=np.int8),
        "round": np.asarray(rounds, dtype=np.int16),
        "player": np.asarray(players, dtype=np.int8),
        "stats_maxdiff": np.asarray(maxdiff, dtype=np.float32),
    }
    return {"rows": out, "n_rows_npz": n_rows, "n_rows_replay": len(fire1),
            "ents_bad": ents_bad, "apply_fail": n_apply_fail,
            "seed": seed, "engine": engine, "stem": stem,
            "terminal": bool(st.terminal)}


def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:6.2f}%" if d else "   n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training_history/collect_v2_s1")
    ap.add_argument("--out", default="training_history/fireable_v1")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 局（冒烟）")
    ap.add_argument("--force", action="store_true", help="重算已存在的 sidecar")
    a = ap.parse_args()

    data_dir = _REPO / a.data
    out_dir = _REPO / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    replays = sorted(data_dir.glob("*.replay.json"))
    if a.limit:
        replays = replays[: a.limit]
    if not replays:
        raise SystemExit(f"没找到 replay：{data_dir}/*.replay.json")
    print(f"[build] {len(replays)} 局  →  {out_dir}", flush=True)

    feat = FeatureExtractor(max_actions=96)
    t0 = time.time()
    tot_bad = tot_fail = 0
    done = 0
    rows_all: list[dict] = []
    for i, rp_path in enumerate(replays, 1):
        stem = rp_path.name.replace(".replay.json", "")
        dst = out_dir / f"{stem}.npz"
        if dst.exists() and not a.force:
            z = np.load(dst)
            rec = {k: z[k] for k in z.files}
            res = {"stem": stem, "rows": rec, "n_rows_npz": int(np.load(data_dir / f"{stem}.npz")["stats"].shape[0]),
                   "n_rows_replay": int(rec["fire1"].shape[0]), "ents_bad": 0, "apply_fail": 0,
                   "terminal": True, "cached": True}
        else:
            res = build_one(rp_path, data_dir, feat)
            if "rows" in res:
                np.savez_compressed(dst, **res["rows"])
        if "rows" not in res:
            print(f"  [skip] {stem}", flush=True)
            continue
        done += 1
        tot_bad += res["ents_bad"]
        tot_fail += res["apply_fail"]
        rows_all.append(res)
        # 逐局校验（不通过就立刻喊，别等到训练完才发现数据错位）
        bad_align = res["n_rows_replay"] != res["n_rows_npz"]
        md = float(np.max(res["rows"]["stats_maxdiff"])) if res["rows"]["stats_maxdiff"].size else 0.0
        # npz 的 stats 是 f16：|Δ| 上界 = 该量级下 f16 的半格。最大量级 ~67（my_progress）
        # ⇒ 半格 0.0313；实测全 256 局最大 0.0208（f16 把 -66.6667 存成 -66.6875）。
        # 取 0.04 作阈值：超过就不是量化噪声了。
        flag = "❗" if (bad_align or res["ents_bad"] or md > 0.04) else ""
        print(f"  [{i:3d}/{len(replays)}] {stem}: rows {res['n_rows_replay']}/{res['n_rows_npz']} "
              f"ents_bad={res['ents_bad']} stats_maxdiff={md:.4f} "
              f"terminal={res['terminal']} ({time.time() - t0:.1f}s) {flag}", flush=True)

    if not rows_all:
        raise SystemExit("没有产出任何一局")

    # ── 全局汇总 ──────────────────────────────────────────────────────────
    f1 = np.concatenate([r["rows"]["fire1"].astype(np.float32) for r in rows_all])
    f2 = np.concatenate([r["rows"]["fire2"].astype(np.float32) for r in rows_all])
    cost = np.concatenate([r["rows"]["cost"] for r in rows_all])
    coins = np.concatenate([r["rows"]["coins"] for r in rows_all])
    cd = np.concatenate([r["rows"]["cd_light"] for r in rows_all])
    ntw = np.concatenate([r["rows"]["n_tower"] for r in rows_all])
    mdiff = np.concatenate([r["rows"]["stats_maxdiff"] for r in rows_all])
    n = len(f1)
    # 自洽性：mode1 == (mode2 >= 1)；且 cost 表能逐位重算（抽查）
    consist = float(np.abs((f2 >= 1).astype(np.float32) - f1).max())
    rng = np.random.default_rng(0)
    pick = rng.choice(n, size=min(4000, n), replace=False)
    rnd_err1 = rnd_err2 = 0.0
    for i in pick:
        rnd_err1 = max(rnd_err1, float(np.abs(
            fireable_from_cost_vector(cost[i], int(coins[i]), 1) - f1[i]).max()))
        rnd_err2 = max(rnd_err2, float(np.abs(
            fireable_from_cost_vector(cost[i], int(coins[i]), 2) - f2[i]).max()))

    print(f"\n[汇总] {done} 局 / {n} 个决策点（{n / max(done,1):.0f} 行/局）")
    print(f"  校验：ents mismatch {tot_bad}｜apply 异常 {tot_fail}｜"
          f"stats 与 npz 最大差 {mdiff.max():.4f}（f16 半格 ≤0.0313）")
    print(f"  fireable 自洽：(mode2>=1)==mode1 最大偏差 {consist:.4f}；"
          f"cost 表重算最大偏差 m1={rnd_err1:.4f} m2={rnd_err2:.4f}")
    print(f"  分布：塔数 " + " ".join(f"{k}:{int((ntw == k).sum())}" for k in range(0, 6))
          + f"｜cd==0 {_pct(int((cd == 0).sum()), n).strip()}｜金币中位 {int(np.median(coins))}")

    print(f"\n[逐类点亮率]（{n} 个真实决策点，模式 1 / 模式 2 的均值，模式 2 另给 >0 与 >=1 两档）")
    print(f"  {'类':>3} {'名字':<16} {'m1=1':>7} {'m2>0':>7} {'m2>=1':>7}   {'结构可用':>8}")
    for c in range(FIREABLE_DIM):
        struct = (cost[:, c] >= 0).mean()
        print(f"  {c:>3} {CLASS_NAMES[c]:<16} {f1[:, c].mean():>7.3f} "
              f"{(f2[:, c] > 0).mean():>7.3f} {(f2[:, c] >= 1).mean():>7.3f}   {struct:>8.3f}")

    # 学"攒钱放闪电"的数据可行性：cd==0 时金币落在 90 折点两侧的样本量
    print(f"\n[数据可行性] cd==0（闪电已好）的 {int((cd == 0).sum())} 个决策点按金币分箱：")
    cd0 = cd == 0
    bins = [(0, 45), (45, 60), (60, 90), (90, 135), (135, 200), (200, 10**9)]
    for lo, hi in bins:
        m = cd0 & (coins >= lo) & (coins < hi)
        label = f"[{lo},{hi if hi < 10**9 else '∞'})"
        print(f"  {label:>10} 币：{int(m.sum()):6d} 个（{_pct(int(m.sum()), int(cd0.sum()))}）"
              f"  其中 fire1[17]=1 的 {int(f1[m, 17].sum()):5d}"
              f"  fire2[17] 均值 {f2[m, 17].mean() if m.any() else float('nan'):.2f}")
    # "差一点点就够"的塌缩：mode2 在 [0.8,1) 的样本（= 还差 ≤20% 的钱）
    near = cd0 & (f2[:, 17] >= 0.8) & (f2[:, 17] < 1.0)
    print(f"  cd==0 且 fire2[17]∈[0.8,1)（差一点就够闪电）的样本：{int(near.sum())}")

    summary = {
        "games": done, "rows": n, "ents_mismatch": tot_bad, "apply_fail": tot_fail,
        "stats_maxdiff_max": float(mdiff.max()), "stats_maxdiff_mean": float(mdiff.mean()),
        "mode_consistency_max_dev": consist,
        "cost_recompute_max_dev": {"m1": rnd_err1, "m2": rnd_err2},
        "fire1_rate": {CLASS_NAMES[c]: float(f1[:, c].mean()) for c in range(FIREABLE_DIM)},
        "fire2_mean": {CLASS_NAMES[c]: float(f2[:, c].mean()) for c in range(FIREABLE_DIM)},
        "struct_rate": {CLASS_NAMES[c]: float((cost[:, c] >= 0).mean()) for c in range(FIREABLE_DIM)},
        "cd0_rows": int(cd0.sum()),
        "cd0_near_miss": int(near.sum()),
        "coins_median": int(np.median(coins)),
        "tower_count_hist": {str(k): int((ntw == k).sum()) for k in range(0, 6)},
    }
    (out_dir / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[saved] {out_dir}  ({done} 个 sidecar + _summary.json "
          f"{n * FIREABLE_DIM * 2 * 2 / 1e6:.1f} MB)")
    ok = (tot_bad == 0 and tot_fail == 0 and consist <= 1e-6 and rnd_err1 <= 1e-6
          and rnd_err2 <= 1e-6 and mdiff.max() < 0.04)
    print("[build] " + ("OK：replay 精确、fireable 可无损重算" if ok else "❗有校验项未通过，见上"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
