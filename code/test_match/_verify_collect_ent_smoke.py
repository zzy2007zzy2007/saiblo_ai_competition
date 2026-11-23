#!/usr/bin/env python3
"""**采集落盘校验**（A/B/C/D/E）：`.replay.json` 可重放 + 帧↔对局一致 + 标签齐全 + 体积 + 高级塔占比。

对应 `docs/plan_collect_ent_smoke_20261122.md` §3。**只读**采集产物，不改任何既有文件。

## A. replay 可重放（默认 2 局）
用 replay 的 `steps`（**每回合双方实际被执行的 op**）重放到终局 ⇒ 终局的
`base_hp` / `winner` / `rounds` / `terminal` 必须与 replay 的 `result` **逐字段一致**。
重放循环照 `code/test_match/_diag_ppo_argmax_vs_exec.py:307-377`（同序 apply 0/1 + advance_round），
只多两处：① 每回合内 `terminal` 提前 break（= 采集循环的形状）② 每个 op 先 `can_apply_operation` 复核。

## B. 帧 ↔ 对局一致（默认随机 20 帧）
对每帧回放到它的 `(round, player)` 决策点，用**同一个** `extract_entities()`（从采集器 import）
重算，与 npz 里该帧逐项比对：`coins_us/coins_opp/hp_us/hp_opp`、
塔（数量 + 每座的 `owner/x/y/type_raw/level/hp`）、蚁（数量 + 每只的 `owner/x/y/kind/behavior/hp/max_hp/age/level`）、
`stats`（42 维，重算 `encode_observation`）、`board`（重算后 fp16 量化）。

## C. 标签齐全
每帧 `terminal_hp_diff` / `value` 必须存在、非 NaN/Inf；`value == clip(diff/20, ±1)`；
同局所有帧的 `|diff|` 与 replay 的 `result.hp` 自洽。

## D. 体积
board 帧 / 实体帧 / replay 三者实测字节数 + 按 1024 局外推（假设写在输出里）。

## E. 高级塔占比（**最先报**）
每帧"该方最高塔等级"分布（无塔 / L0 / L1 / L2+，分我方/敌方）+ "任一方含 L2+ 的帧占比"
+ 塔槽级别/原始塔型直方图 + 每局升级类 op 数。

用法：
```bash
PYTHONIOENCODING=utf-8 $P code/test_match/_verify_collect_ent_smoke.py \
    --out training_history/collect_ent_1024 --tag smoke
```
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "code", _REPO / "Ant-Game", _REPO / "code" / "cpp_engine",
           _REPO / "code" / "test_match"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade      # noqa: E402
from my_ai.az_intent.ppo_v3_pos import assert_cpp_engine, reset_tower_ages  # noqa: E402

from collect_ent_frames_selfplay import MAX_ANT, MAX_TW, extract_entities  # noqa: E402

UPGRADE_CLASSES = tuple(range(1, 16))     # 1..15 = 升级成某个具体塔型（`CLASS_SHORT`）
LEVEL_BUCKETS = {-1: "无塔", 0: "L0", 1: "L1", 2: "L2+"}


def _make_op(t: int, a0: int, a1: int):
    from SDK.backend.model import Operation
    return Operation(int(t), int(a0), int(a1))


# ─── replay（A/B 共用；形状与采集循环严格一致） ──────────────────────────────
def replay_game(replay: dict[str, Any],
                hook: Callable[[Any, int, int], None] | None = None
                ) -> tuple[Any, dict[str, int]]:
    """按 replay 的 steps 重放一局 ⇒ `(终局 state, 计数)`。

    `hook(state, round, player)` 在该决策点、**apply 之前**被调用（B 用它取帧）。
    """
    seed = int(replay["seed"])
    state = make_facade(seed, what=f"verify-replay seed={seed}")
    assert_cpp_engine(state, what="verify-replay 建局后")
    reset_tower_ages()
    n_illegal = n_hook = n_steps = 0
    for st in replay["steps"]:
        if state.terminal:
            break
        rnd = int(st["round"])
        if int(state.round_index) != rnd:          # 回合号必须严格对齐（错位 ⇒ 数据不可信）
            raise AssertionError(f"回合错位：replay={rnd} 实际={int(state.round_index)}")
        n_steps += 1
        for player in (0, 1):
            if state.terminal:
                break
            if hook is not None:
                hook(state, rnd, player)
                n_hook += 1
            ops = [_make_op(*o) for o in st.get(f"op{player}", [])]
            for op in ops:                        # 复核合法性（必须 0 非法）
                if not state.can_apply_operation(int(player), op):
                    n_illegal += 1
            state.apply_operation_list(int(player), ops)
        if not state.terminal:
            state.advance_round()
    return state, {"n_steps": n_steps, "n_illegal": n_illegal, "n_hook": n_hook}


def _replay_path(out: Path, game: dict[str, Any]) -> Path:
    return out / "replays" / f"e3_sp_seed{int(game['seed']):05d}_seat{int(game['seat_a'])}.replay.json"


# ─── A ──────────────────────────────────────────────────────────────────────
def check_a(out: Path, meta: dict[str, Any], n_check: int) -> dict[str, Any]:
    rows = []
    games = sorted(meta["games"], key=lambda g: (int(g["seed"]), int(g["seat_a"])))[:n_check]
    for g in games:
        rp = _replay_path(out, g)
        replay = json.loads(rp.read_text(encoding="utf-8"))
        state, cnt = replay_game(replay)
        hp = [int(state.bases[0].hp), int(state.bases[1].hp)]
        win = None if state.winner is None else int(state.winner)
        res = replay["result"]
        checks = {
            "base_hp": (hp == list(res["hp"]), f"回放={hp} 记录={list(res['hp'])}"),
            "winner": (win == res["winner"], f"回放={win} 记录={res['winner']}"),
            "rounds": (int(state.round_index) == int(res["rounds"]),
                       f"回放={int(state.round_index)} 记录={res['rounds']}"),
            "terminal": (bool(state.terminal) == bool(res["terminal"]),
                         f"回放={bool(state.terminal)} 记录={res['terminal']}"),
            "op_legal": (cnt["n_illegal"] == 0, f"非法 op = {cnt['n_illegal']}"),
        }
        rows.append({"file": rp.name, "seed": replay["seed"], "seat_a": replay.get("seat_a"),
                     "n_steps": cnt["n_steps"], "checks": checks,
                     "all_ok": all(ok for ok, _ in checks.values())})
    return {"n": len(rows), "rows": rows, "all_ok": all(r["all_ok"] for r in rows)}


# ─── B ──────────────────────────────────────────────────────────────────────
def _tower_rows(d: dict[str, Any], i: int | None = None) -> list[tuple]:
    """塔的多重集：`(is_own, pos, type_raw, level, hp)`。`i` 给定时取该帧的行。"""
    if i is None:
        tm, tc, tp, tr, tv, th = (d["tower_mask"], d["tower_cont"], d["tower_pos"],
                                  d["tower_type_raw"], d["tower_level"], d["tower_hp"])
    else:
        tm, tc, tp, tr, tv, th = (d["tower_mask"][i], d["tower_cont"][i], d["tower_pos"][i],
                                  d["tower_type_raw"][i], d["tower_level"][i], d["tower_hp"][i])
    out = []
    for k in range(len(tm)):
        if bool(tm[k]):
            out.append((int(float(tc[k][0]) > 0.5), int(tp[k]), int(tr[k]), int(tv[k]), int(th[k])))
    return sorted(out)


def _ant_rows(d: dict[str, Any], i: int | None = None) -> list[tuple]:
    """蚁的多重集：`(is_own, pos, kind, behavior, hp, max_hp, age, level)`。"""
    if i is None:
        am, ac, ap, ak, ab, ah, amx, aa, al = (
            d["ant_mask"], d["ant_cont"], d["ant_pos"], d["ant_kind"], d["ant_behavior"],
            d["ant_hp"], d["ant_max_hp"], d["ant_age"], d["ant_level"])
    else:
        am, ac, ap, ak, ab, ah, amx, aa, al = (
            d["ant_mask"][i], d["ant_cont"][i], d["ant_pos"][i], d["ant_kind"][i],
            d["ant_behavior"][i], d["ant_hp"][i], d["ant_max_hp"][i], d["ant_age"][i],
            d["ant_level"][i])
    out = []
    for k in range(len(am)):
        if bool(am[k]):
            out.append((int(float(ac[k][0]) > 0.5), int(ap[k]), int(ak[k]), int(ab[k]),
                        int(ah[k]), int(amx[k]), int(aa[k]), int(al[k])))
    return sorted(out)


def check_b(ent: dict[str, np.ndarray], meta: dict[str, Any], out: Path, n_check: int,
            boards: np.ndarray, seed: int = 20261122) -> dict[str, Any]:
    feat = default_feat()
    n = int(ent["seed"].shape[0])
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(n, size=min(int(n_check), n), replace=False))
    by_gid = {int(g["game_uid"]): g for g in meta["games"]}
    want_by_gid: dict[int, dict[tuple[int, int], int]] = {}
    for i in pick:
        want_by_gid.setdefault(int(ent["game_id"][i]), {})[
            (int(ent["round"][i]), int(ent["player"][i]))] = int(i)

    rows: list[dict[str, Any]] = []
    for gid, want in want_by_gid.items():
        replay = json.loads(_replay_path(out, by_gid[gid]).read_text(encoding="utf-8"))
        got: dict[int, dict[str, Any]] = {}

        def hook(state: Any, rnd: int, player: int) -> None:
            i = want.get((int(rnd), int(player)))
            if i is None:
                return
            obs = feat.encode_observation(state, int(player), np.zeros(96))
            got[i] = {"ent": extract_entities(state, int(player)),
                      "stats": np.asarray(obs["stats"], np.float32),
                      "board": np.asarray(obs["board"], np.float32).astype(np.float16)}

        replay_game(replay, hook=hook)

        for (rnd, player), i in want.items():
            if i not in got:
                rows.append({"frame": i, "ok": False, "issues": [f"回放没到该决策点 (round={rnd}, "
                                                                f"player={player})"], "_gid": gid,
                             "round": rnd, "player": player})
                continue
            now = got[i]
            issues: list[str] = []
            for k in ("coins_us", "coins_opp", "hp_us", "hp_opp"):
                if int(now["ent"][k]) != int(ent[k][i]):
                    issues.append(f"{k}: 记录={int(ent[k][i])} 回放={int(now['ent'][k])}")
            t_rec, t_now = _tower_rows(ent, i), _tower_rows(now["ent"])
            if t_rec != t_now:
                issues.append(f"towers: 记录={t_rec} 回放={t_now}")
            a_rec, a_now = _ant_rows(ent, i), _ant_rows(now["ent"])
            if a_rec != a_now:
                diff = next((x for x in zip(a_rec, a_now) if x[0] != x[1]), None)
                issues.append(f"ants: 记录 {len(a_rec)} 只 / 回放 {len(a_now)} 只；首个差异 = {diff}")
            ds = float(np.max(np.abs(now["stats"] - ent["stats"][i])))
            if ds > 1e-6:
                issues.append(f"stats: max|Δ| = {ds:.3e}")
            b_rec = np.asarray(boards[i], np.float16)
            b_now = now["board"]
            n_bad = int((b_rec != b_now).sum())
            if n_bad:
                issues.append(f"board: {n_bad}/{b_rec.size} 元素不等（max|Δ| = "
                              f"{float(np.max(np.abs(b_rec.astype(np.float32) - b_now.astype(np.float32))))}）")
            rows.append({"frame": i, "_gid": gid, "round": int(ent["round"][i]),
                         "player": int(ent["player"][i]), "ok": not issues, "issues": issues,
                         "n_towers": len(t_rec), "n_ants": len(a_rec),
                         "stats_max_abs_diff": ds, "board_mismatch": n_bad})
    rows.sort(key=lambda r: r["frame"])
    return {"n": len(rows), "rows": rows, "all_ok": all(r["ok"] for r in rows),
            "n_tower_items": int(sum(r.get("n_towers", 0) for r in rows)),
            "n_ant_items": int(sum(r.get("n_ants", 0) for r in rows)),
            "pick": [int(x) for x in pick]}


# ─── C ──────────────────────────────────────────────────────────────────────
def check_c(ent: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[str, Any]:
    """标签自洽：`value == clip(diff/20, ±1)`；**平局**（终局 hp 相等但引擎判了 winner 的
    "回合上限"局）按 `az_selfplay`/`lowq` 的同一口径取 ±0.1（`winner==0 ⇒ p0 +0.1`）。"""
    n = int(ent["value"].shape[0])
    v = np.asarray(ent["value"], np.float64)
    d = np.asarray(ent["terminal_hp_diff"], np.float64)
    gid = np.asarray(ent["game_id"])
    pl = np.asarray(ent["player"], np.int64)
    n_nan = int(np.isnan(v).sum() + np.isnan(d).sum())
    n_inf = int(np.isinf(v).sum() + np.isinf(d).sum())
    win_by_gid = {int(g["game_uid"]): g["winner"] for g in meta["games"]}
    expect = np.clip(d / 20.0, -1.0, 1.0)
    n_tie = 0
    for g in np.unique(gid):
        sel = gid == g
        tie = sel & (d == 0)
        k = int(tie.sum())
        if k:
            n_tie += k
            w = win_by_gid[int(g)]
            if w is None:                      # 无 winner 的平局：标签只能给 0（本次应恒不出现）
                expect[tie] = 0.0
            else:
                mag = 0.1
                for p in (0, 1):
                    s = sel & (pl == p)
                    sign = (1.0 if (int(w) == 0) == (p == 0) else -1.0)
                    expect[s & (d == 0)] = sign * mag
    bad = int((np.abs(v - expect) > 1e-6).sum())
    per_game = {}
    for g in np.unique(gid):
        sel = gid == g
        per_game[int(g)] = {"n_frames": int(sel.sum()),
                            "unique_diffs": sorted({int(x) for x in d[sel]}),
                            "value_min": float(v[sel].min()), "value_max": float(v[sel].max())}
    hp_by_gid = {int(g["game_uid"]): g["hp"] for g in meta["games"]}
    mismatch_hp = []
    for g, info in per_game.items():
        hp = hp_by_gid[g]
        if not set(info["unique_diffs"]) <= {int(hp[0] - hp[1]), int(hp[1] - hp[0])}:
            mismatch_hp.append({"game_uid": g, "diffs": info["unique_diffs"], "replay_hp": hp})
    return {"n_frames": n, "n_nan": n_nan, "n_inf": n_inf, "n_tie_frames": n_tie,
            "n_value_inconsistent": bad, "per_game": per_game, "hp_mismatch": mismatch_hp,
            "value_min": float(v.min()), "value_max": float(v.max()),
            "value_mean": float(v.mean()), "value_std": float(v.std()),
            "std_of_diff": float(d.std()),
            "all_ok": (n_nan == 0 and n_inf == 0 and bad == 0 and not mismatch_hp)}


# ─── D ──────────────────────────────────────────────────────────────────────
def check_d(out: Path, tag: str, ent: dict[str, np.ndarray], summary: dict[str, Any],
            n_games_target: int = 1024) -> dict[str, Any]:
    ent_path = out / "frames" / f"ent_{tag}.npz"
    board_path = out / "frames" / f"board_{tag}.npy"
    n_games = int(summary["n_games"])
    n_frames = int(ent["value"].shape[0])
    ent_raw = int(sum(ent[k].nbytes for k in ent))
    board_raw = int(board_path.stat().st_size)
    replay_bytes = int(summary["replay_bytes_total"])
    ent_npz = int(ent_path.stat().st_size)
    scale = n_games_target / max(n_games, 1)
    p = {"n_games": n_games_target, "n_frames": n_frames * scale,
         "board_GB": board_raw * scale / 1e9,
         "ent_npz_GB": ent_npz * scale / 1e9,
         "ent_raw_GB": ent_raw * scale / 1e9,
         "replay_GB": replay_bytes * scale / 1e9,
         "frames_per_game_assumed": summary["frames_per_game"]}
    p["total_GB_using_npz"] = (board_raw + ent_npz + replay_bytes) * scale / 1e9
    p["total_GB_using_raw_ent"] = (board_raw + ent_raw + replay_bytes) * scale / 1e9
    return {"games": n_games, "frames": n_frames,
            "board_npy_bytes": board_raw, "ent_npz_bytes_compressed": ent_npz,
            "ent_raw_bytes_uncompressed": ent_raw, "replay_bytes_total": replay_bytes,
            "bytes_per_frame_board": board_raw / n_frames,
            "bytes_per_frame_ent_raw": ent_raw / n_frames,
            "bytes_per_frame_ent_npz": ent_npz / n_frames,
            "bytes_per_game_replay": replay_bytes / max(n_games, 1),
            "proj": p}


# ─── E ──────────────────────────────────────────────────────────────────────
def check_e(ent: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[str, Any]:
    tm = np.asarray(ent["tower_mask"], bool)
    tl = np.asarray(ent["tower_level"], np.int16)
    own = np.asarray(ent["tower_cont"][:, :, 0], np.float32) > 0.5
    raw = np.asarray(ent["tower_type_raw"], np.int16)
    n = tm.shape[0]

    def max_level(side_mask: np.ndarray) -> np.ndarray:
        best = np.full(n, -1, np.int16)
        for i in range(n):
            sel = tm[i] & side_mask[i]
            if sel.any():
                best[i] = np.int16(np.max(tl[i][sel]))
        return best

    best_own, best_opp = max_level(own), max_level(~own)
    res: dict[str, Any] = {"n_frames": n, "n_games": int(len(np.unique(ent["game_id"])))}
    for name, best in (("own", best_own), ("opp", best_opp)):
        hist = {LEVEL_BUCKETS[k]: int((best == k).sum()) for k in LEVEL_BUCKETS}
        res[name] = {"max_level_hist": hist,
                     "pct": {k: 100.0 * v / n for k, v in hist.items()},
                     "n_any_L1plus": int((best >= 1).sum()),
                     "pct_any_L1plus": 100.0 * float((best >= 1).sum()) / n,
                     "n_any_L2plus": int((best >= 2).sum()),
                     "pct_any_L2plus": 100.0 * float((best >= 2).sum()) / n}
    any_best = np.maximum(best_own, best_opp)          # 任一方最高等级
    res["any_side"] = {"n_any_L1plus": int((any_best >= 1).sum()),
                       "pct_any_L1plus": 100.0 * float((any_best >= 1).sum()) / n,
                       "n_any_L2plus": int((any_best >= 2).sum()),
                       "pct_any_L2plus": 100.0 * float((any_best >= 2).sum()) / n}
    res["slot_level_hist"] = {int(k): int(v)
                              for k, v in zip(*np.unique(tl[tm], return_counts=True))}
    res["slot_type_raw_hist"] = {int(k): int(v)
                                 for k, v in zip(*np.unique(raw[tm], return_counts=True))}
    res["n_tower_slots"] = int(tm.sum())
    res["towers_per_frame_mean"] = float(tm.sum(1).mean())
    res["max_towers_per_frame"] = int(tm.sum(1).max())
    res["max_ants_per_frame"] = int(np.asarray(ent["ant_mask"], bool).sum(1).max())
    res["overflow_towers"] = int((np.asarray(ent["n_towers_raw"], np.int32) > MAX_TW).sum())
    res["overflow_ants"] = int((np.asarray(ent["n_ants_raw"], np.int32) > MAX_ANT).sum())
    per_game = []
    for g in meta["games"]:
        sel = ent["game_id"] == g["game_uid"]
        up = sum(int(v) for h in g["class_hist"].values()
                 for c, v in h.items() if int(c) in UPGRADE_CLASSES)
        bld = sum(int(v) for h in g["class_hist"].values() for c, v in h.items() if int(c) == 0)
        per_game.append({"game_uid": int(g["game_uid"]), "seed": g["seed"], "seat_a": g["seat_a"],
                         "rounds": g["rounds"], "n_decisions": g["n_decisions"],
                         "frames": int(sel.sum()), "frames_L2plus": int((any_best[sel] >= 2).sum()),
                         "frames_L1plus": int((any_best[sel] >= 1).sum()),
                         "upgrade_ops": up, "build_ops": bld,
                         "hp": g["hp"], "winner": g["winner"], "hold_pct": g["hold_pct"]})
    res["per_game"] = per_game
    res["n_games_with_L2plus"] = int(sum(1 for g in per_game if g["frames_L2plus"] > 0))
    return res


# ─── E2：**全决策流**扫描（消除 64 帧抽样的采样误差） ────────────────────────
def check_e_full(out: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """重放每局，在**每一个决策点**（≈每局 900~1000 个）记该方最高塔等级。

    64 帧/局是抽样（每局约 1/15）；若 L2+ 只在很短的窗口里出现，抽样可能全落空
    ⇒ 这一节回答"整局里到底有没有出现过 L2+ 塔"，不依赖抽样。
    """
    per_game = []
    hist = {k: 0 for k in LEVEL_BUCKETS.values()}
    hist_own = {k: 0 for k in LEVEL_BUCKETS.values()}
    hist_opp = {k: 0 for k in LEVEL_BUCKETS.values()}
    n_any_l1 = n_any_l2 = n_dec = 0
    tot_rounds = 0
    for g in sorted(meta["games"], key=lambda x: (int(x["seed"]), int(x["seat_a"]))):
        replay = json.loads(_replay_path(out, g).read_text(encoding="utf-8"))
        rec: list[tuple[int, int]] = []              # (max_own, max_opp) 每个决策点一条

        def hook(state: Any, rnd: int, player: int) -> None:
            best = {-1: -1, 0: -1, 1: -1}
            for t in state.towers:
                own = (int(t.player) == int(player))
                k = 0 if own else 1
                best[k] = max(best[k], int(t.level))
            rec.append((best[0], best[1]))

        replay_game(replay, hook=hook)
        tot_rounds += int(g["rounds"])
        n_dec += len(rec)
        g_l1 = g_l2 = 0
        for own, opp in rec:
            for best, hh in ((own, hist_own), (opp, hist_opp)):
                key = "无塔" if best < 0 else ("L0" if best == 0 else ("L1" if best == 1 else "L2+"))
                hh[key] += 1
            anyb = max(own, opp)
            key_a = "无塔" if anyb < 0 else ("L0" if anyb == 0 else ("L1" if anyb == 1 else "L2+"))
            hist[key_a] += 1
            g_l1 += int(anyb >= 1)
            g_l2 += int(anyb >= 2)
            n_any_l1 += int(anyb >= 1)
            n_any_l2 += int(anyb >= 2)
        per_game.append({"seed": g["seed"], "seat_a": g["seat_a"], "n_decision_points": len(rec),
                         "L1plus": g_l1, "L2plus": g_l2,
                         "max_level_ever": int(max((max(o, p) for o, p in rec), default=-1))})
    return {"n_decision_points": n_dec, "total_rounds": tot_rounds,
            "any_side_hist": hist, "own_hist": hist_own, "opp_hist": hist_opp,
            "n_any_L1plus": n_any_l1, "pct_any_L1plus": 100.0 * n_any_l1 / max(n_dec, 1),
            "n_any_L2plus": n_any_l2, "pct_any_L2plus": 100.0 * n_any_l2 / max(n_dec, 1),
            "n_games_with_L2plus": int(sum(1 for g in per_game if g["L2plus"] > 0)),
            "max_level_ever": int(max((g["max_level_ever"] for g in per_game), default=-1)),
            "per_game": per_game}


# ─── main ───────────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="采集落盘校验 A/B/C/D/E")
    ap.add_argument("--out", default="training_history/collect_ent_1024")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--n-replay-check", type=int, default=2)
    ap.add_argument("--n-frame-check", type=int, default=20)
    ap.add_argument("--n-games-target", type=int, default=1024)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    out = Path(a.out)
    z = np.load(out / "frames" / f"ent_{a.tag}.npz")
    ent = {k: z[k] for k in z.files}
    boards = np.load(out / "frames" / f"board_{a.tag}.npy", mmap_mode="r")
    meta = json.loads((out / "frames" / f"meta_{a.tag}.json").read_text(encoding="utf-8"))
    summary = json.loads((out / f"summary_{a.tag}.json").read_text(encoding="utf-8"))

    e = check_e(ent, meta)
    print("=" * 80)
    print("E. **高级塔占比（最先报）** —— 每帧『该方最高塔等级』")
    print("=" * 80)
    print(f"帧数 = {e['n_frames']}（{e['n_games']} 局）；塔槽总数 {e['n_tower_slots']}")
    print(f"{'视角':<6}{'无塔':>17}{'L0':>17}{'L1':>17}{'L2+':>17}")
    for name, label in (("own", "我方"), ("opp", "敌方")):
        h, p = e[name]["max_level_hist"], e[name]["pct"]
        print(f"{label:<6}" + "".join(f"{h[k]:>9}({p[k]:>5.2f}%)" for k in
                                      ("无塔", "L0", "L1", "L2+")))
    print(f"我方含 L1+ 的帧 {e['own']['n_any_L1plus']} = {e['own']['pct_any_L1plus']:.3f}%；"
          f"含 L2+ {e['own']['n_any_L2plus']} = **{e['own']['pct_any_L2plus']:.3f}%**")
    print(f"敌方含 L1+ 的帧 {e['opp']['n_any_L1plus']} = {e['opp']['pct_any_L1plus']:.3f}%；"
          f"含 L2+ {e['opp']['n_any_L2plus']} = **{e['opp']['pct_any_L2plus']:.3f}%**")
    print(f"**任一方含 L1+ 的帧 {e['any_side']['n_any_L1plus']} = "
          f"{e['any_side']['pct_any_L1plus']:.3f}%**")
    print(f"**任一方含 L2+ 的帧 {e['any_side']['n_any_L2plus']} = "
          f"{e['any_side']['pct_any_L2plus']:.3f}%**")
    print(f"含 L2+ 的局：{e['n_games_with_L2plus']} / {e['n_games']}")
    print(f"塔槽级 level 直方图 {e['slot_level_hist']}")
    print(f"原始塔型直方图 {e['slot_type_raw_hist']}")
    print(f"每帧塔数 mean {e['towers_per_frame_mean']:.3f} / max {e['max_towers_per_frame']}；"
          f"max 蚁数 {e['max_ants_per_frame']}；溢槽（塔 {MAX_TW}/蚁 {MAX_ANT}）帧数 "
          f"{e['overflow_towers']}/{e['overflow_ants']}")
    print("每局：")
    for g in e["per_game"]:
        print(f"  seed={g['seed']:>3} seat_a={g['seat_a']} rounds={g['rounds']:>3} "
              f"dec={g['n_decisions']:>4} frames={g['frames']:>3} L1+帧={g['frames_L1plus']:>3} "
              f"L2+帧={g['frames_L2plus']:>3} 建塔op={g['build_ops']:>4} 升级op={g['upgrade_ops']:>3} "
              f"hp={g['hp']} winner={g['winner']}")

    ef = check_e_full(out, meta)
    print("\n" + "-" * 80)
    print(f"E2. **全决策流扫描**（重放全部 {ef['total_rounds']} 回合 / "
          f"{ef['n_decision_points']} 个决策点；不依赖 64 帧抽样）")
    print("-" * 80)
    print(f"{'视角':<6}{'无塔':>17}{'L0':>17}{'L1':>17}{'L2+':>17}")
    n = ef["n_decision_points"]
    for name, label in (("own_hist", "我方"), ("opp_hist", "敌方"), ("any_side_hist", "任一方")):
        h = ef[name]
        print(f"{label:<6}" + "".join(f"{h[k]:>9}({100.0 * h[k] / n:>5.2f}%)"
                                      for k in ("无塔", "L0", "L1", "L2+")))
    print(f"全流：任一方含 L1+ = {ef['n_any_L1plus']}/{n} = {ef['pct_any_L1plus']:.3f}%；"
          f"**任一方含 L2+ = {ef['n_any_L2plus']}/{n} = {ef['pct_any_L2plus']:.3f}%**")
    print(f"全流：**整局里出现过的最高塔等级 = L{ef['max_level_ever']}**"
          f"（-1 = 全程无塔）；含 L2+ 的局 {ef['n_games_with_L2plus']}/{len(ef['per_game'])}")
    for g in ef["per_game"]:
        print(f"  seed={g['seed']:>3} seat_a={g['seat_a']} 决策点={g['n_decision_points']:>4} "
              f"L1+={g['L1plus']:>4} L2+={g['L2plus']:>4} 最高等级=L{g['max_level_ever']}")

    b = check_b(ent, meta, out, int(a.n_frame_check), boards)
    print("\n" + "=" * 80)
    print(f"B. 帧↔对局一致（随机 {b['n']} 帧；塔项 {b['n_tower_items']}、蚁项 {b['n_ant_items']}）")
    print("=" * 80)
    for r in b["rows"]:
        print(f"  frame={r['frame']:>4} gid={r['_gid']} round={r['round']:>3} "
              f"player={r['player']} 塔{r.get('n_towers', '?')} 蚁{r.get('n_ants', '?')} "
              f"statsΔ={r.get('stats_max_abs_diff', float('nan')):.2e} → "
              + ("✓ 一致" if r["ok"] else f"❌ 不一致 {r['issues']}"))
    print(f"**B 总体：{'全部一致' if b['all_ok'] else '有不一致'}（{b['n']} 帧）**")

    a_res = check_a(out, meta, int(a.n_replay_check))
    print("\n" + "=" * 80)
    print(f"A. replay 可重放（{a_res['n']} 局）")
    print("=" * 80)
    for r in a_res["rows"]:
        print(f"  {r['file']}（seed={r['seed']} seat_a={r['seat_a']}，{r['n_steps']} 回合）")
        for k, (ok, detail) in r["checks"].items():
            print(f"    {k:<10} {'✓ 一致' if ok else '❌ 不一致'}   {detail}")
    print(f"**A 总体：{'全部一致' if a_res['all_ok'] else '有不一致'}**")

    c = check_c(ent, meta)
    print("\n" + "=" * 80)
    print("C. 标签齐全（terminal 标签 = 终局血差）")
    print("=" * 80)
    print(f"帧数 {c['n_frames']}；NaN {c['n_nan']}；Inf {c['n_inf']}；"
          f"value≠期望 的帧 {c['n_value_inconsistent']}（其中平局帧 {c['n_tie_frames']}，"
          f"按 ±0.1 口径）")
    print(f"value: min {c['value_min']:+.3f} / mean {c['value_mean']:+.4f} / "
          f"max {c['value_max']:+.3f} / std {c['value_std']:.4f}；diff std {c['std_of_diff']:.3f}")
    print(f"每局 |diff| 与 replay hp 自洽：{'是' if not c['hp_mismatch'] else c['hp_mismatch']}")
    print(f"**C 总体：{'齐全' if c['all_ok'] else '有问题'}**")

    d = check_d(out, a.tag, ent, summary, int(a.n_games_target))
    print("\n" + "=" * 80)
    print("D. 体积（实测）+ 外推")
    print("=" * 80)
    print(f"{d['games']} 局 / {d['frames']} 帧：")
    print(f"  board 帧 {d['board_npy_bytes']/1e6:>9.3f} MB（{d['bytes_per_frame_board']:>7.0f} B/帧）")
    print(f"  实体帧   {d['ent_npz_bytes_compressed']/1e6:>9.3f} MB（npz 压缩后；raw "
          f"{d['ent_raw_bytes_uncompressed']/1e6:.3f} MB = {d['bytes_per_frame_ent_raw']:.0f} B/帧）")
    print(f"  replay   {d['replay_bytes_total']/1e3:>9.3f} KB（{d['bytes_per_game_replay']/1e3:.2f} KB/局）")
    p = d["proj"]
    print(f"外推 {a.n_games_target} 局（假设：{p['frames_per_game_assumed']} 帧/局、每局体积同分布、"
          f"≈{p['n_frames']:.0f} 帧）：")
    print(f"  board {p['board_GB']:.2f} GB + 实体 {p['ent_npz_GB']:.2f} GB(npz) / "
          f"{p['ent_raw_GB']:.2f} GB(raw) + replay {p['replay_GB']:.2f} GB "
          f"⇒ **合计 {p['total_GB_using_npz']:.2f} GB**（raw 实体则 "
          f"{p['total_GB_using_raw_ent']:.2f} GB）")

    if a.json:
        Path(a.json).write_text(json.dumps({"E": e, "E2_full_stream": ef, "B": b, "A": a_res,
                                            "C": c, "D": d},
                                           ensure_ascii=False, indent=2, default=str),
                                encoding="utf-8")
        print(f"\n[json] -> {a.json}")
    ok = b["all_ok"] and a_res["all_ok"] and c["all_ok"]
    print(f"\n[总判定] A/B/C = {'全部通过' if ok else '有失败项'}；"
          f"E: 任一方 L2+ 帧占比 {e['any_side']['pct_any_L2plus']:.3f}%"
          f"（全流 {ef['pct_any_L2plus']:.3f}%）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
