# -*- coding: utf-8 -*-
"""阶段 A：把 **s1（idle rollout）** 与 s2（flat rollout）两套软最大值标签一次算出来。

数据：`training_history/collect_v2_s1/az_selfplay_seed*.{npz,cand.jsonl,ents.jsonl}`
（1:1 同序写出，见 `az_selfplay.py:819-869`）。**不需要重跑引擎**：`s1`/`s2` 都是
`cand.jsonl` 里逐候选直存的字段（`probe_softmax_s1_cov.py` 三项自检全过；
`s1` 还可逐位复算，见 `verify_s1_recompute.py`）。

每个决策点输出（`training_history/rollout_softmax_s1_20261105/decisions.npz`）：

  · 元数据：game_idx/seed/row/round/player/coins/coins_opp/cd/n_cand/chosen_idx/root_value/
    value_target/hp_us/hp_opp/n_towers_us/n_towers_opp/V(=tanh(value_net(board,stats)))
  · 两套标签：`s1sm_{τ}`、`s2sm_{τ}`，τ ∈ {0.05,0.1,0.2,0.5,1.0}
                 softmax_value(s) = Σ_a softmax(score_a/τ) · score_a
  · 每套的分数摘要：mean/max/min/HOLD/best_light/best_build/best_upg/best_nonlight
  · 决策内分解：`{s1,s2}_d{class}_{τ}` = softmax(全菜单) − softmax(删掉该类后重归一化)，
    class ∈ {light, build, upg, down, hold}
  · 计数：n_light/n_build/n_upg/n_down/n_hold/has_light/castable

另存 `light_rows.json`：castable（coins≥90 且 cd==0）决策的完整候选表（含 s1 **和** s2），
供分析脚本做配对比较，不用再读 jsonl。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "Ant-Game", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

COLL = ROOT / "training_history" / "collect_v2_s1"
OUT = ROOT / "training_history" / "rollout_softmax_s1_20261105"
CKPT = ROOT / "checkpoints" / "posnet_A_k5_m32.pt"   # value_state == valnet_A2

LIGHTNING_OP = 21
WEAPON_LIGHTNING = 1
TAUS = (0.05, 0.1, 0.2, 0.5, 1.0)
DT = (0.05, 0.1, 0.5)     # τ 只对这三个算逐类分解（省内存，0.2/1.0 与趋势一致）

SCALAR_KEYS = (
    "game_idx", "seed", "row", "round", "player", "coins", "cd", "coins_opp", "n_cand",
    "chosen_idx", "root_value", "value_target", "n_hold", "n_light", "n_build", "n_upg",
    "n_down", "n_super", "has_light", "castable", "n_towers_us", "n_towers_opp",
    "V", "hp_us", "hp_opp", "light_active",
    "s1_mean", "s1_max", "s1_min", "s1_hold", "s1_best_light", "s1_best_build",
    "s1_best_upg", "s1_best_nonlight", "s1_gap12",
    "s2_mean", "s2_max", "s2_min", "s2_hold", "s2_best_light", "s2_best_build",
    "s2_best_upg", "s2_best_nonlight", "s2_gap12",
)


def softmax_value(sc, tau: float) -> float:
    sc = np.asarray(sc, dtype=np.float64)
    z = sc / float(tau)
    w = np.exp(z - z.max())
    w /= w.sum()
    return float((w * sc).sum())


def leave_out(sc: np.ndarray, keep: np.ndarray, tau: float) -> float:
    """softmax(全菜单) − softmax(keep 子集, 重归一化)。keep 为空 ⇒ nan。"""
    if not keep.any() or keep.all():
        return float("nan")
    return softmax_value(sc, tau) - softmax_value(sc[keep], tau)


def _best(sc: np.ndarray, mask: np.ndarray) -> float:
    return float(sc[mask].max()) if mask.any() else float("nan")


def main() -> int:
    import torch

    from my_ai.az_intent.az_selfplay import load_three_models

    OUT.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    print(f"games={len(seeds)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, vm = load_three_models(str(CKPT))
    vm.to(dev).eval()
    print(f"value net on {dev} (value_state == valnet_A2)", flush=True)

    rows = {k: [] for k in SCALAR_KEYS}
    for tag in ("s1sm", "s2sm"):
        for tau in TAUS:
            rows[f"{tag}_{tau}"] = []
    for tag in ("s1", "s2"):
        for cls in ("light", "build", "upg", "down", "hold"):
            for tau in DT:
                rows[f"{tag}_d{cls}_{tau}"] = []

    light_rows = []
    n_bad_align = 0

    for gi, seed in enumerate(seeds):
        npz = np.load(COLL / f"az_selfplay_seed{seed:05d}.npz")
        grecs = [json.loads(x) for x in
                 (COLL / f"az_selfplay_seed{seed:05d}.cand.jsonl").read_text(
                     encoding="utf-8").splitlines()]
        erecs = [json.loads(x) for x in
                 (COLL / f"az_selfplay_seed{seed:05d}.ents.jsonl").read_text(
                     encoding="utf-8").splitlines()]
        n = len(npz["board"])
        assert len(grecs) == len(erecs) == n, (seed, len(grecs), len(erecs), n)

        board = np.asarray(npz["board"], dtype=np.float32)
        stats = np.asarray(npz["stats"], dtype=np.float32)
        V = np.zeros(n, dtype=np.float32)
        with torch.no_grad():
            for i in range(0, n, 1024):
                b = torch.from_numpy(board[i:i + 1024]).to(dev)
                s = torch.from_numpy(stats[i:i + 1024]).to(dev)
                raw = vm(b, s)["value"].reshape(-1)
                V[i:i + 1024] = torch.tanh(raw).cpu().numpy()
        del board, stats, npz

        for i, (g, e) in enumerate(zip(grecs, erecs)):
            pl = int(e["player"])
            if int(g.get("player", -1)) != pl or int(g.get("round", -1)) != int(e["round"]):
                n_bad_align += 1
            coins = int(e["coins"][pl])
            cd = int(e["weapon_cd"][pl][WEAPON_LIGHTNING])
            cands = g.get("cand") or []
            s1, s2 = g.get("s1"), g.get("s2")
            if (not cands or s1 is None or s2 is None
                    or len(s1) != len(cands) or len(s2) != len(cands)):
                continue
            a1 = np.asarray(s1, dtype=np.float64)
            a2 = np.asarray(s2, dtype=np.float64)
            kinds = [{int(t[0]) for t in (b or ())} for b in cands]
            is_l = np.array([LIGHTNING_OP in k for k in kinds], dtype=bool)
            is_h = np.array([len(b or ()) == 0 for b in cands], dtype=bool)
            is_b = np.array([11 in k for k in kinds], dtype=bool)
            is_u = np.array([12 in k for k in kinds], dtype=bool)
            is_d = np.array([13 in k for k in kinds], dtype=bool)
            is_s = np.array([bool(k & {21, 22, 23, 24}) for k in kinds], dtype=bool)

            has_light = bool(is_l.any())
            castable = bool(coins >= 90 and cd == 0)
            rows["game_idx"].append(gi)
            rows["seed"].append(seed)
            rows["row"].append(i)
            rows["round"].append(int(e["round"]))
            rows["player"].append(pl)
            rows["coins"].append(coins)
            rows["coins_opp"].append(int(e["coins"][1 - pl]))
            rows["cd"].append(cd)
            rows["n_cand"].append(len(cands))
            rows["chosen_idx"].append(int(g.get("chosen_idx", -1)))
            rows["root_value"].append(float(g.get("root_value", np.nan)))
            rows["value_target"].append(float(e.get("value_target", np.nan)))
            rows["n_hold"].append(int(is_h.sum()))
            rows["n_light"].append(int(is_l.sum()))
            rows["n_build"].append(int(is_b.sum()))
            rows["n_upg"].append(int(is_u.sum()))
            rows["n_down"].append(int(is_d.sum()))
            rows["n_super"].append(int(is_s.sum()))
            rows["has_light"].append(int(has_light))
            rows["castable"].append(int(castable))
            tw = e["towers"]
            rows["n_towers_us"].append(int(sum(1 for t in tw if int(t[1]) == pl)))
            rows["n_towers_opp"].append(int(sum(1 for t in tw if int(t[1]) == 1 - pl)))
            rows["V"].append(float(V[i]))
            rows["hp_us"].append(int(e["hp_us"]))
            rows["hp_opp"].append(int(e["hp_opp"]))
            eff = e.get("effects") or []
            rows["light_active"].append(int(any(int(x[0]) == WEAPON_LIGHTNING and
                                               int(x[1]) == pl for x in eff)))
            for tag, sc in (("s1", a1), ("s2", a2)):
                rows[f"{tag}_mean"].append(float(sc.mean()))
                rows[f"{tag}_max"].append(float(sc.max()))
                rows[f"{tag}_min"].append(float(sc.min()))
                rows[f"{tag}_hold"].append(_best(sc, is_h))
                rows[f"{tag}_best_light"].append(_best(sc, is_l))
                rows[f"{tag}_best_build"].append(_best(sc, is_b))
                rows[f"{tag}_best_upg"].append(_best(sc, is_u))
                rows[f"{tag}_best_nonlight"].append(_best(sc, ~is_l))
                rows[f"{tag}_gap12"].append(
                    float(np.sort(sc)[-1] - np.sort(sc)[-2]) if sc.size > 1 else 0.0)
                for tau in TAUS:
                    rows[f"{tag}sm_{tau}"].append(softmax_value(sc, tau))
                for cls, mask in (("light", is_l), ("build", is_b), ("upg", is_u),
                                  ("down", is_d), ("hold", is_h)):
                    for tau in DT:
                        rows[f"{tag}_d{cls}_{tau}"].append(leave_out(sc, ~mask, tau))

            if castable:
                light_rows.append({
                    "seed": seed, "row": i, "round": int(e["round"]), "player": pl,
                    "coins": coins, "cd": cd, "V": float(V[i]),
                    "n_cand": len(cands), "has_light": has_light,
                    "chosen_idx": int(g.get("chosen_idx", -1)),
                    "s1": [float(x) for x in a1], "s2": [float(x) for x in a2],
                    "kinds": [sorted(k) for k in kinds],
                    "sizes": [len(b or ()) for b in cands],
                    "hp_us": int(e["hp_us"]), "hp_opp": int(e["hp_opp"]),
                })

        if (gi + 1) % 32 == 0:
            print(f"  {gi+1}/{len(seeds)} games, decisions={len(rows['seed'])}, "
                  f"castable={int(np.sum(rows['castable']))}", flush=True)

    out = {k: np.asarray(v) for k, v in rows.items()}
    print(f"\ndecisions={len(out['seed'])} bad_align={n_bad_align}", flush=True)
    print(f"castable={int(out['castable'].sum())} has_light={int(out['has_light'].sum())}",
          flush=True)
    for k in ("s1sm_0.05", "s2sm_0.05", "s1_mean", "s2_mean", "V"):
        x = out[k]
        print(f"  {k:<10} mean={x.mean():+.4f} med={np.median(x):+.4f} sd={x.std():.4f}",
              flush=True)
    np.savez_compressed(OUT / "decisions.npz", **out)
    (OUT / "light_rows.json").write_text(json.dumps(light_rows, ensure_ascii=False),
                                         encoding="utf-8")
    print(f"wrote {OUT/'decisions.npz'} and {OUT/'light_rows.json'} "
          f"({len(light_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
