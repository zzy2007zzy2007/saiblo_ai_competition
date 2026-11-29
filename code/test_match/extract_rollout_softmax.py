"""Stage A/B for the rollout-softmax-value test (see docs/rollout_softmax_value_20261105.md).

Reads `training_history/collect_v2_s1/az_selfplay_seed*.{npz,cand.jsonl,ents.jsonl}`
(1:1 same order, written from the same `samples` list) and produces:

  * `training_history/rollout_softmax_value_20261105/decisions.npz`
      one row per decision: seed, row, round, player, coins, cd_lightning, n_cand,
      V(s) = tanh(value_net(board,stats)) with the collection value net (= valnet_A2),
      hp_us/hp_opp, n_towers, n_light_cand, and softmax_value(τ) for τ ∈ TAUS.
  * `.../light_rows.json` — per-decision candidate tables for the ~3.8k castable
      decisions (coins≥90 & lightning cd==0), with/without a lightning candidate.

No engine replay is needed: `s2` (stage-2 flat rollout score) is stored per candidate
in cand.jsonl and already *is* the value-net leaf average (see doc §1).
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
OUT = ROOT / "training_history" / "rollout_softmax_value_20261105"
CKPT = ROOT / "checkpoints" / "posnet_A_k5_m32.pt"   # value_state == valnet_A2 (byte-identical)

LIGHTNING_OP = 21
WEAPON_LIGHTNING = 1      # SuperWeaponType.LIGHTNING_STORM
TAUS = (0.05, 0.1, 0.2, 0.5, 1.0)

SCALAR_KEYS = (
    "seed", "row", "round", "player", "coins", "cd", "coins_opp", "n_cand",
    "chosen_idx", "root_value", "value_target", "n_hold", "n_light", "n_build",
    "n_upg", "n_down", "n_super", "has_light", "castable", "n_towers_us",
    "n_towers_opp", "s2_mean", "s2_max", "s2_min", "s2_hold", "s2_best_light",
    "s2_best_nonlight", "V", "hp_us", "hp_opp", "light_active", "n_effects_us",
)


def softmax_value(s2: np.ndarray, tau: float) -> float:
    s2 = np.asarray(s2, dtype=np.float64)
    z = s2 / float(tau)
    w = np.exp(z - z.max())
    w /= w.sum()
    return float((w * s2).sum())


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
    for tau in TAUS:
        rows[f"softmax_{tau}"] = []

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
            s2 = g.get("s2")
            if not cands or s2 is None or len(s2) != len(cands):
                continue
            s2 = np.asarray(s2, dtype=np.float64)
            kinds = [{int(t[0]) for t in (b or ())} for b in cands]
            is_light = np.array([LIGHTNING_OP in k for k in kinds], dtype=bool)
            is_hold = np.array([len(b or ()) == 0 for b in cands], dtype=bool)
            is_build = np.array([11 in k for k in kinds], dtype=bool)
            is_upg = np.array([12 in k for k in kinds], dtype=bool)
            is_down = np.array([13 in k for k in kinds], dtype=bool)
            is_super = np.array([bool(k & {21, 22, 23, 24}) for k in kinds], dtype=bool)

            has_light = bool(is_light.any())
            castable = bool(coins >= 90 and cd == 0)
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
            rows["n_hold"].append(int(is_hold.sum()))
            rows["n_light"].append(int(is_light.sum()))
            rows["n_build"].append(int(is_build.sum()))
            rows["n_upg"].append(int(is_upg.sum()))
            rows["n_down"].append(int(is_down.sum()))
            rows["n_super"].append(int(is_super.sum()))
            rows["has_light"].append(int(has_light))
            rows["castable"].append(int(castable))
            tw = e["towers"]
            rows["n_towers_us"].append(int(sum(1 for t in tw if int(t[1]) == pl)))
            rows["n_towers_opp"].append(int(sum(1 for t in tw if int(t[1]) == 1 - pl)))
            rows["s2_mean"].append(float(s2.mean()))
            rows["s2_max"].append(float(s2.max()))
            rows["s2_min"].append(float(s2.min()))
            rows["s2_hold"].append(float(s2[is_hold].max()) if is_hold.any() else np.nan)
            rows["s2_best_light"].append(float(s2[is_light].max()) if has_light else np.nan)
            rows["s2_best_nonlight"].append(float(s2[~is_light].max()) if (~is_light).any() else np.nan)
            rows["V"].append(float(V[i]))
            rows["hp_us"].append(int(e["hp_us"]))
            rows["hp_opp"].append(int(e["hp_opp"]))
            eff = e.get("effects") or []
            rows["light_active"].append(int(any(int(x[0]) == WEAPON_LIGHTNING and
                                               int(x[1]) == pl for x in eff)))
            rows["n_effects_us"].append(int(sum(1 for x in eff if int(x[1]) == pl)))
            for tau in TAUS:
                rows[f"softmax_{tau}"].append(softmax_value(s2, tau))

            if castable:
                light_rows.append({
                    "seed": seed, "row": i, "round": int(e["round"]), "player": pl,
                    "coins": coins, "cd": cd, "V": float(V[i]),
                    "n_cand": len(cands), "has_light": has_light,
                    "chosen_idx": int(g.get("chosen_idx", -1)),
                    "s2": [float(x) for x in s2],
                    "kinds": [sorted(k) for k in kinds],
                    "sizes": [len(b or ()) for b in cands],
                    "light_triples": [[list(map(int, t)) for t in (b or ()) if int(t[0]) == LIGHTNING_OP]
                                      for b in cands],
                    "hp_us": int(e["hp_us"]), "hp_opp": int(e["hp_opp"]),
                })

        if (gi + 1) % 32 == 0:
            print(f"  {gi+1}/{len(seeds)} games, decisions={len(rows['seed'])}, "
                  f"castable={int(np.sum(rows['castable']))}", flush=True)

    out = {k: np.asarray(v) for k, v in rows.items()}
    print(f"\ndecisions={len(out['seed'])} bad_align={n_bad_align}", flush=True)
    print(f"castable={int(out['castable'].sum())} has_light={int(out['has_light'].sum())}", flush=True)
    np.savez_compressed(OUT / "decisions.npz", **out)
    (OUT / "light_rows.json").write_text(json.dumps(light_rows, ensure_ascii=False))
    print(f"wrote {OUT/'decisions.npz'} and {OUT/'light_rows.json'} ({len(light_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
