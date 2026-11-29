"""Probe coverage of `collect_v2_s1` cand.jsonl: lightning candidate availability.

Q: in decisions where lightning *could* be cast (coins>=90 and LIGHTNING_STORM cd==0),
is a lightning candidate present in the stage-2 candidate list?  If not, the stored
s2 scores cannot answer "is lightning's rollout score high" and we must recompute.

Alignment: `.npz` row i <-> `.ents.jsonl` line i <-> `.cand.jsonl` line i (written
from the same `samples` list in az_selfplay.collect_game).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLL = ROOT / "training_history" / "collect_v2_s1"

LIGHTNING_OP = 21
WEAPON_LIGHTNING = 1  # SuperWeaponType.LIGHTNING_STORM


def main() -> None:
    seeds = sorted(int(p.stem.split("seed")[1]) for p in COLL.glob("az_selfplay_seed*.npz"))
    print(f"games={len(seeds)} seeds={seeds[0]}..{seeds[-1]}")

    n_dec = 0
    n_mismatch = 0
    coins_hist = {}
    n_castable = 0
    n_castable_with_light_cand = 0
    n_with_light_cand = 0
    n_cand_dist = {}
    op_hist = {}
    light_examples = []
    cast_examples = []
    for seed in seeds:
        npz = np.load(COLL / f"az_selfplay_seed{seed:05d}.npz")
        cpath = COLL / f"az_selfplay_seed{seed:05d}.cand.jsonl"
        epath = COLL / f"az_selfplay_seed{seed:05d}.ents.jsonl"
        grecs = [json.loads(x) for x in cpath.read_text(encoding="utf-8").splitlines()]
        erecs = [json.loads(x) for x in epath.read_text(encoding="utf-8").splitlines()]
        assert len(grecs) == len(erecs) == len(npz["board"]), (
            seed, len(grecs), len(erecs), len(npz["board"]))
        for i, (g, e) in enumerate(zip(grecs, erecs)):
            n_dec += 1
            if int(g.get("n_cand", -1)) != int(npz["n_cand"][i]):
                n_mismatch += 1
            if int(g.get("player", -2)) != int(e["player"]):
                n_mismatch += 1
            if int(g.get("round", -2)) != int(e["round"]):
                n_mismatch += 1
            coins = int(e["coins"][int(e["player"])])
            pl = int(e["player"])
            cd = int(e["weapon_cd"][pl][WEAPON_LIGHTNING])
            coins_hist[coins // 30 * 30] = coins_hist.get(coins // 30 * 30, 0) + 1
            cands = g.get("cand") or []
            n_cand_dist[len(cands)] = n_cand_dist.get(len(cands), 0) + 1
            has_light = any(any(int(t[0]) == LIGHTNING_OP for t in (b or ())) for b in cands)
            for b in cands:
                for t in (b or ()):
                    op_hist[int(t[0])] = op_hist.get(int(t[0]), 0) + 1
            if has_light:
                n_with_light_cand += 1
                if len(light_examples) < 5:
                    light_examples.append((seed, i, g.get("round"), pl, coins, cd,
                                           g.get("cand"), g.get("s2")))
            castable = (coins >= 90 and cd == 0)
            if castable:
                n_castable += 1
                if has_light:
                    n_castable_with_light_cand += 1
                if len(cast_examples) < 8:
                    cast_examples.append({
                        "seed": seed, "row": i, "round": g.get("round"), "player": pl,
                        "coins": coins, "cd": cd, "n_cand": len(cands),
                        "has_light": has_light,
                        "s2": [round(float(x), 5) for x in (g.get("s2") or [])],
                        "cand_sizes": [len(b or ()) for b in cands],
                        "chosen_idx": g.get("chosen_idx"),
                        "root_value": g.get("root_value"),
                    })

    print(f"decisions={n_dec} alignment_mismatch={n_mismatch}")
    print(f"n_cand<=0 (skipped/no search)={(n_cand_dist.get(0,0) + n_cand_dist.get(-1,0))}")
    print("n_cand dist:", dict(sorted(n_cand_dist.items())))
    print("cand op histogram (op -> count):", dict(sorted(op_hist.items())))
    print(f"decisions with a lightning candidate: {n_with_light_cand} "
          f"({100.0*n_with_light_cand/max(n_dec,1):.2f}%)")
    print(f"castable decisions (coins>=90 & cd==0): {n_castable} "
          f"({100.0*n_castable/max(n_dec,1):.2f}%)")
    print(f"  ... of which have a lightning candidate: {n_castable_with_light_cand}")
    print("coins histogram (bin=30):", dict(sorted(coins_hist.items())))
    print("\nlightning-candidate examples:")
    for ex in light_examples:
        print(json.dumps(ex, ensure_ascii=False)[:900])
    print("\ncastable examples:")
    for ex in cast_examples:
        print(json.dumps(ex, ensure_ascii=False)[:600])


if __name__ == "__main__":
    sys.exit(main())
