"""Train an offline, legal-masked macro proposal from expert replays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import audit_expert_state_class_coverage as audit
import c032_lightning_timing as cohort


ROOT = cohort.ROOT
OUTPUT = ROOT / "training_history/expert_macro_proposal_20261210"
CHECKPOINT = ROOT / "training_history/ppo_v3_e3_long/iter0150.pt"
AUDIT = ROOT / "training_history/expert_state_class_coverage_20261210/raw.jsonl"
SEED = 34041
BATCH = 256
EPOCHS = 20
HOLD = 23
MACRO = tuple(range(24))
OPPONENTS = ("champion", "runnerup")
SPLITS = ("train", "validation", "locked_test")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def collect(output, smoke):
    from my_ai.az_intent.ppo_v3_collect import default_feat
    from my_ai.az_intent.ppo_v3_pos import available_classes

    split_file = json.loads(audit.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    seed_map = {int(k): v for k, v in split_file["seed_split"]["seed_to_split"].items()}
    audit_rows = {}
    with AUDIT.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["actor_role"] == "expert":
                audit_rows[row["source_group"], row["game"], row["round"]] = row
    groups = set()
    shards = []
    feature = default_feat()
    for game in cohort._games():
        opponent, seed, player = game["opponent"], game["seed"], 1 - game["player"]
        split = seed_map[seed]
        if smoke and (opponent, split) in groups:
            continue
        actions = game["actions"]
        wanted = {rnd for rnd in range(game["rounds"]) if len(actions[rnd, player]) <= 1}
        rows = {key: [] for key in ("board", "stats", "mask", "label", "seed", "opponent")}
        for rnd, side, state in cohort.c027.replay_decisions(game["path"], seed, wanted):
            if side != player:
                continue
            logged = audit_rows[game["source_group"], game["game"], rnd]
            if (logged["player"] != player or logged["action"] != actions[rnd, player]
                    or logged["split"] != split or not logged["translation_complete"]
                    or len(logged["semantic_families"]) != 1):
                raise RuntimeError(f"Audit mismatch {game['source_path']} r{rnd}")
            label = logged["semantic_families"][0]
            legal = {int(c) for _, c in available_classes(state, player, macro=MACRO)}
            if legal != set(logged["legal_classes"]) or label not in legal or HOLD not in legal:
                raise RuntimeError(f"Legality mismatch {game['source_path']} r{rnd}")
            obs = feature.encode_observation(state, player, np.zeros(96))
            rows["board"].append(np.asarray(obs["board"], dtype=np.float16))
            rows["stats"].append(np.asarray(obs["stats"], dtype=np.float32))
            rows["mask"].append([action in legal for action in MACRO])
            rows["label"].append(label)
            rows["seed"].append(seed)
            rows["opponent"].append(OPPONENTS.index(opponent))
        if len(rows["label"]) != len(wanted):
            raise RuntimeError(f"Incomplete replay {game['source_path']}")
        arrays = {key: np.asarray(values) for key, values in rows.items()}
        n = len(wanted)
        if arrays["board"].shape != (n, 28, 19, 19) or arrays["stats"].shape != (n, 42):
            raise RuntimeError(f"Feature shape mismatch {game['source_path']}")
        name = f"{game['source_group']}-{game['token']}.npz"
        np.savez_compressed(output / name, **arrays)
        shards.append({"split": split, "seed": seed, "opponent": opponent, "rows": n,
                       "source": game["source_path"], "sha256": hashlib.sha256(game["path"].read_bytes()).hexdigest(),
                       "file": name})
        groups.add((opponent, split))
        print(f"[shard {len(shards)}] {name} {split} rows={n}", flush=True)
    if len(shards) != (6 if smoke else 64):
        raise RuntimeError(f"Wrong replay cohort size: {len(shards)}")
    write_json(output / "manifest.json", {"shards": shards, "seed_to_split": seed_map})


def load_data(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    data = {}
    for split in SPLITS:
        parts = []
        for shard in manifest["shards"]:
            if shard["split"] == split:
                with np.load(output / shard["file"], allow_pickle=False) as array_file:
                    parts.append(dict(array_file))
        data[split] = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if any(set(data[a]["seed"]) & set(data[b]["seed"])
           for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]):
        raise RuntimeError("Seed leakage in macro proposal data")
    return data


def cohort_metrics(data, order):
    labels = data["label"]
    hits = (order[:, :3] == labels[:, None]).cumsum(axis=1) > 0
    metrics = {}
    for i, opponent in enumerate(OPPONENTS):
        by_opponent = data["opponent"] == i
        subsets = {"single": by_opponent & (labels != HOLD), "all": by_opponent}
        subsets.update({str(c): by_opponent & (labels == c) for c in (0, 16, 17, HOLD)})
        for name, keep in subsets.items():
            active = hits[keep]
            group_seeds = data["seed"][keep]
            if not len(active):
                continue
            seeds = np.unique(group_seeds)
            metrics[f"{opponent}/{name}"] = {
                "n": int(keep.sum()), "topk": active.mean(axis=0).tolist(),
                "by_seed": {int(s): {"n": int((group_seeds == s).sum()),
                                      "hits": active[group_seeds == s].sum(axis=0).tolist()} for s in seeds},
            }
    return metrics


def aggregate_single_top2(metrics):
    return float(np.mean([metrics[f"{opponent}/single"]["topk"][1] for opponent in OPPONENTS]))


def train(output, device, smoke):
    import torch

    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_train import load_ckpt, save_ckpt

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device(device)
    data = load_data(output)
    train_data = data["train"]
    labels = train_data["label"]
    weights = np.zeros(len(labels), dtype=np.float32)
    counts = []
    for i in range(len(OPPONENTS)):
        keep = train_data["opponent"] == i
        count = np.bincount(labels[keep], minlength=len(MACRO))
        counts.append(count)
        inverses = 1 / np.sqrt(count[labels[keep]])
        inverses = np.clip(inverses / inverses.mean(), 0.25, 4.0)
        weights[keep] = inverses / inverses.sum() * len(labels) / len(OPPONENTS)
    model, _ = load_ckpt(CHECKPOINT, device=str(device))
    if tuple(model.macro_classes) != MACRO:
        raise RuntimeError(f"Unexpected actor macro order {model.macro_classes}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    def forward(table, indices):
        obs = {key: torch.as_tensor(table[key][indices], device=device, dtype=torch.float32)
               for key in ("board", "stats")}
        mask = torch.as_tensor(table["mask"][indices], device=device, dtype=torch.bool)
        return masked_log_softmax(model(obs), mask)

    @torch.no_grad()
    def evaluate(table):
        model.eval()
        order = []
        for start in range(0, len(table["label"]), BATCH):
            logp = forward(table, slice(start, start + BATCH))
            order.append(logp.argsort(dim=1, descending=True, stable=True).cpu().numpy())
        return cohort_metrics(table, np.concatenate(order))

    baseline = {"validation": evaluate(data["validation"])}
    best_score = -1.0
    best_epoch = 0
    best_path = output / "expert_macro_proposal.pt"
    curve = []
    for epoch in range(1, (1 if smoke else EPOCHS) + 1):
        model.train()
        indices = rng.permutation(len(labels))
        losses = []
        for start in range(0, len(labels), BATCH):
            selected = indices[start:start + BATCH]
            logp = forward(train_data, selected)
            y = torch.as_tensor(labels[selected], device=device)
            weight = torch.as_tensor(weights[selected], device=device)
            loss = -(logp.gather(1, y[:, None]).squeeze(1) * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(data["validation"])
        score = aggregate_single_top2(validation)
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": validation})
        print(f"[epoch {epoch}] loss={np.mean(losses):.4f} val_top2={score:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_ckpt(best_path, model, meta={"iter": epoch, "train_scope": "full",
                                             "log": {"kind": "expert_macro_proposal", "seed": SEED,
                                                     "val_single_top2": score}})
    model, _ = load_ckpt(best_path, device=str(device))
    best = {split: evaluate(data[split]) for split in ("validation", "locked_test")}
    model, _ = load_ckpt(CHECKPOINT, device=str(device))
    baseline["locked_test"] = evaluate(data["locked_test"])
    frequency = {}
    for split in ("validation", "locked_test"):
        table = data[split]
        priors = np.asarray(counts, dtype=np.float32)[table["opponent"]]
        order = np.argsort(-np.where(table["mask"], priors, -np.inf), axis=1, kind="stable")
        frequency[split] = cohort_metrics(table, order)
    deltas = {opp: best["locked_test"][f"{opp}/single"]["topk"][1]
              - baseline["locked_test"][f"{opp}/single"]["topk"][1] for opp in OPPONENTS}
    gate = bool(not smoke and np.mean(list(deltas.values())) >= 0.05 and min(deltas.values()) >= -0.03)
    write_json(output / "metrics.json", {"smoke": smoke, "device": str(device), "selected_epoch": best_epoch,
                                        "curve": curve, "best": best, "frozen_e3": baseline, "frequency": frequency,
                                        "per_opponent_single_top2_delta": deltas, "coverage_gate": gate})
    print(f"[result] epoch={best_epoch} locked_single_top2_delta={deltas} gate={gate}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--phase", choices=("collect", "fit", "all"), default="all")
    args = parser.parse_args()
    if args.phase != "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        collect(args.output, args.smoke)
    if args.phase != "collect":
        train(args.output, args.device, args.smoke)


if __name__ == "__main__":
    main()
