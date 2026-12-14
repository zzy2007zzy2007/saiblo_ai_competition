"""Train the ordered tower proposal on frozen expert shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from my_ai.az_intent.expert_tower_groups import (  # noqa: E402
    BOARD_SIDE, CELLS, NUM_LABELS, OTHER, SEQUENCES, ExpertTowerGroups,
)

SEED = 34042
BATCH = 256
EPOCHS = 16
OPPONENTS = ("champion", "runnerup")


def load_data(dataset, smoke):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    seq_index = {seq: index for index, seq in enumerate(SEQUENCES)}
    tables = {}
    for split in ("train", "validation", "locked_test"):
        chunks = []
        for opp_id, opponent in enumerate(OPPONENTS):
            cohort = [row for row in manifest["games"] if row["split"] == split and row["opponent"] == opponent]
            for row in cohort[:1] if smoke else cohort:
                with np.load(dataset / row["shard"]) as arrays:
                    step = arrays["channels"].astype(np.int64)
                    xy = arrays["xy"].astype(np.int64)
                    target = np.where(step >= 0, xy[..., 0] * BOARD_SIDE + xy[..., 1], CELLS)
                    lengths = np.diff(arrays["op_offsets"])
                    sequence = np.array([seq_index[tuple(ch[ch >= 0])] if ch[0] >= 0 or n == 0 else OTHER
                                         for ch, n in zip(step, lengths)], dtype=np.int64)
                    chunks.append(dict(board=arrays["board"], stats=arrays["stats"], legal=arrays["legal_mask"],
                                       step=step, target=target, sequence=sequence, length=lengths,
                                       opponent=np.full(len(step), opp_id)))
        tables[split] = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    return tables


def batch_outputs(model, table, indices, device):
    data = {key: torch.as_tensor(table[key][indices], device=device) for key in
            ("board", "stats", "legal", "step", "target", "sequence")}
    stats = data["stats"].float()
    features, logits = model.encode(data["board"].float(), stats, data["legal"][:, 0].bool())
    position = []
    for step in range(3):
        rows = torch.where(data["step"][:, step] >= 0)[0]
        if rows.numel() == 0:
            continue
        prefix = data["target"][rows, :2].clone()
        prefix[:, step:] = CELLS
        channels = data["step"][rows, step]
        scores = model.position_logits(features[rows], stats[rows], data["sequence"][rows], prefix, step)
        scores = scores[torch.arange(rows.numel(), device=device), channels].flatten(1)
        valid = data["legal"][rows, step, channels].flatten(1).bool()
        scores = scores.masked_fill(~valid, -torch.inf)
        position.append((rows, step, scores, data["target"][rows, step]))
    return data["sequence"], logits, position


def metrics(table, orders, position_hits):
    report = {}
    lengths = np.array([len(seq) for seq in SEQUENCES] + [0])
    predicted_group = lengths[orders[:, 0]] > 1
    actual_group = lengths[table["sequence"]] > 1
    exact = orders[:, 0] == table["sequence"]
    top4 = (orders == table["sequence"][:, None]).any(axis=1)
    step_present = table["step"] >= 0
    complete_positions = (position_hits | ~step_present).all(axis=1)
    for idx, opponent in enumerate(OPPONENTS):
        keep = table["opponent"] == idx
        group = keep & actual_group
        tp = int((group & predicted_group).sum())
        predicted = int((keep & predicted_group).sum())
        n = int(group.sum())
        def fraction(num, den):
            return float(num / den) if den else 0.0
        report[opponent] = dict(
            rows=int(keep.sum()), groups=n, predicted_groups=predicted,
            group_precision=fraction(tp, predicted), group_recall=fraction(tp, n),
            group_f1=fraction(2 * tp, predicted + n),
            group_order_top1=fraction((group & exact).sum(), n), group_order_top4=fraction((group & top4).sum(), n),
            teacher_prefix_position_top1=[fraction((group & position_hits[:, i]).sum(),
                                                   (group & step_present[:, i]).sum()) for i in range(3)],
            teacher_prefix_full_group_top1=fraction((group & exact & complete_positions).sum(), n),
            hold_false_trigger=fraction((keep & (table["length"] == 0) & predicted_group).sum(),
                                        (keep & (table["length"] == 0)).sum()),
            single_false_trigger=fraction((keep & (table["length"] == 1) & predicted_group).sum(),
                                          (keep & (table["length"] == 1)).sum()),
        )
    return report


@torch.no_grad()
def evaluate(model, table, device, prior=None):
    model.eval()
    orders = []
    hits = np.zeros_like(table["step"], dtype=bool)
    for i in range(0, len(hits), BATCH):
        _, logits, position = batch_outputs(model, table, slice(i, i + BATCH), device)
        if prior is not None:
            opp = torch.as_tensor(table["opponent"][i:i + len(logits)], device=device)
            logits = prior[opp].masked_fill(~torch.isfinite(logits), -torch.inf)
        orders.append(logits.argsort(dim=1, descending=True, stable=True)[:, :4].cpu().numpy())
        for rows, step, score, target in position:
            hits[i + rows.cpu().numpy(), step] = (score.argmax(dim=1) == target).cpu().numpy()
    report = metrics(table, np.concatenate(orders), hits)
    if prior is not None:
        for metrics_row in report.values():
            del metrics_row["teacher_prefix_position_top1"]
            del metrics_row["teacher_prefix_full_group_top1"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tables = load_data(args.dataset, args.smoke)
    train = tables["train"]
    labels = train["sequence"]
    weights = 1.0 / np.sqrt(np.bincount(labels, minlength=NUM_LABELS)[labels])
    weights = np.clip(weights / weights.mean(), 0.25, 4.0)
    model = ExpertTowerGroups().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    checkpoint = args.out_dir / "proposal.pt"
    print(f"[start] rows={[(name, len(table['sequence'])) for name, table in tables.items()]} "
          f"params={sum(p.numel() for p in model.parameters())} device={device}", flush=True)
    curve = []
    best = -1.0
    best_epoch = None
    for epoch in range(1, (1 if args.smoke else EPOCHS) + 1):
        model.train()
        permutation = rng.permutation(len(labels))
        losses = []
        for start in range(0, len(labels), BATCH):
            batch = permutation[start:start + BATCH]
            sequence, logits, positions = batch_outputs(model, train, batch, device)
            weight = torch.as_tensor(weights[batch], device=device, dtype=torch.float32)
            order_loss = (F.cross_entropy(logits, sequence, reduction="none") * weight).mean()
            position_loss = sum(F.cross_entropy(score, target, reduction="sum") for _, _, score, target in positions)
            loss = order_loss + position_loss / max(1, sum(len(target) for _, _, _, target in positions))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Non-finite training loss; verify target masks")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model, tables["validation"], device)
        score = float(np.mean([row["group_f1"] for row in validation.values()]))
        curve.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=validation))
        print(f"[epoch {epoch}] loss={np.mean(losses):.4f} val_group_f1={score:.4f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, seed=SEED), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    prior = torch.tensor(np.stack([np.bincount(labels[train["opponent"] == i], minlength=NUM_LABELS)
                                   for i in range(len(OPPONENTS))]), device=device).float()
    data = {"best_epoch": best_epoch, "curve": curve,
            "locked_test": evaluate(model, tables["locked_test"], device),
            "locked_frequency": evaluate(model, tables["locked_test"], device, prior=prior)}
    (args.out_dir / "metrics.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[locked] epoch={best_epoch} {data['locked_test']}", flush=True)


if __name__ == "__main__":
    main()
