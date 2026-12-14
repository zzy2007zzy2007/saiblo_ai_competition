"""Plot Q-distillation sample-size curves from logged epoch validation reports."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_NAMES = ("小样本", "中样本", "大样本")
COLORS = ("#2878B5", "#E6862A", "#2A9D70")
MARKERS = ("o", "s", "D")
DATA_RE = re.compile(r"^\[data\].*?train_games=(\d+).*?train=(\d+).*?val=(\d+)")
EPOCH_RE = re.compile(r"^\[q\] epoch=(\d+)(?:\s+train_loss=([0-9.eE+-]+))?\s+val=(\{.*\})$")


def parse_log(path: Path, run_name: str) -> dict:
    games = train_samples = val_samples = None
    epochs = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        data_match = DATA_RE.match(line)
        if data_match:
            games, train_samples, val_samples = map(int, data_match.groups())
            continue
        match = EPOCH_RE.match(line)
        if not match:
            continue
        epoch = int(match.group(1))
        try:
            val = json.loads(match.group(3))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: cannot parse validation JSON: {exc}") from exc
        if epoch in epochs:
            raise ValueError(f"{path}:{line_no}: duplicate [q] epoch={epoch}")
        for group, key in (("17", "q_recall@24_pct"), ("build", "q_recall@8_pct")):
            if group not in val or key not in val[group]:
                raise ValueError(f"{path}:{line_no}: missing {group}.{key}")
        if "balanced_ce" not in val:
            raise ValueError(f"{path}:{line_no}: missing balanced_ce for checkpoint selection")
        epochs[epoch] = {"train_loss": (float(match.group(2)) if match.group(2) else None),
                         "balanced_ce": float(val["balanced_ce"]),
                         "lightning_q24": float(val["17"]["q_recall@24_pct"]),
                         "build_q8": float(val["build"]["q_recall@8_pct"])}
    if games is None or train_samples is None or val_samples is None:
        raise ValueError(f"{path}: missing [data] train_games/train/val summary")
    expected = set(range(1, 13))
    missing = sorted(expected - epochs.keys())
    if missing:
        raise ValueError(f"{path}: missing q validation epochs 1–12: {missing}")
    selected_epoch = min(expected, key=lambda ep: (epochs[ep]["balanced_ce"], ep))
    return {"name": run_name, "path": str(path), "games": games,
            "train_samples": train_samples, "val_samples": val_samples,
            "epochs": epochs, "selected_epoch": selected_epoch,
            "selected": epochs[selected_epoch]}


def _annotate_points(ax, xs, ys, color: str, run_index: int, *, sample_curve: bool = False):
    for i, (x, y) in enumerate(zip(xs, ys)):
        if sample_curve:
            label = f"{y:.1f}% · E{int(x)}"
            offset = (0, 10 + run_index * 10)
        else:
            label = f"{y:.1f}"
            # Alternating offsets keep labels readable when the nested runs are close.
            offset = (0, 8 + ((i + run_index) % 2) * 9)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, color=color,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.78})


def make_figure(runs: list[dict], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig.suptitle("Q 蒸馏样本量曲线：验证 Recall 与按 balanced CE 选模",
                 fontsize=16, fontweight="bold")
    epoch_ids = list(range(1, 13))
    panel_defs = (
        (axes[0, 0], "lightning_q24", "闪电验证 Q Recall@24", "训练轮数", "Recall@24 (%)", False),
        (axes[1, 0], "build_q8", "建塔验证 Q Recall@8", "训练轮数", "Recall@8 (%)", False),
        (axes[0, 1], "lightning_q24", "闪电：最低 balanced CE checkpoint", "训练样本数", "Recall@24 (%)", True),
        (axes[1, 1], "build_q8", "建塔：最低 balanced CE checkpoint", "训练样本数", "Recall@8 (%)", True),
    )
    for ax, metric, title, xlabel, ylabel, selected_curve in panel_defs:
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#DCE3EA", linewidth=0.8, alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if selected_curve:
            points = sorted(((run["train_samples"], run["selected"][metric], i, run)
                             for i, run in enumerate(runs)), key=lambda item: item[0])
            xs = [item[0] for item in points]
            ys = [item[1] for item in points]
            ax.plot(xs, ys, color="#667788", linewidth=1.8, alpha=0.8, zorder=1)
            for x, y, run_index, run in points:
                color = COLORS[run_index]
                ax.scatter([x], [y], color=color, marker=MARKERS[run_index], s=58,
                           edgecolor="white", linewidth=0.8, zorder=3,
                           label=f"{run['name']} · {run['train_samples']:,} 条")
                ax.annotate(f"{y:.1f}% · E{run['selected_epoch']}", (x, y),
                            xytext=(0, 10 + run_index * 10), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=color,
                            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.82})
            if len(set(xs)) == 1:
                ax.set_xlim(xs[0] * 0.94, xs[0] * 1.06)
            else:
                ax.set_xlim(min(xs) * 0.9, max(xs) * 1.1)
            ax.legend(loc="best", fontsize=8, frameon=False)
        else:
            for i, run in enumerate(runs):
                color = COLORS[i]
                ys = [run["epochs"][ep][metric] for ep in epoch_ids]
                ax.plot(epoch_ids, ys, color=color, linewidth=2, marker=MARKERS[i],
                        markersize=4, label=(f"{run['name']} · {run['train_samples']:,} 条"))
                _annotate_points(ax, epoch_ids, ys, color, i)
                best_epoch = run["selected_epoch"]
                best_y = run["epochs"][best_epoch][metric]
                ax.scatter([best_epoch], [best_y], s=88, facecolors="none",
                           edgecolors=color, linewidth=1.6, zorder=4)
            ax.set_xticks(epoch_ids)
            ax.set_xlim(0.5, 12.5)
            ax.legend(loc="best", fontsize=8, frameon=False)
    fig.text(0.5, -0.015, "选模：在 epoch 1–12 中取验证 balanced CE 最低的一轮；点旁标注该轮数值与 epoch。",
             ha="center", fontsize=9, color="#526170")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs=3, required=True,
                        metavar=("SMALL.log", "MEDIUM.log", "LARGE.log"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = RUN_NAMES
    runs = [parse_log(path, label) for path, label in zip(args.logs, labels)]
    make_figure(runs, args.out)
    for run in runs:
        print(f"[{run['name']}] games={run['games']} train={run['train_samples']} "
              f"best_epoch={run['selected_epoch']} balanced_ce="
              f"{run['selected']['balanced_ce']:.5f}", flush=True)
    print(f"[saved] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
