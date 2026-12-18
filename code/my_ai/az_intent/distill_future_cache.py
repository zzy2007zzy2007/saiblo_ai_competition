"""Lossless H16 features keyed by the source rollout file and decision index."""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "code", ROOT / "code/cpp_engine", ROOT / "Ant-Game"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from my_ai.az_intent.train_adaptive_position_distill import SPATIAL_CLASSES

LAYOUT = np.dtype([("future_board", "<f2", (16, 28, 19, 19)),
                   ("future_stats", "<f2", (16, 42)), ("future_valid", "?", (16,))])


def _indices(source):
    with np.load(source, allow_pickle=False) as raw:
        return np.flatnonzero(np.isin(raw["cls"], list(SPATIAL_CLASSES)))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(cache_dir, source):
    with np.load(cache_dir / source.name, allow_pickle=False) as data:
        if (data["format"].item() != "quiet16/1" or data["sha"].item() != _digest(source)
                or not np.array_equal(data["indices"], _indices(source))):
            raise ValueError(f"stale or incorrectly aligned cache for {source}")
        offsets, buf = data["offsets"], data["data"]
        if (len(offsets) != len(data["indices"]) + 1 or offsets[0] != 0
                or offsets[-1] != len(buf) or np.any(np.diff(offsets) <= 0)):
            raise ValueError(f"invalid offsets for {source}")
        view = memoryview(buf)
        return [view[start:end] for start, end in zip(offsets, offsets[1:])]


class FutureCache:
    """Use the same file order and spatial class filter as load_rows()."""

    def __init__(self, cache_dir, files):
        self.records = []
        for source in files:
            self.records.extend(_read(Path(cache_dir), Path(source)))

    def __len__(self):
        return len(self.records)

    def batch(self, indices, device):
        rows = np.empty(len(indices), dtype=LAYOUT)
        raw = memoryview(rows).cast("B")
        for j, index in enumerate(indices):
            raw[j * LAYOUT.itemsize:(j + 1) * LAYOUT.itemsize] = zlib.decompress(self.records[index])
        return {key: torch.from_numpy(rows[key]).to(device) for key in LAYOUT.names}


def _build(job):
    from my_ai.az_intent.ppo_position_future import future_inputs
    from my_ai.az_intent.replay_distill_roots import iter_roots

    path, dest = job
    target = dest / path.name
    if target.exists():
        return len(_read(dest, path)), target.stat().st_size, True
    indices = _indices(path)
    payload = bytearray()
    offsets = [0]
    record = np.empty(1, dtype=LAYOUT)
    for idx, state, player in iter_roots(path):
        if idx != indices[len(offsets) - 1]:
            raise ValueError(f"unexpected source row: {path} index={idx}")
        fields = future_inputs(state, player)
        for key in LAYOUT.names:
            record[key][0] = fields[key]
        if not fields["future_valid"].any():
            raise ValueError(f"terminal decision: {path} index={idx}")
        payload.extend(zlib.compress(record.tobytes(), 1))
        offsets.append(len(payload))
    if len(offsets) != len(indices) + 1:
        raise ValueError(f"incomplete replay: {path}, {len(offsets)-1}/{len(indices)}")
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as out:
        np.savez(out, format="quiet16/1", sha=_digest(path), indices=indices,
                 offsets=offsets, data=np.frombuffer(payload, dtype=np.uint8))
    os.replace(tmp, target)
    return len(indices), target.stat().st_size, False


def _init():
    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not 1 <= args.workers <= 12:
        ap.error("workers must be 1..12")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.data_dir.glob("iter*_game*_seed*.npz"))
    if not paths:
        ap.error("no source files")
    if args.limit:
        paths = paths[:args.limit]
    jobs = [(p, args.cache_dir) for p in paths]
    t0 = time.monotonic()
    n = size = reused = 0
    with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        for i, (count, length, existing) in enumerate(pool.imap_unordered(_build, jobs), 1):
            n += count
            size += length
            reused += existing
            if i == 1 or i % 16 == 0 or i == len(paths):
                print(f"games={i}/{len(paths)} reused={reused} rows={n} bytes={size} "
                      f"elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
