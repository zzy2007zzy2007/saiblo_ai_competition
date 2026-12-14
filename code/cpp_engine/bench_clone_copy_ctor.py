"""Build isolated old/new clone constructors and compare correctness and cost.

Run from the repository root with the pytorch-gpu Python environment. The
active native_game.pyd is never overwritten. Build outputs live in C:/Temp.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CE = ROOT / "code" / "cpp_engine"
BUILD = Path("C:/Temp/clone_ctor_trial_20261129")
SOURCES = ("game", "ant", "map", "building", "coin", "item", "operation",
           "aco", "comm_judger", "output")
DLLS = ("libgcc_s_seh-1.dll", "libstdc++-6.dll", "libwinpthread-1.dll")


def compile_variant(name: str, m1: bytes) -> Path:
    source = BUILD / name / "src"
    out = BUILD / name / "out"
    tmp = BUILD / name / "tmp"
    for folder in (source / "src", source / "include", out, tmp):
        folder.mkdir(parents=True, exist_ok=True)
    for part in SOURCES:
        shutil.copy2(CE / "src" / f"{part}.cpp", source / "src" / f"{part}.cpp")
    for header in (CE / "include").glob("*.h*"):
        shutil.copy2(header, source / "include" / header.name)
    (source / "m1_support.cpp").write_bytes(m1)
    shutil.copy2(CE / "binding.cpp", source / "binding.cpp")
    py_inc = sysconfig.get_paths()["include"]
    py_lib = Path(sysconfig.get_paths()["data"]) / "libs"
    pybind_inc = subprocess.check_output(
        ["D:/anaconda3/python.exe", "-c", "import pybind11; print(pybind11.get_include())"],
        text=True).strip()
    pyd = out / "native_game.pyd"
    cmd = ["C:/mingw64/bin/g++.exe", "-std=c++17", "-O2", "-fPIC", "-shared",
           f"-I{pybind_inc}", f"-I{py_inc}", f"-I{source / 'include'}",
           *(str(source / "src" / f"{part}.cpp") for part in SOURCES),
           str(source / "m1_support.cpp"), str(source / "binding.cpp"),
           f"-L{py_lib}", f"-lpython{sys.version_info.major}{sys.version_info.minor}",
           "-o", str(pyd)]
    env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    print(f"[build] {name}: compiling", flush=True)
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    if run.returncode:
        raise RuntimeError(f"g++ {name} failed:\n{run.stdout[-2000:]}\n{run.stderr[-6000:]}")
    for dll in DLLS:
        shutil.copy2(Path("C:/mingw64/bin") / dll, out / dll)
    print(f"[build] {name}: {pyd} ({pyd.stat().st_size} bytes)", flush=True)
    return out


def signature(g):
    return (g.round(), g.is_ended(), g.winner(), tuple(g.base_hp(p) for p in (0, 1)),
            tuple(g.coin(p) for p in (0, 1)), tuple(g.base_levels(p) for p in (0, 1)),
            tuple(g.weapon_cds(p) for p in (0, 1)), g.rng_state_now(),
            tuple(map(tuple, g.tower_details())), tuple(map(tuple, g.ant_details())),
            tuple(g.pheromone_flat()), tuple(map(tuple, g.active_effects())))


def timed(fn, n=400, keep=False):
    times = []
    for _ in range(5):
        gc.collect()
        start = time.perf_counter()
        if keep:
            copies = [fn() for _ in range(n)]
        else:
            for _ in range(n):
                fn()
        times.append((time.perf_counter() - start) * 1e6 / n)
        if keep:
            del copies
    return round(statistics.median(times), 3)


def bench_one(folder: Path):
    sys.path.insert(0, str(folder))
    import native_game  # type: ignore[import-not-found]  # noqa: PLC0415

    g = native_game.NativeGame()
    g.init_game(seed=732, movement_policy="enhanced", cold=True)
    # Fixed operations exercise tower pointer rewiring and active effects.
    operations = {
        0: ([(11, 5, 7)], [(11, 13, 10)]),
        20: ([(11, 6, 16)], []),
        60: ([(21, 13, 10)], [(21, 5, 7)]),
    }
    def verify_source_vs_copy(target_round):
        source = native_game.NativeGame()
        source.init_game(seed=732, movement_policy="enhanced", cold=True)
        for step in range(target_round + 1):
            if step in operations:
                for player, ops in enumerate(operations[step]):
                    source.apply_operation_list(player, ops)
            if step < target_round:
                source.advance_round()
        start_sig = signature(source)
        clone = source.clone()
        assert signature(clone) == start_sig
        alone = source.clone()
        alone.advance_round()
        assert signature(source) == start_sig, "mutating clone changed source"
        for step in range(20):
            if step == 2:
                for state in (source, clone):
                    state.apply_operation_list(0, [(31, 0, 0)])
            if step == 5:
                for state in (source, clone):
                    state.apply_operation_list(1, [(21, 5, 7)])
            source.advance_round()
            clone.advance_round()
            assert signature(clone) == signature(source), (
                f"source/copy evolution differs at round {target_round}+{step}")
        return hashlib.sha256(repr((start_sig, signature(source))).encode()).hexdigest()[:16]

    rows = []
    for r in range(191):
        if r in operations:
            for p, ops in enumerate(operations[r]):
                g.apply_operation_list(p, ops)
        if r in (40, 100, 190):
            original = signature(g)
            copy = g.clone()
            assert signature(copy) == original, f"clone differs at round {r}"
            pair = g.clone()
            for _ in range(20):
                copy.advance_round()
                pair.advance_round()
                assert signature(copy) == signature(pair), f"copy evolution differs at round {r}"
            assert signature(g) == original, f"clone changed source at round {r}"
            del copy, pair
            rows.append({"round": r, "towers": len(g.tower_snapshot()),
                         "ants": len(g.ant_snapshot()),
                         "trace_sha16": verify_source_vs_copy(r),
                         "clone_released_us": timed(g.clone),
                         "clone_retained_us": timed(g.clone, keep=True),
                         "clone_advance_us": timed(lambda: g.clone().advance_round(), n=160)})
        g.advance_round()
    print(json.dumps({"variant": folder.parent.name if folder.name == "out" else "active",
                      "rows": rows}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-ref", default="f5768a7")
    ap.add_argument("--bench-dir", type=Path)
    ap.add_argument("--reuse-build", action="store_true")
    args = ap.parse_args()
    if args.bench_dir:
        bench_one(args.bench_dir)
        return
    if args.reuse_build:
        folders = [CE, BUILD / "old" / "out", BUILD / "new" / "out"]
    else:
        baseline = subprocess.check_output(
            ["git", "show", f"{args.baseline_ref}:code/cpp_engine/m1_support.cpp"], cwd=ROOT)
        folders = [CE, compile_variant("old", baseline),
                   compile_variant("new", (CE / "m1_support.cpp").read_bytes())]
    for folder in folders:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                 "--bench-dir", str(folder)], cwd=ROOT,
                                capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise RuntimeError(f"{folder} failed:\n{result.stdout}\n{result.stderr}")
        print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
