"""Run a target script with `native_game` preloaded from a SPECIFIC build dir.

Needed because most scripts in this repo insert `code/cpp_engine` into
`sys.path[0]` themselves, so PYTHONPATH cannot override which `.pyd` wins.
Pre-importing `native_game` here puts it in `sys.modules` before the target
script runs, so the target's `import native_game` returns THIS build
(`GameStateFacade.initial()` imports it lazily, so ordering works).

Usage:
  python code/cpp_engine/prof/run_with_pyd.py --pyd-dir _tmp/pyd_new \
      --script code/test_match/_tmp_bench_s1hp_topk.py -- --seed0 8300000 --json out.json

Prints the resolved `native_game.__file__` so the log proves which build ran.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pyd-dir", required=True)
ap.add_argument("--script", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
args = ap.parse_args()

pyd_dir = Path(args.pyd_dir).resolve()
if not (pyd_dir / "native_game.pyd").exists():
    raise SystemExit(f"no native_game.pyd in {pyd_dir}")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(pyd_dir))
    try:
        os.add_dll_directory(r"C:/mingw64/bin")
    except OSError:
        pass
sys.path.insert(0, str(pyd_dir))

import native_game  # noqa: E402

got = Path(native_game.__file__).resolve().parent
if got != pyd_dir:
    raise SystemExit(f"native_game came from {got}, expected {pyd_dir}")
print(f"[run_with_pyd] native_game = {native_game.__file__}", flush=True)

script = Path(args.script).resolve()
rest = [x for x in args.rest if x != "--"]
sys.argv = [str(script)] + rest
runpy.run_path(str(script), run_name="__main__")
