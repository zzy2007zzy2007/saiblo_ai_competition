"""Run the PPO mirror match with one isolated native_game binary per process.

Set AZAI_NATIVE_GAME_DIR to the directory containing native_game.pyd.  The
top-level import also runs when multiprocessing re-imports this file as
__mp_main__, so spawned workers select the same engine before policy imports.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

folder_raw = os.environ.get("AZAI_NATIVE_GAME_DIR", "").strip()
if not folder_raw:
    raise SystemExit("AZAI_NATIVE_GAME_DIR must name a native_game.pyd directory")
folder = Path(folder_raw).resolve()
binary = folder / "native_game.pyd"
if not binary.is_file():
    raise SystemExit(f"missing native game binary: {binary}")
sys.path.insert(0, str(folder))
import native_game  # noqa: E402

if Path(native_game.__file__).resolve() != binary:
    raise RuntimeError(f"loaded unexpected native game: {native_game.__file__}")
print(f"[native-variant] pid={os.getpid()} loaded={binary}", flush=True)

from eval_ppo_v3_vs_ppo import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
