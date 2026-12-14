#!/usr/bin/env bash
# M1: build the thin pybind11 binding (native_game.pyd) from the cpp_engine copy.
# Builds for the TRAINING env python (pytorch-gpu, 3.11) - MinGW-built
# extensions are ABI-OK with MSVC Python 3.11, but NOT 3.13 (base env).
# pybind11 headers come from the base env (header-only, version-independent).
#
# ── Optimization flags (2026-12-13) ──────────────────────────────────────────
# Default is the OPTIMIZED build:  -O3 + -flto + -ffp-contract=off.
#   -ffp-contract=off is MANDATORY: gcc defaults to -ffp-contract=fast, which
#   fuses a*b+c into fma whenever the target has FMA, changing float results
#   (game.cpp's enhanced movement scores are doubles that feed softmax sampling).
# NEVER use -march=native / -ffast-math / -Ofast here: they reassociate FP math
# or bind the binary to one CPU, and both break bit-level equivalence with the
# official engine (docs/engine_optimization_study_20261212.md §5).
#
# Verified: -O3 -flto -ffp-contract=off is bit-identical to the -O2 build over
# 20 seeds x 4911 rounds (per-round SHA-256 of rng_state / hp / coins / levels /
# weapon cds / every tower+ant field / pheromone raw bits / winner) and is
# ~1.18x faster on top of the record_output skip.
#
# Overridable knobs:
#   ANTWAR_OPT="-O3"        optimization level (set "-O2" to reproduce the old build)
#   ANTWAR_FPFLAGS="-flto -ffp-contract=off"   extra flags ("" to disable)
#   ANTWAR_PYD_OUT=<path>   output .pyd path (default: $CE/native_game.pyd)
#   ANTWAR_NO_LOG=1         drop -flto (LTO emits a harmless serial-compile warning)
set -e

REPO="D:/2026智能体大赛_新2_distill"
CE="$REPO/code/cpp_engine"
PYTHON="D:/anaconda3/envs/pytorch-gpu/python.exe"
PBI_PYTHON="D:/anaconda3/python.exe"
GXX="/c/mingw64/bin/g++.exe"

OPT="${ANTWAR_OPT:--O3}"
FPFLAGS="${ANTWAR_FPFLAGS--flto -ffp-contract=off}"
OUT="${ANTWAR_PYD_OUT:-$CE/native_game.pyd}"

PY_INC="$("$PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['include'])")"
PY_LIBDIR="$("$PYTHON" -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['data'], 'libs'))")"
PBI_INC="$("$PBI_PYTHON" -c "import pybind11; print(pybind11.get_include())")"
PY_VER="$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')")"
echo "python: $("$PYTHON" -c "import sys; print(sys.version.split()[0])") include=$PY_INC"
echo "python libdir: $PY_LIBDIR"
echo "pybind11 include: $PBI_INC"
echo "flags: $OPT $FPFLAGS"
echo "out: $OUT"

# comm_judger.cpp + output.cpp are compiled too (not just the engine core):
# the core logic (generate_ants etc.) calls Output recording methods, so the
# symbols must resolve.  They are never CALLED through the binding (we use
# init_game, not the judger flow) - they just sit in the module unused.
# NOTE: the embedded path skips the recorder entirely (record_output=false in
# m1_support.cpp), so those Output calls now compile to a single branch.
# shellcheck disable=SC2086
"$GXX" -std=c++17 $OPT $FPFLAGS -fPIC -shared \
    -I"$PBI_INC" -I"$PY_INC" \
    -I"$CE/include" \
    "$CE/src/game.cpp" "$CE/src/ant.cpp" "$CE/src/map.cpp" \
    "$CE/src/building.cpp" "$CE/src/coin.cpp" "$CE/src/item.cpp" \
    "$CE/src/operation.cpp" "$CE/src/aco.cpp" \
    "$CE/src/comm_judger.cpp" "$CE/src/output.cpp" \
    "$CE/m1_support.cpp" "$CE/binding.cpp" \
    -L"$PY_LIBDIR" -lpython$PY_VER \
    -o "$OUT"

# Copy the MinGW runtime DLLs next to the pyd so the Windows DLL loader finds
# them without relying on PATH (C:/mingw64/bin).
OUT_DIR="$(dirname "$OUT")"
for dll in libgcc_s_seh-1.dll libstdc++-6.dll libwinpthread-1.dll; do
    cp -f "/c/mingw64/bin/$dll" "$OUT_DIR/$dll" 2>/dev/null || true
done

echo "built: $OUT"
sha256sum "$OUT" 2>/dev/null || true
