#!/usr/bin/env bash
# =============================================================================
# setup.sh - the one build entry point of dxinfer: the library, the demos, the examples
# and apps (examples/*, apps/*; the OpenCV ones when OpenCV is installed) and the host unit tests.
#
#   1/6 toolchain   cmake, c++, make
#   2/6 dx_rt       >= 3.5 (dxrt_cxx_api.h)
#   3/6 build       -> build/   (needs no network and no NPU)
#   4/6 host tests  ctest (no NPU needed)
#   5/6 sanity      dx-runtime sanity check, only when dxinfer sits inside dx-all-suite
#   6/6 assets      only with --assets: runs every get_assets.sh in examples/ and apps/ (models, media)
#
# Options
#   --clean    delete build/ first (only if it is a CMake build folder), then build everything again
#   --assets   also download the models and media of examples/* and apps/* (their get_assets.sh)
#   --videos   with --assets: also the sample videos (~1.2 GB, multi_net_stream)
#   -h, --help
# Environment
#   DXRT_PREFIX  dx_rt install prefix (default /usr/local)
#   SDK_URL      download server for --assets (default https://sdk.deepx.ai)
#
# Each example then runs with its own run.sh, which never builds or downloads.
# A failed sanity check does not stop the build or the downloads; setup.sh reports it at
# the end and exits 1.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
BUILD_DIR="$SCRIPT_DIR/build"
DXRT_PREFIX="${DXRT_PREFIX:-/usr/local}"

CLEAN=0
ASSETS=0
VIDEOS=0
for a in "$@"; do
    case "$a" in
        --clean) CLEAN=1 ;;
        --assets) ASSETS=1 ;;
        --videos) VIDEOS=1 ;;
        -h|--help) sed -n '/^# setup.sh/,/^# ====/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[setup] unknown option '$a' (see --help)" >&2; exit 2 ;;
    esac
done
if [ "$VIDEOS" -eq 1 ] && [ "$ASSETS" -eq 0 ]; then
    echo "[setup] --videos only applies together with --assets (see --help)" >&2
    exit 2
fi

echo "[setup] 1/6 toolchain"
for tool in cmake c++ make; do
    command -v "$tool" >/dev/null 2>&1 || { echo "[setup] missing '$tool' -> sudo apt install build-essential cmake"; exit 1; }
done
echo "        cmake $(cmake --version | head -1 | awk '{print $3}'), $(c++ --version | head -1)"

echo "[setup] 2/6 dx_rt"
HDR="$DXRT_PREFIX/include/dxrt/dxrt_cxx_api.h"
if [ ! -f "$HDR" ]; then
    if [ -f "$DXRT_PREFIX/include/dxrt/dxrt_api.h" ]; then
        echo "[setup] dx_rt at $DXRT_PREFIX is TOO OLD: dxinfer needs dx_rt >= 3.5 (dxrt_cxx_api.h)"
    else
        echo "[setup] dx_rt not found at $DXRT_PREFIX -> install it (dx-runtime/install.sh) or set DXRT_PREFIX"
    fi
    exit 1
fi
VER="$(sed -n 's/.*DXRT_VERSION *"\(.*\)".*/\1/p' "$DXRT_PREFIX/include/dxrt/gen.h" 2>/dev/null | head -1)"
echo "        dx_rt : $DXRT_PREFIX (${VER:-unknown version})"

echo "[setup] 3/6 configure + build -> $BUILD_DIR"
if [ "$CLEAN" -eq 1 ] && [ -e "$BUILD_DIR" ]; then
    # only a CMake build folder (or an empty one) is deleted: never anything else at that path
    if [ -d "$BUILD_DIR" ] && { [ -f "$BUILD_DIR/CMakeCache.txt" ] || [ -z "$(ls -A "$BUILD_DIR")" ]; }; then
        echo "        --clean: removing $BUILD_DIR"
        rm -rf "$BUILD_DIR"
    else
        echo "[setup] --clean: $BUILD_DIR is not a CMake build folder (no CMakeCache.txt); not deleting it" >&2
        exit 1
    fi
fi
cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDXRT_INSTALLED_DIR="$DXRT_PREFIX"
cmake --build "$BUILD_DIR" -j"$(nproc)"
for app in multi_model_demo multi_net_stream; do
    [ -x "$BUILD_DIR/$app" ] || echo "        note: $app not built (needs OpenCV: sudo apt install libopencv-dev)"
done

echo "[setup] 4/6 host unit tests (no NPU needed)"
(cd "$BUILD_DIR" && ctest --output-on-failure)

echo "[setup] 5/6 dx-runtime sanity check"
SANITY_FAILED=0
SUITE_ROOT="$SCRIPT_DIR"   # dx-all-suite root: walk up until dx-runtime/ and dx-compiler/ are siblings
while [ "$SUITE_ROOT" != "/" ]; do
    if [ -d "$SUITE_ROOT/dx-runtime" ] && [ -d "$SUITE_ROOT/dx-compiler" ]; then break; fi
    SUITE_ROOT="$(dirname "$SUITE_ROOT")"
done
if [ "$SUITE_ROOT" != "/" ] && [ -f "$SUITE_ROOT/dx-runtime/scripts/sanity_check.sh" ]; then
    LOG="$(mktemp)"
    bash "$SUITE_ROOT/dx-runtime/scripts/sanity_check.sh" --dx_rt >"$LOG" 2>&1 || true
    cat "$LOG"
    # judged by the text, not the exit code
    if grep -q "Sanity check PASSED!" "$LOG" && ! grep -q "\[ERROR\]" "$LOG"; then
        echo "        sanity check: PASS"
    else
        SANITY_FAILED=1
        echo "[setup] sanity check FAILED (continuing; reported again at the end)" >&2
    fi
    rm -f "$LOG"
else
    echo "        skipped: not inside dx-all-suite (on the target, check the NPU with: dxrt-cli -s)"
fi

echo "[setup] 6/6 example assets"
if [ "$ASSETS" -eq 0 ]; then
    echo "        skipped: add --assets, or run each example's get_assets.sh"
else
    for s in "$SCRIPT_DIR"/examples/*/get_assets.sh "$SCRIPT_DIR"/apps/*/get_assets.sh; do
        [ -x "$s" ] || continue
        if [ "$VIDEOS" -eq 1 ]; then "$s" --videos; else "$s"; fi
    done
fi

echo "[setup] done: $BUILD_DIR"
echo "        demos    : ./run.sh"
for d in "$SCRIPT_DIR"/examples/*/run.sh "$SCRIPT_DIR"/apps/*/run.sh; do
    [ -x "$d" ] && echo "        example  : ${d#"$SCRIPT_DIR"/}"
done
if [ "$SANITY_FAILED" -eq 1 ]; then
    echo "[setup] the dx-runtime sanity check FAILED - fix dx-runtime before running on the NPU:" >&2
    echo "        bash $SUITE_ROOT/dx-runtime/install.sh --all --exclude-app --exclude-stream --skip-uninstall --venv-reuse" >&2
    exit 1
fi
