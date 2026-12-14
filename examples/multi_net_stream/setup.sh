#!/usr/bin/env bash
# =============================================================================
# setup.sh - build multi_net_stream and fetch its models (and, on request, sample videos).
#
#   1/4 build the dxinfer library, the pipeline framework, this example and the host
#       unit tests (delegates to the library's setup.sh; needs OpenCV for this example)
#   2/4 dx-runtime sanity check (when this checkout sits inside dx-all-suite)
#   3/4 models  -> ./models  (yolov8-n_640x640_ppu, yolov8-s-pose_640x640, yolov8-n-seg_640x640)
#       downloaded by default, only the ones that are missing
#   4/4 videos  -> ./videos  (dx_app sample videos, ~1.2 GB) only with --videos
#
# Options
#   --videos       also download the dx_app sample videos (~1.2 GB archive)
#   --no-models    do not download models (offline: build + checks only)
#   --no-download  no downloads at all (same as --no-models, and --videos is ignored)
#   -h, --help
#
# Downloads use dx_app's downloaders (found through the dx-all-suite root) and need
# network access to sdk.deepx.ai. Without them, put the three .dxnn files into ./models
# yourself (DEEPX model zoo) and pass any video / camera / rtsp:// with --source.
# Touches no NPU: it also works on a build machine without a DX-M1.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
LIB_DIR="$(cd "$SCRIPT_DIR/../.." && pwd -P)"   # dxinfer (same repo: fixed depth)
BIN="$LIB_DIR/build/multi_net_stream"
MODELS=(yolov8-n_640x640_ppu.dxnn yolov8-s-pose_640x640.dxnn yolov8-n-seg_640x640.dxnn)

GET_MODELS=1
GET_VIDEOS=0
NO_DOWNLOAD=0
for a in "$@"; do
    case "$a" in
        --videos) GET_VIDEOS=1 ;;
        --no-models) GET_MODELS=0 ;;
        --no-download) NO_DOWNLOAD=1 ;;
        -h|--help) sed -n '/^# setup.sh/,/^# ====/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[setup] unknown option '$a' (see --help)" >&2; exit 2 ;;
    esac
done

if [ "$NO_DOWNLOAD" -eq 1 ]; then GET_MODELS=0; GET_VIDEOS=0; fi

# dx-all-suite root (optional: dxinfer can be used on its own)
SUITE_ROOT="$SCRIPT_DIR"
while [ "$SUITE_ROOT" != "/" ]; do
    if [ -d "$SUITE_ROOT/dx-runtime" ] && [ -d "$SUITE_ROOT/dx-compiler" ]; then break; fi
    SUITE_ROOT="$(dirname "$SUITE_ROOT")"
done
if [ "$SUITE_ROOT" = "/" ]; then
    SUITE_ROOT=""
    RUNTIME_DIR=""
    DX_APP=""
else
    RUNTIME_DIR="$SUITE_ROOT/dx-runtime"
    DX_APP="$RUNTIME_DIR/dx_app"
fi

echo "[setup] 1/4 build (dxinfer + pipeline framework + multi_net_stream + host tests)"
bash "$LIB_DIR/setup.sh"
if [ ! -x "$BIN" ]; then
    echo "[setup] multi_net_stream was not built: OpenCV (core imgproc videoio highgui) not found" >&2
    echo "        -> sudo apt install libopencv-dev, then re-run ./setup.sh" >&2
    exit 1
fi
echo "        built: $BIN"

echo "[setup] 2/4 dx-runtime sanity check"
if [ -n "$RUNTIME_DIR" ] && [ -f "$RUNTIME_DIR/scripts/sanity_check.sh" ]; then
    LOG="$(mktemp)"
    set +e
    bash "$RUNTIME_DIR/scripts/sanity_check.sh" --dx_rt >"$LOG" 2>&1
    set -e
    cat "$LOG"
    # judged by the text, not the exit code
    if grep -q "Sanity check PASSED!" "$LOG" && ! grep -q "\[ERROR\]" "$LOG"; then
        echo "        sanity check: PASS"
    else
        echo "[setup] sanity check FAILED - fix dx-runtime first:" >&2
        echo "        bash $RUNTIME_DIR/install.sh --all --exclude-app --exclude-stream --skip-uninstall --venv-reuse" >&2
        rm -f "$LOG"
        exit 1
    fi
    rm -f "$LOG"
else
    echo "        skipped: not inside dx-all-suite (run 'dxrt-cli -s' on the target)"
fi

echo "[setup] 3/4 models -> $SCRIPT_DIR/models"
missing=()
for m in "${MODELS[@]}"; do [ -f "$SCRIPT_DIR/models/$m" ] || missing+=("$m"); done
if [ ${#missing[@]} -eq 0 ]; then
    echo "        present: ${MODELS[*]}"
elif [ "$GET_MODELS" -eq 0 ]; then
    echo "        skipped download (--no-models), missing: ${missing[*]}"
    echo "        -> copy them into $SCRIPT_DIR/models, or re-run ./setup.sh with network access"
elif [ -n "$DX_APP" ] && [ -x "$DX_APP/setup_sample_models.sh" ]; then
    mkdir -p "$SCRIPT_DIR/models"
    bash "$DX_APP/setup_sample_models.sh" --output "$SCRIPT_DIR/models" --no-force --models "${missing[@]}"
    for m in "${MODELS[@]}"; do
        [ -f "$SCRIPT_DIR/models/$m" ] || { echo "[setup] download did not produce models/$m" >&2; exit 1; }
    done
else
    echo "[setup] missing ${missing[*]} and dx_app's downloader is not available here:" >&2
    echo "        download them from the DEEPX model zoo into $SCRIPT_DIR/models" >&2
    exit 1
fi

echo "[setup] 4/4 sample videos -> $SCRIPT_DIR/videos"
if ls "$SCRIPT_DIR"/videos/*.mp4 "$SCRIPT_DIR"/videos/*.mov >/dev/null 2>&1; then
    echo "        present: $(ls "$SCRIPT_DIR/videos" | tr '\n' ' ')"
elif [ "$GET_VIDEOS" -eq 0 ]; then
    echo "        skipped: add --videos to download them (~1.2 GB), or pass any video / camera / rtsp:// with --source"
elif [ -n "$DX_APP" ] && [ -x "$DX_APP/setup_sample_videos.sh" ]; then
    (cd "$SCRIPT_DIR" && bash "$DX_APP/setup_sample_videos.sh" --output="$SCRIPT_DIR/videos")
    rm -rf "$SCRIPT_DIR/videos/download"   # the extracted archive (~1 GB) is no longer needed
    # dx_app's downloader leaves a symlink to that archive in dx_app/download/: remove it (and the
    # folder, if it is now empty) so no dangling link is left behind in dx_app
    for l in "$DX_APP"/download/sample_videos_*.tar.gz; do
        if [ -L "$l" ]; then
            case "$(readlink "$l")" in "$SCRIPT_DIR/videos/download/"*) rm -f "$l" ;; esac
        fi
    done
    rmdir "$DX_APP/download" 2>/dev/null || true
else
    echo "        dx_app's downloader is not available: pass any video / camera / rtsp:// with --source"
fi

echo "[setup] done. On the DX-M1 target:"
echo "        ./run.sh --source <video file>        # async, 3 windows (no --source: a sample from ./videos)"
echo "        ./run.sh --exec sync --stats          # one NPU core per network"
echo "        ./run.sh --source 0                   # camera"
