#!/usr/bin/env bash
# =============================================================================
# get_assets.sh - models (and, with --videos, sample videos) for multi_net_stream.
# Downloads only what is missing and never builds: build with dxinfer's ../../setup.sh.
#
#   models -> ./models  yolov8-n_640x640_ppu, yolov8-s-pose_640x640, yolov8-n-seg_640x640
#   videos -> ./videos  sample videos (~1.2 GB archive), only with --videos
#
# When sdk.deepx.ai cannot be reached, prints the download links and the folders to put
# the files in, and finishes without an error.
#
# Options
#   --videos       also download the sample videos
#   -h, --help
# Environment
#   SDK_URL        download server (default https://sdk.deepx.ai), e.g. a local mirror
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
# shellcheck source=../../scripts/download.sh
source "$SCRIPT_DIR/../../scripts/download.sh"

MODELS=(yolov8-n_640x640_ppu.dxnn yolov8-s-pose_640x640.dxnn yolov8-n-seg_640x640.dxnn)
VIDEO_URL="$SDK_URL/res/video/sample_videos_v3.2.2.tar.gz"

GET_VIDEOS=0
for a in "$@"; do
    case "$a" in
        --videos) GET_VIDEOS=1 ;;
        -h|--help) sed -n '/^# get_assets.sh/,/^# ====/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[assets] unknown option '$a' (see --help)" >&2; exit 2 ;;
    esac
done

echo "[assets] multi_net_stream: models -> $SCRIPT_DIR/models"
dl_models "$SCRIPT_DIR/models" "${MODELS[@]}"

echo "[assets] multi_net_stream: sample videos -> $SCRIPT_DIR/videos"
if ls "$SCRIPT_DIR"/videos/*.mp4 "$SCRIPT_DIR"/videos/*.mov >/dev/null 2>&1; then
    echo "        present: $(ls "$SCRIPT_DIR/videos" | grep -cE '\.(mp4|mov)$') videos"
elif [ "$GET_VIDEOS" -eq 0 ]; then
    echo "        skipped: add --videos to download them (~1.2 GB), or pass any video / camera / rtsp:// to run.sh with --source"
else
    dl_archive "$VIDEO_URL" "$SCRIPT_DIR/videos" "sample videos (~1.2 GB)"
    if ls "$SCRIPT_DIR"/videos/*.mp4 "$SCRIPT_DIR"/videos/*.mov >/dev/null 2>&1; then
        echo "        extracted: $(ls "$SCRIPT_DIR/videos" | grep -cE '\.(mp4|mov)$') videos"
    fi
fi
