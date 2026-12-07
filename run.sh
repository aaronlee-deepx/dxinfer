#!/usr/bin/env bash
# =============================================================================
# run.sh - run a demo on the NPU.
#
# Usage:  ./run.sh [blocking|callback] [model.dxnn] [demo args...]
#   default demo   : callback
#   default model  : <dx_app>/assets/models/yolo11-n_640x640.dxnn (loaded as network "det");
#                    <dx_app> is found by walking up from this script (also as dx-runtime/dx_app);
#                    override with MODEL=/path/model.dxnn or a model path argument
#   default args   : --stats -l 300
# Examples:
#   ./run.sh
#   ./run.sh blocking --exec sync --stats -l 200
#   ./run.sh callback /path/a.dxnn -n cls=/path/b.dxnn --stats -l 500   # two networks
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"

DEMO=callback
if [ $# -gt 0 ] && { [ "$1" = blocking ] || [ "$1" = callback ]; }; then DEMO="$1"; shift; fi

# Default model lives in dx_app's assets/models. Find dx_app by walking up from this script:
# works inside dx_app (dx-agent-dev/<session>), at the suite root, or next to a dx-runtime checkout.
DX_APP=""
d="$SCRIPT_DIR"
while [ "$d" != "/" ]; do
    for c in "$d" "$d/dx_app" "$d/dx-runtime/dx_app"; do
        if [ -f "$c/setup_sample_models.sh" ] && [ -d "$c/src/python_example" ]; then DX_APP="$c"; break 2; fi
    done
    d="$(dirname "$d")"
done
DEFAULT_MODEL="${DX_APP:+$DX_APP/assets/models/}yolo11-n_640x640.dxnn"
MODEL="${MODEL:-$DEFAULT_MODEL}"
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then MODEL="$1"; shift; fi

BIN="$SCRIPT_DIR/build/demo_$DEMO"
if [ ! -x "$BIN" ]; then
    echo "[run] $BIN not built yet -> run ./setup.sh first"; exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "[run] model not found: $MODEL"
    if [ -n "$DX_APP" ]; then
        echo "[run] download it: (cd $DX_APP && ./setup_sample_models.sh --models YOLOV11N)"
    else
        echo "[run] no dx_app checkout found above $SCRIPT_DIR for the default model"
    fi
    echo "[run] or pass a path: ./run.sh $DEMO /path/to/model.dxnn"
    exit 1
fi

if [ $# -eq 0 ]; then set -- --stats -l 300; fi
exec "$BIN" -n "det=$MODEL" "$@"