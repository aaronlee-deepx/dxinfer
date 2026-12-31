#!/usr/bin/env bash
# Run multi_net_stream with its defaults: models/ next to this script, and a bundled sample
# video when no --source is given. Every argument is passed through, e.g.
#   ./run.sh --exec sync --stats
#   ./run.sh --source 0                       # camera
#   ./run.sh --source rtsp://host/stream
#   ./run.sh --pace max --display none --stats   # throughput benchmark
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$SCRIPT_DIR"

BIN=""
for c in "$SCRIPT_DIR/../../build/multi_net_stream" "$SCRIPT_DIR/build/multi_net_stream"; do
    [ -x "$c" ] && { BIN="$c"; break; }
done
if [ -z "$BIN" ]; then
    echo "[error] multi_net_stream is not built. Build first: $(cd "$SCRIPT_DIR/../.." && pwd)/setup.sh" >&2
    echo "        (needs OpenCV: sudo apt install libopencv-dev)" >&2
    exit 1
fi

case " $* " in *" -h "*|*" --help "*) exec "$BIN" --help ;; esac

# model guard (a model given with --det/--pose/--seg is checked by the app itself)
declare -A FLAG=([yolov8-n_640x640_ppu.dxnn]=--det [yolov8-s-pose_640x640.dxnn]=--pose [yolov8-n-seg_640x640.dxnn]=--seg)
missing=0
for m in "${!FLAG[@]}"; do
    case " $* " in *" ${FLAG[$m]} "*) continue ;; esac
    if [ ! -f "models/$m" ]; then
        echo "[error] missing $SCRIPT_DIR/models/$m" >&2
        echo "        run ./get_assets.sh, or download https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/$m" >&2
        missing=1
    fi
done
[ "$missing" -eq 0 ] || exit 1

ARGS=("$@")
case " $* " in
    *" --source "*) ;;
    *)
        SRC=""
        for v in videos/snowboard.mp4 videos/dance-solo.mov videos/*.mp4 videos/*.mov; do
            [ -f "$v" ] && { SRC="$v"; break; }
        done
        if [ -z "$SRC" ]; then
            echo "[error] no --source given and no sample video in $SCRIPT_DIR/videos (pass --source, or run ./get_assets.sh --videos)" >&2
            exit 1
        fi
        echo "[info] source: $SRC"
        ARGS=(--source "$SRC" "${ARGS[@]}")
        ;;
esac

exec "$BIN" "${ARGS[@]}"
