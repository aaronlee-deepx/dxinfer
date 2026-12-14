#!/usr/bin/env bash
# Run multi_model_demo with its defaults (models/ and images/ next to this script).
# Extra arguments are passed through, e.g. ./run.sh --stats --ort on -n 12 -o /tmp/out
# Never builds or downloads: build with ../../setup.sh, fetch models and images with ./get_assets.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$SCRIPT_DIR"

BIN=""
for c in "$SCRIPT_DIR/../../build/multi_model_demo" "$SCRIPT_DIR/build/multi_model_demo"; do
    [ -x "$c" ] && { BIN="$c"; break; }
done
if [ -z "$BIN" ]; then
    echo "[error] multi_model_demo is not built. Build first: $(cd "$SCRIPT_DIR/../.." && pwd)/setup.sh" >&2
    echo "        (needs OpenCV: sudo apt install libopencv-dev)" >&2
    exit 1
fi

missing=0
for m in models/yolo26-n_640x640.dxnn models/resnet18_224x224.dxnn; do
    case " $* " in *" --det "*|*" --cls "*) break ;; esac   # custom models given: let the demo check them
    if [ ! -f "$m" ]; then
        echo "[error] missing $SCRIPT_DIR/$m" >&2
        echo "        run ./get_assets.sh, or download https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/$(basename "$m")" >&2
        missing=1
    fi
done
[ "$missing" -eq 0 ] || exit 1

case " $* " in
    *" --det-dir "*|*" --cls-dir "*) ;;   # own image folders given: let the demo check them
    *)
        if [ ! -d images/image_object_detection ] || [ ! -d images/image_classification ]; then
            echo "[error] no test images in $SCRIPT_DIR/images: run ./get_assets.sh (or pass --det-dir / --cls-dir)" >&2
            exit 1
        fi
        ;;
esac

exec "$BIN" "$@"