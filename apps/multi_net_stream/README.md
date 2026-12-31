# multi_net_stream — one video, three networks, three windows

Every frame from a camera, a video file or an RTSP stream goes through three networks at the same time. Each network's result is shown in its own window:

| Window | Model | Task | Output used |
|---|---|---|---|
| `det`  | `yolov8-n_640x640_ppu`  | object detection, PPU | `BBOX` (32-byte device boxes) |
| `pose` | `yolov8-s-pose_640x640` | pose estimation (17 keypoints) | `output0 [1,56,8400]` |
| `seg`  | `yolov8-n-seg_640x640`  | instance segmentation | `output0 [1,116,8400]` + `output1 [1,32,160,160]` |

The example is built on **dxpipe**, a small GStreamer-like pipeline framework in [`pipeline/`](../../pipeline). It is meant as the base for future dxinfer examples.

## Quick start

```bash
../../setup.sh          # build dxinfer and all examples (--clean: from scratch), host tests, sanity check
./get_assets.sh         # models -> ./models
./get_assets.sh --videos   # models + sample videos -> ./videos (~1.2 GB download)
./run.sh                # videos/snowboard.mp4 (after --videos), async, 3 windows
./run.sh --source my_video.mp4
```

Building is done once for the whole library by `dxinfer/setup.sh`; it needs no network. `./get_assets.sh` downloads the missing models straight from `sdk.deepx.ai` (with `curl` or `wget`), and the sample videos only with `--videos`. No dx-all-suite checkout is needed, and models already in `./models` are not downloaded again. (`../../setup.sh --assets` runs it for you after the build.)

When the server can't be reached, `get_assets.sh` prints the links below and the folders to put the files in, and finishes without an error. `run.sh` never builds or downloads: if the app or a model is missing, it says so and points to `setup.sh`, `get_assets.sh` or the link.

| File | Put it in | Link |
|---|---|---|
| `yolov8-n_640x640_ppu.dxnn` | `models/` | https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/yolov8-n_640x640_ppu.dxnn |
| `yolov8-s-pose_640x640.dxnn` | `models/` | https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/yolov8-s-pose_640x640.dxnn |
| `yolov8-n-seg_640x640.dxnn` | `models/` | https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_5_0/yolov8-n-seg_640x640.dxnn |
| sample videos (~1.2 GB archive) | `videos/` | https://sdk.deepx.ai/res/video/sample_videos_v3.2.2.tar.gz, extract with `tar xzf sample_videos_v3.2.2.tar.gz --strip-components=1 -C videos` |

`SDK_URL=<mirror> ./get_assets.sh` downloads from a mirror instead.

On the DX-M1 target:

```bash
./run.sh --exec async --stats                               # all NPU cores, dx-runtime schedules
./run.sh --exec sync  --stats                               # det -> NPU_0, pose -> NPU_1, seg -> NPU_2
./run.sh --exec async --pace max --display none --stats     # throughput, no pacing, no windows
./run.sh --exec sync  --pace max --display none --stats
./run.sh --source 0                                         # camera (newest frame wins)
./run.sh --source rtsp://host/stream                        # RTSP (newest frame wins, reconnects)
```

Press `q` or `ESC`, or close a window, to stop. Ctrl+C stops gracefully; press it again to force the stop.
The run ends with a statistics table and a line such as `RESULT: PASS exec=async det=30.0fps/1200 pose=30.0fps/1200 seg=30.0fps/1200`.

## Pipeline

```
                         ┌─q─▶ Infer[det]  ⇢ lane ─q─▶ Post[det]  ×1 ─q─▶ Render[det]  ─┐
VideoSource ─q─▶ Preprocess ┼─q─▶ Infer[pose] ⇢ lane ─q─▶ Post[pose] ×1 ─q─▶ Render[pose] ─┼─q─▶ Display
 (capture)     (letterbox,  └─q─▶ Infer[seg]  ⇢ lane ─q─▶ Post[seg]  ×2 ─q─▶ Render[seg]  ─┘  (1 GUI thread,
                once)                                                                            3 windows)
```

| Element | Threads | Job |
|---|---|---|
| `VideoSource` | 1 | Decodes into a fixed frame pool. Frames larger than `--source-max` (default 1280×720) are scaled down there, once. Never waits for the pipeline when the source is live. |
| `PreprocessElement` | 1 | Letterbox + BGR→RGB, **once per frame**, shared by all networks with the same input. |
| `InferElement` ×3 | 1 feeder + dxinfer's delivery lane | One `dxinfer::CallbackInference` per network, isolated from the others. |
| `PostprocessElement` ×3 | 1 / 1 / 2 (`--post-workers`) | Decodes boxes, keypoints and masks. Several workers still keep frame order. |
| `RenderElement` ×3 | 1 | Overlay + HUD (fps over the last second, capture→shown latency, frame number). |
| `DisplaySink` | 1 | Every `imshow` and `waitKey` call runs on one thread (OpenCV highgui requires this). The GUI event loop runs once per round (when every window has a new image, or at least every 16 ms), not after every `imshow`, so all windows are painted together. `--display gl` uses OpenGL windows instead (see below). |

Capture and preprocessing run on separate threads. A camera or RTSP reader must keep reading, or the device buffer fills up and the stream breaks. Splitting them also lets frame N+1 decode while frame N is letterboxed.

### Frame size: one resize, in the source

Frames larger than `--source-max` (default `1280x720`) are scaled down in the source, keeping the aspect ratio. For example, 2048×1080 becomes 1280×675. The decoded image is resized straight into the pool frame, and that frame becomes the pipeline's original:
- preprocessing letterboxes from it;
- detections are mapped back to its coordinates;
- the renders copy it without resizing.

So one resize replaces one per later stage, and the frame pool is 2.5× smaller. `--source-max native` keeps the full resolution, for example for a future example that crops a region of a frame for a second model.

### Zero-copy and copy-on-write

- A decoded frame lives in a pool block. Fanning it out to three branches costs three reference-count increments, not three copies.
- The 640×640 input tensor is made once per frame. All three networks get a reference to it, and the reference is dropped as soon as `feed()` returns.
- dx-runtime writes each output directly into a dxinfer pool block. That `dxinfer::Result` is moved into the packet. The post-processor reads it and then releases it.
- **Rendering is copy-on-write.** A render element draws directly on the original frame when it is the **only** holder of that frame (single-network pipelines). When the frame is shared, as here, the element copies it into its own pooled canvas and draws there. The windows show the source frame size by default, so that copy is a plain copy. `--view-size WxH` makes it a resize instead. Three different overlays can never share one buffer without racing.
- Memory is bounded: the frame, tensor, canvas and result pools have fixed sizes, and an empty pool applies back-pressure.

### Frame drops: before the NPU, never after it

| Source | `--drop auto` (default) | What happens when a network is slower than the source |
|---|---|---|
| file | block | Every frame is processed. The source slows down. |
| camera / RTSP | newest frame wins | The queues into Preprocess and into each Infer hold 2 items and drop the oldest. Each network drops on its own. Once a frame has been fed to the NPU, it is always rendered. |

Use `--drop never` or `--drop latest` to override.

**Latency with live sources.** Frames are dropped only before the NPU. After it, a live source uses 1-frame queues (the display one per window), and dx-runtime keeps 3 jobs per network in flight (`--in-flight`). Whatever the slowest stage is (often the display), only a few frames are ever in progress, so what you see stays a few frames behind the camera, not a second.

On a Raspberry Pi 5 desktop (USB camera 640×480 @ 30 fps, three windows), capture→shown p50:

| | det / pose / seg fps | det / pose / seg latency |
|---|---|---|
| before (queues of 4, 6 in flight) | 29.6 / 30.4 / 27.5 | 198 / 280 / 333 ms |
| `--in-flight 2` | 29.7 / 30.6 / 26.7 | 40 / 56 / 140 ms |
| `--in-flight 3` (default) | 29.5 / 30.7 / 29.4 | 67 / 83 / 153 ms | Files keep deeper queues (`--queue`, 4), because there every frame is processed and throughput matters.

A file plays at its own fps (`--pace native`, the default). If the pipeline stalls, for example on the first inference or while windows open, playback carries on at the normal rate from where it is. It doesn't catch up with a burst, so a file never plays faster than its fps. The source report counts these as `pacing restarts`.

## Sync vs async

| | `--exec async` (default) | `--exec sync` |
|---|---|---|
| dx-runtime call | `RunAsync` + completion callback | `Run` on the feeder thread |
| Jobs in flight per network | `buffer_count × devices` | 1 per inference (feeder) thread: 2 by default (`--infer-threads N`) |
| NPU binding | `NPU_ALL`. dx-runtime balances the cores. | det `NPU_0`, pose `NPU_1`, seg `NPU_2` (`--bound det=1,pose=2,seg=3`) |
| At a 30 fps source | 30 fps per network | 30 fps per network, if each network's single-job latency is under 33 ms |
| At `--pace max` | Highest total throughput | fps ≈ threads / latency of each network. With 1 thread the core is idle while the host does input/output and the CPU (ORT) step runs. |

**Why sync uses 2 inference threads.** In sync mode one `Run()` covers the input transfer, the NPU, the output transfer and the model's CPU (ONNX Runtime) step. For seg on an Intel N97 host that is about 54 ms, so one thread caps it at about 18.6 fps. A second thread puts a second job on the same core, so one frame's CPU step overlaps the next frame's NPU work. Frame order is still kept. These threads are not post-processing threads: post-processing is its own element (`--post-workers`), and it takes under 1 ms per frame here.

**Measured** on an Intel N97 (4 cores) with DX-M1, `dance-solo.mov` (2048×1080, 23.98 fps), `--display none`:

| | native pace | `--pace max` | capture→shown p50, native (det / pose / seg) |
|---|---|---|---|
| async | 24.0 fps | 35.8 fps | 22 / 47 / 64 ms |
| sync (2 threads) | 24.0 fps | 32.9 fps | 22 / 47 / 64 ms |
| sync, `--infer-threads 1` | 18.9 fps | 19.2 fps | 292 / 305 / 584 ms (before the 1280×720 source limit) |

At `--pace max` the host CPU is the limit (video decode, drawing; with `--ort on` also the ONNX Runtime steps), not the NPU. (These N97 runs used ONNX Runtime; with today's default `--ort off` the CPU has more room.)

**Raspberry Pi 5** (Cortex-A76, 4 cores, DX-M1 on PCIe Gen3 x1), headless:

| | `--ort on` | `--ort off` (default) |
|---|---|---|
| `dance-solo.mov` (2048×1080 H.264), `--pace max` | 16.2 fps, capture→shown p50 216 / 560 / 826 ms | 24.6 fps, 64 / 76 / 118 ms |
| `dance-solo.mov`, native pace (23.98 fps) | — | 23.5 fps, 52 / 64 / 95 ms |
| USB camera 640×480 @ 30 fps | det 29.9, pose 21.3, seg 18.9 fps (frames dropped), pose / seg 379 / 431 ms | 29.9 fps all three, 50 / 50 / 95 ms |

The Pi 5 has no H.264 hardware decoder: decoding and scaling a 2048×1080 H.264 frame costs about 34 ms of CPU, which is what limits `--pace max` there.

### ONNX Runtime off: pose and seg heads decoded in C++ (default)

The pose and seg models end with a CPU (ONNX Runtime) step after the NPU task. It decodes all 8400 candidates of every frame (box decoding, sigmoid, keypoints / mask coefficients). With `--ort off` (the default), dx-runtime skips that step and returns the NPU's raw head tensors. The post-processors then decode them in C++ ([`models/yolov8_decode`](../common/models/yolov8_decode.hpp)): best class on the raw scores first, and the boxes, keypoints and coefficients only for the candidates above the threshold.
- **Same results:** on 300 real frames from three sample videos (917 persons, 2,996 seg instances), ORT on and off gave identical boxes, scores, keypoints and masks.
- **Far less CPU:** ONNX Runtime costs about 17 ms (pose) and 19 ms (seg) of CPU per frame on a Raspberry Pi 5. The C++ decode costs 0.1–0.2 ms.
- **Layout check:** the raw tensors are matched by shape (64 box channels, class channels, 51 keypoint / 32 coefficient channels, stride = input / grid size). A model compiled with a different layout (for example yolov8-n-pose, which decodes its boxes on the NPU) is refused with the reason; run it with `--ort on`.

`--ort on` (or `auto`) brings back ONNX Runtime, for example to compare the two.

## Options

```
--source URI           camera index (0), video file, or rtsp:// / http://
--det/--pose/--seg PATH  models (default models/<name>.dxnn)
--nets det,pose,seg    run a subset
--exec async|sync      --bound det=1,pose=2,seg=3   --infer-threads N (sync 2, async 1)   --ort off|on|auto (off)
--post-workers det=1,pose=1,seg=2
--drop auto|never|latest   --queue N (4, files)   --frame-pool N (32)
--pace native|max      --frames N   --reconnect N (3)   --source-max WxH|native (1280x720)
--camera-api auto|v4l2|gstreamer|msmf|dshow|any   (camera backend, see below)
--display windows|gl|none (windows)   --view-size WxH|native (native)   --stats
--in-flight N          jobs per network on the NPU at once (async; live 3, files dx-runtime default)
--det-score/--det-nms 0.4/0.5   --pose-score/--pose-nms 0.3/0.45   --seg-score/--seg-nms 0.3/0.45
```

The thresholds default to dx_app's `config.json` for each model.

### Display: normal windows (default) or OpenGL

`--display windows` (the default) uses the GUI toolkit's normal windows (Qt or GTK, depending on how OpenCV was built). `--display gl` uses OpenGL windows: each image is uploaded as a texture and the GPU draws it. When OpenCV was built without OpenGL, or no OpenGL context can be created, `gl` falls back to normal windows with a one-line note. The end-of-run report shows `[OpenGL window]` or `[normal window]` for each view, and how many images each run of the GUI event loop painted.

On a Raspberry Pi 5 (Qt, labwc / Wayland, 60 Hz screen), with the USB camera at 640×480 @ 30 fps:

| | det / pose / seg fps | display time per image |
|---|---|---|
| `--display windows` | 29.6 / 30.4 / 27.5 | 8.2 ms |
| `--display gl` | 24.6 / 24.7 / 24.5 | 13.7 ms |

OpenGL windows use less CPU per image in an isolated benchmark (6.1 vs 13.6 ms for three windows), but in the app every `imshow` into an OpenGL window waits for the screen. Three windows then cap at about 24 fps, so normal windows are the default.

### Camera backend

`--camera-api auto` (default) opens a camera with the platform's native backend first:
- **Linux:** V4L2, the kernel camera API. If V4L2 can't open the camera, OpenCV chooses (`CAP_ANY`, which can be GStreamer).
- **Windows:** OpenCV's choice, which is Media Foundation (`msmf`). DirectShow (`dshow`) is the alternative.

V4L2 is a thin layer over the driver, and it avoids OpenCV's GStreamer warnings (`Cannot query video position`, `unhandled property`). The other values force a single backend, with no fallback, so you can compare them on your camera. The `source:` line at startup names the backend that actually opened. `multi_net_stream --help` gives the full text.

## The dxpipe framework (`pipeline/`)

```
pipeline/          no OpenCV, no dx-runtime — host unit-tested
  packet.hpp       Packet: frame + input tensors + typed metadata + seq/pts/capture time + EOS
  frame.hpp        Frame (pooled pixels), Tensor (pooled network input + Letterbox)
  queue.hpp        BoundedQueue: Block | DropOldest | DropNewest, stats
  element.hpp      Element (N workers, ordered output), SourceElement, InputSpecProvider
  pipeline.hpp     Pipeline: make / link / start / wait_for / request_stop / stop / print_stats
pipeline/elements/ OpenCV + dxinfer: VideoSource, PreprocessElement, InferElement,
                   PostprocessElement, RenderElement, DisplaySink
pipeline/models/   model plug-ins in the shape of dx_app's IFactory
                   (createPreprocessor / createPostprocessor / createVisualizer / getModelName / getTaskType)
```

### Rules the framework keeps

- **One packet type.** Copying a packet copies `shared_ptr`s, never pixels. Each branch adds its own metadata (`set_meta<T>`), so shared data is never modified after it is published.
- **Lifecycle.** `on_start` runs in reverse topological order, so downstream elements start first. An element can then ask the elements after it what they need. That is how `PreprocessElement` learns each network's input (`InputSpecProvider`) and makes one tensor per distinct input spec. If any `on_start` fails, the elements already started are stopped again.
- **EOS.** End of stream drains the pipeline, and `on_eos` runs only after every earlier packet is done. `request_stop()` is graceful: sources stop and EOS drains the rest. `stop()` forces the rest out after a grace period.
- **Errors.** The first exception from any element stops the pipeline, and the error is reported with that element's name.
- **Order.** `workers > 1` with `ordered = true` keeps input order: pop tickets go through a `Sequencer`.

### Adding an element

```cpp
class Blur : public dxpipe::Element {
public:
    Blur() : Element("blur", /*workers*/ 2) {}
protected:
    void process(dxpipe::Packet&& p) override {
        dxpipe::Frame* f = p.writable_frame();          // nullptr if another branch still holds it
        if (f) { cv::Mat m(f->height(), f->width(), CV_8UC3, f->data()); cv::GaussianBlur(m, m, {5, 5}, 0); }
        emit(std::move(p));
    }
};
// p.link(source, blur); p.link(blur, display, {4, dxpipe::DropPolicy::Block});
```

### Adding a model

Write a factory (`IFactory`) with a post-processor that turns `InferOutput` into a metadata type, and a visualizer that draws it. Then add an `InferElement` → `PostprocessElement` → `RenderElement` branch with `InferElement::Config{name, model, exec, bound, ...}`. The input size and format come from the model, so no element needs changing.

## Tests

`ctest` in `dxinfer/build` runs these host tests. None needs the NPU.

| Test | Covers |
|---|---|
| `test_pipeline_queue` | queue policies, critical EOS, close, stats |
| `test_pipeline_flow` | zero-copy fan-out, EOS to every sink, ordered workers, fan-in, error bus, live drop, stop, start order, graph validation |
| `test_yolov8_decode` | PPU / pose / seg decoders against synthetic tensors, NMS, masks, unletterbox |
| `test_pipeline_elements` | VideoSource on a generated file (incl. the size limit and camera backends), preprocess negotiation and letterbox, render in-place vs copy, display counts |
| `test_pipeline_timing` | Pacer (no catch-up after a stall), RateMeter (fps under uneven arrival), `fit_within` |

## Files

```
main.cpp      the application (CLI, graph, run loop, statistics)
get_assets.sh models (+ sample videos with --videos), offline: prints the links; never builds
run.sh        launcher: model check, default sample video, passes all options through
session.log   (local, git-ignored) build and verification output written during development
```

## Platform

Linux is built and verified. The code uses only standard C++14 threads and OpenCV, plus `std::signal`; the display check is skipped on `_WIN32`. Building on Windows still needs a dx-runtime Windows SDK and has not been done.
