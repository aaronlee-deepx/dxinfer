# clip_events: find events in live video by describing them (Windows)

Type what to look for, for example "a person wearing a helmet". The prompt turns **blue** while it is seen in the
video. Up to 10 prompts at once; add, edit and remove them while the video runs.

| Part | Where it runs |
|---|---|
| CLIP ViT-B/32 image encoder (`.dxnn`, 256x256) | DEEPX M1, through dxinfer in async mode. A small first step of the model runs on the CPU |
| CLIP ViT-B/32 text encoder (ONNX) | host CPU, once per prompt, about 25 ms |
| Matching (a few dot products per frame) | host CPU |

## Setup
1. Install the DEEPX Windows SDK (2.5.0 was used), git, and Visual Studio 2022 or its Build Tools with
   "Desktop development with C++".
2. Build, from the dxinfer folder. The first run downloads OpenCV, ONNX Runtime and Dear ImGui (about 250 MB) into `deps\`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```
3. Put three files into `examples\clip_events\models\` (not in git):

   | File | From |
   |---|---|
   | `clip-img_vit-b32_256x256_datacomp-s34b-b86k.dxnn` | the DEEPX model zoo |
   | `clip-text_vit-b32_datacomp-s34b-b86k.onnx` | `tools/export_text_encoder.py` (see below) |
   | `clip-bpe-merges.txt` | the same script |

Both encoders must come from the same checkpoint, `laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K`. Vectors of
different checkpoints cannot be compared, and nothing would report an error: the scores would just be meaningless.
The script checks this when it is given a prompt bank made for the image encoder (`--bank`).

## Run
```powershell
.\build\bin\Release\clip_events.exe
```
Choose a camera or "Video file...", press **Start**, type a prompt and press Enter.

- **Threshold**: one level for all prompts, the white tick on every score bar. Lower finds more, with more false alarms.
- **...** on a prompt: an optional *opposite*. **x** removes the prompt.
- **Event log**: every match with its start and length. Also appended to `examples\clip_events\data\events.csv`.
- Prompts, threshold and source are remembered in `data\settings.json`.

`clip_events_cli.exe` runs the same engine without a window, for tests and measurements (`--help`).

## How a match is decided
```
score = cos(image, prompt) - average of cos(image, neutral prompt)      9 fixed neutral prompts: "a photo", "a scene" ...
match = score above the threshold, and if an opposite is set: cos(image, prompt) - cos(image, opposite) > 0.03
```
Scores are averaged over about 0.3 s and a match ends slightly below the level at which it starts, so prompts do not flicker.

Measured on 24 sample videos (381 frames, 22 prompts, 6 of which never happen; best shared threshold for each method):

| Score | Events found | False alarms (of 7834) | F1 |
|---|---|---|---|
| Plain cosine | 76 % | 25 | 0.83 |
| **Minus 9 neutral prompts** (used here) | 83 % | 29 | 0.87 |
| Minus "a photo" only | 75 % | 75 | 0.77 |
| Minus the opposite only | 54 % | 189 | 0.52 |

The gain over the plain cosine is likely, not certain (better in 90 % of resamples over videos). The labels were made by
one annotator on single frames, without the 0.3 s averaging. Tune the threshold on your own camera.

**When to set an opposite:** when the same place looks alike with and without the event. "two people walking in a
hallway" also scores high for the empty hallway; with the opposite "an empty hallway" it does not. The 0.03 margin
comes from that one clip.

## Limits
- One frame at a time: no motion, no counting over time ("falling" is seen only as "lying on the floor").
- The whole picture is squeezed to 256x256: small or far objects score low.
- English prompts. Describe the scene ("a person lying on the floor") rather than one word ("accident").
- Not a safety system.

## Measured (Core Ultra 7 356H, M1 on PCIe Gen3 x4, SDK 2.5.0)
| | |
|---|---|
| Camera 1280x720 at 30 fps, 10 prompts | 30 fps, nothing dropped, about 18 ms from picture to result (camera and screen delay not included) |
| Video file as fast as possible | about 180 fps |

## Text encoder export
On Linux or WSL, with `torch`, `open_clip_torch`, `onnx` and `onnxruntime`:
```bash
python tools/export_text_encoder.py --out models/clip-text_vit-b32_datacomp-s34b-b86k.onnx \
    [--bank prompt_bank.json]     # text vectors made for the .dxnn, e.g. dx_app's CLIP prompt bank
```

## Files
| File | Role |
|---|---|
| `core/` | tokenizer, matching rule, settings; no NPU, OpenCV or ONNX Runtime; tested by `tests/test_clip_events.cpp` |
| `clip_preprocess.*` | frame to network input |
| `engine.*` | source, preprocessing, NPU and scoring as one dxpipe pipeline |
| `text_encoder.*` | ONNX Runtime text encoder and its background thread |
| `gui_main.cpp`, `gui_window.*`, `gui_platform.*` | the window (Dear ImGui, Direct3D 11) |
| `cli_main.cpp` | the engine without a window |
