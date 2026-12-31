# clip_events: find events in live video by describing them (Windows)

Type what to look for, for example "a person wearing a helmet". The prompt turns **blue** while it is seen in the
video. Up to 6 videos (cameras and files) and 10 prompts at once; add, edit and remove both while it runs. Every video
has a frame in its own colour, and a prompt shows the colour of every video it is seen in.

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
3. Put three files into `apps\clip_events\models\`. They are not in git, and `setup.ps1` does not fetch them:

   | File | Size | What it is | Where to get it |
   |---|---|---|---|
   | `clip-img_vit-b32_256x256_datacomp-s34b-b86k.dxnn` | 179 MB | image encoder for the M1 | [DEEPX model zoo, 2_4_0](https://sdk.deepx.ai/modelzoo/q-lite-dxnn/2_4_0/clip-img_vit-b32_256x256_datacomp-s34b-b86k.dxnn), the build tested here |
   | `clip-text_vit-b32_datacomp-s34b-b86k.onnx` | 254 MB | text encoder for the host | no download: make it once with [tools/export_text_encoder.py](#text-encoder-export), or copy it from a PC that has it |
   | `clip-bpe-merges.txt` | 0.5 MB | word pieces for the tokenizer | written by the same script, next to the `.onnx` |

Both encoders must come from the same checkpoint, `laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K`. Vectors of
different checkpoints cannot be compared, and nothing would report an error: the scores would just be meaningless.
The script checks this when it is given a prompt bank made for the image encoder (`--bank`).

## Run
```powershell
.\build\bin\Release\clip_events.exe
```
Add a camera or "Video files..." (several at once is fine), type a prompt and press Enter. Files play in a loop.
The file dialog opens in the folder the app was started from, then in the folder you used last.

- **Videos**: the frame colour and number stay with a video while it is open. Its own frame rate is at the top right.
- **Numbered squares** on a prompt: one per video, filled while the prompt matches there. The dots on the line are the scores,
  the white tick is the threshold.
- **Bottom line**: inferences per second of all videos together, and the average time from a picture arriving to its result.
- **Threshold**: one level for all prompts and videos. Lower finds more, with more false alarms.
- **...** on a prompt: an optional *opposite*. **x** removes the prompt.
- **Event log**: every match with its start and length. Also appended to `apps\clip_events\data\events.csv`.
- Prompts, threshold and videos are remembered in `data\settings.json`. **Start all** opens them again.

### Demo set
Double-click `apps\clip_events\demo.bat`, or run it in a terminal (`demo.bat -Reset`). It starts `demo.ps1`.

Five of the DEEPX sample videos, the first camera, and seven prompts for them. The videos are looked for in
`apps\clip_events\assets\` (374 MB, not in git: two files are over GitHub's 100 MB limit), then in
`$HOME\dx_assets\videos`; `-Videos DIR` names another folder. `-Reset` restores the set. It has its own settings in `demo-data\`.

| Video | Prompts that match |
|---|---|
| `dogs.mp4` | dogs playing on grass |
| `snowboard.mp4` | a snowboarder on a ski slope |
| `dance-group.mov` | a group of people dancing |
| `blackbox-city-road.mp4` | cars driving on a city road |
| `drone-city-road.mov` | cars driving on a city road; an aerial view of city streets |
| camera | a person holding a phone to the ear; a person showing peace gesture |

### On another PC, without building
Copy these into one folder and start `clip_events.exe`:
```
clip_events.exe                          from build\bin\Release
onnxruntime.dll                             "   (keep it beside the .exe: Windows has its own older copy)
opencv_world4100.dll                        "
opencv_videoio_ffmpeg4100_64.dll            "   (video files)
opencv_videoio_msmf4100_64.dll              "   (cameras)
models\                                  the three files from step 3 above
```
That PC also needs an M1 with the DEEPX SDK 2.5.0 (driver and `dxrt.dll`) and the Microsoft Visual C++ 2015-2022
Redistributable (x64). Settings and the event log then go to `data\` in the same folder.

`clip_events_cli.exe` runs the same engine without a window, for tests and measurements (`--help`).

## How a match is decided
```
score = cos(image, prompt) - average of cos(image, neutral prompt)      9 fixed neutral prompts: "a photo", "a scene" ...
match = score above the threshold, and if an opposite is set: cos(image, prompt) - cos(image, opposite) > 0.03
```
Why the threshold is a small number: a CLIP cosine is not a percentage. In the test below it was about 0.27 when the event
was there, 0.09 when it was not, and 0.17 for the neutral prompts. Minus the neutral level that leaves about +0.10 and
-0.08, so a useful threshold is a few hundredths. 0.05 was the best single value on the test videos.

Scores are averaged over about 0.3 s and a match ends slightly below the level at which it starts, so prompts do not flicker.

Measured on 24 sample videos (381 frames, 22 prompts, 6 of which never happen; best shared threshold for each method):

| Score | Events found | False alarms (of 7834) | F1 |
|---|---|---|---|
| Plain cosine | 76 % | 25 | 0.83 |
| **Minus 9 neutral prompts** (used here) | 83 % | 29 | 0.87 |
| Minus "a photo" only | 75 % | 75 | 0.77 |
| Minus the subject only ("a photo of a person" ...) | 55 % | 74 | 0.63 |
| Minus the opposite only | 54 % | 189 | 0.52 |

The gain over the plain cosine is likely, not certain (better in 90 % of resamples over videos). The labels were made by
one annotator on single frames, without the 0.3 s averaging. Tune the threshold on your own camera.

**Why not the subject as the reference:** it removes the very thing the prompt describes. "a close-up of a hand" minus
"a photo of a hand" leaves almost nothing (0 of 32 found, against 32 with the neutral prompts).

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
| 5 videos and a camera, 9 prompts | 169 fps in total, every video at its own speed, about 25 ms from picture to result, about 4 CPU threads; the window draws at 60 fps |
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
| `engine/clip_preprocess.*` | frame to network input |
| `engine/engine.*` | one video: source, preprocessing, NPU and scoring as one dxpipe pipeline |
| `engine/image_encoder.*` | the network on the NPU, loaded once and shared by all videos |
| `engine/text_encoder.*` | ONNX Runtime text encoder and its background thread |
| `gui/gui_main.cpp` | what the window shows (Dear ImGui); no Windows code except a few start-up lines |
| `gui/windows/` | window, Direct3D 11, file dialog, camera names. A Linux window would be a second folder beside it |
| `cli/cli_main.cpp` | the engine without a window |
| `demo.bat`, `demo.ps1` | start the demo set |
