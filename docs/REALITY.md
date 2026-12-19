# Build an HW4 chase replay

Use **HW4 Reality** on a configured Mac or run `otrv reality`. Both accept an event ZIP, a TeslaCam folder, or an original named MP4. No hand-drawn lanes, object coordinates, traffic annotations or recording-specific scripts are required.

## Run it

With the dependencies below installed, choose a fresh output name and try a short section first.

```sh
otrv reality "$HOME/Downloads/TeslaCam.zip" \
  --weights work/models/yolo26x-seg.pt --device mps \
  --start 0 --duration 15 --quality auto \
  --out work/Preview.mp4 --compare work/Preview-Comparison.mp4
```

For the complete recording, omit the time limits. Auto uses the best matching saved 3D sections and builds the missing ones with a shorter fit.

```sh
otrv reality "/Volumes/TESLACAM/TeslaCam/SavedClips/my-event" \
  --weights work/models/yolo26x-seg.pt --device mps \
  --out work/Drive.mp4 --compare work/Drive-Comparison.mp4
```

| Result | Contents |
| --- | --- |
| `Drive.mp4` | Silent 1080p chase movie at the source frame rate. |
| `Drive-Comparison.mp4` | Optional synchronized pair, with the original uncropped front camera on the left. |
| `Drive.world/` | Local 3D player, geometry, textures, car and tracks. Keep the directory together. |
| `Drive.json` | Camera matches, exposure gaps, model and scene information, track counts and timing. |

On macOS, double-click **Open Reality.command** inside the world folder. On other systems with Python 3, run `python3 -I work/Drive.world/play.py`. Use a WebGL 2 browser. Space toggles playback, the arrow keys step one recorded frame, P toggles the blue path and 1 returns to the chase camera. Press Ctrl+C in the terminal to stop the local player.

With the configured [Mac launcher](../tools/RealityView/README.md), dropping in the recording and clicking **Build 3D World** runs the whole job. To run it unattended from the folder containing the app, use `"HW4 Reality.app/Contents/MacOS/HW4Reality" --build "$HOME/Downloads/TeslaCam.zip"`.

## Preparing a recording

- Keep filenames such as `2026-03-30_21-00-00-front.mp4`. Opening one MP4 selects sibling cameras with that timestamp. To join minutes, open the event folder or ZIP.
- Retain the original front feed and as many side and rear feeds as possible. Use one front frame rate throughout. For conflicting events with the same timestamp, select a single event.
- The front camera sets the timeline. Where possible, the importer matches [Tesla's SEI sequence numbers](https://github.com/teslamotors/dashcam/blob/master/dashcam.proto). Presentation timestamps are the fallback. Without a common clock, an offset between cameras can remain.
- Every recorded front frame in the chosen range is exported once. Missing exposures appear as jumps. The program uses elapsed time to estimate travel across small gaps, and separates the scene at larger discontinuities.
- A short range still uses neighbouring views and full camera groups. Keep the input, cache and output private. They can contain identifying images, locations and vehicle data.

## Setup

This workflow has been exercised on an Apple Silicon Mac with Python 3.12. Install uv, FFmpeg with libx264, ffprobe and a C++17 compiler. The traffic texture sampler uses `c++`, or the compiler path in `CXX`. Run these commands from the checkout.

```sh
uv sync --frozen --extra movers --extra render --extra quality --python 3.12
source .venv/bin/activate
otrv setup-brush
playwright install chromium
```

Install trusted local [YOLO26 segmentation weights](https://docs.ultralytics.com/models/yolo26/) using [the download and checksum in step 2](HW4.md#reproduce-the-turn). Review the [Ultralytics license](https://www.ultralytics.com/license) before distribution. The command accepts a different compatible weight file via `--weights` or `OTRV_WEIGHTS`. Only use weights you trust.

On Apple Silicon, add `--fast-weights work/models/yolo26l-seg.pt --batch 8` to use the smaller [YOLO26L segmentation model](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-seg.pt) for new drives in Auto or Fast. Verify the download with `shasum -a 256`. The expected SHA-256 is `636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c`. With MPS and PyTorch weights, these modes request half-precision inference. Auto retains an existing complete full-precision analysis from the primary model. Cache entries are separate for each model, precision and input.

Preload [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) for low-parallax scenes and the longer fits. Run `python -c 'from tsplat.densify import DepthModel; DepthModel()'` while connected with your chosen `HF_HOME`. The app requests offline loading, so point it at that same cache. The trainer used here is [Brush 0.3.0](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0). Set `BRUSH` to an installed executable if needed.

### Optional private Model Y

A checkout can use a supplied local vehicle. Place `ModelY.glb` and its matching `ModelYController.js` in the ignored `viewer/models/` directory, or set `OTRV_MODEL_Y` to their trusted directory. The controller must export `createModelY(scene, {plate:false})` and return a controller with `sample(timeSeconds, frame)`. These assets are copied into the private replay. Only enable trusted JavaScript. The importer never loads code from a camera archive. A built-in car is used if no optional assets are configured.

The local model uses metres, +Y up, +Z forward and a centred ground origin. The player supplies absolute distance, speed, steering and recorded light states on every frame, including after seeking. Missing brake and indicator states stay off. Check rights to both the recording and model before sharing a world.

## Quality and resuming

| Option | Use |
| --- | --- |
| `--quality auto` | Default. Use completed sections in order of preference, Detail, Refined, Standard, then Fast. Reconstruct missing sections with Fast. |
| `--quality fast` | One camera pass per section, alignment checked against independent landmarks, 2,380 training steps. Skips higher-budget caches. |
| `--quality standard` | Uses the initial rig estimate and 8,800 training steps per section. |
| `--quality refined` | Adds a multi-view alignment check, depth agreement and daylight correction. Defaults to 8,800 steps. |
| `--quality detail` | Resamples the original exposures at higher density after checking camera alignment and trains for 15,400 steps. |
| `--steps N` | Overrides steps per section. With Auto, selects Fast with exactly this budget. |
| `--size 1280x720` | Sets movie dimensions. Use even 16∶9 dimensions. |
| `--start S --duration D` | Selects seconds on the front video clock. |
| `--analysis-hz 12 --analysis-size 1024` | Adjusts the detection rate and inference size. Export still uses all frames. |
| `--cache DIR` | Defaults to `~/.cache/otrv/reality` on the CLI. The launcher uses its configured work directory. |

The CPU prepares one upcoming camera section while the GPU trains the current one. Road and sign measurements run alongside training. Only nearby cameras with matching source data, poses and masks can share 3D sections. The JSON report records each section's actual mode and training steps. Check `seconds` for the stage timings and the final log line for the entire job.

Ctrl+C cancels the command. Rerun with matching inputs, options and cache to reuse validated checkpoints. The program can reuse completed geometry, terrain, traffic and ten-second movie parts. An interrupted section may need to run again. Published files are never silently replaced. Choose a new output name for another version.

## What the camera sees

The replay reads a world saved on disk. It has no camera-video background. Static points carry position, shape, opacity and colour. Their projected footprints and depth order change with the chase camera. The driven road and outer shoulders use a textured 3D surface. Multi-view sign detections that agree in position can supply a fixed face with the original print. Ambiguous signs stay in the background reconstruction. No text is generated from a guessed speed limit.

Before saving the static scene, the builder reduces the opacity of isolated, diffuse points near the road. It checks for compact neighbours and vertical support to retain thin structures such as poles. Farther away, the builder checks whether the front camera saw open sky through each candidate from multiple positions along the drive. It saves small binary sky masks during motion estimation, so this check requires no extra video decode. Stopping, revisiting a position and crossing a recording cut cannot add independent observations to the same test. In daylight fits, a near-zero value in the inverted training colours can also produce a floating sky-coloured patch close to the ground. The builder fades those points when they have no compact core or nearby surface detail. Ordinary RGB fits skip this colour test. All checks run in 3D before playback. Seeking never changes the result.

Moving vehicles use persistent tracks, estimated dimensions, 3D body shells and textures assembled from visible surfaces. At intersections the tracker can fit a turn to partial silhouettes in the front and pillar cameras. When a vehicle leaves the front view and reappears after a turn, the path between sightings is an estimate. A conflicting track, an implausible turn or a recording cut prevents that join.

The blue strip shows the route already driven. It is 1.65 metres wide along the ground and fades over its last six metres. It does not predict driving decisions.

This is an experimental offline visualization. Camera heights, motion, elevations and hidden vehicle surfaces are estimates. Weak parallax, rain, reflections, occlusion, incomplete recordings, sharp turns and distant foliage can produce blur, missing detail, duplicate objects or tracking errors. The location and timing of signal changes are estimated only in supported stationary views. Use the original recording for evidence.
