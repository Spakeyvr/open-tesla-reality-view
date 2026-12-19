# A six-camera HW4 replay

> This guide reproduces the earlier, recording-specific experiments. For automatic reconstruction of a new recording, use [the current chase replay workflow](REALITY.md).

Start with a [15-second left turn](#reproduce-the-turn) or [rebuild the full drive](#rebuild-the-full-drive). Both use the synchronized dashcam export, its embedded telemetry and locally downloaded software and model weights. All input footage and generated assets stay on disk.

The output includes a static 3D Gaussian scene, an estimated road surface, the camera car, and tracked vehicles. The blue strip shows the path the car actually drove. The fitted geometry is approximate. Use it for offline replay only.

## Reproduce the turn

Use the repository root as the working directory. This example uses Python 3.12, uv, FFmpeg and ffprobe on Apple silicon. The rig solver uses [PyCOLMAP](https://colmap.github.io/pycolmap/pycolmap.html) directly. The generic `otrv recon` pipeline still requires a system COLMAP executable. The calibrated workflow below passes `--skip-sfm` to reuse the solved model.

1. Install the extras, [Brush 0.3.0](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) and Chromium.

```sh
uv sync --frozen --extra rig --extra movers --extra render --extra quality --python 3.12
source .venv/bin/activate
otrv setup-brush
playwright install chromium
```

2. Download trusted local [YOLO26 segmentation weights](https://docs.ultralytics.com/models/yolo26/) and check their hash. Review the [Ultralytics license](https://www.ultralytics.com/license) for your application.

```sh
mkdir -p work/models
curl --fail --location https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.pt -o work/models/yolo26x-seg.pt
echo "92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3  work/models/yolo26x-seg.pt" | shasum -a 256 -c -
```

3. Import the synchronized ZIP into an unused directory and select the first 20 seconds for reconstruction. The first two seconds and last three provide extra views for the final 15-second shot.

```sh
otrv import-hw4 "$HOME/Downloads/TeslaCam-HW4.zip" --data data/hw4 --rear-exclusion examples/hw4-turn.json
otrv prep 2000-01-01_12-00-00 --data data/hw4 --name turn --start 0 --dur 20 --fps 6 --width 1152
otrv segment turn --weights work/models/yolo26x-seg.pt --device mps --size 1152 --batch 4
otrv calibrate turn --threads 8
```

4. Train the background, reconstruct visible pavement, and fit the moving truck. The smaller first run saves 12 viewable PLY exports. For the more detailed version use 15,000 steps, 640,000 splats and an interval of 1,500.

```sh
otrv recon turn --skip-sfm --steps 6000 --max-splats 480000 --sky ignore --checkpoint-steps 500
otrv surface turn
otrv backdrop turn --wide
otrv traffic turn --truck examples/hw4-turn.json
otrv signals turn --data data/hw4 --panels examples/hw4-junction.json
otrv bench turn
otrv view turn
```

5. Export the video or save an independent replay folder. Stop the viewer with Ctrl+C before using the same terminal.

```sh
otrv render turn --single-pass --cam chase --fps 36 --size 1920x1080 --start 2 --end 17 --out work/turn.mp4
otrv compare turn --video work/turn.mp4 --data data/hw4 --start 2 --out work/compare.mp4
otrv bundle turn --out "work/HW4 Replay"
```

The bundle includes the six source previews and vehicle telemetry. It serves only on the local loopback interface. On a Mac, double-click **Open Replay.command**. It uses the built-in car and excludes custom car models, music, and the raw training scene.

For straight sections where the camera mounts are hard to estimate, use `otrv calibrate another-run --fixed-rig work/turn/calibration.json`. This keeps the original mounts and lens distortion fixed and scales the focal length and principal point to the working resolution. Reuse a calibration only for the same camera setup.

## Rebuild the full drive

The sample has **10,655 recorded frames per camera** at 36 fps. That is 4 minutes 55.97 seconds of playback. Its seven sequence gaps omit 140 exposures per camera. Playback cuts directly to the next recorded frame and marks the gaps in amber. The 14 sections overlap for reconstruction. Each exposure appears exactly once in the finished video.

Follow steps 1 and 2 above and run only the `import-hw4` command from step 3. Use a clean build directory with ample free storage for images, six camera streams, trained scenes, checkpoints and render caches. Keep the environment activated. From the repository root, these commands print the recipe, execute it and optionally create a front-camera comparison.

```sh
python examples/rebuild_hw4.py
python examples/rebuild_hw4.py --run --threads 8 --device mps --out "work/HW4 Drive"
otrv compare --data data/hw4 --video "work/HW4 Drive/scene/Drive.mp4" --out work/comparison.mp4
```

The recipe trains one section at a time. Brush needs a supported GPU and the WebGL renderer needs Chromium. The first backdrop run downloads depth weights. Allow several hours for a full rebuild. The output is an estimate and GPU training can vary between runs. The script checks the sample frame sequence and records completed commands in `work/.hw4-progress.json`. On resume it checks the video files, fixed camera masks, clock, annotations and segmentation weights against their saved checksums. Resume with the same arguments. Preserve interrupted files before repeating a partially completed preparation or segmentation step. Do not mix runs from different recordings.

Once all sections are built, you can rerun just the assembly step with a new destination. The input folder must contain one H.264 MP4 per section, named for its run and cut to its visible frame range. The assembler checks names, frame counts, timestamps and each local clock against the full recording. It remuxes the chase video without recompression and adds named MP4 chapters. It verifies preview cache entries against the bytes of each input and output video.

```sh
otrv drive --plan examples/hw4-drive.json --data data/hw4 --movies work/rendered --feeds work/feeds --out "work/Another Drive"
```

**Watch it** by double-clicking `Open Drive.command` on macOS, or run `python3 replay.py` from the generated folder. Select a thumbnail to compare a camera with the chase view. Use the arrow keys to step through frames and the chapter picker to jump between sections. **Explore 3D** opens the local scene paused at the selected time. The standalone `scene/Drive.mp4` also plays without a server.

### What is specific to this recording

- [The chapter plan](../examples/hw4-drive.json) contains the original clip names, local offsets and visible frame ranges. Each range includes its first frame and excludes its last.
- The turn estimates the camera rig. Later sections reuse it. `otrv crossing` takes the approach and departure on either side of the stop, and `--restore` reinserts the recorded stop after training. The repeated pose is used only while speed and heading stay stationary. Other traffic and source video continue.
- [Passing annotations](../examples/hw4-passing.json) keep track of the same truck across camera changes. [Queue annotations](../examples/hw4-queue.json) provide approximate sizes and locations for three vehicles. The `--queue` option builds surfaces from silhouettes and camera colours. The other automatic tracks use cut-out photographs.
- Signal observations cover [the turn](../examples/hw4-junction.json), [the long stop](../examples/hw4-lights.json) and [the final approach](../examples/hw4-through.json). `otrv signals` triangulates their positions, corrects the depth of the support bars and uses hand-labelled light changes. The times apply to this recording alone. Run this command after `traffic` and `backdrop`.

The road edges and vertical objects can stretch or flicker. Occluded objects and side views have less coverage. A chapter transition may shift the apparent location of objects. Use the synchronized camera previews to check what the recording shows.

## Optional detail and longer stops

`otrv backdrop` uses the quality extra and [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf). It fits relative depths to the calibrated landmarks, projects masked camera textures onto distant surfaces and fades out uncertain areas. It leaves out moving objects and sky. Fast changes in viewpoint can still cause texture shimmer. Open the viewer with `?detail=0` to compare against the splat alone behind the road and traffic. Use `--stride 2` or `--front-only` for a smaller bundle. Each depth estimate is made independently and the splat count stays unchanged.

`--wide` reprojects nearby earlier and later views to fill gaps at the sides of the front image. It follows the local road grade and retains the recorded sky. The front and pillar cameras see different tints through the glass. A broad colour adjustment uses the scene's measured horizon colour as a reference while preserving local cloud detail and the exclusion masks. This offline operation can use future frames.

`--single-pass` captures the final WebGL frame as a lossless PNG before encoding. Leave it off for separate layers or generative enhancement. Frame caches distinguish the two capture modes.

When the end of a scene is stationary, the following command builds a separate playback run with the recorded traffic, all six camera previews and the telemetry from the stop. In this example the approach begins at second 32 and lasts 17.5 seconds. The extension covers the next 829 recorded frames. Counts are specific to this sample.

```sh
otrv hold approach --name stopped --data data/hw4 --frames 829 --weights /path/to/yolo26x-seg.pt --device mps
otrv view stopped
```

The extension checks the source sequence, recorded speed and heading. It reuses only the last solved pose. Vehicle observations remain separate across recording gaps. The original run is preserved. Use that original run for additional training.

## What the importer checks

- The synchronized archive must contain `sync.csv` in the root and six original-named MP4s per timestamp in `TeslaCam/RecentClips/`. It reads only those names. Other files, including scripts, are ignored.
- The CSV needs `filename_timestamp`, `output_frame_index`, `frame_seq_no`, and `heading_change_deg`. Every video is checked against the sequence, frame count, dimensions and frame rate. The supplied export uses 36 fps and no B-frames.
- The index separates compacted video playback time from the original capture clock. The supplied drive has 10,655 synchronized instants, seven sequence gaps and eight continuous spans. See `data/hw4/hw4-clock.json` for their bounds. A single rig solve must stay within one span. The first exposure is preserved when sampling. Select a frame rate that divides the source rate.
- `examples/hw4-turn.json` contains a conservative boundary for the edited bottom of the rear recording and two manually identified truck panels at 6 Hz. Other recordings need their own annotations. For an original rear recording without an edited region, omit `--rear-exclusion`. A full-resolution white-on-black exclusion PNG also works.
- `work/turn/exposures.csv` maps each sample to an original frame and timestamp. `work/turn/calibration.json` contains the estimated camera poses and image support. The solver uses approximate camera positions, integrated speed and relative heading as priors. An image needs at least 15 matched landmarks to count as supported in that report.
- The road uses masked camera pixels projected onto a surface fitted to static landmarks. It blends earlier and later exposures. Near the ends of the drive and around occlusions some pavement will be absent or blurred. The truck has measured image textures and assumed physical dimensions. Its trajectory is a fitted motion estimate. The example does not recover every person or vehicle.

## Traffic and comparison

The optional `--truck` annotation fits the box truck as a moving 3D object. The standard `otrv traffic turn` command works without annotations. It places masked photographs of road users along estimated 3D tracks. These have limited viewing angles. They can disappear under occlusion, split into multiple tracks when cameras change, or drift on sloped roads. For a version with just the fitted truck, pass both `--truck examples/hw4-turn.json` and `--truck-only`.

The comparison command reads the source frame number from the drive clock and pairs each frame with the chase export. Use the export's exact start time and original frame rate. Both panels are centre-cropped to a common shape and display the recorded speed.

## Recovery

Re-running `prep` with an existing run name replaces its derived files. Choose a new name to preserve a result. The importer refuses to overwrite an existing data folder.

If the calibration was interrupted **after matching completed**, confirm `matched.json` exists and use `otrv calibrate turn --reuse-matches`. A completed calibration has `calibration.json`, `dense_base/sparse/images.txt` and `viewer/path.json`. If training stops after that, copy any desired files from `splat/` before re-running the training command with `--skip-sfm`. PLY exports contain scene geometry. The optimizer starts a fresh run. The interval must evenly divide the total step count. The renderer reuses complete cached frames when inputs and settings match.

## Example provenance

The synchronized export derives from [cfahlgren1/tesla-fsd-drive-5min](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) by cfahlgren1, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input was synchronized, re-encoded and partially reconstructed at the rear. This workflow adds estimated geometry, object tracks, camera motion and a synthetic vehicle model. No recording, weights or derived scene is included in this branch. See [Tesla's published Dashcam protobuf](https://github.com/teslamotors/dashcam/blob/master/dashcam.proto) for embedded field definitions.
