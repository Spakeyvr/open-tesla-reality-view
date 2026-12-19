# HW4 Reality for macOS

1. Open **HW4 Reality.app** and drop a TeslaCam folder, event ZIP or one original camera MP4 into the drop area. You can also use **Choose…**.
2. Check **Save to**. The app suggests an unused name in Movies. **High detail** uses denser camera images. **Refined** checks the alignment at a lower resolution. Choose **Standard** and **First 15 seconds only** for a shorter test. Reconstruction still uses nearby camera groups to build distant scenery.
3. Click **Build 3D World**. Reconstruction runs locally and can take hours for a full drive. Use **View Log** for diagnostics or **Cancel** to interrupt rendering. Wait for cancellation to finish before unplugging a drive.
4. Click **Open 3D World** to launch the interactive viewer. **Replay** opens the 1080p movie. **Show in Finder** reveals the movie and its matching `.world` folder. Keep the whole folder together. To return later, double-click **Open Reality.command** inside it. A JSON report accompanies the movie. **Also save a comparison** creates a second MP4.

Keep original names such as `2026-03-30_21-00-00-front.mp4`. Opening one file includes the other cameras with that timestamp in the same folder. Select a folder for multiple minutes. A front feed is required. For duplicate timestamps with conflicting recordings, select one event. The importer reads MP4 telemetry directly and uses local timestamps when necessary. Feeds with no shared counter can be offset if they started at different times.

## Building locally

Run `tools/RealityView/build.sh` from this checkout on an Apple Silicon Mac with Swift 6 and the macOS SDK. The helper builds and ad-hoc signs a local launcher beside the checkout. It embeds absolute local paths. Rebuild if you move the checkout or dependencies.

The launcher uses the checkout’s `.venv/bin/python`, FFmpeg and ffprobe on PATH, and a local Apple Silicon GPU. It does not install dependencies. By default, the `work` directory is two levels above the checkout. To override these paths, set the following environment variables to absolute paths before running the build script.

| Build variable | Default |
| --- | --- |
| `REALITY_WORK` | `../../work` relative to the checkout |
| `OTRV_WEIGHTS` | `work/models/yolo26x-seg.pt` |
| `BRUSH` | `work/brush/brush-app-aarch64-apple-darwin/brush_app`, then the installed path from `tsplat.brush.path()` |
| `HF_HOME` | `work/hf` with preloaded Hugging Face models in `hub` |
| `PLAYWRIGHT_BROWSERS_PATH` | `work/browsers` with installed Chromium |

The app requests offline model loading. It stores reusable cache files including footage extracted from ZIPs under `work/reality`. Keep this folder private. The launcher contains no models, Python runtime or footage.
