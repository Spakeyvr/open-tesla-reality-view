"""An offline, repeatable HW4 recording-to-movie command."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import numpy as np


def arguments(p):
    p.add_argument("input", type=Path, help="TeslaCam ZIP, directory or one dated camera MP4 with its siblings")
    p.add_argument("--out", type=Path, default=Path("Reality.mp4"), help="new chase movie (default Reality.mp4)")
    p.add_argument("--compare", type=Path, help="also write a synchronized, uncropped side-by-side MP4")
    p.add_argument("--start", type=float, default=0.0, help="start in front-camera playback seconds")
    p.add_argument("--duration", type=float, help="render seconds, default to the end of the drive")
    p.add_argument("--size", default="1920x1080", help="even 16:9 dimensions, e.g. 1280x720")
    p.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "otrv" / "reality",
        help="private local cache for input clips, camera measurements, geometry and resumable renders",
    )
    p.add_argument(
        "--weights",
        type=Path,
        default=Path(os.environ.get("OTRV_WEIGHTS", "yolo26x-seg.pt")),
        help="trusted local Ultralytics segmentation weights",
    )
    p.add_argument("--device", default=None, help="inference device, e.g. mps, cpu or 0")
    p.add_argument("--fast-weights", type=Path, help="Optional trusted segmentation weights for Auto or Fast")
    p.add_argument(
        "--analysis-hz", type=float, default=12.0, help="mask sampling rate. Render always uses all source frames"
    )
    p.add_argument("--analysis-size", type=int, default=1024, help="segmentation width in pixels")
    p.add_argument("--batch", type=int, default=4, help="images in one inference batch")
    p.add_argument("--steps", type=int, help="Override the 3D training budget per region")
    p.add_argument(
        "--quality",
        choices=("auto", "fast", "standard", "refined", "detail"),
        default="auto",
        help="Auto reuses existing detailed geometry and builds missing sections with the faster fit.",
    )


def progress(fraction, message):
    print(f"PROGRESS {fraction:.5f} {message}", flush=True)


def context(rec, span, motion):
    """Include the camera groups used by the static survey, also at clip boundaries."""
    from .reconstruct import regions

    areas = list(regions(rec, motion, span))
    first = rec.clips[rec.segment[areas[0].support.start]].first
    last = rec.clips[rec.segment[areas[-1].support.stop - 1]]
    return range(first, last.first + len(last.lookup["front"]))


def outputs(args):
    targets = {"view.mp4": args.out.expanduser().absolute()}
    if args.compare:
        targets["pair.mp4"] = args.compare.expanduser().absolute()
    if any(p.suffix.lower() != ".mp4" for p in targets.values()):
        raise ValueError("use .mp4 output names")
    if len(set(str(p.resolve()).casefold() for p in targets.values())) != len(targets):
        raise ValueError("use different names for the chase movie and comparison")
    for p in [*targets.values(), targets["view.mp4"].with_suffix(".json"), targets["view.mp4"].with_suffix(".world")]:
        if p.exists() or p.is_symlink():
            raise ValueError(f"{p} already exists. Choose a new output name.")
        p.parent.mkdir(parents=True, exist_ok=True)
    return targets


def summary(rec, motion, tracks, span, chase):
    from dataclasses import asdict

    sel = slice(span.start, span.stop)
    times = rec.time[sel]
    gap = np.flatnonzero(np.diff(times) * float(rec.fps) > 1.5)
    views = []
    for clip in rec.clips:
        a, b = max(0, span.start - clip.first), min(span.stop - clip.first, len(clip.lookup["front"]))
        if b > a:
            views.append(
                {
                    camera: dict(matched=int((idx[a:b] >= 0).sum()), sync=clip.sync[camera])
                    for camera, idx in clip.lookup.items()
                }
            )
    return dict(
        first_frame=span.start,
        frames=len(span),
        fps=str(rec.fps),
        playback_seconds=len(span) / float(rec.fps),
        capture_span_seconds=float(times[-1] - times[0]),
        distance_m=float(np.ptp(motion.distance[sel])),
        cut_frames=np.flatnonzero(rec.cut[sel]).tolist(),
        camera_groups=views,
        gaps=[{"after": int(i), "step_seconds": float(times[i + 1] - times[i])} for i in gap],
        camera=asdict(chase),
        motion_source_recording=motion.sources,
        alignment_yaw_pitch_roll_deg_height_m=motion.align.tolist(),
        vehicles=[
            dict(
                id=t.uid,
                body=["sedan", "crossover", "pickup", "box", "bus", "van"][t.kind],
                dimensions_m=t.size.round(4).tolist(),
                views=sorted({h.camera for h in t.observations}),
                observations=len(t.observations),
                start=max(0, t.first - span.start),
                end=min(t.stop, span.stop) - span.start,
            )
            for t in tracks
        ],
        limits=(
            "Estimated camera poses, grades, paths and hidden surfaces. "
            "Training can miss or duplicate objects. Only supported vertical signal changes at stops are modelled."
        ),
    )


def validate(args):
    from ..render import resolve_size
    from .geometry import Chase

    if args.steps is None:
        args.steps = {"auto": 2380, "fast": 2380, "detail": 15400}.get(args.quality, 8800)
    elif args.quality == "auto":
        args.quality = "fast"
    if args.steps < 1:
        raise ValueError("choose a positive training step count")
    if args.batch < 1 or args.analysis_size < 128:
        raise ValueError("use a positive batch size and an analysis size of at least 128 px")
    if not (
        math.isfinite(args.start)
        and args.start >= 0
        and (args.duration is None or (math.isfinite(args.duration) and args.duration > 0))
        and math.isfinite(args.analysis_hz)
        and args.analysis_hz > 0
    ):
        raise ValueError("use a non-negative start, positive duration and positive analysis rate, all finite")
    size = resolve_size(args.size, "16:9")[0]
    if min(size) < 180 or max(size) > 7680:
        raise ValueError("choose a 16:9 size from 320x180 to 7680x4320")
    return Chase(*size)


def measure_cameras(rec, span, cache, weights, options):
    """Keep calibration independent of the trim and overlap it with camera analysis."""
    from . import detect, motion, poses

    cancel = Event()
    full = rec.span()
    with ThreadPoolExecutor(max_workers=1) as cpu:
        try:
            initial = cpu.submit(motion.estimate, rec, cache, full, cancel=cancel)
            # A trim after a full import must see the same observations. A
            # subset changes landmark rejection, pose fits and every cache
            # derived from them, even if the source recordings did not change.
            if span == full or detect.has_reference(
                rec, weights, cache, options["hz"], options["size"], fp16=options["fp16"]
            ):
                support = full
            else:
                support = context(rec, span, initial.result())
            aligned = None

            def front_ready(front):
                nonlocal aligned

                # The initial motion job precedes this one on the same thread.
                def align():
                    return poses.refine(rec, initial.result(), front, cache, cancel=cancel)

                aligned = cpu.submit(align)

            def status(fraction, camera):
                for task in (initial, aligned):
                    if task is not None and task.done():
                        task.result()
                progress(0.04 + 0.15 * fraction, "Measuring vehicles in " + camera.replace("_", " "))

            observations = detect.observe(
                rec, support, weights, cache, **options, front_ready=front_ready, progress=status
            )
            progress(0.19, "Aligning static landmarks")
            return aligned.result(), support, observations
        finally:
            cancel.set()


def run(args):
    started = time.monotonic()
    previous = started
    elapsed = {}

    def measured(name):
        nonlocal previous
        now = time.monotonic()
        elapsed[name] = round(now - previous, 3)
        print(f"TIMING {name} {elapsed[name]:.3f}s", flush=True)
        previous = now

    chase = validate(args)
    size = (chase.width, chase.height)
    import cv2

    from . import capture, detect, export, reconstruct, track_cache
    from .recording import Reader, open_recording

    cv2.setNumThreads(0)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise ValueError("install ffmpeg and ffprobe first")
    if not shutil.which(reconstruct.brush.path()):
        raise ValueError("install the 3D trainer with otrv setup-brush or set BRUSH")
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise ValueError(f"provide local segmentation weights via --weights ({weights.name} is missing)")
    model = capture.model_directory()
    targets = outputs(args)
    cache = args.cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    progress(0.0, "Synchronizing camera exposures")
    rec = open_recording(args.input, cache)
    span = rec.span(args.start, args.duration)
    progress(0.025, "Estimating the path from the recording")
    fast = args.quality in {"auto", "fast"}
    if args.quality == "auto" and detect.has_reference(rec, weights, cache, args.analysis_hz, args.analysis_size):
        fast = False
        print("Reusing the full precision vehicle analysis", flush=True)
    if fast and args.fast_weights:
        weights = args.fast_weights.expanduser().resolve()
        if not weights.is_file():
            raise ValueError(f"missing fast segmentation weights {weights.name}")
    fp16 = fast and args.device in ("mps", "mps:0") and weights.suffix == ".pt"
    options = dict(hz=args.analysis_hz, size=args.analysis_size, batch=args.batch, device=args.device, fp16=fp16)
    measured("import")
    path, support, observations = measure_cameras(rec, span, cache, weights, options)
    measured("camera_analysis")
    progress(0.20, "Matching vehicles across cameras")
    tracks = track_cache.solve(rec, path, observations, support, cache)
    tracks = [t for t in tracks if t.stop > span.start and t.first < span.stop]
    measured("tracking")
    report = summary(rec, path, tracks, span, chase)
    report["analysis"] = dict(weights_sha256=export.file_hash(weights), **options)
    report["seconds"] = elapsed
    report["ego_model"] = (
        {"name": "ModelY", "sha256": export.file_hash(model / "ModelY.glb")} if model else {"name": "builtin"}
    )
    print(f"{len(span)} frames • {len(tracks)} metric vehicle tracks • {len(report['gaps'])} exposure gaps", flush=True)
    comparison = None
    shapes = {"view.mp4": size}
    if args.compare:
        comparison = export.Comparison(rec.locate(span.start, "front")[0].size, chase)
        shapes["pair.mp4"] = comparison.shape
    step = max(1, round(float(rec.fps) * 10.0))
    parts = []

    def clock(i):
        done = i - span.start
        progress(0.84 + 0.15 * done / len(span), f"Rendering frame {done:,} of {len(span):,}")

    with ExitStack() as stack:
        destination = targets["view.mp4"].with_suffix(".world")
        temp = stack.enter_context(tempfile.TemporaryDirectory(dir=destination.parent))
        folder = Path(temp) / "scene"
        report["world"] = reconstruct.save(
            folder,
            rec,
            path,
            observations,
            tracks,
            span,
            cache,
            args.steps,
            args.analysis_hz,
            lambda f, c: progress(0.21 + 0.61 * f, c),
            quality=args.quality,
        )
        measured("reconstruction")
        progress(0.83, "Opening the saved 3D scene")
        opts = dict(options, steps=args.steps, world=export.scene_hash(folder))
        identity = export.export_key(rec, span, chase, weights, bool(args.compare), opts)
        root = cache / "renders" / identity
        root.mkdir(exist_ok=True, parents=True)
        render = None
        source = stack.enter_context(Reader()) if comparison else None
        for start in range(span.start, span.stop, step):
            segment = range(start, min(span.stop, start + step))
            part = f"part-{start:09d}"
            parts.append(part)
            if export._finished(root / part, shapes, rec.fps, len(segment)):
                clock(segment.stop)
                continue
            if render is None:
                render = stack.enter_context(capture.viewer(folder, size))
            export.write_part(root / part, shapes, rec, segment, render, span.start, source, comparison, clock)
        measured("render")
        progress(0.995, "Verifying the movies")
        report["world"]["scene_sha256"] = opts["world"]
        export.assemble(targets, parts, root, shapes, span, rec.fps, report, folder)
    print(f"TIMING total {time.monotonic() - started:.3f}s", flush=True)
    progress(1.0, "Ready")
    for p in targets.values():
        print(p, flush=True)
    print(destination / "Open Reality.command", flush=True)


def execute(args):
    try:
        run(args)
    except ImportError as e:
        if args.debug:
            raise
        raise SystemExit(f"reality requires the movers, quality and render extras ({e.name} is missing)") from e
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as e:
        if args.debug:
            raise
        raise SystemExit(f"reality: {e}") from e
