"""Train overlapping metric regions, then give each static feature one spatial owner."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from .. import brush, densify, recon
from . import (
    bundle,
    capture,
    contrast,
    detail,
    geometry,
    landmarks,
    lights,
    quick,
    seeding,
    signs,
    survey,
    terrain,
    vehicles,
    verge,
    world,
)
from .export import file_hash


@dataclass(frozen=True)
class Region:
    group: int
    core: range
    support: range
    bounds: tuple[float, float]


def regions(rec, motion, span, length=245.0, overlap=65.0, reach=508.0):
    """Keep the same route-fixed owners as the full drive, including distant trees.

    The player can see 425 m plus the chase offset, the streaming hysteresis and
    the footprint of a large Gaussian. Match its full loading margin on a trim.
    """
    d = motion.distance
    group = 0
    for start, end in rec.groups():
        if start >= span.stop or end <= span.start:
            continue
        a, b = max(start, span.start), min(end, span.stop)
        arc = d[start:end]
        n = max(1, round(float(arc[-1] - arc[0]) / length))
        cuts = np.linspace(arc[0], arc[-1], n + 1)
        idx = np.searchsorted(arc, cuts) + start
        idx[-1] = end
        for k in range(n):
            first, last = map(int, idx[k : k + 2])
            if first == last or d[first] > d[b - 1] + reach or d[last - 1] < d[a] - reach:
                continue
            lo = int(np.searchsorted(arc, d[first] - overlap) + start)
            hi = int(np.searchsorted(arc, d[last - 1] + overlap, side="right") + start)
            bounds = (-math.inf if k == 0 else float(cuts[k]), math.inf if k == n - 1 else float(cuts[k + 1]))
            yield Region(group, range(first, last), range(lo, hi), bounds)
        group += 1


class Depth:
    """Load the estimator lazily so replaying a cached job needs no inference."""

    net = None

    def __call__(self, shot, bgr):
        import cv2
        from PIL import Image

        if self.net is None:
            self.net = densify.DepthModel()
        d = self.net(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return cv2.resize(d, (shot.lens.width // 2, shot.lens.height // 2), interpolation=cv2.INTER_AREA)


def training_options(steps, quality):
    if quality == "fast":
        return [
            "--max-resolution",
            "1664",
            "--max-splats",
            "875000",
            "--sh-degree",
            "0",
            "--mean-noise-weight",
            "2",
            "--refine-every",
            str(max(35, steps // 34)),
            "--growth-select-fraction",
            "0.20",
            "--growth-stop-iter",
            str(max(1, round(steps * 0.70))),
            "--lr-mean",
            "0.0000067",
            "--lr-mean-end",
            "0.00000052",
            "--lr-coeffs-dc",
            "0.0066",
            "--lr-scale",
            "0.021",
            "--lr-scale-end",
            "0.006",
            "--lr-rotation",
            "0.004",
            "--lr-opac",
            "0.037",
            "--ssim-weight",
            "0.39",
            "--scale-loss-weight",
            "0.00000038",
        ]
    if quality == "detail":
        return [
            "--max-resolution",
            "2384",
            "--max-splats",
            "1480000",
            "--sh-degree",
            "0",
            "--mean-noise-weight",
            "2",
            "--refine-every",
            "220",
            "--growth-select-fraction",
            "0.15",
            "--lr-mean",
            "0.000004",
            "--lr-mean-end",
            "0.00000032",
            "--scale-loss-weight",
            "0.00000048",
            "--growth-stop-iter",
            str(max(1, round(steps * 0.79))),
            "--ssim-weight",
            "0.35",
        ]
    if quality == "refined":
        return [
            "--max-splats",
            "960000",
            "--sh-degree",
            "0",
            "--mean-noise-weight",
            "3",
            "--refine-every",
            "190",
            "--growth-select-fraction",
            "0.117",
            "--lr-mean",
            "0.000005",
            "--lr-mean-end",
            "0.0000004",
            "--scale-loss-weight",
            "0.00000038",
            "--growth-stop-iter",
            str(max(1, round(steps * 9 / 11))),
            "--ssim-weight",
            "0.28",
        ]
    return [
        "--max-splats",
        "860000",
        "--sh-degree",
        "1",
        "--mean-noise-weight",
        "8",
        "--refine-every",
        "190",
        "--growth-select-fraction",
        "0.095",
        "--lr-mean",
        "0.000009",
        "--lr-mean-end",
        "0.0000006",
        "--scale-loss-weight",
        "0.00000015",
    ]


def train(exe, folder, steps, quality="standard", *, survey_dir=None):
    """Train in a fresh directory, with no mutable state left by a previous region."""
    dest = folder / "trained"
    dest.mkdir()
    args = [
        exe,
        str(survey_dir or folder / "capture"),
        "--total-steps",
        str(steps),
        "--export-path",
        str(dest.resolve()),
        "--export-every",
        str(steps),
        "--export-name",
        "stage_{iter}.ply",
        "--seed",
        "42",
        *training_options(steps, quality),
    ]
    actual, dropped = brush.adapt_args(args, brush.cli_flags(exe))
    if dropped:
        print("Unavailable training options:", ", ".join(dropped), flush=True)
    recon.run_brush(actual)
    result = dest / f"stage_{steps}.ply"
    if not result.is_file():
        raise RuntimeError(f"3D training did not reach step {steps}")
    return result


def builder_key(rec, motion, observations, exe, steps, hz, quality="standard"):
    if quality not in ("standard", "refined", "detail", "fast"):
        raise ValueError(f"unknown reconstruction quality {quality!r}")
    key = hashlib.sha256()
    for module in (survey, landmarks, densify):
        key.update(Path(module.__file__).read_bytes())
    if quality in ("refined", "detail", "fast"):
        key.update(b"adjusted-survey-v2")
        key.update(repr(training_options(steps, quality)).encode())
        for module in (bundle, contrast, geometry, seeding):
            key.update(Path(module.__file__).read_bytes())
    if quality in ("detail", "fast"):
        key.update(Path(detail.__file__).read_bytes())
    if quality == "fast":
        key.update(Path(quick.__file__).read_bytes())
    # Changing the playback UI or encoder never invalidates expensive training.
    key.update(repr(("multi-view-v1", file_hash(Path(exe)), steps, hz, densify.MODEL_ID, survey.MOUNT)).encode())
    return _inputs(key, rec, motion, observations)


def terrain_key(rec, motion, observations):
    """Re-use measured pavement across changes to the sky, shadows or trainer."""
    key = hashlib.sha256(b"road-xyz-uv-u32-v1")
    for module in (terrain, geometry):
        key.update(Path(module.__file__).read_bytes())
    native = Path(terrain.__file__).with_name("road_kernels.cpp")
    if native.is_file():
        key.update(native.read_bytes())
    key.update(rec.time.tobytes())
    key.update(motion.angle.tobytes())
    key.update(str(rec.fps).encode())
    return _inputs(key, rec, motion, observations)


def _inputs(key, rec, motion, observations):
    for clip in rec.clips:
        key.update(clip.stamp.encode())
        for name, stream in sorted(clip.streams.items()):
            key.update((name + stream.digest).encode())
            key.update(clip.lookup[name].tobytes())
    for array in (motion.pos, motion.basis, motion.distance, motion.align, rec.cut):
        key.update(array.tobytes())
    for item in observations:
        key.update(f"{item.camera}/{item.index}/{item.shape}".encode())
        key.update(item.box.tobytes())
        key.update(item.mask_png)
    return key.hexdigest()


def _tiles(directory):
    """Validate the payload as well as its completion marker before reuse."""
    try:
        rows = json.loads((directory / "tiles.json").read_text())
        if not isinstance(rows, list) or not rows:
            return None
        for i, row in enumerate(rows):
            mesh = directory / f"{i}.mesh"
            texture = directory / f"{i}.jpg"
            n, m = row["vertices"], row["indices"]
            if not isinstance(n, int) or not isinstance(m, int) or min(n, m) < 1:
                return None
            if mesh.stat().st_size != 20 * n + 4 * m or m % 3 or mesh.is_symlink() or texture.is_symlink():
                return None
            if file_hash(mesh) != row["mesh_sha256"] or file_hash(texture) != row["texture_sha256"]:
                return None
        return rows
    except (OSError, KeyError, TypeError, ValueError):
        return None


def road_tiles(directory, folder, prefix, build):
    """Keep immutable tile pairs and publish the index last, even across a Ctrl+C."""
    directory.mkdir(exist_ok=True, parents=True)
    rows = _tiles(directory)
    if rows is None:
        rows = []
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            stage = Path(tmp)
            for i, tile in enumerate(build()):
                data = world.road(stage, str(i), tile)
                mesh, texture = stage / data["mesh"], stage / data["texture"]
                rows.append(
                    dict(
                        vertices=data["vertices"],
                        indices=data["indices"],
                        mesh_sha256=file_hash(mesh),
                        texture_sha256=file_hash(texture),
                    )
                )
                for src in (mesh, texture):
                    src.replace(directory / src.name)
            manifest = stage / "tiles.json"
            manifest.write_text(json.dumps(rows, separators=(",", ":")))
            manifest.replace(directory / manifest.name)
    for i, row in enumerate(rows):
        mesh, texture = f"{prefix}-{i}.mesh", f"{prefix}-{i}.jpg"
        shutil.copyfile(directory / f"{i}.mesh", folder / mesh)
        shutil.copyfile(directory / f"{i}.jpg", folder / texture)
        yield dict(mesh=mesh, texture=texture, vertices=row["vertices"], indices=row["indices"])


def read_checkpoint(cache):
    try:
        meta = json.loads((cache / "survey.json").read_text())
        model = cache / "model.ply"
        if model.is_file() and meta["sha256"] == file_hash(model):
            return model, meta
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def prepare(local, rec, motion, masks, region, network, hz, notify, quality):
    """Build the observed metric training dataset independently of the GPU trainer."""
    if quality == "fast":
        return quick.prepare(local, rec, motion, masks, region, network, hz, notify)
    interval = region.support
    origin = motion.pos[(region.core.start + region.core.stop) // 2]
    notify("Aligning the camera views")
    shots, sky = survey.gather(local, rec, motion, masks, interval, origin, step=hz, stride=2.15)
    if not shots:
        raise ValueError("no usable static views in this section of the recording")
    adjusted = False
    refined = quality in ("refined", "detail")
    if refined:
        notify("Checking the camera alignment against held-out landmarks")
        corrected = bundle.refine(local, shots)
        adjusted = corrected is not shots
        shots = corrected
    notify("Estimating 3D landmarks")
    seed = seeding.seeded if refined else landmarks.seeded
    xyz, rgb = seed(local, shots, motion, origin, network)
    if len(xyz) < 8:
        raise ValueError("insufficient visible static detail for 3D reconstruction")
    white = None
    if quality == "detail":
        notify("Sampling the original exposures at high resolution")
        white = contrast.reference(sky)
        shots = detail.resume_views(local, shots, rec, motion, masks, white)
        if white is not None:
            rgb = contrast.encode(rgb, white)
            white = white.tolist()
    elif quality == "refined":
        notify("Measuring clear sky and separating it from foreground detail")
        rgb, white = contrast.condition(local, shots, sky, rgb, rec, motion, masks)
    landmarks.write(local, xyz, rgb)
    return dict(
        views={name: len(v) for name, v in shots.items()},
        landmarks=len(xyz),
        adjusted=adjusted,
        white=white,
        origin=origin.tolist(),
        sky=np.median(sky, axis=0).tolist() if len(sky) else None,
    )


def fit_region(local, dest, meta, exe, steps, notify, quality):
    """Publish only a trained model and matching manifest. Keep any earlier checkpoint on failure."""
    notify(f"Training 3D scenery from {sum(meta['views'].values())} views")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        result = train(exe, folder, steps, quality, survey_dir=local)
        meta = dict(meta, sha256=file_hash(result))
        manifest = folder / "survey.json"
        manifest.write_text(json.dumps(meta))
        result.replace(dest / "model.ply")
        manifest.replace(dest / "survey.json")
    return dest / "model.ply", meta


def reconstruct(cache, rec, motion, masks, region, network, exe, steps, hz, notify, quality="standard"):
    interval = region.support
    dest = cache / f"{interval.start}-{interval.stop}"
    found = read_checkpoint(dest)
    if found:
        notify("Loading saved geometry")
        return found
    if shutil.disk_usage(cache).free < 2 * 1024**3:
        raise OSError("less than 2 GiB available for the next 3D region")
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        local = folder / "capture"
        meta = prepare(local, rec, motion, masks, region, network, hz, notify, quality)
        return fit_region(local, dest, meta, exe, steps, notify, quality)


def group_panels(panels, rec, span):
    """Map the source exposure to the same contiguous trip as its scene tiles.

    A texture may come from just outside a trimmed replay. Compare against
    the full extent of each intersecting trip, even when the trim starts midway.
    """
    groups = [(a, b) for a, b in rec.groups() if a < span.stop and b > span.start]
    return [
        dict(panel, group=i)
        for panel in panels
        for i, (start, end) in enumerate(groups)
        if start <= panel["frame"] < end
    ]


def sources(cache, rec, motion, observations, exe, steps, hz, quality):
    """Prefer completed higher-detail regions only in automatic mode.

    Every candidate uses the exact input cameras, calibration, masks, trainer
    and fit settings. Explicit quality or step overrides always stand alone.
    """
    choices = [(quality, steps)]
    if quality == "auto":
        choices = [("detail", 15400), ("refined", 8800), ("standard", 8800), ("fast", steps)]
    return [(cache / "geometry" / builder_key(rec, motion, observations, exe, n, hz, q), q, n) for q, n in choices]


def select_source(choices, region):
    name = f"{region.support.start}-{region.support.stop}"
    for root, q, n in choices[:-1]:
        if read_checkpoint(root / name):
            return root, q, n
    return choices[-1]


def _surface(folder, rec, motion, observations, tracks, span, cache, work, pavement, cancel):
    """Road, verge and wheel contacts share vertical coordinates, so keep them ordered."""
    roads = []
    relief = verge.Relief()
    for k, item in enumerate(work):
        if cancel.is_set():
            raise KeyboardInterrupt
        start, stop = item.core.start, item.core.stop

        def build_terrain(lo=start, hi=stop):
            return terrain.build(rec, motion, observations, lo, hi, cache, workers=2, cancel=cancel)

        rows = list(road_tiles(pavement / f"{start}-{stop}", folder, f"terrain-{k}", build_terrain))
        for row in verge.enhance(
            folder,
            rec,
            motion,
            observations,
            item.core,
            rows,
            cache,
            relief=relief,
            terrain_key=pavement.name,
            workers=2,
            cancel=cancel,
        ):
            roads.append(
                dict(row, group=item.group, a=float(motion.distance[start]), b=float(motion.distance[stop - 1]))
            )
    actors = vehicles.write(folder, rec, motion, tracks, span, cache, relief=relief, cancel=cancel)
    return roads, actors


def _plan(choices, item, rec, motion, masks, network, hz, stage, cancel):
    """A single CPU producer stays at most one region ahead of the GPU."""
    if cancel.is_set():
        raise KeyboardInterrupt
    root, mode, steps = select_source(choices, item)
    dest = root / f"{item.support.start}-{item.support.stop}"
    saved = read_checkpoint(dest)
    if saved is not None:
        return mode, steps, dest, saved, None
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise OSError("less than 2 GiB available for the next 3D region")
    if mode != "fast":
        return mode, steps, dest, None, None
    location = stage / dest.name
    meta = quick.prepare(location, rec, motion, masks, item, network, hz, lambda s: print(s, flush=True), cancel=cancel)
    return mode, steps, dest, None, (location, meta)


def _pack(k, item, model, meta, folder, motion, signals, panels, mode, budget):
    block = world.cloud(
        folder,
        f"cloud-{k}",
        model,
        np.asarray(meta["origin"]),
        motion,
        item.support,
        item.bounds,
        signals=signals,
        panels=[p for p in panels if p["group"] == item.group],
        white=meta.get("white"),
    )
    row = dict(
        start=item.core.start,
        stop=item.core.stop,
        quality=mode,
        training_steps=budget,
        views=meta["views"],
        landmarks=meta["landmarks"],
        adjusted=meta.get("adjusted", False),
        daylight_reference=meta.get("white"),
        gaussians=block["count"] if block else 0,
    )
    return row, dict(block, group=item.group) if block else None


def save(folder, rec, motion, observations, tracks, span, cache, steps, hz, progress, *, quality="standard"):
    """Build the whole persistent scene before opening a playback camera."""
    folder.mkdir(exist_ok=True, parents=True)
    exe = shutil.which(brush.path())
    if not exe:
        raise ValueError("the 3D trainer is missing. Run otrv setup-brush or set BRUSH")
    masks = survey.Masks(observations)
    network = Depth()
    choices = sources(cache, rec, motion, observations, exe, steps, hz, quality)
    pavement = cache / "terrain" / terrain_key(rec, motion, observations)
    choices[-1][0].mkdir(exist_ok=True, parents=True)
    work = list(regions(rec, motion, span))
    progress(0, "Measuring signal changes")
    signals = lights.measure(rec, motion, observations, span, cache)
    progress(0, "Reconstructing signs from close views")
    observed = range(work[0].support.start, work[-1].support.stop)
    stop = Event()
    info, clouds, sky = [], [], []

    def measure():
        return group_panels(
            signs.build(folder, rec, motion, observations, observed, cache, workers=2, cancel=stop), rec, span
        )

    # Fit one region on the GPU at a time. While it runs, decode at most one
    # more region and pack completed models in order. The latter waits for sign
    # measurements so it can remove duplicate Gaussians underneath each panel.
    with (
        tempfile.TemporaryDirectory(dir=choices[-1][0]) as staging,
        ThreadPoolExecutor(max_workers=3) as cpu,
        ThreadPoolExecutor(max_workers=1) as packing,
    ):

        def plan(item):
            return cpu.submit(_plan, choices, item, rec, motion, masks, network, hz, Path(staging), stop)

        def pack(k, item, model, meta, mode, budget):
            if stop.is_set():
                raise KeyboardInterrupt
            return _pack(k, item, model, meta, folder, motion, signals, measured.result(), mode, budget)

        try:
            measured = cpu.submit(measure)
            surface = cpu.submit(_surface, folder, rec, motion, observations, tracks, span, cache, work, pavement, stop)
            planned = plan(work[0])
            packed = []
            for k, item in enumerate(work):

                def notify(message, index=k):
                    progress(index / len(work), f"Region {index + 1}/{len(work)} • {message}")

                notify("Preparing camera views")
                mode, budget, dest, saved, survey_data = planned.result()
                for other in (measured, surface, *packed[-1:]):
                    if other.done():
                        other.result()
                if k + 1 < len(work):
                    planned = plan(work[k + 1])
                if saved is not None:
                    notify("Loading saved geometry")
                    model, meta = saved
                elif survey_data is not None:
                    local, meta = survey_data
                    dest.mkdir(parents=True, exist_ok=True)
                    model, meta = fit_region(local, dest, meta, exe, budget, notify, mode)
                    shutil.rmtree(local)
                else:
                    model, meta = reconstruct(
                        dest.parent, rec, motion, masks, item, network, exe, budget, hz, notify, mode
                    )
                if meta["sky"] is not None:
                    sky.append(meta["sky"])
                packed.append(packing.submit(pack, k, item, model, meta, mode, budget))
            progress(0.99, "Finishing road surfaces, signs and traffic")
            panels = measured.result()
            roads, actors = surface.result()
            for done in packed:
                row, block = done.result()
                info.append(row)
                if block:
                    clouds.append(block)
        finally:
            stop.set()
            for pool in (packing, cpu):
                pool.shutdown(wait=True, cancel_futures=True)
    if not roads or not clouds:
        raise ValueError("no static 3D geometry survived reconstruction")
    progress(1, "Saving the 3D scene")
    colour = np.median(sky, axis=0) if sky else [102, 121, 139]
    world.manifest(folder, rec, motion, span, roads, clouds, actors, colour, signals, panels)
    capture.install(folder)
    return dict(
        regions=info,
        quality=quality,
        training_steps_per_region=steps if quality != "auto" else None,
        road_tiles=len(roads),
        clouds=len(clouds),
        gaussians=sum(block["count"] for block in clouds),
        vehicles=len(actors["tracks"]),
        changing_signals=len(signals),
        road_signs=len(panels),
    )
