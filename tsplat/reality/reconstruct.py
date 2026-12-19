"""Train overlapping metric regions, then give each static feature one spatial owner."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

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
    if quality not in ("standard", "refined", "detail"):
        raise ValueError(f"unknown reconstruction quality {quality!r}")
    key = hashlib.sha256()
    for module in (survey, landmarks, densify):
        key.update(Path(module.__file__).read_bytes())
    if quality in ("refined", "detail"):
        key.update(b"adjusted-survey-v2")
        key.update(repr(training_options(steps, quality)).encode())
        for module in (bundle, contrast, geometry, seeding):
            key.update(Path(module.__file__).read_bytes())
    if quality == "detail":
        key.update(Path(detail.__file__).read_bytes())
    # Changing the playback UI or encoder never invalidates expensive training.
    key.update(repr(("multi-view-v1", file_hash(Path(exe)), steps, hz, densify.MODEL_ID, survey.MOUNT)).encode())
    return _inputs(key, rec, motion, observations)


def terrain_key(rec, motion, observations):
    """Re-use measured pavement across changes to the sky, shadows or trainer."""
    key = hashlib.sha256(b"road-xyz-uv-u32-v1")
    for module in (terrain, geometry):
        key.update(Path(module.__file__).read_bytes())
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


def save(folder, rec, motion, observations, tracks, span, cache, steps, hz, progress, *, quality="standard"):
    """Build the whole persistent scene before opening a playback camera."""
    folder.mkdir(exist_ok=True, parents=True)
    exe = shutil.which(brush.path())
    if not exe:
        raise ValueError("the 3D trainer is missing. Run otrv setup-brush or set BRUSH")
    masks = survey.Masks(observations)
    network = Depth()
    root = cache / "geometry" / builder_key(rec, motion, observations, exe, steps, hz, quality)
    pavement = cache / "terrain" / terrain_key(rec, motion, observations)
    root.mkdir(exist_ok=True, parents=True)
    work = list(regions(rec, motion, span))
    progress(0, "Measuring signal changes")
    signals = lights.measure(rec, motion, observations, span, cache)
    progress(0, "Reconstructing signs from close views")
    observed = range(work[0].support.start, work[-1].support.stop)
    panels = group_panels(signs.build(folder, rec, motion, observations, observed, cache), rec, span)
    relief = verge.Relief()
    info, clouds, roads, sky = [], [], [], []
    for k, item in enumerate(work):

        def notify(message, index=k):
            progress(index / len(work), f"Region {index + 1}/{len(work)} • {message}")

        model, meta = reconstruct(root, rec, motion, masks, item, network, exe, steps, hz, notify, quality)
        if meta["sky"] is not None:
            sky.append(meta["sky"])
        notify("Preparing fixed scenery")
        block = world.cloud(
            folder,
            f"cloud-{k}",
            model,
            np.asarray(meta["origin"]),
            motion,
            item.support,
            item.bounds,
            signals=signals,
            panels=[panel for panel in panels if panel["group"] == item.group],
            white=meta.get("white"),
        )
        if block:
            clouds.append(dict(block, group=item.group))
        notify("Preparing road textures")
        start, stop = item.core.start, item.core.stop

        def build_terrain(lo=start, hi=stop):
            return terrain.build(rec, motion, observations, lo, hi, cache)

        rows = list(road_tiles(pavement / f"{start}-{stop}", folder, f"terrain-{k}", build_terrain))
        notify("Estimating roadside height and texture")
        for row in verge.enhance(
            folder, rec, motion, observations, item.core, rows, cache, relief=relief, terrain_key=pavement.name
        ):
            roads.append(
                dict(row, group=item.group, a=float(motion.distance[start]), b=float(motion.distance[stop - 1]))
            )
        info.append(
            dict(
                start=start,
                stop=stop,
                views=meta["views"],
                landmarks=meta["landmarks"],
                adjusted=meta.get("adjusted", False),
                daylight_reference=meta.get("white"),
                gaussians=block["count"] if block else 0,
            )
        )
    if not roads or not clouds:
        raise ValueError("no static 3D geometry survived reconstruction")
    progress(1, "Placing traffic on the road")
    actors = vehicles.write(folder, rec, motion, tracks, span, cache, relief=relief)
    colour = np.median(sky, axis=0) if sky else [102, 121, 139]
    world.manifest(folder, rec, motion, span, roads, clouds, actors, colour, signals, panels)
    capture.install(folder)
    return dict(
        regions=info,
        quality=quality,
        training_steps_per_region=steps,
        road_tiles=len(roads),
        clouds=len(clouds),
        gaussians=sum(block["count"] for block in clouds),
        vehicles=len(actors["tracks"]),
        changing_signals=len(signals),
        road_signs=len(panels),
    )
