"""Reproject selected physical exposures onto one fixed texture per rigid track."""

from __future__ import annotations

import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import raster
from .detect import Observation
from .geometry import Lens, yaw
from .recording import Reader
from .surface_mesh import build
from .texture_material import finish


@dataclass
class Exposure:
    obs: Observation
    lens: Lens
    centre: np.ndarray
    angle: float
    quality: float
    azimuth: float
    image: np.ndarray | None = None
    scale: np.ndarray | None = None
    ambient: np.ndarray | None = None
    roof_only: bool = False
    wall_only: bool = False

    def load(self, frame, *, ambient=True):
        import cv2

        origin, _ = self.obs.xy()
        h, w = self.obs.mask().shape
        self.scale = np.array(frame.shape[1::-1]) / self.obs.shape
        x, y = np.round(origin * self.scale).astype(int)
        x1, y1 = np.round((origin + [w, h]) * self.scale).astype(int)
        self.image = frame[y:y1, x:x1].copy()
        if ambient:
            self.ambient = cv2.resize(frame[: frame.shape[0] // 3], (24, 12), interpolation=cv2.INTER_AREA)


def _wall_exposures(candidates, size):
    """Choose one extra view per cargo wall by resolvable panel area.

    The largest mask often shows only a corner. Project a lattice on the
    fitted wall and discount both out-of-frame and grazing samples.
    """
    wall = (
        np.stack(np.broadcast_arrays(0.5, np.linspace(0.42, 0.85, 5)[:, None], np.linspace(-0.435, 0.15, 21)), axis=-1)
        * size
    )
    best = {}
    for view in candidates:
        eye = yaw(view.lens.centre - view.centre, -view.angle)
        side = np.sign(eye[0])
        distance = abs(eye[0]) - 0.5 * size[0]
        if distance <= 0.1:
            continue
        points = wall * [side, 1, 1]
        incidence = distance / np.linalg.norm(points - eye, axis=2)
        obs = view.obs
        uv = view.lens.project(yaw(points, view.angle) + view.centre, obs.shape, extend=True)
        visible = np.all((uv > obs.box[:2] + 3) & (uv < obs.box[2:] - 3), axis=-1)
        if visible.mean() < 0.72:
            continue
        score = np.mean(visible * incidence) * view.lens.f * obs.shape[0]
        if side not in best or score > best[side][0]:
            best[side] = score, view
    return [view for _, view in best.values()]


def select(track, rig):
    """Select by area, viewpoint diversity and contour completeness, never frame number."""
    candidates = []
    for obs in track.observations:
        pose = track.pose(obs.index)
        if pose is None:
            continue
        centre, angle, _ = pose
        cam = rig[obs.camera]
        eye = yaw(cam.centre - centre, -angle)
        bearing = np.arctan2(eye[0], eye[2])
        w, h = obs.box[2:] - obs.box[:2]
        clipped = np.any(obs.box[:2] < 6) or np.any(obs.box[2:] > np.array(obs.shape) - 6)
        quality = np.sqrt(w * h) * (0.45 + 0.55 * obs.score) * (0.58 if clipped else 1.0)
        partial = getattr(track, "roof_only", False)
        if partial:
            # Favour the usual exposed cab over outliers that have absorbed
            # part of a crossing vehicle into the mask.
            quality *= np.exp(-18 * (h / w - 0.26) ** 2)
        candidates.append(Exposure(obs, cam, centre, angle, quality, bearing, roof_only=partial))
    if not candidates:
        return []
    chosen = []
    for view in sorted(candidates, key=lambda v: -v.quality):
        if chosen and any(np.cos(view.azimuth - c.azimuth) > 0.934 for c in chosen):
            continue
        chosen.append(view)
        if len(chosen) >= 7:
            break
    # A nearly axial view keeps graphics and plates on end panels coherent,
    # even when another lens caught a much larger but oblique exposure.
    for sign in (-1, 1):
        aligned = [v for v in candidates if sign * np.cos(v.azimuth) > 0.88]
        if aligned:
            anchor = max(aligned, key=lambda v: v.quality * np.cos(v.azimuth) ** 8)
            if all(anchor is not v for v in chosen):
                chosen.append(anchor)
    if track.kind == 3:
        for view in _wall_exposures(candidates, track.size):
            if all(view is not v for v in chosen):
                view.wall_only = True
                chosen.append(view)
    return chosen


def texture_path(cache, track, views, resolution):
    key = hashlib.sha256(f"traffic-v5/{track.kind}/{resolution}".encode())
    if track.kind == 3:
        key.update(b"/box-2")
    if track.kind == 2:
        key.update(b"/pickup-3")
    if getattr(track, "roof_only", False):
        key.update(b"/cab")
    key.update(np.asarray(track.size, dtype=np.float32).tobytes())
    for view, stream, local in views:
        o = view.obs
        cam = view.lens
        if view.wall_only:
            key.update(b"/wall")
        key.update(f"{stream.digest}/{local}/{o.camera}/{o.shape}".encode())
        key.update(o.mask_png)
        key.update(
            np.r_[
                view.centre,
                view.angle,
                o.box,
                o.score,
                cam.centre,
                cam.axes.ravel(),
                cam.f,
                cam.cx,
                cam.cy,
                cam.k1,
                cam.k2,
            ]
            .astype(np.float32)
            .tobytes()
        )
    return Path(cache) / "traffic" / (key.hexdigest() + ".png")


def prepare(rec, tracks, rig, cache, *, cancel=None):
    """Read each camera in time order once. Hold only tight selected crops until baking."""

    todo = []
    paths = {}
    pending = {}
    for t in tracks:
        if cancel is not None and cancel.is_set():
            raise KeyboardInterrupt
        views = []
        for exp in select(t, rig):
            stream, i = rec.locate(exp.obs.index, exp.obs.camera)
            if stream is not None and i >= 0:
                views.append((exp, stream, i))
        max_side = max((max(v.obs.box[2:] - v.obs.box[:2]) for v, _, _ in views), default=0)
        res = next(s for s in (112, 192, 320, 512, 768) if s >= min(max_side * 1.35, 768))
        # A vehicle between the chase rig and the car can cover a large
        # area of the image even if a wide rear camera only saw its nose.
        if t.kind == 2 and np.any(np.linalg.norm(t.centres[:, [0, 2]], axis=1) < 14):
            res = max(res, 512)
        path = texture_path(cache, t, views, res)
        paths[t.uid] = (path, res)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if not views:
            bake(t, [], res, path)
            continue
        pending[t.uid] = [len(views), [v for v, _, _ in views]]
        for view, stream, i in views:
            # Only the dominant exposure supplies the incident light estimate.
            todo.append((stream, i, view, t, view is views[0][0]))
    if todo:
        _prepare_atlases(todo, pending, paths, cancel=cancel)
    return paths


def _prepare_atlases(todo, pending, paths, *, cancel=None):
    """Overlap two independent camera decoders with one full-resolution bake.

    Never share a decoder between threads. Each worker fills only its own
    exposure crops. The caller collects them in the original selection order
    and owns the pending counts, native rasterizer and atomic cache writes.
    """
    ready = Queue(maxsize=12)
    stopped = Event()

    def publish(item):
        while not stopped.is_set():
            try:
                ready.put(item, timeout=0.1)
                return
            except Full:
                continue

    def decode(rows):
        try:
            with Reader() as reader:
                for stream, i, view, track, ambient in rows:
                    if stopped.is_set():
                        return
                    view.load(reader.frame(stream, i), ambient=ambient)
                    publish(track)
        except BaseException as error:
            publish(error)

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        todo.sort(key=lambda e: (e[0].path, e[1]))
        for _, group in groupby(todo, key=lambda e: e[0].path):
            pool.submit(decode, list(group))
        while pending:
            if cancel is not None and cancel.is_set():
                raise KeyboardInterrupt
            try:
                t = ready.get(timeout=0.1)
            except Empty:
                continue
            if isinstance(t, BaseException):
                raise t
            pending[t.uid][0] -= 1
            if not pending[t.uid][0]:
                views = pending.pop(t.uid)[1]
                path, res = paths[t.uid]
                bake(t, views, res, path)
                for v in views:
                    v.image = None
    finally:
        # A failed bake or Ctrl+C must also release producers waiting on a
        # full queue. Do not start another camera while unwinding.
        stopped.set()
        pool.shutdown(wait=True, cancel_futures=True)


def _bounds(mask):
    return np.column_stack([np.flatnonzero(mask.any(axis=axis))[[0, -1]] for axis in (0, 1)])


def _column_extents(mask, low, high):
    # Avoid transposing the entire sensor twice to find the two contour
    # points per column. Interpolate and smooth in full image coordinates.
    roi = mask[low[1] : high[1] + 1, low[0] : high[0] + 1]
    occupied = np.flatnonzero(roi.any(axis=0))
    x = np.arange(mask.shape[1])
    top = low[1] + roi.argmax(axis=0)
    bottom = high[1] - roi[::-1].argmax(axis=0)
    return [
        gaussian_filter1d(np.interp(x, low[0] + occupied, y[occupied]), max(0.7, len(occupied) * 0.019))
        for y in (top, bottom)
    ]


def correspondence(view, depth):
    """Align the silhouette first, then correct local height with smoothed contour residuals.

    Image boundaries are censoring edges. A truncated car must never be stretched into
    a whole side panel. Feet/roof variations are limited to preserve interior details.
    """
    obs = view.obs
    origin, _ = obs.xy()
    mask = obs.mask() > 0
    predicted = np.isfinite(depth)
    if not mask.any() or not predicted.any():
        return None
    size = np.array(obs.shape)
    low, high = _bounds(predicted)
    target0, target1 = _bounds(mask)
    ratio = np.clip((target1 - target0) / np.maximum(1, high - low), 0.70, 1.42)
    if getattr(view, "roof_only", False):
        # Only the top and the two ends of the cab were measured. Map the
        # roof at roughly unit scale and leave the occluded body unobserved.
        scale = np.clip(ratio[0] / 0.92, 0.85, 1.15)
        u = (np.arange(size[0]) - (low[0] + high[0]) / 2) * scale + (target0[0] + target1[0]) / 2
        return u, np.full_like(u, scale), np.full_like(u, target0[1] - low[1] * scale)
    a = np.where((origin + target0 < 7), 0.0, 1.0)
    b = np.where((origin + target1 > size - 7), 0.0, 1.0)
    ratio = np.where(a * b, ratio, 1.0)
    translation = ((target0 - low * ratio) * a + (target1 - high * ratio) * b) / np.maximum(1, a + b)
    translation = np.where(a + b, translation, -origin)
    u = translation[0] + np.arange(size[0]) * ratio[0]
    upper, lower = _column_extents(predicted, low, high)
    top, bottom = _column_extents(mask, target0, target1)
    height = np.maximum(3, lower - upper)
    du = np.interp(u, np.arange(len(top)), top) - (upper * ratio[1] + translation[1])
    dl = np.interp(u, np.arange(len(top)), bottom) - (lower * ratio[1] + translation[1])
    strength = np.minimum(0.11 + 0.30 * np.sin(view.azimuth) ** 2, np.maximum(0, (height - 4) / 28))
    du = np.clip(du, -0.135 * height, 0.135 * height) * a[1] * strength
    dl = np.clip(dl, -0.11 * height, 0.11 * height) * b[1] * strength
    slope = ratio[1] + (dl - du) / height
    offset = translation[1] + du - upper * (dl - du) / height
    return u, slope, offset


def _wheel_match(gray, centre, axes):
    """Match a perspective-normalized dark annulus. Allow dark alloy wheels too."""
    import cv2

    if np.linalg.norm(axes[1]) < 9 or abs(np.linalg.det(axes)) < 32:
        return None
    samples = 16
    x, y = np.meshgrid(np.arange(-44, 45) / samples, np.arange(-44, 45) / samples)
    grid = (np.stack([x, y], axis=-1) @ axes + centre).astype(np.float32)
    image = cv2.remap(gray, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Both a dark tire and a lighter metal hub must be present. The prior
    # penalises distant matches on bumpers and background cars.
    best = 0.26
    match = None
    for radius in (0.76, 0.88, 1.0, 1.12, 1.24):
        r = np.hypot(x[21:68, 21:68], y[21:68, 21:68]) / radius
        model = np.where(r < 0.61, 0.64, np.where(r < 1.035, -1, 0.45)).astype(np.float32)
        score = cv2.matchTemplate(image.astype(np.float32), model, cv2.TM_CCOEFF_NORMED)
        score -= 0.14 * x[23:66, 23:66] ** 2 + 0.23 * y[23:66, 23:66] ** 2 + 0.65 * (1 - radius) ** 2
        yi, xi = np.unravel_index(np.argmax(score), score.shape)
        if score[yi, xi] > best:
            best = score[yi, xi]
            shift = (np.array([xi, yi]) - 21) @ axes / samples
            match = (shift, radius, float(best))
    return match


def _align_hubs(view, mesh, coordinates, correction, texels, uv):
    """Constrain near-field silhouette alignment with the two observed wheel centres."""
    import cv2

    if abs(np.sin(view.azimuth)) < 0.42 or view.quality < 64:
        return
    u, slope, offset = correction
    gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    side = np.sign(np.sin(view.azimuth))
    # Tire disks are tangent to the broadside of the car.
    rim_x = (mesh.half_width - 0.025) * side
    radius = mesh.radius
    for axle in mesh.axles:
        points = np.array(
            [
                [rim_x, radius, axle],
                [rim_x, radius, axle + radius],
                [rim_x, radius, axle - radius],
                [rim_x, 2 * radius, axle],
                [rim_x, 0, axle],
            ],
            np.float32,
        )
        x, y, d = coordinates(points).T
        if d.min() < 0.15 or not 1 < x[0] < len(u) - 1:
            continue
        j = np.rint(x).astype(int).clip(0, len(u) - 1)
        p = np.column_stack([u[j] + (x - j) * (u[1] - u[0]), slope[j[0]] * y + offset[j[0]]])
        centre = p[0]
        axes = np.array([p[1] - p[2], p[3] - p[4]]) * 0.5
        fit = _wheel_match(gray, centre * view.scale, axes * view.scale)
        if fit is not None:
            shift, scale, _ = fit
            # A local radial basis correction keeps the roofline and the far
            # side of the car rigid while bringing the wheel wells into register.
            delta = texels[:, 2] - axle
            vertical = texels[:, 1] - radius
            influence = np.exp(-((delta / (radius * 2.7)) ** 2 + (vertical / (radius * 2)) ** 2))
            influence *= np.clip(abs(texels[:, 3]) * 2, 0, 1)
            uv += influence[:, None] * (shift / view.scale + (uv - centre) * (scale - 1))


def project(view, mesh, texels):
    """Reject self-occlusion, grazing views and uncertain mask boundaries."""
    import cv2

    obs = view.obs
    lens = view.lens
    size = obs.shape
    origin = yaw(lens.centre - view.centre, -view.angle).astype(np.float32)
    axes = yaw(lens.axes.T, -view.angle).T.astype(np.float32)

    def coordinates(xyz):
        vec = xyz - origin
        d = np.linalg.norm(vec, axis=1)
        x, y, z = (vec @ axes).T
        radius = np.maximum(1e-6, np.hypot(x, y))
        t = np.arctan2(radius, z)
        a = size[0] * lens.f * t * (1 + t * t * (lens.k1 + t * t * lens.k2)) / radius
        return np.column_stack(
            (x * a + size[0] * lens.cx, y * a + size[1] * lens.cy, np.where(z > 0.10, d, -1))
        ).astype(np.float32)

    depth = raster.depth(size, coordinates(mesh.xyz), mesh.faces)
    correction = correspondence(view, depth)
    if correction is None:
        return None
    u, slope, offset = correction
    towards = origin - texels[:, :3]
    incidence = np.einsum("ij,ij->i", towards, texels[:, 3:]) / np.maximum(0.05, np.linalg.norm(towards, axis=1))
    candidates = np.flatnonzero(incidence > 0.07)
    x, y, d = coordinates(texels[candidates, :3]).T
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < size[0]) & (iy < size[1]) & (d > 0.1)
    j = np.flatnonzero(ok)
    z = depth[iy[j], ix[j]]
    j = j[d[j] < z + 0.025 + 0.006 * d[j]]
    if not len(j):
        return None
    # cv2.remap caps each output axis at 32766, so use a compact 2D grid.
    ix = ix[j]
    uv = np.column_stack((u[ix] + (x[j] - ix) * (u[1] - u[0]), slope[ix] * y[j] + offset[ix])).astype(np.float32)
    if not view.roof_only:
        _align_hubs(view, mesh, coordinates, correction, texels[candidates[j]], uv)
    grid = np.pad(uv, ((0, (-len(uv)) % 512), (0, 0))).reshape(-1, 512, 2)
    mask = obs.mask()
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    feather = cv2.remap(distance, grid, None, cv2.INTER_LINEAR).reshape(-1)[: len(j)]
    feather = np.clip((feather - 0.45) / max(1.4, 0.025 * min(mask.shape)), 0, 1)
    pixels = cv2.remap(
        view.image,
        ((grid + 0.5) * view.scale - 0.5).astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1, 3)[: len(j)]
    k = candidates[j]
    strength = incidence[k] * feather
    return k, pixels, strength


def bake(track, views, res, path):
    import cv2

    mesh = build(track.kind, track.size, res)
    lookup = raster.unwrap(
        mesh.atlas_size, mesh.uv, mesh.faces[: mesh.body_faces], np.column_stack((mesh.xyz, mesh.normal))
    )
    rows, cols = np.nonzero(np.sum(lookup[:, :, 3:] ** 2, axis=-1) > 0.01)
    texels = lookup[rows, cols]
    # A sharp dominant exposure per patch. Tiny weights from neighbouring views
    # provide colour transitions without averaging mutually misregistered details.
    strongest = np.zeros(len(texels), np.float32)
    total = np.zeros(len(texels), np.float32)
    rgb = np.zeros((len(texels), 3), np.float32)
    anchors = [
        max(views, key=lambda v, sign=sign: v.quality * max(0, sign * np.cos(v.azimuth)) ** 8, default=None)
        for sign in (-1, 1)
    ]
    walls = {}
    if track.kind == 3:
        # Keep each flat cargo side in one photograph whenever its lettering
        # would otherwise span several partial, differently exposed images.
        wall = (texels[:, 1] > track.size[1] * 0.315) & (texels[:, 1] < track.size[1] * 0.95)
        wall &= (
            (texels[:, 2] < track.size[2] * 0.196) & (texels[:, 2] > -track.size[2] * 0.47) & (abs(texels[:, 3]) > 0.88)
        )
        side_count = max(1, np.count_nonzero(wall) * 0.5)
    for view in views:
        samples = project(view, mesh, texels)
        if samples is None:
            continue
        indices, color, strength = samples
        if view.roof_only:
            strength *= np.clip((texels[indices, 1] / track.size[1] - 0.64) / 0.07, 0, 1)
        if track.kind == 2:
            # Foreshortening at a long bed can stretch a sliver of grille
            # or taillight across its side. Keep the end panel itself.
            side = np.abs(texels[indices, 3]) > 0.72
            strength[side] *= np.clip((abs(np.sin(view.azimuth)) - 0.27) / 0.31, 0, 1)
        if track.kind == 3:
            side = np.sign(np.sin(view.azimuth))
            match = wall[indices] & (strength > 0.088) & (texels[indices, 3] * side > 0)
            coverage = match.sum() / side_count
            if coverage > 0.70 and strength[match].mean() > 0.19:
                score = coverage * np.sqrt(strength[match].mean() * view.lens.f * view.obs.shape[0])
                if side not in walls or score > walls[side][0]:
                    walls[side] = (score, indices[match], color[match])
            if view.wall_only:
                continue
        strongest[indices] = np.maximum(strongest[indices], strength)
        quality = (view.quality / views[0].quality) ** 0.35
        weight = (strength * quality) ** 8
        for sign, anchor in zip((-1, 1), anchors, strict=True):
            if view is anchor and sign * np.cos(view.azimuth) > 0.84:
                aligned = texels[indices, 5] * sign
                weight *= 1 + 230 * np.clip((aligned - 0.45) * 2, 0, 1)
        rgb[indices] += color * weight[:, None]
        total[indices] += weight
    rgb /= np.maximum(1e-15, total)[:, None]
    for _, idx, photo in walls.values():
        rgb[idx] = photo
        strongest[idx] = 1
    texture = finish(mesh, track, views, rows, cols, texels, rgb, strongest, walls)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmpfile = Path(tmp) / "atlas.png"
        if not cv2.imwrite(str(tmpfile), texture, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError("could not write traffic texture")
        tmpfile.replace(path)
