"""Reconstruct the roadside strip in physical metres from a moving side camera.

At grazing incidence a 40 cm height error can move an opposite lane by several
metres. Estimate relief by sweeping candidate elevations along the surveyed
route. Use all valid pairs of observations of a patch without retaining the
frames. The height field and a second pass for colour are independent of any
playback camera. The driven lanes and the cached base terrain remain untouched.

This is a low, continuous surface model. It cannot represent bridges over other
roads or see through a hedge. Where the ground is occluded prefer neighbouring
verified ground colour, and retain the original tile if parallax is inadequate.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import terrain
from .export import file_hash
from .geometry import lenses, yaw
from .recording import Reader

_PITCH = 1.65  # camera spacing in metres, tied to the start of the drive
_HEIGHTS = np.arange(-36, 21, dtype="f") * 0.05
_SCALE = 4  # projection lattice samples per metre
_DETAIL = 4  # samples per projection cell in the colour pass
_MIN = 4
_MAX = 24


class Relief:
    """Optional wheel-contact lookup. Returns additive metres above terrain._Road."""

    def __init__(self):
        self._sections = []

    def __call__(self, first, s, lateral):
        s, lateral = np.broadcast_arrays(s, lateral)
        result = np.zeros_like(s, dtype=float)
        for group, rows, offsets, width in self._sections:
            if first != group:
                continue
            select = (s >= rows[0]) & (s <= rows[-1])
            if not np.any(select):
                continue
            pos, x = s[select], lateral[select]
            right = np.searchsorted(rows, pos).clip(1, len(rows) - 1)

            def cross(k, width=width, x=x, offsets=offsets):
                # The inside of a tight bend can be narrower than the normal mesh.
                edge = width[k, (x > 0).astype(int)]
                u = np.maximum(0, abs(x) - 6) * 18 / np.maximum(0.01, edge - 6)
                col = (_MAX + np.sign(x) * (np.minimum(abs(x), 6) + u)).clip(0, 2 * _MAX)
                left = np.minimum(col.astype(int), 2 * _MAX - 1)
                return offsets[k, left] + (col - left) * (offsets[k, left + 1] - offsets[k, left])

            t = (pos - rows[right - 1]) / (rows[right] - rows[right - 1])
            result[select] = cross(right - 1) * (1 - t) + cross(right) * t
        return result


@dataclass
class _Surface:
    s: np.ndarray
    x: np.ndarray
    height: np.ndarray
    support: np.ndarray

    def sample(self, s, x):
        return _sample(self.height, self.s, self.x, s, x)


def _sample(field, rows, cols, s, x):
    import cv2

    u = ((x - cols[0]) / (cols[1] - cols[0])).astype("f")
    v = ((s - rows[0]) / (rows[1] - rows[0])).astype("f")
    return cv2.remap(field, *np.meshgrid(u, v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _views(rec, road, name, s):
    d = road.distance
    lo = max(0, int(np.floor((s[0] - 30 - d[0]) / _PITCH)))
    hi = min(
        int(np.ceil((d[-1] - d[0]) / _PITCH)),
        int(np.ceil((s[-1] + 30 - d[0]) / _PITCH)),
    )
    ids = np.unique(np.searchsorted(d, d[0] + np.arange(lo, hi + 1) * _PITCH).clip(0, len(d) - 1))
    result = []
    for k in ids:
        j = road.ids[k]
        stream, index = rec.locate(j, name)
        if stream is None or index < 0:
            continue
        if result and result[-1][1] is stream and result[-1][2] == index:
            continue
        result.append((j, stream, index))
    return result


def _visible(masks, camera, j, size):
    """Mask a whole sensor so all hypotheses use the same occlusion boundaries."""
    import cv2

    w, h = size
    valid = np.ones((h, w), "uint8")
    valid[: round(0.19 * h)] = valid[round(0.93 * h) :] = 0
    valid[:, : round(0.045 * w)] = valid[:, round(0.955 * w) :] = 0
    directions = set()
    for delta in sorted(range(-masks.radius, masks.radius + 1), key=abs):
        direction = np.sign(delta)
        obs = masks.frames.get((j + delta, camera))
        if not obs or direction in directions or abs(masks.rec.time[j + delta] - masks.rec.time[j]) > 0.09:
            continue
        for item in obs:
            x, y, r, b = item.box * np.tile(np.asarray(size) / item.shape, 2)
            margin = max(0.006 * w, 0.10 * max(r - x, b - y)) + abs(delta) * 0.008 * w
            low = int(b + margin + (b - y) * 0.27)
            cv2.rectangle(valid, (int(x - margin), int(y - margin)), (int(r + margin), low), 0, -1)
        if delta == 0:
            break
        directions.add(direction)
    return valid


def _projections(grid, motion, j, lens, size):
    """Quadratic vertical interpolation avoids re-evaluating the fisheye at every height."""
    delta = grid - motion.pos[j]
    basis = getattr(motion, "basis", None)
    if basis is None:
        local = yaw(delta, -motion.angle[j])
        up = np.array([0, 1, 0])
    else:
        local = delta @ basis[j]
        up = basis[j, 1]
    uv = lens.project(local, size, extend=True)
    high = lens.project(local + up, size, extend=True)
    low = lens.project(local - up, size, extend=True)
    t = ((high - low) * 0.5).astype("f")
    q = ((high + low) * 0.5 - uv).astype("f")
    uv[((local - lens.centre) @ lens.axes)[..., 2] < 0.6] = -1e4
    uv = uv.astype("f")
    if (native := terrain._native()) is not None:
        coords = np.empty((len(_HEIGHTS), *uv.shape), "f")
        native.project(
            coords.ctypes.data,
            uv.ctypes.data,
            terrain._ptr(t, np.float32, uv.shape),
            terrain._ptr(q, np.float32, uv.shape),
            _HEIGHTS.ctypes.data,
            len(_HEIGHTS),
            uv.size,
        )
        return coords
    h = _HEIGHTS[:, None, None, None]
    return uv + h * (t + h * q)


def _sweep(road, masks, name, lens, views, grid, s, cancel=None):
    """Average pairwise agreement of high-pass contrasts at each candidate height."""
    import cv2

    shape = (len(_HEIGHTS), *grid.shape[:2])
    count = np.zeros(shape, "f")
    total = np.zeros(shape, "f")
    power = np.zeros(shape, "f")
    with Reader() as reader:
        for j, stream, index in views:
            terrain._check(cancel)
            mid = road.motion.distance[j]
            a, b = np.searchsorted(s, [mid - 12, mid + 25])
            if b - a < 10:
                continue
            image = reader.frame(stream, index)
            uv = _projections(grid[a:b], road.motion, j, lens, stream.size)
            flat = uv.reshape(-1, grid.shape[1], 2)
            valid = _visible(masks, name, j, stream.size)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (11, 5), 2.6, sigmaY=1.1)
            raw = cv2.remap(gray, flat, None, cv2.INTER_LINEAR)
            mask = cv2.remap(valid, flat, None, cv2.INTER_NEAREST)
            if (native := terrain._native()) is not None:
                panel = mask.reshape(uv.shape[:-1])
                panel[:, :3] = panel[:, -3:] = 0
                native.vote(
                    terrain._ptr(raw, np.uint8, flat.shape[:-1]),
                    terrain._ptr(mask, np.uint8, flat.shape[:-1]),
                    b - a,
                    grid.shape[1],
                    len(_HEIGHTS),
                    count.strides[0] // 4,
                    count[:, a:b].ctypes.data,
                    total[:, a:b].ctypes.data,
                    power[:, a:b].ctypes.data,
                )
                continue
            raw = raw.astype("f")
            mask = mask.astype("f")
            # Separate stacked height planes before the longitudinal high pass.
            panel = mask.reshape(uv.shape[:-1])
            panel[:, :3] = panel[:, -3:] = 0
            coverage = cv2.blur(mask, (1, 7))
            mean = cv2.blur(raw * mask, (1, 7)) / np.maximum(0.05, coverage)
            mask *= coverage > 0.8
            contrast = (np.clip(raw - mean, -24, 24) * mask).reshape(panel.shape)
            count[:, a:b] += panel
            total[:, a:b] += contrast
            power[:, a:b] += contrast * contrast
    # (sum x)^2 - sum(x^2) is the sum of all cross-products with i != j.
    # A small noise floor prevents flat colours from voting for a spurious depth.
    scores = []
    for n, z, p in zip(count, total, power, strict=True):
        ok = n >= 3
        corr = cv2.blur((z * z - p) * ok / np.maximum(n - 1, 1), (5, 49))
        norm = cv2.blur((p + n) * ok, (5, 49))
        scores.append((corr / np.maximum(norm, 3))[::2, ::2])
    return np.stack(scores)


def _path(cost):
    """Minimum-cost continuous profile from the lane edge to the outer shoulder."""
    nh, ns, nx = cost.shape
    acc = np.zeros((nh, ns), "f")
    links = []
    for col in range(nx):
        best = acc.copy()
        step = np.zeros((nh, ns), np.int8)
        # 5 cm per height label and 50 cm per column, i.e. at most 20% grade.
        for k in (-2, -1, 1, 2):
            proposal = np.roll(acc, -k, axis=0) + 0.014 * k * k
            if k < 0:
                proposal[:-k] = np.inf
            else:
                proposal[-k:] = np.inf
            step[proposal < best] = k
            best = np.minimum(proposal, best)
        acc = best + cost[:, :, col]
        links.append(step)
    state = acc.argmin(axis=0)
    chainage = np.arange(ns)
    result = np.empty((ns, nx), "f")
    for col in range(nx - 1, -1, -1):
        result[:, col] = _HEIGHTS[state]
        state = state + links[col][state, chainage]
    return result


def _solve(scores, s, x):
    """Prefer narrow peaks. A tree trunk often matches at many different heights."""
    import cv2

    h = _HEIGHTS[:, None, None]
    peaks = (scores - 0.8 * uniform_filter1d(scores, 11, axis=0) - 0.012).clip(0, 0.17)
    votes = np.stack([cv2.GaussianBlur(p, (1, 17), 2.5) for p in peaks])
    evidence = (votes.max(axis=0) > 0.05).mean(axis=1).astype("f")
    support = terrain._smooth((cv2.GaussianBlur(evidence[:, None], (1, 33), 7)[:, 0] - 0.045) / 0.13)
    allowed = 0.25 + 0.145 * np.maximum(0, x.astype("f") - 6)
    cost = 0.003 * abs(h) + 0.9 * np.maximum(abs(h) - allowed, 0) ** 2 - votes
    # Continue the observed inner crossfall through gaps. A higher surface
    # requires stronger evidence because every opaque upright can masquerade
    # as a rising bank. Restrict this prior to the poorly resolved outer strip.
    inner = _path(cost[:, :, :16])
    near = inner[:, 4:8].mean(axis=1, keepdims=True)
    far = inner[:, 12:16].mean(axis=1, keepdims=True)
    slope = ((far - near) / 4).clip(-0.055, 0.055)
    forecast = far + np.maximum(0, x.astype("f") - 10.75) * slope
    prior = cv2.GaussianBlur(forecast, (1, 17), 4.5)
    rise = np.maximum(0, h - prior - 0.06)
    fall = np.maximum(0, prior - h - 0.06)
    cost += (0.115 * rise + 0.018 * fall) * np.clip((x.astype("f") - 10) / 2, 0, 1)
    estimate = _path(cost)
    for _ in range(2):
        prior = cv2.GaussianBlur(estimate, (3, 21), 0.7, sigmaY=5)
        estimate = _path(cost + 0.033 * np.minimum(((h - prior) / 0.18) ** 2, 2))
    height = cv2.GaussianBlur(estimate, (7, 33), 1.05, sigmaY=6)
    distant = cv2.GaussianBlur(estimate, (7, 45), 1.05, sigmaY=10)
    height += (distant - height) * terrain._smooth((x.astype("f") - 12) / 6)
    return _Surface(s, x, height, support)


def _estimate(rec, road, masks, side, a, b, rig, cancel=None):
    # Fixed lattice and finite filter supports give adjacent sections the same
    # exposures, including the halo needed by the two regularisation passes.
    s = np.arange(np.floor(a) - 38, np.ceil(b) + 38, 1 / _SCALE)
    x = np.arange(_MIN, _MAX + 0.01, 1 / _SCALE)
    name = "left_pillar" if side < 0 else "right_pillar"
    views = _views(rec, road, name, s)
    if len(views) < 4:
        return None
    grid = road.points(s, x * side)
    scores = _sweep(road, masks, name, rig[name], views, grid, s, cancel=cancel)
    surface = _solve(scores, s[::2], x[::2])
    # At sharp bends the outer columns on the inside of the turn are compressed.
    # The 50 cm nominal slope constraint then ceases to be physically meaningful.
    centre = road.points(surface.s, np.array([0]))[:, 0]
    width = np.linalg.norm((grid[::2, -1] - centre)[:, [0, 2]], axis=1)
    surface.support *= terrain._smooth((width - 16) / 8)
    if surface.support.max() <= 0.01:
        return None
    return surface, _texture(road, masks, name, rig[name], views, side, surface, a, b, cancel)


def _clean(color, count, spread):
    """Suppress upright streaks using both inter-view spread and longitudinal continuity."""
    import cv2

    ppm = _SCALE * _DETAIL

    def pool(a, x, s):
        return cv2.blur(a, (2 * round(x * ppm) + 1, 2 * round(s * ppm) + 1))

    def local(weight, x, s):
        mass = pool(weight, x, s)
        mean = pool(color * weight[..., None], x, s) / np.maximum(0.001, mass[..., None])
        return mean, mass

    valid = (count >= 3).astype("f")
    patch, _ = local(valid, 0.22, 0.52)
    disagreement = pool(spread * valid, 0.30, 1) / np.maximum(0.01, pool(valid, 0.30, 1))
    background, _ = local(valid, 0.1, 13)
    diff = patch - background
    contrast, chroma = diff.mean(axis=2), np.ptp(diff, axis=2)
    detail = np.mean(abs(color - patch), axis=2)
    variation = pool(detail * valid, 0.3, 0.7) / np.maximum(0.01, pool(valid, 0.3, 0.7))
    # Prefer the same distance from the road centre for unsupported texels.
    # This carries a partially hidden shoulder past a truck without dragging
    # its colour into the neighbouring grass or across a lane stripe.
    possible = terrain._smooth((35 - abs(contrast)) / 19) * terrain._smooth((22 - chroma) / 12)
    strength = possible / (1 + (disagreement / 9) ** 4)
    reference, mass = local(valid * strength, 0.26, 13)
    confidence = terrain._smooth((8 - disagreement) / 4) + terrain._smooth((variation - 6) / 7)
    keep = np.clip(confidence + 0.15, 0, 1) * possible
    # Preserve bright paint corroborated by the median of several views.
    paint = terrain._smooth((contrast - 6) / 18) * terrain._smooth((18 - chroma) / 9)
    # A thin streak at a nearly constant mileage that spans several metres
    # laterally is usually a pole intersecting the ground at a false depth.
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    along = pool(np.abs(gray - pool(gray, 0, 0.4)), 0.7, 0.3)
    across = pool(np.abs(gray - pool(gray, 0.4, 0)), 0.7, 0.3)
    streak = terrain._smooth((along - 1.8 * across - 1.5) / 4.5)
    keep = np.maximum(keep, paint * (count >= 4)) * valid * (1 - streak)
    near_hole = 1 - terrain._smooth((pool(valid, 0.65, 1.3) - 0.8) / 0.18)
    keep *= 1 - near_hole * terrain._smooth((abs(contrast) + chroma - 7) / 11)
    coverage = np.maximum(keep, terrain._smooth((mass - 0.004) / 0.04))
    fused = color * keep[..., None] + reference * (1 - keep[..., None])
    return np.dstack((fused, coverage))


def _texture(road, masks, name, lens, views, side, surface, a, b, cancel=None):
    """Reproject actual observations onto the recovered profile. No sprite overlays."""
    import cv2

    start, stop = np.floor(a) - 18, np.ceil(b) + 18
    s = np.arange(start, stop, 1 / _SCALE) + 0.5 / _SCALE
    x = np.arange(_MIN, _MAX, 1 / _SCALE) + 0.5 / _SCALE
    grid = road.points(s, x * side)
    grid[..., 1] += surface.sample(s, x)
    shape = (len(s) * _DETAIL, len(x) * _DETAIL)
    count = np.zeros(shape, "uint8")
    # Only observations spanning the same 30 m can vote for the same texel.
    # Use a ring of slots instead of a view-volume proportional to route length.
    slots = int(np.ceil(30 / _PITCH)) + 3
    colors = np.full((*shape, slots, 3), 255, "uint8")
    with Reader() as reader:
        for i, (j, stream, index) in enumerate(views):
            terrain._check(cancel)
            mid = road.motion.distance[j]
            y0, y1 = np.searchsorted(s, [mid - 10, mid + 20])
            if y1 <= y0:
                continue
            uv, weight = terrain._projection(grid[y0:y1], road.motion, j, name, lens, stream.size)
            if weight.max() < 0.10:
                continue
            image = reader.frame(stream, index)
            uv *= np.asarray(stream.size, "f")
            valid = _visible(masks, name, j, stream.size)
            size = (shape[1], (y1 - y0) * _DETAIL)
            uv = cv2.resize(uv, size)
            texels = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
            seen = (cv2.resize(weight, size) >= 0.10) & (cv2.remap(valid, uv, None, cv2.INTER_NEAREST) != 0)
            texels[~seen] = 255
            section = slice(y0 * _DETAIL, y1 * _DETAIL)
            colors[section, :, i % slots] = texels
            count[section] += seen
    if (native := terrain._native()) is not None and slots <= 64 and count.max() <= slots:
        color = np.empty((*shape, 3), "f")
        spread = np.empty(shape, "f")
        native.median(
            colors.ctypes.data,
            count.ctypes.data,
            slots,
            count.size,
            color.ctypes.data,
            spread.ctypes.data,
        )
    else:
        colors.sort(axis=2)

        def ranked(index, values):
            return np.take_along_axis(values, index[..., None, None], axis=2)[:, :, 0].astype("f")

        last = np.maximum(count.astype(int) - 1, 0)
        color = (ranked(last // 2, colors) + ranked(count // 2, colors)) * 0.5
        spread = (ranked(last * 3 // 4, colors) - ranked(last // 4, colors)).mean(axis=2)
    del colors
    ppm = _SCALE * _DETAIL
    return (
        start + (np.arange(shape[0]) + 0.5) / ppm,
        _MIN + (np.arange(shape[1]) + 0.5) / ppm,
        _clean(color, count, spread),
    )


def _join(surface, rows, offsets):
    """Anchor a constant residual in camera mounting height at the driven lanes."""
    h = surface.sample(rows, offsets)
    base = np.median(h[:, _MIN:6], axis=1).clip(-0.2, 0.2)
    confidence = np.interp(rows, surface.s, surface.support)
    fade = confidence[:, None] * terrain._smooth((offsets - 6) / 2)
    return ((h - base[:, None]) * fade).round(4)


def _tones(image, tile, side, texture):
    """Transfer local white balance from the existing covered shoulder."""
    s, x, field = texture
    rows = np.arange(0, len(image), terrain._PPM // 2)
    samples = tile.base + (rows + 0.5) / terrain._PPM
    offsets = np.linspace(4.1, 5.4, 16)
    cols = (np.interp(side * offsets, terrain._X, terrain._U) + terrain._MARGIN).astype(int)
    reference = image[rows[:, None], cols]
    recovered = _sample(field, s, x, samples, offsets)
    good = recovered[..., 3] > 0.9
    return (
        samples,
        (reference[good] + 20.0) / (recovered[..., :3][good] + 20),
        samples[np.nonzero(good)[0]],
    )


def _exposure(samples):
    """Smooth gains over the whole section, including the joins between JPEGs."""
    rows = np.unique(np.concatenate([part[0] for part in samples]))
    data = np.vstack([part[1] for part in samples])
    s = np.concatenate([part[2] for part in samples])
    order = np.argsort(s)
    s, data = s[order], data[order]
    curve = np.ones((len(rows), 3))
    if len(data):
        for i, t in enumerate(rows):
            lo, hi = np.searchsorted(s, [t - 7, t + 7])
            if hi - lo >= 20:
                curve[i] = np.median(data[lo:hi], axis=0).clip(0.82, 1.18)
    return rows, uniform_filter1d(curve, 11, axis=0)


def _blend(image, tile, side, surface, texture, exposure):
    s, x, field = texture
    rows = tile.base + (np.arange(len(image)) + 0.5) / terrain._PPM
    u = np.arange(image.shape[1]) + 0.5 - terrain._MARGIN
    lateral = side * np.interp(u, terrain._U, terrain._X)
    columns = np.flatnonzero(lateral > 6)
    offsets = lateral[columns]
    patch = _sample(field, s, x, rows, offsets)
    times, curve = exposure
    gain = np.column_stack([np.interp(rows, times, channel) for channel in curve.T]).astype("f")
    alpha = patch[..., 3] * terrain._smooth((offsets - 6) / 1.4)
    alpha *= np.interp(rows, surface.s, surface.support)[:, None]
    region = slice(columns[0], columns[-1] + 1)
    old = image[:, region].astype("f")
    corrected = patch[..., :3] * gain[:, None]
    image[:, region] = np.clip(old + (corrected - old) * alpha[..., None] + 0.5, 0, 255)


def _chainage(tile):
    return np.r_[tile.a, np.arange(np.floor(tile.a * 2) + 1, np.ceil(tile.b * 2)) / 2, tile.b]


def _section(road, rows, heights, xyz):
    width = np.linalg.norm((xyz[:, [0, -1]] - xyz[:, _MAX : _MAX + 1])[:, :, [0, 2]], axis=2)
    return road.first, rows, heights, width


def _write(folder, stage, road, edges, tiles, sides):
    import cv2

    gains = {key: [] for key in sides}
    pieces = []
    for row, left, right in zip(tiles, edges[:-1], edges[1:], strict=True):
        tile = terrain._Tile(road, left, right)
        image = cv2.imread(str(folder / row["texture"]))
        if image is None or image.shape[:2] != tile.size[::-1]:
            raise ValueError("verge texture does not match the terrain section")
        for key, (_, texture) in sides.items():
            gains[key].append(_tones(image, tile, key, texture))
        pieces.append((tile, row))
    exposures = {key: _exposure(group) for key, group in gains.items()}
    sections = []
    for tile, row in pieces:
        binary = np.fromfile(folder / row["mesh"], dtype="<f4")
        n = row["vertices"]
        if n % (2 * _MAX + 1) or len(binary) != 5 * n + row["indices"]:
            raise ValueError("unexpected terrain vertex layout")
        xyz = binary[: 3 * n].reshape(-1, 2 * _MAX + 1, 3)
        rows = _chainage(tile)
        if len(rows) != len(xyz):
            raise ValueError("terrain mesh does not match the route interval")
        heights = np.zeros(xyz.shape[:2], "f")
        image = cv2.imread(str(folder / row["texture"]))
        x = np.arange(_MAX + 1)
        for key, (surface, texture) in sides.items():
            heights[:, _MAX + x * key] = _join(surface, rows, x)
            _blend(image, tile, key, surface, texture, exposures[key])
        original = xyz[..., 1].copy()
        xyz[..., 1] += heights
        heights = xyz[..., 1] - original
        sections.append(_section(road, rows, heights, xyz))
        binary.tofile(stage / row["mesh"])
        if not cv2.imwrite(str(stage / row["texture"]), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError("could not write verge texture")
    return sections


def _cache_path(cache, terrain_key, folder, tiles, interval):
    """Include the original *payloads* too, independent of temporary export filenames."""
    if cache is None or terrain_key is None:
        return None
    root = Path(cache) / "verge"
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(repr((terrain_key, interval.start, interval.stop)).encode())
    for row in tiles:
        digest.update(repr((row["vertices"], row["indices"])).encode())
        for part in ("mesh", "texture"):
            digest.update(file_hash(folder / row[part]).encode())
    directory = root / digest.hexdigest()
    for path in (root, directory):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            return None
    return directory


def _save(directory, stage, tiles):
    """Publish the manifest last. Interrupted writes cannot validate as a complete hit."""
    if directory is None:
        return
    directory.mkdir(exist_ok=True, parents=True)
    records = []
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for i, row in enumerate(tiles):
            hashes = {}
            for part, extension in (("mesh", "mesh"), ("texture", "jpg")):
                path = Path(tmp) / f"{i}.{extension}"
                shutil.copyfile(stage / row[part], path)
                hashes[part] = file_hash(path)
                path.replace(directory / path.name)
            records.append(hashes)
        manifest = Path(tmp) / "tiles.json"
        manifest.write_text(json.dumps(dict(key=directory.name, tiles=records)))
        manifest.replace(directory / manifest.name)


def _cached(directory, stage, folder, road, edges, tiles):
    """Reconstruct wheel contacts from exactly the cached vertices, without pickle."""
    import cv2
    from PIL import Image

    if directory is None:
        return None
    try:
        index = directory / "tiles.json"
        if index.is_symlink() or not index.is_file() or index.stat().st_size > 512 * (len(tiles) + 1):
            return None
        record = json.loads(index.read_text())
        if record["key"] != directory.name or len(record["tiles"]) != len(tiles):
            return None
        sections = []
        for i, row in enumerate(tiles):
            n, m = row["vertices"], row["indices"]
            for part, extension in (("mesh", "mesh"), ("texture", "jpg")):
                path = directory / f"{i}.{extension}"
                if path.is_symlink() or not path.is_file():
                    return None
                size = path.stat().st_size
                if size > 64 * 1024**2 or (part == "mesh" and size != 20 * n + 4 * m):
                    return None
                copy = stage / row[part]
                shutil.copyfile(path, copy)
                if file_hash(copy) != record["tiles"][i][part]:
                    return None
            before = np.fromfile(folder / row["mesh"], "<f4")
            cached = np.fromfile(stage / row["mesh"], "<f4")
            original = before[: 3 * n].reshape(-1, 2 * _MAX + 1, 3)
            xyz = cached[: 3 * n].reshape(original.shape)
            # Do not let a forged manifest substitute different UVs, topology,
            # lateral positions or implausible/non-finite wheel-contact heights.
            heights = xyz[..., 1] - original[..., 1]
            if not np.all(abs(heights) <= 2.1) or np.any(heights[:, _MAX - 6 : _MAX + 7]):
                return None
            original[..., 1] = xyz[..., 1]
            if not np.array_equal(before, cached):
                return None
            tile = terrain._Tile(road, edges[i], edges[i + 1])
            rows = _chainage(tile)
            with Image.open(stage / row["texture"]) as header:
                if header.format != "JPEG" or header.size != tile.size:
                    return None
            image = cv2.imread(str(stage / row["texture"]))
            if len(rows) != len(xyz) or image is None or image.shape[:2] != tile.size[::-1]:
                return None
            sections.append(_section(road, rows, heights, xyz))
        return sections
    except (
        OSError,
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        cv2.error,
        Image.DecompressionBombError,
    ):
        return None


def enhance(
    folder,
    rec,
    motion,
    observations,
    interval,
    tiles,
    cache,
    *,
    relief=None,
    terrain_key=None,
    workers=1,
    cancel=None,
):
    """Refine a copied road_tiles iterable for one continuous region. Return its rows.

    Only the disposable mesh and texture pairs in folder are replaced. All work
    is staged before publication. Pass reconstruct.terrain_key(rec, motion,
    observations) to reuse verified enhancements with identical source files,
    timing, geometry and masks. Pass workers=2 to process each side in parallel.
    Ctrl+C or a set cancel event releases decoders and temporary files.
    """
    terrain._check(cancel)
    folder = Path(folder)
    rows = list(tiles)
    if not rows:
        return rows
    for row in rows:
        for field in ("mesh", "texture"):
            name = row[field]
            if Path(name).name != name or (folder / name).is_symlink():
                raise ValueError("expected copied terrain assets")
    lo, hi = interval.start, interval.stop
    group = next(((p, q) for p, q in rec.groups() if p <= lo < hi <= q), None)
    if group is None:
        raise ValueError("verge interval must lie within one recording group")
    first, end = group
    road = terrain._Road(motion, first, end, float(rec.fps))
    a = motion.distance[lo] - (terrain._BEFORE if lo == first else 0)
    b = motion.distance[hi] if hi < end else motion.distance[end - 1] + terrain._AFTER
    if b <= a or road.distance[-1] - road.distance[0] < 5:
        return rows
    directory = _cache_path(cache, terrain_key, folder, rows, interval)
    edges = np.linspace(a, b, len(rows) + 1)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        sections = _cached(directory, stage, folder, road, edges, rows)
        if sections is None:
            masks = terrain._Masks(rec, observations, first, end)
            rig = lenses(motion.align)
            stop = cancel if cancel is not None else Event()

            def run(side):
                return _estimate(rec, road, masks, side, a, b, rig, stop)

            if workers > 1:
                terrain._native()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(run, -1)
                    try:
                        right = run(1)
                        sides = {-1: pending.result(), 1: right}
                    except BaseException:
                        stop.set()
                        raise
            else:
                sides = {side: run(side) for side in (-1, 1)}
            sides = {k: v for k, v in sides.items() if v is not None}
            if not sides:
                return rows
            terrain._check(cancel)
            sections = _write(folder, stage, road, edges, rows, sides)
            terrain._check(cancel)
            _save(directory, stage, rows)
        terrain._check(cancel)
        for path in stage.iterdir():
            path.replace(folder / path.name)
    if relief is not None:
        relief._sections.extend(sections)
    return rows
