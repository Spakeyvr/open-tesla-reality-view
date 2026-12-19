"""Bake the measured road once in world coordinates, independent of the playback camera.

Each cross-section follows the recorded path and carries its own metric texture
coordinates. Both the image sampling lattice and the set of source exposures are
anchored to the continuous recording, not to the start of an exported tile.
"""

from __future__ import annotations

import ctypes as ct
import functools
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .geometry import lenses, yaw
from .recording import Reader

# Spend most of the available resolution on the travelled lanes. The outer
# verges are seen at grazing incidence and have much lower source resolution.
_X = np.array([-24.0, -12.0, -6.0, 0.0, 6.0, 12.0, 24.0])
_U = np.array([0.0, 192.0, 432.0, 1008.0, 1584.0, 1824.0, 2016.0])
_PPM = 56
_STEP = 8
_MARGIN = 16
_WIDTH = int(_U[-1]) + 2 * _MARGIN
_MAX_LENGTH = 54.0
_BEFORE, _AFTER = 32.0, 64.0


@functools.cache
def _native():
    """Optional CPU helpers with checked layouts and a NumPy fallback."""
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    source = Path(__file__).with_name("road_kernels.cpp")
    if os.name == "nt" or not source.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="otrv-road-") as directory:
        path = Path(directory) / "road.so"
        try:
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-shared",
                    "-O3",
                    "-fPIC",
                    "-ffp-contract=off",
                    str(source),
                    "-o",
                    str(path),
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )
            lib = ct.CDLL(str(path))
        except (OSError, subprocess.CalledProcessError):
            return None
    ptr, num = ct.c_void_p, ct.c_int
    for func, args in (
        (lib.project, [ptr] * 5 + [num, num]),
        (lib.vote, [ptr] * 2 + [num] * 4 + [ptr] * 3),
        (lib.overlay, [ptr] * 3 + [num] * 3),
        (lib.choose, [ptr] * 4 + [num] * 3),
        (lib.median, [ptr] * 2 + [num] * 2 + [ptr] * 2),
    ):
        func.argtypes = args
        func.restype = None
    return lib


def _ptr(array, dtype, shape, *, rows=False):
    if array.dtype != dtype or array.shape != shape or not (array[0] if rows else array).flags.c_contiguous:
        raise ValueError(f"expected a contiguous {dtype} array of shape {shape}")
    return array.ctypes.data


def _smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class _Road:
    """Continuous mileage coordinate, in metres; never interpolate across a USB gap."""

    def __init__(self, motion, first, end, fps):
        self.motion = motion
        self.first, self.end = first, end
        self.distance, self.ids = np.unique(motion.distance[first:end], return_index=True)
        self.ids += first
        self.pos = motion.pos[self.ids]
        self.angle = np.unwrap(motion.angle[self.ids])
        self.roll = np.zeros(len(self.ids))
        if (basis := getattr(motion, "basis", None)) is not None:
            # Remove fast suspension roll. Retain only gentle persistent bank.
            bank = gaussian_filter1d(basis[first:end, 1, 0], max(0.5, 0.75 * fps), mode="nearest")
            self.roll = bank[self.ids - first].clip(-0.0175, 0.0175)
        self.sign = np.ones(2)
        if len(self.ids) > 1:
            for k, j in enumerate((0, -1)):
                d = self.distance[j]
                q = np.interp(
                    d + (1.0 if k == 0 else -1.0),
                    self.distance,
                    np.arange(len(self.ids)),
                )
                # Use motion along the body axis, including backing up.
                step = self.pos[int(np.ceil(q) if k == 0 else np.floor(q))] - self.pos[j]
                direction = yaw(step, -self.angle[j])[2] * (1.0 if k == 0 else -1.0)
                if direction < 0:
                    self.sign[k] = -1.0

    def points(self, s, x):
        """Map an array of chainages and lateral offsets to a [rows,cols,3] grid."""
        d = self.distance
        positions = np.stack([np.interp(s, d, column) for column in self.pos.T], axis=-1)
        heading = np.interp(s, d, self.angle)
        c, sn = np.cos(heading), np.sin(heading)
        extra = self.sign[0] * np.minimum(0.0, s - d[0]) + self.sign[1] * np.maximum(0.0, s - d[-1])
        positions[:, 0] += sn * extra
        positions[:, 2] += c * extra
        if d[-1] > d[0]:
            # Extend the tangent grade over the margins at each end.
            lo, hi = np.minimum(d[-1], d[0] + 10.0), np.maximum(d[0], d[-1] - 10.0)
            slope0 = (np.interp(lo, d, self.pos[:, 1]) - self.pos[0, 1]) / max(0.01, lo - d[0])
            slope1 = (self.pos[-1, 1] - np.interp(hi, d, self.pos[:, 1])) / max(0.01, d[-1] - hi)
            positions[:, 1] += np.minimum(0.0, s - d[0]) * slope0 + np.maximum(0.0, s - d[-1]) * slope1
        # Avoid folds on the inside of a tight turn. Never narrow straight sections.
        curvature = (np.interp(s + 4.0, d, self.angle) - np.interp(s - 4.0, d, self.angle)) / 8.0
        limit = 0.91 / np.maximum(np.abs(curvature), 0.001)
        inner = np.where(x[None, :] * curvature[:, None] > 0.0, limit[:, None], 24.0)
        taper = np.minimum(1.0, np.maximum(0.0, inner - 6.0) / 18.0)
        offset = np.sign(x) * np.minimum(np.minimum(np.abs(x), 6.0) + np.maximum(0.0, np.abs(x) - 6.0) * taper, inner)
        right = np.stack((c, np.interp(s, d, self.roll), -sn), axis=-1)
        return positions[:, None, :] + right[:, None, :] * offset[..., None]


class _Tile:
    def __init__(self, road, a, b):
        self.road = road
        self.a, self.b = a, b
        grid = _PPM / _STEP
        self.base = np.floor((a - 1.0) * grid) / grid
        rows = int(np.ceil((b + 1.0 - self.base) * grid))
        self.size = (_WIDTH, rows * _STEP)
        self.s = self.base + (np.arange(rows) + 0.5) / grid
        self.x = np.interp((np.arange(_WIDTH // _STEP) + 0.5) * _STEP - _MARGIN, _U, _X)
        self.xyz = road.points(self.s, self.x)

    def mesh(self):
        # Shared boundary vertices are computed at the exact requested distance.
        s = np.r_[
            self.a,
            np.arange(np.floor(self.a * 2.0) + 1.0, np.ceil(self.b * 2.0)) / 2.0,
            self.b,
        ]
        x = np.arange(-24.0, 25.0)
        w, h = self.size
        xyz = self.road.points(s, x).reshape(-1, 3)
        uv = np.stack(
            np.meshgrid((_MARGIN + np.interp(x, _X, _U)) / w, (s - self.base) * _PPM / h),
            axis=-1,
        )
        n = len(x)
        top = np.arange(len(s) * n, dtype=np.int32).reshape(-1, n)[:-1, :-1].ravel()
        triangles = np.stack((top, top + n, top + 1, top + 1, top + n, top + n + 1), axis=1).reshape(-1, 3)
        p, q, r = xyz[triangles].transpose(1, 0, 2)
        area = (q[:, 2] - p[:, 2]) * (r[:, 0] - p[:, 0]) - (q[:, 0] - p[:, 0]) * (r[:, 2] - p[:, 2])
        flip = area < 0
        triangles[flip] = triangles[flip, ::-1]
        return (
            xyz.astype("f"),
            triangles[abs(area) > 1.0e-9],
            uv.reshape(-1, 2).astype("f"),
        )


class _Masks:
    """Conservative sensor-space exclusion including shadows, wheels and trailers."""

    def __init__(self, rec, observations, first, end):
        self.rec = rec
        self.frames = defaultdict(list)
        self.radius = max(1, round(float(rec.fps) * 0.062))
        for o in observations:
            if first <= o.index < end:
                self.frames[o.index, o.camera].append(o)

    def exclude(self, index, camera, uv, weight):
        import cv2

        found = set()
        for offset in sorted(range(-self.radius, self.radius + 1), key=abs):
            direction = np.sign(offset)
            if direction in found:
                continue
            j = index + offset
            rows = self.frames.get((j, camera))
            if not rows or abs(self.rec.time[j] - self.rec.time[index]) > 0.09:
                continue
            w, h = rows[0].shape
            mask = np.zeros((h, w), np.uint8)
            for o in rows:
                x, y, r, b = o.box.astype(int)
                size = max(r - x, b - y)
                margin = int(
                    max(0.007 * w, (0.13 if camera == "front" else 0.08) * size) + abs(offset) * (0.04 * size + 2)
                )
                foot = int((b - y) * (0.59 if camera == "front" else 0.26))
                mask[
                    max(0, y - margin) : min(h, b + margin + foot),
                    max(0, x - margin) : min(w, r + margin),
                ] = 255
            reject = cv2.remap(mask, uv * np.array([w, h], "f"), None, cv2.INTER_LINEAR)
            distance = cv2.distanceTransform((reject == 0).astype("uint8"), cv2.DIST_L2, 3)
            weight *= _smooth((distance - 1.0) / 5.0)
            found.add(direction)
            if offset == 0 or len(found) == 2:
                break


@dataclass
class _Patch:
    region: tuple
    uv: np.ndarray
    weight: np.ndarray
    source: np.ndarray
    color: np.ndarray
    name: str


def _local(xyz, motion, j):
    delta = xyz - motion.pos[j]
    basis = getattr(motion, "basis", None)
    return delta @ basis[j] if basis is not None else yaw(delta, -motion.angle[j])


def _projection(xyz, motion, j, name, lens, size):
    """Project world samples and estimate reliability from the incidence angle."""
    return _project(_local(xyz, motion, j), name, lens, size)


def _fourth(value):
    value *= value
    value *= value
    return value


def _project(local, name, lens, size):
    p = (local - lens.centre) @ lens.axes[:, 2]
    uv = (lens.project(local, size, extend=True) / size).astype("f")
    u, v = uv[..., 0], uv[..., 1]
    x, z = abs(local[..., 0]), local[..., 2]
    # Sensor borders, hood, bumper, roof and anything behind the sensor.
    weight = _smooth((np.minimum(u, 1.0 - u) - 0.016) / 0.045) * _smooth((v - 0.14) / 0.07) * (p > 0.25)
    if name == "front":
        aim = np.maximum(9.8, x * 2.72 + 1.55)
        weight *= _smooth((0.872 - v) / 0.045) * _smooth((z - 6.0) / 2.0) * _smooth((29.0 - z) / 5.0)
        weight *= 5.0 * _smooth((8.5 - x) / 3.0) / (1.0 + _fourth((z - aim) / 1.9))
    elif name == "back":
        aim = np.maximum(6.6, x * 0.55 + 4.5)
        weight *= _smooth((0.68 - v) / 0.09) * _smooth((-z - 4.0) / 2.0) * _smooth((16.0 + z) / 4.0)
        weight *= 0.45 * _smooth((7.0 - x) / 3.0) / (1.0 + _fourth((z + aim) / 3.1))
    else:
        weight *= _smooth((0.959 - v) / 0.049) * _smooth((x - 2.0) / 1.5)
        aim = -1.15 * x if name.endswith("_repeater") else 0.24 * x
        weight *= _smooth((27.0 - abs(z)) / 5.0) / (1.0 + _fourth((z - aim) / np.maximum(2.0, 0.40 * x)))
    return uv, weight.astype("f")


def _region(tile, j, name):
    distance = tile.road.motion.distance[j]
    if name == "front":
        lo, hi = -5.0, 32.0
    elif name == "back":
        lo, hi = -20.0, 5.0
    elif name.endswith("_repeater"):
        lo, hi = -28.0, 5.0
    else:
        lo, hi = -20.0, 20.0
    motion = tile.road.motion
    if motion.speed[j] < -0.05:
        lo, hi = -hi, -lo
    a, b = np.searchsorted(tile.s, [distance + lo, distance + hi])
    left, right = 0, len(tile.x)
    if name.startswith("left_"):
        right = np.searchsorted(tile.x, 4.0)
    elif name.startswith("right_"):
        left = np.searchsorted(tile.x, -4.0)
    return np.s_[a:b, left:right]


def _plan(tile, rec, masks, j, name, rig):
    import cv2

    stream, i = rec.locate(j, name)
    if (stream is None or i < 0) and name.endswith("_pillar"):
        name = name.replace("_pillar", "_repeater")
        stream, i = rec.locate(j, name)
    if stream is None or i < 0:
        return None
    region = _region(tile, j, name)
    xyz = tile.xyz[region]
    if not xyz.size:
        return None
    local = _local(xyz, tile.road.motion, j)
    x, z = np.abs(local[..., 0]), local[..., 2]
    if name == "front":
        possible = (x < 8.5) & (z > 6) & (z < 29)
    elif name == "back":
        possible = (x < 7) & (z < -4) & (z > -16)
    else:
        possible = (x > 2) & (abs(z) < 27) & (((local - rig[name].centre) @ rig[name].axes[:, 2]) > 0.25)
    x, y, w, h = cv2.boundingRect(possible.astype("uint8"))
    if not w:
        return None
    # Retain the full dynamic-mask distance transform and one filter tap.
    x0, y0 = max(x - 9, 0), max(y - 9, 0)
    x1, y1 = min(x + w + 9, possible.shape[1]), min(y + h + 9, possible.shape[0])
    region = np.s_[
        region[0].start + y0 : region[0].start + y1,
        region[1].start + x0 : region[1].start + x1,
    ]
    uv, weight = _project(local[y0:y1, x0:x1], name, rig[name], stream.size)
    masks.exclude(j, name, uv, weight)
    x, y, w, h = cv2.boundingRect((weight > 0.001).astype("uint8"))
    if not w:
        return None
    x0, y0 = max(x - 1, 0), max(y - 1, 0)
    x1, y1 = min(x + w + 1, weight.shape[1]), min(y + h + 1, weight.shape[0])
    area = np.s_[y0:y1, x0:x1]
    weight = weight[area].copy()
    uv = uv[area] * np.array(stream.size, "f")
    region = np.s_[
        region[0].start + y0 : region[0].start + y1,
        region[1].start + x0 : region[1].start + x1,
    ]
    return stream, i, _Patch(region, uv, weight, None, None, name)


def _attach(plans, source):
    import cv2

    # Keep one shared crop for copies of an exposure used across tile joins.
    spans = []
    for patch in plans:
        y = patch.uv[..., 1][patch.weight > 0]
        spans.append((max(0, int(y.min()) - 8), min(source.shape[0], int(y.max()) + 10)))
    base = min(y for y, _ in spans)
    image = source[base : max(y for _, y in spans)].copy()
    for patch, (lo, hi) in zip(plans, spans, strict=True):
        patch.source = image[lo - base : hi - base]
        patch.uv[..., 1] -= lo
        patch.color = cv2.remap(
            patch.source,
            patch.uv,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise KeyboardInterrupt


def _offset(tile, patches):
    """Measure residual along-road registration between independent camera strips.

    Ground-plane incidence magnifies errors in mount pitch or height. Only
    accept a translation supported by a unique peak of overlapping transverse
    road gradients (paint, drainage covers, expansion joints).
    """
    import cv2

    shape = tile.xyz.shape[:2]
    views = []
    for name in ("front", "back"):
        color = np.zeros(shape, "f")
        total = np.zeros(shape, "f")
        for p in patches:
            if p.name == name:
                w = p.weight * p.weight
                color[p.region] += cv2.cvtColor(p.color, cv2.COLOR_BGR2GRAY) * w
                total[p.region] += w
        if not total.any():
            return 0
        color /= np.maximum(total, 1.0e-6)
        good = (total > 0.007) & (abs(tile.x) < 4.5)
        valid = cv2.erode(good.astype("uint8"), np.ones((5, 3), "uint8"))
        gradient = np.clip(cv2.Sobel(color, cv2.CV_32F, 0, 1) / 8, -16, 16) * valid
        views.append((gradient, valid))
    (front, fok), (rear, rok) = views
    radius = round(4.5 * _PPM / _STEP)
    scores = np.zeros(2 * radius + 1)
    for k in range(-radius, radius + 1):
        a, b = max(0, -k), min(len(front), len(front) - k)
        if b <= a:
            continue
        f = front[a:b] * rok[a + k : b + k]
        r = rear[a + k : b + k] * fok[a:b]
        scores[k + radius] = np.sum(f * r) / max(2500.0, float(np.sqrt(np.sum(f * f) * np.sum(r * r))))
    best = scores.argmax()
    alternate = scores[abs(np.arange(len(scores)) - best) > 3].max(initial=0)
    if scores[best] < 0.12 or scores[best] - alternate < 0.045:
        return 0
    return int(best - radius)


def _trim(patches, margin, height, offset):
    """Crop registered patches to the final atlas, retaining the UV overlap."""
    selected = []
    for p in patches:
        y, x = p.region
        start = y.start - margin - (offset if p.name == "back" else 0)
        a, b = max(0, -start), min(len(p.weight), height - start)
        if a >= b:
            continue
        p.region = np.s_[start + a : start + b, x]
        p.weight = p.weight[a:b]
        p.color = p.color[a:b]
        p.uv = p.uv[a:b]
        selected.append(p)
    return selected


def _normalize(patches, shape):
    """Match exposure at overlapping asphalt, ignoring paint, strong shadows and foliage."""
    import cv2

    reference = np.zeros((*shape, 3), "f")
    count = np.zeros(shape, "f")
    for p in patches:
        if p.name == "front":
            reference[p.region] += p.color * p.weight[..., None]
            count[p.region] += p.weight
    reference /= np.maximum(0.001, count[..., None])
    gains = defaultdict(dict)
    for i, p in enumerate(patches):
        if p.name == "front":
            continue
        target = reference[p.region]
        visible = (count[p.region] > 0.15) & (p.weight > 0.04)
        if visible.sum() < 24:
            continue
        seen = p.color[visible].astype("f")
        wanted = target[visible]
        ratio = (wanted + 20.0) / (seen + 20.0)
        gain = np.median(ratio[:: max(1, len(seen) // 500)], axis=0).clip(0.80, 1.22)
        gains[p.name][i] = gain
    for i, p in enumerate(patches):
        if not (accepted := gains.get(p.name)):
            continue
        indices = np.array(list(accepted))
        kernel = np.exp(-0.5 * ((i - indices) / 2.0) ** 2) + 1.0e-5
        gain = np.average(list(accepted.values()), axis=0, weights=kernel).astype("f")
        p.color = np.clip(p.color * gain, 0, 255).astype("uint8")
        lut = np.clip(np.arange(256.0)[:, None] * gain, 0.0, 255.0).astype("uint8")
        p.source = cv2.LUT(p.source, lut[:, None, :])


def _consensus(patches, shape):
    """Find a robust colour mode in each cell before sampling high-resolution imagery.

    A pole, moving shadow or missed vehicle changes its ground footprint between
    views. Paint and other genuine road texture agree when aligned in world space.
    Keep only five candidates per cell so memory does not grow with camera count.
    """
    import cv2

    best = np.zeros((*shape, 5), "f")
    values = np.zeros((*shape, 5, 3), "uint8")
    for p in patches:
        scores = best[p.region]
        if (native := _native()) is not None:
            rows, cols = scores.shape[:2]
            native.choose(
                _ptr(scores, np.float32, (rows, cols, 5), rows=True),
                _ptr(values[p.region], np.uint8, (rows, cols, 5, 3), rows=True),
                _ptr(p.weight, np.float32, (rows, cols)),
                _ptr(p.color, np.uint8, (rows, cols, 3)),
                rows,
                cols,
                shape[1],
            )
            continue
        slot = scores.argmin(axis=2)
        y, x = np.nonzero(p.weight > scores.min(axis=2))
        if not len(y):
            continue
        idx = (y, x, slot[y, x])
        scores[idx] = p.weight[y, x]
        values[p.region][idx] = p.color[y, x]
    top = best.max(axis=-1)
    # A missing vote must not count as another copy of the strongest
    # observation. That would let one passing truck outvote two clear views.
    valid = (best >= 0.008 * top[..., None]) & (best > 0.001)
    count = valid.sum(axis=2)
    ordered = np.sort(np.where(valid[..., None], values, 255), axis=2)

    def ranked(index):
        return np.take_along_axis(ordered, index[..., None, None], axis=2)[:, :, 0].astype("f")

    median = 0.5 * (ranked(np.maximum(count - 1, 0) // 2) + ranked(count // 2))
    median[count == 0] = 0
    votes = np.sum(valid & (np.mean(np.abs(values - median[:, :, None]), axis=3) < 24.0), axis=2)
    if np.max(count) >= 3:
        # A tiny footprint with no corroborating view is usually a vehicle
        # edge, an upright object or a shadow. Reconstruct from its neighbours.
        coverage = cv2.GaussianBlur((count > 2).astype("f"), (0, 0), 18)
        weak = (votes < 2) & (coverage > 0.15)
        top[weak] = 0
    for p in patches:
        err = np.mean(cv2.absdiff(p.color, median[p.region].astype("uint8")), axis=-1, dtype="f")
        limit = 22.0 if p.name == "front" else 16.0
        p.weight *= 1.0 / (1.0 + (err / limit) ** 3)
        p.weight *= p.weight
    return median, top


def _roadside(tile, median, top):
    """Reject short high-contrast streaks left by upright objects on the verge."""
    import cv2

    # Non-road structures and opposite-lane traffic are often occluded across
    # multiple exposures. Check the same lateral position up and down the road.
    outer = abs(tile.x) > 5.5
    valid = (top > 0.002).astype("f")
    weights = cv2.GaussianBlur(valid, (1, 0), 20)
    nearby = cv2.GaussianBlur(median * valid[..., None], (1, 0), 20) / np.maximum(weights[..., None], 0.01)
    difference = median - nearby
    chroma = np.ptp(difference, axis=2)
    dark = difference.mean(axis=2)
    outlier = outer & ((chroma > 29) | (np.abs(dark) > 49))
    # Traffic silhouettes may be clipped by the sensor at a tight turn or
    # a stop. A single dark fragment bordering a long hole is weak evidence.
    near_hole = cv2.GaussianBlur(1.0 - valid, (0, 0), 6) > 0.10
    outlier |= near_hole & ((dark < -26) | (chroma > 35))
    reject = cv2.dilate((outlier & (weights > 0.25)).astype("uint8"), np.ones((5, 3), "uint8"))
    top *= 1 - reject


def _fill(median, top):
    """Extend adjacent pavement into footprints that are hidden in every camera."""
    import cv2

    known = (top > 0.002).astype("f")
    base = median * known[..., None]
    # Prefer samples at the same lateral position for lane continuity.
    radius = 2.0
    while known.min() < 0.999 and radius < max(top.shape) * 2:
        # Keep a narrow lateral footprint across small and medium gaps. At
        # the end of a route loosen it gradually to avoid long false streaks.
        width = max(0.52, 0.05 * radius, 0.23 * (radius - 32))
        n = cv2.GaussianBlur(known, (0, 0), width, sigmaY=radius)
        blur = cv2.GaussianBlur(base, (0, 0), width, sigmaY=radius)
        gain = (1.0 - known) * _smooth((n - 0.04) / 0.28)
        base += blur * (gain / np.maximum(0.001, n))[..., None]
        known += gain
        radius *= 2.0
    if known.min() < 0.99 and np.any(known):
        base += (1.0 - known[..., None]) * np.median(base[known > 0.5], axis=0)
    return base


def _bake(tile, patches, pool=None, cancel=None):
    import cv2

    shape = tile.xyz.shape[:2]
    _normalize(patches, shape)
    median, top = _consensus(patches, shape)
    _roadside(tile, median, top)
    if not np.any(top > 0.002):
        return None
    total = np.zeros(shape, "f")
    for p in patches:
        total[p.region] += p.weight
    total = np.maximum(total, 1.0e-10)
    detail = _smooth((top - 0.001) / 0.035)
    full = np.zeros((tile.size[1], tile.size[0], 3), "f")
    if detail.min() < 1:
        lower = _fill(median, top)
        full[:] = cv2.resize(lower * (1.0 - detail[..., None]), tile.size)
    selected = []
    for p in patches:
        weight = p.weight * (detail[p.region] / total[p.region])
        x, y, w, h = cv2.boundingRect((weight > 0.003).astype("uint8"))
        if w:
            selected.append((p, weight, x, y, w, h))

    def paint(first, stop):
        for p, weight, x, y, w, h in selected:
            _check(cancel)
            offset = p.region[0].start
            a, b = max(y - 1, 0), min(y + h + 1, weight.shape[0])
            lo, hi = max(a, first - offset), min(b, stop - offset)
            if lo >= hi:
                continue
            x0, y0 = max(x - 1, 0), max(lo - 1, a)
            x1, y1 = min(x + w + 1, weight.shape[1]), min(hi + 1, b)
            area = np.s_[y0:y1, x0:x1]
            size = ((x1 - x0) * _STEP, (y1 - y0) * _STEP)
            take = slice((lo - y0) * _STEP, (hi - y0) * _STEP)
            uv = cv2.resize(p.uv[area], size)[take]
            rgb = cv2.remap(p.source, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            alpha = cv2.resize(weight[area], size)[take]
            xx = (p.region[1].start + x0) * _STEP
            yy = (offset + lo) * _STEP
            dst = full[yy : yy + len(alpha), xx : xx + size[0]]
            if (native := _native()) is not None:
                rows, cols = alpha.shape
                native.overlay(
                    _ptr(dst, np.float32, (rows, cols, 3), rows=True),
                    _ptr(rgb, np.uint8, (rows, cols, 3)),
                    _ptr(alpha, np.float32, (rows, cols)),
                    rows,
                    cols,
                    3 * full.shape[1],
                )
            else:
                dst += cv2.multiply(rgb, cv2.merge([alpha] * 3), dtype=cv2.CV_32F)

    if pool is None:
        paint(0, len(top))
    else:
        mid = len(top) // 2
        pending = pool.submit(paint, 0, mid)
        paint(mid, len(top))
        pending.result()
    # Suppress low-frequency steps in exposure in regions where the front
    # view was blocked. Preserve the high-frequency road surface and paint.
    front = np.zeros(shape, "f")
    for p in patches:
        if p.name == "front":
            front[p.region] += p.weight
    fallback = 1.0 - _smooth(front / total)
    coarse = cv2.resize(full, shape[::-1], interpolation=cv2.INTER_AREA)
    clean = cv2.bilateralFilter(coarse, 17, 47.0, 5.0)
    correction = (clean - coarse) * fallback[..., None]
    # The windshield and rear glass have a different tint. Transfer only
    # low frequencies of nearby well-exposed pavement into the blocked area.
    lane = _smooth(5.5 - abs(tile.x)).astype("f")
    reference = lane * _smooth(front / total) * detail
    if np.max(reference) > 0.10:

        def local_color(weight):
            mass = cv2.GaussianBlur(weight, (0, 0), 12.0)
            mean = cv2.GaussianBlur(coarse * weight[..., None], (0, 0), 12.0)
            return mean / np.maximum(mass[..., None], 0.01), mass

        target, mass = local_color(reference)
        current, _ = local_color(np.broadcast_to(lane, shape))
        amount = lane * fallback * _smooth(mass / 0.35)
        correction += np.clip(target - current, -15, 15) * amount[..., None]
    full += cv2.resize(correction, tile.size)
    return cv2.convertScaleAbs(full)


def _extend(tile, overlap):
    extended = copy(tile)
    extended.s = tile.s[0] + np.arange(-overlap, len(tile.s) + overlap) * _STEP / _PPM
    extended.xyz = tile.road.points(extended.s, tile.x)
    return extended


def _indices(road, a, b, pitch):
    d = road.distance
    # Equal travel intervals keep stops from dominating the estimate. Add
    # both terminal exposures to handle a short or stationary recording.
    start = max(0.0, np.floor((a - 34.0 - d[0]) / pitch))
    end = min(np.ceil((d[-1] - d[0]) / pitch), np.ceil((b + 34.0 - d[0]) / pitch))
    ids = np.searchsorted(d, d[0] + np.arange(start, end) * pitch).clip(0, len(d) - 1)
    ids = np.unique(np.r_[0, ids, len(d) - 1]).astype(int)
    ids = ids[(d[ids] >= a - 34) & (d[ids] <= b + 34)]
    return road.ids[ids]


class _Gather:
    """Visit overlapping strips in one pass per camera.

    A camera frame needed by two tiles is decoded once. Save only the projected
    patch and shared sensor rows until the next tile consumes them. At most one
    asynchronous request is in flight, so teardown never waits on a decode queue.
    """

    def __init__(self, stack, road, edges, pool, cancel):
        self.stack, self.pool, self.cancel = stack, pool, cancel
        self.road, self.edges = road, edges
        self.overlap = round(5 * _PPM / _STEP)
        self.extended = {}
        self.readers = {}
        self.indices = {}
        self.saved = [{} for _ in edges[1:]]
        for name, pitch in (
            ("front", 1.65),
            ("back", 2.2),
            ("left_pillar", 2.2),
            ("right_pillar", 2.2),
        ):
            self.indices[name] = [
                _indices(road, left, right, pitch) for left, right in zip(edges[:-1], edges[1:], strict=True)
            ]

    def window(self, k):
        if k not in self.extended:
            tile = _Tile(self.road, self.edges[k], self.edges[k + 1])
            self.extended[k] = (tile, _extend(tile, self.overlap))
        return self.extended[k]

    def _requests(self, k, rec, masks, rig):
        for name, samples in self.indices.items():
            skipped = []
            for j in samples[k]:
                _check(self.cancel)
                if (name, j) in self.saved[k]:
                    continue
                plan = _plan(self.window(k)[1], rec, masks, j, name, rig)
                if plan is None:
                    # Do not read ahead past the last visible patch in this tile.
                    skipped.append(j)
                    continue
                for index in (*skipped, j):
                    key = name, index
                    plans = []
                    for i in range(k, len(samples)):
                        if i == k:
                            result = plan if index == j else None
                        elif not len(samples[i]) or samples[i][0] > index:
                            break
                        elif index in samples[i]:
                            result = _plan(self.window(i)[1], rec, masks, index, name, rig)
                        else:
                            continue
                        self.saved[i][key] = result[-1] if result else None
                        if result:
                            stream, frame, patch = result
                            plans.append(patch)
                    if plans:
                        if name not in self.readers:
                            self.readers[name] = self.stack.enter_context(Reader())
                        yield self.readers[name], stream, frame, plans
                skipped.clear()

    def get(self, k, rec, masks, rig):
        pending = None
        for reader, stream, index, plans in self._requests(k, rec, masks, rig):
            if self.pool is None:
                _attach(plans, reader.frame(stream, index))
                continue
            if pending is not None:
                previous, work = pending
                _attach(previous, work.result())
            pending = plans, self.pool.submit(reader.frame, stream, index)
        if pending is not None:
            _attach(pending[0], pending[1].result())
        saved = self.saved[k]
        patches = []
        # Preserve evidence and floating-point reduction order, even after overlap.
        for name, samples in self.indices.items():
            for j in samples[k]:
                patch = saved.get((name, j))
                if patch is not None:
                    patches.append(patch)
        saved.clear()
        return patches


def _texture(tile, rec, rig, masks, gather, k):
    road = tile.road
    d = road.distance
    patches = gather.get(k, rec, masks, rig)
    _, extended = gather.extended.pop(k)
    overlap = gather.overlap
    offset = _offset(extended, patches)
    patches = _trim(patches, overlap, len(tile.s), offset)
    if any(p.weight.max() > 0.002 for p in patches):
        image = _bake(tile, patches, gather.pool, gather.cancel)
        if image is not None:
            return image
    # A reversing front-only clip can leave the entire end margin unobserved.
    # Extend its measured pavement colour rather than stamping scenery or a
    # vehicle from an arbitrary image onto a part of the world it never saw.
    j = road.ids[np.argmin(np.abs(d - (tile.a + tile.b) / 2))]
    stream, i = rec.locate(j, "front")
    if stream is None or i < 0:
        raise ValueError(f"No front exposure near terrain margin at frame {j}")
    with Reader() as reader:
        source = reader.frame(stream, i)
    w, h = stream.size
    y, x = np.mgrid[int(0.71 * h) : int(0.84 * h) : 4, int(0.1 * w) : int(0.9 * w) : 4]
    uv = np.stack((x / w, y / h), axis=-1).astype("f")
    weight = np.ones(x.shape, "f")
    masks.exclude(j, "front", uv, weight)
    samples = source[y, x]
    color = np.median(samples[weight > 0.5], axis=0) if np.any(weight > 0.5) else np.median(samples)
    return np.full((tile.size[1], tile.size[0], 3), color, np.uint8)


def build(rec, motion, observations, start, stop, cache, *, workers=1, cancel=None):
    """Yield fixed (world positions, triangles, normalized UVs, BGR image) terrain tiles.

    The half-open frame interval ends on the next section's exact first row.
    Only true recording ends get an extra margin. No playback camera is needed.
    Pass workers=2 to overlap decoding and projection and split the final blend
    into disjoint rows. A set threading.Event in cancel raises KeyboardInterrupt.
    """
    if not 0 <= start < stop <= len(rec.time):
        raise ValueError("invalid terrain frame range")
    _check(cancel)
    rig = lenses(motion.align)
    for first, end in rec.groups():
        lo, hi = max(start, first), min(stop, end)
        if hi <= lo:
            continue
        road = _Road(motion, first, end, float(rec.fps))
        a = motion.distance[lo] - (_BEFORE if lo == first else 0.0)
        b = motion.distance[hi] if hi < end else motion.distance[end - 1] + _AFTER
        if b <= a:
            continue
        masks = _Masks(rec, observations, first, end)
        edges = np.linspace(a, b, 1 + int(np.ceil((b - a) / _MAX_LENGTH)))
        with ExitStack() as stack:
            # Close decoders only after the final outstanding request has finished.
            readers = stack.enter_context(ExitStack())
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if workers > 1 else None
            gather = _Gather(readers, road, edges, pool, cancel)
            for k in range(len(edges) - 1):
                _check(cancel)
                tile, _ = gather.window(k)
                image = _texture(tile, rec, rig, masks, gather, k)
                _check(cancel)
                yield (*tile.mesh(), image)
