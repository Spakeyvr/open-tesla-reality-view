"""Cross-check diffuse scenery against clear lines of sight in different exposures.

Only small binary masks are kept. Camera images never enter the viewer. A
foreground obstruction can hide the sky, so a dark ray is not a negative vote.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..sky import candidate
from .geometry import lenses
from .support import _ramp
from .survey import TO_SCENE

WIDTH = 128
HEIGHT = 42  # Upper half of a normalized 128 x 84 exposure.
PACKED = WIDTH * HEIGHT // 8
SATURATION = 2.8  # Additional clear observations can no longer change the result.


def mask(bgr):
    """Reuse the odometry decode. At this scale wires can be subpixel."""
    import cv2

    rgb = cv2.resize(bgr, (WIDTH * 2, HEIGHT * 4), interpolation=cv2.INTER_AREA)
    bright = candidate(rgb[..., ::-1].astype(np.float32))
    sky = (cv2.blur(bright.astype(np.float32), (5, 5)) > 0.85).astype(np.uint8)
    coverage = cv2.resize(sky[: HEIGHT * 2] * 255, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return np.packbits(coverage > 150)


def daylight_opacity(xyz, scale, alpha, encoded, distance, height, *, owned=None):
    """Remove isolated zero-attenuation clumps near the ground in daylight fits.

    In the inverted space of contrast.encode, black can mean empty sky.
    A cluster containing only such points must not vouch for itself. Bright
    signs, walls and posts often have very local detail or an opaque core.
    The upper sky is tested separately using the observed viewing rays.
    """
    r, g, b = encoded.T
    gap = np.maximum(np.maximum(r, g), b)
    use = (gap < 0.045) & (height < 5.45)
    if owned is not None:
        use &= owned
    if not use.any():
        return alpha
    x, y, z = scale.T
    extent = np.maximum(np.maximum(x, y), z)
    unit = 1 + np.minimum(150, distance) * 0.012
    anchors = (gap > 0.06) & (alpha > 0.25) & (extent < 0.7 * unit)
    if np.count_nonzero(anchors) < 7:
        return alpha
    idx = np.flatnonzero(use)
    nearby = cKDTree(xyz[anchors], balanced_tree=False).query(xyz[idx], k=[2, 7], distance_upper_bound=5.0)[0]
    u = unit[idx]
    n, m = (nearby / u[:, None]).T
    attached = 0.55 * _ramp(0.68, 0.21, n) + 0.45 * _ramp(1.05, 0.42, m)
    compact = _ramp(0.55, 0.89, alpha[idx]) * _ramp(0.52, 0.15, extent[idx] / u)
    strength = _ramp(0.045, 0.005, gap[idx]) * _ramp(5.45, 3.0, height[idx])
    result = alpha.copy()
    result[idx] *= 1 - strength * (1 - np.maximum(attached, compact))
    return result


@dataclass
class Evidence:
    frames: np.ndarray
    groups: np.ndarray
    aspects: np.ndarray
    packed: np.ndarray

    @classmethod
    def from_clips(cls, rec, samples):
        if not samples:
            return None
        frames, ratios, packed = (np.concatenate(items) for items in zip(*samples, strict=True))
        if not len(frames) or not np.any(packed):
            return None
        return cls(frames, np.cumsum(rec.cut)[frames], ratios, packed)

    def stations(self, motion, interval):
        """Use separated viewpoints in one continuous recording, even on a long stop."""
        dist = motion.distance[self.frames]
        group = np.searchsorted(self.frames, interval.start)
        if group >= len(dist) or self.frames[group] >= interval.stop:
            return []
        sel = (dist >= motion.distance[interval.start] - 395) & (dist <= motion.distance[interval.stop - 1] + 8)
        chosen = []
        last = -np.inf
        for j in np.flatnonzero(sel & (self.groups == self.groups[group])):
            if dist[j] >= last + 8:
                chosen.append(j)
                last = dist[j]
        if len(chosen) > 40:
            chosen = np.asarray(chosen)[np.linspace(0, len(chosen) - 1, 40, dtype=int)]
        # A reversal can return to the same position with increasing mileage.
        pos = motion.pos[self.frames[chosen]]
        distinct = []
        for i, point in enumerate(pos):
            if not distinct or np.all(np.sum((pos[distinct] - point) ** 2, axis=1) >= 6**2):
                distinct.append(i)
        return np.asarray(chosen, dtype=int)[distinct]

    def votes(self, xyz, motion, stations):
        import cv2

        cam = lenses(motion.align)["front"]
        # The world reflects the vehicle Z axis, while the lens expects +Z forward.
        centres = motion.pos[self.frames[stations]] @ TO_SCENE
        coords = np.ascontiguousarray(xyz.T)
        count = np.zeros(len(xyz), dtype=np.float32)
        for j, centre in zip(stations, centres, strict=True):
            if not self.packed[j].any():
                continue
            basis = TO_SCENE @ motion.basis[self.frames[j]]
            local = basis.T @ coords
            local -= (centre @ basis)[:, None]
            x, y, z = local
            seen = np.flatnonzero((z > 3) & (z < 485) & (abs(x) < 0.6 * z) & (y > 0) & (count < SATURATION))
            if not len(seen):
                continue
            height = WIDTH / self.aspects[j]
            uv = cam.project(local.T[seen], (WIDTH, height))
            uv[:, 1] *= 2 * HEIGHT / height
            u, v = np.floor(uv).astype(np.int32).T
            valid = (u >= 1) & (u < WIDTH - 1) & (v >= 0) & (v < HEIGHT)
            field = np.unpackbits(self.packed[j]).reshape(HEIGHT, WIDTH)
            weight = cv2.GaussianBlur(field.astype(np.float32), (5, 5), 0.95)
            count[seen[valid]] += weight[v[valid], u[valid]]
        return count

    def filter(self, xyz, scale, alpha, distance, height, motion, interval, *, owned=None):
        """Dampen large, isolated clusters seen through several times.

        Keep supported surfaces and narrow structures even if the mask
        missed them. Two or more independent observations are required.
        """
        stations = self.stations(motion, interval)
        if len(stations) < 2 or getattr(motion, "basis", None) is None:
            return alpha
        use = (distance > 13) & (height > 2.15)
        # Overlapping sections share evidence at their seams. Only test points
        # this tile will emit, but count neighbours on both sides of the seam.
        if owned is not None:
            use &= owned
        if not use.any():
            return alpha
        idx = np.flatnonzero(use)
        votes = self.votes(xyz[idx], motion, stations)
        keep = votes > 1.0
        if not keep.any():
            return alpha
        idx = idx[keep]
        votes = votes[keep]
        unit = 1 + np.minimum(150, distance) * 0.015
        # Middle and largest of three principal scales without a full partition.
        x, y, z = scale.T
        xy = np.maximum(x, y)
        core = np.maximum(np.minimum(x, y), np.minimum(xy, z))
        extent = np.maximum(xy, z)
        anchors = (core < 0.21 * unit) & (extent < 1.10 * unit) & (alpha > 0.18)
        if np.count_nonzero(anchors) < 9:
            return alpha
        n, m = cKDTree(xyz[anchors], balanced_tree=False).query(xyz[idx], k=[3, 9], distance_upper_bound=8.0)[0].T
        u = unit[idx]
        a = alpha[idx]
        patch = 0.65 * _ramp(1.82, 0.62, m / u) + 0.35 * _ramp(1.25, 0.36, n / u)
        broad = np.maximum(_ramp(0.19, 0.62, core[idx] / u), _ramp(0.85, 2.38, extent[idx] / u))
        wire = _ramp(0.08, 0.02, core[idx] / u) * _ramp(0.09, 0.32, a)
        solid = _ramp(0.31, 0.78, a)
        support = np.maximum.reduce([0.82 * solid, patch, wire])
        strength = _ramp(2.15, 5.1, height[idx]) * _ramp(13, 28, distance[idx]) * _ramp(1.0, SATURATION, votes)
        gain = (1 - strength * (1 - support**1.6)) * (1 - 0.8 * strength * broad * (1 - patch) * (1 - solid))
        result = alpha.copy()
        result[idx] = a * gain.clip(0, 1)
        return result
