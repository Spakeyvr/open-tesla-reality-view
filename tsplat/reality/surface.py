"""CPU reference renderer for testing vehicle geometry and texture occlusion."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import raster, texture
from .geometry import lenses, yaw
from .surface_mesh import Mesh, build


@dataclass
class Asset:
    mesh: Mesh
    atlas: np.ndarray
    floor: np.ndarray
    shadow: np.ndarray
    wheel: np.ndarray
    phase: np.ndarray


def _roll(track, motion, radius):
    """Travel relative to the road determines wheel phase, including in reverse."""
    from scipy.ndimage import gaussian_filter1d

    indices = slice(track.first, track.stop)
    world = motion.to_world(track.centres, indices)
    axes = motion.angle[indices] + track.angles
    tangent = (np.unwrap(axes)[1:] + np.unwrap(axes)[:-1]) * 0.5
    dx, _, dz = np.diff(world, axis=0).T
    ds = dx * np.sin(tangent) + dz * np.cos(tangent)
    if len(ds) > 2:
        ds = gaussian_filter1d(ds, 1.3, mode="nearest")
    return np.r_[0, np.cumsum(ds / radius)]


def _shadow(track, mesh):
    """Ambient occlusion under the chassis, with a tighter lobe at each tire contact."""
    w, _, length = track.size
    dx, dz = 0.5 * w + 0.77, 0.5 * length + 0.83
    x, z = np.mgrid[-dx:dx:128j, -dz:dz:256j]
    kx = np.abs(x) - w * 0.33
    kz = np.abs(z) - length * 0.375
    dist = np.hypot(np.maximum(kx, 0), np.maximum(kz, 0)) - 0.129
    alpha = 0.38 * np.exp(-(np.maximum(dist, 0) ** 2) / 0.104)
    alpha += 0.31 * np.exp(-(np.maximum(dist + 0.07, 0) ** 2) / 0.028)
    for axle in mesh.axles:
        alpha += 0.41 * np.exp(-((abs(x) - 0.435 * w) ** 2 / 0.023 + (z - axle) ** 2 / 0.074))
    floor = np.array([[-dx, 0, -dz], [-dx, 0, dz], [dx, 0, dz], [dx, 0, -dz]])
    return floor, (255 * alpha.clip(0, 0.92)).astype(np.uint8)


def _bounds(chase, p, margin=2):
    if np.max(p[:, 2]) < 0.1:
        return None
    x0 = max(0, int(np.min(p[:, 0])) - margin)
    y0 = max(0, int(np.min(p[:, 1])) - margin)
    x1 = min(chase.width, int(np.max(p[:, 0])) + margin + 1)
    y1 = min(chase.height, int(np.max(p[:, 1])) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _cast(chase, frame, depth, asset, centre, angle, alpha):
    import cv2

    points = chase.project(centre + yaw(asset.floor, angle), depth=True)
    roi = _bounds(chase, points)
    if not roi or points[:, 2].min() < 0.15:
        return
    x, y, w, h = roi
    a, b = np.array(asset.shadow.shape) - 1
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [b, 0], [b, a], [0, a]]), np.float32(points[:, :2] - [x, y])
    )
    shade = cv2.warpPerspective(asset.shadow, matrix, (w, h))
    if depth is not None:
        v = (np.arange(y, y + h) - 0.5 * chase.height) / chase.focal
        road = (chase.up - centre[1]) / np.maximum(0.001, v * np.cos(chase.tilt) + np.sin(chase.tilt))
        shade[depth[y : y + h, x : x + w] < road[:, None] - 0.05] = 0
    patch = frame[y : y + h, x : x + w]
    cv2.multiply(patch, cv2.cvtColor((255 - alpha * shade).astype(np.uint8), cv2.COLOR_GRAY2BGR), patch, scale=1 / 255)


def _paint(chase, frame, depth, asset, centre, angle, alpha, phase):
    import cv2

    mesh = asset.mesh
    points = chase.project(centre + yaw(mesh.xyz, angle), depth=True).astype(np.float32)
    roi = _bounds(chase, points)
    if not roi:
        return
    x, y, w, h = roi
    # A small offscreen tile gives slanted silhouettes, mirrors and wheels
    # antialiased edges while retaining the depth of the existing ego vehicle.
    # Two diagonal samples per pixel on large panels. Small distant features
    # benefit from a full 2 x 2 grid, particularly narrow chrome strips.
    stagger = w * h > 59000
    scale = (1 if stagger else 2, 2)
    extent = (w * scale[0], h * scale[1])
    points[:, :2] = (points[:, :2] - [x, y] + 0.5) * scale - 0.5
    points[points[:, 2] < 0.08, 2] = -1
    attrs = np.empty((len(points), 4), np.float32)
    attrs[:, :2] = mesh.uv
    # The tire and rim are solids of revolution. Rotate their texture around
    # the axle and leave the circular profile (and tire contact) invariant.
    i, j, d, _ = mesh.charts["wheel"]
    hub = np.float32([i + 0.5 * (d - 1), j + 0.5 * (d - 1)])
    c, s = np.cos(phase), np.sin(phase)
    attrs[asset.wheel, :2] = (mesh.uv[asset.wheel] - hub) @ np.float32([[c, s], [-s, c]]) + hub
    eye = yaw(chase.eye - centre, -angle).astype(np.float32)
    ray = eye - mesh.xyz
    cosine = np.einsum("ij,ij->i", ray, mesh.normal) / np.maximum(0.05, np.linalg.norm(ray, axis=1))
    attrs[:, 2] = 0.96 + 0.05 * np.maximum(mesh.normal[:, 1], 0)
    attrs[:, 3] = 8 * (1 - np.clip(abs(cosine), 0, 1)) ** 4
    z = np.full(extent[::-1], np.inf, np.float32)
    color = np.zeros((*z.shape, 3), np.uint8)
    raster.draw(points, mesh.faces, attrs, asset.atlas, z, color, mesh.body_faces, stagger)
    patch = frame[y : y + h, x : x + w]
    depth_patch = depth[y : y + h, x : x + w]
    covered = z < cv2.resize(depth_patch, extent, interpolation=cv2.INTER_NEAREST)
    if not covered.any():
        return
    mixed = cv2.resize(patch, extent, interpolation=cv2.INTER_NEAREST)
    cv2.copyTo(color, covered.view(np.uint8), mixed)
    mixed = cv2.resize(mixed, (w, h), interpolation=cv2.INTER_AREA)
    z = np.minimum(z[::2], z[1::2])
    if not stagger:
        z = np.minimum(z[:, ::2], z[:, 1::2])
    if alpha > 0.5:
        np.minimum(depth_patch, z, out=depth_patch)
    if alpha >= 1:
        patch[:] = mixed
    else:
        cv2.addWeighted(patch, 1 - alpha, mixed, alpha, 0, patch)


class Traffic:
    """Prepare fixed multi-view textures, then render any exposure in arbitrary order."""

    def __init__(self, rec, motion, tracks, chase, cache):
        self.chase = chase
        self.motion = motion
        self.tracks = tracks
        rig = lenses(motion.align)
        self.paths = texture.prepare(rec, tracks, rig, cache)
        self._asset = lru_cache(maxsize=12)(self._load)
        self._depth = np.empty((chase.height, chase.width), np.float32)

    def _load(self, uid):
        import cv2

        path, res = self.paths[uid]
        atlas = cv2.imread(str(path))
        track = next(t for t in self.tracks if t.uid == uid)
        mesh = build(track.kind, track.size, res)
        if atlas is None or atlas.shape[1::-1] != mesh.atlas_size:
            raise OSError(f"invalid traffic atlas: {path}")
        u, v, d, _ = mesh.charts["wheel"]
        wheel = np.flatnonzero((mesh.uv[:, 1] >= v) & (mesh.uv[:, 0] < u + d))
        return Asset(mesh, atlas, *_shadow(track, mesh), wheel, _roll(track, self.motion, mesh.radius))

    def render(self, bgr, index, ego_depth=None):
        """Draw in place, respecting any existing metric depth buffer. Never mutate the caller's depth."""
        if bgr.shape != (*self._depth.shape, 3) or bgr.dtype != np.uint8:
            raise ValueError("the traffic frame must match the chase camera dimensions and be uint8 BGR")
        cars = []
        for t in self.tracks:
            pose = t.pose(index)
            if pose is None:
                continue
            centre, angle, opacity = pose
            if opacity < 0.002 or centre[2] + self.chase.back + t.size[2] * 0.65 < 0:
                continue
            asset = self._asset(t.uid)
            cars.append((asset, centre, angle, min(1.0, opacity), asset.phase[index - t.first]))
        if not cars:
            return
        if ego_depth is None:
            self._depth.fill(np.inf)
        else:
            self._depth[:] = ego_depth
        for args in cars:
            _cast(self.chase, bgr, ego_depth, *args[:-1])
        for args in sorted(cars, key=lambda car: -car[1][2]):
            _paint(self.chase, bgr, self._depth, *args)

    def close(self):
        self._asset.cache_clear()
