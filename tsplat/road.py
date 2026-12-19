"""Lift visible asphalt and lane markings into a continuous, road-aligned mesh.

The cameras are too low to see the ground under the car. The same patch is often visible
several frames earlier and later. Fuse those observations in 3D, keep the masked regions
empty, and taper to the original reconstruction beyond the driven corridor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from . import densify


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


class Road:
    """A local surface parameterized by distance along the drive and rightward offset in metres."""

    def __init__(self, path: dict, points: np.ndarray):
        self.up = unit(np.array(path["up"], float))
        self.mpu = float(path["metresPerUnit"])
        pos = np.array([f["p"] for f in path["frames"]], float)
        self.t = np.array([f["t"] for f in path["frames"]])
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))] * self.mpu
        keep = np.r_[True, np.diff(self.s) > 0.02]
        if keep.sum() < 3 or self.s[-1] < 2:
            raise ValueError("the road needs a moving camera path")
        self.length = self.s[-1]
        self.knots = np.linspace(0, self.length, int(np.ceil(self.length * 4)) + 1)
        p = CubicSpline(self.s[keep], pos[keep], bc_type="natural")(self.knots)
        c = p - self.up * (path["camHeight"] / self.mpu)
        # Smooth vertical suspension motion while retaining grade and camber.
        h = c @ self.up
        c += np.outer(gaussian_filter1d(h, 6, mode="nearest") - h, self.up)
        self.centre = CubicSpline(self.knots, c, bc_type="natural")
        tangent = np.gradient(c, axis=0)
        right = unit(gaussian_filter1d(np.cross(unit(tangent), self.up), 6, axis=0, mode="nearest"))
        self.axis = CubicSpline(self.knots, right, bc_type="natural")
        self.tree = cKDTree(c)
        self.heights = self._height_map(points.reshape(-1, 3))

    def local(self, xyz: np.ndarray):
        """Return road distance, rightward offset and height relative to the camera path."""
        xyz = np.atleast_2d(xyz)
        _, i = self.tree.query(xyz)
        s = self.knots[i]
        diff = (xyz - self.centre(s)) * self.mpu
        right = self.axis(s)
        along = (diff * unit(np.cross(self.up, right))).sum(1)
        return s + along, (diff * right).sum(1), diff @ self.up

    def _height_map(self, xyz: np.ndarray):
        # Robustly fit residuals from nearby static landmarks on a 1 m x 0.5 m grid.
        # Cap each cell's influence so heavily textured curbs cannot dominate.
        s, side, height = self.local(xyz)
        keep = (np.abs(side) <= 11) & (np.abs(height) < 0.31) & (s >= 0) & (s <= self.length)
        ix = np.rint(s[keep]).astype(int), np.rint(side[keep] * 2).astype(int) + 22
        h = height[keep]
        shape = (int(np.ceil(self.length)) + 1, 45)
        fit = np.zeros(shape)
        for _ in range(3):
            mass, accum = np.zeros(shape), np.zeros(shape)
            w = 1 / (1 + ((h - fit[ix]) / 0.089) ** 2)
            np.add.at(mass, ix, w)
            np.add.at(accum, ix, w * h)
            scale = np.maximum(mass / 5, 1)
            fit = gaussian_filter(accum / scale, (2.6, 1.65)) / (gaussian_filter(mass / scale, (2.6, 1.65)) + 0.09)
        return fit

    def xyz(self, s, side):
        s, side = np.broadcast_arrays(np.asarray(s, float), np.asarray(side, float))
        a = np.clip(s, 0, self.length)
        right = unit(self.axis(a))
        p = self.centre(a)
        p += np.expand_dims((s - a) / self.mpu, -1) * np.cross(self.up, right)
        height = map_coordinates(self.heights, [a.ravel(), side.ravel() * 2 + 22], mode="nearest", order=1)
        offset = np.expand_dims(side, -1) * right + height.reshape((*s.shape, 1)) * self.up
        return p + offset / self.mpu

    def grid(self, start: float, length: float, half: float, rate: int):
        ss = start + np.arange(round(length * rate) + 1) / rate
        dd = np.arange(round(2 * half * rate) + 1) / rate - half
        return self.xyz(ss[:, None], dd[None, :]).astype(np.float32)


def project(xyz, view, cam, mpu):
    """Undistorted PINHOLE projection at pixel centres. Weight nearby, central, less oblique rays."""
    w, h, fx, fy, cx, cy = cam
    x, y, z = np.moveaxis((xyz - view.centre.astype("f")) @ view.R.T.astype("f"), -1, 0)
    depth = np.maximum(z, 0.1)
    u, v = fx * x / depth + cx - 0.5, fy * y / depth + cy - 0.5
    r2 = (x * x + y * y + z * z) * mpu**2
    border = np.minimum(np.minimum(u, w - 1 - u), np.minimum(v, h - 1 - v))
    valid = (border > 1) & (z > 0.2) & (r2 < 20**2)
    cos2 = np.maximum(z, 0) ** 2 * mpu**2 / (r2 + 0.01)
    weight = (fx / 800) ** 2 * (27 / (r2 + 20)) ** 1.4 * cos2 * np.clip(border / 85, 0, 1)
    weight *= np.clip((20 - np.sqrt(r2)) / 4, 0, 1)
    return u, v, weight * valid


def fuse(dense: Path, road: Road, views, cams, start, length, half, ppm):
    import cv2

    # Project a coarse lattice. Upsampling its smooth pixel coordinates costs much less
    # than evaluating the camera transform independently for every output texel.
    rate = 8
    lattice = road.grid(start, length, half, rate)
    height, width = round(length * ppm), round(half * 2 * ppm)
    surface = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width), np.float32)
    n = 0
    for view in views:
        if np.min(np.linalg.norm(lattice[::16, ::16] - view.centre, axis=-1)) * road.mpu > 22:
            continue
        u, v, w = project(lattice, view, cams[view.cam], road.mpu)
        r, c = np.where(w > 0.00005)
        if not len(r):
            continue
        y0, y1 = max(0, int((r.min() - 1) * ppm / rate)), min(height, int((r.max() + 1) * ppm / rate))
        x0, x1 = max(0, int((c.min() - 1) * ppm / rate)), min(width, int((c.max() + 1) * ppm / rate))
        a, b = np.meshgrid(
            (np.arange(x0, x1, dtype="f") + 0.5) * rate / ppm, (np.arange(y0, y1, dtype="f") + 0.5) * rate / ppm
        )
        mx, my, mass = [cv2.remap(q, a, b, cv2.INTER_LINEAR) for q in (u, v, w)]
        im = cv2.imread(str(dense / "images" / view.name))
        mask_path = dense / "images/masks" / (Path(view.name).stem + ".png")
        if im is None or not mask_path.is_file():
            raise ValueError(f"missing undistorted image or exclusion mask for {view.name}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        # A hard switch between the six cameras imprints the silhouette of the ego
        # mask on the asphalt, repeated every few metres. Fade *inside* the valid
        # region and still require an unmasked pixel at full image resolution.
        valid = cv2.remap(mask, mx, my, cv2.INTER_LINEAR) > 245
        small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        edge = cv2.distanceTransform((small > 245).astype("uint8"), cv2.DIST_L2, 3)
        feather = cv2.remap(edge, (mx - 1.5) / 4, (my - 1.5) / 4, cv2.INTER_LINEAR)
        mass *= valid * np.clip(feather / 18, 0, 1)
        if not np.any(mass):
            continue
        # The rear lens is particularly wide. Use it mainly to fill blind spots.
        if view.name.startswith("back/"):
            mass *= 0.20
        rgb = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
        surface[y0:y1, x0:x1] += rgb * mass[:, :, None]
        weights[y0:y1, x0:x1] += mass
        n += 1
    surface /= np.maximum(weights[:, :, None], 1e-7)
    blur = cv2.GaussianBlur(surface, (0, 0), 1.45)
    surface += 0.55 * (surface - blur)
    d = abs((np.arange(width) + 0.5) / ppm - half)
    s = start + (np.arange(height) + 0.5) / ppm
    edge = np.clip((half - d) / 2.8, 0, 1)[None, :] * np.clip(np.minimum(s + 6, road.length + 6 - s) / 4, 0, 1)[:, None]
    alpha = np.clip(weights * 32, 0, 1) * edge**2 * (3 - 2 * edge)
    rgba = np.dstack((surface[:, :, ::-1], 255 * alpha)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgba), n, float((alpha[:, abs(d) < 2] > 0.8).mean())


def build(work: Path, ppm: int = 48, half: int = 9):
    if not 8 <= ppm <= 96 or not 4 <= half <= 12:
        raise SystemExit("use 8–96 pixels per metre and a half-width of 4–12 m")
    try:
        import cv2
    except ImportError as e:
        raise SystemExit("the road atlas needs OpenCV (install the movers extra)") from e
    cv2.setNumThreads(3)
    dense = work / "dense_base"
    if not (dense / "sparse/images.txt").is_file() or not (work / "calibration.json").is_file():
        raise SystemExit("calibrate the synchronized rig first, including undistortion")
    if not json.loads((work / "meta.json").read_text()).get("mask_movers"):
        raise SystemExit("run segment before calibration so traffic is excluded from the road")
    viewer = work / "viewer"
    path = json.loads((viewer / "path.json").read_text())
    cams, views, points = densify.read_model(dense / "sparse")
    road = Road(path, np.asarray(list(points.values())))
    target = viewer / "road"
    target.mkdir(exist_ok=True)
    tiles = []
    coverage = []
    for i, start in enumerate(range(-6, int(np.ceil(road.length)) + 6, 32)):
        length = min(32, int(np.ceil(road.length)) + 6 - start)
        tile, n, covered = fuse(dense, road, views, cams, start, length, half, ppm)
        mesh = road.grid(start, length, half, 2)
        name = f"road/{i:03}.webp"
        tile.save(viewer / name, quality=95, method=4)
        tiles.append(
            {"map": name, "rows": len(mesh), "cols": len(mesh[0]), "xyz": mesh.astype(float).round(5).ravel().tolist()}
        )
        print(f"Road {start:4} to {start + length:4} m · {n} views · {covered:.0%} centre coverage", flush=True)
        coverage.append((covered, length))
    doc = {
        "tiles": tiles,
        "pixelsPerMetre": ppm,
        "halfWidth": half,
        "centreCoverage": sum(c * m for c, m in coverage) / sum(m for _, m in coverage),
    }
    (viewer / "road.json").write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")))
    return road
