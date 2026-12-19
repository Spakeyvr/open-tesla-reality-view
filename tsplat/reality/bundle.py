"""Refine survey poses from masked static tracks before reconstructing a chunk.

One small rotation per exposure time acts on the entire rigid array. The pivot,
camera-to-camera transforms, optics and metric scale stay fixed. This is less
flexible than fitting independent intrinsics, but avoids turning poor overlap
or nearly straight motion into spurious changes of focal length or mount pose.

All matching happens on reduced pinholes. The optimizer works in the original
pixel coordinates, holds entire landmarks out of the fit and leaves the input
untouched if coverage or predictive improvement is insufficient.
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from .geometry import MOUNT


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _apply(matrix, vectors):
    return np.einsum("nij,nj->ni", matrix, vectors)


@dataclass
class _Rig:
    axis: np.ndarray
    centre: np.ndarray
    principal: np.ndarray
    focal: np.ndarray
    camera: np.ndarray
    time: np.ndarray
    pivot: np.ndarray
    distance: np.ndarray

    @classmethod
    def from_shots(cls, shots):
        views = [view for active in shots.values() for view in active]
        camera = np.array([name for name, active in shots.items() for _ in active])
        axis = np.array([v.axis for v in views], dtype=float)
        centre = np.array([v.centre for v in views], dtype=float)
        frames, time = np.unique([v.frame for v in views], return_inverse=True)
        # Invert the horizontal rectification rotation in survey.Rectify.
        # The common calibrated height offset is immaterial to a sub-degree turn.
        origins = centre.copy()
        for name in shots:
            if name in MOUNT:
                mount = MOUNT[name]
                rect = Rotation.from_euler("y", mount[0], degrees=True).as_matrix() @ np.diag([1, -1, 1])
                origins[camera == name] -= axis[camera == name] @ (rect.T @ mount[3])
        pivot = np.array([np.median(origins[time == j], axis=0) for j in range(len(frames))])
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pivot, axis=0), axis=1))]
        return cls(
            axis,
            centre,
            np.array([v.lens.centre for v in views]),
            np.array([v.lens.focal for v in views]),
            camera,
            time,
            pivot,
            distance,
        )

    def rotated(self, angles):
        rotation = Rotation.from_rotvec(angles).as_matrix()[self.time]
        pivot = self.pivot[self.time]
        return replace(self, axis=rotation @ self.axis, centre=pivot + _apply(rotation, self.centre - pivot))

    def rays(self, i, uv):
        xy = (uv - self.principal[i]) / self.focal[i, None]
        return _apply(self.axis[i], np.column_stack([xy, np.ones(len(xy))]))


def _describe(local, view, sift):
    import cv2

    folder = local / "images"
    path = folder / view.filename
    mask = folder / "masks" / f"{view.stem}.png"
    if not path.is_file() or not mask.is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    if image is None or valid is None or valid.shape != image.shape or image.shape[::-1] != view.lens.shape:
        return None
    w, h = view.lens.shape
    scale = min(1.0, 720.0 / w)
    size = round(scale * w), round(scale * h)
    grey = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    # Reserve the near ground for terrain. Its highly oblique projection and
    # vehicle reflections are particularly unreliable for pose estimation.
    valid[int(view.lens.centre[1] + 0.155 * view.lens.focal) :] = 0
    valid = cv2.erode(cv2.resize(valid, size, interpolation=cv2.INTER_AREA), np.ones((5, 5), "uint8"))
    points, desc = sift.detectAndCompute(grey, (valid > 192).astype("uint8"))
    if desc is None or len(points) < 2:
        return None
    uv = (np.array([p.pt for p in points]) + 0.5) * np.divide([w, h], size) - 0.5
    desc = np.sqrt(desc / np.maximum(1.0, desc.sum(axis=1, keepdims=True)))
    return uv, desc


def _pairs(rig):
    """Short and longer temporal baselines plus overlap across adjacent lenses."""
    ids = {name: np.flatnonzero(rig.camera == name) for name in np.unique(rig.camera)}
    for rows in ids.values():
        for gap in (1, 3):
            yield from zip(rows[:-gap], rows[gap:], strict=True)
    s = rig.distance[rig.time]
    for side in ("left", "right"):
        pillar = side + "_pillar"
        repeater = side + "_repeater"
        for first, second, steps in (
            ("front", pillar, [16, 30, 55, 90]),
            (pillar, repeater, [0, 8, 18, 40]),
            (repeater, "back", [0, 8, 18, 38]),
        ):
            if first not in ids or second not in ids:
                continue
            b = ids[second]
            for i in ids[first]:
                gap = abs(s[b, None] - s[i] - steps)
                for k in np.unique(gap.argmin(axis=0)):
                    if gap[k].min() < 4:
                        yield i, b[k]


def _matches(local, views, rig):
    import cv2

    def describe(view):
        return _describe(local, view, cv2.SIFT_create(nfeatures=760, contrastThreshold=0.013))

    def compare(indices):
        i, j = indices
        if features[i] is None or features[j] is None:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        x, a = features[i]
        y, b = features[j]
        ratio = 0.8 if rig.camera[i] == rig.camera[j] else 0.76
        # RootSIFT, mutual nearest neighbours, ratio test in both directions.
        ab = matcher.knnMatch(a, b, k=2)
        ba = matcher.knnMatch(b, a, k=2)
        pairs = [
            (u.queryIdx, u.trainIdx)
            for u, v in ab
            if u.distance < ratio * v.distance
            and ba[u.trainIdx][0].trainIdx == u.queryIdx
            and u.distance < ratio * ba[u.trainIdx][1].distance
        ]
        if pairs:
            first, second = np.array(pairs).T
            return np.column_stack([np.tile([i, j], (len(first), 1)), x[first], y[second]])
        return None

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        features = list(pool.map(describe, views))
        result = [p for p in pool.map(compare, _pairs(rig)) if p is not None]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return np.concatenate(result) if result else np.empty((0, 6))


@dataclass
class _Tracks:
    key: np.ndarray
    view: np.ndarray
    uv: np.ndarray

    @property
    def count(self):
        return int(self.key.max(initial=-1)) + 1

    def subset(self, keep):
        _, new = np.unique(self.key[keep], return_inverse=True)
        return _Tracks(new, self.view[keep], self.uv[keep])

    def sum(self, x):
        flat = x.reshape(len(x), -1)
        return np.column_stack([np.bincount(self.key, w) for w in flat.T]).reshape((self.count,) + x.shape[1:])


def _link(rig, matches):
    """Discard implausible two-ray depths, then require unique multi-view tracks."""
    i, j = matches[:, :2].astype(int).T
    p = rig.rays(i, matches[:, 2:4])
    q = rig.rays(j, matches[:, 4:6])
    d = rig.centre[j] - rig.centre[i]
    normal = np.cross(p, q)
    denom = np.maximum(1.0e-10, _dot(normal, normal))
    a = _dot(np.cross(d, q), normal) / denom
    b = _dot(np.cross(d, p), normal) / denom
    # The separation of the two closest points should be small relative
    # to the observation footprints at their respective depths.
    distance = abs(_dot(d, normal)) / np.sqrt(denom)
    tolerance = np.hypot(a / rig.focal[i], b / rig.focal[j])
    ok = (a > 2) & (b > 2) & (a < 420) & (b < 420) & (denom > 1.0e-6)
    ok &= distance < tolerance * np.where(rig.camera[i] == rig.camera[j], 4.0, 9.0)
    uv = np.vstack([matches[ok, 2:4], matches[ok, 4:6]])
    index = np.r_[i[ok], j[ok]]
    # Collapse multiple SIFT orientations at one subpixel keypoint.
    tag = (
        (index.astype(np.int64) << 34)
        + (np.rint(uv[:, 0] * 8).astype(np.int64) << 17)
        + np.rint(uv[:, 1] * 8).astype(np.int64)
    )
    _, rows, key = np.unique(tag, return_index=True, return_inverse=True)
    graph = sparse.coo_matrix((np.ones(len(key) // 2), tuple(key.reshape(2, -1))), shape=(len(rows), len(rows)))
    _, label = sparse.csgraph.connected_components(graph, directed=False)
    count = np.bincount(label)
    address = label.astype("int64") * len(rig.time) + index[rows]
    unique, collisions = np.unique(address, return_counts=True)
    viable = (count >= 3) & (count < 100)
    viable[unique[collisions > 1] // len(rig.time)] = False
    obs = _Tracks(label, index[rows], uv[rows])
    # Bound sparse Jacobian memory in densely textured scenes.
    if count[viable].sum() > 90000:
        order = np.random.default_rng(108).permutation(np.flatnonzero(viable))
        viable[order[np.cumsum(count[order]) > 90000]] = False
    return obs.subset(viable[label])


def _project(rig, obs, xyz):
    i = obs.view
    world = xyz[obs.key] - rig.centre[i]
    axis = rig.axis[i].transpose(0, 2, 1)
    local = _apply(axis, world)
    z = np.maximum(local[:, 2], 0.1)
    xy = local[:, :2] / z[:, None]
    error = xy * rig.focal[i, None] + rig.principal[i] - obs.uv
    differential = (rig.focal[i] / z)[:, None, None] * (
        np.eye(2, 3)[None, :, :] - xy[:, :, None] * np.array([0.0, 0.0, 1.0])
    )
    return error, differential @ axis, local[:, 2]


def _points(rig, obs):
    x = rig.rays(obs.view, obs.uv)
    x /= np.linalg.norm(x, axis=1)[:, None]
    proj = np.eye(3) - x[:, :, None] * x[:, None, :]
    centres = rig.centre[obs.view]
    xyz = np.linalg.solve(obs.sum(proj) + np.eye(3) * 1.0e-9, obs.sum(_apply(proj, centres))[..., None])[:, :, 0]
    for _ in range(3):
        error, jac, _ = _project(rig, obs, xyz)
        trans = jac.transpose(0, 2, 1)
        h = obs.sum(trans @ jac) + 1.0e-5 * np.eye(3)
        grad = obs.sum(_apply(trans, error))
        xyz -= np.linalg.solve(h, grad[..., None])[:, :, 0]
    return xyz


def _usable(rig, obs):
    if obs.count < 90:
        return None
    r, _, z = _project(rig, obs, _points(rig, obs))
    bad = (z <= 2) | (z > 350) | (np.linalg.norm(r, axis=1) > 18)
    mean = obs.sum(_dot(r, r)) / np.bincount(obs.key)
    keep = (mean < 25) & (np.bincount(obs.key, weights=bad) == 0)
    obs = obs.subset(keep[obs.key])
    support = np.bincount(rig.time[obs.view], minlength=len(rig.pivot))
    if obs.count < 90 or np.mean(support >= 8) < 0.55:
        return None
    return obs


def _solve(rig, obs):
    """Robust bundle adjustment. Eliminate independent 3D points in 3x3 blocks.

    Each exposure contributes only three unknowns, with a zero-mean prior
    and a penalty on differences between consecutive corrections. The
    translation and radial terms are too weakly observable in straight driving.
    """
    n = len(rig.pivot)
    frames = rig.time[obs.view]
    # Adjacent reconstructions share their original pose at the boundaries.
    # Gradually release the constraint over the first and last few exposures.
    t = np.minimum(rig.distance, rig.distance[-1] - rig.distance)
    fade = np.clip(t / min(12.0, 0.25 * rig.distance[-1]), 0.0, 1.0)
    fade = fade * fade * (3.0 - 2.0 * fade)
    angles = np.zeros((n, 3))
    xyz = _points(rig, obs)
    differences = sparse.diags([-1.0, 1.0], [0, 3], shape=(3 * n - 3, 3 * n))
    prior = (sparse.eye(3 * n) + 3.0 * (differences.T @ differences)) * (0.7 / 0.0017) ** 2
    rows = np.repeat(np.arange(2 * len(frames)), 3)

    def jacobian(values, index, count):
        cols = index[:, None, None] * 3 + np.arange(3)
        return sparse.csr_matrix(
            (values.ravel(), (rows, np.broadcast_to(cols, values.shape).ravel())), shape=(2 * len(index), 3 * count)
        )

    for scale in np.geomspace(2.6, 0.65, 7):
        error, jac, _ = _project(rig.rotated(angles * fade[:, None]), obs, xyz)
        weight = 1 / np.sqrt(1 + _dot(error, error) / scale**2)
        jac *= weight[:, None, None]
        # The lever arm rotates with the sensor. Differentiate about the
        # shared vehicle pivot, not the individual camera centres.
        angular = np.cross(jac, (xyz[obs.key] - rig.pivot[frames])[:, None])
        angular *= fade[frames, None, None]
        e = (error * weight[:, None]).ravel()
        p = jacobian(jac, obs.key, obs.count)
        q = jacobian(angular, frames, n)
        blocks = obs.sum(jac.transpose(0, 2, 1) @ jac) + 1.0e-6 * np.eye(3)
        ids = np.arange(obs.count + 1, dtype=np.int32)
        inverse = sparse.bsr_matrix((np.linalg.inv(blocks), ids[:-1], ids), shape=(3 * obs.count, 3 * obs.count))
        coupling = p.T @ q
        reduced = inverse @ coupling
        h = q.T @ q - coupling.T @ reduced + prior
        g = p.T @ e
        rhs = q.T @ e - reduced.T @ g + prior @ angles.ravel()
        step = -sparse.linalg.spsolve(h.tocsc(), rhs, use_umfpack=False)
        if not np.isfinite(step).all():
            return None
        angles += step.reshape(-1, 3)
        xyz -= (inverse @ (g + coupling @ step)).reshape(-1, 3)
    angles *= fade[:, None]
    if np.max(np.linalg.norm(angles, axis=1)) > np.deg2rad(0.75):
        return None
    if np.max(np.linalg.norm(np.diff(angles, axis=0), axis=1)) > np.deg2rad(0.34):
        return None
    return angles


def _improves(original, candidate, test):
    """Compare independently retriangulated landmarks unseen by the solver."""

    def errors(rig):
        residual, _, depth = _project(rig, test, _points(rig, test))
        return np.where(depth > 1.0, np.linalg.norm(residual, axis=1), np.inf)

    a, b = errors(original), errors(candidate)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    if np.mean(np.minimum(b, 3.0)) >= 0.975 * np.mean(np.minimum(a, 3.0)):
        return False
    if np.percentile(b, 90) > 1.03 * np.percentile(a, 90):
        return False
    camera = original.camera[test.view]
    for name in np.unique(camera):
        use = camera == name
        if use.sum() >= 50 and np.median(b[use]) > 1.12 * np.median(a[use]) + 0.08:
            return False
    return True


def _candidate(rig, matches):
    obs = _usable(rig, _link(rig, matches))
    if obs is None:
        return None
    train = np.ones(obs.count, bool)
    train[np.random.default_rng(42).permutation(obs.count)[: obs.count // 4]] = False
    angles = _solve(rig, obs.subset(train[obs.key]))
    if angles is None:
        return None
    candidate = rig.rotated(angles)
    return candidate if _improves(rig, candidate, obs.subset(~train[obs.key])) else None


def _write(path, shots, rig):
    """Replace only the image poses. Retain the survey's ID and camera ordering."""
    corrected = {}
    adjusted = {}
    for name, active in shots.items():
        updated = []
        for view in active:
            i = len(corrected)
            shot = replace(view, axis=rig.axis[i], centre=rig.centre[i])
            if shot.filename in corrected:
                return shots
            corrected[shot.filename] = shot
            updated.append(shot)
        adjusted[name] = updated
    # Only update the exact survey format with empty POINTS2D rows. Never
    # overwrite an unrelated COLMAP reconstruction or a partially written set.
    lines = path.read_text().splitlines()
    if len(lines) != 2 * len(corrected):
        return shots
    output = []
    for line, points in zip(lines[::2], lines[1::2], strict=True):
        fields = line.split()
        if len(fields) != 10 or points.strip() or fields[-1] not in corrected:
            return shots
        shot = corrected.pop(fields[-1])
        output.append(shot.info(fields[0], fields[8]))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text("".join(output))
        staged.replace(path)
    return adjusted


def refine(local: Path, shots: dict):
    """Return adjusted shots and atomically update the matching sparse images.txt.

    Weak texture, stationary captures, insufficient temporal overlap and
    unreliable solutions all preserve the original survey. No source images
    or descriptor caches are written. A user interrupt propagates to the CLI.
    """
    import cv2

    path = Path(local) / "sparse" / "images.txt"
    views = [view for active in shots.values() for view in active]
    if len(views) < 10 or not path.is_file():
        return shots
    rig = _Rig.from_shots(shots)
    if len(rig.pivot) < 8 or not np.isfinite(rig.distance).all() or rig.distance[-1] < 12.0:
        return shots
    threads = cv2.getNumThreads()
    try:
        # Apple GCD ignores positive counts. Use single-threaded OpenCV
        # inside two bounded workers and cancel queued jobs on interrupt.
        cv2.setNumThreads(0)
        matches = _matches(Path(local), views, rig)
        if len(matches) < 180:
            return shots
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _candidate(rig, matches)
    except (cv2.error, np.linalg.LinAlgError, FloatingPointError):
        return shots
    finally:
        cv2.setNumThreads(0 if threads == 1 else threads)
    if result is None:
        return shots
    return _write(path, shots, result)
