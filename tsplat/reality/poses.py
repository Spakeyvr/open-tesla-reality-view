"""Refine relative rig motion from static feature tracks, with metric wheel odometry."""

from __future__ import annotations

import hashlib
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .geometry import lenses
from .recording import Reader

SHAPE = (960, 622)


def _track(a, b, boxes):
    import cv2

    w, h = SHAPE
    mask = np.zeros_like(a)
    mask[int(0.06 * h) : int(0.78 * h), 12:-12] = 255
    for box in boxes:
        x, y, u, v = (box * [w, h, w, h]).astype(int)
        mask[max(0, y - 6) : v + 6, max(0, x - 6) : u + 6] = 0
    p = cv2.goodFeaturesToTrack(a, 450, 0.002, 11, mask=mask, blockSize=5)
    if p is None:
        return np.empty((0, 4))
    args = dict(winSize=(21, 21), maxLevel=3)
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **args)
    r, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **args)
    keep = (ok & back).ravel().astype(bool) & (err.ravel() < 21)
    keep &= np.linalg.norm(r - p, axis=2).ravel() < 0.75
    keep &= (q[:, 0, 0] > 6) & (q[:, 0, 0] < w - 6) & (q[:, 0, 1] > 6) & (q[:, 0, 1] < 0.82 * h)
    return np.column_stack([p[keep, 0], q[keep, 0]])


def _pairs(rec, boxes, cache, *, cancel=None):
    import cv2

    step = max(1, round(float(rec.fps) / 12))
    with Reader() as reader:
        for clip in rec.clips:
            front = clip.streams["front"]
            n = len(front.pts)
            indices = np.unique(np.r_[np.arange(0, n, step), n - 1])
            key = hashlib.sha256(f"lk1/{front.digest}/{step}/{SHAPE}".encode())
            masks = []
            for i in indices:
                x = clip.first + i
                candidates = range(max(clip.first, x - step // 2), min(clip.first + n, x + step // 2 + 1))
                near = min(candidates, key=lambda j: (j not in boxes, abs(j - x)))
                region = np.array(boxes.get(near, []), np.float32)
                masks.append(region)
                key.update(len(region).to_bytes(4, "little") + region.tobytes())
            file = cache / (key.hexdigest() + ".npz")
            if not file.exists():
                print(f"{clip.stamp} • tracking static landmarks", flush=True)
                previous = None
                chunks = []
                for k, i in enumerate(indices):
                    if cancel is not None and cancel.is_set():
                        raise KeyboardInterrupt
                    rgb = reader.frame(front, int(i))
                    gray = cv2.cvtColor(cv2.resize(rgb, SHAPE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    if previous is not None:
                        coords = _track(previous, gray, masks[k - 1])
                        chunks.append(np.column_stack([np.tile([indices[k - 1], i], (len(coords), 1)), coords]))
                    previous = gray
                pairs = np.concatenate(chunks).astype(np.float32) if chunks else np.empty((0, 6), np.float32)
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    staged = Path(tmp) / "pairs.npz"
                    np.savez(staged, pairs=pairs)
                    staged.replace(file)
            with np.load(file, allow_pickle=False) as data:
                pairs = data["pairs"]
            pairs[:, :2] += clip.first
            yield pairs


def _boxes(observations):
    boxes = defaultdict(list)
    for o in observations:
        if o.camera == "front":
            boxes[o.index].append(o.box / np.tile(o.shape, 2))
    return boxes


def _increment(p, q, ds, prior, lever):
    """Robust generalized epipolar fit, in the first rig frame.

    Relative rotation maps the later ray into the earlier frame. A camera
    offset from the rear axle also moves when the car rotates. Wheel odometry
    supplies the otherwise unobservable monocular scale. Two nuisance terms
    allow for slip and suspension movement in the translation direction.
    """
    half = 0.5 * prior
    R = Rotation.from_rotvec([0, prior, 0]).as_matrix()
    arm = R @ lever
    t = ds * np.array([np.sin(half), 0, np.cos(half)]) + arm - lever
    ep = np.cross(p, t)
    length = np.linalg.norm(ep, axis=1)
    valid = length > max(0.025 * abs(ds), 0.005)
    if np.count_nonzero(valid) < 20:
        return None
    p = p[valid]
    q = q[valid] @ R.T
    normal = ep[valid] / length[valid, None]
    residual = np.einsum("ij,ij->i", normal, q)
    # Derivative of (p cross t) dot q. Freeze the Sampson denominator
    # within this small update, robustifying in angular image units.
    dt = np.cross(q, p) / length[valid, None]
    jac = np.cross(q, normal) + np.cross(arm, dt)
    jac[:, 1] += dt @ (ds * 0.5 * np.array([np.cos(half), 0, -np.sin(half)]))
    A = np.column_stack([jac, ds * dt[:, :2]])
    sigma = np.array([0.004, 0.003, 0.003, 0.009, 0.018])
    reg = np.diag((0.001 / sigma) ** 2)
    delta = np.zeros(5)
    for scale in (0.004, 0.0015, 0.0007, 0.00045):
        e = residual + A @ delta
        w = 1 / (1 + (e / scale) ** 2)
        aw = A.T * w
        delta = np.linalg.solve(aw @ A + reg, -aw @ residual)
    if np.count_nonzero(abs(residual + A @ delta) < 0.0015) < 20 or np.any(abs(delta) > 5 * sigma):
        return None
    return delta


def _measure(rec, motion, pairs, cancel=None):
    lens = lenses(motion.align)["front"]
    lever = lens.centre + [0, 0, 1.4]
    records = []
    group = np.cumsum(rec.cut)
    for chunk in pairs:
        if cancel is not None and cancel.is_set():
            raise KeyboardInterrupt
        if not len(chunk):
            continue
        rays = lens.rays(chunk[:, 2:].reshape(-1, 2), SHAPE).reshape(-1, 2, 3)
        starts = np.r_[0, np.flatnonzero(np.diff(chunk[:, 0])) + 1]
        for lo, hi in zip(starts, np.r_[starts[1:], len(chunk)], strict=True):
            if cancel is not None and cancel.is_set():
                raise KeyboardInterrupt
            i, j = map(int, chunk[lo, :2])
            dt = rec.time[j] - rec.time[i]
            ds = motion.distance[j] - motion.distance[i]
            if group[i] != group[j] or not 0 < dt < 0.2 or ds < 0.035:
                continue
            if motion.speed[i] + motion.speed[j] < 0:
                ds = -ds
            prior = motion.angle[j] - motion.angle[i]
            result = _increment(rays[lo:hi, 0], rays[lo:hi, 1], ds, prior, lever)
            if result is not None:
                records.append([i, j, *result])
    return np.asarray(records).reshape(-1, 7)


def _compose(rec, motion, edges):
    n = len(motion.angle)
    angles = np.array(motion.angle, dtype=float, copy=True)
    pos = np.array(motion.pos, dtype=float, copy=True)
    basis = Rotation.from_rotvec(np.column_stack([np.zeros(n), angles, np.zeros(n)])).as_matrix()
    for start, stop in rec.groups():
        lo, hi = np.searchsorted(edges[:, 0], [start, stop])
        if lo == hi:
            continue
        i, j = edges[lo:hi, :2].astype(int).T
        corr = edges[lo:hi, 2:]
        k = slice(start, stop)
        time = rec.time[k]
        dt = np.diff(time, prepend=time[0])
        distance = motion.distance[k]
        ds = np.diff(distance, prepend=distance[0]) * np.sign(motion.speed[k] + np.roll(motion.speed[k], 1))
        # Fill per-frame increments, leaving unsupported USB gaps on the
        # original trajectory. Do not accumulate optical noise at rest.
        t0 = rec.time[i]
        t1 = rec.time[j]
        mid = (t0 + t1) / 2
        query = time - dt / 2
        nearest = np.searchsorted(mid, query)
        gap = np.minimum(
            abs(mid[np.maximum(nearest - 1, 0)] - query), abs(mid[np.minimum(nearest, len(mid) - 1)] - query)
        )
        trust = np.clip((0.3 - gap) / 0.2, 0, 1) * (abs(ds) > 1e-5) * (dt < 0.2)
        rates = corr[:, :3] / (t1 - t0)[:, None]
        changes = np.column_stack([np.interp(query, mid, x) for x in rates.T])
        # Respect the integrated rotation of every observed interval.
        # Linear interpolation of rates alone attenuates suspension motion.
        total = np.cumsum(changes * dt[:, None], axis=0)
        error = (corr[:, :3] - (total[j - start] - total[i - start])) / (t1 - t0)[:, None]
        interval = np.searchsorted(t1, query).clip(0, len(t1) - 1)
        changes += error[interval] * ((query >= t0[interval]) & (query <= t1[interval]))[:, None]
        pitch, yaw, roll = np.cumsum(changes * (dt * trust)[:, None], axis=0).T
        angles[k] += yaw
        hz = float(rec.fps)
        # Pitch and roll are relative observations. Bound long-term drift
        # instead of treating a persistent camera offset as an endless hill.
        active = np.flatnonzero((abs(ds) > 1e-6) | (np.arange(len(ds)) == 0))
        pitch[active] -= gaussian_filter1d(pitch[active], hz * 5, mode="nearest")
        roll[active] -= gaussian_filter1d(roll[active], hz * 5, mode="nearest")
        # No absolute gravity reference. Set the mean grade of each segment
        # to zero while retaining local undulations and camera-to-road pitch.
        grade = np.interp(query, mid, corr[:, 4]) * trust
        pitch += np.average(grade - pitch, weights=np.maximum(abs(ds), 1e-8))
        # Keep the entire rig fixed at a standstill, even after filtering.
        last = np.maximum.accumulate(np.where(abs(ds) > 1e-6, np.arange(len(ds)), 0))
        pitch, roll = pitch[last], roll[last]
        angles[k] = angles[k][last]
        basis[k] = Rotation.from_euler("YXZ", np.column_stack([angles[k], pitch, roll])).as_matrix()
        heading = (angles[k] + np.roll(angles[k], 1)) / 2
        slope = grade - (pitch + np.roll(pitch, 1)) / 2
        slope = gaussian_filter1d(slope, hz * 0.08, mode="nearest")
        slip = gaussian_filter1d(np.interp(query, mid, corr[:, 3]) * trust, hz * 0.08, mode="nearest")
        direction = np.column_stack([np.sin(heading + slip), slope, np.cos(heading + slip)])
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        axle = np.cumsum(direction * ds[:, None], axis=0)
        centre = axle + 1.4 * basis[k, :, 2]
        pos[k] = motion.pos[start] + centre - centre[0]
    result = replace(motion, pos=pos, angle=angles)
    result.basis = basis
    return result


def refine(rec, motion, observations, cache, *, cancel=None):
    """Return a separate metric Motion with local-to-world rotation per frame."""
    root = Path(cache) / "poses"
    root.mkdir(exist_ok=True, parents=True)
    boxes = _boxes(observations)
    key = hashlib.sha256(Path(__file__).read_bytes())
    key.update(repr((rec.fps, lenses(motion.align)["front"])).encode())
    for clip in rec.clips:
        key.update(clip.streams["front"].digest.encode())
    for arr in (motion.pos, motion.angle, motion.speed, motion.distance, motion.align, rec.cut, rec.time):
        key.update(np.ascontiguousarray(arr).tobytes())
    for i, items in sorted(boxes.items()):
        key.update(np.array([i, len(items)], np.int64).tobytes())
        key.update(np.array(items, np.float32).tobytes())
    target = root / (key.hexdigest() + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as data:
            result = replace(motion, pos=data["pos"], angle=data["angle"])
            result.basis = data["basis"]
            return result
    edges = _measure(rec, motion, _pairs(rec, boxes, root, cancel=cancel), cancel)
    result = _compose(rec, motion, edges)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "poses.npz"
        np.savez(staged, pos=result.pos, angle=result.angle, basis=result.basis)
        staged.replace(target)
    return result
