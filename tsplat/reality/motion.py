"""Short baseline visual odometry, mount alignment and telemetry integration without GPS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

from . import clearance
from .geometry import flat, lenses, yaw
from .recording import Reader, Recording

START = np.array([0.6, 0.2, -0.5, 0.0])
FLOW_SIZE = (768, 498)


def flow_pairs(a, b):
    """Both directions must agree. Keep road corner tracks spatially distributed."""
    import cv2

    h, w = a.shape
    mask = np.zeros_like(a)
    mask[int(0.55 * h) : int(0.975 * h), int(0.02 * w) : int(0.98 * w)] = 255
    p = cv2.goodFeaturesToTrack(a, 320, 0.002, 10, mask=mask, blockSize=5)
    if p is None:
        return np.empty((0, 4))
    args = dict(winSize=(21, 21), maxLevel=3)
    q, forward, error = cv2.calcOpticalFlowPyrLK(a, b, p, None, **args)
    r, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **args)
    valid = (forward & back).ravel().astype(bool) & (error.ravel() < 19)
    valid &= (np.linalg.norm(r - p, axis=2).ravel() < 0.9) & (q[:, 0, 1] > 0.55 * h) & (q[:, 0, 1] < 0.98 * h)
    valid &= (q[:, 0, 0] > 6) & (q[:, 0, 0] < w - 6)
    return np.column_stack([p[valid, 0], q[valid, 0]])


def _cached_measurements(path, length):
    """Treat a partial or damaged motion cache as a miss."""
    import zipfile

    try:
        with np.load(path, allow_pickle=False) as data:
            pairs, frames, sky = data["pairs"], data["frames"], data["sky"]
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 6
            or pairs.dtype.kind != "f"
            or not np.isfinite(pairs).all()
            or np.any((pairs[:, :2] < 0) | (pairs[:, :2] >= length))
            or frames.ndim != 1
            or frames.dtype.kind != "i"
            or np.any((frames < 0) | (frames >= length))
            or np.any(np.diff(frames) <= 0)
            or sky.dtype != np.uint8
            or (len(frames) and sky.shape != (len(frames), clearance.PACKED))
        ):
            return None
        return pairs, frames, sky
    except (OSError, EOFError, ValueError, TypeError, IndexError, KeyError, zipfile.BadZipFile):
        return None


def _measurements(reader, stream, path, visual, cancel):
    """Keep the original flow cadence. Take a small sky mask from an existing decode."""
    from tempfile import TemporaryDirectory

    import cv2

    length = len(stream.pts)
    cached = _cached_measurements(path, length)
    if cached is not None:
        return cached
    step = max(1, round(float(stream.fps) / 12))
    spacing = max(step, round(float(stream.fps) * 0.42))
    jump = step if visual else spacing
    matches, masks, frames = [], [], []

    def grey(j):
        pic = cv2.resize(reader.frame(stream, j), FLOW_SIZE, interpolation=cv2.INTER_AREA)
        if not frames or j - frames[-1] >= spacing:
            masks.append(clearance.mask(pic))
            frames.append(j)
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)

    index, current = -1, None
    for i in range(0, length - step, jump):
        if cancel is not None and cancel.is_set():
            raise KeyboardInterrupt
        prev = current if index == i else grey(i)
        index = i + step
        current = grey(index)
        p = flow_pairs(prev, current)
        if len(p):
            matches.append(np.column_stack([np.full(len(p), i), np.full(len(p), index), p]))
    pairs = np.concatenate(matches) if matches else np.empty((0, 6))
    indices = np.asarray(frames, dtype=int)
    sky = np.asarray(masks, dtype=np.uint8).reshape(-1, clearance.PACKED)
    if cancel is not None and cancel.is_set():
        raise KeyboardInterrupt
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / "flow.npz"
        np.savez_compressed(dest, pairs=pairs, frames=indices, sky=sky)
        dest.replace(path)
    return pairs, indices, sky


def correspondences(rec: Recording, cache: Path, span: range, visual: bool, *, cancel=None):
    output, samples = [], []
    with Reader() as reader:
        for clip in rec.clips:
            if cancel is not None and cancel.is_set():
                raise KeyboardInterrupt
            a = clip.first
            stream = clip.streams["front"]
            if a >= span.stop or a + len(stream.pts) <= span.start:
                continue
            path = cache / "motion" / f"{stream.digest}-{'dense' if visual else 'sparse'}-v2.npz"
            pairs, frames, sky = _measurements(reader, stream, path, visual, cancel)
            if len(frames):
                aspect = stream.size[0] / stream.size[1]
                samples.append((frames + a, np.full(len(frames), aspect), sky))
            pairs[:, :2] += a
            output.append(pairs)
    pairs = np.concatenate(output) if output else np.empty((0, 6))
    return pairs, clearance.Evidence.from_clips(rec, samples)


def _speed_path(pair, column, velocity, count):
    """Vote for plausible road speeds, then find a smooth path through those votes."""
    # A textured truck can supply more points than the entire road. Saturate
    # votes in each image column so spatially distributed evidence wins.
    # Each bin spans 0.5 m/s. At the nominal 12 Hz optical-flow cadence
    # permit up to four bins per step, with a quadratic acceleration cost.
    bins = np.arange(-65, 65.5, 0.5)
    slot = np.rint((velocity - bins[0]) * 2).astype(int)
    offsets = np.arange(-4, 5)
    score = np.zeros(len(bins))
    back = np.empty((count, len(bins)), np.int8)
    # Bound memory on long drives. Carry the accumulated scores across chunks.
    for start in range(0, count, 256):
        stop = min(count, start + 256)
        sel = slice(*np.searchsorted(pair, [start, stop]))
        votes = np.zeros((stop - start, len(bins), 8), np.float32)
        np.add.at(votes, (pair[sel] - start, slot[sel], column[sel]), 1)
        # Camera pitch and road grade cause larger absolute speed errors
        # at high speed. Include wider support there alongside the tight peak.
        support = gaussian_filter1d(votes, 2, axis=1)
        support += gaussian_filter1d(votes, 5, axis=1) * (np.clip((abs(bins)[None, :, None] - 5) / 4, 0, 6))
        evidence = (support / (0.5 + support)).sum(axis=2)
        evidence /= np.maximum(5, evidence.max(axis=1))[:, None]
        for k, row in enumerate(evidence, start):
            # Penalize acceleration between consecutive optical flow pairs.
            transitions = np.lib.stride_tricks.sliding_window_view(np.pad(score, 4, constant_values=-np.inf), 9)
            proposals = transitions - 0.15 * offsets**2
            score = row + proposals.max(axis=1)
            back[k] = offsets[proposals.argmax(axis=1)]
    path = np.empty(count)
    state = score.argmax()
    for k in reversed(range(count)):
        path[k] = bins[state]
        state += back[k, state]
    return path


def fallback(matches, rec, lens):
    """Estimate forward speed and yaw from ground tracks without telemetry."""
    speed, rate = np.zeros(len(rec.time)), np.zeros(len(rec.time))
    if not len(matches):
        return speed, rate
    i, j = matches[:, :2].astype(int).T
    dt = rec.time[j] - rec.time[i]
    # Avoid the hood, horizon and unreliable long-baseline correspondences.
    valid = (matches[:, 3] < 0.80 * FLOW_SIZE[1]) & (dt > 0) & (dt <= 0.29)
    group = np.cumsum(rec.cut)
    valid &= group[i] == group[j]
    idx = np.flatnonzero(valid)
    x, _, z = lens.ground(matches[idx, 2:4], FLOW_SIZE).T
    u, _, w = lens.ground(matches[idx, 4:6], FLOW_SIZE).T
    # Express both observations in the mid-turn rear axle frame. Lateral
    # coordinates agree under rolling motion, giving the half-angle directly.
    half = np.arctan2(x - u, z + w + 2 * 1.4)
    velocity = ((z - w) * np.cos(half) + (x + u) * np.sin(half)) / dt[idx]
    omega = 2 * half / dt[idx]
    keep = (np.maximum(z, w) < 26) & (abs(x) < 7) & (abs(omega) < 1.4) & (abs(velocity) < 65)
    velocity, omega, idx = velocity[keep], omega[keep], idx[keep]
    # correspondences() emits tracks in recording order.
    column = np.clip((8 * matches[idx, 2] / FLOW_SIZE[0]).astype(int), 0, 7)
    i, j = i[idx], j[idx]
    for start, end in rec.groups():
        sel = slice(*np.searchsorted(i, [start, end]))
        keys, first, pair = np.unique(i[sel], return_index=True, return_inverse=True)
        if not len(keys) or len(velocity[sel]) < 4:
            continue
        v = velocity[sel]
        path = _speed_path(pair, column[sel], v, len(keys))
        mid = (keys + j[sel][first]) / 2
        # Recover sub-bin speeds and yaw only from tracks consistent with
        # the chosen motion. Avoid extrapolating across recording cuts.
        turn = np.full(len(keys), np.nan)
        for k, (a, b) in enumerate(zip(first, np.r_[first[1:], len(v)], strict=True)):
            inliers = abs(v[a:b] - path[k]) < 2.5
            if np.count_nonzero(inliers) >= 3:
                path[k] += np.clip(np.median(v[a:b][inliers]) - path[k], -0.25, 0.25)
                turn[k] = np.median(omega[sel][a:b][inliers])
        frames = np.arange(start, end)
        supported = np.isfinite(turn)
        if supported.any():
            # Stationary tracking noise should not integrate into creep or drift.
            still = abs(path) < 0.08
            path[still] = turn[still] = 0
            speed[start:end] = np.interp(frames, mid, path)
            r = median_filter(turn[supported], 5, mode="nearest")
            rate[start:end] = np.interp(frames, mid[supported], r)
    return speed, rate


@dataclass
class Motion:
    pos: np.ndarray
    angle: np.ndarray
    speed: np.ndarray
    distance: np.ndarray
    align: np.ndarray
    sources: dict
    clear_sky: clearance.Evidence | None = None

    def to_world(self, point, frame):
        return self.pos[frame] + yaw(point, self.angle[frame])

    def relative(self, xyz, frame):
        return yaw(xyz - self.pos[frame], -self.angle[frame])


def calibrate(matches, pos, angle):
    """Fit the horizon and height from the ground that agrees with telemetry. Robust to traffic."""
    if len(matches) < 100:
        return START.copy()
    i, j = matches[:, :2].astype(int).T
    dx = yaw(pos[j] - pos[i], -angle[i])
    da = angle[j] - angle[i]
    keep = (dx[:, 2] > 0.55) & (dx[:, 2] < 5) & (np.abs(da) < 0.007) & (matches[:, 3] > FLOW_SIZE[1] * 0.645)
    i = np.flatnonzero(keep)
    if len(i) < 100:
        return START.copy()
    i = i[:: max(1, len(i) // 6000)]
    p, q = matches[i, 2:4], matches[i, 4:6]
    dx, da = dx[i], da[i]

    def residual(params):
        cam = lenses(params)["front"]
        a = cam.ground(p, FLOW_SIZE)
        b = cam.project(yaw(a - dx, -da), FLOW_SIZE)
        return b - q

    valid = np.linalg.norm(residual(START), axis=1) < 9
    if valid.sum() < 80:
        return START.copy()

    def cost(params):
        prior = 14 * (params - START) / [0.8, 0.65, 0.85, 0.08]
        return np.r_[residual(params)[valid].ravel(), prior]

    radius = np.array([2.5, 1.9, 2.1, 0.22])
    solution = least_squares(
        cost, START, loss="cauchy", f_scale=1.6, bounds=(START - radius, START + radius), max_nfev=25
    )
    return solution.x


def estimate(rec: Recording, cache: Path, span: range, *, cancel=None) -> Motion:
    n = len(rec.time)
    dt = np.diff(rec.time, prepend=rec.time[0])
    dt[rec.cut] = 0
    visual = np.array([not r for r in rec.meta])

    def data(key):
        a = np.array([r.get(key, 0.0) for r in rec.meta], float)
        return np.where(np.isfinite(a), a, 0.0)

    speed = data("vehicle_speed_mps").clip(-80, 100)
    reverse = data("gear_state") == 2
    speed[reverse] = -np.abs(speed[reverse])
    speed[abs(speed) < 0.05] = 0.0
    steering = data("steering_wheel_angle").clip(-650, 650)
    ratio = 12.35 + 0.0035 * speed**2
    turn = np.tan(np.deg2rad(steering + 0.35) / ratio) * speed / 2.89
    headings = data("heading_deg")
    # A trimmed movie still needs motion in earlier and later camera files for
    # tracking and disocclusion. Missing poses would collapse those files to a
    # standstill, bringing an unbounded number of frames into the spatial window.
    matches, clear_sky = correspondences(rec, cache, range(n) if visual.any() else span, visual.any(), cancel=cancel)
    if visual.any():
        v, s = fallback(matches, rec, lenses(START)["front"])
        speed[visual], turn[visual] = v[visual], s[visual]
    angle = np.zeros(n)
    heading_count = 0
    for start, end in rec.groups():
        k = slice(start, end)
        hz = float(rec.fps)
        speed[k] = gaussian_filter1d(speed[k], hz * 0.06, mode="nearest")
        rate = gaussian_filter1d(turn[k], hz * 0.11, mode="nearest")
        integral = np.cumsum(dt[k] * rate)
        yaw_data = np.unwrap(np.deg2rad(headings[k]))
        if len(yaw_data) > 3 and np.ptp(yaw_data) > 0.005 and np.max(np.abs(np.diff(yaw_data))) < 0.7:
            # Heading anchors long arcs. Wheel angle supplies the higher frequency motion.
            integral += gaussian_filter1d(yaw_data - integral, hz * 0.45, mode="nearest")
            heading_count += end - start
        angle[k] = integral - integral[0]
    middle = (angle + np.roll(angle, 1)) * 0.5
    ds = (speed + np.roll(speed, 1)) * 0.5 * dt
    axle = np.cumsum(flat(np.sin(middle) * ds, np.cos(middle) * ds), axis=0)
    pos = axle + yaw(np.array([0, 0, 1.4]), angle)
    align = calibrate(matches, pos, angle)
    sources = dict(visual_frames=int(visual.sum()), heading_frames=int(heading_count), sei_frames=int(n - visual.sum()))
    return Motion(pos, angle, speed, np.cumsum(abs(ds)), align, sources, clear_sky)
