"""High-confidence changing traffic signals for replay, not traffic guidance.

A stationary camera identifies vertically stacked lamps that alternate colors.
Use motion before/after the stop to triangulate each head, then recover the
individual lamp history directly from the original observations. No detector
weights, manual coordinates, map, or persistent signal IDs are used.
"""

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .geometry import lenses
from .survey import TO_SCENE

COLORS = ("red", "green", "amber")


def _windows(rec, motion, span):
    fps = float(rec.fps)
    for a, b in rec.groups():
        stopped = abs(motion.speed[a:b]) < 0.2
        for start, end in np.flatnonzero(np.diff(np.r_[False, stopped, False])).reshape(-1, 2) + a:
            if end - start < fps * 2 or motion.distance[end - 1] - motion.distance[start] > 0.6:
                continue
            approach = max(a, np.searchsorted(motion.distance, motion.distance[start] - 85))
            departure = min(b, np.searchsorted(motion.distance, motion.distance[end - 1] + 60))
            if approach >= span.stop or departure <= span.start:
                continue
            if motion.distance[departure - 1] - motion.distance[approach] < 10:
                continue
            yield start, end, np.arange(approach, departure, max(1, round(fps / 6)))


def _blobs(bgr):
    import cv2

    h, w = bgr.shape[:2]
    img = bgr[: int(0.6 * h)]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for color, lo, hi in [(0, 0, 13), (0, 165, 179), (1, 40, 100), (2, 14, 34)]:
        mask = cv2.inRange(hsv, (lo, 70, 130), (hi, 255, 255))
        _, _, stat, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        _, _, a, b, size = stat.T
        valid = np.flatnonzero((size >= 4) & (size < 0.002 * w * w) & (a < 3 * b) & (b < 3 * a) & (size > 0.28 * a * b))
        for j in valid:
            cx, cy = centers[j]
            radius = (size[j] / np.pi) ** 0.5
            margin = max(4, round(radius * 2.7))
            patch = hsv[max(0, int(cy) - margin) : int(cy) + margin, max(0, int(cx) - margin) : int(cx) + margin, 2]
            if (patch < 110).mean() < 0.18:
                continue
            out.append((cx / w, cy / h, color, radius / w))
    return np.array(out).reshape(-1, 4)


def _candidates(rec, idx, cache):
    import cv2

    key = hashlib.sha256(b"signal-blobs-v1" + idx.tobytes())
    for clip in rec.clips:
        key.update(clip.streams["front"].digest.encode())
    path = cache / (key.hexdigest() + ".npy")
    if path.exists():
        return np.load(path)
    chunks = []
    for clip in rec.clips:
        front = clip.streams["front"]
        frames = idx[(idx >= clip.first) & (idx < clip.first + len(front.pts))]
        if not len(frames):
            continue
        cap = cv2.VideoCapture(str(front.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            if not cap.isOpened():
                return np.empty((0, 5))
            j = -1
            for i in frames:
                while j < i - clip.first:
                    if not cap.grab():
                        return np.empty((0, 5))
                    j += 1
                ok, bgr = cap.retrieve()
                if not ok:
                    return np.empty((0, 5))
                blobs = _blobs(bgr)
                chunks.append(np.column_stack([np.full(len(blobs), i), blobs]))
        finally:
            cap.release()
    result = np.concatenate(chunks)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "blobs.npy"
        np.save(staged, result)
        staged.replace(path)
    return result


def _clusters(points, shape, radius):
    from scipy.spatial import cKDTree

    if not len(points):
        return
    tree = cKDTree(points[:, 1:3] * shape)
    count = tree.query_ball_point(points[:, 1:3] * shape, radius, return_length=True)
    used = set()
    for i in np.argsort(-count):
        if i in used or count[i] < 3:
            continue
        indices = tree.query_ball_point(points[i, 1:3] * shape, radius)
        used.update(tree.query_ball_point(points[i, 1:3] * shape, 2 * radius))
        yield points[indices]


def _signals(c, shape, start, end, idx, cam):
    stationary = c[(c[:, 0] >= start) & (c[:, 0] < end)]
    red = stationary[(stationary[:, 3] == 0) & (stationary[:, 4] > 0.0008)]
    for sel in _clusters(red, shape, 0.003):
        times = np.unique(sel[:, 0])
        if len(times) < 6:
            continue
        top = np.median(sel[:, 1:3], axis=0) * shape
        rr = np.median(sel[:, 4])
        if cam.rays(top[None, :], shape)[0, 1] < 0.015:
            continue
        delta = (stationary[:, 1:3] * shape - top) / rr
        green = stationary[
            (stationary[:, 3] == 1)
            & (abs(delta[:, 0]) < 1.6)
            & (delta[:, 1] > 3)
            & (delta[:, 1] < 11)
            & (stationary[:, 4] > rr * 0.4)
        ]
        for obs in _clusters(green, shape, 0.003):
            ts = np.unique(obs[:, 0])
            if len(ts) < 5:
                continue
            base = np.median(obs[:, 1:3], axis=0) * shape
            spacing = (base[1] - top[1]) / 2
            if abs(top[0] - base[0]) > spacing * 0.27:
                continue
            middle = (top + base) * 0.5
            amber = stationary[
                (stationary[:, 3] == 2) & (np.linalg.norm(stationary[:, 1:3] * shape - middle, axis=1) < 0.45 * spacing)
            ]
            groups = [(times, 0), (ts, 1)]
            if len(amber) >= 3:
                groups.append((np.unique(amber[:, 0]), 2))
            groups.sort(key=lambda t: np.median(t[0]))
            if [state for _, state in groups] not in ([0, 1], [1, 2, 0], [0, 2, 1]):
                continue
            if any(max(a[0]) >= min(b[0]) for a, b in zip(groups[:-1], groups[1:], strict=True)):
                continue
            if any(len(frames) < 0.7 * np.sum((idx >= frames.min()) & (idx <= frames.max())) for frames, _ in groups):
                continue
            yield np.array([top, base, middle]), groups


def _fit(c, shape, start, end, idx, cam, motion, uv, groups):
    from scipy.spatial import cKDTree

    ref = (start + end) // 2
    centre = motion.pos[ref] + motion.basis[ref] @ cam.centre
    ray = motion.basis[ref] @ cam.rays(uv, shape).T
    dist = np.arange(8, 100, 0.2)
    mid = centre + dist[:, None] * ray[:, 2]
    spacing = (ray[1, 0] - ray[1, 1]) * dist * 0.5
    ok = (
        (spacing > 0.2)
        & (spacing < 0.54)
        & (mid[:, 1] - motion.pos[ref, 1] > 2.5)
        & (mid[:, 1] - motion.pos[ref, 1] < 9)
    )
    if not ok.any():
        return
    mid, spacing = mid[ok], spacing[ok]
    ids = idx[(idx < start) | (idx >= end)]
    offset = motion.distance[ids] - motion.distance[ref]
    ids = ids[abs(offset) > 2]
    errors = np.full((len(ids), len(mid)), np.inf)
    for k, i in enumerate(ids):
        color = groups[0][1] if i < start else groups[-1][1]
        cand = c[(c[:, 0] == i) & (c[:, 3] == color)]
        if not len(cand):
            continue
        target = mid.copy()
        target[:, 1] += spacing * (1 if color == 0 else -1)
        local = (target - motion.pos[i]) @ motion.basis[i]
        projected = cam.project(local, shape)
        size = spacing * cam.f / np.maximum((local - cam.centre)[:, 2], 1)
        error, _ = cKDTree(cand[:, 1:3] * shape).query(projected)
        errors[k] = error / size
        errors[k, local[:, 2] < 5] = np.inf
    score = np.maximum(0, 1 - (errors / 0.65) ** 2).sum(axis=0)
    k = score.argmax()
    seen = ids[errors[:, k] < 0.65]
    delta = motion.distance[seen] - motion.distance[ref]
    # Require parallax from a substantial moving baseline. A single bright
    # patch seen repeatedly at the stop cannot establish a 3D position.
    if len(seen) < 10 or np.ptp(delta) < 8 or score[k] < 6:
        return None
    alternatives = mid[score >= 0.8 * score[k]]
    if np.ptp(np.linalg.norm(alternatives - centre, axis=1)) > 0.25 * np.linalg.norm(mid[k] - centre):
        return None
    return mid[k], spacing[k]


def _optimize(c, idx, shape, motion, cam, mid, spacing):
    from scipy.optimize import least_squares

    offset = np.array([1, -1, 0])
    world_y = np.array([0.0, 1.0, 0.0])
    centers = motion.pos[idx] + motion.basis[idx] @ cam.centre
    rot = motion.basis[idx]

    def projection(param):
        wp = param[None, :3] + world_y[None, :] * offset[:, None] * param[3]
        local = (wp[None, :, :] - centers[:, None, :]) @ rot + cam.centre
        return cam.project(local.reshape(-1, 3), shape).reshape(len(idx), 3, 2)

    row = np.searchsorted(idx, c[:, 0])
    col = c[:, 3].astype(int)
    target = c[:, 1:3] * shape
    param = np.r_[mid, spacing]
    for threshold in [1.35, 0.90, 0.72, 0.65]:
        projected = projection(param)
        scale = np.linalg.norm(projected[:, 0] - projected[:, 1], axis=1) * 0.5
        errors = np.linalg.norm(projected[row, col] - target, axis=1) / np.maximum(scale[row], 1e-8)
        valid = (errors < threshold) & (c[:, 4] > 0.07 * scale[row]) & (c[:, 4] < 0.75 * scale[row])
        ids = np.flatnonzero(valid)
        if len(ids) < 8:
            return
        ids = ids[errors[ids].argsort()]
        found = ids[np.unique(row[ids], return_index=True)[1]]
        counts = np.bincount(col[found], minlength=3)
        if min(counts[:2]) < 5:
            return

        def residual(p, found=found, scale=scale):
            return ((projection(p)[row[found], col[found]] - target[found]) / scale[row[found], None]).ravel()

        # A robust loss limits the effect of bright signs near the predicted lamp.
        param = least_squares(residual, param, loss="soft_l1", f_scale=0.2, max_nfev=12).x
        if not 0.2 < param[3] < 0.55 or np.linalg.norm(param[:3] - mid) > 0.15 * np.linalg.norm(mid - centers[0]):
            return None
    if np.median(errors[found]) > 0.23 or np.percentile(errors[found], 90) > 0.52:
        return None
    return param, found


def _runs(c, found, idx, span, fps):
    """Report observed intervals only, leaving long detection gaps unlit."""
    times = c[found, 0].astype(int)
    states = c[found, 3].astype(int)
    step = idx[1] - idx[0]
    split = (np.diff(states) != 0) | (np.diff(times) > step * 3)
    bounds = np.r_[0, np.flatnonzero(split) + 1, len(times)]
    runs = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if b - a < 3:
            continue
        lo = max(times[a] - step / 2, span.start)
        hi = min(times[b - 1] + step / 2, span.stop)
        if hi > lo:
            runs.append(
                dict(start=float((lo - span.start) / fps), end=float((hi - span.start) / fps), state=COLORS[states[a]])
            )
    return runs


def _heads(c, start, end, idx, shape, motion, cam, span, fps):
    for uv, groups in _signals(c, shape, start, end, idx, cam):
        guess = _fit(c, shape, start, end, idx, cam, motion, uv, groups)
        if guess is None:
            continue
        # Forward motion gives much stronger parallax when passing under
        # a signal than on the distant approach. Test nearby depth modes
        # and prefer support spanning the most independent observations.
        ref = (start + end) // 2
        centre = motion.pos[ref] + motion.basis[ref] @ cam.centre
        mid, gap = guess
        fits = []
        for scale in (0.9, 0.95, 1.0, 1.05, 1.1):
            fit = _optimize(c, idx, shape, motion, cam, centre + (mid - centre) * scale, gap * scale)
            if fit is not None:
                fits.append(fit)
        if not fits:
            continue
        param, found = max(fits, key=lambda entry: len(entry[1]))
        if any(len(ids) >= len(found) - 2 and np.linalg.norm(other[:3] - param[:3]) > 1.5 for other, ids in fits):
            continue
        point, spacing = param[:3], param[3]
        frames = c[found, 0].astype(int)
        if np.ptp(motion.distance[frames]) < 10:
            continue
        if not 2.5 < point[1] - motion.pos[start, 1] < 9:
            continue
        # The final model must explain every stopped color, not just
        # unrelated bright objects seen during the approach.
        if any(np.intersect1d(times, frames[c[found, 3] == color]).size < 0.75 * len(times) for times, color in groups):
            continue
        runs = _runs(c, found, idx, span, fps)
        if not runs:
            continue
        normal = motion.pos[start] - point
        normal[1] = 0
        normal /= np.linalg.norm(normal)
        yield dict(
            xyz=(point @ TO_SCENE).tolist(),
            normal=(normal @ TO_SCENE).tolist(),
            radius=float(spacing * 0.36),
            spacing=float(spacing),
            runs=runs,
        )


def measure(rec, motion, observations, span, cache):
    """Return a JSON-ready list of observed changing heads in Three coordinates.

    xyz is the amber lamp center in metres. Red is spacing above it along +Y,
    green spacing below. radius is an estimated lit disc radius in metres.
    normal points horizontally towards the observer. Each run has start and
    exclusive end in playback seconds relative to span.start, and state
    red/amber/green. Hide the head outside measured runs. No lane or arrow
    meaning is inferred. Only vertically stacked heads changing at a stop
    with sufficient supporting motion are eligible.
    """
    import cv2

    cam = lenses(motion.align)["front"]
    root = Path(cache) / "signals"
    root.mkdir(exist_ok=True, parents=True)
    results = []
    for start, end, idx in _windows(rec, motion, span):
        w, h = rec.locate(start, "front")[0].size
        shape = np.array([1, h / w])
        if not hasattr(cv2, "CAP_PROP_N_THREADS"):
            continue
        if len(idx) < 12:
            continue
        threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            candidates = _candidates(rec, idx, root)
        finally:
            cv2.setNumThreads(threads)
        for head in _heads(candidates, start, end, idx, shape, motion, cam, span, float(rec.fps)):
            if not any(np.linalg.norm(np.subtract(head["xyz"], prev["xyz"])) < 0.5 for prev in results):
                results.append(head)
    return results
