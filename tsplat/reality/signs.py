"""Reconstruct observed roadside panels from calibrated moving cameras.

Low-resolution detections propose geometry. Each row contains an absolute
exposure index (clip-local in the raw scan cache), palette index, diamond
flag, and four clockwise (u,v) corners starting at top left or diamond tip.
The solver adjusts a metric vertical plane jointly across many viewpoints.
Only the best independently supported exposure supplies pixels to that plane.
"""

import hashlib
import json
import tempfile
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from .geometry import lenses
from .survey import TO_SCENE

# Hue intervals in OpenCV's uint8 HSV convention.
PALETTE = (
    ("warning", (8, 65, 68), (43, 255, 255)),
    ("green", (62, 85, 52), (95, 255, 255)),
    ("blue", (96, 85, 45), (133, 255, 255)),
    ("brown", (5, 60, 55), (27, 255, 158)),
    ("red", (0, 100, 95), (9, 255, 255)),
    ("regulatory", (0, 0, 119), (179, 71, 255)),
)
WHITE = 5


class _Exposure(NamedTuple):
    row: np.ndarray
    contrast: float
    texture: np.ndarray
    sharpness: float
    coverage: float
    detail: float
    post: float


def _correlation(small, radii):
    """Normalized diamond correlation via one shared tilted summed-area table.

    The square surrounding a template is for normalization. Its central
    diamond supplies the sum of all foreground pixels. The two side vertices
    of the *inclusive* diamond are half way between pixel centres, so their
    prefix sums interleave the integer ones: adjacent half-step triangles
    together have the same sum as the adjacent integer triangles.
    """
    import cv2

    h, w = small.shape
    total, squared, tilted = cv2.integral3(small)
    cone = tilted[1:, 1:]
    half = cone[:, :-1] + cone[:, 1:]
    half[1::2] *= -1
    np.cumsum(half, axis=0, out=half)
    half[1::2] *= -1
    for radius in radii:
        pad = radius + 2
        side = pad * 2 + 1
        if side > min(h, w):
            continue
        diamond = (
            cone[pad + radius : h - pad + radius, pad : w - pad]
            + cone[pad - radius - 1 : h - pad - radius - 1, pad : w - pad]
            - half[pad - 1 : h - pad - 1, pad - radius - 1 : w - pad - radius - 1]
            - half[pad - 1 : h - pad - 1, pad + radius : w - pad + radius]
        )
        window = total[side:, side:] + total[:-side, :-side] - total[:-side, side:] - total[side:, :-side]
        energy = squared[side:, side:] + squared[:-side, :-side] - squared[:-side, side:] - squared[side:, :-side]
        count = side**2
        filled = 2 * radius * (radius + 1) + 1
        weight = filled * (1 - filled / count)
        num = cv2.addWeighted(diamond, 1, window, -filled / count, 0, dtype=cv2.CV_32F)
        variance = cv2.addWeighted(
            energy, weight, cv2.multiply(window, window, dtype=cv2.CV_64F), -weight / count, 0, dtype=cv2.CV_32F
        )
        # Uniform areas have zero normalized response.
        np.maximum(variance, 1, out=variance)
        out = cv2.divide(num, cv2.sqrt(variance))
        yield radius, out


def _diamonds(mask):
    """Match the geometry directly even when low contrast breaks up the outer contour."""
    import cv2

    width = 600
    ratio = width / mask.shape[1]
    small = cv2.resize(mask, (width, round(len(mask) * ratio)), interpolation=cv2.INTER_AREA)
    matches = []
    for radius, response in _correlation(small, (5, 7, 10, 14, 20, 28, 40)):
        pad = radius + 2
        if response.max() < 0.59999:
            continue
        kernel = np.ones((radius, radius), np.uint8)
        peaks = (response >= 0.59999) & (response >= cv2.dilate(response, kernel) - 1e-5)
        ids = np.flatnonzero(peaks)
        scores = np.sort(response.ravel()[ids])
        # Preserve the original tie-break at a numerical near-tie. A one
        # pixel shift of even an unused proposal could reorder equal-size
        # seeds later in the depth search.
        if scores[0] <= 0.60001 or (len(scores) > 1 and np.diff(scores).min() < 1e-5):
            y, x = np.mgrid[-pad : pad + 1, -pad : pad + 1]
            template = ((abs(x) + abs(y)) <= radius).astype(np.uint8) * 255
            response = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
            ids = np.flatnonzero((response > 0.60) & (response >= cv2.dilate(response, kernel)))
        for v, u in zip(*np.unravel_index(ids, response.shape), strict=True):
            q = np.array([[0, -radius], [radius, 0], [0, radius], [-radius, 0]]) + [u + pad, v + pad]
            matches.append((response[v, u], ((q + 0.5) / ratio - 0.5)))
    taken = []
    for _, q in sorted(matches, key=lambda item: -item[0]):
        ctr = q.mean(0)
        if taken and np.min(np.linalg.norm(taken - ctr, axis=1)) < np.ptp(q[:, 0]) * 0.4:
            continue
        taken.append(ctr)
        yield q


def _neutral(hsv):
    """Propose pale signs that have dark markings inside the border.

    The same road can be in sun and in shadow. Thresholds at several
    luminances separate the reflective face from its surroundings. Open
    the mask to disconnect thin poles, then keep one proposal per centre.
    """
    import cv2

    _, lo, hi = PALETTE[WHITE]
    h, w = hsv.shape[:2]
    value = cv2.bitwise_and(hsv[:, :, 2], cv2.inRange(hsv, lo, hi))
    proposals = []
    for level in (125, 148, 169, 192, 218):
        mask = cv2.threshold(value, level, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < 10 or max(a, b) > w * 0.28 or not 0.42 < a / b < 1.4 or min(x, y, w - x - a, h - y - b) < 2:
                continue
            hull = cv2.convexHull(contour)
            rect = cv2.minAreaRect(hull)
            area = cv2.contourArea(hull)
            if area < 88 or abs((rect[2] + 45) % 90 - 45) > 16 or area < 0.81 * rect[1][0] * rect[1][1]:
                continue
            q = cv2.boxPoints(rect).astype(float)
            center = q.mean(0)
            q = q[np.argsort(np.arctan2(*(q - center).T[::-1]))]
            q = np.roll(q, -np.argmin(q.sum(1)), axis=0)
            length = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
            if not 0.48 < length[1] / length[0] < 1.16:
                continue
            inside = value[y + b // 5 : y + b - b // 5, x + a // 5 : x + a - a // 5]
            if 0.04 <= (inside < level).mean() <= 0.72:
                proposals.append((area, q))
    centers = []
    for area, q in sorted(proposals, key=lambda item: -item[0]):
        center = q.mean(axis=0)
        if centers and np.min(np.linalg.norm(centers - center, axis=1)) < 0.32 * np.sqrt(area):
            continue
        centers.append(center)
        yield q


def _detect(bgr):
    import cv2

    h, w = bgr.shape[:2]
    width = min(w, 1160)
    ratio = width / w
    crop = cv2.resize(bgr[: int(h * 0.68)], (width, round(h * 0.68 * ratio)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    out = []
    for color, (_, lo, hi) in enumerate(PALETTE):
        if color == WHITE:
            for q in _neutral(hsv):
                out.append(np.r_[WHITE, 0, ((q + 0.5) / ratio - 0.5).ravel()])
            continue
        mask = cv2.inRange(hsv, lo, hi)
        if color == 4:
            mask |= cv2.inRange(hsv, (168, 100, 95), (179, 255, 255))
        if color == 0:
            for q in _diamonds(mask):
                out.append(np.r_[0, 1, ((q + 0.5) / ratio - 0.5).ravel()])
            mask = cv2.inRange(hsv, (9, 94, 58), (39, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if (
                min(a, b) < 10
                or max(a, b) > width * 0.52
                or x < 2
                or y < 2
                or x + a >= width - 2
                or y + b >= len(mask) - 2
            ):
                continue
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if area < 95 or cv2.contourArea(contour) < area * 0.4:
                continue
            rect = cv2.minAreaRect(hull)
            if area < 0.72 * np.prod(rect[1]):
                continue
            u, v = sorted(rect[1])
            if u < 9 or v > u * 6:
                continue
            angle = abs((rect[2] + 45) % 90 - 45)
            if angle > 23 and v / u < 1.6 and color == 0:
                kind = 1
            elif angle < 17:
                kind = 0
            else:
                continue
            q = cv2.boxPoints(rect).astype(float)
            center = q.mean(0)
            q = q[np.argsort(np.arctan2(*(q - center).T[::-1]))]
            first = np.argmin(q[:, 1] if kind else q.sum(1))
            q = np.roll(q, -first, axis=0)
            pixels = cv2.countNonZero(mask[y : y + b, x : x + a])
            if pixels < area * 0.28:
                continue
            out.append(np.r_[color, kind, ((q + 0.5) / ratio - 0.5).ravel()])
    return np.array(out).reshape(-1, 10)


def _checkpoint(cancel):
    if cancel is not None and cancel():
        raise CancelledError("road sign analysis cancelled")


def _scan(front, cache, first=0, last=None, cancel=None):
    import cv2

    step = max(1, round(float(front.fps) / 10))
    last = len(front.pts) if last is None else last
    key = hashlib.sha256(f"panels4/{front.digest}/{step}/{first}/{last}".encode()).hexdigest()
    path = cache / (key + ".npy")
    if path.exists():
        return np.load(path)
    cap = cv2.VideoCapture(str(front.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    chunks = []
    try:
        for i in range(last):
            _checkpoint(cancel)
            if not cap.grab():
                raise ValueError(f"Cannot decode {front.path.name}")
            if i < first or i % step:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {front.path.name}")
            detections = _detect(bgr)
            if len(detections):
                chunks.append(np.column_stack([np.full(len(detections), i), detections]))
    finally:
        cap.release()
    data = np.concatenate(chunks) if chunks else np.empty((0, 11))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "scan.npy"
        np.save(staged, data)
        staged.replace(path)
    return data


def _vertices(kind):
    if kind:
        return np.array([[0, 0.5], [0.5, 0], [0, -0.5], [-0.5, 0]])
    return np.array([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])


def _axes(theta, roll):
    right = np.array([np.cos(theta), 0, -np.sin(theta)])
    vertical = np.array([0.0, 1.0, 0.0])
    c, s = np.cos(roll), np.sin(roll)
    return right * c + vertical * s, vertical * c - right * s


def _quad(params, kind):
    right, up = _axes(*params[5:])
    return params[:3] + (_vertices(kind) * params[3:5]) @ np.stack([right, up])


def _project(xyz, index, motion, cam, shape):
    local = (xyz @ TO_SCENE - motion.pos[index, None]) @ motion.basis[index]
    return cam.project(local.reshape(-1, 3), shape).reshape(len(index), -1, 2)


def _fit(rows, motion, cam, shape, point):
    i = rows[:, 0].astype(int)
    kind = int(rows[0, 2])
    corners = rows[:, 3:].reshape(-1, 4, 2)
    distance = np.linalg.norm(point - motion.pos[i] @ TO_SCENE, axis=1)
    w, h = np.median(np.ptp(corners, axis=1) * distance[:, None] / (cam.f * shape[0]), axis=0)
    axis = motion.basis[i[len(i) // 2], :, 2] @ TO_SCENE
    angle = np.arctan2(-axis[0], -axis[2])
    p = np.r_[point, w, h, angle, 0]

    def residual(p):
        prediction = _project(_quad(p, kind), i, motion, cam, shape)
        prior = [(p[5] - angle) / 0.3, p[6] / 0.055]
        if kind:
            prior.append((p[3] - p[4]) / 0.04)
        return np.r_[(prediction - corners).ravel(), prior]

    for step in (8, 2):
        p = least_squares(residual, p, loss="soft_l1", f_scale=step, max_nfev=30).x
    err = np.linalg.norm(_project(_quad(p, kind), i, motion, cam, shape) - corners, axis=-1)
    return p, np.median(err, axis=1)


def _solve(rows, motion, cam, shape, fps, cancel=None):
    # Seed with near, large panels. Sweep candidate depths along the
    # observation ray; select at most one consistent detection per frame.
    i = rows[:, 0].astype(int)
    center = rows[:, 3:].reshape(-1, 4, 2).mean(axis=1)
    wh = np.ptp(rows[:, 3:].reshape(-1, 4, 2), axis=1)
    size = np.sqrt(wh[:, 0] * wh[:, 1])
    origins = (motion.pos[i] + motion.basis[i] @ cam.centre) @ TO_SCENE
    rays = np.einsum("ijk,ik->ij", motion.basis[i], cam.rays(center, shape)) @ TO_SCENE
    approximate = origins[:, 1] - motion.pos[i, 1] + rays[:, 1] * shape[0] * cam.f * 1.25 / size
    used = (rows[:, 2] == 1) & ((approximate < 1.25) | (approximate > 5.0))
    for k in np.argsort(-size):
        _checkpoint(cancel)
        if used[k] or size[k] < 70:
            continue
        same = (rows[:, 1] == rows[k, 1]) & (rows[:, 2] == rows[k, 2])
        close = (abs(i - i[k]) < fps * 9) & (abs(motion.distance[i] - motion.distance[i[k]]) < 130)
        ids = np.flatnonzero(same & close & ~used)
        ids = ids[size[ids] < size[k] * 1.45]
        if len(ids) < 5 or np.ptp(motion.distance[i[ids]]) < 4:
            continue
        z = np.geomspace(4, 140, 110)
        points = origins[k] + z[:, None] * rays[k]
        offset = origins[k] - origins[ids]
        d = np.sqrt(np.maximum(1e-8, (offset**2).sum(1)[:, None] + 2 * (offset @ rays[k])[:, None] * z + z**2))
        along = (offset * rays[ids]).sum(1)[:, None] + (rays[ids] @ rays[k])[:, None] * z
        err = np.sqrt(np.maximum(0, 2 - 2 * along / d)) * cam.f * shape[0]
        scale = np.abs(np.log(d * size[ids, None] / (z * size[k])))
        cost = err / (5 + 0.18 * size[ids, None]) + scale / 0.40
        unique, first = np.unique(i[ids], return_index=True)
        if len(unique) < 5:
            continue
        support = np.maximum(0, 1 - np.minimum.reduceat(cost, first, axis=0))
        col = support.sum(axis=0).argmax()
        order = np.argsort(cost[:, col])
        take = ids[order[np.unique(i[ids[order]], return_index=True)[1]]]
        take = take[support[:, col] > 0]
        if len(take) < 6 or np.ptp(motion.distance[i[take]]) < 4:
            continue
        if np.ptp(size[take]) < 0.20 * size[k]:
            continue
        physical = z[col] * size[k] / (cam.f * shape[0])
        if not 0.25 < physical < (2.1 if rows[k, 2] else 7):
            continue
        if not 1.0 < points[col, 1] - motion.pos[i[k], 1] < 9:
            continue
        if support[:, col].sum() < 3.5:
            continue
        if rows[k, 2] and (physical < 0.55 or len(take) < 7):
            continue
        param, error = _fit(rows[take], motion, cam, shape, points[col])
        good = error < np.maximum(5, 0.075 * size[take])
        if good.sum() < 5:
            continue
        if not good.all():
            take = take[good]
            param, error = _fit(rows[take], motion, cam, shape, param[:3])
        used[take] = True
        if not 0.22 < min(param[3:5]) or max(param[3:5]) > (2.0 if rows[k, 2] else 8):
            continue
        if abs(param[6]) > 0.20:
            continue
        if rows[k, 2] and (param[3] < 0.65 or max(size[take]) < 75):
            continue
        yield param, error, rows[take]


def _refine_edges(image, quad):
    """Fit the four outside edges to continuous gradients, excluding clipped observations."""
    import cv2

    length = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    if min(length) < 19 or max(length) / min(length) > 6:
        return
    h, w = image.shape[:2]
    pad = int(np.clip(0.23 * min(length), 6, 45))
    if (quad < pad + 2).any() or (quad > [w - pad - 3, h - pad - 3]).any():
        return
    direction = (np.roll(quad, -1, axis=0) - quad) / length[:, None]
    normal = direction[:, ::-1] * [1, -1]
    t = np.linspace(0.09, 0.91, 48) - 0.5
    lines = []
    contrasts = []
    for q, d, n, side in zip(quad, direction, normal, length, strict=True):
        x0 = q + d * side / 2
        pts = x0 + t[:, None, None] * side * d + np.arange(-pad - 2, pad + 3)[None, :, None] * n
        strip = cv2.remap(image, pts.astype("f"), None, cv2.INTER_LINEAR).astype(float)
        # Reward changes supported along an entire side, rather than a strong
        # edge of a letter or an unrelated feature touching just a corner.
        gradient = np.linalg.norm(strip[:, 4:] - strip[:, :-4], axis=2)
        gradient = np.minimum(gradient, 115)
        slopes = np.linspace(-0.20, 0.20, 25)
        offsets = np.arange(-pad, pad + 1)
        ix = pad + np.rint(slopes[:, None, None] * side * t + offsets[None, :, None]).astype(int)
        response = gradient[np.arange(len(t)), np.clip(ix, 0, 2 * pad)] * (abs(ix - pad) <= pad)
        mean = response.mean(2) / (1 + 7 * slopes[:, None] ** 2 + 0.32 * (offsets / pad) ** 2)
        a, b = np.unravel_index(mean.argmax(), mean.shape)
        contrasts.append(mean[a, b])
        normal2 = n - slopes[a] * d
        lines.append(np.r_[normal2, normal2 @ x0 + offsets[b]])
    lines = np.asarray(lines)
    if min(contrasts) < 10 or np.median(contrasts) < 20:
        return
    pair = np.stack([np.roll(lines, 1, axis=0), lines], axis=1)
    if np.min(abs(np.linalg.det(pair[:, :, :2]))) < 0.45:
        return
    refined = np.linalg.solve(pair[:, :, :2], pair[:, :, 2:])[:, :, 0]
    if np.max(np.linalg.norm(refined - quad, axis=1)) > pad * 1.6:
        return
    return refined, np.median(contrasts)


def _texture(image, q, kind, color, width, height):
    import cv2

    # Match the pixel density of the better-resolved direction. Retain the
    # original exposure, with no synthetic lettering or averaged textures.
    density = np.max(np.ptp(q, axis=0) / [width, height])
    size = np.clip(np.rint(np.array([width, height]) * density), 16, 1536).astype(int)
    target = (_vertices(kind) * [1, -1] + 0.5) * (size - 1)
    warp = cv2.getPerspectiveTransform(q.astype("f"), target.astype("f"))
    texture = cv2.warpPerspective(image, warp, tuple(size), flags=cv2.INTER_CUBIC)
    alpha = np.zeros(tuple(size[::-1]), np.uint8)
    cv2.fillConvexPoly(alpha, np.rint(target).astype(np.int32), 255, cv2.LINE_AA)
    # Check panel coverage and internal contrast separately from the outer rim.
    inside = cv2.erode(alpha, np.ones((max(3, min(size) // 10),) * 2, np.uint8), borderValue=0) > 200
    if not inside.any():
        return
    hsv = cv2.cvtColor(texture, cv2.COLOR_BGR2HSV)
    _, lo, hi = PALETTE[color]
    colored = cv2.inRange(hsv, lo, hi)
    if color == 4:
        colored |= cv2.inRange(hsv, (168, 100, 95), (179, 255, 255))
    coverage = (colored[inside] > 0).mean()
    gray = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray[inside], [5, 95])
    detail = np.std(cv2.Laplacian(gray, cv2.CV_32F)[inside])
    if coverage < 0.32 or hi - lo < 24:
        return
    score = np.sqrt(size.prod()) * np.sqrt(np.clip(detail, 2, 35)) * np.sqrt(coverage)
    return np.dstack([texture, alpha]), score, coverage, detail


def _exposures(front, requests, offset, cancel=None):
    """Use timestamp-verified seeks across gaps in the close observations."""
    import cv2

    from .recording import Reader

    # Reader decodes variable-rate clips sequentially to preserve exact
    # exposure indices. Poll during long gaps as well as requested frames.
    seekable = hasattr(cv2, "CAP_PROP_PTS") and np.allclose(
        front.pts, np.arange(len(front.pts)) / float(front.fps), atol=1e-6, rtol=0
    )
    with Reader() as reader:
        for index in sorted(requests):
            _checkpoint(cancel)
            target = int(index - offset)
            if not seekable:
                while target - reader.i > 48:
                    reader.frame(front, reader.i + 48)
                    _checkpoint(cancel)
            yield index, reader.frame(front, target)


def _collect(clip, motion, cam, seeds, end=None, cancel=None):
    from collections import defaultdict

    front = clip.streams["front"]
    shape = front.size
    if end is None:
        end = clip.first + len(front.pts)
    requests = defaultdict(list)
    for k, (p, _, rows) in enumerate(seeds):
        i = rows[:, 0].astype(int)
        kind = int(rows[0, 2])
        color = int(rows[0, 1])
        # Include later close views outside the low resolution detection set.
        step = max(1, round(float(front.fps) / 12))
        idx = np.unique(np.r_[i, np.arange(i[-1] + 1, min(end, i[-1] + int(float(front.fps))), step)])
        pred = _project(_quad(p, kind), idx, motion, cam, shape)
        for j, q in zip(idx, pred, strict=True):
            if (q < 0).any() or (q > shape).any() or min(np.ptp(q, axis=0)) < 25:
                continue
            requests[j].append((k, q, kind, color))
    groups = defaultdict(list)
    for i, img in _exposures(front, requests, clip.first, cancel):
        _checkpoint(cancel)
        for k, q, kind, color in requests[i]:
            width, height = seeds[k][0][3:5]
            if kind:
                wide, rect = _wide_panel(img, q)
                if wide:
                    if rect is None:
                        continue
                    width = height * np.ptp(rect[:, 0]) / max(np.ptp(rect[:, 1]), 1)
                    q, kind, color = rect, 0, 3
            measurement = _refine_edges(img, q)
            if measurement is None:
                continue
            refined, contrast = measurement
            result = _texture(img, refined, kind, color, width, height)
            if result is None:
                continue
            groups[k].append(
                _Exposure(
                    np.r_[i, color, kind, refined.ravel()],
                    contrast,
                    *result,
                    _post_score(img, refined, kind, width, height),
                )
            )
    for k, items in groups.items():
        wide = [e for e in items if not e.row[2]]
        groups[k] = wide if len(wide) >= 4 else [e for e in items if e.row[2]]
    return groups


def _wide_panel(image, quad):
    """Distinguish a diamond from an isolated patch of a darker wide guide.

    Find the actual lateral extents in a normalized neighbourhood. If color is
    sustained beyond one tip we cannot trust a diamond silhouette, even when
    a clipped edge prevents recovery of the complete rectangle.
    """
    import cv2

    target = (_vertices(1) * [1, -1] + [4.5, 1.5]) * 48
    mat = cv2.getPerspectiveTransform(quad.astype("f"), target.astype("f"))
    patch = cv2.warpPerspective(image, mat, (432, 144))
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    _, lo, hi = PALETTE[3]
    color = cv2.inRange(hsv, lo, hi)
    color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((4, 5), np.uint8)) > 0
    if max(color[64:80, 156:184].mean(), color[64:80, 248:276].mean()) < 0.38:
        return False, None
    if color[64:80, 208:224].mean() < 0.35:
        return False, None
    ok = color[64:80].mean(axis=0) > 0.35
    runs = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)
    left, right = max(runs, key=lambda t: t[1] - t[0], default=(0, 0))
    if left < 2 or right > 430 or right - left < 70 or not left < 216 < right:
        return True, None
    ok = color[:, left:right].mean(axis=1) > 0.38
    runs = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)
    top, bottom = max(runs, key=lambda t: t[1] - t[0], default=(0, 0))
    if top < 3 or bottom > 141 or not top < 72 < bottom or bottom - top < 20:
        return True, None
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
    return True, cv2.perspectiveTransform(corners[None], np.linalg.inv(mat))[0].astype(float)


def _post_score(image, quad, kind, width, height):
    """Look for sustained edges on both sides of a narrow vertical support."""
    import cv2

    target = _vertices(kind) * [width, -height] + [0, -height * 0.5]
    mat = cv2.getPerspectiveTransform(target.astype("f"), quad.astype("f"))
    y, x = np.mgrid[0.08:0.87:32j, -0.28:0.28:57j]
    coords = cv2.perspectiveTransform(np.dstack([x, y]).astype("f"), mat)
    if (coords < 0).any() or (coords >= image.shape[1::-1]).any():
        return 0.0
    strip = cv2.remap(image, coords, None, cv2.INTER_LINEAR).astype(float)
    gradient = strip[:, 3:] - strip[:, :-3]
    score = 0.0
    # A signpost is usually darker or brighter than its surroundings on
    # both sides. A single background edge is not sufficient.
    for width_px in range(4, 17):
        left = gradient[:, 15:29]
        right = gradient[:, 15 + width_px : 29 + width_px]
        strength = -(left * right).sum(axis=2)
        score = max(score, np.mean(strength > 320, axis=0).max())
    return float(score)


def _similarity(group):
    """Median inter-view correlation of the observed markings inside the rim."""
    import cv2

    stack = np.stack([cv2.resize(e.texture, (32, 32), interpolation=cv2.INTER_AREA) for e in group])
    inside = cv2.erode(stack[0, :, :, 3], np.ones((3, 3), np.uint8), borderValue=0) > 200
    values = np.array([cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)[inside] for a in stack], float)
    values -= values.mean(axis=1, keepdims=True)
    values /= np.maximum(1e-6, np.linalg.norm(values, axis=1, keepdims=True))
    corr = values @ values.T
    np.fill_diagonal(corr, -1)
    return np.median(corr, axis=1)


def _consistent(rows, motion, cam, shape, point):
    """Refit alternating exposures and project onto the excluded observations.

    A broad flat patch at nearly constant bearing can have plausible training
    residuals at many depths. Disagreement in metric centre rejects that case.
    """
    centers = []
    errors = []
    for parity in (0, 1):
        test = np.arange(len(rows)) % 2 == parity
        p, _ = _fit(rows[~test], motion, cam, shape, point)
        centers.append(p[:3])
        xyz = _quad(p, int(rows[0, 2]))
        projected = _project(xyz, rows[test, 0].astype(int), motion, cam, shape)
        errors.extend(np.linalg.norm(projected - rows[test, 3:].reshape(-1, 4, 2), axis=-1).ravel())
    return np.linalg.norm(centers[0] - centers[1]) < 0.45 and np.median(errors) < 5.5


def _printed_face(texture):
    """Look for enclosed dark markings on the rectified pale surface.

    Sky between poles and windows in a building can yield good geometric
    fits. Their contrast tends to be concentrated at the outside instead
    of in the printed area. Skip the very edge including the dark keyline.
    """
    import cv2

    face = cv2.resize(texture[:, :, :3], (100, 100), interpolation=cv2.INTER_AREA)
    if (cv2.cvtColor(face, cv2.COLOR_BGR2HSV)[:, :, 1] > 100).mean() > 0.10:
        return False
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    y, x = np.mgrid[-50:50, -50:50]
    r = np.maximum(abs(x), abs(y))
    center = gray[r < 38]
    rim = gray[(r > 36) & (r < 43)]
    threshold = np.percentile(center, 80) - 16
    ink = (center < threshold).mean()
    return ink > 0.04 and ink > (rim < threshold).mean()


def _panel(group, point, motion, cam, shape, limits):
    """Require independent views agreeing on both appearance and metric size."""
    import cv2

    if len(group) < 5:
        return
    rows = np.stack([e.row for e in group])
    kind = int(rows[0, 2])
    similarity = _similarity(group)
    if np.median(similarity) < 0.50:
        return
    p, err = _fit(rows, motion, cam, shape, point)
    wh = np.ptp(rows[:, 3:].reshape(-1, 4, 2), axis=1)
    valid = (err < np.maximum(6, 0.065 * np.sqrt(wh.prod(axis=1)))) & (similarity > 0.38)
    if valid.sum() < 5:
        return
    if not _consistent(rows, motion, cam, shape, point):
        return
    rows = rows[valid]
    i = rows[:, 0].astype(int)
    if np.ptp(motion.distance[i]) < 4:
        return
    if not valid.all():
        p, err = _fit(rows, motion, cam, shape, p[:3])
    center = p[:3]
    w, h = p[3:5]
    if not np.isfinite(p).all() or abs(p[6]) > 0.21:
        return
    if min(w, h) < 0.25 or max(w, h) > (2 if kind else 8):
        return
    if kind and (min(w, h) < 0.60 or abs(w - h) > 0.18):
        return
    if np.median(err) > 5.5 or np.median(err / np.sqrt(wh[valid].prod(axis=1))) > 0.075:
        return
    right, up = _axes(*p[5:])
    normal = np.cross(right, up)
    origin = (motion.pos[i] + motion.basis[i] @ cam.centre) @ TO_SCENE
    toward = origin - center
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    if np.median(toward @ normal) < 0.65:
        return
    # Ground reference is the nearest point of this pass, independent of
    # the height of the camera at the start of the approach.
    start, end = limits
    route = motion.pos[max(start, i[0]) : min(end, i[-1] + (i[-1] - i[0]) + 1)] @ TO_SCENE
    ground = route[np.linalg.norm(route - center, axis=1).argmin(), 1]
    if not 0.65 < center[1] - ground - h / 2 or center[1] - ground > 8:
        return
    post = None
    if np.median([group[k].post for k in np.flatnonzero(valid)]) > 0.50:
        post = [float(center[0]), float(ground), float(center[2])]
    best = max(np.flatnonzero(valid), key=lambda k: group[k].sharpness * similarity[k] ** 0.45)
    texture = group[best].texture
    if min(texture.shape[:2]) < 36 or max(texture.shape[:2]) < 80:
        return
    if int(rows[0, 1]) == WHITE and not _printed_face(texture):
        return
    # Correct to the final bundle-adjusted aspect ratio, preserving resolution.
    density = max(texture.shape[1] / w, texture.shape[0] / h)
    size = tuple(np.clip(np.rint([w * density, h * density]), 16, 1536).astype(int))
    if size != texture.shape[1::-1]:
        texture = cv2.resize(texture, size, interpolation=cv2.INTER_CUBIC)
    radius = max(1, round(min(size) * 0.035))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    texture[:, :, 3] = cv2.morphologyEx(texture[:, :, 3], cv2.MORPH_OPEN, kernel, borderValue=0)
    success, png = cv2.imencode(".png", texture)
    if not success:
        raise ValueError("Failed to encode sign texture")
    panel = dict(
        center=center.tolist(),
        normal=normal.tolist(),
        up=up.tolist(),
        width=float(w),
        height=float(h),
        kind="diamond" if kind else "rectangle",
        post=post,
        frame=int(group[best].row[0]),
    )
    quality = len(rows) * np.median(similarity) / (1 + np.median(err))
    return float(quality), panel, png


def _overlap(a, b):
    """Fraction of the smaller panel covered in their local sign plane."""
    delta = np.array(b["center"]) - a["center"]
    if np.linalg.norm(delta) < 0.25:
        return 1.0
    normal = np.asarray(a["normal"])
    if abs(delta @ normal) > 0.50:
        return 0.0
    axes = np.stack([np.cross(a["up"], normal), a["up"]])
    distance = abs(axes @ delta)
    size_a = np.array([a["width"], a["height"]])
    size_b = np.array([b["width"], b["height"]])
    overlap = np.clip((size_a + size_b) / 2 - distance, 0, np.minimum(size_a, size_b))
    return np.prod(overlap) / min(np.prod(size_a), np.prod(size_b))


def _unique(results):
    # A multicolor guide can produce several independent proposals, including
    # individual fields of the same sign. Keep the whole observed face. For
    # repeated estimates of the same footprint prefer stronger geometry.
    candidates = []
    for quality, panel, png in sorted(results, key=lambda item: -item[0]):
        # A weak fit after removing outliers can still represent a patch of
        # background. Require enough correlated views to justify its error.
        if quality < 1:
            continue
        area = panel["width"] * panel["height"]
        if any(0.72 < area / (p["width"] * p["height"]) < 1.38 and _overlap(p, panel) > 0.52 for p, _ in candidates):
            continue
        candidates.append((panel, png))
    accepted = []
    for panel, png in sorted(candidates, key=lambda item: -item[0]["width"] * item[0]["height"]):
        if any(_overlap(p, panel) > 0.52 for p in accepted):
            continue
        accepted.append(panel)
        yield panel, png


def _extract(clip, motion, cam, cache, boxes, cuts, cancel=None):
    front = clip.streams["front"]
    rows = _scan(front, cache, 0, None, cancel)
    rows[:, 0] += clip.first
    # Discard detections on moving objects such as a vehicle's livery.
    centers = rows[:, 3:].reshape(-1, 4, 2).mean(axis=1) / front.size
    keep = np.ones(len(rows), bool)
    for k, index in enumerate(rows[:, 0].astype(int)):
        x, y = centers[k]
        if any(a < x < c and b < y < d for a, b, c, d in boxes.get(index, ())):
            keep[k] = False
    results = []
    boundaries = np.r_[clip.first, np.flatnonzero(cuts[1:]) + clip.first + 1, clip.first + len(front.pts)]
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        domain = rows[keep & (rows[:, 0] >= start) & (rows[:, 0] < end)]
        if len(domain) < 6:
            continue
        seeds = list(_solve(domain, motion, cam, front.size, float(front.fps), cancel))
        if not seeds:
            continue
        groups = _collect(clip, motion, cam, seeds, end, cancel)
        for k, group in groups.items():
            _checkpoint(cancel)
            result = _panel(group, seeds[k][0][:3], motion, cam, front.size, (start, end))
            if result is not None:
                results.append(result)
    return results


def _cached(clip, motion, cam, root, boxes, cuts, cancel=None):
    """Reuse triangulation only with the same observations and refined rig."""
    front = clip.streams["front"]
    first = clip.first
    last = first + len(front.pts)
    key = hashlib.sha256(f"survey5/{front.digest}/{first}/{last}/{front.fps}/{front.size}".encode())
    for data in (cuts, motion.align, motion.pos[first:last], motion.basis[first:last], motion.distance[first:last]):
        key.update(np.asarray(data).tobytes())
    for i in range(first, last):
        if i in boxes:
            key.update(np.asarray(boxes[i], dtype="<f8").tobytes())
            key.update(i.to_bytes(8, "little"))
    file = root / (key.hexdigest() + ".npz")
    if file.exists():
        with np.load(file, allow_pickle=False) as data:
            records = json.loads(str(data["records"]))
            return [(score, panel, data[str(k)]) for k, (score, panel) in enumerate(records)]
    results = _extract(clip, motion, cam, root, boxes, cuts, cancel)
    records = json.dumps([(score, panel) for score, panel, png in results], allow_nan=False)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "panels.npz"
        np.savez(staged, records=records, **{str(k): png for k, (_, _, png) in enumerate(results)})
        staged.replace(file)
    return results


def _contiguous(upper, lower):
    """Two bands of one printed face must lie on the same upright plane."""
    if upper["kind"] != "rectangle" or lower["kind"] != "rectangle":
        return False
    up, normal = np.asarray(upper["up"]), np.asarray(upper["normal"])
    delta = np.asarray(upper["center"]) - lower["center"]
    width = upper["width"]
    gap = delta @ up - 0.5 * (upper["height"] + lower["height"])
    return (
        0.06 * width < gap < 0.27 * width
        and abs(lower["width"] - width) < 0.08 * width
        and min(upper["height"], lower["height"]) > 1.4 * gap
        and normal @ lower["normal"] > 0.993
        and up @ lower["up"] > 0.993
        and abs(delta @ normal) < 0.065 * width
        and abs(delta @ np.cross(up, normal)) < 0.065 * width
    )


def _join_bands(a, b, rec, motion, cam, reader):
    """A pale stripe may divide a sign into two colour detections.

    Recover the complete print in a single exposure. Both halves must match
    their independent measurements. Keep separate plates on disagreement.
    """
    import cv2

    upper, lower = a[0], b[0]
    anchors = [
        np.asarray(p["center"]) + k * np.asarray(p["up"]) * p["height"] / 2 for p, k in ((upper, 1), (lower, -1))
    ]
    up = np.asarray(upper["up"], dtype=float) + lower["up"]
    up /= np.linalg.norm(up)
    normal = np.asarray(upper["normal"], dtype=float) + lower["normal"]
    normal -= up * (normal @ up)
    normal /= np.linalg.norm(normal)
    center = np.mean(anchors, axis=0)
    h = float((anchors[0] - anchors[1]) @ up)
    w = (upper["width"] + lower["width"]) / 2
    points = center + (_vertices(0) * [w, h]) @ np.stack([np.cross(up, normal), up])
    faces = [cv2.imdecode(png, cv2.IMREAD_GRAYSCALE) for _, png in (a, b)]
    best = None
    for frame in sorted({upper["frame"], lower["frame"]}):
        source, j = rec.locate(frame, "front")
        if source is None or j < 0:
            continue
        corners = _project(points, np.array([frame]), motion, cam, source.size)[0]
        if not np.isfinite(corners).all() or (corners < 2).any() or (corners > np.array(source.size) - 3).any():
            continue
        density = np.max(np.ptp(corners, axis=0) / [w, h])
        size = np.rint(np.array([w, h]) * density).astype(int)
        if size.min() < 48 or size.max() > 1536:
            continue
        target = (_vertices(0) * [1, -1] + 0.5) * (size - 1)
        warp = cv2.getPerspectiveTransform(corners.astype("f"), target.astype("f"))
        raw = cv2.warpPerspective(reader.frame(source, j), warp, tuple(size), flags=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        top, bottom = (round(p["height"] * size[1] / h) for p in (upper, lower))
        stripe = gray[top:-bottom]
        if stripe.size == 0 or np.median(stripe) < np.median(gray) + 10:
            continue
        agreement = []
        for half, old in zip((gray[:top], gray[-bottom:]), faces, strict=True):
            small = cv2.resize(half, old.shape[::-1], interpolation=cv2.INTER_AREA)
            # Normalised correlation returns 1 for a constant template even
            # when the new exposure is entirely different.
            if min(old.std(), small.std()) < 4:
                break
            agreement.append(float(cv2.matchTemplate(small, old, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if len(agreement) < 2 or min(agreement) < 0.56:
            continue
        score = min(agreement) * density
        if best is None or score > best[0]:
            best = (score, raw, frame)
    if best is None:
        return None
    _, raw, frame = best
    ok, png = cv2.imencode(".png", cv2.cvtColor(raw, cv2.COLOR_BGR2BGRA))
    if not ok:
        raise ValueError("could not encode complete sign face")
    return dict(
        upper,
        center=center.tolist(),
        up=up.tolist(),
        normal=normal.tolist(),
        width=w,
        height=h,
        post=lower.get("post") or upper.get("post"),
        frame=frame,
    ), png


def _complete_faces(panels, rec, motion, cam):
    from .recording import Reader

    remaining = sorted(panels, key=lambda pair: pair[0]["center"][1])
    with Reader() as reader:
        while remaining:
            a = remaining.pop()
            for i, b in enumerate(remaining):
                if _contiguous(a[0], b[0]):
                    joined = _join_bands(a, b, rec, motion, cam, reader)
                    if joined is not None:
                        remaining.pop(i)
                        a = joined
                        break
            yield a


def build(folder, rec, motion, observations, span, cache, *, workers=2, cancel=None):
    """Write observed sign textures and return JSON-ready Three coordinates.

    A centred, vertical XY plane uses +Z normal and +Y up, with width and
    height measured between opposite extrema, including for a diamond.
    Frame is the absolute exposure index, and post is the ground point when
    a support can be measured. No texture is animated or synthesized.

    Up to three clips run concurrently. Configure global OpenCV thread limits
    before scheduling. An optional threading.Event requests cancellation,
    raising concurrent.futures.CancelledError once workers have stopped.
    """
    from .poses import _boxes

    check = cancel.is_set if cancel is not None else None
    _checkpoint(check)

    root = Path(cache) / "signs"
    root.mkdir(exist_ok=True, parents=True)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    cam = lenses(motion.align)["front"]
    boxes = _boxes(observations)
    results = []
    stop = Event()

    def stopped():
        return stop.is_set() or (cancel is not None and cancel.is_set())

    def measure(clip):
        _checkpoint(stopped)
        cuts = rec.cut[clip.first : clip.first + len(clip.streams["front"].pts)]
        return _cached(clip, motion, cam, root, boxes, cuts, stopped)

    clips = [c for c in rec.clips if c.first < span.stop and c.first + len(c.streams["front"].pts) > span.start]
    # One decoder per clip. Keep result order fixed and stop outstanding
    # workers before closing the caller's recording or staging area.
    if workers <= 1 or len(clips) < 2:
        for clip in clips:
            results.extend(measure(clip))
    else:
        ordered = [None] * len(clips)
        with ThreadPoolExecutor(max_workers=min(3, workers), thread_name_prefix="signs") as pool:
            try:
                pending = {pool.submit(measure, clip): k for k, clip in enumerate(clips)}
                for future in as_completed(pending):
                    ordered[pending[future]] = future.result()
            finally:
                stop.set()
        for part in ordered:
            results.extend(part)
    _checkpoint(check)
    panels = []
    for start, end in rec.groups():
        if start >= span.stop or end <= span.start:
            continue
        trip = [r for r in results if start <= r[1]["frame"] < end]
        for panel, png in _complete_faces(_unique(trip), rec, motion, cam):
            _checkpoint(check)
            # Derive the output filename again, never trust cached paths.
            panel["texture"] = "sign-" + hashlib.sha256(png).hexdigest()[:20] + ".png"
            (folder / panel["texture"]).write_bytes(png.tobytes())
            panels.append(panel)
    return panels


def mask(xyz, panels):
    """Return True for Gaussians to keep. xyz and panels use Three axes."""
    xyz = np.asarray(xyz)
    keep = np.ones(len(xyz), bool)
    if not len(xyz) or not panels:
        return keep
    # Tiles are short compared with a trip. Skip distant panels before any
    # per-point work, including those in another part of a long recording.
    xmin, xmax = xyz[:, 0].min(), xyz[:, 0].max()
    zmin, zmax = xyz[:, 2].min(), xyz[:, 2].max()
    for panel in panels:
        c = np.asarray(panel["center"])
        n = np.asarray(panel["normal"])
        up = np.asarray(panel["up"])
        w, h = panel["width"] / 2, panel["height"] / 2
        # Depth uncertainty is greater along the approach direction.
        margin = max(w, h) + 3.5
        if not (xmin - margin <= c[0] <= xmax + margin and zmin - margin <= c[2] <= zmax + margin):
            continue
        near = np.abs(xyz[:, 1] - c[1]) < max(w, h) + 0.45
        near &= (np.abs(xyz[:, 0] - c[0]) < margin) & (np.abs(xyz[:, 2] - c[2]) < margin)
        ids = np.flatnonzero(near)
        delta = xyz[ids] - c
        depth = np.abs(delta @ n)
        u = np.abs(delta @ np.cross(up, n)) / (w + 0.20 + depth * 0.20)
        v = np.abs(delta @ up) / (h + 0.20 + depth * 0.06)
        inside = (u + v < 1.17) if panel["kind"] == "diamond" else (np.maximum(u, v) < 1)
        keep[ids[inside & (depth < 2.8)]] = False
        if panel.get("post") is None:
            continue
        # The reconstructed pole sometimes leans away from its measured
        # centre due to depth uncertainty. Taper the corridor toward its
        # attachment and stop above the local road surface.
        foot = np.asarray(panel["post"])
        height = c[1] - foot[1]
        if height <= 0.1:
            continue
        near = (xyz[:, 1] > foot[1] + 0.06) & (xyz[:, 1] < c[1])
        near &= (np.abs(xyz[:, 0] - foot[0]) < 2) & (np.abs(xyz[:, 2] - foot[2]) < 2)
        ids = np.flatnonzero(near)
        t = (xyz[ids, 1] - foot[1]) / height
        delta = xyz[ids] - (foot + t[:, None] * (c - foot))
        across = np.abs(delta @ np.cross([0, 1, 0], n))
        behind = np.abs(delta @ n)
        keep[ids[(across < 0.32 - 0.13 * t) & (behind < 1.10)]] = False
    return keep
