"""Metric seeds for a persistent 3D reconstruction, independent of the playback camera.

Sweep candidate planes through each masked reference pinhole. Two other
exposures must support a point. Use the best matches to fit inverse depth
against the monocular estimate, then use that estimate as a soft prior where
the image match is ambiguous. Retain the strongest sample in each 3D voxel.

This spends CPU on multi-view agreement. Distant depth is sampled more finely
than nearby depth. Very close surfaces are left to terrain and the sparse
fallback handles short, stationary or texture-poor sequences.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import landmarks
from .survey import Shot


@dataclass
class _Image:
    shot: Shot
    pixels: np.ndarray
    valid: np.ndarray
    response: np.ndarray
    texture: np.ndarray
    K: np.ndarray


def _prepare(shot, bgr, keep, width=360):
    import cv2

    w, h = shot.lens.shape
    scale = min(1.0, width / w)
    size = round(w * scale), round(h * scale)
    rgb = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype("f")
    mask = cv2.resize(keep, size, interpolation=cv2.INTER_AREA) >= 241
    f = shot.lens.focal * np.divide(size, [w, h])
    cx, cy = (np.array(size) - 1) * 0.5
    K = np.array([[f[0], 0, cx], [0, f[1], cy], [0, 0, 1.0]])
    soft = cv2.GaussianBlur(gray, (0, 0), 2.6)
    high = gray - soft
    contrast = np.sqrt(cv2.GaussianBlur(high**2, (0, 0), 2.0))
    response = np.clip(74 + 0.45 * gray + 46 * high / (contrast + 5.0), 28, 235).astype("uint8")
    # Preserve the local silhouette of sky edges, but never initialize the sky itself.
    accept = cv2.dilate(mask.astype("uint8"), np.ones((3, 3), "uint8"))
    response[accept == 0] = 0
    return _Image(shot, rgb, mask, response, contrast, K)


def _volume(ref, neighbors, rho):
    """Low costs require at least two agreeing views, tolerating partial occlusion."""
    import cv2

    # Plane-induced homographies in the target pinhole, including arbitrary yaw and lever arms.
    inv = np.linalg.inv(ref.K)
    maps = []
    for src in neighbors:
        H = src.K @ src.shot.axis.T
        R = H @ ref.shot.axis @ inv
        t = H @ (ref.shot.centre - src.shot.centre)
        mats = np.broadcast_to(R, (len(rho), 3, 3)).copy()
        mats[:, :, 2] += t[None] * rho[:, None]
        maps.append((mats, src))
    h, w = ref.response.shape
    out = np.empty((len(rho), h, w), "uint8")
    for k in range(len(rho)):
        best = second = None
        for maps1, src in maps:
            matrix = maps1[k]
            target = cv2.warpPerspective(src.response, matrix, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            # A plane crossing the neighbouring optical centre can fold
            # backwards onto valid sensor coordinates.
            u, v, t = matrix[2]
            if t + min(0.0, w * u) + min(0.0, h * v) < 0.01:
                target[(u * np.arange(w) + v * np.arange(h)[:, None] + t) < 0.01] = 0
            diff = cv2.absdiff(ref.response, target)
            diff = cv2.min(diff, 65)
            avg = cv2.boxFilter(diff, -1, (5, 5))
            cost = cv2.addWeighted(avg, 0.75, diff, 0.25, 0.0)
            cost[target < 20] = 90
            if best is None:
                best = cost
            else:
                rem = cv2.max(best, cost)
                best = cv2.min(best, cost)
                if second is None:
                    second = rem
                else:
                    second = cv2.min(second, rem)
        out[k] = cv2.addWeighted(best, 0.47, second, 0.53, 0.0)
    return out


def _calibrate(depth, x, weight):
    """Estimate a positive scale and shift using consensus then robust regression."""
    use = np.isfinite(depth) & (depth > 0.01) & (weight > 0) & (x > 0)
    if use.sum() < 24:
        return None
    d, z, w = depth[use], x[use], weight[use]
    if len(d) > 3000:
        k = np.linspace(0, len(d) - 1, 3000).astype(int)
        d, z, w = d[k], z[k], w[k]
    # Fit metric inverse depth against network response. Prevent a single
    # far wall or repeated foreground pattern from dictating the scale.
    A = np.stack([d, np.ones(len(d))], axis=1).astype("d")
    rng = np.random.default_rng(42)
    i, j = rng.integers(len(d), size=(2, 100))
    g = np.abs(d[i] - d[j]) > 0.10
    i, j = i[g], j[g]
    s = (z[i] - z[j]) / (d[i] - d[j])
    b = z[i] - s * d[i]
    ok = (s > 0.002) & (s < 0.10) & (abs(b) < 0.04)
    if ok.sum() == 0:
        return None
    p = np.column_stack([s[ok], b[ok]])
    err = (A @ p.T - z[:, None]) / (0.0015 + 0.11 * z[:, None])
    score = (w[:, None] / (1.0 + err * err)).sum(axis=0)
    guess = p[score.argmax()]
    for _ in range(6):
        tol = 0.001 + 0.12 * z
        residual = (A @ guess - z) / tol
        # A low-scatter consensus can reject outliers more aggressively.
        scatter = np.clip(2.5 * np.median(np.abs(residual)), 0.2, 1.0)
        robust = w / (1.0 + (residual / scatter) ** 2) / np.maximum(0.004, tol)
        estimate = np.linalg.solve((A.T * robust) @ A + np.diag([1.0e-3, 1.0e-3]), (A.T * robust) @ z)
        if not 0.002 < estimate[0] < 0.10 or abs(estimate[1]) > 0.04:
            break
        guess = estimate
    return guess


def _fit(ref, neighbors, depth, h_cam):
    """Refine the best plane to sub-bin precision and back-project once in the fixed scene."""
    import cv2

    rho = np.r_[np.linspace(1 / 265, 0.018, 33), np.linspace(0.019, 0.050, 24), np.linspace(0.053, 1 / 5, 33)].astype(
        "f"
    )
    c = _volume(ref, neighbors, rho)
    H, W = ref.response.shape
    K = ref.K
    y, x = np.nonzero(ref.valid)
    val = c[:, y, x].T.astype("f")
    ids = np.arange(len(y))
    i = val.argmin(axis=1)
    raw = rho[i]
    cost = val[ids, i]
    outside = abs(rho - raw[:, None]) > np.maximum(0.0035, 0.18 * raw)[:, None]
    rival = np.where(outside, val, 255.0).min(axis=1)
    confidence = (rival - cost) / (4 + cost)
    confidence *= np.minimum(1, ref.texture[y, x] / 5)
    confidence[(i == 0) | (i == len(rho) - 1) | (cost > 20)] = 0
    d = cv2.resize(np.asarray(depth, dtype="f"), (W, H), interpolation=cv2.INTER_LINEAR)[y, x]
    q = _calibrate(d, raw, np.maximum(0, confidence - 0.15))
    if q is None:
        # Without a measurable relation to metric depth, trust only the
        # unambiguous multi-view matches. Do not invent a network scale.
        objective = val
        penalty = np.zeros_like(cost)
    else:
        prior = (d * q[0] + q[1]).clip(0.003, 0.22).astype("f")
        prior[~np.isfinite(prior)] = raw[~np.isfinite(prior)]
        res = abs(rho - prior[:, None]) / (0.001 + 0.2 * prior[:, None])
        objective = val + 7.5 * np.minimum(2.0, res)
        penalty = 0.13 * np.exp(-res[ids, objective.argmin(axis=1)])
    winner = objective.argmin(axis=1)
    z = rho[winner]
    k = winner.clip(1, len(rho) - 2)
    left = objective[ids, k - 1] - objective[ids, k]
    right = objective[ids, k + 1] - objective[ids, k]
    subpixel = np.clip(0.5 * (left - right) / np.maximum(0.05, left + right), -0.5, 0.5)
    z = z + subpixel * (rho[k + 1] - rho[k - 1]) / 2
    cost = val[ids, winner]
    support = np.minimum(2.0, (rival - cost) / (4 + cost))
    qa = np.minimum(ref.texture[y, x] / 7.0, 1.0)
    # Geometric support can override a poor depth prior.
    score = (0.3 + qa) * np.exp(-cost / 17.0) * (0.25 + np.maximum(0, support)) + penalty
    ray = np.column_stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))])
    xyz = ref.shot.centre + (ray / z[:, None]) @ ref.shot.axis.T
    valid = (
        (xyz[:, 1] > ref.shot.centre[1] - h_cam - 0.25)
        & (xyz[:, 1] < ref.shot.centre[1] + 35)
        & (ray[:, 1] < 0.14)
        & (cost < 24)
    )
    valid &= (winner > 0) & (winner < len(rho) - 1)
    if q is None:
        valid &= confidence > 0.12
    keep = np.flatnonzero(valid)
    # Reserve angular coverage as well as sharp detail. Otherwise highly
    # textured foliage can consume the whole budget before quiet walls.
    keep = keep[np.argsort(-score[keep])]
    cell = (y[keep] // 5) * W + x[keep] // 5
    _, winner = np.unique(cell, return_index=True)
    score = score / (0.4 + score)
    score[keep[winner]] += 0.73
    keep = keep[np.argsort(-score[keep])[:4200]]
    return xyz[keep], ref.pixels[y[keep], x[keep], ::-1], score[keep]


def _compact(xyz, colors, score, maximum):
    order = np.argsort(-score)
    cells = np.rint(xyz[order] / 0.19).astype(np.int64)
    key = cells[:, 0] + (cells[:, 1] << 19) + (cells[:, 2] << 38)
    _, keep = np.unique(key, return_index=True)
    keep = order[np.sort(keep)[:maximum]]
    return xyz[keep], colors[keep]


def _read_mask(root, shot):
    import cv2

    path = root / "images" / "masks" / f"{shot.stem}.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"Could not read the survey mask for {shot.filename}")
    near = (np.arange(shot.lens.height) - shot.lens.centre[1]) / shot.lens.focal
    mask[near > 0.155] = 0
    return mask


def _crop_masks(root, shots):
    """Match landmarks.seeded's training masks, staging before replacement."""
    import cv2

    folder = root / "images" / "masks"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for active in shots.values():
            for shot in active:
                path = Path(temp) / f"{shot.stem}.png"
                if not cv2.imwrite(str(path), _read_mask(root, shot)):
                    raise OSError(f"Could not write survey mask {shot.filename}")
        for path in Path(temp).glob("*.png"):
            path.replace(folder / path.name)


def _windows(active):
    """Use one prediction per triplet plus nearer observations for parallax.

    Reuse neighbouring reference images. Adjacent exposures are not assumed
    evenly spaced in time, so avoid repeated poses and sharp turns.
    """
    for i in range(0, len(active), 3):
        targets = []
        for delta in (-3, -2, 1, 3):
            j = i + delta
            if j < 0 or j >= len(active):
                continue
            if active[i].axis[:, 2] @ active[j].axis[:, 2] < 0.25:
                continue
            if all(np.linalg.norm(active[j].centre - active[k].centre) > 0.35 for k in (i, *targets)):
                targets.append(j)
        if len(targets) >= 2:
            yield i, targets


def _sweep(root, active, motion, offset, network):
    import cv2

    cache = {}
    for i, targets in _windows(active):
        cache = {k: v for k, v in cache.items() if k >= i - 3}
        for j in (i, *targets):
            if j in cache:
                continue
            shot = active[j]
            pixels = cv2.imread(str(root / "images" / shot.filename))
            if pixels is None:
                raise OSError(f"Could not read survey image {shot.filename}")
            view = _prepare(shot, pixels, _read_mask(root, shot))
            cache[j] = view, pixels if j % 3 == 0 else None
        ref, bgr = cache[i]
        if np.count_nonzero(ref.valid & (ref.texture > 2)) < 80:
            continue
        shot = active[i]
        h_cam = shot.centre[1] - (motion.pos[shot.frame, 1] - offset[1])
        depth = network(shot, bgr)
        xyz, rgb, score = _fit(ref, [cache[j][0] for j in targets], depth, h_cam)
        if len(xyz):
            yield xyz, rgb, score


def seeded(root, shots, motion, offset, network, maximum=225000):
    """Return world XYZ and RGB seed arrays for the static scene.

    Work on a rolling set of reduced views. No per-shot products are kept
    after seeding. Use the existing sparse and monocular initialization if
    overlap, texture or scene support cannot sustain a multiview estimate.
    """
    import cv2

    root = Path(root)
    threads = cv2.getNumThreads()
    try:
        # Positive counts do not bound OpenCV's macOS GCD backend.
        cv2.setNumThreads(0)
        samples = []
        for active in shots.values():
            samples.extend(_sweep(root, active, motion, offset, network))
        if len(samples) < 2 or sum(len(s[0]) for s in samples) < 256:
            return landmarks.seeded(root, shots, motion, offset, network, maximum=maximum)
        xyz, rgb, score = (np.concatenate(parts) for parts in zip(*samples, strict=True))
        result = _compact(xyz, rgb, score, maximum)
        _crop_masks(root, shots)
        return result
    finally:
        cv2.setNumThreads(0 if threads == 1 else threads)
