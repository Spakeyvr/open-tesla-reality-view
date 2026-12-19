"""One rigid shape and a smooth 3-DOF path per traffic participant, jointly fitted to all cameras.

Each observed silhouette gives support distances in a set of directions. At a sensor
edge it provides a lower bound, not a target for the end of the vehicle. Only three
parameters (metric width, height, length) are shared over the lifetime of a track.
Pose observations are coupled in world space, including across camera handovers.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve

from .geometry import flat, yaw
from .shape import PRIOR, outline

THETA = np.arange(12) * np.pi / 6.0
NORMALS = np.array([np.cos(THETA), np.sin(THETA)])


def supports(observation):
    """Tangents of the observed convex silhouette, plus one-sided visibility flags."""
    import cv2

    (x, y), _ = observation.xy()
    mask = observation.mask()
    points = cv2.findNonZero(mask)
    if points is None:
        x0, y0, x1, y1 = observation.box
        hull = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    else:
        hull = cv2.convexHull(points).reshape(-1, 2) + [x + 0.5, y + 0.5]
    scores = hull @ NORMALS
    contact = hull[np.argmax(scores, axis=0)]
    shape = np.array(observation.shape)
    m = shape * 0.012
    edge = np.any((contact < m) & (NORMALS.T < -0.001) | (contact > shape - m) & (NORMALS.T > 0.001), axis=1)
    return scores.max(axis=0), edge


def _rows(coefficients, columns, width):
    """Sparse block per measurement, with column indices shared by each group of residuals."""
    n, k, u = coefficients.shape
    cols = np.broadcast_to(columns[:, None, :], (n, k, u))
    rows = np.repeat(np.arange(n * k), u)
    return coo_matrix((coefficients.ravel(), (rows, cols.ravel())), shape=(n * k, width)).tocsr()


def _regularizer(t):
    n = len(t)
    h = np.diff(t)
    avg = (h[1:] + h[:-1]) * 0.5
    i = np.arange(n - 2)
    cols = np.column_stack([3 * i, 3 * i + 3, 3 * i + 6])
    dd = np.column_stack([1 / h[:-1], -1 / h[:-1] - 1 / h[1:], 1 / h[1:]]) / avg[:, None]
    # At high rates, avoid weighting a minute's worth of observations by the frame rate squared.
    width = 3 * n + 3
    smooth = [_rows((dd / sd)[:, None, :], cols + k, width) for k, sd in enumerate((1.35, 1.35, 0.13))]
    diff = np.column_stack([-np.ones(n - 1), np.ones(n - 1)]) / (0.30 * h[:, None])
    start = np.arange(n - 1) * 3 + 2
    smooth.append(_rows(diff[:, None, :], np.column_stack([start, start + 3]), width))
    return vstack(smooth, format="csr")


def _slip(poses, t):
    """Prefer roll along the heading without forcing parked vehicles to move."""
    dx, dz = np.diff(poses[:, :2], axis=0).T
    a = (poses[1:, 2] + poses[:-1, 2]) * 0.5
    c, s = np.cos(a), np.sin(a)
    err = c * dx - s * dz
    turn = -(s * dx + c * dz) / 2
    sigma = 0.23 * np.diff(t)
    coeff = np.column_stack([-c, s, turn, c, -s, turn]) / sigma[:, None]
    cols = 3 * np.arange(len(dx))[:, None] + np.arange(6)
    return _rows(coeff[:, None, :], cols, poses.size + 3), err / sigma


class Evidence:
    def __init__(self, track, kind, rig, motion):
        # Batch projections which share a sensor, even for an asynchronous multi-camera drive.
        self.groups = {}
        for i, h in enumerate(track):
            self.groups.setdefault((h.obs.camera, h.obs.shape), []).append(i)
        self.groups = [(rig[cam], shape, np.array(g)) for (cam, shape), g in self.groups.items()]
        self.unit = outline(kind)
        indices = np.array([h.i for h in track])
        self.origin = motion.pos[indices]
        # Fit distances in each exposure's local road plane. The world
        # exporter restores the measured elevation, pitch and roll once.
        self.origin[:, 1] = 0.0
        self.yaw = motion.angle[indices]
        target, edge = zip(*(supports(h.obs) for h in track), strict=True)
        self.target = np.array(target)
        self.edge = np.array(edge)
        boxes = np.array([h.obs.box for h in track])
        scale = np.clip(boxes[:, 3] - boxes[:, 1], 20, 600)
        conf = np.array([h.obs.score for h in track])
        self.weights = np.sqrt(conf)[:, None] / (2.5 + 0.042 * scale[:, None])
        # A cropped photograph rarely reaches the true extent of a vehicle.
        # The whole-body views before and after the handoff should dominate.
        self.weights *= np.array([0.46 if h.clipped else 1.0 for h in track])[:, None]

    def predict(self, pose, dims):
        import cv2

        rel = yaw(flat(pose[:, 0], pose[:, 1]) - self.origin, -self.yaw)
        xyz = yaw(self.unit[None, :, :] * dims, pose[:, 2:3] - self.yaw[:, None]) + rel[:, None, :]
        pred = np.empty_like(self.target)
        for cam, size, rows in self.groups:
            uv = cam.project(xyz[rows], size, extend=True)
            support = np.max(uv @ NORMALS, axis=1)
            # Clip BEFORE computing support. A corner just outside the image can
            # project well below the visible tyres in a wide-angle side camera.
            w, h = size
            rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            clipped = (support[:, 0] > w) | (support[:, 3] > h) | (support[:, 6] > 0) | (support[:, 9] > 0)
            for i in np.flatnonzero(clipped):
                hull = cv2.convexHull(np.float32(uv[i]))
                area, visible = cv2.intersectConvexConvex(hull, rect)
                if area > 4 and visible is not None:
                    support[i] = np.max(visible.reshape(-1, 2) @ NORMALS, axis=0)
            pred[rows] = support
        return pred

    def jacobian(self, pose, dims, idx, threshold):
        local = pose[idx]
        baseline = self.predict(local, dims)
        diff = baseline - self.target
        active = ~self.edge | (diff < 0)
        error = diff * self.weights * active
        jac = []
        for k, eps in enumerate((0.015, 0.015, 0.003, 0.008, 0.008, 0.015)):
            step = np.eye(3)[k % 3] * eps
            p = self.predict(local + step, dims) if k < 3 else self.predict(local, dims + step)
            jac.append((p - baseline) / eps)
        # Iteratively reweighted fit limits the effect of occlusion, shadow and a bad detection.
        w = 1 / np.sqrt(1 + (error / threshold) ** 2)
        coeff = np.stack(jac, axis=-1) * (active * w * self.weights)[:, :, None]
        cols = np.column_stack([3 * idx[:, None] + np.arange(3), np.tile(pose.size + np.arange(3), (len(idx), 1))])
        return _rows(coeff, cols, pose.size + 3), (error * w).ravel()


def _image_cost(evidence, poses, size):
    """Robust silhouette mismatch per exposure in the same units as the moving fit."""
    delta = evidence.predict(poses, size) - evidence.target
    err = np.where(evidence.edge & (delta > 0), 0.0, delta) * evidence.weights
    return np.mean(np.log1p((err / 1.7) ** 2), axis=1)


def _parked(evidence, poses, size, mean, times, idx):
    """Compete a single world pose against a slowly moving fit.

    At rest the velocity direction is unobservable. Inferring yaw from the
    moving rig can make a stopped car turn with the camera. Fit the full
    heading circle to measured silhouettes, including the opposite polarity.
    Keep the moving solution unless one pose explains the entire passage.
    """
    distance = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    duration = times[-1] - times[0]
    turn = np.ptp(np.unwrap(poses[:, 2]))
    if duration < 0.35 or distance > min(2.5 * mean[2], 3.6 * duration):
        return None
    if turn < np.deg2rad(10):
        return None

    n = len(idx)
    observed = _image_cost(evidence, poses[idx], size)
    anchor = np.median(poses[:, :2], axis=0)

    # Search all headings, then refine both ends of the best axis independently.
    def score(theta):
        p = np.broadcast_to(np.r_[anchor, theta], (n, 3))
        return _image_cost(evidence, p, size).mean()

    heading = min(np.arange(24) * (np.pi / 12), key=score)
    same = np.zeros(n, dtype=int)
    prior = np.sqrt(n) * 0.38 / (mean * [0.061, 0.09, 0.13])
    best = None
    for theta in (heading, heading + np.pi):
        x = np.r_[anchor, theta, size]
        for step in range(10):
            # One position, one heading and one shape shared across all observations.
            jac, residual = evidence.jacobian(x[None, :3], x[3:], same, max(1.7, 4 - step))
            h = (jac.T @ jac).toarray()
            rhs = jac.T @ residual
            h[3:, 3:] += np.diag(prior**2)
            rhs[3:] += prior**2 * (x[3:] - mean)
            dx = np.linalg.solve(h + np.diag(0.001 * h.diagonal() + 0.01), rhs)
            if not np.all(np.isfinite(dx)):
                break
            limit = np.array([1.5, 1.5, 0.19, 0.18, 0.18, 0.26])
            x -= 0.88 * np.clip(dx, -limit, limit)
            x[3:] = np.clip(x[3:], mean * [0.89, 0.83, 0.76], mean * [1.13, 1.18, 1.28])
            if abs(dx).max() < 0.001:
                break
        errors = _image_cost(evidence, np.broadcast_to(x[:3], (n, 3)), x[3:])
        if best is None or errors.mean() < best[0].mean():
            best = errors, x

    errors, x = best
    if errors.mean() > 1.12 * observed.mean() + 0.013:
        return None
    # Guard against a long queueing interval hiding a real departure.
    for block in np.array_split(errors - observed, max(1, min(5, n // 3))):
        if block.mean() > max(0.16, 0.40 * observed.mean()):
            return None
    x[2] += 2 * np.pi * np.round((np.median(poses[:, 2]) - x[2]) / (2 * np.pi))
    return np.tile(x[:3], (len(poses), 1)), x[3:]


def _rest_intervals(evidence, poses, size, times, idx):
    """Lock a sustained standstill inside a longer drive, allowing a smooth departure."""
    speed = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) / np.diff(times)
    if not np.any(speed < 0.14):
        return poses
    result = poses.copy()
    intervals = []
    for block in np.split(np.arange(len(poses)), np.flatnonzero(speed >= 0.14) + 1):
        if len(block) < 6 or times[block[-1]] - times[block[0]] < 1.5:
            continue
        anchor = np.median(poses[block], axis=0)
        delta = poses[block] - anchor
        # A car may creep into the stop. Leave both approach and departure
        # untouched, and require a contiguous plateau covering most of it.
        close = (np.linalg.norm(delta[:, :2], axis=1) < 0.13) & (abs(delta[:, 2]) < np.deg2rad(1.2))
        keep = np.flatnonzero(close)
        if len(keep) < max(6, 0.75 * len(block)) or len(keep) != keep[-1] - keep[0] + 1:
            continue
        block = block[keep]
        t = times[block]
        if t[-1] - t[0] < 1.5 or np.median(speed[block[:-1]]) > 0.045:
            continue
        weight = np.minimum(1.0, np.minimum(t - t[0], t[-1] - t) / 0.55)
        result[block] -= delta[keep] * (weight**2 * (3 - 2 * weight))[:, None]
        intervals.append(block)
    if intervals:
        # A small but genuine roll can still be resolved in a nearby camera.
        original = _image_cost(evidence, poses[idx], size)
        locked = _image_cost(evidence, result[idx], size)
        for block in intervals:
            seen = (idx >= block[0]) & (idx <= block[-1])
            if locked[seen].mean() > 1.10 * original[seen].mean() + 0.01:
                result[block] = poses[block]
    return result


def refine(track, kind, rig, rec, motion, steps, idx, seed, mean=None):
    """Sparse damped Gauss-Newton. Runtime grows linearly with observations, not video length."""
    evidence = Evidence(track, kind, rig, motion)
    times = rec.time[steps]
    reg = _regularizer(times)
    mean = PRIOR[kind] if mean is None else mean
    x0 = np.r_[seed.ravel(), mean]
    x = x0.copy()
    prior = np.r_[np.tile([1 / 9, 1 / 9, 1 / 0.8], len(seed)), np.sqrt(len(seed)) * 0.38 / (mean * [0.061, 0.09, 0.13])]
    bias = diags(prior, format="csr")
    for step in range(13):
        pose = x[:-3].reshape(-1, 3)
        jac, err = evidence.jacobian(pose, x[-3:], idx, max(1.7, 6 - step))
        slip, side = _slip(pose, times)
        a = vstack([jac, reg, slip, bias], format="csr")
        b = np.concatenate([err, reg @ x, side, (x - x0) * prior])
        h = a.T @ a
        dx = spsolve(h + diags(0.0005 * h.diagonal() + 0.01), a.T @ b)
        if not np.all(np.isfinite(dx)):
            break
        dx[-3:] = np.clip(dx[-3:], -0.24, 0.24)
        dx[2:-3:3] = np.clip(dx[2:-3:3], -0.22, 0.22)
        dx[:-3] = np.clip(dx[:-3], -3.0, 3.0)
        x -= dx * 0.84
        x[-3:] = np.clip(x[-3:], mean * [0.89, 0.83, 0.76], mean * [1.13, 1.18, 1.28])
        if abs(dx).max() < 0.001:
            break
    poses = x[:-3].reshape(-1, 3)
    candidate = _parked(evidence, poses, x[-3:], mean, times, idx)
    if candidate is not None:
        return candidate
    return _rest_intervals(evidence, poses, x[-3:], times, idx), x[-3:]


def opposing(front, side, rig, rec, motion):
    """Fit an approaching car to the horizontal silhouette in two cameras.

    Intersecting tiny masks with a flat road near the horizon is ill-conditioned.
    Use each left and right edge as a tangent to a moving rigid object instead.
    The two distinct viewing directions constrain speed and passing time. Metric
    scale still depends on the body dimensions, so require angular height to
    independently support the fit in both cameras.
    """
    normals, origins = [], []
    for group in (front, side):
        lens = rig[group[0].camera]
        boxes = np.array([o.box for o in group])
        pixels = np.stack((boxes[:, ::2], np.repeat(boxes[:, 1::2].mean(axis=1, keepdims=True), 2, axis=1)), axis=-1)
        rays = lens.rays(pixels, group[0].shape)
        n = flat(rays[..., 2], -rays[..., 0])
        normals.append(n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True)))
        origins.extend([lens.centre] * len(group))

    obs = front + side
    i = np.array([o.index for o in obs])
    anchor = front[-1].index
    dt = rec.time[i] - rec.time[anchor]
    n = yaw(np.vstack(normals), motion.angle[i, None])
    origin = motion.pos[i] - motion.pos[anchor] + yaw(np.array(origins), motion.angle[i])
    offset = np.sum(n * origin[:, None], axis=2)
    a = np.concatenate([n[:, :, [0, 2]], n[:, :, [0, 2]] * dt[:, None, None]], axis=2)
    # A pixel is worth more metres for a small, distant image.
    sigma = 0.09 + 4 / np.array([o.box[2] - o.box[0] for o in obs])
    heading = motion.angle[anchor] + np.pi
    unit = outline(0) * PRIOR[0]
    weights = 1 / sigma[:, None] ** 2
    for _ in range(6):
        support = n @ yaw(unit, heading).T
        rhs = offset - np.column_stack([support[:, 0].min(axis=1), support[:, 1].max(axis=1)])
        weighted = a * weights[:, :, None]
        try:
            state = np.linalg.solve(np.einsum("ijk,ijl->kl", weighted, a), np.einsum("ijk,ij->k", weighted, rhs))
        except np.linalg.LinAlgError:
            return None
        err = a @ state - rhs
        heading = np.arctan2(*state[2:])
        weights = 1 / (sigma[:, None] ** 2 + err**2)

    nf = len(front)
    cost = max(np.quantile(np.abs(e), 0.75) for e in (err[:nf], err[nf:]))
    if cost > 0.29 or np.cos(heading - motion.angle[anchor]) > -0.97:
        return None
    centre = flat(*state[:2]) + motion.pos[anchor]
    velocity = flat(*state[2:])
    if not 5 < np.linalg.norm(velocity) < 44:
        return None
    relative = motion.relative(centre + velocity * dt[:, None], i)
    relative[:, 1] = 0
    if np.min(abs(relative[:, 0])) < 10 or np.max(abs(relative[:, 0])) > 35 or relative[-1, 2] > 23:
        return None
    cloud = relative[:, None] + yaw(unit[None], heading - motion.angle[i, None])
    heights = []
    for group, points in ((front, cloud[:nf]), (side, cloud[nf:])):
        uv = rig[group[0].camera].project(points, group[0].shape, extend=True)
        measured = np.array([o.box[3] - o.box[1] for o in group])
        heights.append(np.median(measured / np.maximum(1, np.ptp(uv[:, :, 1], axis=1))) * PRIOR[0, 1])
    if not 1.12 < min(heights) <= max(heights) < 2.45 or abs(heights[0] - heights[1]) > 0.36:
        return None
    height = np.mean(heights)
    utility = height > 1.52 and np.mean([o.label == 7 for o in obs]) > 0.5
    kind = 2 if utility else int(height > 1.58)
    size = PRIOR[kind].copy()
    size[1] = np.clip(height, 0.91 * size[1], 1.10 * size[1])
    return cost, kind, size, centre, velocity


def _cab_anchor(origin, slopes):
    """Triangulate the two outer cab edges during the last metres of braking."""
    sx, sy = np.moveaxis(slopes, -1, 0)
    design = np.column_stack((np.ones(sx.size), -sx.ravel(), np.tile([-0.5, 0.5], len(sx))))
    target = (origin[:, 0, None] - sx * origin[:, 2, None]).ravel()
    weight = np.ones_like(target)
    for _ in range(7):
        model = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)[0]
        error = design @ model - target
        weight = 1 / np.sqrt(1 + (error / 0.085) ** 2)
    x, z, width = model
    height = origin[:, 1] + (z - origin[:, 2]) * sy.mean(axis=1)
    if np.quantile(abs(error), 0.80) > 0.095 or np.ptp(np.quantile(height, [0.15, 0.85])) > 0.23:
        return None
    if not (1.42 < width < 2.26 and 8 < z < 32 and 1.59 < np.median(height) < 2.39):
        return None
    return x, z, width, np.median(height)


def _smooth_cab(t, measured, sigma, fixed, anchor):
    """A fixed world point through the stop, and a robust acceleration penalty on both sides."""
    steps = np.diff(t)
    h = np.column_stack([1 / steps[:-1], -1 / steps[:-1] - 1 / steps[1:], 1 / steps[1:]])
    curvature = h / ((steps[1:] + steps[:-1])[:, None] / 2)
    dd = diags(curvature.T, [0, 1, 2], shape=(len(t) - 2, len(t)), format="csr")
    penalty = (dd.T @ dd).tocsc()
    out = np.empty_like(measured)
    for c, acc in enumerate((0.40, 1.15)):
        y = np.where(fixed, anchor[c], measured[:, c])
        std = np.where(fixed, 0.095, sigma[:, c])
        estimate = y
        for _ in range(4):
            w = 1 / (std**2 + ((estimate - y) * 0.5) ** 2)
            estimate = spsolve(penalty / acc**2 + diags(w), w * y)
        out[:, c] = estimate
    return out


def queued(group, lead, lens, rec, motion):
    """Infer a vehicle seen above an occluder. Never interpret the clipped lower edge as a road contact."""
    from scipy.ndimage import median_filter

    i = np.array([ob.index for ob in group])
    t = rec.time[i]
    parent = lead.centres[i - lead.first]
    ego = motion.pos[i]
    follower = motion.to_world(parent, i)
    still = (np.linalg.norm(np.diff(ego, axis=0), axis=1) < 0.31 * np.diff(t)) & (
        np.linalg.norm(np.diff(follower, axis=0), axis=1) < 0.32 * np.diff(t)
    )
    pause = max(np.split(np.arange(len(i)), np.flatnonzero(~still) + 1), key=len)
    if len(pause) < 15 or np.ptp(t[pause]) < 1.6:
        return None
    ref = i[pause[0]]
    heading = motion.angle[ref]
    if np.max(abs(motion.angle[i] - heading)) > 0.10 or np.max(abs(np.sin(lead.angles[i - lead.first]))) > 0.2:
        return None
    boxes = np.array([ob.box for ob in group])
    top = np.stack((boxes[:, ::2], np.repeat(boxes[:, 1:2], 2, axis=1)), axis=-1)
    rays = yaw(lens.rays(top, group[0].shape), motion.angle[i, None] - heading)
    slopes = rays[:, :, :2] / rays[:, :, 2:]
    origin = yaw(ego - motion.pos[ref] + yaw(lens.centre, motion.angle[i]), -heading)
    # Give the approach leverage even if the red light lasts several minutes.
    approach = (i < ref) & (origin[:, 2] > lens.centre[2] - 9.5)
    if approach.sum() < 10 or np.ptp(origin[approach, 2]) < 4:
        return None
    sel = np.r_[np.flatnonzero(approach), pause[:15]]
    fit = _cab_anchor(origin[sel], slopes[sel])
    if fit is None:
        return None
    x, z, width, height = fit
    distance = width / np.diff(slopes[:, :, 0], axis=1).ravel()
    measured = origin[:, [0, 2]] + np.column_stack((slopes[:, :, 0].mean(axis=1) * distance, distance))
    steady = median_filter(abs(measured[:, 1] - z), size=7, mode="nearest") < 1.1
    fixed = np.zeros(len(i), bool)
    start, end = pause[0], pause[0]
    while start > 0 and steady[start - 1]:
        start -= 1
    while end + 1 < len(i) and steady[end + 1]:
        end += 1
    if t[end] - t[pause[0]] < 1.5 or np.median(abs(measured[pause, 0] - x)) > 0.18:
        return None
    fixed[start : end + 1] = True
    # A roof mask and the nearer vehicle's body must have different parallax.
    baseline = parent[sel, 2] / distance[sel]
    if np.ptp(np.quantile(baseline, [0.12, 0.88])) < 0.075:
        return None
    kind = 2 if height > 1.80 and sum(o.label == 7 for o in group) >= 4 else 1
    size = PRIOR[kind].copy()
    size[1] = height
    size[0] = np.clip(width / 0.92, 0.95 * size[0], 1.07 * size[0])
    sigma = np.column_stack((0.08 + 0.003 * distance, 0.14 + 0.0015 * distance**2))
    smoothed = _smooth_cab(t, measured, sigma, fixed, (x, z))
    # Offset from the rear window to the vehicle's footprint centre.
    smoothed[:, 1] += (0.13 if kind == 2 else 0.41) * size[2]
    world = motion.pos[ref] + yaw(flat(smoothed[:, 0], smoothed[:, 1]), heading)
    relative = motion.relative(world, i)
    relative[:, 1] = 0
    gap = relative[:, 2] - parent[:, 2] - 0.5 * (size[2] + lead.size[2])
    if np.median(gap[pause]) < 0.6 or np.median(gap[pause]) > 10:
        return None
    valid = (gap > 0.65) & (relative[:, 2] < 78) & (abs(relative[:, 0] - parent[:, 0]) < 2)
    pieces = np.split(np.arange(len(i)), np.flatnonzero(~valid) + 1)
    keep = next((p for p in pieces if pause[0] in p), None)
    if keep is None or len(keep) < 25:
        return None
    keep = keep[valid[keep]]
    speed = np.diff(smoothed[keep], axis=0) / np.diff(t[keep])[:, None]
    if np.max(abs(speed[:, 0])) > 2.0 or speed[:, 1].min() < -1.5 or speed[:, 1].max() > 41:
        return None
    return kind, size, keep, world[keep], heading
