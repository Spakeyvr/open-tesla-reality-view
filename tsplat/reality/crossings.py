"""Recover well observed turns that an axis-aligned range estimate can reject.

Fit a short arc of measured silhouettes directly, including camera pitch and
roll. A support edge hidden by another vehicle is a bound, not a measurement
of body width. Preserve existing tracks unless the new views explain them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares

from . import fit
from . import tracking as tr
from .detect import CAR_CLASSES
from .geometry import flat, yaw
from .shape import PRIOR, outline
from .transitions import _clear


def _obscured(group, neighbours):
    # A joint fit can include sensors with different crop sizes.
    shapes = np.array([o.shape for o in group]).T
    hidden = tr._truncated(np.array([o.box for o in group]), shapes)[:, ::2]
    for j, o in enumerate(group):
        x, y, r, b = o.box
        for other in neighbours.get((o.camera, o.index), ()):
            if other is o:
                continue
            left, top, right, bottom = other.box
            if min(bottom, b) - max(top, y) < 0.4 * (b - y) or bottom - top < 1.1 * (b - y):
                continue
            margin = max(4, 0.10 * (b - y))
            if left < x and x - margin < right < r - 0.15 * (r - x):
                hidden[j, 0] = True
            if right > r and x + 0.15 * (r - x) < left < r + margin:
                hidden[j, 1] = True
    return hidden


def _arc(p, seconds):
    """Integrate speed along the heading with two-point Gauss-Legendre quadrature."""
    x, z, heading, speed, rate, accel, h = p[:7]
    s = seconds[:, None] * [0.5 - 1 / np.sqrt(12), 0.5 + 1 / np.sqrt(12)]
    angle = heading + rate * s
    travel = (speed + accel * s) * seconds[:, None]
    dx = np.mean(travel * np.sin(angle), axis=1)
    dz = np.mean(travel * np.cos(angle), axis=1)
    return np.column_stack((x + dx, np.full(len(s), h), z + dz)), heading + rate * seconds


def _fit(group, neighbours, rec, motion, rig, uid, kinds):
    """Estimate range from angular height and solve each candidate body against all views."""
    indices = np.array([o.index for o in group])
    anchor = indices[len(indices) // 2]
    dt = rec.time[indices] - rec.time[anchor]
    origin = motion.pos[anchor]
    translation = motion.pos[indices] - origin
    basis = motion.basis[indices]
    boxes = np.array([o.box for o in group])
    height = boxes[:, 3] - boxes[:, 1]
    clipped = _obscured(group, neighbours)
    solid = ~clipped.any(axis=1)
    use = solid & ((boxes[:, 2] - boxes[:, 0]) > 0.72 * height)
    if use.sum() < 5 or np.ptp(dt[use]) < 0.30:
        return
    target = np.array([fit.supports(o)[0] for o in group])
    side = fit.NORMALS[0]
    hidden = (clipped[:, 0, None] & (side < -0.01)) | (clipped[:, 1, None] & (side > 0.01))
    weights = np.sqrt([o.score for o in group]) / (2 + 0.035 * height) * np.where(solid, 1.0, 0.52)
    cams = []
    rays = np.empty((len(indices), 2, 3))
    eye = np.empty_like(translation)
    for name in sorted({o.camera for o in group}):
        rows = np.array([j for j, o in enumerate(group) if o.camera == name])
        lens, shape = rig[name], group[rows[0]].shape
        centres = boxes[rows, ::2].mean(axis=1)
        uv = np.stack((np.repeat(centres[:, None], 2, axis=1), boxes[rows, 1::2]), axis=2)
        rays[rows] = lens.rays(uv, shape) @ basis[rows].transpose(0, 2, 1)
        eye[rows] = translation[rows] + basis[rows] @ lens.centre
        cams.append((lens, shape, rows))

    def error(p, unit):
        centre, angle = _arc(p, dt)
        local = ((centre - translation)[:, None] + yaw(unit[None] * p[7:], angle[:, None])) @ basis
        measured = np.empty_like(target)
        for lens, shape, rows in cams:
            uv = lens.project(local[rows], shape, extend=True)
            measured[rows] = np.max(uv @ fit.NORMALS, axis=1)
        delta = measured - target
        return np.where(hidden & (delta > 0), 0, delta)

    def loss(p, unit, prior):
        residual = error(p, unit) * weights[:, None]
        size = (p[7:] - prior) / (prior * [0.06, 0.08, 0.105])
        return np.r_[
            residual.ravel(),
            p[4] / 0.25,
            p[5] / 1.8,
            p[6] / 0.32,
            size * np.sqrt(len(group)) * 0.7,
            np.minimum(0, p[3] + dt[[0, -1]] * p[5]) / 0.35,
        ]

    for kind in kinds:
        body, prior = outline(kind), PRIOR[kind]
        distance = prior[1] / np.maximum(rays[:, 0, 1] - rays[:, 1, 1], 0.005)
        estimate = eye + (distance[:, None] + 1.3) * rays.mean(axis=1)
        velocity, pos = np.polyfit(dt[use], estimate[use, ::2], 1)
        start = np.r_[pos, np.arctan2(*velocity), min(np.linalg.norm(velocity), 36), 0, 0, 0, prior]
        result = least_squares(loss, start, args=(body, prior), max_nfev=26, loss="soft_l1", f_scale=2, x_scale="jac")
        p = result.x
        speeds = p[3] + dt[[0, -1]] * p[5]
        if (
            min(speeds) < 0.6
            or max(speeds) > 37
            or abs(p[4]) > 0.67
            or max(speeds) * abs(p[4]) > 6
            or abs(p[5]) > 4
            or abs(p[6]) > 1.3
            or np.any(abs(p[7:] / prior - 1) > [0.12, 0.16, 0.22])
        ):
            continue
        residual = np.mean(abs(error(p, body)), axis=1) / np.maximum(height, 1)
        # One good sensor cannot legitimize an unrelated vehicle on the other one.
        if any(np.median(residual[rows]) > 0.078 or np.quantile(residual[rows], 0.85) > 0.135 for _, _, rows in cams):
            continue
        frames = np.arange(indices[0], indices[-1] + 1)
        world, heading = _arc(p, rec.time[frames] - rec.time[anchor])
        centres = motion.relative(origin + world, frames)
        centres[:, 1] = 0
        if not np.isfinite(centres).all() or np.max(np.linalg.norm(centres, axis=1)) > 94:
            continue
        track = tr.Track(
            uid, kind, p[7:], int(frames[0]), centres, heading - motion.angle[frames], np.ones(len(frames)), group
        )
        yield result.cost / len(group), track


def _pieces(group, rec):
    """Stop an edge-clipped track from absorbing the next vehicle at the border."""
    first = 0
    for j in range(1, len(group)):
        prev, o = group[j - 1 : j + 1]
        h, k = prev.box[3] - prev.box[1], o.box[3] - o.box[1]
        edge = min(prev.box[0], prev.shape[0] - prev.box[2], o.box[0], o.shape[0] - o.box[2])
        if (
            prev.shape != o.shape
            or rec.time[o.index] - rec.time[prev.index] > 0.45
            or (edge < 0.02 * o.shape[0] and min(h, k) < 0.59 * max(h, k))
        ):
            yield group[first:j]
            first = j
    yield group[first:]


def _waiting(group, other, rec, motion, rig):
    """Extend an independently confirmed stationary cross-street vehicle."""
    if not other.observations or other.roof_only or other.first <= group[-1].index:
        return None
    if rec.time[other.first] - rec.time[group[-1].index] > 1.2:
        return None
    ids = np.arange(other.first, other.stop)
    if len(ids) < rec.fps or np.ptp(motion.distance[ids]) < 6 or np.any(rec.cut[group[0].index + 1 : other.first + 1]):
        return None
    pos = motion.to_world(other.centres, ids)
    heading = np.unwrap(other.angles + motion.angle[ids])
    if np.linalg.norm(np.ptp(pos[:, ::2], axis=0)) > 0.35 or np.ptp(heading) > 0.08:
        return None
    rows = np.array([o.index for o in group])
    if np.ptp(motion.distance[rows]) < 6:
        return None
    rel = pos[0] - motion.pos[rows]
    body = yaw(outline(other.kind) * other.size, heading[0])
    shape = group[0].shape
    points = (rel[:, None] + body) @ motion.basis[rows]
    if np.any(points[:, :, 2] <= 0):
        return None
    uv = rig["front"].project(points, shape, extend=True)
    predicted = np.column_stack((uv.min(axis=1), uv.max(axis=1))).clip(0, (*shape, *shape))
    overlap = [tr._iou(o.box, b) for o, b in zip(group, predicted, strict=True)]
    if np.median(overlap) < 0.60 or np.quantile(overlap, 0.2) < 0.48:
        return None
    frames = np.arange(rows[0], other.first)
    centres = motion.relative(pos[0], frames)
    centres[:, 1] = 0
    return replace(
        other,
        first=int(rows[0]),
        centres=np.vstack((centres, other.centres)),
        angles=np.r_[heading[0] - motion.angle[frames], other.angles],
        opacity=np.r_[np.ones(len(frames)), other.opacity],
        observations=group + other.observations,
    )


def _bridge(track, other, rec, motion, rig):
    """Rejoin two front sightings across a turn only outside the camera's field of view."""
    left, right = track.stop - 1, other.first
    dt = rec.time[right] - rec.time[left]
    if (
        not 0.1 < dt < 5
        or track.kind != other.kind
        or min(len(track.centres), len(other.centres)) < 2
        or len(other.observations) < 8
        or rec.cut[left + 1 : right + 1].any()
        or other.roof_only
        or other.observations[0].camera != "front"
        or np.cos(motion.angle[right] - motion.angle[left]) > np.cos(0.20)
    ):
        return None
    last, new = track.observations[-1], other.observations[0]
    w = last.shape[0]
    if last.shape != new.shape or not (
        max(last.box[0], new.box[0]) < w * 0.03 or min(last.box[2], new.box[2]) > w * 0.97
    ):
        return None
    if np.max(abs(track.size / other.size - 1)) > 0.14 or _appearance(track.observations, other.observations) > 0.54:
        return None

    def anchor(t, end):
        k = min(len(t.centres) - 1, 6)
        i = np.array([t.stop - 1 - k, t.stop - 1]) if end else np.array([t.first, t.first + k])
        p = motion.to_world(t.centres[i - t.first], i)[:, ::2]
        return p[int(end)], (p[1] - p[0]) / (rec.time[i[1]] - rec.time[i[0]])

    a, v = anchor(track, True)
    b, u = anchor(other, False)
    delta = b - a - 0.5 * dt * (v + u)
    # Departure from the mean endpoint velocity grows quadratically with
    # the gap during a turn. Check the actual acceleration on the curve below.
    if np.linalg.norm(delta) > 0.65 + 0.55 * dt**2 or min(np.linalg.norm(v), np.linalg.norm(u)) < 3:
        return None
    arc = CubicHermiteSpline(rec.time[[left, right]], [a, b], [v, u])
    rows = np.arange(left, right + 1)
    times = rec.time[rows]
    velocity = arc(times, 1)
    angles = np.unwrap(np.arctan2(*velocity.T))
    if (
        np.max(np.linalg.norm(arc(times, 2), axis=1)) > 4.5
        or np.max(abs(np.diff(angles) / np.diff(times))) > 0.62
        or np.max(np.linalg.norm(velocity, axis=1)) > 38
    ):
        return None
    theta = angles - motion.angle[rows]
    if np.min(np.cos(theta[[0, -1]] - [track.angles[-1], other.angles[0]])) < 0.99:
        return None
    world = flat(*arc(times).T)
    centres = motion.relative(world, rows)
    centres[:, 1] = 0
    local = np.einsum("ni,nij->nj", world - motion.pos[rows], motion.basis[rows])
    uv = rig["front"].project(local, last.shape, extend=True)
    if np.min(centres[:, 2]) < 5 or np.mean((uv[:, 0] > 0) & (uv[:, 0] < w)) > 0.06:
        return None
    return replace(
        track,
        centres=np.vstack((track.centres, centres[1:-1], other.centres)),
        angles=np.unwrap(np.r_[track.angles, theta[1:-1], other.angles]),
        opacity=np.ones(other.stop - track.first),
        observations=track.observations + other.observations,
    )


def _appearance(a, b):
    return tr._appearance(np.median([o.color for o in a], axis=0), np.median([o.color for o in b], axis=0))


def _repair(known, neighbours, rec, motion, rig):
    """Undo an edge identity switch only when a later sighting confirms the turn.

    The basic solver can accept a trajectory whose last few masks belong to
    a smaller car revealed as the first one leaves the image. Never discard
    an independently tracked camera or replace a normal, continuous track.
    """
    for old in list(known.values()):
        obs = old.observations
        if (
            known.get(old.uid) is not old
            or old.kind > 2
            or old.roof_only
            or len(obs) < 9
            or any(o.camera != "front" for o in obs)
            or old.first != obs[0].index
            or old.stop != obs[-1].index + 1
        ):
            continue
        group = next(_pieces(obs, rec))
        tail = obs[len(group) :]
        if not tail or len(group) < 8 or len(tail) * 3 > len(group):
            continue
        last, first = group[-1], tail[0]
        if (
            min(last.box[0], last.shape[0] - last.box[2]) > last.shape[0] * 0.02
            or first.box[3] - first.box[1] >= 0.59 * (last.box[3] - last.box[1])
            or np.median([o.score for o in tail]) >= 0.60
            or np.median([o.score for o in group]) < 0.66
            or not 0.6 <= rec.time[last.index] - rec.time[old.first] <= 5.5
        ):
            continue
        for _, fitted in _fit(group, neighbours, rec, motion, rig, old.uid, [old.kind]):
            shift = np.linalg.norm(old.centres[: len(fitted.centres)] - fitted.centres, axis=1)
            if np.median(shift) > 4:
                continue
            possible = []
            for other in known.values():
                if other.first < old.stop:
                    continue
                joined = _bridge(fitted, other, rec, motion, rig)
                if joined is not None:
                    possible.append((other, joined))
            if len(possible) == 1:
                other, joined = possible[0]
                obstacles = [a for a in known.values() if a is not old and a is not other]
                if _clear(joined, obstacles):
                    del known[other.uid]
                    known[old.uid] = joined


def _match(group, sides, owners, known, neighbours, rec, motion, rig, uid):
    """Test a shared trajectory on both sides of the gap between the two lenses."""
    last = group[-1]
    direction = -1 if last.box[0] < last.shape[0] * 0.05 else 1
    camera = "left_pillar" if direction < 0 else "right_pillar"
    if min(last.box[0], last.shape[0] - last.box[2]) > 0.06 * last.shape[0]:
        return
    for side in sides:
        first = side[0]
        if (
            first.camera != camera
            or first.index <= group[0].index
            or not -0.32 <= rec.time[first.index] - rec.time[last.index] <= 1
            or rec.cut[group[0].index + 1 : max(last.index, side[-1].index) + 1].any()
            or (first.box[0] if direction > 0 else first.shape[0] - first.box[2]) > 0.09 * first.shape[0]
            or _appearance(group, side) > 1.35
        ):
            continue
        members = {owners[id(o)] for o in side if id(o) in owners}
        if len(members) > 1:
            continue
        old = known.get(next(iter(members), None))
        if old is not None:
            if old.first < first.index or old.stop > side[-1].index + 1 or old.kind > 2:
                continue
            identities = {id(o) for o in side}
            if not all(id(o) in identities for o in old.observations):
                continue
        both = sorted(group + side, key=lambda o: o.index)
        for cost, candidate in _fit(
            both, neighbours, rec, motion, rig, old.uid if old else uid, [old.kind] if old else (0, 1, 2)
        ):
            if old:
                i = old.first - candidate.first
                shift = np.linalg.norm(candidate.centres[i : i + len(old.centres)] - old.centres, axis=1)
                if np.median(shift) > 4 or np.max(shift) > 7:
                    continue
            yield cost, candidate, old


def recover(rec, motion, rig, observations, tracks):
    if getattr(motion, "basis", None) is None:
        return tracks
    known = {t.uid: t for t in tracks}
    uid = max(known, default=0) + 1
    neighbours = defaultdict(list)
    for o in observations:
        if o.label in CAR_CLASSES and o.score > 0.45:
            neighbours[o.camera, o.index].append(o)
    _repair(known, neighbours, rec, motion, rig)
    owners = {id(o): t.uid for t in known.values() for o in t.observations}
    groups = tr._image_tracks(
        tr._unique((o for o in observations if o.camera == "front" or o.camera.endswith("_pillar")), angular=True), rec
    )
    parts = [p for group in groups for p in _pieces(group, rec) if len(p) >= 8]
    sides = [p for p in parts if p[0].camera != "front" and rec.time[p[-1].index] - rec.time[p[0].index] < 5.5]
    for group in parts:
        if group[0].camera != "front" or any(id(o) in owners for o in group):
            continue
        start, stop = group[0].index, group[-1].index
        w, h = group[0].shape
        boxes = np.array([o.box for o in group])
        if (
            not 0.60 <= rec.time[stop] - rec.time[start] <= 5.5
            or np.median([o.score for o in group]) < 0.66
            or np.quantile(boxes[:, 3] - boxes[:, 1], 0.75) < 0.05 * h
            or np.ptp(boxes[:, ::2].mean(axis=1)) < 0.09 * w
        ):
            continue

        def clear(track, old):
            others = [t for t in known.values() if t is not old and t.first < track.stop and t.stop > track.first]
            return _clear(track, others)

        def proposals(group, uid):
            for old in known.values():
                waiting = _waiting(group, old, rec, motion, rig)
                if waiting is not None and _appearance(group, old.observations) < 1.1:
                    yield waiting, old
            linked = _match(group, sides, owners, known, neighbours, rec, motion, rig, uid)
            match = min(linked, key=lambda row: row[0], default=None)
            if match is not None:
                yield match[1], match[2]
                return
            kinds = (2,) if np.mean([o.label == 7 for o in group]) > 0.60 else (0, 1)
            candidates = _fit(group, neighbours, rec, motion, rig, uid, kinds)
            # Changing body class also changes estimated depth. If the best
            # solution collides, trying smaller bodies can duplicate that car
            # at another range along exactly the same camera rays.
            best = min(candidates, key=lambda row: row[0], default=None)
            if best is None:
                return
            track = best[1]
            possible = []
            for old in known.values():
                joined = _bridge(track, old, rec, motion, rig)
                if joined is not None:
                    possible.append((replace(joined, uid=old.uid), old))
            if len(possible) == 1:
                yield possible[0]
            yield track, None

        for candidate, previous in proposals(group, uid):
            if clear(candidate, previous):
                known[candidate.uid] = candidate
                owners.update((id(o), candidate.uid) for o in candidate.observations)
                uid += int(previous is None)
                break
    return list(known.values())
