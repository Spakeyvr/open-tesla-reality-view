"""Repair track discontinuities after the initial world-space fit.

A same-camera reset can reuse the more reliable trajectory. Across the
front/pillar blind angle, refit one body from the measured silhouettes.
A previously hidden vehicle becomes trackable by width as it emerges.
Every replacement retains the original observations and lifetime.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline

from . import tracking as tr
from .fit import refine
from .geometry import flat, yaw
from .shape import PRIOR, outline


def _edge(group, rec):
    """Signed direction of an outward-moving front track or incoming pillar track."""
    if len(group) < 5 or rec.time[group[-1].index] - rec.time[group[0].index] > 5.5:
        return 0
    if np.median([o.score for o in group]) < 0.57 or any(o.shape != group[0].shape for o in group):
        return 0
    width = group[0].shape[0]
    start, end = group[0].box[::2] / width, group[-1].box[::2] / width
    change = end.mean() - start.mean()
    if group[0].camera == "front":
        if end[1] > 0.93 and change > 0.12:
            return 1
        if end[0] < 0.07 and change < -0.12:
            return -1
    elif group[0].camera == "right_pillar" and start[0] < 0.09 and change > 0.08:
        return 1
    elif group[0].camera == "left_pillar" and start[1] > 0.91 and change < -0.08:
        return -1
    return 0


def _pairs(rec, observations, tracks):
    front, side = [], []
    windows = {c: np.zeros(len(rec.time), bool) for c in ("front", "left_pillar", "right_pillar")}

    def add(group, track):
        direction = _edge(group, rec)
        if not direction:
            return
        incoming = group[0].camera == "front"
        (front if incoming else side).append((direction, group, track))
        if track is None:
            return
        # Look for the missing half among unassigned image tracks, even if
        # their depth alone was too uncertain to pass the metric range gate.
        camera = ("left_pillar" if direction < 0 else "right_pillar") if incoming else "front"
        i = group[-1 if incoming else 0].index
        lo, hi = (-0.6, 3) if incoming else (-5, 0.6)
        windows[camera][max(0, i + int(lo * rec.fps)) : i + int(hi * rec.fps)] = True

    for track in tracks:
        cameras = {o.camera for o in track.observations}
        if cameras == {"front"}:
            add(track.observations, track)
        elif "front" not in cameras and len(cameras & {"left_pillar", "right_pillar"}) == 1:
            add([o for o in track.observations if o.camera.endswith("_pillar")], track)

    used = {id(o) for t in tracks for o in t.observations}
    rows = (o for o in observations if o.camera in windows and windows[o.camera][o.index] and id(o) not in used)
    for group in tr._image_tracks(tr._unique(rows, angular=True), rec):
        add(group, None)
    for direction, a, first in front:
        for sign, b, last in side:
            if direction != sign or (first is None and last is None):
                continue
            dt = rec.time[b[0].index] - rec.time[a[-1].index]
            if not -0.45 <= dt <= 1.15 or rec.cut[a[0].index + 1 : b[-1].index + 1].any():
                continue
            if a[0].index >= b[0].index or b[-1].index <= a[-1].index:
                continue
            color = tr._appearance(np.median([o.color for o in a], axis=0), np.median([o.color for o in b], axis=0))
            heavy = all(np.mean([o.label != 2 for o in group]) > 0.65 for group in (a, b))
            if color < (1.55 if heavy else 1.12):
                yield direction, a, b, [t for t in (first, last) if t is not None], color


def _seeds(front, side, direction, rig, rec, motion):
    """Each visible vertical edge is a tangent line to the moving body.

    Sweep both passing and crossing directions, including distinct short and
    long heavy bodies. Clipped edges give no equality constraint. Optimizing
    a free length together with range here can collapse both to zero.
    """
    groups = (front, side)
    obs = front + side
    i = np.array([o.index for o in obs])
    anchor = front[-1].index
    dt = rec.time[i] - rec.time[anchor]
    n, origins, visible = [], [], []
    for group in groups:
        camera = rig[group[0].camera]
        boxes = np.array([o.box for o in group])
        pixels = np.stack((boxes[:, ::2], np.repeat(boxes[:, 1::2].mean(axis=1, keepdims=True), 2, axis=1)), axis=-1)
        rays = camera.rays(pixels, group[0].shape)
        normal = flat(rays[..., 2], -rays[..., 0])
        n.append(normal / np.maximum(1e-6, np.linalg.norm(normal, axis=-1, keepdims=True)))
        origins.extend([camera.centre] * len(group))
        visible.append(~tr._truncated(boxes, group[0].shape)[:, ::2])
        if visible[-1].all(axis=1).sum() < 3:
            return
    n = yaw(np.vstack(n), motion.angle[i, None])
    origin = motion.pos[i] - motion.pos[anchor] + yaw(np.array(origins), motion.angle[i])
    offset = np.sum(n * origin[:, None], axis=2)
    a = np.concatenate([n[:, :, [0, 2]], n[:, :, [0, 2]] * dt[:, None, None]], axis=2)
    variance = (0.11 + 4 / np.array([o.box[2] - o.box[0] for o in obs]))[:, None] ** 2
    mask = np.vstack(visible)
    models = [(k, PRIOR[k]) for k in (0, 1, 2)]
    if np.mean([o.label != 2 for o in obs]) > 0.25:
        models.extend((k, PRIOR[k]) for k in (3, 5))
        models.extend((3, np.r_[PRIOR[3, :2], length]) for length in (14.5, 17.0, 19.5))
    for base in (np.pi, direction * np.pi / 2):
        initial = motion.angle[anchor] + base
        for kind, size in models:
            unit = outline(kind) * size
            heading = initial
            weights = mask / variance
            for _ in range(8):
                support = n @ yaw(unit, heading).T
                rhs = offset - np.column_stack([support[:, 0].min(axis=1), support[:, 1].max(axis=1)])
                weighted = a * weights[:, :, None]
                try:
                    state = np.linalg.solve(
                        np.einsum("ijk,ijl->kl", weighted, a), np.einsum("ijk,ij->k", weighted, rhs)
                    )
                except np.linalg.LinAlgError:
                    return
                error = a @ state - rhs
                theta = np.arctan2(*state[2:]) - initial
                delta = np.arctan2(np.sin(theta), np.cos(theta))
                heading = initial + np.clip(delta, -0.35, 0.35)
                weights = mask / (variance + error**2)
            if not 3 < np.linalg.norm(state[2:]) < 44 or abs(delta) > 0.83:
                continue
            centre = motion.pos[anchor] + flat(*state[:2])
            velocity = flat(*state[2:])
            rel = motion.relative(centre + dt[:, None] * velocity, i)
            rel[:, 1] = 0
            if np.min(rel[: len(front), 2]) < 5 or np.max(abs(rel[:, 0])) > 55:
                continue
            cloud = rel[:, None] + yaw(unit[None], heading - motion.angle[i, None])
            cost = 0.11 * abs(delta)
            for group, points in zip(groups, np.split(cloud, [len(front)]), strict=True):
                camera = rig[group[0].camera]
                shape = group[0].shape
                boxes = np.array([o.box for o in group])
                uv = camera.project(points, shape, extend=True)
                pred = np.column_stack([uv.min(axis=1), uv.max(axis=1)])
                clipped = tr._truncated(boxes, shape)
                height = boxes[:, 3] - boxes[:, 1]
                err = abs(tr._residual(pred, boxes, clipped)) / height[:, None]
                ratio = height / np.maximum(1, pred[:, 3] - pred[:, 1])
                scale = np.median(ratio[~clipped[:, ::2].any(axis=1)])
                cost += (
                    0.9 * np.quantile(err[:, ::2], 0.65)
                    + 0.275 * np.quantile(err[:, 1::2], 0.65)
                    + 0.30 * abs(np.log(scale))
                )
            if cost < 0.5:
                yield cost, kind, size, centre, velocity, heading


def _fit(seed, anchor, obs, matches, rec, motion, rig):
    _, kind, size, centre, velocity, heading = seed
    obs = sorted(obs, key=lambda o: o.index)
    steps, idx = np.unique([o.index for o in obs], return_inverse=True)
    frames = np.arange(min(steps[0], *(t.first for t in matches)), max(steps[-1] + 1, *(t.stop for t in matches)))
    if rec.cut[frames[1:]].any():
        return None
    points = centre + (rec.time[steps] - rec.time[anchor])[:, None] * velocity
    initial = np.column_stack((points[:, 0], points[:, 2], np.full(len(steps), heading)))
    local = motion.relative(points, steps)
    hits = [
        tr.Hit(o, local[k], kind, 0.0, tr._truncated(o.box[None], o.shape).any()) for o, k in zip(obs, idx, strict=True)
    ]
    poses, size = refine(hits, kind, rig, rec, motion, steps, idx, initial, size)
    smooth = CubicSpline(rec.time[steps], poses, bc_type="natural")(rec.time[frames])
    rel = motion.relative(flat(smooth[:, 0], smooth[:, 1]), frames)
    rel[:, 1] = 0.0
    angles = smooth[:, 2] - motion.angle[frames]
    return tr.Track(min(t.uid for t in matches), kind, size, int(frames[0]), rel, angles, np.ones(len(frames)), obs)


def _supported(result, rig, rec, motion):
    obs = result.observations
    if not np.isfinite(result.centres).all() or not tr._supported(result, rig, rec, motion):
        return False
    # The rear stream may contain restored road pixels. Its observations
    # participate in the pooled fit but cannot independently justify a join.
    for cam in {o.camera for o in obs} - {"back"}:
        group = [o for o in obs if o.camera == cam]
        err = tr._rear_errors(result, group, rig[cam], np.array([0]))
        if np.median(err) > 0.16 or np.quantile(err, 0.85) > 0.35:
            return False
    return True


def _clear(candidate, others):
    count = len(candidate.centres)
    ego = tr.Track(
        -1, 0, np.array([1.92, 1.5, 4.8]), candidate.first, np.zeros((count, 3)), np.zeros(count), np.ones(count), []
    )
    return not np.any(tr._penetration(candidate, ego) > 0) and not any(
        np.any(tr._penetration(candidate, other) > 0) for other in others
    )


def _continuation(a, b, rec, motion, rig):
    """Continue a well observed body over a camera-local tracker reset.

    Preserve the longer reconstruction exactly. Depth in the shorter view
    depends on the independently estimated dimensions. Reconcile this scale
    at the boundary, then verify the entire continuation against the masks.
    """
    if a.kind != b.kind or a.roof_only or b.roof_only or a.stop > b.first:
        return
    left, right = a.observations[-1], b.observations[0]
    if left.camera != right.camera or left.shape != right.shape or rec.cut[left.index + 1 : right.index + 1].any():
        return
    if rec.time[right.index] - rec.time[left.index] > 1.2 or tr._iou(left.box, right.box) < 0.75:
        return
    if tr._appearance(left.color, right.color) > 0.3 or np.cos(a.angles[-1] - b.angles[0]) < 0.99:
        return
    forward = len(a.observations) >= len(b.observations)
    main, tail = (a, b) if forward else (b, a)
    if {o.camera for o in tail.observations} != {left.camera} or len(main.observations) < 25:
        return
    k, step, j = (-1, -1, 0) if forward else (0, 1, -1)
    first, last = (a.stop - 1, b.first) if forward else (b.first, a.stop - 1)
    dt = rec.time[last] - rec.time[first]
    offset = step * min(6, len(main.centres) - 1)
    speed = (main.centres[k + offset] - main.centres[k]) / (rec.time[first + offset] - rec.time[first])
    expected = main.centres[k] + speed * dt
    if np.linalg.norm(expected - tail.centres[j]) > 4 or np.linalg.norm(expected) < 18:
        return
    scale = np.linalg.norm(expected) / np.linalg.norm(tail.centres[j])
    shift = expected - scale * tail.centres[j]
    if abs(scale - 1) > 0.12 or np.linalg.norm(shift) > 0.85:
        return
    continuation = replace(tail, size=main.size, centres=scale * tail.centres + shift)
    if not _supported(continuation, rig, rec, motion):
        return
    left, right = (main, continuation) if forward else (continuation, main)
    u = (rec.time[a.stop : b.first] - rec.time[a.stop - 1]) / abs(dt)
    bridge = left.centres[-1] + u[:, None] * (right.centres[0] - left.centres[-1])
    angle = np.unwrap(np.r_[left.angles[-1], right.angles[0]])
    rotation = angle[0] + u * (angle[1] - angle[0])
    return replace(
        main,
        first=a.first,
        centres=np.vstack((left.centres, bridge, right.centres)),
        angles=np.r_[left.angles, rotation, right.angles],
        opacity=np.ones(b.stop - a.first),
        observations=a.observations + b.observations,
    )


def _repeaters(side, known, matches, rec):
    """A long vehicle may span both side cameras before its trailer clears the pillar."""
    if any(any(o.camera.endswith("_repeater") for o in t.observations) for t in matches):
        return
    camera = side[0].camera.replace("pillar", "repeater")
    for t in known.values():
        if not side[0].index < t.first <= side[-1].index + rec.fps * 0.27:
            continue
        if t.stop - t.first > rec.fps * 3.5 or {o.camera for o in t.observations} != {camera}:
            continue
        color = tr._appearance(
            np.median([o.color for o in side], axis=0), np.median([o.color for o in t.observations], axis=0)
        )
        if color < 0.95:
            yield t


def reconcile(rec, motion, rig, observations, tracks):
    """Join only when one physical path explains each camera and clears other traffic."""
    known = {t.uid: t for t in tracks}
    for a in tracks:
        if not a.observations or known.get(a.uid) is not a:
            continue
        for b in tracks:
            if known.get(b.uid) is not b or not b.observations or not a.stop <= b.first < a.stop + rec.fps * 0.15:
                continue
            result = _continuation(a, b, rec, motion, rig)
            if result is not None and _clear(result, [t for uid, t in known.items() if uid not in (a.uid, b.uid)]):
                del known[a.uid], known[b.uid]
                known[result.uid] = result
                break
    tracks = list(known.values())
    claimed = set()
    candidates = []
    for direction, a, b, matches, color in _pairs(rec, observations, tracks):
        seeds = sorted(_seeds(a, b, direction, rig, rec, motion), key=lambda s: s[0])
        if seeds:
            candidates.append((seeds[0][0] + 0.12 * color, seeds, a, b, matches))
    for _, seeds, a, b, matches in sorted(candidates, key=lambda row: row[0]):
        if any(id(o) in claimed for o in a + b):
            continue
        obs = a + b + [o for t in matches for o in t.observations if o.camera not in ("front", b[0].camera)]
        tails = list(_repeaters(b, known, matches, rec))
        for tail, seed in product([*tails, None], seeds[:3]):
            if seed[0] > seeds[0][0] + 0.08:
                continue
            members = matches + ([tail] if tail else [])
            result = _fit(seed, a[-1].index, obs + (tail.observations if tail else []), members, rec, motion, rig)
            if result is None:
                continue
            ids = {t.uid for t in members}
            others = [
                t for uid, t in known.items() if uid not in ids and t.first < result.stop and t.stop > result.first
            ]
            if not _clear(result, others):
                # A partially clipped trailer has much more uncertainty along
                # its length than across the cab. Test a shorter rigid body,
                # keeping the path fixed and checking every silhouette again.
                if result.kind != 3 or result.size[2] < 12:
                    continue
                result = replace(result, size=result.size * [1.0, 1.0, 0.93])
                if not _clear(result, others):
                    continue
            if not _supported(result, rig, rec, motion):
                continue
            for uid in ids:
                del known[uid]
            known[result.uid] = result
            claimed.update(id(o) for o in result.observations)
            break
    used = {id(o) for t in known.values() for o in t.observations}
    for t in list(known.values()):
        if t.roof_only and t.observations:
            result = _emerging(t, observations, used, rec, motion, rig["front"])
            if result is not None and _clear(result, [other for uid, other in known.items() if uid != t.uid]):
                known[t.uid] = result
                used.update(id(o) for o in result.observations)
    return _tails(rec, motion, rig, observations, list(known.values()))


def _emerging(track, observations, used, rec, motion, lens):
    """Continue a queued vehicle as it clears the car that had hidden its lower body.

    Above the local road horizon, the mask's lower edge is a poor range
    measurement. Follow the measured cab width until the rear is exposed.
    """
    from .fit import _smooth_cab

    rows = (
        o
        for o in observations
        if o.camera == "front" and track.stop - 2 * rec.fps < o.index < track.stop + 35 * rec.fps
    )
    groups = tr._image_tracks(tr._unique(rows, angular=True), rec)
    linked = {id(o) for o in track.observations}
    tail = next((g for g in groups if any(o is track.observations[-1] for o in g)), None)
    if not tail or sum(id(o) in linked for o in tail) < 5:
        return
    # Image tracks reset at logged time gaps. Only cross when actual
    # adjacent detections still overlap and agree in colour.
    for group in groups:
        a, b = tail[-1], group[0]
        if (
            0 < b.index - a.index < 0.15 * rec.fps
            and tr._iou(a.box, b.box) > 0.70
            and tr._appearance(a.color, b.color) < 0.35
        ):
            tail += group
    group = []
    end = track.stop - 1
    for o in tail:
        if o.index < track.stop:
            continue
        if id(o) in used or rec.cut[end + 1 : o.index + 1].any() or rec.time[o.index] - rec.time[end] > 1.2:
            break
        if o.shape != track.observations[-1].shape or tr._truncated(o.box[None], o.shape).any():
            break
        group.append(o)
        end = o.index
    if len(group) < 12 or np.median([o.score for o in group]) < 0.56:
        return
    box = np.array([o.box for o in group])
    width = box[:, 2] - box[:, 0]
    aspect = (box[:, 3] - box[:, 1]) / width
    if np.mean((aspect > 0.60) & (aspect < 1.3)) < 0.65:
        return
    exposed = np.clip((aspect - 0.4) / 0.4, 0, 1)
    pixels = np.stack((box[:, ::2], np.repeat(box[:, 1:2], 2, axis=1)), axis=-1)
    rays = lens.rays(pixels, group[0].shape)
    slopes = rays[:, :, 0] / rays[:, :, 2]
    depth = track.size[0] * (0.92 + 0.08 * exposed) / (slopes[:, 1] - slopes[:, 0])
    x = depth * slopes.mean(axis=1) + lens.centre[0]
    z = depth + lens.centre[2] + (0.13 + 0.37 * exposed) * track.size[2]
    measured = np.vstack([track.centres[-1, [0, 2]], np.column_stack([x, z])])
    sigma = np.vstack([[0.03, 0.04], np.column_stack([0.08 + 0.002 * depth, 0.3 + 0.001 * depth**2])])
    steps = np.array([track.stop - 1] + [o.index for o in group])
    times = rec.time[steps]
    fitted = _smooth_cab(times, measured, sigma, np.zeros(len(steps), bool), np.zeros(2))
    frames = np.arange(steps[0], steps[-1] + 1)
    smooth = CubicSpline(times, fitted, bc_type="natural")(rec.time[frames])
    loc = flat(smooth[:, 0], smooth[:, 1])
    vel = np.gradient(motion.to_world(loc, frames), rec.time[frames], axis=0)
    angles = np.unwrap(np.arctan2(vel[:, 0], vel[:, 2]) - motion.angle[frames])
    speed = np.linalg.norm(vel, axis=1)
    if speed.min() < 3 or speed.max() > 46 or abs(angles).max() > 0.35 or np.cos(angles[0] - track.angles[-1]) < 0.99:
        return
    angles += (track.angles[-1] - angles[0]) * tr.fade(1 - (rec.time[frames] - times[0]) / 0.65)
    k = steps[1:] - frames[0]
    points = yaw((outline(track.kind) * track.size)[None], angles[k, None])
    projected = tr._project(lens, group[0].shape, points, loc[k])
    error = abs(projected - box) / width[:, None]
    if np.quantile(error[:, ::2], 0.90) > 0.26 or np.median(error[:, 1]) > 0.28:
        return
    return replace(
        track,
        centres=np.vstack((track.centres, loc[1:])),
        angles=np.r_[track.angles, angles[1:]],
        opacity=np.r_[track.opacity, np.ones(len(loc) - 1)],
        observations=track.observations + group,
    )


def _tails(rec, motion, rig, observations, tracks):
    """Check only the front tracks at risk of a range cutoff or a shared edge."""
    known = {t.uid: t for t in tracks}
    by_frame = {}
    for o in observations:
        if o.camera == "front" and o.label in tr.CAR_CLASSES and o.score >= 0.20:
            by_frame.setdefault(o.index, []).append(o)
    indices = np.array(sorted(by_frame))
    used = {id(o): t.uid for t in tracks for o in t.observations if o.camera == "front"}

    def following(start):
        for i in indices[np.searchsorted(indices, start) :]:
            yield i, by_frame[i]

    for t in tracks:
        if t.roof_only or len(t.observations) < 8 or t.observations[-1].camera != "front":
            continue

        if t.kind in (3, 4) and t.centres[-1, 2] > 55:
            result = _receding(t, following(t.stop), used, rig, rec, motion)
        elif (
            t.kind <= 2
            and rec.time[t.stop - 1] - rec.time[t.first] < 2.5
            and all(o.camera == "front" for o in t.observations)
        ):
            result = _shared_edge(t, by_frame, following(t.stop), used, known, rig["front"], rec, motion)
        else:
            continue
        if result is None or not _clear(
            result, [p for uid, p in known.items() if uid != t.uid and p.first < result.stop and p.stop > result.first]
        ):
            continue
        known[t.uid] = result
        used.update((id(o), t.uid) for o in result.observations[len(t.observations) :])
    return list(known.values())


def _receding(track, following, used, rig, rec, motion):
    """Continue a departing box body using its own measured end-panel scale.

    Far from the cameras, the bottom of a small mask gives little information
    about range. Calibrate both angular spans on the end of the accepted track
    and follow their change only while there is a continuous series of masks.
    """
    from .fit import _smooth_cab

    group = track.observations[-12:]
    prefix = len(group)
    shape = group[-1].shape
    if any(o.camera != "front" or o.shape != shape for o in group) or track.stop - 1 != group[-1].index:
        return
    anchor = np.array([o.index for o in group]) - track.first
    centres = track.centres[anchor]
    if centres[-1, 2] - centres[0, 2] < 0.6 or np.min(np.cos(track.angles[anchor])) < 0.97:
        return
    if tr._truncated(np.array([o.box for o in group]), shape).any():
        return
    for i, rows in following:
        prev, last = group[-3], group[-1]
        dt = rec.time[i] - rec.time[last.index]
        if dt > 0.36 or rec.cut[last.index + 1 : i + 1].any():
            break
        delta = (last.box - prev.box) * min(1.7, dt / (rec.time[last.index] - rec.time[prev.index]))
        proposals = [(tr._image_cost(last, o, dt, delta), o) for o in rows if o.shape == shape and o.score >= 0.40]
        if not proposals:
            continue
        cost, o = min(proposals, key=lambda pair: pair[0])
        if cost > 0.75:
            continue
        if id(o) in used or tr._truncated(o.box[None], shape).any() or o.box[2] - o.box[0] < 0.013 * shape[0]:
            break
        group.append(o)
    tail = group[prefix:]
    if len(tail) < 8 or np.mean([o.label != 2 for o in tail]) < 0.7 or np.median([o.score for o in tail]) < 0.65:
        return

    lens = rig["front"]
    box = np.array([o.box for o in group])
    mid = (box[:, :2] + box[:, 2:]) * 0.5
    horizontal = lens.rays(np.stack([box[:, ::2], np.repeat(mid[:, 1:2], 2, axis=1)], axis=-1), shape)
    vertical = lens.rays(np.stack([np.repeat(mid[:, :1], 2, axis=1), box[:, 1::2]], axis=-1), shape)
    slopes = horizontal[:, :, 0] / horizontal[:, :, 2]
    spans = np.column_stack([np.ptp(slopes, axis=1), np.ptp(vertical[:, :, 1] / vertical[:, :, 2], axis=1)])
    offset = lens.centre[2] + track.size[2] * 0.5
    scale = np.median(spans[:prefix] * (centres[:, 2:] - offset), axis=0)
    ranges = scale / spans
    if np.quantile(abs(ranges[:, 0] / ranges[:, 1] - 1), 0.9) > 0.20:
        return
    depth = ranges.mean(axis=1)
    x = lens.centre[0] + depth * slopes.mean(axis=1)
    x += np.median(centres[:, 0] - x[:prefix])
    measured = np.column_stack([x, depth + offset])
    sigma = np.column_stack([0.04 + 0.0015 * depth, 0.1 + 0.00065 * depth**2])
    measured[:prefix] = centres[:, [0, 2]]
    sigma[:prefix] = [0.01, 0.035]
    times = rec.time[[o.index for o in group]]
    fitted = _smooth_cab(times, measured, sigma, np.zeros(len(group), bool), np.zeros(2))
    frames = np.arange(track.stop - 1, tail[-1].index + 1)
    smooth = CubicSpline(times, fitted, bc_type="natural")(rec.time[frames])
    loc = flat(smooth[:, 0], smooth[:, 1])
    velocity = np.gradient(motion.to_world(loc, frames), rec.time[frames], axis=0)
    angle = np.unwrap(np.arctan2(velocity[:, 0], velocity[:, 2]) - motion.angle[frames])
    if np.max(abs(angle)) > 0.32 or np.linalg.norm(loc[0] - centres[-1]) > 0.2 or np.min(loc[:, 2]) < 45:
        return
    extension = replace(
        track, first=int(frames[0]), centres=loc, angles=angle, opacity=np.ones(len(loc)), observations=tail
    )
    if not _supported(extension, rig, rec, motion):
        return
    return replace(
        track,
        centres=np.vstack((track.centres, loc[1:])),
        angles=np.r_[track.angles, angle[1:]],
        opacity=np.r_[track.opacity, np.ones(len(loc) - 1)],
        observations=track.observations + tail,
    )


def _shared_edge(track, by_frame, following, used, known, lens, rec, motion):
    """Treat the disappearing side of a car as a bound, not a measured flank."""
    from scipy.optimize import least_squares

    group = track.observations
    box = np.array([o.box for o in group])
    width, height = (box[:, 2:] - box[:, :2]).T
    if (
        width[-1] > 0.65 * np.quantile(width, 0.8)
        or height[-1] < 0.76 * np.median(height)
        or track.centres[-1, 2] < 1.22 * track.centres[0, 2]
    ):
        return
    shape = group[-1].shape
    if any(o.shape != shape for o in group) or tr._truncated(box[-1:], shape).any():
        return
    tolerance = 0.004 * shape[0]

    def touching(o, other, side):
        return (
            abs(o.box[side] - other.box[2 - side]) < tolerance and other.box[1] < o.box[1] and other.box[3] > o.box[3]
        )

    # The same independently fitted foreground body must occlude the car
    # throughout the loss of width. Require intact views before contact.
    last = group[-1]
    matches = [
        (used[id(o)], side)
        for o in by_frame.get(last.index, [])
        for side in (0, 2)
        if id(o) in used and touching(last, o, side)
    ]
    if len(matches) != 1:
        return
    blocker, side = matches[0]
    sections = {o.index: o for o in known[blocker].observations if o.camera == "front"}
    contact = np.array([o.index in sections and touching(o, sections[o.index], side) for o in group])
    clipped = tr._truncated(box, shape)
    clipped[:, side] |= contact
    if contact[-5:].sum() < 4 or (~clipped.any(axis=1)).sum() < 2:
        return
    steps = np.array([o.index for o in group])
    start = steps[0]
    heading = motion.angle[start]
    alpha = np.median(np.unwrap(track.angles[steps - track.first] + motion.angle[steps] - heading))
    body = outline(track.kind) * track.size

    def pose(p, i):
        x, z, speed, theta = p
        d = speed * (rec.time[i] - rec.time[start])
        world = motion.pos[start] + yaw(flat(x + d * np.sin(theta), z + d * np.cos(theta)), heading)
        loc = motion.relative(world, i)
        loc[:, 1] = 0
        return loc, heading + theta - motion.angle[i]

    def project(p, i):
        loc, angles = pose(p, i)
        return tr._project(lens, shape, yaw(body[None], angles[:, None]), loc)

    def errors(p):
        diff = tr._residual(project(p, steps), box, clipped)
        # Height is more reliable than absolute vertical position on a grade.
        return np.r_[
            (diff[:, ::2] / 2).ravel(),
            (diff[:, 3] - diff[:, 1]) / 2,
            (diff[:, 3] + diff[:, 1]) * 0.05,
            (p[-1] - alpha) / 0.2,
        ]

    x, z = track.centres[start - track.first, [0, 2]]
    if not 10 < z < 120 or abs(x) >= 55:
        return
    solution = least_squares(
        errors,
        [x, z, 12.0, alpha],
        bounds=([-55, 10, 0.5, alpha - 0.6], [55, 120, 45, alpha + 0.6]),
        loss="soft_l1",
        max_nfev=30,
    )
    p = solution.x
    diff = abs(tr._residual(project(p, steps), box, clipped)) / height[:, None]
    if not solution.success or np.quantile(diff[:, ::2], 0.9) > 0.10 or np.quantile(diff[:, 1::2], 0.9) > 0.24:
        return
    lead = known[blocker]
    loc, _ = pose(p, steps[contact])
    if np.any(loc[:, 2] - lead.centres[steps[contact] - lead.first, 2] < 0.5 * (track.size[2] + lead.size[2])):
        return

    # A thin sliver below the normal detection threshold can confirm the
    # final exposure, but only when both the free and shared edges agree.
    tail = []
    end = track.stop - 1
    for i, rows in following:
        if (
            i not in sections
            or rec.time[i] - rec.time[end] > 0.16
            or rec.time[i] - rec.time[last.index] > 0.45
            or rec.cut[end + 1 : i + 1].any()
        ):
            break
        pred = project(p, np.array([i]))[0]
        candidates = [
            o
            for o in rows
            if id(o) not in used
            and o.shape == shape
            and touching(o, sections[i], side)
            and abs(o.box[2 - side] - pred[2 - side]) < 0.11 * height[-1]
            and np.max(abs(o.box[1::2] - pred[1::2])) < 0.28 * height[-1]
        ]
        if len(candidates) != 1:
            break
        tail.append(candidates[0])
        end = i
    frames = np.arange(track.first, end + 1)
    loc, angles = pose(p, frames)
    return replace(track, centres=loc, angles=angles, opacity=np.ones(len(loc)), observations=group + tail)
