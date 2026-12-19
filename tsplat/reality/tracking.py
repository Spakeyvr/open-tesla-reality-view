"""Cross-camera metric vehicle tracks. A track owns one shape for its complete lifetime."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment

from .detect import CAR_CLASSES, Observation
from .geometry import flat, lenses, yaw
from .shape import PRIOR, envelope


@dataclass
class Track:
    uid: int
    kind: int  # index into shape.PRIOR
    size: np.ndarray  # width, height, length in metres
    first: int  # index on the front presentation clock
    centres: np.ndarray  # [N,3] vehicle ground footprint centres, LOCAL to the ego at each exposure
    angles: np.ndarray  # [N] radians, relative to ego heading, 0 = parallel, positive right
    opacity: np.ndarray  # [N] includes range and track confidence fades
    observations: list[Observation]
    roof_only: bool = False

    @property
    def stop(self):
        return self.first + len(self.centres)

    def pose(self, index):
        k = index - self.first
        if not 0 <= k < len(self.centres):
            return None
        return self.centres[k], float(self.angles[k]), float(self.opacity[k])


@dataclass
class Hit:
    obs: Observation
    pos: np.ndarray
    kind: int
    error: float
    clipped: bool

    @property
    def i(self):
        return self.obs.index


def _iou(a, b):
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, dx) * max(0, dy)
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _broad_pillar(o):
    """Keep good side views of a large passing vehicle even if its roof is clipped.

    Dropping the entire middle of a pass breaks the overlap between the
    repeater and pillar tracks. Still reject full-screen masks and slivers.
    """
    x, y, r, b = o.box
    w, h = o.shape
    return (
        o.camera in ("left_pillar", "right_pillar")
        and o.label in (5, 7)
        and o.score >= 0.65
        and r - x >= 0.25 * w
        and min(x, w - r) < 0.02 * w
        and b - y < 0.995 * h
    )


def _unique(objects, distant=False, *, angular=False):
    min_height, min_width = (0.025, 0.012) if distant else (0.041, 0.016)
    if angular:
        min_height, min_width = 0.013, 0.008
    for _, rows in groupby(sorted(objects, key=lambda o: (o.camera, o.index, -o.score)), lambda o: (o.camera, o.index)):
        boxes = []
        for o in rows:
            x, y, r, b = o.box
            if (
                o.label not in CAR_CLASSES
                or o.score < 0.35
                or b - y < min_height * o.shape[1]
                or r - x < min_width * o.shape[0]
                or (r - x < 0.077 * o.shape[0] and b - y > 0.59 * o.shape[1])
                or (b - y > 0.94 * o.shape[1] and not _broad_pillar(o))
            ):
                continue
            if any(_iou(o.box, t) > 0.75 for t in boxes):
                continue
            boxes.append(o.box)
            yield o


def _project(lens, shape, points, centre):
    """Fisheye silhouette bounds. Retain the hidden part of the predicted body outside the sensor."""
    uv = lens.project(points + centre[:, None, :], shape, extend=True)
    return np.column_stack([np.min(uv, axis=1), np.max(uv, axis=1)])


def _truncated(target, shape):
    w, h = shape
    return np.column_stack(
        [target[:, 0] < w * 0.009, target[:, 1] < h * 0.008, target[:, 2] > w * 0.991, target[:, 3] > h * 0.992]
    )


def _residual(predicted, target, edge):
    diff = predicted - target
    clipped = (diff * np.array([-1, -1, 1, 1]) > 0) & edge
    return np.where(clipped, 0.0, diff)


def _start(objects, lens):
    shape = objects[0].shape
    box = np.array([o.box for o in objects])
    edge = _truncated(box, shape)
    x, y, r, b = box.T
    centre = (x + r) / 2
    bottom = lens.rays(np.column_stack([centre, b]), shape)
    top = lens.rays(np.column_stack([centre, y]), shape)
    a = bottom[:, 1] / np.maximum(0.05, np.hypot(bottom[:, 0], bottom[:, 2]))
    t = top[:, 1] / np.maximum(0.05, np.hypot(top[:, 0], top[:, 2]))
    h0 = lens.centre[1] * (1.0 + t / np.maximum(-a, 0.005))
    h0 = np.where(a < -0.015, h0, 1.66)
    label = np.array([o.label for o in objects])
    truck = label != 2
    kind = np.where(h0 > 1.57, 1, 0)
    kind = np.where(truck & (h0 > 1.5), 2, kind)
    kind = np.where((h0 > 2.24) & (truck | (b - y > r - x)), 5, kind)
    kind = np.where((h0 > 2.87) & truck, np.where(label == 5, 4, 3), kind)
    # A distant detection on a hill has an ill-conditioned ground intersection.
    # Bound it by the vehicle's angular height, not just the image row of its tyres.
    size = PRIOR[kind]
    dist = size[:, 1] / np.maximum(0.018, t - a)
    ground = lens.centre[1] / np.maximum(-a, 0.005)
    depth = dist + 0.65 * (np.clip(ground, 0.62 * dist, 1.48 * dist) - dist)
    u = bottom.copy()
    u[:, 1] = 0
    u /= np.maximum(0.001, np.linalg.norm(u, axis=1, keepdims=True))
    start = lens.centre + u * (depth[:, None] + 0.5 * (size[:, 0:1] * abs(u[:, :1]) + size[:, 2:] * abs(u[:, 2:])))
    start[:, 1] = 0
    p = start.copy()
    points = envelope(kind) * size[:, None, :]
    scale = np.maximum(12.0, b - y)
    for _ in range(7):
        y0 = _project(lens, shape, points, p)
        error = _residual(y0, box, edge)
        dx = (_project(lens, shape, points, p + [0.025, 0, 0]) - y0) / 0.025
        dz = (_project(lens, shape, points, p + [0, 0, 0.025]) - y0) / 0.025
        j = np.stack([dx, dz], axis=-1)
        weight = np.where(edge & (error == 0), 0.0, 1.0) / (1 + abs(error) / scale[:, None] * 3.0)
        # Vertical truncation can hide the wheels, in particular on the nearest passing cars.
        weight[:, [1, 3]] *= 0.75
        jw = j.transpose(0, 2, 1) * weight[:, None, :]
        regular = (scale / (np.maximum(2.0, depth) * 1.6)) ** 2
        a = jw @ j + np.eye(2)[None, :, :] * regular[:, None, None]
        c = (jw @ error[..., None])[..., 0] + regular[:, None] * (p - start)[:, [0, 2]]
        change = np.linalg.solve(a, c[..., None])[..., 0]
        p[:, [0, 2]] -= np.clip(change, -3.0, 3.0)
    rms = np.sqrt(np.mean((_residual(_project(lens, shape, points, p), box, edge) / scale[:, None]) ** 2, axis=1))
    return [
        Hit(o, xyz, int(k), float(e), bool(c))
        for o, xyz, k, e, c in zip(objects, p, kind, rms, edge.any(axis=1), strict=True)
        if np.isfinite(e) and abs(xyz[0]) < 35 and -48 < xyz[2] < 80 and (abs(xyz[0]) > 1.7 or abs(xyz[2]) > 3.1)
    ]


def localize(observations, rig, distant=False):
    hits = []
    for (camera, _), rows in groupby(_unique(observations, distant), lambda o: (o.camera, o.shape)):
        all_rows = list(rows)
        for k in range(0, len(all_rows), 768):
            hits.extend(_start(all_rows[k : k + 768], rig[camera]))
    return hits


def _appearance(a, b):
    delta = a - b
    luminance = delta.mean(axis=-1)
    chroma = np.abs(delta - luminance[..., None]).mean(axis=(-2, -1))
    return np.abs(luminance).mean(axis=-1) / 65 + chroma / 17


def _image_cost(last, now, dt, previous):
    a = last.box
    w, h = a[2] - a[0], a[3] - a[1]
    predict = a if previous is None else a + previous
    b = now.box
    x, y = b[2] - b[0], b[3] - b[1]
    sx = max(w, x) + 0.046 * last.shape[0]
    sy = max(h, y) + 0.036 * last.shape[1]
    err = abs(predict - b)
    shift = (err[0] + err[2]) * 0.5 / sx + (err[1] + err[3]) * 0.5 / sy
    scale = abs(x - w) / sx + abs(y - h) / sy
    if shift > 1.15 + dt * 1.6 or scale > 1.2:
        return 9.0
    appearance = _appearance(last.color, now.color)
    overlap = _iou(predict, b)
    return shift + 0.4 * scale + 0.32 * appearance + 0.32 * (1 - overlap) + dt * 0.57


def _image_tracks(observations, rec):
    """Camera-local identity survives edge clipping and brief detector outages."""
    out = []
    for _, bycam in groupby(observations, lambda h: h.camera):
        active = []
        for i, items in groupby(bycam, lambda h: h.index):
            new = list(items)
            active = [
                t
                for t in active
                if rec.time[i] - rec.time[t[-1].index] < 0.62 and not np.any(rec.cut[t[-1].index + 1 : i + 1])
            ]
            matched = set()
            costs = np.full((len(active), len(new)), 9.0)
            for k, track in enumerate(active):
                last = track[-1]
                dt = rec.time[i] - rec.time[last.index]
                diff = None
                if len(track) >= 2:
                    prev = track[-min(3, len(track))]
                    diff = (last.box - prev.box) * min(1.7, dt / (rec.time[last.index] - rec.time[prev.index]))
                for col, o in enumerate(new):
                    costs[k, col] = _image_cost(last, o, dt, diff)
            for k, col in zip(*linear_sum_assignment(np.minimum(costs, 1.35)), strict=True):
                if costs[k, col] < 1.35:
                    active[k].append(new[col])
                    matched.add(col)
            for col, o in enumerate(new):
                if col not in matched:
                    out.append([o])
                    active.append(out[-1])
    return [t for t in out if len(t) >= 2]


def image_tracks(hits, rec):
    by_observation = {id(h.obs): h for h in hits}
    groups = _image_tracks((h.obs for h in hits), rec)
    return [[by_observation[id(o)] for o in group] for group in groups]


def _near(track):
    return any(abs(h.pos[0]) < 11.5 and -27.0 < h.pos[2] < 44.0 for h in track)


def _track_data(track):
    idx = np.array([h.i for h in track])
    pos = np.array([h.pos for h in track])
    color = np.array([h.obs.color for h in track])
    return idx, pos, color


def _constant(tr, end, rec, motion):
    """Short robust tangent at a track end in world coordinates."""
    ii, p, _ = _track_data(tr[-16:] if end else tr[:16])
    centre = ii[-1] if end else ii[0]
    t = rec.time[ii] - rec.time[centre]
    xy = motion.to_world(p, ii)
    ids = np.triu_indices(len(ii), k=1)
    dt = t[ids[1]] - t[ids[0]]
    keep = dt > 0.16
    if not keep.any():
        return None
    v = np.median((xy[ids[1]] - xy[ids[0]])[keep] / dt[keep, None], axis=0)
    return np.median(xy - t[:, None] * v, axis=0), v


def link(tracks, rec, motion, distant=False):
    """Associate by simultaneous metric agreement first, then bridge short blind zones."""
    tracks = sorted((t for t in tracks if distant or _near(t)), key=lambda t: t[0].i)
    data = [_track_data(t) for t in tracks]
    candidates = []
    for a, (ia, p, ca) in enumerate(data):
        for b in range(a + 1, len(data)):
            ib, q, cb = data[b]
            if ib[0] > ia[-1]:
                break
            if tracks[a][0].obs.camera == tracks[b][0].obs.camera:
                continue
            # Different start indices in unsynchronised cameras are allowed.
            j = np.searchsorted(ia, ib).clip(0, len(ia) - 1)
            prev = np.maximum(j - 1, 0)
            j = np.where(abs(ia[j] - ib) > abs(ia[prev] - ib), prev, j)
            keep = abs(rec.time[ia[j]] - rec.time[ib]) < 0.054
            if keep.sum() < 2:
                continue
            d = abs(p[j] - q)[keep]
            lateral, _, z = np.median(d, axis=0)
            col = np.median(_appearance(ca[j[keep]], cb[keep]))
            # Different cameras can see opposite ends of one long body. If the
            # silhouettes are truncated, scale uncertainty by the vehicle length.
            rows = np.flatnonzero(keep)
            wide = all(
                np.mean(
                    [
                        h.obs.label in (5, 7) and h.clipped and h.obs.box[3] - h.obs.box[1] > 0.32 * h.obs.shape[1]
                        for h in hs
                    ]
                )
                > 0.60
                for hs in ([tracks[a][u] for u in j[rows]], [tracks[b][u] for u in rows])
            )
            if wide and z < 8.5 and lateral < 4.2 and col < 1.6:
                # Require the exposed sides to agree. Do not join adjacent lanes.
                if np.median(p[j[rows], 0] * q[rows, 0]) > 2.0:
                    candidates.append((0.19 * lateral + 0.092 * z + 0.32 * col + 0.4 / keep.sum(), a, b))
                    continue
            if lateral > 2.12 or z > 3.9 or col > 1.45:
                continue
            cost = lateral / 1.6 + z / 3.6 + col * 0.57 + 0.4 / keep.sum()
            if cost < 1.95:
                candidates.append((cost, a, b))
    # Merging is forbidden when two different objects are visible in the SAME camera.
    owner = list(range(len(tracks)))
    members = [{a} for a in owner]
    for _, a, b in sorted(candidates):
        a, b = owner[a], owner[b]
        if a == b:
            continue
        if any(
            tracks[i][0].obs.camera == tracks[j][0].obs.camera
            and tracks[i][0].i <= tracks[j][-1].i
            and tracks[j][0].i <= tracks[i][-1].i
            for i in members[a]
            for j in members[b]
        ):
            continue
        for old in members[b]:
            owner[old] = a
        members[a].update(members[b])
        members[b].clear()
    merged = [sorted([h for i in sorted(ids) for h in tracks[i]], key=lambda h: h.i) for ids in members if ids]
    merged.sort(key=lambda t: t[0].i)
    ends = [_constant(t, True, rec, motion) for t in merged]
    starts = [_constant(t, False, rec, motion) for t in merged]
    colors = [np.median([h.obs.color for h in t], axis=0) for t in merged]
    proposals = []
    for a, t in enumerate(merged):
        if ends[a] is None:
            continue
        i = t[-1].i
        pa, va = ends[a]
        for b in range(a + 1, len(merged)):
            j = merged[b][0].i
            dt = rec.time[j] - rec.time[i]
            if dt > 1.45:
                break
            if dt < 0 or starts[b] is None or rec.cut[i + 1 : j + 1].any():
                continue
            pb, vb = starts[b]
            diff = yaw(pb - pa - dt * (va + vb) * 0.5, -motion.angle[i])
            appearance = float(_appearance(colors[a], colors[b]))
            mismatch = np.linalg.norm(va - vb)
            if appearance > 1.28 or mismatch > 16.0 or abs(diff[0]) > 1.85 + dt * 0.45 or abs(diff[2]) > 3.7 + dt * 2:
                continue
            cost = abs(diff[0]) * 0.65 + abs(diff[2]) / 4 + appearance * 0.6 + dt * 0.3 + mismatch * 0.044
            # A handoff can share exactly one exposure. It cannot satisfy
            # the multi-frame overlap test above, so require two compatible
            # world tangents and disjoint sensors at the shared instant.
            if dt == 0:
                cameras = {h.obs.camera for h in t if h.i == i}
                if cost > 1.0 or any(h.obs.camera in cameras for h in merged[b] if h.i == i):
                    continue
            if cost < 2.1:
                proposals.append((cost, a, b))
    targets, used = {}, set()
    for _, a, b in sorted(proposals):
        if a not in targets and b not in used:
            targets[a] = b
            used.add(b)
    result = []
    for k, t in enumerate(merged):
        if k not in used:
            linked = list(t)
            while k in targets:
                k = targets[k]
                linked.extend(merged[k])
            result.append(linked)
    return result


def _long_trucks(groups):
    """Reconnect opposite ends of long vehicles before testing for standstill.

    When a tractor and trailer do not fit the pickup prior, the pillar and
    repeater can measure different parts. Their apparent motion at that scale
    may cancel ego motion, making a moving vehicle look parked. Require repeated
    broadside silhouettes and simultaneous independent colour agreement.
    """
    profiles = []
    for group in groups:
        ratios = []
        if np.mean([h.obs.label == 7 for h in group]) >= 0.75:
            for h in group:
                x, y, a, b = h.obs.box
                if not h.clipped and b - y > 0.075 * h.obs.shape[1]:
                    ratios.append((a - x) / (b - y))
        profiles.append(sorted(ratios)[-3] if len(ratios) >= 3 else 0.0)
    merged = {}
    consumed = set()
    for i, aspect in enumerate(profiles):
        if i in consumed or aspect < 3.2:
            continue
        combined = groups[i]
        cameras = {h.obs.camera for h in combined}
        # A newly matched view can bridge the front and back of a long vehicle.
        while True:
            ia, p, colors = _track_data(combined)
            candidates = []
            for j, other in enumerate(groups):
                if j == i or j in consumed or j in merged or other[-1].i < ia[0] or other[0].i > ia[-1]:
                    continue
                if any(h.obs.camera in cameras for h in other) or np.mean([h.obs.label == 7 for h in other]) < 0.75:
                    continue
                ib, q, color = _track_data(other)
                _, a, b = np.intersect1d(ia, ib, return_indices=True)
                if len(a) < 4 or np.median(p[a, 0] * q[b, 0]) < 4:
                    continue
                lateral, _, depth = np.median(abs(p[a] - q[b]), axis=0)
                appearance = np.median(_appearance(colors[a], color[b]))
                # A large offset in one coordinate is plausible for opposite
                # ends of a trailer. Do not tolerate it in both coordinates.
                mismatch = (lateral / 5.8) ** 2 + (depth / 12) ** 2
                if mismatch < 1 and appearance < 0.85 and (depth < 6 or appearance < 0.4):
                    candidates.append((mismatch + appearance, j))
            if not candidates:
                break
            _, j = min(candidates)
            consumed.add(j)
            combined = sorted(combined + groups[j], key=lambda h: h.i)
            cameras.update(h.obs.camera for h in groups[j])
            merged[i] = combined, aspect
    for i, group in enumerate(groups):
        if i not in consumed:
            yield i, *merged.get(i, (group, 0.0))


def classify(track):
    # Fixed dimensions and body type are voted ONCE over the entire passage.
    weights = np.array(
        [
            h.obs.score / (0.06 + h.error) * (0.22 if h.clipped else 1.0) * (1.0 if h.obs.camera == "front" else 0.62)
            for h in track
        ]
    )
    votes = np.bincount([h.kind for h in track], weights=weights, minlength=len(PRIOR))
    if votes[3] > 0.19 * votes.sum() and sum(h.kind == 3 and not h.clipped for h in track) >= 6:
        return 3
    return int(np.argmax(votes))


def _initial(track, rec, motion, scale=1.0):
    """Smooth trajectory and direction seed. Fits below refine both from image evidence."""
    indices, p, _ = _track_data(track)
    steps, k = np.unique(indices, return_inverse=True)
    wt = np.array([h.obs.score / (0.05 + h.error) * (0.36 if h.clipped else 1.0) for h in track])
    pos = np.zeros((len(steps), 3))
    np.add.at(pos, k, p * scale * wt[:, None])
    pos /= np.bincount(k, weights=wt)[:, None]
    relative = gaussian_filter1d(median_filter(pos, size=(3, 1), mode="nearest"), 1.1, axis=0, mode="nearest")
    world = motion.to_world(relative, steps)
    tm = rec.time[steps]
    # Heading follows motion, but keep a parked vehicle at a coherent orientation.
    v = gaussian_filter1d(np.gradient(world, tm, axis=0), min(5.0, len(steps) / 3), axis=0)
    v_local = yaw(v, -motion.angle[steps])
    forward = np.median(v_local[:, 2])
    base = motion.angle[steps] + (np.pi if forward < -3 else 0)
    raw = np.arctan2(v[:, 0], v[:, 2])
    residual = (raw - base + np.pi) % (2 * np.pi) - np.pi
    confidence = np.clip((np.linalg.norm(v, axis=1) - 1.9) / 6.0, 0.0, 1.0)
    angle = base + gaussian_filter1d(confidence * np.clip(residual, -1.25, 1.25), 3)
    return steps, k, np.column_stack([world[:, 0], world[:, 2], angle])


def fade(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3.0 - 2 * v)


def _wheel_residuals(obs, lens, centre, angle, size):
    """Infer lateral error in metres from the visible tires' contact with the road."""
    side = np.sign(yaw(lens.centre - centre, -angle)[0])
    tires = flat(side * size[0] * 0.44, np.array([-0.31, 0.31]) * size[2])
    expected = centre + yaw(tires, angle)
    uv = lens.project(expected, obs.shape, extend=True)
    (x, y), _ = obs.xy()
    mask = obs.mask()
    reach = round(0.015 * obs.shape[0])
    for axle, ((u, _), point) in enumerate(zip(uv, expected, strict=True)):
        i = int(u) - x
        if not 0 <= i < mask.shape[1]:
            continue
        rows = np.nonzero(mask[:, max(0, i - reach) : i + reach + 1])[0]
        if len(rows) < 20:
            continue
        v = y + np.percentile(rows, 99.5)
        if v > obs.shape[1] * 0.985:
            continue
        measured = lens.ground(np.array([u, v]), obs.shape)
        yield axle, measured[0] - point[0]


def _waiting_offset(track, stations, rig, motion, rec):
    """Match the same axle across cameras when both vehicles are at rest."""
    first = track.first
    frames = np.arange(first, track.stop)
    times = rec.time[frames]
    delta = np.diff(times)
    world = motion.to_world(track.centres, frames)
    stopped = (np.linalg.norm(np.diff(world, axis=0), axis=1) < 0.3 * delta) & (
        np.linalg.norm(np.diff(motion.pos[frames], axis=0), axis=1) < 0.3 * delta
    )
    if not np.any(stopped):
        return False
    corrected = False
    for block in np.split(np.arange(len(times)), np.flatnonzero(~stopped) + 1):
        a, b = block[0], block[-1]
        if times[b] - times[a] < 1.5:
            continue
        estimates = {0: [], 1: []}
        for camera, observations in stations.items():
            rows = [o for o in observations if a <= o.index - first <= b]
            values = [[], []]
            for o in rows[:: max(1, len(rows) // 16)]:
                centre, angle, _ = track.pose(o.index)
                for axle, dx in _wheel_residuals(o, rig[camera], centre, angle, track.size):
                    values[axle].append(dx)
            for axle, offsets in enumerate(values):
                if len(offsets) >= 5 and np.ptp(np.quantile(offsets, [0.20, 0.80])) < 0.14:
                    estimates[axle].append(np.median(offsets))
        offsets = [dx for axle in estimates.values() if len(axle) >= 2 for dx in axle]
        if not offsets or np.ptp(offsets) > 0.21 or not 0.15 < abs(np.mean(offsets)) < 0.85:
            continue
        outside = np.maximum(times[a] - times, times - times[b])
        weight = fade(1 - outside / 2.0) * fade((8 - abs(track.centres[:, 2])) / 4)
        track.centres[:, 0] += np.mean(offsets) * weight
        corrected = True
    return corrected


def _lateral(track, rig, motion, rec):
    """Correct side-pass scale bias only when two independent road views agree.

    The cropped roofline and a distant rear view can jointly bias a close
    pass. A tire's lower tangent anchors it to the measured ground plane.
    No assumptions about markings, lane widths or driving side are needed.
    """
    stations = {}
    for obs in track.observations:
        if obs.camera in ("front", "back"):
            continue
        centre, angle, _ = track.pose(obs.index)
        if 2.2 < abs(centre[0]) < 8.5 and abs(centre[2]) < 8 and abs(np.sin(angle)) < 0.20:
            stations.setdefault(obs.camera, []).append(obs)
    if len(stations) < 2 or _waiting_offset(track, stations, rig, motion, rec):
        return
    estimates = []
    anchors = []
    for camera, obs in stations.items():
        if len(obs) < 5:
            continue
        residuals = []
        for o in obs[:: max(1, len(obs) // 48)]:
            centre, angle, _ = track.pose(o.index)
            for _, dx in _wheel_residuals(o, rig[camera], centre, angle, track.size):
                if abs(dx) < 1.0:
                    residuals.append(dx)
        if len(residuals) < 6:
            continue
        offset = np.median(residuals)
        if np.median(abs(np.asarray(residuals) - offset)) > 0.16:
            continue
        estimates.append(offset)
        anchors.extend(o.index for o in obs)
    if len(estimates) < 2 or np.ptp(estimates) > 0.21 or min(abs(np.array(estimates))) < 0.15:
        return
    first, last = min(anchors), max(anchors)
    duration = rec.time[last] - rec.time[first]
    if duration < 0.35:
        return
    frames = np.array([first, last])
    displacement = np.diff(motion.to_world(track.centres[frames - track.first], frames), axis=0)[0]
    if np.linalg.norm(displacement) < duration * 3:
        return
    times = rec.time[track.first : track.stop]
    outside = np.maximum(rec.time[first] - times, times - rec.time[last])
    weight = fade(1 - outside / 2.0) * fade((18 - abs(track.centres[:, 2])) / 10)
    track.centres[:, 0] += np.mean(estimates) * weight


def _track(uid, group, rig, rec, motion, span, long_aspect=0.0, distant=False):
    from .fit import refine

    if len(group) < 6 or max(h.obs.score for h in group) < 0.60:
        return None
    if not distant and not any(abs(h.pos[0]) < 10.0 and -6.0 < h.pos[2] < 35 for h in group):
        return None
    kind = classify(group)
    mean = PRIOR[kind]
    scale = 1.0
    if long_aspect:
        kind = 3
        mean = PRIOR[kind].copy()
        mean[2] = mean[1] * min(5.5, long_aspect)
        scale = mean[1] / np.median([PRIOR[h.kind, 1] for h in group])
    steps, k, seed = _initial(group, rec, motion, scale)
    if len(steps) < 5 or np.median([h.error for h in group]) > 0.28:
        return None
    poses, size = refine(group, kind, rig, rec, motion, steps, k, seed, mean)
    frames = np.arange(steps[0], steps[-1] + 1)
    times = rec.time[frames]
    smooth = CubicSpline(rec.time[steps], poses, bc_type="natural")(times)
    # A true presentation frame is rendered for every exposure, including blind spots.
    centres = motion.relative(flat(smooth[:, 0], smooth[:, 1]), frames)
    centres[:, 1] = 0.0
    angles = smooth[:, 2] - motion.angle[frames]
    front = centres[:, 2] - size[2] * 0.5
    # A vehicle that has passed close to the rig retains the same mesh while
    # receding and reapproaching. Switching at a fixed near distance makes
    # the same lead car change shape every time the gap opens on a bend.
    sustained = times[-1] - times[0] > 2.0 and np.any((front < 24) & (front > -9) & (abs(centres[:, 0]) < 8.5))
    opacity = (fade((68 - front) / 13) if sustained else fade((28 - front) / 5)) * fade((centres[:, 2] + 14) / 4)
    if distant:
        opacity[:] = 1.0
    if steps[0] > span.start and not rec.cut[steps[0]]:
        opacity *= fade((times - times[0] + 0.02) / 0.33)
    if steps[-1] + 1 < span.stop and not rec.cut[steps[-1] + 1]:
        opacity *= fade((times[-1] - times + 0.02) / 0.33)
    # Reject persistent reflections in an exterior camera or the car's own bodywork.
    if (
        opacity.max() < 0.05
        or np.mean((abs(centres[:, 0]) < 1.6) & (abs(centres[:, 2]) < 3.6)) > 0.10
        or not np.isfinite(centres).all()
    ):
        return None
    track = Track(uid, kind, size, int(frames[0]), centres, angles, opacity, [h.obs for h in group])
    _lateral(track, rig, motion, rec)
    return track


def _fragment_coverage(track, observations, rig):
    """Fraction of a clipped mask explained by the projection of an existing body."""
    import cv2

    from .shape import outline

    unit = outline(track.kind) * track.size
    coverage = []
    for obs in observations:
        centre, angle, _ = track.pose(obs.index)
        lens = rig[obs.camera]
        cloud = yaw(unit, angle) + centre
        if np.max((cloud - lens.centre) @ lens.axes[:, 2]) <= 0:
            return False
        uv = lens.project(cloud, obs.shape, extend=True)
        mask = obs.mask()
        visible = np.zeros_like(mask)
        hull = cv2.convexHull(np.rint(uv - obs.xy()[0]).astype(np.int32))
        cv2.fillConvexPoly(visible, hull, 255)
        coverage.append(cv2.countNonZero(visible & mask) / max(1, cv2.countNonZero(mask)))
    return np.quantile(coverage, 0.25) > 0.84


def _rear_errors(track, observations, lens, offsets):
    """Silhouette mismatch in units of observed height along a fitted trajectory."""
    from .fit import NORMALS, supports
    from .shape import outline

    unit = outline(track.kind) * track.size
    errors = np.full((len(observations), len(offsets)), np.inf)
    for k, obs in enumerate(observations):
        j = obs.index + offsets - track.first
        valid = (j >= 0) & (j < len(track.angles))
        i = j[valid]
        cloud = yaw(unit[None], track.angles[i, None]) + track.centres[i, None]
        uv = lens.project(cloud, obs.shape, extend=True)
        measured, clipped = supports(obs)
        delta = np.max(uv @ NORMALS, axis=1) - measured
        mismatch = np.where(clipped & (delta > 0), 0.0, abs(delta))
        errors[k, valid] = mismatch.mean(axis=1) / max(1.0, obs.box[3] - obs.box[1])
    return errors


def _rear_match(track, observations, lens, fps):
    """A restored rear video can contain stale imagery even with exact
    frame counters. Compare silhouettes along a short neighbourhood of the
    fitted path. No frame or observation timestamps are changed.
    """
    radius = round(0.6 * fps)
    offsets = np.arange(-radius, radius + 1)
    errors = _rear_errors(track, observations, lens, offsets)
    cost = np.quantile(np.minimum(errors, 2.0), 0.6, axis=0)
    i = int(cost.argmin())
    if cost[i] < 0.16 and cost[i] < 0.45 * cost[radius]:
        return offsets[i] / fps
    return None


def _distinct(tracks, rig, fps):
    """Keep the best-supported trajectory when two fits explain the same evidence."""
    rejected = set()
    rear = {}
    ordered = sorted(tracks, key=lambda t: len(t.observations), reverse=True)
    for fragment in ordered:
        obs = fragment.observations
        camera = obs[0].camera
        if any(o.camera != camera for o in obs):
            continue
        sample = [obs[i] for i in np.linspace(0, len(obs) - 1, min(len(obs), 18), dtype=int)]
        clipped = _truncated(np.array([o.box for o in sample]), sample[0].shape).any(axis=1).mean() > 0.65
        if not clipped and camera != "back":
            continue
        color = np.median([o.color for o in sample], axis=0)
        for main in ordered:
            if len(main.observations) < 1.5 * len(obs):
                break
            if main.uid in rejected or main.first > fragment.first or main.stop < fragment.stop:
                continue
            rows = slice(fragment.first - main.first, fragment.stop - main.first)
            dx, _, dz = np.median(abs(main.centres[rows] - fragment.centres), axis=0)
            if dx > main.size[2] or dz > 18:
                continue
            match = [o for o in main.observations if fragment.first <= o.index < fragment.stop]
            if len(match) < 4:
                continue
            difference = _appearance(color, np.median([o.color for o in match], axis=0))
            if clipped and difference < 0.85 and dz < main.size[2] and _fragment_coverage(main, sample, rig):
                rejected.add(fragment.uid)
                break
            if camera != "back" or dx > 2.2 or difference > 0.5:
                continue
            views = {o.camera for o in match}
            if not views.intersection(("left_repeater", "right_repeater")):
                continue
            # Two cars genuinely seen together are distinct. A delayed rear
            # view can, however, be incorrectly linked to the next vehicle in
            # a queue. Only override this veto if those masks disagree.
            existing = [o for o in match if o.camera == camera]
            if existing and np.median(_rear_errors(main, existing, rig[camera], np.array([0]))) < 0.35:
                continue
            displacement = _rear_match(main, sample, rig[camera], fps)
            if displacement is not None:
                rear[fragment.uid] = main.uid, displacement
                break
    # Similar vehicles in a queue could also follow one another. Only accept
    # a systematic rear-view discrepancy confirmed by independent passages.
    conflicts = set()
    for uid, (main_uid, lag) in rear.items():
        witnesses = {parent for parent, delta in rear.values() if abs(delta - lag) < 0.12}
        if len(witnesses) >= 3:
            rejected.add(uid)
            conflicts.add(main_uid)
    result = []
    for track in tracks:
        if track.uid in rejected:
            continue
        if track.uid in conflicts:
            # Do not texture the retained body with incompatible rear masks.
            back = [o for o in track.observations if o.camera == "back"]
            errors = _rear_errors(track, back, rig["back"], np.array([0]))
            bad = {o.index for o, err in zip(back, errors[:, 0], strict=True) if err > 0.35}
            if bad:
                keep = [o for o in track.observations if o.camera != "back" or o.index not in bad]
                track = replace(track, observations=keep)
        result.append(track)
    return result


def _penetration(a, b):
    """Signed intersection depth of oriented ground rectangles on shared frames."""
    first, stop = max(a.first, b.first), min(a.stop, b.stop)
    if first >= stop:
        return np.empty(0)
    ia = slice(first - a.first, stop - a.first)
    ib = slice(first - b.first, stop - b.first)
    delta = a.centres[ia] - b.centres[ib]
    diff = a.angles[ia] - b.angles[ib]
    c, s = abs(np.cos(diff)), abs(np.sin(diff))

    def axes(theta, own, other):
        distance = abs(yaw(delta, -theta))
        return np.minimum(
            0.5 * (own[0] + c * other[0] + s * other[2]) - distance[:, 0],
            0.5 * (own[2] + c * other[2] + s * other[0]) - distance[:, 2],
        )

    return np.minimum(axes(a.angles[ia], a.size, b.size), axes(b.angles[ib], b.size, a.size))


def _supported(track, rig, rec, motion):
    """Reject ambiguous distant fits using motion and mask reprojection error."""
    from .fit import NORMALS, supports
    from .shape import outline

    frames = slice(track.first, track.stop)
    dt = np.diff(rec.time[frames])
    position = motion.to_world(track.centres, frames)
    speed = np.linalg.norm(np.diff(position, axis=0), axis=1) / dt
    rate = abs(np.diff(np.unwrap(track.angles + motion.angle[frames]))) / dt
    if np.quantile(speed, 0.95) > 48 or np.quantile(rate, 0.95) > 0.60:
        return False
    excess = np.maximum(0, rate - 1.25 * speed / track.size[2] - 0.025)
    if np.sum(dt * excess) > np.deg2rad(12):
        return False
    unit = outline(track.kind) * track.size
    errors = []
    for obs in track.observations[:: max(1, len(track.observations) // 12)]:
        centre, angle, _ = track.pose(obs.index)
        uv = rig[obs.camera].project(centre + yaw(unit, angle), obs.shape, extend=True)
        measured, edge = supports(obs)
        delta = np.max(uv @ NORMALS, axis=0) - measured
        err = np.mean(abs(np.where(edge & (delta > 0), 0.0, delta)))
        errors.append(err / max(1.0, obs.box[3] - obs.box[1]))
    return np.median(errors) < 0.14


def _distant(rec, motion, observations, span, rig, known, start):
    """Recover background traffic separately so small masks cannot pull a
    well-observed close vehicle onto an adjacent lane or another camera.
    """
    used = {id(o) for t in known for o in t.observations}
    remaining = [o for o in observations if id(o) not in used]
    candidates = image_tracks(localize(remaining, rig, distant=True), rec)
    groups = link(
        [g for g in candidates if len(g) >= 5 and np.mean([h.clipped for h in g]) < 0.8], rec, motion, distant=True
    )
    result = []
    for i, group, aspect in _long_trucks(groups):
        duration = rec.time[group[-1].i] - rec.time[group[0].i]
        if len(group) < 10 or duration < 0.85 or np.median([h.obs.score for h in group]) < 0.60:
            continue
        track = _track(start + i, group, rig, rec, motion, span, aspect, distant=True)
        if track is not None and _supported(track, rig, rec, motion):
            result.append(track)
    return result


def _unobstructed(track, accepted):
    """Keep the reliable interval if only the uncertain ends overlap another fit."""
    n = len(track.centres)
    first, stop = 0, n
    for other in accepted:
        if track.first >= other.stop or other.first >= track.stop:
            continue
        overlap = np.flatnonzero(_penetration(track, other) > 0)
        if not len(overlap):
            continue
        contact = overlap + max(0, other.first - track.first)
        if contact[-1] < 0.2 * n:
            first = max(first, int(contact[-1]) + 1)
        elif contact[0] > 0.8 * n:
            stop = min(stop, int(contact[0]))
        else:
            return None
    if first == 0 and stop == n:
        return track
    seen = [o for o in track.observations if first <= o.index - track.first < stop]
    if len(seen) < 5:
        return None
    return replace(
        track,
        first=track.first + first,
        centres=track.centres[first:stop],
        angles=track.angles[first:stop],
        opacity=track.opacity[first:stop],
        observations=seen,
    )


def _approaches(rec, observations):
    """Use image-space motion before imposing a metric range gate."""
    rows = (
        o
        for o in observations
        if o.camera in ("front", "left_pillar", "right_pillar") and o.box[3] - o.box[1] < 0.21 * o.shape[1]
    )
    groups = _image_tracks(_unique(rows, angular=True), rec)
    front, pillar = [], []
    for group in groups:
        if len(group) < 5 or np.median([o.score for o in group]) < 0.57:
            continue
        shape = group[0].shape
        edge = _truncated(np.array([o.box for o in group]), shape).any(axis=1)
        whole = [o for o, cut in zip(group, edge, strict=True) if not cut and o.box[2] - o.box[0] > 0.016 * shape[0]]
        if len(whole) < 4 or any(o.shape != shape for o in whole):
            continue
        delta = (whole[-1].box[::2].mean() - whole[0].box[::2].mean()) / shape[0]
        if whole[0].camera != "front":
            if abs(delta) > 0.12:
                pillar.append(whole)
        elif len(whole) >= 10 and abs(delta) > 0.11:
            w = np.array([o.box[2] - o.box[0] for o in whole])
            duration = rec.time[whole[-1].index] - rec.time[whole[0].index]
            if 0.8 < duration < 5 and np.median(w[-3:]) > 1.55 * np.median(w[:3]):
                front.append(whole)
    for a in front:
        i = a[-1].index
        for b in pillar:
            j = b[0].index
            if 0 < rec.time[j] - rec.time[i] < 1.25 and not rec.cut[i + 1 : j + 1].any():
                yield a, b


def _reobserved(track, obs, rig):
    """Check a detection against the projected body without shifting its clock."""
    from .shape import outline

    centre, angle, _ = track.pose(obs.index)
    lens = rig[obs.camera]
    cloud = centre + yaw(outline(track.kind) * track.size, angle)
    if np.max((cloud - lens.centre) @ lens.axes[:, 2]) <= 0:
        return False
    uv = lens.project(cloud, obs.shape, extend=True)
    lo, hi = np.maximum(0, uv.min(axis=0)), np.minimum(obs.shape, uv.max(axis=0))
    size = obs.box[2:] - obs.box[:2]
    ratio = (hi - lo) / size
    # Elevation is less certain on a physically separated road. Its
    # silhouette's height still agrees even if its centre differs in Y.
    err = abs((lo + hi) - (obs.box[2:] + obs.box[:2])) * 0.5 / size
    return np.all((ratio > 0.65) & (ratio < 1.45)) and err[0] < 0.35 and err[1] < 0.9


def _opposing(rec, motion, observations, rig, tracks):
    """Only add a pass confirmed by two sensors. Never move a nearby fitted car."""
    from .fit import opposing

    known = {tr.uid: tr for tr in tracks}
    owner = {id(o): tr.uid for tr in tracks for o in tr.observations}
    next_id = max(known, default=-1) + 1
    candidates = []
    for front, side in _approaches(rec, observations):
        obs = front + side
        matched = {owner[id(o)] for o in obs if id(o) in owner}
        if any(
            np.min(abs(known[k].centres[:, 0])) < 10
            or np.median(np.cos(known[k].angles)) > -0.75
            or sum(owner.get(id(o)) == k for o in obs) < max(3, 0.23 * len(known[k].observations))
            for k in matched
        ):
            continue
        result = opposing(front, side, rig, rec, motion)
        if result is None:
            continue
        cost, kind, size, centre, velocity = result
        candidates.append((cost, matched, front, side, kind, size, centre, velocity))

    claimed, replaced = set(), set()
    for _, matched, front, side, kind, size, centre, velocity in sorted(candidates, key=lambda a: a[0]):
        obs = front + side
        if matched & replaced or any(id(o) in claimed for o in obs):
            continue
        first, stop = front[0].index, side[-1].index + 1
        if any(known[k].first < first - rec.fps * 0.4 or known[k].stop > stop + rec.fps * 1.65 for k in matched):
            continue
        # Extend only to exposures of the same identity that still agree
        # with this trajectory. A restored rear stream can show stale imagery.
        tail = [o for k in sorted(matched) for o in known[k].observations if o.index >= stop]
        limit = max((o.index + 1 for o in tail), default=stop)
        frames = np.arange(first, limit)
        dt = rec.time[frames] - rec.time[front[-1].index]
        centres = motion.relative(centre + dt[:, None] * velocity, frames)
        centres[:, 1] = 0.0
        # The far end of a narrow angular track is weakly constrained.
        start = next((o.index for o in front if centres[o.index - first, 2] <= 160), None)
        if start is None:
            continue
        angles = np.arctan2(velocity[0], velocity[2]) - motion.angle[frames]
        ids = slice(start - first, None)
        uid = min(matched, default=next_id)
        track = Track(
            uid,
            kind,
            size,
            start,
            centres[ids],
            angles[ids],
            np.ones(limit - start),
            [o for o in obs if o.index >= start],
        )
        tail = sorted((o for o in tail if _reobserved(track, o, rig)), key=lambda o: o.index)
        if tail:
            stop = tail[-1].index + 1
            track.observations.extend(tail)
        track.centres = track.centres[: stop - start]
        track.angles = track.angles[: stop - start]
        track.opacity = track.opacity[: stop - start]
        if any(np.any(_penetration(track, tr) > 0) for k, tr in known.items() if k not in matched):
            continue
        replaced.update(matched)
        for k in matched:
            del known[k]
        claimed.update(id(o) for o in obs)
        known[uid] = track
        if not matched:
            next_id += 1
    return list(known.values())


def _occluded(rec, motion, observations, rig, tracks):
    """Look for a second roof partly obscured by a car in a stopped queue."""
    from .fit import queued

    by_frame = {}
    used = {id(o) for tr in tracks for o in tr.observations}
    for o in observations:
        if o.camera == "front" and o.label in CAR_CLASSES and o.score >= 0.23 and id(o) not in used:
            by_frame.setdefault(o.index, []).append(o)
    uid = max((tr.uid for tr in tracks), default=-1) + 1
    result = list(tracks)
    for lead in tracks:
        if lead.kind > 1 or len(lead.observations) < 30:
            continue
        hidden = []
        for o in lead.observations:
            if o.camera != "front":
                continue
            x, y, r, b = o.box
            candidates = []
            for other in by_frame.get(o.index, []):
                left, top, right, bottom = other.box
                # Both masks share an occlusion boundary. Require a narrow
                # strip centred above, with two uncropped horizontal ends.
                if (
                    left > 0.01 * o.shape[0]
                    and right < 0.99 * o.shape[0]
                    and top < y - 0.005 * o.shape[1]
                    and y - 0.01 * o.shape[1] < bottom < y + 0.44 * (b - y)
                    and 0.16 < (bottom - top) / (right - left) < 0.63
                    and 0.22 < (right - left) / (r - x) < 1.02
                    and abs((left + right - x - r) * 0.5) < 0.2 * (r - x)
                    and id(other) not in used
                ):
                    candidates.append(other)
            if candidates:
                hidden.append(max(candidates, key=lambda ob: ob.score))
        if len(hidden) < 30:
            continue
        i = np.array([ob.index for ob in hidden])
        split = np.diff(rec.time[i]) > 1.3
        split |= np.diff(np.cumsum(rec.cut)[i]) != 0
        for indices in np.split(np.arange(len(i)), np.flatnonzero(split) + 1):
            if len(indices) < 30:
                continue
            group = [hidden[j] for j in indices]
            if any(ob.shape != group[0].shape for ob in group) or np.median([ob.score for ob in group]) < 0.34:
                continue
            fit = queued(group, lead, rig["front"], rec, motion)
            if fit is None:
                continue
            kind, size, keep, world, heading = fit
            obs = [group[j] for j in keep]
            steps = i[indices[keep]]
            frames = np.arange(steps[0], steps[-1] + 1)
            world = CubicSpline(rec.time[steps], world, bc_type="natural")(rec.time[frames])
            centres = motion.relative(world, frames)
            centres[:, 1] = 0
            track = Track(
                uid,
                kind,
                size,
                int(frames[0]),
                centres,
                heading - motion.angle[frames],
                np.ones(len(frames)),
                obs,
                roof_only=True,
            )
            if any(np.any(_penetration(track, tr) > 0) for tr in result):
                continue
            result.append(track)
            used.update(id(o) for o in obs)
            uid += 1
    return result


def _waiting_crossing(rec, motion, rig, observations, tracks):
    """Carry a side-camera standstill back through a clipped front-camera sighting.

    When cross traffic covers the waiting vehicle, an image tracker can switch
    identities. Require the same stationary world pose to explain the earlier
    approach, the pause, and the later broadside before changing a track.
    """
    from .shape import outline

    front = [o for o in observations if o.camera == "front" and o.label in CAR_CLASSES and o.score > 0.45]
    if not front:
        return tracks
    groups = np.cumsum(rec.cut)
    known = {tr.uid: tr for tr in tracks}
    lens = rig["front"]
    for side in tracks:
        if len(side.observations) < 12 or not all(o.camera.endswith("_pillar") for o in side.observations):
            continue
        ii = np.arange(side.first, side.stop)
        world = motion.to_world(side.centres, ii)
        heading = motion.angle[ii] + side.angles
        if (
            abs(side.centres[0, 0]) < 10
            or np.ptp(motion.distance[ii]) < 9
            or np.linalg.norm(np.ptp(world[:, [0, 2]], axis=0)) > 0.35
            or np.ptp(np.unwrap(heading)) > 0.08
            or abs(np.sin(side.angles[0])) < 0.68
        ):
            continue
        earlier = [
            o
            for o in front
            if o.index < side.first
            and groups[o.index] == groups[side.first]
            and motion.distance[side.first] - motion.distance[o.index] < 75
        ]
        if len(earlier) < 24:
            continue
        shape = earlier[-1].shape
        earlier = [o for o in earlier if o.shape == shape]
        # Include the stop only when the very same body is also supported
        # while the observing camera translates, resolving the depth ambiguity.
        i = np.array([o.index for o in earlier])
        origin = np.median(world, axis=0)
        angle = np.median(np.unwrap(heading))
        centre = motion.relative(origin, i)
        centre[:, 1] = 0
        points = yaw(outline(side.kind)[None] * side.size, angle - motion.angle[i, None])
        boxes = _project(lens, shape, points, centre).clip(0, (*shape, *shape))
        color = np.median([o.color for o in side.observations], axis=0)
        match = {}
        for o, box, p in zip(earlier, boxes, centre, strict=True):
            if p[2] < 5 or _iou(o.box, box) < 0.58 or _appearance(o.color, color) > 1.05:
                continue
            if o.index not in match or o.score > match[o.index].score:
                match[o.index] = o
        ids = np.array(sorted(match), dtype=int)
        if len(ids) < 24:
            continue
        # A passing object can cover this exact rectangle for one or two
        # exposures. Compare paint in the same camera before linking.
        colors = np.array([match[j].color for j in ids])
        ids = ids[_appearance(colors, np.median(colors, axis=0)) < 0.48]
        gaps = np.flatnonzero(np.diff(rec.time[np.r_[ids, side.first]]) > 1.45)
        if len(gaps):
            ids = ids[gaps[-1] + 1 :]
        if len(ids) < 24 or np.ptp(motion.distance[ids]) < 10 or np.count_nonzero(motion.speed[ids] < 0.3) < 18:
            continue
        seen = {id(match[j]) for j in ids}
        frames = np.arange(ids[0], side.stop)
        centres = motion.relative(origin, frames)
        centres[:, 1] = 0
        if np.min(abs(centres[:, 0])) < 9:
            continue
        merged = replace(
            side,
            first=int(ids[0]),
            centres=centres,
            angles=angle - motion.angle[frames],
            opacity=np.ones(len(frames)),
            observations=[match[j] for j in ids] + side.observations,
        )
        # A long earlier fragment must independently support this handoff.
        # Trim an identity switch only when its tail switched to the same masks.
        candidate = {}
        joined = False
        for other in known.values():
            if other.uid == side.uid:
                continue
            obs = other.observations
            overlap = np.array([id(o) in seen for o in obs])
            if overlap.any():
                if not all(o.camera == "front" for o in obs):
                    break
                if overlap.mean() > 0.68 and overlap.sum() >= 15:
                    if np.any(abs(other.centres[:, 0]) < 9):
                        break
                    joined = True
                    continue
                k = int(overlap.argmax())
                if (
                    overlap.sum() < 4
                    or overlap[k:].mean() < 0.70
                    or k < 6
                    or abs(other.centres[obs[k].index - other.first, 0]) < 9
                ):
                    break
                end = obs[k - 1].index + 1 - other.first
                other = replace(
                    other,
                    centres=other.centres[:end],
                    angles=other.angles[:end],
                    opacity=other.opacity[:end],
                    observations=obs[:k],
                )
            if np.any(_penetration(merged, other) > 0):
                shorter = _unobstructed(other, [merged])
                if shorter is None:
                    break
                removed = [o for o in other.observations if not shorter.first <= o.index < shorter.stop]
                if (
                    not removed
                    or np.min(abs(other.centres[:, 0])) < 9
                    or any(not _truncated(o.box[None], o.shape).any() for o in removed)
                ):
                    break
                other = shorter
            candidate[other.uid] = other
        else:
            if joined:
                candidate[merged.uid] = merged
                known = candidate
    return list(known.values())


def solve(rec, motion, observations, span, *, world=False):
    rig = lenses(motion.align)
    hits = localize(observations, rig)
    groups = link(image_tracks(hits, rec), rec, motion)
    tracks = []
    for uid, group, aspect in _long_trucks(groups):
        track = _track(uid, group, rig, rec, motion, span, aspect)
        if track is not None:
            tracks.append(track)
    if not world:
        return _distinct(tracks, rig, float(rec.fps))
    from .transitions import reconcile

    extra = _distant(rec, motion, observations, span, rig, tracks, len(groups))
    combined = _distinct(tracks + extra, rig, float(rec.fps))
    # Give near passes priority. At longer ranges, a brief detector fragment
    # should never force its way through a better supported participant.
    accepted = []
    for tr in sorted(combined, key=lambda t: (t.uid >= len(groups), -len(t.observations))):
        visible = _unobstructed(tr, accepted)
        if visible is not None:
            accepted.append(visible)
    accepted = _opposing(rec, motion, observations, rig, accepted)
    accepted = _occluded(rec, motion, observations, rig, accepted)
    accepted = _waiting_crossing(rec, motion, rig, observations, accepted)
    accepted = reconcile(rec, motion, rig, observations, accepted)
    return sorted(accepted, key=lambda t: t.uid)
