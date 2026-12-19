"""Playback assets in a single metric scene, independent of any viewing camera."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .. import splats
from . import capture, chase, clearance, contrast, support
from .survey import TO_SCENE


def point_data(ply, offset, motion, interval, *, white=None, bounds=None):
    """Prune the swept car volume and superseded ground, preserving vertical objects."""
    xyz = ply.xyz() + offset @ TO_SCENE
    idx = np.arange(interval.start, interval.stop)
    route = motion.pos[idx] @ TO_SCENE
    scale = ply.scales()
    alpha = ply.opacity()
    encoded = ply.rgb()
    rgb = contrast.decode(encoded, white)
    quat = np.column_stack([ply.data[f"rot_{k}"] for k in (1, 2, 3, 0)])
    good = np.isfinite(np.column_stack([xyz, scale, alpha, rgb, quat])).all(axis=1)
    if not good.all():
        raise ValueError("nonfinite Gaussian parameters")
    dist, which = cKDTree(route[:, [0, 2]]).query(xyz[:, [0, 2]])
    above = xyz[:, 1] - route[which, 1]
    wall = np.max(scale, axis=1)
    good &= (dist < 390) & (above < 53) & (above > -3.0)
    good &= (alpha > 0.008) & (wall < 1.75 + 0.15 * dist + alpha * 5)
    good &= (above > 0.15) | (dist > 21.5)
    good &= (above > 3.7) | (dist > 2.3)
    good &= np.linalg.norm(quat, axis=1) > 0.001
    # Distance along the path for streaming. Every point belongs to one fixed tile.
    chainage = motion.distance[idx[which]]
    xyz, scale, quat = xyz[good], scale[good], quat[good]
    alpha = support.opacity(xyz, scale, quat, alpha[good], dist[good], above[good])
    if white is not None or motion.clear_sky is not None:
        owned = alpha > 1.5 / 255
        if bounds is not None:
            owned &= (chainage[good] >= bounds[0]) & (chainage[good] < bounds[1])
        if motion.clear_sky is not None:
            alpha = motion.clear_sky.filter(xyz, scale, alpha, dist[good], above[good], motion, interval, owned=owned)
        if white is not None:
            alpha = clearance.daylight_opacity(xyz, scale, alpha, encoded[good], dist[good], above[good], owned=owned)
    return xyz, scale, quat, rgb[good], alpha, chainage[good]


def covariance(scale, quat):
    axes = Rotation.from_quat(quat).as_matrix()
    matrix = axes * scale[:, None, :]
    return matrix @ np.swapaxes(matrix, 1, 2)


def spatial_order(xyz, scale):
    """Cluster nearby centres with similar footprints for conservative frustum culling.

    Interleave three 16-bit cell coordinates in Morton order within each
    scale band. The key only reorders rows. Positions retain full precision.
    """
    if not len(xyz):
        return np.empty(0, dtype=np.intp)
    span = max(float(np.max(np.ptp(xyz, axis=0))), 1.0)
    cells = ((xyz - xyz.min(axis=0)) * (65535.0 / span)).astype(np.uint64)
    band = np.floor(np.log2(np.maximum(0.0625, np.max(scale, axis=1))) + 4)
    code = np.clip(band, 0, 65535).astype(np.uint64) << 48
    for axis, value in enumerate(cells.T):
        value = (value | value << 16) & 0x0000FF0000FF
        value = (value | value << 8) & 0x00F00F00F00F
        value = (value | value << 4) & 0x0C30C30C30C3
        value = (value | value << 2) & 0x249249249249
        code |= value << axis
    return np.argsort(code, kind="stable")


def pack(xyz, scale, quat, rgb, alpha):
    """32 bytes per splat. Float32 centres, sRGB, opacity and symmetric covariance."""
    out = np.empty((len(xyz), 8), "<u4")
    out[:, 0:3] = np.asarray(xyz, dtype="<f4").view("<u4")
    out[:, 3:4] = np.rint(np.column_stack([rgb, alpha]).clip(0, 1) * 255).astype(np.uint8).view("<u4")
    cov = covariance(scale, quat)
    diag = np.stack([cov[:, i, j] for i, j in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]], axis=1)
    out[:, 4:7] = np.ascontiguousarray(diag, dtype="<f2").view("<u4")
    out[:, 7] = np.asarray(3.2 * np.max(scale, axis=1), "<f4").view("<u4")
    return out


def signal_mask(xyz, signals):
    """Reserve each changing head for its measured geometry and playback state.

    Colour estimates for a lamp seen in two states can bleed along the
    observation ray. Clear just that narrow volume around the physical light.
    """
    keep = np.ones(len(xyz), dtype=bool)
    if not signals:
        return keep
    tree = cKDTree(xyz)
    for head in signals:
        origin = np.asarray(head["xyz"])
        normal = np.asarray(head["normal"])
        offset = head["spacing"]
        ids = np.asarray(tree.query_ball_point(origin, offset * 10), dtype=int)
        p = xyz[ids] - origin
        depth = np.abs(p @ normal)
        across = np.abs(p[:, 0] * normal[2] - p[:, 2] * normal[0])
        covered = (across < offset * 0.78 + 0.045 * depth) & (np.abs(p[:, 1]) < offset * 1.65 + 0.065 * depth)
        keep[ids[covered]] = False
    return keep


def cloud(folder, name, model, offset, motion, interval, bounds=None, *, signals=(), white=None, panels=()):
    points = point_data(splats.read_ply(model), offset, motion, interval, white=white, bounds=bounds)
    distance = points[-1]
    sel = np.ones(len(distance), bool) if bounds is None else (distance >= bounds[0]) & (distance < bounds[1])
    sel &= points[4] > 1.5 / 255  # smaller contributions disappear in the 8-bit playback format
    sel &= signal_mask(points[0], signals)
    if panels:
        from . import signs

        sel &= signs.mask(points[0], panels)
    if not sel.any():
        return None
    ids = np.flatnonzero(sel)
    ids = ids[spatial_order(points[0][ids], points[1][ids])]
    data = pack(*(v[ids] for v in points[:-1]))
    filename = name + ".bin"
    data.tofile(folder / filename)
    return dict(file=filename, count=len(data), a=float(distance[sel].min()), b=float(distance[sel].max()))


def road(folder, name, tile):
    import cv2

    xyz, tri, uv, image = tile
    mesh = folder / (name + ".mesh")
    tex = folder / (name + ".jpg")
    # Reflect Z once at the serialization boundary. The viewer uses metres too.
    with mesh.open("wb") as file:
        np.asarray(xyz @ TO_SCENE, "<f4").tofile(file)
        np.asarray(uv, "<f4").tofile(file)
        np.ascontiguousarray(tri[:, ::-1], dtype="<u4").tofile(file)
    if not cv2.imwrite(str(tex), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError("could not write road texture")
    return dict(mesh=mesh.name, texture=tex.name, vertices=len(xyz), indices=tri.size)


def controls(rec, motion):
    """Absolute wheel travel and signal timing for reproducible random access.

    Distance along the map increases even in reverse. Wheel travel decreases.
    Preserve short recorded indicator pulses, blink on long activation runs.
    Derive runs from the whole recording so a trim retains the exact phase.
    """
    step = np.diff(motion.distance, prepend=motion.distance[0])
    step[rec.cut] = 0
    signed = np.cumsum(np.where(motion.speed + np.roll(motion.speed, 1) < 0, -step, step))
    flags = np.array([int(bool(m.get("blinker_on_left"))) + 2 * bool(m.get("blinker_on_right")) for m in rec.meta])
    starts = np.flatnonzero(rec.cut | (flags != np.roll(flags, 1)) | (np.arange(len(flags)) == 0))
    count = np.diff(np.r_[starts, len(flags)])
    since = np.repeat(starts, count)
    blink = (flags != 0) & (np.repeat(count, count) > 0.55 * float(rec.fps))
    reverse = np.array([int(m["gear_state"] == 2) if "gear_state" in m else -1 for m in rec.meta])
    return np.column_stack((signed, since, blink, reverse))


def route(rec, motion, span):
    idx = np.arange(span.start, span.stop)
    p = motion.pos[idx] @ TO_SCENE
    rot = Rotation.from_matrix(TO_SCENE @ motion.basis[idx] @ TO_SCENE).as_quat()
    items = np.zeros((len(idx), 6))
    for j, i in enumerate(idx):
        m = rec.meta[i]
        steering = float(m.get("steering_wheel_angle", 0) or 0)
        items[j] = [
            motion.distance[i],
            motion.speed[i],
            steering if np.isfinite(steering) else 0,
            bool(m.get("brake_applied")),
            bool(m.get("blinker_on_left")),
            bool(m.get("blinker_on_right")),
        ]
    camera = chase.rotations(rec, motion, span)
    return (
        np.column_stack([p, rot, items, rec.time[idx], rec.cut[idx], camera, controls(rec, motion)[idx]])
        .round(7)
        .tolist()
    )


def manifest(folder: Path, rec, motion, span, terrain, chunks, vehicles, sky, signals=(), panels=()):
    scene = dict(
        version=1,
        ego="ModelY" if capture.model_directory() else "builtin",
        fps=float(rec.fps),
        first=int(span.start),
        route=route(rec, motion, span),
        roads=terrain,
        clouds=list(filter(None, chunks)),
        vehicles=vehicles,
        signals=signals,
        signs=panels,
        sky=np.asarray(sky).round(2).tolist(),
    )
    (folder / "scene.json").write_text(json.dumps(scene, separators=(",", ":"), allow_nan=False))
    return scene
