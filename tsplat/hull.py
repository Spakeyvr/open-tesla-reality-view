"""Visual hulls for close traffic using calibrated silhouettes from the same stationary queue.

Explicit annotations choose identity and motion intervals. Silhouettes constrain the
visible shape. Bounds and diffuse fill approximate unobserved surfaces such as roofs.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from .road import Road, unit


@dataclass
class Observation:
    cam: object
    rotation: np.ndarray
    centre: np.ndarray
    image: np.ndarray
    mask: np.ndarray
    score: np.ndarray
    weight: float

    def project(self, world):
        local = (world - self.centre) @ self.rotation.T
        uv = self.cam.img_from_cam(local)
        x, y = uv.T
        h, w = self.mask.shape
        valid = (x > 3) & (x < w - 3) & (y > 3) & (y < h - 3) & (local[:, 2] > 0.1)
        return x, y, valid


def observe(work, model, key, cam, pixel, weight):
    """Choose the instance at an annotated image pixel, independent of the model's label numbering."""
    name = f"{cam}/{key:05d}"
    view = model.find_image_with_name(name + ".jpg")
    if view is None:
        raise SystemExit(f"unknown calibrated frame {name}")
    with Image.open(work / f"instances/{name}.png") as src:
        labels = np.asarray(src)
    u, v = pixel
    if not (0 <= u < labels.shape[1] and 0 <= v < labels.shape[0]) or labels[v, u] == 0:
        raise SystemExit(f"no silhouette at {name} {pixel}")
    mask = labels == labels[v, u]
    if mask.sum() < 500:
        raise SystemExit(f"insufficient silhouette at {name} {pixel}")
    with Image.open(work / f"images/{name}.jpg") as src:
        photo = np.array(src.convert("RGB"))
    inner = ndimage.distance_transform_edt(mask)
    outer = ndimage.distance_transform_edt(~mask)
    return Observation(
        view.camera,
        view.cam_from_world().rotation.matrix(),
        view.projection_center(),
        photo,
        mask,
        (inner - outer).astype("f"),
        weight,
    )


def carve(views, world, dims):
    """Soft intersection of silhouettes in metres. Cameras cannot vote outside their frustum."""
    votes = np.zeros(len(world), np.float32)
    mass = np.zeros_like(votes)
    for view in views:
        x, y, valid = view.project(world)
        valid = np.flatnonzero(valid)
        pixels = view.score[y[valid].astype(int), x[valid].astype(int)]
        margin = pixels * np.linalg.norm(world[valid] - view.centre, axis=1) / view.cam.params[0]
        votes[valid] += np.clip(0.5 + margin / 0.115, 0, 1)
        mass[valid] += 1
    estimate = np.divide(votes, mass, out=np.zeros_like(votes), where=mass > 0)
    return ndimage.gaussian_filter(estimate.reshape(dims), 0.88)


def surface(field, half, shape=(256, 112)):
    """Sample directions from a point inside the volume and close the surface at the poles."""
    cols, rows = shape
    yaw = np.arange(cols) * 2 * np.pi / cols
    pitch = np.linspace(-np.pi / 2, np.pi / 2, rows)
    x = np.outer(np.cos(pitch), np.sin(yaw))
    y = np.broadcast_to(np.sin(pitch)[:, None], x.shape)
    z = np.outer(np.cos(pitch), np.cos(yaw))
    rays = np.stack([x, y, z], axis=-1)
    # A smooth bound limits the cone behind partial views. The observed silhouettes
    # cut the surface back wherever the measured masks provide tighter constraints.
    rays /= np.maximum((np.abs(rays) ** 7).sum(-1, keepdims=True), 1e-8) ** (1 / 7)
    middle = (np.array(field.shape) - 1) * 0.5

    def confidence(k):
        relative = rays * k[..., None]
        indices = middle * (1 + relative)
        amount = ndimage.map_coordinates(field, indices.transpose(2, 0, 1), order=1, mode="nearest")
        # Silhouettes seen only from the rear leave an unconstrained cone. Keep
        # its unseen portion inside a passenger-vehicle envelope. This is a prior,
        # never a measured roof or a replacement for observed surface colours.
        across, height, station = np.moveaxis((relative + 1) / 2, -1, 0)
        shoulder = np.abs(across * 2 - 1)
        top = np.interp(
            station,
            [0, 0.06, 0.18, 0.34, 0.54, 0.64, 0.82, 0.96, 1],
            [0.61, 0.71, 0.87, 0.99, 1, 0.95, 0.645, 0.59, 0.49],
        )
        top -= 0.19 * shoulder**5
        valid = (height < top) & (shoulder < 1.01 - 0.25 * np.maximum(0, (height - 0.57) / 0.43))
        return amount * valid

    hi = np.ones_like(x)
    lo = np.full_like(x, 0.42)
    for _ in range(9):
        mid = (lo + hi) / 2
        ok = confidence(mid) >= 0.87
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    radius = ndimage.gaussian_filter((lo + hi) / 2, (2.1, 2.8), mode=("nearest", "wrap"))
    points = rays * radius[..., None] * half
    dx = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    dy = np.gradient(points, axis=0)
    normals = unit(np.cross(dx, dy))
    normals[0] = [0, -1, 0]
    normals[-1] = [0, 1, 0]
    return points.reshape(-1, 3), normals.reshape(-1, 3)


def colours(views, world, normals, fill, shape):
    """Blend actual camera colours at each visible vertex. Use a neutral fill for unseen surfaces."""
    rgb = np.zeros((len(world), 3), float)
    total = np.zeros(len(world), float)
    for view in views:
        u, v, valid = view.project(world)
        cosine = (normals * unit(view.centre - world)).sum(-1)
        idx = np.flatnonzero(valid & (cosine > 0.04))
        if not len(idx):
            continue
        x, y = u[idx] - 0.5, v[idx] - 0.5
        inside = ndimage.map_coordinates(view.score, [y, x], order=1)
        weight = np.clip((inside - 0.65) / 3, 0, 1) * np.maximum(cosine[idx], 0) ** 3 * view.weight
        for chan in range(3):
            values = ndimage.map_coordinates(view.image[:, :, chan], [y, x], order=1)
            rgb[idx, chan] += weight * values
        total[idx] += weight
    # A neighboring vehicle often hides a whole tail lamp. Only borrow colour
    # from the symmetric point when the surface has no useful camera sample.
    cols, rows = shape
    mirror = np.arange(len(total)).reshape(rows, cols)[:, (-np.arange(cols)) % cols].ravel()
    reflected = np.clip(1 - total / 0.08, 0, 1)
    rgb += rgb[mirror] * reflected[:, None]
    total += total[mirror] * reflected
    a = 0.014
    return ((rgb + np.array(fill) * a) / (total[:, None] + a)).clip(0, 255).round().astype("uint8")


def frame_axes(road, s, d):
    left = -unit(road.axis(np.clip(s, 0, road.length)))
    forward = unit(np.cross(left, road.up))
    return road.xyz(s, d), np.stack([left, road.up, forward])


def mesh(views, road, centre, side, size, fill, shape=(256, 112)):
    origin, axes = frame_axes(road, centre, side)
    half = np.array(size) * 0.5
    origin += road.up * half[1] / road.mpu
    dims = np.maximum(16, np.ceil(half * 46).astype(int))
    axis = [np.linspace(-h, h, n) for h, n in zip(half, dims, strict=True)]
    grid = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3)
    field = carve(views, origin + grid @ axes / road.mpu, dims)
    if field[tuple(dims // 2)] < 0.65:
        raise SystemExit("inconsistent instance annotations for the stopped traffic")
    # The unobserved far side may be occluded in *every* camera. Assume a
    # bilateral envelope before closing the hull, using the better-supported side.
    field = np.maximum(field, field[::-1])
    local, normals = surface(field, half, shape)
    exposure = 0.58 + 0.5 * np.clip(normals[:, 1], 0, 1) + 0.14 * np.maximum(0, -normals[:, 2])
    rgb = colours(views, origin + local @ axes / road.mpu, normals @ axes, exposure[:, None] * fill, shape)
    local[:, 1] += half[1]
    return local, rgb, normals


def pack(xyz, rgb):
    """Interleaved little-endian millimetres and sRGB bytes."""
    if not (np.isfinite(xyz).all() and np.abs(xyz).max() < 32):
        raise ValueError("invalid measured surface")
    points = (xyz * 1000).round().astype("<i2").view("uint8").reshape(-1, 6)
    return base64.b64encode(np.column_stack([points, rgb]).tobytes()).decode("ascii")


def trajectory(spec, road, anchor):
    # Sparse keys are measured lane offsets from the stop and from the moving
    # camera. Preserve the observed rest period without adjusting missing exposures.
    times = road.t
    data = np.asarray(spec["offsets"], float)
    dt = np.clip(times, data[0, 0], data[-1, 0])
    path = PchipInterpolator(data[:, 0], data[:, 1:])(dt)
    local, relative, side = path.T
    s = anchor + local + relative * (road.s - anchor)
    entries = []
    for i, t in enumerate(times):
        if not data[0, 0] <= t <= data[-1, 0]:
            continue
        pt, axes = frame_axes(road, s[i], side[i])
        entries.append({"t": float(t), "p": pt.round(5).tolist(), "f": axes[-1].round(6).tolist()})
    return entries


def without_duplicate(track, road, times, s, d, length):
    """Split a photographed track when it overlaps a more complete silhouette reconstruction."""
    if track["kind"] != "cutout":
        return [track]
    frames = track["frames"]
    t = np.array([a["t"] for a in frames])
    where, side, _ = road.local(np.array([a["p"] for a in frames]))
    gap = np.abs(where - np.interp(t, times, s))
    width = np.abs(side - np.interp(t, times, d))
    active = (t >= times[0]) & (t <= times[-1])
    close = (gap < length * 0.5 + 2.6) & (width < 1.73)
    if track.get("camera") == "front":
        close |= (gap < length * 0.5 + 5) & (width < 1.42)
    if np.count_nonzero(active & close) > 0.42 * np.count_nonzero(active):
        close |= (gap < length * 0.5 + 7.5) & (width < 2.1)
    if not np.any(close & active):
        return [track]
    keep = np.flatnonzero(~(active & close))
    return [
        {**track, "frames": [frames[i] for i in part]}
        for part in np.split(keep, np.flatnonzero(np.diff(keep) > 1) + 1)
        if len(part) >= 3
    ]


def build(work: Path, config: Path):
    try:
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("use the rig extra for the traffic pass") from e
    doc = json.loads(config.read_text())
    out = work / "viewer/traffic.json"
    traffic = json.loads(out.read_text())
    model = pc.Reconstruction(work / "sparse/0")
    path = json.loads((work / "viewer/path.json").read_text())
    road = Road(path, np.asarray([p.xyz for p in model.points3D.values()]))
    anchor = road.s[doc["anchor"]]
    if doc.get("samples", len(road.t)) != len(road.t):
        raise SystemExit("the queue annotations do not match these samples")
    tracks = [v for v in traffic["tracks"] if v["kind"] != "hull"]
    for spec in doc["objects"]:
        if any(camera not in path["cams"] for _, camera, _, _ in spec["views"]):
            raise SystemExit("unknown camera in the queue annotations")
        views = [observe(work, model, *args) for args in spec["views"]]
        shape = (256, 112)
        size = spec["size"]
        xyz, rgb, _ = mesh(views, road, anchor + spec["s"], spec["d"], size, spec["fill"], shape)
        frames = trajectory(spec, road, anchor)
        if len(frames) < 2:
            raise SystemExit("annotation does not overlap this recording")
        times = np.array([f["t"] for f in frames])
        s, d, _ = road.local(np.array([f["p"] for f in frames]))
        tracks = [part for track in tracks for part in without_duplicate(track, road, times, s, d, size[2])]
        tracks.append({"kind": "hull", "frames": frames, "dims": shape, "buffer": pack(xyz, rgb), "size": size})
        print(f"{spec['label']} built from {len(views)} silhouettes and {len(frames)} replay samples", flush=True)
    traffic["tracks"] = tracks
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(traffic, allow_nan=False, separators=(",", ":")))
    tmp.replace(out)
