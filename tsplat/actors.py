"""Additional road users represented by masked camera cutouts on estimated 3D tracks.

These are a replay aid. They preserve the visible side of an object without inventing
an unseen one. Distances use ground intersection blended with a class-dependent scale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from .road import Road, unit

VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
SHEET = 2048
MOTOR_VEHICLES = {"car", "truck", "bus"}


@dataclass
class Hit:
    i: int
    cam: str
    obj: dict
    centre: np.ndarray
    pixels: np.ndarray
    pos: np.ndarray
    ray: np.ndarray
    size: np.ndarray
    distance: float
    foot_height: float | None = None


def distinct_vehicles(objects):
    """Keep the best label when one silhouette is classified as both car and truck."""
    seen = []
    for obj in sorted(objects, key=lambda a: -a["score"]):
        if obj["class"] in MOTOR_VEHICLES:
            x, y, r, b = obj["box"]
            area = (r - x) * (b - y)
            for other, (u, v, s, t) in seen:
                # Class-aware detection already handles boxes of the same class.
                if obj["class"] == other:
                    continue
                overlap = max(0, min(s, r) - max(x, u)) * max(0, min(t, b) - max(y, v))
                if overlap > 0.86 * (area + (s - u) * (t - v) - overlap):
                    break
            else:
                seen.append((obj["class"], obj["box"]))
                yield obj
            continue
        yield obj


def lift(im, idx, objs, road, lead=None):
    """Project image boxes to a local road surface with calibrated fisheye rays."""
    cam = im.camera
    name = im.name.split("/")[0]
    corners = []
    objects = []
    for a in distinct_vehicles(objs):
        x, y, r, b = a["box"]
        if (
            a["class"] not in VEHICLES
            or a["score"] < 0.44
            or x < 2
            or r > cam.width - 2
            or y < 2
            or b >= cam.height - 2
            or b - y < cam.height * 0.026
            or r - x < 14
        ):
            continue
        if lead is not None and name == "front":
            # A separately fitted lead vehicle already has a textured 3D mesh.
            u, v = lead
            if x - 3 <= u <= r + 3 and y - 3 <= v <= b + 3:
                continue
        corners.extend([((x + r) / 2, y), ((x + r) / 2, b), (x, (y + b) / 2), (r, (y + b) / 2)])
        objects.append(a)
    if not objects:
        return []
    R = im.cam_from_world().rotation.matrix()
    rays = cam.cam_from_img(np.array(corners, dtype=float))
    rays = (np.c_[rays, np.ones(len(rays))] @ R).reshape(-1, 4, 3)
    p = im.projection_center()
    up = road.up
    mpu = road.mpu
    middle = rays[:, :2].mean(1)
    direction = unit(middle - np.outer(middle @ up, up))
    flat = np.einsum("ijk,ik->ij", rays, direction)
    slopes = (rays @ up) / np.maximum(flat, 1e-4)
    hor = np.einsum("ijk,ik->ij", rays, np.cross(direction, up)) / np.maximum(flat, 1e-4)
    uw = np.abs(hor[:, 3] - hor[:, 2])
    vh = slopes[:, 0] - slopes[:, 1]
    shapes = uw / np.maximum(vh, 0.001)
    typical = np.array(
        [
            {"truck": 2.93 if aspect < 1.02 else 2.0, "bus": 3.05, "car": 1.55, "motorcycle": 1.5, "bicycle": 1.5}[
                a["class"]
            ]
            for a, aspect in zip(objects, shapes, strict=True)
        ]
    )
    est = typical / np.maximum(vh, 0.01)
    # A straight front/rear view also constrains width. Side views are longer.
    frontal = np.clip((1.56 - shapes) / 0.42, 0, 1)
    widths = np.array([2.4 if t > 2.3 else 1.89 for t in typical])
    est += 0.32 * frontal * (widths / np.maximum(uw, 0.01) - est)
    distance = est.copy()
    for _ in range(2):
        s, d, _ = road.local(p + direction * distance[:, None] / mpu)
        g = road.xyz(s, np.clip(d, -8, 8))
        elevation = ((p - g) @ up) * mpu
        foot = np.clip(elevation, 0.55, 2.1) / np.maximum(-slopes[:, 1], 0.004)
        confidence = np.clip(1 - np.abs(foot / est - 1) * 1.8, 0, 1) * np.clip(1 - est / 85, 0.15, 0.78)
        distance = est + (foot - est) * confidence
    pos = p + direction * (distance[:, None] / mpu)
    pos += np.outer((g - pos) @ up, up)
    out = []
    for j, obj in enumerate(objects):
        x, y, r, b = obj["box"]
        wh = np.array([uw[j], vh[j]]) * distance[j]
        if (
            not np.isfinite(pos[j]).all()
            or not 1.35 < distance[j] < (112 if name == "front" else 70)
            or not 0.42 < wh[0] < 10
            or not 0.65 < wh[1] < 4.8
            or slopes[j, 1] > 0.005
        ):
            continue
        out.append(
            Hit(
                idx,
                name,
                obj,
                np.array([(x + r) / 2, (y + b) / 2]),
                np.array([r - x, b - y]),
                pos[j],
                direction[j],
                wh,
                float(distance[j]),
                float(foot[j] * vh[j]),
            )
        )
    return out


def assignment(track: list[Hit], hit: Hit, mpu: float, fps: float) -> float:
    """Short-gap association in both image space and 3D. A rejected match costs more than a new ID."""
    last = track[-1]
    dt = hit.i - last.i
    old = track[max(0, len(track) - 3)]
    gain = dt / max(last.i - old.i, 1)
    pred = last.centre + gain * (last.centre - old.centre)
    pos = last.pos + gain * (last.pos - old.pos)
    px = max(32, np.linalg.norm(last.pixels))
    shift = np.linalg.norm(pred - hit.centre) / px
    ratio = np.max(np.abs(np.log(hit.pixels / last.pixels)))
    residual = np.linalg.norm(pos - hit.pos) * mpu
    labels = {h.obj.get("class") for h in (old, last, hit)}
    if len(labels) > 1 and labels <= MOTOR_VEHICLES and shift < 0.55 and ratio < 0.38:
        # A class change can instantly alter the height prior and depth by several
        # metres even when the box follows the predicted image motion. Compare
        # all three estimates at the same physical height along their own rays.
        def scaled(h):
            return h.pos * mpu + h.ray * h.distance * (last.size[1] / h.size[1] - 1)

        here = scaled(last)
        residual = min(residual, np.linalg.norm(here + gain * (here - scaled(old)) - scaled(hit)))
    if residual > dt * 39 / fps + 0.24 * hit.distance or ratio > 0.9 * dt:
        return 20
    # More allowance for a fast first pass in a side camera before velocity is known.
    relax = 1.5 if len(track) == 1 or last.cam not in ("front", "back") else 1
    return shift / relax + 0.50 * ratio + 0.27 * residual / (2 + hit.distance * 0.12) + 0.13 * (dt - 1)


def link(batches, mpu, fps, breaks=()):
    active = []
    ended = []
    for idx, hits in enumerate(batches):
        if idx in breaks:
            ended.extend(active)
            active = []
        remain = []
        for track in active:
            (remain if idx - track[-1].i <= max(2, round(fps * 0.55)) else ended).append(track)
        active = remain
        used = set()
        if active and hits:
            cost = np.array([[assignment(t, h, mpu, fps) for h in hits] for t in active])
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] < 1.25:
                    active[i].append(hits[j])
                    used.add(j)
        active.extend([[h] for j, h in enumerate(hits) if j not in used])
    return ended + active


def smooth(vals):
    # A local quadratic preserves constant velocity and turns. Median filter single-frame range spikes.
    v = np.asarray(vals, float)
    if len(v) < 4:
        return v.copy()
    w = min(9, len(v) if len(v) % 2 else len(v) - 1)
    return savgol_filter(median_filter(v, size=(3, 1), mode="nearest"), w, 2, axis=0)


class Atlas:
    """Pack the selected views in one or more WebP files, with transparent borders."""

    def __init__(self, viewer):
        self.target = viewer / "traffic"
        self.target.mkdir(exist_ok=True)
        self.pages = []
        self.page = Image.new("RGBA", (SHEET, SHEET))
        self.x = self.y = self.row = 0

    def flush(self):
        if self.row == 0:
            return
        p = f"vehicles-{len(self.pages):02}.webp"
        self.page.save(self.target / p, quality=92, method=4)
        self.pages.append("traffic/" + p)
        self.page = Image.new("RGBA", (SHEET, SHEET))
        self.x = self.y = self.row = 0

    def add(self, work, hit: Hit):
        x, y, r, b = hit.obj["box"]
        bounds = (int(x), int(y), int(np.ceil(r)), int(np.ceil(b)))
        with Image.open(work / f"images/{hit.cam}/{hit.i:05d}.jpg") as src:
            crop = src.crop(bounds).convert("RGBA")
        with Image.open(work / f"instances/{hit.cam}/{hit.i:05d}.png") as src:
            mask = np.asarray(src.crop(bounds)) == hit.obj["id"]
        if mask.mean() < 0.24:
            return None
        crop.putalpha(Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.65)))
        crop.thumbnail((256, 168), Image.Resampling.LANCZOS)
        w, h = crop.size
        if self.x + w + 4 > SHEET:
            self.x = 0
            self.y += self.row
            self.row = 0
        if self.y + h + 4 > SHEET:
            self.flush()
        self.page.paste(crop, (self.x + 2, self.y + 2))
        rect = [len(self.pages), self.x + 2, self.y + 2, w, h]
        self.x += w + 4
        self.row = max(self.row, h + 4)
        return rect


def consistent_size(track, road):
    """Fit one physical height per track, including the side views of long trucks.

    An articulated truck seen at an angle can have the aspect ratio of a pickup.
    The estimated height at the road intersection helps to disambiguate them.
    Use a single scale for the sequence to avoid a range jump when the class or
    apparent aspect changes. Limit the effect of distant or occluded wheel contacts.
    """
    sizes = np.asarray([h.size for h in track])
    prior = float(np.median(sizes[:, 1]))
    ground = [h.foot_height for h in track if h.foot_height is not None and h.pixels[1] > 28]
    height = prior
    if len(ground) >= 3:
        measured = float(np.median(ground))
        heavy = sum(h.obj["class"] in ("truck", "bus") for h in track) > len(track) / 2
        if heavy and measured > 3.5:
            height = float(np.clip(measured, 3.5, 3.95))
        else:
            height += 0.4 * np.clip(measured - prior, -0.3, 0.35)
    factor = np.clip(height / np.maximum(sizes[:, 1], 0.5), 0.55, 2.45)
    points = np.array([h.pos for h in track])
    rays = np.array([h.ray for h in track])
    shift = (factor - 1) * np.array([h.distance for h in track]) / road.mpu
    points += rays * shift[:, None]
    s, d, _ = road.local(points)
    points += np.outer((road.xyz(s, np.clip(d, -8, 8)) - points) @ road.up, road.up)
    sizes *= factor[:, None]
    sizes[:, 1] = height
    return points, sizes


def anchored(track, road: Road, atlas: Atlas, work: Path):
    """Smooth motion and retain multiple photographs only when the viewing angle changes enough."""
    min_height = 22 if track[0].cam == "front" else 29
    if len(track) < 4 or max(h.pixels[1] for h in track) < min_height or max(h.obj["score"] for h in track) < 0.65:
        return None
    points, sizes = consistent_size(track, road)
    positions = smooth(points)
    wh = smooth(sizes)
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) * road.mpu / np.diff([road.t[h.i] for h in track])
    if np.quantile(speed, 0.9) > 46 or np.max(speed) > 70:
        return None
    # Suppress range wobble on parked traffic observed moving past the cameras.
    if np.max(np.linalg.norm(positions - np.median(positions, axis=0), axis=1)) * road.mpu < 1.8:
        positions[:] = np.median(positions, axis=0)
    # Pick a sharp crop from each angular band. Never substitute another track's texture.
    refs = []
    for k, h in enumerate(track):
        if not refs or h.ray @ track[refs[-1]].ray < 0.84 or abs(h.size[0] - track[refs[-1]].size[0]) > 1.3:
            refs.append(k)
        else:
            prev = track[refs[-1]]
            if h.pixels[1] * h.obj["score"] > prev.pixels[1] * prev.obj["score"]:
                refs[-1] = k
    tiles = []
    for k in refs:
        rect = atlas.add(work, track[k])
        if rect:
            tiles.append((k, rect))
    if not tiles:
        return None
    frames = []
    for k, h in enumerate(track):
        target = min(tiles, key=lambda item: abs(item[0] - k))
        frames.append(
            {
                "p": positions[k].round(4).tolist(),
                "t": float(road.t[h.i]),
                "size": wh[k].round(3).tolist(),
                "rect": target[1],
            }
        )
    return {"kind": "cutout", "camera": track[0].cam, "frames": frames}


def fit(work: Path, keep_truck: bool = True):
    try:
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("use the rig extra for the traffic pass") from e
    viewer = work / "viewer"
    path = json.loads((viewer / "path.json").read_text())
    meta = json.loads((work / "meta.json").read_text())
    model = pc.Reconstruction(work / "sparse/0")
    road = Road(path, np.array([p.xyz for p in model.points3D.values()]))
    output = viewer / "traffic.json"
    old = json.loads(output.read_text()) if keep_truck and output.exists() else {}
    tracks = [v for v in old.get("tracks", []) if v["kind"] == "boxTruck"]
    leader = {round(a["t"] * meta["fps"]): np.array(a["p"]) for v in tracks for a in v["frames"]}
    atlas = Atlas(viewer)
    all_tracks = []
    breaks = set()
    poses = meta.get("poseIndices")
    if meta.get("holdFrom") or poses:
        from .hw4 import CLOCK

        source = json.loads((work / CLOCK).read_text())
        samples = source.get("sampleIndices", range(0, len(source["frames"]), source["step"]))
        seq = np.array([source["frames"][i]["seq"] for i in samples])
        # Do not estimate vehicle movement across a pause in the recording.
        breaks = set(np.flatnonzero(np.diff(seq) > np.diff(samples)) + 1)
    for cam in meta["cams"]:
        dets = json.loads((work / f"instances/{cam}/detections.json").read_text())
        batches = []
        for idx in range(len(road.t)):
            pose = poses[idx] if poses else min(idx, meta.get("holdFrom", len(road.t)) - 1)
            im = model.find_image_with_name(f"{cam}/{pose:05d}.jpg")
            lead = None
            if idx in leader and cam == "front":
                pt = leader[idx] + 1.8 * road.up / road.mpu
                lead = im.camera.img_from_cam(im.cam_from_world() * pt)
            hits = lift(im, idx, dets[f"{idx:05d}"], road, lead)
            batches.append(hits)
        all_tracks.extend(link(batches, road.mpu, meta["fps"], breaks))
    # Prefer strong long tracks when two cameras see the same road user.
    taken = {}
    for track in sorted(all_tracks, key=lambda tr: -sum(h.obj["score"] for h in tr)):
        duplicate = sum(any(np.linalg.norm(p - h.pos) * road.mpu < 2.8 for p in taken.get(h.i, ())) for h in track)
        if duplicate > 0.35 * len(track):
            continue
        record = anchored(track, road, atlas, work)
        if record:
            tracks.append(record)
            for h in track:
                taken.setdefault(h.i, []).append(h.pos)
    atlas.flush()
    tmp = viewer / "traffic.tmp"
    tmp.write_text(json.dumps({"tracks": tracks, "pages": atlas.pages, "sheet": SHEET}, allow_nan=False))
    tmp.replace(output)
    print(
        f"{len(tracks)} tracks, {sum(len(t['frames']) for t in tracks)} observations, {len(atlas.pages)} texture sheets"
    )
    return tracks


if __name__ == "__main__":
    import signal
    import sys

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    fit(Path(sys.argv[1]), keep_truck=False)
