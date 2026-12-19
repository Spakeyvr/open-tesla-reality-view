"""Continue a measured truck through camera handoffs with a small set of lane observations.

A key is [seconds, rear bumper distance along the road from the moving camera, lane
offset right], in metres. Only use this for an explicitly identified vehicle. A
silhouette facing the chase camera would appear to rotate as that vehicle passes.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from . import boxtruck
from .road import Road, unit


def motion(road: Road, keys):
    data = np.asarray(keys, float)
    if (
        data.ndim != 2
        or data.shape[1] != 3
        or len(data) < 2
        or not np.isfinite(data).all()
        or np.any(np.diff(data[:, 0]) <= 0)
    ):
        raise SystemExit("use ordered truck observations in seconds, forward metres, right metres")
    mask = (road.t >= data[0, 0]) & (road.t <= data[-1, 0])
    t = road.t[mask]
    if len(t) < 2:
        raise SystemExit("passing observations do not cover this camera window")
    gap, side = PchipInterpolator(data[:, 0], data[:, 1:])(t).T
    s = road.s[mask] + gap
    p = road.xyz(s, side)
    tangent = unit(np.cross(road.up, road.axis(np.clip(s, 0, road.length))))
    # In a lane change the path of the camera differs from that of the truck.
    # Estimate heading from its world motion. Use the road tangent at low speed.
    velocity = gaussian_filter1d(np.gradient(p, t, axis=0), 2.5, axis=0, mode="nearest") * road.mpu
    velocity -= np.outer(velocity @ road.up, road.up)
    ratio = np.clip(((velocity * tangent).sum(-1) - 1) / 3, 0, 1)[:, None]
    f = unit(ratio * unit(velocity) + (1 - ratio) * tangent)
    frames = [
        {"t": float(time), "p": pos.round(5).tolist(), "f": axis.round(6).tolist()}
        for time, pos, axis in zip(t, p, f, strict=True)
    ]
    return frames, t, s, side


def same_truck(track, road, times, s, side, length):
    """Deduplicate tall, co-moving silhouettes only. Leave adjacent passenger cars intact."""
    if track["kind"] != "cutout":
        return False
    frames = track["frames"]
    if np.median([f["size"][1] for f in frames]) < 1.94:
        return False
    t = np.array([f["t"] for f in frames])
    where, d, _ = road.local(np.asarray([f["p"] for f in frames]))
    gap = where - np.interp(t, times, s)
    lateral = d - np.interp(t, times, side)
    # Different cameras may see any point between the rear panel and the front bumper.
    ok = (t >= times[0] - 0.001) & (t <= times[-1] + 0.001) & (np.abs(lateral) < 2.1)
    return bool(np.mean(ok & (gap > -5) & (gap < length + 8)) >= 0.65)


def build(work: Path, config: Path):
    try:
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("install the rig extra for the traffic pass") from e
    doc = json.loads(config.read_text())

    def sibling(name):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name == work.name:
            raise SystemExit("choose a separate local source for the fitted truck")
        return work.parent / name

    reference = sibling(doc["source"]) / "viewer"
    src = json.loads((reference / "traffic.json").read_text())
    trucks = [track for track in src["tracks"] if track["kind"] == "boxTruck"]
    if len(trucks) != 1:
        raise SystemExit("the source run must have one measured box truck")
    cfg = doc["segments"].get(work.name)
    path = json.loads((work / "viewer/path.json").read_text())
    if not cfg or cfg["samples"] != len(path["frames"]):
        raise SystemExit("the passing annotations do not match this run")
    model = pc.Reconstruction(work / "sparse/0")
    road = Road(path, np.array([p.xyz for p in model.points3D.values()]))
    frames, t, s, d = motion(road, cfg["keys"])
    truck = {k: v for k, v in trucks[0].items() if k not in ("fit", "frames")}
    truck.update(frames=frames, motion="annotated")
    out = work / "viewer/traffic.json"
    traffic = json.loads(out.read_text())
    if any(v["kind"] == "boxTruck" and v.get("motion") != "annotated" for v in traffic["tracks"]):
        raise SystemExit("keep the original measured truck in its own run")
    tracks = [v for v in traffic["tracks"] if v["kind"] != "boxTruck"]
    keep = [v for v in tracks if not same_truck(v, road, t, s, d, truck["boxLength"] + 2.1)]
    traffic["tracks"] = [truck, *keep]
    folder = out.parent / "traffic"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(reference / "traffic/rear.png", folder / "rear.png")
    if panel := doc.get("side"):
        src = work if panel["run"] == work.name else sibling(panel["run"])
        boxtruck.reference(
            {**truck, "side": panel, "imageSize": panel["imageSize"]}, "side", src, folder, panel["imageSize"]
        )
    else:
        shutil.copyfile(reference / "traffic/side.png", folder / "side.png")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(traffic, allow_nan=False, separators=(",", ":")))
    tmp.replace(out)
    print(f"Followed passing truck at {len(t)} times across {len(tracks) - len(keep)} camera tracks.")
