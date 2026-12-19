"""Triangulate signal heads and reuse photographed states at annotated exposure numbers."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import hw4
from .road import unit


def triangulate(centres, rays, anchor):
    """Fit the depth along the most reliable ray using all other calibrated observations."""
    rays = unit(np.asarray(rays, float))
    c = np.asarray(centres, float)
    diff = c - c[anchor]
    # Orthogonal projection into the plane normal to each viewing direction.
    a = rays[anchor] - rays * (rays @ rays[anchor])[:, None]
    b = diff - rays * (diff * rays).sum(axis=1)[:, None]
    den = np.sum(a * a)
    if den < 1e-5:
        raise ValueError("the panel needs views from different angles")
    depth = np.sum(a * b) / den
    p = c[anchor] + depth * rays[anchor]
    if not np.isfinite(p).all() or np.any(((p - c) * rays).sum(axis=1) <= 0):
        raise ValueError("panel lies behind a camera")
    return p


def landmark(views, pixel, anchor):
    rays = []
    for view, xy in zip(views, pixel, strict=True):
        pt = view.camera.cam_from_img(xy)
        if pt is None:
            raise SystemExit("invalid signal centre")
        rays.append(np.r_[pt, 1] @ view.cam_from_world().rotation.matrix())
    centres = np.stack([view.projection_center() for view in views])
    p = triangulate(centres, rays, anchor)
    errors = [
        np.linalg.norm(view.camera.img_from_cam(view.cam_from_world() * p) - pt)
        for view, pt in zip(views, pixel, strict=True)
    ]
    residual = float(np.median(errors))
    if not np.isfinite(residual) or residual > 6:
        raise SystemExit("signal marks disagree across views")
    return p, residual


def layout(views, pixel, anchor, box, scale, up):
    p, residual = landmark(views, pixel, anchor)
    main = views[anchor]
    f = main.cam_from_world().rotation.matrix()[2]
    right = unit(np.cross(f, up))
    normal = unit(np.cross(up, right))
    x0, y0, x1, y1 = box
    w, h = np.array([x1 - x0, y1 - y0]) / scale
    size = np.array([w, h]) * np.linalg.norm(p - main.projection_center()) / main.camera.params[0]
    return {
        "p": p.round(6).tolist(),
        "f": (-normal).round(6).tolist(),
        "size": size.round(5).tolist(),
        "medianErrorPx": round(residual, 3),
    }


def crop(data, row, box, size):
    import cv2

    if not hw4.STAMP.fullmatch(row["stamp"]) or row["index"] < 0:
        raise SystemExit("invalid front camera exposure")
    src = data / "RecentClips" / (row["stamp"] + "-front.mp4")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise SystemExit("signal crop extends beyond front image")
    cap = cv2.VideoCapture(str(src))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, row["index"])
        ok, frame = cap.read()
        if not ok or list(frame.shape[1::-1]) != size or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != row["index"] + 1:
            raise SystemExit("could not read the recorded light")
        return Image.fromarray(frame[y0:y1, x0:x1, ::-1])
    finally:
        cap.release()


def anchor_beam(frame, positions, mpu, extension=(0, 0)):
    """Constrain the depth of a narrow, measured signal gantry against the sky.

    Monocular depth tends to put thin poles close to infinity. A high camera
    then sees a second row of lights above the actual intersection.
    """
    local = (positions - np.array(frame["c"])) @ np.array(frame["R"]).reshape(3, 3).T
    if len(positions) < 2 or np.min(local[:, 2]) * mpu < 12:
        return None
    a, b, c, d = frame["frustum"]
    cols, rows = frame["dims"]
    x, y = np.meshgrid(np.linspace(a, c, cols), np.linspace(b, d, rows))
    u, v = (local[:, :2] / local[:, 2:]).T
    order = np.argsort(u)
    if np.ptp(u) < 1e-5:
        return None
    z = np.interp(x, u[order], local[order, 2])
    dv = np.abs(y - np.interp(x, u[order], v[order])) * z * mpu
    dx = np.maximum((np.min(u) - x) * z * mpu - extension[0], (x - np.max(u)) * z * mpu - extension[1])
    weight = np.clip((3.1 - dv) / 1.8, 0, 1) * np.clip((5 - dx) / 2.75, 0, 1)
    if not np.any(weight):
        return None
    old = np.frombuffer(base64.b64decode(frame["depth"]), "<u2").reshape(rows, cols)
    corrected = np.clip(np.round((1 - weight) * old + weight * z * 100), 1, 65535).astype("<u2")
    return base64.b64encode(corrected.tobytes()).decode("ascii")


def observations(model, poses, group, size):
    """Look up one set of marks on a single rigid signal support."""
    frames = [row[0] for row in group["centres"]]
    if len(set(frames)) < 2 or any(i < 0 or i >= len(poses) for i in frames) or group["anchor"] not in frames:
        raise SystemExit("invalid calibrated signal samples")
    views = [model.find_image_with_name(f"front/{poses[i]:05d}.jpg") for i in frames]
    if any(v is None or [v.camera.width, v.camera.height] != size for v in views):
        raise SystemExit("signal image dimensions disagree with the calibrated poses")
    columns = len(group["centres"][0]) - 1
    if columns < 2 or columns % 2 or any(len(row) != columns + 1 for row in group["centres"]):
        raise SystemExit("expected one pixel pair per marked point in every view")
    pixels = np.array([row[1:] for row in group["centres"]], float).reshape(len(views), -1, 2)
    if not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels >= size):
        raise SystemExit("signal marks must be inside the calibrated front image")
    return views, frames.index(group["anchor"]), pixels


def beam_depth(frame, beams, mpu):
    """Apply constraints from the distant and near supports, keeping the original grid intact."""
    corrected = None
    for points, extension in beams:
        new = anchor_beam(frame, points, mpu, extension)
        if new is not None:
            frame = {**frame, "depth": new}
            corrected = new
    return corrected


def build(work: Path, data: Path, annotations: Path):
    try:
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("install the rig extra to triangulate signal heads") from e
    cfg = json.loads(annotations.read_text())
    meta = json.loads((work / "meta.json").read_text())
    local = json.loads((work / hw4.CLOCK).read_text())
    rows = local["frames"]
    clock = json.loads((data / hw4.CLOCK).read_text())
    start = next((k for k, row in enumerate(clock["frames"]) if row["seq"] == rows[0]["seq"]), None)
    if start is None or rows != clock["frames"][start : start + len(rows)] or local["fps"] != clock["fps"]:
        raise SystemExit("these signal annotations require the original synchronized recording")
    path = json.loads((work / "viewer/path.json").read_text())
    if len(path["frames"]) != cfg["samples"]:
        raise SystemExit("these panel observations belong to another scene")
    out = work / "viewer/traffic.json"
    if not out.exists():
        raise SystemExit("run the traffic pass before adding signal heads")
    doc = json.loads(out.read_text())
    model = pc.Reconstruction(work / "sparse/0")
    poses = meta.get("poseIndices", range(cfg["samples"]))
    views, anchor, pixels = observations(model, poses, cfg, cfg["imageSize"])
    if pixels.shape[1] != len(cfg["panels"]):
        raise SystemExit("provide one set of observations per signal head")
    scale = np.array(cfg["sourceSize"]) / cfg["imageSize"]
    up = unit(np.array(path["up"]))
    panels = []
    for i, spec in enumerate(cfg["panels"]):
        item = layout(views, pixels[:, i], anchor, spec["box"], scale, up)
        states = []
        previous = -1
        for phase in spec["changes"]:
            at, src = phase["at"], phase["source"]
            if not (0 <= src < len(rows) and previous < at < len(rows) and (states or at == 0)):
                raise SystemExit("signal changes must begin at zero and follow the recording order")
            region = phase.get("box", spec["box"])
            image = crop(data, rows[src], region, cfg["sourceSize"])
            file = f"traffic/panel-{i:02d}-{src:06d}.png"
            image.save(work / "viewer" / file)
            states.append({"at": at, "map": file})
            previous = at
        if not states:
            raise SystemExit("missing signal photos")
        panels.append({**item, "states": states})
        print(f"{spec['label']} from {len(views)} views, median {item['medianErrorPx']} px, {len(states)} states")
    doc["signals"] = {"fps": local["fps"], "panels": panels}
    bg = work / "viewer/backdrop.json"
    if bg.exists():
        # Preserve the original depth and commit the override with the signals.
        beams = [(np.array([p["p"] for p in panels]), cfg.get("overhang", (0, 0)))]
        for group in cfg.get("crossbars", ()):
            views, anchor, pixels = observations(model, poses, group, cfg["imageSize"])
            if pixels.shape[1] < 2:
                raise SystemExit("an additional support needs at least two landmarks")
            points = [landmark(views, marks, anchor)[0].round(6) for marks in pixels.transpose(1, 0, 2)]
            beams.append((np.array(points), group.get("overhang", (0, 0))))
        doc["signals"]["depth"] = {
            f["map"]: corrected
            for f in json.loads(bg.read_text()).get("front", [])
            if (corrected := beam_depth(f, beams, path["metresPerUnit"])) is not None
        }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")))
    tmp.replace(out)
