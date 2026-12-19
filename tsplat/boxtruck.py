"""Recover a moving box truck from one annotated rear face and the calibrated front camera.

A planar feature template identifies the same vehicle through the turn, including partial
crops. Fit a low-acceleration ground trajectory and heading to all the observations together.
The dimensions are explicit assumptions, so the resulting ranges are estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from .road import Road, unit


def reference(config, face, work, output, size):
    import cv2

    spec = config[face]
    points = np.float32(spec["points"]) * (np.array(size) / config["imageSize"])
    if points.shape != (4, 2) or not np.isfinite(points).all() or int(spec["frame"]) < 0:
        raise ValueError(f"invalid {face} reference")
    path = work / "images/front" / f"{int(spec['frame']):05d}.jpg"
    src = cv2.imread(str(path))
    if src is None or tuple(src.shape[1::-1]) != tuple(size):
        raise ValueError(f"no matching frame for the {face} reference")
    aspect = config["width" if face == "rear" else "boxLength"] / (config["height"] - config["sill"])
    h = 320
    w = round(h * aspect)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    tex = cv2.warpPerspective(src, cv2.getPerspectiveTransform(points.astype("f"), dst), (w, h))
    if not cv2.imwrite(str(output / f"{face}.png"), tex):
        raise OSError("could not save the truck texture")
    return points.astype("f")


def match_faces(work, ref_idx, ref, n):
    import cv2

    dets = json.loads((work / "instances/front/detections.json").read_text())
    sift = cv2.SIFT_create(contrastThreshold=0.012, edgeThreshold=14)
    matcher = cv2.BFMatcher()

    def features(i, obj=None):
        path = work / "images/front" / f"{i:05d}.jpg"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if obj is None:
            mask = np.zeros_like(img)
            cv2.fillConvexPoly(mask, ref.astype(np.int32), 255)
            x, y, w, h = cv2.boundingRect(mask)
        else:
            mask = (cv2.imread(str(work / f"instances/front/{i:05d}.png"), -1) == obj["id"]).astype("uint8")
            x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 25:
            return None, None
        crop = img[y : y + h, x : x + w]
        m = mask[y : y + h, x : x + w]
        pts, desc = sift.detectAndCompute(
            cv2.resize(crop, None, fx=2, fy=2), cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        )
        if desc is None or len(desc) < 6:
            return None, None
        pts = (np.float32([q.pt for q in pts]) - 0.5) / 2 + [x, y]
        return pts, desc

    base, desc = features(ref_idx)
    if base is None or len(desc) < 12:
        raise ValueError("the reference face has too little texture")
    observations = np.full((n, 4, 2), np.nan)
    boxes = np.full((n, 4), np.nan)
    counts = np.zeros(n, int)
    for i in range(n):
        for obj in dets[f"{i:05d}"]:
            if obj["class"] not in ("truck", "bus", "car") or obj["box"][3] - obj["box"][1] < 36:
                continue
            pts, other = features(i, obj)
            if other is None:
                continue
            matches = [m for m, r in matcher.knnMatch(other, desc, k=2) if m.distance < 0.76 * r.distance]
            if len(matches) < 8:
                continue
            src = np.float32([base[m.trainIdx] for m in matches])
            dst = np.float32([pts[m.queryIdx] for m in matches])
            affine, ok = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=2.15)
            if affine is None or ok.sum() < 8 or ok.sum() <= counts[i] or np.linalg.det(affine[:, :2]) <= 0:
                continue
            quad = ref @ affine[:, :2].T + affine[:, 2]
            width = np.linalg.norm(quad[0] - quad[1])
            height = np.linalg.norm(quad[0] - quad[3])
            if not 0.5 * height < width < 1.6 * height or height < 26:
                continue
            observations[i] = quad
            counts[i] = ok.sum()
            boxes[i] = obj["box"]
    return observations, boxes, counts


def fit(road, images, observed, boxes, config):
    """Fit the rear bumper location in road coordinates and truck yaw in a fixed ground basis."""
    n = len(road.t)
    focal = images[0].camera
    width = focal.width
    centres = np.stack([im.projection_center() for im in images])
    rot = np.stack([im.cam_from_world().rotation.matrix() for im in images])
    valid = np.isfinite(observed).all(axis=(1, 2))
    good = np.flatnonzero(valid)
    if len(good) < max(5, n * 0.55) or np.max(np.diff(road.t[good])) > 1.5:
        raise ValueError("insufficient matches for the truck. Choose a shorter window or a clearer reference")
    top, base, w = config["height"], config["sill"], config["width"] / 2
    # Inverse angular height gives a first range, independent of lane position.
    rays = focal.cam_from_img(observed[valid].reshape(-1, 2)).reshape(-1, 4, 2)
    height = np.mean(np.linalg.norm(rays[:, :2] - rays[:, [3, 2]], axis=2), axis=1)
    ray = np.c_[rays.mean(axis=1), np.ones(len(rays))]
    xyz = centres[valid] + np.einsum("ni,nij->nj", ray, rot[valid]) * ((top - base) / height / road.mpu)[:, None]
    xyz -= road.up * (top + base) * 0.5 / road.mpu
    s, side, _ = road.local(xyz)
    times = road.t
    knots = np.linspace(times[0], times[-1], max(5, round((times[-1] - times[0]) * 2) + 1))
    basis = CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type="natural")(times)
    r0 = unit(road.axis(0))
    f0 = np.cross(road.up, r0)
    init_s = np.interp(knots, times[valid], s)
    init_d = np.interp(knots, times[valid], side)
    tangent = np.cross(road.up, unit(road.axis(np.clip(init_s, 0, road.length))))
    yaw = np.unwrap(np.arctan2(tangent @ r0, tangent @ f0))
    first = np.stack((init_s, init_d, yaw), axis=1)
    dims = np.array(
        [
            [-w, top, 0],
            [w, top, 0],
            [w, base, 0],
            [-w, base, 0],
            [-w, top, config["boxLength"]],
            [w, top, config["boxLength"]],
            [-w * 0.87, 1.3, config["boxLength"] + 1.9],
            [w * 0.87, 1.3, config["boxLength"] + 1.9],
        ]
    )
    fps = 1 / np.median(np.diff(times))

    def predict(values):
        along, off, angles = (basis @ values.reshape(-1, 3)).T
        p = road.xyz(along, off)
        f = np.outer(np.sin(angles), r0) + np.outer(np.cos(angles), f0)
        right = np.cross(f, road.up)
        points = (
            p[:, None, :]
            + (
                dims[None, :, 0:1] * right[:, None, :]
                + dims[None, :, 1:2] * road.up
                + dims[None, :, 2:3] * f[:, None, :]
            )
            / road.mpu
        )
        view = (points - centres[:, None, :]) @ rot.transpose(0, 2, 1)
        uv = focal.img_from_cam(view.reshape(-1, 3)).reshape(n, -1, 2)
        return p, f, right, uv, off, angles

    def objective(values):
        p, f, right, uv, off, angles = predict(values)
        centre_err = uv[valid, :4] - observed[valid]
        # Height comes from local road slope, which is less certain than lateral position.
        angle_err = centre_err - centre_err.mean(axis=1, keepdims=True)
        rear_axle = p * road.mpu + f * config["rearAxle"]
        speed = np.diff(rear_axle, axis=0) * fps
        slip = np.sum(speed * (right[:-1] + right[1:]) * 0.5, axis=1)
        edges = np.clip(np.c_[uv[:, :, 0].min(axis=1), uv[:, :, 0].max(axis=1)], 0, width)
        return np.concatenate(
            [
                (centre_err.mean(axis=1) / [1.9, 8.5]).ravel(),
                (angle_err / 3.6).ravel(),
                ((edges[valid] - boxes[valid][:, [0, 2]]) / 10).ravel(),
                np.diff(speed, axis=0).ravel() * fps / 2.5,
                slip / 0.24,
                np.diff(angles, 2) * fps**2 / 0.27,
                off / 1.8,
            ]
        )

    sol = least_squares(objective, first.ravel(), loss="soft_l1", f_scale=2, max_nfev=40, ftol=3e-5)
    p, f, _, uv, _, _ = predict(sol.x)
    errors = np.linalg.norm((observed[valid] - uv[valid, :4]).mean(axis=1), axis=1)
    stats = {
        "observedFrames": int(valid.sum()),
        "totalFrames": n,
        "centreResidualMedianPx": round(float(np.median(errors)), 2),
        "centreResidualP95Px": round(float(np.percentile(errors, 95)), 2),
    }
    frames = [
        {"t": float(times[i]), "p": p[i].round(5).tolist(), "f": f[i].round(5).tolist()}
        for i in range(good[0], good[-1] + 1)
    ]
    return frames, stats, uv


def build(work: Path, reference_file: Path):
    try:
        import cv2
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("box-truck tracking needs the rig and movers extras") from e
    cv2.setNumThreads(3)
    cv2.setRNGSeed(42)
    viewer = work / "viewer"
    path = json.loads((viewer / "path.json").read_text())
    meta = json.loads((work / "meta.json").read_text())
    config = json.loads(reference_file.read_text())
    if abs(config["sampleHz"] - meta["fps"]) > 1e-6 or not (work / "instances/front/detections.json").exists():
        raise SystemExit("the reference must match the sample rate and have corresponding front detections")
    if (
        not 0 < config["sill"] < config["height"] - 0.1
        or not 1 < config["width"] < 4
        or not 1 < config["boxLength"] < 16
    ):
        raise SystemExit("check truck dimensions")
    model = pc.Reconstruction(work / "sparse/0")
    road = Road(path, np.array([p.xyz for p in model.points3D.values()]))
    n = len(road.t)
    images = [model.find_image_with_name(f"front/{i:05d}.jpg") for i in range(n)]
    cam = images[0].camera
    output = viewer / "traffic"
    output.mkdir(exist_ok=True)
    try:
        ref = reference(config, "rear", work, output, (cam.width, cam.height))
        reference(config, "side", work, output, (cam.width, cam.height))
        obs, boxes, counts = match_faces(work, config["rear"]["frame"], ref, n)
        frames, stats, projected = fit(road, images, obs, boxes, config)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    stats["medianInliers"] = float(np.median(counts))
    truck = {key: config[key] for key in ("width", "height", "sill", "boxLength", "rearAxle")}
    truck.update({"kind": "boxTruck", "frames": frames, "fit": stats})
    doc = {"tracks": [truck]}
    (viewer / "traffic.json").write_text(json.dumps(doc, allow_nan=False))
    print("Moving truck", stats, flush=True)
    return projected
