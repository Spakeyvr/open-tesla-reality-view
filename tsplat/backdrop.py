"""Reproject distant static camera detail into a calibrated chase view.

Depth Anything gives a relative inverse depth per pixel. Anchor each exposure to
the triangulated scene independently, then build a small metric grid. This pass
never inserts extra Gaussians or invents pixels for occluders.
"""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from . import densify


def grade(x, a, b):
    """Smooth transition from zero to one between a and b."""
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def align_depth(view, pinhole, xyz, prediction, mpu):
    """Scale a network output to metric inverse depth. Reject a weak or inverted fit."""
    w, h, fx, fy, cx, cy = pinhole
    known = [xyz[k] for k in view.pid if k in xyz]
    if len(known) < 12:
        return None
    local = np.asarray(known) @ view.R.T + view.t
    z = local[:, 2]
    u = cx + fx * local[:, 0] / np.maximum(z, 1e-6)
    v = cy + fy * local[:, 1] / np.maximum(z, 1e-6)
    valid = (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1) & (z * mpu > 3) & (z * mpu < 220)
    if np.count_nonzero(valid) < 12:
        return None
    relative = ndimage.map_coordinates(prediction, [v[valid] - 0.5, u[valid] - 0.5], order=1)
    target = 1 / (z[valid] * mpu)
    fit = densify.fit_inverse_depth(relative, target)
    if fit is None:
        return None
    scale, bias = fit
    residual = np.abs(relative * scale + bias - target)
    support = np.count_nonzero(residual < np.maximum(0.18 * target, 0.0025))
    if support < max(8, 0.25 * len(target)):
        return None
    return prediction * scale + bias


def grid(inv, valid, rect, cam, mpu, focal):
    """Regularise the depth grid and reject textures that would stretch across an occlusion."""
    left, t, right, bottom = rect
    cols, rows = (101, 45) if cam == "front" else (51, 41)
    area = inv[t:bottom, left:right]
    weights = valid[t:bottom, left:right].astype(np.float32)

    def reduce(x):
        atlas = Image.fromarray(x.astype(np.float32)).resize((cols, rows), Image.Resampling.BILINEAR)
        return ndimage.gaussian_filter(np.asarray(atlas), (3.4, 2.4))

    support = reduce(weights)
    # Interpolate through excluded foreground using static observations only.
    small = (reduce(np.clip(area, 1 / 170, 1 / 18) * weights) + 0.00015) / (support + 0.01)
    # A translated virtual camera turns depth steps into folds. Limit the depth
    # derivative and use the original splat wherever that changes parallax.
    dy, dx = np.gradient(small)
    magnification = focal * 3 * np.hypot(dy * (rows - 1) / area.shape[0], dx * (cols - 1) / area.shape[1])
    softness = grade(magnification, 0.6, 0.16) * grade(support, 0.09, 0.47)
    recon = np.asarray(Image.fromarray(small).resize(area.shape[::-1], Image.Resampling.BILINEAR))
    confidence = np.asarray(Image.fromarray(softness).resize(area.shape[::-1], Image.Resampling.BILINEAR))
    confidence = confidence * grade(np.abs(area - recon) * focal * 3, 23, 6)
    depth = 1 / small
    cm = np.clip(np.round(depth * 100 / mpu), 1, 65535).astype("<u2")
    return [cols, rows], base64.b64encode(cm.tobytes()).decode("ascii"), confidence


def tile(folder, dense, cam, view, pinhole, xyz, infer, mpu):
    w, h, fx, fy, cx, cy = pinhole
    stem = Path(view.name).stem
    with Image.open(dense / "images" / view.name) as src:
        photo = src.convert("RGB")
    if photo.size != (w, h):
        return None
    keep = densify._mask(dense / "images" / "masks" / (stem + ".png"), photo.size, False)
    sky = densify._mask(dense / "sky" / (stem + ".png"), photo.size, False)
    if not keep.any():
        return None
    inv = align_depth(view, pinhole, xyz, infer(photo), mpu)
    if inv is None:
        return None
    # Limit the mesh to the horizon, upper buildings and trees in front of the chase camera.
    left = round(w * 0.41) if cam == "left_pillar" else 0
    right = round(w * 0.59) if cam == "right_pillar" else w
    bottom = min(h, round(cy + 0.145 * fy))
    bounds = (left, 0, right, bottom)
    static = keep & ~sky
    dims, depth, confidence = grid(inv, static, bounds, cam, mpu, fx)
    x = (np.arange(left, right, dtype=np.float32)[None, :] - left) / (right - left)
    y = np.arange(bottom, dtype=np.float32)[:, None] / bottom
    valid = (confidence * static[:bottom, left:right] * 255).astype("uint8")
    soft = Image.fromarray(valid).filter(ImageFilter.GaussianBlur(5))
    alpha = np.asarray(soft, dtype=np.float32) / 255 * static[:bottom, left:right]
    alpha *= grade(x, 0, 0.13) * grade(1 - x, 0, 0.13) * grade(y, 0.04, 0.28)
    alpha *= grade(1 - y, 0, 0.23) * grade(inv[:bottom, left:right], 1 / 17, 1 / 30)
    if cam != "front":
        # Trees close to a pillar pass quickly. Avoid stretching their near edges.
        alpha *= 0.74 * grade(x if cam == "left_pillar" else 1 - x, 0, 0.49)
    crop = photo.crop(bounds)
    crop.putalpha(Image.fromarray(np.rint(alpha * 255).astype("uint8")))
    crop.save(folder / (stem + ".webp"), quality=92, method=3)
    return {
        "map": f"backdrop/{stem}.webp",
        "c": view.centre.round(6).tolist(),
        "R": view.R.round(8).ravel().tolist(),
        "frustum": [(left - cx) / fx, -cy / fy, (right - cx) / fx, (bottom - cy) / fy],
        "dims": dims,
        "depth": depth,
    }


def select_indices(positions, mpu, stride):
    """Static texture views indexed by distance so a long stop never cycles exposures."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))] * mpu
    last = -np.inf
    for i in range(0, len(s), stride):
        if s[i] - last >= 1.25:
            yield i, float(s[i])
            last = s[i]


def build(work: Path, stride: int = 1, *, front_only: bool = False, wide: bool = False):
    if not 1 <= stride <= 12:
        raise SystemExit("use a stride from 1 to 12")
    dense = work / "dense_base"
    viewer = work / "viewer"
    if not (dense / "sparse" / "images.txt").is_file() or not (dense / "images" / "masks").is_dir():
        raise SystemExit("calibrate a segmented window before building the backdrop")
    path = json.loads((viewer / "path.json").read_text())
    mpu = path["metresPerUnit"]
    positions = np.array([a["p"] for a in path["frames"]])
    selected = list(select_indices(positions, mpu, stride))
    cams, views, pts = densify.read_model(dense / "sparse")
    by_name = {Path(v.name).stem: v for v in views}
    infer = densify.DepthModel()
    metadata = {}
    with tempfile.TemporaryDirectory(dir=viewer) as tmp:
        folder = Path(tmp)
        for cam in ["front"] if front_only else ["front", "left_pillar", "right_pillar"]:
            frames = []
            for i, s in selected:
                view = by_name.get(f"{cam}_{i:05d}")
                if view is None:
                    continue
                hit = tile(folder, dense, cam, view, cams[view.cam], pts, infer, mpu)
                if hit:
                    frames.append({"s": round(s, 4), "t": path["frames"][i]["t"], **hit})
            print(f"{cam} depth anchored for {len(frames)} of {len(selected)} exposures", flush=True)
            if frames:
                metadata[cam] = frames
        if not metadata:
            raise SystemExit("no views with enough depth support")
        if wide:
            from . import horizon

            horizon.extend(dense, folder, metadata, path)
        manifest = folder / "backdrop.json"
        manifest.write_text(json.dumps(metadata, allow_nan=False, separators=(",", ":")))
        dest = viewer / "backdrop"
        dest.mkdir(exist_ok=True)
        for f in folder.glob("*.webp"):
            f.replace(dest / f.name)
        manifest.replace(viewer / manifest.name)
    return metadata
