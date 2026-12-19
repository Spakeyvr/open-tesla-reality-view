"""Widen the textured horizon using overlapping views along the solved route.

The vertical baseline to the raised chase camera is typically a few metres.
Smooth inverse depth near tree lines, taper to the local ground plane, and let
the road mesh and original splats supply nearer detail. Masked pixels stay empty.
"""

from __future__ import annotations

import base64
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .backdrop import grade
from .road import unit


def local_surface(path, s, positions, up, frame):
    """Estimate grade over several poses so a bridge crest does not inherit a flat horizon."""
    index = min(int(np.searchsorted(s, frame["s"])), len(s) - 1)
    left, right = np.clip(np.searchsorted(s, [frame["s"] - 14, frame["s"] + 14]), 0, len(s) - 1)
    tangent = unit(positions[right] - positions[left])
    vertical = unit(up - tangent * (tangent @ up))
    height = path["camHeight"] + (np.asarray(frame["c"]) - positions[index]) @ vertical * path["metresPerUnit"]
    return vertical, np.clip(height, 0.9, 2.3)


def regularize(frame, camera, sky, up, height, mpu):
    """Combine the measured metric grid with a local skyline estimate and ground intercept."""
    import cv2

    cols, rows = frame["dims"]
    x0, y0, x1, y1 = frame["frustum"]
    x, y = np.meshgrid(np.linspace(x0, x1, cols), np.linspace(y0, y1, rows))
    axis = np.asarray(frame["R"]).reshape(3, 3) @ up
    vertical = axis[2] + axis[0] * x + axis[1] * y
    old = np.frombuffer(base64.b64decode(frame["depth"]), "<u2").reshape(rows, cols) * 0.01 * mpu
    inv = 1 / np.maximum(old, 1)
    cover = cv2.resize(sky, (cols, rows), interpolation=cv2.INTER_AREA)
    above = grade(cv2.GaussianBlur(cover, (0, 0), 1.25), 0.29, 0.95) * grade(vertical, -0.03, 0.026)
    if camera == "front":
        # At the outer edge, a small forward translation causes large changes
        # of bearing. Limit the influence of unreliable far-away depths there.
        side = grade(np.abs(x), 0.14, 0.42)
        inv += 0.45 * side * np.maximum(0, np.abs(x) / 24 - inv)
    else:
        inv = np.maximum(inv, 1 / 74)
    weight = np.exp(-((vertical / 0.057) ** 2)) * (1 - 0.9 * cover)
    band = (np.sum(np.clip(inv, 1 / 160, 1 / 25) * weight, axis=0) + 0.017 * 1.6) / (np.sum(weight, axis=0) + 1.6)
    band = cv2.GaussianBlur(band[None, :], (0, 0), 3.7)
    inv = 0.56 * inv + 0.44 * band
    inv = inv * (1 - 0.46 * above) + 0.46 * above / 120
    inv += grade(-vertical, 0.02, 0.095) * np.maximum(0, -vertical / height - inv)
    # Bound upward folds caused by a foliage edge at a much smaller depth.
    inv = np.maximum.accumulate(inv + 0.04 * y, axis=0) - 0.04 * y
    inv = cv2.GaussianBlur(inv, (3, 3), 0.65)
    depth = np.clip(np.round(100 / mpu / np.maximum(inv, 0.002)), 1, 65535).astype("<u2")
    frame["depth"] = base64.b64encode(depth.tobytes()).decode("ascii")
    return inv.astype("f")


def alpha(keep, inv, camera, strength):
    import cv2

    h, w = keep.shape
    x = np.arange(w, dtype="f")[None, :] / w
    y = np.arange(h, dtype="f")[:, None] / h
    mask = keep * grade(cv2.GaussianBlur(keep, (0, 0), 6), 0.14, 0.91)
    mask *= grade(x, 0, 0.057) * grade(1 - x, 0, 0.057) * grade(y, 0.01, 0.095) * grade(1 - y, 0, 0.15)
    if camera != "front":
        mask *= grade(x if camera == "left_pillar" else 1 - x, 0.08, 0.29) * 0.93
    field = cv2.resize(inv, (w, h))
    mask *= grade(field, 1 / 13, 1 / 25)
    # On a slow turn, close vertical objects can cross a camera seam quickly.
    # Narrow the textured region and rely more on static multi-view geometry.
    if strength < 1:
        nearby = grade(field, 1 / 16, 1 / 30) if camera == "front" else 0.6 * grade(field, 1 / 22, 1 / 43)
        mask *= strength + (1 - strength) * nearby * grade(y, 0.01, 0.16)
    return np.clip(mask * 255, 0, 255).astype("uint8")


def match_sky(image, sky, frame, up, reference):
    """Reduce lens tint at seams without replacing clouds, wires or tree silhouettes.

    The windscreen darkens the front image near its upper edge. Estimate only
    the broad colour bias, using a common horizon sample from this same scene.
    Input is OpenCV BGR. The sky reference in path.json is normalized RGB.
    """
    import cv2

    if reference is None:
        return image
    h, w = sky.shape
    cols, rows = 72, 36
    bgr = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA).astype("f")
    prior = cv2.resize(sky.astype("f"), (cols, rows), interpolation=cv2.INTER_AREA)
    axis = np.asarray(frame["R"]).reshape(3, 3) @ up
    x0, y0, x1, y1 = frame["frustum"]
    horizontal = np.linspace(x0, x1, cols)[None, :]
    vertical = np.linspace(y0, y1, rows)[:, None]
    elevation = (axis[2] + horizontal * axis[0] + vertical * axis[1]).astype("f")
    # A tinted strip near the top can fall outside the sky mask. Include
    # bright, low-chroma observations only well above the local horizon.
    low = bgr.min(axis=-1)
    bright = grade(low, 63, 109) * grade(bgr.max(axis=-1) - low, 68, 31)
    weight = np.maximum(prior, bright * grade(elevation, 0.02, 0.095)) * grade(elevation, -0.029, 0.026)
    mass = cv2.GaussianBlur(weight, (0, 0), 3.7)
    if mass.max() < 0.12:
        return image
    mean = cv2.GaussianBlur(bgr * weight[:, :, None], (0, 0), 3.7) / np.maximum(0.001, mass[:, :, None])
    target = np.asarray(reference, dtype="f")[None, None, ::-1] * 255
    shift = np.clip(target - mean, -35, 35)
    confidence = grade(mass, 0.04, 0.5) * np.minimum(1, weight * 1.22) * 0.82
    delta = cv2.resize(shift * confidence[:, :, None], (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.round(image.astype("f") + delta), 0, 255).astype("uint8")


def extend(dense: Path, folder: Path, metadata, path, *, sizes_from=None):
    """Rebuild only the textures in a staging folder. Keep the depth inference and camera poses."""
    import cv2

    mpu = path["metresPerUnit"]
    up = unit(np.array(path["up"], float))
    positions = np.array([p["p"] for p in path["frames"]], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))] * mpu
    strength = float(grade(s[-1] / max(path["dur"], 0.01), 12, 22))
    source = folder if sizes_from is None else sizes_from

    def layer(item):
        cam, frame = item
        file = Path(frame["map"])
        if cam not in ("front", "left_pillar", "right_pillar") or not re.fullmatch(cam + r"_\d+\.webp", file.name):
            raise ValueError("unexpected source for the horizon")
        stem = file.stem
        with Image.open(source / file.name) as tex:
            w, h = tex.size
        img = cv2.imread(str(dense / f"images/{cam}/{stem}.jpg"))
        if img is None or h > img.shape[0] or w > img.shape[1]:
            raise ValueError(f"missing or incompatible source for {stem}")
        left = img.shape[1] - w if cam == "left_pillar" else 0
        rect = np.s_[:h, left : left + w]

        def mask(name):
            frame_mask = cv2.imread(str(name), cv2.IMREAD_GRAYSCALE)
            if frame_mask is None or frame_mask.shape != img.shape[:2]:
                raise ValueError(f"missing or incompatible mask for {stem}")
            return (frame_mask[rect] > 245).astype("f")

        keep = mask(dense / f"images/masks/{stem}.png")
        sky = mask(dense / f"sky/{stem}.png")
        local_up, height = local_surface(path, s, positions, up, frame)
        inv = regularize(frame, cam, sky, local_up, height, mpu)
        coverage = alpha(keep, inv, cam, strength)
        colour = match_sky(img[rect], sky, frame, up, (path.get("sky") or {}).get("horizon"))
        rgba = np.dstack((colour, coverage))
        if not cv2.imwrite(str(folder / file.name), rgba, [cv2.IMWRITE_WEBP_QUALITY, 92]):
            raise OSError(f"could not write {stem}")
        # Look back for a wider front-camera footprint. Pillar cameras see
        # the same scenery from a point slightly farther along the route.
        frame["offset"] = round(-7 * strength if cam == "front" else 1.5 + 5 * strength, 3)
        frame["fill"] = round(-8 - 9 * strength if cam == "front" else 7 + 8 * strength, 3)

    pool = ThreadPoolExecutor(max_workers=4)
    try:
        for _ in pool.map(layer, [(cam, f) for cam, views in metadata.items() for f in views]):
            pass
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return metadata
