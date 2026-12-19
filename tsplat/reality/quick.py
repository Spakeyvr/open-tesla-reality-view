"""Single-pass preparation for a time-bounded, multi-camera reconstruction.

Keep only one region in memory. Each decoder walks a camera once. Features,
matching masks, metric points and trainer pixels originate in that same pass.
No camera picture is used as a surface or a backdrop in the viewer.
"""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Event

import numpy as np

from . import bundle, contrast, detail, landmarks, seeding, survey
from .geometry import lenses
from .recording import CAMS, Reader


@dataclass
class Exposure:
    shot: survey.Shot
    pixels: np.ndarray
    mask: np.ndarray
    features: tuple | None
    sky: np.ndarray | None


def pinhole(name):
    """Preserve the calibrated horizontal field, spending most pixels on the chase direction."""
    old = survey.pinhole(name)
    if name == "front":
        w, h = 1664, 608
    elif name.endswith("_pillar"):
        w, h = 1056, 480
    elif name.endswith("_repeater"):
        w, h = 832, 416
    else:
        w, h = 736, 384
    return survey.Pinhole(w, h, old.focal * w / old.width)


def describe(bgr, mask, sift):
    import cv2

    h, w = mask.shape
    size = 552, round(552 * h / w)
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    usable = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) == 255
    valid = cv2.erode(usable.astype("uint8"), np.ones((3, 3), "uint8"))
    points, desc = sift.detectAndCompute(gray, valid)
    if desc is None or len(points) < 2:
        return None
    uv = (np.array([p.pt for p in points]) + 0.5) * np.divide([w, h], size) - 0.5
    return uv, np.sqrt(desc / np.maximum(1.0, desc.sum(axis=1, keepdims=True)))


def observe(name, lens, rec, motion, masks, support, origin, hz, stop):
    import cv2

    camera = pinhole(name)
    spacing = 3.25 if name == "front" else 3.8 if name.endswith("_pillar") else 5.2
    sift = cv2.SIFT_create(nfeatures=420, contrastThreshold=0.013)
    exposures = []
    size = None
    with Reader() as reader:
        for i, stream, j in survey.indices(rec, motion, support, name, hz, spacing):
            if stop.is_set():
                raise CancelledError
            if stream.size != size:
                size = stream.size
                rect = survey.Rectify(name, lens, size)
                uv, mv, good = detail.sampling(rect, camera)
                uv = cv2.convertMaps(uv, None, cv2.CV_16SC2)
                mv = cv2.convertMaps(mv, None, cv2.CV_16SC2)
            pic = cv2.remap(reader.frame(stream, j), *uv, cv2.INTER_LINEAR)
            raw = masks.paint(name, i, rect.mask_size)
            keep = cv2.remap(raw, *mv, cv2.INTER_LINEAR)
            keep[~good] = 0
            sky = survey.sky_mask(pic, keep)
            sample = pic[::7, ::7][sky[::7, ::7]]
            colour = np.median(sample, axis=0)[::-1] if len(sample) > 0.03 * sky.size / 49 else None
            # 232 is reserved for observed sky, never moving objects or out-of-lens pixels.
            keep[keep < 255] = 0
            keep[sky & (keep == 255)] = 232
            if np.count_nonzero(keep == 255) < 0.022 * keep.size:
                continue
            shot = replace(rect.pose(motion, i, origin), lens=camera)
            exposures.append(Exposure(shot, pic, keep, describe(pic, keep, sift), colour))
    return exposures


def align(frames, shots, pool):
    """Apply the same independent landmark validation as the full bundle fit."""
    import cv2

    if len(frames) < 10:
        return None
    rig = bundle._Rig.from_shots(shots)
    if len(rig.pivot) < 8 or rig.distance[-1] < 12.0:
        return None

    def match(pair):
        i, j = pair
        a, b = frames[i].features, frames[j].features
        if a is None or b is None:
            return None
        x, d = a
        y, e = b
        ratio = 0.80 if rig.camera[i] == rig.camera[j] else 0.76
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        ab = matcher.knnMatch(d, e, k=2)
        ba = matcher.knnMatch(e, d, k=2)
        mutual = [
            (u.queryIdx, u.trainIdx)
            for u, v in ab
            if u.distance < ratio * v.distance
            and ba[u.trainIdx][0].trainIdx == u.queryIdx
            and u.distance < ratio * ba[u.trainIdx][1].distance
        ]
        if mutual:
            p, q = np.array(mutual).T
            return np.column_stack([np.tile([i, j], (len(p), 1)), x[p], y[q]])
        return None

    # Cross-lens pairs anchor the array. Nearby pairs cover individual exposures.
    pairs = ((i, j) for i, j in bundle._pairs(rig) if rig.camera[i] == rig.camera[j] or i % 3 == 0)
    try:
        blocks = [p for p in pool.map(match, pairs) if p is not None]
        if sum(map(len, blocks)) < 180:
            return None
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return bundle._candidate(rig, np.concatenate(blocks))
    except (cv2.error, FloatingPointError, np.linalg.LinAlgError):
        return None


def gather_points(frames, pool, motion, origin, stop):
    """Use measured parallax from overlapping exposures to seed the short fit."""

    def reduce(exposure):
        if stop.is_set():
            raise CancelledError
        return seeding._prepare(exposure.shot, exposure.pixels, (exposure.mask == 255).astype("uint8") * 255, width=288)

    def jobs():
        for active in frames.values():
            views = list(pool.map(reduce, active))
            for i, targets in seeding._windows([v.shot for v in views]):
                yield views[i], [views[k] for k in targets]

    def sweep(pair):
        if stop.is_set():
            raise CancelledError
        ref, adjacent = pair
        h = ref.shot.centre[1] - (motion.pos[ref.shot.frame, 1] - origin[1])
        if np.count_nonzero(ref.valid & (ref.texture > 2)) < 80:
            return None
        # A constant prior makes calibration inapplicable. Only independently supported
        # matches can contribute, including in the low-texture shoulder regions.
        return seeding._fit(ref, adjacent, np.zeros((1, 1), "f"), h)

    samples = [v for v in pool.map(sweep, list(jobs())) if v is not None and len(v[0])]
    if not samples:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8)
    return seeding._compact(*(np.concatenate(v) for v in zip(*samples, strict=True)), 290000)


def write_view(root, exposure, lut):
    import cv2

    shot = exposure.shot
    bgr, keep = exposure.pixels, exposure.mask
    if lut is None:
        keep[keep == 232] = 0
    else:
        bgr = cv2.LUT(bgr, lut)
        bgr[keep == 232] = 0
    if not cv2.imwrite(str(root / "images" / shot.filename), bgr, [cv2.IMWRITE_JPEG_QUALITY, 98]):
        raise OSError("Could not save an aligned image")
    if not cv2.imwrite(str(root / "images" / "masks" / (shot.stem + ".png")), keep):
        raise OSError("Could not save a survey mask")


def prepare(root, rec, motion, masks, region, network, hz, notify, workers=3, cancel=None):
    """Create one calibrated region. The caller owns temporary files until fitting completes."""
    stop = cancel if cancel is not None else Event()
    origin = motion.pos[(region.core.start + region.core.stop) // 2]
    (root / "images" / "masks").mkdir(parents=True, exist_ok=True)
    (root / "sparse").mkdir(exist_ok=True)
    rig = lenses(motion.align)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        notify("Decoding and matching the camera views")
        pending = {
            name: pool.submit(observe, name, rig[name], rec, motion, masks, region.support, origin, hz, stop)
            for name in CAMS
        }
        groups = {name: active for name, f in pending.items() if (active := f.result())}
        if not groups:
            raise ValueError("no usable static views in this section of the recording")
        frames = [e for active in groups.values() for e in active]
        skies = [e.sky for e in frames if e.sky is not None]
        white = contrast.reference(skies)
        shots = {name: [e.shot for e in active] for name, active in groups.items()}
        notify(f"Checking alignment of {len(frames)} views")
        adjusted = align(frames, shots, pool)
        for i, exp in enumerate(frames):
            exp.features = None
            if adjusted is not None:
                exp.shot = replace(exp.shot, axis=adjusted.axis[i], centre=adjusted.centre[i])
        notify("Triangulating stationary features")
        xyz, rgb = gather_points(groups, pool, motion, origin, stop)
        if stop.is_set():
            raise CancelledError
        if len(xyz) < 4096:
            # At a stop, use sparse depth from the existing estimator. Never move a camera
            # or invent a baseline to force a triangulation.
            notify("Low parallax, estimating depth")
            rng = np.random.default_rng(108)
            for active in groups.values():
                for exp in active[:: max(1, (len(active) + 4) // 5)]:
                    if stop.is_set():
                        raise CancelledError
                    shot = exp.shot
                    h = shot.centre[1] - (motion.pos[shot.frame, 1] - origin[1])
                    if h < 0.15:
                        continue
                    keep = np.where(exp.mask == 255, 255, 0).astype("uint8")
                    depth = network(shot, exp.pixels)
                    x, c = landmarks.dense_samples(shot, depth, keep, exp.pixels, h, 3, rng)
                    xyz = np.concatenate([xyz, x])
                    rgb = np.concatenate([rgb, c])
            xyz, rgb = landmarks.compact(xyz, rgb, 0.10, 225000)
        if len(xyz) < 8:
            raise ValueError("insufficient visible static detail for 3D reconstruction")
        notify(f"Writing {len(xyz):,} metric points and masked images")
        lut = None
        if white is not None:
            lut = contrast.encode(np.arange(256, dtype=np.float32)[:, None, None], white[::-1])
            rgb = contrast.encode(rgb, white)
        cameras, images = [], []
        for k, (name, active) in enumerate(groups.items(), 1):
            (root / "images" / name).mkdir(exist_ok=True)
            c = active[0].shot.lens
            cameras.append(f"{k} PINHOLE {c.width} {c.height} {c.focal} {c.focal} {c.width / 2} {c.height / 2}\n")
            for exposure in active:
                images.append(exposure.shot.info(len(images) + 1, k))
        (root / "sparse" / "cameras.txt").write_text("".join(cameras))
        (root / "sparse" / "images.txt").write_text("".join(images))
        pending = [pool.submit(write_view, root, e, lut) for e in frames]
        landmarks.write(root, xyz, rgb)
        for job in pending:
            if stop.is_set():
                raise CancelledError
            job.result()
        return dict(
            views={k: len(v) for k, v in groups.items()},
            landmarks=len(xyz),
            adjusted=adjusted is not None,
            white=white.tolist() if white is not None else None,
            origin=origin.tolist(),
            sky=np.median(skies, axis=0).tolist() if skies else None,
        )
    except BaseException:
        stop.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
