"""Train daylight scenery as attenuation of the observed sky.

Brush 0.3 composites on black. An unmodelled patch of bright background can
therefore pull a long pale Gaussian right through a group of trees. Subtract
the measured colours from local sky brightness instead. Clear sky becomes
zero, and alpha compositing remains linear in these inverted channels. The
resulting colours are decoded once, while packing the fixed world.
"""

from __future__ import annotations

import numpy as np

from . import survey
from .geometry import lenses


def reference(sky):
    """Use ordinary RGB for dark scenes, weak evidence or a very uneven sky."""
    sky = np.asarray(sky, dtype=float)
    if sky.ndim != 2 or sky.shape[1] != 3 or len(sky) < 3 or not np.isfinite(sky).all():
        return None
    colour = np.median(sky, axis=0)
    if colour.mean() < 118 or colour.min() < 75 or np.ptp(colour) > 95:
        return None
    if np.max(np.median(np.abs(sky - colour), axis=0)) > 44:
        return None
    return np.clip(colour * 1.075, 156, 255).astype(np.float32)


def encode(rgb, white):
    return np.clip((1 - np.asarray(rgb, np.float32) / white) * 255, 0, 255).round().astype(np.uint8)


def decode(values, white):
    if white is None:
        return values
    white = np.asarray(white, dtype=float)
    if white.shape != (3,) or not np.all((white >= 1) & (white <= 255)):
        raise ValueError("invalid daylight reference in the saved reconstruction")
    return (1 - values) * (white / 255)


def clear_sky(bgr, keep, valid):
    """Only restore rays excluded by the survey sky mask.

    The sky test is repeated on the JPEG. Anything hidden by a moving object,
    outside the calibrated lens, or on the road must remain excluded even if
    it happens to be precisely the same colour as the sky.
    """
    top = np.arange(len(keep))[:, None] < 0.495 * len(keep)
    return (keep == 0) & top & (valid == 255) & survey.sky_mask(bgr, valid)


def condition(root, shots, sky, rgb, rec, motion, masks):
    """Condition a private survey and its seed colours. Original recordings are never modified."""
    import cv2

    white = reference(sky)
    if white is None:
        return rgb, None
    rig = lenses(motion.align)
    lut = encode(np.arange(256, dtype=np.float32).reshape(256, 1, 1), white[::-1])
    folder = root / "images"
    for name, views in shots.items():
        size = rect = None
        for shot in views:
            stream, _ = rec.locate(shot.frame, name)
            if stream.size != size:
                size = stream.size
                rect = survey.Rectify(name, rig[name], size)
            path = folder / shot.filename
            png = folder / "masks" / (shot.stem + ".png")
            bgr = cv2.imread(str(path))
            keep = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
            if bgr is None or keep is None or bgr.shape[:2] != keep.shape:
                raise ValueError(f"unreadable survey data for {shot.stem}")
            active = masks.paint(name, shot.frame, rect.mask_size)
            valid = cv2.remap(active, rect.mask_map, None, cv2.INTER_LINEAR)
            valid[~rect.good] = 0
            sky_pixels = clear_sky(bgr, keep, valid)
            image = cv2.LUT(bgr, lut)
            image[sky_pixels] = 0
            keep[sky_pixels] = 232
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 99]) or not cv2.imwrite(str(png), keep):
                raise OSError("could not write daylight survey")
    return encode(rgb, white), white.tolist()
