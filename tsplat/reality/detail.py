"""Resample raw HW4 exposures at higher density after fitting the survey.

The source of every colour is still a recorded exposure. Only the pixel-to-ray
map is interpolated. No upsampling of survey JPEGs, and no new camera pose fit
after locating the landmarks. Retain the same horizontal field of view while
concentrating the extra pixels where roadside structures are visible.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import contrast, survey
from .geometry import lenses


def pinhole(name, lens):
    if name == "front":
        width, height = 2320, 832
    elif name.endswith("_pillar"):
        width, height = 1312, 608
    elif name.endswith("_repeater"):
        width, height = 1088, 544
    else:
        return lens
    return survey.Pinhole(width, height, lens.focal * width / lens.width)


def sampling(rect, camera):
    """Move pixel centres onto the calibrated lens, including the low-res detection mask."""
    import cv2

    lens = rect.lens
    grid = np.indices(camera.shape[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0)
    uv = ((grid - camera.centre) * lens.focal / camera.focal + lens.centre).astype(np.float32)
    image = cv2.remap(rect.map, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.remap(rect.mask_map, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    good = cv2.remap(rect.good.astype(np.uint8), uv, None, cv2.INTER_NEAREST) != 0
    # The road has a dedicated metric mesh and texture atlas. Avoid spending
    # training capacity on near pavement and on reflections from the bonnet.
    below = 0.122 if rect.name == "front" else 0.155
    good[(np.arange(camera.height) - camera.centre[1]) / camera.focal > below] = False
    return image, mask, good


def resume_views(local, shots, rec, motion, masks, white):
    """Write the higher-density inputs and return only the views actually retained."""
    import cv2

    rig = lenses(motion.align)
    dest = local / "images"
    (dest / "masks").mkdir(exist_ok=True, parents=True)
    (local / "sparse").mkdir(exist_ok=True, parents=True)
    if white is not None:
        lut = contrast.encode(np.arange(256, dtype=np.float32)[:, None, None], np.asarray(white, np.float32)[::-1])
    cameras, images, result = [], [], {}
    for key, (name, active) in enumerate(shots.items(), 1):
        if not active:
            continue
        (dest / name).mkdir(exist_ok=True)
        camera = pinhole(name, active[0].lens)
        w, h = camera.shape
        f = camera.focal
        size = None
        with survey.Reader() as reader:
            for shot in active:
                stream, index = rec.locate(shot.frame, name)
                if index < 0:
                    continue
                if size != stream.size:
                    size = stream.size
                    rect = survey.Rectify(name, rig[name], size)
                    uv, mv, good = sampling(rect, camera)
                bgr = cv2.remap(reader.frame(stream, index), uv, None, cv2.INTER_LINEAR)
                keep = cv2.remap(masks.paint(name, shot.frame, rect.mask_size), mv, None, cv2.INTER_LINEAR)
                keep[~good] = 0
                sky = survey.sky_mask(bgr, keep)
                if white is not None:
                    bgr = cv2.LUT(bgr, lut)
                    bgr[sky] = 0
                    keep[sky & (keep == 255)] = 232
                else:
                    keep[sky] = 0
                if np.count_nonzero(keep > 128) < 0.023 * keep.size:
                    continue
                if not cv2.imwrite(str(dest / shot.filename), bgr, [cv2.IMWRITE_JPEG_QUALITY, 99]):
                    raise OSError("could not write detail exposure")
                if not cv2.imwrite(str(dest / "masks" / (shot.stem + ".png")), keep):
                    raise OSError("could not write detail mask")
                updated = replace(shot, lens=camera)
                result.setdefault(name, []).append(updated)
                images.append(updated.info(len(images) + 1, key))
        if name in result:
            cameras.append(f"{key} PINHOLE {w} {h} {f} {f} {w / 2} {h / 2}\n")
    if not result:
        raise ValueError("no valid camera data after resampling the survey")
    (local / "sparse/cameras.txt").write_text("".join(cameras))
    (local / "sparse/images.txt").write_text("".join(images))
    return result
