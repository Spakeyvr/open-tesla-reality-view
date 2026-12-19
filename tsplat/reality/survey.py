"""Rectify independently posed drive cameras for fixed, multi-view 3D reconstruction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import MOUNT, lenses
from .recording import CAMS, Reader

# World coordinates used by COLMAP and by the final renderer, relative to each chunk.
TO_SCENE = np.diag([1.0, 1.0, -1.0])


@dataclass
class Pinhole:
    width: int
    height: int
    focal: float

    @property
    def shape(self):
        return self.width, self.height

    @property
    def centre(self):
        return 0.5 * (np.array(self.shape) - 1)

    def rays(self, uv):
        xy = (uv - self.centre) / self.focal
        return np.column_stack((xy, np.ones(len(xy))))

    def uv(self, xy):
        return self.centre + self.focal * xy[:, :2] / np.maximum(xy[:, 2:], 1e-5)


@dataclass
class Shot:
    stem: str
    frame: int
    lens: Pinhole
    axis: np.ndarray
    centre: np.ndarray

    @property
    def filename(self):
        return f"{self.stem.rsplit('_', 1)[0]}/{self.stem}.jpg"

    def info(self, key, camera_id):
        # COLMAP uses world-to-camera transforms and Hamilton order.
        q = Rotation.from_matrix(self.axis.T).as_quat()[[3, 0, 1, 2]]
        t = -self.axis.T @ self.centre
        values = " ".join(f"{n:.12g}" for n in np.r_[q, t])
        return f"{key} {values} {camera_id} {self.filename}\n\n"


class Masks:
    def __init__(self, observations):
        self.items = defaultdict(list)
        for obj in observations:
            self.items[obj.camera, obj.index].append(obj)

    def paint(self, name, i, size):
        import cv2

        mask = np.full(size[::-1], 255, np.uint8)
        for obj in self.items.get((name, i), ()):
            # Exclude uncertain boundaries and shadows under wheels too.
            (x, y), (x1, y1) = obj.xy()
            patch = obj.mask()
            if patch.shape != (y1 - y, x1 - x):
                patch = cv2.resize(patch, (x1 - x, y1 - y))
            w, h = obj.shape
            u, v, s, t = np.rint(np.array([x, y, x1, y1]) * np.tile(np.divide(size, [w, h]), 2)).astype(int)
            if s <= u or t <= v:
                continue
            crop = mask[v:t, u:s]
            crop[cv2.resize(patch, (s - u, t - v)) > 32] = 0
            if (s - u) > size[0] * 0.02:
                mask[max(v, t - (t - v) // 10) : t + min(14, (t - v) // 6), u:s] = 0
        return cv2.erode(mask, np.ones((11, 11), np.uint8))


def pinhole(name):
    if name == "front":
        return Pinhole(1248, 608, 1480.0)
    if name == "back":
        return Pinhole(832, 480, 345.0)
    return Pinhole(960, 512, 594.0)


class Rectify:
    def __init__(self, name, lens, size):
        self.lens = c = pinhole(name)
        # New cameras face horizontally in car space so the training images
        # put most of their pixels on static structures above the ground.
        turn = Rotation.from_euler("y", MOUNT[name][0], degrees=True).as_matrix()
        self.axis = turn @ np.diag([1, -1, 1])
        y, x = np.indices(c.shape[::-1], dtype=np.float32)
        d = c.rays(np.column_stack([x.ravel(), y.ravel()])) @ self.axis.T
        a = d @ lens.axes
        # Only directions in front of this lens. A fisheye polynomial
        # ceases to be injective outside the measured field of view.
        uv = lens.project(lens.centre + d, size, extend=True)
        s, t = (uv / size).T
        bottom = 0.87 if name == "front" else 0.68 if name == "back" else 0.95
        good = (a[:, 2] > 0) & (s > 0.012) & (s < 0.988) & (t > 0.018) & (t < bottom)
        if name.endswith("_repeater"):
            good &= np.abs(d[:, 0]) > 0.16
        self.good = good.reshape(y.shape)
        self.map = uv.reshape((*y.shape, 2)).astype(np.float32)
        self.optical = lens.centre
        self.name = name
        self.mask_map = self.map * np.float32((1024 / size[0], 1024 / size[0]))
        self.mask_size = 1024, round(size[1] * 1024 / size[0])

    def pose(self, motion, i, origin):
        basis = motion.basis[i]
        centre = TO_SCENE @ (motion.pos[i] - origin + basis @ self.optical)
        return Shot(f"{self.name}_{i:09d}", i, self.lens, TO_SCENE @ basis @ self.axis, centre)

    def extract(self, image, masks, i):
        import cv2

        pixels = cv2.remap(image, self.map, None, cv2.INTER_LINEAR)
        keep = cv2.remap(masks.paint(self.name, i, self.mask_size), self.mask_map, None, cv2.INTER_LINEAR)
        keep[~self.good] = 0
        return pixels, keep


def sky_mask(pixels, keep):
    import cv2

    from ..sky import candidate

    w, h = pixels.shape[1::-1]
    small = cv2.resize(pixels, (320, round(320 * h / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
    region = candidate(small)
    sky = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    # Protect thin poles and overhead wires inside the sky region.
    lum = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    peaks = cv2.dilate(lum, np.ones((9, 9), np.uint8))
    soft = cv2.blur(lum, (5, 5))
    return (sky != 0) & (keep > 128) & (cv2.subtract(peaks, lum) < 14) & (cv2.absdiff(soft, lum) < 8)


def indices(rec, motion, interval, name, step, spacing):
    """Distance sampling, retaining only true sensor exposures on the mask grid."""
    d = motion.distance
    last = -np.inf
    for i in interval:
        stream, j = rec.locate(i, name)
        if j < 0 or j % max(1, round(float(stream.fps) / step)):
            continue
        if d[i] - last >= spacing:
            yield i, stream, j
            last = d[i]


def gather(root, rec, motion, masks, interval, origin, step=12, stride=2.2):
    """Write a masked pinhole dataset and return the poses used to build it."""
    import cv2

    folder = root / "images"
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    (root / "sparse").mkdir(exist_ok=True)
    rig = lenses(motion.align)
    cameras, images, shots, skies = [], [], {}, []
    for k, name in enumerate(CAMS, 1):
        # Brush 0.3 resolves masks via image.parent.parent / "masks".
        # The camera subdirectory is essential for ignoring traffic.
        (folder / name).mkdir(exist_ok=True)
        active = []
        c = pinhole(name)
        rect = size = None
        spacing = stride * (1.0 if name == "front" else 1.95 if name == "back" else 1.3)
        with Reader() as reader:
            for i, stream, j in indices(rec, motion, interval, name, step, spacing):
                if size != stream.size:
                    size = stream.size
                    rect = Rectify(name, rig[name], size)
                rgb, keep = rect.extract(reader.frame(stream, j), masks, i)
                pose = rect.pose(motion, i, origin)
                sky = sky_mask(rgb, keep)
                if sky.sum() > 0.03 * sky.size:
                    sample = rgb[::6, ::6][sky[::6, ::6]]
                    skies.append(np.median(sample, axis=0)[::-1])
                keep[sky] = 0
                if np.count_nonzero(keep) < 0.045 * keep.size:
                    continue
                if not cv2.imwrite(str(folder / pose.filename), rgb, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                    raise OSError("Could not write survey image")
                if not cv2.imwrite(str(folder / "masks" / f"{pose.stem}.png"), keep):
                    raise OSError("Could not write exclusion mask")
                images.append(pose.info(len(images) + 1, k))
                active.append(pose)
        if active:
            shots[name] = active
            cameras.append(f"{k} PINHOLE {c.width} {c.height} {c.focal} {c.focal} {c.width / 2} {c.height / 2}\n")
    (root / "sparse" / "images.txt").write_text("".join(images))
    (root / "sparse" / "cameras.txt").write_text("".join(cameras))
    return shots, np.asarray(skies, dtype=float).reshape(-1, 3)
