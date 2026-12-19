"""Metric camera geometry. Vehicle origin at body centre, x right, y up, z forward (metres)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# Approximations from a multi-camera bundle adjustment, not factory calibrations.
# Yaw, pitch down, roll, camera centre, f/width, cx/width, cy/height, radial fisheye k1 and k2.
# The same starting rig is used on every input, then corrected from observed motion.
MOUNT = {
    "front": (0, 0, 0, (0, 1.47, 0.80), 1.253, 0.5165, 0.517, -0.155, 0.292),
    "back": (-179.55, 31.98, -3.28, (0, 0.95, -2.30), 0.357, 0.505, 0.508, -0.0455, 0.0008),
    "left_pillar": (-71.43, 3.26, -0.01, (-0.874, 1.30, -0.19), 0.712, 0.506, 0.487, -0.0624, -0.026),
    "right_pillar": (69.17, 5.88, 1.19, (0.890, 1.37, -0.12), 0.712, 0.511, 0.491, -0.0651, -0.0243),
    "left_repeater": (-140.65, 1.14, -3.24, (-0.958, 0.885, 1.31), 0.710, 0.525, 0.503, -0.0444, -0.0308),
    "right_repeater": (140.83, 3.78, -0.61, (0.944, 0.79, 1.28), 0.714, 0.504, 0.505, -0.0628, -0.0283),
}


def yaw(xyz, angle):
    """Rotation about the vertical. Positive yaw points the nose to the right."""
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = np.moveaxis(xyz, -1, 0)
    return np.stack(np.broadcast_arrays(c * x + s * z, y, c * z - s * x), axis=-1)


def flat(x, z):
    return np.stack(np.broadcast_arrays(x, 0.0, z), axis=-1)


@dataclass
class Lens:
    centre: np.ndarray
    axes: np.ndarray
    f: float
    cx: float
    cy: float
    k1: float
    k2: float

    def project(self, xyz, shape, extend=False):
        """Project car-local coordinates to (u,v). shape is (width,height)."""
        x, y, z = np.moveaxis((xyz - self.centre) @ self.axes, -1, 0)
        r = np.maximum(1e-8, np.sqrt(x * x + y * y))
        t = np.arctan2(r, z)
        w, h = shape
        # A radial polynomial may fold back beyond the calibrated sensor. Keep
        # offscreen parts of an object outside when fitting partial silhouettes.
        b = np.minimum(t, 1.56 if self.f < 0.5 else 0.91) if extend else t
        a = w * self.f * (b * (1 + b * b * (self.k1 + b * b * self.k2)) + (t - b)) / r
        return np.stack([x * a + w * self.cx, y * a + h * self.cy], axis=-1)

    def rays(self, uv, shape):
        w, h = shape
        x, y = np.moveaxis((uv - np.array([self.cx * w, self.cy * h])) / (w * self.f), -1, 0)
        radius = np.maximum(1e-10, np.sqrt(x * x + y * y))
        t = radius.copy()
        for _ in range(5):
            tt = t * t
            derivative = np.maximum(0.15, 1 + tt * (3 * self.k1 + tt * 5 * self.k2))
            t = t - (t * (1 + tt * (self.k1 + tt * self.k2)) - radius) / derivative
        a = np.sin(t) / radius
        return np.stack([x * a, y * a, np.cos(t)], axis=-1) @ self.axes.T

    def ground(self, uv, shape):
        ray = self.rays(uv, shape)
        return self.centre + ray * (self.centre[1] / np.maximum(-ray[..., 1:2], 0.001))


def lenses(correction=(0.6, 0.2, -0.5, 0.0)):
    y, p, r, h = correction
    align = np.diag([1, -1, 1]) @ Rotation.from_euler("YXZ", [y, -p, r], degrees=True).as_matrix()
    rig = {}
    for name, (a, b, c, cent, *intrinsic) in MOUNT.items():
        axes = align @ Rotation.from_euler("YXZ", [a, -b, c], degrees=True).as_matrix()
        centre = np.asarray(cent) + [0, h, 0]
        rig[name] = Lens(centre, axes, *intrinsic)
    return rig


@dataclass
class Chase:
    width: int
    height: int
    back: float = 17.5
    up: float = 3.90
    horizontal_fov: float = 40.0
    horizon: float = 0.245

    @property
    def focal(self):
        return 0.5 * self.width / np.tan(np.deg2rad(self.horizontal_fov / 2))

    @property
    def tilt(self):
        return np.arctan((0.5 - self.horizon) * self.height / self.focal)

    @property
    def eye(self):
        return np.array([0, self.up, -self.back])

    def project(self, xyz, depth=False):
        x, y, z = np.moveaxis(xyz - self.eye, -1, 0)
        c, s = np.cos(self.tilt), np.sin(self.tilt)
        d = np.maximum(0.001, c * z - s * y)
        u = self.width / 2 + self.focal * x / d
        v = self.height / 2 - self.focal * (c * y + s * z) / d
        return np.stack([u, v, d] if depth else [u, v], axis=-1)

    def rays(self, uv):
        x, v = np.moveaxis((uv - [self.width / 2, self.height / 2]) / self.focal, -1, 0)
        c, s = np.cos(self.tilt), np.sin(self.tilt)
        return np.stack([x, -v * c - s, c - s * v], axis=-1)
