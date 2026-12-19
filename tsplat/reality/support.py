"""Suppress unsupported haze once in the static model, before spatial tiling.

The road already has a measured surface. Farther away the Gaussian field is
often the only visible surface, so an isolation test there has to be much
more conservative. All distances are in metres, independent of the playback
camera, frame number, resolution and the order in which the user seeks.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _ramp(start, end, x):
    u = np.clip((x - start) / (end - start), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _uprights(xyz, radius, height, opacity, lateral):
    """Thin upright structures can be sparse in 3D yet continuous in plan view.

    Look for independent support above and below a point. Squashing the
    vertical axis gives each probe a little more tolerance in height than
    horizontally. A single compact clump cannot fill the whole column.
    """
    sources = (radius < 1.6 * lateral) & (opacity > 0.075) & (height > 0.3)
    test = (radius < 2.6 * lateral) & (height < 19)
    if not sources.any() or not test.any():
        return np.zeros(len(xyz))
    local = (xyz - xyz[0]) * [1.0, 0.36, 1.0]
    tree = cKDTree(local[sources])
    points = local[test]
    width = lateral[test]
    votes = np.zeros(len(points))
    for dy in (-2.70, -1.35, 1.35, 2.70):
        d, _ = tree.query(points + [0, dy * 0.36, 0], distance_upper_bound=0.75)
        votes += _ramp(1.8, 0.66, d / width)
    strength = np.zeros(len(xyz))
    strength[test] = _ramp(1.0, 2.55, votes) * _ramp(2.6, 1.15, radius[test] / width)
    return strength


def opacity(xyz, scale, quat, alpha, distance, height):
    """Return bounded opacities, retaining faint detail attached to real surfaces.

    A cloud of diffuse points can have almost opaque *combined* coverage.
    Only count localized opaque neighbours as evidence. Search using the
    original cloud, so a rejection never cascades to its neighbours.
    """
    high = _ramp(2.75, 4.5, height)
    near = _ramp(25.0, 15.0, distance)
    strength = np.maximum(near, high * _ramp(50.0, 20.0, distance))
    active = strength > 0
    if not active.any():
        return alpha
    # Keep a halo so neighbourhoods close to the search boundary are complete.
    window = distance < 54
    xyz, scale, a, d, h = (arr[window] for arr in (xyz, scale, alpha, distance, height))
    core = np.median(scale, axis=1)
    extent = np.max(scale, axis=1)
    anchors = (a > 0.19) & (extent < 1.1 + 0.018 * d) & (core < 0.27 + 0.005 * d)
    if np.count_nonzero(anchors) < 9:
        return alpha  # Insufficient information, e.g. a very short stationary recording.

    # A few samples protect an edge. A patch with nine nearby samples
    # supports the whole surface. Angular resolution decreases with range.
    dist, _ = cKDTree(xyz[anchors]).query(xyz, k=[3, 9], distance_upper_bound=4.0)
    unit = 1 + 0.025 * d
    patch = 0.7 * _ramp(1.02, 0.37, dist[:, 1] / unit) + 0.3 * _ramp(0.65, 0.17, dist[:, 0] / unit)

    # Horizontal RMS extent from the two horizontal covariance diagonals.
    vertical = Rotation.from_quat(quat[window]).as_matrix()[:, 1]
    radius = np.sqrt(np.sum(scale**2 * np.maximum(0, 1 - vertical**2), axis=1))
    column = _uprights(xyz, radius, h, a, 0.18 + 0.006 * np.minimum(d, 45))
    upright = column * _ramp(2.2, 1.1, extent / unit)

    # Give the textured ground priority near the surface. Keep compact
    # overhead lights and wires even when the local sampling is very thin.
    low = _ramp(4.7, 2.5, h)
    surface = patch * (1 - 0.5 * _ramp(0.84, 0.22, h) * (1 - column))
    line = _ramp(0.08, 0.02, core) * _ramp(0.08, 0.38, a) * (1 - 0.91 * low)
    solid = _ramp(0.29, 0.83, a) * (0.88 - 0.68 * low)
    support = np.maximum.reduce((surface, upright, line, solid))
    broad = _ramp(0.11, 0.38, core / unit)
    weight = strength[window]
    gain = (1 - weight * (1 - support**1.7)) * (1 - 0.86 * weight * broad * (1 - patch) * (1 - upright))
    filtered = alpha.copy()
    filtered[window] = a * np.clip(gain, 0, 1)
    return filtered
