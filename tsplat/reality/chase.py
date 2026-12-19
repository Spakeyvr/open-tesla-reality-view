"""An offline, horizon-stable chase rig with the same timing as the recorded vehicle."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def _grade(s, position, yaw):
    """Average the pavement gradient in metres. Include reversing and stopped runs."""
    if len(s) < 2:
        return np.zeros_like(yaw)
    # A centred baseline does not lag a crest. The displacement is signed in
    # the car's forward direction so approaching a hill in reverse works too.
    before, after = s - 7.5, s + 7.5
    delta = np.stack([np.interp(after, s, p) - np.interp(before, s, p) for p in position.T], axis=1)
    along = np.sin(yaw) * delta[:, 0] + np.cos(yaw) * delta[:, 2]
    # At a reversal the two endpoints can coincide. Carry the adjacent
    # measured grade through that interval without dividing by a short chord.
    valid = np.abs(along) >= 1.0
    if not valid.any():
        return np.zeros_like(yaw)
    angles = np.arctan(delta[valid, 1] / along[valid])
    return np.interp(s, s[valid], angles)


def rotations(rec, motion, span):
    """Quaternions in the viewer's right-handed frame, independent of output crop.

    Keep the reconstruction poses untouched. The camera follows the road grade
    and steering, while the car can still pitch and roll over the suspension.
    """
    result = np.empty((len(span), 4))
    hz = float(rec.fps)
    for first, last in rec.groups():
        lo, hi = max(first, span.start), min(last, span.stop)
        if lo >= hi:
            continue
        s, index, inverse = np.unique(motion.distance[first:last], return_index=True, return_inverse=True)
        index += first
        yaw = np.unwrap(motion.angle[index])
        pitch = _grade(s, motion.pos[index], yaw)
        # One value for every distinct location. Even a long traffic-light
        # wait stays still through the last recorded exposure at rest.
        yaw = gaussian_filter1d(yaw, max(hz * 0.13, 0.5), mode="nearest")
        pitch = gaussian_filter1d(pitch, max(hz * 0.17, 0.5), mode="nearest")
        rotation = Rotation.from_euler("YX", np.column_stack((-yaw, pitch))).as_quat()
        result[lo - span.start : hi - span.start] = rotation[inverse[lo - first : hi - first]]
    return result
