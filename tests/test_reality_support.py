"""Scene-space cleanup must not depend on the replay view, time or point order."""

import numpy as np
from scipy.spatial.transform import Rotation

from tsplat.reality import support


def sample():
    # A compact facade, five spaced pole samples, a diffuse cluster above an
    # empty lane, a fine overhead cable, and a distant background patch.
    facade = np.array([[8, 2 + i * 0.06, j * 0.06] for i in range(7) for j in range(7)])
    pole = np.array([[6, 0.5 + i * 1.35, 7] for i in range(5)])
    haze = np.array([[9.0, 1.4, 25 + i * 0.02] for i in range(80)])
    xyz = np.vstack([facade, pole, haze, [7, 7, 19], [73, 1, 21], [10, 7, 22]])
    a = np.r_[np.full(49, 0.48), np.full(5, 0.17), np.full(80, 0.09), 0.48, 0.07, 0.08]
    scales = np.tile([0.03, 0.04, 0.05], (len(a), 1))
    scales[49:54] = [0.07, 0.74, 0.07]
    scales[54:-3] = [0.31, 0.39, 0.52]
    scales[-3] = [0.01, 0.015, 0.78]
    scales[-2:] = [0.85, 0.4, 0.7]
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(a), 1))
    return xyz, scales, q, a, xyz[:, 0], xyz[:, 1]


def test_empty_lane_is_clear_but_structures_survive():
    data = sample()
    original = data[3].copy()
    a = support.opacity(*data)
    assert np.array_equal(data[3], original)
    assert np.all((0 <= a) & (a <= original))
    np.testing.assert_array_equal(a[:49], original[:49])
    assert np.all(a[50:53] > 0.14)
    assert a[54:-3].sum() < 0.05
    assert a[-3] > 0.44
    assert a[-2] == original[-2]
    assert a[-1] < 0.002


def test_order_independent_and_invariant_to_world_origin_and_heading():
    xyz, scales, q, a, d, h = sample()
    order = np.random.default_rng(42).permutation(len(a))
    rotation = Rotation.from_euler("y", 73, degrees=True)
    pos = rotation.apply(xyz) + [170, -2.4, 943]
    angles = (rotation * Rotation.from_quat(q)).as_quat()
    out = support.opacity(*(v[order] for v in (pos, scales, angles, a, d, h)))
    np.testing.assert_allclose(out, support.opacity(*sample())[order], atol=1e-8)


def test_too_little_evidence_does_not_erase_the_world():
    for length in (0, 5):
        original = [v[:length] for v in sample()]
        np.testing.assert_array_equal(support.opacity(*original), original[3])
