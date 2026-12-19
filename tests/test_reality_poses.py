"""Rig-motion checks using independent synthetic landmarks and known motion."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tsplat.reality import poses
from tsplat.reality.motion import START, Motion
from tsplat.reality.recording import Recording


def synthetic():
    n = 121
    speed = np.full(n, 12.0)
    speed[42:60] = 0.0
    distance = np.cumsum(np.r_[0, (speed[1:] + speed[:-1]) / 60])
    pos = np.column_stack([np.zeros((n, 2)), distance])
    cut = np.arange(n) == 0
    cut[84] = True
    rec = Recording([], 30, np.arange(n) / 30, cut, [{} for _ in speed], np.zeros(n, int))
    motion = Motion(pos, np.zeros(n), speed, distance, START.copy(), {})
    return rec, motion


@pytest.mark.parametrize("ds", [1.5, -0.4])
def test_relative_pose_from_static_landmarks(ds):
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-0.32, -0.13, 1], [0.32, 0.19, 1], (350, 3)) * rng.uniform(6, 100, (350, 1))
    lever = np.array([0, 1.47, 2.2])
    expected = np.array([0.002, 0.0015, -0.0012])
    prior = -0.014
    relative = Rotation.from_rotvec(expected) * Rotation.from_rotvec([0, prior, 0])
    step = Rotation.from_rotvec([0, (prior + expected[1]) / 2, 0]).apply([0, 0, ds])
    origin = step + relative.apply(lever) - lever
    p = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    q = relative.inv().apply(xyz - origin)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # Mismatched features and independently moving vehicles.
    q[:60] = q[60:120]
    delta = poses._increment(p, q, ds, prior, lever)
    np.testing.assert_allclose(delta[:3], expected, atol=0.00025)
    assert poses._increment(p[:8], q[:8], ds, prior, lever) is None


def test_stops_cuts_and_coordinate_frame():
    rec, motion = synthetic()
    edges = np.array([[i, i + 3, 0.001, 0.001, -0.0005, 0, 0.002] for i in range(0, 81, 3) if i < 42 or i >= 60])
    result = poses._compose(rec, motion, edges)
    assert not hasattr(motion, "basis")
    np.testing.assert_array_equal(result.distance, motion.distance)
    np.testing.assert_array_equal(result.speed, motion.speed)
    np.testing.assert_array_equal(result.align, motion.align)
    np.testing.assert_allclose(np.linalg.det(result.basis), 1, atol=1e-12)
    np.testing.assert_allclose(
        result.basis.transpose(0, 2, 1) @ result.basis, np.tile(np.eye(3), (len(rec.time), 1, 1)), atol=1e-12
    )
    assert result.angle[80] > 0.01
    assert np.ptp(result.basis[:80, 1, 2]) > 0.002
    assert np.ptp(result.basis[:80, 1, 0]) > 0.001
    np.testing.assert_array_equal(np.diff(result.basis[42:60], axis=0), 0)
    np.testing.assert_array_equal(np.diff(result.pos[42:60], axis=0), 0)
    np.testing.assert_array_equal(result.pos[84:], motion.pos[84:])
    np.testing.assert_array_equal(result.angle[84:], motion.angle[84:])
    np.testing.assert_array_equal(motion.angle, 0)


def test_refine_cache_and_invalidation(tmp_path, monkeypatch):
    rec, motion = synthetic()
    calls = []

    def measure(*args):
        calls.append(True)
        return np.array([[0, 3, 0.001, 0.001, 0.001, 0, 0]])

    monkeypatch.setattr(poses, "_measure", measure)
    first = poses.refine(rec, motion, [], tmp_path)
    hot = poses.refine(rec, motion, [], tmp_path)
    assert len(calls) == 1
    for field in ("basis", "pos", "angle"):
        np.testing.assert_array_equal(getattr(first, field), getattr(hot, field))
    obs = [SimpleNamespace(index=0, camera="front", box=np.array([0, 0, 10, 20]), shape=(100, 100))]
    poses.refine(rec, motion, obs, tmp_path)
    motion.align[0] += 0.01
    poses.refine(rec, motion, obs, tmp_path)
    assert len(calls) == 3


def test_no_features_and_interruption(tmp_path, monkeypatch):
    rec, motion = synthetic()
    blank = poses._compose(rec, motion, np.empty((0, 7)))
    np.testing.assert_array_equal(blank.pos, motion.pos)
    np.testing.assert_array_equal(blank.angle, motion.angle)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(poses, "_measure", interrupted)
    with pytest.raises(KeyboardInterrupt):
        poses.refine(rec, motion, [], tmp_path)
    assert not list(tmp_path.rglob("*.npz"))
