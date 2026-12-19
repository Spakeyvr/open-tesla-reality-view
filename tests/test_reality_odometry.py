"""Known rear-axle motion with camera-fixed texture and moving traffic."""

from pathlib import Path

import numpy as np
import pytest

from tsplat.reality import motion
from tsplat.reality.geometry import flat, lenses, yaw
from tsplat.reality.recording import Recording


def recording(count=60):
    return Recording(
        [], 30, np.arange(count) / 30, np.arange(count) == 0, [{} for _ in range(count)], np.zeros(count, int)
    )


def tracks(rec, speed, turn, begin, end, *, clutter=True):
    """Project static points before and after motion around the rear axle."""
    cam = lenses(motion.START)["front"]
    x, z = np.meshgrid(np.linspace(-4, 4, 9), np.linspace(13, 20, 5))
    road = flat(x.ravel(), z.ravel())
    groups = []
    for i in range(begin, end - 3, 3):
        dt = rec.time[i + 3] - rec.time[i]
        theta = turn * dt
        delta = yaw(np.array([0, 0, speed * dt]), theta / 2)
        axle = np.array([0, 0, 1.4])
        moved = yaw(road + axle - delta, -theta) - axle
        p = cam.project(road, motion.FLOW_SIZE)
        q = cam.project(moved, motion.FLOW_SIZE)
        if clutter:
            # Hood plus an adjacent vehicle occupying one image column.
            hood = np.column_stack([np.linspace(20, 740, 100), np.full(100, 455)])
            car = np.column_stack([np.linspace(110, 180, 90), np.linspace(330, 370, 90)])
            p = np.vstack([p, hood, car])
            q = np.vstack([q, hood, car + [1, 2]])
        groups.append(np.column_stack([np.full(len(p), i), np.full(len(p), i + 3), p, q]))
    return np.concatenate(groups)


@pytest.mark.parametrize(("speed", "rate"), [(0, 0), (17.3, 0), (7, -0.24), (-4, 0.09), (24, 0.05)])
def test_visual_odometry(speed, rate):
    rec = recording()
    pairs = tracks(rec, speed, rate, 0, len(rec.time))
    v, r = motion.fallback(pairs, rec, lenses(motion.START)["front"])
    np.testing.assert_allclose(v, speed, atol=0.3)
    np.testing.assert_allclose(r, rate, atol=0.005)


def test_no_interpolation_through_outage():
    rec = recording(90)
    rec.cut[[30, 60]] = True
    pairs = np.vstack([tracks(rec, 12, 0.1, 0, 30), tracks(rec, -2, 0, 60, 90)])
    v, r = motion.fallback(pairs, rec, lenses(motion.START)["front"])
    np.testing.assert_allclose(v, np.repeat([12, 0, -2], 30), atol=0.3)
    np.testing.assert_allclose(r, np.repeat([0.1, 0, 0], 30), atol=0.005)


def test_sei_stays_authoritative(monkeypatch, tmp_path: Path):
    rec = recording()
    rec.meta = [{"vehicle_speed_mps": 6.0, "gear_state": 1} for _ in rec.time]

    def fail(*args):
        pytest.fail("visual estimate should not run with full SEI")

    def pairs(rec, cache, span, visual, *, cancel=None):
        assert not visual
        return np.empty((0, 6)), None

    monkeypatch.setattr(motion, "fallback", fail)
    monkeypatch.setattr(motion, "correspondences", pairs)
    path = motion.estimate(rec, tmp_path, rec.span())
    np.testing.assert_allclose(path.speed, 6)
    np.testing.assert_allclose(path.distance, 6 * rec.time)
    assert path.sources["visual_frames"] == 0


def test_long_stationary_clip_with_no_road_texture():
    rec = recording(900)
    # The speed path carries evidence across chunks of 256 image pairs.
    pairs = tracks(rec, 0, 0, 0, len(rec.time))
    lens = lenses(motion.START)["front"]
    for only in (pairs, pairs[pairs[:, 3] > 445], pairs[:0]):
        v, r = motion.fallback(only, rec, lens)
        np.testing.assert_array_equal(v, np.zeros_like(v))
        np.testing.assert_array_equal(r, np.zeros_like(r))


def test_long_constant_velocity_chunk_boundary():
    rec = recording(900)
    pairs = tracks(rec, 18.3, -0.03, 0, len(rec.time))
    v, r = motion.fallback(pairs, rec, lenses(motion.START)["front"])
    np.testing.assert_allclose(v, 18.3, atol=0.3)
    np.testing.assert_allclose(r, -0.03, atol=0.005)
