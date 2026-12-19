"""Partial detections at a stop should require independent geometric evidence."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import tracking
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses, yaw
from tsplat.reality.motion import Motion
from tsplat.reality.shape import PRIOR, outline


def _scene():
    t = np.arange(157) / 12
    s = -18 * np.maximum(1 - t / 3, 0) ** 2 + 0.9 * np.maximum(t - 6, 0) ** 2
    n = len(t)
    angle = np.full(n, -0.87)
    motion = Motion(yaw(flat(0, s), angle), angle, np.gradient(s, t), s + 18, np.zeros(4), {})
    return SimpleNamespace(time=t, fps=12, cut=np.zeros(n, bool)), motion, lenses(), s


def _detection(i, camera, bounds, label=2, color=70.0):
    return Observation(i, camera, label, 0.78, np.asarray(bounds, float), (1024, 663), np.full((3, 3), color), b"")


def _track(uid, kind, centres, angle, obs):
    first = obs[0].index
    positions = centres[first : obs[-1].index + 1]
    n = len(positions)
    return tracking.Track(uid, kind, PRIOR[kind], first, positions, np.full(n, angle), np.ones(n), obs)


def _behind(depth=17.9):
    rec, motion, rig, s = _scene()
    lens = rig["front"]
    body = outline(0) * [1.9, 1.38, 4.7]
    near = flat(0.12, 9.4 - s)
    lead, hidden = [], []
    for i in range(72):
        uv = lens.project(near[i] + body, (1024, 663))
        lead.append(_detection(i, "front", np.r_[uv.min(axis=0), uv.max(axis=0)]))
        cab = np.array([[-0.8, 1.92, depth - s[i]], [1.04, 1.92, depth - s[i]]])
        roof = lens.project(cab, (1024, 663))
        hidden.append(_detection(i, "front", [roof[0, 0], roof[:, 1].mean(), roof[1, 0], uv[:, 1].min() + 2], 7))
    return rec, motion, rig, _track(0, 0, near, 0.0, lead), hidden


def test_recover_stopped_cab_by_approach_parallax():
    rec, motion, rig, lead, hidden = _behind()
    same, far = tracking._occluded(rec, motion, lead.observations + hidden, rig, [lead])
    assert same is lead and far.roof_only and far.kind == 2
    assert far.observations[-1].index == hidden[-1].index
    assert far.size[1] == pytest.approx(1.92, abs=0.05)
    assert far.centres[-1, 2] == pytest.approx(18.6, abs=0.4)
    assert np.ptp(far.centres[-25:, 2]) < 0.02
    assert not np.any(tracking._penetration(lead, far) > 0)


def test_refuse_roof_without_baseline_or_occupied_space():
    rec, motion, rig, lead, hidden = _behind()
    assert len(tracking._occluded(rec, motion, hidden[-35:], rig, [lead])) == 1
    rec.cut[35] = True
    assert len(tracking._occluded(rec, motion, hidden, rig, [lead])) == 1
    rec, motion, rig, lead, hidden = _behind(11.5)
    assert len(tracking._occluded(rec, motion, hidden, rig, [lead])) == 1


def _cross():
    rec, motion, rig, s = _scene()
    centre = flat(15.5, 36.9 - s)
    angle = -1.17
    body = yaw(outline(1) * PRIOR[1], angle)
    front, pillar = [], []
    for i in range(len(s)):
        for name, rows in (("front", front), ("right_pillar", pillar)):
            uv = rig[name].project(centre[i] + body, (1024, 663), extend=True)
            lo, hi = np.maximum(uv.min(axis=0), 0), np.minimum(uv.max(axis=0), [1024, 663])
            if min(hi - lo) > 10:
                rows.append(_detection(i, name, np.r_[lo, hi]))
    a = _track(1, 1, centre, angle, front[:51])
    b = _track(2, 1, centre, angle, pillar)
    return rec, motion, rig, front + pillar, a, b


def test_parked_broadside_bridges_repeatedly_clipped_front_view():
    rec, motion, rig, obs, front, pillar = _cross()
    assert front.stop < pillar.first
    (joined,) = tracking._waiting_crossing(rec, motion, rig, obs, [front, pillar])
    assert joined.first == front.first and joined.stop == pillar.stop
    xyz = motion.to_world(joined.centres, np.arange(joined.first, joined.stop))
    np.testing.assert_allclose(np.ptp(xyz, axis=0), 0, atol=0.01)


def test_crossing_needs_consistent_paint_stationarity_and_unbroken_recording():
    rec, motion, rig, obs, front, pillar = _cross()
    wrong = replace(pillar, observations=[replace(o, color=o.color + 120) for o in pillar.observations])
    moving = replace(pillar, centres=pillar.centres + flat(np.linspace(0, 3, len(pillar.angles)), 0))
    for other in (wrong, moving):
        assert len(tracking._waiting_crossing(rec, motion, rig, obs, [front, other])) == 2
    rec.cut[pillar.first] = True
    assert len(tracking._waiting_crossing(rec, motion, rig, obs, [front, pillar])) == 2


def test_stopped_lateral_scale_requires_same_axle_and_two_sensors(monkeypatch):
    rec, motion, rig, s = _scene()
    observations = [
        _detection(i, cam, [10, 20, 440, 607]) for i in range(38, 70) for cam in ("left_pillar", "left_repeater")
    ]
    tr = _track(5, 1, flat(-4.3 * np.ones_like(s), -0.7), 0.0, observations)

    def residuals(ob, *_):
        if ob.camera == "left_pillar":
            return [(1, 0.47)]
        return [(0, 0.06)]

    monkeypatch.setattr(tracking, "_wheel_residuals", residuals)
    tracking._lateral(tr, rig, motion, rec)
    np.testing.assert_allclose(tr.centres[:, 0], -4.3)
    monkeypatch.setattr(tracking, "_wheel_residuals", lambda *args: [(1, 0.48)])
    tracking._lateral(tr, rig, motion, rec)
    np.testing.assert_allclose(tr.centres[:, 0], -3.82)


def test_roof_texture_keeps_vertical_scale():
    from tsplat.reality import texture

    cv2 = pytest.importorskip("cv2")
    mask = np.full((22, 93), 255, np.uint8)
    obs = replace(
        _detection(0, "front", [101, 79, 194, 101]), shape=(320, 190), mask_png=cv2.imencode(".png", mask)[1].tobytes()
    )
    depth = np.full((190, 320), np.inf)
    depth[80:176, 101:202] = 16.0
    _, slope, offset = texture.correspondence(SimpleNamespace(obs=obs, roof_only=True), depth)
    assert slope[151] == pytest.approx(1.0, abs=0.05)
    assert slope[151] * 80 + offset[151] == pytest.approx(0.0, abs=0.5)
    assert slope[151] * 140 + offset[151] > len(mask)
