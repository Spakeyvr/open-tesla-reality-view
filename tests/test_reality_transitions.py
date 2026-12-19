"""Sensor handoffs should retain all real evidence without teleporting between cars."""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tsplat.reality import tracking, transitions
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses, yaw
from tsplat.reality.motion import Motion
from tsplat.reality.shape import PRIOR, outline


def _scene(speed=24.0):
    t = np.arange(180) / 36
    heading = np.full(len(t), 1.24)
    pos = yaw(flat(0, speed * t), heading)
    motion = Motion(pos, heading, np.full(len(t), speed), speed * t, np.zeros(4), {})
    return SimpleNamespace(time=t, fps=36, cut=np.zeros(len(t), bool)), motion, lenses()


def _group(camera, rig, points, indices, label=7):
    obs = []
    shape = (1024, 663)
    for i in indices:
        uv = rig[camera].project(points[i], shape, extend=True)
        lo, hi = np.maximum(uv.min(axis=0), 0), np.minimum(uv.max(axis=0), shape)
        if np.any(hi - lo < 12):
            continue
        w, h = np.ceil(hi).astype(int) - lo.astype(int)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv - lo.astype(int)).astype(np.int32)), 255)
        png = cv2.imencode(".png", mask)[1].tobytes()
        obs.append(Observation(i, camera, label, 0.91, np.r_[lo, hi], shape, np.full((3, 3), 120.0), png))
    return obs


def _part(uid, kind, obs, truth, angle):
    i, j = obs[0].index, obs[-1].index + 1
    return tracking.Track(uid, kind, PRIOR[kind], i, truth[i:j], np.full(j - i, angle), np.ones(j - i), obs)


def _pass(x=-16):
    rec, motion, rig = _scene()
    truth = flat(x, 134 - 45 * rec.time)
    points = truth[:, None] + yaw(outline(3) * [2.48, 3.54, 17.0], np.pi)
    front = _group("front", rig, points, range(0, 108, 3))
    side = _group("left_pillar" if x < 0 else "right_pillar", rig, points, range(51, 123, 3))
    return rec, motion, rig, truth, _part(4, 3, front, truth, 0.0), _part(11, 5, side, truth, np.pi)


@pytest.mark.parametrize("x", [-16, 18])
def test_clipped_long_truck_uses_one_shape_and_world_trajectory(x):
    rec, motion, rig, truth, a, b = _pass(x)
    obs = a.observations + b.observations
    (result,) = transitions.reconcile(rec, motion, rig, obs, [a, b])
    assert result.first == a.first and result.stop == b.stop
    assert {id(o) for o in result.observations} == {id(o) for o in obs}
    assert result.kind == 3 and abs(result.size[2] - 17.0) < 1.6
    assert np.max(abs(result.centres - truth[result.first : result.stop])) < 2
    assert np.max(np.cos(result.angles)) < -0.99


def test_recover_unassigned_sensor_only_when_confirmed():
    rec, motion, rig, _, a, b = _pass()
    obs = a.observations + b.observations
    (result,) = transitions.reconcile(rec, motion, rig, obs, [b])
    assert result.first == a.first and result.uid == b.uid
    assert not transitions.reconcile(rec, motion, rig, obs, [])
    rec.cut[b.first] = True
    assert len(transitions.reconcile(rec, motion, rig, obs, [a, b])) == 2


def test_dont_overwrite_nearby_or_incompatible_tracks():
    rec, motion, rig, _, a, b = _pass()
    obs = a.observations + b.observations
    occupied = replace(b, uid=17, observations=[])
    assert len(transitions.reconcile(rec, motion, rig, obs, [a, b, occupied])) == 3
    for o in b.observations:
        o.color[:] = 0
    assert len(transitions.reconcile(rec, motion, rig, obs, [a, b])) == 2


def test_same_camera_reset_with_measured_time_gap_preserves_anchor():
    rec, motion, rig = _scene()
    rec.time[90:] += 0.91
    truth = flat(-3, 50 + rec.time)
    points = truth[:, None] + outline(3) * PRIOR[3]
    obs = _group("front", rig, points, range(0, 156, 3))
    a, b = _part(2, 3, obs[:30], truth, 0.0), _part(7, 3, obs[30:], truth, 0.0)
    (result,) = transitions.reconcile(rec, motion, rig, obs, [a, b])
    assert np.allclose(result.centres, truth[: b.stop])
    assert np.array_equal(result.centres[: a.stop], a.centres)
    rec.cut[b.first] = True
    assert len(transitions.reconcile(rec, motion, rig, obs, [a, b])) == 2


def test_exposed_cab_continues_to_last_detection():
    rec, motion, rig = _scene()
    truth = flat(0, np.full(len(rec.time), 72.0))
    points = truth[:, None] + outline(2) * PRIOR[2]
    obs = _group("front", rig, points, range(0, 150, 3))
    for o in obs[:15]:
        o.box[3] = o.box[1] + 0.4 * (o.box[2] - o.box[0])
    cab = replace(_part(2, 2, obs[:15], truth, 0.0), roof_only=True)
    (result,) = transitions.reconcile(rec, motion, rig, obs, [cab])
    assert result.stop == obs[-1].index + 1
    assert np.array_equal(result.centres[: cab.stop], cab.centres)
    assert np.max(abs(result.centres[cab.stop :, 2] - 72.0)) < 4
    rec.cut[cab.stop] = True
    assert transitions.reconcile(rec, motion, rig, obs, [cab])[0] is cab


def test_crossing_at_light_keeps_direction_across_blind_angle():
    rec, motion, rig = _scene(0.0)
    truth = flat(2 + 8 * rec.time, 39 - 4 * rec.time)
    angle = np.arctan2(8, -4)
    points = truth[:, None] + yaw(outline(1) * PRIOR[1], angle)
    front = _group("front", rig, points, range(0, 100, 3), 2)
    side = _group("right_pillar", rig, points, range(33, 130, 3), 2)
    a, b = _part(5, 1, front, truth, 1.3), _part(6, 0, side, truth, 3.8)
    (result,) = transitions.reconcile(rec, motion, rig, front + side, [a, b])
    assert np.max(abs(result.angles - angle)) < 0.24
    assert np.min(np.diff(result.centres[:, 0])) > 0
    assert result.stop == b.stop


def test_receding_heavy_vehicle_keeps_measured_end_panel():
    rec, motion, rig = _scene(17.0)
    truth = flat(-3.2, 61 + 6.5 * rec.time)
    obs = _group("front", rig, truth[:, None] + outline(3) * PRIOR[3], range(0, 165, 3))
    accepted = _part(9, 3, obs[:26], truth, 0.0)
    (result,) = transitions._tails(rec, motion, rig, obs, [accepted])
    assert result.uid == accepted.uid and result.stop == obs[-1].index + 1
    assert np.array_equal(result.centres[: accepted.stop], accepted.centres)
    assert np.max(abs(result.centres - truth[: result.stop])) < 1
    # A clock cut or a mask already assigned to a different car prevents continuation.
    rec.cut[accepted.stop] = True
    assert transitions._tails(rec, motion, rig, obs, [accepted])[0] is accepted
    rec.cut[accepted.stop] = False
    other = _part(7, 3, obs[26:], truth, 0.0)
    assert transitions._tails(rec, motion, rig, obs, [accepted, other])[0] is accepted


@pytest.mark.parametrize("sign", [-1, 1])
def test_hidden_edge_does_not_change_distance_or_body_size(sign):
    rec, motion, rig = _scene(11.0)
    truth = flat(0.0, 45 + 5.0 * rec.time)
    sensor = range(0, 54, 3)
    photos = _group("front", rig, truth[:, None] + outline(1) * PRIOR[1], sensor, 2)
    blocker = flat(sign * (2.5 - 1.1 * rec.time), 22.0)
    front = _group("front", rig, blocker[:, None] + outline(3) * PRIOR[3], sensor)
    side = 2 if sign > 0 else 0
    for j, (car, truck) in enumerate(zip(photos, front, strict=True)):
        width = car.box[2] - car.box[0]
        # An independently measured larger object covers progressively
        # more of one flank. Height and the other edge remain measured.
        fraction = 1.6 - 0.080 * j
        edge = car.box[2 - side] + sign * width * fraction
        truck.box[::2] += edge - truck.box[2 - side]
        if fraction < 1.0:
            car.box[side] = edge
        if j >= 16:
            car.score = 0.24
    broken = truth.copy()
    broken[:, 2] += 18.0 * rec.time
    a = _part(4, 1, photos[:16], broken, 0.0)
    b = _part(8, 3, front, blocker, 0.0)
    result, lead = transitions._tails(rec, motion, rig, photos + front, [a, b])
    assert lead is b and result.uid == a.uid and result.stop == photos[-1].index + 1
    assert np.array_equal(result.size, a.size)
    assert np.max(abs(result.centres - truth[: result.stop])) < 1.0
    assert not np.any(tracking._penetration(result, lead) > 0)
    # A small rectangle alone is not proof of occlusion.
    assert transitions._tails(rec, motion, rig, photos + front, [a])[0] is a
