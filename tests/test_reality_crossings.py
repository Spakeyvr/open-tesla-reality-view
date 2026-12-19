"""Cross-street traffic must survive clipping and camera handoff as one rigid body."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.test_reality_transitions import _group, _part, _scene
from tsplat.reality import crossings as cross
from tsplat.reality.geometry import flat, yaw
from tsplat.reality.shape import PRIOR, outline


def _intersection(speed=4.0):
    rec, motion, rig = _scene(speed)
    t = rec.time
    motion.angle[:] = 0
    motion.pos = flat(0, speed * t)
    motion.basis = Rotation.from_euler(
        "YXZ", np.column_stack((motion.angle, 0.023 * np.cos(t), 0.027 * np.sin(t)))
    ).as_matrix()
    return rec, motion, rig


def _crossing(sign=1):
    rec, motion, rig = _intersection()
    t = rec.time
    # Analytic ground truth independent of the quadrature used in the fit.
    turn = 0.22 * sign
    start = 1.22 * sign
    angle = start + turn * t
    radius = 8.5 / turn
    centres = flat(-6 * sign + radius * (np.cos(start) - np.cos(angle)), 33 + radius * (np.sin(angle) - np.sin(start)))
    truth = centres - motion.pos
    points = (truth[:, None] + yaw(PRIOR[1] * outline(1), angle[:, None])) @ motion.basis
    front = _group("front", rig, points, range(0, 144, 3), 2)
    side = _group("left_pillar" if sign < 0 else "right_pillar", rig, points, range(0, 165, 3), 2)
    return rec, motion, rig, truth, angle, front, side


@pytest.mark.parametrize("sign", [1, -1])
def test_one_turn_through_two_cameras(sign):
    rec, motion, rig, truth, angle, front, side = _crossing(sign)
    old = _part(19, 1, side, truth, 0)
    old.angles = angle[old.first : old.stop]
    (car,) = cross.recover(rec, motion, rig, front + side, [old])
    assert car.uid == old.uid
    assert (car.first, car.stop) == (front[0].index, side[-1].index + 1)
    assert len(car.observations) == len(front) + len(side)
    assert np.max(abs(car.centres - truth[: car.stop])) < 0.5
    assert np.min(np.cos(car.angles - angle[: car.stop])) > 0.998
    # Already claimed masks must not get a second vehicle.
    assert cross.recover(rec, motion, rig, front + side, [car]) == [car]


def test_crossing_rejects_duplicate_and_unmeasured_pose():
    rec, motion, rig, truth, _, front, _ = _crossing()
    (car,) = cross.recover(rec, motion, rig, front, [])
    assert car.stop == front[-1].index + 1
    assert np.max(abs(car.centres - truth[: car.stop])) < 0.5
    occupied = replace(car, uid=18, observations=[])
    assert cross.recover(rec, motion, rig, front, [occupied]) == [occupied]
    assert not cross.recover(rec, motion, rig, [replace(o, score=0.51) for o in front], [])
    del motion.basis
    assert not cross.recover(rec, motion, rig, front, [])


def test_partial_support_uses_each_camera_crop_and_nearby_bodies():
    *_, front, side = _crossing()
    a = replace(front[0], box=np.array([50, 90, 280, 190]), shape=(1024, 640))
    b = replace(side[0], box=np.array([12, 90, 477, 190]), shape=(480, 320))
    truck = replace(a, box=np.array([0, 10, 52, 200]))
    neighbours = {(a.camera, a.index): [a, truck]}
    assert cross._obscured([a, b], neighbours).tolist() == [[True, False], [False, True]]


def test_stationary_body_only_extends_when_confirmed_from_distinct_positions():
    rec, motion, rig = _intersection(7)
    truth = flat(-13, 47 - motion.distance)
    points = (truth[:, None] + yaw(PRIOR[2] * outline(2), np.pi / 2)) @ motion.basis
    front = _group("front", rig, points, range(0, 90, 3), 7)
    side = _group("left_pillar", rig, points, range(90, 175, 3), 7)
    old = _part(3, 2, side, truth, np.pi / 2)
    (car,) = cross.recover(rec, motion, rig, front + side, [old])
    assert car.uid == old.uid and car.first == 0
    assert np.allclose(car.centres, truth[: old.stop])
    assert cross._waiting(front, replace(old, centres=old.centres * 0.8), rec, motion, rig) is None
    rec.cut[old.first] = True
    assert cross._waiting(front, old, rec, motion, rig) is None


def _outside():
    rec, motion, rig = _intersection(0)
    t = rec.time
    u = np.maximum(0, (t - 1) / 2.5)
    motion.angle = 0.465 * np.minimum(1, u) ** 3 + 0.55 * np.maximum(0, t - 3.5)
    motion.basis = Rotation.from_euler("Y", motion.angle[:, None]).as_matrix()
    world = flat(5 + 9 * t, 30)
    truth = motion.relative(world, np.arange(len(t)))
    angle = np.pi / 2 - motion.angle
    points = truth[:, None] + yaw(PRIOR[1] * outline(1), angle[:, None])
    obs = _group("front", rig, points, range(0, 174, 3), 2)
    a = _part(12, 1, [o for o in obs if o.index < 90], truth, 0)
    b = _part(18, 1, [o for o in obs if o.index > 90], truth, 0)
    for car in a, b:
        car.angles = angle[car.first : car.stop]
    return rec, motion, rig, truth, a, b


def test_rejoin_preserves_observed_poses_only_outside_front_view():
    rec, motion, rig, truth, a, b = _outside()
    result = cross._bridge(a, b, rec, motion, rig)
    assert result is not None
    assert np.allclose(result.centres, truth[: b.stop])
    assert np.array_equal(result.angles[: a.stop], a.angles)
    assert len(result.observations) == len(a.observations) + len(b.observations)
    rec.cut[a.stop + 2] = True
    assert cross._bridge(a, b, rec, motion, rig) is None
    rec.cut[:] = False
    # In this alternate take the car should have been continuously visible.
    motion.basis[a.stop : b.first] = Rotation.from_euler("Y", 0.55).as_matrix()
    assert cross._bridge(a, b, rec, motion, rig) is None


def test_rejoin_rejects_bad_appearance_speed_and_duplicates():
    rec, motion, rig, _, a, b = _outside()
    assert cross._bridge(a, replace(b, centres=b.centres + [10, 0, 8]), rec, motion, rig) is None
    assert cross._bridge(a, replace(b, angles=b.angles + np.pi), rec, motion, rig) is None
    for o in b.observations:
        o.color[:] = 0
    assert cross._bridge(a, b, rec, motion, rig) is None


def test_edge_switch_requires_independent_confirmation():
    rec, motion, rig, truth, a, b = _outside()
    last = a.observations[-1]
    lo = last.box.copy()
    lo[1] = lo[3] - 0.4 * (lo[3] - lo[1])
    tail = [replace(last, box=lo, index=last.index + i, score=0.46) for i in (3, 6, 9)]
    mixed = _part(a.uid, a.kind, a.observations + tail, truth, np.pi / 2)
    assert [len(g) for g in cross._pieces(mixed.observations, rec)] == [len(a.observations), 3]
    known = {a.uid: mixed}
    cross._repair(known, {}, rec, motion, rig)
    assert known[a.uid] is mixed
    known[b.uid] = b
    duplicate = replace(b, uid=27)
    known[27] = duplicate
    cross._repair(known, {}, rec, motion, rig)
    assert known[a.uid] is mixed and len(known) == 3
    del known[27]
    cross._repair(known, {}, rec, motion, rig)
    assert list(known) == [a.uid]
    result = known[a.uid]
    assert result.stop == b.stop
    assert np.max(abs(result.centres - truth[: b.stop])) < 0.6
    assert {id(o) for o in result.observations} == {id(o) for o in a.observations + b.observations}


@pytest.mark.parametrize("camera", ["left_pillar", "right_pillar"])
def test_tall_truck_keeps_pillar_track_between_the_two_clear_sightings(camera):
    from tsplat.reality import tracking

    rec, _, _, _, _, front, _ = _crossing()
    large = np.array([0, 0, 664, 638])
    if camera == "right_pillar":
        large[::2] += 360
    views = [
        replace(front[0], camera=camera, index=i, label=7, box=large - [0, 0, 0, 24 if i in (0, 66) else 0])
        for i in range(0, 69, 3)
    ]
    (group,) = tracking._image_tracks(tracking._unique(views), rec)
    assert len(group) == len(views)
    o = views[1]
    invalid = [
        replace(o, camera="front"),
        replace(o, label=2),
        replace(o, score=0.4),
        replace(o, box=np.array([0, 0, 1024, 663])),
        replace(o, box=np.array([0, 0, 60, 641])),
    ]
    assert not list(tracking._unique(invalid))
